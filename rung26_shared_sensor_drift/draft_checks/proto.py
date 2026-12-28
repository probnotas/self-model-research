"""Rung 26 draft check. SIMULATION ONLY. Practice seeds, small, not evidence.  python proto.py BODY  (arms)
Two worlds, harsh errors:
  separate  only the reading is wrong; the servo knows the true angle (Rung 25's world)
  shared    the servo closes its loop on the same wrong sensor, offset AND drift (really simulated: the arm is driven to command minus error)
Methods, Rung 25's classifier and normal ranges, nothing refit:
  old   Rung 25 as frozen
  scale + near-zero input spreads set to 1
  fixed + a joint that never moves takes its offset from (reading - command), not from the model's position forecast
  track + fixed, and the joint offset is followed after start-up, no faster than RATE"""
import json, os, pickle, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "rung25_drift_delay"))
import core25 as Q, run25 as R25
from core25 import C, D, P
TINY, RATE, V = 1e-4, 2.5e-5, ("old", "scale", "fixed", "track")


def draw(seed, n, dt, T):
    r = np.random.default_rng([seed, 2, 2500]); m = Q.MAX["harsh"]; off, dr = r.uniform(-1, 1, n) * m["enc"], r.uniform(-1, 1, n) * m["drift"]
    return off + dr * np.arange(T)[:, None] * dt / 600


def model(b):
    M = C.load(b); n = dict(M["sm"]["n"]); xs = np.array(n["xs"], float); xs[xs < TINY] = 1.0; n["xs"] = xs; return dict(M, sm=dict(M["sm"], n=n))


def startup(s, M, still, ref):
    """Rung 25's check; joints that never move are read against their command instead of the forecast."""
    n = int(Q.WARM / s.dt); nj = s["q"].shape[1]; ys = np.asarray(M["sm"]["n"]["ys"]); k0 = int(1 / s.dt)
    off = np.zeros(nj); fix = (s["q"][k0:n] - s["u"][k0:n]).mean(0) - ref; off[still] = fix[still]; d = 0.005
    res = lambda off, d: P.residuals(Q.corrected(s, off, d, 0.0, n), M["est"], M["sm"])["r"][k0:]; mv = ~still
    spread = lambda r: float((((r - r.mean(0)) / ys)[:, :nj][:, mv] ** 2).mean()); G = np.arange(-.005, .0351, .005)
    def step(k):
        for _ in range(k): off[mv] += res(off, d).mean(0)[:nj][mv]
    for it in range(3): step(3); d = max(0.0, Q.low(G, [spread(res(off, x)) for x in G]))
    step(2); return off, float(d)


def follow(R, dt):
    """Per joint, move the offset towards the last 10 s mean error every second, at most RATE rad/s. Past only."""
    n = R["n"]; r = R["r"][:, :n]; e0 = R["e"][0]; k = int(1 / dt); W = int(10 / dt); s = np.zeros(n); S = np.zeros_like(r); c = np.vstack([np.zeros(n), np.cumsum(r, 0)])
    for a in range(0, len(r), k):
        if a + e0 >= int(Q.WARM / dt) and a >= W: s = s + np.clip((c[a] - c[a - W]) / W - s, -RATE, RATE)
        S[a:a + k] = s
    return S


def run(b, o, seed, v):
    dt, fp = D.dt_of(b), Q.normal(b); s = Q.Signals(o, seed, "grounded", dt); M = C.load(b) if v == "old" else model(b)
    if v in ("old", "scale"): R, _ = Q.prepare(s, M, fp)
    else:
        nj = o["q"].shape[1]; n0 = C.load(b)["sm"]["n"]; still = np.array(n0["xs"])[:nj] < TINY; ref = np.array(n0["xm"])[7 * nj:8 * nj]
        off, d = startup(s, M, still, ref); R = fp.prepare(Q.corrected(s, off, d, 0.0), M["est"], M["sm"], int(Q.WARM / dt)); k = int(Q.WARM / dt) - R["e"][0]
        R["r"] = R["r"] - R["r"][:k].mean(0)
        if v == "track": R["r"][:, :R["n"]] -= follow(R, dt)
    X, end = [], []
    for a in Q.starts(R, fp.W, dt): X.append(list(Q.features(R, a, fp).values())); end.append((a + R["e"][0] + fp.W) * dt)
    return np.array(X, np.float32), np.array(end)


def one(a):
    sp, st = a; b, dt = sp["body"], D.dt_of(sp["body"]); m = pickle.load(open(R25.f_out(f"clf_{b}.pkl"), "rb")); arm = D.body(b); out = {}
    e = draw(sp["seed"], arm.n, dt, sp["T"] + 5)
    for w in ("separate", "shared"):
        plan = type(arm).plan
        if w == "shared": arm.plan = lambda rng, T: (lambda U, h, sg: (U - e[:T], h, sg))(*plan(arm, rng, T))
        try: o, _ = Q.simulate(sp, st)
        finally: arm.__dict__.pop("plan", None)
        q, tr = Q.errors(o, sp["seed"], "harsh", dt); assert np.allclose(tr["off"], e[0])
        if w == "shared": q["u"] = q["u"] + e[:len(q["u"])]            # what was commanded
        for v in V: X, end = run(b, q, sp["seed"], v); out[f"{w}/{v}"] = dict(end=end, score=P.score(m, X.astype(float)))
    return dict({k: sp[k] for k in ("seed", "body", "cond", "i", "joint", "T")}, tag=sp.get("tag"), onset=sp["tc"] * dt, fell=None, **out)


if __name__ == "__main__":
    import score24
    from multiprocessing import get_context
    b = sys.argv[1]; t0 = time.time(); st = R25.strength(b); cut = pickle.load(open(R25.f_out(f"clf_{b}.pkl"), "rb"))["cut"]; dt = D.dt_of(b)
    sp = [Q.spec("fit", b, c, i) for c in D.conds(b) if c != "load" for i in range(300, 306 if c == "healthy" else 303)] + [Q.spec("fit", b, "long", i) for i in range(300, 304)]
    for i in range(310, 313): x = Q.spec("fit", b, "weak", i); x.update(ramp=600.0, T=int((x["tc"] * dt + 640) / dt), tag="creep"); sp.append(x)   # a weak joint that takes 10 minutes to develop
    with get_context("spawn").Pool(int(os.environ.get("WORKERS", "3"))) as p: rows = p.map(one, [(s, st) for s in sorted(sp, key=lambda s: -s["T"])], chunksize=1)
    ks = [f"{w}/{v}" for w in ("separate", "shared") for v in V]; P.PROFILES = ks; s = score24.summary(b, [r for r in rows if not r["tag"]], cut); res = {}
    for k in ks:
        cr = []
        for r in rows:
            if r["tag"]: t = score24.ask_time(r[k]["score"] > cut, r[k]["end"]); cr.append(None if t is None else round(t - r["onset"]))
        res[k] = dict(body=s[k]["body"], false=s[k]["false"], world=s[k]["world_right"], long_false=s[k]["long_false"], creep=cr); print(b, k, res[k], flush=True)
    json.dump(res, open(os.path.join(HERE, f"proto_{b}.json"), "w"), indent=1, default=float); print(f"[{b} {time.time() - t0:.0f} s]", flush=True)

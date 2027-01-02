"""Part 3 pilot runner. SIMULATION ONLY.   python run3.py train TAG BODY kind=lo:hi,...      (settings overrides: SET3='{"window": 90}'  METHODS=ABCD  LEVELS=moderate)
python run3.py test BODY KIND       (locked until the prereg is pushed)"""
import json, os, pickle, sys, time
import numpy as np
import core3 as K
from core3 import D, P, Q
WK = int(os.environ.get("WORKERS", "4")); NH = 6
dumps = lambda p, x: pickle.dump(x, open(p, "wb"))


def measure(ep, st, log, use, how):
    """Errors on the changed body and forgetting, per update. Uses the truth about when and where the faults were; the robot never sees this."""
    b, dt, ev = ep["body"], st.dt, ep["ev"]; t1 = ev[0]["tc"] * dt; h = (st.t >= Q.WARM) & (st.t < t1); f = use[0][1][0]; r0 = st.Y - st.bias - f(st.X); sg = np.sqrt((r0[h][:, :st.n] ** 2).mean(0)); out = []
    for k, (tu, nets) in enumerate(use[1:]):
        true = [e for e in ev if e["tc"] * dt <= log[k]["request"] and e["c"] in K.faults(b)]
        if not true: out.append(dict(none=True)); continue
        nxt = min([e["tc"] * dt for e in ev if e["tc"] * dt > log[k]["request"]] + [st.t[-1]]); w = (st.t >= tu) & (st.t < nxt); good, bad = K.unaffected(b, true); last = K.unaffected(b, true[-1:])[1]; al = list(range(st.n))
        if w.sum() < 10 / dt: out.append(dict(short=True)); continue
        r = ((st.Y - st.bias) - st.forward(nets[0]))[w]; rp = ((st.Y - st.bias) - st.forward(use[k][1][0]))[w]
        out.append(dict(seconds=float(w.sum() * dt), faulty=K.rel(r, sg, last), all=K.rel(r, sg, al), others=K.rel(r, sg, good), faulty_before=K.rel(rp, sg, last), all_before=K.rel(rp, sg, al), faulty_frozen=K.rel(r0[w], sg, last), all_frozen=K.rel(r0[w], sg, al), bias_left=float(np.abs(r[:, last].mean(0) / sg[last]).max()),
                        forget=K.forgetting(b, nets, true, ep["split"] if ep["split"] == "test" else "held", NH) if how != "A" else dict(unaffected=0.0, affected=0.0)))
    return out


def task(ep, g, o):
    """How well the job itself goes, in each stretch between events. Simulator truth, for the report only."""
    dt = D.dt_of(ep["body"]); c = [int(20 / dt)] + [e["tc"] for e in ep["ev"]] + [ep["T"]]; out = []
    for a, b in zip(c[:-1], c[1:]):
        if ep["body"] == "g1":
            v = g["vel"][a:b]; v = v[np.isfinite(v[:, 0])]; s = (g["xy"][a:b][::50]); s = s[np.isfinite(s[:, 0])]; out.append(dict(speed=float(v[:, 0].mean()) if len(v) else None, wobble=float(np.sqrt((v[:, 1] ** 2).mean())) if len(v) else None))
        else: A = D.body("panda"); k = np.arange(a, b, 25); x = [np.linalg.norm(A.fk(o["q"][i]) - A.fk(o["u"][i])) for i in k]; out.append(dict(hand_lag_mm=float(1e3 * np.mean(x)), joint_mrad=float(1e3 * np.sqrt(((o["q"][a:b] - o["u"][a:b]) ** 2).mean()))))
    return out


def job(a):
    ep, methods, level, S = a; b, dt = ep["body"], D.dt_of(ep["body"]); t0 = time.time()
    try: o, g, q = K.readings(ep, level)
    except AssertionError as e: return dict(ep, error=str(e)[:80])
    fell = int(g["fell"]) if "fell" in g else -1; r = dict(ep, level=level, onset=[e["tc"] * dt for e in ep["ev"]], end=ep["T"] * dt, fell=None if fell < 0 else fell * dt, task=task(ep, g, o), m={})
    st = K.Stream(b, q, ep["seed"]) if len(Q.Signals(q, 0, "grounded", dt)._d["q"]) > 31 / dt else None
    if st is None: return dict(r, early_fall=True)
    first = K.checks(st, K.frozen(b), Q.WARM, K.clf_of(b)); r["first"] = dict(score=first[0], end=first[1])
    for how in methods:
        log, use = K.live(st, how, ep["seed"], S, first); r["m"][how] = dict(log=log, upd=measure(ep, st, log, use, how) if ep["ev"] and len(use) > 1 else [])
        if how == methods[0] and not log:                 # no request: nothing to update, every method is the same
            for h in methods[1:]: r["m"][h] = dict(log=[], upd=[])
            break
    r["took"] = time.time() - t0; r["mb"] = __import__("resource").getrusage(0).ru_maxrss / 1e6; return r


def load(f):
    """Finished episodes, one record after another; a record cut off by a stop is ignored."""
    rows = []
    if os.path.exists(f):
        with open(f, "rb") as h:
            while True:
                try: rows.append(pickle.load(h))
                except (EOFError, pickle.UnpicklingError): break
    return rows


def run(jobs, tag, out):
    """Every finished episode is saved at once, and a restart skips the finished ones. Same seeds, so a rerun of an unfinished one gives the same episode."""
    from multiprocessing import get_context
    t0 = time.time(); rows = load(out); done = {(r["kind"], r["i"]) for r in rows}; jobs = sorted([j for j in jobs if (j[0]["kind"], j[0]["i"]) not in done], key=lambda j: j[0]["i"]); n = len(jobs); print(f"{tag}: {len(done)} done before, {n} to go", flush=True)
    with open(out + ".new", "wb") as f:
        for r in rows: pickle.dump(r, f)
    os.replace(out + ".new", out)
    with get_context("spawn").Pool(WK, maxtasksperchild=25) as p, open(out, "ab") as f:
        for k, r in enumerate(p.imap_unordered(job, jobs), 1):
            rows.append(r); pickle.dump(r, f); f.flush(); os.fsync(f.fileno())
            if k % 10 == 0 or k == n: print(f"{tag} {k} of {n}, {time.time() - t0:.0f} s", flush=True)
    bad = [r for r in rows if "error" in r]; print("errors:", len(bad), bad[:1], flush=True); return rows


SIZE = dict(g1=dict(single=120, seq=30, world=32, long=30), panda=dict(single=180, seq=30, world=30, long=30))      # test episodes: 30 per fault type
if __name__ == "__main__":
    if sys.argv[1] == "train":
        tag, b, kinds = sys.argv[2:5]; S = dict(K.SET, **json.loads(os.environ.get("SET3", "{}"))); J = []
        for x in kinds.split(","): k, r = x.split("="); lo, hi = map(int, r.split(":")); J += [(K.episode("train", b, k, i), os.environ.get("METHODS", "ABCD"), "moderate", S) for i in range(lo, hi)]
        run(J, f"{tag} {b}", os.path.join(K.OUT, f"train_{tag}_{b}.pkl")); print("DONE", flush=True)
    else:
        assert os.environ.get("ALLOW_TEST3") == "1", "test seeds are locked until the prereg is pushed"
        level, b = sys.argv[2:4]; z = {k: (v if level == "moderate" else {"single": v // 3, "seq": 0, "world": 0, "long": 0}[k]) for k, v in SIZE[b].items()}; W = json.load(open(os.path.join(K.RES, "choice.json")))["primary"]
        run([(K.episode("test", b, k, i), "ABCD" if level == "moderate" else W, level, K.SET) for k, n in z.items() for i in range(n)], f"test {level} {b}", os.path.join(K.OUT, f"test_{level}_{b}.pkl")); print("DONE", flush=True)

"""Was Rung 25's servo check right? SIMULATION ONLY. The same training episodes, harsh, Rung 25's method exactly as frozen.  python recheck.py BODY
  trick        Rung 25's check: the arm's usual motion, with the offset added to the recorded command
  trick_moving the same, but joints that never move keep their usual command
  true         the arm is really driven by a servo that reads the wrong sensor (offset and drift); its commands are its usual ones"""
import json, os, pickle, sys, time
import numpy as np
from proto import Q, R25, C, D, P, draw, HERE, TINY
V = ("trick", "trick_moving", "true")


def one(a):
    sp, st = a; b, dt = sp["body"], D.dt_of(sp["body"]); m, M, arm = pickle.load(open(R25.f_out(f"clf_{b}.pkl"), "rb")), C.load(b), D.body(b); out = {}
    e = draw(sp["seed"], arm.n, dt, sp["T"] + 5); still = np.array(M["sm"]["n"]["xs"])[:arm.n] < TINY; plan = type(arm).plan; o0, _ = Q.simulate(sp, st)
    arm.plan = lambda rng, T: (lambda U, h, sg: (U - e[:T], h, sg))(*plan(arm, rng, T))
    try: o1, _ = Q.simulate(sp, st)
    finally: arm.__dict__.pop("plan", None)
    for v in V:
        q, tr = Q.errors(o1 if v == "true" else o0, sp["seed"], "harsh", dt); assert np.allclose(tr["off"], e[0])
        q["u"] = q["u"] + (e[:len(q["u"])] if v == "true" else tr["off"] * (~still if v == "trick_moving" else 1))
        X, end, *_ = Q.method(b, M, Q.normal(b), q, sp["seed"]); out[v] = dict(end=np.array(end), score=P.score(m, np.array(X, np.float32).astype(float)))
    return dict({k: sp[k] for k in ("seed", "body", "cond", "i", "joint", "T")}, onset=sp["tc"] * dt, fell=None, **out)


if __name__ == "__main__":
    import score24
    from multiprocessing import get_context
    b = sys.argv[1]; t0 = time.time(); st = R25.strength(b); cut = pickle.load(open(R25.f_out(f"clf_{b}.pkl"), "rb"))["cut"]
    sp = [Q.spec("fit", b, c, i) for c in D.conds(b) if c != "load" for i in range(200, 210 if c == "healthy" else 205)] + [Q.spec("fit", b, "long", i) for i in range(200, 206)]
    with get_context("spawn").Pool(int(os.environ.get("WORKERS", "3"))) as p: rows = p.map(one, [(s, st) for s in sorted(sp, key=lambda s: -s["T"])], chunksize=1)
    P.PROFILES = list(V); s = score24.summary(b, rows, cut); res = {v: {k: s[v][k] for k in ("accuracy", "body", "world_right", "false", "long_false")} for v in V}
    json.dump(res, open(os.path.join(HERE, f"recheck_{b}.json"), "w"), indent=1, default=float); print(b, {v: list(x.values()) for v, x in res.items()}, f"{time.time() - t0:.0f} s", flush=True)

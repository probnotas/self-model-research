"""After the test, training seeds, no bar: which harsh error does the damage, and what if the servo also believes the wrong joint reading?  python extra25.py BODY
Servo version: a servo fed q + offset settles where a true command u - offset would. So the same episode is that robot with intended command u + offset."""
import json, os, pickle, sys, time
import numpy as np
import core25 as Q, run25 as R
from core25 import C, D, P
V = dict(none=[], offset=["enc"], drift=["drift"], imu_offsets=["gyro", "acc", "tilt"], delay=["delay"], imu_delay=["imu"], jitter=["jit"], all=None, all_servo=None)


def one(a):
    sp, st, cut = a; b, dt = sp["body"], D.dt_of(sp["body"]); M, m, out = C.load(b), pickle.load(open(R.f_out(f"clf_{b}.pkl"), "rb")), {}
    o, g = Q.simulate(sp, st); fell = int(g["fell"]) if "fell" in g else -1
    for v, only in V.items():
        if not D.is_leg(b) and v.startswith("imu"): continue
        q, tr = Q.errors(o, sp["seed"], "harsh", dt, only)
        if v == "all_servo": q["u"] = q["u"] + tr["off"]
        X, end, *_ = Q.method(b, M, Q.normal(b), q, sp["seed"]); out[v] = dict(X=np.array(X), end=np.array(end), score=P.score(m, np.array(X, np.float32).astype(float)) if len(X) else np.array([]))
    return dict({k: sp[k] for k in ("seed", "body", "cond", "i", "joint", "T")}, onset=sp["tc"] * dt, fell=None if fell < 0 else fell * dt, **out)


if __name__ == "__main__":
    import score24
    from multiprocessing import get_context
    b = sys.argv[1]; st = R.strength(b); t0 = time.time(); cut = pickle.load(open(R.f_out(f"clf_{b}.pkl"), "rb"))["cut"]
    sp = [Q.spec("fit", b, c, i) for c in D.conds(b) if c != "load" for i in range(200, 210 if c == "healthy" else 205)] + [Q.spec("fit", b, "long", i) for i in range(200, 206)]
    with get_context("spawn").Pool(int(os.environ.get("WORKERS", "3"))) as p: rows = p.map(one, [(s, st, cut) for s in sorted(sp, key=lambda s: -s["T"])], chunksize=1)
    vs = [v for v in V if v in rows[0]]; keep, P.PROFILES = P.PROFILES, vs; s = score24.summary(b, rows, cut); P.PROFILES = keep
    json.dump({v: {k: s[v][k] for k in ("accuracy", "body", "world_right", "false", "long_false", "long_hours")} for v in vs}, open(os.path.join(Q.RES, f"extra_{b}.json"), "w"), indent=1, default=float)
    print(b, {v: (s[v]["body"], s[v]["world_right"], s[v]["false"], s[v]["long_false"]) for v in vs}, f"{time.time() - t0:.0f} s", flush=True)

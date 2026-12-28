"""After the test, training seeds, no bar: why did the arms fail when the servo also believes the wrong joint reading?
A joint that never moves in training has (near) zero command spread, so the self-model divides by about 1e-6 and a tiny shift becomes thousands of sigmas.
python servo_check.py spread | python servo_check.py run BODY   (same 'all errors + servo' episodes as extra25.py; the only change: near-zero input spreads are set to 1)"""
import json, os, pickle, sys, time
import numpy as np
import core25 as Q, run25 as R
from core25 import C, D, P
TINY = 1e-4


def model(b):
    M = C.load(b); M = dict(M, sm=dict(M["sm"], n=dict(M["sm"]["n"]))); xs = np.array(M["sm"]["n"]["xs"], float); xs[xs < TINY] = 1.0; M["sm"]["n"]["xs"] = xs; return M


def one(a):
    sp, st = a; b, dt = sp["body"], D.dt_of(sp["body"]); m, M = pickle.load(open(R.f_out(f"clf_{b}.pkl"), "rb")), model(b)
    o, g = Q.simulate(sp, st); fell = int(g["fell"]) if "fell" in g else -1; out = {}
    for v in ("all", "all_servo"):
        q, tr = Q.errors(o, sp["seed"], "harsh", dt)
        if v == "all_servo": q["u"] = q["u"] + tr["off"]
        X, end, _, cal = Q.method(b, M, Q.normal(b), q, sp["seed"]); out[v] = dict(X=np.array(X), end=np.array(end), score=P.score(m, np.array(X, np.float32).astype(float)) if len(X) else np.array([]))
    return dict({k: sp[k] for k in ("seed", "body", "cond", "i", "joint", "T")}, onset=sp["tc"] * dt, fell=None if fell < 0 else fell * dt, **out)


if __name__ == "__main__":
    if sys.argv[1] == "spread":
        z = {}
        for b in D.BODIES:
            nj = D.body(b).n if not D.is_leg(b) else sum(len(g) for g in D.body(b).groups); xs = np.array(C.load(b)["sm"]["n"]["xs"]); u = xs[:len(C.load(b)["sm"]["n"]["ys"]) - (0 if not D.is_leg(b) else 9)]
            z[b] = dict(joints=len(u), joints_never_moved=int((u < TINY).sum()), inputs_near_zero=int((xs < TINY).sum()), smallest_command_spread=float(u.min())); print(b, z[b])
        json.dump(z, open(os.path.join(Q.RES, "servo_spread.json"), "w"), indent=1); sys.exit()
    import score24
    from multiprocessing import get_context
    b = sys.argv[2]; st = R.strength(b); t0 = time.time(); cut = pickle.load(open(R.f_out(f"clf_{b}.pkl"), "rb"))["cut"]
    sp = [Q.spec("fit", b, c, i) for c in D.conds(b) if c != "load" for i in range(200, 210 if c == "healthy" else 205)] + [Q.spec("fit", b, "long", i) for i in range(200, 206)]
    with get_context("spawn").Pool(int(os.environ.get("WORKERS", "3"))) as p: rows = p.map(one, [(s, st) for s in sorted(sp, key=lambda s: -s["T"])], chunksize=1)
    vs = ["all", "all_servo"]; P.PROFILES = vs; s = score24.summary(b, rows, cut)
    json.dump({v: {k: s[v][k] for k in ("accuracy", "body", "world_right", "false", "long_false", "long_hours")} for v in vs}, open(os.path.join(Q.RES, f"servo_{b}.json"), "w"), indent=1, default=float)
    print(b, {v: (round(s[v]["accuracy"], 3), s[v]["body"], s[v]["false"], s[v]["long_false"]) for v in vs}, f"{time.time() - t0:.0f} s", flush=True)

"""Rung 27 draft check. TRAINING SEEDS ONLY (7,620,000 range). Harsh errors. Rung 26's classifiers, cutoffs and normal ranges, NOTHING refit. SIMULATION ONLY.
python draft27.py TAG KIND=FROM:TO,... bodies...   (KIND core = every sudden and slow change type and normal)"""
import os, pickle, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
import numpy as np
import core27 as V
from core27 import D, K, P, Q
import run24, score26
FAULT, HOURS = os.environ.get("FAULT"), float(os.environ.get("HOURS", "0"))      # FAULT: creep runs use this fault instead of a weak joint. HOURS: length of the long30 runs
K.PROFS[:] = K.HARD; VS = ["track", "input"]


def one(a):
    sp, st = a; b, c, dt = sp["body"], sp["cond"], D.dt_of(sp["body"]); sp = dict(sp, T=int(HOURS * 3600 / dt)) if HOURS and c == "long30" else sp; M = K.load(b); fp = K.normal(b)["track"]; clf = pickle.load(open(os.path.join(K.OUT, f"clf_{b}.pkl"), "rb"))["track"]
    r = dict({k: sp[k] for k in ("seed", "body", "cond", "i", "joint", "T")}, onset=sp["tc"] * dt, fell_by={}, follow={}, drift={}, cut=clf["cut"])
    for p in K.profs(b, c):
        w, L = p.split("_"); E = K.error_path(sp["seed"], L, D.body(b).n, dt, sp["T"], c == "fast")
        try: o, g = K.simulate(dict(sp, cond=FAULT) if FAULT and c == "creep" else sp, st, None if w == "sep" else E)
        except AssertionError as e: return dict(sp, error=str(e)[:80])
        fell = int(g["fell"]) if "fell" in g else -1; r["fell_by"][p] = None if fell < 0 else fell * dt; q, _ = K.readings(o, sp, L)
        F, names, cal, S = V.method(b, M, {v: fp for v in VS}, q, sp["seed"]); r[p] = {}
        for v in VS: X = np.array(F[v][0], np.float32); r[p][v] = dict(X=X, end=np.array(F[v][1]), score=P.score(clf, X.astype(float)) if len(X) else np.array([]))
        if S is not None: r["follow"][p] = S[-1]; r["drift"][p] = (E[len(S) - 1] - E[0])
    return r


if __name__ == "__main__":
    from multiprocessing import get_context
    tag, kinds, B = sys.argv[1], sys.argv[2], sys.argv[3:]; t0 = time.time(); J = []
    for b in B:
        st = run24.strength(b)
        for x in kinds.split(","):
            c, r = x.split("="); lo, hi = map(int, r.split(":")); J += [(K.spec("dev", b, k, i), st) for k in (D.conds(b) if c == "core" else [c]) for i in range(lo, hi)]
    J.sort(key=lambda j: -j[0]["T"])
    with get_context("spawn").Pool(int(os.environ.get("WORKERS", "4"))) as p:
        rows = []
        for r in p.imap_unordered(one, J):
            rows.append(r)
            if len(rows) % 20 == 0: print(len(rows), "of", len(J), f"{time.time() - t0:.0f} s", flush=True)
    pickle.dump(rows, open(os.path.join(V.HERE, "out", f"draft_{tag}.pkl"), "wb")); bad = [r for r in rows if "error" in r]; print("errors:", len(bad), f"| {len(rows)} runs, {time.time() - t0:.0f} s | DONE", flush=True)

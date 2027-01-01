"""Reads cause30.py's output. TRAINING SEEDS ONLY, exploratory. SIMULATION ONLY."""
import glob, json, os, pickle, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
import numpy as np
from core26 import P, OUT, RES
rows = pickle.load(open(sys.argv[1], "rb")); W = ["full", "none", "hold", "output", "input"]; B = list(dict.fromkeys(r["body"] for r in rows)); res = {}
ask = lambda r, w, lo=0: (lambda u: (lambda k: None if k is None else float(r[w]["end"][u][k]))(P.ask(r[w]["score"][u] > r["cut"])))(r[w]["end"] > lo)
for w in W:
    t = [ask(r, w) for r in rows]; x = [a for a in t if a is not None]
    res[w] = dict(false=len(x), runs=len(t), per={b: sum(ask(r, w) is not None for r in rows if r["body"] == b) for b in B}, median_s=float(np.median(x)) if x else None,
                  after_15min=sum(ask(r, w, 910) is not None for r in rows), checks_body={m: float(np.mean(np.concatenate([(r[w]["score"] > r["cut"])[(r[w]["end"] > lo) & (r[w]["end"] <= lo + 600)] for r in rows]))) for m, lo in (("0-10", 0), ("10-20", 600), ("20-30", 1200))})
    print(w, res[w])
# drift of the worst joint in units of the self-model's own input spread, and the error left after following
mv = lambda r: ~r["still"]; z = np.array([np.max(np.abs(r["dr"] * 30 / r["xs"])[mv(r)]) for r in rows]); hit = np.array([ask(r, "full") is not None for r in rows])
print("input spread (mrad), per arm:", {b: np.round(1e3 * next(r["xs"] for r in rows if r["body"] == b), 1).tolist() for b in B}); print("still joints:", {b: np.flatnonzero(next(r["still"] for r in rows if r["body"] == b)).tolist() for b in B})
print("worst-joint drift at 30 min, in input spreads: asked", np.round(np.percentile(z[hit], [25, 50, 75]), 1), "quiet", np.round(np.percentile(z[~hit], [25, 50, 75]), 1))
mr = np.array([1e3 * np.abs(r["dr"] * 30).max() for r in rows]); print("worst-joint drift, mrad: asked", np.median(mr[hit]), "quiet", np.median(mr[~hit]))
lag = {}
for w in W:
    g = lambda r, k, lo, hi: np.median(np.abs(r[w][k][(r[w]["end"] > lo) & (r[w]["end"] <= hi)]), 0)[mv(r)] * 1e3
    lag[w] = {m: dict(mean_left=float(np.mean([g(r, "mu", lo, hi).mean() for r in rows])), wobble=float(np.mean([g(r, "sd", lo, hi).mean() for r in rows])), worst_wobble=float(np.mean([g(r, "sd", lo, hi).max() for r in rows]))) for m, lo, hi in (("first 2 min", 0, 150), ("last 5 min", 1500, 1800))}; print(w, lag[w])
# how much of the true drift the follower took up, per joint with a clear drift
gain = {w: [float(r[w]["follow"][-1][j] / (r["dr"][j] * 30)) for r in rows for j in np.flatnonzero(mv(r)) if abs(r["dr"][j] * 30) > .01] for w in ("full", "output", "input")}
print("share of the drift taken up by the follower:", {w: np.round(np.percentile(g, [5, 25, 50, 75, 95]), 2).tolist() for w, g in gain.items()})
# which features push the score up: last 5 min against first 2 min
names = rows[0]["names"]; push = []
for r in rows:
    m = pickle.load(open(os.path.join(OUT, f"clf_{r['body']}.pkl"), "rb"))["track"]; c = lambda w: (r[w]["X"][r[w]["end"] > 1500].mean(0) - r["none"]["X"][r["none"]["end"] > 1500].mean(0)) / np.array(m["sd"]) * np.array(m["b"])[:-1]; push.append(c("full"))
push = np.array(push); print("score pushed by, runs that asked:", sorted(zip(np.round(push[hit].mean(0), 2).tolist(), names), key=lambda x: -abs(x[0]))[:7]); print("  all runs:", sorted(zip(np.round(push.mean(0), 2).tolist(), names), key=lambda x: -abs(x[0]))[:7])
json.dump(dict(ways=res, left=lag, share_followed={w: np.percentile(g, [5, 25, 50, 75, 95]).tolist() for w, g in gain.items()}, worst_drift_in_input_spreads=dict(asked=float(np.median(z[hit])), quiet=float(np.median(z[~hit]))), same_as_method=[r["same"] for r in rows if "same" in r]), open(os.path.join(RES, "cause30.json"), "w"), indent=1)

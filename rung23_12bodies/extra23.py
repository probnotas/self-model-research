"""Rung 23, after the test, exploratory: event visibility by type, a naive "anything unusual = body" rule, velocity error."""
import json, os, pickle
import numpy as np
import data23 as D, pipe23 as P
o = {}
for b in D.BODIES:
    R = pickle.load(open(f"out/rows_test_{b}.pkl", "rb")); F = pickle.load(open(f"out/rows_fit_{b}.pkl", "rb")); S = json.load(open(f"results/test_{b}.json")); o[b] = {}
    for p in P.PROFILES:
        run3 = lambda r: max([min(x[0] for x in r["X"][i:i + 3]) for i in range(len(r["X"]) - 2)] or [-99])
        cut = np.quantile([run3(r) for r in F[p] if r["cond"] == "healthy"], 0.98)           # 2% wrong on normal training episodes
        hit = lambda c: np.mean([run3(r) > cut for r in R[p] if r["cond"] in c])
        pk = lambda r: max(x[0] for x in r["X"]) if r["X"] else -99
        q = np.percentile([pk(r) for r in R[p] if r["cond"] == "healthy" and r["X"]], 95)
        o[b][p] = dict(naive_accuracy=float((hit(D.bodyc(b)) + 1 - hit(D.worldc(b))) / 2), naive_world_called_body=float(hit(D.worldc(b))), naive_body=float(hit(D.bodyc(b))),
                       visible={c: int(sum(pk(r) > q for r in R[p] if r["cond"] == c)) for c in D.worldc(b)},
                       under3={c: int(sum(len(r["X"]) < 3 for r in R[p] if r["cond"] == c)) for c in D.conds(b)})
    if "velocity_rmse" in S: o[b]["vel"] = {p: {k: [round(float(x), 3) for x in np.sqrt(np.nanmean([np.square(v) for c, v in S["velocity_rmse"][p].items() if (c == "healthy") == (k == "normal")], 0))] for k in ("normal", "changed")} for p in P.PROFILES}
json.dump(o, open("results/extra_test.json", "w"), indent=1)
for b in o:
    for p in P.PROFILES: x = o[b][p]; print(f"{b:9s}{p:9s} naive {x['naive_accuracy']:.3f} world->body {x['naive_world_called_body']:.2f} body {x['naive_body']:.2f} visible {x['visible']} under3", {k: v for k, v in x["under3"].items() if v})
    if "vel" in o[b]: print("   vel rmse", o[b]["vel"])
s = json.load(open("results/summary_test.json"))["bodies"]
for p in P.PROFILES:
    for b in s: print(b, p, {c: (v["repair"], v["median_s"]) for c, v in s[b][p]["per"].items()})

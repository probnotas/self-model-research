"""Rung 25 verdicts, written before the test. SIMULATION ONLY.  python report25.py test|dev"""
import json, math, os, sys
import numpy as np
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
LEG, ARM = ["g1", "g1_carry", "h1", "go1", "anymal", "ant"], ["panda", "wx250s", "so100", "iiwa14", "sawyer", "ur5e"]
split = sys.argv[1]; S = {b: json.load(open(os.path.join(RES, f"{split}_{b}.json"))) for b in LEG + ARM}; LV = ("grounded", "moderate", "harsh"); E = 1e-9


def boot(B, W, n=10000):
    if not B or not W: return [None, None]
    r = np.random.default_rng(0); B, W = np.array(B), np.array(W)
    x = (B[r.integers(0, len(B), (n, len(B)))].mean(1) + W[r.integers(0, len(W), (n, len(W)))].mean(1)) / 2
    return [float(v) for v in np.percentile(x, [2.5, 97.5])]


out = dict(bodies={b: {p: dict({k: S[b][p][k] for k in ("accuracy", "accuracy_stage1_rule", "body", "world_right", "false", "rate", "long_false", "long_hours", "per")}, ci=boot(S[b][p]["body_ok"], S[b][p]["world_ok"]),
           stage2_method={k: S[b]["stage2_method"][p][k] for k in ("accuracy", "body", "world_right", "false")} if p != "grounded" else None, startup=S[b]["startup"][p], faulty_at_start=S[b]["faulty_at_start"][p]) for p in LV} for b in S})
G, M, H = ([out["bodies"][b][p] for b in S] for p in LV); A = lambda X, x: sum(v["accuracy"] >= x - E for v in X); lo = lambda X: min(v["accuracy"] for v in X)
hours, fl = sum(x["long_hours"] for x in M), sum(x["long_false"] for x in M); lim = 3 if hours >= 36 - 1e-6 else math.floor(hours / 12)
out["verdict"] = dict(H1=dict(bodies=A(M, .9), lowest=lo(M), passed=A(M, .9) >= 10 and lo(M) >= .8 - E), H2=dict(bodies=sum(x["rate"] <= .05 + E for x in M), highest=max(x["rate"] for x in M), passed=sum(x["rate"] <= .05 + E for x in M) >= 10),
                      H3=dict(bodies=A(H, .8), lowest=lo(H), passed=A(H, .8) >= 9), H4=dict(false=fl, hours=hours, limit=lim, grounded_false=sum(x["long_false"] for x in G), harsh_false=sum(x["long_false"] for x in H), passed=hours > 0 and fl <= lim),
                      H5=dict(bodies=A(G, .9), lowest=lo(G), passed=A(G, .9) >= 10 and lo(G) >= .8 - E))
json.dump(out, open(os.path.join(RES, f"summary_{split}.json"), "w"), indent=1)
for h, v in out["verdict"].items(): print(h, json.dumps(v))
pc = lambda x: "-" if x is None else f"{100 * x:.1f}"
for p in LV:
    print("\n" + p)
    for b in S:
        x = out["bodies"][b][p]; o = x["stage2_method"]
        print(f"| {b} | {pc(x['accuracy'])} ({pc(x['ci'][0])} to {pc(x['ci'][1])}) | body {x['body']} | world {x['world_right']} | false {x['false']} | long {x['long_false']} in {x['long_hours']:.2f} h | faulty at start {x['faulty_at_start']} | " + (f"Stage 2 method {pc(o['accuracy'])}, false {o['false']}" if o else ""))
        print("    " + ", ".join(f"{c} {v['repair']}/{v['counted']}" + (f"+{v['early']}early" if v["early"] else "") + (f" fell{v['falls']}" if v["falls"] else "") + (f" {v['median_s']:.0f}s" if v["median_s"] else "") for c, v in x["per"].items()))

"""Rung 24 verdicts, written before the test. SIMULATION ONLY.  python report24.py test|dev"""
import json, math, os, sys
import numpy as np
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
LEG, ARM = ["g1", "g1_carry", "h1", "go1", "anymal", "ant"], ["panda", "wx250s", "so100", "iiwa14", "sawyer", "ur5e"]
J = lambda n: json.load(open(os.path.join(RES, n)))
split = sys.argv[1]; S = {b: J(f"{split}_{b}.json") for b in LEG + ARM}


def boot(B, W, n=10000):
    r = np.random.default_rng(0); B, W = np.array(B), np.array(W)
    x = (B[r.integers(0, len(B), (n, len(B)))].mean(1) + W[r.integers(0, len(W), (n, len(W)))].mean(1)) / 2
    return [float(v) for v in np.percentile(x, [2.5, 97.5])]


def wilson(k, n, z=1.96):
    if not n: return [None, None]
    p = k / n; c = (p + z * z / 2 / n) / (1 + z * z / n); h = z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n); return [c - h, c + h]


out = dict(bodies={})
for b in S:
    o = {}
    for p in ("grounded", "stress"):
        s = S[b][p]; o[p] = dict(accuracy=s["accuracy"], ci=boot(s["body_ok"], s["world_ok"]), accuracy_stage1_rule=s["accuracy_stage1_rule"], body=s["body"], world_right=s["world_right"], false=s["false"], rate=s["rate"],
                                 false_ci=wilson(*s["false"]), long_false=s["long_false"], long_hours=s["long_hours"], noticed=s["noticed"], naive=s["naive_accuracy"], few_world=s["world_right"][1] < 30,
                                 stage1_classifier=S[b]["stage1_classifier"][p]["accuracy"], per=s["per"])
    out["bodies"][b] = o
G, T = ([out["bodies"][b][p] for b in S] for p in ("grounded", "stress")); E = 1e-9
a = [x["accuracy"] for x in G]; h1 = sum(x >= .9 - E for x in a); h2 = sum(x["rate"] <= .05 + E for x in G); h3 = sum(x["accuracy"] >= .8 - E for x in T)
hours, fl = sum(x["long_hours"] for x in G), sum(x["long_false"] for x in G); lim = 3 if hours >= 36 - 1e-6 else math.floor(hours / 12)
arms = [b for b in ARM if J(f"size_{b}.json")["noticeable"]]; ob = {b: (S[b]["grounded"]["per"]["obstacle"]["repair"] + S[b]["grounded"]["per"]["obstacle"]["early"], S[b]["grounded"]["per"]["obstacle"]["counted"]) for b in arms}
k, n = sum(v[0] for v in ob.values()), sum(v[1] for v in ob.values())
out["verdict"] = dict(H1=dict(bodies=h1, lowest=min(a), passed=h1 >= 10 and min(a) >= .8 - E), H2=dict(bodies=h2, passed=h2 >= 10), H3=dict(bodies=h3, lowest=min(x["accuracy"] for x in T), passed=h3 >= 9),
                      H4=dict(false=fl, hours=hours, limit=lim, stress_false=sum(x["long_false"] for x in T), passed=fl <= lim), H5=dict(per_arm=ob, total=[k, n], passed=bool(n) and k <= .1 * n + E and all(v[0] <= .2 * v[1] + E for v in ob.values())))
json.dump(out, open(os.path.join(RES, f"summary_{split}.json"), "w"), indent=1)
pc = lambda x: "-" if x is None else f"{100 * x:.1f}"
for h, v in out["verdict"].items(): print(h, json.dumps(v))
for p in ("grounded", "stress"):
    print("\n" + p)
    for b in S:
        x = out["bodies"][b][p]
        print(f"| {b} | {pc(x['accuracy'])} ({pc(x['ci'][0])} to {pc(x['ci'][1])}) | S1 rule {pc(x['accuracy_stage1_rule'])} | body {x['body']} | world {x['world_right']} | false {x['false']} | long {x['long_false']} in {x['long_hours']:.2f} h | noticed w {x['noticed']['world']} n {x['noticed']['normal']} | naive {pc(x['naive'])} | S1 clf {pc(x['stage1_classifier'])}")
        print("    " + ", ".join(f"{c} {v['repair']}/{v['counted']}" + (f"+{v['early']}early" if v["early"] else "") + (f" fell{v['falls']}" if v["falls"] else "") + (f" {v['median_s']:.0f}s" if v["median_s"] else "") for c, v in x["per"].items()))

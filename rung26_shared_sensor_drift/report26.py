"""Rung 26 verdicts, written before the test. SIMULATION ONLY.  python report26.py test|dev [bodies...]"""
import json, os, sys
import numpy as np
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"); E = 1e-9
LEG, ARM = ["g1", "g1_carry", "h1", "go1", "anymal", "ant"], ["panda", "wx250s", "so100", "iiwa14", "sawyer", "ur5e"]
split = sys.argv[1]; B = sys.argv[2:] or LEG + ARM; S = {b: json.load(open(os.path.join(RES, f"{split}_{b}.json"))) for b in B}
arms = [b for b in B if b in ARM]; share = [b for b in B if b != "ant"]


def boot(x, y, n=10000):
    if not x or not y: return [None, None]
    r = np.random.default_rng(0); x, y = np.array(x), np.array(y)
    return [float(v) for v in np.percentile((x[r.integers(0, len(x), (n, len(x)))].mean(1) + y[r.integers(0, len(y), (n, len(y)))].mean(1)) / 2, [2.5, 97.5])]


def verdict(v):
    a = lambda bs, p: [S[b][v][p]["accuracy"] for b in bs]; rt = lambda bs, p: [S[b][v][p]["rate"] for b in bs]
    lf = sum(S[b][v]["sep_harsh"]["long_false"] for b in arms); ln = sum(S[b][v]["sep_harsh"]["per"]["long"]["n"] for b in arms); cr = [S[b][v]["sep_harsh"]["special"]["creep"] for b in arms]
    c, n = sum(x["caught"] for x in cr), sum(x["n"] for x in cr); A, H = a(B, "sep_harsh"), a(share, "sh_harsh"); F, G = rt(B, "sep_harsh"), rt(share, "sh_harsh")
    k = lambda X, x: sum(z >= x - E for z in X); q = lambda X: sum(z <= .05 + E for z in X)
    return dict(H1=dict(false=lf, runs=ln, limit=10 * ln / 108, passed=lf <= 10 * ln / 108 + E), H2=dict(bodies=k(A, .9), of=len(A), lowest=min(A), passed=k(A, .9) >= 10 and min(A) >= .8 - E),
                H3=dict(caught=c, runs=n, passed=c >= .8 * n - E), H4=dict(bodies=k(H, .9), of=len(H), lowest=min(H), passed=k(H, .9) >= 9 and min(H) >= .8 - E),
                H5=dict(separate=q(F), highest_separate=max(F), shared=q(G), highest_shared=max(G), passed=q(F) >= 10 and q(G) >= 9))


out = dict(verdict=verdict("track"), without_following=verdict("fixed"), bodies={b: {v: {p: dict({k: x[k] for k in ("accuracy", "body", "world_right", "false", "rate", "long_false", "long_hours", "per", "special")}, ci=boot(x["body_ok"], x["world_ok"])) for p, x in S[b][v].items()} for v in ("track", "fixed", "old")} for b in B})
json.dump(out, open(os.path.join(RES, f"summary_{split}.json"), "w"), indent=1)
for t in ("verdict", "without_following"):
    print(t); [print("  ", h, json.dumps(x)) for h, x in out[t].items()]
if split == "dev":
    x = out["verdict"]; print("STOP RULE: bodies under 90% separate harsh:", len(B) - x["H2"]["bodies"], "(stop if more than 3) | arms' slow faults missed:", x["H3"]["runs"] - x["H3"]["caught"], "of", x["H3"]["runs"], "(stop if more than 20%)")
pc = lambda x: "-" if x is None else f"{100 * x:.1f}"
for v in ("track", "fixed", "old"):
    for p in ("sep_harsh", "sh_harsh", "sep_moderate", "sh_moderate", "sep_grounded"):
        T = [(b, out["bodies"][b][v][p]) for b in B if p in out["bodies"][b][v]]
        if T: print(f"\n{v} {p}")
        for b, x in T: print(f"| {b} | {pc(x['accuracy'])} ({pc(x['ci'][0])} to {pc(x['ci'][1])}) | body {x['body']} | world {x['world_right']} | false {x['false']} | long {x['long_false']} in {x['long_hours']:.1f} h | {x['special']}")

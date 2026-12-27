"""Rung 23: score H1-H3 and write the tables. Written before the test ran.  python report23.py test|dev"""
import json, math, os, pickle, sys
import numpy as np
import data23 as D
import pipe23 as P

split = sys.argv[1]
J = lambda f: json.load(open(os.path.join(D.RES, f)))
bodies = [b for b in D.BODIES if os.path.exists(os.path.join(D.RES, f"{split}_{b}.json"))]
rng = np.random.default_rng(23)


def boot(b, w, n=10000):
    b, w = np.array(b, float), np.array(w, float)
    x = (rng.binomial(len(b), b.mean(), n) / len(b) + 1 - rng.binomial(len(w), w.mean(), n) / len(w)) / 2       # resampling 0/1 episodes
    return np.percentile(x, [2.5, 97.5]).tolist()


def auc(p, n):
    p, n = np.array(p), np.array(n); return float(np.mean((p[:, None] > n) + 0.5 * (p[:, None] == n)))


out = dict(split=split, bodies={})
for b in bodies:
    R, S, o = pickle.load(open(os.path.join(D.OUT, f"rows_{split}_{b}.pkl"), "rb")), J(f"{split}_{b}.json"), {}
    for p in P.PROFILES:
        s, rows = S[p], R[p]; hit = lambda r: r["ask"] is not None
        B, W, N = ([r for r in rows if r["cond"] in c] for c in (D.bodyc(b), D.worldc(b), ["healthy"]))
        peak = lambda r: max(x[0] for x in r["X"]) if r["X"] else None
        q = np.percentile([peak(r) for r in N if r["X"]], 95)
        vis = [r for r in W if r["X"] and peak(r) > q]
        dB, dW = [r for r in B if len(r["X"]) >= 3], [r for r in W if len(r["X"]) >= 3]
        t = [10 + 5 * r["ask"] for r in B if hit(r)]
        k3 = lambda r: max(min(r["score"][i:i + 3]) for i in range(len(r["score"]) - 2))
        o[p] = dict(accuracy=s["accuracy"], ci=boot([hit(r) for r in B], [hit(r) for r in W]), plain=s["accuracy_plain"], body=s["body"], world=s["world"], normal=s["normal"],
                    false_repairs=s["false_repairs"], false_n=[s["world"][0] + s["normal"][0], s["world"][1] + s["normal"][1]],
                    load=[s["per"]["load"]["repair"], s["per"]["load"]["n"]] if "load" in s["per"] else None,
                    visible_world=[len(vis), len(W)], visible_called_body=sum(map(hit, vis)),
                    decided_accuracy=float((np.mean([hit(r) for r in dB]) + 1 - np.mean([hit(r) for r in dW])) / 2) if dB and dW else None,
                    decided_n=[len(dB), len(dW)], median_s=float(np.median(t)) if t else None, auroc=auc([k3(r) for r in dB], [k3(r) for r in dW + [r for r in N if len(r["X"]) >= 3]]), per=s["per"])
    if "velocity_rmse" in S: o["velocity_rmse"] = S["velocity_rmse"]
    a = os.path.join(D.RES, f"accept_{b}.json"); o["policy_falls"] = [J(f"accept_{b}.json")["falls"], 128] if os.path.exists(a) else None
    out["bodies"][b] = o

n = len(bodies); need = lambda k: math.ceil(k * n / 12 - 1e-9)
g, st = ([out["bodies"][b][p] for b in bodies] for p in P.PROFILES)
h1a, h1b = sum(x["accuracy"] >= 0.9 - 1e-9 for x in g), sum(x["accuracy"] < 0.8 - 1e-9 for x in g)
h2, h3 = sum(x["false_repairs"] <= 0.05 + 1e-9 for x in g), sum(x["accuracy"] >= 0.8 - 1e-9 for x in st)
out["hypotheses"] = dict(H1=dict(at_90=h1a, below_80=h1b, need=need(10), of=n, passed=h1a >= need(10) and h1b == 0), H2=dict(at_or_under_5=h2, need=need(10), of=n, passed=h2 >= need(10)),
                         H3=dict(at_80=h3, need=need(9), of=n, passed=h3 >= need(9)))
for t, f in (("legged", D.is_leg), ("arm", lambda b: not D.is_leg(b))):
    out[t] = {p: dict(mean_accuracy=float(np.mean([out["bodies"][b][p]["accuracy"] for b in bodies if f(b)])), mean_false=float(np.mean([out["bodies"][b][p]["false_repairs"] for b in bodies if f(b)]))) for p in P.PROFILES}

# exploratory: one shared classifier per body type, trained on every body's training episodes together, cutoff chosen the same way
import run23
out["shared"] = {}
for t, f in (("legged", D.is_leg), ("arm", lambda b: not D.is_leg(b))):
    bs = [b for b in bodies if f(b) and os.path.exists(os.path.join(D.OUT, f"rows_fit_{b}.pkl"))]
    if len(bs) < 2: continue
    allr = {p: [r for b in bs for r in pickle.load(open(os.path.join(D.OUT, f"rows_fit_{b}.pkl"), "rb"))[p]] for p in P.PROFILES}
    m, _ = run23.fit_classifier(bs[0], allr); out["shared"][t] = {}
    for b in bs:
        R = pickle.load(open(os.path.join(D.OUT, f"rows_{split}_{b}.pkl"), "rb")); out["shared"][t][b] = {}
        for p in P.PROFILES:
            for r in R[p]: r["ask"] = P.ask(P.score(m, np.array(r["X"])) > m["cut"]) if r["X"] else None
            s = run23.summary(b, R[p]); out["shared"][t][b][p] = [s["accuracy"], s["false_repairs"]]
json.dump(out, open(os.path.join(D.RES, f"summary_{split}.json"), "w"), indent=1)

pc = lambda x: f"{100 * x:.1f}%"
print("| Body | Grounded accuracy (95% CI) | False repairs | Stress accuracy (95% CI) | False repairs |\n|---|---|---|---|---|")
for b in bodies:
    x = out["bodies"][b]; print(f"| {b} | " + " | ".join(f"{pc(x[p]['accuracy'])} ({pc(x[p]['ci'][0])} to {pc(x[p]['ci'][1])}) | {x[p]['false_n'][0]}/{x[p]['false_n'][1]} = {pc(x[p]['false_repairs'])}" for p in P.PROFILES) + " |")
print(json.dumps(out["hypotheses"]), json.dumps(out.get("legged")), json.dumps(out.get("arm")))
for b in bodies:
    for p in P.PROFILES:
        x = out["bodies"][b][p]
        print(f"{b:9s}{p:9s} plain {pc(x['plain'])} body {x['body']} world {x['world']} normal {x['normal']} load {x['load']} visible {x['visible_world']} of those called body {x['visible_called_body']} decided {x['decided_accuracy'] and pc(x['decided_accuracy'])} {x['decided_n']} median {x['median_s']} auroc {x['auroc']:.3f}")
print("shared", json.dumps(out["shared"]))

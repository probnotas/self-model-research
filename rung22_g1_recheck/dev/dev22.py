"""Rung 22 development analysis on Rung 21's test walks (already spent, so development data now). SIMULATION ONLY.
series.py first writes the self-model errors along each walk (ser_*.npz, not kept in the repo); this compares re-check rules.
    python dev22.py <folder with ser_*.npz>"""
import json, math, os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); Q = os.path.join(H, "..", ".."); S = sys.argv[1]
M = json.load(open(f"{Q}/rung20_g1_end_to_end/results/train20.json"))["arms"]["B"]
ref = json.load(open(f"{Q}/rung18b_g1_gated/results/refs.json"))["long"]
BODY = ["weak", "damp", "weak_g", "damp_g", "weak_s", "damp_s"]; WORLD = ["fric_local", "fric_global", "force_local", "fric_global_s"]
LONG = {"healthy", "weak_s", "damp_s", "fric_global_s"}

def logit(leg, acc):
    r = np.log(leg.mean(0) / np.array(ref["legB0"])); a = acc - np.array(ref["acc_mean"]); m = a.mean(0)
    f = np.array([np.abs(r).max() / np.abs(r).sum(), abs(r[0] - r[1]), np.log(np.linalg.norm(m)),
                  np.linalg.norm(m) / np.linalg.norm(a, axis=-1).mean()])
    return float(((f - M["mean"]) / M["scale"]) @ np.array(M["coef"]) + M["intercept"])

def load(p):
    rows, out = json.load(open(f"{Q}/rung21_g1_grounded/results/rows_{p}_C.json")), []
    for k in ("short", "long"):
        z = np.load(f"{S}/ser_{p}_{k}.npz"); leg, acc, fell = z["leg"], z["acc"], z["fell"]
        for i, r in enumerate([r for r in rows if (r["cond"] in LONG) == (k == "long")]):
            fa = np.flatnonzero(fell[i]); end = int(fa[0]) if len(fa) else fell.shape[1]
            last = min(end - 500, r["tc"] + (7500 if k == "long" else 3500))        # windows start by the trigger deadline
            seq = [logit(leg[i, t:t + 500], acc[i, t:t + 500]) for t in range(r["trigger"], last + 1, 250)] if r["trigger"] >= 0 else []
            out.append(dict(r, seq=seq))
    return out

def ask(seq, K, thr=0.0):
    """Index of the check at which a repair is requested (K body verdicts in a row), or None."""
    run = 0
    for j, l in enumerate(seq):
        run = run + 1 if l > thr else 0
        if run >= K: return j
    return None

out = {}
for p in ("grounded", "stress"):
    d = load(p); s1 = [(r["logit"], r["seq"][0]) for r in d if r["logit"] is not None and r["seq"]]
    out[p] = dict(check=dict(n=len(s1), n_pod=sum(r["logit"] is not None for r in d), sign_flips=sum((a > 0) != (b > 0) for a, b in s1), max_diff=max(abs(a - b) for a, b in s1)))
    single = {r["seed"]: bool(r["seq"]) and r["seq"][0] > 0 for r in d}
    for name, K, thr in [("single", 0, 0), ("K1", 1, 0), ("K2", 2, 0), ("K3", 3, 0), ("K4", 4, 0), ("K6", 6, 0), ("K3_thr1", 3, 1)]:
        a = {r["seed"]: ((0 if single[r["seed"]] else None) if name == "single" else ask(r["seq"], K, thr)) for r in d}
        n = lambda cs: sum(a[r["seed"]] is not None for r in d if r["cond"] in cs)
        med = {}
        for c in BODY:
            v = float(np.median([np.inf if a[r["seed"]] is None else (r["trigger"] - r["tc"]) * .02 + 10 + 5 * a[r["seed"]] for r in d if r["cond"] == c])); med[c] = v if np.isfinite(v) else None
        b = sum(a[r["seed"]] is not None and not single[r["seed"]] for r in d if r["cond"] in BODY)
        c = sum(a[r["seed"]] is None and single[r["seed"]] for r in d if r["cond"] in BODY); m = b + c
        out[p][name] = dict(body=n(BODY), world=n(WORLD), normal=n(["healthy"]), accuracy=n(BODY) + 120 - n(WORLD), by={q: n([q]) for q in BODY + WORLD}, median_s=med,
                            vs_single=[b, c, min(1.0, 2 * sum(math.comb(m, i) for i in range(min(b, c) + 1)) / 2 ** m) if m else 1.0])
        x = out[p][name]; print(p, name, x["body"], x["world"], x["normal"], x["accuracy"], x["by"], {k: v and round(v) for k, v in med.items()}, x["vs_single"])
    print(p, out[p]["check"])
    out[p]["worst_normal_logit"] = max([l for r in d if r["cond"] == "healthy" for l in r["seq"]], default=None); print("worst normal-walk logit", out[p]["worst_normal_logit"], "windows", sum(len(r["seq"]) for r in d if r["cond"] == "healthy"))
json.dump(out, open(os.path.join(H, "dev22.json"), "w"), indent=1)

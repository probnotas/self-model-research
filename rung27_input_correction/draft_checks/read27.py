"""Reads draft27.py's output. TRAINING SEEDS ONLY, nothing refit. SIMULATION ONLY.   python read27.py TAG..."""
import json, os, pickle, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
import numpy as np
import core27 as V
from core27 import D, K, P, Q
import score26, score24
K.PROFS[:] = K.HARD
for tag in sys.argv[1:]:
    rows = [r for r in pickle.load(open(os.path.join(V.HERE, "out", f"draft_{tag}.pkl"), "rb")) if "error" not in r]; B = [b for b in D.BODIES if any(r["body"] == b for r in rows)]; out = {}
    print("==", tag, len(rows), "runs")
    for p in K.HARD:
        for v in ("track", "input"):
            tot, per = {}, {}
            for b in B:
                if p not in K.profs(b): continue
                R = [r for r in rows if r["body"] == b]; cut = R[0]["cut"]; S = score26.special(b, R, p, v, cut)
                for c, x in S.items():
                    z = tot.setdefault(c, {}); k = "false" if "false" in x else "caught"; per.setdefault(c, {})[b] = f"{x[k]}/{x['n']}"
                    for m in (k, "n", "early", "fell"): z[m] = z.get(m, 0) + x.get(m, 0)
                if any(r["cond"] not in score26.SPECIAL for r in R):
                    s = score26.core(b, R, p, v, cut); z = tot.setdefault("core", {}); per.setdefault("core", {})[b] = [s["accuracy"], str(s["body"]), str(s["false"])]
                    for c, x in s["per"].items(): q = z.setdefault(c, [0, 0]); q[0] += x["repair"]; q[1] += x["counted"]
            out[f"{p}/{v}"] = dict(total=tot, per=per); print(f"{p}/{v}", tot); print("     ", per)
    x = [(f, d) for r in rows if r["cond"] == "long30" for p in r["follow"] if p == "sep_harsh" for f, d in zip(r["follow"][p], r["drift"][p]) if abs(d) > .01]
    if x: g = np.array([f / d for f, d in x]); out["share_followed"] = np.percentile(g, [5, 25, 50, 75, 95]).tolist(); print("share of the drift taken up, separate:", np.round(out["share_followed"], 2).tolist(), len(g))
    json.dump(out, open(os.path.join(V.HERE, "results", f"draft_{tag}.json"), "w"), indent=1, default=float)

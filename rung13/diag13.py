"""Rung 13 exploratory diagnostic (NOT preregistered; run after the decision). SIMULATION ONLY.
For weak-motor and joint-change episodes: the response of the faulted joint itself (own group, own joint),
as log(|H_joint| / healthy-reference geometric mean of |H_joint|), at the 2 s and 5 s probes, next to the
spread of the same quantity on the healthy reference. Says whether the fault moves its own joint's response
by more than the healthy run-to-run spread."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import probe13 as P
out = {}
for body in P.BODIES:
    d = dict(np.load(os.path.join(P.bdir(body), "probes.npz")))
    G = P.groups(body)
    H, valid, split, cond, act = d["H"], d["valid"], d["split"], d["cond"], d["actuator"]
    ref = split == "ref"
    res = {}
    for c in ("weak", "joint"):
        vals, refsd = [], []
        for i in np.where((split == "test") & (cond == c))[0]:
            g = next(k for k, gg in enumerate(G) if act[i] in gg); j = G[g].index(int(act[i]))
            r = np.abs(H[ref][:, :, g, j])[valid[ref][:, :, g]]
            lr = np.log(np.maximum(r, 1e-9)); m, s = lr.mean(), lr.std()
            v = np.abs(H[i, 1:3, g, j])[valid[i, 1:3, g]]
            if len(v):
                vals.append(float(np.mean((np.log(np.maximum(v, 1e-9)) - m) / s)))
                refsd.append(float(s))
        res[c] = dict(n=len(vals), median_z_own_joint=float(np.median(vals)), share_z_below_minus2=float(np.mean(np.array(vals) < -2)),
                      median_ref_sd_log_gain_own_joint=float(np.median(refsd)))
    out[body] = res
    print(body, res)
json.dump(out, open(os.path.join(P.OUT, "diag_own_joint.json"), "w"), indent=1)

"""Phase 6 sanity check on the matched set's healthy twins (local; simulation only).

The preregistered check compares stream M horizon-1 wrist errors with the Phase 4 measured run on the unmatched
set. The run was stopped after the matched set (pod time), so the check is done instead on the 20 healthy twins
of the matched set. They are byte-identical to the Phase 4 twins (same wrist and left MP4 files, same h5 arrays;
verified by md5 and max abs diff 0 on 2026-12-08), so their windows are the same model inputs as in Phase 4.
Same rule: mean |diff| of means <= 0.001; max per-window diff reported.
Writes results/phase6/phase6_sanity.json.
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")
J = json.load(open(os.path.join(R, "phase6", "phase6_matched.json")))
p4 = np.load(os.path.join(R, "sim_events_state_delta", "phase1_22m_150k.npz"))
p4e = {e["i"]: e for e in json.load(open(os.path.join(R, "sim_events_state_delta", "phase1_22m_150k_episodes.json")))}
v4 = p4e[int(p4["episode"][0])]["views"].index("wrist")
ref = {(p4e[int(e)]["path"], int(s)): float(p4["err"][n, 0, v4])
       for n, (e, s) in enumerate(zip(p4["episode"], p4["window_start"]))}
pairs = []
for ep in J["episodes"]:
    if ep["condition"] != "none":
        continue
    w = ep["views"].index("wrist")
    for k, o in enumerate(ep["offsets"]):
        s = ep["onset_step"] + o - 6
        if (ep["path"], s) in ref:
            pairs.append((ref[(ep["path"], s)], ep["err_M"][k][w]))
r4, r6 = np.array(pairs).T
san = {"note": "on the 20 matched-set healthy twins (byte-identical to Phase 4 twins), not the unmatched set",
       "n_windows_compared": len(pairs), "mean_phase4": float(r4.mean()), "mean_phase6": float(r6.mean()),
       "abs_diff_of_means": float(abs(r4.mean() - r6.mean())),
       "max_abs_diff_per_window": float(np.abs(r4 - r6).max()),
       "phase4_gpu": "RTX 4090", "phase6_gpu": "A40"}
san["pass"] = bool(san["abs_diff_of_means"] <= 0.001 and len(pairs) > 0)
json.dump(san, open(os.path.join(R, "phase6", "phase6_sanity.json"), "w"), indent=1)
print(json.dumps(san, indent=1))

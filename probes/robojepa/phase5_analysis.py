"""Phase 5 analysis (local, no GPU): statistics, decision and the key figure for the action-flip test.

Implements the preregistration in phase5_action_flip.py's header, unchanged:
  * per episode first (mean over its windows), then across episodes; ratios are ratios of across-episode means;
  * paired bootstrap over episodes, 10,000 resamples, seed 0, 95% percentile CIs;
  * action benefit (C) = mean(err_C - err_A) / mean(copy - err_A), err_C = mean of the 3 draws;
  * sensitivity_X = mean dist(X, A) / mean err_A;
  * decisions: arm use if benefit_C at k = 1, wrist, >= 0.25 with CI excluding 0; gripper use if on grasp windows
    err_B - err_A at k* (wrist) > 0 with CI excluding 0; otherwise "weak or no action use".
Reads results/phase5/{phase5_22m_150k.npz, phase5_gripper_windows.json, phase5_summary.json}.
Writes results/phase5_numbers.json and figs/p5_action_flip.png.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES, FIGS = os.path.join(HERE, "results"), os.path.join(HERE, "figs")
D5 = os.environ.get("P5_DIR", os.path.join(RES, "phase5"))
NB = 10_000
SEC = 0.8

d = np.load(os.path.join(D5, "phase5_22m_150k.npz"))
summ = json.load(open(os.path.join(D5, "phase5_summary.json")))
brows = json.load(open(os.path.join(D5, "phase5_gripper_windows.json")))
views = summ["views"]
VN = {"left": "external", "wrist": "wrist"}
ep = d["episode"]
eps = np.unique(ep)
H = d["errA"].shape[1]
err = {"A": d["errA"], "C": d["errC"].mean(1), "D": d["errD"], "E": d["errE"]}
dist = {"C": d["distC"].mean(1), "D": d["distD"], "E": d["distE"]}
copy = d["copy"]


def per_ep(x):
    """[N, ...] window values -> [n_eps, ...] episode means."""
    return np.stack([x[ep == e].mean(0) for e in eps])


rng = np.random.default_rng(0)
BOOT = rng.integers(0, len(eps), size=(NB, len(eps)))


def ci(stat, *arrs):
    """stat(*episode-level arrays) with bootstrap CI over episodes (same resample indices for every quantity)."""
    point = stat(*arrs)
    bs = np.array([stat(*[a[b] for a in arrs]) for b in BOOT])
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    return point, lo, hi


def fmt(p, lo, hi, nd=4):
    return [round(float(p), nd), round(float(lo), nd), round(float(hi), nd)]


EA, EC, ED, EE, CP = (per_ep(err["A"]), per_ep(err["C"]), per_ep(err["D"]), per_ep(err["E"]), per_ep(copy))
DC, DD, DE = per_ep(dist["C"]), per_ep(dist["D"]), per_ep(dist["E"])
mean = lambda x: x.mean(0)  # noqa: E731

numbers = {"n_episodes": int(len(eps)), "n_windows": int(len(ep)), "views": views, "by_view": {}}
for v, vn in enumerate(views):
    out = {"horizon_s": [round(SEC * k, 1) for k in range(1, H + 1)]}
    for name, X in (("A", EA), ("C", EC), ("D", ED), ("E", EE), ("copy", CP)):
        p, lo, hi = ci(mean, X[:, :, v])
        out[f"err_{name}"] = [fmt(*z) for z in zip(p, lo, hi)]
    for name, X in (("C", EC), ("D", ED), ("E", EE)):
        p, lo, hi = ci(lambda x, a: x.mean(0) - a.mean(0), X[:, :, v], EA[:, :, v])
        out[f"err_{name}_minus_A"] = [fmt(*z) for z in zip(p, lo, hi)]
    for name, X in (("C", DC), ("D", DD), ("E", DE)):
        p, lo, hi = ci(lambda x, a: x.mean(0) / a.mean(0), X[:, :, v], EA[:, :, v])
        out[f"sensitivity_{name}"] = [fmt(*z, nd=3) for z in zip(p, lo, hi)]
    p, lo, hi = ci(lambda c, a, cp: (c.mean(0) - a.mean(0)) / (cp.mean(0) - a.mean(0)), EC[:, :, v], EA[:, :, v],
                   CP[:, :, v])
    out["action_benefit_C"] = [fmt(*z, nd=3) for z in zip(p, lo, hi)]
    for name in ("D", "E"):
        X = {"D": ED, "E": EE}[name]
        p, lo, hi = ci(lambda c, a, cp: (c.mean(0) - a.mean(0)) / (cp.mean(0) - a.mean(0)), X[:, :, v], EA[:, :, v],
                       CP[:, :, v])
        out[f"action_benefit_{name}_same_formula"] = [fmt(*z, nd=3) for z in zip(p, lo, hi)]
    out["frac_windows_A_beats_C"] = [round(float(x), 3) for x in (err["A"][:, :, v] < err["C"][:, :, v]).mean(0)]
    out["frac_windows_A_beats_C_each_draw"] = [round(float(x), 3) for x in
                                               (err["A"][:, None, :, v] < d["errC"][:, :, :, v]).mean((0, 1))]
    numbers["by_view"][vn] = out

# ---- gripper flip (B): per (window, event) rows, at k* = horizon whose target is frame tau0
gb = {}
for kind in ("grasp", "release"):
    rows = [r for r in brows if r["kind"] == kind]
    res = {"n_event_windows": len(rows), "n_events": len({(r["i"], r["tau0"]) for r in rows}),
           "n_episodes": len({r["i"] for r in rows})}
    if rows:
        e_ids = np.array(sorted({r["i"] for r in rows}))
        for v, vn in enumerate(views):
            def ep_arr(key):
                return np.array([np.mean([r[key][v] for r in rows if r["i"] == e]) for e in e_ids])
            A_, B_, Dd, Cp = ep_arr("errA"), ep_arr("errB"), ep_arr("distB"), ep_arr("copy")
            bt = np.random.default_rng(0).integers(0, len(e_ids), size=(NB, len(e_ids)))
            diff = B_ - A_
            bs = np.array([diff[b].mean() for b in bt])
            sens = np.array([Dd[b].mean() / A_[b].mean() for b in bt])
            res[vn] = {"err_A_at_kstar": round(float(A_.mean()), 4), "err_B_at_kstar": round(float(B_.mean()), 4),
                       "copy_at_kstar": round(float(Cp.mean()), 4),
                       "B_minus_A": fmt(diff.mean(), *np.percentile(bs, [2.5, 97.5])),
                       "sensitivity_B": fmt(Dd.mean() / A_.mean(), *np.percentile(sens, [2.5, 97.5]), nd=3),
                       "frac_windows_B_worse": round(float(np.mean([r["errB"][v] > r["errA"][v] for r in rows])), 3)}
            # k* = 1 only (the window whose last context frame is just before the crossing)
            r1 = [r for r in rows if r["kstar"] == 1]
            if r1:
                e1 = np.array(sorted({r["i"] for r in r1}))
                dd = np.array([np.mean([r["errB"][v] - r["errA"][v] for r in r1 if r["i"] == e]) for e in e1])
                bt1 = np.random.default_rng(0).integers(0, len(e1), size=(NB, len(e1)))
                res[vn]["B_minus_A_kstar1_only"] = fmt(dd.mean(), *np.percentile([dd[b].mean() for b in bt1],
                                                                                   [2.5, 97.5]))
                res[vn]["n_kstar1"] = len(r1)
    gb[kind] = res
numbers["gripper_flip_B"] = gb

# ---- decision (fixed rule)
vw = numbers["by_view"]["wrist"]
ben1 = vw["action_benefit_C"][0]
arm = ben1[0] >= 0.25 and ben1[1] > 0
g = gb["grasp"].get("wrist", {}).get("B_minus_A", [0, 0, 0])
grip = g[0] > 0 and g[1] > 0
numbers["decision"] = {
    "action_benefit_C_wrist_k1": ben1, "uses_arm_actions": bool(arm),
    "grasp_B_minus_A_wrist_kstar": g, "uses_gripper_action": bool(grip),
    "call": ("uses arm actions" if arm else "") + (" and " if arm and grip else "") +
            ("uses the gripper action" if grip else "") if (arm or grip) else "weak or no action use"}
numbers["holdout_action_mean"] = summ["holdout_action_mean"]
numbers["holdout_action_abs_mean"] = summ["holdout_action_abs_mean"]
numbers["sanity"] = summ["sanity"]
numbers["a_pass1_vs_pass2_max_abs_diff"] = summ["a_pass1_vs_pass2_max_abs_diff"]
json.dump(numbers, open(os.path.join(RES, "phase5_numbers.json"), "w"), indent=1)
print(json.dumps(numbers["decision"], indent=1))

# ---- figure
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 8.5, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 8.5, "axes.titlecolor": TEXT, "legend.frameon": False,
    "lines.linewidth": 1.8, "figure.dpi": 150, "savefig.bbox": "tight"})
COL = {"A": "#257de0", "C": "#f47230", "D": "#2a9d6e", "E": "#9b4dca", "copy": "#8c8c8c"}
LAB = {"A": "A true actions", "C": "C arm shuffled", "D": "D null arm", "E": "E shifted +4 steps",
       "copy": "copy last frame"}
MK = {"A": "o", "C": "s", "D": "^", "E": "D", "copy": None}
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [2.2, 1]})
x = np.arange(1, H + 1) * SEC
for name in ("copy", "E", "D", "C", "A"):
    m = np.array([z[0] for z in vw[f"err_{name}"]])
    lo = np.array([z[1] for z in vw[f"err_{name}"]])
    hi = np.array([z[2] for z in vw[f"err_{name}"]])
    ax.plot(x, m, color=COL[name], ls=(0, (4, 2)) if name == "copy" else "-", marker=MK[name], ms=4,
            label=LAB[name], lw=1.4 if name == "copy" else 1.8)
    if name != "copy":
        ax.fill_between(x, lo, hi, color=COL[name], alpha=0.12, lw=0)
ax.set_xlabel("prediction horizon (s)")
ax.set_ylabel("wrist L1 to the real future (lower is better)")
ax.set_title(f"All windows: {numbers['n_windows']} windows, {numbers['n_episodes']} episodes (95% CI over episodes)",
             loc="left")
ax.set_xticks(x)
h_, l_ = ax.get_legend_handles_labels()
ax.legend(h_[::-1], l_[::-1], loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=5, fontsize=7.5)
labels, vals, los, his = [], [], [], []
for kind in ("grasp", "release"):
    r = gb[kind].get("wrist")
    if r:
        labels.append(f"{kind}\n(n={gb[kind]['n_event_windows']} windows,\n{gb[kind]['n_episodes']} episodes)")
        vals.append(r["B_minus_A"][0])
        los.append(r["B_minus_A"][0] - r["B_minus_A"][1])
        his.append(r["B_minus_A"][2] - r["B_minus_A"][0])
bx.bar(range(len(vals)), vals, yerr=[los, his], color=COL["A"], width=0.5, capsize=4,
       error_kw={"ecolor": TEXT2, "lw": 1})
bx.axhline(0, color=TEXT2, lw=0.8)
bx.set_xticks(range(len(vals)))
bx.set_xticklabels(labels, fontsize=7.5)
bx.set_ylabel("err B minus err A (wrist, frame after crossing)")
bx.set_title("B: gripper flip (stay open / stay closed)", loc="left")
fig.suptitle("RoboJEPA 22M on held-out DROID: does changing the action input change the prediction?",
             x=0.01, ha="left", fontsize=9.5, color=TEXT, y=1.02)
fig.savefig(os.path.join(FIGS, "p5_action_flip.png"))
print("wrote figs/p5_action_flip.png and results/phase5_numbers.json")

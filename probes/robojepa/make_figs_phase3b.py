"""Phase 3b: does RoboJEPA 22M beat "copy last frame" on plain simulated episodes, as it does on real DROID?

Exploratory. Compares results/sim_plain/phase1_22m_150k.npz (20 MuJoCo Menagerie episodes, simulation) with the
Phase 1 DROID holdout results (97 real episodes), computed the same way: mean per episode first, then across
episodes; ratio = per-episode mean model L1 / per-episode mean copy-last-frame L1; 95% CI = percentile bootstrap
over episodes, 2000 resamples, seed 0. Runs locally (numpy + matplotlib).
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
SEC = 0.8
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#8c8c8c"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 9, "axes.titlecolor": TEXT, "legend.frameon": False,
    "lines.linewidth": 2, "figure.dpi": 150, "savefig.bbox": "tight",
})


def per_episode(npz_path, eps_path):
    d = np.load(npz_path)
    eps = [e for e in json.load(open(eps_path)) if e["status"] == "ok"]
    ids = [e["i"] for e in eps]
    err = np.stack([d["err"][d["episode"] == i].astype(float).mean(0) for i in ids])  # [E, H, V]
    ref = np.stack([d["ref"][d["episode"] == i].astype(float).mean(0) for i in ids])
    return err, ref, eps[0]["views"], int(len(d["err"]))


def ci(x, seed=0):
    b = np.random.default_rng(seed).integers(0, len(x), size=(2000, len(x)))
    m = x[b].mean(1)
    return x.mean(0), np.percentile(m, 2.5, axis=0), np.percentile(m, 97.5, axis=0)


sets = {
    "real DROID holdout": per_episode(os.path.join(RES, "phase1_22m_150k.npz"),
                                      os.path.join(RES, "phase1_22m_150k_episodes.json")),
    "simulation (Menagerie)": per_episode(os.path.join(RES, "sim_plain", "phase1_22m_150k.npz"),
                                          os.path.join(RES, "sim_plain", "phase1_22m_150k_episodes.json")),
}
if os.path.exists(os.path.join(RES, "sim_droidlike", "phase1_22m_150k.npz")):  # Phase 3c
    sets["simulation, DROID-like scene"] = per_episode(
        os.path.join(RES, "sim_droidlike", "phase1_22m_150k.npz"),
        os.path.join(RES, "sim_droidlike", "phase1_22m_150k_episodes.json"))
views = sets["real DROID holdout"][2]
assert all(x[2] == views for x in sets.values())
H = np.arange(1, sets["real DROID holdout"][0].shape[1] + 1)
numbers = {}
fig, axes = plt.subplots(1, len(views), figsize=(7.2, 2.9), sharey=True)
for v, ax in enumerate(axes):
    for (name, (err, ref, _, nwin)), col in zip(sets.items(), [GRAY, BLUE, ORANGE]):
        r, lo, hi = ci(err[:, :, v] / ref[:, :, v])
        m, mlo, mhi = ci(err[:, :, v])
        rm, rlo, rhi = ci(ref[:, :, v])
        numbers.setdefault(name, {"episodes": len(err), "windows": nwin})[views[v]] = {
            "model_l1": m.round(4).tolist(), "model_l1_ci95": [mlo.round(4).tolist(), mhi.round(4).tolist()],
            "copy_l1": rm.round(4).tolist(), "copy_l1_ci95": [rlo.round(4).tolist(), rhi.round(4).tolist()],
            "model_over_copy": r.round(3).tolist(), "model_over_copy_ci95": [lo.round(3).tolist(), hi.round(3).tolist()]}
        ax.fill_between(H, lo, hi, color=col, alpha=0.18, lw=0)
        ax.plot(H, r, color=col, marker="o", ms=4, label=f"{name} (n={len(err)} episodes)")
    ax.axhline(1, color=TEXT2, lw=1, ls=(0, (2, 2)))
    ax.set_title({"left": "external camera (left)", "wrist": "wrist camera"}.get(views[v], views[v]), loc="left")
    ax.set_xticks(H)
    ax.set_xlim(0.6, H[-1] + 0.4)
axes[1].legend(loc="upper right", fontsize=7.5)
axes[0].set_ylabel("model error / copy-last-frame error")
fig.supxlabel(f"horizon in steps ({SEC} s per step)", fontsize=9, color=TEXT2, y=-0.04)
fig.suptitle("Below the dashed line the model beats \"copy the last frame\". RoboJEPA 22M, mean and 95% CI over "
             "episodes.\nSimulation = 20 plain MuJoCo Menagerie Franka episodes per scene; real = Phase 1 DROID holdout",
             x=0.01, y=1.08, ha="left", fontsize=9.5, color=TEXT)
fig.savefig(os.path.join(HERE, "figs", "p3c_sim_vs_real_ratio.png" if len(sets) > 2 else "p3b_sim_vs_real_ratio.png"))
json.dump(numbers, open(os.path.join(RES, "phase3c_numbers.json" if len(sets) > 2 else "phase3b_numbers.json"), "w"),
          indent=1)
for name, n in numbers.items():
    print(name, n["episodes"], "episodes", n["windows"], "windows")
    for v in views:
        print(f"  {v}: model {n[v]['model_l1']}\n        copy  {n[v]['copy_l1']}\n        ratio {n[v]['model_over_copy']}"
              f" lo {n[v]['model_over_copy_ci95'][0]} hi {n[v]['model_over_copy_ci95'][1]}")

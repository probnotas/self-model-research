"""Phase 1 figures and numbers from results/phase1_22m_150k*.{npz,json}. Runs locally (numpy + matplotlib).

Exploratory. Every summary statistic here is computed per episode first (mean over that episode's windows), then
across episodes, so long episodes do not dominate and windows from one episode are not treated as independent.
95% intervals: percentile bootstrap over episodes, 2000 resamples, seed 0.
The 10 example episodes are a seeded random draw (numpy default_rng(2026)) from the episodes that ran; not hand-picked.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIGS = os.path.join(HERE, "figs")
os.makedirs(FIGS, exist_ok=True)
SEC = 0.8  # seconds per world-model step (DROID eval: 12 raw frames at 15 Hz)
SHOW_H = [1, 2, 4, 8]

# Palette (dataviz reference instance, light mode). Horizon is ordinal -> one blue ramp, light to dark.
RAMP = {1: "#84b9f3", 2: "#338ced", 4: "#1b64be", 8: "#0e3d7e"}
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#8c8c8c"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 9, "axes.titlecolor": TEXT, "legend.frameon": False,
    "lines.linewidth": 2, "figure.dpi": 150, "savefig.bbox": "tight",
})

d = np.load(os.path.join(RES, "phase1_22m_150k.npz"))
eps = json.load(open(os.path.join(RES, "phase1_22m_150k_episodes.json")))
summ = json.load(open(os.path.join(RES, "phase1_22m_150k_summary.json")))
ctx = int(d["ctx"])
err, ref, ep_of, ws = d["err"], d["ref"], d["episode"], d["window_start"]
ok = [e for e in eps if e["status"] == "ok"]
views = ok[0]["views"]
assert all(e["views"] == views for e in ok)
VNAME = {"left": "external camera (left)", "wrist": "wrist camera"}

# per-episode means: [E, H, V]
ids = [e["i"] for e in ok]
E_err = np.stack([err[ep_of == i].mean(0) for i in ids])
E_ref = np.stack([ref[ep_of == i].mean(0) for i in ids])
succ = np.array([bool(e["success"]) for e in ok])
rng = np.random.default_rng(0)
BOOT = rng.integers(0, len(ids), size=(2000, len(ids)))


def ci(x):  # x: [E, ...] -> mean, lo, hi over episodes
    m = x[BOOT].mean(1)
    return x.mean(0), np.percentile(m, 2.5, axis=0), np.percentile(m, 97.5, axis=0)


H = np.arange(1, err.shape[1] + 1)
numbers = {"episodes": len(ids), "windows": int(len(err)), "views": views, "success": int(succ.sum()),
           "failure": int((~succ).sum()), "by_view": {}}

# ---- Fig 1: growth with horizon, per view, vs persistence reference
fig, axes = plt.subplots(1, len(views), figsize=(7.2, 2.9), sharey=True)
for v, ax in enumerate(axes):
    m, lo, hi = ci(E_err[:, :, v])
    rm, rlo, rhi = ci(E_ref[:, :, v])
    ratio_m, ratio_lo, ratio_hi = ci(E_err[:, :, v] / E_ref[:, :, v])
    numbers["by_view"][views[v]] = {
        "model_l1": {"mean": m.round(4).tolist(), "ci95": [lo.round(4).tolist(), hi.round(4).tolist()]},
        "persistence_l1": {"mean": rm.round(4).tolist(), "ci95": [rlo.round(4).tolist(), rhi.round(4).tolist()]},
        "model_over_persistence": {"mean": ratio_m.round(3).tolist(),
                                   "ci95": [ratio_lo.round(3).tolist(), ratio_hi.round(3).tolist()]},
    }
    ax.fill_between(H, rlo, rhi, color=GRAY, alpha=0.18, lw=0)
    ax.plot(H, rm, color=GRAY, ls=(0, (4, 2)), marker="o", ms=4)
    ax.fill_between(H, lo, hi, color=BLUE, alpha=0.18, lw=0)
    ax.plot(H, m, color=BLUE, marker="o", ms=4)
    ax.set_title(VNAME.get(views[v], views[v]), loc="left")
    ax.set_xticks(H)
    up = m[-1] >= rm[-1]
    ax.text(H[-1] + 0.15, m[-1] + (0.008 if up else -0.008), "RoboJEPA 22M", color=TEXT, va="center", fontsize=8)
    ax.text(H[-1] + 0.15, rm[-1] + (-0.008 if up else 0.008), "copy last frame", color=TEXT2, va="center",
            fontsize=8)
    ax.set_xlim(0.6, H[-1] + 2.6)
axes[0].set_ylabel("L1 error (encoder feature space)")
fig.supxlabel(f"horizon in steps ({SEC} s per step; 8 steps = {8 * SEC:.1f} s)", fontsize=9, color=TEXT2, y=-0.04)
fig.suptitle(f"Imagination error grows with horizon. {len(ids)} held-out DROID episodes,\nmean and 95% CI over "
             f"episodes; gray = copy the last real frame", x=0.01, y=1.06, ha="left", fontsize=9.5, color=TEXT)
fig.savefig(os.path.join(FIGS, "p1_horizon_growth.png"))
plt.close(fig)

# ---- Fig 2: 10 seeded-random example episodes, error vs time, mean over the two views
pick = sorted(np.random.default_rng(2026).choice(len(ok), size=10, replace=False).tolist())
numbers["example_episode_indices"] = [ok[p]["i"] for p in pick]
fig, axes = plt.subplots(5, 2, figsize=(7.6, 9.0), sharey=True)
for ax, p in zip(axes.flat, pick):
    e = ok[p]
    sel = ep_of == e["i"]
    s = ws[sel]
    for k in SHOW_H:
        t = (s + ctx - 1 + k) * SEC
        ax.plot(t, err[sel, k - 1, :].mean(-1), color=RAMP[k], lw=1.6, label=f"h={k} ({k * SEC:.1f}s)")
    task = e["task"].split("(")[0].strip()
    task = task if len(task) <= 34 else task[:32] + ".."
    ax.set_title(f"ep {e['i']}  {'success' if e['success'] else 'failure'}  |  {task}", loc="left", fontsize=8)
for ax in axes[-1]:
    ax.set_xlabel("time of predicted frame (s)")
for ax in axes[:, 0]:
    ax.set_ylabel("L1")
h, lab = axes.flat[0].get_legend_handles_labels()
fig.legend(h, lab, loc="upper left", ncol=4, bbox_to_anchor=(0.01, 0.985), fontsize=8, title="horizon",
           title_fontsize=8)
fig.suptitle("Imagination error over time, 10 randomly drawn episodes (seed 2026), mean of the two camera views",
             x=0.01, y=1.005, ha="left", fontsize=9.5, color=TEXT)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(os.path.join(FIGS, "p1_examples_over_time.png"))
plt.close(fig)

# ---- Fig 3: per-episode distribution, by view and outcome (only one robot type in the holdout: Franka)
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
jit = np.random.default_rng(1)
numbers["by_outcome"] = {}
for ax, k in zip(axes, [1, 8]):
    pos = 0
    ticks, labels = [], []
    for v in range(len(views)):
        for flag, name, col in [(True, "success", BLUE), (False, "failure", ORANGE)]:
            x = E_err[succ == flag, k - 1, v]
            numbers["by_outcome"].setdefault(f"h{k}", {})[f"{views[v]}_{name}"] = {
                "n": int(len(x)), "median": round(float(np.median(x)), 4),
                "iqr": [round(float(np.percentile(x, 25)), 4), round(float(np.percentile(x, 75)), 4)]}
            ax.scatter(pos + jit.uniform(-0.18, 0.18, len(x)), x, s=10, color=col, alpha=0.75, lw=0)
            ax.plot([pos - 0.28, pos + 0.28], [np.median(x)] * 2, color=TEXT, lw=1.5)
            ticks.append(pos)
            labels.append(f"{name}\nn={len(x)}")
            pos += 1
        if v == 0:
            ax.axvline(1.5, color=GRID, lw=1)
        ax.text(pos - 1.5, 1.0, VNAME.get(views[v], views[v]), transform=ax.get_xaxis_transform(), ha="center",
                va="bottom", fontsize=8, color=TEXT2)
    ax.set_xticks(ticks, labels, fontsize=7.5)
    ax.set_title(f"horizon {k} ({k * SEC:.1f}s)", loc="left", pad=14)
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("per-episode mean L1")
fig.suptitle("Per-episode imagination error by camera and outcome (bar = median).\nAll episodes are Franka "
             "(DROID); the holdout has no other robot type", x=0.01, ha="left", fontsize=9.5, color=TEXT, y=1.12)
fig.savefig(os.path.join(FIGS, "p1_distribution_by_view_outcome.png"))
plt.close(fig)

numbers["official_eval"] = json.load(open(os.path.join(RES, "official", "cooldown_22m_150k.json")))[
    "rollout_l1_per_step"]
numbers["all_windows_mean_l1"] = summ["mean_l1_by_horizon_all_windows"]
numbers["skipped"] = [{"i": s["i"], "path": s["path"], "reason": s["status"].split("(")[0] + ": video too short"}
                      for s in summ["episodes_skipped"]]
json.dump(numbers, open(os.path.join(RES, "phase1_numbers.json"), "w"), indent=1)
print(json.dumps({k: numbers[k] for k in ["episodes", "windows", "success", "failure",
                                          "example_episode_indices"]}))
for v in views:
    b = numbers["by_view"][v]
    print(v, "model", b["model_l1"]["mean"], "\n   ref", b["persistence_l1"]["mean"], "\n   ratio",
          b["model_over_persistence"]["mean"], b["model_over_persistence"]["ci95"])
print(json.dumps(numbers["by_outcome"], indent=0))

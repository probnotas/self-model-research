"""Phase 2: imagination error aligned to events. Runs locally on the Phase 1 outputs (no GPU).

Exploratory. Definitions below were written before the aligned errors were computed and were not changed after.

Time base: one world-model step = 0.8 s. Event-aligned offsets d = -2..+3 steps (-1.6 s to +2.4 s), the step grid
inside the requested -2 s to +3 s window.

Error series: for horizon k and view v, e_k(tau) is the L1 error of the prediction of the real frame at step tau,
made k steps earlier (window start s = tau - CTX + 1 - k). Same for the "copy last frame" reference r_k(tau).
Each series is centered by subtracting its own episode mean (per episode, horizon, view), so curves show change
relative to that episode's typical level.

Events (from the recorded end-effector state; gripper 0 = open, 1 = closed):
- grasp:   gripper crosses 0.5 upward between step tau0-1 and tau0.
- release: gripper crosses 0.5 downward between step tau0-1 and tau0.
- outcome: episode end, success vs failure. DROID gives no time for when a failure happens, so this is aligned
  to the last step of the episode and covers only time before it.
Contact: not available. DROID has no force or touch signal. Not substituted.

An event enters horizon k only if e_k exists at every offset (balanced: same events at every offset).
Aggregation: mean over an episode's events, then mean over episodes. 95% CI: bootstrap over episodes (2000, seed 0).
Random-time null: each event replaced by a uniformly random eligible step of the same episode; 500 repeats
(seed 1); band = 2.5 to 97.5 percentile of the null mean curve.
Companion signals (model-free): gripper value, end-effector speed (m/s, from xyz), and the real-frame feature
change between consecutive steps (motion proxy), per view, aligned the same way.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES, FIGS = os.path.join(HERE, "results"), os.path.join(HERE, "figs")
SEC = 0.8
OFF = np.arange(-2, 4)
HS = [1, 2, 4, 8]
NB, NNULL = 2000, 500

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#8c8c8c"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 8.5, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 8.5, "axes.titlecolor": TEXT, "legend.frameon": False,
    "lines.linewidth": 2, "figure.dpi": 150, "savefig.bbox": "tight"})

d = np.load(os.path.join(RES, "phase1_22m_150k.npz"))
eps = [e for e in json.load(open(os.path.join(RES, "phase1_22m_150k_episodes.json"))) if e["status"] == "ok"]
CTX = int(d["ctx"])
HMAX = d["err"].shape[1]
views = eps[0]["views"]
VN = {"left": "external camera", "wrist": "wrist camera"}

# ---- per-episode time series, indexed by step tau (NaN where not available)
series = []
for e in eps:
    tb = e["frames"]
    sel = d["episode"] == e["i"]
    s, err, ref = d["window_start"][sel], d["err"][sel], d["ref"][sel]
    E = np.full((HMAX, tb, len(views)), np.nan)
    R = np.full_like(E, np.nan)
    for k in range(1, HMAX + 1):
        tau = s + CTX - 1 + k
        E[k - 1, tau] = err[:, k - 1]
        R[k - 1, tau] = ref[:, k - 1]
    E -= np.nanmean(E, axis=1, keepdims=True)
    R -= np.nanmean(R, axis=1, keepdims=True)
    st = np.array(e["state"])
    mot = np.full((tb, len(views)), np.nan)
    mot[1:] = d["motion"][d["motion_episode"] == e["i"]]
    mot -= np.nanmean(mot, axis=0, keepdims=True)
    speed = np.full(tb, np.nan)
    speed[1:] = np.linalg.norm(np.diff(st[:, :3], axis=0), axis=1) / SEC
    g = st[:, 6]
    ev = {"grasp": np.where((g[:-1] < 0.5) & (g[1:] >= 0.5))[0] + 1,
          "release": np.where((g[:-1] >= 0.5) & (g[1:] < 0.5))[0] + 1}
    series.append(dict(e=e, E=E, R=R, mot=mot, speed=speed, grip=g, ev=ev, tb=tb))


def aligned(x, t0, off):
    """x [T, ...] -> values at t0+off, or None if any is missing / out of range."""
    idx = t0 + off
    if idx.min() < 0 or idx.max() >= len(x):
        return None
    v = x[idx]
    return None if np.isnan(v).any() else v


def episode_curves(get, kind, offs=OFF):
    """Per-episode mean curve over that episode's eligible events. Returns [n_ep, len(offs), ...], n_events."""
    out, n_ev = [], 0
    for S in series:
        vals = [v for t0 in S["ev"][kind] if (v := aligned(get(S), t0, offs)) is not None]
        if vals:
            out.append(np.mean(vals, 0))
            n_ev += len(vals)
    return (np.stack(out) if out else None), n_ev


def null_curves(get, kind, rng, reps, offs=OFF):
    """reps x [one random-time draw per eligible event, same episode] -> [reps, len(offs)] mean over episodes."""
    per_ep = []
    for S in series:
        x = get(S)
        n = sum(aligned(x, t0, offs) is not None for t0 in S["ev"][kind])
        if not n:
            continue
        ok = np.array([t for t in range(len(x)) if aligned(x, t, offs) is not None])
        win = x[ok[:, None] + offs]                                    # [n_ok, len(offs)]
        draws = rng.integers(0, len(ok), size=(reps, n))
        per_ep.append(win[draws].mean(1))                              # [reps, len(offs)]
    return np.stack(per_ep).mean(0)


def boot(x, rng):
    m = x[rng.integers(0, len(x), size=(NB, len(x)))].mean(1)
    return x.mean(0), np.percentile(m, 2.5, axis=0), np.percentile(m, 97.5, axis=0)


numbers = {"definitions": __doc__.strip().splitlines()[2:4], "offsets_s": (OFF * SEC).round(2).tolist()}
t = OFF * SEC


def event_figure(kind, label):
    rng, nrng = np.random.default_rng(0), np.random.default_rng(1)
    show = [1, 4, 8]
    fig, axes = plt.subplots(3, 3, figsize=(8.2, 7.0), sharex=True)
    res = numbers.setdefault(kind, {})
    for r, v in enumerate(range(len(views))):
        for c, k in enumerate(show):
            ax = axes[r, c]
            ce, n_ev = episode_curves(lambda S: S["E"][k - 1][:, v], kind)
            cr, _ = episode_curves(lambda S: S["R"][k - 1][:, v], kind)
            if ce is None:
                ax.set_title(f"{VN[views[v]]}, h={k}: no eligible events", loc="left")
                continue
            m, lo, hi = boot(ce, rng)
            rm, rlo, rhi = boot(cr, rng)
            nl = null_curves(lambda S: S["E"][k - 1][:, v], kind, nrng, NNULL)
            ax.fill_between(t, *np.percentile(nl, [2.5, 97.5], axis=0), color=GRAY, alpha=0.15, lw=0)
            ax.fill_between(t, rlo, rhi, color=GRAY, alpha=0.25, lw=0)
            ax.plot(t, rm, color=GRAY, ls=(0, (4, 2)))
            ax.fill_between(t, lo, hi, color=BLUE, alpha=0.2, lw=0)
            ax.plot(t, m, color=BLUE, marker="o", ms=3)
            ax.axvline(0, color=TEXT2, lw=0.8)
            ax.axhline(0, color=GRID, lw=1)
            ax.set_title(f"{VN[views[v]]}, horizon {k} ({k * SEC:.1f} s)\n{len(ce)} episodes, {n_ev} events",
                         loc="left")
            res[f"{views[v]}_h{k}"] = {
                "episodes": len(ce), "events": n_ev, "model_mean": m.round(4).tolist(),
                "model_ci95": [lo.round(4).tolist(), hi.round(4).tolist()], "copy_mean": rm.round(4).tolist(),
                "copy_ci95": [rlo.round(4).tolist(), rhi.round(4).tolist()],
                "random_time_null_95": np.percentile(nl, [2.5, 97.5], axis=0).round(4).tolist()}
        axes[r, 0].set_ylabel("L1 minus episode mean")
    # companion signals (model-free)
    comps = [("gripper (0 open, 1 closed)", lambda S: S["grip"], None),
             ("end-effector speed (m/s)", lambda S: S["speed"], None),
             ("real-frame change, centered", lambda S: S["mot"], "views")]
    for c, (name, get, per_view) in enumerate(comps):
        ax = axes[2, c]
        if per_view:
            for v, col in zip(range(len(views)), [BLUE, ORANGE]):
                cv, _ = episode_curves(lambda S: get(S)[:, v], kind)
                m, lo, hi = boot(cv, rng)
                ax.fill_between(t, lo, hi, color=col, alpha=0.2, lw=0)
                ax.plot(t, m, color=col, label=VN[views[v]])
                res[f"motion_{views[v]}"] = m.round(4).tolist()
            ax.legend(fontsize=7, loc="upper left")
        else:
            cv, n_ev = episode_curves(get, kind)
            m, lo, hi = boot(cv, rng)
            ax.fill_between(t, lo, hi, color=TEXT2, alpha=0.2, lw=0)
            ax.plot(t, m, color=TEXT, marker="o", ms=3)
            res["speed" if "speed" in name else "gripper"] = m.round(4).tolist()
        ax.axvline(0, color=TEXT2, lw=0.8)
        ax.set_title(name + " (no model)", loc="left")
    for ax in axes[-1]:
        ax.set_xlabel(f"seconds from {label}")
    fig.suptitle(f"Imagination error around {label}. Blue = RoboJEPA 22M, dashed gray = copy last frame, light "
                 f"gray band = random times\nin the same episodes. Mean over episodes, 95% CI over episodes. "
                 f"Bottom row: robot and video signals, no model.", x=0.01, ha="left", fontsize=9, color=TEXT,
                 y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, f"p2_{kind}_aligned.png"))
    plt.close(fig)


event_figure("grasp", "gripper closing (grasp)")
event_figure("release", "gripper opening (release)")

# ---- outcome: aligned to the last step of each episode, success vs failure
rng = np.random.default_rng(0)
LAST = 8
fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.0), sharey="row")
res = numbers.setdefault("outcome", {})
for r, v in enumerate(range(len(views))):
    for c, k in enumerate([1, 8]):
        ax = axes[r, c]
        for flag, name, col in [(True, "success", BLUE), (False, "failure", ORANGE)]:
            rows = []
            for S in series:
                if bool(S["e"]["success"]) != flag:
                    continue
                x = S["E"][k - 1][:, v]
                last = np.where(~np.isnan(x))[0].max()
                if last - LAST + 1 >= 0 and not np.isnan(x[last - LAST + 1:last + 1]).any():
                    rows.append((x[last - LAST + 1:last + 1], S["tb"] - 1 - last))
            gap = rows[0][1]
            assert all(g == gap for _, g in rows)
            arr = np.stack([x for x, _ in rows])
            m, lo, hi = boot(arr, rng)
            tt = (np.arange(-LAST + 1, 1) - gap) * SEC
            ax.fill_between(tt, lo, hi, color=col, alpha=0.2, lw=0)
            ax.plot(tt, m, color=col, marker="o", ms=3, label=f"{name} (n={len(arr)})")
            res[f"{views[v]}_h{k}_{name}"] = {"n": len(arr), "t_s": tt.round(2).tolist(), "mean": m.round(4).tolist(),
                                             "ci95": [lo.round(4).tolist(), hi.round(4).tolist()]}
        ax.axhline(0, color=GRID, lw=1)
        ax.set_title(f"{VN[views[v]]}, horizon {k} ({k * SEC:.1f} s)", loc="left")
        ax.legend(fontsize=7, loc="upper left")
    axes[r, 0].set_ylabel("L1 minus episode mean")
fig.supxlabel("seconds before the episode's last frame (time of the predicted frame)", fontsize=8.5, color=TEXT2)
fig.suptitle("Imagination error at the end of successful vs failed episodes. DROID does not time-stamp failures,\n"
             "so this is aligned to the episode end. Horizon 1 stops 5.6 s before the end (Phase 1 windows need 8 "
             "future steps).", x=0.01, ha="left", fontsize=9, color=TEXT, y=1.03)
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "p2_outcome_end_aligned.png"))
plt.close(fig)

numbers["event_counts"] = {k: int(sum(len(S["ev"][k]) for S in series)) for k in ("grasp", "release")}
numbers["episodes_with_event"] = {k: int(sum(len(S["ev"][k]) > 0 for S in series)) for k in ("grasp", "release")}
json.dump(numbers, open(os.path.join(RES, "phase2_numbers.json"), "w"), indent=1)
print(json.dumps({k: numbers[k] for k in ("event_counts", "episodes_with_event")}))
for kind in ("grasp", "release"):
    for key, v in numbers[kind].items():
        if isinstance(v, dict):
            print(kind, key, "eps", v["episodes"], "ev", v["events"], "\n  model", v["model_mean"],
                  "\n  lo   ", v["model_ci95"][0], "\n  hi   ", v["model_ci95"][1], "\n  copy ", v["copy_mean"],
                  "\n  null ", v["random_time_null_95"])
        else:
            print(kind, key, v)
for key, v in numbers["outcome"].items():
    print("outcome", key, v["n"], v["t_s"][0], v["t_s"][-1], v["mean"], "\n   lo", v["ci95"][0], "\n   hi", v["ci95"][1])

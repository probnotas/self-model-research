"""Phase 4 analysis: does wrist-camera imagination error react differently to body changes and world events?

Simulation only (sim_events.py). Exploratory: no hypotheses, no pass/fail thresholds. Definitions fixed before
any model output was looked at:
  * Inputs: results/sim_events_<input>/phase1_22m_150k{.npz,_episodes.json} for input = state_delta (embodiment
    franka, measured state differences, 0.8 s steps) and command (franka_cart_action_key, commanded poses, 0.533 s
    steps). Episode metadata: results/sim_events/manifest.json.
  * View: wrist only (Phase 3c: the external view loses to copying in this sim and is not read as surprise).
  * Onset step u = ceil(onset_frame / frames_per_step). Offsets o = -2 .. +6 steps; target step tau = u + o.
  * Matched difference: for an episode and its unperturbed twin (same base), at the same tau and horizon k:
    d_model = L1_episode - L1_twin, d_copy = (copy-last-frame L1)_episode - (same)_twin. Before onset both are
    0 up to GPU arithmetic (the inputs are identical), which is the sanity check.
  * Post-onset score per episode: mean of d over o = 0 .. +4 (offsets missing for an episode are skipped; an
    episode with none is dropped and counted).
  * Per condition: mean over bases, 95% CI = percentile bootstrap over bases (2000, seed 0).
  * Body vs world, descriptive: AUC (Mann-Whitney) of the post-onset d_model, body episodes vs world episodes.
    Also "beyond image change": the residual of d_model after a least-squares line on d_copy fitted on all
    perturbed episodes of that input and horizon, then the same AUC. 0.5 = no separation; above 0.5 = body
    episodes score higher.
  * Horizons reported: 1 and 4.
Which joint changed is not analysed: one wrist camera cannot localise a joint.
"""
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
CTX = 6
OFFS = list(range(-2, 7))
POST = [0, 1, 2, 3, 4]
HS = [1, 4]
BODY = ["weak_motor", "heavy_link", "damped_joint"]
WORLD = ["shove", "push", "payload"]
FPS_FRAMES = {"state_delta": 12, "command": 8}
COL = {"weak_motor": "#b3410e", "heavy_link": "#f47230", "damped_joint": "#f9a66c",
       "shove": "#0e3d7e", "push": "#257de0", "payload": "#84b9f3"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 8.5, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 8.5, "axes.titlecolor": TEXT, "legend.frameon": False,
    "lines.linewidth": 1.8, "figure.dpi": 150, "savefig.bbox": "tight",
})
man = json.load(open(os.path.join(RES, "sim_events", "manifest.json")))
meta = {e["path"]: e for e in man["episodes"]}


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    if len(pos) == 0 or len(neg) == 0:
        return None
    gt = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(gt / (len(pos) * len(neg)))


def boot(x, seed=0):
    x = np.asarray(x, float)
    b = np.random.default_rng(seed).integers(0, len(x), size=(2000, len(x)))
    m = x[b].mean(1)
    return [round(float(x.mean()), 4), round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]


def load(inp):
    d = np.load(os.path.join(RES, f"sim_events_{inp}", "phase1_22m_150k.npz"))
    eps = [e for e in json.load(open(os.path.join(RES, f"sim_events_{inp}", "phase1_22m_150k_episodes.json")))
           if e["status"] == "ok"]
    v = eps[0]["views"].index("wrist")
    tab = {}  # path -> {(k, tau): (err, ref)}
    for e in eps:
        sel = d["episode"] == e["i"]
        for s, er, rf in zip(d["window_start"][sel], d["err"][sel], d["ref"][sel]):
            for k in range(1, er.shape[0] + 1):
                tab.setdefault(e["path"], {})[(k, int(s) + CTX - 1 + k)] = (float(er[k - 1, v]), float(rf[k - 1, v]))
    return tab


out, curves = {}, {}
for inp in ["state_delta", "command"]:
    if not os.path.exists(os.path.join(RES, f"sim_events_{inp}", "phase1_22m_150k.npz")):
        continue
    tab = load(inp)
    fr = FPS_FRAMES[inp]
    res = {"seconds_per_step": round(fr / 15, 4), "dropped_no_coverage": {}, "by_condition": {}, "auc": {},
           "pre_onset_max_abs_d_model": {}}
    for k in HS:
        post_m, post_c, rows = {}, {}, []
        pre_abs = []
        for c in BODY + WORLD:
            curve_m = {o: [] for o in OFFS}
            curve_c = {o: [] for o in OFFS}
            for b in range(max(e["base"] for e in man["episodes"]) + 1):
                ep, tw = f"ep{b:02d}_{c}", f"ep{b:02d}_none"
                if ep not in tab or tw not in tab:
                    continue
                u = math.ceil(meta[ep]["onset_frame"] / fr)
                dm, dc = {}, {}
                for o in OFFS:
                    key = (k, u + o)
                    if key in tab[ep] and key in tab[tw]:
                        dm[o] = tab[ep][key][0] - tab[tw][key][0]
                        dc[o] = tab[ep][key][1] - tab[tw][key][1]
                        curve_m[o].append(dm[o])
                        curve_c[o].append(dc[o])
                        if o < 0:
                            pre_abs.append(abs(dm[o]))
                po = [o for o in POST if o in dm]
                if not po:
                    res["dropped_no_coverage"].setdefault(f"h{k}", []).append(ep)
                    continue
                sm, sc = float(np.mean([dm[o] for o in po])), float(np.mean([dc[o] for o in po]))
                post_m.setdefault(c, []).append(sm)
                post_c.setdefault(c, []).append(sc)
                rows.append((c, sm, sc, meta[ep]["ee_dev_vs_twin_4s_mean_m"]))
            curves[(inp, k, c)] = {o: (np.mean(v_) if v_ else np.nan, len(v_)) for o, v_ in curve_m.items()}
            if c in post_m:
                res["by_condition"].setdefault(f"h{k}", {})[c] = {
                    "n": len(post_m[c]), "post_d_model": boot(post_m[c]), "post_d_copy": boot(post_c[c]),
                    "ee_dev_mean_median_m": float(np.median([r[3] for r in rows if r[0] == c]))}
        res["pre_onset_max_abs_d_model"][f"h{k}"] = round(float(max(pre_abs)), 5) if pre_abs else None
        cs = np.array([r[2] for r in rows])
        ms = np.array([r[1] for r in rows])
        slope, icpt = np.polyfit(cs, ms, 1)
        resid = ms - (slope * cs + icpt)
        isb = np.array([r[0] in BODY for r in rows])
        res["auc"][f"h{k}"] = {
            "body_vs_world_d_model": round(auc(ms[isb], ms[~isb]), 3),
            "body_vs_world_residual_after_copy": round(auc(resid[isb], resid[~isb]), 3),
            "fit_d_model_on_d_copy": {"slope": round(float(slope), 3), "intercept": round(float(icpt), 4)},
            "n_body": int(isb.sum()), "n_world": int((~isb).sum())}
    out[inp] = res

json.dump(out, open(os.path.join(RES, "phase4_numbers.json"), "w"), indent=1)
print(json.dumps(out, indent=1))

inps = list(out)
fig, axes = plt.subplots(len(inps), len(HS), figsize=(7.4, 2.7 * len(inps)), sharex=True, squeeze=False)
for r, inp in enumerate(inps):
    for cidx, k in enumerate(HS):
        ax = axes[r, cidx]
        for c in BODY + WORLD:
            cv = curves.get((inp, k, c))
            if not cv:
                continue
            ys = [cv[o][0] for o in OFFS]
            ax.plot(OFFS, ys, color=COL[c], ls="-" if c in BODY else (0, (4, 2)), marker="o", ms=3,
                    label=f"{c.replace('_', ' ')} ({'body' if c in BODY else 'world'})")
        ax.axvline(-0.5, color=TEXT2, lw=0.8, ls=":")
        ax.axhline(0, color=TEXT2, lw=0.8)
        sec = out[inp]["seconds_per_step"]
        ax.set_title(f"{'measured-state input' if inp == 'state_delta' else 'command input'}, horizon {k} "
                     f"({k * sec:.1f} s)", loc="left")
        if cidx == 0:
            ax.set_ylabel("wrist L1, episode minus twin")
        if r == len(inps) - 1:
            ax.set_xlabel(f"steps from onset ({'0.8 s' if inp == 'state_delta' else '0.53 s'} per step)")
axes[0, -1].legend(fontsize=6.5, loc="upper left")
fig.suptitle("Change in wrist-camera imagination error after a body change or a world event, vs the identical "
             "unchanged twin.\nMean over 20 bases (simulation). Before the dotted line nothing has happened yet.",
             x=0.01, ha="left", fontsize=9, color=TEXT, y=1.02)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "figs", "p4_body_vs_world.png"))

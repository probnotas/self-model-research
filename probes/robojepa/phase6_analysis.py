"""Phase 6 analysis (local). SIMULATION ONLY. Definitions are the preregistration in phase6_gain.py's header.

Reads results/phase6/phase6_{matched,unmatched}.json (and the sanity file); writes results/phase6/phase6_numbers.json,
figs/p6_alpha_vs_d.png (key plot, matched set) and figs/p6_traces.png (base 0 of each event, chosen as the first
base, not by looking; matched set).
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.environ.get("P6_DIR", os.path.join(HERE, "results", "phase6")))
BODY = ["weak_motor", "heavy_link", "damped_joint"]
WORLD = ["shove", "push", "payload"]
POST = [0, 1, 2, 3, 4]
NB, SEED = 10000, 0
COL = {"weak_motor": "#b3410e", "heavy_link": "#f47230", "damped_joint": "#f9a66c",
       "shove": "#0e3d7e", "push": "#257de0", "payload": "#84b9f3", "none": "#9a9a9a"}
BODY_C, WORLD_C = "#c4531a", "#2a6fc9"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 8.5, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 8.5, "axes.titlecolor": TEXT, "legend.frameon": False,
    "lines.linewidth": 1.8, "figure.dpi": 150, "savefig.bbox": "tight",
})


def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    gt = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(gt / (len(pos) * len(neg)))


def boot_auc(pos, neg, seed=SEED):
    rng = np.random.default_rng(seed)
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    v = [auc(pos[rng.integers(0, len(pos), len(pos))], neg[rng.integers(0, len(neg), len(neg))]) for _ in range(NB)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def boot_mean(x, seed=SEED):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    v = x[rng.integers(0, len(x), (NB, len(x)))].mean(1)
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def steps(ep, alphas):
    """Per scored step: offset, alpha_hat, ||d||, cos(d, c), err_C, err_M (wrist)."""
    w = ep["views"].index("wrist")
    ea = np.array(ep["err_alpha"])[:, :, w]           # [n, 31]
    d, c = np.array(ep["d_hat"]), np.array(ep["c_t"])
    dn, cn = np.linalg.norm(d, axis=1), np.linalg.norm(c, axis=1)
    cos = np.where((dn > 1e-4) & (cn > 1e-3), (d * c).sum(1) / np.maximum(dn * cn, 1e-12), np.nan)
    i1 = int(np.argmin(np.abs(alphas - 1.0)))
    return dict(off=np.array(ep["offsets"]), alpha=alphas[ea.argmin(1)], dn=dn, cos=cos, errC=ea[:, i1],
                errM=np.array(ep["err_M"])[:, w], copy=np.array(ep["copy"])[:, w])


def features(sets_eps, alphas):
    st = {e["path"]: steps(e, alphas) for e in sets_eps}
    post = {k: np.isin(v["off"], POST) for k, v in st.items()}
    twin_dn = np.concatenate([st[e["path"]]["dn"][post[e["path"]]] for e in sets_eps if e["condition"] == "none"])
    thr = float(np.percentile(twin_dn, 95))
    feats = {}
    for e in sets_eps:
        s, m = st[e["path"]], post[e["path"]]
        if not m.any():
            continue
        a, dn, cos = s["alpha"][m], s["dn"][m], s["cos"][m]
        feats[e["path"]] = dict(condition=e["condition"], group=e["group"], base=e["base"],
                                med_alpha=float(np.median(a)), frac_low=float((a < 0.8).mean()),
                                peak_d=float(dn.max()), dur_d=int((dn > thr).sum()),
                                align=float(np.nanmean(cos)) if np.isfinite(cos).any() else float("nan"),
                                errC_minus_M=float((s["errC"][m] - s["errM"][m]).mean()),
                                n_post=int(m.sum()))
    return feats, thr, st


def loo_logreg(X, y):
    p = np.zeros(len(y))
    for i in range(len(y)):
        tr = np.arange(len(y)) != i
        sc = StandardScaler().fit(X[tr])
        m = LogisticRegression().fit(sc.transform(X[tr]), y[tr])
        p[i] = m.predict_proba(sc.transform(X[i:i + 1]))[0, 1]
    return p


def score_set(feats):
    ev = [f for f in feats.values() if f["group"] in ("body", "world")]
    body = [f for f in ev if f["group"] == "body"]
    world = [f for f in ev if f["group"] == "world"]
    # primary: lower median alpha = body -> score = -median alpha
    prim = auc([-f["med_alpha"] for f in body], [-f["med_alpha"] for f in world])
    prim_ci = boot_auc([-f["med_alpha"] for f in body], [-f["med_alpha"] for f in world])
    X = np.array([[f["med_alpha"], f["peak_d"]] for f in ev])
    y = np.array([f["group"] == "body" for f in ev]).astype(int)
    pr = loo_logreg(X, y)
    sec = auc(pr[y == 1], pr[y == 0])
    sec_ci = boot_auc(pr[y == 1], pr[y == 0])
    return {"n_body": len(body), "n_world": len(world),
            "primary_auroc_median_alpha": prim, "primary_ci95": prim_ci,
            "pass": bool(prim >= 0.75 and prim_ci[0] > 0.5),
            "secondary_logreg_loo_auroc": sec, "secondary_ci95": sec_ci}


def per_condition(feats):
    out = {}
    for c in ["none"] + BODY + WORLD:
        x = [f for f in feats.values() if f["condition"] == c]
        if not x:
            continue
        r = {"n": len(x)}
        for k in ("med_alpha", "frac_low", "peak_d", "dur_d", "align", "errC_minus_M"):
            v = np.array([f[k] for f in x], float)
            v = v[np.isfinite(v)]
            r[k] = {"median": float(np.median(v)), "mean": float(v.mean()), "ci95_mean": boot_mean(v)} if len(v) else None
        out[c] = r
    return out


def main():
    san = json.load(open(os.path.join(RES, "phase6_sanity.json")))
    assert san["pass"], "sanity check failed: do not read results"
    res = {"sanity": san, "sets": {}}
    data = {}
    for s in ("matched", "unmatched"):
        fp = os.path.join(RES, f"phase6_{s}.json")
        if not os.path.exists(fp):
            continue
        J = json.load(open(fp))
        alphas = np.array(J["alphas"])
        feats, thr, st = features(J["episodes"], alphas)
        data[s] = (feats, st, J["episodes"])
        res["sets"][s] = {"n_episodes": len(feats), "d_duration_threshold_m": thr, "score": score_set(feats),
                          "per_condition": per_condition(feats), "episodes": feats}
    json.dump(res, open(os.path.join(RES, "phase6_numbers.json"), "w"), indent=1)
    for s, r in res["sets"].items():
        print(s, json.dumps(r["score"]))
        for c, v in r["per_condition"].items():
            print(f"  {c:13s} n={v['n']:2d} med_alpha {v['med_alpha']['median']:.2f}  frac<0.8 "
                  f"{v['frac_low']['mean']:.2f}  peak|d| {100 * v['peak_d']['median']:.1f} cm  dur {v['dur_d']['mean']:.1f}"
                  f"  align {v['align']['median'] if v['align'] else float('nan'):.2f}  C-M "
                  f"{v['errC_minus_M']['mean']:+.4f} {np.round(v['errC_minus_M']['ci95_mean'], 4).tolist()}")

    if "matched" not in data:
        return
    feats, st, eps = data["matched"]
    # key plot
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for grp, col, lab in (("none", "#b5b5b5", "healthy twin (noise floor)"), ("body", BODY_C, "body fault"),
                          ("world", WORLD_C, "world event")):
        x = [f for f in feats.values() if f["group"] == grp]
        ax.scatter([f["med_alpha"] for f in x], [100 * f["peak_d"] for f in x], s=26 if grp != "none" else 18,
                   c=col, edgecolors="white", linewidths=0.8, label=f"{lab} (n={len(x)})", zorder=3 if grp != "none" else 2)
    ax.axvline(0.85, color=TEXT2, lw=0.8, ls=(0, (3, 3)))
    ax.text(0.85, ax.get_ylim()[1], " predicted body: below 0.85", color=TEXT2, fontsize=7, va="top")
    ax.set_xlabel("median inferred gain alpha_hat after onset (wrist, horizon 1)")
    ax.set_ylabel("peak inferred extra motion ||d_hat|| (cm)")
    sc = res["sets"]["matched"]["score"]
    ax.set_title(f"Matched-displacement set (simulation): body-vs-world AUROC of median alpha_hat = "
                 f"{sc['primary_auroc_median_alpha']:.2f} [{sc['primary_ci95'][0]:.2f}, {sc['primary_ci95'][1]:.2f}]",
                 loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=7.5)
    fig.savefig(os.path.join(HERE, "figs", "p6_alpha_vs_d.png"))
    plt.close(fig)
    # traces: base 0 of every condition
    fig, axes = plt.subplots(2, 6, figsize=(12, 4.2), sharex=True)
    twin = next(e for e in eps if e["base"] == 0 and e["condition"] == "none")
    tw = st[twin["path"]]
    for j, c in enumerate(BODY + WORLD):
        e = next(e for e in eps if e["base"] == 0 and e["condition"] == c)
        s = st[e["path"]]
        for r, (key, scale, lab) in enumerate((("alpha", 1, "alpha_hat"), ("dn", 100, "||d_hat|| (cm)"))):
            ax = axes[r, j]
            ax.plot(tw["off"], scale * tw[key], color="#b5b5b5", marker="o", ms=3, label="healthy twin")
            ax.plot(s["off"], scale * s[key], color=COL[c], marker="o", ms=3, label=c.replace("_", " "))
            ax.axvline(-0.5, color=TEXT2, lw=0.7, ls=(0, (3, 3)))
            if r == 0:
                ax.set_title(f"{c.replace('_', ' ')} ({'body' if c in BODY else 'world'})"
                             + (", unmatched 0.9 cm" if c == "payload" else ""))
                ax.set_ylim(-0.05, 1.55)
            else:
                ax.set_xlabel("steps from onset (0.8 s)")
            if j == 0:
                ax.set_ylabel(lab)
    top = max(ax.get_ylim()[1] for ax in axes[1])
    for ax in axes[1]:
        ax.set_ylim(0, top)
    fig.suptitle("Base 0 of each event, matched set (simulation); gray = its healthy twin; dashed = onset",
                 x=0.01, ha="left", fontsize=9, color=TEXT)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "figs", "p6_traces.png"))
    plt.close(fig)


if __name__ == "__main__":
    main()

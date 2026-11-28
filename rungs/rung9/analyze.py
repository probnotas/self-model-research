"""Pre-registered Rung 9 analysis of results/episodes.csv -> results/summary.json, results/success_vs_delay.png.

    python rungs/rung9/analyze.py

Bootstrap: resample the 50 test seeds with replacement, 10,000 resamples, percentile 95% CI,
numpy default_rng(0). Paired differences resample seeds jointly across arms.
"""
import csv
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
ARMS = ("policy", "filter", "predictor", "oracle")
DELAYS = (0, 1, 2, 4)
B = 10000


def load():
    rows = list(csv.DictReader(open(os.path.join(OUT, "episodes.csv"))))
    for r in rows:
        r["delay_steps"], r["seed"] = int(r["delay_steps"]), int(r["seed"])
        r["success"], r["fell"] = r["success"] == "True", r["fell"] == "True"
    return rows


def main():
    rows = load()
    seeds = sorted({r["seed"] for r in rows})
    idx = np.random.default_rng(0).integers(0, len(seeds), (B, len(seeds)))
    S = {(a, d): np.array([next(r for r in rows if r["arm"] == a and r["delay_steps"] == d and r["seed"] == s)["success"]
                           for s in seeds], float) for a in ARMS for d in DELAYS}
    col = lambda a, d, k: [float(r[k]) for r in rows if r["arm"] == a and r["delay_steps"] == d and r[k] != ""]
    ci = lambda x: [float(100 * np.percentile(x[idx].mean(1), 2.5)), float(100 * np.percentile(x[idx].mean(1), 97.5))]
    cells = {f"{a}@{d}": dict(success_pct=float(100 * S[a, d].mean()), ci95=ci(S[a, d]),
                              fell=int(sum(r["fell"] for r in rows if r["arm"] == a and r["delay_steps"] == d)),
                              tracking_err_deg=float(np.mean(col(a, d, "tracking_err_deg"))),
                              filter_hold_frac=float(np.mean(col(a, d, "filter_hold_frac"))) if a == "filter" else None,
                              pred_err=float(np.mean(col(a, d, "pred_err_mean"))) if a == "predictor" else None,
                              raw_delayed_err=float(np.mean(col(a, d, "raw_delayed_err_mean"))))
             for a in ARMS for d in DELAYS}
    diffs = {f"{a}-policy@{d}": dict(diff_pp=float(100 * (S[a, d] - S["policy", d]).mean()),
                                     ci95=ci(S[a, d] - S["policy", d])) for a in ("filter", "predictor", "oracle") for d in DELAYS}
    h1 = diffs["predictor-policy@2"]
    H1 = bool(h1["diff_pp"] >= 15 and h1["ci95"][0] > 0)
    H2 = bool(all(diffs[f"filter-policy@{d}"]["ci95"][1] >= 0 for d in DELAYS))
    summary = dict(n_seeds=len(seeds), seeds=[seeds[0], seeds[-1]], cells=cells, paired_diffs_vs_policy=diffs,
                   H1=dict(rule="predictor - policy at delay 2 >= 15 pp AND paired 95% CI lower bound > 0", **h1, passed=H1),
                   H2_wont_hurt=dict(rule="filter - policy paired 95% CI upper bound >= 0 at every delay", passed=H2))
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1)

    print("success % [95% CI]   (delay steps / ms)")
    for a in ARMS:
        print(f"  {a:9s} " + "  ".join(f"{d}/{d * 50}ms: {cells[f'{a}@{d}']['success_pct']:5.1f} "
                                        f"[{cells[f'{a}@{d}']['ci95'][0]:.0f}-{cells[f'{a}@{d}']['ci95'][1]:.0f}]" for d in DELAYS))
    for k, v in diffs.items():
        print(f"  {k:20s} {v['diff_pp']:+6.1f} pp  CI [{v['ci95'][0]:+.1f}, {v['ci95'][1]:+.1f}]")
    print("H1", "PASS" if H1 else "FAIL (null)", "| H2 (won't hurt)", "PASS" if H2 else "FAIL")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    style = {"policy": ("#555555", "o", "policy alone"), "filter": ("#1b9e77", "s", "policy + fixed filter"),
             "predictor": ("#d95f02", "^", "policy + state predictor"), "oracle": ("#7570b3", "D", "oracle (true undelayed state)")}
    ms = [d * 50 for d in DELAYS]
    for i, a in enumerate(ARMS):
        c, m, lab = style[a]
        y = [cells[f"{a}@{d}"]["success_pct"] for d in DELAYS]
        lo = [y[j] - cells[f"{a}@{d}"]["ci95"][0] for j, d in enumerate(DELAYS)]
        hi = [cells[f"{a}@{d}"]["ci95"][1] - y[j] for j, d in enumerate(DELAYS)]
        ax.errorbar(np.array(ms) + (i - 1.5) * 3, y, yerr=[lo, hi], color=c, marker=m, capsize=3, label=lab)
    ax.axvline(100, color="red", ls=":", lw=1, label="Rung 8 breaking delay (2 steps)")
    ax.set_xticks(ms); ax.set_xticklabels([f"{d} steps\n{d * 50} ms" for d in DELAYS])
    ax.set_ylabel("success rate (%), bootstrap 95% CI"); ax.set_ylim(-5, 105); ax.grid(alpha=0.3)
    ax.set_title(f"Rung 9, in simulation: success vs sensor delay ({len(seeds)} seeds per point)")
    ax.legend(fontsize=8, loc="center right")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "success_vs_delay.png"), dpi=130)


if __name__ == "__main__":
    main()

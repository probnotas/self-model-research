"""Pre-registered Rung 9b analysis: results/episodes.csv -> results/summary.json, results/success_vs_delay.png.

    python rungs/rung9b/analyze.py

Bootstrap as in Rung 9: resample the 50 seeds with replacement, 10,000 resamples,
percentile 95% CI, numpy default_rng(0); paired quantities resample seeds jointly.
"""
import csv
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
ARMS = ("policy", "filter", "predictor", "oracle")
DELAYS = (100, 125, 150, 175, 200)
B = 10000
RUNG9_CI = {  # rungs/rung9/results/summary.json, success % 95% CI, at 2 steps (100 ms) and 4 steps (200 ms)
    100: {"policy": (0, 6), "filter": (0, 0), "predictor": (84, 98), "oracle": (100, 100)},
    200: {"policy": (0, 0), "filter": (0, 0), "predictor": (0, 0), "oracle": (100, 100)},
}


def main():
    rows = list(csv.DictReader(open(os.path.join(OUT, "episodes.csv"))))
    seeds = sorted({int(r["seed"]) for r in rows})
    idx = np.random.default_rng(0).integers(0, len(seeds), (B, len(seeds)))
    S = {}
    for a in ARMS:
        for d in DELAYS:
            m = {int(r["seed"]): r["success"] == "True" for r in rows if r["arm"] == a and int(r["delay_ms"]) == d}
            S[a, d] = np.array([m[s] for s in seeds], float)
    boot = lambda x: x[idx].mean(1)
    ci = lambda x: [float(100 * np.percentile(boot(x), 2.5)), float(100 * np.percentile(boot(x), 97.5))]
    col = lambda a, d, k: [float(r[k]) for r in rows if r["arm"] == a and int(r["delay_ms"]) == d and r[k] != ""]
    cells = {f"{a}@{d}": dict(success_pct=float(100 * S[a, d].mean()), ci95=ci(S[a, d]),
                              fell=sum(r["fell"] == "True" for r in rows if r["arm"] == a and int(r["delay_ms"]) == d),
                              tracking_err_deg=float(np.mean(col(a, d, "tracking_err_deg"))),
                              filter_hold_frac=float(np.mean(col(a, d, "filter_hold_frac"))) if a == "filter" else None,
                              pred_err=float(np.mean(col(a, d, "pred_err_mean"))) if a == "predictor" else None,
                              raw_delayed_err=float(np.mean(col(a, d, "raw_delayed_err_mean"))))
             for a in ARMS for d in DELAYS}

    gap = {}
    for d in DELAYS:
        pol, pre, ora = S["policy", d], S["predictor", d], S["oracle", d]
        den = ora.mean() - pol.mean()
        if den == 0:
            gap[d] = dict(point=None, ci95=None, note="undefined: oracle - policy = 0")
            continue
        bp, bq, bo = boot(pol), boot(pre), boot(ora)
        ok = (bo - bp) != 0
        g = (bq[ok] - bp[ok]) / (bo[ok] - bp[ok])
        gap[d] = dict(point=float((pre.mean() - pol.mean()) / den),
                      ci95=[float(np.percentile(g, 2.5)), float(np.percentile(g, 97.5))], resamples_used=int(ok.sum()))

    pred = {d: cells[f"predictor@{d}"] for d in DELAYS}
    cliff = next((d for d in DELAYS if pred[d]["ci95"][1] < 50), None)
    safe = None
    for d in DELAYS:
        if pred[d]["ci95"][0] >= 80:
            safe = d
        else:
            break
    repro = {f"{a}@{d}": dict(point=cells[f"{a}@{d}"]["success_pct"], rung9_ci=RUNG9_CI[d][a],
                              inside=bool(RUNG9_CI[d][a][0] <= cells[f"{a}@{d}"]["success_pct"] <= RUNG9_CI[d][a][1]))
             for d in (100, 200) for a in ARMS}
    summary = dict(n_seeds=len(seeds), seeds=[seeds[0], seeds[-1]], cells=cells, gap_closed=gap,
                   cliff_point_ms=cliff if cliff is not None else "beyond 200 ms or not reached",
                   safe_operating_limit_ms=safe if safe is not None else "below 100 ms",
                   reproduction=repro, reproduction_all_inside=all(v["inside"] for v in repro.values()))
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1)

    print("REPRODUCTION:", "all inside Rung 9 CIs" if summary["reproduction_all_inside"] else "NOT all inside")
    for k, v in repro.items():
        print(f"  {k:14s} {v['point']:5.1f}  Rung 9 CI {v['rung9_ci']}  {'inside' if v['inside'] else 'OUTSIDE'}")
    print("success % [95% CI]")
    for a in ARMS:
        print(f"  {a:9s} " + "  ".join(f"{d}ms {cells[f'{a}@{d}']['success_pct']:5.1f} [{cells[f'{a}@{d}']['ci95'][0]:.0f}-"
                                        f"{cells[f'{a}@{d}']['ci95'][1]:.0f}]" for d in DELAYS))
    print("gap closed:", {d: (None if v["point"] is None else round(v["point"], 3)) for d, v in gap.items()})
    print("cliff point:", summary["cliff_point_ms"], "| safe-operating limit:", summary["safe_operating_limit_ms"])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style = {"policy": ("#555555", "o", "policy alone"), "filter": ("#1b9e77", "s", "policy + fixed filter"),
             "predictor": ("#d95f02", "^", "policy + state predictor"), "oracle": ("#7570b3", "D", "oracle (true undelayed state)")}
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for a in ARMS:
        c, mk, lab = style[a]
        y = [cells[f"{a}@{d}"]["success_pct"] for d in DELAYS]
        lo = [cells[f"{a}@{d}"]["ci95"][0] for d in DELAYS]; hi = [cells[f"{a}@{d}"]["ci95"][1] for d in DELAYS]
        ax.plot(DELAYS, y, color=c, marker=mk, label=lab)
        ax.fill_between(DELAYS, lo, hi, color=c, alpha=0.15)
    ax.axhline(80, color="#1f5f43", ls="--", lw=1, label="80% (safe-limit rule, CI lower bound)")
    ax.axhline(50, color="#b22222", ls="--", lw=1, label="50% (cliff rule, CI upper bound)")
    ax.set_xticks(DELAYS); ax.set_xticklabels([f"{d} ms\n{d / 50:g} steps" for d in DELAYS])
    ax.set_ylim(-5, 105); ax.set_ylabel("success rate (%), bootstrap 95% CI band"); ax.grid(alpha=0.3)
    ax.set_title(f"Rung 9b, in simulation: success vs sensor delay ({len(seeds)} seeds per point)")
    ax.legend(fontsize=7.5, loc="center left")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "success_vs_delay.png"), dpi=130)


if __name__ == "__main__":
    main()

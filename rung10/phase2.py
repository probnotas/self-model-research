"""Phase 2: the existing detector (D0, command gain) on both Brax bodies -> H1.

    python rung10/phase2.py

Writes <OUT>/phase2.json and figs/phase2_auroc.png. Model seed 0 is primary; 1 and 2 are robustness.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis as AN  # noqa: E402
import common as C  # noqa: E402

FIGS = os.path.join(C.HERE, "figs" if C.SCALE == "full" else "figs_smoke")


def main():
    res = {}
    for body in C.BODIES:
        res[body] = {}
        for seed in C.MODEL_SEEDS:
            sc = AN.Scored(body, seed)
            res[body][seed] = AN.detector_report(sc, "D0")
        r = res[body][C.MODEL_SEEDS[0]]
        au = {t: r["per_type"][t]["auroc"] for t in AN.BODY_TYPES}
        push_fa = r["per_condition"]["push"]["alarm"]["rate"]
        res[body]["H1_body"] = dict(auroc_by_type=au, push_false_alarm=push_fa,
                                    passed=bool(all(np.isfinite(v) and v >= 0.85 for v in au.values())
                                                and push_fa is not None and push_fa <= 0.10))
        print(f"{body}: D0 AUROC {au} | push FA {push_fa} | nominal FA {r['per_condition']['nominal']['alarm']['rate']} "
              f"| H1 {'PASS' if res[body]['H1_body']['passed'] else 'FAIL'}", flush=True)
    res["H1"] = dict(passed=all(res[b]["H1_body"]["passed"] for b in C.BODIES),
                     rule="each body: D0 AUROC >= 0.85 for payload, weak, stiff (sizes pooled) AND push false alarm <= 10%")
    json.dump(res, open(os.path.join(C.OUT, "phase2.json"), "w"), indent=1, default=float)
    plot(res)
    print("H1", "PASS" if res["H1"]["passed"] else "FAIL", "| PHASE 2 done")


def plot(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(FIGS, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, body in zip(axes, C.BODIES):
        r = res[body][C.MODEL_SEEDS[0]]["per_condition"]
        conds = [c for c in C.CONDITIONS if c != "nominal"]
        y = [r[c]["auroc_vs_nominal"]["auroc"] for c in conds]
        lo = [y[i] - r[c]["auroc_vs_nominal"]["ci95"][0] for i, c in enumerate(conds)]
        hi = [r[c]["auroc_vs_nominal"]["ci95"][1] - y[i] for i, c in enumerate(conds)]
        cols = ["#d95f02" if C.TYPE(c) in AN.BODY_TYPES else "#7f7f7f" for c in conds]
        ax.bar(range(len(conds)), y, yerr=[lo, hi], color=cols, capsize=2)
        ax.axhline(0.85, color="k", ls="--", lw=1); ax.axhline(0.5, color="grey", lw=0.8)
        ax.set_xticks(range(len(conds))); ax.set_xticklabels(conds, rotation=60, ha="right", fontsize=8)
        ax.set_title(f"{body}: existing detector (command gain)"); ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("AUROC vs nominal (95% CI)\norange = body change, grey = control")
    fig.suptitle("Rung 10 Phase 2, in simulation: does the pendulum detector transfer? (dashed = 0.85 bar)")
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "phase2_auroc.png"), dpi=130)


if __name__ == "__main__":
    main()

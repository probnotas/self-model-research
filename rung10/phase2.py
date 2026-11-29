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
        res[body] = {"adequacy": AN.adequacy(body)}
        for seed in C.MODEL_SEEDS:
            sc = AN.Scored(body, seed)
            res[body][seed] = AN.detector_report(sc, "D0")
        r = res[body][C.MODEL_SEEDS[0]]
        types = C.body_types(body)
        au = {t: r["per_type"][t]["auroc"] for t in types}
        push_fa = r["per_condition"]["push"]["alarm"]["rate"]
        conf = res[body]["adequacy"]["confirmatory"]
        res[body]["H1_body"] = dict(auroc_by_type=au, push_false_alarm=push_fa, confirmatory=conf,
                                    passed=bool(all(np.isfinite(v) and v >= 0.85 for v in au.values())
                                                and push_fa is not None and push_fa <= 0.10))
        print(f"{body}: upright {res[body]['adequacy']['upright_fraction']:.0%} "
              f"({'confirmatory' if conf else 'EXPLORATORY ONLY, below 70%'}) | D0 AUROC {au} | push FA {push_fa} "
              f"| nominal FA {r['per_condition']['nominal']['alarm']['rate']} | H1 {'PASS' if res[body]['H1_body']['passed'] else 'FAIL'}",
              flush=True)
    confirm = [b for b in C.BODIES if res[b]["adequacy"]["confirmatory"]]
    res["H1"] = dict(confirmatory_bodies=confirm,
                     passed=bool(confirm) and all(res[b]["H1_body"]["passed"] for b in confirm),
                     complete=len(confirm) == len(C.BODIES),
                     rule="each confirmatory body: D0 AUROC >= 0.85 for each body-change type (sizes pooled) AND push false "
                          "alarm <= 10%; bodies below 70% upright are exploratory only (Amendment 1.3)")
    json.dump(res, open(os.path.join(C.OUT, "phase2.json"), "w"), indent=1, default=float)
    plot(res)
    print("H1", ("PASS" if res["H1"]["passed"] else "FAIL") + ("" if res["H1"]["complete"] else f" (judged on {confirm} only)"),
          "| PHASE 2 done")


def plot(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(FIGS, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, body in zip(axes, C.BODIES):
        r = res[body][C.MODEL_SEEDS[0]]["per_condition"]
        conds = [c for c in C.conditions(body) if c != "nominal"]
        y = [r[c]["auroc_vs_nominal"]["auroc"] for c in conds]
        lo = [y[i] - r[c]["auroc_vs_nominal"]["ci95"][0] for i, c in enumerate(conds)]
        hi = [r[c]["auroc_vs_nominal"]["ci95"][1] - y[i] for i, c in enumerate(conds)]
        cols = ["#d95f02" if C.TYPE(c) in C.body_types(body) else "#7f7f7f" for c in conds]
        ax.bar(range(len(conds)), y, yerr=[lo, hi], color=cols, capsize=2)
        ax.axhline(0.85, color="k", ls="--", lw=1); ax.axhline(0.5, color="grey", lw=0.8)
        ax.set_xticks(range(len(conds))); ax.set_xticklabels(conds, rotation=60, ha="right", fontsize=8)
        ax.set_title(f"{body}: existing detector (command gain)"
                     + ("" if res[body]["adequacy"]["confirmatory"] else " [EXPLORATORY]")); ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("AUROC vs nominal (95% CI)\norange = body change, grey = control")
    fig.suptitle("Rung 10 Phase 2, in simulation: does the pendulum detector transfer? (dashed = 0.85 bar)")
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "phase2_auroc.png"), dpi=130)


if __name__ == "__main__":
    main()

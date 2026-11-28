"""Phase 3: imagination error (A) vs inverse-dynamics mismatch (B) vs state residual (C) -> H2, H3, classifier.

    python rung10/phase3.py

Writes <OUT>/phase3.json and figs/{phase3_auroc,phase3_h3_strip,phase3_confusion}.png.
Model seed 0 is primary; seeds 1 and 2 are reported as robustness.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis as AN  # noqa: E402
import common as C  # noqa: E402

FIGS = os.path.join(C.HERE, "figs" if C.SCALE == "full" else "figs_smoke")
SIGS = ("A", "B", "C", "AB", "D0")
CLASSES = ("payload", "weak", "stiff", "push", "delay")
FEATS = ("A", "B", "C", "D0", "motion")


def body_analysis(body, seed):
    sc = AN.Scored(body, seed)
    out = dict(signals={s: AN.detector_report(sc, s) for s in SIGS})
    up, nom = sc.up["test"], (sc.cond == "nominal") & sc.up["test"]
    E = {s: sc.signal(s) for s in SIGS}
    out["A_vs_B"], out["AB_vs_best"] = {}, {}
    for t in AN.BODY_TYPES:
        pos = (sc.typ == t) & up
        out["A_vs_B"][t] = AN.paired_diff(E["A"][pos], E["A"][nom], E["B"][pos], E["B"][nom])
        best = max(("A", "B"), key=lambda s: np.nan_to_num(out["signals"][s]["per_type"][t]["auroc"], nan=-1))
        out["AB_vs_best"][t] = dict(best_single=best, **AN.paired_diff(E["AB"][pos], E["AB"][nom], E[best][pos], E[best][nom]))
    sig_A = [t for t, d in out["A_vs_B"].items() if np.isfinite(d["diff"]) and d["diff"] > 0 and d["ci95"][0] > 0]
    sig_B = [t for t, d in out["A_vs_B"].items() if np.isfinite(d["diff"]) and d["diff"] < 0 and d["ci95"][1] < 0]
    out["H2_body"] = dict(A_significantly_better=sig_A, B_significantly_better=sig_B, crossover=bool(sig_A and sig_B),
                          predicted={"weak": "B", "stiff": "B", "payload": "A"},
                          prediction_held={t: ("A" if t in sig_A else "B" if t in sig_B else "neither (CI includes 0)")
                                           == {"weak": "B", "stiff": "B", "payload": "A"}[t] for t in AN.BODY_TYPES})
    # H3: one-sided AUROC of the signed late z (higher = body change); inverted if CI entirely below 0.5
    late = {f: sc.late(f) for f in ("A", "C", "motion", "B", "D0")}
    out["late_z"] = {f: v.tolist() for f, v in late.items()}
    out["H3"] = {}
    for t in AN.BODY_TYPES:
        pos = (sc.typ == t) & up
        row = {}
        for f in ("C", "A", "motion"):
            a = AN.boot_auroc(late[f][pos], late[f][nom])
            row[f] = dict(**a, inverted=bool(np.isfinite(a["ci95"][1]) and a["ci95"][1] < 0.5),
                          median_late_z=float(np.median(late[f][pos])) if pos.any() else float("nan"))
        out["H3"][t] = row
    # pattern classifier: train on classifier seeds, test on test seeds (upright, non-nominal)
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import confusion_matrix, balanced_accuracy_score
    ctyp = np.array([s["type"] for s in sc.clf_sp])
    Xtr = np.stack([sc.late(f, "clf") for f in FEATS], 1); mtr = (ctyp != "nominal") & sc.up["clf"]
    Xte = np.stack([late[f] for f in FEATS], 1); mte = (sc.typ != "nominal") & up
    if len(set(ctyp[mtr])) < 2 or not mte.any():
        out["classifier"] = dict(classes=list(CLASSES), confusion=np.zeros((5, 5), int).tolist(), balanced_accuracy=float("nan"),
                                 ci95=[float("nan"), float("nan")], separates=False, features=list(FEATS),
                                 note="not computable: too few upright classifier-training or test episodes")
        out["types"] = sc.typ.tolist(); out["conds"] = sc.cond.tolist(); out["upright"] = up.tolist()
        return out
    scaler = StandardScaler().fit(Xtr[mtr])
    clf = LogisticRegression(max_iter=2000).fit(scaler.transform(Xtr[mtr]), ctyp[mtr])
    pred = clf.predict(scaler.transform(Xte[mte])); truth = sc.typ[mte]
    rng = np.random.default_rng(0); bs = []
    for _ in range(AN.B_BOOT):
        i = np.concatenate([rng.choice(np.where(truth == c)[0], (truth == c).sum()) for c in CLASSES if (truth == c).any()])
        bs.append(balanced_accuracy_score(truth[i], pred[i]))
    out["classifier"] = dict(classes=list(CLASSES), confusion=confusion_matrix(truth, pred, labels=list(CLASSES)).tolist(),
                             balanced_accuracy=float(balanced_accuracy_score(truth, pred)),
                             ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                             separates=bool(np.percentile(bs, 2.5) > 0.20), features=list(FEATS))
    out["types"] = sc.typ.tolist(); out["conds"] = sc.cond.tolist(); out["upright"] = up.tolist()
    return out


def main():
    res = {}
    for body in C.BODIES:
        res[body] = {"primary": body_analysis(body, C.MODEL_SEEDS[0])}
        res[body]["robustness"] = {}
        for seed in C.MODEL_SEEDS[1:]:
            r = body_analysis(body, seed)
            res[body]["robustness"][seed] = {s: {t: r["signals"][s]["per_type"][t]["auroc"] for t in AN.BODY_TYPES} for s in SIGS}
        p = res[body]["primary"]
        print(f"{body}: AUROC per type " + " | ".join(
            f"{s}: " + ", ".join(f"{t} {p['signals'][s]['per_type'][t]['auroc']:.2f}" for t in AN.BODY_TYPES) for s in SIGS))
        print(f"   H2 crossover {p['H2_body']['crossover']} (A better: {p['H2_body']['A_significantly_better']}, "
              f"B better: {p['H2_body']['B_significantly_better']}) | classifier bal. acc {p['classifier']['balanced_accuracy']:.2f} "
              f"{p['classifier']['ci95']}", flush=True)
    res["H2"] = dict(passed=any(res[b]["primary"]["H2_body"]["crossover"] for b in C.BODIES))
    c_inv = [(b, t) for b in C.BODIES for t in AN.BODY_TYPES if res[b]["primary"]["H3"][t]["C"]["inverted"]]
    res["H3"] = dict(C_inverted_cases=c_inv,
                     A_also_inverted=[(b, t) for b, t in c_inv if res[b]["primary"]["H3"][t]["A"]["inverted"]],
                     testable=bool(c_inv))
    res["H3"]["passed"] = bool(res["H3"]["A_also_inverted"])
    json.dump(res, open(os.path.join(C.OUT, "phase3.json"), "w"), indent=1, default=float)
    plots(res)
    print("H2", "PASS" if res["H2"]["passed"] else "FAIL", "| H3",
          ("PASS" if res["H3"]["passed"] else "FAIL") if res["H3"]["testable"] else "UNTESTABLE (C inverted nowhere)",
          "| PHASE 3 done")


def plots(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(FIGS, exist_ok=True)
    col = {"A": "#d95f02", "B": "#1b9e77", "C": "#7570b3", "AB": "#e7298a", "D0": "#666666"}
    lab = {"A": "A imagination error (JEPA)", "B": "B inverse-dynamics mismatch", "C": "C state residual",
           "AB": "A+B", "D0": "D0 command gain (existing)"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, body in zip(axes, C.BODIES):
        p = res[body]["primary"]["signals"]
        for j, s in enumerate(SIGS):
            y = [p[s]["per_type"][t]["auroc"] for t in AN.BODY_TYPES]
            lo = [y[i] - p[s]["per_type"][t]["ci95"][0] for i, t in enumerate(AN.BODY_TYPES)]
            hi = [p[s]["per_type"][t]["ci95"][1] - y[i] for i, t in enumerate(AN.BODY_TYPES)]
            ax.bar(np.arange(3) + (j - 2) * 0.16, y, 0.16, yerr=[lo, hi], color=col[s], label=lab[s], capsize=2)
        ax.axhline(0.85, color="k", ls="--", lw=1); ax.axhline(0.5, color="grey", lw=0.8)
        ax.set_xticks(range(3)); ax.set_xticklabels(["payload", "weak motor", "stiffness"]); ax.set_title(body); ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("AUROC, body change vs nominal (95% CI)"); axes[1].legend(fontsize=7, loc="lower right")
    fig.suptitle("Rung 10, in simulation: which signal catches which body change?")
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "phase3_auroc.png"), dpi=130)

    # H3: quiet-body style strip plot (one dot per episode, signed late z, grouped by condition)
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), sharey="row")
    groups = ("nominal", "payload", "weak", "stiff", "push", "delay")
    for r_, body in enumerate(C.BODIES):
        p = res[body]["primary"]; typ = np.array(p["types"]); upm = np.array(p["upright"])
        for c_, f in enumerate(("motion", "C", "A")):
            ax = axes[r_, c_]; z = np.array(p["late_z"][f])
            for g_, g in enumerate(groups):
                m = (typ == g) & upm
                ax.scatter(g_ + np.random.default_rng(g_).uniform(-0.25, 0.25, m.sum()), z[m], s=8, alpha=0.6,
                           color="#d95f02" if g in AN.BODY_TYPES else "#555555")
            ax.axhline(0, color="k", lw=0.8); ax.set_xticks(range(len(groups))); ax.set_xticklabels(groups, fontsize=8)
            ax.set_title(f"{body}: {dict(motion='raw motion ||s-s_prev||', C='C state residual', A='A latent residual')[f]}", fontsize=9)
        axes[r_, 0].set_ylabel("signed late z vs healthy\n(below 0 = quieter / lower error)")
    fig.suptitle("Rung 10 H3, in simulation: does a body change lower the error (inverted signature)?")
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "phase3_h3_strip.png"), dpi=130)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, body in zip(axes, C.BODIES):
        cl = res[body]["primary"]["classifier"]; M = np.array(cl["confusion"])
        ax.imshow(M, cmap="Blues")
        for i in range(5):
            for j in range(5):
                ax.text(j, i, M[i, j], ha="center", va="center", fontsize=9)
        ax.set_xticks(range(5)); ax.set_yticks(range(5)); ax.set_xticklabels(CLASSES, rotation=30); ax.set_yticklabels(CLASSES)
        ax.set_xlabel("predicted"); ax.set_ylabel("true")
        ax.set_title(f"{body}: balanced acc {cl['balanced_accuracy']:.2f} ({cl['ci95'][0]:.2f} to {cl['ci95'][1]:.2f})", fontsize=9)
    fig.suptitle("Rung 10, in simulation: can the signal pattern tell the conditions apart? (chance 0.20)")
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "phase3_confusion.png"), dpi=130)


if __name__ == "__main__":
    main()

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
CLASSES = ("payload", "weak", "stiff/damp", "push", "delay")
CLS = lambda t: "stiff/damp" if t in ("stiff", "damp") else t
FEATS = ("A", "B", "C", "D0", "motion")


def body_analysis(body, seed):
    sc = AN.Scored(body, seed)
    types = C.body_types(body)
    out = dict(types_body=list(types), signals={s: AN.detector_report(sc, s) for s in SIGS})
    up, nom = sc.up["test"], (sc.cond == "nominal") & sc.up["test"]
    E = {s: sc.signal(s) for s in SIGS}
    out["A_vs_B"], out["AB_vs_best"] = {}, {}
    for t in types:
        pos = (sc.typ == t) & up
        out["A_vs_B"][t] = AN.paired_diff(E["A"][pos], E["A"][nom], E["B"][pos], E["B"][nom])
        best = max(("A", "B"), key=lambda s: np.nan_to_num(out["signals"][s]["per_type"][t]["auroc"], nan=-1))
        out["AB_vs_best"][t] = dict(best_single=best, **AN.paired_diff(E["AB"][pos], E["AB"][nom], E[best][pos], E[best][nom]))
    # exploratory: A vs B on the controls
    out["A_vs_B_controls_exploratory"] = {c: AN.paired_diff(E["A"][(sc.cond == c) & up], E["A"][nom], E["B"][(sc.cond == c) & up], E["B"][nom])
                                          for c in ("push", "delay_50", "delay_100")}
    late = {f: sc.late(f) for f in ("A", "C", "motion", "B", "D0")}
    out["late_z"] = {f: v.tolist() for f, v in late.items()}
    out["_late_masks"] = {t: ((sc.typ == t) & up) for t in types}
    out["_late"] = late; out["_nom"] = nom
    # pattern classifier: train on classifier seeds, test on test seeds (upright, non-nominal)
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import confusion_matrix, balanced_accuracy_score
    ctyp = np.array([CLS(s["type"]) for s in sc.clf_sp])
    Xtr = np.stack([sc.late(f, "clf") for f in FEATS], 1); mtr = (ctyp != "nominal") & sc.up["clf"]
    Xte = np.stack([late[f] for f in FEATS], 1); mte = (sc.typ != "nominal") & up
    if len(set(ctyp[mtr])) < 2 or not mte.any():
        out["classifier"] = dict(classes=list(CLASSES), chance=0.20, confusion=np.zeros((5, 5), int).tolist(), balanced_accuracy=float("nan"),
                                 ci95=[float("nan"), float("nan")], separates=False, features=list(FEATS),
                                 note="not computable: too few upright classifier-training or test episodes")
        out["types"] = sc.typ.tolist(); out["conds"] = sc.cond.tolist(); out["upright"] = up.tolist()
        return out
    scaler = StandardScaler().fit(Xtr[mtr])
    clf = LogisticRegression(max_iter=2000).fit(scaler.transform(Xtr[mtr]), ctyp[mtr])
    pred = clf.predict(scaler.transform(Xte[mte])); truth = np.array([CLS(t) for t in sc.typ[mte]])
    rng = np.random.default_rng(0); bs = []
    for _ in range(AN.B_BOOT):
        i = np.concatenate([rng.choice(np.where(truth == c)[0], (truth == c).sum()) for c in CLASSES if (truth == c).any()])
        bs.append(balanced_accuracy_score(truth[i], pred[i]))
    out["classifier"] = dict(classes=list(CLASSES), chance=0.20, split="by seed: train 1030000+, test 1040000+",
                             confusion=confusion_matrix(truth, pred, labels=list(CLASSES)).tolist(),
                             balanced_accuracy=float(balanced_accuracy_score(truth, pred)),
                             ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                             separates=bool(np.percentile(bs, 2.5) > 0.20), features=list(FEATS))
    out["types"] = sc.typ.tolist(); out["conds"] = sc.cond.tolist(); out["upright"] = up.tolist()
    return out


def holm(pvals, alpha=0.05):
    """Holm-Bonferroni: dict key -> significant (bool)."""
    items = sorted(((p, k) for k, p in pvals.items() if np.isfinite(p)))
    sig, m = {k: False for k in pvals}, len(items)
    for i, (p, k) in enumerate(items):
        if p <= alpha / (m - i):
            sig[k] = True
        else:
            break
    return sig


def main():
    res, adequ = {}, {b: AN.adequacy(b) for b in C.BODIES}
    for body in C.BODIES:
        res[body] = {"adequacy": adequ[body], "primary": body_analysis(body, C.MODEL_SEEDS[0]), "robustness": {}}
        for seed in C.MODEL_SEEDS[1:]:
            r = body_analysis(body, seed)
            res[body]["robustness"][seed] = {s: {t: r["signals"][s]["per_type"][t]["auroc"] for t in C.body_types(body)} for s in SIGS}
    confirm = [b for b in C.BODIES if adequ[b]["confirmatory"]]
    # ---- H2: Holm over the primary family (A vs B per body-change type, confirmatory bodies)
    fam = {(b, t): res[b]["primary"]["A_vs_B"][t]["p"] for b in confirm for t in C.body_types(b)}
    sig = holm(fam)
    pred = lambda t: "B" if t in ("weak", "stiff", "damp") else "A"
    for b in C.BODIES:
        P = res[b]["primary"]
        rows = {}
        for t in C.body_types(b):
            d = P["A_vs_B"][t]; s_ = sig.get((b, t), False)
            winner = ("A" if d["diff"] > 0 else "B") if s_ else "neither (not Holm-significant)"
            rows[t] = dict(diff=d["diff"], ci95=d["ci95"], p=d["p"], holm_significant=s_, winner=winner,
                           predicted=pred(t), prediction_held=winner == pred(t))
        P["H2_body"] = dict(primary_tests=rows, confirmatory=b in confirm,
                            crossover=bool(any(r["winner"] == "A" for r in rows.values()) and any(r["winner"] == "B" for r in rows.values())))
    res["H2"] = dict(family=[f"{b}:{t}" for b, t in fam], alpha=0.05, correction="Holm-Bonferroni",
                     passed=any(res[b]["primary"]["H2_body"]["crossover"] for b in confirm), confirmatory_bodies=confirm)
    # ---- H3 (Amendment 1.2): reference cases = C inverted; CI level 1 - 0.05/k
    def inverted(b, t, f, level):
        P = res[b]["primary"]; m = P["_late_masks"][t]
        a = AN.boot_auroc(P["_late"][f][m], P["_late"][f][P["_nom"]], level=level)
        return dict(**a, inverted=bool(np.isfinite(a["auroc"]) and a["auroc"] <= 0.40 and a["ci95"][1] < 0.50))
    cases = [(b, t) for b in confirm for t in C.body_types(b)]
    k0 = len(cases)
    ref = [(b, t) for b, t in cases if inverted(b, t, "C", 1 - 0.05 / max(k0, 1))["inverted"]]
    k = len(ref)
    H3 = dict(candidate_cases=k0, reference_cases=[f"{b}:{t}" for b, t in ref], k=k, detail={})
    for b in C.BODIES:
        for t in C.body_types(b):
            lvl = 1 - 0.05 / max(k, 1)
            H3["detail"][f"{b}:{t}"] = {f: inverted(b, t, f, lvl) for f in ("C", "A", "motion")}
    a_inv = [f"{b}:{t}" for b, t in ref if H3["detail"][f"{b}:{t}"]["A"]["inverted"]]
    H3["A_inverted_in_reference"] = a_inv
    H3["verdict"] = "NULL (no raw-state inversion to carry over)" if k == 0 else ("PASS" if a_inv else "FAIL")
    H3["note"] = ("reference cases selected with a (1 - 0.05/%d) CI over all %d confirmatory body x type cases; "
                  "A tested in the k reference cases with a (1 - 0.05/k) CI" % (max(k0, 1), k0))
    res["H3"] = H3
    for b in C.BODIES:
        for key in ("_late_masks", "_late", "_nom"):
            res[b]["primary"].pop(key)
        p = res[b]["primary"]
        print(f"{b} ({'confirmatory' if b in confirm else 'EXPLORATORY'}): AUROC per type " + " | ".join(
            f"{s}: " + ", ".join(f"{t} {p['signals'][s]['per_type'][t]['auroc']:.2f}" for t in C.body_types(b)) for s in SIGS))
        print(f"   H2 crossover {p['H2_body']['crossover']} | classifier bal. acc {p['classifier']['balanced_accuracy']:.2f} "
              f"{p['classifier']['ci95']} (chance 0.20)", flush=True)
    json.dump(res, open(os.path.join(C.OUT, "phase3.json"), "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))
    plots(res)
    print("H2", "PASS" if res["H2"]["passed"] else "FAIL", "| H3", H3["verdict"], "| PHASE 3 done")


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
            bt = C.body_types(body)
            y = [p[s]["per_type"][t]["auroc"] for t in bt]
            lo = [y[i] - p[s]["per_type"][t]["ci95"][0] for i, t in enumerate(bt)]
            hi = [p[s]["per_type"][t]["ci95"][1] - y[i] for i, t in enumerate(bt)]
            ax.bar(np.arange(3) + (j - 2) * 0.16, y, 0.16, yerr=[lo, hi], color=col[s], label=lab[s], capsize=2)
        ax.axhline(0.85, color="k", ls="--", lw=1); ax.axhline(0.5, color="grey", lw=0.8)
        ax.set_xticks(range(3)); ax.set_xticklabels(["payload", "weak motor", "damping" if body == "ant" else "stiffness"])
        ax.set_title(body + ("" if res[body]["adequacy"]["confirmatory"] else " [EXPLORATORY]")); ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("AUROC, body change vs nominal (95% CI)"); axes[1].legend(fontsize=7, loc="lower right")
    fig.suptitle("Rung 10, in simulation: which signal catches which body change?")
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "phase3_auroc.png"), dpi=130)

    # H3: quiet-body style strip plot (one dot per episode, signed late z, grouped by condition)
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), sharey="row")
    groups = ("nominal", "payload", "weak", "stiff/damp", "push", "delay")
    for r_, body in enumerate(C.BODIES):
        p = res[body]["primary"]; typ = np.array([CLS(t) for t in p["types"]]); upm = np.array(p["upright"])
        for c_, f in enumerate(("motion", "C", "A")):
            ax = axes[r_, c_]; z = np.array(p["late_z"][f])
            for g_, g in enumerate(groups):
                m = (typ == g) & upm
                ax.scatter(g_ + np.random.default_rng(g_).uniform(-0.25, 0.25, m.sum()), z[m], s=8, alpha=0.6,
                           color="#d95f02" if g in ("payload", "weak", "stiff/damp") else "#555555")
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
        ax.set_title(f"{body}: balanced acc {cl['balanced_accuracy']:.2f} ({cl['ci95'][0]:.2f} to {cl['ci95'][1]:.2f}); chance 0.20", fontsize=9)
    fig.suptitle("Rung 10, in simulation: can the signal pattern tell the conditions apart? (chance 0.20)")
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "phase3_confusion.png"), dpi=130)


if __name__ == "__main__":
    main()

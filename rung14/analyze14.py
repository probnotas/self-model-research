"""Rung 14 analysis (simulation only). Reads results/heldout.json, writes results/analysis.json and figs/.
Decision metric: score_cur = 1 - median R2_wrench (6D wrench at the hand), with current. Fixed in RUNG14.md."""
import json, os
import numpy as np
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
BODY = ["weak_motor", "joint_friction", "link_mass"]
WORLD = ["bump", "pull", "heavy_object", "slip"]
CONDS = ["healthy"] + BODY + WORLD
B = 2000


def auc(pos, neg):
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    return float(roc_auc_score(y, np.r_[pos, neg]))


def boot_ci(pos, neg, rng):
    v = [auc(rng.choice(pos, len(pos)), rng.choice(neg, len(neg))) for _ in range(B)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def main():
    D = json.load(open(os.path.join(HERE, "results", "heldout.json")))
    E = D["episodes"]
    by = {c: [e for e in E if e["cond"] == c] for c in CONDS}
    col = lambda c, k: np.array([e[k] for e in by[c]])
    rng = np.random.default_rng(0)
    out = dict(n={c: len(by[c]) for c in CONDS})

    feats = ["score_cur", "score_cmd", "maxshare", "persist", "score_force3", "score_basesub"]
    out["overall"] = {}
    for f in feats:
        pos = np.concatenate([col(c, f) for c in BODY]); neg = np.concatenate([col(c, f) for c in WORLD])
        out["overall"][f] = dict(auroc=auc(pos, neg), ci95=boot_ci(pos, neg, rng))
    out["pairs"] = {f: {f"{b}|{w}": auc(col(b, f), col(w, f)) for b in BODY for w in WORLD}
                    for f in ["score_cur", "score_cmd", "score_force3"]}
    out["body_vs_healthy"] = {f: {b: auc(col(b, f), col("healthy", f)) for b in BODY}
                              for f in ["score_cur", "score_force3"]}

    # leave-one-fault-out detection (score_cur): threshold = 10th percentile of the other two body faults
    lofo = {}
    world_all = np.concatenate([col(c, "score_cur") for c in WORLD])
    for f in BODY:
        others = np.concatenate([col(c, "score_cur") for c in BODY if c != f])
        th = float(np.percentile(others, 10))
        lofo[f] = dict(threshold=th, detection=float((col(f, "score_cur") >= th).mean()),
                       world_false_alarm=float((world_all >= th).mean()),
                       world_false_alarm_by_event={w: float((col(w, "score_cur") >= th).mean()) for w in WORLD},
                       healthy_false_alarm=float((col("healthy", "score_cur") >= th).mean()))
    out["lofo"] = lofo

    # per-joint view of body faults
    out["body_by_joint"] = {b: {str(j): dict(n=int((col(b, "joint") == j).sum()),
                                             median_score=float(np.median(col(b, "score_cur")[col(b, "joint") == j]))
                                             if (col(b, "joint") == j).any() else None,
                                             median_size=float(np.median(col(b, "size")[col(b, "joint") == j]))
                                             if (col(b, "joint") == j).any() else None)
                                for j in range(1, 7)} for b in BODY}
    out["size_median"] = {c: float(np.median(col(c, "size"))) for c in CONDS}
    out["median"] = {c: {f: float(np.median(col(c, f))) for f in feats + ["rnorm_win"]} for c in CONDS}
    out["track_max_median"] = {c: float(np.median(col(c, "track_max"))) for c in CONDS}
    out["ik_err_max"] = float(max(e["ik_err"] for e in E))

    o = out["overall"]["score_cur"]
    go_auc = o["auroc"] >= 0.85 and o["ci95"][0] > 0.70
    go_lofo = all(v["detection"] >= 0.90 for v in lofo.values())
    out["decision"] = dict(auroc_pass=bool(go_auc), lofo_pass=bool(go_lofo), go=bool(go_auc and go_lofo))
    json.dump(out, open(os.path.join(HERE, "results", "analysis.json"), "w"), indent=1)

    # figure: median R2_wrench per episode, by condition
    os.makedirs(os.path.join(HERE, "figs"), exist_ok=True)
    for f, name, lab in [("score_cur", "r2_wrench_by_condition.png", "median R2_wrench (6D wrench, with current)"),
                         ("score_force3", "r2_force3_by_condition_exploratory.png",
                          "median R2, 3D force only (EXPLORATORY)")]:
        fig, ax = plt.subplots(figsize=(9, 4.2))
        for k, c in enumerate(CONDS):
            y = 1 - col(c, f)
            x = k + rng.uniform(-0.18, 0.18, len(y))
            color = "#7a7a7a" if c == "healthy" else ("#c0392b" if c in BODY else "#2471a3")
            ax.scatter(x, y, s=14, alpha=0.7, color=color)
            ax.hlines(np.median(y), k - 0.3, k + 0.3, color="k", lw=1.5)
        ax.set_xticks(range(len(CONDS))); ax.set_xticklabels([c.replace("_", "\n") for c in CONDS], fontsize=8)
        ax.set_ylabel(lab); ax.set_title(f"Rung 14 held-out (simulation only). red = body, blue = world", fontsize=10)
        fig.tight_layout(); fig.savefig(os.path.join(HERE, "figs", name), dpi=130); plt.close(fig)
    print(json.dumps(dict(overall=out["overall"], lofo=lofo, decision=out["decision"]), indent=1))


if __name__ == "__main__":
    main()

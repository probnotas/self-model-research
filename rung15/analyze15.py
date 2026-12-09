"""Rung 15 analysis (simulation only). Features per (episode, horizon n) for the target robot (robot 0).

Preregistered (RUNG15.md):
  recurrence(n) = fraction of distinct rooms in robot 0's first n visits whose room-mean residual exceeds the
                  healthy 95th percentile for that room (tuning healthy fleet runs, per-visit values).
  contrast(n)   = mean over those rooms of [robot 0 room mean - median over fleet robots (all 5, robot 0
                  included) of their room mean, each robot using only its own first n visits to that room].
  combined(n)   = logistic regression on (recurrence, contrast), standardized, sklearn default C=1, fit on
                  tuning-seed body vs world episodes, one model per horizon, frozen before held-out.
Exploratory (two-sided, because detector B goes DOWN for weak and damp; see RUNG15.md):
  recurrence2   = fraction of rooms with room mean outside [healthy 2.5th, 97.5th] percentile
  contrast_abs  = mean over rooms of |contrast|
  combined2     = logistic on (recurrence2, contrast_abs), fit the same way.
"""
import json, os, sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
BODYC = ["weak", "damp", "payload", "weak_slope"]
WORLDC = ["fric_local", "fric_global", "force_local"]
CONDS = ["healthy"] + BODYC + WORLDC
HORIZONS = (1, 2, 4, 8, 12)
B = 2000


def feats(rec, st, n):
    V, RM = np.array(rec["V"]), np.array(rec["RM"])          # (E, 5, 12)
    p95, lo, hi = (st[k] for k in ("healthy_room_p95", "healthy_room_p025", "healthy_room_p975"))
    out = []
    for e in range(len(V)):
        rm_mean = []                                            # per robot: room -> mean of first-n visits
        for r in range(V.shape[1]):
            d = {}
            for v in range(n):
                if np.isfinite(V[e, r, v]):
                    d.setdefault(int(RM[e, r, v]), []).append(V[e, r, v])
            rm_mean.append({k: float(np.mean(x)) for k, x in d.items()})
        own = rm_mean[0]
        if not own:
            out.append([np.nan] * 4); continue
        rec1 = np.mean([own[k] > p95[str(k)] for k in own])
        rec2 = np.mean([(own[k] > hi[str(k)]) or (own[k] < lo[str(k)]) for k in own])
        con = [own[k] - np.median([m[k] for m in rm_mean if k in m]) for k in own]
        out.append([rec1, float(np.mean(con)), rec2, float(np.mean(np.abs(con)))])
    return np.array(out)


def table(fleet, st):
    return {n: {c: feats(fleet[c], st, n) for c in CONDS} for n in HORIZONS}


def auc(pos, neg):
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    return float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]))


def ci(pos, neg, rng):
    v = [auc(rng.choice(pos, len(pos)), rng.choice(neg, len(neg))) for _ in range(B)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def main():
    st = json.load(open(os.path.join(RES, "strengths.json")))
    tune = table(json.load(open(os.path.join(RES, "fleet_tune.json"))), st)
    models = {}
    for n in HORIZONS:
        X = np.concatenate([tune[n][c] for c in BODYC + WORLDC])
        y = np.r_[np.ones(sum(len(tune[n][c]) for c in BODYC)), np.zeros(sum(len(tune[n][c]) for c in WORLDC))]
        ok = np.all(np.isfinite(X), 1)
        for name, cols in (("combined", [0, 1]), ("combined2", [2, 3])):
            Z = X[ok][:, cols]; mu, sd = Z.mean(0), Z.std(0) + 1e-9
            lr = LogisticRegression().fit((Z - mu) / sd, y[ok])
            models[(n, name)] = dict(mu=mu.tolist(), sd=sd.tolist(), coef=lr.coef_[0].tolist(),
                                     intercept=float(lr.intercept_[0]), cols=cols)
    json.dump({f"{n}|{k}": v for (n, k), v in models.items()}, open(os.path.join(RES, "logistic_frozen.json"), "w"),
              indent=1)
    if len(sys.argv) > 1 and sys.argv[1] == "fit_only":
        print("logistic models frozen:", json.dumps({f"{n}|{k}": v for (n, k), v in models.items()}, indent=0))
        return

    held = table(json.load(open(os.path.join(RES, "fleet_heldout.json"))), st)
    rng = np.random.default_rng(0)

    def score(n, name, F):
        m = models[(n, name)]
        Z = (F[:, m["cols"]] - np.array(m["mu"])) / np.array(m["sd"])
        return Z @ np.array(m["coef"]) + m["intercept"]

    S = {n: {c: dict(recurrence=held[n][c][:, 0], contrast=held[n][c][:, 1], combined=score(n, "combined", held[n][c]),
                     recurrence2=held[n][c][:, 2], contrast_abs=held[n][c][:, 3],
                     combined2=score(n, "combined2", held[n][c])) for c in CONDS} for n in HORIZONS}
    out = dict(strengths=st["chosen"], ratio=st["chosen_ratio"], horizons={})
    for n in HORIZONS:
        h = {}
        for f in ("recurrence", "contrast", "combined", "recurrence2", "contrast_abs", "combined2"):
            pos = np.concatenate([S[n][c][f] for c in BODYC]); neg = np.concatenate([S[n][c][f] for c in WORLDC])
            h[f] = dict(auroc=auc(pos, neg), ci95=ci(pos, neg, rng) if f in ("combined", "combined2") else None,
                        pairs={f"{b}|{w}": auc(S[n][b][f], S[n][w][f]) for b in BODYC for w in WORLDC},
                        body_vs_fric_global=auc(pos, S[n]["fric_global"][f]),
                        slope_only_vs_world=auc(S[n]["weak_slope"][f], neg),
                        body_vs_healthy={b: auc(S[n][b][f], S[n]["healthy"][f]) for b in BODYC})
        h["median_features"] = {c: dict(recurrence=float(np.nanmedian(S[n][c]["recurrence"])),
                                        contrast=float(np.nanmedian(S[n][c]["contrast"])),
                                        recurrence2=float(np.nanmedian(S[n][c]["recurrence2"])))
                                for c in CONDS}
        out["horizons"][str(n)] = h
    reach = {f: next((n for n in HORIZONS if out["horizons"][str(n)][f]["auroc"] >= 0.85), None)
             for f in ("combined", "combined2", "recurrence", "contrast")}
    out["visits_to_085"] = reach
    h8 = out["horizons"]["8"]["combined"]
    out["decision"] = dict(overall=h8["auroc"] >= 0.85 and h8["ci95"][0] > 0.70,
                           global_friction=h8["body_vs_fric_global"] >= 0.85,
                           slope_only=h8["slope_only_vs_world"] >= 0.85)
    out["decision"]["go"] = all(out["decision"].values())
    fl = json.load(open(os.path.join(RES, "fleet_heldout.json")))
    out["target_fall_visit_frac"] = {c: float((np.array(fl[c]["FL"])[:, 0] > 0).mean()) for c in CONDS}
    json.dump(out, open(os.path.join(RES, "analysis.json"), "w"), indent=1)
    plot(out)
    for n in HORIZONS:
        H = out["horizons"][str(n)]
        print(n, {f: round(H[f]["auroc"], 3) for f in ("recurrence", "contrast", "combined", "combined2")},
              "CI", [round(x, 3) for x in H["combined"]["ci95"]])
    print("reach", reach, "decision", out["decision"])


def plot(out):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    os.makedirs(os.path.join(HERE, "figs"), exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    for f, sty in (("recurrence", "o--"), ("contrast", "s--"), ("combined", "o-"), ("combined2", "^:")):
        ax.plot(HORIZONS, [out["horizons"][str(n)][f]["auroc"] for n in HORIZONS], sty,
                label=f + (" (exploratory)" if f == "combined2" else ""))
    lo = [out["horizons"][str(n)]["combined"]["ci95"][0] for n in HORIZONS]
    hi = [out["horizons"][str(n)]["combined"]["ci95"][1] for n in HORIZONS]
    ax.fill_between(HORIZONS, lo, hi, alpha=0.15)
    ax.axhline(0.85, color="k", lw=0.8); ax.axhline(0.5, color="gray", lw=0.6, ls=":")
    ax.set_xlabel("room visits made by the robot"); ax.set_ylabel("body vs world AUROC (held-out)")
    ax.set_xticks(HORIZONS); ax.set_ylim(0.2, 1.0); ax.legend(fontsize=8)
    ax.set_title("Rung 15, Brax Ant fleet (simulation only)", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "figs", "auroc_vs_visits.png"), dpi=130)


if __name__ == "__main__":
    main()

"""Rung 12 Phase 4: pre-registered tests and figures (PREREG_12.md, Sections 7 and 8).

    python rung12/phase4_analysis.py          # SCALE=smoke for a tiny CPU check

Primary (humanoid, test episodes upright at t_c under B0; failing = payload, weak, joint pooled; controls =
nominal + push), Holm-Bonferroni over 5 tests at alpha 0.05:
  H1   fall(B0) - fall(ladder) > 0.30            paired bootstrap, p = share of resamples <= 0.30
  H2   false-stop rate (ladder level >= 2 anywhere in [0, t_c + 12 s]) < 0.10 on controls; exact binomial,
       p = P(X <= k | n, 0.10)
  H3a  fall(ladder) - fall(B1) < 0.10            p = share of resamples >= 0.10
  H3b  distance(ladder) - distance(B1) > 0       p = share of resamples <= 0
  H4   fall(B2) - fall(B1) > 0                    p = share of resamples <= 0
H3 passes only if H3a and H3b both reject. Bootstrap: 10,000 resamples of episodes within each condition.
Ant (if run) is exploratory: same numbers, no Holm. Writes <OUT>/phase4.json and figs/. SIMULATION ONLY.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common12 as C  # noqa: E402

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

B = 10000 if C.FULL else 500
ALPHA = 0.05
METHODS = ("B0", "ladder", "B1", "B2")
FIG = os.path.join(C.HERE, "figs" if C.FULL else "figs_smoke")


def holm(pv):
    keys = sorted(pv, key=lambda k: pv[k])
    out, stop = {}, False
    for r, k in enumerate(keys):
        thr = ALPHA / (len(keys) - r)
        rej = (not stop) and pv[k] <= thr
        stop = stop or not rej
        out[k] = dict(p=pv[k], holm_threshold=thr, reject_null=bool(rej))
    return out


def boot_idx(conds, idx, seed=0):
    rng = np.random.default_rng(seed)
    groups = {c: [i for i in idx if conds[i] == c] for c in sorted(set(conds[i] for i in idx))}
    return [np.concatenate([rng.choice(g, len(g)) for g in groups.values() if len(g)]) for _ in range(B)]


def analyse(body):
    d = json.load(open(os.path.join(C.out_dir(body), "test_outcomes.json")))
    sp, O = d["specs"], d["outcomes"]
    conds = [e["cond"] for e in sp]
    keep = [i for i in range(len(sp)) if not O["B0"][i]["fell_pre"]]
    fail = [i for i in keep if conds[i] in C.FAILING]
    ctrl = [i for i in keep if conds[i] in ("nominal", "push")]
    f = {m: np.array([O[m][i]["fell"] for i in range(len(sp))], float) for m in METHODS}
    dist = {m: np.array([O[m][i]["distance"] for i in range(len(sp))], float) for m in METHODS}
    maxlv = {m: np.array([O[m][i]["max_level_all"] for i in range(len(sp))]) for m in METHODS}   # whole scored episode [0, t_c + 12 s]
    bs = boot_idx(conds, fail)
    bdiff = lambda a, b: np.array([a[ix].mean() - b[ix].mean() for ix in bs])

    def ci(x):
        return [float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))]
    res = dict(n_counted=len(keep), n_failing=len(fail), n_controls=len(ctrl),
               n_fell_before_tc=int(len(sp) - len(keep)))
    # ---- per method, per condition
    tab = {}
    for m in METHODS:
        tab[m] = {}
        for c in C.CONDS:
            ii = [i for i in keep if conds[i] == c]
            k = int(f[m][ii].sum())
            tab[m][c] = dict(n=len(ii), falls=k, fall_rate=k / max(len(ii), 1), wilson95=C.C11.wilson(k, len(ii)),
                             blowups=int(sum(O[m][i]["blowup"] for i in ii)),
                             mean_distance=float(dist[m][ii].mean()) if ii else None,
                             level2plus=int((maxlv[m][ii] >= 2).sum()), level1plus=int((maxlv[m][ii] >= 1).sum()))
        kf = int(f[m][fail].sum())
        tab[m]["failing_pooled"] = dict(n=len(fail), falls=kf, fall_rate=kf / max(len(fail), 1), wilson95=C.C11.wilson(kf, len(fail)),
                                        mean_distance=float(dist[m][fail].mean()))
        stop_lv = 2 if m == "ladder" else 3
        ks = int((maxlv[m][ctrl] >= stop_lv).sum()) if m != "B0" else 0
        tab[m]["false_stop"] = dict(n=len(ctrl), k=ks, rate=ks / max(len(ctrl), 1), wilson95=C.C11.wilson(ks, len(ctrl)))
    res["table"] = tab
    # ---- alarm timing (ladder run: level 1 = D0 alarm) and preventable falls
    E = C.steps(body, C.EVAL_S)
    dt = C.BODY[body]["dt"]
    timing = {}
    for c in C.FAILING:
        ii = [i for i in keep if conds[i] == c]
        lat = [(O["ladder"][i]["level_step"]["1"] - sp[i]["tc"]) * dt for i in ii if O["ladder"][i]["level_step"]["1"] >= 0]
        b0f = [i for i in ii if O["B0"][i]["fell"]]
        before = [i for i in b0f if 0 <= O["ladder"][i]["level_step"]["1"] < O["B0"][i]["fall_step"]]
        ttf = [(O["B0"][i]["fall_step"] - sp[i]["tc"]) * dt for i in b0f]
        timing[c] = dict(n_alarmed=len(lat), median_alarm_s=float(np.median(lat)) if lat else None,
                         b0_falls=len(b0f), b0_median_time_to_fall_s=float(np.median(ttf)) if ttf else None,
                         b0_falls_alarm_came_first=len(before))
    res["timing"] = timing
    # ---- hypotheses
    t = {}
    d1 = bdiff(f["B0"], f["ladder"])
    t["H1"] = dict(diff=float(f["B0"][fail].mean() - f["ladder"][fail].mean()), ci95=ci(d1), lower95_one_sided=float(np.quantile(d1, 0.05)),
                   margin=0.30, p=float(np.mean(d1 <= 0.30)))
    k, n = tab["ladder"]["false_stop"]["k"], len(ctrl)
    t["H2"] = dict(k=k, n=n, rate=k / max(n, 1), upper95_one_sided=float(stats.beta.ppf(0.95, k + 1, n - k)) if n else None,
                   bar=0.10, p=float(stats.binom.cdf(k, n, 0.10)) if n else 1.0)
    d3 = bdiff(f["ladder"], f["B1"])
    t["H3a"] = dict(diff=float(f["ladder"][fail].mean() - f["B1"][fail].mean()), ci95=ci(d3), upper95_one_sided=float(np.quantile(d3, 0.95)),
                    margin=0.10, p=float(np.mean(d3 >= 0.10)))
    d3b = bdiff(dist["ladder"], dist["B1"])
    t["H3b"] = dict(diff=float(dist["ladder"][fail].mean() - dist["B1"][fail].mean()), ci95=ci(d3b),
                    lower95_one_sided=float(np.quantile(d3b, 0.05)), p=float(np.mean(d3b <= 0)))
    d4 = bdiff(f["B2"], f["B1"])
    t["H4"] = dict(diff=float(f["B2"][fail].mean() - f["B1"][fail].mean()), ci95=ci(d4), lower95_one_sided=float(np.quantile(d4, 0.05)),
                   p=float(np.mean(d4 <= 0)))
    res["tests"] = t
    # falls prevented vs B0, per method, with CI (for figure b)
    res["prevented"] = {m: dict(diff=float(f["B0"][fail].mean() - f[m][fail].mean()), ci95=ci(bdiff(f["B0"], f[m]))) for m in METHODS}
    # secondary: relative reduction 1 - fall(ladder) / fall(B0)
    rel = np.array([1 - f["ladder"][ix].mean() / f["B0"][ix].mean() if f["B0"][ix].mean() > 0 else np.nan for ix in bs])
    b0m = f["B0"][fail].mean()
    res["relative_reduction"] = dict(value=float(1 - f["ladder"][fail].mean() / b0m) if b0m > 0 else None,
                                     ci95=[float(np.nanquantile(rel, 0.025)), float(np.nanquantile(rel, 0.975))] if np.isfinite(rel).any() else None)
    # sensitivity: without failing episodes where any method's fall was a simulation blow-up
    blow = [i for i in fail if any(O[m][i]["blowup"] for m in METHODS)]
    res["n_failing_with_blowup"] = len(blow)
    fk = [i for i in fail if i not in blow]
    bsk = boot_idx(conds, fk, seed=1)
    bd = lambda a, b: np.array([a[ix].mean() - b[ix].mean() for ix in bsk])
    s1, s3, s4 = bd(f["B0"], f["ladder"]), bd(f["ladder"], f["B1"]), bd(f["B2"], f["B1"])
    res["sensitivity_no_blowup"] = dict(
        n_failing=len(fk),
        H1=dict(diff=float(f["B0"][fk].mean() - f["ladder"][fk].mean()), lower95_one_sided=float(np.quantile(s1, 0.05)), p=float(np.mean(s1 <= 0.30))),
        H3a=dict(diff=float(f["ladder"][fk].mean() - f["B1"][fk].mean()), upper95_one_sided=float(np.quantile(s3, 0.95)), p=float(np.mean(s3 >= 0.10))),
        H4=dict(diff=float(f["B2"][fk].mean() - f["B1"][fk].mean()), lower95_one_sided=float(np.quantile(s4, 0.05)), p=float(np.mean(s4 <= 0))))
    return res, sp, O


def figures(body, res, sp, O, cal):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(FIG, exist_ok=True)
    col = dict(B0="#7f7f7f", ladder="#d62728", B1="#1f77b4", B2="#2ca02c")
    lab = dict(B0="B0 walk only", ladder="ladder", B1="B1 D0 stop", B2="B2 tracking stop")
    tab = res["table"]
    # (a) fall rate per condition
    fig, ax = plt.subplots(figsize=(9, 3.6))
    xs = np.arange(len(C.CONDS))
    for k, m in enumerate(METHODS):
        r = [tab[m][c]["fall_rate"] for c in C.CONDS]
        lo = [r[j] - tab[m][c]["wilson95"][0] for j, c in enumerate(C.CONDS)]
        hi = [tab[m][c]["wilson95"][1] - r[j] for j, c in enumerate(C.CONDS)]
        ax.bar(xs + (k - 1.5) * 0.2, r, 0.2, yerr=[lo, hi], color=col[m], label=lab[m], capsize=2)
    ax.set_xticks(xs); ax.set_xticklabels([C.JOINT_LABEL[body] if c == "joint" else c for c in C.CONDS])
    ax.set_ylabel("fall rate in 12 s after onset"); ax.set_ylim(0, 1); ax.legend(fontsize=8, ncol=4)
    ax.set_title(f"Rung 12, {body} (simulation only): falls per condition, test episodes, Wilson 95% CI")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, f"fall_rate_{body}.png"), dpi=130); plt.close(fig)
    # (b) false stops vs falls prevented
    fig, ax = plt.subplots(figsize=(5, 4))
    for m in METHODS:
        fs, pv = tab[m]["false_stop"], res["prevented"][m]
        ax.errorbar(fs["rate"], pv["diff"], xerr=[[fs["rate"] - fs["wilson95"][0]], [fs["wilson95"][1] - fs["rate"]]],
                    yerr=[[pv["diff"] - pv["ci95"][0]], [pv["ci95"][1] - pv["diff"]]], fmt="o", color=col[m], label=lab[m], capsize=3)
    ax.axvline(0.10, ls="--", c="k", lw=0.8); ax.axhline(0.30, ls=":", c="k", lw=0.8)
    ax.set_xlabel("false-stop rate, nominal + push"); ax.set_ylabel("falls prevented vs B0 (failing changes)")
    ax.set_title(f"{body} (simulation only)", fontsize=10); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, f"tradeoff_{body}.png"), dpi=130); plt.close(fig)
    # (c) example timeline, chosen by a fixed rule: lowest-seed weak-motor test episode where the ladder reached
    # level >= 2; else the lowest-seed failing episode with any ladder alarm; else the first failing episode.
    tr = np.load(os.path.join(C.out_dir(body), "test_traces.npz"))
    cand = [i for i, e in enumerate(sp) if e["cond"] == "weak" and O["ladder"][i]["max_level"] >= 2] or \
           [i for i, e in enumerate(sp) if e["cond"] in C.FAILING and O["ladder"][i]["max_level"] >= 1] or \
           [i for i, e in enumerate(sp) if e["cond"] in C.FAILING]
    i = min(cand, key=lambda j: sp[j]["seed"])
    dt = C.BODY[body]["dt"]
    tt = np.arange(tr["ladder_S"].shape[1]) * dt
    lv = cal["levels"]
    fig, axs = plt.subplots(3, 1, figsize=(8, 6), sharex=True)
    axs[0].plot(tt, tr["ladder_z"][i], c=col["ladder"], label="ladder"); axs[0].plot(tt, tr["B0_z"][i], c=col["B0"], label="B0")
    axs[0].axhline(C.BODY[body]["fall_z"], ls=":", c="k", lw=0.8); axs[0].set_ylabel("torso height (m)"); axs[0].legend(fontsize=8)
    axs[1].plot(tt, tr["ladder_S"][i], c="k", lw=1)
    for name, c in (("th1", "#ff9896"), ("th2", "#d62728"), ("th3", "#7f0000")):
        axs[1].axhline(lv[name], ls="--", c=c, lw=0.8, label=name)
    axs[1].set_ylabel("D0, sustained |z|"); axs[1].legend(fontsize=7, ncol=3)
    axs[2].step(tt, tr["ladder_level"][i], where="post", c=col["ladder"]); axs[2].set_yticks([0, 1, 2, 3])
    axs[2].set_yticklabels(["walk", "1 compensate", "2 slow", "3 stop"]); axs[2].set_xlabel("time (s)")
    for a in axs:
        a.axvline(sp[i]["tc"] * dt, c="#9467bd", lw=1)
    e, o, ob = sp[i], O["ladder"][i], O["B0"][i]
    axs[0].set_title(f"{body} test seed {e['seed']}: {e['cond']} (actuator {e['actuator']}) at {e['tc'] * dt:.1f} s; "
                     f"ladder {'fell' if o['fell'] else 'upright'}, B0 {'fell' if ob['fell'] else 'upright'} (simulation only)", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, f"timeline_{body}.png"), dpi=130); plt.close(fig)
    return dict(example_seed=int(sp[i]["seed"]))


def main():
    cal = json.load(open(os.path.join(C.OUT, "calibration12.json")))
    out = dict(scale=C.SCALE, bootstrap=B, alpha=ALPHA, bodies={})
    for body in C.BODIES:
        if not os.path.exists(os.path.join(C.out_dir(body), "test_outcomes.json")):
            continue
        res, sp, O = analyse(body)
        res["figure"] = figures(body, res, sp, O, cal["bodies"][body])
        out["bodies"][body] = res
    if C.PRIMARY in out["bodies"]:
        t = out["bodies"][C.PRIMARY]["tests"]
        out["holm"] = holm({k: t[k]["p"] for k in ("H1", "H2", "H3a", "H3b", "H4")})
        h = out["holm"]
        out["verdict"] = dict(H1=h["H1"]["reject_null"], H2=h["H2"]["reject_null"],
                              H3=h["H3a"]["reject_null"] and h["H3b"]["reject_null"], H4=h["H4"]["reject_null"])
        sv = out["bodies"][C.PRIMARY]["sensitivity_no_blowup"]
        out["holm_sensitivity_no_blowup"] = holm({k: sv[k]["p"] for k in ("H1", "H3a", "H4")})
        print("VERDICT (humanoid):", out["verdict"])
    json.dump(out, open(os.path.join(C.OUT, "phase4.json"), "w"), indent=1)
    print("PHASE 4 done")


if __name__ == "__main__":
    main()

"""Rung 11b Phase 4b: H1, H2, H3, H4a (PREREG_11b.md), Holm-Bonferroni over 14 tests, fall-loop
sensitivity, robustness seeds, side-by-side with Rung 11, figures.

    python rung11/11b/analysis_11b.py

Metric definitions are Rung 11's (rung11/phase4_analysis.py, imported unchanged). Writes <OUT>/phase4b.json
and figs/ (figs_smoke/ at smoke scale). SIMULATION ONLY.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common11b as B  # noqa: E402
sys.path.insert(0, B.R11)
import phase3_lifelong as P3  # noqa: E402
import phase4_analysis as P4  # noqa: E402

import numpy as np  # noqa: E402

P3.GATES = ("ungated", "oracle")
FIGS = os.path.join(B.HERE, "figs" if B.FULL else "figs_smoke")
TARGETED = P4.TARGETED
ALL = ("frozen",) + P3.STRATS
R11_P4 = os.path.join(B.R11, "results", "phase4.json")
R11_P3 = os.path.join(B.R11, "results", "phase3.json")


def ci(x):
    bs = P4.boot_mean(x)
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def tests(lf, PL, mc, D, keep):
    """Registered tests on the lifetimes in keep. Returns (results, p-values)."""
    out, pv = {}, {}
    delta = P4.DELTA_FRAC * float(np.mean(D[keep]))
    out["delta"] = delta
    for s in TARGETED:
        dif = (PL[s]["e30"] - PL["full"]["e30"])[keep]; bs = P4.boot_mean(dif)
        out[f"H1:{s}"] = dict(mean_diff=float(dif.mean()), upper95_one_sided=float(np.percentile(bs, 95)), delta=delta,
                              p=(float((bs >= delta).mean()) if delta > 0 else 1.0),
                              note=(None if delta > 0 else "not testable: delta <= 0; p set to 1"))
        pv[f"H1:{s}"] = out[f"H1:{s}"]["p"]
        for kind in ("forget_orig", "forget_earlier"):
            dif = (PL[s][kind] - PL["full"][kind])[keep]; bs = P4.boot_mean(dif)
            out[f"H2:{s}:{kind}"] = dict(mean_diff=float(dif.mean()), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                         p=float((bs >= 0).mean()))
            pv[f"H2:{s}:{kind}"] = out[f"H2:{s}:{kind}"]["p"]
    harm = (mc["ungated"] - mc["oracle"])[keep]; bs = P4.boot_mean(harm)
    out["H4a"] = dict(mean_harm=float(harm.mean()), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                      p=float((bs <= 0).mean()))
    pv["H4a"] = out["H4a"]["p"]
    return out, pv


def apply_holm(res, key_tests, key_holm, pv):
    hb = P4.holm(pv)
    res[key_holm] = hb
    for body in B.BODIES:
        t = res["bodies"][body][key_tests]
        for s in TARGETED:
            t[f"H1:{s}"]["pass"] = hb[f"{body}:H1:{s}"]["reject_null"]
            t[f"H2:{s}:pass"] = bool(hb[f"{body}:H2:{s}:forget_orig"]["reject_null"] and hb[f"{body}:H2:{s}:forget_earlier"]["reject_null"])
        t["H4a"]["pass"] = hb[f"{body}:H4a"]["reject_null"]


def main():
    p3 = json.load(open(os.path.join(B.OUT, "phase3b.json")))
    cal = json.load(open(os.path.join(B.OUT, "calibration_11b.json")))
    if not p3.get("baseline_valid"):
        raise SystemExit("baseline invalid: no test analysis (PREREG_11b.md)")
    res = dict(scale=B.SCALE, alpha=P4.ALPHA, bootstrap=P4.B, delta_frac=P4.DELTA_FRAC, recover_frac=P4.RECOVER_FRAC,
               wall_bar=P4.WALL_BAR, fall_loop_max_per_segment=P4.FALL_LOOP_MAX, bodies={})
    pv, spv, cache = {}, {}, {}
    for body in B.BODIES:
        lf = P4.Life(body)
        fr = P4.load(body, "frozen", "oracle", 0)
        ref = fr["nie0"][:, 0]
        D = np.stack([fr["nie0"][:, s] - ref for s in (1, 2, 3)], 1)
        ratio = np.stack([fr["nie0"][:, s] / ref for s in (1, 2, 3)], 1)
        specs = lf.specs
        by_type = {}
        for t in B.TYPES:            # frozen ratio on single-change probe states, by change type
            v = [ratio[i, 0] for i, s in enumerate(specs) if s["X"] == t] + [ratio[i, 2] for i, s in enumerate(specs) if s["Y"] == t]
            by_type[t] = dict(n=len(v), mean_ratio=(float(np.mean(v)) if v else None))
        br = dict(n_lifetimes=int(len(ref)), nie_ref_mean=float(ref.mean()),
                  frozen_shift_mean=dict(X=float(D[:, 0].mean()), XY=float(D[:, 1].mean()), Y=float(D[:, 2].mean())),
                  frozen_ratio_mean=dict(X=float(ratio[:, 0].mean()), XY=float(ratio[:, 1].mean()), Y=float(ratio[:, 2].mean())),
                  frozen_ratio_by_type=by_type, sizes={t: cal["bodies"][body]["chosen"][t] for t in B.TYPES},
                  lr=p3["bodies"][body]["lr"], baseline_check=p3["bodies"][body]["baseline_check"], dev=p3["bodies"][body]["dev"])
        PL = {s: P4.per_lifetime(lf, P4.load(body, s, "oracle", 0), ref, D) for s in ALL}
        br["oracle_seed0"] = {s: dict(e30_mean=float(v["e30"].mean()), e30_ci95=ci(v["e30"]),
                                      forget_orig_mean=float(v["forget_orig"].mean()), forget_orig_ci95=ci(v["forget_orig"]),
                                      forget_earlier_mean=float(v["forget_earlier"].mean()), forget_earlier_ci95=ci(v["forget_earlier"]),
                                      recovery=P4.summarize_rec(v["recovery_s"])) for s, v in PL.items()}
        mc = {g: P4.mean_cur(lf, P4.load(body, "full", g, 0)) for g in P3.GATES}
        keep_all = np.ones(len(ref), bool)
        br["tests"], p_ = tests(lf, PL, mc, D, keep_all)
        pv.update({f"{body}:{k}": v for k, v in p_.items()})
        br["H3"] = {}
        tm, fl, pr = p3["bodies"][body]["timing"], p3["bodies"][body]["flops"], p3["bodies"][body]["params"]
        for s in TARGETED:
            wall = tm[s]["median_update_tick_seconds"] / tm["full"]["median_update_tick_seconds"]
            br["H3"][s] = dict(wall_ratio=wall, passes=bool(wall <= P4.WALL_BAR), flops_step_ratio=fl[s]["step"] / fl["full"]["step"],
                               encode_flops_per_transition=fl[s]["encode_per_transition"], params=pr[s], params_full=pr["full"],
                               params_ratio=pr[s] / pr["full"], timing=tm[s], timing_full=tm["full"])
        br["timing"], br["flops"], br["params"] = tm, fl, pr
        keep = ~P4.fall_loop(lf)
        br["fall_loop_seeds"] = [specs[i]["seed"] for i in np.where(~keep)[0]]
        if keep.sum() >= 2:
            br["sensitivity_no_fall_loop"], p_ = tests(lf, PL, mc, D, keep)
            br["sensitivity_no_fall_loop"]["n_kept"] = int(keep.sum())
            spv.update({f"{body}:{k}": v for k, v in p_.items()})
        else:
            br["sensitivity_no_fall_loop"] = dict(note="fewer than 2 lifetimes left; not computed", n_kept=int(keep.sum()))
        br["gate_effect_exploratory"] = {s: float((P4.mean_cur(lf, P4.load(body, s, "ungated", 0)) - P4.mean_cur(lf, P4.load(body, s, "oracle", 0))).mean())
                                         for s in P3.STRATS}
        br["robustness"] = {}
        for ms in [x for x in P3.MSEEDS if x != 0]:
            f2 = P4.load(body, "frozen", "oracle", ms); r2 = f2["nie0"][:, 0]
            D2 = np.stack([f2["nie0"][:, s] - r2 for s in (1, 2, 3)], 1)
            P2 = {s: P4.per_lifetime(lf, P4.load(body, s, "oracle", ms), r2, D2) for s in ALL}
            br["robustness"][f"seed{ms}"] = dict(
                e30={s: float(P2[s]["e30"].mean()) for s in ALL},
                diffs={s: dict(H1_mean_diff=float((P2[s]["e30"] - P2["full"]["e30"]).mean()),
                               H2_orig_mean_diff=float((P2[s]["forget_orig"] - P2["full"]["forget_orig"]).mean()),
                               H2_earlier_mean_diff=float((P2[s]["forget_earlier"] - P2["full"]["forget_earlier"]).mean())) for s in TARGETED})
        res["bodies"][body] = br
        cache[body] = (lf, ref, PL)
    apply_holm(res, "tests", "holm", pv)
    if spv and all("H4a" in res["bodies"][b]["sensitivity_no_fall_loop"] for b in B.BODIES):
        apply_holm(res, "sensitivity_no_fall_loop", "holm_sensitivity_no_fall_loop", spv)
    res["rung11_side_by_side"] = side_by_side()
    json.dump(res, open(os.path.join(B.OUT, "phase4b.json"), "w"), indent=1, default=float)
    figures(res, cache)
    print(json.dumps({b: {k: res["bodies"][b][k] for k in ("tests", "H3", "baseline_check")} for b in B.BODIES}, indent=1, default=float)[:3000])
    print("PHASE 4b done")


def side_by_side():
    if not (os.path.exists(R11_P4) and os.path.exists(R11_P3)):
        return None
    p4, p3 = json.load(open(R11_P4)), json.load(open(R11_P3))
    out = {}
    for b in B.BODIES:
        r = p4["bodies"][b]; d = p3["bodies"][b]["dev"]
        out[b] = dict(nie_ref_mean=r["nie_ref_mean"], frozen_shift_mean=r["frozen_shift_mean"],
                      frozen_ratio_mean_approx={k: (r["nie_ref_mean"] + v) / r["nie_ref_mean"] for k, v in r["frozen_shift_mean"].items()},
                      lr=r["lr"], dev_frozen=d.get("frozen"), dev_full_best=d.get(f"full_lr{r['lr']['full']}"),
                      e30={s: v["e30_mean"] for s, v in r["oracle_seed0"].items()},
                      forget_orig={s: v["forget_orig_mean"] for s, v in r["oracle_seed0"].items()},
                      H1={s: dict(mean_diff=r["H1"][s]["mean_diff"], passed=r["H1"][s]["pass"]) for s in TARGETED},
                      H2={s: r["H2"][f"{s}:pass"] for s in TARGETED},
                      H3={s: dict(wall_ratio=r["H3"][s]["wall_ratio"], passed=r["H3"][s]["passes"]) for s in TARGETED},
                      H4a=dict(mean_harm=r["H4a"]["mean_harm"], passed=r["H4a"]["pass"]))
    return out


def figures(res, cache):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(FIGS, exist_ok=True)
    cols = dict(frozen="0.5", full="C0", replay="C1", code="C2", code_lora="C3")
    # 1. recovery vs forgetting
    fig, ax = plt.subplots(2, len(B.BODIES), figsize=(5.5 * len(B.BODIES), 8), squeeze=False)
    for j, body in enumerate(B.BODIES):
        o = res["bodies"][body]["oracle_seed0"]
        for i, kind in enumerate(("forget_orig", "forget_earlier")):
            a = ax[i, j]
            for s in ALL:
                x, y = o[s]["e30_mean"], o[s][f"{kind}_mean"]
                xe, ye = o[s]["e30_ci95"], o[s][f"{kind}_ci95"]
                a.errorbar(x, y, xerr=[[x - xe[0]], [xe[1] - x]], yerr=[[y - ye[0]], [ye[1] - y]], fmt="o", color=cols[s], label=s, capsize=3)
            a.axhline(0, color="k", lw=0.5)
            a.set_xlabel("E30: excess imagination error, first 30 s after each change (lower = faster recovery)")
            a.set_ylabel(("forgetting, original body" if kind == "forget_orig" else "forgetting, earlier bodies") + " (lower = better)")
            a.set_title(f"{body}")
            a.xaxis.label.set_size(7)
        ax[0, j].legend(fontsize=7)
    fig.suptitle("Rung 11b (simulation only): recovery vs forgetting, oracle gate, model seed 0, mean and 95% CI over test lifetimes")
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "recovery_vs_forgetting.png"), dpi=120); plt.close(fig)
    # 2. lifetime error curves
    for body in B.BODIES:
        lf, ref, _ = cache[body]
        fig, ax = plt.subplots(1, 4, figsize=(16, 3.4), sharey=True)
        w = B.steps(body, P4.E30_S * 2)
        for s in ("frozen", "full", "code_lora"):
            R = P4.load(body, s, "oracle", 0)
            for k in range(1, 5):
                curves = []
                for i in range(R["nie"].shape[0]):
                    b = lf.specs[i]["bounds"]; cur = lf.cur(R["nie"], i)
                    js = lf.ticks_in(i, b[k], min(b[k] + w, b[k + 1]))
                    c = np.full(int(np.ceil(w / lf.tick)), np.nan); c[:len(js)] = cur[js] - ref[i]; curves.append(c)
                x = (np.arange(len(curves[0])) + 1) * P3.TICK_S
                ax[k - 1].plot(x, np.nanmean(curves, 0), color=cols[s], label=s)
                ax[k - 1].set_title(["", "S1: X on", "S2: Y on", "S3: X off (reversal)", "S4: Y off (reversal)"][k])
                ax[k - 1].axhline(0, color="k", lw=0.5)
                ax[k - 1].set_xlabel("seconds since body change")
        ax[0].set_ylabel("imagination error - nominal ref\n(normalized, current body)")
        ax[-1].legend(fontsize=7)
        fig.suptitle(f"Rung 11b, {body} (simulation only): error after each body change, oracle gate, mean of test lifetimes")
        fig.tight_layout(); fig.savefig(os.path.join(FIGS, f"curves_{body}.png"), dpi=120); plt.close(fig)
    # 3. compute bars
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.6))
    wbar = 0.8 / len(B.BODIES)
    for j, body in enumerate(B.BODIES):
        br = res["bodies"][body]; xs = np.arange(len(P3.STRATS)) + j * wbar
        ax[0].bar(xs, [br["params"][s] for s in P3.STRATS], wbar, label=body)
        ax[1].bar(xs, [br["flops"][s]["step"] for s in P3.STRATS], wbar, label=body)
        ax[2].bar(xs, [1000 * br["timing"][s]["median_update_tick_seconds"] for s in P3.STRATS], wbar, label=body)
    for a, t in zip(ax, ("trainable parameters (log)", "FLOPs per gradient step (log)", "median update time per 1 s tick, ms")):
        a.set_xticks(np.arange(len(P3.STRATS)) + wbar * (len(B.BODIES) - 1) / 2); a.set_xticklabels(P3.STRATS); a.set_title(t)
    ax[0].set_yscale("log"); ax[1].set_yscale("log"); ax[0].legend(fontsize=7)
    fig.suptitle("Rung 11b (simulation only): compute per update")
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "compute.png"), dpi=120); plt.close(fig)


if __name__ == "__main__":
    main()

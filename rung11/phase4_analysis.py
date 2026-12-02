"""Rung 11 Phase 4: hypotheses H1-H4 (PREREG.md), Holm-Bonferroni, robustness seeds, figures.

    python rung11/phase4_analysis.py

Reads Phase 2/3 outputs, writes <OUT>/phase4.json and figs/. SIMULATION ONLY.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common11 as C  # noqa: E402
import phase3_lifelong as P3  # noqa: E402

FIGS = os.path.join(C.HERE, "figs" if C.FULL else "figs_smoke")
B = 10000 if C.FULL else 200
ALPHA = 0.05
E30_S = 30.0 if C.FULL else 3.0
END_S = 5.0 if C.FULL else 1.0
DELTA_FRAC = 0.20          # H1 non-inferiority margin: 20% of the frozen model's mean shift (S1-S3)
RECOVER_FRAC = 0.25        # recovered: excess error <= 25% of the frozen model's shift for that state
WALL_BAR = 0.50            # H3: targeted median update time <= 50% of full fine-tune's
TARGETED = ("code", "code_lora")


def load(body, strategy, gate, seed):
    return np.load(os.path.join(C.out_dir(body), f"p3_test_{strategy}_{gate}_s{seed}.npz"))


def boot_mean(x, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    return x[rng.integers(0, len(x), (B, len(x)))].mean(1)


class Life:
    """Tick-level bookkeeping for one body's test lifetimes."""

    def __init__(self, body):
        d = C.out_dir(body)
        L = np.load(os.path.join(d, "life_test.npz"))
        self.T, self.state, self.seg = L["T"], L["state"], L["seg"]
        self.specs = json.load(open(os.path.join(d, "life_test.json")))
        self.tick = C.steps(body, P3.TICK_S)
        self.body = body

    def t_of(self, j):
        return (j + 1) * self.tick                       # time (steps) at the end of tick j

    def cur(self, nie, i):
        """(ticks,) NIE on the CURRENT body state; NaN after the lifetime ends."""
        out = np.full(nie.shape[1], np.nan)
        for j in range(nie.shape[1]):
            t = self.t_of(j)
            if t <= self.T[i]:
                out[j] = nie[i, j, self.state[i, t - 1]]
        return out

    def ticks_in(self, i, a, b):
        return [j for j in range(int(np.ceil(self.T[i] / self.tick))) if a <= self.t_of(j) - 1 < b and self.t_of(j) <= self.T[i]]


def per_lifetime(lf, R, ref, D):
    """Per lifetime: E30 (mean excess over the first 30 s of each change, averaged over S1-S4), recovery
    seconds per change, forgetting on the original body (ends of S1-S3) and on earlier body states."""
    nie = R["nie"]; n = nie.shape[0]
    e30, rec, fo, fe = [], [], [], []
    w, endw = C.steps(lf.body, E30_S), C.steps(lf.body, END_S)
    dt = C.BODY[lf.body]["dt"]
    for i in range(n):
        b = lf.specs[i]["bounds"]
        cur = lf.cur(nie, i)
        ex, rc = [], []
        for k in range(1, 5):
            js = lf.ticks_in(i, b[k], min(b[k] + w, b[k + 1]))
            ex.append(np.nanmean(cur[js] - ref[i]))
            Dk = D[i, k - 1] if k <= 3 else np.mean(D[i, :3])
            jall = lf.ticks_in(i, b[k], b[k + 1])
            hit = [j for j in jall if cur[j] - ref[i] <= RECOVER_FRAC * Dk]
            rc.append((lf.t_of(hit[0]) - b[k]) * dt if hit else None)
        e30.append(np.mean(ex)); rec.append(rc)
        endm = lambda k, st: np.nanmean(nie[i, lf.ticks_in(i, b[k + 1] - endw, b[k + 1]), st])
        fo.append(np.mean([endm(k, 0) - ref[i] for k in (1, 2, 3)]))
        fe.append(np.mean([endm(2, 1) - endm(1, 1), endm(3, 1) - endm(1, 1), endm(3, 2) - endm(2, 2)]))
    return dict(e30=np.array(e30), recovery_s=rec, forget_orig=np.array(fo), forget_earlier=np.array(fe))


def mean_cur(lf, R):
    return np.array([np.nanmean(lf.cur(R["nie"], i)[[j for j in range(R["nie"].shape[1]) if lf.t_of(j) <= lf.T[i]
                                                       and lf.seg[i, lf.t_of(j) - 1] >= 1]]) for i in range(R["nie"].shape[0])])


FALL_LOOP_MAX = 10         # DEVIATIONS #4: a lifetime with > 10 falls in any one segment is a "fall loop"


def fall_loop(lf):
    """(n,) bool: lifetimes where some segment has more than FALL_LOOP_MAX falls (physical criterion, fixed
    before any Phase 3/4 result was seen; DEVIATIONS #4)."""
    fell = np.load(os.path.join(C.out_dir(lf.body), "life_test.npz"))["fell"]
    out = []
    for i, sp in enumerate(lf.specs):
        b = sp["bounds"]
        out.append(max(int(fell[i, b[k]:b[k + 1]].sum()) for k in range(5)) > FALL_LOOP_MAX)
    return np.array(out, bool)


def sensitivity(lf, PL, mc, D, keep):
    """H1, H2 and H4 restricted to lifetimes without a fall loop. Same statistics as the primary analysis;
    the primary analysis (all lifetimes) is the registered one, this is a pre-specified sensitivity check."""
    out = dict(fall_loop_seeds=[lf.specs[i]["seed"] for i in np.where(~keep)[0]], n_kept=int(keep.sum()),
               n_excluded=int((~keep).sum()))
    if keep.sum() < 2:
        out["note"] = "fewer than 2 lifetimes left; not computed"
        return out, {}
    delta = DELTA_FRAC * float(np.mean(D[keep]))
    out["delta"] = delta
    pv = {}
    for s in TARGETED:
        dif = (PL[s]["e30"] - PL["full"]["e30"])[keep]; bs = boot_mean(dif)
        out[f"H1:{s}"] = dict(mean_diff=float(dif.mean()), upper95_one_sided=float(np.percentile(bs, 95)),
                              p=(float((bs >= delta).mean()) if delta > 0 else 1.0))
        pv[f"H1:{s}"] = out[f"H1:{s}"]["p"]
        for kind in ("forget_orig", "forget_earlier"):
            dif = (PL[s][kind] - PL["full"][kind])[keep]; bs = boot_mean(dif)
            out[f"H2:{s}:{kind}"] = dict(mean_diff=float(dif.mean()), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                         p=float((bs >= 0).mean()))
            pv[f"H2:{s}:{kind}"] = out[f"H2:{s}:{kind}"]["p"]
    harm = (mc["ungated"] - mc["oracle"])[keep]; bs = boot_mean(harm)
    out["H4a"] = dict(mean_harm=float(harm.mean()), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                      p=float((bs <= 0).mean()))
    v = ((mc["learned"] - mc["oracle"]) - 0.5 * (mc["ungated"] - mc["oracle"]))[keep]; bs = boot_mean(v)
    out["H4b"] = dict(mean_stat=float(v.mean()), p=float((bs >= 0).mean()))
    pv["H4a"], pv["H4b"] = out["H4a"]["p"], out["H4b"]["p"]
    return out, pv


def holm(pv):
    keys = sorted(pv, key=lambda k: pv[k]); m = len(keys); out = {}; stop = False
    for r, k in enumerate(keys):
        thr = ALPHA / (m - r)
        ok = (not stop) and pv[k] <= thr
        stop = stop or not ok
        out[k] = dict(p=pv[k], holm_threshold=thr, reject_null=bool(ok))
    return out


def summarize_rec(recs):
    flat = [r for rc in recs for r in rc]
    got = [r for r in flat if r is not None]
    return dict(n_changes=len(flat), n_recovered=len(got), median_seconds_recovered_only=(float(np.median(got)) if got else None))


def main():
    p2 = json.load(open(os.path.join(C.OUT, "phase2.json")))
    p3 = json.load(open(os.path.join(C.OUT, "phase3.json")))
    res = dict(scale=C.SCALE, alpha=ALPHA, bootstrap=B, delta_frac=DELTA_FRAC, recover_frac=RECOVER_FRAC,
               wall_bar=WALL_BAR, bodies={})
    pv, sens_pv = {}, {}
    res["fall_loop_max_per_segment"] = FALL_LOOP_MAX
    for body in C.BODIES:
        lf = Life(body)
        fr = load(body, "frozen", "oracle", 0)
        ref = fr["nie0"][:, 0]
        D = np.stack([fr["nie0"][:, s] - ref for s in (1, 2, 3)], 1)            # frozen shift per state X, XY, Y
        delta = DELTA_FRAC * float(np.mean(D))
        br = dict(nie_ref_mean=float(ref.mean()), frozen_shift_mean=dict(X=float(D[:, 0].mean()), XY=float(D[:, 1].mean()),
                  Y=float(D[:, 2].mean())), delta=delta, n_lifetimes=int(len(ref)),
                  gates=dict(dev=p2["bodies"][body]["gate_dev"], test=p2["bodies"][body]["gate_test"]),
                  lr=p3["bodies"][body]["lr"])
        PL = {s: per_lifetime(lf, load(body, s, "oracle", 0), ref, D) for s in ("frozen",) + P3.STRATS}
        br["oracle_seed0"] = {s: dict(e30_mean=float(v["e30"].mean()), forget_orig_mean=float(v["forget_orig"].mean()),
                                      forget_earlier_mean=float(v["forget_earlier"].mean()), recovery=summarize_rec(v["recovery_s"]))
                              for s, v in PL.items()}
        br["H1"], br["H2"], br["H3"] = {}, {}, {}
        for s in TARGETED:
            dif = PL[s]["e30"] - PL["full"]["e30"]; bs = boot_mean(dif)
            br["H1"][s] = dict(mean_diff=float(dif.mean()), upper95_one_sided=float(np.percentile(bs, 95)), delta=delta,
                               p=(float((bs >= delta).mean()) if delta > 0 else 1.0),
                               note=(None if delta > 0 else "not testable: body changes did not raise the frozen model's error (delta <= 0); p set to 1"))
            pv[f"{body}:H1:{s}"] = br["H1"][s]["p"]
            for kind in ("forget_orig", "forget_earlier"):
                dif = PL[s][kind] - PL["full"][kind]; bs = boot_mean(dif)
                br["H2"][f"{s}:{kind}"] = dict(mean_diff=float(dif.mean()), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                               p=float((bs >= 0).mean()))
                pv[f"{body}:H2:{s}:{kind}"] = br["H2"][f"{s}:{kind}"]["p"]
            tm = p3["bodies"][body]["timing"]
            wall = tm[s]["median_update_tick_seconds"] / tm["full"]["median_update_tick_seconds"]
            fl = p3["bodies"][body]["flops"]; pr = p3["bodies"][body]["params"]
            br["H3"][s] = dict(wall_ratio=wall, passes=bool(wall <= WALL_BAR), flops_step_ratio=fl[s]["step"] / fl["full"]["step"],
                               encode_flops_per_transition=fl[s]["encode_per_transition"], params=pr[s], params_full=pr["full"],
                               params_ratio=pr[s] / pr["full"], timing=tm[s], timing_full=tm["full"])
        # H4 (full fine-tune): harm of ungated vs oracle, and whether the learned gate prevents it
        mc = {g: mean_cur(lf, load(body, "full", g, 0)) for g in P3.GATES}
        harm = mc["ungated"] - mc["oracle"]; bs = boot_mean(harm)
        br["H4a"] = dict(mean_harm=float(harm.mean()), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                         p=float((bs <= 0).mean()))
        v = (mc["learned"] - mc["oracle"]) - 0.5 * harm; bs = boot_mean(v)
        br["H4b"] = dict(mean_learned_minus_oracle=float((mc["learned"] - mc["oracle"]).mean()), mean_stat=float(v.mean()),
                         p=float((bs >= 0).mean()))
        pv[f"{body}:H4a"], pv[f"{body}:H4b"] = br["H4a"]["p"], br["H4b"]["p"]
        keep = ~fall_loop(lf)
        br["sensitivity_no_fall_loop"], spv = sensitivity(lf, PL, mc, D, keep)
        sens_pv.update({f"{body}:{k}": p for k, p in spv.items()})
        br["H4_all_strategies_exploratory"] = {}
        for s in P3.STRATS:
            m_ = {g: mean_cur(lf, load(body, s, g, 0)) for g in P3.GATES}
            br["H4_all_strategies_exploratory"][s] = {f"{g}_minus_oracle": float((m_[g] - m_["oracle"]).mean()) for g in ("ungated", "learned")}
        # robustness: model seeds 1, 2 (oracle), point estimates only
        br["robustness"] = {}
        for ms in [x for x in P3.MSEEDS if x != 0]:
            f2 = load(body, "frozen", "oracle", ms); r2 = f2["nie0"][:, 0]
            D2 = np.stack([f2["nie0"][:, s] - r2 for s in (1, 2, 3)], 1)
            P2 = {s: per_lifetime(lf, load(body, s, "oracle", ms), r2, D2) for s in P3.STRATS}
            br["robustness"][f"seed{ms}"] = {s: dict(H1_mean_diff=float((P2[s]["e30"] - P2["full"]["e30"]).mean()),
                                                     H2_orig_mean_diff=float((P2[s]["forget_orig"] - P2["full"]["forget_orig"]).mean()),
                                                     H2_earlier_mean_diff=float((P2[s]["forget_earlier"] - P2["full"]["forget_earlier"]).mean()))
                                             for s in TARGETED}
        res["bodies"][body] = br
        plots(body, lf, ref, PL)
    hb = holm(pv)
    res["holm"] = hb
    res["holm_sensitivity_no_fall_loop"] = holm(sens_pv) if sens_pv else {}
    for body in C.BODIES:
        br = res["bodies"][body]
        for s in TARGETED:
            br["H1"][s]["pass"] = hb[f"{body}:H1:{s}"]["reject_null"]
            br["H2"][f"{s}:pass"] = bool(hb[f"{body}:H2:{s}:forget_orig"]["reject_null"] and hb[f"{body}:H2:{s}:forget_earlier"]["reject_null"])
        br["H4a"]["pass"] = hb[f"{body}:H4a"]["reject_null"]
        br["H4b"]["pass"] = bool(hb[f"{body}:H4b"]["reject_null"]) if br["H4a"]["pass"] else None
        br["H4b"]["note"] = None if br["H4a"]["pass"] else "not testable: no harm from ungated updates to prevent (H4a not rejected)"
    json.dump(res, open(os.path.join(C.OUT, "phase4.json"), "w"), indent=1, default=float)
    print(json.dumps({b: {k: res["bodies"][b][k] for k in ("H1", "H2", "H3", "H4a", "H4b")} for b in C.BODIES}, indent=1, default=float)[:4000])
    print("PHASE 4 done")


def plots(body, lf, ref, PL):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(FIGS, exist_ok=True)
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.4), sharey=True)
    w = C.steps(body, E30_S * 2)
    for s, col in zip(("frozen",) + P3.STRATS, ("0.5", "C0", "C1", "C2", "C3")):
        R = load(body, s, "oracle", 0)
        for k in range(1, 5):
            curves = []
            for i in range(R["nie"].shape[0]):
                b = lf.specs[i]["bounds"]; cur = lf.cur(R["nie"], i)
                js = lf.ticks_in(i, b[k], min(b[k] + w, b[k + 1]))
                c = np.full(int(np.ceil(w / lf.tick)), np.nan); c[:len(js)] = cur[js] - ref[i]; curves.append(c)
            x = (np.arange(len(curves[0])) + 1) * P3.TICK_S
            ax[k - 1].plot(x, np.nanmean(curves, 0), color=col, label=s)
            ax[k - 1].set_title(["", "S1: X on", "S2: Y on", "S3: X off (reversal)", "S4: Y off (reversal)"][k])
            ax[k - 1].axhline(0, color="k", lw=0.5)
            ax[k - 1].set_xlabel("seconds since body change")
    ax[0].set_ylabel("imagination error - nominal ref\n(normalized, current body)")
    ax[-1].legend(fontsize=7)
    fig.suptitle(f"Rung 11, {body} (simulation only): recovery after each body change, oracle gate, mean of test lifetimes")
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, f"recovery_{body}.png"), dpi=120); plt.close(fig)


if __name__ == "__main__":
    main()

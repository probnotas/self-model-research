"""Scoring every signal on the calibration / classifier / test episodes, and the pre-registered statistics."""
import numpy as np

import common as C
import signals as G

B_BOOT = 10000 if C.SCALE == "full" else 200


def adequacy(body):
    """Amendment 1.3: fraction of the 100 nominal calibration episodes upright for the full episode."""
    d, _ = C.load(body, "calib")
    frac = float((d["fell_step"] < 0).mean())
    return dict(upright_fraction=frac, confirmatory=bool(frac >= 0.70), flag_90=bool(frac < 0.90))


class Scored:
    """All episode-level quantities for one body and one model seed."""

    def __init__(self, body, seed):
        self.body, self.seed = body, seed
        self.cal, self.cal_sp = C.load(body, "calib")
        self.test, self.sp = C.load(body, "test")
        self.clf, self.clf_sp = C.load(body, "clf")
        Lc = G.log_window(G.raw_signals(body, self.cal, seed), body)
        for i, f in enumerate(self.cal["fell_step"]):          # calibration = nominal behaviour only: drop post-fall windows
            if f >= 0:
                for k in Lc:
                    Lc[k][i, ..., max(f - 1, 0):] = np.nan
        self.stats = G.calibrate(Lc)
        self.Lc = Lc
        self.L = {"test": G.log_window(G.raw_signals(body, self.test, seed), body),
                  "clf": G.log_window(G.raw_signals(body, self.clf, seed), body)}
        self.up = {"test": C.upright_through(body, self.test, self.sp), "clf": C.upright_through(body, self.clf, self.clf_sp)}
        self.cond = np.array([s["cond"] for s in self.sp]); self.typ = np.array([s["type"] for s in self.sp])
        self.thr, self.E, self.Ssus = {}, {}, {}

    def signal(self, name):
        if name in self.E:
            return self.E[name]
        Sc = G.sustained(G.abs_z(self.Lc, self.stats, name), self.body)
        Ec = G.episode_scores(Sc, self.cal_sp, self.body)
        up_c = C.upright_through(self.body, self.cal, self.cal_sp)
        self.thr[name] = float(np.percentile(Ec[up_c], 95)) if up_c.any() else float("nan")   # nan: no upright calibration
        S = G.sustained(G.abs_z(self.L["test"], self.stats, name), self.body)
        self.Ssus[name] = S
        self.E[name] = G.episode_scores(S, self.sp, self.body)
        return self.E[name]

    def late(self, name, split="test"):
        sp = self.sp if split == "test" else self.clf_sp
        return G.late_signed_z(self.L[split], sp, self.body, self.Lc, self.cal_sp, name)


def boot_auroc(score_pos, score_neg, B=B_BOOT, seed=0, level=0.95):
    """Point AUROC and a percentile CI at `level`; resamples positives and negatives (stratified)."""
    pos, neg = np.asarray(score_pos, float), np.asarray(score_neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return dict(auroc=float("nan"), ci95=[float("nan"), float("nan")], n_pos=len(pos), n_neg=len(neg),
                    note="not computable: no upright episodes in one group")
    M = (pos[:, None] > neg[None]) + 0.5 * (pos[:, None] == neg[None])
    rng = np.random.default_rng(seed)
    bs = np.array([M[rng.integers(0, len(pos), len(pos))][:, rng.integers(0, len(neg), len(neg))].mean() for _ in range(B)])
    q = 100 * (1 - level) / 2
    return dict(auroc=float(M.mean()), ci95=[float(np.percentile(bs, q)), float(np.percentile(bs, 100 - q))],
                ci_level=level, n_pos=len(pos), n_neg=len(neg))


def paired_diff(sa_pos, sa_neg, sb_pos, sb_neg, B=B_BOOT, seed=0):
    """AUROC(a) - AUROC(b) on the SAME episodes; one shared resample of positives and negatives."""
    if len(sa_pos) == 0 or len(sa_neg) == 0:
        return dict(diff=float("nan"), ci95=[float("nan"), float("nan")], p=float("nan"), note="not computable")
    Ma = (sa_pos[:, None] > sa_neg[None]) + 0.5 * (sa_pos[:, None] == sa_neg[None])
    Mb = (sb_pos[:, None] > sb_neg[None]) + 0.5 * (sb_pos[:, None] == sb_neg[None])
    rng = np.random.default_rng(seed); d = []
    for _ in range(B):
        ip, ineg = rng.integers(0, len(sa_pos), len(sa_pos)), rng.integers(0, len(sa_neg), len(sa_neg))
        d.append(Ma[ip][:, ineg].mean() - Mb[ip][:, ineg].mean())
    d = np.array(d)
    p = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))          # two-sided paired bootstrap p (Amendment 1.1)
    return dict(diff=float(Ma.mean() - Mb.mean()), ci95=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], p=p)


def rate_ci(x, B=B_BOOT, seed=0):
    x = np.asarray(x, float)
    if len(x) == 0:
        return dict(rate=None, ci95=None, n=0)
    rng = np.random.default_rng(seed)
    bs = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return dict(rate=float(x.mean()), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], n=int(len(x)))


def detector_report(sc, name):
    """Everything PREREG lists for one signal: AUROC per type and size, alarms, time to detect, falls."""
    E, up, thr = sc.signal(name), sc.up["test"], sc.thr[name]
    nom = (sc.cond == "nominal") & up
    ttd = G.time_to_detect(sc.Ssus[name], sc.sp, sc.body, thr)
    dt = C.BODY[sc.body]["dt"]
    rep = dict(threshold=thr, per_type={}, per_condition={})
    for t in C.body_types(sc.body):
        pos = (sc.typ == t) & up
        rep["per_type"][t] = boot_auroc(E[pos], E[nom])
    for c in C.conditions(sc.body):
        m = (sc.cond == c) & up
        alarms = E[m] >= thr
        det = [ttd[i] for i in np.where(m)[0] if ttd[i] is not None]
        rep["per_condition"][c] = dict(
            n_upright=int(m.sum()), n_fell=int(((sc.cond == c) & ~up).sum()),
            alarm=rate_ci(alarms),
            auroc_vs_nominal=boot_auroc(E[m], E[nom]) if c != "nominal" else None,
            ttd_median_steps=float(np.median(det)) if det else None,
            ttd_median_s=float(np.median(det) * dt) if det else None,
            alarm_counting_falls_as_alarms=float(np.mean(np.r_[alarms, np.ones(int(((sc.cond == c) & ~up).sum()))])))
    return rep

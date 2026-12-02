"""Rung 11 Phase 2: pretrain the body-code JEPA, train the frozen detectors, build the three gates.

    python rung11/phase2_gates.py            # SCALE=smoke for a tiny CPU check

Writes <OUT>/<body>/: jepa_code_s{0,1,2}.pkl, detectors.pkl, gates_{dev,test}.npz, and <OUT>/phase2.json
(D0-recent threshold, gate accuracy: WHEN = D0-recent alarms, WHAT = pattern classifier). SIMULATION ONLY.

Gates (step-level masks of transitions an updater may learn from; every mode drops invalid transitions):
  ungated  every valid transition
  oracle   drops [onset, onset + duration + 1 s] of every true push and delay
  learned  drops [t_a - 3 s, t_a + 3 s] around every D0-recent alarm onset t_a that the classifier labels
           push or delay. Alarms labelled payload or weak, and quiet periods, are kept.
D0-recent (DEVIATIONS #2, approved by the PI): Rung 10's command gain per actuator group, 1 s windows,
compared with the agent's own recent past (mean over [t - 40 s, t - 10 s]) instead of with nominal, in
units of the SD of that difference on nominal streams. Score = max over groups of |z|, sustained = min
over the last 1 s. Threshold = 99.5th percentile of the sustained score on the nominal streams.
"""
import json
import os
import pickle
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common11 as C  # noqa: E402
import models11 as M  # noqa: E402
import signals as S10  # noqa: E402  (rung10/signals.py)

import jax  # noqa: E402
import numpy as np  # noqa: E402

FULL = C.FULL
REF_S = (40.0, 10.0) if FULL else (6.0, 2.0)
FEAT_S = 3.0 if FULL else 1.0
MATCH_S = 5.0 if FULL else 1.5
REFRACT_S = 5.0 if FULL else 1.0
LEARN_EXCL_S = 3.0 if FULL else 1.0
ORACLE_PAD_S = 1.0 if FULL else 0.3
THETA_Q = 99.5
EPOCHS = 30 if FULL else 2
MSEEDS = (0, 1, 2) if FULL else (0,)
FEATS = ("A", "B", "C", "D0_global", "motion")
CLASSES = ("payload", "weak", "push", "delay")


def load(body, name):
    return dict(np.load(os.path.join(C.out_dir(body), f"{name}.npz")))


def pretrain_transitions(body):
    d = load(body, "pretrain")
    ok = C.valid_transitions(body, d["fell"].astype(bool))
    i, t = np.where(ok)
    return d["s"][i, t], d["base"][i, t], d["a"][i, t], d["s"][i, t + 1]


# ---------------------------------------------------------------- masked windows
def mwin(x, m, w):
    """Trailing mean over w steps of x where m; NaN if fewer than w/2 valid steps. x (..., T)."""
    x = np.where(m, x, 0.0); m = m.astype(float)
    cs = lambda v: np.concatenate([np.zeros(v.shape[:-1] + (1,)), np.cumsum(v, -1)], -1)
    cx, cm = cs(x), cs(m)
    out = np.full(x.shape, np.nan)
    num, cnt = cx[..., w:] - cx[..., :-w], cm[..., w:] - cm[..., :-w]
    with np.errstate(invalid="ignore", divide="ignore"):
        out[..., w - 1:] = np.where(cnt >= w / 2, num / np.maximum(cnt, 1), np.nan)
    return out, None


def lagged_mean(L, a, b):
    """Mean of L over [t - a, t - b) (steps), ignoring NaN; NaN if under half valid."""
    v = ~np.isnan(L); x = np.where(v, L, 0.0)
    cs = lambda u: np.concatenate([np.zeros(u.shape[:-1] + (1,)), np.cumsum(u, -1)], -1)
    cx, cv = cs(x), cs(v.astype(float))
    T = L.shape[-1]; out = np.full(L.shape, np.nan)
    t = np.arange(a, T)
    num, cnt = cx[..., t - b] - cx[..., t - a], cv[..., t - b] - cv[..., t - a]
    with np.errstate(invalid="ignore", divide="ignore"):
        out[..., a:] = np.where(cnt >= (a - b) / 2, num / np.maximum(cnt, 1), np.nan)
    return out


def raw(body, det, d, ok):
    """Per-step detector signals on (N, T) recordings, NaN where the transition is invalid."""
    s, b, a = d["s"], d["base"], d["a"]
    Sx, S2, Bm, Ac = s[:, :-1], s[:, 1:], b[:, :-1], a[:, :-1]
    m = ok[:, :-1]
    out = {}
    mf, mi, mg = det["forward"], det["inverse"], det["gain"]
    out["C"] = np.linalg.norm((S10.apply_mlp(mf, np.concatenate([Sx, Ac], -1)) - (S2 - Sx)) / mf["state_std"], axis=-1)
    out["B"] = np.linalg.norm(S10.apply_mlp(mi, np.concatenate([Sx, S2], -1)) - Ac, axis=-1)
    out["A"] = S10.jepa_error(det["jepa"], Sx, Ac, S2)
    out["motion"] = np.linalg.norm(S2 - Sx, axis=-1)
    r = Ac - Bm
    rh = S10.apply_mlp(mg, np.concatenate([Sx, Bm, S2], -1))
    groups = det["groups"]
    num = np.stack([(rh[..., g] * r[..., g]).sum(-1) for g in groups], 1)    # (N, G, T-1)
    den = np.stack([(r[..., g] ** 2).sum(-1) for g in groups], 1)
    return out, num, den, m


def logwin(body, out, num, den, m):
    w = C.steps(body, C.C10.WIN_S)
    L = {}
    for k in ("A", "B", "C", "motion"):
        L[k] = np.log(np.maximum(mwin(out[k], m, w)[0], 1e-9))
    nw, dw = mwin(num, m[:, None], w)[0], mwin(den, m[:, None], w)[0]
    L["D0"] = np.log(np.clip(nw / np.maximum(dw, 1e-12), 1e-3, None))
    gn, gd = mwin(num.sum(1), m, w)[0], mwin(den.sum(1), m, w)[0]
    L["D0_global"] = np.log(np.clip(gn / np.maximum(gd, 1e-12), 1e-3, None))
    return L


def diffs(body, L):
    a, b = C.steps(body, REF_S[0]), C.steps(body, REF_S[1])
    return {k: v - lagged_mean(v, a, b) for k, v in L.items()}


def sustained(x, p):
    from numpy.lib.stride_tricks import sliding_window_view
    out = np.zeros(x.shape)
    out[..., p - 1:] = sliding_window_view(np.nan_to_num(x, nan=0.0), p, axis=-1).min(-1)
    return out


def d0_score(body, Dd, sd):
    z = np.abs(Dd["D0"] / sd["D0"][None, :, None])
    return sustained(np.nanmax(np.where(np.isnan(z), -np.inf, z), 1).clip(0), C.steps(body, C.C10.PERSIST_S))


def onsets(body, sus, theta):
    r = C.steps(body, REFRACT_S)
    out = []
    for i in range(sus.shape[0]):
        above = sus[i] >= theta
        on = []
        for t in np.where(above)[0]:
            if t >= r and not above[t - r:t].any():
                on.append(int(t))
        out.append(on)
    return out


def features(body, Dd, sd, i, t):
    f = C.steps(body, FEAT_S)
    return np.array([np.nanmean(Dd[k][i, t:t + f]) / sd[k] for k in FEATS])


def true_events(spec):
    """Body changes at segment boundaries 1..4 (on: X, Y; off: X, Y) and world events."""
    b, X, Y = spec["bounds"], spec["X"], spec["Y"]
    ev = [dict(t=b[1], cls=X, body=True), dict(t=b[2], cls=Y, body=True),
          dict(t=b[3], cls=X, body=True), dict(t=b[4], cls=Y, body=True)]
    ev += [dict(t=e["t"], cls=e["kind"], body=False, dur=e["dur"]) for e in spec["events"]]
    return sorted(ev, key=lambda e: e["t"])


def match(body, evs, ons):
    w = C.steps(body, MATCH_S)
    used, out = set(), []
    for e in evs:
        hit = [t for t in ons if e["t"] <= t <= e["t"] + w and t not in used]
        out.append(hit[0] if hit else None)
        if hit:
            used.add(hit[0])
    return out, [t for t in ons if t not in used]


def main():
    t_all = time.time()
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix
    res = dict(scale=C.SCALE, device=str(jax.devices()[0]), ref_s=REF_S, feat_s=FEAT_S, match_s=MATCH_S,
               theta_quantile=THETA_Q, features=FEATS, classes=CLASSES, bodies={})
    for body in C.BODIES:
        t0 = time.time(); br = {}
        d = C.out_dir(body)
        S, Bm, A, S2 = pretrain_transitions(body)
        br["pretrain_transitions"] = int(len(S))
        for sd_ in MSEEDS:
            p = os.path.join(d, f"jepa_code_s{sd_}.pkl")
            if not os.path.exists(p):
                pickle.dump(M.fit_jepa_code(S, A, S2, sd_, EPOCHS), open(p, "wb"))
        dp = os.path.join(d, "detectors.pkl")
        if os.path.exists(dp):
            det = pickle.load(open(dp, "rb"))
        else:
            S10.EPOCHS = EPOCHS
            det = dict(gain=S10.fit_mlp(np.concatenate([S, Bm, S2], 1), A - Bm, 0, "gain-inverse"),
                       inverse=S10.fit_mlp(np.concatenate([S, S2], 1), A, 0, "inverse"),
                       forward=S10.fit_mlp(np.concatenate([S, A], 1), S2 - S, 0, "forward"),
                       jepa=S10.fit_jepa(S, A, S2, 0), groups=S10.actuator_groups(body))
            det["forward"]["state_std"] = S.std(0) + 1e-6
            pickle.dump(det, open(dp, "wb"))

        def prep(name):
            dd = load(body, name)
            ok = C.valid_transitions(body, dd["fell"].astype(bool))
            if "T" in dd:
                for i, T in enumerate(dd["T"]):
                    ok[i, T - 1:] = False
            out, num, den, m = raw(body, det, dd, ok)
            return dd, ok, diffs(body, logwin(body, out, num, den, m))
        # calibration on nominal streams
        _, _, Ds = prep("streams")
        sd = {k: float(np.nanstd(v)) + 1e-9 for k, v in Ds.items() if k != "D0"}
        sd["D0"] = np.nanstd(Ds["D0"], axis=(0, 2)) + 1e-9
        sus = d0_score(body, Ds, sd)
        start = C.steps(body, REF_S[0] + C.C10.WIN_S + C.C10.PERSIST_S)
        theta = float(np.percentile(sus[:, start:], THETA_Q))
        mins = sus[:, start:].size * C.BODY[body]["dt"] / 60
        br["theta"] = theta
        br["streams_false_alarms_per_min"] = float(sum(len(o) for o in onsets(body, sus, theta)) / mins)
        # classifier on classifier lifetimes
        dc, _, Dc = prep("life_clf")
        specs = json.load(open(os.path.join(d, "life_clf.json")))
        ons = onsets(body, d0_score(body, Dc, sd), theta)
        X, y = [], []
        for i, sp in enumerate(specs):
            evs = true_events(sp)
            m_, _ = match(body, evs, ons[i])
            for e, t in zip(evs, m_):
                anchor = t if t is not None else e["t"] + C.steps(body, 1.0 if FULL else 0.3)
                f = features(body, Dc, sd, i, anchor)
                if np.isfinite(f).all():
                    X.append(f); y.append(e["cls"])
        X, y = np.array(X), np.array(y)
        scaler = StandardScaler().fit(X)
        clf = LogisticRegression(max_iter=2000).fit(scaler.transform(X), y)
        br["classifier_train"] = dict(n=int(len(y)), per_class={c: int((y == c).sum()) for c in CLASSES})
        pickle.dump(dict(scaler=scaler, clf=clf, sd=sd, theta=theta), open(os.path.join(d, "gate.pkl"), "wb"))
        # gates on dev and test lifetimes
        for split in ("dev", "test"):
            dd, ok, Dd = prep(f"life_{split}")
            specs = json.load(open(os.path.join(d, f"life_{split}.json")))
            ons = onsets(body, d0_score(body, Dd, sd), theta)
            Nl, Tm = ok.shape
            masks = dict(ungated=ok.copy(), oracle=ok.copy(), learned=ok.copy())
            when = {c: [0, 0] for c in CLASSES}; truth, pred, fa, alarms = [], [], 0, []
            for i, sp in enumerate(specs):
                for e in sp["events"]:
                    masks["oracle"][i, e["t"]:e["t"] + e["dur"] + C.steps(body, ORACLE_PAD_S)] = False
                evs = true_events(sp)
                m_, extra = match(body, evs, ons[i])
                fa += len(extra)
                lab = {}
                for t in ons[i]:
                    f = features(body, Dd, sd, i, t)
                    lab[t] = str(clf.predict(scaler.transform(np.nan_to_num(f)[None]))[0])
                    if lab[t] in ("push", "delay"):
                        x = C.steps(body, LEARN_EXCL_S)
                        masks["learned"][i, max(0, t - x):t + x] = False
                    alarms.append(dict(life=i, t=t, label=lab[t]))
                for e, t in zip(evs, m_):
                    when[e["cls"]][1] += 1
                    if t is not None:
                        when[e["cls"]][0] += 1
                        truth.append(e["cls"]); pred.append(lab[t])
            minutes = float(sum(sp["T"] for sp in specs) * C.BODY[body]["dt"] / 60)
            truth, pred = np.array(truth), np.array(pred)
            isb = lambda v: np.isin(v, ("payload", "weak"))
            br[f"gate_{split}"] = dict(
                when_hit_rate={c: dict(hit=h, n=n, rate=(h / n if n else None)) for c, (h, n) in when.items()},
                false_alarms_per_min=fa / minutes, n_alarms=len(alarms), minutes=minutes,
                what_balanced_accuracy_4class=(float(balanced_accuracy_score(truth, pred)) if len(truth) else None),
                what_confusion=(confusion_matrix(truth, pred, labels=list(CLASSES)).tolist() if len(truth) else None),
                what_body_vs_world_accuracy=(float((isb(truth) == isb(pred)).mean()) if len(truth) else None),
                kept_fraction={k: float(v.sum() / max(ok.sum(), 1)) for k, v in masks.items()})
            np.savez_compressed(os.path.join(d, f"gates_{split}.npz"), **masks)
            json.dump(alarms, open(os.path.join(d, f"alarms_{split}.json"), "w"))
            print(f"  {body} gate {split}: {json.dumps(br[f'gate_{split}'], default=str)[:600]}", flush=True)
        br["seconds"] = time.time() - t0
        res["bodies"][body] = br
    res["total_seconds"] = time.time() - t_all
    json.dump(res, open(os.path.join(C.OUT, "phase2.json"), "w"), indent=1, default=float)
    print("PHASE 2 done")


if __name__ == "__main__":
    main()

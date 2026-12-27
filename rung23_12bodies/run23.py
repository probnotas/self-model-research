"""Rung 23 steps for one body. SIMULATION ONLY. Everything up to 'dev' uses training seeds only.
    python run23.py accept BODY    128 normal walks: the policy may fall in at most 5% (legged only)
    python run23.py train  BODY    normal data, estimator, self-model, fault sizes, classifier, cutoff
    python run23.py dev    BODY    a training-seed rehearsal of the test
    python run23.py test   BODY    new test seeds, once; refuses unless ALLOW_TEST23=1 (set after the prereg is pushed)"""
import json, os, pickle, sys, time
import numpy as np
import data23 as D
import pipe23 as P
from signals23 import Signals, self_test

FAST = os.environ.get("FAST23") == "1"
WK = int(os.environ.get("WORKERS", "6"))
N_MODEL = {True: 40, False: 60}                # normal episodes (legged, arm)
N_EST, N_FIT, N_FIT_H, N_SIZE = 4, 20, 40, 12
N_DEV, N_DEV_H, N_TEST, N_TEST_H = 10, 20, 30, 60
if FAST: N_MODEL, N_EST, N_FIT, N_FIT_H, N_SIZE, N_DEV, N_DEV_H = {True: 14, False: 24}, 2, 6, 12, 5, 4, 6
DAMP, STICK = (0.25, 0.5, 1.0, 2.0, 4.0, 7.0), (0.1, 0.2, 0.4, 0.8, 1.2)
f_models = lambda b: os.path.join(D.OUT, f"r23_model_{b}.pkl")


def save(name, x): json.dump(x, open(os.path.join(D.RES, name), "w"), indent=1)


def base_strength(b):
    if D.is_leg(b): return dict(weak=0.7, patch=0.25, floor=0.25, onefoot=0.25, push=0.1, damp=2.0)
    w = D.body(b).payload * 9.81
    return dict(weak=0.7, force=w, obstacle=2 * w, damp=1.0)


def specs(split, b, n, nh=None, cs=None):
    return [D.spec(split, b, c, i) for c in (cs or D.conds(b)) for i in range(nh if (nh is not None and c == "healthy") else n)]


def accept(b):
    sp = specs("accept", b, 128, cs=["healthy"])
    for s in sp: s["T"] = int(60 / D.dt_of(b))
    r = D.simulate(sp, {}, WK)
    f = sum(int(g["fell"]) >= 0 for _, g in r); v = np.array([np.nanmean(g["vel"][100:], 0) for _, g in r])
    out = dict(body=b, walks=128, seconds=60, falls=f, rate=f / 128, passed=f / 128 <= 0.05, mean_velocity=np.nanmean(v, 0).tolist())
    save(f"accept_{b}.json", out); print(out, flush=True); return out


def sizes_of(b, sp, st, est, sm, fp):
    out = []
    for r in P.episode_rows(b, sp, D.simulate(sp, st, WK), est, sm, fp, "grounded"):
        if r["X"]: out.append(r["X"][min(1, len(r["X"]) - 1)][r["names"].index("size")])
    return float(np.median(out)) if out else None, len(out)


def train(b):
    t0 = time.time(); say = lambda *a: print(f"  [{b} {time.time() - t0:4.0f} s]", *a, flush=True)
    assert self_test()
    leg, st = D.is_leg(b), base_strength(b)
    sp = specs("model", b, N_MODEL[leg], cs=["healthy"]); rec = D.simulate(sp, st, WK); say("normal episodes", len(sp))
    est, info = None, {}
    if leg:
        sc = specs("model", b, N_EST, cs=[c for c in D.conds(b) if c != "healthy"]); rc = D.simulate(sc, st, WK)
        est = P.fit_estimator(sp + sc, rec + rc); del rc; say("velocity estimator, loss", round(est["loss"], 4))
    else:
        eff = np.mean([np.abs(o["u"] - o["q"]).mean(0) for o, _ in rec], 0); ref = eff * D.body(b).kp0[:D.body(b).n]
        info["stick_ref_Nm"] = ref.tolist()
    sm = P.fit_self_model(sp, rec, est); say("self-model, loss", round(sm["loss"], 4))
    fp = P.Fingerprint(b); wins = {p: [] for p in P.MIX}
    if leg: fp.inv = P.fit_inverse(sp, rec, fp.groups, fp.torque); say("inverse models", [round(m["loss"], 3) for m in fp.inv])
    for k, (s, (o, _)) in enumerate(zip(sp, rec)):
        for p in (P.MIX if leg else ["grounded"]):
            z = Signals(o, s["seed"], p, D.dt_of(b))
            if z.n < s["tc"] + fp.W + 60: continue
            R = fp.prepare(z, est, sm, s["tc"]); wins[p].append((R, P.windows(s, R, fp.W)[::2]))
    fp.fit_normal(wins["grounded"]); say("normal episodes used", len(wins["grounded"]))
    if leg: fp.fit_inv_normal(list(wins.values()))
    del rec, wins
    # fault sizes: every change except the ones fixed by the spec is matched to the weak joint / leg
    grid = {"damp": DAMP} if leg else {"damp": DAMP, "stick": STICK}
    if b == "g1": grid, st["damp"] = {}, 7.0           # x8 in total, as Rungs 17 to 22
    if grid:
        w, _ = sizes_of(b, specs("size", b, 2 * N_SIZE, cs=["weak"]), st, est, sm, fp); info["size_weak"] = w
        for c, g in grid.items():
            rows = []
            for a in g:
                z, n = sizes_of(b, specs("size", b, N_SIZE, cs=[c]), dict(st, **{c: a if c == "damp" else (a * ref).tolist()}), est, sm, fp); rows.append((a, z, n))
            ok = [r for r in rows if r[1] is not None and r[2] >= 0.7 * N_SIZE]        # enough episodes last long enough
            ok = ok or [(g[0], w, 0)]                                                  # none lasts: the smallest dose
            near = [r for r in ok if abs(r[1] - w) <= 0.3]                            # the smallest dose that matches, else the closest
            a = (near[0] if near else min(ok, key=lambda r: abs(r[1] - w)))[0]
            st[c] = a if c == "damp" else (a * ref).tolist(); info[f"grid_{c}"] = rows; info[c] = a
        say("sizes: weak", round(w, 2), {k: v for k, v in info.items() if k.startswith("grid") or k in grid})
    sf = specs("fit", b, N_FIT, N_FIT_H, [c for c in D.conds(b) if c != "load"]); rec = D.simulate(sf, st, WK); say("fit episodes", len(sf))
    rows = {p: P.episode_rows(b, sf, rec, est, sm, fp, p) for p in P.PROFILES}; del rec; say("fingerprints")
    pickle.dump(rows, open(os.path.join(D.OUT, f"rows_fit_{b}.pkl"), "wb"))
    clf, cv = fit_classifier(b, rows); say("classifier", cv)
    pickle.dump(dict(est=est, sm=sm, fp=fp, strength=st, clf=clf, info=info, cv=cv), open(f_models(b), "wb"))
    save(f"train_{b}.json", dict(body=b, strength=st, info=info, clf=clf, cv=cv, seconds=time.time() - t0)); return rows


def truth_blank(b):
    """Signal rule: with every simulator truth value replaced by NaN, all features and decisions must be bit-identical."""
    M = pickle.load(open(f_models(b), "rb")); st = M["strength"]
    sp = [D.spec("dev", b, c, 0) for c in D.conds(b)]; rec = D.simulate(sp, st, WK)
    blank = [(o, {k: (v if k == "fell" else np.full_like(np.asarray(v, float), np.nan)) for k, v in g.items()}) for o, g in rec]
    same = True
    for p in P.PROFILES:
        x, y = (P.episode_rows(b, sp, r, M["est"], M["sm"], M["fp"], p) for r in (rec, blank))
        same &= all(np.array_equal(np.array(i["X"]), np.array(j["X"])) and np.isfinite(np.array(i["X"])).all() for i, j in zip(x, y))
    bad = 0
    s = Signals(rec[0][0], 0, "grounded", D.dt_of(b))
    for k in ("vel", "xy", "contact", "touch", "held", "friction", "torque"):
        try: s[k]
        except Exception: bad += 1
    out = dict(body=b, episodes=len(sp), identical_without_truth=bool(same), forbidden_reads_refused=f"{bad}/7"); save(f"signals_{b}.json", out); print(out, flush=True)
    assert same and bad == 7


def fit_rows(b, rows):
    """One row per check. A slow fault counts as body only once at least half of it has happened."""
    X, y, e, names = [], [], [], None
    for p in rows:
        for r in rows[p]:
            isb = r["cond"] in D.bodyc(b); names = r.get("names", names)
            for k, x in enumerate(r["X"]):
                if isb and r["cond"].endswith("_s") and k * P.EVERY_S + P.WIN_S / 2 < 0.5 * D.RAMP: continue
                X.append(x); y.append(isb); e.append(r["i"] % 4)
    return np.array(X), np.array(y, float), np.array(e), names


def fit_classifier(b, rows):
    """Weights: body and not-body equal. The cutoff is the lowest one that keeps wrong repair requests at or under 2% of
    not-body training episodes, each scored by a classifier that did not see it (4 folds)."""
    X, y, e, names = fit_rows(b, rows)
    w = lambda y: np.where(y > 0, 0.5 / max(y.mean(), 1e-9), 0.5 / max(1 - y.mean(), 1e-9))
    m = P.logistic(X, y, w(y)); folds = [P.logistic(X[e != k], y[e != k], w(y[e != k])) for k in range(4)]
    peak, ep = [], []                              # highest cutoff at which the episode still gets a repair request
    for p in rows:
        for r in rows[p]:
            s = P.score(folds[r["i"] % 4], np.array(r["X"])) if r["X"] else np.array([])
            run = [s[i:i + P.RULE].min() for i in range(len(s) - P.RULE + 1)]
            peak.append(max(run) if run else -99.0); ep.append((p, r["cond"] in D.bodyc(b)))
    peak, bod = np.array(peak), np.array([q[1] for q in ep]); pr = np.array([q[0] for q in ep])
    cuts = [c for c in np.arange(0, 8.01, 0.25) if (peak[~bod] > c).mean() <= 0.02]
    m["cut"] = float(cuts[0]) if cuts else 8.0; m["names"] = names
    return m, dict(cut=m["cut"], **{p: dict(body=float((peak[bod & (pr == p)] > m["cut"]).mean()), not_body=float((peak[~bod & (pr == p)] > m["cut"]).mean())) for p in rows})


def evaluate(b, split, n, nh):
    t0 = time.time(); M = pickle.load(open(f_models(b), "rb")); st = M["strength"]
    sp = specs(split, b, n, nh); rec = D.simulate(sp, st, WK); out = dict(body=b, split=split, n=len(sp)); allrows = {}
    if D.is_leg(b):
        e = {}
        for p in P.PROFILES:
            v = {}
            for s, (o, g) in zip(sp, rec):
                z = Signals(o, s["seed"], p, D.dt_of(b)); d = P.N.predict(M["est"], P.est_inputs(z)) - g["vel"][:z.n]
                v.setdefault(s["cond"], []).append((d[s["tc"]:] ** 2).mean(0))
            e[p] = {c: np.sqrt(np.nanmean(x, 0)).tolist() for c, x in v.items()}
        out["velocity_rmse"] = e
    for p in P.PROFILES:
        rows = P.episode_rows(b, sp, rec, M["est"], M["sm"], M["fp"], p)
        for r in rows:
            r["score"] = P.score(M["clf"], np.array(r["X"])).tolist() if r["X"] else []
            r["ask"] = P.ask(np.array(r["score"]) > M["clf"]["cut"])
        allrows[p] = rows; out[p] = summary(b, rows); show(b, p, out[p])
    pickle.dump(allrows, open(os.path.join(D.OUT, f"rows_{split}_{b}.pkl"), "wb"))
    save(f"{split}_{b}.json", out); print(f"  [{b} {time.time() - t0:.0f} s]", flush=True); return out


def summary(b, rows):
    hit = lambda r: r["ask"] is not None
    per = {}
    for c in D.conds(b):
        x = [r for r in rows if r["cond"] == c]
        t = [10 + 5 * r["ask"] if hit(r) else np.inf for r in x]; md = float(np.median(t)) if x else np.inf
        size = [max(q[0] for q in r["X"]) for r in x if r["X"]]
        per[c] = dict(n=len(x), repair=sum(map(hit, x)), falls=sum(r["fell"] >= 0 for r in x), under3=sum(len(r["X"]) < 3 for r in x),
                      median_s=md if np.isfinite(md) else None, median_max_size=float(np.median(size)) if size else None)
    B, Wd = [hit(r) for r in rows if r["cond"] in D.bodyc(b)], [hit(r) for r in rows if r["cond"] in D.worldc(b)]
    Nn = [hit(r) for r in rows if r["cond"] == "healthy"]
    return dict(per=per, body=[int(sum(B)), len(B)], world=[int(sum(Wd)), len(Wd)], normal=[int(sum(Nn)), len(Nn)],
                accuracy=float((np.mean(B) + 1 - np.mean(Wd)) / 2), accuracy_plain=float((sum(B) + len(Wd) - sum(Wd)) / (len(B) + len(Wd))),
                false_repairs=float((sum(Wd) + sum(Nn)) / (len(Wd) + len(Nn))))


def show(b, p, s):
    print(f"  {b} {p}: accuracy {s['accuracy']:.3f}, body {s['body']}, world {s['world']}, normal {s['normal']}; " +
          ", ".join(f"{c} {v['repair']}/{v['n']}" + (f" fell {v['falls']}" if v["falls"] else "") for c, v in s["per"].items()), flush=True)


if __name__ == "__main__":
    step, b = sys.argv[1], sys.argv[2]
    if step == "accept": accept(b)
    elif step == "train": train(b)
    elif step == "dev": evaluate(b, "dev", N_DEV, N_DEV_H)
    elif step == "signals": truth_blank(b)
    elif step == "test":
        assert os.environ.get("ALLOW_TEST23") == "1", "test seeds are locked until the prereg is pushed"
        assert not os.path.exists(os.path.join(D.RES, f"test_{b}.json")), "the test runs once"
        evaluate(b, "test", N_TEST, N_TEST_H)

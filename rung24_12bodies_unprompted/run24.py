"""Rung 24 steps for one body. SIMULATION ONLY.  python run24.py size|fit|dev|signals|test BODY"""
import json, os, pickle, sys, time
import numpy as np
import core24 as C
from core24 import D, P
from score24 import summary, show, ask_time
WK = int(os.environ.get("WORKERS", "6")); PR = P.PROFILES
FAST = os.environ.get("SMOKE24") == "1"
f_out = lambda n: os.path.join(C.OUT, n)
jdump = lambda n, x: json.dump(x, open(os.path.join(C.RES, n), "w"), indent=1, default=float)


def strength(b):
    st = dict(C.load(b)["strength"])
    if not D.is_leg(b): st["obstacle"] = json.load(open(os.path.join(C.RES, f"size_{b}.json")))["obstacle"]
    return st


def size(b):
    """Arms: smallest stiffness visible in at least 80% of training episodes (equal numbers of checks, 95th percentile of normal)."""
    st = dict(C.load(b)["strength"]); base = st["obstacle"]; kw = dict(onset=(10, 12), after=70); jobs = []
    for i in range(20): jobs.append((C.spec("size", b, "healthy", i, **kw), st, ["grounded"]))
    G = (1, 4, 16, 64)
    for k in G: jobs += [(C.spec("size", b, "obstacle", i, **kw), dict(st, obstacle=base * k), ["grounded"]) for i in range(10)]
    R = C.run(jobs, WK)
    def peak(r):
        j = r["names"].index("size"); e, x = r["grounded"]["end"], r["grounded"]["X"][:, j]; return x[e - C.WIN >= r["onset"]][:12].max()
    q = np.percentile([peak(r) for r in R[:20]], 95); rows = []
    for n, k in enumerate(G):
        x = R[20 + 10 * n:30 + 10 * n]; bad = sum("error" in r for r in x)
        rows.append(dict(mult=k, unstable=bad, visible=None if bad else int(sum(peak(r) > q for r in x)), touch=None if bad else float(np.mean([r["touch"] for r in x]))))
    ok = [r for r in rows if not r["unstable"]]; good = [r for r in ok if r["visible"] >= 8]; c = good[0] if good else ok[-1]
    out = dict(body=b, grid=rows, mult=c["mult"], obstacle=base * c["mult"], noticeable=bool(good)); jdump(f"size_{b}.json", out); print(json.dumps(out), flush=True)


def fit_rows(b, rows, cols):
    X, y, e = [], [], []
    for r in rows:
        isb = C.is_body(b, r["cond"]); slow = r["cond"].endswith("_s")
        for p in PR:
            for x, end in zip(r[p]["X"], r[p]["end"]):
                since = end - C.WIN / 2 - r["onset"]                          # middle of the window, after onset
                if isb and end > r["onset"]:
                    if since < (0.5 * D.RAMP if slow else 0): continue        # fault barely present: not used for training
                    y.append(1)
                else: y.append(0)
                X.append(x[cols]); e.append(r["i"] % 4)
    return np.array(X, float), np.array(y, float), np.array(e)


def peaks(m, r, p, cols):
    s = P.score(m, r[p]["X"][:, cols].astype(float)) if len(r[p]["X"]) else np.array([])
    q = [s[i:i + C.K].min() for i in range(len(s) - C.K + 1)]; return max(q) if q else -99.0


def fit_classifier(b, rows, cols, names):
    X, y, e = fit_rows(b, rows, cols); w = lambda y: np.where(y > 0, .5 / y.mean(), .5 / (1 - y.mean()))
    m = P.logistic(X, y, w(y)); F = [P.logistic(X[e != k], y[e != k], w(y[e != k])) for k in range(4)]
    pk = {(id(r), p): peaks(F[r["i"] % 4], r, p, cols) for r in rows for p in PR}
    nb = np.array([pk[id(r), p] for r in rows for p in PR if not C.is_body(b, r["cond"])])
    cuts = [c for c in np.arange(0, 8.01, .25) if (nb > c).mean() <= .02]; m["cut"] = float(cuts[0]) if cuts else 8.0
    m.update(names=[names[i] for i in cols], cols=list(map(int, cols)))
    # cross-validated summary, each episode scored by a classifier that did not see it
    cv = summary(b, [dict(r, **{p: dict(r[p], score=P.score(F[r["i"] % 4], r[p]["X"][:, cols].astype(float)) if len(r[p]["X"]) else np.array([])) for p in PR}) for r in rows], m["cut"])
    return m, cv


def fit(b):
    t0 = time.time(); st = strength(b); leg = D.is_leg(b); n, h = (3, 6) if FAST else (20, 40)
    cs = [c for c in D.conds(b) if c != "load"] + ([] if leg else ["obst_q"])
    sp = [C.spec("smoke" if FAST else "fit", b, c, i) for c in cs for i in range(h if c == "healthy" else n)]
    rows = C.run([(s, st, PR) for s in sp], WK); assert not any("error" in r for r in rows), [r for r in rows if "error" in r][:2]
    rows = [r for r in rows if r["names"]]; pickle.dump(rows, open(f_out(f"rows_{'smoke' if FAST else 'fit'}_{b}.pkl"), "wb"))
    print(f"  [{b}] {len(rows)} training episodes in {time.time() - t0:.0f} s", flush=True); refit(b, rows)


def refit(b, rows=None):
    rows = rows or pickle.load(open(f_out(f"rows_fit_{b}.pkl"), "rb")); names = rows[0]["names"]; old = C.load(b)["clf"]["names"]
    sets = dict(stage1=[names.index(k) for k in old])
    if not D.is_leg(b): sets["with_contact"] = list(range(len(names)))
    R = {}
    for k, c in sets.items(): R[k] = fit_classifier(b, rows, c, names); show(b, f"cv {k} cut {R[k][0]['cut']}", R[k][1])
    use = "stage1" if D.is_leg(b) else "with_contact"; m = R[use][0]
    # "noticed": fingerprint size beyond normal three checks in a row; at most 2% of normal training runs do that
    j = names.index("size"); H = [r for r in rows if r["cond"] == "healthy"]
    pk = [max([r[p]["X"][i:i + C.K, j].min() for i in range(len(r[p]["X"]) - C.K + 1)] or [-99]) for r in H for p in PR]
    m["notice"] = float(np.quantile(pk, .98))
    pickle.dump(m, open(f_out(f"clf_{b}.pkl"), "wb")); jdump(f"fit_{b}.json", dict(body=b, clf=m, strength=strength(b), used=use, cv={k: v[1] for k, v in R.items()}))


def evaluate(b, split, n, h, long=0, extra=0):
    t0 = time.time(); st = strength(b); leg = D.is_leg(b); m = pickle.load(open(f_out(f"clf_{b}.pkl"), "rb")); m1 = C.load(b)["clf"]
    sp = [C.spec(split, b, c, i) for c in D.conds(b) for i in range(h if c == "healthy" else n)]
    sp += [C.spec(split, b, "long", i) for i in range(long)] + [C.spec(split, b, c, i) for c in (["weak8"] if leg else ["weak8", "obst2"]) for i in range(extra)]
    rows = C.run([(s, st, PR) for s in sp], WK); err = [r for r in rows if "error" in r]; assert not err, err[:3]
    for r in rows:
        for p in PR:
            x = r[p]["X"].astype(float); r[p]["score"] = P.score(m, x[:, m["cols"]]) if len(x) else np.array([])
            r[p]["score1"] = P.score(m1, x[:, :len(m1["names"])]) if len(x) else np.array([])
    pickle.dump(rows, open(f_out(f"rows_{split}_{b}.pkl"), "wb"))
    S = summary(b, rows, m["cut"], m["notice"]); S["stage1_classifier"] = summary(b, rows, m1["cut"], key="score1")
    jdump(f"{split}_{b}.json", S); show(b, split, S); show(b, "  (Stage 1 classifier)", S["stage1_classifier"]); print(f"  [{b} {time.time() - t0:.0f} s]", flush=True)


def signals(b):
    """Truth, label and onset replaced by junk after the rollout: features must be bit-identical. Forbidden reads must be refused."""
    M, st, same, n = C.load(b), strength(b), True, 0
    for c in D.conds(b)[1:4]:
        s = C.spec("dev", b, c, 400, onset=(20, 25), after=20); o, g = C.simulate(s, st); r = C.job((s, st, PR))
        for p in PR:
            X, e, _ = C.method(b, M, {k: v.copy() for k, v in o.items()}, s["seed"], p); same &= len(X) > 0 and np.array_equal(np.array(X, np.float32), r[p]["X"]) and np.isfinite(X).all(); n += 1
    z, bad = C.Signals(o, 0, "grounded", D.dt_of(b)), 0
    for k in ("vel", "xy", "contact", "touch", "held", "friction", "torque", "onset", "tc", "cond"):
        try: z[k]
        except Exception: bad += 1
    import inspect; args = list(inspect.signature(C.method).parameters)
    out = dict(body=b, runs=n, identical_without_truth_or_onset=bool(same), forbidden_reads_refused=f"{bad}/10", method_inputs=args); jdump(f"signals_{b}.json", out); print(out, flush=True); assert same and bad == 10


if __name__ == "__main__":
    step, b = sys.argv[1:3]
    if step == "size": size(b)
    elif step == "fit": fit(b)
    elif step == "refit": refit(b)
    elif step == "dev": evaluate(b, "smoke", 2, 3, 1, 1) if FAST else evaluate(b, "dev", 10, 20)
    elif step == "signals": signals(b)
    elif step == "test":
        assert os.environ.get("ALLOW_TEST24") == "1", "test seeds are locked until the prereg is pushed"
        assert not os.path.exists(os.path.join(C.RES, f"test_{b}.json")), "the test runs once"
        evaluate(b, "test", 30, 60, 18, 20)

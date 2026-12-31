"""Rung 26 steps for one body. SIMULATION ONLY.  python run26.py normal|fit|dev|signals|test BODY"""
import copy, inspect, json, os, pickle, sys, time
import numpy as np
import core26 as K, score26
from core26 import C, D, P, Q, METHODS
import run24
WK = int(os.environ.get("WORKERS", "3")); f_out = lambda n: os.path.join(K.OUT, n); SMALL = os.environ.get("SMALL26") == "1"
jdump = lambda n, x: json.dump(x, open(os.path.join(K.RES, n), "w"), indent=1, default=float)
strength = run24.strength


def check(rows):
    bad = [r for r in rows if "error" in r]; assert not bad, bad[:2]; return rows


def normal(b):
    """Normal ranges, refit on 40 normal training runs read in every set-up and level, with and without drift following."""
    t0 = time.time(); st = strength(b); sp = [K.spec("fit", b, "healthy", i, after=80) for i in range(100, 104 if SMALL else 140)]; R = check(K.run([(s, st, "raw") for s in sp], WK)); out = {}
    for v in METHODS:
        W = [w for r in R for w in r["W"][v]]; fp = copy.copy(C.load(b)["fp"]); fp.b0 = np.median([w["b"] for w in W], 0)
        fp.c0 = np.mean([np.einsum("ja,jab,jb->j", w["b"] - fp.b0, w["G"], w["b"] - fp.b0) for w in W], 0)
        m = np.array([w["m"] for w in W]); fp.m0, fp.ms = m.mean(0), m.std(0) + 1e-9
        if fp.leg: fp.lev = [(float(np.mean([w["jit"] for w in W])), [(np.mean([w["inv"][i] for w in W], 0), np.std([w["inv"][i] for w in W], 0) + 1e-6) for i in range(3)])]
        out[v] = fp
    pickle.dump(out, open(f_out(f"fp_{b}.pkl"), "wb")); print(f"  [{b}] normal ranges from {len(W)} windows, {time.time() - t0:.0f} s", flush=True)


def fit(b):
    """Classifier and cutoff per method: Rung 24's procedure, over every set-up and level."""
    t0 = time.time(); st = strength(b); cs = [c for c in D.conds(b) if c != "load"]; n, h = (4, 8) if SMALL else (20, 40); PR = K.profs(b); out, cv = {}, {}
    rows = check(K.run([(K.spec("fit", b, c, i), st, "fit") for c in cs for i in range(h if c == "healthy" else n)], WK)); rows = [r for r in rows if r["names"]]
    pickle.dump(rows, open(f_out(f"rows_fit_{b}.pkl"), "wb")); names = rows[0]["names"]; cols = list(range(len(names))); run24.PR = PR
    for v in METHODS:
        V = [dict(r, **{p: r[p][v] for p in PR}) for r in rows]; X, y, e = run24.fit_rows(b, V, cols); w = lambda y: np.where(y > 0, .5 / y.mean(), .5 / (1 - y.mean()))
        m = P.logistic(X, y, w(y)); F = [P.logistic(X[e != k], y[e != k], w(y[e != k])) for k in range(4)]
        nb = np.array([run24.peaks(F[r["i"] % 4], r, p, cols) for r in V for p in PR if not C.is_body(b, r["cond"])])
        cuts = [c for c in np.arange(0, 8.01, .25) if (nb > c).mean() <= .02]; m.update(cut=float(cuts[0]) if cuts else 8.0, names=names); out[v] = m
        for r in rows:
            for p in PR: r[p][v]["score"] = P.score(F[r["i"] % 4], r[p][v]["X"].astype(float)) if len(r[p][v]["X"]) else np.array([])
    pickle.dump(out, open(f_out(f"clf_{b}.pkl"), "wb")); S = score26.summary(b, rows, {v: out[v]["cut"] for v in METHODS})
    jdump(f"fit_{b}.json", dict(body=b, clf=out, cv=S)); score26.show(b, "cv", S); print(f"  [{b} fit {time.time() - t0:.0f} s]", flush=True)


def evaluate(b, split, N):
    """N: runs per kind."""
    t0 = time.time(); st = strength(b); clf = dict(pickle.load(open(f_out(f"clf_{b}.pkl"), "rb")), old=pickle.load(open(os.path.join(Q.OUT, f"clf_{b}.pkl"), "rb")))
    sp = [K.spec(split, b, c, i) for c in D.conds(b) for i in range(N["healthy"] if c == "healthy" else N["type"])] + [K.spec(split, b, c, i) for c in ("long", "long30", "creep", "creep30", "fast", "weak0") for i in range(N.get(c, 0))]
    rows = check(K.run([(s, st, "old") for s in sp], WK))
    for r in rows:
        for p in K.profs(b, r["cond"]):
            for v in clf:
                if v in r[p]: r[p][v]["score"] = P.score(clf[v], r[p][v]["X"].astype(float)) if len(r[p][v]["X"]) else np.array([])
    pickle.dump(rows, open(f_out(f"rows_{split}_{b}.pkl"), "wb")); S = score26.summary(b, rows, {v: clf[v]["cut"] for v in clf})
    S["startup"] = {p: dict(offset_before_mrad=1e3 * np.median([r[p]["cal"]["true_off_rms"] for r in x]), offset_left_mrad=1e3 * np.median([r[p]["cal"]["off_rms"] for r in x]), delay_error_ms=1e3 * np.median([abs(r[p]["cal"]["delay"] - r[p]["cal"]["true_delay"]) for r in x])) for p in K.profs(b) for x in [[r for r in rows if p in r and "cal" in r[p] and r["cond"] != "weak0"]]}
    jdump(f"{split}_{b}.json", S); score26.show(b, split, S); print("   start-up:", {p: {k: round(v, 1) for k, v in x.items()} for p, x in S["startup"].items()}, f"[{b} {split} {time.time() - t0:.0f} s]", flush=True)


def signals(b):
    """The method gets readings and commands only. Called alone it must give bit-identical features, and it must refuse hidden signals."""
    M, st, same, n, dt = K.load(b), strength(b), True, 0, D.dt_of(b)
    for c in D.conds(b)[1:3]:
        sp = K.spec("fit", b, c, 470, onset=(30, 32), after=15); r = K.job((sp, st, "fit"))
        for p in K.profs(b):
            w, L = p.split("_"); o, _ = K.simulate(sp, st, None if w == "sep" else K.error_path(sp["seed"], L, D.body(b).n, dt, sp["T"])); q, _ = K.readings(o, sp, L)
            F, *_ = K.method(b, M, K.normal(b), {k: v.copy() for k, v in q.items()}, sp["seed"]); n += 1
            for v in METHODS: X = np.array(F[v][0], np.float32); same &= len(X) > 0 and np.array_equal(X, r[p][v]["X"]) and bool(np.isfinite(X).all())
    z, bad = K.Signals(q, 0, "grounded", dt), 0; H = ("vel", "xy", "contact", "touch", "held", "friction", "torque", "onset", "tc", "cond", "off", "delay", "imu", "drift", "setup", "level")
    for k in H:
        try: z[k]
        except Exception: bad += 1
    out = dict(body=b, runs=n, identical=bool(same), forbidden_reads_refused=f"{bad}/{len(H)}", method_inputs=list(inspect.signature(K.method).parameters)); jdump(f"signals_{b}.json", out); print(out, flush=True); assert same and bad == len(H)


if __name__ == "__main__":
    step, b = sys.argv[1:3]
    if step == "dev":
        a = not D.is_leg(b); evaluate(b, "dev", dict(type=2, healthy=3, long=1, creep=1, fast=1, weak0=1) if SMALL else dict(type=10, healthy=20, long=8 if a else 3, creep=10 if a else 4, long30=1, creep30=2 if a else 1, fast=2 if a else 1, weak0=3))
    elif step == "test":
        assert os.environ.get("ALLOW_TEST26") == "1", "test seeds are locked until the prereg is pushed"
        assert not os.path.exists(os.path.join(K.RES, f"test_{b}.json")), "the test runs once"
        evaluate(b, "test", dict(type=30, healthy=60, long=18, long30=6, creep=20, creep30=10, fast=10, weak0=20))
    else: dict(normal=normal, fit=fit, signals=signals)[step](b)

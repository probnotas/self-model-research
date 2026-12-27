"""Rung 25 steps for one body. SIMULATION ONLY.  python run25.py normal|fit|dev|signals|test BODY"""
import copy, inspect, json, os, pickle, sys, time
import numpy as np
import core25 as Q
from core25 import C, D, P, LEVELS
import run24, score24
WK = int(os.environ.get("WORKERS", "3")); f_out = lambda n: os.path.join(Q.OUT, n)
jdump = lambda n, x: json.dump(x, open(os.path.join(Q.RES, n), "w"), indent=1, default=float)
strength = run24.strength


def check(rows):
    bad = [r for r in rows if "error" in r]; assert not bad, bad[:2]; return rows


def normal(b):
    """Normal ranges, refit on 40 normal training runs read at all three levels after the start-up check."""
    t0 = time.time(); st = strength(b); sp = [Q.spec("fit", b, "healthy", i, after=80) for i in range(100, 140)]
    W = [w for r in check(Q.run([(s, st, "raw", None) for s in sp], WK)) for w in r["W"]]; fp = copy.copy(C.load(b)["fp"])
    fp.b0 = np.median([w["b"] for w in W], 0)
    fp.c0 = np.mean([np.einsum("ja,jab,jb->j", w["b"] - fp.b0, w["G"], w["b"] - fp.b0) for w in W], 0)
    m = np.array([w["m"] for w in W]); fp.m0, fp.ms = m.mean(0), m.std(0) + 1e-9
    if fp.leg: fp.lev = [(float(np.mean([w["jit"] for w in W])), [(np.mean([w["inv"][i] for w in W], 0), np.std([w["inv"][i] for w in W], 0) + 1e-6) for i in range(3)])]
    pickle.dump(fp, open(f_out(f"fp_{b}.pkl"), "wb")); print(f"  [{b}] normal ranges from {len(W)} windows, {time.time() - t0:.0f} s", flush=True)


def S(b, rows, cut): return score24.summary(b, rows, cut)


def show(b, tag, s, levels=LEVELS):
    keep, P.PROFILES = P.PROFILES, levels; score24.show(b, tag, s); P.PROFILES = keep


def fit(b):
    t0 = time.time(); st = strength(b); cs = [c for c in D.conds(b) if c != "load"]
    rows = check(Q.run([(Q.spec("fit", b, c, i), st, "fit", None) for c in cs for i in range(40 if c == "healthy" else 20)], WK)); rows = [r for r in rows if r["names"]]
    pickle.dump(rows, open(f_out(f"rows_fit_{b}.pkl"), "wb")); run24.PR = LEVELS; run24.PR[:] = LEVELS
    m, cv = run24.fit_classifier(b, rows, list(range(len(rows[0]["names"]))), rows[0]["names"])
    pickle.dump(m, open(f_out(f"clf_{b}.pkl"), "wb")); jdump(f"fit_{b}.json", dict(body=b, clf=m, cv=cv)); show(b, f"cv cut {m['cut']}", cv); print(f"  [{b} fit {time.time() - t0:.0f} s]", flush=True)


def evaluate(b, split, n, h, long=0, weak0=0):
    t0 = time.time(); st = strength(b); m = pickle.load(open(f_out(f"clf_{b}.pkl"), "rb")); m2 = pickle.load(open(os.path.join(C.OUT, f"clf_{b}.pkl"), "rb"))
    sp = [Q.spec(split, b, c, i) for c in D.conds(b) for i in range(h if c == "healthy" else n)] + [Q.spec(split, b, "long", i) for i in range(long)] + [Q.spec(split, b, "weak0", i) for i in range(weak0)]
    rows = check(Q.run([(s, st, "both", None) for s in sp], WK))
    for r in rows:
        for L in LEVELS: r[L]["score"] = P.score(m, r[L]["X"].astype(float)) if len(r[L]["X"]) else np.array([])
    pickle.dump(rows, open(f_out(f"rows_{split}_{b}.pkl"), "wb")); main = [r for r in rows if r["cond"] != "weak0"]; out = S(b, main, m["cut"])
    old = []                                              # the frozen Stage 2 method on the same readings
    for r in main:
        if r["cond"] == "long": continue
        old.append(dict(r, **{L: dict(X=r[L]["X2"], end=r[L]["end2"], score=P.score(m2, r[L]["X2"][:, m2["cols"]].astype(float)) if len(r[L]["X2"]) else np.array([])) for L in LEVELS[1:]}))
    keep, P.PROFILES = P.PROFILES, LEVELS[1:]; out["stage2_method"] = S(b, old, m2["cut"]); P.PROFILES = keep
    if weak0:
        Z = [r for r in rows if r["cond"] == "weak0"]; out["faulty_at_start"] = {}
        for L in LEVELS:
            v = [r for r in Z if len(r[L]["end"]) >= Q.K]; use = lambda r: r[L]["end"] <= 120; out["faulty_at_start"][L] = [sum(P.ask(r[L]["score"][use(r)] > m["cut"]) is not None for r in v), len(v), len(Z)]
    cal = {L: [r[L]["cal"] for r in rows if "cal" in r[L] and r["cond"] != "weak0"] for L in LEVELS}
    out["startup"] = {L: dict(offset_before_mrad=1e3 * np.median([c["true_off_rms"] for c in x]), offset_left_mrad=1e3 * np.median([c["off_rms"] for c in x]), delay_error_ms=1e3 * np.median([abs(c["delay"] - c["true_delay"]) for c in x]),
                              delay_error_p95_ms=1e3 * np.percentile([abs(c["delay"] - c["true_delay"]) for c in x], 95), imu_error_ms=1e3 * np.median([abs(c["imu"] - c["true_imu"]) for c in x]) if D.is_leg(b) else None) for L, x in cal.items()}
    jdump(f"{split}_{b}.json", out); show(b, split, out); show(b, "  (Stage 2 method)", out["stage2_method"], LEVELS[1:])
    if weak0: print("   faulty at start:", out["faulty_at_start"], flush=True)
    print("   start-up:", {L: {k: v and round(v, 1) for k, v in x.items()} for L, x in out["startup"].items()}, f"[{b} {time.time() - t0:.0f} s]", flush=True)


def signals(b):
    """The method gets readings only. Called alone, without onset, label, truth or error values, it must give bit-identical features."""
    M, st, same, n = C.load(b), strength(b), True, 0; dt = D.dt_of(b)
    for c in D.conds(b)[1:4]:
        sp = Q.spec("fit", b, c, 470, onset=(30, 32), after=15); o, _ = Q.simulate(sp, st); r = Q.job((sp, st, "fit", None))
        for L in LEVELS:
            q, _ = Q.errors(o, sp["seed"], L, dt); X, *_ = Q.method(b, M, Q.normal(b), {k: v.copy() for k, v in q.items()}, sp["seed"]); n += 1
            same &= len(X) > 0 and np.array_equal(np.array(X, np.float32), r[L]["X"]) and bool(np.isfinite(X).all())
    z, bad = Q.Signals(q, 0, "grounded", dt), 0; F = ("vel", "xy", "contact", "touch", "held", "friction", "torque", "onset", "tc", "cond", "off", "delay", "imu", "drift")
    for z_ in (z, Q.corrected(z, 0.0, 0.0, 0.0)):
        for k in F:
            try: z_[k]
            except Exception: bad += 1
    out = dict(body=b, runs=n, identical=bool(same), forbidden_reads_refused=f"{bad}/{2 * len(F)}", method_inputs=list(inspect.signature(Q.method).parameters)); jdump(f"signals_{b}.json", out); print(out, flush=True); assert same and bad == 2 * len(F)


if __name__ == "__main__":
    step, b = sys.argv[1:3]
    if step == "dev": evaluate(b, "dev", 10, 20, 0, 5)
    elif step == "test":
        assert os.environ.get("ALLOW_TEST25") == "1", "test seeds are locked until the prereg is pushed"
        assert not os.path.exists(os.path.join(Q.RES, f"test_{b}.json")), "the test runs once"
        evaluate(b, "test", 30, 60, 18, 20)
    else: dict(normal=normal, fit=fit, signals=signals)[step](b)

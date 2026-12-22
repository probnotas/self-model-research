"""Rung 21: end-to-end repair decisions under grounded G1 noise, with better slow-fault detection. SIMULATION ONLY.
See PREREG.md. Reuses Rung 17's policy and self-models, 18d's rollout and CUSUM, 19's error code, 20's no-slip classifier.

    python g21.py train    # training seeds only: checks, tune detectors A, B, C per noise profile, choose the primary
    python g21.py test     # new test seeds, simulated once (saved): grounded profile first, then stress
"""
import glob, json, os, re, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "rung20_g1_end_to_end"))
import g20 as R20  # noqa: E402
M, D, G, B, R18, jax, jnp = R20.M, R20.D, R20.G, R20.B, R20.R18, R20.jax, R20.jnp

RES = os.path.join(HERE, "results" if G.FULL else "results_smoke")
os.makedirs(RES, exist_ok=True)
TAG = "r21" if G.FULL else "r21_smoke"
N, N_CAL, N_NORMAL, BATCH = (30, 128, 120, 112) if G.FULL else (2, 8, 4, 16)
NEW = dict(tune_s=2200000, test=2300000) if G.FULL else dict(tune_s=2400000, test=2420000)

# ---- episode types. "_g" = 40 s ramp, "_s" = 120 s ramp
SUDDEN, SLOW40, SLOW120 = ["weak", "damp"], ["weak_g", "damp_g"], ["weak_s", "damp_s"]
BODY = SUDDEN + SLOW40 + SLOW120
WORLD = ["fric_local", "fric_global", "force_local", "fric_global_s"]
CHANGES = BODY + WORLD
CONDS = ["healthy"] + CHANGES
RAMPS = dict(_g=2000, _s=6000)
LONG = ["healthy"] + [c for c in CHANGES if c.endswith("_s")]
AFTER = 1500                                   # the gate may trigger until 30 s after the longest ramp of its class
SPAN = {c: (6000 if c in LONG else 2000) + AFTER for c in CONDS}      # steps after onset (150 s or 70 s)
T_OF = {"short": 4450, "long": 8500}           # 89 s and 170 s: onset (<= 8 s) + span + 10 s window
klass = lambda c: "long" if c in LONG else "short"
base = lambda c: c[:-2] if c[-2:] in RAMPS else c

# ---- noise profiles: multipliers on Rung 18's 1x vector (29 pos, 29 vel, 3 gravity, 3 gyro, 3 lin vel)
MULT = dict(grounded=np.r_[np.full(29, 0.17), np.ones(29), np.full(3, 0.08), np.ones(6)], stress=np.ones(67))
NSEED = dict(grounded=2117, stress=100)        # stress = Rung 18's 1x noise stream
PROFILES = ["grounded", "stress"]

# ---- detectors: one-sided CUSUM on the z-scored self-model error; A = Rung 20's
FINE_H = tuple(int(round(5 * 2 ** (k / 2))) for k in range(19))       # 5, 7, 10, ... 2560
VAR = dict(A=dict(H=25, d=D.D_GRID, h=D.H_GRID), B=dict(H=50, d=D.D_GRID, h=D.H_GRID),
           C=dict(H=25, d=(0.0, 0.025, 0.05, 0.1, 0.15, 0.2), h=FINE_H))
RATE_CAP = D.RATE_CAP                          # 0.05 normal-walk triggers per 60 s, as Rungs 18d to 20
ARM = json.load(open(os.path.join(HERE, "..", "rung20_g1_end_to_end", "results", "train20.json")))
CLF, NAMES = ARM["arms"]["B"], ARM["feats"]["B"]
assert "slip" not in NAMES and "step" not in NAMES


def save(name, obj):
    json.dump(obj, open(os.path.join(RES, name), "w"), indent=1)


def load(name):
    return json.load(open(os.path.join(RES, name)))


# ------------------------------------------------------------------ specs and rollouts
def spec(split, cond, i):
    if split == "train" and cond == "healthy":
        return D.spec("cal", "healthy", i)
    if split == "train" and not cond.endswith("_s"):
        return D.spec("tune_g" if cond.endswith("_g") else "tune", cond, i)
    seed = NEW["test" if split == "test" else "tune_s"] + 1000 * CONDS.index(cond) + i
    r = np.random.default_rng(seed)
    return dict(seed=seed, cond=cond, i=i, tc=int(round(r.uniform(*G.TC_S) / G.DT)), leg=int(r.integers(0, 2)),
                fang=float(r.uniform(0, 2 * np.pi)))


def specs_of(split, k):
    n = lambda c: N if c != "healthy" else (N_CAL if split == "train" else N_NORMAL)
    return [spec(split, c, i) for c in CONDS if klass(c) == k for i in range(n(c))]


_ROLL = {}


def simulate(specs, k):
    G.T = T_OF[k]
    if k not in _ROLL:
        _ROLL[k] = D.make_rollout(False)       # reads G.T when first traced
    padded = specs + [specs[-1]] * ((-len(specs)) % BATCH)
    ev = G.ev_arrays([dict(sp, cond=base(sp["cond"])) for sp in padded], False, D.STRENGTH)     # no turn
    ev["ramp"] = jnp.asarray([RAMPS.get(sp["cond"][-2:], 0) for sp in padded], jnp.float32)
    keys = jnp.stack([jax.random.PRNGKey(sp["seed"]) for sp in padded])
    out = []
    for b in range(0, len(padded), BATCH):
        sl = slice(b, b + BATCH)
        o = _ROLL[k](keys[sl], {q: v[sl] for q, v in ev.items()})
        out.append({q: np.asarray(o[q]) for q in ("s", "s2", "a", "fell", "torso_in")})
    rec = {q: np.concatenate([o[q] for o in out])[:len(specs)] for q in out[0]}
    rec["s"], rec["s2"], rec["a"] = (rec[q].astype(np.float32) for q in ("s", "s2", "a"))
    assert rec["s"].shape[1] == T_OF[k], rec["s"].shape
    assert all(np.isfinite(rec["s"][i][~rec["fell"][i]]).all() for i in range(len(specs))), "non-finite rollout"
    return rec


def add_noise(rec, specs, profile):
    """Rung 18's noise stream (same draw for s2[t] and s[t+1]), scaled per channel by the profile."""
    out, sd = dict(rec), R18.NOISE_1X * MULT[profile]
    ns, ns2 = np.empty_like(rec["s"]), np.empty_like(rec["s2"])
    Tn = rec["s"].shape[1]
    for i, sp in enumerate(specs):
        z = np.random.default_rng([sp["seed"], NSEED[profile], 18]).standard_normal((Tn + 1, 67)) * sd
        ns[i], ns2[i] = rec["s"][i] + z[:Tn], rec["s2"][i] + z[1:]
    out["s"], out["s2"] = ns, ns2
    return out


# ------------------------------------------------------------------ detector
def first_cross(S, specs, h, span=None):
    out = np.full(len(specs), -1)
    for i, sp in enumerate(specs):
        t1 = min(sp["tc"] + (span or SPAN[sp["cond"]]), S.shape[1])
        hit = np.flatnonzero(S[i, D.SEARCH0:t1] > h)
        if len(hit):
            out[i] = D.SEARCH0 + int(hit[0])
    return out


def span_s(specs, span=None):
    return float(np.mean([(sp["tc"] + (span or SPAN[sp["cond"]]) - D.SEARCH0) * G.DT for sp in specs]))


# ------------------------------------------------------------------ classifier (frozen Rung 20 arm B, no foot slip)
def rows_of(nrec, specs, trig, mods, k):
    G.T = T_OF[k]
    n, Tn = nrec["fell"].shape
    # foot velocity and contact are never read from the simulator: constants go in, and the slip feature is not used
    r_ = dict(nrec, contact=np.ones((n, Tn, 2), bool), foot_v=np.ones((n, Tn, 2, 2), np.float32))
    out = []
    for i, sp in enumerate(specs):
        t, end = int(trig[i]), min(sp["tc"] + SPAN[sp["cond"]], Tn)
        fell = np.flatnonzero(nrec["fell"][i])
        r = dict(seed=sp["seed"], cond=sp["cond"], i=sp["i"], leg=sp["leg"], tc=sp["tc"], trigger=t, detected=t >= 0,
                 fell_any=bool(len(fell)), fell_at=int(fell[0]) if len(fell) else None, feat=None, logit=None)
        if t >= 0:
            G.WIN = D.WIN_L
            bl = G.window_stats(r_, i, t, mods)
            G.WIN = D.WIN_L // 2
            bs = G.window_stats(r_, i, t, mods)
            f = B.feats(dict(short=bs, long=bl, after=None), D.REFS)["long"]
            if f is not None:
                r["feat"] = {q: float(f[q]) for q in NAMES}
                assert np.isfinite(list(r["feat"].values())).all()
                r["logit"] = float(G.apply_logistic(CLF, np.array([[f[q] for q in NAMES]]))[0])
        # no decision: fell in the 10 s window after a trigger, or fell before any trigger inside the allowed span
        r["no_decision"] = bool((t >= 0 and r["logit"] is None) or (t < 0 and len(fell) and fell[0] < end))
        out.append(r)
    return out


# ------------------------------------------------------------------ scoring
def rate(x):
    x = np.asarray(x, bool)
    k, n = int(x.sum()), len(x)
    return dict(k=k, n=n, rate=k / n, boot95=D.boot_ci(x), wilson95=M.wilson(k, n)) if n else None


def med(d):
    m = float(np.median(d)) if len(d) else np.inf
    return m if np.isfinite(m) else None


def summarize(rows, name):
    isb = lambda r: base(r["cond"]) in ("weak", "damp")
    called = lambda r: D.call(r) == "body"
    sel = lambda cs: [r for r in rows if r["cond"] in cs]
    body, world, nh = sel(BODY), sel(WORLD), sel(["healthy"])
    chg = body + world
    ok = [called(r) == isb(r) for r in chg]
    delay = lambda rs: med([(r["trigger"] - r["tc"]) * G.DT if r["detected"] else np.inf for r in rs])
    per = {}
    for c in CONDS:
        rs = sel([c])
        if rs:
            per[c] = dict(n=len(rs), detected=sum(r["detected"] for r in rs), called_body=sum(map(called, rs)),
                          called_world=sum(D.call(r) == "world" for r in rs), median_delay_s=delay(rs),
                          fell_in_window=sum(r["detected"] and r["logit"] is None for r in rs),
                          fell_before_trigger=sum((not r["detected"]) and r["no_decision"] for r in rs),
                          falls=sum(r["fell_any"] for r in rs), before_onset=sum(0 <= r["trigger"] < r["tc"] for r in rs))
    dec = [r for r in chg if r["logit"] is not None]
    pos, neg = [r["logit"] for r in dec if isb(r)], [r["logit"] for r in dec if not isb(r)]
    strict = [called(r) == isb(r) and not r["no_decision"] for r in chg]
    excl = [called(r) == isb(r) for r in chg if not r["no_decision"]]
    nd = lambda rs: sum(r["no_decision"] for r in rs)
    trig70 = [r["detected"] and r["trigger"] < r["tc"] + 3500 for r in nh]
    out = dict(name=name, repair_on_body=rate([called(r) for r in body]), false_repair_world=rate([called(r) for r in world]),
               false_repair_normal=rate([called(r) for r in nh]), accuracy=rate(ok),
               accuracy_no_decision_wrong=rate(strict), accuracy_no_decision_excluded=rate(excl),
               no_decision=dict(body=nd(body), world=nd(world), normal=nd(nh)),
               normal_triggered=rate([r["detected"] for r in nh]), normal_triggered_first70s=rate(trig70),
               noticed={k: dict(rate([r["detected"] for r in sel(cs)]), median_delay_s=delay(sel(cs)),
                                repair=rate([called(r) for r in sel(cs)]))
                        for k, cs in dict(sudden=SUDDEN, slow40=SLOW40, slow120=SLOW120, slow=SLOW40 + SLOW120,
                                          rung20_mix=SUDDEN + SLOW40).items()},
               body_loss=dict(missed=sum(not r["detected"] for r in body), called_world=sum(D.call(r) == "world" for r in body),
                              fell_in_window=sum(r["detected"] and r["logit"] is None for r in body)),
               classifier_on_noticed=rate([called(r) == isb(r) for r in dec]),
               auroc_noticed=float(G.auroc(np.array(pos), np.array(neg))) if pos and neg else None, per_condition=per)
    f = lambda d: "n/a" if d is None else f"{d['k']}/{d['n']}"
    print(f"  {name}: repair on body {f(out['repair_on_body'])}, false repair world {f(out['false_repair_world'])} normal "
          f"{f(out['false_repair_normal'])} (triggered {f(out['normal_triggered'])}, first 70 s {f(out['normal_triggered_first70s'])}); "
          f"accuracy {f(out['accuracy'])} = {out['accuracy']['rate']:.3f} (no-decision wrong: {f(out['accuracy_no_decision_wrong'])}); "
          f"noticed " + ", ".join(f"{k} {f(v)} (delay {v['median_delay_s']})" for k, v in out["noticed"].items()) +
          f"; loss {out['body_loss']}; no decision {out['no_decision']}; on noticed {f(out['classifier_on_noticed'])}", flush=True)
    print("      " + "; ".join(f"{c} det {p['detected']}/{p['n']} body {p['called_body']} world {p['called_world']} fell "
                               f"{p['fell_in_window']}+{p['fell_before_trigger']}" for c, p in per.items()), flush=True)
    return out


def check_seeds():
    bases = set()
    for p in glob.glob(os.path.join(HERE, "..", "rung1[789]*", "g1*.py")) + glob.glob(os.path.join(HERE, "..", "rung20*", "g20.py")):
        bases |= {int(x) for x in re.findall(r"\b(?:1[789]|2[0-9])\d{5}\b", open(p).read())}
    used = [(b, b + 9999) for b in bases] + [(NEW["tune_s"], NEW["tune_s"] + 10999)]
    lo, hi = NEW["test"], NEW["test"] + 1000 * len(CONDS) - 1
    bad = [u for u in used if u[0] <= hi and u[1] >= lo]
    assert bases and not bad, f"test seeds overlap {bad}"
    lo2, hi2 = NEW["tune_s"], NEW["tune_s"] + 1000 * len(CONDS) - 1
    assert not [b for b in bases if b <= hi2 and b + 9999 >= lo2], "new training seeds overlap an earlier block"
    print(f"  seed check: test {lo} to {hi}, new training {lo2} to {hi2}, clear of {len(bases)} earlier bases", flush=True)


# ------------------------------------------------------------------ steps
def step_train():
    t0 = time.time()
    check_seeds()
    mods, (inv, fwd) = R20.fast_models(), G.models()
    sp = {k: specs_of("train", k) for k in T_OF}
    rec = {k: simulate(sp[k], k) for k in T_OF}
    nh = np.array([q["cond"] == "healthy" for q in sp["long"]])
    print(f"  training rollouts: {({k: len(v) for k, v in sp.items()})}, normal-walk falls "
          f"{int(rec['long']['fell'][nh].any(1).sum())}, {time.time() - t0:.0f} s", flush=True)
    # same-space checks on clean normal walks
    ok = ~rec["long"]["fell"][nh]
    S, S2, Ac = (rec["long"][q][nh][ok] for q in ("s", "s2", "a"))
    sub = np.arange(len(S)) % 80 == 0
    xi, xf = np.concatenate([S, S2], 1)[sub], np.concatenate([S, Ac], 1)[sub]
    checks = dict(inverse=B.assert_same_space(inv(xi), Ac[sub], "Rung 17 inverse MLP"),
                  forward=B.assert_same_space(fwd(xf), (S2 - S)[sub], "Rung 17 forward MLP"),
                  fast_max_diff=[float(np.abs(a - b).max() / np.abs(a).max())
                                 for a, b in ((inv(xi), mods[0](xi)), (fwd(xf), mods[1](xf)))])
    assert max(checks["fast_max_diff"]) < 1e-3
    s = rec["long"]["s"][nh]
    dd = (s[:, 50:] - s[:, :-50])[~rec["long"]["fell"][nh][:, 50:]]
    scales = {"25": list(R20.SCALE), "50": (dd.std(0) + 1e-6).tolist()}
    del s, dd
    cells, chosen_rows = {}, {}
    for pr in PROFILES:
        nrec = {k: add_noise(rec[k], sp[k], pr) for k in T_OF}
        err = {(k, H): M.fast_errors(nrec[k], H, np.array(scales[str(H)])) for k in T_OF for H in (25, 50)}
        if pr == "stress":          # implementation check: Rung 20's exact gate and span on its own training episodes
            old = [i for i, q in enumerate(sp["short"]) if q["cond"] in SUDDEN + SLOW40]
            tr = first_cross(D.cusum(err["short", 25][old], 0.25), [sp["short"][i] for i in old], 40, D.SPAN)
            hs = [q for q, m in zip(sp["long"], nh) if m]
            tn = first_cross(D.cusum(err["long", 25][nh], 0.25), hs, 40, D.SPAN)
            checks["rung20_gate"] = dict(body=float(np.mean(tr >= 0)), body_r20=94 / 120,
                                         rate60=float(np.mean(tn >= 0) * 60 / span_s(hs, D.SPAN)), rate60_r20=0.0104)
            print(f"  Rung 20 gate reproduction: {checks['rung20_gate']}", flush=True)
            if G.FULL:
                assert abs(checks["rung20_gate"]["body"] - 94 / 120) <= 0.05 and abs(checks["rung20_gate"]["rate60"] - 0.0104) <= 0.05
        for v, cfg in VAR.items():
            grid = []
            for d in cfg["d"]:
                Cs = {k: D.cusum(err[k, cfg["H"]], d) for k in T_OF}
                for h in cfg["h"]:
                    tr = {k: first_cross(Cs[k], sp[k], h) for k in T_OF}
                    by = {c: float(np.mean([t >= 0 for k in T_OF for t, q in zip(tr[k], sp[k]) if q["cond"] == c])) for c in CONDS}
                    m = lambda cs: float(np.mean([by[c] for c in cs]))
                    grid.append(dict(d=d, h=h, rate60=by["healthy"] * 60 / span_s([q for q, z in zip(sp["long"], nh) if z]),
                                     body=m(BODY), slow=m(SLOW40 + SLOW120), by=by))
            el = [g for g in grid if g["rate60"] <= RATE_CAP]
            best = max(el, key=lambda g: (round(g["body"], 9), g["h"], -g["d"])) if el else None       # Rung 19's rule
            cells[f"{pr}|{v}"] = dict(profile=pr, variant=v, H=cfg["H"], n_eligible=len(el), n=len(grid), chosen=best, grid=grid)
            print(f"  {pr:8s} {v}: " + ("NO eligible setting" if best is None else
                  f"d {best['d']}, h {best['h']}, normal {best['by']['healthy']:.3f} of walks, {best['rate60']:.3f} per 60 s, "
                  f"body {best['body']:.3f}, slow {best['slow']:.3f}, by {({c: round(x, 2) for c, x in best['by'].items()})}")
                  + f"  [{time.time() - t0:.0f} s]", flush=True)
            if best is not None:
                rows = []
                for k in T_OF:
                    rows += rows_of(nrec[k], sp[k], first_cross(D.cusum(err[k, cfg["H"]], best["d"]), sp[k], best["h"]), mods, k)
                chosen_rows[f"{pr}|{v}"] = summarize(rows, f"TRAINING {pr} {v}")
    slow = {v: (cells[f"stress|{v}"]["chosen"] or dict(slow=-1.0))["slow"] for v in VAR}
    primary = max(VAR, key=lambda v: (round(slow[v], 9), -"ABC".index(v)))
    print(f"  slow-fault detection at stress {slow}; PRIMARY DETECTOR: {primary}", flush=True)
    save("train21.json", dict(checks=checks, scales=scales, cells=cells, slow_at_stress=slow, primary=primary,
                              training_end_to_end=chosen_rows))
    print("RUNG21 TRAIN done", flush=True)


def step_test():
    t0 = time.time()
    check_seeds()
    tr = load("train21.json")
    primary, mods = tr["primary"], R20.fast_models()
    sp = {k: specs_of("test", k) for k in T_OF}
    rec = {}
    for k in T_OF:
        path = os.path.join(G.OUT, f"{TAG}_test_{k}.npz")
        if os.path.exists(path):
            rec[k] = dict(np.load(path))
        else:
            rec[k] = simulate(sp[k], k)
            np.savez(path, **rec[k])
        assert len(rec[k]["s"]) == len(sp[k])
    print(f"  test rollouts: {({k: len(v) for k, v in sp.items()})}, falls "
          f"{sum(int(r['fell'].any(1).sum()) for r in rec.values())}, {time.time() - t0:.0f} s", flush=True)
    res, hyp = {}, {}
    for pr in PROFILES:
        nrec = {k: add_noise(rec[k], sp[k], pr) for k in T_OF}
        trig = {}
        order = [primary] + [v for v in VAR if v != primary]
        for v in order:
            ch, H = tr["cells"][f"{pr}|{v}"]["chosen"], VAR[v]["H"]
            trig[v] = {k: np.full(len(sp[k]), -1) if ch is None else
                       first_cross(D.cusum(M.fast_errors(nrec[k], H, np.array(tr["scales"][str(H)])), ch["d"]), sp[k], ch["h"])
                       for k in T_OF}
            if v == primary:
                nm = np.mean([t >= 0 for t, q in zip(trig[v]["long"], sp["long"]) if q["cond"] == "healthy"])
                print(f"  {pr}: primary {v} fires on {nm:.3f} of normal test walks", flush=True)
                if nm > 0.30:
                    res[pr] = dict(stopped=True, normal_triggered=float(nm))
                    print(f"  STOP RULE: {pr} profile stopped", flush=True)
                    break
        if pr in res:
            save("test21.json", dict(primary=primary, results=res, hypotheses=hyp))
            continue
        res[pr] = {}
        for v in order:
            rows = [r for k in T_OF for r in rows_of(nrec[k], sp[k], trig[v][k], mods, k)]
            save(f"rows_{pr}_{v}.json", rows)
            res[pr][v] = summarize(rows, f"{pr} {v}" + (" (PRIMARY)" if v == primary else " (exploratory)"))
        a = res[pr][primary]
        val = dict(body=a["repair_on_body"]["rate"], world=a["false_repair_world"]["rate"], normal=a["false_repair_normal"]["rate"],
                   acc=a["accuracy"]["rate"])
        hyp.update(dict(G1=dict(value=val["body"], passed=val["body"] >= 0.85), G2=dict(value=val["world"], passed=val["world"] <= 0.05),
                        G3=dict(value=val["normal"], passed=val["normal"] <= 0.05), G4=dict(value=val["acc"], passed=val["acc"] >= 0.90))
                   if pr == "grounded" else
                   dict(S1=dict(value=val["body"], passed=val["body"] >= 0.75),
                        S2=dict(world=val["world"], normal=val["normal"], passed=val["world"] <= 0.10 and val["normal"] <= 0.10)))
        save("test21.json", dict(primary=primary, results=res, hypotheses=hyp))
        print(f"  [{time.time() - t0:.0f} s]", flush=True)
    print(f"  hypotheses {hyp}", flush=True)
    print("RUNG21 TEST done", flush=True)


if __name__ == "__main__":
    dict(train=step_train, test=step_test)[sys.argv[1]]()

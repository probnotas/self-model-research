"""Rung 20: detect (Rung 19's 0.5 s window gate), then decide body or world (Rung 18b's classifier), end to end (G1).
SIMULATION ONLY. See PREREG.md.

    python g20.py train    # training seeds: checks, trigger reproduction, fit arms B and C, arm A once
    python g20.py test     # new test seeds, simulated once (saved); all arms, all noise levels
"""
import glob, json, os, pickle, re, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "rung19_g1_noise_curve"))
import g19 as M  # noqa: E402
D, G, B, R18, jax, jnp = M.D, M.G, M.B, M.R18, M.jax, M.jnp

RES = os.path.join(HERE, "results" if G.FULL else "results_smoke")
os.makedirs(RES, exist_ok=True)
TAG = "r20" if G.FULL else "r20_smoke"
D.SEEDS = dict(D.SEEDS, test=2100000 if G.FULL else 2160000)      # training seeds stay as in Rungs 18d and 19
N_NORMAL = 120 if G.FULL else 6
T19 = json.load(open(os.path.join(HERE, "..", "rung19_g1_noise_curve", "results", "train19.json")))
SCALE, H = np.array(T19["scales"]["window"]), M.OBS["window"]
FIT_LEVELS = (0.0, 0.5, 0.75, 1.0)                                # pooled for arms B and C
TEST_LEVELS = (1.0, 0.0, 0.5, 0.75, 1.5)                          # 1x is confirmatory, the rest exploratory
FEATS = dict(A=G.FEATURES, B=["share", "asym", "acc_persist", "acc_consist"],
             C=["slip", "share", "asym", "acc_persist", "acc_consist"])
WORLD = D.LASTW + [D.PUSH]


def save(name, obj):
    json.dump(obj, open(os.path.join(RES, name), "w"), indent=1)


def fast_models():
    """Rung 17's inverse and forward MLPs, jitted once (rung10's apply_mlp re-compiles on every call). Same maths."""
    import signals as S10
    det = pickle.load(open(os.path.join(G.OUT, "detectors.pkl"), "rb"))

    def mk(m):
        model, nm = S10.MLP(m["out"], m["hidden"]), m["norm"]
        f = jax.jit(lambda x: model.apply(m["params"], x))
        return lambda X: np.asarray(f(((X - nm["xm"]) / nm["xs"]).astype(np.float32))) * nm["ys"] + nm["ym"]
    return mk(det["inverse"]), mk(det["forward"])


def triggers(rec, specs, L):
    ch = T19["cells"][f"{M.lvl(L)}|window"]["chosen"]
    nrec = R18.add_noise(rec, specs, L)
    return nrec, D.first_cross(D.cusum(M.fast_errors(nrec, H, SCALE), ch["d"]), specs, ch["h"])


def rows_of(nrec, specs, trig, mods):
    """Features at the trigger. 'step' (which needs the turn) is kept apart; decisions use its missing value, 0."""
    out = []
    for i, sp in enumerate(specs):
        t = int(trig[i])
        r = dict(seed=sp["seed"], cond=sp["cond"], i=sp["i"], leg=sp["leg"], tc=sp["tc"], trigger=t, detected=t >= 0,
                 fell_any=bool(nrec["fell"][i].any()), feat=None, step=0.0)
        if t >= 0:
            G.WIN = D.WIN_L
            bl = G.window_stats(nrec, i, t, mods)
            G.WIN = D.WIN_L // 2
            bs, after, ts = G.window_stats(nrec, i, t, mods), None, sp["tc"] + G.B1
            if bs is not None:
                xy, h = nrec["xy"][i], nrec["hd"][i, ts]
                hit = np.flatnonzero((xy[ts:ts + G.MOVE_CAP + 1] - xy[ts]) @ np.array([np.cos(h), np.sin(h)])
                                     >= G.STEP_DIST)
                if len(hit) and not nrec["fell"][i, ts: ts + hit[0] + 1].any():
                    after = G.window_stats(nrec, i, ts + int(hit[0]), mods)
            f = B.feats(dict(short=bs, long=bl, after=after), D.REFS)["long"]
            if f is not None and np.all(np.isfinite([f[k] for k in FEATS["C"]])):
                r["feat"] = {k: float(f[k]) for k in FEATS["C"]}
                r["step"] = float(f["step"]) if np.isfinite(f["step"]) else 0.0
        out.append(r)
    return out


def with_logit(rows, lg, names, use_step=False):
    out = []
    for r in rows:
        lo = None
        if r["feat"] is not None:
            f = dict(r["feat"], step=r["step"] if use_step else 0.0)
            lo = float(G.apply_logistic(lg, np.array([[f[k] for k in names]]))[0])
        out.append(dict(r, logit=lo))
    return out


def summarize(rows, name):
    is_body = lambda r: r["cond"] in D.BODYC
    called = lambda r: D.call(r) == "body"
    frac = lambda rs: dict(k=int(sum(called(r) for r in rs)), n=len(rs), rate=float(np.mean([called(r) for r in rs])),
                           ci95=M.wilson(int(sum(called(r) for r in rs)), len(rs)))
    body, world = [r for r in rows if is_body(r)], [r for r in rows if r["cond"] in WORLD]
    nh = [r for r in rows if r["cond"] == "healthy"]
    chg = body + world
    ok = np.array([called(r) == is_body(r) for r in chg])
    per = {}
    for c in D.CONDS:
        rs = [r for r in rows if r["cond"] == c]
        if rs:
            per[c] = dict(n=len(rs), detected=sum(r["detected"] for r in rs), called_body=sum(called(r) for r in rs),
                          called_world=sum(D.call(r) == "world" for r in rs),
                          no_call=sum(r["detected"] and r["logit"] is None for r in rs),
                          before_onset=sum(0 <= r["trigger"] < r["tc"] for r in rs), falls=sum(r["fell_any"] for r in rs))

    def decision_delay(cs):
        d = [(r["trigger"] - r["tc"]) * G.DT + 10 if r["detected"] and r["logit"] is not None else np.inf
             for r in rows if r["cond"] in cs]
        m = float(np.median(d)) if d else np.inf
        return m if np.isfinite(m) else None
    da = [r for r in chg if r["logit"] is not None]
    pos, neg = [r["logit"] for r in da if is_body(r)], [r["logit"] for r in da if not is_body(r)]
    old = np.array([D.correct(r) for r in chg])
    ceil = sum(r["detected"] for r in chg if r["cond"] != D.PUSH) + sum(r["cond"] == D.PUSH for r in chg)
    out = dict(name=name, accuracy=float(ok.mean()), correct=int(ok.sum()), total=len(ok), ci95=D.boot_ci(ok),
               body_called_body=frac(body), world_called_body=frac(world), normal_called_body=frac(nh) if nh else None,
               normal_triggered=sum(r["detected"] for r in nh),
               body_loss=dict(missed=sum(not r["detected"] for r in body),
                              called_world=sum(D.call(r) == "world" for r in body),
                              no_call=sum(r["detected"] and r["logit"] is None for r in body)),
               median_decision_s=dict(sudden_body=decision_delay(M.BODY_S), gradual_body=decision_delay(M.BODY_G)),
               classifier_on_detected=dict(k=int(sum(called(r) == is_body(r) for r in da)), n=len(da)),
               auroc_detected=float(G.auroc(np.array(pos), np.array(neg))) if pos and neg else None,
               score_18d=dict(correct=int(old.sum()), ceiling=int(ceil), total=len(old)), per_condition=per)
    f = lambda d: "n/a" if d is None else f"{d['k']}/{d['n']}"
    print(f"  {name}: repair decision {ok.sum()}/{len(ok)} = {ok.mean():.3f} CI {out['ci95']}; body called body "
          f"{f(out['body_called_body'])}, world called body {f(out['world_called_body'])}, normal called body "
          f"{f(out['normal_called_body'])} (triggered {out['normal_triggered']}); body loss {out['body_loss']}; decision "
          f"{out['median_decision_s']}; on detected {out['classifier_on_detected']}; 18d score {out['score_18d']}",
          flush=True)
    print("      " + "; ".join(f"{c} det {p['detected']} body {p['called_body']} world {p['called_world']} none "
                               f"{p['no_call']}" for c, p in per.items()), flush=True)
    return out


def check_seeds():
    """No test seed may fall in a block (base to base + 9999) named in any earlier rung's G1 code."""
    lo, hi = D.SEEDS["test"], D.SEEDS["test"] + 1000 * (len(D.CONDS) - 1) + 999
    bases = set()
    for p in glob.glob(os.path.join(HERE, "..", "rung1[789]*", "g1*.py")):
        bases |= {int(x) for x in re.findall(r"\b(?:1[789]|2[01])\d{5}\b", open(p).read())}
    bad = [b for b in bases if b <= hi and b + 9999 >= lo]
    assert bases and not bad, f"test seeds overlap {bad}"
    print(f"  seed check: test block {lo} to {hi}, clear of {len(bases)} earlier bases", flush=True)


def step_train():
    t0 = time.time()
    check_seeds()
    mods, (inv, fwd) = fast_models(), G.models()
    cspecs = D.specs_of("cal", ["healthy"], D.N_CAL)
    tspecs = D.specs_of("tune", D.SUDDEN) + D.specs_of("tune_g", D.GRAD)
    crec, trec = D.simulate(cspecs), D.simulate(tspecs)
    print(f"  training rollouts: {len(cspecs)} + {len(tspecs)}, {time.time() - t0:.0f} s", flush=True)
    ok = ~crec["fell"]
    S, S2, A = crec["s"][ok], crec["s2"][ok], crec["a"][ok]
    sub = np.arange(len(S)) % 40 == 0
    xi, xf = np.concatenate([S, S2], 1)[sub], np.concatenate([S, A], 1)[sub]
    checks = dict(inverse=B.assert_same_space(inv(xi), A[sub], "Rung 17 inverse MLP"),
                  forward=B.assert_same_space(fwd(xf), (S2 - S)[sub], "Rung 17 forward MLP"))
    for k, a, b in (("inverse", inv(xi), mods[0](xi)), ("forward", fwd(xf), mods[1](xf))):
        rel = float(np.abs(a - b).max() / np.abs(a).max())
        checks[f"fast_{k}_max_diff"] = rel
        assert rel < 1e-3, f"fast {k} model differs: {rel}"
    repro, rows = {}, {}
    for L in M.LEVELS:
        ch = T19["cells"][f"{M.lvl(L)}|window"]["chosen"]
        nrec, trig = triggers(trec, tspecs, L)
        _, ctrig = triggers(crec, cspecs, L)
        det = float(np.mean([t >= 0 for t, sp in zip(trig, tspecs) if sp["cond"] in D.BODYC]))
        rate = float(np.mean(ctrig >= 0) * 60 / D.span_s(cspecs))
        repro[M.lvl(L)] = dict(body=det, body_r19=ch["detect_body"], rate60=rate, rate60_r19=ch["rate60"])
        print(f"  {M.lvl(L)} trigger reproduction: {repro[M.lvl(L)]}", flush=True)
        if G.FULL:
            assert abs(det - ch["detect_body"]) <= 0.05 and abs(rate - ch["rate60"]) <= 0.05, "triggers not reproduced"
        if L in FIT_LEVELS:
            rows[L] = rows_of(nrec, tspecs, trig, mods)
    fit = [r for rs in rows.values() for r in rs if r["feat"] is not None and r["trigger"] >= r["tc"]]
    y = np.array([r["cond"] in D.BODYC for r in fit], int)
    arms = dict(A=D.LOGISTIC)
    for k in ("B", "C"):
        arms[k] = G.fit_logistic(np.array([[r["feat"][q] for q in FEATS[k]] for r in fit]), y)
    print(f"  arms B, C: {len(fit)} training rows ({y.sum()} body)", flush=True)
    summ = {k: summarize(with_logit(rows[1.0], arms[k], FEATS[k]), f"TRAINING seeds, 1x, arm {k}") for k in arms}
    save("train20.json", dict(checks=checks, reproduction=repro, n_fit=len(fit), n_fit_body=int(y.sum()), feats=FEATS,
                              arms=arms, training_1x=summ))
    print("RUNG20 TRAIN done", flush=True)


def step_test():
    t0 = time.time()
    check_seeds()
    arms = json.load(open(os.path.join(RES, "train20.json")))["arms"]
    mods = fast_models()
    specs = D.specs_of("test", ["healthy"], N_NORMAL) + D.specs_of("test", D.CHANGES)
    path = os.path.join(G.OUT, f"{TAG}_test_rec.npz")
    if os.path.exists(path):
        rec = dict(np.load(path))
    else:
        rec = D.simulate(specs)
        np.savez(path, **rec)
    assert len(rec["s"]) == len(specs)
    assert all(np.isfinite(rec["s"][i][~rec["fell"][i]]).all() for i in range(len(specs))), "non-finite rollouts"
    print(f"  test rollouts: {len(specs)} episodes, falls {int(rec['fell'][:, -1].sum())}, {time.time() - t0:.0f} s",
          flush=True)
    res = {}
    for L in TEST_LEVELS:
        nrec, trig = triggers(rec, specs, L)
        rows = rows_of(nrec, specs, trig, mods)
        save(f"rows_{M.lvl(L)}.json", rows)
        note = "" if L == 1.0 else " (exploratory)"
        res[M.lvl(L)] = {k: summarize(with_logit(rows, arms[k], FEATS[k]), f"{M.lvl(L)}{note} arm {k}") for k in arms}
        res[M.lvl(L)]["A_with_step"] = summarize(with_logit(rows, arms["A"], FEATS["A"], True),
                                                 f"{M.lvl(L)}{note} arm A with step (check)")
        print(f"  [{time.time() - t0:.0f} s]", flush=True)
    a = res["1x"]["A"]
    hyp = dict(H1=dict(value=a["body_called_body"]["rate"], passed=a["body_called_body"]["rate"] >= 0.75),
               H2=dict(value=a["world_called_body"]["rate"], passed=a["world_called_body"]["rate"] <= 0.10),
               H3=dict(value=a["normal_called_body"]["rate"], passed=a["normal_called_body"]["rate"] <= 0.05),
               H4=dict(value=a["accuracy"], passed=a["accuracy"] >= 0.85))
    hyp["all_four"] = all(h["passed"] for h in hyp.values())
    save("test20.json", dict(results=res, hypotheses=hyp))
    print(f"  hypotheses {hyp}", flush=True)
    print("RUNG20 TEST done", flush=True)


if __name__ == "__main__":
    dict(train=step_train, test=step_test)[sys.argv[1]]()

"""Rung 18c: a change gate from the forward self-model's prediction error, calibrated per episode on its own
healthy walking. SIMULATION ONLY. See PREREG.md. Frozen: Rung 17 run-2 policy and self-models, Rung 17 changes,
Rung 18 noise and terrain, Rung 18b mixed-noise logistic (10 s window) and healthy references.

    python g18c.py train      # training seeds only: same-space checks, error scales, grid over (H, k, P)
    python g18c.py gatecheck  # step 2: all flat test episodes simulated once (saved); gate decisions at 1x only
    python g18c.py flat       # step 3: score the saved flat test episodes at 0x, 0.5x, 1x, 2x
    python g18c.py combined   # step 4 (exploratory): same test seeds, mild terrain, 1x noise
    python g18c.py report
"""
import json, os, sys, time, warnings
import numpy as np

warnings.filterwarnings("ignore", message="All-NaN slice")
warnings.filterwarnings("ignore", message="Mean of empty slice")
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("RES_NAME", "results_run2")
sys.path.insert(0, os.path.join(HERE, "..", "rung18b_g1_gated"))
import g18b as B  # noqa: E402   (imports g1_17 as G and g18 as R18)
G, R18 = B.G, B.R18

# ------------------------------------------------------------------ episode timing
G.TC_S = (6.0, 8.0)                       # change onset U(6, 8) s: nothing is injected before t = 6 s
CAL = (50, 250)                           # per-episode calibration window: t in [1 s, 5 s)
SEARCH0 = 250                             # the gate may fire from t = 5 s ...
SPAN = 300                                # ... until tc + 6 s
G.B1 = 820                                # turn / step test at tc + 16.4 s: the 10 s window after any trigger fits
G.T = int(round(G.TC_S[1] / G.DT)) + G.B1 + G.MOVE_CAP + G.WIN + 2
WIN_L = 2 * G.WIN                         # 10 s attribution window, starting at the trigger
SMOOTH = 25                               # error smoothed by a trailing 0.5 s mean before thresholding

RES = os.path.join(HERE, "results" if G.FULL else "results_smoke")
os.makedirs(RES, exist_ok=True)
TAG = "r18c" if G.FULL else "r18c_smoke"
G.SEED_BASE.update(r18c_test=1910000, r18c_cal=1860000)          # cal = Rung 18b's training normal walks
if not G.FULL:
    G.SEED_BASE.update(r18c_test=1930000, r18c_cal=1935000)
CHANGES = B.CHANGES
BODYC, LASTW, PUSH = ["weak", "damp"], ["fric_local", "fric_global"], "force_local"
NOISE = R18.NOISE_LEVELS
N_CAL = 128 if G.FULL else 8
H_GRID = (1, 10)                          # prediction horizon in steps (1 = Rung 12's one-step surprise, B2)
K_GRID = (2, 3, 4, 5, 6, 8, 10)
P_GRID = (12, 25, 50, 100)                # 0.25, 0.5, 1, 2 s
PASS_CAP = 0.10
B18 = os.path.join(HERE, "..", "rung18b_g1_gated", "results")
LOGISTIC = json.load(open(os.path.join(B18, "logistic_mixed.json")))["long"]
REFS = json.load(open(os.path.join(B18, "refs.json")))
BOOT = 10000 if G.FULL else 200


def save(name, obj):
    json.dump(obj, open(os.path.join(RES, name), "w"), indent=1)


def load(name):
    return json.load(open(os.path.join(RES, name)))


def specs_of(split, conds, n=None):
    return [G.spec(split, c, i) for c in conds for i in range(n or G.N)]


# ------------------------------------------------------------------ surprise signal
def errors(rec, fwd, H, scale):
    """e[t] = || (forward model rolled H steps open-loop from observed s[t] with the executed actions) - observed
    s[t+H] || / scale, available at time t + H. Returned indexed by availability time, NaN where undefined or after
    a fall."""
    s, a = rec["s"], rec["a"]
    n, T, D = s.shape
    pred = s[:, : T - H].copy()
    for j in range(H):
        pred = pred + fwd(np.concatenate([pred, a[:, j: T - H + j]], -1))
    e = np.linalg.norm((pred - s[:, H:]) / scale, axis=-1)
    out = np.full((n, T), np.nan)
    out[:, H:] = e
    out[rec["fell"]] = np.nan
    return out


def smooth(e):
    n, T = e.shape
    x = np.nan_to_num(e, nan=0.0)
    c = np.concatenate([np.zeros((n, 1)), np.cumsum(x, 1)], 1)
    cnt = np.concatenate([np.zeros((n, 1)), np.cumsum(np.isfinite(e), 1)], 1)
    out = np.full((n, T), np.nan)
    num, den = c[:, SMOOTH:] - c[:, :-SMOOTH], cnt[:, SMOOTH:] - cnt[:, :-SMOOTH]
    out[:, SMOOTH - 1:] = np.where(den == SMOOTH, num / np.maximum(den, 1), np.nan)
    return out


def calib(es):
    w = es[:, CAL[0]: CAL[1]]
    return np.nanmean(w, 1), np.nanstd(w, 1) + 1e-9


def triggers(es, specs, k, P):
    """First time t in [5 s, tc + 6 s) at which the smoothed error has been above mean + k sd (this episode's own
    1-5 s calibration) for P consecutive steps. -1 if never."""
    m, sd = calib(es)
    out = np.full(len(specs), -1)
    for i, sp in enumerate(specs):
        t1 = min(sp["tc"] + SPAN, es.shape[1])
        above = es[i, SEARCH0 - P + 1: t1] > m[i] + k * sd[i]           # NaN compares False
        run = 0
        for j, ab in enumerate(above):
            run = run + 1 if ab else 0
            if run >= P and j >= P - 1:
                out[i] = SEARCH0 - P + 1 + j
                break
    return out


def trig_table(es, specs):
    """Trigger time for every (k, P) at once, from one pass per episode."""
    m, sd = calib(es)
    res = {}
    for k in K_GRID:
        thr = m + k * sd
        for P in P_GRID:
            out = np.full(len(specs), -1)
            for i, sp in enumerate(specs):
                t1 = min(sp["tc"] + SPAN, es.shape[1])
                ab = (es[i, SEARCH0 - P + 1: t1] > thr[i]).astype(int)
                if len(ab) < P:
                    continue
                c = np.concatenate([[0], np.cumsum(ab)])
                full = np.flatnonzero(c[P:] - c[:-P] == P)
                if len(full):
                    out[i] = SEARCH0 - P + 1 + full[0] + P - 1
            res[(k, P)] = out
    return res


# ------------------------------------------------------------------ attribution from the trigger
def attribute(rec, specs, trig, mods):
    """10 s window from the trigger -> frozen 18b long logistic. 'step' compares the 5 s window at the trigger with
    the window after the turn, as in 18b."""
    rows = []
    for i, sp in enumerate(specs):
        r = dict(seed=sp["seed"], cond=sp["cond"], i=sp["i"], leg=sp["leg"], tc=sp["tc"], trigger=int(trig[i]),
                 detected=bool(trig[i] >= 0), fell_any=bool(rec["fell"][i].any()), logit=None)
        if trig[i] >= 0:
            t0, ts = int(trig[i]), sp["tc"] + G.B1
            G.WIN = WIN_L
            bl = G.window_stats(rec, i, t0, mods)
            G.WIN = WIN_L // 2
            bs = G.window_stats(rec, i, t0, mods)
            after = None
            if bs is not None:
                xy, h = rec["xy"][i], rec["hd"][i, ts]
                prog = (xy[ts:ts + G.MOVE_CAP + 1] - xy[ts]) @ np.array([np.cos(h), np.sin(h)])
                hit = np.flatnonzero(prog >= G.STEP_DIST)
                if len(hit) and not rec["fell"][i, ts: ts + hit[0] + 1].any():
                    after = G.window_stats(rec, i, ts + int(hit[0]), mods)
            f = B.feats(dict(short=bs, long=bl, after=after), REFS)["long"]
            r["logit"] = B.logit_of(LOGISTIC, f)
            r["features"] = None if f is None else {q: f[q] for q in G.FEATURES}
        rows.append(r)
    return rows


def correct(r):
    called = None if r["logit"] is None else ("body" if r["logit"] > 0 else "world")
    c = r["cond"]
    if c in BODYC:
        return r["detected"] and called == "body"
    if c in LASTW:
        return r["detected"] and called == "world"
    return (not r["detected"]) or called == "world"          # push and normal walks


def harmful(r):
    called = None if r["logit"] is None else ("body" if r["logit"] > 0 else "world")
    if r["cond"] in BODYC:
        return not (r["detected"] and called == "body")
    return called == "body"


# ------------------------------------------------------------------ steps
def step_train():
    import signals as S10  # noqa: F401
    t0 = time.time()
    inv, fwd = G.models()
    cspecs = specs_of("r18c_cal", ["healthy"], N_CAL)
    crec = B.simulate(cspecs)
    ok = ~crec["fell"]
    S, S2, A = crec["s"][ok], crec["s2"][ok], crec["a"][ok]
    sub = np.arange(len(S)) % 20 == 0
    checks = dict(inverse=B.assert_same_space(inv(np.concatenate([S, S2], 1)[sub]), A[sub], "Rung 17 inverse MLP"),
                  forward=B.assert_same_space(fwd(np.concatenate([S, A], 1)[sub]), (S2 - S)[sub],
                                              "Rung 17 forward MLP"))
    scale = {}
    for H in H_GRID:
        d = np.concatenate([crec["s"][i, H:] - crec["s"][i, :-H] for i in range(len(cspecs))])
        scale[H] = (d.std(0) + 1e-6).tolist()
    print(f"  cal: {len(cspecs)} normal walks, falls {int(crec['fell'][:, -1].sum())}, {time.time() - t0:.0f} s",
          flush=True)
    tspecs = specs_of("tune", CHANGES)
    trec = B.simulate(tspecs)
    print(f"  tune: {len(tspecs)} change episodes, falls {int(trec['fell'][:, -1].sum())}, {time.time() - t0:.0f} s",
          flush=True)
    target = np.array([sp["cond"] in BODYC + LASTW for sp in tspecs])
    passr, det, detail = {}, {}, {}
    for nz, sc in NOISE.items():
        nc, nt = R18.add_noise(crec, cspecs, sc), R18.add_noise(trec, tspecs, sc)
        for H in H_GRID:
            tc_ = trig_table(smooth(errors(nc, fwd, H, np.array(scale[H]))), cspecs)
            tt_ = trig_table(smooth(errors(nt, fwd, H, np.array(scale[H]))), tspecs)
            for kp in tc_:
                key = (H,) + kp
                passr.setdefault(key, {})[nz] = float(np.mean(tc_[kp] >= 0))
                det.setdefault(key, {})[nz] = float(np.mean(tt_[kp][target] >= 0))
                detail.setdefault(key, {})[nz] = {c: float(np.mean(tt_[kp][[sp["cond"] == c for sp in tspecs]] >= 0))
                                                  for c in CHANGES}
        print(f"  noise {nz} scored, {time.time() - t0:.0f} s", flush=True)
    ok_keys = [key for key in passr if max(passr[key].values()) <= PASS_CAP]
    obj = lambda key: (np.mean([det[key][nz] for nz in ("none", "low", "realistic")]), key[1], -key[2])
    best = max(ok_keys, key=obj) if ok_keys else None
    grid = [dict(H=key[0], k=key[1], P=key[2], pass_normal=passr[key], detect_body_lastworld=det[key],
                 detect_by_change=detail[key], eligible=key in ok_keys) for key in passr]
    out = dict(scale=scale, checks=checks, grid=grid,
               chosen=None if best is None else dict(H=best[0], k=best[1], P=best[2], pass_normal=passr[best],
                                                     detect_body_lastworld=det[best], detect_by_change=detail[best]))
    save("train_gate.json", out)
    if best is None:
        print("  NO (H, k, P) keeps training normal-walk pass-through <= 10% at every noise level", flush=True)
    else:
        print(f"  chosen H {best[0]}, k {best[1]}, P {best[2]} steps: training pass-through {passr[best]}; "
              f"detection of body + lasting world {det[best]}; by change {detail[best]}", flush=True)


def chosen():
    c = load("train_gate.json")
    assert c["chosen"] is not None, "no eligible gate setting"
    return c["chosen"], np.array(c["scale"][str(c["chosen"]["H"])])


def gate(rec, specs, nz):
    ch, scale = chosen()
    nrec = R18.add_noise(rec, specs, NOISE[nz])
    es = smooth(errors(nrec, G.models()[1], ch["H"], scale))
    return nrec, triggers(es, specs, ch["k"], ch["P"])


def step_gatecheck():
    specs = specs_of("r18c_test", ["healthy"] + CHANGES)
    t0 = time.time()
    rec = B.simulate(specs)
    np.savez_compressed(os.path.join(G.OUT, f"{TAG}_flat_rec.npz"), **rec)
    print(f"  flat rollouts: {len(specs)} episodes, {time.time() - t0:.0f} s (saved)", flush=True)
    _, trig = gate(rec, specs, "realistic")
    by = {c: dict(n=sum(sp["cond"] == c for sp in specs),
                  detected=int(sum(t >= 0 for t, sp in zip(trig, specs) if sp["cond"] == c))) for c in ["healthy"] + CHANGES}
    body = sum(by[c]["detected"] for c in BODYC) / sum(by[c]["n"] for c in BODYC)
    out = dict(by_cond=by, normal_pass=by["healthy"]["detected"] / by["healthy"]["n"], body_detection=body,
               triggers=[int(t) for t in trig])
    save("gatecheck.json", out)
    print(f"  gatecheck 1x: normal walks passed {by['healthy']['detected']}/{by['healthy']['n']}, body changes "
          f"detected {body:.3f}; by change {by}", flush=True)


def boot_ci(x):
    x = np.asarray(x, float)
    r = np.random.default_rng(18)
    m = x[r.integers(0, len(x), (BOOT, len(x)))].mean(1)
    return [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def summarize(rows, name):
    per = {}
    for c in ["healthy"] + CHANGES:
        rs = [r for r in rows if r["cond"] == c]
        det = [r for r in rs if r["detected"]]
        after = [r["trigger"] - r["tc"] for r in det if r["trigger"] >= r["tc"]]
        per[c] = dict(n=len(rs), detected=len(det), detected_before_onset=sum(r["trigger"] < r["tc"] for r in det),
                      attributed=sum(r["logit"] is not None for r in det),
                      called_body=sum(r["logit"] is not None and r["logit"] > 0 for r in det),
                      called_world=sum(r["logit"] is not None and r["logit"] <= 0 for r in det),
                      correct=int(sum(correct(r) for r in rs)), harmful=int(sum(harmful(r) for r in rs)),
                      falls=sum(r["fell_any"] for r in rs),
                      median_delay_s=float(np.median(after) * G.DT) if after else None)
    chg = [r for r in rows if r["cond"] in CHANGES]
    nh = [r for r in rows if r["cond"] == "healthy"]
    ok = np.array([correct(r) for r in chg])
    fb = np.array([r["detected"] and r["logit"] is not None and r["logit"] > 0 for r in nh])
    da = [r for r in chg if r["detected"] and r["logit"] is not None]
    clf_ok = [(r["logit"] > 0) == (r["cond"] in BODYC) for r in da]
    pos = [r["logit"] for r in da if r["cond"] in BODYC]
    neg = [r["logit"] for r in da if r["cond"] not in BODYC]
    out = dict(condition=name, accuracy_end_to_end=float(ok.mean()), correct=int(ok.sum()), total=len(chg),
               accuracy_ci95=boot_ci(ok), harmful=int(sum(harmful(r) for r in rows)),
               harmful_changes=int(sum(harmful(r) for r in chg)),
               normal_passed=int(sum(r["detected"] for r in nh)), normal_n=len(nh),
               normal_called_body=int(fb.sum()), normal_called_body_ci95=boot_ci(fb),
               detect_body=float(np.mean([r["detected"] for r in chg if r["cond"] in BODYC])),
               detect_lasting_world=float(np.mean([r["detected"] for r in chg if r["cond"] in LASTW])),
               detect_push=float(np.mean([r["detected"] for r in chg if r["cond"] == PUSH])),
               classifier_on_detected=float(np.mean(clf_ok)) if clf_ok else None, classifier_n=len(clf_ok),
               auroc_detected=G.auroc(pos, neg) if pos and neg else None, per_condition=per)
    print(f"  {name}: end-to-end {ok.sum()}/{len(chg)} = {ok.mean():.3f} CI {out['accuracy_ci95']}; normal walks "
          f"passed {out['normal_passed']}/{len(nh)}, called body {fb.sum()}/{len(nh)}; detection body "
          f"{out['detect_body']:.3f}, lasting world {out['detect_lasting_world']:.3f}, push {out['detect_push']:.3f}; "
          f"harmful {out['harmful']}; classifier on detected {out['classifier_on_detected']}", flush=True)
    return out


def score_all(rec, specs, nz, name, fname):
    nrec, trig = gate(rec, specs, nz)
    rows = attribute(nrec, specs, trig, G.models())
    save(f"rows_{fname}.json", rows)
    save(f"summary_{fname}.json", summarize(rows, name))


def step_flat():
    specs = specs_of("r18c_test", ["healthy"] + CHANGES)
    rec = dict(np.load(os.path.join(G.OUT, f"{TAG}_flat_rec.npz")))
    assert len(rec["s"]) == len(specs)
    for nz in NOISE:
        score_all(rec, specs, nz, f"flat, noise {nz}", f"flat_{nz}")


def step_combined():
    specs = specs_of("r18c_test", ["healthy"] + CHANGES)
    rec = B.simulate(specs, terrain=True)
    score_all(rec, specs, "realistic", "mild terrain + 1x noise (exploratory)", "mild_realistic")


def step_report():
    out = {}
    for f in sorted(os.listdir(RES)):
        if f.startswith("summary_") or f == "gatecheck.json":
            v = load(f)
            v.pop("triggers", None)
            out[f[:-5]] = v
    c = load("train_gate.json")
    out["train_gate_chosen"] = c["chosen"]
    save("summary.json", out)


if __name__ == "__main__":
    dict(train=step_train, gatecheck=step_gatecheck, flat=step_flat, combined=step_combined,
         report=step_report)[sys.argv[1]]()

"""Rung 19: detection vs sensor noise, two observables, at a matched false-alarm rate (G1). SIMULATION ONLY.
See PREREG.md. Reuses Rung 18d's rollout (sudden + 40 s gradual changes, 60 s straight walks), error and CUSUM code.

    python g19.py train    # training seeds only: same-space checks; per (noise, observable) cell, choose (d, h)
    python g19.py test     # new test seeds, simulated once (saved); every cell scored at its chosen (d, h)
"""
import json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "rung18d_g1_cusum"))
import g18d as D  # noqa: E402   (imports g18b as B, g1_17 as G, g18 as R18; sets 18d timing)
G, B, R18 = D.G, D.B, D.R18
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

RES = os.path.join(HERE, "results" if G.FULL else "results_smoke")
os.makedirs(RES, exist_ok=True)
TAG = "r19" if G.FULL else "r19_smoke"
# training seeds: the same training-only seeds as 18d; test seeds new (checked against Rungs 17 to 18d bases)
D.SEEDS = dict(cal=1860000, tune=1710000, tune_g=1940000, test=2050000) if G.FULL else \
    dict(cal=2060000, tune=2065000, tune_g=2070000, test=2075000)
LEVELS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5)            # x Rung 18's 1x noise vector
OBS = dict(short=10, window=25)                       # prediction horizon in control steps (0.2 s, 0.5 s)
D_GRID, H_GRID = D.D_GRID, D.H_GRID
RATE_CAP = 0.05                                       # normal-walk triggers per 60 s (training seeds)
BAR = 0.85
BODY_S, BODY_G = ["weak", "damp"], ["weak_g", "damp_g"]
BODY = BODY_S + BODY_G
TYPES = dict(sudden_body=BODY_S, gradual_body=BODY_G, slippery_patch=["fric_local"], slippery_floor=["fric_global"],
             gradual_floor=["fric_global_g"], push=["force_local"])


def save(name, obj):
    json.dump(obj, open(os.path.join(RES, name), "w"), indent=1)


def load(name):
    return json.load(open(os.path.join(RES, name)))


def lvl(x):
    return f"{x:g}x"


_ROLL = {}


def _roll_fn(H):
    """The 18d open-loop H-step forward rollout, as one jitted GPU function (18d's version re-jits the MLP on
    every call). Same maths, float32. Checked against D.errors in step_train."""
    if H not in _ROLL:
        import pickle
        import signals as S10
        m = pickle.load(open(os.path.join(G.OUT, "detectors.pkl"), "rb"))["forward"]
        model, nm = S10.MLP(m["out"], m["hidden"]), m["norm"]
        xm, xs, ym, ys = (jnp.asarray(nm[k], jnp.float32) for k in ("xm", "xs", "ym", "ys"))

        def f(s, a):
            T = s.shape[1]
            pred = s[:, : T - H]
            for j in range(H):
                x = (jnp.concatenate([pred, a[:, j: T - H + j]], -1) - xm) / xs
                pred = pred + model.apply(m["params"], x) * ys + ym
            return pred
        _ROLL[H] = jax.jit(f)
    return _ROLL[H]


def fast_errors(rec, H, scale):
    s, a = rec["s"].astype(np.float32), rec["a"].astype(np.float32)
    n, T, _ = s.shape
    f = _roll_fn(H)
    e = np.full((n, T), np.nan)
    for b in range(0, n, 16):
        pred = np.asarray(f(jnp.asarray(s[b:b + 16]), jnp.asarray(a[b:b + 16])), np.float64)
        e[b:b + 16, H:] = np.linalg.norm((pred - s[b:b + 16, H:]) / scale, axis=-1)
    e[rec["fell"]] = np.nan
    return e


def errors_at(rec, specs, level, H, fwd, scale):
    return fast_errors(R18.add_noise(rec, specs, level), H, scale)


def wilson(k, n):
    if n == 0:
        return [None, None]
    z, p = 1.96, k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    w = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [float(c - w), float(c + w)]


def step_train():
    t0 = time.time()
    inv, fwd = G.models()
    cspecs = D.specs_of("cal", ["healthy"], D.N_CAL)
    tspecs = D.specs_of("tune", D.SUDDEN) + D.specs_of("tune_g", D.GRAD)
    crec, trec = D.simulate(cspecs), D.simulate(tspecs)
    print(f"  training rollouts: {len(cspecs)} normal walks (falls {int(crec['fell'][:, -1].sum())}), "
          f"{len(tspecs)} change episodes (falls {int(trec['fell'][:, -1].sum())}), {time.time() - t0:.0f} s", flush=True)
    ok = ~crec["fell"]
    S, S2, A = crec["s"][ok], crec["s2"][ok], crec["a"][ok]
    sub = np.arange(len(S)) % 40 == 0
    checks = dict(inverse=B.assert_same_space(inv(np.concatenate([S, S2], 1)[sub]), A[sub], "Rung 17 inverse MLP"),
                  forward=B.assert_same_space(fwd(np.concatenate([S, A], 1)[sub]), (S2 - S)[sub],
                                              "Rung 17 forward MLP"))
    scales = {}
    for ob, H in OBS.items():
        dd = np.concatenate([crec["s"][i, H:] - crec["s"][i, :-H] for i in range(len(cspecs))])
        scales[ob] = (dd.std(0) + 1e-6).tolist()
    # implementation check: the GPU rollout matches 18d's error code (2 noisy normal walks, both horizons)
    sub2 = {k: v[:2] for k, v in R18.add_noise(crec, cspecs, 1.0).items()}
    for ob, H in OBS.items():
        D.H_STEPS = H
        ref, new = D.errors(sub2, fwd, np.array(scales[ob])), fast_errors(sub2, H, np.array(scales[ob]))
        rel = float(np.nanmax(np.abs(ref - new) / (np.abs(ref) + 1e-6)))
        print(f"  fast error check H={H}: max relative difference {rel:.2e}", flush=True)
        assert rel < 1e-2, "GPU rollout does not match 18d's error code"
        checks[f"fast_errors_H{H}_max_rel_diff"] = rel
    body = np.array([sp["cond"] in BODY for sp in tspecs])
    cells = {}
    for L in LEVELS:
        for ob, H in OBS.items():
            sc = np.array(scales[ob])
            ec, et = errors_at(crec, cspecs, L, H, fwd, sc), errors_at(trec, tspecs, L, H, fwd, sc)
            grid = []
            for d in D_GRID:
                Sc, St = D.cusum(ec, d), D.cusum(et, d)
                for h in H_GRID:
                    tc_, tt_ = D.first_cross(Sc, cspecs, h), D.first_cross(St, tspecs, h)
                    grid.append(dict(d=d, h=h, rate60=float(np.mean(tc_ >= 0) * 60 / D.span_s(cspecs)),
                                     detect_body=float(np.mean(tt_[body] >= 0)),
                                     by_change={c: float(np.mean(tt_[[sp["cond"] == c for sp in tspecs]] >= 0))
                                                for c in D.CHANGES}))
            el = [g for g in grid if g["rate60"] <= RATE_CAP]
            best = max(el, key=lambda g: (g["detect_body"], g["h"], -g["d"])) if el else None
            cells[f"{lvl(L)}|{ob}"] = dict(level=L, obs=ob, H=H, n_eligible=len(el), chosen=best, grid=grid)
            b = best
            print(f"  {lvl(L):>5} {ob:6s}: " + ("NO eligible (d, h): detection recorded as 0" if b is None else
                  f"d {b['d']}, h {b['h']}, triggers/60 s {b['rate60']:.3f}, body detection {b['detect_body']:.3f}, "
                  f"by change {({k: round(v, 2) for k, v in b['by_change'].items()})}") + f"  [{time.time() - t0:.0f} s]",
                  flush=True)
    save("train19.json", dict(checks=checks, scales=scales, cal_span_s=D.span_s(cspecs), cells=cells))
    print("RUNG19 TRAIN done", flush=True)


def breakdown(det, types):
    """Largest noise level such that detection >= BAR there and at every lower level; None if not even at 0x."""
    out = None
    for L in LEVELS:
        if all(det[f"{lvl(L)}"][t] >= BAR for t in types):
            out = L
        else:
            break
    return out


def step_test():
    t0 = time.time()
    tr = load("train19.json")
    _, fwd = G.models()
    specs = D.specs_of("test", D.CONDS)
    path = os.path.join(G.OUT, f"{TAG}_test_rec.npz")
    if os.path.exists(path):
        rec = dict(np.load(path))
    else:
        rec = D.simulate(specs)
        np.savez(path, **rec)
    assert len(rec["s"]) == len(specs)
    print(f"  test rollouts: {len(specs)} episodes, falls {int(rec['fell'][:, -1].sum())}, {time.time() - t0:.0f} s",
          flush=True)
    conds = np.array([sp["cond"] for sp in specs])
    nh = [sp for sp in specs if sp["cond"] == "healthy"]
    res = {}
    for ob, H in OBS.items():
        sc = np.array(tr["scales"][ob])
        det = {}
        for L in LEVELS:
            cell = tr["cells"][f"{lvl(L)}|{ob}"]
            ch = cell["chosen"]
            row = dict(chosen=None if ch is None else dict(d=ch["d"], h=ch["h"], train_rate60=ch["rate60"]))
            if ch is None:
                trig = np.full(len(specs), -1)
            else:
                trig = D.first_cross(D.cusum(errors_at(rec, specs, L, H, fwd, sc), ch["d"]), specs, ch["h"])
            for t, cs in [("normal", ["healthy"])] + list(TYPES.items()) + [(c, [c]) for c in D.CHANGES]:
                m = np.isin(conds, cs)
                k, n = int((trig[m] >= 0).sum()), int(m.sum())
                ds = [(trig[i] - specs[i]["tc"]) * G.DT if trig[i] >= 0 else np.inf for i in np.flatnonzero(m)]
                md = float(np.median(ds)) if ds else None
                row[t] = dict(detected=k, n=n, rate=k / n, ci95=wilson(k, n),
                              before_onset=int(sum(0 <= trig[i] < specs[i]["tc"] for i in np.flatnonzero(m))),
                              median_delay_s=md if md is not None and np.isfinite(md) else None)
            row["normal"]["triggers_per60s"] = row["normal"]["rate"] * 60 / D.span_s(nh)
            det[lvl(L)] = row
            print(f"  {lvl(L):>5} {ob:6s}: normal {row['normal']['detected']}/{row['normal']['n']}; " + ", ".join(
                f"{t} {row[t]['detected']}/{row[t]['n']}" for t in TYPES) + f"  [{time.time() - t0:.0f} s]", flush=True)
        rates = {k: {t: v[t]["rate"] for t in list(TYPES) + D.CHANGES} for k, v in det.items()}
        bp = {t: breakdown(rates, [t]) for t in TYPES}
        res[ob] = dict(H=H, cells=det, breakdown=bp)
    # hypotheses (PREREG.md)
    idx = lambda L: -1 if L is None else LEVELS.index(L)
    bs, bw = res["short"]["breakdown"]["sudden_body"], res["window"]["breakdown"]["sudden_body"]
    h3_at = bw
    g_at = None if h3_at is None else res["window"]["cells"][lvl(h3_at)]["gradual_body"]
    hyp = dict(
        H1=dict(short=bs, window=bw, passed=idx(bw) >= idx(bs) + 1),
        H2=dict(passed=(idx(bw) == idx(bs)) if (bs is not None or bw is not None) else "undetermined (neither "
                "observable reaches 85% even at 0x)"),
        H3=dict(level=h3_at, gradual_body=g_at, passed=bool(g_at is not None and g_at["rate"] >= 0.5)),
        H4={ob: {lvl(L): dict(body=res[ob]["cells"][lvl(L)]["sudden_body"]["rate"],
                              **{t: res[ob]["cells"][lvl(L)][t]["rate"] for t in TYPES if t not in BODY and
                                 t not in ("sudden_body", "gradual_body")})
                 for L in LEVELS} for ob in OBS})
    save("test19.json", dict(levels=LEVELS, obs=OBS, results=res, hypotheses=hyp))
    print(f"  breakdown (sudden body): short {bs}, window {bw}; H1 {hyp['H1']['passed']}, H2 {hyp['H2']['passed']}, "
          f"H3 {hyp['H3']['passed']} (gradual body at {h3_at}: {None if g_at is None else g_at['rate']})", flush=True)
    print("RUNG19 TEST done", flush=True)


if __name__ == "__main__":
    dict(train=step_train, test=step_test)[sys.argv[1]]()

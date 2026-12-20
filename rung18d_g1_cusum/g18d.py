"""Rung 18d: slow-layer wear detection. A one-sided CUSUM on the forward self-model's 10-step prediction error,
calibrated per episode, gates the frozen Rung 18b mixed-noise classifier (10 s window). Sudden and gradual
(40 s ramp) changes, 60 s straight walks. SIMULATION ONLY. See PREREG.md.

    python g18d.py train      # training seeds only: same-space checks, error scale, CUSUM grid (d, h) at 1x
    python g18d.py gatecheck  # step 2: all flat test episodes simulated once (saved); gate decisions at 1x only
    python g18d.py flat       # step 3: 1x (confirmatory), then 0x, 0.5x, 2x (exploratory) on the saved rollouts
    python g18d.py combined   # exploratory: same test seeds, mild terrain (100 x 100 m heightfield), 1x
    python g18d.py report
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
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

# ------------------------------------------------------------------ timing (steps of 0.02 s)
G.TC_S = (6.0, 8.0)                       # onset U(6, 8) s: nothing injected before 6 s
CAL = (50, 250)                           # per-episode calibration: 1 s to 5 s
SEARCH0 = 250                             # CUSUM starts at 5 s
RAMP = 2000                               # gradual changes: linear over 40 s from onset
SPAN = 2140                               # gate may trigger until tc + 42.8 s (ramp done at tc + 40 s)
G.B1 = 2650                               # turn / step test at tc + 53 s (59 to 61 s): ~60 s of straight walking
G.T = int(round(G.TC_S[1] / G.DT)) + G.B1 + G.MOVE_CAP + G.WIN + 2      # 3602 steps (72 s)
WIN_L = 2 * G.WIN                         # 10 s attribution window from the trigger
H_STEPS = 10                              # 18c's chosen horizon

RES = os.path.join(HERE, "results" if G.FULL else "results_smoke")
os.makedirs(RES, exist_ok=True)
TAG = "r18d" if G.FULL else "r18d_smoke"
SUDDEN = ["weak", "damp", "fric_local", "fric_global", "force_local"]
GRAD = ["weak_g", "damp_g", "fric_global_g"]
CONDS = ["healthy"] + SUDDEN + GRAD
BODYC = ["weak", "damp", "weak_g", "damp_g"]
LASTW = ["fric_local", "fric_global", "fric_global_g"]
PUSH = "force_local"
CHANGES = SUDDEN + GRAD
SEEDS = dict(cal=1860000, tune=1710000, tune_g=1940000, test=1950000)   # cal/tune: training-only before
if not G.FULL:
    SEEDS = dict(cal=1960000, tune=1965000, tune_g=1970000, test=1975000)
NOISE = R18.NOISE_LEVELS
N_CAL = 128 if G.FULL else 8
D_GRID = (0.25, 0.5, 1.0, 1.5, 2.0)
H_GRID = (5, 10, 20, 40, 80, 160, 320, 640, 1280, 2560)
RATE_CAP = 0.05                            # normal-walk triggers per 60 s of walking, at 1x (training)
B18 = os.path.join(HERE, "..", "rung18b_g1_gated", "results")
LOGISTIC = json.load(open(os.path.join(B18, "logistic_mixed.json")))["long"]
REFS = json.load(open(os.path.join(B18, "refs.json")))
STRENGTH = R18.STRENGTH
BOOT = 10000 if G.FULL else 200
# exploratory terrain: the robot walks ~45 m straight, so the heightfield is 100 x 100 m (same 7.8 cm cells)
R18.HF_N, R18.HF_HALF = 1280, 50.0


def save(name, obj):
    json.dump(obj, open(os.path.join(RES, name), "w"), indent=1)


def load(name):
    return json.load(open(os.path.join(RES, name)))


def spec(split, cond, i):
    seed = SEEDS[split] + 1000 * CONDS.index(cond) + i
    if split == "cal":                     # Rung 18b/18c normal-walk training seeds
        seed = SEEDS["cal"] + i
    if split == "tune" and G.FULL:         # Rung 17 tuning seeds (same seed_of rule)
        seed = G.seed_of("tune", cond, i)
    r = np.random.default_rng(seed)
    return dict(seed=seed, cond=cond, i=i, tc=int(round(r.uniform(*G.TC_S) / G.DT)), leg=int(r.integers(0, 2)),
                fang=float(r.uniform(0, 2 * np.pi)))


def specs_of(split, conds, n=None):
    return [spec(split, c, i) for c in conds for i in range(n or G.N)]


# ------------------------------------------------------------------ rollout with ramps
def ev_arrays(specs):
    base = [dict(sp, cond=sp["cond"].removesuffix("_g")) for sp in specs]    # NOT replace(): "fric_global"
    ev = G.ev_arrays(base, True, STRENGTH)
    ev["ramp"] = jnp.asarray([RAMP if sp["cond"].endswith("_g") else 0 for sp in specs], jnp.float32)
    return ev


def make_rollout(terrain):
    E = R18.setup_terrain() if terrain else G.setup()
    env, pol = E["env"], E["pol"]
    hmax = R18.TERRAIN["mild"] if terrain else 0.0
    m0 = env.mjx_model
    if terrain:
        hs = np.array(m0.hfield_size, copy=True)
        hs[0, 2] = hmax
        m0 = m0.replace(hfield_size=hs)
    fp = jnp.array(E["foot_pairs"])
    feet_sites = env._feet_site_id
    contact_adr = jnp.array([int(env.mj_model.sensor_adr[s]) for s in env._feet_floor_found_sensor])
    in_patch = lambda xy, pc, u: ((xy - pc) @ u >= -G.PATCH_R) & (
        jnp.abs((xy - pc)[..., 0] * u[1] - (xy - pc)[..., 1] * u[0]) <= G.PATCH_R)

    def one(key, ev):
        k_reset, k_noise = jax.random.split(key)
        mh = m0.replace(hfield_data=ev["hf"]) if terrain else m0
        env._mjx_model = mh
        st = env.reset(k_reset)
        env._mjx_model = m0
        yaw0 = G.yaw_of(st.data.qpos[3:7])
        c0 = dict(st=st, k=k_noise, pm=jnp.zeros(2), pc=jnp.zeros(2), u=jnp.array([1.0, 0.0]), hd=yaw0,
                  fallen=jnp.array(False))

        def step(c, t):
            st = c["st"]
            d = st.data
            xy = d.qpos[:2]
            pm = jnp.where(t == ev["tc"] - G.PRE, xy, c["pm"])
            dirv = xy - pm
            u_new = dirv / jnp.maximum(jnp.linalg.norm(dirv), 1e-6)
            pc = jnp.where(t == ev["tc"], xy, c["pc"])
            u = jnp.where(t == ev["tc"], u_new, c["u"])
            hd = jnp.where((t == ev["tc"] + G.B1) & ev["turn"], jnp.arctan2(u[1], u[0]) + G.TURN, c["hd"])
            on = t >= ev["tc"]
            # ramp fraction: 1 at once for sudden changes, linear over RAMP steps for gradual ones
            r = jnp.where(ev["ramp"] > 0, jnp.clip((t - ev["tc"]) / jnp.maximum(ev["ramp"], 1.0), 0.0, 1.0), 1.0)
            r = jnp.where(on, r, 0.0)
            feet = d.site_xpos[feet_sites, :2]
            feet_in = in_patch(feet, pc, u) & on
            torso_in = in_patch(xy, pc, u) & on
            g = 1.0 + (ev["kp"] - 1.0) * r
            gain = mh.actuator_gainprm.at[:, 0].multiply(g)
            bias = mh.actuator_biasprm.at[:, 1].multiply(g)
            damp = mh.dof_damping * (1.0 + (ev["damp"] - 1.0) * r)
            local, glob = ev["fmode"] == 1, ev["fmode"] == 2
            fm = jnp.where(glob & on, 1.0 + (ev["fric"] - 1.0) * r, jnp.where(local & feet_in, ev["fric"], 1.0))
            fm = jnp.broadcast_to(fm, (2,))
            pf = mh.pair_friction.at[fp, :2].multiply(fm[:, None])
            m_t = mh.replace(actuator_gainprm=gain, actuator_biasprm=bias, dof_damping=damp, pair_friction=pf)
            fon = on & ev["force_local"] & torso_in
            xf = jnp.zeros_like(d.xfrc_applied).at[E["pelvis"], :3].set(jnp.where(fon, ev["force"], 0.0))
            yaw = G.yaw_of(d.qpos[3:7])
            err = jnp.arctan2(jnp.sin(hd - yaw), jnp.cos(hd - yaw))
            cmd = jnp.array([jnp.where(jnp.abs(err) < 0.35, G.VX, 0.2), 0.0, jnp.clip(2.0 * err, -1.0, 1.0)])
            info = dict(st.info, command=cmd, step=jnp.zeros_like(st.info["step"]))
            st = st.replace(data=d.replace(xfrc_applied=xf), info=info)
            k, kn = jax.random.split(c["k"])
            base = jnp.clip(pol(st.obs), -1.0, 1.0)
            a = jnp.clip(base + G.ACTION_NOISE * jax.random.normal(kn, base.shape), -1.0, 1.0)
            env._mjx_model = m_t
            st2 = env.step(st, a)
            env._mjx_model = m0
            d2 = st2.data
            z, up = d2.qpos[2] - hmax, G.quat_rot_inv(d2.qpos[3:7], jnp.array([0.0, 0.0, 1.0]))[2]
            fell = c["fallen"] | (z < 0.45) | (up < 0.3) | ~jnp.all(jnp.isfinite(d2.qpos))
            contact = d.sensordata[contact_adr] > 0
            rec = dict(s=G.proprio(d), s2=G.proprio(d2), a=a, contact=contact,
                       foot_v=(d2.site_xpos[feet_sites, :2] - feet) / G.DT, xy=xy, fell=fell, hd=hd,
                       torso_in=torso_in, feet_in=feet_in)
            return dict(st=st2, k=k, pm=pm, pc=pc, u=u, hd=hd, fallen=fell), rec

        return jax.lax.scan(step, c0, jnp.arange(G.T))[1]

    return jax.jit(jax.vmap(one))


def simulate(specs, terrain=False):
    E = R18.setup_terrain() if terrain else G.setup()
    key = "roll_d_terrain" if terrain else "roll_d"
    if key not in E:
        E[key] = make_rollout(terrain)
    batch = G.BATCH
    padded = specs + [specs[-1]] * ((-len(specs)) % batch)
    ev = ev_arrays(padded)
    keys = jnp.stack([jax.random.PRNGKey(sp["seed"]) for sp in padded])
    out = []
    for b in range(0, len(padded), batch):
        sl = slice(b, b + batch)
        evb = {k: v[sl] for k, v in ev.items()}
        if terrain:
            evb["hf"] = jnp.asarray(np.stack([R18.terrain_heights(sp["seed"]) for sp in padded[sl]]))
        o = jax.tree_util.tree_map(np.asarray, E[key](keys[sl], evb))
        o["s"], o["s2"] = o["s"].astype(np.float32), o["s2"].astype(np.float32)
        out.append(o)
    return {k: np.concatenate([o[k] for o in out])[:len(specs)] for k in out[0]}


# ------------------------------------------------------------------ CUSUM gate
def errors(rec, fwd, scale):
    s, a = rec["s"], rec["a"]
    n, T, _ = s.shape
    H = H_STEPS
    pred = s[:, : T - H].astype(np.float64)
    for j in range(H):
        pred = pred + fwd(np.concatenate([pred, a[:, j: T - H + j]], -1))
    e = np.full((n, T), np.nan)
    e[:, H:] = np.linalg.norm((pred - s[:, H:]) / scale, axis=-1)
    e[rec["fell"]] = np.nan
    return e


def cusum(e, d):
    """z = (e - m) / sd with this episode's 1-5 s stats; S_t = max(0, S_{t-1} + z_t - d) from t = 5 s. Steps with no
    error value (after a fall) leave S unchanged."""
    w = e[:, CAL[0]: CAL[1]]
    m, sd = np.nanmean(w, 1), np.nanstd(w, 1) + 1e-9
    z = (e - m[:, None]) / sd[:, None]
    S = np.zeros_like(e)
    cur = np.zeros(len(e))
    for t in range(SEARCH0, e.shape[1]):
        inc = np.where(np.isfinite(z[:, t]), z[:, t] - d, 0.0)
        cur = np.maximum(0.0, cur + inc)
        S[:, t] = cur
    return S


def first_cross(S, specs, h):
    out = np.full(len(specs), -1)
    for i, sp in enumerate(specs):
        t1 = min(sp["tc"] + SPAN, S.shape[1])
        hit = np.flatnonzero(S[i, SEARCH0:t1] > h)
        if len(hit):
            out[i] = SEARCH0 + int(hit[0])
    return out


def span_s(specs):
    return float(np.mean([(min(sp["tc"] + SPAN, G.T) - SEARCH0) * G.DT for sp in specs]))


# ------------------------------------------------------------------ attribution and scoring (as 18c)
def attribute(rec, specs, trig, mods):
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
        rows.append(r)
    return rows


def call(r):
    return None if r["logit"] is None else ("body" if r["logit"] > 0 else "world")


def correct(r):
    c = call(r)
    if r["cond"] in BODYC:
        return r["detected"] and c == "body"
    if r["cond"] in LASTW:
        return r["detected"] and c == "world"
    return (not r["detected"]) or c == "world"            # push and normal walks


def harmful(r):
    if r["cond"] in BODYC:
        return not (r["detected"] and call(r) == "body")
    return call(r) == "body"


def boot_ci(x):
    x = np.asarray(x, float)
    r = np.random.default_rng(18)
    m = x[r.integers(0, len(x), (BOOT, len(x)))].mean(1)
    return [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def median_delay(rows):
    """Median of (trigger - onset) in s over ALL episodes given; misses count as never detected (inf)."""
    d = [((r["trigger"] - r["tc"]) * G.DT if r["detected"] else np.inf) for r in rows]
    m = float(np.median(d)) if d else None
    return None if m is None or not np.isfinite(m) else m


def summarize(rows, name):
    per = {}
    for c in CONDS:
        rs = [r for r in rows if r["cond"] == c]
        det = [r for r in rs if r["detected"]]
        per[c] = dict(n=len(rs), detected=len(det), detected_before_onset=sum(r["trigger"] < r["tc"] for r in det),
                      attributed=sum(r["logit"] is not None for r in det),
                      called_body=sum(call(r) == "body" for r in det), called_world=sum(call(r) == "world" for r in det),
                      correct=int(sum(correct(r) for r in rs)), harmful=int(sum(harmful(r) for r in rs)),
                      falls=sum(r["fell_any"] for r in rs), median_delay_s_all=median_delay(rs),
                      median_delay_s_detected=float(np.median([(r["trigger"] - r["tc"]) * G.DT for r in det]))
                      if det else None)
    chg = [r for r in rows if r["cond"] in CHANGES]
    nh = [r for r in rows if r["cond"] == "healthy"]
    ok = np.array([correct(r) for r in chg])
    fb = np.array([call(r) == "body" for r in nh])
    da = [r for r in chg if r["detected"] and r["logit"] is not None]
    clf_ok = [(call(r) == "body") == (r["cond"] in BODYC) for r in da]
    pos = [r["logit"] for r in da if r["cond"] in BODYC]
    neg = [r["logit"] for r in da if r["cond"] not in BODYC]
    det_of = lambda cs: float(np.mean([r["detected"] for r in chg if r["cond"] in cs]))
    out = dict(condition=name, accuracy_end_to_end=float(ok.mean()), correct=int(ok.sum()), total=len(chg),
               accuracy_ci95=boot_ci(ok), harmful_changes=int(sum(harmful(r) for r in chg)),
               normal_triggered=int(sum(r["detected"] for r in nh)), normal_n=len(nh),
               normal_triggered_per60s=float(np.mean([r["detected"] for r in nh]) * 60 / span_s(nh)) if nh else None,
               normal_called_body=int(fb.sum()), normal_called_body_ci95=boot_ci(fb),
               detect_sudden_body=det_of(["weak", "damp"]), detect_gradual_body=det_of(["weak_g", "damp_g"]),
               detect_lasting_world=det_of(LASTW), detect_push=det_of([PUSH]),
               median_delay_gradual_body_s=median_delay([r for r in chg if r["cond"] in ("weak_g", "damp_g")]),
               classifier_on_detected=float(np.mean(clf_ok)) if clf_ok else None, classifier_n=len(clf_ok),
               auroc_detected=G.auroc(pos, neg) if pos and neg else None, per_condition=per)
    print(f"  {name}: end-to-end {ok.sum()}/{len(chg)} = {ok.mean():.3f} CI {out['accuracy_ci95']}; normal walks "
          f"triggered {out['normal_triggered']}/{len(nh)}, called body {fb.sum()}/{len(nh)}; detection sudden body "
          f"{out['detect_sudden_body']:.3f}, gradual body {out['detect_gradual_body']:.3f}, lasting world "
          f"{out['detect_lasting_world']:.3f}, push {out['detect_push']:.3f}; median delay gradual body "
          f"{out['median_delay_gradual_body_s']} s; harmful {out['harmful_changes']}; classifier on detected "
          f"{out['classifier_on_detected']}", flush=True)
    return out


# ------------------------------------------------------------------ steps
def step_train():
    t0 = time.time()
    inv, fwd = G.models()
    cspecs = specs_of("cal", ["healthy"], N_CAL)
    crec = simulate(cspecs)
    ok = ~crec["fell"]
    S, S2, A = crec["s"][ok], crec["s2"][ok], crec["a"][ok]
    sub = np.arange(len(S)) % 40 == 0
    checks = dict(inverse=B.assert_same_space(inv(np.concatenate([S, S2], 1)[sub]), A[sub], "Rung 17 inverse MLP"),
                  forward=B.assert_same_space(fwd(np.concatenate([S, A], 1)[sub]), (S2 - S)[sub],
                                              "Rung 17 forward MLP"))
    dd = np.concatenate([crec["s"][i, H_STEPS:] - crec["s"][i, :-H_STEPS] for i in range(len(cspecs))])
    scale = (dd.std(0) + 1e-6)
    print(f"  cal: {len(cspecs)} normal walks, falls {int(crec['fell'][:, -1].sum())}, {time.time() - t0:.0f} s",
          flush=True)
    tspecs = specs_of("tune", SUDDEN) + specs_of("tune_g", GRAD)
    trec = simulate(tspecs)
    print(f"  tune: {len(tspecs)} change episodes, falls {int(trec['fell'][:, -1].sum())}, {time.time() - t0:.0f} s",
          flush=True)
    target = np.array([sp["cond"] in BODYC + LASTW for sp in tspecs])
    rate, det, detail = {}, {}, {}
    for nz, sc in NOISE.items():
        ec = errors(R18.add_noise(crec, cspecs, sc), fwd, scale)
        et = errors(R18.add_noise(trec, tspecs, sc), fwd, scale)
        for d in D_GRID:
            Sc, St = cusum(ec, d), cusum(et, d)
            for h in H_GRID:
                tc_, tt_ = first_cross(Sc, cspecs, h), first_cross(St, tspecs, h)
                key = (d, h)
                rate.setdefault(key, {})[nz] = float(np.mean(tc_ >= 0) * 60 / span_s(cspecs))
                det.setdefault(key, {})[nz] = float(np.mean(tt_[target] >= 0))
                detail.setdefault(key, {})[nz] = {c: float(np.mean(tt_[[sp["cond"] == c for sp in tspecs]] >= 0))
                                                  for c in CHANGES}
        print(f"  noise {nz} scored, {time.time() - t0:.0f} s", flush=True)
    ok_keys = [k for k in rate if rate[k]["realistic"] <= RATE_CAP]
    best = max(ok_keys, key=lambda k: (det[k]["realistic"], k[1], -k[0])) if ok_keys else None
    grid = [dict(d=k[0], h=k[1], normal_triggers_per60s=rate[k], detect_body_lastworld=det[k],
                 detect_by_change=detail[k], eligible=k in ok_keys) for k in rate]
    out = dict(scale=scale.tolist(), checks=checks, grid=grid, cal_span_s=span_s(cspecs),
               chosen=None if best is None else dict(d=best[0], h=best[1], normal_triggers_per60s=rate[best],
                                                     detect_body_lastworld=det[best], detect_by_change=detail[best]))
    save("train_gate.json", out)
    if best is None:
        print("  NO (d, h) keeps 1x normal-walk triggers <= 5% per 60 s", flush=True)
    else:
        print(f"  chosen d {best[0]}, h {best[1]}: normal triggers per 60 s {rate[best]}; detection of body + "
              f"lasting world {det[best]}; 1x by change {detail[best]['realistic']}", flush=True)


def chosen():
    c = load("train_gate.json")
    assert c["chosen"] is not None, "no eligible gate setting"
    return c["chosen"], np.array(c["scale"])


def gate(rec, specs, nz):
    ch, scale = chosen()
    nrec = R18.add_noise(rec, specs, NOISE[nz])
    S = cusum(errors(nrec, G.models()[1], scale), ch["d"])
    return nrec, first_cross(S, specs, ch["h"])


def step_gatecheck():
    specs = specs_of("test", CONDS)
    t0 = time.time()
    rec = simulate(specs)
    np.savez(os.path.join(G.OUT, f"{TAG}_flat_rec.npz"), **rec)
    print(f"  flat rollouts: {len(specs)} episodes, {time.time() - t0:.0f} s (saved)", flush=True)
    _, trig = gate(rec, specs, "realistic")
    by = {c: dict(n=sum(sp["cond"] == c for sp in specs),
                  detected=int(sum(t >= 0 for t, sp in zip(trig, specs) if sp["cond"] == c))) for c in CONDS}
    body = sum(by[c]["detected"] for c in BODYC) / sum(by[c]["n"] for c in BODYC)
    out = dict(by_cond=by, normal_triggered=by["healthy"]["detected"] / by["healthy"]["n"], body_detection=body,
               triggers=[int(t) for t in trig])
    save("gatecheck.json", out)
    print(f"  gatecheck 1x: normal walks triggered {by['healthy']['detected']}/{by['healthy']['n']}, sudden + gradual "
          f"body changes detected {body:.3f}; by change {by}", flush=True)


def score_all(rec, specs, nz, name, fname):
    nrec, trig = gate(rec, specs, nz)
    rows = attribute(nrec, specs, trig, G.models())
    save(f"rows_{fname}.json", rows)
    save(f"summary_{fname}.json", summarize(rows, name))


def step_flat():
    specs = specs_of("test", CONDS)
    rec = dict(np.load(os.path.join(G.OUT, f"{TAG}_flat_rec.npz")))
    assert len(rec["s"]) == len(specs)
    for nz in ["realistic", "none", "low", "high"]:
        score_all(rec, specs, nz, f"flat, noise {nz}" + ("" if nz == "realistic" else " (exploratory)"), f"flat_{nz}")


def step_combined():
    specs = specs_of("test", CONDS)
    rec = simulate(specs, terrain=True)
    score_all(rec, specs, "realistic", "mild terrain + 1x noise (exploratory)", "mild_realistic")


def step_report():
    out = {}
    for f in sorted(os.listdir(RES)):
        if f.startswith("summary_") or f == "gatecheck.json":
            v = load(f)
            v.pop("triggers", None)
            out[f[:-5]] = v
    out["train_gate_chosen"] = load("train_gate.json")["chosen"]
    save("summary.json", out)


if __name__ == "__main__":
    dict(train=step_train, gatecheck=step_gatecheck, flat=step_flat, combined=step_combined,
         report=step_report)[sys.argv[1]]()

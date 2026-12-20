"""Rung 18b: noise-robust body-vs-world attribution on the G1, gated by a change detector. SIMULATION ONLY.
See PREREG.md. Reuses the Rung 17 run-2 policy and self-models (/workspace/g1_out, never refit), Rung 17's change
code and features, and Rung 18's sensor-noise and terrain code. New in 18b:
  * D0 gate: Rung 12's command-gain detector (gain-inverse MLP, 1 s window, z against nominal, max over actuator
    groups, persistence = min over the last p steps) ported to the G1. Only its gain MLP is new (fit on healthy
    training walks); its threshold and persistence are set on training seeds only.
  * Mixed-noise logistic: refit on TRAINING episodes at noise 0x, 0.5x, 1x, 2x (equal shares).
  * Two window lengths for the attribution features: 5 s (Rung 17) and 10 s.
The turn after the change is moved from tc + 6 s to tc + 11 s in every 18b episode so the 10 s window fits.

    python g18b.py train        # training seeds only: gain MLP, z stats, refs, gate threshold + persistence, logistics
    python g18b.py detcheck     # step 1: test normal walks, flat, all noise levels -> gate pass rates (stop rule)
    python g18b.py flat         # step 2: test episodes, flat, all noise levels, both windows
    python g18b.py combined     # step 3 (exploratory): same test seeds, mild terrain, 1x noise, both windows
    python g18b.py report
"""
import json, os, pickle, sys, time, warnings
import numpy as np

warnings.filterwarnings("ignore", message="All-NaN slice")
warnings.filterwarnings("ignore", message="Mean of empty slice")

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("RES_NAME", "results_run2")
sys.path.insert(0, os.path.join(HERE, "..", "rung17_g1"))
sys.path.insert(0, os.path.join(HERE, "..", "rung18_g1_robust"))
import g1_17 as G  # noqa: E402
import g18 as R18  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

# ------------------------------------------------------------------ episode timing (turn moved so 10 s fits)
G.B1 = 550                                            # step test / turn at tc + 11 s (Rung 17/18: tc + 6 s)
G.T = int(round(G.TC_S[1] / G.DT)) + G.B1 + G.MOVE_CAP + G.WIN + 2
WIN_S, WIN_L = G.WIN, 2 * G.WIN                       # 5 s and 10 s attribution windows, both start at tc + 1 s
DET_SPAN = 300                                        # gate looks at [tc, tc + 6 s)

RES = os.path.join(HERE, "results" if G.FULL else "results_smoke")
os.makedirs(RES, exist_ok=True)
TAG = "r18b" if G.FULL else "r18b_smoke"
# New seed blocks (never used in Rungs 17 or 18). Training: det (gain MLP) reuses Rung 17's det seeds and tune
# reuses Rung 17's tune seeds (both are training seeds there too); cal is new.
G.SEED_BASE.update(r18b_cal=1860000, r18b_test=1870000)
if not G.FULL:
    G.SEED_BASE.update(r18b_cal=1880000, r18b_test=1885000)
CHANGES = R18.CHANGES
STRENGTH = R18.STRENGTH
NOISE = R18.NOISE_LEVELS                              # none 0, low 0.5, realistic 1, high 2
N_CAL = 128 if G.FULL else 8
W_D0 = 50                                             # D0 window: 1 s
P_GRID = (12, 25, 50, 100)                            # persistence candidates: 0.25, 0.5, 1, 2 s
GATE_Q = 0.95                                         # threshold = max over noise levels of this quantile (training)
FLOOR = 1e-3                                          # Rung 12's gain floor
BOOT = 10000 if G.FULL else 200


# ------------------------------------------------------------------ rollout: Rung 18's, plus the policy mean
def make_rollout_b(terrain):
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
            feet = d.site_xpos[feet_sites, :2]
            feet_in = in_patch(feet, pc, u) & on
            torso_in = in_patch(xy, pc, u) & on
            g = jnp.where(on, ev["kp"], 1.0)
            gain = mh.actuator_gainprm.at[:, 0].multiply(g)
            bias = mh.actuator_biasprm.at[:, 1].multiply(g)
            damp = mh.dof_damping * jnp.where(on, ev["damp"], 1.0)
            local, glob = ev["fmode"] == 1, ev["fmode"] == 2
            one_ft = (ev["fmode"] == 3) & (jnp.arange(2) == ev["fleg"])
            fm = jnp.where(glob & on, ev["fric"], jnp.where((local | one_ft) & feet_in, ev["fric"], 1.0))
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
            rec = dict(s=G.proprio(d), s2=G.proprio(d2), a=a, base=base, contact=contact,
                       foot_v=(d2.site_xpos[feet_sites, :2] - feet) / G.DT, xy=xy, fell=fell, hd=hd,
                       torso_in=torso_in, feet_in=feet_in)
            return dict(st=st2, k=k, pm=pm, pc=pc, u=u, hd=hd, fallen=fell), rec

        return jax.lax.scan(step, c0, jnp.arange(G.T))[1]

    return jax.jit(jax.vmap(one))


def simulate(specs, terrain=False, strength=None):
    E = R18.setup_terrain() if terrain else G.setup()
    key = "roll_b_terrain" if terrain else "roll_b"
    if key not in E:
        E[key] = make_rollout_b(terrain)
    batch = G.BATCH
    padded = specs + [specs[-1]] * ((-len(specs)) % batch)
    ev = G.ev_arrays(padded, True, STRENGTH if strength is None else strength)
    keys = jnp.stack([jax.random.PRNGKey(sp["seed"]) for sp in padded])
    out = []
    for b in range(0, len(padded), batch):
        sl = slice(b, b + batch)
        evb = {k: v[sl] for k, v in ev.items()}
        if terrain:
            evb["hf"] = jnp.asarray(np.stack([R18.terrain_heights(sp["seed"]) for sp in padded[sl]]))
        out.append(jax.tree_util.tree_map(np.asarray, E[key](keys[sl], evb)))
    return {k: np.concatenate([o[k] for o in out])[:len(specs)] for k in out[0]}


# ------------------------------------------------------------------ normalization check (the Rung 10/15 bug)
def assert_same_space(pred, y, tag):
    """Fails if a model's predictions are not in the units of its targets (e.g. normalized outputs compared with raw
    targets, the bug found in rung10/signals.apply_mlp callers)."""
    pred, y = pred.reshape(-1, pred.shape[-1]), y.reshape(-1, y.shape[-1])
    ys = y.std(0) + 1e-9
    off = float(np.median(np.abs(pred.mean(0) - y.mean(0)) / ys))
    ratio = float(np.median((pred.std(0) + 1e-12) / ys))
    r2 = float(1 - ((pred - y) ** 2).sum() / ((y - y.mean(0)) ** 2).sum())
    ok = off < 0.5 and ratio < 3.0
    print(f"  same-space check {tag}: median |mean offset|/sd {off:.3f}, median sd ratio {ratio:.3f}, R2 {r2:.3f} "
          f"-> {'OK' if ok else 'MISMATCH'}", flush=True)
    assert ok, f"normalization mismatch in {tag}: offset {off}, sd ratio {ratio}"
    return dict(offset=off, sd_ratio=ratio, r2=r2)


def mlp_raw(m):
    """x (raw) -> y (raw): normalize the input with the model's stats, un-normalize the output. Same as g1_17.mlp_np."""
    import signals as S10
    nm = m["norm"]
    return lambda X: S10.apply_mlp(m, X) * nm["ys"] + nm["ym"]


# ------------------------------------------------------------------ D0 gate (Rung 12 recipe on the G1)
def groups():
    E = G.setup()
    legs = E["legs"]
    rest = [a for a in range(E["env"].mj_model.nu) if a not in legs[0] + legs[1]]
    return [legs[0], legs[1], rest]


def d0_logs(rec, gain_f):
    """Per step and actuator group: log g over the trailing W_D0 steps, g = sum(r_hat . r) / sum(r^2),
    r = executed action - policy mean, r_hat = gain MLP([s, base, s_next]). Steps after a fall contribute 0."""
    s, s2, a, b = rec["s"], rec["s2"], rec["a"], rec["base"]
    n, T, _ = s.shape
    r = a - b
    rh = gain_f(np.concatenate([s, b, s2], -1))
    valid = ~rec["fell"]
    num = np.stack([(rh[..., g] * r[..., g]).sum(-1) for g in groups()], -1) * valid[..., None]
    den = np.stack([(r[..., g] ** 2).sum(-1) for g in groups()], -1) * valid[..., None]
    cs = lambda x: np.concatenate([np.zeros((n, 1, x.shape[-1])), np.cumsum(x, 1)], 1)
    cn, cd = cs(num), cs(den)
    lg = np.full((n, T, num.shape[-1]), np.nan)
    lg[:, W_D0 - 1:] = np.log(np.clip((cn[:, W_D0:] - cn[:, :-W_D0]) / np.maximum(cd[:, W_D0:] - cd[:, :-W_D0], 1e-12),
                                      FLOOR, None))
    return lg


def gate_peaks(lg, specs, zs, p):
    """Peak over the detection span [tc, tc + DET_SPAN) of S_t = min over the last p steps of max_g |z_g|."""
    z = np.nanmax(np.abs((lg - np.array(zs["m"])) / np.array(zs["s"])), -1)
    z = np.nan_to_num(z, nan=0.0, posinf=1e6)
    out = []
    for i, sp in enumerate(specs):
        t0, t1 = sp["tc"], min(sp["tc"] + DET_SPAN, z.shape[1])
        S = np.array([z[i, t - p + 1:t + 1].min() for t in range(t0, t1)])
        out.append(float(S.max()) if len(S) else 0.0)
    return np.array(out)


# ------------------------------------------------------------------ attribution windows (5 s and 10 s)
def windows(rec, specs, mods):
    out = []
    for i, sp in enumerate(specs):
        tc = sp["tc"]
        tb, ts = tc + G.B0, tc + G.B1
        G.WIN = WIN_S
        bs = G.window_stats(rec, i, tb, mods)
        G.WIN = WIN_L
        bl = G.window_stats(rec, i, tb, mods)
        G.WIN = WIN_S
        after = None
        if bs is not None:
            xy, h = rec["xy"][i], rec["hd"][i, ts]
            hdv = np.array([np.cos(h), np.sin(h)])
            prog = (xy[ts:ts + G.MOVE_CAP + 1] - xy[ts]) @ hdv
            hit = np.flatnonzero(prog >= G.STEP_DIST)
            if len(hit) and not rec["fell"][i, ts: ts + hit[0] + 1].any():
                after = G.window_stats(rec, i, ts + int(hit[0]), mods)
        out.append(dict(short=bs, long=bl, after=after, fell_any=bool(rec["fell"][i].any())))
    return out


def feats(w, refs):
    """Rung 17's six features. Short: 5 s before-window. Long: slip, share, asym, acc_persist, acc_consist from the
    10 s before-window (its own healthy reference); 'step' is the same 5 s-vs-after feature in both."""
    fs = G.features(dict(before=w["short"], after=w["after"]), refs["short"])
    fl = G.features(dict(before=w["long"], after=w["after"]), refs["long"]) if w["long"] is not None else None
    if fl is not None:
        if fs is None:
            fl = None
        else:
            fl["step"], fl["step_missing"] = fs["step"], fs["step_missing"]
    return dict(short=fs, long=fl)


def refs_from(wins):
    return dict(short=G.healthy_reference([dict(before=w["short"]) for w in wins]),
                long=G.healthy_reference([dict(before=w["long"]) for w in wins]))


# ------------------------------------------------------------------ helpers
def save(name, obj):
    json.dump(obj, open(os.path.join(RES, name), "w"), indent=1)


def load(name):
    return json.load(open(os.path.join(RES, name)))


def specs_of(split, conds):
    return [G.spec(split, c, i) for c in conds for i in range(G.N if split != "r18b_cal" else N_CAL)]


def models_checked():
    return G.models()


def logit_of(lg, f):
    if f is None or not np.all(np.isfinite([f[k] for k in G.FEATURES])):
        return None
    return float(G.apply_logistic(lg, np.array([[f[k] for k in G.FEATURES]]))[0])


def boot_ci(x):
    x = np.asarray(x, float)
    r = np.random.default_rng(18)
    m = x[r.integers(0, len(x), (BOOT, len(x)))].mean(1)
    return [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


# ------------------------------------------------------------------ steps
def step_train():
    """Training seeds only. Nothing here touches r18b_test seeds."""
    import signals as S10
    if not G.FULL:
        S10.EPOCHS = 2
    t0 = time.time()
    # 1) gain MLP on Rung 17's det seeds (healthy walks, clean sensors), as Rung 12 fit D0's model on nominal walking
    dspecs = [dict(seed=G.SEED_BASE["det"] + i, cond="healthy", i=i, tc=G.T + 10, leg=0, fang=0.0)
              for i in range(G.N_DET)]
    for sp in dspecs:
        sp["tc"] = int(np.random.default_rng(sp["seed"]).integers(100, 300))
    drec = simulate(dspecs, strength={})
    ok = ~drec["fell"]
    S, S2, A, B = drec["s"][ok], drec["s2"][ok], drec["a"][ok], drec["base"][ok]
    print(f"  det rollouts: {len(dspecs)} episodes, {ok.sum()} transitions, {time.time() - t0:.0f} s", flush=True)
    hold = np.arange(len(S)) % 10 == 0
    gain_m = S10.fit_mlp(np.concatenate([S, B, S2], 1)[~hold], (A - B)[~hold], 0, "gain")
    pickle.dump(gain_m, open(os.path.join(G.OUT, f"{TAG}_gain.pkl"), "wb"))
    gain_f = mlp_raw(gain_m)
    checks = dict(gain=assert_same_space(gain_f(np.concatenate([S, B, S2], 1)[hold]), (A - B)[hold], "D0 gain MLP"))
    inv, fwd = G.models()                                # Rung 17 run-2 self-models (frozen)
    checks["inverse"] = assert_same_space(inv(np.concatenate([S, S2], 1)[hold]), A[hold], "Rung 17 inverse MLP")
    checks["forward"] = assert_same_space(fwd(np.concatenate([S, A], 1)[hold]), (S2 - S)[hold], "Rung 17 forward MLP")
    # 2) calibration normal walks (new training seeds): z stats (clean), healthy references (clean), gate peaks
    cspecs = specs_of("r18b_cal", ["healthy"])
    crec = simulate(cspecs)
    lg0 = d0_logs(crec, gain_f)
    L = np.concatenate([lg0[i, 100: sp["tc"] + DET_SPAN][~crec["fell"][i, 100: sp["tc"] + DET_SPAN]]
                        for i, sp in enumerate(cspecs)])
    zs = dict(m=np.nanmean(L, 0).tolist(), s=(np.nanstd(L, 0) + 1e-9).tolist())
    refs = refs_from(windows(crec, cspecs, (inv, fwd)))
    cal_peaks = {nz: {p: gate_peaks(d0_logs(R18.add_noise(crec, cspecs, sc), gain_f), cspecs, zs, p)
                      for p in P_GRID} for nz, sc in NOISE.items()}
    th = {p: float(max(np.quantile(cal_peaks[nz][p], GATE_Q) for nz in NOISE)) for p in P_GRID}
    print(f"  cal: {len(cspecs)} normal walks, falls {int(crec['fell'][:, -1].sum())}; thresholds {th}", flush=True)
    # 3) tune episodes (Rung 17 tuning seeds): persistence choice and the mixed-noise logistics
    tspecs = specs_of("tune", ["healthy"] + CHANGES)
    trec = simulate(tspecs)
    det_rate, rows = {p: [] for p in P_GRID}, {"short": [], "long": []}
    for nz, sc in NOISE.items():
        nrec = R18.add_noise(trec, tspecs, sc)
        lg = d0_logs(nrec, gain_f)
        chg = [i for i, sp in enumerate(tspecs) if sp["cond"] in CHANGES]
        if nz != "high":
            for p in P_GRID:
                det_rate[p].append(float(np.mean(gate_peaks(lg[chg], [tspecs[i] for i in chg], zs, p) >= th[p])))
        for sp, w in zip(tspecs, windows(nrec, tspecs, (inv, fwd))):
            f = feats(w, refs)
            for k in rows:
                if sp["cond"] in CHANGES and f[k] is not None and np.all(np.isfinite([f[k][q] for q in G.FEATURES])):
                    rows[k].append([f[k][q] for q in G.FEATURES] + [sp["cond"] in G.BODYC, NOISE[nz]])
    p_star = max(P_GRID, key=lambda p: (np.mean(det_rate[p]), -p))
    lgs = {}
    for k, R in rows.items():
        R = np.array(R, float)
        lgs[k] = G.fit_logistic(R[:, :6], R[:, 6].astype(int))
        pr = G.apply_logistic(lgs[k], R[:, :6])
        print(f"  logistic {k}: {len(R)} training rows (noise shares "
              f"{dict(zip(*np.unique(R[:, 7], return_counts=True)))}), train AUROC "
              f"{G.auroc(pr[R[:, 6] == 1], pr[R[:, 6] == 0]):.3f}", flush=True)
    gate = dict(p=int(p_star), th=th[p_star], w=W_D0, q=GATE_Q, zstats=zs, groups=groups(),
                train_detection_by_p={str(p): det_rate[p] for p in P_GRID}, thresholds_by_p={str(p): th[p] for p in P_GRID},
                cal_pass_by_noise={nz: float(np.mean(cal_peaks[nz][p_star] >= th[p_star])) for nz in NOISE})
    save("gate.json", gate)
    save("refs.json", refs)
    save("logistic_mixed.json", lgs)
    save("same_space_checks.json", checks)
    print(f"  gate: persistence {p_star} steps, threshold {th[p_star]:.3f}; training pass rates on normal walks "
          f"{gate['cal_pass_by_noise']}; training detection (0x, 0.5x, 1x) {det_rate[p_star]}; {time.time() - t0:.0f} s",
          flush=True)


def trained():
    gain_f = mlp_raw(pickle.load(open(os.path.join(G.OUT, f"{TAG}_gain.pkl"), "rb")))
    return gain_f, load("gate.json"), load("refs.json"), load("logistic_mixed.json")


def score(rec, specs, nz, cond_name):
    gain_f, gate, refs, lgs = trained()
    nrec = R18.add_noise(rec, specs, NOISE[nz])
    peaks = gate_peaks(d0_logs(nrec, gain_f), specs, gate["zstats"], gate["p"])
    wins = windows(nrec, specs, G.models())
    rows = []
    for sp, pk, w in zip(specs, peaks, wins):
        f = feats(w, refs)
        r = dict(seed=sp["seed"], cond=sp["cond"], i=sp["i"], leg=sp["leg"], tc=sp["tc"], peak=float(pk),
                 detected=bool(pk >= gate["th"]), fell_any=w["fell_any"])
        for k in ("short", "long"):
            r[f"logit_{k}"] = logit_of(lgs[k], f[k])
            r[f"feat_{k}"] = None if f[k] is None else {q: f[k][q] for q in G.FEATURES}
        rows.append(r)
    return rows


def summarize(rows, name):
    out = dict(condition=name)
    for k in ("short", "long"):
        lk = f"logit_{k}"
        per = {}
        for c in ["healthy"] + CHANGES:
            rs = [r for r in rows if r["cond"] == c]
            body = c in G.BODYC
            det = [r for r in rs if r["detected"]]
            called = [r for r in det if r[lk] is not None]
            ok = [(r["detected"] and r[lk] is not None and (r[lk] > 0) == body) for r in rs]
            per[c] = dict(n=len(rs), detected=len(det), attributed=len(called), falls=sum(r["fell_any"] for r in rs),
                          called_body=sum(r[lk] > 0 for r in called),
                          correct_end_to_end=None if c == "healthy" else int(sum(ok)),
                          correct_ungated=None if c == "healthy" else
                          int(sum(r[lk] is not None and (r[lk] > 0) == body for r in rs)),
                          usable_ungated=sum(r[lk] is not None for r in rs))
        chg = [r for r in rows if r["cond"] in CHANGES]
        ok = np.array([r["detected"] and r[lk] is not None and (r[lk] > 0) == (r["cond"] in G.BODYC) for r in chg])
        nh = [r for r in rows if r["cond"] == "healthy"]
        fb = np.array([r["detected"] and r[lk] is not None and r[lk] > 0 for r in nh])
        use = [r for r in chg if r[lk] is not None]
        pos = [r[lk] for r in use if r["cond"] in G.BODYC]
        neg = [r[lk] for r in use if r["cond"] in G.WORLDC]
        out[k] = dict(accuracy_end_to_end=float(ok.mean()), correct=int(ok.sum()), total=len(chg),
                      accuracy_ci95=boot_ci(ok),
                      normal_called_body=int(fb.sum()), normal_n=len(nh), normal_called_body_rate=float(fb.mean()),
                      normal_called_body_ci95=boot_ci(fb),
                      gate_pass_normal=float(np.mean([r["detected"] for r in nh])),
                      gate_detect_changes=float(np.mean([r["detected"] for r in chg])),
                      accuracy_ungated=float(np.mean([r[lk] is not None and (r[lk] > 0) == (r["cond"] in G.BODYC)
                                                      for r in chg])),
                      auroc_ungated=G.auroc(pos, neg) if pos and neg else None, per_condition=per)
        print(f"  {name} [{k}]: end-to-end {ok.sum()}/{len(chg)} = {ok.mean():.3f} CI {out[k]['accuracy_ci95']}, "
              f"normal walks called body {fb.sum()}/{len(nh)}, gate passes {out[k]['gate_pass_normal']:.3f} of normal "
              f"walks and detects {out[k]['gate_detect_changes']:.3f} of changes, AUROC {out[k]['auroc_ungated']}",
              flush=True)
    return out


def step_detcheck():
    """Step 1: simulate ALL flat test episodes once (saved, so step 2 scores the very same rollouts), but score only
    the gate on the normal walks."""
    specs = specs_of("r18b_test", ["healthy"] + CHANGES)
    gain_f, gate, _, _ = trained()
    t0 = time.time()
    rec = simulate(specs)
    np.savez_compressed(os.path.join(G.OUT, f"{TAG}_flat_rec.npz"), **rec)
    print(f"  flat rollouts: {len(specs)} episodes, {time.time() - t0:.0f} s (saved)", flush=True)
    h = [i for i, sp in enumerate(specs) if sp["cond"] == "healthy"]
    hs, hrec = [specs[i] for i in h], {k: v[h] for k, v in rec.items()}
    out = {}
    for nz, sc in NOISE.items():
        pk = gate_peaks(d0_logs(R18.add_noise(hrec, hs, sc), gain_f), hs, gate["zstats"], gate["p"])
        out[nz] = dict(n=len(hs), passed=int((pk >= gate["th"]).sum()), pass_rate=float(np.mean(pk >= gate["th"])),
                       falls=int(hrec["fell"][:, -1].sum()), peaks=pk.tolist())
        print(f"  detcheck {nz}: gate passes {out[nz]['passed']}/{len(hs)} normal walks", flush=True)
    save("detcheck.json", out)


def step_flat():
    specs = specs_of("r18b_test", ["healthy"] + CHANGES)
    rec = dict(np.load(os.path.join(G.OUT, f"{TAG}_flat_rec.npz")))
    assert len(rec["s"]) == len(specs)
    for nz in NOISE:
        rows = score(rec, specs, nz, nz)
        save(f"rows_flat_{nz}.json", rows)
        save(f"summary_flat_{nz}.json", summarize(rows, f"flat, noise {nz}"))


def step_combined():
    specs = specs_of("r18b_test", ["healthy"] + CHANGES)
    rec = simulate(specs, terrain=True)
    rows = score(rec, specs, "realistic", "mild+realistic")
    save("rows_mild_realistic.json", rows)
    save("summary_mild_realistic.json", summarize(rows, "mild terrain + 1x noise (exploratory)"))


def step_report():
    out = {}
    for f in sorted(os.listdir(RES)):
        if f.startswith("summary_") or f in ("detcheck.json", "gate.json"):
            out[f[:-5]] = load(f)
    for v in out.values():
        if isinstance(v, dict):
            for nz in list(v):
                if isinstance(v[nz], dict):
                    v[nz].pop("peaks", None)
    save("summary.json", out)


if __name__ == "__main__":
    dict(train=step_train, detcheck=step_detcheck, flat=step_flat, combined=step_combined,
         report=step_report)[sys.argv[1]]()

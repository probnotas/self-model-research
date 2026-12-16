"""Rung 17: Rung 16's body-vs-world attribution, ported to the Unitree G1 humanoid (MuJoCo Playground 0.2.0
G1JoystickFlatTerrain, MJX/JAX backend). SIMULATION ONLY, never hardware. See PREREG_17.md.

    python g1_17.py detectors     # healthy rollouts -> inverse + forward self-models (results/detectors.pkl)
    python g1_17.py strengths     # tuning seeds: match change sizes to the weak anchor (results/strengths.json)
    python g1_17.py tune          # tuning seeds: features + logistic fit (results/logistic.json)
    python g1_17.py heldout       # HELD-OUT seeds, only after PREREG_17.md + strengths + logistic are committed
    python g1_17.py analyze       # held-out AUROC, accuracy, per-condition table (results/analysis.json)
"""
import functools, json, os, pickle, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "rung10"))
OUT = os.environ.get("OUT", "/workspace/g1_out")
RES = os.path.join(HERE, os.environ.get("RES_NAME") or ("results" if os.environ.get("SCALE", "full") == "full" else "results_smoke"))
os.makedirs(RES, exist_ok=True)
FULL = os.environ.get("SCALE", "full") == "full"

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
jax.config.update("jax_compilation_cache_dir", os.path.join(OUT, "jax_cache"))     # reuse compiles across phases
jax.config.update("jax_persistent_cache_min_compile_time_secs", 5.0)

NAME = "G1JoystickFlatTerrain"
DT = 0.02
CONDS = ["healthy", "weak", "damp", "fric_local", "fric_global", "force_local"]
BODYC, WORLDC = ["weak", "damp"], ["fric_local", "fric_global", "force_local"]
SEED_BASE = dict(det=1700000, tune=1710000, heldout=1720000, onefoot=1730000)    # + 1000 x condition index + i
N = 30 if FULL else 3
N_DET = 128 if FULL else 4
VX = 0.8                                     # forward command (m/s)
PATCH_R = 1.0                                # corridor half-width and start margin (m)
STEP_DIST, MOVE_CAP = 2.0, 300               # after the turn: advance 2 m along the new heading, give up after 6 s
TC_S = (4.0, 6.0)
PRE, WIN = 50, 250                           # walking line from the 1 s before onset; windows of 5 s
B0, B1 = 50, 300                             # before window = [tc + 1 s, tc + 6 s); step test at tc + 6 s
T = int(round(TC_S[1] / DT)) + B1 + MOVE_CAP + WIN + 2
TURN = np.pi / 2
ACTION_NOISE = 0.05
BOOT = 10000 if FULL else 200
GRID = dict(weak=[0.7, 0.5, 0.35, 0.25], damp=[2, 4, 8, 16, 32], fric_local=[0.7, 0.5, 0.35, 0.25],
            fric_global=[0.7, 0.5, 0.35, 0.25], force_local=[0.05, 0.1, 0.2, 0.3])
WEAK_ANCHOR = 0.7                            # kp x0.7 on one leg (amended from x0.5, see PREREG_17.md)
FALL_CAP = 0.3


ONE_STRENGTHS = [0.25, 0.1, 0.5]             # follow-up: one-foot slippery patch; 0.25 (= fric_local) is primary


def seed_of(split, cond, i):
    return SEED_BASE[split] + 1000 * (CONDS + ["fric_one"]).index(cond) + i


def spec(split, cond, i):
    seed = seed_of(split, cond, i)
    r = np.random.default_rng(seed)
    return dict(seed=seed, cond=cond, i=i, tc=int(round(r.uniform(*TC_S) / DT)), leg=int(r.integers(0, 2)),
                fang=float(r.uniform(0, 2 * np.pi)))


# ------------------------------------------------------------------ env and policy
_E = {}


def setup():
    if _E:
        return _E
    from brax.training.acme import running_statistics
    from brax.training.agents.ppo import networks as ppo_networks
    from mujoco_playground import registry
    from mujoco_playground.config import locomotion_params
    cfg = registry.get_default_config(NAME)
    cfg.impl = "jax"
    cfg.push_config.enable = False
    cfg.noise_config.level = 0.0
    env = registry.load(NAME, config=cfg)
    nf = locomotion_params.brax_ppo_config(NAME).network_factory
    nets = ppo_networks.make_ppo_networks(env.observation_size, env.action_size,
                                          preprocess_observations_fn=running_statistics.normalize,
                                          policy_hidden_layer_sizes=nf.policy_hidden_layer_sizes,
                                          value_hidden_layer_sizes=nf.value_hidden_layer_sizes,
                                          policy_obs_key=nf.policy_obs_key, value_obs_key=nf.value_obs_key)
    if os.environ.get("FAKE_POLICY") == "1":            # smoke test of the pipeline only: zero actions
        infer = lambda o, k: (jnp.zeros(env.action_size), None)
    else:
        params = pickle.load(open(os.path.join(OUT, "g1_walk_params.pkl"), "rb"))
        infer = ppo_networks.make_inference_fn(nets)(params, deterministic=True)
    mj = env.mj_model
    import mujoco
    names = [mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_ACTUATOR, a) for a in range(mj.nu)]
    legs = [[a for a, n in enumerate(names) if n.startswith(f"{s}_") and any(k in n for k in ("hip", "knee", "ankle"))]
            for s in ("left", "right")]
    assert len(legs[0]) == 6 and len(legs[1]) == 6, legs
    trn, dofadr = mj.actuator_trnid[:, 0], mj.jnt_dofadr
    pair_names = [mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_PAIR, p) for p in range(mj.npair)]
    foot_pairs = [pair_names.index("left_foot_floor"), pair_names.index("right_foot_floor")]
    _E.update(env=env, pol=lambda o: infer(o, jax.random.PRNGKey(0))[0], legs=legs, foot_pairs=foot_pairs,
              leg_dofs=[[int(dofadr[trn[a]]) for a in g] for g in legs],
              W=float(mj.body_mass.sum()) * 9.81, pelvis=1)
    return _E


def quat_rot_inv(q, v):
    """Rotate world vector v into the frame of unit quaternion q (w, x, y, z)."""
    w, x, y, z = q
    R = jnp.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                   [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                   [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return R.T @ v


def yaw_of(q):
    w, x, y, z = q
    return jnp.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def proprio(d):
    """Self-model state: joint encoders (q, qd), IMU (gravity in pelvis frame, gyro, body-frame linear velocity)."""
    q = d.qpos[3:7]
    return jnp.concatenate([d.qpos[7:], d.qvel[6:], quat_rot_inv(q, jnp.array([0.0, 0.0, -1.0])), d.qvel[3:6],
                            quat_rot_inv(q, d.qvel[:3])])


LINV = slice(-3, -1)          # body-frame linear velocity x, y within proprio


# ------------------------------------------------------------------ rollout
def make_rollout(record_q=False):
    E = setup()
    env, pol = E["env"], E["pol"]
    m0 = env.mjx_model
    legs_all = jnp.array(E["legs"][0] + E["legs"][1])
    fp = jnp.array(E["foot_pairs"])
    feet_sites = env._feet_site_id
    contact_adr = jnp.array([int(env.mj_model.sensor_adr[s]) for s in env._feet_floor_found_sensor])

    def in_patch(xy, pc, u):
        d = xy - pc
        along = d @ u
        perp = jnp.abs(d[..., 0] * u[1] - d[..., 1] * u[0])
        return (along >= -PATCH_R) & (perp <= PATCH_R)

    def one(key, ev):
        k_reset, k_noise = jax.random.split(key)
        st = env.reset(k_reset)
        yaw0 = yaw_of(st.data.qpos[3:7])
        c0 = dict(st=st, k=k_noise, pm=jnp.zeros(2), pc=jnp.zeros(2), u=jnp.array([1.0, 0.0]), hd=yaw0,
                  fallen=jnp.array(False))

        def step(c, t):
            st = c["st"]
            d = st.data
            xy = d.qpos[:2]
            pm = jnp.where(t == ev["tc"] - PRE, xy, c["pm"])
            dirv = xy - pm
            u_new = dirv / jnp.maximum(jnp.linalg.norm(dirv), 1e-6)
            pc = jnp.where(t == ev["tc"], xy, c["pc"])
            u = jnp.where(t == ev["tc"], u_new, c["u"])
            hd = jnp.where((t == ev["tc"] + B1) & ev["turn"], jnp.arctan2(u[1], u[0]) + TURN, c["hd"])
            on = t >= ev["tc"]
            feet = d.site_xpos[feet_sites, :2]
            feet_in = in_patch(feet, pc, u) & on
            torso_in = in_patch(xy, pc, u) & on
            # ---- body / world changes (model fields switched per step)
            g = jnp.where(on, ev["kp"], 1.0)
            gain = m0.actuator_gainprm.at[:, 0].multiply(g)
            bias = m0.actuator_biasprm.at[:, 1].multiply(g)
            damp = m0.dof_damping * jnp.where(on, ev["damp"], 1.0)
            local, glob = ev["fmode"] == 1, ev["fmode"] == 2
            one_ft = (ev["fmode"] == 3) & (jnp.arange(2) == ev["fleg"])                          # only that foot
            fm = jnp.where(glob & on, ev["fric"], jnp.where((local | one_ft) & feet_in, ev["fric"], 1.0))     # (2,)
            pf = m0.pair_friction.at[fp, :2].multiply(fm[:, None])
            m_t = m0.replace(actuator_gainprm=gain, actuator_biasprm=bias, dof_damping=damp, pair_friction=pf)
            fon = on & ev["force_local"] & torso_in
            xf = jnp.zeros_like(d.xfrc_applied).at[E["pelvis"], :3].set(jnp.where(fon, ev["force"], 0.0))
            # ---- command: heading control at VX
            yaw = yaw_of(d.qpos[3:7])
            err = jnp.arctan2(jnp.sin(hd - yaw), jnp.cos(hd - yaw))
            cmd = jnp.array([jnp.where(jnp.abs(err) < 0.35, VX, 0.2), 0.0, jnp.clip(2.0 * err, -1.0, 1.0)])
            info = dict(st.info, command=cmd, step=jnp.zeros_like(st.info["step"]))
            st = st.replace(data=d.replace(xfrc_applied=xf), info=info)
            k, kn = jax.random.split(c["k"])
            base = jnp.clip(pol(st.obs), -1.0, 1.0)
            a = jnp.clip(base + ACTION_NOISE * jax.random.normal(kn, base.shape), -1.0, 1.0)
            env._mjx_model = m_t                                  # trace-time swap: env.step reads self.mjx_model
            st2 = env.step(st, a)
            env._mjx_model = m0
            d2 = st2.data
            z, up = d2.qpos[2], quat_rot_inv(d2.qpos[3:7], jnp.array([0.0, 0.0, 1.0]))[2]
            fell = c["fallen"] | (z < 0.45) | (up < 0.3) | ~jnp.all(jnp.isfinite(d2.qpos))
            contact = d.sensordata[contact_adr] > 0
            rec = dict(s=proprio(d), s2=proprio(d2), a=a, contact=contact,
                       foot_v=(d2.site_xpos[feet_sites, :2] - feet) / DT, xy=xy, fell=fell, hd=hd,
                       torso_in=torso_in, feet_in=feet_in)
            if record_q:
                rec["q"] = d.qpos
            return dict(st=st2, k=k, pm=pm, pc=pc, u=u, hd=hd, fallen=fell), rec

        return jax.lax.scan(step, c0, jnp.arange(T))[1]

    return jax.jit(jax.vmap(one))


def ev_arrays(specs, turn, strength):
    E = setup()
    m = E["env"].mj_model
    n = len(specs)
    kp, damp = np.ones((n, m.nu)), np.ones((n, m.nv))
    fmode, fric, force, flocal = np.zeros(n, np.int32), np.ones(n), np.zeros((n, 3)), np.zeros(n, bool)
    fleg = np.zeros(n, np.int32)
    for i, sp in enumerate(specs):
        c, s = sp["cond"], strength.get(sp["cond"])
        if c == "weak":
            kp[i, E["legs"][sp["leg"]]] = s
        elif c == "damp":
            damp[i, E["leg_dofs"][sp["leg"]]] = s
        elif c == "fric_local":
            fmode[i], fric[i] = 1, s
        elif c == "fric_global":
            fmode[i], fric[i] = 2, s
        elif c == "fric_one":
            fmode[i], fric[i], fleg[i] = 3, sp.get("fric", s), sp["leg"]
        elif c == "force_local":
            flocal[i] = True
            force[i] = s * E["W"] * np.array([np.cos(sp["fang"]), np.sin(sp["fang"]), 0.0])
    f = lambda x, dt=jnp.float32: jnp.asarray(x, dt)
    return dict(tc=f([sp["tc"] for sp in specs], jnp.int32), kp=f(kp), damp=f(damp), fmode=f(fmode, jnp.int32),
                fric=f(fric), fleg=f(fleg, jnp.int32), force=f(force), force_local=jnp.asarray(flocal), turn=jnp.full(n, bool(turn)))


BATCH = 192 if FULL else 8          # every call is padded to this batch size, so the rollout compiles once


def simulate(specs, turn, strength, batch=BATCH, record_q=False):
    E = setup()
    key = "roll_q" if record_q else "roll"
    if key not in E:
        E[key] = make_rollout(record_q)
    n = len(specs)
    padded = specs + [specs[-1]] * ((-n) % batch)
    ev = ev_arrays(padded, turn, strength)
    keys = jnp.stack([jax.random.PRNGKey(sp["seed"]) for sp in padded])
    out = []
    for b in range(0, len(padded), batch):
        sl = slice(b, b + batch)
        out.append(jax.tree_util.tree_map(np.asarray, E[key](keys[sl], {k: v[sl] for k, v in ev.items()})))
    return {k: np.concatenate([o[k] for o in out])[:n] for k in out[0]}


# ------------------------------------------------------------------ self-models
def mlp_np(m):
    import signals as S10
    nm = m["norm"]
    return lambda X: S10.apply_mlp(m, X) * nm["ys"] + nm["ym"]


def phase_detectors():
    import signals as S10
    if not FULL:
        S10.EPOCHS = 2
    specs = [dict(seed=SEED_BASE["det"] + i, cond="healthy", i=i, tc=T + 10, leg=0, fang=0.0) for i in range(N_DET)]
    for sp in specs:                         # varied headings for coverage: turn at a random time, healthy only
        sp["tc"] = int(np.random.default_rng(sp["seed"]).integers(100, 300))
    t0 = time.time()
    rec = simulate(specs, True, {})
    ok = ~rec["fell"]
    S, S2, A = rec["s"][ok], rec["s2"][ok], rec["a"][ok]
    print(f"  detectors: {len(specs)} healthy episodes, {ok.sum()} transitions, falls {rec['fell'][:, -1].sum()}, "
          f"{time.time() - t0:.0f} s", flush=True)
    det = dict(inverse=S10.fit_mlp(np.concatenate([S, S2], 1), A, 0, "inverse"),
               forward=S10.fit_mlp(np.concatenate([S, A], 1), S2 - S, 0, "forward"),
               n_transitions=int(ok.sum()), n_episodes=len(specs), falls=int(rec["fell"][:, -1].sum()))
    pickle.dump(det, open(os.path.join(OUT, "detectors.pkl"), "wb"))
    json.dump({k: v for k, v in det.items() if not isinstance(v, dict)}, open(os.path.join(RES, "detectors.json"), "w"))


def models():
    det = pickle.load(open(os.path.join(OUT, "detectors.pkl"), "rb"))
    return mlp_np(det["inverse"]), mlp_np(det["forward"])


# ------------------------------------------------------------------ windows and features (Rung 16, 2 legs)
def window_stats(rec, i, t0, mods):
    sl = slice(t0, t0 + WIN)
    if t0 + WIN > T or rec["fell"][i, : t0 + WIN].any():
        return None
    S, S2, A = rec["s"][i, sl], rec["s2"][i, sl], rec["a"][i, sl]
    inv, fwd = mods
    E = setup()
    bres = inv(np.concatenate([S, S2], -1)) - A
    legB = np.array([np.linalg.norm(bres[:, g], axis=-1).mean() for g in E["legs"]])
    acc = ((S2 - S) - fwd(np.concatenate([S, A], -1)))[:, LINV] / DT
    con, fv = rec["contact"][i, sl], np.linalg.norm(rec["foot_v"][i, sl], axis=-1)
    phases = []
    for f in range(2):
        x = con[:, f].astype(int)
        edges = np.flatnonzero(np.diff(np.r_[0, x, 0]))
        for a, b in zip(edges[::2], edges[1::2]):
            phases.append(np.median(fv[a:b, f]))
    return dict(slip=float(np.median(phases)) if phases else np.nan, legB=legB, acc=acc,
                patch_frac=float(rec["torso_in"][i, sl].mean()))


def episode_windows(rec, specs, mods):
    out = []
    for i, sp in enumerate(specs):
        tc = sp["tc"]
        tb, ts = tc + B0, tc + B1
        before = window_stats(rec, i, tb, mods)
        after, t_m = None, None
        if before is not None:
            xy, h = rec["xy"][i], rec["hd"][i, ts]
            hdv = np.array([np.cos(h), np.sin(h)])
            prog = (xy[ts:ts + MOVE_CAP + 1] - xy[ts]) @ hdv
            hit = np.flatnonzero(prog >= STEP_DIST)
            if len(hit) and not rec["fell"][i, ts: ts + hit[0] + 1].any():
                t_m = ts + int(hit[0])
                after = window_stats(rec, i, t_m, mods)
        out.append(dict(before=before, after=after, t_move=None if t_m is None else (t_m - ts) * DT,
                        fell_before_step=bool(rec["fell"][i, :ts].any()), fell_any=bool(rec["fell"][i].any())))
    return out


def stat_vector(w):
    return np.r_[np.log(w["slip"]), np.log(w["legB"]), w["acc"].mean(0)]


def healthy_reference(wins):
    B = [w["before"] for w in wins if w["before"] is not None and np.isfinite(w["before"]["slip"])]
    V = np.array([stat_vector(b) for b in B])
    return dict(slip0=float(np.median([b["slip"] for b in B])), legB0=np.mean([b["legB"] for b in B], 0).tolist(),
                acc_mean=np.mean(np.concatenate([b["acc"] for b in B]), 0).tolist(),
                v_mean=V.mean(0).tolist(), v_sd=(V.std(0) + 1e-9).tolist(), n=len(B))


FEATURES = ["slip", "share", "asym", "acc_persist", "acc_consist", "step"]


def features(win, ref):
    b = win["before"]
    if b is None or not np.isfinite(b["slip"]):
        return None
    r = np.log(b["legB"] / np.array(ref["legB0"]))
    acc = b["acc"] - np.array(ref["acc_mean"])
    mvec = acc.mean(0)
    f = dict(slip=float(np.log(b["slip"] / ref["slip0"])), share=float(np.abs(r).max() / np.abs(r).sum()),
             asym=float(abs(r[0] - r[1])), acc_persist=float(np.log(np.linalg.norm(mvec))),
             acc_consist=float(np.linalg.norm(mvec) / np.linalg.norm(acc, axis=-1).mean()))
    a = win["after"]
    if a is not None and np.isfinite(a["slip"]):
        zb = (stat_vector(b) - ref["v_mean"]) / ref["v_sd"]
        za = (stat_vector(a) - ref["v_mean"]) / ref["v_sd"]
        f["step"], f["step_missing"] = float(np.log(np.linalg.norm(za) / np.linalg.norm(zb))), False
    else:
        f["step"], f["step_missing"] = 0.0, True
    f["size"] = float(np.linalg.norm((stat_vector(b) - ref["v_mean"]) / ref["v_sd"]))
    return f


# ------------------------------------------------------------------ phases
def run_split(split, strength, conds=CONDS):
    specs = [spec(split, c, i) for c in conds for i in range(N)]
    t0 = time.time()
    rec = simulate(specs, True, strength)
    wins = episode_windows(rec, specs, models())
    print(f"  {split}: {len(specs)} episodes, {time.time() - t0:.0f} s", flush=True)
    return specs, wins


def phase_strengths():
    """Size matching on tuning seeds (PREREG_17.md): weak anchored at WEAK_ANCHOR; every other change takes the grid
    value whose median 'size' is closest in log ratio to weak's, among values with <= 30% falls before the step."""
    specs_h, wins_h = run_split("tune", {}, ["healthy"])
    ref = healthy_reference(wins_h)
    rows, size = {}, {}
    for c, grid in GRID.items():
        rows[c] = []
        for v in grid:
            specs, wins = run_split("tune", {c: v}, [c])
            fs = [features(w, ref) for w in wins]
            sz = [f["size"] for f in fs if f is not None]
            fall = float(np.mean([w["fell_before_step"] for w in wins]))
            rows[c].append(dict(value=v, median_size=float(np.median(sz)) if sz else None, fall_rate=fall, n=len(sz)))
            print(f"    {c} {v}: median size {rows[c][-1]['median_size']}, falls {fall:.2f}", flush=True)
    anchor = [r for r in rows["weak"] if r["value"] == WEAK_ANCHOR][0]["median_size"]
    chosen = dict(weak=WEAK_ANCHOR)
    for c in ("damp", "fric_local", "fric_global", "force_local"):
        ok = [r for r in rows[c] if r["median_size"] is not None and r["fall_rate"] <= FALL_CAP]
        best = min(ok, key=lambda r: abs(np.log(r["median_size"] / anchor))) if ok else None
        chosen[c] = best["value"] if best else None
    json.dump(dict(chosen=chosen, anchor_size=anchor, rows=rows, healthy_ref_n=ref["n"]),
              open(os.path.join(RES, "strengths.json"), "w"), indent=1)
    print("  chosen strengths", chosen, flush=True)


def fit_logistic(X, y):
    from sklearn.linear_model import LogisticRegression
    mu, sd = X.mean(0), X.std(0) + 1e-9
    m = LogisticRegression().fit((X - mu) / sd, y)
    return dict(mean=mu.tolist(), scale=sd.tolist(), coef=m.coef_[0].tolist(), intercept=float(m.intercept_[0]))


def apply_logistic(m, X):
    return ((X - np.array(m["mean"])) / np.array(m["scale"])) @ np.array(m["coef"]) + m["intercept"]


def feature_table(split):
    strength = json.load(open(os.path.join(RES, "strengths.json")))["chosen"]
    specs, wins = run_split(split, strength)
    ref_wins = [w for sp, w in zip(specs, wins) if sp["cond"] == "healthy"]
    ref = healthy_reference(ref_wins) if split == "tune" else json.load(open(os.path.join(RES, "healthy_ref.json")))
    rows = []
    for sp, w in zip(specs, wins):
        f = features(w, ref)
        rows.append(dict(sp, usable=f is not None, t_move=w["t_move"], fell_any=w["fell_any"], **(f or {})))
    return rows, ref


def phase_tune():
    rows, ref = feature_table("tune")
    json.dump(ref, open(os.path.join(RES, "healthy_ref.json"), "w"))
    use = [r for r in rows if r["usable"] and r["cond"] in BODYC + WORLDC]
    X = np.array([[r[k] for k in FEATURES] for r in use]); y = np.array([r["cond"] in BODYC for r in use], int)
    lg = fit_logistic(X, y)
    json.dump(lg, open(os.path.join(RES, "logistic.json"), "w"), indent=1)
    json.dump(rows, open(os.path.join(RES, "tune_rows.json"), "w"))
    p = apply_logistic(lg, X)
    print(f"  tune: {len(use)} usable episodes, train AUROC {auroc(p[y == 1], p[y == 0]):.3f}", flush=True)


def phase_heldout():
    assert os.path.exists(os.path.join(RES, "logistic.json")), "run tune first"
    rows, _ = feature_table("heldout")
    lg = json.load(open(os.path.join(RES, "logistic.json")))
    for r in rows:
        if r["usable"]:
            r["logit"] = float(apply_logistic(lg, np.array([[r[k] for k in FEATURES]]))[0])
    json.dump(rows, open(os.path.join(RES, "heldout_rows.json"), "w"))
    print("  heldout rows written", flush=True)


def auroc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float(((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg)))


def phase_analyze():
    rows = json.load(open(os.path.join(RES, "heldout_rows.json")))
    use = [r for r in rows if r.get("logit") is not None and r["cond"] in BODYC + WORLDC]
    pos = [r["logit"] for r in use if r["cond"] in BODYC]; neg = [r["logit"] for r in use if r["cond"] in WORLDC]
    rng = np.random.default_rng(0)
    bs = [auroc(rng.choice(pos, len(pos)), rng.choice(neg, len(neg))) for _ in range(BOOT)]
    per = {c: dict(n=sum(r["cond"] == c for r in rows), usable=sum(r["cond"] == c and r.get("logit") is not None for r in rows),
                   correct=sum(r["cond"] == c and r.get("logit") is not None and ((r["logit"] > 0) == (c in BODYC)) for r in rows),
                   falls=sum(r["cond"] == c and r["fell_any"] for r in rows)) for c in CONDS}
    out = dict(auroc=auroc(pos, neg), auroc_ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
               accuracy=sum(v["correct"] for c, v in per.items() if c != "healthy") / max(1, len(use)),
               n_body=len(pos), n_world=len(neg), per_condition=per)
    json.dump(out, open(os.path.join(RES, "analysis.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


def phase_onefoot():
    """Follow-up (PREREG_17.md, 'One-foot slippery patch'): a world change that hits ONE foot. Frozen logistic and
    healthy reference from the main run; fresh seeds 1736000+; nothing is refit."""
    lg = json.load(open(os.path.join(RES, "logistic.json")))
    ref = json.load(open(os.path.join(RES, "healthy_ref.json")))
    specs = [dict(spec("onefoot", "fric_one", i), fric=v) for v in ONE_STRENGTHS for i in range(N)]
    t0 = time.time()
    rec = simulate(specs, True, {})
    wins = episode_windows(rec, specs, models())
    print(f"  onefoot: {len(specs)} episodes, {time.time() - t0:.0f} s", flush=True)
    rows = []
    for sp, w in zip(specs, wins):
        f = features(w, ref)
        r = dict(sp, usable=f is not None, t_move=w["t_move"], fell_any=w["fell_any"], **(f or {}))
        if f is not None:
            r["logit"] = float(apply_logistic(lg, np.array([[f[k] for k in FEATURES]]))[0])
        rows.append(r)
    json.dump(rows, open(os.path.join(RES, "onefoot_rows.json"), "w"))
    held = json.load(open(os.path.join(RES, "heldout_rows.json")))
    body = [r for r in held if r.get("logit") is not None and r["cond"] in BODYC]
    world = [r for r in held if r.get("logit") is not None and r["cond"] in WORLDC]
    med = lambda x: float(np.median(x)) if len(x) else None
    out = dict(note="SIMULATION ONLY. World label; correct = logit < 0. Frozen classifier from the main run.",
               reference=dict(body_median_asym=med([r["asym"] for r in body]),
                              world_median_asym=med([r["asym"] for r in world])), per_strength={})
    for v in ONE_STRENGTHS:
        rs = [r for r in rows if r["fric"] == v]
        u = [r for r in rs if r.get("logit") is not None]
        lo = [r["logit"] for r in u]
        out["per_strength"][str(v)] = dict(
            n=len(rs), usable=len(u), correct_world=sum(x < 0 for x in lo), falls=sum(r["fell_any"] for r in rs),
            step_missing=sum(r["step_missing"] for r in u), median_logit=med(lo),
            median_p_body=med([1 / (1 + np.exp(-x)) for x in lo]), median_asym=med([r["asym"] for r in u]),
            median_size=med([r["size"] for r in u]),
            auroc_body_vs_this=auroc([r["logit"] for r in body], lo) if lo else None,
            auroc_asym_only=auroc([r["asym"] for r in body], [r["asym"] for r in u]) if u else None)
    json.dump(out, open(os.path.join(RES, "onefoot_analysis.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    dict(detectors=phase_detectors, strengths=phase_strengths, tune=phase_tune, heldout=phase_heldout,
         analyze=phase_analyze, onefoot=phase_onefoot)[sys.argv[1]]()

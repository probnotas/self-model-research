"""Rung 15: cross-context and fleet attribution (Brax MJX Ant, CPU). SIMULATION ONLY.

A robot lifetime = 12 room visits of 20 s (two random permutations of 6 rooms). 5 robots per seed.
Robot 0 is the target. Rooms differ in friction and slope (slope = gravity tilted by the room's angle in a
room-specific direction). Body changes hit robot 0 only; world changes hit every robot. The per-visit
residual is Rung 10 detector B (inverse-dynamics mismatch |h(s_t, s_t+1) - a_t|, the inverse MLP refit for
the Rung 11 policy, rung11/results/ant/detectors.pkl), unchanged. See RUNG15.md.

Usage: python fleet15.py smoke | tune | fit | heldout
"""
import json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "rung10"))
import common as C10          # noqa: E402  (Rung 10 helpers: env, obs, ctrl, proprio)
import jax                    # noqa: E402
import jax.numpy as jnp       # noqa: E402

RES = os.path.join(HERE, "results")
BODY = "ant"
DT = 0.05
VISIT_S, N_VISITS, N_ROBOTS = 20.0, 12, 5
VSTEPS = int(round(VISIT_S / DT))            # 400
T = VSTEPS * N_VISITS                         # 4800
SKIP_S = 1.0                                  # first 1 s of every visit excluded from its residual
ACTION_NOISE = 0.05
# rooms: (friction multiplier, slope in degrees); slope direction is drawn per seed and room
ROOMS = [(1.0, 0.0), (0.8, 0.0), (1.2, 2.0), (0.9, 4.0), (1.1, 6.0), (1.0, 8.0)]
SLOPE_ROOMS = [i for i, (_, s) in enumerate(ROOMS) if s >= 4.0]   # where the slope-only fault is active
BODYC = ["weak", "damp", "payload", "weak_slope"]
WORLDC = ["fric_local", "fric_global", "force_local"]
CONDS = ["healthy"] + BODYC + WORLDC
START = dict(weak=0.85, damp=8.0, payload=1.5, weak_slope=0.85, fric_local=0.5, fric_global=0.7, force_local=0.05)
SEED_BASE = dict(debug=1590000, tune=1500000, heldout=1510000)   # + 1000 x condition index + i
HORIZONS = (1, 2, 4, 8, 12)
LEGS = [[0, 1], [2, 3], [4, 5], [6, 7]]       # actuator indices per leg (detectors.pkl groups)


def seed_of(split, cond, i):
    return SEED_BASE[split] + 1000 * CONDS.index(cond) + i


def spec(split, cond, i, strength):
    """Per seed: room slope directions, visit orders for 5 robots, changed leg, local room, force direction."""
    seed = seed_of(split, cond, i)
    r = np.random.default_rng(seed)
    az = r.uniform(0, 2 * np.pi, len(ROOMS))
    orders = np.stack([np.r_[r.permutation(6), r.permutation(6)] for _ in range(N_ROBOTS)])   # (5, 12)
    leg = int(r.integers(0, 4))
    local_room = int(r.integers(0, 6))
    fang = r.uniform(0, 2 * np.pi)
    return dict(seed=seed, cond=cond, i=i, strength=strength, az=az, orders=orders, leg=leg,
                local_room=local_room, fang=fang)


def schedule(sp, env, robot):
    """Per-step arrays for one robot: gear (8), mass (nbody), damp (nv), friction scalar, gravity (3), force (3)."""
    sysm = env.sys
    nb, nv = sysm.nbody, sysm.nv
    cond, s = sp["cond"], sp["strength"]
    gear = np.ones((T, 8)); mass = np.ones((T, nb)); damp = np.ones((T, nv))
    fric = np.ones(T); grav = np.zeros((T, 3)); force = np.zeros((T, 3))
    trn = np.asarray(sysm.actuator_trnid)[:, 0]; dofadr = np.asarray(sysm.jnt_dofadr)
    leg_dofs = [int(dofadr[trn[a]]) for a in LEGS[sp["leg"]]]
    torso_w = float(np.asarray(sysm.body_mass).sum()) * 9.81
    for v in range(N_VISITS):
        room = int(sp["orders"][robot, v]); sl = slice(v * VSTEPS, (v + 1) * VSTEPS)
        f0, deg = ROOMS[room]
        th, az = np.deg2rad(deg), sp["az"][room]
        grav[sl] = 9.81 * np.array([np.sin(th) * np.cos(az), np.sin(th) * np.sin(az), -np.cos(th)])
        fric[sl] = f0
        if cond == "fric_global":
            fric[sl] *= s
        if cond == "fric_local" and room == sp["local_room"]:
            fric[sl] *= s
        if cond == "force_local" and room == sp["local_room"]:
            force[sl] = s * torso_w * np.array([np.cos(sp["fang"]), np.sin(sp["fang"]), 0.0])
        if robot == 0:
            if cond == "weak" or (cond == "weak_slope" and room in SLOPE_ROOMS):
                gear[sl, LEGS[sp["leg"]]] = s
            if cond == "damp":
                damp[sl, leg_dofs] = s
            if cond == "payload":
                mass[sl, 1] = s
    return dict(gear=gear, mass=mass, damp=damp, fric=fric, grav=grav, force=force)


def make_rollout(env, pol):
    sys0, pipe, nfr = env.sys, env._pipeline, env._n_frames
    fz = C10.BODY[BODY]["fall_z"]

    def start(k):
        return env.reset(k).pipeline_state

    def one(key, sch):
        k_reset, k_noise = jax.random.split(key)
        ps = start(k_reset)

        def step(carry, xs):
            ps, k, fresh = carry
            g, m, d, fr, gv, f = xs
            sys_t = sys0.replace(actuator_gear=sys0.actuator_gear * g[:, None], body_mass=sys0.body_mass * m,
                                 body_inertia=sys0.body_inertia * m[:, None], dof_damping=sys0.dof_damping * d,
                                 geom_friction=sys0.geom_friction * fr,
                                 opt=sys0.opt.replace(gravity=gv))
            o = C10.get_obs(env, ps, jnp.zeros(env.action_size))
            s = C10.proprio(ps)
            k, kn, kr = jax.random.split(k, 3)
            base = jnp.clip(pol(o), -1.0, 1.0)
            a = jnp.clip(base + ACTION_NOISE * jax.random.normal(kn, (env.action_size,)), -1.0, 1.0)
            xf = jnp.zeros_like(ps.xfrc_applied).at[1, :3].set(f)

            def frame(x, _):
                return pipe.step(sys_t, x.replace(xfrc_applied=xf), a), None
            ps2 = jax.lax.scan(frame, ps, (), nfr)[0]
            z, up = ps.q[2], 1 - 2 * (ps.q[4] ** 2 + ps.q[5] ** 2)
            fell = (z < fz) | ~jnp.isfinite(z) | ~jnp.isfinite(up) | ~jnp.all(jnp.isfinite(s)) | (up < 0)
            ps_r = start(kr)
            ps2 = jax.tree_util.tree_map(lambda x, y: jnp.where(fell, x, y), ps_r, ps2)
            return (ps2, k, fell), (s, a, fell)

        xs = (sch["gear"], sch["mass"], sch["damp"], sch["fric"], sch["grav"], sch["force"])
        return jax.lax.scan(step, (ps, k_noise, jnp.array(True)), xs)[1]

    return jax.jit(jax.vmap(one))


_ENV = {}


def setup():
    if not _ENV:
        sys.path.insert(0, os.path.join(HERE, "..", "rung13"))
        import pickle
        from brax.training.acme import running_statistics
        from brax.training.agents.ppo import networks as ppo_networks
        env = C10.make_env(BODY)
        params = pickle.load(open(os.path.join(HERE, "..", "rung11", "results", BODY, "policy_params.pkl"), "rb"))
        nets = ppo_networks.make_ppo_networks(env.observation_size, env.action_size,
                                              preprocess_observations_fn=running_statistics.normalize)
        infer = ppo_networks.make_inference_fn(nets)(params, deterministic=True)
        pol = lambda obs: infer(obs, jax.random.PRNGKey(0))[0]
        det = pickle.load(open(os.path.join(HERE, "..", "rung11", "results", BODY, "detectors.pkl"), "rb"))
        _ENV.update(env=env, roll=make_rollout(env, pol), det=det)
    return _ENV


def detector_B(S, A):
    """Rung 10 signal B per transition: |h(s_t, s_t+1) - a_t| with the saved inverse MLP."""
    import signals as S10
    mi = setup()["det"]["inverse"]
    Sx, S2, Ac = S[:, :-1], S[:, 1:], A[:, :-1]
    return np.linalg.norm(S10.apply_mlp(mi, np.concatenate([Sx, S2], -1)) - Ac, axis=-1)


def valid(fell):
    ok = ~fell.copy()
    ok[:, :-1] &= ~fell[:, 1:]
    ok[:, -1] = False
    w = int(round(1.0 / DT))
    for n in range(len(fell)):
        for f in np.where(fell[n])[0]:
            ok[n, f:f + 1 + w] = False
    return ok


def run_specs(specs, robots, batch=150):
    """Roll out (spec, robot) pairs. Returns per-visit log residual (N, 12) with NaN for unusable visits,
    room per visit (N, 12), and falls per visit (N, 12)."""
    E = setup(); env = E["env"]
    pairs = [(sp, r) for sp in specs for r in robots]
    V, RM, FL = [], [], []
    for b0 in range(0, len(pairs), batch):
        chunk = pairs[b0:b0 + batch]
        sch = [schedule(sp, env, r) for sp, r in chunk]
        stacked = {k: jnp.asarray(np.stack([s[k] for s in sch]), jnp.float32) for k in sch[0]}
        keys = jnp.stack([jax.random.PRNGKey(sp["seed"] * 10 + r) for sp, r in chunk])
        S, A, fell = jax.device_get(E["roll"](keys, stacked))
        S, A, fell = np.asarray(S), np.asarray(A), np.asarray(fell)
        Bv = detector_B(S, A)                                    # (n, T-1)
        ok = valid(fell)[:, :-1]
        skip = int(round(SKIP_S / DT))
        for n, (sp, r) in enumerate(chunk):
            v_, f_ = [], []
            for v in range(N_VISITS):
                sl = slice(v * VSTEPS + skip, min((v + 1) * VSTEPS, T - 1))
                m = ok[n, sl]
                v_.append(np.log(Bv[n, sl][m].mean()) if m.mean() >= 0.5 else np.nan)
                f_.append(int(fell[n, v * VSTEPS:(v + 1) * VSTEPS].sum()))
            V.append(v_); FL.append(f_); RM.append(list(sp["orders"][r]))
    return np.array(V), np.array(RM, int), np.array(FL, int)


# ================================================================ phases
GRID = dict(damp=[1.5, 2, 3, 4, 6, 8, 12, 16, 24], payload=[1.25, 1.5, 2, 2.5, 3, 4],
            weak_slope=[0.85, 0.7, 0.55, 0.4, 0.25], fric_local=[0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3],
            fric_global=[0.9, 0.8, 0.7, 0.6, 0.5, 0.4], force_local=[0.05, 0.1, 0.2, 0.3, 0.5, 0.8])
N_TUNE = N_HELD = 30
MAX_FALL_VISITS = 0.30


def appears(cond, sp, rooms):
    if cond == "weak_slope":
        return np.isin(rooms, SLOPE_ROOMS)
    if cond in ("fric_local", "force_local"):
        return rooms == sp["local_room"]
    return np.ones_like(rooms, bool)


def sizes(cond, specs, V, RM, FL, med):
    ex = V - np.vectorize(med.get)(RM)
    app = np.stack([appears(cond, sp, RM[n]) for n, sp in enumerate(specs)])
    return float(np.nanmedian(ex[app])), float((FL[app] > 0).mean())


def phase_tune():
    os.makedirs(RES, exist_ok=True)
    H = [spec("tune", "healthy", i, None) for i in range(N_TUNE)]
    Vh, RMh, FLh = run_specs(H, range(N_ROBOTS))
    healthy = dict(V=Vh.tolist(), RM=RMh.tolist(), FL=FLh.tolist())
    med = {r: float(np.nanmedian(Vh[RMh == r])) for r in range(6)}
    p95 = {r: float(np.nanpercentile(Vh[RMh == r], 95)) for r in range(6)}
    p025 = {r: float(np.nanpercentile(Vh[RMh == r], 2.5)) for r in range(6)}
    p975 = {r: float(np.nanpercentile(Vh[RMh == r], 97.5)) for r in range(6)}
    sp = [spec("tune", "weak", i, START["weak"]) for i in range(N_TUNE)]
    V, RM, FL = run_specs(sp, [0])
    s_w, f_w = sizes("weak", sp, V, RM, FL, med)
    target = abs(s_w)
    out = dict(healthy_room_median=med, healthy_room_p95=p95, healthy_room_p025=p025, healthy_room_p975=p975,
               healthy_fall_visit_frac=float((FLh > 0).mean()), target=target,
               chosen=dict(weak=START["weak"]), table=dict(weak=[dict(strength=START["weak"], size=s_w, fall=f_w)]))
    print(f"target |size| = {target:.4f} (weak x{START['weak']} size {s_w:+.4f})", flush=True)
    for c, grid in GRID.items():
        specs = [spec("tune", c, i, s) for s in grid for i in range(N_TUNE)]
        V, RM, FL = run_specs(specs, [0])
        rows = []
        for k, s in enumerate(grid):
            sl = slice(k * N_TUNE, (k + 1) * N_TUNE)
            sz, fr = sizes(c, specs[sl], V[sl], RM[sl], FL[sl], med)
            rows.append(dict(strength=s, size=sz, fall=fr))
            print(f"  {c:12s} {s:6.3g} size {sz:+.4f} ratio {abs(sz)/target:.2f} fall-visits {fr:.2f}", flush=True)
        ok = [r for r in rows if r["fall"] <= MAX_FALL_VISITS]
        best = min(ok or rows, key=lambda r: abs(np.log(max(abs(r["size"]), 1e-6) / target)))
        out["table"][c] = rows
        out["chosen"][c] = best["strength"]
        out.setdefault("chosen_ratio", {})[c] = abs(best["size"]) / target
    out["chosen_ratio"]["weak"] = 1.0
    out["within_25pct"] = {c: bool(abs(r - 1) <= 0.25) for c, r in out["chosen_ratio"].items()}
    json.dump(out, open(os.path.join(RES, "strengths.json"), "w"), indent=1)
    json.dump(healthy, open(os.path.join(RES, "healthy_tune.json"), "w"))
    print(json.dumps(dict(chosen=out["chosen"], ratio=out["chosen_ratio"]), indent=1))


def fleet_runs(split, n):
    st = json.load(open(os.path.join(RES, "strengths.json")))
    rec = {}
    for c in CONDS:
        specs = [spec(split, c, i, st["chosen"].get(c)) for i in range(n)]
        V, RM, FL = run_specs(specs, range(N_ROBOTS))
        rec[c] = dict(V=V.reshape(n, N_ROBOTS, N_VISITS).tolist(), RM=RM.reshape(n, N_ROBOTS, N_VISITS).tolist(),
                      FL=FL.reshape(n, N_ROBOTS, N_VISITS).tolist(),
                      local_room=[sp["local_room"] for sp in specs], leg=[sp["leg"] for sp in specs])
        print(f"{split} {c} done; target-robot fall visits {(FL.reshape(n, N_ROBOTS, -1)[:, 0] > 0).mean():.2f}",
              flush=True)
    json.dump(rec, open(os.path.join(RES, f"fleet_{split}.json"), "w"))


if __name__ == "__main__":
    mode = sys.argv[1]
    t0 = time.time()
    if mode == "tune":
        phase_tune()
    elif mode == "fleet_tune":
        fleet_runs("tune", N_TUNE)
    elif mode == "heldout":
        fleet_runs("heldout", N_HELD)
    print(f"{mode} {time.time() - t0:.0f}s")

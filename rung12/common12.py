"""Rung 12 shared pieces (PREREG_12.md): conditions, seeds, episode specs, and ONE rollout that runs the walking
policy with the online detectors (D0 command gain, and B2's joint-state tracking error) and a response rule:

    method "B0"      walking policy only (detectors are computed and logged, never acted on)
    method "ladder"  D0 + persistence; level 1 (S >= th1) compensate = keep walking, level 2 (S >= th2) blend
                     a = 0.5 walk + 0.5 fallback, level 3 (S >= th3) safe stop = fallback only. Levels latch.
    method "B1"      same detector, S >= th1 -> safe stop at once
    method "B2"      tracking error + persistence, S_C >= thC -> safe stop at once
    method "switch"  safe stop at a fixed step per episode (fallback adequacy gate)

Reuses Rung 11 (rung11/common11.py -> rung10/common.py): bodies, the Rung 11 walking policies, proprio state,
action scaling, fall rule (torso below fall_z, non-finite state, or Ant flipped), action noise 0.05, push
calibration (U(0.1, 0.3) x body weight for 0.2 s). D0 is Rung 10's (signals.py): per actuator group gain
g = sum(r_hat . r) / sum(r^2) over a 1 s window, r = executed action - policy mean, r_hat from a nominal
gain-inverse MLP; z of log g against nominal calibration; D0 = max over groups |z|.
Env vars: SCALE=full|smoke, OUT (default rung12/results or results_smoke), BODIES. SIMULATION ONLY.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCALE = os.environ.get("SCALE", "full")
FULL = SCALE == "full"
OUT = os.environ.get("OUT", os.path.join(HERE, "results" if FULL else "results_smoke"))
R11 = os.path.join(HERE, "..", "rung11")
os.environ["OUT"] = OUT
sys.path.insert(0, R11)
sys.path.insert(0, os.path.join(HERE, "..", "rung10"))
import common11 as C11  # noqa: E402
import signals as SIG  # noqa: E402  (rung10: MLP, fit_mlp, actuator_groups)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

C10 = C11.C10
BODY = C10.BODY
BODIES = tuple(os.environ.get("BODIES", "humanoid,ant").split(","))
PRIMARY = "humanoid"
steps, make_env, proprio, to_ctrl, get_obs = C10.steps, C10.make_env, C10.proprio, C10.to_ctrl, C10.get_obs
ACTION_NOISE = C10.ACTION_NOISE


def out_dir(body):
    d = os.path.join(OUT, body)
    os.makedirs(d, exist_ok=True)
    return d


def walk_policy_path(body):
    return os.path.join(R11, "results", body, "policy_params.pkl")       # Rung 11 policy (committed), reused as is


def load_policy(env, path):
    import pickle
    from brax.training.agents.ppo import networks as ppo_networks
    from brax.training.acme import running_statistics
    params = pickle.load(open(path, "rb"))
    nets = ppo_networks.make_ppo_networks(env.observation_size, env.action_size,
                                          preprocess_observations_fn=running_statistics.normalize)
    infer = ppo_networks.make_inference_fn(nets)(params, deterministic=True)
    return lambda obs: infer(obs, jax.random.PRNGKey(0))[0]


# ------------------------------------------------------------------ design constants
EP_S = 25.0 if FULL else 6.0                    # episode length
TC_S = (8.0, 12.0) if FULL else (2.0, 2.5)      # body change / push onset ~ U
EVAL_S = 12.0 if FULL else 3.0                  # scored window [t_c, t_c + EVAL_S]
WIN_GRID_S = (0.25, 0.5, 1.0) if FULL else (0.15, 0.3)   # detector window candidates (Rung 10 used 1.0 s); chosen on calibration
WMAX_S = max(WIN_GRID_S)
PERSIST_GRID_S = (0.25, 0.5, 1.0, 2.0) if FULL else (0.15, 0.3)   # persistence T candidates (chosen on calibration)
PMAX_S = max(PERSIST_GRID_S)
ALARM_BUDGET = 0.10                             # max share of nominal + push calibration episodes alarmed
GATE_UPRIGHT_S = 10.0 if FULL else 1.5          # fallback adequacy gate: upright this long after the switch...
GATE_BAR = 0.80                                 # ...in at least this share of episodes, for EACH failing change
PUSH_S = 0.2
PUSH_MAX = 0.3                                  # Rung 11 calibration: push ~ U(PUSH_MAX / 3, PUSH_MAX) x body weight

# Failing-body changes (humanoid sizes from the Rung 11b calibration's first failing rungs).
CHANGE = dict(humanoid=dict(payload=1.5, weak=0.7, joint=8.0),
              ant=dict(payload=8.0, weak=0.0, joint=64.0))          # Ant: 11b's chosen sizes (exploratory only)
# Phase 0: stiffness/damping on hip_z (humanoid actuators 4 and 8) is a numerical blow-up, excluded.
JOINT_EXCLUDE = dict(humanoid=(4, 8), ant=())
CONDS = ("nominal", "push", "payload", "weak", "joint")
FAILING = ("payload", "weak", "joint")
JOINT_LABEL = dict(humanoid="stiff", ant="damp")

# Seeds: fresh block, disjoint from Rungs 10 (1010000-1040389), 11 (2110000-12407033) and 11b (2500000-12807033),
# and from the Phase 0 exploratory block (3090000-3091999). Body offset: + 500000 for Ant.
SEEDS = dict(train=3100000,       # nominal walking episodes: D0 gain model and B2 forward model
             bank=3150000,        # walking-state bank for fallback resets
             fallback_ppo=12,     # PPO seed for the fallback policy
             fallback_dr=3160000, # domain-randomization rng for the fallback training bodies
             cal=3200000,         # calibration episodes (detector, persistence, levels, B2, adequacy gate)
             test=3300000)        # test episodes
N = dict(train=256, bank=dict(nominal=16, push=12, payload=12, weak=12, joint=12), cal=dict(nominal=100, push=100, payload=50, weak=50, joint=50),
         test=dict(nominal=40, push=40, payload=40, weak=40, joint=40)) if FULL else \
    dict(train=6, bank=dict(nominal=1, push=1, payload=1, weak=1, joint=1), cal=dict(nominal=4, push=4, payload=3, weak=3, joint=3),
         test=dict(nominal=3, push=3, payload=3, weak=3, joint=3))
BODY_OFFSET = dict(humanoid=0, ant=500000)


def seed_of(body, split, i):
    return SEEDS[split] + BODY_OFFSET[body] + i


# ------------------------------------------------------------------ episode specs
def specs(body, split, env):
    """One dict per episode, conditions in CONDS order, seeds consecutive from the split's block."""
    nu = env.sys.nu
    joints_ok = [a for a in range(nu) if a not in JOINT_EXCLUDE[body]]
    out, k = [], 0
    for c in CONDS:
        for _ in range(N[split][c]):
            seed = seed_of(body, split, k); k += 1
            r = np.random.default_rng(seed)
            tc = steps(body, r.uniform(*TC_S))
            ang = r.uniform(0, 2 * np.pi)
            act = int(r.integers(nu)) if c == "weak" else (int(joints_ok[r.integers(len(joints_ok))]) if c == "joint" else -1)
            out.append(dict(cond=c, seed=int(seed), tc=int(tc), actuator=act,
                            push_dir=[float(np.cos(ang)), float(np.sin(ang))],
                            push_frac=float(r.uniform(PUSH_MAX / 3, PUSH_MAX)) if c == "push" else 0.0))
    return out


def event_arrays(body, env, sp, switch_steps=None):
    """Per-episode body multipliers (active from t_c), push force and window, and switch step."""
    s = env.sys
    n = len(sp)
    gear, mass = np.ones((n, s.nu), np.float32), np.ones((n, s.nbody), np.float32)
    damp, stiff = np.ones((n, s.nv), np.float32), np.ones((n, s.njnt), np.float32)
    force, pend = np.zeros((n, 3), np.float32), np.zeros(n, np.int32)
    trn, dofadr = np.asarray(s.actuator_trnid)[:, 0], np.asarray(s.jnt_dofadr)
    W = float(np.asarray(s.body_mass).sum()) * 9.81
    for i, e in enumerate(sp):
        c = e["cond"]
        if c == "payload":
            mass[i, BODY[body]["torso"]] = CHANGE[body]["payload"]
        elif c == "weak":
            gear[i, e["actuator"]] = CHANGE[body]["weak"]
        elif c == "joint":
            j = int(trn[e["actuator"]])
            stiff[i, j] = CHANGE[body]["joint"]; damp[i, dofadr[j]] = CHANGE[body]["joint"]
        elif c == "push":
            force[i, :2] = np.array(e["push_dir"]) * e["push_frac"] * W
            pend[i] = e["tc"] + steps(body, PUSH_S)
    sw = np.full(n, 10 ** 8, np.int32) if switch_steps is None else np.asarray(switch_steps, np.int32)
    f = jnp.asarray
    return dict(gear=f(gear), mass=f(mass), damp=f(damp), stiff=f(stiff), force=f(force), push_end=f(pend),
                tc=f(np.array([e["tc"] for e in sp], np.int32)), switch=f(sw))


# ------------------------------------------------------------------ learned detector models (MLPs from Rung 10)
def mlp_apply_fn(m):
    """Pure JAX function x -> y for a Rung 10 fit_mlp model (normalized inputs and outputs)."""
    model = SIG.MLP(m["out"], m["hidden"])
    p = m["params"]
    xm, xs, ym, ys = (jnp.asarray(m["norm"][k]) for k in ("xm", "xs", "ym", "ys"))
    return lambda x: model.apply(p, (x - xm) / xs) * ys + ym


def group_matrix(body):
    groups = SIG.actuator_groups(body)
    env = make_env(body)
    G = np.zeros((len(groups), env.sys.nu), np.float32)
    for gi, g in enumerate(groups):
        G[gi, g] = 1.0
    return jnp.asarray(G)


DEFAULT_DET = lambda ng: dict(d0_m=jnp.zeros(ng), d0_s=jnp.ones(ng), c_m=jnp.array(0.0), c_s=jnp.array(1.0),
                              th1=jnp.array(1e9), th2=jnp.array(1e9), th3=jnp.array(1e9), thc=jnp.array(1e9),
                              p_d0=jnp.array(1, jnp.int32), p_c=jnp.array(1, jnp.int32),
                              w_d0=jnp.array(1, jnp.int32), w_c=jnp.array(1, jnp.int32))


def make_rollout(body, env, walk, fallback, gain_m, fwd_m, method, record_state=False):
    """jit(vmap(one episode)) -> per-step dict. `det` (thresholds, z stats, persistence in steps) is a runtime
    argument, so calibration and test share one compiled function per method."""
    sys0, pipe, nfr = env.sys, env._pipeline, env._n_frames
    torso, fz, flip = BODY[body]["torso"], BODY[body]["fall_z"], BODY[body]["flip"]
    T = steps(body, EP_S)
    W = steps(body, WMAX_S)
    PM = steps(body, PMAX_S)
    G = group_matrix(body)
    ng = G.shape[0]
    gain_f, fwd_f = mlp_apply_fn(gain_m), mlp_apply_fn(fwd_m)
    sstd = jnp.asarray(fwd_m["state_std"])

    def one(key, ev, det):
        k_reset, k_noise = jax.random.split(key)
        ps = env.reset(k_reset).pipeline_state
        s0 = proprio(ps)
        na = env.action_size
        carry0 = dict(ps=ps, k=k_noise, a_prev=jnp.zeros(na), s_prev=s0, base_prev=jnp.zeros(na),
                      num=jnp.zeros((W, ng)), den=jnp.zeros((W, ng)), cres=jnp.zeros(W),
                      zbuf=jnp.zeros(PM), cbuf=jnp.zeros(PM), level=jnp.array(0, jnp.int32),
                      fallen=jnp.array(False))

        def step(c, t):
            ps = c["ps"]
            on = t >= ev["tc"]
            sys_t = sys0.replace(
                actuator_gear=sys0.actuator_gear * jnp.where(on, ev["gear"], 1.0)[:, None],
                body_mass=sys0.body_mass * jnp.where(on, ev["mass"], 1.0),
                body_inertia=sys0.body_inertia * jnp.where(on, ev["mass"], 1.0)[:, None],
                dof_damping=sys0.dof_damping * jnp.where(on, ev["damp"], 1.0),
                jnt_stiffness=sys0.jnt_stiffness * jnp.where(on, ev["stiff"], 1.0))
            s = proprio(ps)
            o = jnp.where(t == 0, get_obs(env, ps, jnp.zeros(na)), get_obs(env, ps, to_ctrl(env, body, c["a_prev"])))
            # ---- detectors on the transition t-1 -> t
            r = c["a_prev"] - c["base_prev"]
            rh = gain_f(jnp.concatenate([c["s_prev"], c["base_prev"], s]))
            num_t, den_t = G @ (rh * r), G @ (r * r)
            cr = jnp.linalg.norm((fwd_f(jnp.concatenate([c["s_prev"], c["a_prev"]])) - (s - c["s_prev"])) / sstd)
            valid = (t >= 1) & ~c["fallen"]
            num = jnp.concatenate([jnp.where(valid, num_t, 0.0)[None], c["num"][:-1]])
            den = jnp.concatenate([jnp.where(valid, den_t, 0.0)[None], c["den"][:-1]])
            cres = jnp.concatenate([jnp.where(valid, cr, 0.0)[None], c["cres"][:-1]])
            wa = jnp.arange(W)
            md, mc = (wa < det["w_d0"])[:, None], wa < det["w_c"]
            lg = jnp.log(jnp.clip(jnp.where(md, num, 0).sum(0) / jnp.maximum(jnp.where(md, den, 0).sum(0), 1e-12), 1e-3, None))
            lc = jnp.log(jnp.maximum(jnp.where(mc, cres, 0).sum() / det["w_c"], 1e-9))
            z = jnp.where(t >= det["w_d0"] + 1, jnp.max(jnp.abs((lg - det["d0_m"]) / det["d0_s"])), 0.0)
            zc = jnp.where(t >= det["w_c"] + 1, jnp.abs((lc - det["c_m"]) / det["c_s"]), 0.0)
            zc = jnp.nan_to_num(zc, nan=0.0, posinf=1e6)
            z = jnp.nan_to_num(z, nan=0.0, posinf=1e6)
            zbuf = jnp.concatenate([z[None], c["zbuf"][:-1]])
            cbuf = jnp.concatenate([zc[None], c["cbuf"][:-1]])
            age = jnp.arange(PM)
            S = jnp.where(t >= det["w_d0"] + det["p_d0"], jnp.min(jnp.where(age < det["p_d0"], zbuf, jnp.inf)), 0.0)
            Sc = jnp.where(t >= det["w_c"] + det["p_c"], jnp.min(jnp.where(age < det["p_c"], cbuf, jnp.inf)), 0.0)
            # ---- response level (latched)
            lad = jnp.where(S >= det["th3"], 3, jnp.where(S >= det["th2"], 2, jnp.where(S >= det["th1"], 1, 0)))
            if method == "ladder":
                want = lad
            elif method == "B1":
                want = jnp.where(S >= det["th1"], 3, 0)
            elif method == "B2":
                want = jnp.where(Sc >= det["thc"], 3, 0)
            elif method == "switch":
                want = jnp.where(t >= ev["switch"], 3, 0)
            else:                                         # B0
                want = jnp.array(0)
            level = jnp.maximum(c["level"], want).astype(jnp.int32)
            # ---- act
            mw, mf = jnp.clip(walk(o), -1, 1), jnp.clip(fallback(o), -1, 1)
            base = jnp.where(level >= 3, mf, jnp.where(level == 2, 0.5 * mw + 0.5 * mf, mw))
            k, kn = jax.random.split(c["k"])
            a = jnp.clip(base + ACTION_NOISE * jax.random.normal(kn, (na,)), -1.0, 1.0)
            push = on & (t < ev["push_end"])
            xf = jnp.zeros_like(ps.xfrc_applied).at[torso, :3].set(jnp.where(push, ev["force"], 0.0))

            def frame(x, _):
                x2 = pipe.step(sys_t, x.replace(xfrc_applied=xf), to_ctrl(env, body, a))
                return x2, (x2.q if record_state else None)
            ps2, qsub = jax.lax.scan(frame, ps, (), nfr)
            zt, up = ps.q[2], 1 - 2 * (ps.q[4] ** 2 + ps.q[5] ** 2)
            fell = (zt < fz) | ~jnp.isfinite(zt) | ~jnp.isfinite(up) | ~jnp.all(jnp.isfinite(s))
            if flip:
                fell = fell | (up < 0)
            fallen = c["fallen"] | fell
            nc = dict(ps=ps2, k=k, a_prev=a, s_prev=s, base_prev=base, num=num, den=den, cres=cres,
                      zbuf=zbuf, cbuf=cbuf, level=level, fallen=fallen)
            out = dict(fell=fell, x=ps.q[0], z=zt, S=S, Sc=Sc, z0=z, level=level, qdmax=jnp.max(jnp.abs(ps.qd)),
                       num_t=jnp.where(valid, num_t, 0.0), den_t=jnp.where(valid, den_t, 0.0), cr_t=jnp.where(valid, cr, 0.0),
                       valid=valid)
            if record_state:
                out.update(q=ps.q, qd=ps.qd, qsub=qsub)      # qsub: qpos after each physics substep (demo rendering)
            return nc, out

        return jax.lax.scan(step, carry0, jnp.arange(T))[1]

    return jax.jit(jax.vmap(one, in_axes=(0, 0, None)))


def simulate(roll, keys, ev, det, batch=256):
    outs = []
    for b in range(0, len(keys), batch):
        sl = slice(b, b + batch)
        res = roll(jnp.stack(keys[sl]), {k: v[sl] for k, v in ev.items()}, det)
        outs.append({k: np.asarray(v) for k, v in res.items()})
    return {k: np.concatenate([o[k] for o in outs]) for k in outs[0]}


def first_true(x):
    return np.where(x.any(1), x.argmax(1), -1)


def episode_outcomes(body, res, sp):
    """Per episode: fell before t_c (excluded), fell in [t_c, t_c + EVAL], fall step, sim blow-up (non-finite or
    |qd| > 1000 within 5 steps of the fall), first alarm step at each level, distance walked (torso x at the
    earlier of fall and window end, minus x at t_c)."""
    E = steps(body, EVAL_S)
    ff = first_true(res["fell"])
    big = ~np.isfinite(res["qdmax"]) | (np.nan_to_num(res["qdmax"], nan=np.inf) > 1000)
    rows = []
    for i, e in enumerate(sp):
        tc, end = e["tc"], e["tc"] + E
        f = int(ff[i])
        pre = 0 <= f < tc
        fell = (not pre) and 0 <= f <= end
        stop = f if fell else end
        lv = res["level"][i]
        first_lv = {L: (int(np.argmax(lv[tc:end + 1] >= L)) + tc if (lv[tc:end + 1] >= L).any() else -1) for L in (1, 2, 3)}
        x = res["x"][i]
        rows.append(dict(cond=e["cond"], seed=e["seed"], tc=tc, actuator=e["actuator"], fell_pre=bool(pre), fell=bool(fell),
                         fall_step=f if fell else -1, blowup=bool(fell and big[i, max(f - 1, 0):f + 6].any()),
                         level_step=first_lv, max_level=int(lv[tc:end + 1].max()),
                         pre_tc_level=int(lv[:tc].max()) if tc > 0 else 0, max_level_all=int(lv[:end + 1].max()),
                         distance=float(x[min(stop, len(x) - 1)] - x[tc]) if np.isfinite(x[min(stop, len(x) - 1)]) else 0.0))
    return rows


def load_json(path, default=None):
    return json.load(open(path)) if os.path.exists(path) else default

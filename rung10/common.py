"""Rung 10 shared pieces: bodies, conditions, seeds, rollouts (see PREREG.md). Importable, no argparse.

Env vars: SCALE=full|smoke (smoke = tiny CPU check, numbers meaningless), OUT (default rung10/results).
Adapted from experiments/brax_ant/common.py (rollout loop, event edits, policy I/O), generalised to
ant and humanoid. SIMULATION ONLY.
"""
import inspect
import json
import os
import pickle

import jax
import jax.numpy as jnp
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SCALE = os.environ.get("SCALE", "full")
OUT = os.environ.get("OUT", os.path.join(HERE, "results" if SCALE == "full" else "results_smoke"))
BODIES = tuple(os.environ.get("RUNG10_BODIES", "ant,humanoid").split(","))   # override only to re-roll one body
ACTION_NOISE = 0.05
T_SECONDS, TC_RANGE_S, EVAL_END_S = 20.0, (8.0, 12.0), 8.0     # change at U[8,12] s; evaluated to t_c + 8 s
WIN_S, PERSIST_S, LATE_S = 1.0, 1.0, (3.0, 8.0)
PUSH_S, PUSH_FRAC = 0.2, (0.5, 1.5)

BODY = {
    "ant": dict(dt=0.05, delay_steps={50: 1, 100: 2}, fall_z=0.25, flip=True, torso=1, scale_action=False,
                ppo=dict(num_timesteps=20_000_000, num_evals=5, episode_length=1000, num_envs=4096, batch_size=2048,
                         num_minibatches=32, num_updates_per_batch=4, unroll_length=5, discounting=0.97,
                         learning_rate=3e-4, entropy_cost=1e-2, reward_scaling=10, normalize_observations=True, seed=1)),
    "humanoid": dict(dt=0.015, delay_steps={50: 3, 100: 7}, fall_z=0.8, flip=False, torso=1, scale_action=True,
                     ppo=dict(num_timesteps=30_000_000, num_evals=5, episode_length=1000, num_envs=2048, batch_size=1024,
                              num_minibatches=32, num_updates_per_batch=8, unroll_length=10, discounting=0.97,
                              learning_rate=3e-4, entropy_cost=1e-2, reward_scaling=0.1, normalize_observations=True, seed=1)),
}
if SCALE == "smoke":
    for b in BODY.values():
        b["ppo"].update(num_timesteps=60_000, num_evals=2, num_envs=64, batch_size=32, num_minibatches=4, episode_length=100)
    T_SECONDS, TC_RANGE_S, EVAL_END_S = 6.0, (2.0, 2.5), 3.0
    WIN_S, PERSIST_S, LATE_S = 0.3, 0.3, (1.0, 3.0)

STIFF_NAME = {"ant": "damp", "humanoid": "stiff"}         # ant has zero joint stiffness: its change is damping (Amendment 1.5)


def conditions(body):
    """13 conditions, same order for both bodies (so seed assignment is identical); ant's 'stiff' is labelled 'damp'."""
    return (["nominal"] + [f"payload_{p}" for p in (10, 25, 50)] + [f"weak_{p}" for p in (70, 50, 30)]
            + [f"{STIFF_NAME[body]}_{p}" for p in (2, 4, 8)] + ["push", "delay_50", "delay_100"])


def body_types(body):
    return ("payload", "weak", STIFF_NAME[body])


CONDITIONS = conditions("humanoid")                       # kept for logs; use conditions(body) per body
TYPE = lambda c: c.split("_")[0]                         # nominal, payload, weak, stiff, push, delay
SEEDS = dict(train=(1010000, 256), calib=(1020000, 100), clf=(1030000, 10), test=(1040000, 30))
if SCALE == "smoke":
    SEEDS = dict(train=(1010000, 6), calib=(1020000, 6), clf=(1030000, 2), test=(1040000, 3))
MODEL_SEEDS = (0, 1, 2) if SCALE == "full" else (0,)


def steps(body, seconds):
    return int(round(seconds / BODY[body]["dt"]))


def out_dir(body):
    d = os.path.join(OUT, body)
    os.makedirs(d, exist_ok=True)
    return d


def make_env(body):
    from brax import envs
    return envs.get_environment(body, backend="mjx")


def proprio(ps):
    """State the detectors see: joint positions without global x, y, and velocities."""
    return jnp.concatenate([ps.q[2:], ps.qd])


def to_ctrl(env, body, a):
    """Action in [-1, 1] -> actuator command, exactly as the Brax env's own step() does it.
    Brax's Humanoid.step() rescales to ctrl_range (+-0.4); Ant.step() passes the action through
    (its ctrl_range is +-1). The rollout loop calls the physics pipeline directly, so it must do
    the same (DEVIATIONS.md #3)."""
    if not BODY[body]["scale_action"]:
        return a
    lo, hi = env.sys.actuator.ctrl_range[:, 0], env.sys.actuator.ctrl_range[:, 1]
    return (a + 1) * (hi - lo) * 0.5 + lo


def get_obs(env, ps, last_action):
    """Policy observation. Humanoid's _get_obs also takes the action just applied (its qfrc_actuator term),
    exactly as in Brax's own step(); ant's does not."""
    if len(inspect.signature(env._get_obs).parameters) == 2:
        return env._get_obs(ps, last_action)
    return env._get_obs(ps)


# ---------------------------------------------------------------- policy
def policy_path(body):
    return os.path.join(out_dir(body), "policy_params.pkl")


def policy_fn(env, body):
    from brax.training.agents.ppo import networks as ppo_networks
    from brax.training.acme import running_statistics
    params = pickle.load(open(policy_path(body), "rb"))
    nets = ppo_networks.make_ppo_networks(env.observation_size, env.action_size,
                                          preprocess_observations_fn=running_statistics.normalize)
    infer = ppo_networks.make_inference_fn(nets)(params, deterministic=True)
    return lambda obs: infer(obs, jax.random.PRNGKey(0))[0]


# ---------------------------------------------------------------- trials
def specs(body, split):
    """One dict per episode: condition, seed, change step, and the condition's random draws."""
    base, n = SEEDS[split]
    env = make_env(body)
    nu, njnt = env.sys.nu, env.sys.njnt
    act_joint = np.asarray(env.sys.actuator_trnid)[:, 0]
    conds = ["nominal"] if split in ("train", "calib") else conditions(body)
    out, k = [], 0
    for c in conds:
        for _ in range(n):
            seed = base + k; k += 1
            r = np.random.default_rng(seed)
            tc = steps(body, r.uniform(*TC_RANGE_S))
            act = int(r.integers(nu))
            ang = r.uniform(0, 2 * np.pi)
            out.append(dict(cond=c, type=TYPE(c), seed=int(seed), tc=int(tc), actuator=act,
                            joint=int(act_joint[act]), push_dir=[float(np.cos(ang)), float(np.sin(ang))],
                            push_frac=float(r.uniform(*PUSH_FRAC)), split=split))
    _ = njnt
    return out


def event_arrays(body, sp, sys):
    n = len(sp)
    gear, mass, damp, stiff = np.ones((n, sys.nu)), np.ones((n, sys.nbody)), np.ones((n, sys.nv)), np.ones((n, sys.njnt))
    force, push_end, delay, tc = np.zeros((n, 3)), np.zeros(n, np.int32), np.zeros(n, np.int32), np.zeros(n, np.int32)
    W = float(np.asarray(sys.body_mass).sum()) * 9.81
    dofadr = np.asarray(sys.jnt_dofadr)
    for i, s in enumerate(sp):
        c, tc[i] = s["cond"], s["tc"]
        size = float(c.split("_")[1]) if "_" in c else 0.0
        if s["type"] == "payload":
            mass[i, BODY[body]["torso"]] = 1 + size / 100
        elif s["type"] == "weak":
            gear[i, s["actuator"]] = size / 100
        elif s["type"] in ("stiff", "damp"):
            stiff[i, s["joint"]] = size; damp[i, dofadr[s["joint"]]] = size
        elif s["type"] == "push":
            force[i, :2] = np.array(s["push_dir"]) * s["push_frac"] * W
            push_end[i] = s["tc"] + steps(body, PUSH_S)
        elif s["type"] == "delay":
            delay[i] = BODY[body]["delay_steps"][int(size)]
    f = lambda x: jnp.asarray(x)
    return dict(gear=f(gear), mass=f(mass), damp=f(damp), stiff=f(stiff), force=f(force),
                push_end=f(push_end), delay=f(delay), tc=f(tc))


def make_rollout(env, pol, body):
    """jit(vmap(one episode)). Records, per step t: the proprio state s_t and policy obs as DELIVERED
    (delayed under the delay control, Rung 9 ramp), the policy mean base_t, the executed action a_t,
    the true torso height and up-component."""
    sys0, pipe, nfr = env.sys, env._pipeline, env._n_frames
    T = steps(body, T_SECONDS)
    KMAX = max(BODY[body]["delay_steps"].values())
    torso = BODY[body]["torso"]

    def one(key, ev):
        k_reset, k_noise = jax.random.split(key)
        ps = env.reset(k_reset).pipeline_state
        o0, p0 = get_obs(env, ps, jnp.zeros(env.action_size)), proprio(ps)       # as Brax reset()
        obuf = jnp.tile(o0[None], (KMAX + 1, 1)); pbuf = jnp.tile(p0[None], (KMAX + 1, 1))

        def step(carry, t):
            ps, obuf, pbuf, k, a_prev = carry
            on = t >= ev["tc"]
            sys_t = sys0.replace(
                actuator_gear=sys0.actuator_gear * jnp.where(on, ev["gear"], 1.0)[:, None],
                body_mass=sys0.body_mass * jnp.where(on, ev["mass"], 1.0),
                body_inertia=sys0.body_inertia * jnp.where(on, ev["mass"], 1.0)[:, None],
                dof_damping=sys0.dof_damping * jnp.where(on, ev["damp"], 1.0),
                jnt_stiffness=sys0.jnt_stiffness * jnp.where(on, ev["stiff"], 1.0))
            # newest reading at index 0; age = min(k, t - t_c) from the onset (Rung 9 ramp)
            o_now = jnp.where(t == 0, o0, get_obs(env, ps, to_ctrl(env, body, a_prev)))   # Brax passes the scaled action
            obuf = jnp.concatenate([o_now[None], obuf[:-1]]); pbuf = jnp.concatenate([proprio(ps)[None], pbuf[:-1]])
            age = jnp.where(on, jnp.minimum(ev["delay"], t - ev["tc"]), 0)
            o, s = obuf[age], pbuf[age]
            k, kn = jax.random.split(k)
            base = jnp.clip(pol(o), -1.0, 1.0)
            a = jnp.clip(base + ACTION_NOISE * jax.random.normal(kn, (env.action_size,)), -1.0, 1.0)
            push = on & (t < ev["push_end"])
            xf = jnp.zeros_like(ps.xfrc_applied).at[torso, :3].set(jnp.where(push, ev["force"], 0.0))

            def frame(x, _):
                return pipe.step(sys_t, x.replace(xfrc_applied=xf), to_ctrl(env, body, a)), None
            ps2 = jax.lax.scan(frame, ps, (), nfr)[0]
            up = 1 - 2 * (ps.q[4] ** 2 + ps.q[5] ** 2)          # root quaternion (w, x, y, z) at q[3:7]
            return (ps2, obuf, pbuf, k, a), (s, base, a, ps.q[2], up)

        _, (S, Bm, A, Z, UP) = jax.lax.scan(step, (ps, obuf, pbuf, k_noise, jnp.zeros(env.action_size)), jnp.arange(T))
        return S, Bm, A, Z, UP

    return jax.jit(jax.vmap(one))


def run(body, split, batch=128):
    """Roll out a split with the frozen policy; save to <OUT>/<body>/rollouts_<split>.npz + specs json."""
    env = make_env(body)
    pol = policy_fn(env, body)
    sp = specs(body, split)
    roll = make_rollout(env, pol, body)
    ev = event_arrays(body, sp, env.sys)
    outs = {k: [] for k in ("s", "base", "a", "z", "up")}
    for b in range(0, len(sp), batch):
        sl = slice(b, b + batch)
        keys = jnp.stack([jax.random.PRNGKey(x["seed"]) for x in sp[sl]])
        res = roll(keys, {k: v[sl] for k, v in ev.items()})
        for k, v in zip(outs, res):
            outs[k].append(np.asarray(v))
        print(f"    {body} {split}: {min(b + batch, len(sp))}/{len(sp)} episodes", flush=True)
    data = {k: np.concatenate(v) for k, v in outs.items()}
    data["fell_step"] = fall_flags(body, data["z"], data["up"], data["s"])
    np.savez_compressed(os.path.join(out_dir(body), f"rollouts_{split}.npz"), **data)
    json.dump(sp, open(os.path.join(out_dir(body), f"specs_{split}.json"), "w"))
    return data, sp


def fall_flags(body, z, up, s=None):
    """First step at which the body has fallen, or -1. A simulation whose state has become
    non-finite (physics blow-up) counts as fallen from its first non-finite step (DEVIATIONS.md #4)."""
    with np.errstate(invalid="ignore"):
        bad = (z < BODY[body]["fall_z"]) | ~np.isfinite(z) | ~np.isfinite(up)
    if s is not None:
        bad = bad | ~np.isfinite(s).all(-1)
    if BODY[body]["flip"]:
        bad = bad | (up < 0)
    first = np.where(bad.any(1), bad.argmax(1), -1)
    return first


def load(body, split):
    d = np.load(os.path.join(out_dir(body), f"rollouts_{split}.npz"))
    sp = json.load(open(os.path.join(out_dir(body), f"specs_{split}.json")))
    data = {k: d[k] for k in d.files}
    data["fell_step"] = fall_flags(body, data["z"], data["up"], data["s"])   # recomputed: rollouts saved before DEVIATIONS #4
    return data, sp


def upright_through(body, data, sp):
    """Primary analysis set: did not fall before t_c + EVAL_END_S."""
    end = np.array([s["tc"] + steps(body, EVAL_END_S) for s in sp])
    f = data["fell_step"]
    return (f < 0) | (f > end)

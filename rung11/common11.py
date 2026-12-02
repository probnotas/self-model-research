"""Rung 11 shared pieces. Reuses Rung 10's bodies, policies (same PPO settings), proprio state and
fall rule by importing rung10/common.py. Adds a schedule-driven rollout: every body parameter, push
force and sensor delay is given PER STEP, so the same code runs calibration episodes and lifetimes.

Env vars: SCALE=full|smoke (smoke = tiny CPU check, numbers meaningless), OUT (default rung11/results).
SIMULATION ONLY.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCALE = os.environ.get("SCALE", "full")
os.environ.setdefault("OUT", os.path.join(HERE, "results" if SCALE == "full" else "results_smoke"))
sys.path.insert(0, os.path.join(HERE, "..", "rung10"))
import common as C10  # noqa: E402  (rung10/common.py; its OUT is now rung11's results folder)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

OUT = C10.OUT
BODIES = C10.BODIES
BODY = C10.BODY
ACTION_NOISE = C10.ACTION_NOISE
steps, out_dir, make_env, proprio, to_ctrl, get_obs = (C10.steps, C10.out_dir, C10.make_env, C10.proprio,
                                                         C10.to_ctrl, C10.get_obs)
policy_path, policy_fn, fall_flags = C10.policy_path, C10.policy_fn, C10.fall_flags

# Rung 11 seed blocks. Disjoint from every Rung 10 seed (1010000 to 1040389).
SEEDS11 = dict(control_cal=2110000)
KMAX = 8          # longest sensor delay the buffers hold, in control steps


def blank_schedule(env, T):
    """All-nominal per-step schedule: multipliers of 1, no force, no delay."""
    s = env.sys
    return dict(gear=np.ones((T, s.nu), np.float32), mass=np.ones((T, s.nbody), np.float32),
                damp=np.ones((T, s.nv), np.float32), force=np.zeros((T, 3), np.float32),
                delay=np.zeros(T, np.int32))


def stack(schedules):
    return {k: jnp.asarray(np.stack([s[k] for s in schedules])) for k in schedules[0]}


def make_sched_rollout(env, pol, body, reset_on_fall=False):
    """jit(vmap(one episode or lifetime)) driven by a per-step schedule (leading axis T).

    Per step t it applies gear/mass/damping multipliers, a horizontal torso force, and a sensor delay of
    delay[t] control steps (ramped in as in Rung 9/10: age = min(delay, steps since the delay began)).
    Records the DELIVERED proprio state s_t, the policy mean, the executed action, torso height, up
    component, and whether this step was a fall. With reset_on_fall the body is reset (new random
    pose; the schedule's body parameters keep applying) on the step after a fall, so a lifetime is a
    stream of episodes on the same, possibly changed, body.
    """
    sys0, pipe, nfr = env.sys, env._pipeline, env._n_frames
    torso, fz, flip = BODY[body]["torso"], BODY[body]["fall_z"], BODY[body]["flip"]

    def start(k):
        ps = env.reset(k).pipeline_state
        o0, p0 = get_obs(env, ps, jnp.zeros(env.action_size)), proprio(ps)
        return ps, jnp.tile(o0[None], (KMAX + 1, 1)), jnp.tile(p0[None], (KMAX + 1, 1))

    def one(key, sch):
        k_reset, k_noise = jax.random.split(key)
        ps, obuf, pbuf = start(k_reset)

        def step(carry, xs):
            ps, obuf, pbuf, k, a_prev, dcount, fresh = carry
            g, m, d, f, dl = xs
            sys_t = sys0.replace(actuator_gear=sys0.actuator_gear * g[:, None], body_mass=sys0.body_mass * m,
                                 body_inertia=sys0.body_inertia * m[:, None], dof_damping=sys0.dof_damping * d)
            o_now = jnp.where(fresh, obuf[0], get_obs(env, ps, to_ctrl(env, body, a_prev)))
            p_now = jnp.where(fresh, pbuf[0], proprio(ps))
            obuf = jnp.concatenate([o_now[None], obuf[:-1]]); pbuf = jnp.concatenate([p_now[None], pbuf[:-1]])
            age = jnp.minimum(dl, dcount)
            o, s = obuf[age], pbuf[age]
            k, kn, kr = jax.random.split(k, 3)
            base = jnp.clip(pol(o), -1.0, 1.0)
            a = jnp.clip(base + ACTION_NOISE * jax.random.normal(kn, (env.action_size,)), -1.0, 1.0)
            xf = jnp.zeros_like(ps.xfrc_applied).at[torso, :3].set(f)

            def frame(x, _):
                return pipe.step(sys_t, x.replace(xfrc_applied=xf), to_ctrl(env, body, a)), None
            ps2 = jax.lax.scan(frame, ps, (), nfr)[0]
            z, up = ps.q[2], 1 - 2 * (ps.q[4] ** 2 + ps.q[5] ** 2)
            fell = (z < fz) | ~jnp.isfinite(z) | ~jnp.isfinite(up) | ~jnp.all(jnp.isfinite(s))
            if flip:
                fell = fell | (up < 0)
            dcount2 = jnp.where(dl > 0, dcount + 1, 0)
            a_next = a
            if reset_on_fall:
                ps_r, ob_r, pb_r = start(kr)
                pick = lambda new, old: jax.tree_util.tree_map(lambda x, y: jnp.where(fell, x, y), new, old)
                ps2, obuf, pbuf = pick(ps_r, ps2), pick(ob_r, obuf), pick(pb_r, pbuf)
                dcount2 = jnp.where(fell, 0, dcount2)
                a_next = jnp.where(fell, 0.0, a)
                fresh = fell
            else:
                fresh = jnp.array(False)
            return (ps2, obuf, pbuf, k, a_next, dcount2, fresh), (s, base, a, z, up, fell)

        carry0 = (ps, obuf, pbuf, k_noise, jnp.zeros(env.action_size), jnp.array(0, jnp.int32), jnp.array(True))
        xs = (sch["gear"], sch["mass"], sch["damp"], sch["force"], sch["delay"])
        return jax.lax.scan(step, carry0, xs)[1]

    return jax.jit(jax.vmap(one))


def first_fall(fell):
    """(N, T) bool -> first fall step per row, or -1."""
    return np.where(fell.any(1), fell.argmax(1), -1)


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (float(c - h), float(c + h))

"""Rung 11b shared pieces (PREREG_11b.md). Reuses Rung 11 (rung11/common11.py) for bodies, policies,
push and delay calibration, segment structure, world-event rates and the valid-transition rule. Adds:
  * a third body-change type, "joint": stiffness and damping x k on one actuated joint (Rung 10's
    stiff/damp change; on Ant joint stiffness is 0, so it acts as damping),
  * a schedule rollout that can also scale joint stiffness,
  * body-change sizes taken from the 11b calibration (results/calibration_11b.json),
  * lifetimes whose two changes (X, Y) are an ordered pair of distinct types drawn from
    {payload, weak, joint}.
Env vars: SCALE=full|smoke, OUT (default rung11/11b/results or results_smoke). SIMULATION ONLY.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCALE = os.environ.get("SCALE", "full")
os.environ.setdefault("OUT", os.path.join(HERE, "results" if SCALE == "full" else "results_smoke"))
R11 = os.path.join(HERE, "..")
sys.path.insert(0, R11)
import common11 as C  # noqa: E402  (its OUT is now 11b's results folder)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

OUT, BODIES, BODY, FULL = C.OUT, C.BODIES, C.BODY, C.FULL
steps, out_dir, make_env, policy_fn = C.steps, C.out_dir, C.make_env, C.policy_fn
TYPES = ("payload", "weak", "joint")
JOINT_LABEL = {"ant": "damp", "humanoid": "stiff"}            # Rung 10's naming for the joint change

# ------------------------------------------------------------------ seeds (disjoint from Rung 10 and 11)
SEEDS = dict(cal=2500000,          # + 100000 x body index + 1000 x rung index + episode
             test=2700000, dev=2710000, probe=2800000,
             pretrain=C.SEEDS11["pretrain"])   # Rung 11's nominal pretraining episodes, regenerated for replay
N = dict(test=24, dev=8) if FULL else dict(test=3, dev=2)

# ------------------------------------------------------------------ calibration ladders (mildest first)
LADDER = dict(payload=(1.25, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0),       # torso mass and inertia multiplier
              weak=(0.85, 0.7, 0.5, 0.35, 0.2, 0.1, 0.0),          # gear multiplier, one random actuator
              joint=(2.0, 4.0, 8.0, 16.0, 32.0, 64.0))            # stiffness and damping multiplier, one joint
TARGET_RATIO = 2.0
UPRIGHT_BAR = 0.80
CAL_N = 50 if FULL else 3
CAL_N_NONE = 100 if FULL else 3
CAL_TC_S = 10.0 if FULL else 2.0           # change switched on at t_c
CAL_WIN_S = 30.0 if FULL else 3.0          # scored window [t_c, t_c + 30 s]

_cal = os.path.join(OUT, "calibration_11b.json")


def sizes():
    """Chosen size per body and type (from the calibration file)."""
    if not os.path.exists(_cal):
        raise FileNotFoundError(f"{_cal}: run cal_11b.py first")
    cal = json.load(open(_cal))
    out = {}
    for b in BODIES:
        out[b] = {}
        for t in TYPES:
            ch = cal["bodies"][b]["chosen"][t]
            if ch["size"] is None:
                raise RuntimeError(f"{b} {t}: no usable size in calibration (PI decision needed)")
            out[b][t] = float(ch["size"])
    return out


def blank_schedule(env, T):
    s = C.blank_schedule(env, T)
    s["stiff"] = np.ones((T, env.sys.njnt), np.float32)
    return s


def stack(schedules):
    return C.stack(schedules)


def act_joint(env):
    return np.asarray(env.sys.actuator_trnid)[:, 0]


def apply_change(sch, sl, env, body, kind, size, actuator):
    """Turn one body change on over the step slice sl."""
    if kind == "payload":
        sch["mass"][sl, BODY[body]["torso"]] = size
    elif kind == "weak":
        sch["gear"][sl, actuator] = size
    elif kind == "joint":
        j = int(act_joint(env)[actuator])
        sch["stiff"][sl, j] = size
        sch["damp"][sl, int(np.asarray(env.sys.jnt_dofadr)[j])] = size
    else:
        raise ValueError(kind)


def make_sched_rollout(env, pol, body, reset_on_fall=False):
    """rung11 common11.make_sched_rollout with one addition: a per-step joint-stiffness multiplier
    (schedule key "stiff"). Everything else (delay buffers, pushes, falls, resets) is identical."""
    sys0, pipe, nfr = env.sys, env._pipeline, env._n_frames
    torso, fz, flip = BODY[body]["torso"], BODY[body]["fall_z"], BODY[body]["flip"]
    KMAX, get_obs, proprio, to_ctrl = C.KMAX, C.get_obs, C.proprio, C.to_ctrl

    def start(k):
        ps = env.reset(k).pipeline_state
        o0, p0 = get_obs(env, ps, jnp.zeros(env.action_size)), proprio(ps)
        return ps, jnp.tile(o0[None], (KMAX + 1, 1)), jnp.tile(p0[None], (KMAX + 1, 1))

    def one(key, sch):
        k_reset, k_noise = jax.random.split(key)
        ps, obuf, pbuf = start(k_reset)

        def step(carry, xs):
            ps, obuf, pbuf, k, a_prev, dcount, fresh = carry
            g, m, d, st, f, dl = xs
            sys_t = sys0.replace(actuator_gear=sys0.actuator_gear * g[:, None], body_mass=sys0.body_mass * m,
                                 body_inertia=sys0.body_inertia * m[:, None], dof_damping=sys0.dof_damping * d,
                                 jnt_stiffness=sys0.jnt_stiffness * st)
            o_now = jnp.where(fresh, obuf[0], get_obs(env, ps, to_ctrl(env, body, a_prev)))
            p_now = jnp.where(fresh, pbuf[0], proprio(ps))
            obuf = jnp.concatenate([o_now[None], obuf[:-1]]); pbuf = jnp.concatenate([p_now[None], pbuf[:-1]])
            age = jnp.minimum(dl, dcount)
            o, s = obuf[age], pbuf[age]
            k, kn, kr = jax.random.split(k, 3)
            base = jnp.clip(pol(o), -1.0, 1.0)
            a = jnp.clip(base + C.ACTION_NOISE * jax.random.normal(kn, (env.action_size,)), -1.0, 1.0)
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
        xs = (sch["gear"], sch["mass"], sch["damp"], sch["stiff"], sch["force"], sch["delay"])
        return jax.lax.scan(step, carry0, xs)[1]

    return jax.jit(jax.vmap(one))


# ------------------------------------------------------------------ lifetimes
def lifetime_spec(body, env, seed):
    """As Rung 11, except (X, Y) is a uniformly drawn ordered pair of DISTINCT types from
    {payload, weak, joint}, and the weak-motor and joint changes each draw their own actuator."""
    r = np.random.default_rng(seed)
    pairs = [(a, b) for a in TYPES for b in TYPES if a != b]
    X, Y = pairs[int(r.integers(len(pairs)))]
    act_w, act_j = int(r.integers(env.sys.nu)), int(r.integers(env.sys.nu))
    durs = [steps(body, d) for d in r.uniform(*C.SEG_S, 5)]
    bounds = np.concatenate([[0], np.cumsum(durs)]).astype(int)
    T = int(bounds[-1])
    ev, t = [], steps(body, C.BOUNDARY_S)
    rate = sum(C.EVENT_RATE)
    last_end = -10 ** 9
    while True:
        t += max(1, steps(body, r.exponential(1 / rate)))
        if t >= T:
            break
        kind = "push" if r.random() < C.EVENT_RATE[0] / rate else "delay"
        dur = steps(body, C.PUSH_S if kind == "push" else C.DELAY_S)
        near = np.min(np.abs(bounds[1:-1, None] - np.array([t, t + dur])[None])) < steps(body, C.BOUNDARY_S)
        if near or t - last_end < steps(body, C.EVENT_GAP_S) or t + dur >= T - steps(body, C.BOUNDARY_S):
            continue
        e = dict(kind=kind, t=int(t), dur=int(dur))
        if kind == "push":
            ang = r.uniform(0, 2 * np.pi)
            e.update(dir=[float(np.cos(ang)), float(np.sin(ang))], frac=float(r.uniform(C.PUSH_MAX / 3, C.PUSH_MAX)))
        ev.append(e); last_end = t + dur
    return dict(seed=int(seed), X=X, Y=Y, act_weak=act_w, act_joint=act_j, bounds=bounds.tolist(), T=T, events=ev)


def state_parts(spec, state):
    return {0: (), 1: (spec["X"],), 2: (spec["X"], spec["Y"]), 3: (spec["Y"],)}[state]


def apply_state(sch, sl, env, body, spec, state, sz):
    for p in state_parts(spec, state):
        apply_change(sch, sl, env, body, p, sz[p], spec["act_weak"] if p == "weak" else spec["act_joint"])


def lifetime_schedule(body, env, spec, sz):
    sch = blank_schedule(env, spec["T"])
    b = spec["bounds"]
    for k in range(5):
        apply_state(sch, slice(b[k], b[k + 1]), env, body, spec, C.SEG_STATE[k], sz)
    W = float(np.asarray(env.sys.body_mass).sum()) * 9.81
    for e in spec["events"]:
        sl = slice(e["t"], e["t"] + e["dur"])
        if e["kind"] == "push":
            sch["force"][sl, :2] = np.array(e["dir"]) * e["frac"] * W
        else:
            sch["delay"][sl] = C.DELAY_STEPS
    return sch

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


# ================================================================ Rung 11 design constants (PREREG.md)
import json  # noqa: E402

_cal = os.path.join(HERE, "results", "phase0_calibration.json")
CAL = json.load(open(_cal)) if os.path.exists(_cal) else dict(chosen=dict(push=0.3, delay=[15, 1.0]))
PUSH_MAX = float(CAL["chosen"]["push"])          # push ~ U(PUSH_MAX/3, PUSH_MAX) x body weight, 0.2 s (Phase 0)
PUSH_S = 0.2
DELAY_STEPS, DELAY_S = 1, float(CAL["chosen"]["delay"][1])   # 1 control step held for 1 s (Phase 0; 50 ms ant, 15 ms humanoid)
PAYLOAD = 1.25                                    # torso mass and inertia x1.25 (Rung 10 payload_25)
WEAK = 0.5                                        # one random actuator's gear x0.5 (Rung 10 weak_50)

FULL = SCALE == "full"
SEG_S = (45.0, 75.0) if FULL else (8.0, 10.0)     # five segments per lifetime
EVENT_GAP_S = 4.0 if FULL else 1.5                # min gap between world events
BOUNDARY_S = 5.0 if FULL else 1.5                 # no world event within this of a segment boundary
EVENT_RATE = (1 / 12, 1 / 20) if FULL else (1 / 3, 1 / 4)   # push, delay: mean events per second
POSTRESET_S = 1.0 if FULL else 0.3                # transitions this soon after a reset are excluded everywhere
STREAM_S = 120.0 if FULL else 30.0                # nominal calibration streams (no events, no body change)
PROBE_EP, PROBE_S, PROBE_N = (4, 10.0, 1024) if FULL else (1, 3.0, 64)
N = dict(pretrain=256, streams=16, clf=8, dev=8, test=24) if FULL else dict(pretrain=6, streams=2, clf=2, dev=2, test=3)
SEEDS11.update(pretrain=2200000, streams=2250000, clf=2260000, test=2300000, dev=2310000, probe=2400000)
STATES = ("nominal", "X", "XY", "Y")              # body state per segment: S0 nominal, S1 X, S2 X+Y, S3 Y, S4 nominal
SEG_STATE = (0, 1, 2, 3, 0)


def lifetime_spec(body, env, seed):
    """Random order (which of payload/weak comes first), weak actuator, segment lengths and world events."""
    r = np.random.default_rng(seed)
    X, Y = ("payload", "weak") if r.random() < 0.5 else ("weak", "payload")
    act = int(r.integers(env.sys.nu))
    durs = [steps(body, d) for d in r.uniform(*SEG_S, 5)]
    bounds = np.concatenate([[0], np.cumsum(durs)]).astype(int)
    T = int(bounds[-1])
    ev, t = [], steps(body, BOUNDARY_S)
    rate = sum(EVENT_RATE)
    last_end = -10 ** 9
    while True:
        t += max(1, steps(body, r.exponential(1 / rate)))
        if t >= T:
            break
        kind = "push" if r.random() < EVENT_RATE[0] / rate else "delay"
        dur = steps(body, PUSH_S if kind == "push" else DELAY_S)
        near = np.min(np.abs(bounds[1:-1, None] - np.array([t, t + dur])[None])) < steps(body, BOUNDARY_S)
        if near or t - last_end < steps(body, EVENT_GAP_S) or t + dur >= T - steps(body, BOUNDARY_S):
            continue
        e = dict(kind=kind, t=int(t), dur=int(dur))
        if kind == "push":
            ang = r.uniform(0, 2 * np.pi)
            e.update(dir=[float(np.cos(ang)), float(np.sin(ang))], frac=float(r.uniform(PUSH_MAX / 3, PUSH_MAX)))
        ev.append(e); last_end = t + dur
    return dict(seed=int(seed), X=X, Y=Y, actuator=act, bounds=bounds.tolist(), T=T, events=ev)


def state_parts(spec, state):
    """Which changes are on in body state 0..3."""
    return {0: (), 1: (spec["X"],), 2: (spec["X"], spec["Y"]), 3: (spec["Y"],)}[state]


def apply_state(sch, sl, env, body, spec, state):
    for p in state_parts(spec, state):
        if p == "payload":
            sch["mass"][sl, BODY[body]["torso"]] = PAYLOAD
        else:
            sch["gear"][sl, spec["actuator"]] = WEAK


def lifetime_schedule(body, env, spec):
    sch = blank_schedule(env, spec["T"])
    b = spec["bounds"]
    for k in range(5):
        apply_state(sch, slice(b[k], b[k + 1]), env, body, spec, SEG_STATE[k])
    W = float(np.asarray(env.sys.body_mass).sum()) * 9.81
    for e in spec["events"]:
        sl = slice(e["t"], e["t"] + e["dur"])
        if e["kind"] == "push":
            sch["force"][sl, :2] = np.array(e["dir"]) * e["frac"] * W
        else:
            sch["delay"][sl] = DELAY_STEPS
    return sch


def labels(body, spec):
    """Per-step body state (0..3), segment index, and world-event code (0 none, 1 push, 2 delay)."""
    T, b = spec["T"], spec["bounds"]
    seg = np.zeros(T, np.int32); world = np.zeros(T, np.int32)
    for k in range(5):
        seg[b[k]:b[k + 1]] = k
    for e in spec["events"]:
        world[e["t"]:e["t"] + e["dur"]] = 1 if e["kind"] == "push" else 2
    return dict(seg=seg, state=np.array(SEG_STATE)[seg].astype(np.int32), world=world)


def valid_transitions(body, fell):
    """(N, T) fall flags -> (N, T) bool: transition t -> t+1 is real (no fall at t or t+1, no reset in
    between) and not within POSTRESET_S after a reset (post-fall masking, Rung 10 DEVIATIONS #1/#4)."""
    N_, T = fell.shape
    ok = ~fell.copy()
    ok[:, :-1] &= ~fell[:, 1:]
    ok[:, -1] = False
    w = steps(body, POSTRESET_S)
    for i in range(N_):
        for f in np.where(fell[i])[0]:
            ok[i, f:f + 1 + w] = False
    return ok

"""Rung 12 Phase 0 check: do the hip_z stiffness blow-ups survive a 5x smaller physics timestep (same 15 ms
control step: timestep 0.003 -> 0.0006, frames per control step 5 -> 25)? If they vanish, the blow-up is a
numerical artifact of the integration step, not a physical outcome. Exploratory; SIMULATION ONLY."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ["OUT"] = os.path.join(HERE, "..", "rung11", "results")
sys.path.insert(0, os.path.join(HERE, "..", "rung11", "11b"))
import common11b as B  # noqa: E402

import jax  # noqa: E402
import numpy as np  # noqa: E402

SECS = float(os.environ.get("SECS", "3"))


def run(sub):
    body = "humanoid"
    env = B.make_env(body)
    if sub > 1:
        env.sys = env.sys.replace(opt=env.sys.opt.replace(timestep=env.sys.opt.timestep / sub))
        env._n_frames = env._n_frames * sub
    pol = B.policy_fn(env, body)
    roll = B.make_sched_rollout(env, pol, body)
    T = B.steps(body, SECS)
    cases = [(4, 4.0), (8, 4.0), (4, 8.0), (8, 8.0), (3, 8.0), (13, 8.0), (1, 8.0)]   # (actuator, multiplier)
    keys, schs = [], []
    for a, k in cases:
        for e in range(2):
            sc = B.blank_schedule(env, T)
            B.apply_change(sc, slice(0, T), env, body, "joint", k, a)
            schs.append(sc); keys.append(jax.random.PRNGKey(3090000 + 10 * a + e))
    S, Bm, A, Z, UP, F = [np.asarray(x) for x in roll(jax.numpy.stack(keys), B.stack(schs))]
    out = []
    i = 0
    for a, k in cases:
        for e in range(2):
            fin = np.isfinite(S[i]).all(-1)
            out.append(dict(substep=sub, actuator=a, k=k, ep=e, nonfinite_step=int(np.argmin(fin)) if not fin.all() else -1,
                            first_fall=int(np.argmax(F[i])) if F[i].any() else -1,
                            max_abs_qd=float(np.abs(S[i][fin, 22:]).max()) if fin.any() else None))
            i += 1
    return out


if __name__ == "__main__":
    rows = run(1) + run(5)
    for r in rows:
        print(r)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(dict(seconds=SECS, rows=rows), open(os.path.join(HERE, "results", "phase0_timestep.json"), "w"), indent=1)

"""Rung 12 Phase 0 check: under stiffness (and damping) x8 on each of the 17 humanoid actuated joints, how many
episodes fall, and is each fall a numerical blow-up (non-finite state, or |joint velocity| > 1000 rad/s, within
5 control steps of the fall) or a physical fall (torso below 0.8 m with a finite, normal state)? Run at the
standard physics timestep (0.003 s) and at 5x smaller (0.0006 s; same 15 ms control step).
Exploratory seed block 3090000+ (not used anywhere else). SIMULATION ONLY."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ["OUT"] = os.path.join(HERE, "..", "rung11", "results")
sys.path.insert(0, os.path.join(HERE, "..", "rung11", "11b"))
import common11b as B  # noqa: E402

import jax  # noqa: E402
import numpy as np  # noqa: E402

SECS = float(os.environ.get("SECS", "10"))
N_EP = int(os.environ.get("N_EP", "3"))
K = float(os.environ.get("K", "8"))
QD = slice(22, None)             # proprio = q[2:] (22), then qd (23)


def run(sub):
    body = "humanoid"
    env = B.make_env(body)
    if sub > 1:
        env.sys = env.sys.replace(opt=env.sys.opt.replace(timestep=env.sys.opt.timestep / sub))
        env._n_frames = env._n_frames * sub
    pol = B.policy_fn(env, body)
    roll = B.make_sched_rollout(env, pol, body)
    T = B.steps(body, SECS)
    keys, schs, meta = [], [], []
    for a in range(env.sys.nu):
        for e in range(N_EP):
            sc = B.blank_schedule(env, T)
            B.apply_change(sc, slice(0, T), env, body, "joint", K, a)
            schs.append(sc); keys.append(jax.random.PRNGKey(3090000 + 100 * a + e)); meta.append((a, e))
    out = []
    for b0 in range(0, len(keys), 64):
        sl = slice(b0, b0 + 64)
        S, Bm, A, Z, UP, F = [np.asarray(x) for x in roll(jax.numpy.stack(keys[sl]), B.stack(schs[sl]))]
        for i, (a, e) in enumerate(meta[sl]):
            s = S[i]
            fin = np.isfinite(s).all(-1)
            big = ~fin | (np.nan_to_num(np.abs(s[:, QD]), nan=np.inf).max(-1) > 1000)
            ff = int(np.argmax(F[i])) if F[i].any() else -1
            kind = "none"
            if ff >= 0:
                kind = "blowup" if big[ff:ff + 6].any() or big[:ff + 1].any() else "physical"
            out.append(dict(substep=sub, actuator=a, ep=e, first_fall=ff, kind=kind,
                            first_big=int(np.argmax(big)) if big.any() else -1))
    return out


if __name__ == "__main__":
    rows = run(1) + run(5)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(dict(seconds=SECS, k=K, n_ep=N_EP, rows=rows), open(os.path.join(HERE, "results", f"phase0_stiff{int(K)}.json"), "w"), indent=1)
    for sub in (1, 5):
        for a in range(17):
            rr = [r for r in rows if r["substep"] == sub and r["actuator"] == a]
            print(f"substep {sub} act {a:2d}: " + " ".join(f"{r['kind']}@{r['first_fall']}" for r in rr))

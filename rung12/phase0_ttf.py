"""Rung 12 Phase 0 (exploratory, before the prereg): time from body change to fall under the three failing
changes, walking policy only (no ladder). Change switched on at 3 s into a 15 s episode, held on.
  payload x1.5 (torso), weak x0.7 (each of the 17 actuators), stiffness and damping x8 (each non-hip_z joint).
Exploratory seed block 3091000+ (not reused). SIMULATION ONLY."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ["OUT"] = os.path.join(HERE, "..", "rung11", "results")
sys.path.insert(0, os.path.join(HERE, "..", "rung11", "11b"))
import common11b as B  # noqa: E402

import jax  # noqa: E402
import numpy as np  # noqa: E402

TC, SECS = 3.0, 15.0
HIPZ = (4, 8)


def main():
    body = "humanoid"
    env = B.make_env(body)
    pol = B.policy_fn(env, body)
    roll = B.make_sched_rollout(env, pol, body)
    T, tc = B.steps(body, SECS), B.steps(body, TC)
    cases = [("payload", 1.5, 0, e) for e in range(17)] + [("weak", 0.7, a, 0) for a in range(17)] + \
            [("joint", 8.0, a, 0) for a in range(17) if a not in HIPZ]
    keys, schs = [], []
    for i, (kind, k, a, e) in enumerate(cases):
        sc = B.blank_schedule(env, T)
        B.apply_change(sc, slice(tc, T), env, body, kind, k, a)
        schs.append(sc); keys.append(jax.random.PRNGKey(3091000 + i))
    S, Bm, A, Z, UP, F = [np.asarray(x) for x in roll(jax.numpy.stack(keys), B.stack(schs))]
    rows = []
    for i, (kind, k, a, e) in enumerate(cases):
        ff = int(np.argmax(F[i])) if F[i].any() else -1
        rows.append(dict(kind=kind, size=k, actuator=a, fell_before_change=bool(0 <= ff < tc),
                         seconds_to_fall=(ff - tc) * B.BODY[body]["dt"] if ff >= tc else None))
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(dict(tc_s=TC, seconds=SECS, rows=rows), open(os.path.join(HERE, "results", "phase0_ttf.json"), "w"), indent=1)
    for kind in ("payload", "weak", "joint"):
        r = [x for x in rows if x["kind"] == kind and not x["fell_before_change"]]
        t = sorted(x["seconds_to_fall"] for x in r if x["seconds_to_fall"] is not None)
        print(f"{kind}: {len(t)}/{len(r)} fell; seconds to fall {[round(v, 2) for v in t]}")
        print("   by actuator:", [(x['actuator'], None if x['seconds_to_fall'] is None else round(x['seconds_to_fall'], 2)) for x in r])


if __name__ == "__main__":
    main()

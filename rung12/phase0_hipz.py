"""Rung 12 Phase 0 (exploratory): why did 4 of 24 Rung 11b humanoid test lifetimes show a huge
imagination-error rise under the joint (stiffness x4) change on a hip_z actuator?

Re-simulates the Rung 11b probe episodes (same seeds, same schedule code) for the joint-only body state of
  * the 4 flagged lifetimes (2700000, 2700002, 2700003, 2700006) and
  * every other 11b test lifetime whose joint change hit a non-hip_z actuator (controls),
and records per step: non-finite state, torso height, falls, max |joint velocity|, hip_z angle vs its range.
Also re-runs the flagged lifetimes' episodes at stiffness x8 and x1 (nominal) for contrast.
Writes rung12/results/phase0_hipz.json. Reads only Rung 11 / 11b files. SIMULATION ONLY.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ["OUT"] = os.path.join(HERE, "..", "rung11", "results")      # Rung 11 policy lives here (read only)
sys.path.insert(0, os.path.join(HERE, "..", "rung11", "11b"))
import common11b as B  # noqa: E402
C = B.C

import jax  # noqa: E402
import numpy as np  # noqa: E402

N_EP = int(os.environ.get("N_EP", "4"))
SECS = float(os.environ.get("SECS", "10"))
FLAGGED = (2700000, 2700002, 2700003, 2700006)


def main():
    body = "humanoid"
    env = B.make_env(body)
    pol = B.policy_fn(env, body)
    roll = B.make_sched_rollout(env, pol, body)
    specs = json.load(open(os.path.join(HERE, "..", "rung11", "11b", "results", body, "life_test.json")))
    trn = np.asarray(env.sys.actuator_trnid)[:, 0]
    import mujoco
    m = env.sys.mj_model
    aname = lambda a: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a)
    T = B.steps(body, SECS)
    nq = env.sys.q_size() if hasattr(env.sys, "q_size") else m.nq
    rows, keys, schs = [], [], []
    for s in specs:
        st = 1 if s["X"] == "joint" else (3 if s["Y"] == "joint" else None)
        if st is None:
            continue
        for k in ([4.0, 8.0, 1.0] if s["seed"] in FLAGGED else [4.0]):
            for e in range(N_EP):
                sc = B.blank_schedule(env, T)
                B.apply_change(sc, slice(0, T), env, body, "joint", k, s["act_joint"])
                schs.append(sc)
                keys.append(jax.random.PRNGKey(B.SEEDS["probe"] + 1000 * (s["seed"] % 100000) + 10 * st + e))
                rows.append(dict(seed=s["seed"], flagged=s["seed"] in FLAGGED, actuator=s["act_joint"], name=aname(s["act_joint"]),
                                 k=k, ep=e, joint=int(trn[s["act_joint"]])))
    out = []
    for b0 in range(0, len(keys), 32):
        sl = slice(b0, b0 + 32)
        res = roll(jax.numpy.stack(keys[sl]), B.stack(schs[sl]))
        S, Bm, A, Z, UP, F = [np.asarray(x) for x in res]
        for i, r in enumerate(rows[sl]):
            s_ = S[i]
            fin = np.isfinite(s_).all(-1)
            first_nf = int(np.argmin(fin)) if not fin.all() else -1
            fell = F[i]
            ff = int(np.argmax(fell)) if fell.any() else -1
            qpos = s_[:, :m.nq - 2]                     # proprio = q[2:], qd
            qd = s_[:, m.nq - 2:]
            jq = int(m.jnt_qposadr[r["joint"]]) - 2
            jd = int(m.jnt_dofadr[r["joint"]])
            lo, hi = m.jnt_range[r["joint"]]
            ok = fin.copy()
            ang = qpos[ok, jq] if ok.any() else np.array([np.nan])
            r.update(nonfinite_step=first_nf, first_fall_step=ff, n_fall_steps=int(fell.sum()),
                     min_z=float(np.nanmin(Z[i])), max_abs_qd=float(np.nanmax(np.abs(qd[ok]))) if ok.any() else None,
                     p99_abs_qd=float(np.nanpercentile(np.abs(qd[ok]), 99)) if ok.any() else None,
                     max_abs_joint_vel=float(np.nanmax(np.abs(qd[ok, jd]))) if ok.any() else None,
                     joint_angle_mean=float(np.nanmean(ang)), joint_angle_range=[float(lo), float(hi)],
                     frac_at_limit=float(np.mean((ang <= lo + 0.02) | (ang >= hi - 0.02))),
                     frac_upright=float(1 - fell.mean()))
            out.append(r)
        print(f"  {min(b0 + 32, len(keys))}/{len(keys)}", flush=True)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(dict(n_ep=N_EP, seconds=SECS, rows=out), open(os.path.join(HERE, "results", "phase0_hipz.json"), "w"), indent=1)
    for r in out:
        print(f"{r['seed']} {'FLAG' if r['flagged'] else '    '} {r['name']:>15} k{r['k']:<4} ep{r['ep']} nonfinite@{r['nonfinite_step']:>5} "
              f"fall@{r['first_fall_step']:>5} upright {r['frac_upright']:.2f} minz {r['min_z']:.2f} max|qd| {r['max_abs_qd']} "
              f"p99|qd| {r['p99_abs_qd']} jointvel {r['max_abs_joint_vel']} angle {r['joint_angle_mean']:.3f} atlimit {r['frac_at_limit']:.2f}")


if __name__ == "__main__":
    main()

"""Rung 11 Phase 0: retrain the Rung 10 policies (same PPO settings) and calibrate the control events
(push strength, sensor-delay latency and duration) BEFORE the pre-registration is written.

    python rung11/phase0_calibrate.py          # SCALE=smoke for a tiny CPU check

Rule (fixed here, before any calibration run):
  * Episodes: the frozen nominal policy on the nominal body, 20 s, one control event at t_c ~ U[8, 12] s,
    action noise 0.05, seeds from 2110000 (disjoint from Rung 10).
  * An episode counts if the body was upright at t_c. It PASSES if it stays upright until t_c + 8 s
    (Rung 10's scoring window). Episodes already fallen before t_c are excluded and counted.
  * Push rung m: horizontal torso force for 0.2 s, magnitude ~ U(m/3, m) x body weight, random direction
    (Rung 10 was m = 1.5). Delay rung (ms, s): sensor delay of round(ms / dt) control steps (at least 1),
    held for the given duration, then removed.
  * Ladders are ordered strongest first. The chosen value is the FIRST rung whose pass rate is >= 0.80 on
    BOTH bodies (point estimate; Wilson 95% CI logged). If no rung passes on both, nothing is chosen and
    the run reports that, so the PI can decide.
  * A no-event rung (same seeds scheme) is run too, as the baseline.
Writes <OUT>/phase0_calibration.json and per-body policy files. SIMULATION ONLY.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common11 as C  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

PUSH_LADDER = (1.5, 1.2, 0.9, 0.6, 0.45, 0.3, 0.15)              # max fraction of body weight
DELAY_LADDER = ((100, 2.0), (100, 1.0), (50, 2.0), (50, 1.0), (50, 0.5),
                (30, 2.0), (30, 1.0), (30, 0.5), (15, 1.0), (15, 0.5))   # (latency ms, duration s)
PASS = 0.80
N_PER_RUNG = 50 if C.SCALE == "full" else 4
N_NONE = 100 if C.SCALE == "full" else 4
PUSH_S = 0.2


def rung_list():
    out = [("none", None)]
    out += [("push", m) for m in PUSH_LADDER]
    out += [("delay", d) for d in DELAY_LADDER]
    return out


def delay_steps(body, ms):
    return max(1, int(round(ms / 1000 / C.BODY[body]["dt"])))


def episodes(body, env, kind, val, base_seed):
    T = C.steps(body, C.C10.T_SECONDS)
    W = float(np.asarray(env.sys.body_mass).sum()) * 9.81
    n = N_NONE if kind == "none" else N_PER_RUNG
    sch, meta = [], []
    for i in range(n):
        seed = base_seed + i
        r = np.random.default_rng(seed)
        tc = C.steps(body, r.uniform(*C.C10.TC_RANGE_S))
        s = C.blank_schedule(env, T)
        info = dict(seed=int(seed), tc=int(tc))
        if kind == "push":
            ang, frac = r.uniform(0, 2 * np.pi), r.uniform(val / 3, val)
            s["force"][tc:tc + C.steps(body, PUSH_S), :2] = np.array([np.cos(ang), np.sin(ang)]) * frac * W
            info.update(frac=float(frac))
        elif kind == "delay":
            ms, dur = val
            k = delay_steps(body, ms)
            s["delay"][tc:tc + C.steps(body, dur)] = k
            info.update(delay_steps=k, latency_ms_realized=k * C.BODY[body]["dt"] * 1000)
        sch.append(s); meta.append(info)
    return sch, meta


def score(body, fell, meta):
    ff = C.first_fall(fell)
    tc = np.array([m["tc"] for m in meta])
    end = tc + C.steps(body, C.C10.EVAL_END_S)
    pre = (ff >= 0) & (ff < tc)
    ok = ~pre & ((ff < 0) | (ff > end))
    n = int((~pre).sum()); k = int(ok.sum())
    return dict(n_counted=n, n_fallen_before_event=int(pre.sum()), n_pass=k,
                pass_rate=(k / n if n else float("nan")), wilson95=C.wilson(k, n),
                upright_full_episode=int((ff < 0).sum()), n_total=len(meta))


def main():
    sys.path.insert(0, os.path.join(C.HERE, "..", "rung10"))
    import phase1 as P10
    t_all = time.time()
    res = dict(scale=C.SCALE, device=str(jax.devices()[0]), rule=__doc__, pass_bar=PASS,
               push_ladder=PUSH_LADDER, delay_ladder=DELAY_LADDER, n_per_rung=N_PER_RUNG, n_none=N_NONE,
               action_noise=C.ACTION_NOISE, bodies={})
    for body in C.BODIES:
        t0 = time.time()
        rep = P10.train_policy(body)       # Rung 10's function and PPO settings; writes into rung11 OUT
        final = rep["curve"][-1]["eval_reward"] if rep.get("curve") else None
        print(f"  {body}: policy final eval reward {final}", flush=True)
        env = C.make_env(body)
        pol = C.policy_fn(env, body)
        roll = C.make_sched_rollout(env, pol, body)
        rows, base = {}, C.SEEDS11["control_cal"] + (0 if body == "ant" else 100000)
        for j, (kind, val) in enumerate(rung_list()):
            sch, meta = episodes(body, env, kind, val, base + 1000 * j)
            fell = []
            for b in range(0, len(sch), 128):
                keys = jnp.stack([jax.random.PRNGKey(m["seed"]) for m in meta[b:b + 128]])
                out = roll(keys, C.stack(sch[b:b + 128]))
                fell.append(np.asarray(out[5]))
            sc = score(body, np.concatenate(fell), meta)
            name = kind if kind == "none" else f"{kind}_{val}"
            rows[name] = dict(kind=kind, value=val, **sc,
                              delay_steps=(delay_steps(body, val[0]) if kind == "delay" else None))
            print(f"  {body} {name:>16}: pass {sc['n_pass']}/{sc['n_counted']} = {sc['pass_rate']:.2f}"
                  f"  (fallen before event {sc['n_fallen_before_event']})", flush=True)
        res["bodies"][body] = dict(policy_final_eval_reward=final, ppo=C.BODY[body]["ppo"],
                                   ppo_seconds=rep.get("train_seconds"), rungs=rows,
                                   seconds=time.time() - t0)
    chosen = {}
    for kind, ladder in (("push", PUSH_LADDER), ("delay", DELAY_LADDER)):
        chosen[kind] = None
        for v in ladder:
            name = f"{kind}_{v}"
            if all(res["bodies"][b]["rungs"][name]["pass_rate"] >= PASS for b in C.BODIES):
                chosen[kind] = v
                break
        print(f"  CHOSEN {kind}: {chosen[kind]}" + ("" if chosen[kind] is not None else
                                                    "  (no rung passes on every body: PI decision needed)"))
    res["chosen"] = chosen
    res["total_seconds"] = time.time() - t_all
    os.makedirs(C.OUT, exist_ok=True)
    json.dump(res, open(os.path.join(C.OUT, "phase0_calibration.json"), "w"), indent=1)
    print("PHASE 0 done")


if __name__ == "__main__":
    main()

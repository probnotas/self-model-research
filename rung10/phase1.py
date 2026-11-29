"""Phase 1: train (or reuse) one PPO policy per body, check adequacy, roll out every split.

    python rung10/phase1.py              # both bodies; SCALE=smoke for a tiny CPU check

Per body writes <OUT>/<body>/: policy_params.pkl, policy_report.json, rollouts_{train,calib,clf,test}.npz,
specs_*.json, phase1_log.json (config, seeds, wall time, device). SIMULATION ONLY.
"""
import json
import os
import pickle
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402


def train_policy(body):
    import jax
    from brax.training.agents.ppo import train as ppo
    if os.path.exists(C.policy_path(body)):
        print(f"  {body}: policy exists, reusing", flush=True)
        return json.load(open(os.path.join(C.out_dir(body), "policy_report.json")))
    env = C.make_env(body)
    curve = []
    t0 = time.time()

    def progress(step, m):
        r = float(m.get("eval/episode_reward", float("nan")))
        curve.append(dict(step=int(step), eval_reward=r, t=time.time() - t0))
        print(f"  {body} PPO step {step:>10}  eval reward {r:9.1f}", flush=True)
    _, params, _ = ppo.train(environment=env, progress_fn=progress, **C.BODY[body]["ppo"])
    pickle.dump(params, open(C.policy_path(body), "wb"))
    rep = dict(body=body, ppo=C.BODY[body]["ppo"], curve=curve, train_seconds=time.time() - t0,
               device=str(jax.devices()[0]))
    json.dump(rep, open(os.path.join(C.out_dir(body), "policy_report.json"), "w"), indent=1)
    return rep


def main():
    import jax
    for body in C.BODIES:
        t0 = time.time()
        rep = train_policy(body)
        log = dict(body=body, scale=C.SCALE, device=str(jax.devices()[0]), ppo_seconds=rep.get("train_seconds"),
                   seeds=C.SEEDS, conditions=C.conditions(body), action_noise=C.ACTION_NOISE, dt=C.BODY[body]["dt"],
                   delay_steps=C.BODY[body]["delay_steps"], t_seconds=C.T_SECONDS, tc_range_s=C.TC_RANGE_S)
        for split in ("calib", "train", "clf", "test"):
            t1 = time.time()
            data, sp = C.run(body, split)
            log[f"{split}_seconds"] = time.time() - t1
            if split == "calib":
                ok = C.upright_through(body, data, sp)
                full = data["fell_step"] < 0
                log["adequacy"] = dict(upright_full_20s=f"{int(full.sum())}/{len(sp)}",
                                       upright_through_eval=f"{int(ok.sum())}/{len(sp)}",
                                       adequate=bool(full.mean() >= 0.90))
                tier = ("adequate (>= 90%)" if full.mean() >= 0.9 else "70-90%: log in DEVIATIONS.md, still confirmatory"
                        if full.mean() >= 0.7 else "below 70%: EXPLORATORY ONLY (Amendment 1.3)")
                log["adequacy"]["tier"] = tier
                print(f"  {body} ADEQUACY: upright for the full episode {int(full.sum())}/{len(sp)} ({tier})", flush=True)
        log["total_seconds"] = time.time() - t0
        json.dump(log, open(os.path.join(C.out_dir(body), "phase1_log.json"), "w"), indent=1)
    print("PHASE 1 done")


if __name__ == "__main__":
    main()

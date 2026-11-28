"""Rung 9: can a self-model layer rescue sensor-delay failures? (see PREREGISTRATION.md)

    python rungs/rung9/rung9.py unittest     # delay 0: predictor must equal policy alone, bit for bit
    python rungs/rung9/rung9.py calibrate    # filter threshold, filter ON, delay 0, seeds 891000-891019
    python rungs/rung9/rung9.py main         # 4 arms x 4 delays x seeds 892000-892049 -> results/episodes.csv

Body, policy, self-model, start states and the success metric are imported unchanged
from experiments/rung-8-layer/rung8.py. Only the layer between sensor and policy differs.
SIMULATION ONLY.
"""
import csv
import json
import multiprocessing as mp
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
sys.path.insert(0, os.path.join(HERE, "..", "..", "experiments", "rung-8-layer"))
import rung8 as R  # noqa: E402

ARMS = ("policy", "filter", "predictor", "oracle")
DELAYS = (0, 1, 2, 4)                                  # control steps; x 50 ms
STEP_MS = int(round(1000 * 0.05))
CAL_SEEDS, TEST_SEEDS = range(891000, 891020), range(892000, 892050)
FIELDS = ["arm", "delay_steps", "delay_ms", "seed", "success", "fell", "tracking_err_deg", "final_abs_deg",
          "filter_hold_frac", "pred_err_mean", "raw_delayed_err_mean", "mean_abs_u_post"]


def policy(s):
    return R.planner.choose_action(R.model(), s)


def roll_forward(o, cmds):
    s = np.asarray(o, np.float32)
    for u in cmds:                                     # oldest first
        s = R.predict(s, u).astype(np.float32)
    return s


def episode(args):
    arm, delay, seed, tau = args
    torch.set_num_threads(1)
    env = R.make_env(seed)
    rng = np.random.default_rng(seed)
    r = R.config.START_RANGE
    env.unwrapped.state = np.array([rng.uniform(-r, r), rng.uniform(-r, r)])   # Rung 8 start
    np.random.seed(seed)
    obs, age = env.observe(), 0
    U, th, errs, pred_err, raw_err, holds = [], [], [], [], [], 0
    prev_obs = prev_u = None
    for t in range(R.T_MAX):
        if t == R.ONSET:
            env.perturb({"delay": delay})
        true_obs = env.unwrapped._get_obs()            # noise is "none": the undelayed sensor reading
        if t >= R.ONSET:
            raw_err.append(float(np.linalg.norm(obs - true_obs)))
        if arm == "oracle":
            u = policy(true_obs)
        elif arm == "predictor":
            s_hat = roll_forward(obs, U[len(U) - age:] if age else [])
            if t >= R.ONSET:
                pred_err.append(float(np.linalg.norm(s_hat - true_obs)))
            u = policy(s_hat)
        elif arm == "filter":
            hold = False
            if prev_obs is not None:
                e = float(np.linalg.norm(obs - R.predict(prev_obs, prev_u)))
                errs.append(e)
                hold = tau is not None and e > tau
            if hold:
                u = prev_u.copy(); holds += 1               # hold the last command, never zero torque
            else:
                u = policy(obs)
        else:
            u = policy(obs)
        prev_obs, prev_u = obs, u
        obs, *_ = env.step(u)
        age = len(env._buf) - 1 if env.delay else 0      # observation timestamp: steps since it was taken
        U.append(u); th.append(float(env.unwrapped.state[0]))
    a = np.abs(np.arctan2(np.sin(np.array(th)), np.cos(np.array(th))))
    return dict(arm=arm, delay_steps=delay, delay_ms=delay * STEP_MS, seed=seed,
                success=bool(a.max() < np.pi / 2 and (a[-R.HOLD:] <= R.TOL).all()), fell=bool(a.max() >= np.pi / 2),
                tracking_err_deg=float(np.rad2deg(a[R.ONSET:].mean())), final_abs_deg=float(np.rad2deg(a[-R.HOLD:].max())),
                filter_hold_frac=holds / R.T_MAX if arm == "filter" else "",
                pred_err_mean=float(np.mean(pred_err)) if pred_err else "",
                raw_delayed_err_mean=float(np.mean(raw_err)),
                mean_abs_u_post=float(np.mean(np.abs(np.array(U)[R.ONSET:]))),
                _errs=errs, _th=th, _u=[float(x[0]) for x in U])


def pool_run(jobs, label):
    out = []
    with mp.get_context("fork").Pool(4) as pool:
        for i, r in enumerate(pool.imap_unordered(episode, jobs, chunksize=1), 1):
            out.append(r)
            if i % 50 == 0 or i == len(jobs):
                print(f"  {label} {i}/{len(jobs)}", flush=True)
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    mode = sys.argv[1]
    if mode == "unittest":
        seeds = list(TEST_SEEDS)[:3]                    # behaviour check only; no metric is computed or kept
        res = pool_run([(a, 0, s, None) for a in ("policy", "predictor") for s in seeds], "unittest")
        get = lambda a, s: next(r for r in res if r["arm"] == a and r["seed"] == s)
        ok = all(get("policy", s)["_th"] == get("predictor", s)["_th"] and get("policy", s)["_u"] == get("predictor", s)["_u"]
                 for s in seeds)
        json.dump(dict(test="delay 0: predictor identical to policy alone (angles and commands, every step)",
                       seeds=seeds, passed=ok), open(os.path.join(OUT, "unit_test.json"), "w"), indent=1)
        print("UNIT TEST", "PASSED" if ok else "FAILED")
        sys.exit(0 if ok else 1)
    if mode == "calibrate":
        tau, rounds = None, []
        for i in range(5):
            res = pool_run([("filter", 0, s, tau) for s in CAL_SEEDS], f"calibrate round {i + 1}")
            e = np.concatenate([r["_errs"] for r in res])
            new = float(np.percentile(e, 99))
            rounds.append(dict(round=i + 1, tau_used=tau, tau_next=new, n_errors=int(len(e)),
                               success=f"{sum(r['success'] for r in res)}/{len(res)}",
                               hold_frac_mean=float(np.mean([r["filter_hold_frac"] for r in res]))))
            print(rounds[-1], flush=True)
            done = tau is not None and abs(new - tau) / tau < 0.05
            tau = new
            if done:
                break
        json.dump(dict(tau=tau, rule="99th percentile, filter ON, delay 0, iterated to <5% change or 5 rounds",
                       seeds=[CAL_SEEDS[0], CAL_SEEDS[-1]], rounds=rounds), open(os.path.join(OUT, "calibration.json"), "w"), indent=1)
        print("tau =", tau)
    if mode == "main":
        for f in ("PREREGISTRATION.md",):
            assert os.path.exists(os.path.join(HERE, f)), f"missing {f}"
        ut = json.load(open(os.path.join(OUT, "unit_test.json")))
        assert ut["passed"], "unit test has not passed; refusing to run"
        tau = json.load(open(os.path.join(OUT, "calibration.json")))["tau"]
        res = pool_run([(a, d, s, tau) for d in DELAYS for a in ARMS for s in TEST_SEEDS], "main")
        res.sort(key=lambda r: (r["delay_steps"], ARMS.index(r["arm"]), r["seed"]))
        with open(os.path.join(OUT, "episodes.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            for r in res:
                w.writerow({k: r[k] for k in FIELDS})
        print("saved results/episodes.csv")


if __name__ == "__main__":
    main()

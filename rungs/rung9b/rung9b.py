"""Rung 9b: where does the state predictor stop rescuing the policy? (see PREREGISTRATION.md)

    python rungs/rung9b/rung9b.py verify   # at 100/200 ms this path must equal Rung 9's, bit for bit
    python rungs/rung9b/rung9b.py main     # 4 arms x 5 delays x seeds 893000-893049 -> results/episodes.csv

Everything is Rung 9's (rungs/rung9/rung9.py): body, policy, self-model, arms, filter
threshold tau, start states, success metric, observation-age timestamps. Two additions,
both needed only for delays that are not whole 50 ms control steps:
  1. SubstepDelayEnv records the reading at every 5 ms physics sub-step, so a reading
     exactly d ms old can be delivered. Physics is unchanged (verified bit for bit).
  2. For a fractional age a, the predictor blends the floor(a)- and ceil(a)-step
     rollouts by the fraction, then renormalises (cos, sin). At whole ages it is
     Rung 9's predictor exactly.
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
sys.path.insert(0, os.path.join(HERE, "..", "rung9"))
import rung9 as N  # noqa: E402

R, ce = N.R, N.R.ce
ARMS = N.ARMS
DELAYS_MS = (100, 125, 150, 175, 200)
SUB_MS = 5                                             # dt 50 ms / 10 physics sub-steps
TEST_SEEDS = range(893000, 893050)
TAU = json.load(open(os.path.join(HERE, "..", "rung9", "results", "calibration.json")))["tau"]
FIELDS = ["arm", "delay_ms", "seed", "success", "fell", "tracking_err_deg", "final_abs_deg",
          "filter_hold_frac", "pred_err_mean", "raw_delayed_err_mean", "mean_abs_u_post"]


class SubstepDelayEnv(R.PerturbedCompliant):
    """PerturbedCompliant.step line for line, also recording the reading after every sub-step.
    delay_ms is switched on at the onset; the delivered reading is the one from
    max(now - delay_ms, onset): the same ramp as Rung 9's step buffer."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.delay_ms, self.hist, self.onset_idx = 0, None, 0

    def set_delay_ms(self, d):
        self.delay_ms, self.onset_idx = d, len(self.hist) - 1 if self.hist else 0

    def _reading(self, th, w):
        return np.array([np.cos(th), np.sin(th), w], dtype=np.float32)   # Pendulum-v1 _get_obs

    def step(self, action):
        base = self.env.unwrapped
        th, w = base.state
        if self.hist is None:
            self.hist = [self._reading(th, w)]
        if self.motor is None:
            self.motor = [float(th), float(w)]
        phi, phi_d = self.motor
        lim = base.max_torque * self.torque_mult
        u = float(np.clip(action, -lim, lim)[0])
        g, m, l = base.g, base.m, base.l
        h = base.dt / ce.N_SUBSTEPS
        for _ in range(ce.N_SUBSTEPS):
            d, d_dot = phi - th, phi_d - w
            tau_s = (self.k * d * (1.0 + ce.HYST * np.tanh(d * d_dot / ce.HYST_EPS))
                     + 2.0 * ce.SPRING_ZETA * np.sqrt(self.k * ce.J_MOTOR) * d_dot)
            phi_d += (u - tau_s - ce.B_MOTOR * phi_d) / ce.J_MOTOR * h
            phi += phi_d * h
            grav = np.sin(th) if self.tilt == 0.0 else np.sin(th - self.tilt)
            w += (3 * g / (2 * l) * grav + 3.0 / (m * l ** 2) * (tau_s + self.ext_torque)
                  - self.b_joint * w) * h
            w = float(np.clip(w, -base.max_speed, base.max_speed))
            th += w * h
            self.hist.append(self._reading(th, w))
        self.motor = [phi, phi_d]
        base.state = np.array([th, w])
        base.last_u = u
        now = len(self.hist) - 1
        if not self.delay_ms:
            return self._noisy(base._get_obs()), 0.0, False, False, {"age_steps": 0.0}
        idx = max(now - self.delay_ms // SUB_MS, self.onset_idx)
        return self.hist[idx], 0.0, False, False, {"age_steps": (now - idx) / ce.N_SUBSTEPS}


def make_env(seed):
    import gymnasium as gym
    env = SubstepDelayEnv(gym.make("Pendulum-v1", max_episode_steps=10 ** 6), R.CFG["stiffness"],
                          tuple(R.CFG["noise"]), noise_seed=seed + 1_000_000)
    env.reset(seed=seed)
    env.unwrapped.state = np.array([np.pi, 0.0])          # as rung8.make_env; overwritten by the start state
    return env


def predict_present(obs, age, U):
    """Rung 9 roll-forward for whole ages; floor/ceil blend for fractional ages."""
    n = int(np.floor(age + 1e-9)); frac = age - n
    s_n = N.roll_forward(obs, U[len(U) - n:] if n else [])
    if frac < 1e-9:
        return s_n
    s_up = N.roll_forward(obs, U[len(U) - (n + 1):])
    s = (1 - frac) * s_n + frac * s_up
    c = float(np.hypot(s[0], s[1])) or 1.0
    return np.array([s[0] / c, s[1] / c, s[2]], dtype=np.float32)


def episode(args):
    """rung9.episode, line for line, except: SubstepDelayEnv, set_delay_ms, fractional age."""
    arm, delay_ms, seed, tau = args
    torch.set_num_threads(1)
    env = make_env(seed)
    rng = np.random.default_rng(seed)
    r = R.config.START_RANGE
    env.unwrapped.state = np.array([rng.uniform(-r, r), rng.uniform(-r, r)])
    np.random.seed(seed)
    obs, age = env.observe(), 0.0
    U, th, pred_err, raw_err, holds = [], [], [], [], 0
    prev_obs = prev_u = None
    for t in range(R.T_MAX):
        if t == R.ONSET:
            env.set_delay_ms(delay_ms)
        true_obs = env.unwrapped._get_obs()
        if t >= R.ONSET:
            raw_err.append(float(np.linalg.norm(obs - true_obs)))
        if arm == "oracle":
            u = N.policy(true_obs)
        elif arm == "predictor":
            s_hat = predict_present(obs, age, U)
            if t >= R.ONSET:
                pred_err.append(float(np.linalg.norm(s_hat - true_obs)))
            u = N.policy(s_hat)
        elif arm == "filter":
            hold = False
            if prev_obs is not None:
                e = float(np.linalg.norm(obs - R.predict(prev_obs, prev_u)))
                hold = tau is not None and e > tau
            if hold:
                u = prev_u.copy(); holds += 1
            else:
                u = N.policy(obs)
        else:
            u = N.policy(obs)
        prev_obs, prev_u = obs, u
        obs, _, _, _, info = env.step(u)
        age = info["age_steps"]
        U.append(u); th.append(float(env.unwrapped.state[0]))
    a = np.abs(np.arctan2(np.sin(np.array(th)), np.cos(np.array(th))))
    return dict(arm=arm, delay_ms=delay_ms, seed=seed,
                success=bool(a.max() < np.pi / 2 and (a[-R.HOLD:] <= R.TOL).all()), fell=bool(a.max() >= np.pi / 2),
                tracking_err_deg=float(np.rad2deg(a[R.ONSET:].mean())), final_abs_deg=float(np.rad2deg(a[-R.HOLD:].max())),
                filter_hold_frac=holds / R.T_MAX if arm == "filter" else "",
                pred_err_mean=float(np.mean(pred_err)) if pred_err else "",
                raw_delayed_err_mean=float(np.mean(raw_err)),
                mean_abs_u_post=float(np.mean(np.abs(np.array(U)[R.ONSET:]))),
                _th=th, _u=[float(x[0]) for x in U])


def pool_run(fn, jobs, label):
    out = []
    with mp.get_context("fork").Pool(4) as pool:
        for i, r in enumerate(pool.imap_unordered(fn, jobs, chunksize=1), 1):
            out.append(r)
            if i % 50 == 0 or i == len(jobs):
                print(f"  {label} {i}/{len(jobs)}", flush=True)
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    mode = sys.argv[1]
    if mode == "verify":
        # Rung 9's own episode() vs this one, 100 and 200 ms (2 and 4 steps), every arm,
        # on 3 of Rung 9's CALIBRATION seeds (never test seeds). Plus raw physics check.
        import gymnasium as gym
        a = R.PerturbedCompliant(gym.make("Pendulum-v1", max_episode_steps=10 ** 6), R.CFG["stiffness"])
        b = SubstepDelayEnv(gym.make("Pendulum-v1", max_episode_steps=10 ** 6), R.CFG["stiffness"])
        a.reset(seed=0); b.reset(seed=0); rng = np.random.default_rng(0); worst = 0.0
        for _ in range(400):
            u = rng.uniform(-2, 2, size=1).astype(np.float32)
            a.step(u); b.step(u); worst = max(worst, float(np.abs(a.unwrapped.state - b.unwrapped.state).max()))
        seeds = list(N.CAL_SEEDS)[:3]
        old = pool_run(N.episode, [(arm, d // 50, s, TAU) for arm in ARMS for d in (100, 200) for s in seeds], "rung9 path")
        new = pool_run(episode, [(arm, d, s, TAU) for arm in ARMS for d in (100, 200) for s in seeds], "rung9b path")
        key = lambda r, d: (r["arm"], d, r["seed"])
        O = {key(r, r["delay_steps"] * 50): r for r in old}; Nn = {key(r, r["delay_ms"]): r for r in new}
        same = all(O[k]["_th"] == Nn[k]["_th"] and O[k]["_u"] == Nn[k]["_u"] for k in O)
        res = dict(physics_max_abs_state_diff=worst, episodes_identical_at_100_and_200ms=same,
                   n_episodes_compared=len(O), seeds=seeds, passed=bool(worst == 0.0 and same))
        json.dump(res, open(os.path.join(OUT, "verify.json"), "w"), indent=1)
        print(res)
        sys.exit(0 if res["passed"] else 1)
    if mode == "main":
        assert os.path.exists(os.path.join(HERE, "PREREGISTRATION.md")), "missing PREREGISTRATION.md"
        assert json.load(open(os.path.join(OUT, "verify.json")))["passed"], "verification has not passed"
        res = pool_run(episode, [(a, d, s, TAU) for d in DELAYS_MS for a in ARMS for s in TEST_SEEDS], "main")
        res.sort(key=lambda r: (r["delay_ms"], ARMS.index(r["arm"]), r["seed"]))
        with open(os.path.join(OUT, "episodes.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            for r in res:
                w.writerow({k: r[k] for k in FIELDS})
        print("saved results/episodes.csv")


if __name__ == "__main__":
    main()

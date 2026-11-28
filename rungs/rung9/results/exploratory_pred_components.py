"""EXPLORATORY (not pre-registered): which state components does the predictor get right?
Predictor arm, delay 2, first 5 test seeds; per-component error of the rolled-forward state
and of the raw delayed observation against the true current state, steps 50-499."""
import json, os, sys
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
import rung9 as N
R = N.R
out = []
for seed in list(N.TEST_SEEDS)[:5]:
    torch.set_num_threads(1)
    env = R.make_env(seed); rng = np.random.default_rng(seed); r = R.config.START_RANGE
    env.unwrapped.state = np.array([rng.uniform(-r, r), rng.uniform(-r, r)]); np.random.seed(seed)
    obs, age, U = env.observe(), 0, []
    ang = lambda o: np.arctan2(o[1], o[0])
    e = dict(pred_angle=[], raw_angle=[], pred_vel=[], raw_vel=[])
    for t in range(R.T_MAX):
        if t == R.ONSET: env.perturb({"delay": 2})
        true = env.unwrapped._get_obs()
        s_hat = N.roll_forward(obs, U[len(U) - age:] if age else [])
        if t >= R.ONSET:
            d = lambda a, b: abs(np.arctan2(np.sin(a - b), np.cos(a - b)))
            e["pred_angle"].append(np.rad2deg(d(ang(s_hat), ang(true)))); e["raw_angle"].append(np.rad2deg(d(ang(obs), ang(true))))
            e["pred_vel"].append(abs(s_hat[2] - true[2])); e["raw_vel"].append(abs(obs[2] - true[2]))
        u = N.policy(s_hat); U.append(u)
        obs, *_ = env.step(u); age = len(env._buf) - 1 if env.delay else 0
    out.append({k: float(np.mean(v)) for k, v in e.items()} | dict(seed=seed))
mean = {k: float(np.mean([o[k] for o in out])) for k in ("pred_angle", "raw_angle", "pred_vel", "raw_vel")}
json.dump(dict(note="EXPLORATORY, not pre-registered", per_seed=out, mean=mean), open(os.path.join(HERE, "exploratory_pred_components.json"), "w"), indent=1)
print(json.dumps(mean, indent=1))

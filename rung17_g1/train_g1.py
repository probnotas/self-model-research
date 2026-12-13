"""Rung 17 step 1: train the G1 walking policy with MuJoCo Playground 0.2.0's own env and tuned PPO settings
(G1JoystickFlatTerrain, domain randomization on). SIMULATION ONLY. Writes /workspace/g1_out/g1_walk_params.pkl
and g1_train.json (eval reward curve). Skips if the params file exists."""
import functools, json, os, pickle, sys, time
import jax
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import train as ppo
from mujoco_playground import registry, wrapper
from mujoco_playground.config import locomotion_params

OUT = os.environ.get("OUT", "/workspace/g1_out"); os.makedirs(OUT, exist_ok=True)
NAME = "G1JoystickFlatTerrain"
P = os.path.join(OUT, "g1_walk_params.pkl")
if os.path.exists(P):
    print("params exist, skipping"); sys.exit(0)
env_cfg = registry.get_default_config(NAME)
env_cfg.impl = "jax"        # playground 0.2.0 defaults to warp; we run the MJX (JAX) backend
env = registry.load(NAME, config=env_cfg)
cfg = locomotion_params.brax_ppo_config(NAME)
if os.environ.get("SMOKE") == "1":
    cfg.num_timesteps, cfg.num_evals, cfg.num_envs, cfg.batch_size = 200_000, 2, 256, 64
kw = dict(cfg); nf = kw.pop("network_factory")
curve, t0 = [], time.time()

def progress(step, m):
    r = float(m["eval/episode_reward"]); curve.append((int(step), r, time.time() - t0))
    print(f"  G1 PPO step {int(step):>11d}  eval reward {r:8.2f}  episode length {float(m.get('eval/avg_episode_length', 0)):6.1f}  t {time.time()-t0:6.0f}s", flush=True)

make_inf, params, _ = ppo.train(environment=env, eval_env=registry.load(NAME, config=env_cfg), progress_fn=progress,
                                wrap_env_fn=wrapper.wrap_for_brax_training,
                                randomization_fn=registry.get_domain_randomizer(NAME),
                                network_factory=functools.partial(ppo_networks.make_ppo_networks, **nf), seed=17, **kw)
pickle.dump(params, open(P, "wb"))
json.dump(dict(env=NAME, curve=curve, seconds=time.time() - t0, device=str(jax.devices()[0]), ppo={k: str(v) for k, v in kw.items()},
               network=dict(nf)), open(os.path.join(OUT, "g1_train.json"), "w"), indent=1)
print("G1 TRAIN done")

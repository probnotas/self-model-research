"""Rung 23: train one walking policy (h1, go1, anymal, ant) with Playground / Brax PPO in MJX. SIMULATION ONLY.
    python train_legs23.py h1            SMOKE=1 for a tiny run
Writes OUT/r23_<name>.pkl (params) and .json (reward curve), plus a checkpoint at every evaluation."""
import functools, json, os, pickle, sys, time
import jax, jax.numpy as jnp
from brax.training.agents.ppo import networks as nets
from brax.training.agents.ppo import train as ppo

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
OUT = os.environ.get("OUT", "/workspace/r23_out"); os.makedirs(OUT, exist_ok=True)
SMOKE = os.environ.get("SMOKE") == "1"
name = sys.argv[1]
P = os.path.join(OUT, f"r23_{name}.pkl")
if os.path.exists(P):
    print(name, "exists, skipping"); sys.exit(0)
extra = {}
if name == "ant":
    from brax.envs.ant import Ant

    class SteadyAnt(Ant):
        """Brax's Ant paid for steady walking: speed counts up to 1.5 m/s, sideways motion costs, and tipping over ends
        the episode. With the standard reward (speed only) it ran at 3 m/s, flipped, and failed acceptance."""
        def step(self, state, action):
            s = super().step(state, action)
            q, v = s.pipeline_state.q, s.metrics["x_velocity"]
            up = 1 - 2 * (q[4] ** 2 + q[5] ** 2)
            r = s.reward - v + 2 * jnp.minimum(v, 1.5) - 0.5 * jnp.abs(s.metrics["y_velocity"]) + 0.5 * up
            return s.replace(reward=r, done=jnp.where(up < 0.3, 1.0, s.done))
    env = SteadyAnt(backend="mjx")
    kw = dict(num_timesteps=int(os.environ.get("ANT_STEPS", 50_000_000)), num_evals=10, num_envs=4096, batch_size=2048, num_minibatches=32, episode_length=1000, reward_scaling=10,
              normalize_observations=True, action_repeat=1, unroll_length=5, num_updates_per_batch=4, discounting=0.97, learning_rate=3e-4, entropy_cost=1e-2)
    ev = SteadyAnt(backend="mjx")
else:
    from mujoco_playground import registry, wrapper
    from mujoco_playground.config import locomotion_params
    from mujoco_playground._src.locomotion.go1 import randomize
    if name == "anymal":
        import anymal23
        env, ev, cfgname, rand = anymal23.make(), anymal23.make(), "Go1JoystickFlatTerrain", randomize.domain_randomize
    else:
        cfgname = dict(h1="H1JoystickGaitTracking", go1="Go1JoystickFlatTerrain")[name]
        c = registry.get_default_config(cfgname); c.impl = "jax"
        if name == "h1":                       # one gait: forward walking, the frequency and foot height used in the rollouts
            c.gait_frequency, c.foot_height = [1.25, 1.25], [0.15, 0.15]
            c.command_config.lin_vel_x = [0.0, 1.2]
        env, ev, rand = registry.load(cfgname, config=c), registry.load(cfgname, config=c), registry.get_domain_randomizer(cfgname)
    kw = dict(locomotion_params.brax_ppo_config(cfgname))
    nf = dict(kw.pop("network_factory"))
    if not isinstance(env.observation_size, dict):
        nf.pop("policy_obs_key", None); nf.pop("value_obs_key", None)
    extra = dict(network_factory=functools.partial(nets.make_ppo_networks, **nf), wrap_env_fn=wrapper.wrap_for_brax_training, randomization_fn=rand)
if SMOKE:
    kw.update(num_timesteps=20_000, num_evals=2, num_envs=64, batch_size=32, num_minibatches=2, unroll_length=5, num_updates_per_batch=1, episode_length=100, num_resets_per_eval=1)
    extra["num_eval_envs"] = 8
curve, t0 = [], time.time()


def progress(step, m):
    curve.append((int(step), float(m["eval/episode_reward"]), float(m.get("eval/avg_episode_length", 0)), time.time() - t0))
    print(f"  {name} step {int(step):>11d} reward {curve[-1][1]:9.2f} length {curve[-1][2]:6.1f} t {curve[-1][3]:5.0f}s", flush=True)


def keep(step, mk, params):
    pickle.dump(jax.device_get(params), open(P + ".part", "wb"))


_, params, _ = ppo.train(environment=env, eval_env=ev, progress_fn=progress, policy_params_fn=keep, seed=23, **kw, **extra)
pickle.dump(jax.device_get(params), open(P, "wb"))
json.dump(dict(name=name, curve=curve, seconds=time.time() - t0, device=str(jax.devices()[0]), ppo={k: str(v) for k, v in kw.items()}), open(P[:-3] + "json", "w"), indent=1)
print("TRAINED", name, flush=True)

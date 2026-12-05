"""Rung 12 fallback policy: "stand and hold balance" (PREREG_12.md, Phase 2).

Environment = the stock Brax body (same physics, observation and action scaling as the walking policy) with:
  * reward  = healthy bonus - control cost - VEL_W x horizontal torso speed  (stand still, stay up);
    terminates when the body falls (Rung 10/11 fall rule: torso below fall_z, non-finite, or Ant flipped);
  * resets  = with probability P_BANK, a state taken from the WALKING policy's own episodes (nominal and
    failing-change episodes, upright states only, bank seeds), so the fallback learns to take over mid-stride;
    otherwise Brax's own reset;
  * pushes  = with probability 0.5 per episode, one torso push of U(0.1, 0.3) x body weight for 0.2 s at a
    random step in the first 600 steps (Rung 11 calibration);
  * domain randomization over the SAME change ranges as the test (one per training body, Brax's
    DomainRandomizationVmapWrapper): none, torso payload x U(1, p), one random actuator's gear x U(g, 1), or one
    random allowed joint's stiffness and damping x U(1, k), each with probability 1/4; (p, g, k) = the failing
    sizes in common12.CHANGE. Hip_z joints are excluded on the humanoid (Phase 0).
PPO hyperparameters = the walking policy's (rung10/common.py), separate PPO seed. SIMULATION ONLY.
"""
import json
import os
import pickle
import time

import jax
import jax.numpy as jnp
import numpy as np

import common12 as C

P_BANK = 0.8
PUSH_WINDOW = 600
REWARD = dict(humanoid=dict(healthy=5.0, ctrl=0.1, vel=0.1, zmax=2.0), ant=dict(healthy=1.0, ctrl=0.5, vel=1.0, zmax=1.0))
WARM_START = dict(humanoid=True, ant=False)   # DEVIATIONS #2: humanoid fallback starts from the walking policy's weights
STEPS = dict(humanoid=30_000_000, ant=20_000_000) if C.FULL else dict(humanoid=60_000, ant=60_000)


def fallback_path(body):
    return os.path.join(C.out_dir(body), "fallback_params.pkl")


def make_env(body, bank_q, bank_qd):
    from brax import envs
    base_cls = type(envs.get_environment(body, backend="mjx"))
    B, R = C.BODY[body], REWARD[body]
    scale = B["scale_action"]

    class Fallback(base_cls):
        def __init__(self, **kw):
            super().__init__(backend="mjx", **kw)
            self._bq, self._bqd = jnp.asarray(bank_q), jnp.asarray(bank_qd)
            self._W = float(np.asarray(self.sys.body_mass).sum()) * 9.81
            self._ps = C.steps(body, C.PUSH_S)

        def _obs(self, ps, ctrl):
            return C.get_obs(self, ps, ctrl)

        def reset(self, rng):
            st = super().reset(rng)
            _, r1, r2, r3, r4, r5, r6 = jax.random.split(rng, 7)
            i = jax.random.randint(r1, (), 0, self._bq.shape[0])
            use = jax.random.uniform(r2) < P_BANK
            q = jnp.where(use, self._bq[i], st.pipeline_state.q)
            qd = jnp.where(use, self._bqd[i], st.pipeline_state.qd)
            ps = self.pipeline_init(q, qd)
            ang = jax.random.uniform(r5, (), minval=0, maxval=2 * jnp.pi)
            frac = jax.random.uniform(r6, (), minval=C.PUSH_MAX / 3, maxval=C.PUSH_MAX)
            f = jnp.array([jnp.cos(ang), jnp.sin(ang), 0.0]) * frac * self._W
            pt = jnp.where(jax.random.uniform(r4) < 0.5, jax.random.randint(r3, (), 0, PUSH_WINDOW), -10 ** 6)
            info = dict(st.info, t=jnp.array(0, jnp.int32), push_t=pt.astype(jnp.int32), push_f=f)
            return st.replace(pipeline_state=ps, obs=self._obs(ps, jnp.zeros(self.action_size)), info=info)

        def step(self, state, action):
            t, pt = state.info["t"], state.info["push_t"]
            ctrl = C.to_ctrl(self, body, action) if scale else action
            ps0 = state.pipeline_state
            on = (t >= pt) & (t < pt + self._ps)
            xf = jnp.zeros_like(ps0.xfrc_applied).at[B["torso"], :3].set(jnp.where(on, state.info["push_f"], 0.0))
            ps = self.pipeline_step(ps0.replace(xfrc_applied=xf), ctrl)
            z, up = ps.q[2], 1 - 2 * (ps.q[4] ** 2 + ps.q[5] ** 2)
            ok = (z >= B["fall_z"]) & (z <= R["zmax"]) & jnp.isfinite(z) & jnp.all(jnp.isfinite(ps.qd))
            if B["flip"]:
                ok = ok & (up > 0)
            v = (ps.q[:2] - ps0.q[:2]) / self.dt
            reward = R["healthy"] - R["ctrl"] * jnp.sum(jnp.square(action)) - R["vel"] * jnp.sqrt(jnp.sum(v ** 2) + 1e-8)
            reward = jnp.where(jnp.isfinite(reward), reward, 0.0)
            obs = jnp.nan_to_num(self._obs(ps, ctrl))
            return state.replace(pipeline_state=ps, obs=obs, reward=reward, done=1.0 - ok.astype(jnp.float32),
                                 info=dict(state.info, t=t + 1))

    return Fallback()


def randomization_fn(body):
    env = C.make_env(body)
    nu, nbody, njnt, nv = env.sys.nu, env.sys.nbody, env.sys.njnt, env.sys.nv
    trn, dofadr = jnp.asarray(np.asarray(env.sys.actuator_trnid)[:, 0]), jnp.asarray(np.asarray(env.sys.jnt_dofadr))
    allowed = jnp.asarray([a for a in range(nu) if a not in C.JOINT_EXCLUDE[body]])
    ch, torso = C.CHANGE[body], C.BODY[body]["torso"]

    def fn(sys, rng):
        @jax.vmap
        def one(k):
            k1, k2, k3, k4, k5, k6 = jax.random.split(k, 6)
            typ = jax.random.randint(k1, (), 0, 4)
            pm = jax.random.uniform(k2, (), minval=1.0, maxval=ch["payload"])
            mass = jnp.ones(nbody).at[torso].set(jnp.where(typ == 1, pm, 1.0))
            a = jax.random.randint(k3, (), 0, nu)
            gm = jax.random.uniform(k4, (), minval=ch["weak"], maxval=1.0)
            gear = jnp.ones(nu).at[a].set(jnp.where(typ == 2, gm, 1.0))
            aj = allowed[jax.random.randint(k5, (), 0, allowed.shape[0])]
            jm = jax.random.uniform(k6, (), minval=1.0, maxval=ch["joint"])
            j = trn[aj]
            stiff = jnp.ones(njnt).at[j].set(jnp.where(typ == 3, jm, 1.0))
            damp = jnp.ones(nv).at[dofadr[j]].set(jnp.where(typ == 3, jm, 1.0))
            return (sys.body_mass * mass, sys.body_inertia * mass[:, None], sys.actuator_gear * gear[:, None],
                    sys.jnt_stiffness * stiff, sys.dof_damping * damp)
        bm, bi, ag, js, dd = one(rng)
        in_axes = jax.tree_util.tree_map(lambda x: None, sys)
        in_axes = in_axes.tree_replace({"body_mass": 0, "body_inertia": 0, "actuator_gear": 0, "jnt_stiffness": 0, "dof_damping": 0})
        sys = sys.tree_replace({"body_mass": bm, "body_inertia": bi, "actuator_gear": ag, "jnt_stiffness": js, "dof_damping": dd})
        return sys, in_axes
    return fn


def train(body, bank_q, bank_qd):
    from brax.training.agents.ppo import train as ppo
    path = fallback_path(body)
    rep_path = os.path.join(C.out_dir(body), "fallback_report.json")
    if os.path.exists(path):
        print(f"  {body}: fallback policy exists, reusing", flush=True)
        return json.load(open(rep_path))
    env = make_env(body, bank_q, bank_qd)
    cfg = dict(C.BODY[body]["ppo"])
    cfg.update(num_timesteps=STEPS[body], seed=C.SEEDS["fallback_ppo"])
    curve, t0 = [], time.time()

    def progress(step, m):
        r = float(m.get("eval/episode_reward", float("nan")))
        L = float(m.get("eval/avg_episode_length", float("nan")))
        curve.append(dict(step=int(step), eval_reward=r, eval_episode_length=L, t=time.time() - t0))
        print(f"  {body} fallback PPO step {step:>10}  eval reward {r:9.1f}  episode length {L:7.1f}", flush=True)
    if WARM_START[body]:     # policy + observation normalizer from the walker; value function trained fresh (new reward)
        cfg.update(restore_params=pickle.load(open(C.walk_policy_path(body), "rb")), restore_value_fn=False)
    _, params, _ = ppo.train(environment=env, progress_fn=progress, randomization_fn=randomization_fn(body), **cfg)
    cfg.pop("restore_params", None)
    pickle.dump(params, open(path, "wb"))
    rep = dict(body=body, ppo=cfg, curve=curve, train_seconds=time.time() - t0, p_bank=P_BANK, reward=REWARD[body],
               bank_states=int(len(bank_q)), device=str(jax.devices()[0]))
    json.dump(rep, open(rep_path, "w"), indent=1)
    return rep

"""ANYmal C walking environment: Playground 0.2.0's Go1 joystick task on Menagerie's ANYmal C (Playground has no ANYmal).
Same observations, rewards and domain randomization; only the robot, its gains and the torque-cost scale differ."""
import jax.numpy as jp
import mujoco
import numpy as np
from mujoco import mjx
from mujoco_playground._src import mjx_env
from mujoco_playground._src.locomotion.go1 import joystick as J

FEET = ["LF", "RF", "LH", "RH"]
KP, KD, ARMATURE = 100.0, 2.0, 0.05


def model(visual=False):
    s = mujoco.MjSpec.from_file(str(mjx_env.MENAGERIE_PATH / "anybotics_anymal_c" / "scene_mjx.xml"))
    if not visual:
        for g in list(s.geoms):
            if g.type == mujoco.mjtGeom.mjGEOM_MESH:
                s.delete(g)
    base = s.body("base")
    base.add_site(name="imu")
    for f in FEET:
        b = s.body(f"{f}_SHANK")
        g = [g for g in b.geoms if g.type == mujoco.mjtGeom.mjGEOM_SPHERE][0]
        g.name, g.contype, g.conaffinity = f, 0, 1            # feet touch the floor only
        b.add_site(name=f, pos=g.pos)
    for g in s.geoms:
        if g.name != "floor" and g.name not in FEET:
            g.contype = g.conaffinity = 0
    fl = s.geom("floor"); fl.contype, fl.conaffinity = 1, 0
    S, O = mujoco.mjtSensor, mujoco.mjtObj
    imu = lambda n, t: s.add_sensor(name=n, type=t, objtype=O.mjOBJ_SITE, objname="imu")
    for n, t in dict(gyro=S.mjSENS_GYRO, local_linvel=S.mjSENS_VELOCIMETER, accelerometer=S.mjSENS_ACCELEROMETER, position=S.mjSENS_FRAMEPOS,
                     upvector=S.mjSENS_FRAMEZAXIS, forwardvector=S.mjSENS_FRAMEXAXIS, global_linvel=S.mjSENS_FRAMELINVEL,
                     global_angvel=S.mjSENS_FRAMEANGVEL, orientation=S.mjSENS_FRAMEQUAT).items():
        imu(n, t)
    for f in FEET:
        s.add_sensor(name=f"{f}_global_linvel", type=S.mjSENS_FRAMELINVEL, objtype=O.mjOBJ_SITE, objname=f)
    k = s.keys[0]; k.name, k.ctrl = "home", list(np.array(k.qpos)[7:])
    return s.compile()


class AnymalJoystick(J.Joystick):
    def __init__(self, config):
        mjx_env.MjxEnv.__init__(self, config, None)
        m = self._mj_model = model()
        m.opt.timestep, m.opt.ccd_iterations = config.sim_dt, 20
        # Menagerie's MJX file has no motor inertia, which blew up in training (NaN reward); values as in Playground's robots
        m.dof_armature[6:], m.opt.impratio, m.opt.iterations, m.opt.ls_iterations = ARMATURE, 1, 2, 5
        m.dof_damping[6:], m.actuator_gainprm[:, 0], m.actuator_biasprm[:, 1] = config.Kd, config.Kp, -config.Kp
        self._mjx_model = mjx.put_model(m, impl=config.impl)
        self._xml_path, self._imu_site_id = "", m.site("imu").id
        # what Go1's _post_init sets, with ANYmal's names
        self._init_q = jp.array(m.keyframe("home").qpos)
        self._default_pose = jp.array(m.keyframe("home").qpos[7:])
        self._lowers, self._uppers = m.jnt_range[1:].T
        self._soft_lowers, self._soft_uppers = self._lowers * .95, self._uppers * .95
        self._torso_body_id = m.body("base").id
        self._torso_mass = m.body_subtreemass[self._torso_body_id]
        self._feet_site_id = np.array([m.site(f).id for f in FEET])
        self._floor_geom_id = m.geom("floor").id
        self._feet_geom_id = np.array([m.geom(f).id for f in FEET])
        adr = [m.sensor_adr[m.sensor(f"{f}_global_linvel").id] for f in FEET]
        self._foot_linvel_sensor_adr = jp.array([list(range(a, a + 3)) for a in adr])
        self._cmd_a, self._cmd_b = jp.array(config.command_config.a), jp.array(config.command_config.b)
        self._feet_r = 0.03

    def _contact(self, data):
        return data.site_xpos[self._feet_site_id][:, 2] < self._feet_r + 0.003

    def step(self, state, action):
        """Go1's step, with foot contact read from foot height (this model has no contact sensors)."""
        import jax
        if self._config.pert_config.enable:
            state = self._maybe_apply_perturbation(state)
        data = mjx_env.step(self.mjx_model, state.data, self._default_pose + action * self._config.action_scale, self.n_substeps)
        i = state.info
        contact = self._contact(data)
        first = (i["feet_air_time"] > 0.0) * (contact | i["last_contact"])
        i["feet_air_time"] += self.dt
        i["swing_peak"] = jp.maximum(i["swing_peak"], data.site_xpos[self._feet_site_id][..., -1])
        obs, done = self._get_obs(data, i), self._get_termination(data) | (data.qpos[2] < 0.25)
        rw = self._get_reward(data, action, i, state.metrics, done, first, contact)
        rw = {k: v * self._config.reward_config.scales[k] for k, v in rw.items()}
        reward = jp.clip(sum(rw.values()) * self.dt, 0.0, 10000.0)
        i["last_last_act"], i["last_act"] = i["last_act"], action
        i["steps_until_next_cmd"] -= 1
        i["rng"], k1, k2 = jax.random.split(i["rng"], 3)
        new = i["steps_until_next_cmd"] <= 0
        i["command"] = jp.where(new, self.sample_command(k1, i["command"]), i["command"])
        i["steps_until_next_cmd"] = jp.where(done | new, jp.round(jax.random.exponential(k2) * 5.0 / self.dt).astype(jp.int32), i["steps_until_next_cmd"])
        i["feet_air_time"] *= ~contact
        i["last_contact"] = contact
        i["swing_peak"] *= ~contact
        for k, v in rw.items():
            state.metrics[f"reward/{k}"] = v
        state.metrics["swing_peak"] = jp.mean(i["swing_peak"])
        return state.replace(data=data, obs=obs, reward=reward, done=done.astype(reward.dtype))


def make():
    c = J.default_config()
    c.impl, c.Kp, c.Kd = "jax", KP, KD
    s = c.reward_config.scales
    s.torques, s.energy = s.torques / 4, s.energy / 8          # ANYmal is about 4 times heavier than the Go1
    return AnymalJoystick(c)

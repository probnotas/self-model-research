"""Rung 23: the six legged bodies. SIMULATION ONLY. Walking policies are trained in MJX (train_legs23.py, or Rung 17's
for the G1) and run here in plain CPU MuJoCo on the same models.

Records "obs" (what a real robot can read: joint encoders, commanded joint targets, IMU gyro, accelerometer and
orientation) apart from "gt" (body velocity, contacts, falls: used only to train the velocity estimator on training
seeds, to report its error, and to count falls)."""
import os, pickle
import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
POL = os.environ.get("POL23", os.path.join(HERE, "..", "..", "brax_ant", "g1_models_backup"))
BODY = ["weak", "damp", "weak_s", "damp_s"]
WORLD = ["patch", "floor", "push", "onefoot"]
CONDS = ["healthy"] + BODY + WORLD
VX, PATCH_R, PRE = 0.8, 1.0, 50
ACTION_NOISE = 0.05
LEGGED = ["g1", "g1_carry", "h1", "go1", "anymal", "ant"]
FILES = dict(g1="g1_walk_params.pkl", g1_carry="g1_walk_params.pkl", h1="r23_h1.pkl", go1="r23_go1.pkl", anymal="r23_anymal.pkl", ant="r23_ant.pkl")


class Policy:
    """Brax PPO policy (swish MLP, tanh of the mean) in numpy."""
    def __init__(self, path):
        norm, pol = pickle.load(open(path, "rb"))[:2]
        get = lambda x: np.asarray(x["state"] if isinstance(x, dict) else x, np.float64)
        self.mean, self.std = get(norm.mean), get(norm.std)
        p = pol["params"]
        self.L = [(np.asarray(p[k]["kernel"], np.float64), np.asarray(p[k]["bias"], np.float64)) for k in sorted(p, key=lambda s: int(s.split("_")[-1]))]

    def __call__(self, o):
        x = (o - self.mean) / self.std
        for i, (W, b) in enumerate(self.L):
            x = x @ W + b
            if i < len(self.L) - 1:
                x = x / (1 + np.exp(-np.clip(x, -60, 60)))
        return np.tanh(x[: len(x) // 2])


def rot(q):
    R = np.zeros(9); mujoco.mju_quat2Mat(R, q); return R.reshape(3, 3)


class Legged:
    def __init__(self, name):
        self.name, self.kind = name, "g1" if name.startswith("g1") else name
        self.pol = Policy(os.path.join(POL, FILES[name]))
        self.pairs, self.zmin, self.upmin, self.scale = None, 0.45, 0.3, 0.5
        getattr(self, "_" + self.kind)()
        m = self.m
        if not hasattr(self, "nsub"):
            self.nsub = int(round(self.DT / m.opt.timestep))
        self.trn = m.actuator_trnid[:, 0].copy()
        self.qa, self.va = m.jnt_qposadr[self.trn], m.jnt_dofadr[self.trn]
        self.n = m.nu
        self.kp0, self.bp0, self.damp0 = m.actuator_gainprm[:, 0].copy(), m.actuator_biasprm[:, 1].copy(), m.dof_damping.copy()
        self.D = np.maximum(-m.actuator_biasprm[:, 2], 0) + self.damp0[self.va]
        self.W = float(m.body_mass.sum()) * 9.81
        self.acc = m.sensor_adr[[i for i in range(m.nsensor) if m.sensor_type[i] == mujoco.mjtSensor.mjSENS_ACCELEROMETER][0]]
        if self.pairs is None:                                  # make each foot's own friction the one that counts
            fl = m.geom("floor").id
            for g in np.concatenate(self.feet):
                m.geom_friction[g] = m.geom_friction[fl] if m.geom_priority[fl] >= m.geom_priority[g] else m.geom_friction[g]
                if m.geom_priority[fl] > m.geom_priority[g]:
                    m.geom_solref[g], m.geom_solimp[g], m.geom_condim[g] = m.geom_solref[fl], m.geom_solimp[fl], m.geom_condim[fl]
                m.geom_priority[g] = 5
            self.fr0 = m.geom_friction.copy()
        else:
            self.fr0 = m.pair_friction.copy()

    # ------------------------------------------------------------ bodies
    def _playground(self, env, prefix_legs):
        from mujoco_playground import registry
        c = registry.get_default_config(env); c.impl = "jax"
        e = registry.load(env, config=c)
        self.m, self.DT = e.mj_model, float(c.ctrl_dt)
        self.q0 = np.array(e._init_q, float)
        self.pose, self.scale = np.array(e._default_pose, float), float(c.action_scale)
        names = [self.m.actuator(i).name for i in range(self.m.nu)]
        self.groups = [[i for i, n in enumerate(names) if n.startswith(p) and not any(k in n for k in ("shoulder", "elbow", "wrist"))] for p in prefix_legs]
        return e

    def _g1(self):
        self._playground("G1JoystickFlatTerrain", ("left_", "right_"))
        nm = [self.m.pair(i).name for i in range(self.m.npair)]
        self.pairs = [[nm.index("left_foot_floor")], [nm.index("right_foot_floor")]]
        self.foot_sites = [self.m.site(s).id for s in ("left_foot", "right_foot")]
        self.torso = 1
        if self.name == "g1_carry":            # arms held out in front as if carrying a box, and moving
            nm = [self.m.actuator(i).name for i in range(self.m.nu)]
            self.arm = {nm.index(f"{s}_{j}_joint"): v for s, sg in (("left", 1), ("right", -1)) for j, v in
                        dict(shoulder_pitch=-0.5, shoulder_roll=0.2 * sg, shoulder_yaw=0.0, elbow=0.6, wrist_roll=0.0, wrist_pitch=0.0, wrist_yaw=0.0).items()}

    def _h1(self):
        self._playground("H1JoystickGaitTracking", ("left_", "right_"))
        g = lambda s: [self.m.geom(f"{s}_foot{i}").id for i in (1, 2, 3)]
        self.feet, self.foot_sites, self.torso, self.zmin = [g("left"), g("right")], [0, 1], 1, 0.55
        # The training environment reads "foot on floor" at sensordata[sensor id], not at the sensor's address. The policy
        # learned with those values, so its controller input is reproduced as it was. Not used by any feature.
        self.gy = self.m.sensor_adr[self.m.sensor("gyro").id]          # as trained: the raw gyro sensor and the up-axis in world coordinates
        self.found = [[self.m.sensor(f"{s}_foot{i}_floor_found").id for i in (1, 2, 3)] for s in ("left", "right")]

    def _go1(self):
        e = self._playground("Go1JoystickFlatTerrain", ("FR", "FL", "RR", "RL"))
        self.feet = [[self.m.geom(f).id] for f in ("FR", "FL", "RR", "RL")]
        self.foot_sites, self.torso, self.zmin = list(e._feet_site_id), 1, 0.12

    def _anymal(self):
        import anymal23
        e = anymal23.make()
        c = e._config
        self.m, self.DT, self.q0, self.pose, self.scale = e.mj_model, float(c.ctrl_dt), np.array(e._init_q, float), np.array(e._default_pose, float), float(c.action_scale)
        names = [self.m.actuator(i).name for i in range(self.m.nu)]
        F = anymal23.FEET
        self.groups = [[i for i, n in enumerate(names) if n.startswith(p)] for p in F]
        self.feet, self.foot_sites = [[self.m.geom(f).id] for f in F], [self.m.site(f).id for f in F]
        self.torso, self.zmin = 1, 0.25

    def _ant(self):
        import brax
        s = mujoco.MjSpec.from_file(os.path.join(os.path.dirname(brax.__file__), "envs", "assets", "ant.xml"))
        t = s.body("torso"); t.add_site(name="imu")
        s.add_sensor(name="accelerometer", type=mujoco.mjtSensor.mjSENS_ACCELEROMETER, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="imu")
        self.m = m = s.compile()
        m.opt.iterations, m.opt.ls_iterations = 1, 4            # the solver settings Brax trains the Ant with
        m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_EULERDAMP)
        self.DT, self.scale, self.pose = 0.05, 1.0, np.zeros(m.nu)
        self.q0 = np.array(m.numeric_data[m.numeric("init_qpos").adr[0]:][:m.nq], float)
        jn = [m.jnt(j).name for j in m.actuator_trnid[:, 0]]
        self.groups = [[i for i, n in enumerate(jn) if n.endswith(k)] for k in "1234"]
        self.feet = [[m.geom(f"{k}_foot_geom").id] for k in ("left", "right", "third", "fourth")]
        self.torso, self.zmin, self.upmin, self.foot_sites = 1, 0.2, -2.0, None

    # ------------------------------------------------------------ controller inputs (the controller, not the features)
    def pobs(self, d, st, cmd):
        R = rot(d.qpos[3:7])
        if self.kind == "ant":
            return np.r_[d.qpos[2:], d.qvel]
        lin, gyro, grav = R.T @ d.qvel[:3], d.qvel[3:6], -R[2]
        q, qd = d.qpos[7:] - self.pose, d.qvel[6:]
        if self.kind == "g1":
            q, qd = q.copy(), qd.copy()
            if self.name == "g1_carry":        # the policy is shown its arms where it expects them
                a = list(self.arm); q[a], qd[a] = st["a"][a] * self.scale, 0.0
            return np.r_[lin, gyro, grav, cmd, q, qd, st["a"], np.cos(st["ph"]), np.sin(st["ph"])]
        if self.kind == "h1":
            con = [bool((d.sensordata[i] > 0).any()) for i in self.found]
            return np.r_[d.sensordata[self.gy:self.gy + 3], R[:, 2], q, qd, st["a1"], cmd, qd, d.qpos[7:] - st["mt"], con, np.cos(st["ph1"]), np.sin(st["ph1"]), st["gf"], 0, st["fh"]]
        return np.r_[lin, gyro, grav, q, qd, st["a1"], cmd]

    @staticmethod
    def touch(d, g):
        return bool(np.any(d.contact.geom[:d.ncon] == g)) if d.ncon else False

    def set_friction(self, mult):
        m = self.m
        if self.pairs is not None:
            for p, k in zip(self.pairs, mult):
                m.pair_friction[p, :2] = self.fr0[p, :2] * k
        else:
            for g, k in zip(self.feet, mult):
                m.geom_friction[g, 0] = self.fr0[g, 0] * k

    def restore(self):
        m = self.m
        m.actuator_gainprm[:, 0], m.actuator_biasprm[:, 1], m.dof_damping[:] = self.kp0, self.bp0, self.damp0
        self.set_friction(np.ones(len(self.groups)))

    def foot_xy(self, d):
        return d.site_xpos[self.foot_sites, :2] if self.foot_sites is not None else d.geom_xpos[[f[0] for f in self.feet], :2]

    def rollout(self, sp, T, strength):
        """sp: seed, cond, tc, joint (= leg index), ramp (s). A fall ends the walk; later steps are NaN."""
        m, n = self.m, self.n
        rng = np.random.default_rng(sp["seed"])
        fang, c, leg, tc = rng.uniform(0, 2 * np.pi), sp["cond"].replace("_s", ""), sp["joint"], sp["tc"]
        a_ = strength.get(c)
        self.restore()
        d = mujoco.MjData(m)
        d.qpos[:] = self.q0; yaw0 = rng.uniform(-np.pi, np.pi) if self.kind not in ("ant", "h1") else 0.0
        if self.kind == "ant":
            d.qpos[:] += rng.uniform(-.1, .1, m.nq); d.qvel[:] = 0.1 * rng.normal(size=m.nv); d.qpos[3:7] /= np.linalg.norm(d.qpos[3:7])
        else:
            qy = np.array([np.cos(yaw0 / 2), 0, 0, np.sin(yaw0 / 2)]); r = np.zeros(4)
            mujoco.mju_mulQuat(r, qy, self.q0[3:7]); d.qpos[3:7] = r
            d.qpos[7:] += rng.uniform(-.05, .05, m.nq - 7)
            d.ctrl[:] = self.q0[7:]
        mujoco.mj_forward(m, d)
        st = dict(a=np.zeros(n), a1=np.zeros(n), ph=np.array([0, np.pi]), ph1=np.array([0, np.pi]), mt=np.zeros(n), gf=1.25, fh=0.15)
        dph = 2 * np.pi * self.DT * (1.375 if self.kind == "g1" else 1.25)
        aph = rng.uniform(0, 2 * np.pi, 2)
        O = {k: np.full((T, w), np.nan, np.float32) for k, w in dict(q=n, u=n, gyro=3, acc=3, grav=3).items()}
        G = {k: np.full((T, w), np.nan, np.float32) for k, w in dict(vel=3, xy=2, contact=len(self.groups)).items()}
        fell, pm, pc, u = -1, np.zeros(2), np.zeros(2), np.array([1.0, 0])
        acc = d.sensordata[self.acc:self.acc + 3].copy()
        PREn = int(round(PRE * 0.02 / self.DT))
        for t in range(T):
            R = rot(d.qpos[3:7]); xy = d.qpos[:2].copy()
            if d.qpos[2] < self.zmin or R[2, 2] < self.upmin or not np.isfinite(d.qpos).all():
                fell = t; break
            if t == tc - PREn: pm = xy
            if t == tc:
                pc = xy; u = (xy - pm) / max(np.linalg.norm(xy - pm), 1e-6)
            on = t >= tc
            g = 0.0 if not on else 1.0 if not sp["ramp"] else min(1.0, (t - tc) * self.DT / sp["ramp"])
            inside = lambda p: ((p - pc) @ u >= -PATCH_R) & (np.abs((p - pc) @ np.array([u[1], -u[0]])) <= PATCH_R)
            if on and c == "weak":
                k = 1 - g * (1 - a_); j = self.groups[leg]; m.actuator_gainprm[j, 0] = self.kp0[j] * k; m.actuator_biasprm[j, 1] = self.bp0[j] * k
            elif on and c == "damp":
                j = self.groups[leg]; m.dof_damping[self.va[j]] = self.damp0[self.va[j]] + g * a_ * self.D[j]
            elif on and c == "floor":
                self.set_friction(np.full(len(self.groups), a_))
            elif on and c in ("patch", "onefoot"):
                f = inside(self.foot_xy(d)); f = f & (np.arange(len(f)) == leg) if c == "onefoot" else f
                self.set_friction(np.where(f, a_, 1.0))
            elif c == "push":
                d.xfrc_applied[self.torso, :2] = a_ * self.W * np.array([np.cos(fang), np.sin(fang)]) if on and inside(xy) else 0.0
            yaw = np.arctan2(R[1, 0], R[0, 0]); err = np.arctan2(np.sin(yaw0 - yaw), np.cos(yaw0 - yaw))
            cmd = np.array([VX if abs(err) < 0.35 else 0.2, 0.0, np.clip(2 * err, -1, 1)])
            act = self.pol(self.pobs(d, st, cmd))
            act = np.clip(act + ACTION_NOISE * rng.normal(size=n), -1, 1)
            if self.kind == "h1":
                tgt = np.clip(d.ctrl + act * self.scale, m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1])
            else:
                tgt = self.pose + act * self.scale
            if self.name == "g1_carry":
                for i, (j, v) in enumerate(self.arm.items()):
                    tgt[j] = self.pose[j] * 0 + v + 0.15 * np.sin(2 * np.pi * 0.4 * t * self.DT + aph[i % 2]) * (i % 7 in (0, 3))
            O["q"][t], O["u"][t], O["gyro"][t], O["acc"][t], O["grav"][t] = d.qpos[self.qa], tgt, d.qvel[3:6], acc, -R[2]
            G["vel"][t], G["xy"][t] = R.T @ d.qvel[:3], xy
            st["a1"], st["ph1"] = st["a"], st["ph"]               # the environments show the action before last (and phase)
            st["a"], st["mt"] = act, tgt
            d.ctrl[:] = tgt
            acc = np.zeros(3)
            for _ in range(self.nsub):
                mujoco.mj_step(m, d); acc += d.sensordata[self.acc:self.acc + 3] / self.nsub
            st["ph"] = np.fmod(st["ph"] + dph + np.pi, 2 * np.pi) - np.pi
        self.restore()
        G["fell"] = np.array(fell)
        return O, G

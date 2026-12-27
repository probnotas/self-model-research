"""Rung 23: the six arms. SIMULATION ONLY. Plain CPU MuJoCo, Menagerie models at Playground 0.2.0's pinned commit.
Controller: inverse kinematics at each waypoint, minimum-jerk joint motion between waypoints, the model's own position
servos (PD). Task: a repeating pick-and-place cycle between two stations, targets re-drawn every cycle.

Records "obs" (what a real arm can read: joint encoders, commanded joint targets) apart from "gt" (never a feature)."""
import os
import mujoco
import numpy as np

DT = 0.02
ARMS = dict(  # model file, end-effector body, rated payload (kg, maker's data sheet), number of arm joints
    panda=("franka_emika_panda/panda.xml", "hand", 3.0, 7),
    wx250s=("trossen_wx250s/wx250s.xml", "wx250s/gripper_link", 0.25, 6),
    so100=("trs_so_arm100/so_arm100.xml", "Fixed_Jaw", 0.20, 5),
    iiwa14=("kuka_iiwa_14/iiwa14.xml", "link7", 14.0, 7),
    sawyer=("rethink_robotics_sawyer/sawyer.xml", "right_l6", 4.0, 7),
    ur5e=("universal_robots_ur5e/ur5e.xml", "wrist_3_link", 5.0, 6))
BODY = ["weak", "damp", "stick", "weak_s", "damp_s", "stick_s"]
WORLD = ["force", "obstacle"]
CONDS = ["healthy"] + BODY + WORLD + ["load"]
SEG_S = dict(transit=1.6, reach=0.9, dwell=0.3)
PARK = np.array([0.0, 0.0, -5.0])
NOMINAL, HEAVY = 0.1, 0.5                    # carried object, share of rated payload: expected / heavier than expected


def menagerie():
    from mujoco_playground._src import mjx_env
    return str(mjx_env.MENAGERIE_PATH)


class Arm:
    def __init__(self, name):
        f, ee, pay, n = ARMS[name]
        self.name, self.n, self.payload = name, n, pay
        s = mujoco.MjSpec.from_file(os.path.join(menagerie(), f))
        for g in s.geoms:
            g.contype = g.conaffinity = 0     # only the end-effector ball can touch the obstacle
        e = s.body(ee)
        obj = e.add_body(name="object", pos=[0, 0, 0.0])
        obj.add_geom(name="ee_ball", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.03, 0, 0], contype=2, conaffinity=2,
                     mass=1e-3, condim=1)
        ob = s.worldbody.add_body(name="obstacle", pos=PARK.tolist(), gravcomp=1)
        for k, ax in enumerate(np.eye(3)):
            ob.add_joint(name=f"ob{k}", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=ax.tolist(), stiffness=1.0, damping=1.0)
        ob.add_geom(name="ob_ball", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.04, 0, 0], contype=2, conaffinity=2, mass=0.3, condim=1)
        self.key = np.array(s.keys[0].qpos, float) if len(s.keys) else None
        for k in list(s.keys):
            s.delete(k)
        self.m = m = s.compile()
        m.opt.timestep = 0.002
        self.nsub = int(round(DT / m.opt.timestep))
        self.ee, self.ob = m.body("object").id, m.body("obstacle").id
        self.obq = m.jnt_qposadr[m.joint("ob0").id]
        self.obv = m.jnt_dofadr[m.joint("ob0").id]
        self.jid = m.actuator_trnid[:n, 0].copy()
        self.qa, self.va = m.jnt_qposadr[self.jid], m.jnt_dofadr[self.jid]
        self.lo, self.hi = m.jnt_range[self.jid].T.copy()
        free = m.jnt_limited[self.jid] == 0
        self.lo[free], self.hi[free] = -np.pi, np.pi
        self.kp0, self.bp0, self.kd0 = m.actuator_gainprm[:, 0].copy(), m.actuator_biasprm[:, 1].copy(), m.actuator_biasprm[:, 2].copy()
        self.damp0, self.fl0 = m.dof_damping.copy(), m.dof_frictionloss.copy()
        self.D = -self.kd0[:n] + self.damp0[self.va]                       # total joint damping, servo + mechanical
        d = mujoco.MjData(m)
        d.qpos[:len(self.key)] = self.key
        self.home_ctrl = np.array([d.qpos[m.jnt_qposadr[m.actuator_trnid[a, 0]]] if m.actuator_trntype[a] == 0 else 0.0 for a in range(m.nu)])
        mujoco.mj_forward(m, d)
        self.base = d.xpos[self.jid_body(0)].copy()
        # reach: longest shoulder to end-effector distance seen over random poses
        r, rng = [], np.random.default_rng(0)
        for _ in range(2000):
            d.qpos[self.qa] = rng.uniform(self.lo, self.hi); mujoco.mj_kinematics(m, d)
            r.append(np.linalg.norm(d.xpos[self.ee] - d.xpos[self.jid_body(1)]))
        self.reach = float(np.percentile(r, 99.5))
        d.qpos[self.qa] = self.key[self.qa]; mujoco.mj_kinematics(m, d)
        self.shoulder = d.xpos[self.jid_body(1)].copy()
        v = d.xpos[self.ee] - self.base
        self.az = float(np.arctan2(v[1], v[0]))
        self._ik = mujoco.MjData(m)

    def jid_body(self, j):
        return self.m.jnt_bodyid[self.jid[j]]

    # ------------------------------------------------------------ kinematics (nominal model, known to a real arm)
    def ik(self, x, q0, it=80):
        m, d = self.m, self._ik
        q, J = q0.copy(), np.zeros((3, m.nv))
        for _ in range(it):
            d.qpos[:len(self.key)] = self.key; d.qpos[self.qa] = q
            mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
            err = x - d.xpos[self.ee]
            if np.linalg.norm(err) < 1e-3:
                return q
            mujoco.mj_jacBody(m, d, J, None, self.ee)
            Jq = J[:, self.va]
            K = Jq.T @ np.linalg.inv(Jq @ Jq.T + 1e-4 * self.reach ** 2 * np.eye(3))
            step = K @ err + (np.eye(self.n) - K @ Jq) @ (0.05 * (self.key[self.qa] - q))
            q = np.clip(q + np.clip(step, -0.2, 0.2), self.lo + 0.03, self.hi - 0.03)
        return None

    def fk(self, q):
        d = self._ik
        d.qpos[:len(self.key)] = self.key; d.qpos[self.qa] = q
        mujoco.mj_kinematics(self.m, d)
        return d.xpos[self.ee].copy()

    def cyl(self, r, az, h):
        return self.shoulder + self.reach * np.array([r * np.cos(self.az + az), r * np.sin(self.az + az), h])

    def plan(self, rng, T):
        """Joint-target trajectory (T, n) and whether the object is held at each step."""
        for _ in range(200):                                                     # two reachable stations
            s = [(rng.uniform(0.40, 0.65), sg * rng.uniform(0.35, 0.8), rng.uniform(-0.25, 0.05)) for sg in rng.permutation([-1, 1])]
            up = rng.uniform(0.15, 0.25)
            q, ok = self.key[self.qa].copy(), True
            for r, az, h in s:
                for hh in (h + up, h):
                    q2 = self.ik(self.cyl(r, az, hh), q); ok &= q2 is not None
                    if not ok: break
                    q = q2
                if not ok: break
            if ok:
                break
        assert ok, f"{self.name}: no reachable stations"
        U, held, q, have, segs = [], [], self.key[self.qa].copy(), 0, []
        while len(U) < T:
            for leg in (0, 1):                                                   # 0 = go and pick, 1 = carry and place
                r, az, h = s[leg]
                r, az, h = r + rng.uniform(-.04, .04), az + rng.uniform(-.08, .08), h + rng.uniform(-.04, .04)
                carrying = leg == 1
                for kind, hh in (("transit", h + up), ("reach", h), ("dwell", h), ("reach", h + up)):
                    n = int(round(SEG_S[kind] * rng.uniform(0.9, 1.15) / DT))
                    q2 = self.ik(self.cyl(r, az, hh), q)
                    q2 = q if q2 is None else q2
                    x = np.arange(1, n + 1) / n
                    w = 10 * x ** 3 - 15 * x ** 4 + 6 * x ** 5
                    if kind == "transit":
                        segs.append((len(U), n, q.copy(), q2.copy()))
                    U += list(q + w[:, None] * (q2 - q)); held += [carrying] * n
                    if kind == "dwell":
                        carrying = leg == 0
                    q = q2
        return np.array(U[:T]), np.array(held[:T]), segs

    # ------------------------------------------------------------ one episode
    def rollout(self, sp, T, strength):
        """sp: seed, cond, tc (onset step), joint, ramp (s, 0 = sudden). Returns obs (encoders, commands) and gt."""
        m, n = self.m, self.n
        rng = np.random.default_rng(sp["seed"])
        U, held, segs = self.plan(rng, T)
        fdir = rng.normal(size=3); fdir /= np.linalg.norm(fdir)
        c, j, tc = sp["cond"].replace("_s", ""), sp["joint"], sp["tc"]
        a = strength.get(c)
        a = a[j] if c == "stick" else a             # friction is set per joint, relative to its normal servo torque
        self.restore()
        d = mujoco.MjData(m)
        d.qpos[:len(self.key)] = self.key; d.qpos[self.qa] = U[0]; d.ctrl[:] = self.home_ctrl
        ob_at = None
        if c == "obstacle":                 # on the path of the first full transit after the change, in the middle third
            k = next(i for i, sg in enumerate(segs) if sg[0] >= tc)
            t0, L, qa, qb = segs[k]
            ob_at = self.fk(qa + rng.uniform(0.35, 0.65) * (qb - qa)) + rng.normal(size=3) * 0.01
            m.jnt_stiffness[m.joint("ob0").id:m.joint("ob0").id + 3] = a / 0.05       # force a at 5 cm of push
            m.dof_damping[self.obv:self.obv + 3] = 2 * np.sqrt(0.3 * a / 0.05)
        Q, F = np.zeros((T, n), np.float32), np.zeros((T, 1), np.float32)
        for t in range(T):
            Q[t] = d.qpos[self.qa]
            on = t >= tc
            g = 0.0 if not on else 1.0 if not sp["ramp"] else min(1.0, (t - tc) * DT / sp["ramp"])
            if c == "weak":
                k = 1 - g * (1 - a); m.actuator_gainprm[j, 0] = self.kp0[j] * k; m.actuator_biasprm[j, 1] = self.bp0[j] * k
            elif c == "damp":
                m.dof_damping[self.va[j]] = self.damp0[self.va[j]] + g * a * self.D[j]
            elif c == "stick":
                m.dof_frictionloss[self.va[j]] = self.fl0[self.va[j]] + g * a
            elif c == "force" and on:
                d.xfrc_applied[self.ee, :3] = a * fdir
            elif c == "obstacle" and t == tc:
                d.qpos[self.obq:self.obq + 3] = ob_at - PARK; m.qpos_spring[self.obq:self.obq + 3] = ob_at - PARK
            mass = self.payload * (HEAVY if c == "load" and on else NOMINAL) if held[t] else 1e-3
            m.body_mass[self.ee] = mass
            d.ctrl[:n] = U[t]
            mujoco.mj_step(m, d, self.nsub)
            F[t] = d.ncon > 0
        assert np.isfinite(Q).all(), f"{self.name} {sp}"
        self.restore()
        return dict(q=Q, u=U.astype(np.float32)), dict(touch=F, held=held[:, None].astype(np.float32))

    def restore(self):
        m = self.m
        m.actuator_gainprm[:, 0], m.actuator_biasprm[:, 1] = self.kp0, self.bp0
        m.dof_damping[:], m.dof_frictionloss[:] = self.damp0, self.fl0
        m.body_mass[self.ee] = 1e-3; m.qpos_spring[self.obq:self.obq + 3] = 0

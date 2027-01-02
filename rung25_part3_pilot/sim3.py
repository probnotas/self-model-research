"""Part 3 pilot: Rung 23's simulators with a LIST of events per episode. SIMULATION ONLY.
With one event the output is bit-identical to the frozen rollout (simcheck in run3.py). ev = dict(c, joint, tc, ramp); a fault stays until the end."""
import numpy as np, mujoco
import core25 as Q
from core25 import D
import legs23, arms23
from legs23 import rot, PATCH_R, PRE, VX, ACTION_NOISE
from arms23 import DT, PARK, NOMINAL

gain = lambda e, t, dt: 0.0 if t < e["tc"] else 1.0 if not e["ramp"] else min(1.0, (t - e["tc"]) * dt / e["ramp"])


def legs(B, seed, T, evs, S):
    assert B.kind == "g1"; m, n = B.m, B.n; rng = np.random.default_rng(seed); E = []
    for k, e in enumerate(evs):
        f = (rng if k == 0 else np.random.default_rng([seed, 99, k])).uniform(0, 2 * np.pi); E.append(dict(e, c=e["c"].replace("_s", ""), fang=f, pm=np.zeros(2), pc=np.zeros(2), u=np.array([1.0, 0])))
    if not evs: rng.uniform(0, 2 * np.pi)
    B.restore(); d = mujoco.MjData(m); d.qpos[:] = B.q0; yaw0 = rng.uniform(-np.pi, np.pi); qy = np.array([np.cos(yaw0 / 2), 0, 0, np.sin(yaw0 / 2)]); r = np.zeros(4)
    mujoco.mju_mulQuat(r, qy, B.q0[3:7]); d.qpos[3:7] = r; d.qpos[7:] += rng.uniform(-.05, .05, m.nq - 7); d.ctrl[:] = B.q0[7:]; mujoco.mj_forward(m, d)
    st = dict(a=np.zeros(n), a1=np.zeros(n), ph=np.array([0, np.pi]), ph1=np.array([0, np.pi]), mt=np.zeros(n), gf=1.25, fh=0.15); dph = 2 * np.pi * B.DT * 1.375; rng.uniform(0, 2 * np.pi, 2)
    O = {k: np.full((T, w), np.nan, np.float32) for k, w in dict(q=n, u=n, gyro=3, acc=3, grav=3).items()}; G = {k: np.full((T, w), np.nan, np.float32) for k, w in dict(vel=3, xy=2).items()}
    fell, acc, PREn, L = -1, d.sensordata[B.acc:B.acc + 3].copy(), int(round(PRE * 0.02 / B.DT)), len(B.groups)
    for t in range(T):
        R = rot(d.qpos[3:7]); xy = d.qpos[:2].copy()
        if d.qpos[2] < B.zmin or R[2, 2] < B.upmin or not np.isfinite(d.qpos).all(): fell = t; break
        for e in E:
            c, tc = e["c"], e["tc"]; a_ = S.get(c); on = t >= tc; g = gain(e, t, B.DT)
            if t == tc - PREn: e["pm"] = xy
            if t == tc: e["pc"] = xy; e["u"] = (xy - e["pm"]) / max(np.linalg.norm(xy - e["pm"]), 1e-6)
            u, pc = e["u"], e["pc"]; inside = lambda p: ((p - pc) @ u >= -PATCH_R) & (np.abs((p - pc) @ np.array([u[1], -u[0]])) <= PATCH_R)
            if on and c == "weak": k = 1 - g * (1 - a_); j = B.groups[e["joint"]]; m.actuator_gainprm[j, 0] = B.kp0[j] * k; m.actuator_biasprm[j, 1] = B.bp0[j] * k
            elif on and c == "damp": j = B.groups[e["joint"]]; m.dof_damping[B.va[j]] = B.damp0[B.va[j]] + g * a_ * B.D[j]
            elif on and c == "floor": B.set_friction(np.full(L, a_))
            elif on and c in ("patch", "onefoot"):
                f = inside(B.foot_xy(d)); f = f & (np.arange(len(f)) == e["joint"]) if c == "onefoot" else f; B.set_friction(np.where(f, a_, 1.0))
            elif c == "push": d.xfrc_applied[B.torso, :2] = a_ * B.W * np.array([np.cos(e["fang"]), np.sin(e["fang"])]) if on and inside(xy) else 0.0
        yaw = np.arctan2(R[1, 0], R[0, 0]); err = np.arctan2(np.sin(yaw0 - yaw), np.cos(yaw0 - yaw)); cmd = np.array([VX if abs(err) < 0.35 else 0.2, 0.0, np.clip(2 * err, -1, 1)])
        act = B.pol(B.pobs(d, st, cmd)); act = np.clip(act + ACTION_NOISE * rng.normal(size=n), -1, 1); tgt = B.pose + act * B.scale
        O["q"][t], O["u"][t], O["gyro"][t], O["acc"][t], O["grav"][t] = d.qpos[B.qa], tgt, d.qvel[3:6], acc, -R[2]; G["vel"][t], G["xy"][t] = R.T @ d.qvel[:3], xy
        st["a1"], st["ph1"] = st["a"], st["ph"]; st["a"], st["mt"] = act, tgt; d.ctrl[:] = tgt; acc = np.zeros(3)
        for _ in range(B.nsub): mujoco.mj_step(m, d); acc += d.sensordata[B.acc:B.acc + 3] / B.nsub
        st["ph"] = np.fmod(st["ph"] + dph + np.pi, 2 * np.pi) - np.pi
    B.restore(); G["fell"] = np.array(fell); return O, G


def arm(B, seed, T, evs, S):
    m, n = B.m, B.n; rng = np.random.default_rng(seed); U, held, segs = B.plan(rng, T); E = []; ob = m.joint("ob0").id
    for k, e in enumerate(evs):
        r = rng if k == 0 else np.random.default_rng([seed, 99, k]); f = r.normal(size=3); f /= np.linalg.norm(f); c = e["c"].replace("_s", ""); a = S.get(c); E.append(dict(e, c=c, a=a[e["joint"]] if c == "stick" else a, fdir=f, r=r))
    B.restore(); d = mujoco.MjData(m); d.qpos[:len(B.key)] = B.key; d.qpos[B.qa] = U[0]; d.ctrl[:] = B.home_ctrl
    for e in E:
        if e["c"] == "obstacle":
            k = next(i for i, sg in enumerate(segs) if sg[0] >= e["tc"]); t0, L, qa, qb = segs[k]; e["at"] = B.fk(qa + e["r"].uniform(0.35, 0.65) * (qb - qa)) + e["r"].normal(size=3) * 0.01
            m.jnt_stiffness[ob:ob + 3] = e["a"] / 0.05; m.dof_damping[B.obv:B.obv + 3] = 2 * np.sqrt(0.3 * e["a"] / 0.05)
    Qs, F = np.zeros((T, n), np.float32), np.zeros((T, 1), np.float32)
    for t in range(T):
        Qs[t] = d.qpos[B.qa]
        for e in E:
            c, a, j = e["c"], e["a"], e["joint"]; on = t >= e["tc"]; g = gain(e, t, DT)
            if c == "weak": k = 1 - g * (1 - a); m.actuator_gainprm[j, 0] = B.kp0[j] * k; m.actuator_biasprm[j, 1] = B.bp0[j] * k
            elif c == "damp": m.dof_damping[B.va[j]] = B.damp0[B.va[j]] + g * a * B.D[j]
            elif c == "stick": m.dof_frictionloss[B.va[j]] = B.fl0[B.va[j]] + g * a
            elif c == "force" and on: d.xfrc_applied[B.ee, :3] = a * e["fdir"]
            elif c == "obstacle" and t == e["tc"]: d.qpos[B.obq:B.obq + 3] = e["at"] - PARK; m.qpos_spring[B.obq:B.obq + 3] = e["at"] - PARK
        m.body_mass[B.ee] = B.payload * NOMINAL if held[t] else 1e-3; d.ctrl[:n] = U[t]; mujoco.mj_step(m, d, B.nsub); F[t] = d.ncon > 0
    assert np.isfinite(Qs).all(); B.restore(); return dict(q=Qs, u=U.astype(np.float32)), dict(touch=F)


def rollout(b, seed, T, evs, S): return (legs if D.is_leg(b) else arm)(D.body(b), seed, T, evs, S)

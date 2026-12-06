"""Phase 3c: a MuJoCo scene made closer to the DROID REAL "setup room" holdout, and 20 plain episodes in it.

Simulation only (MuJoCo Menagerie: Franka Panda without hand + Robotiq 2F-85, laptop CPU). No RoboJEPA output was
used to choose anything here. The changes from Phase 3b (sim_smoke_menagerie.py) were fixed by looking at real
frames from 3 holdout episodes (seeded random draw, numpy default_rng(2027)), and are listed in PHASE3.md 6:
  1. Gripper: Robotiq 2F-85 (what DROID uses) instead of the Franka hand.
  2. Video shape: 16:9 at 640x360, like DROID's 1280x720. The official eval transform then squashes it to
     240x320 exactly as it does DROID frames (3b rendered 4:3 directly).
  3. Wrist camera: rides on the gripper base, off to one side, looking along the fingers, so the fingers fill
     the lower part of the image; vertical field of view 68 deg.
  4. External camera ("left"): high, behind and beside the robot base, looking across the desk; 65 deg.
  5. Room: white desk, gray floor and walls, a dark monitor and stand, a chair-like block, a black mug, a pen and
     a dark board as static clutter (positions jittered per episode), brighter neutral lights with shadows.
  6. Motion: teleoperation-like. Each episode starts from a random pose, adds a random wrist yaw and small
     random tilts, random waypoint errors with a correction, random pauses and segment speeds, a slow hand drift
     (about 1 cm and 0.04 rad, off while descending and grasping), and a retreat to a random pose at the end. Motion parameters were set to bring per-step motion near DROID's published per-step statistics
     (app/robo_jepa/docs/action_spaces/droid.md); the comparison is in results/sim_droidlike/checks.json.
The task is still: pick the red cube, carry it, put it down. Every episode is kept, whether the pick works or not.
Usage: python sim_droidlike.py <mujoco_menagerie root> [--n 20] [--seed 0] [--fig]
"""
import argparse
import csv
import json
import os
import subprocess

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 640, 360
FPS = 15
PHYS_DT = 0.002
STEP_FRAMES = 12


def lookat_xyaxes(pos, target, up=(0, 0, 1)):
    f = np.asarray(target, float) - np.asarray(pos, float)
    f /= np.linalg.norm(f)
    x = np.cross(f, up)
    x /= np.linalg.norm(x)
    y = np.cross(x, f)
    return [float(v) for v in np.r_[x, y]]


def box(body, size, pos, rgba, **kw):
    return body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=size, pos=pos, rgba=rgba, **kw)


def build(root, cube_xy, rng):
    spec = mujoco.MjSpec.from_file(os.path.join(root, "franka_emika_panda", "panda_nohand.xml"))
    grip = mujoco.MjSpec.from_file(os.path.join(root, "robotiq_2f85", "2f85.xml"))
    for k in list(spec.keys):
        spec.delete(k)
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC  # what the Robotiq model specifies, for stable grasps
    spec.attach(grip, site=spec.site("attachment_site"), prefix="g_")
    wb = spec.worldbody
    spec.visual.global_.offwidth, spec.visual.global_.offheight = W, H
    spec.visual.headlight.ambient = [0.3, 0.3, 0.3]
    spec.visual.headlight.diffuse = [0.2, 0.2, 0.2]
    spec.visual.quality.shadowsize = 4096
    spec.option.timestep = PHYS_DT
    gray, white, black = [0.55, 0.55, 0.57, 1], [0.8, 0.8, 0.8, 1], [0.07, 0.07, 0.08, 1]
    # floor, walls, lights
    wb.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[4, 4, 0.1], pos=[0, 0, -0.75], rgba=[0.42, 0.42, 0.44, 1])
    box(wb, [0.02, 3, 1.5], [2.2, 0, 0.5], [0.72, 0.72, 0.74, 1])
    box(wb, [3, 0.02, 1.5], [0.5, -2.0, 0.5], [0.66, 0.66, 0.68, 1])
    box(wb, [3, 0.02, 1.5], [0.5, 2.0, 0.5], [0.68, 0.68, 0.7, 1])
    for i, p in enumerate(([0.5, 0.0, 2.4], [0.5, -0.9, 2.2], [0.5, 0.9, 2.2], [-0.6, 0.0, 2.0])):
        wb.add_light(pos=p, dir=[0, 0, -1], diffuse=[0.3, 0.3, 0.3], castshadow=(i == 0))
    # desk: white top at z = 0, robot base on its near edge
    desk = wb.add_body(name="desk", pos=[0.55, 0, 0])
    box(desk, [0.6, 0.9, 0.02], [0, 0, -0.02], white)
    for x in (-0.55, 0.55):
        for y in (-0.85, 0.85):
            box(desk, [0.02, 0.02, 0.37], [x, y, -0.4], gray)
    # static clutter, jittered per episode
    j = lambda s: rng.uniform(-s, s)  # noqa: E731
    mon = wb.add_body(name="monitor", pos=[1.05 + j(0.05), -0.35 + j(0.1), 0])
    box(mon, [0.03, 0.03, 0.15], [0, 0, 0.15], gray)
    box(mon, [0.02, 0.3, 0.18], [0, 0, 0.42], black)
    chair = wb.add_body(name="chair", pos=[1.5, 0.5 + j(0.2), -0.2])
    box(chair, [0.25, 0.25, 0.05], [0, 0, 0], [0.25, 0.25, 0.27, 1])
    box(chair, [0.04, 0.25, 0.3], [0.25, 0, 0.35], [0.25, 0.25, 0.27, 1])
    mug = wb.add_body(name="mug", pos=[0.68 + j(0.05), -0.28 + j(0.06), 0.05])
    mug.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.04, 0.05], rgba=black)
    pen = wb.add_body(name="pen", pos=[0.45 + j(0.05), 0.3 + j(0.06), 0.008], euler=[0, np.pi / 2, j(1.5)])
    pen.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[0.007, 0.065], rgba=[0.85, 0.7, 0.45, 1])
    pen.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[0.0075, 0.012], pos=[0, 0, 0.065],
                 rgba=[0.9, 0.3, 0.1, 1])
    board = wb.add_body(name="board", pos=[0.85 + j(0.05), 0.4 + j(0.1), 0.003], euler=[0, 0, j(0.4)])
    box(board, [0.12, 0.09, 0.003], [0, 0, 0], [0.12, 0.12, 0.13, 1])
    # the object to pick
    cube = wb.add_body(name="cube", pos=[cube_xy[0], cube_xy[1], 0.025])
    cube.add_freejoint()
    box(cube, [0.022] * 3, [0, 0, 0], [0.85, 0.2, 0.2, 1], mass=0.05, friction=[1.5, 0.05, 0.001])
    # cameras
    gb = spec.body("g_base_mount")
    gb.add_site(name="tcp", pos=[0, 0, 0.152])
    cpos = [0.0, 0.09, -0.02]
    gb.add_camera(name="wrist", pos=cpos, fovy=68)
    spec.camera("wrist").alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
    spec.camera("wrist").alt.xyaxes = lookat_xyaxes(cpos, [0, 0.0, 0.2], up=(0, 1, 0))
    epos = [-0.6, 0.55, 0.5]
    wb.add_camera(name="left", pos=epos, fovy=70)
    spec.camera("left").alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
    spec.camera("left").alt.xyaxes = lookat_xyaxes(epos, [0.85, -0.2, 0.0])
    return spec.compile()


def euler_xyz(R):
    return np.array([np.arctan2(R[2, 1], R[2, 2]), -np.arcsin(np.clip(R[2, 0], -1, 1)), np.arctan2(R[1, 0], R[0, 0])])


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


HOME_Q = np.array([0, -0.3, 0, -2.2, 0, 1.9, 0.785])


def set_const_keep_state(m, d):
    """mj_setConst refreshes mass-derived model constants but uses d as scratch: save and restore the state."""
    saved = [x.copy() for x in (d.qpos, d.qvel, d.act, d.ctrl, d.qacc_warmstart)]
    t = d.time
    mujoco.mj_setConst(m, d)
    for dst, src in zip((d.qpos, d.qvel, d.act, d.ctrl, d.qacc_warmstart), saved):
        dst[:] = src
    d.time = t
    mujoco.mj_forward(m, d)


ONSET_SEG = 6  # plan segment where events start: the lift right after the grasp


BODY_MAG = {"weak_motor": 0.15, "heavy_link": 10.0, "damped_joint": 500.0}  # Phase 4, see sim_events.py


def apply_body_change(m, kind, joint, mag=None):
    """Persistent change to one arm joint j (1..7), applied at onset (Phase 4).
    weak_motor: that joint's actuator torque limit x mag (default 0.15). heavy_link: mass and inertia of the link that joint
    moves (link j+1; link 7 for j = 7) x mag (default 10). damped_joint: + mag N m s/rad damping on that joint
    (default 500)."""
    mag = BODY_MAG[kind] if mag is None else mag
    if kind == "weak_motor":
        a = m.actuator(f"actuator{joint}").id
        m.actuator_forcerange[a] *= mag
    elif kind == "heavy_link":
        b = m.body(f"link{min(joint + 1, 7)}").id
        m.body_mass[b] *= mag
        m.body_inertia[b] *= mag
    elif kind == "damped_joint":
        m.dof_damping[m.jnt_dofadr[m.joint(f"joint{joint}").id]] += mag
    else:
        raise ValueError(kind)


def render_episode(root, ep_dir, cube_xy, carry_dy, rng, keep_frames=False, perturb=None, long_tail=False):
    """perturb (Phase 4): None, or dict(kind=..., joint=j for body changes, direction=unit xy for shove/push).
    World events, applied at onset: shove = 200 N horizontal force on link 7 for 0.3 s; push = 250 N for 2.4 s;
    payload = the held cube's mass x40 (0.05 -> 2 kg). The scene, plan and commands do not depend on perturb,
    so an episode and its unperturbed twin get identical commands."""
    m = build(root, cube_xy, rng)
    d = mujoco.MjData(m)
    d.qpos[:7] = HOME_Q
    d.ctrl[:7] = HOME_Q
    mujoco.mj_forward(m, d)
    tcp = m.site("tcp").id
    drv = m.joint("g_right_driver_joint")
    drv_lo, drv_hi = m.jnt_range[drv.id]
    R_down = np.diag([1.0, -1.0, -1.0])
    cube0 = d.body("cube").xpos.copy()
    U = rng.uniform
    tilt = lambda s=0.12: (rng.normal(0, s), rng.normal(0, s))  # noqa: E731  operator wobble (rad)
    err = lambda s: np.r_[rng.normal(0, s), rng.normal(0, s), 0]  # noqa: E731
    yaw = U(-0.8, 0.8)
    above = cube0 + [0, 0, 0.14]
    drop = above + [0, carry_dy, 0.04]
    start = cube0 + [U(-0.25, 0.0), U(-0.3, 0.3), U(0.2, 0.32)]
    # (target xyz or None = hold, (yaw, tilt x, tilt y) or None = hold, gripper ctrl 0=open 255=closed, duration s)
    plan = [(start, (U(-0.5, 0.5), *tilt()), 0, 1.5),  # settle: not recorded
            (above + err(0.04) + [0, 0, 0.06], (0.6 * yaw, *tilt()), 0, U(1.2, 2.0)),
            (above + err(0.015), (yaw, *tilt(0.06)), 0, U(0.8, 1.4)),
            (None, None, 0, U(0.2, 0.8)),
            (cube0 + [0, 0, 0.012], (yaw, 0.0, 0.0), 0, U(1.0, 1.8)),
            (None, None, 255, U(1.0, 1.5)),
            (above + err(0.03), (yaw + U(-0.3, 0.3), *tilt()), 255, U(1.0, 1.8)),
            (drop + err(0.04), (yaw + U(-0.6, 0.6), *tilt()), 255, U(1.5, 2.5)),
            (drop + err(0.015), (None), 255, U(0.3, 0.8)),
            (drop - [0, 0, 0.08], None, 255, U(0.8, 1.5)),
            (None, None, 0, U(0.8, 1.2)),
            (drop + [U(-0.15, 0.05), U(-0.15, 0.15), 0.15], (U(-0.5, 0.5), *tilt()), 0, U(1.2, 2.0)),
            (cube0 + [U(-0.25, 0.0), U(-0.3, 0.3), U(0.2, 0.32)], (U(-0.5, 0.5), *tilt()), 0, U(1.2, 2.0)),
            (None, None, 0, U(0.3, 1.0))]
    if long_tail:  # Phase 4: a second carry after the first, so more of each episode follows the onset
        plan[8:8] = [(drop + [U(-0.12, 0.05), -0.6 * carry_dy, 0.02], (yaw + U(-0.5, 0.5), *tilt()), 255,
                      U(2.0, 3.0)), (None, None, 255, U(0.5, 1.0))]
    # slow hand drift of a human operator: two sinusoids per axis, random phase; off while descending and grasping
    per = rng.uniform(2.5, 5.0, (2, 6))
    phs = rng.uniform(0, 2 * np.pi, (2, 6))
    amp = np.r_[[0.012] * 3, [0.04] * 3]
    drift = lambda tt: amp * 0.5 * np.sin(2 * np.pi * tt / per + phs).sum(0)  # noqa: E731
    no_drift = {3, 4, 5}
    rend = mujoco.Renderer(m, H, W)
    frames = {"left": [], "wrist": []}
    pose, grip, joints, cube_z = [], [], [], []
    cmd_pose, cmd_grip = [], []
    onset_frame, t_on = None, None
    hand = m.body("link7").id
    jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    t, next_frame = 0.0, None
    pos0, ang0, g = d.site_xpos[tcp].copy(), np.zeros(3), 0

    def rx(x):
        c, s_ = np.cos(x), np.sin(x)
        return np.array([[1, 0, 0], [0, c, -s_], [0, s_, c]])

    def ry(x):
        c, s_ = np.cos(x), np.sin(x)
        return np.array([[c, 0, s_], [0, 1, 0], [-s_, 0, c]])

    for si, (goal, ang, g, dur) in enumerate(plan):
        goal = pos0 if goal is None else np.asarray(goal, float)
        ang = ang0 if ang is None else np.asarray(ang, float)
        if si == 1:
            next_frame = t  # recording starts after the settle segment
        if si == ONSET_SEG:
            onset_frame, t_on = len(pose), t
            if perturb and perturb["kind"] in ("weak_motor", "heavy_link", "damped_joint"):
                apply_body_change(m, perturb["kind"], perturb["joint"], perturb.get("mag"))
                set_const_keep_state(m, d)  # refresh mass-derived constants after editing the model
            if perturb and perturb["kind"] == "payload":
                c = m.body("cube").id
                m.body_mass[c] *= perturb.get("mag", 40)
                m.body_inertia[c] *= perturb.get("mag", 40)
                set_const_keep_state(m, d)
        t0 = t
        while t < t0 + dur:
            a = min(1.0, (t - t0) / (0.85 * dur))
            a = a * a * (3 - 2 * a)
            dr = 0 * amp if si in no_drift else drift(t)
            target = pos0 + a * (goal - pos0) + dr[:3]
            y_, tx, ty = ang0 + a * (ang - ang0) + dr[3:]
            Rt = rz(y_) @ rx(tx) @ ry(ty) @ R_down
            mujoco.mj_jacSite(m, d, jacp, jacr, tcp)
            R = d.site_xmat[tcp].reshape(3, 3)
            ep = target - d.site_xpos[tcp]
            er = 0.5 * sum(np.cross(R[:, k], Rt[:, k]) for k in range(3))
            J = np.vstack([jacp, jacr])[:, :7]
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), np.r_[ep, er])
            d.ctrl[:7] = d.qpos[:7] + np.clip(dq, -0.2, 0.2)
            d.ctrl[7] = g
            d.xfrc_applied[hand] = 0
            if perturb and t_on is not None and perturb["kind"] in ("shove", "push"):
                f, dur_ = (200.0, 0.3) if perturb["kind"] == "shove" else (250.0, 2.4)
                f = perturb.get("mag", f)
                if t_on <= t < t_on + dur_:
                    d.xfrc_applied[hand, :2] = f * np.asarray(perturb["direction"])
            mujoco.mj_step(m, d)
            t += PHYS_DT
            if next_frame is not None and t >= next_frame:
                next_frame += 1.0 / FPS
                R = d.site_xmat[tcp].reshape(3, 3)
                pose.append(np.r_[d.site_xpos[tcp], euler_xyz(R)])
                grip.append(float(np.clip((d.qpos[m.jnt_qposadr[drv.id]] - drv_lo) / (drv_hi - drv_lo), 0, 1)))
                joints.append(d.qpos[:7].copy())
                cube_z.append(float(d.body("cube").xpos[2]))
                cmd_pose.append(np.r_[target, euler_xyz(Rt)])  # what the operator commanded (IK target)
                cmd_grip.append(g / 255.0)
                for cam in (frames if ep_dir is not None else ()):
                    rend.update_scene(d, camera=cam)
                    frames[cam].append(rend.render().copy())
        pos0, ang0 = goal, ang
    T = len(pose)
    unstable = int(sum(d.warning[w].number for w in (mujoco.mjtWarning.mjWARN_BADQACC, mujoco.mjtWarning.mjWARN_BADQVEL,
                                                       mujoco.mjtWarning.mjWARN_BADQPOS)))
    if ep_dir is None:  # physics only, nothing written
        return dict(pose=np.array(pose), cube_z=cube_z, cube0=cube0, T=T, onset_frame=onset_frame,
                    cmd_pose=np.array(cmd_pose), grip=np.array(grip), unstable=unstable)
    os.makedirs(os.path.join(ep_dir, "recordings", "MP4"), exist_ok=True)
    for cam, fr in frames.items():
        p = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                            f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                            os.path.join(ep_dir, "recordings", "MP4", f"{cam}.mp4")],
                           input=np.stack(fr[1:]).tobytes())  # T - 1 frames, DROID convention
        assert p.returncode == 0
    with h5py.File(os.path.join(ep_dir, "data.h5"), "w") as f:
        for cam in frames:
            f.create_dataset(f"cameras/{cam}", data=f"recordings/MP4/{cam}".encode())
        rs = "trajectory/observation/robot_state/"
        f.create_dataset(rs + "cartesian_position", data=np.array(pose, np.float64))
        f.create_dataset(rs + "gripper_position", data=np.array(grip, np.float64))
        f.create_dataset(rs + "joint_positions", data=np.array(joints, np.float64))
        # commanded absolute target pose and gripper command, DROID's action/ layout (droid_cart action key)
        f.create_dataset("trajectory/action/cartesian_position", data=np.array(cmd_pose, np.float64))
        f.create_dataset("trajectory/action/gripper_position", data=np.array(cmd_grip, np.float64))
    return dict(frames=frames if keep_frames else None, pose=np.array(pose), grip=np.array(grip),
                cube_z=cube_z, cube0=cube0, cube_final=d.body("cube").xpos.copy(), T=T,
                onset_frame=onset_frame, cmd_pose=np.array(cmd_pose), unstable=unstable)


def step_stats(pose):
    """Per world-model step |delta|: xyz (m) and relative rotation R_{t+1} R_t^T as euler xyz (rad), as `franka`."""
    p = pose[::STEP_FRAMES]

    def mat(e):
        a, b, c = e
        Rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
        Ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
        return rz(c) @ Ry @ Rx

    dxyz = np.abs(np.diff(p[:, :3], axis=0))
    drot = np.abs(np.array([euler_xyz(mat(p[i + 1, 3:]) @ mat(p[i, 3:]).T) for i in range(len(p) - 1)]))
    return dxyz, drot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fig", action="store_true")
    a = ap.parse_args()
    out = os.path.join(HERE, "sim_data", "droidlike")
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    rows, dx_all, dr_all = [], [], []
    for i in range(a.n):
        xy = (float(rng.uniform(0.45, 0.62)), float(rng.uniform(-0.12, 0.12)))
        dy = float(rng.choice([-1, 1]) * rng.uniform(0.15, 0.28))
        r = render_episode(a.root, os.path.join(out, f"ep{i:02d}"), xy, dy, rng, keep_frames=(a.fig and i == 0))
        dx, dr = step_stats(r["pose"])
        dx_all.append(dx)
        dr_all.append(dr)
        lift = max(r["cube_z"]) - float(r["cube0"][2])
        rows.append({"ep": f"ep{i:02d}", "cube_xy": [round(v, 3) for v in xy], "carry_dy": round(dy, 3),
                     "h5_length_T": r["T"], "steps_0.8s": (r["T"] - 1) // STEP_FRAMES,
                     "grip_max": round(float(r["grip"].max()), 3), "cube_max_lift_m": round(lift, 3),
                     "picked": bool(lift > 0.08)})
        print(json.dumps(rows[-1]), flush=True)
        if a.fig and i == 0:
            fr, T = r["frames"], r["T"]
            idx = list(range(1, T, STEP_FRAMES))
            ncol = (len(idx) + 1) // 2
            fig, axes = plt.subplots(4, ncol, figsize=(1.25 * ncol, 3.2))
            for ax in axes.flat:
                ax.set_axis_off()
            for jj, k in enumerate(idx):
                blk, col = divmod(jj, ncol)
                for rr, cam in enumerate(["left", "wrist"]):
                    ax = axes[2 * blk + rr, col]
                    ax.imshow(fr[cam][k])
                    if rr == 0:
                        ax.set_title(f"{k / FPS:.1f} s, grip {r['grip'][k]:.2f}", fontsize=5.5, color="#666666", pad=2)
            fig.suptitle("Simulation, DROID-like scene: episode 0 (the first of the seeded draw), every 0.8 s step. "
                         "Rows: external, wrist, external, wrist", x=0.01, ha="left", fontsize=7.5, color="#191919")
            fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.01, wspace=0.03, hspace=0.2)
            fig.savefig(os.path.join(HERE, "figs", "p3c_droidlike_frames.png"), dpi=170, bbox_inches="tight")
            plt.close(fig)
    with open(os.path.join(out, "dataset_index.csv"), "w", newline="") as fh:
        csv.writer(fh).writerows([["path"]] + [[r["ep"]] for r in rows])
    dx, dr = np.concatenate(dx_all), np.concatenate(dr_all)
    stats = {"sim_abs_dxyz_p50_p99_m": [np.percentile(dx, 50, 0).round(3).tolist(),
                                        np.percentile(dx, 99, 0).round(3).tolist()],
             "sim_abs_drot_xyz_p50_p99_rad": [np.percentile(dr, 50, 0).round(3).tolist(),
                                              np.percentile(dr, 99, 0).round(3).tolist()],
             "droid_abs_dxyz_p50_p99_m": [[0.018, 0.024, 0.029], [0.177, 0.203, 0.199]],
             "droid_abs_drot_xyz_p50_p99_rad": [[0.037, 0.041, 0.058], [0.358, 0.318, 0.457]]}
    os.makedirs(os.path.join(HERE, "results", "sim_droidlike"), exist_ok=True)
    json.dump({"seed": a.seed, "episodes": rows, "picked": sum(r["picked"] for r in rows), "motion": stats},
              open(os.path.join(HERE, "results", "sim_droidlike", "checks.json"), "w"), indent=1)
    print(json.dumps(stats), f"picked {sum(r['picked'] for r in rows)} of {a.n}")


if __name__ == "__main__":
    main()

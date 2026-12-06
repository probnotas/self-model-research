"""Phase 3 sim-bridge smoke test: render a Franka Panda from MuJoCo Menagerie as one DROID-format episode.

Exploratory. Simulation only, run on a laptop CPU, no GPU and no RoboJEPA model involved. The question is only:
can we produce an episode in the exact on-disk format RoboJEPA's DROID loader reads (embodiment `franka`, id 0),
with the two views the DROID eval uses (one external camera "left" + the wrist camera)?

What it writes (format from robo_jepa docs/data.md and app/robo_jepa/docs/action_spaces/droid.md):
  <out>/dataset_index.csv                       column "path"
  <out>/ep0/data.h5
      cameras/{left,wrist}                      "recordings/MP4/<name>"
      trajectory/observation/robot_state/cartesian_position [T, 6]  EE xyz (m, base frame) + euler xyz (rad)
      trajectory/observation/robot_state/gripper_position   [T]     0 = open, 1 = closed
      trajectory/observation/robot_state/joint_positions    [T, 7]
  <out>/ep0/recordings/MP4/{left,wrist}.mp4     15 fps, T - 1 frames (DROID convention), 320x240
Plus figs/p3_sim_smoke_frames.png: both views at every 0.8 s world-model step (every frame shown, none picked).

The motion is one scripted pick: hover over a cube, descend, close, lift, carry, open. Waypoints were set once to
make the arm reach the cube; nothing was tuned against any model output (there is none here).
Camera placement is a rough imitation of DROID (external camera beside and in front of the arm, wrist camera on
the hand looking along the fingers). It was not matched to DROID intrinsics or extrinsics.
"""
import csv
import json
import os
import subprocess
import sys

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "sim_smoke")
FIGS = os.path.join(HERE, "figs")
W, H = 320, 240
FPS = 15  # DROID raw video rate
PHYS_DT = 0.002
STEP_FRAMES = 12  # 12 raw frames = one 0.8 s world-model step in the DROID eval


def lookat_xyaxes(pos, target, up=(0, 0, 1)):
    f = np.asarray(target, float) - np.asarray(pos, float)
    f /= np.linalg.norm(f)
    x = np.cross(f, up)
    x /= np.linalg.norm(x)
    y = np.cross(x, f)
    return " ".join(f"{v:.4f}" for v in np.r_[x, y])


def build(menagerie, cube_xy=(0.55, 0.05)):
    spec = mujoco.MjSpec.from_file(os.path.join(menagerie, "scene.xml"))
    wb = spec.worldbody
    table = wb.add_body(name="table", pos=[0.55, 0, 0])
    table.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.35, 0.45, 0.2], pos=[0, 0, -0.2],
                   rgba=[0.55, 0.42, 0.3, 1])
    cube = wb.add_body(name="cube", pos=[cube_xy[0], cube_xy[1], 0.025])
    cube.add_freejoint()
    cube.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.022] * 3, rgba=[0.85, 0.2, 0.2, 1], mass=0.05,
                  friction=[1.5, 0.05, 0.001])
    hand = spec.body("hand")
    hand.add_site(name="tcp", pos=[0, 0, 0.1034])
    # wrist camera: on the hand, offset to the side, looking along the fingers (+z of hand)
    hand.add_camera(name="wrist", pos=[0.06, 0, 0.02], quat=[0, 1, 0, 0], fovy=75)
    ext_pos = [0.35, -0.75, 0.55]
    wb.add_camera(name="left", pos=ext_pos, fovy=55)
    spec.camera("left").alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
    spec.camera("left").alt.xyaxes = [float(v) for v in lookat_xyaxes(ext_pos, [0.5, 0.05, 0.1]).split()]
    spec.geom("floor").pos = [0, 0, -0.4]  # table top sits at z = 0 (robot base height); floor below it
    spec.option.timestep = PHYS_DT
    spec.visual.global_.offwidth = W
    spec.visual.global_.offheight = H
    return spec.compile()


def euler_xyz(R):  # extrinsic xyz, R = Rz(c) Ry(b) Rx(a), same convention as scipy 'xyz'
    return np.array([np.arctan2(R[2, 1], R[2, 2]), -np.arcsin(np.clip(R[2, 0], -1, 1)), np.arctan2(R[1, 0], R[0, 0])])


def render_episode(menagerie, ep_dir, cube_xy=(0.55, 0.05), carry_dy=-0.25):
    """Simulate one scripted pick and write it to ep_dir in the DROID layout. Returns the recorded signals."""
    m = build(menagerie, cube_xy)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
    mujoco.mj_forward(m, d)
    tcp = m.site("tcp").id
    arm_q = np.arange(7)
    R_down = np.diag([1.0, -1.0, -1.0])  # tool z pointing down
    cube0 = d.body("cube").xpos.copy()
    above = cube0 + [0, 0, 0.15]
    # (target position, gripper ctrl 255=open 0=closed, duration s)
    plan = [(above, 255, 3.0), (cube0 + [0, 0, 0.005], 255, 2.5), (cube0 + [0, 0, 0.005], 0, 1.5),
            (above, 0, 2.5), (above + [0, carry_dy, 0.05], 0, 3.0), (above + [0, carry_dy, 0.05], 255, 1.5),
            (above + [0, carry_dy, 0.15], 255, 2.0)]
    rend = mujoco.Renderer(m, H, W)
    frames = {"left": [], "wrist": []}
    pose, grip, joints, cube_z = [], [], [], []
    jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    t, next_frame = 0.0, 0.0
    start = d.site_xpos[tcp].copy()
    for goal, g, dur in plan:
        t0 = t
        while t < t0 + dur:
            a = min(1.0, (t - t0) / (0.8 * dur))
            a = a * a * (3 - 2 * a)
            target = start + a * (np.asarray(goal) - start)
            # damped least squares IK on position + orientation, used as joint position targets
            mujoco.mj_jacSite(m, d, jacp, jacr, tcp)
            R = d.site_xmat[tcp].reshape(3, 3)
            ep = target - d.site_xpos[tcp]
            er = 0.5 * (np.cross(R[:, 0], R_down[:, 0]) + np.cross(R[:, 1], R_down[:, 1]) +
                        np.cross(R[:, 2], R_down[:, 2]))
            J = np.vstack([jacp, jacr])[:, arm_q]
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), np.r_[ep, er])
            d.ctrl[:7] = d.qpos[:7] + np.clip(dq, -0.2, 0.2)
            d.ctrl[7] = g
            mujoco.mj_step(m, d)
            t += PHYS_DT
            if t >= next_frame:
                next_frame += 1.0 / FPS
                R = d.site_xmat[tcp].reshape(3, 3)
                pose.append(np.r_[d.site_xpos[tcp], euler_xyz(R)])
                grip.append(float(np.clip(1 - (d.qpos[7] + d.qpos[8]) / 0.08, 0, 1)))
                joints.append(d.qpos[:7].copy())
                cube_z.append(float(d.body("cube").xpos[2]))
                for cam in frames:
                    rend.update_scene(d, camera=cam)
                    frames[cam].append(rend.render().copy())
        start = np.asarray(goal, float)
    T = len(pose)
    os.makedirs(os.path.join(ep_dir, "recordings", "MP4"), exist_ok=True)
    for cam, fr in frames.items():
        fr = np.stack(fr[1:])  # DROID convention: the mp4 has T - 1 frames for an h5 of length T
        p = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                            f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                            os.path.join(ep_dir, "recordings", "MP4", f"{cam}.mp4")], input=fr.tobytes())
        assert p.returncode == 0
    with h5py.File(os.path.join(ep_dir, "data.h5"), "w") as f:
        for cam in frames:
            f.create_dataset(f"cameras/{cam}", data=f"recordings/MP4/{cam}".encode())
        rs = "trajectory/observation/robot_state/"
        f.create_dataset(rs + "cartesian_position", data=np.array(pose, np.float64))
        f.create_dataset(rs + "gripper_position", data=np.array(grip, np.float64))
        f.create_dataset(rs + "joint_positions", data=np.array(joints, np.float64))
    return dict(frames=frames, pose=np.array(pose), grip=grip, cube_z=cube_z, cube0=cube0,
                cube_final=d.body("cube").xpos.copy(), T=T)


def main(menagerie):
    ep_dir = os.path.join(OUT, "ep0")
    r = render_episode(menagerie, ep_dir)
    frames, pose, grip, cube_z, cube0, T = (r[k] for k in ("frames", "pose", "grip", "cube_z", "cube0", "T"))
    with open(os.path.join(OUT, "dataset_index.csv"), "w", newline="") as fh:
        csv.writer(fh).writerows([["path"], ["ep0"]])

    # format checks against the DROID conventions we can test without the official loader
    pose = np.array(pose)
    steps = (T - 1) // STEP_FRAMES
    dpos = np.abs(np.diff(pose[::STEP_FRAMES, :3], axis=0))
    probe = {}
    for cam in frames:
        out = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                              "stream=nb_read_frames,width,height,r_frame_rate", "-of", "json",
                              os.path.join(ep_dir, "recordings", "MP4", f"{cam}.mp4")], capture_output=True, text=True)
        probe[cam] = json.loads(out.stdout)["streams"][0]
    checks = {
        "h5_length_T": T, "mp4": probe,
        "mp4_frames_equal_T_minus_1": all(int(p["nb_read_frames"]) == T - 1 for p in probe.values()),
        "world_model_steps_at_0.8s": steps, "loader_minimum_steps": 16, "long_enough_for_loader": T - 1 >= 192,
        "gripper_range": [round(float(min(grip)), 3), round(float(max(grip)), 3)],
        "roll_rad_median": round(float(np.median(pose[:, 3])), 3),
        "abs_dxyz_per_step_median_m": np.median(dpos, 0).round(3).tolist(),
        "abs_dxyz_per_step_max_m": dpos.max(0).round(3).tolist(),
        "droid_reference_p50_p99_m": "x 0.018/0.177, y 0.024/0.203, z 0.029/0.199 (droid.md)",
        "cube_max_lift_m": round(max(cube_z) - float(cube0[2]), 3),
        "cube_final_minus_start_xyz_m": (r["cube_final"] - cube0).round(3).tolist(),
    }
    json.dump(checks, open(os.path.join(OUT, "smoke_checks.json"), "w"), indent=1)
    print(json.dumps(checks, indent=1))

    # figure: every world-model step, both views, in two blocks of rows
    idx = list(range(1, T, STEP_FRAMES))  # video frame i shows h5 step i (frame 0 of the mp4 is h5 step 1)
    ncol = (len(idx) + 1) // 2
    fig, axes = plt.subplots(4, ncol, figsize=(1.0 * ncol, 3.4))
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    for j, i in enumerate(idx):
        blk, col = divmod(j, ncol)
        for r, cam in enumerate(["left", "wrist"]):
            ax = axes[2 * blk + r, col]
            ax.imshow(frames[cam][i])
            if r == 0:
                ax.set_title(f"{i / FPS:.1f} s, grip {grip[i]:.2f}", fontsize=5.5, color="#666666", pad=2)
    for blk in range(2):
        axes[2 * blk, 0].set_ylabel("external", fontsize=6.5, color="#666666")
        axes[2 * blk + 1, 0].set_ylabel("wrist", fontsize=6.5, color="#666666")
    fig.suptitle("Simulation: MuJoCo Menagerie Franka Panda written as one DROID-format episode. All 20 world-model "
                 "steps (0.8 s apart), both views.\ngrip = gripper value, 0 open, 1 closed", x=0.01, ha="left",
                 fontsize=7.5, color="#191919", y=1.0)
    fig.subplots_adjust(left=0.03, right=0.99, top=0.9, bottom=0.01, wspace=0.04, hspace=0.18)
    fig.savefig(os.path.join(FIGS, "p3_sim_smoke_frames.png"), dpi=170, bbox_inches="tight")


if __name__ == "__main__":
    main(sys.argv[1])  # path to mujoco_menagerie/franka_emika_panda

"""Phase 4 audit (local, no GPU): how different were the "commanded" and "measured" action streams?

Reads the 140 Phase 4 episodes (sim_data/events/epXX_<cond>/data.h5) and results/sim_events/manifest.json.

Streams, as recorded by sim_droidlike.render_episode, per raw frame (15 fps):
  commanded = trajectory/action/cartesian_position: the operator plan's IK target (xyz + euler xyz), recorded
              before the controller tracks it; plus trajectory/action/gripper_position (ctrl / 255, 0 or 1).
  measured  = trajectory/observation/robot_state/cartesian_position: the achieved tcp pose; plus gripper closedness.

What each Phase 4 run fed the model (see PHASE4_AUDIT.md):
  measured run (embodiment franka, state_delta): per 0.8 s step, a = differences of the MEASURED pose
              (xyz delta, relative rotation as euler, gripper delta), plus the measured pose as a state token.
  commanded run (franka_cart_action_key, droid_cart): per 0.533 s step, the 8 COMMANDED absolute poses + gripper
              commands of that step (56 values), state zeroed.

Measures, per episode, over all recorded frames and over frames from onset on:
  * absolute gap commanded vs measured: position (cm), rotation angle (deg), gripper (0..1);
  * per-step motion gap at the measured run's step (12 frames): |delta_cmd - delta_meas| for xyz (cm) and the
    angle between the two relative rotations (deg), also as a fraction of the typical per-step measured motion
    (mean over all healthy-twin steps);
  * event minus its healthy twin: commanded streams compared (should be identical by design), and the extra
    position gap the event adds after onset.
Writes results/phase4_audit.json and figs/p4_audit_streams.png (base 0 of each condition: the first base, not
chosen by looking).
"""
import json
import os

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES, FIGS, DATA = os.path.join(HERE, "results"), os.path.join(HERE, "figs"), os.path.join(HERE, "sim_data", "events")
CONDS = ["none", "weak_motor", "heavy_link", "damped_joint", "shove", "push", "payload"]
STEP = 12
FPS = 15


def mat(e):
    rx, ry, rz = e
    cx, sx, cy, sy, cz, sz = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry), np.cos(rz), np.sin(rz)
    return (np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
            @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]))


def ang(R):
    return np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))


def load(path):
    with h5py.File(os.path.join(DATA, path, "data.h5")) as f:
        c = np.array(f["trajectory/action/cartesian_position"])
        cg = np.array(f["trajectory/action/gripper_position"]).reshape(-1)
        m = np.array(f["trajectory/observation/robot_state/cartesian_position"])
        mg = np.array(f["trajectory/observation/robot_state/gripper_position"]).reshape(-1)
    return c, cg, m, mg


def per_frame(c, cg, m, mg):
    pos = np.linalg.norm(c[:, :3] - m[:, :3], axis=1) * 100
    rot = np.array([ang(mat(a[3:]).T @ mat(b[3:])) for a, b in zip(c, m)])
    return pos, rot, np.abs(cg - mg)


def per_step(c, m, first):
    """Step deltas on the 12-frame grid starting at frame `first`: |dcmd - dmeas| xyz (cm), rotation (deg), and
    |dmeas| xyz (cm) / rotation (deg)."""
    idx = np.arange(first, len(c), STEP)
    out = []
    for a, b in zip(idx[:-1], idx[1:]):
        dc, dm = c[b, :3] - c[a, :3], m[b, :3] - m[a, :3]
        Rc = mat(c[b, 3:]) @ mat(c[a, 3:]).T
        Rm = mat(m[b, 3:]) @ mat(m[a, 3:]).T
        out.append((np.linalg.norm(dc - dm) * 100, ang(Rc.T @ Rm), np.linalg.norm(dm) * 100, ang(Rm)))
    return np.array(out).reshape(-1, 4)


man = json.load(open(os.path.join(RES, "sim_events", "manifest.json")))
eps = {e["path"]: e for e in man["episodes"]}
bases = sorted({e["base"] for e in man["episodes"]})
rows = {c: [] for c in CONDS}
cache = {}
for b in bases:
    twin = f"ep{b:02d}_none"
    cache[twin] = load(twin)
    for c in CONDS:
        p = f"ep{b:02d}_{c}"
        if p not in eps:
            continue
        cache[p] = cache.get(p) or load(p)
        cc, cg, mm, mg = cache[p]
        on = eps[p]["onset_frame"]
        pos, rot, grp = per_frame(cc, cg, mm, mg)
        st_all = per_step(cc, mm, 0)
        st_post = per_step(cc, mm, on)
        tc, _, tm, _ = cache[twin]
        n = min(len(cc), len(tc))
        tpos = np.linalg.norm(tc[:n, :3] - tm[:n, :3], axis=1) * 100
        rows[c].append(dict(
            base=b, onset=on,
            pos_all=pos.mean(), pos_all_max=pos.max(), pos_post=pos[on:].mean(), pos_post_max=pos[on:].max(),
            rot_all=rot.mean(), rot_post=rot[on:].mean(), rot_post_max=rot[on:].max(),
            grip_all=grp.mean(), grip_post=grp[on:].mean(),
            dstep_pos_all=st_all[:, 0].mean(), dstep_pos_post=st_post[:, 0].mean(),
            dstep_pos_post_max=st_post[:, 0].max(), dstep_rot_post=st_post[:, 1].mean(),
            meas_step_pos=st_all[:, 2].mean(), meas_step_rot=st_all[:, 3].mean(),
            cmd_vs_twin_cmd_maxabs=float(np.abs(cc[:n] - tc[:n]).max()),
            meas_vs_twin_meas_post_cm=float(np.linalg.norm(mm[on:n, :3] - tm[on:n, :3], axis=1).mean() * 100),
            extra_pos_gap_post_cm=float(pos[on:n].mean() - tpos[on:n].mean()),
        ))

typ = {k: float(np.mean([r[k] for r in rows["none"]])) for k in ("meas_step_pos", "meas_step_rot")}
summary = {"typical_measured_step_motion_healthy": {"xyz_cm_per_0.8s": round(typ["meas_step_pos"], 3),
                                                    "rotation_deg_per_0.8s": round(typ["meas_step_rot"], 3)},
           "by_condition": {}}
for c in CONDS:
    R = rows[c]
    agg = lambda k: [round(float(np.mean([r[k] for r in R])), 4), round(float(np.max([r[k] for r in R])), 4)]  # noqa
    s = {k: agg(k) for k in R[0] if k not in ("base", "onset")}
    s["dstep_pos_post_frac_of_typical"] = [round(v / typ["meas_step_pos"], 3) for v in s["dstep_pos_post"]]
    s["dstep_pos_all_frac_of_typical"] = [round(v / typ["meas_step_pos"], 3) for v in s["dstep_pos_all"]]
    s["dstep_rot_post_frac_of_typical"] = [round(v / typ["meas_step_rot"], 3) for v in s["dstep_rot_post"]]
    s["n"] = len(R)
    summary["by_condition"][c] = s
summary["note"] = "each entry is [mean over episodes, max over episodes] of a per-episode value"
json.dump(summary, open(os.path.join(RES, "phase4_audit.json"), "w"), indent=1)

# ---- figure: base 0, every condition: position along time, commanded vs measured, and the gap
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 8, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 8.5, "axes.titlecolor": TEXT, "legend.frameon": False,
    "lines.linewidth": 1.4, "figure.dpi": 150, "savefig.bbox": "tight"})
CMD, MEAS, TWIN = "#f47230", "#257de0", "#8c8c8c"
fig, axs = plt.subplots(3, 7, figsize=(17, 7), sharex=True)
for j, c in enumerate(CONDS):
    p = f"ep00_{c}"
    cc, cg, mm, mg = cache[p]
    on = eps[p]["onset_frame"]
    t = np.arange(len(cc)) / FPS
    # hand position measured from its position at onset, along the axis of the largest commanded-vs-measured
    # gap after onset (so each panel shows the direction where the two streams differ most)
    gap = cc[on:, :3] - mm[on:, :3]
    ax_i = int(np.argmax(np.abs(gap).mean(0)))
    a0 = axs[0, j]
    a0.plot(t, (cc[:, ax_i] - mm[on, ax_i]) * 100, color=CMD, ls=(0, (4, 2)), label="commanded (IK target)")
    a0.plot(t, (mm[:, ax_i] - mm[on, ax_i]) * 100, color=MEAS, label="measured (achieved)")
    a0.set_title(f"{c.replace('_', ' ')}  (axis {'xyz'[ax_i]})", loc="left")
    pos, rot, _ = per_frame(cc, cg, mm, mg)
    tc, tcg, tm, tmg = cache["ep00_none"]
    tpos, trot, _ = per_frame(tc, tcg, tm, tmg)
    tt = np.arange(len(tc)) / FPS
    axs[1, j].plot(tt, tpos, color=TWIN, lw=1, label="healthy twin")
    axs[1, j].plot(t, pos, color=MEAS, label="this episode")
    axs[2, j].plot(tt, trot, color=TWIN, lw=1)
    axs[2, j].plot(t, rot, color=MEAS)
    for r in range(3):
        axs[r, j].axvline(on / FPS, color=TEXT2, ls=":", lw=0.8)
    axs[2, j].set_xlabel("time (s)")
axs[0, 0].set_ylabel("hand position (cm, from onset)")
axs[1, 0].set_ylabel("position gap |cmd - meas| (cm)")
axs[2, 0].set_ylabel("rotation gap (deg)")
axs[0, 0].legend(loc="upper left", fontsize=7)
axs[1, 0].legend(loc="upper left", fontsize=7)
fig.suptitle("Phase 4 audit: commanded vs measured hand pose, base 0 of each condition (simulation). Dotted line: "
             "event onset.", x=0.01, ha="left", fontsize=10, color=TEXT)
fig.savefig(os.path.join(FIGS, "p4_audit_streams.png"))
print(json.dumps(summary, indent=1))

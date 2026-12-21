"""Rung 18e Stage A: real G1 noise from public Unitree walking data (CPU only). See PREREG.md, "Stage A".

Estimator (as rung18d_g1_cusum/real_noise_estimate.py): white noise of sd s adds 6 s^2 to the variance of the
second difference; robust spread (MAD / 0.6745) over a channel's stillest 20% of frames (by |first difference|);
the result is an upper bound. Done on all frames ("any") and on walking frames only (base speed > 0.1 m/s,
speed from 5-frame base displacement); the larger is kept.
Channels: the 12 leg joints; the body-frame gravity vector from the base quaternion (w = the component with the
largest median |value|).
Usage: python -I real_noise_18e.py OUT.json FILE.parquet [FILE.parquet ...]
"""
import json
import sys

import numpy as np
import pandas as pd


def bound(x, ep, mask):
    d1s, d2s = [], []
    for e in np.unique(ep):
        sel = ep == e
        xe, me = x[sel], mask[sel]
        if len(xe) < 5:
            continue
        d1 = np.abs(np.diff(xe))[1:]
        d2 = xe[2:] - 2 * xe[1:-1] + xe[:-2]
        m = me[1:-1]
        d1s.append(d1[m]); d2s.append(d2[m])
    d1, d2 = np.concatenate(d1s), np.concatenate(d2s)
    if len(d1) < 100:
        return None, int(len(d1))
    still = d1 <= np.quantile(d1, 0.2)
    v = d2[still]
    return float(np.median(np.abs(v - np.median(v))) / 0.6745 / np.sqrt(6)), int(still.sum())


def gravity(quat):
    w_idx = int(np.argmax(np.median(np.abs(quat), 0)))
    order = [w_idx] + [i for i in range(4) if i != w_idx]
    q = quat[:, order]
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    # body-frame image of world down (0, 0, -1): -(third row of R(q))
    g = -np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1)
    return g, w_idx


def load(path):
    cols = pd.read_parquet(path).columns
    if "observation.state.robot_q_current" in cols:
        df = pd.read_parquet(path, columns=["observation.state.robot_q_current", "episode_index"])
        Q = np.stack(df["observation.state.robot_q_current"].to_numpy()).astype(np.float64)
        return dict(fmt="robot_q_current", ep=df["episode_index"].to_numpy(), base_xy=Q[:, :2], quat=Q[:, 3:7],
                    legs=Q[:, 7:19])
    c = ["observation.state.left_leg", "observation.state.right_leg", "observation.state.state_base_pose",
         "observation.state.state_base_rot_quat", "episode_index"]
    df = pd.read_parquet(path, columns=c)
    st = lambda k: np.stack(df[k].to_numpy()).astype(np.float64)
    pose = st(c[2])
    return dict(fmt="split_legs", ep=df["episode_index"].to_numpy(), base_xy=pose[:, :2], quat=st(c[3]),
                legs=np.concatenate([st(c[0]), st(c[1])], 1))


out = dict(files=[], our_1x=dict(joint_pos=0.01, joint_vel=0.1, gravity=0.02, gyro=0.05, linvel=0.05))
for path in sys.argv[2:]:
    d = load(path)
    ep = d["ep"]
    sp = np.zeros(len(ep))
    for e in np.unique(ep):
        sel = np.flatnonzero(ep == e)
        xy = d["base_xy"][sel]
        v = np.full(len(sel), np.nan)
        if len(sel) > 5:
            v[2:-3] = np.linalg.norm(xy[5:] - xy[:-5], axis=1) * 30 / 5
        sp[sel] = v
    walk = np.nan_to_num(sp) > 0.1
    allm = np.ones(len(ep), bool)
    g, w_idx = gravity(d["quat"])
    f = dict(file=path.split("/")[-1], fmt=d["fmt"], frames=len(ep), episodes=int(len(np.unique(ep))),
             walking_frames=int(walk.sum()), base_speed_median_walking=float(np.median(sp[walk])) if walk.any() else None,
             quat_w_index=w_idx, legs={}, gravity={})
    for j in range(12):
        a, na = bound(d["legs"][:, j], ep, allm)
        b, nb = bound(d["legs"][:, j], ep, walk)
        f["legs"][j] = dict(any=a, walking=b, n_any=na, n_walking=nb)
    for k in range(3):
        a, _ = bound(g[:, k], ep, allm)
        b, _ = bound(g[:, k], ep, walk)
        f["gravity"][k] = dict(any=a, walking=b)
    out["files"].append(f)
    lg = [max(x for x in (v["any"], v["walking"]) if x is not None) for v in f["legs"].values()]
    gv = [max(x for x in (v["any"], v["walking"]) if x is not None) for v in f["gravity"].values()]
    print(f"{f['file']} ({f['fmt']}): {f['frames']} frames, {f['episodes']} episodes, walking frames "
          f"{f['walking_frames']} (median speed {f['base_speed_median_walking']}); leg joint bound median "
          f"{np.median(lg):.6f} max {max(lg):.6f} rad; gravity bound max {max(gv):.6f}", flush=True)

legs_all = [max(x for x in (v["any"], v["walking"]) if x is not None) for f in out["files"] for v in f["legs"].values()]
grav_all = [max(x for x in (v["any"], v["walking"]) if x is not None) for f in out["files"]
            for v in f["gravity"].values()]
out["max_leg_bound"], out["max_gravity_bound"] = float(max(legs_all)), float(max(grav_all))
print(json.dumps(dict(max_leg_bound=out["max_leg_bound"], max_gravity_bound=out["max_gravity_bound"])))
json.dump(out, open(sys.argv[1], "w"), indent=1)

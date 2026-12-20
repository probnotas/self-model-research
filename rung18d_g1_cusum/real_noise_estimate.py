"""Side task (Rung 18d): estimate real G1 joint-position sensor noise from a public dataset. CPU only, report only.

Data: unitreerobotics/G1_WBT_SMPL_Brainco_Supermarket_Shelf_Organizing (Hugging Face, Apache-2.0), one file
(data/chunk-000/file-001.parquet). Real G1 whole-body teleoperation, 30 fps. observation.state.robot_q_current has
36 values. With 36 = 7 + 29, they are read as MuJoCo-style qpos (base position 3, base quaternion 4, then the 29
joints, legs first). Joint velocities are not recorded, so velocity noise cannot be measured from this file.

Method: white sensor noise of sd s adds 6 s^2 to the variance of the second difference x[t+1] - 2x[t] + x[t-1].
Real motion also contributes, so only near-still frames are used (|first difference| in the joint's lowest 20%),
and a robust spread (MAD / 0.6745) is taken. The result is an UPPER bound on per-sample noise at 30 fps (it still
contains some motion and any filtering by the robot's driver lowers it). Also reported: the smallest nonzero
position step seen (encoder / logging resolution).
Usage: python -I real_noise_estimate.py PATH.parquet
"""
import json
import sys

import numpy as np
import pandas as pd

df = pd.read_parquet(sys.argv[1], columns=["observation.state.robot_q_current", "episode_index"])
Q = np.stack(df["observation.state.robot_q_current"].to_numpy()).astype(np.float64)
ep = df["episode_index"].to_numpy()
print("frames", len(Q), "episodes", len(np.unique(ep)), "dims", Q.shape[1])
J = Q[:, 7:]                                    # 29 joints
names = ["L leg"] * 6 + ["R leg"] * 6 + ["waist"] * 3 + ["L arm"] * 7 + ["R arm"] * 7
rows = []
for j in range(J.shape[1]):
    d2s, d1s, steps = [], [], []
    for e in np.unique(ep):
        x = J[ep == e, j]
        if len(x) < 5:
            continue
        d1 = np.abs(np.diff(x))
        d2 = x[2:] - 2 * x[1:-1] + x[:-2]
        d1s.append(d1[1:]); d2s.append(d2)
        nz = d1[d1 > 0]
        if len(nz):
            steps.append(nz.min())
    d1, d2 = np.concatenate(d1s), np.concatenate(d2s)
    still = d1 <= np.quantile(d1, 0.2)
    mad = np.median(np.abs(d2[still] - np.median(d2[still]))) / 0.6745
    rows.append(dict(joint=j, group=names[j], pos_noise_upper_rad=float(mad / np.sqrt(6)),
                     min_step_rad=float(min(steps)) if steps else None, range_rad=float(np.ptp(J[:, j]))))
for r in rows:
    print(f"  joint {r['joint']:2d} {r['group']:6s}: noise <= {r['pos_noise_upper_rad']:.5f} rad, smallest step "
          f"{r['min_step_rad']}, range {r['range_rad']:.3f}")
leg = [r["pos_noise_upper_rad"] for r in rows if "leg" in r["group"]]
allj = [r["pos_noise_upper_rad"] for r in rows]
summ = dict(median_leg=float(np.median(leg)), max_leg=float(np.max(leg)), median_all=float(np.median(allj)),
            max_all=float(np.max(allj)), our_1x_pos_noise_rad=0.01, frames=len(Q), fps=30, rows=rows)
print(json.dumps({k: v for k, v in summ.items() if k != "rows"}))
json.dump(summ, open("real_noise_estimate.json", "w"), indent=1)

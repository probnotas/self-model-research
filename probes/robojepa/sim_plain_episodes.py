"""Phase 3b: 20 plain (unperturbed) simulated pick episodes for the sim baseline check on the GPU.

Simulation only (MuJoCo Menagerie Franka Panda, laptop CPU). Same scene, cameras and scripted pick as
sim_smoke_menagerie.py. Only the cube start and the carry direction vary, drawn once from numpy default_rng(0):
  cube x ~ U(0.45, 0.65) m, cube y ~ U(-0.10, 0.15) m, carry dy = +/- U(0.15, 0.30) m (sign 50/50).
These ranges were fixed before any model output existed and are not tuned. Every episode is kept, whether the
pick succeeds or not; the per-episode outcome is recorded in results/sim_plain/checks.json.
Episodes go to sim_data/plain/ (git-ignored, pushed to the pod by pod.sh push).
Usage: python sim_plain_episodes.py <mujoco_menagerie>/franka_emika_panda
"""
import csv
import json
import os
import sys

import numpy as np

from sim_smoke_menagerie import render_episode

HERE = os.path.dirname(os.path.abspath(__file__))
N, SEED = 20, 0


def main(menagerie):
    out = os.path.join(HERE, "sim_data", "plain")
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(SEED)
    rows = []
    for i in range(N):
        xy = (float(rng.uniform(0.45, 0.65)), float(rng.uniform(-0.10, 0.15)))
        dy = float(rng.choice([-1, 1]) * rng.uniform(0.15, 0.30))
        r = render_episode(menagerie, os.path.join(out, f"ep{i:02d}"), xy, dy)
        lift = max(r["cube_z"]) - float(r["cube0"][2])
        moved = r["cube_final"] - r["cube0"]
        rows.append({"ep": f"ep{i:02d}", "cube_xy": [round(v, 3) for v in xy], "carry_dy": round(dy, 3),
                     "h5_length_T": r["T"], "steps_0.8s": (r["T"] - 1) // 12,
                     "grip_max": round(max(r["grip"]), 3), "cube_max_lift_m": round(lift, 3),
                     "cube_final_dy_m": round(float(moved[1]), 3), "picked": bool(lift > 0.1)})
        print(json.dumps(rows[-1]), flush=True)
    with open(os.path.join(out, "dataset_index.csv"), "w", newline="") as fh:
        csv.writer(fh).writerows([["path"]] + [[r["ep"]] for r in rows])
    os.makedirs(os.path.join(HERE, "results", "sim_plain"), exist_ok=True)
    json.dump({"seed": SEED, "episodes": rows, "picked": sum(r["picked"] for r in rows)},
              open(os.path.join(HERE, "results", "sim_plain", "checks.json"), "w"), indent=1)
    print(f"picked {sum(r['picked'] for r in rows)} of {N}")


if __name__ == "__main__":
    main(sys.argv[1])

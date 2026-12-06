"""Phase 4: body changes vs world events in the DROID-like MuJoCo scene, with matched unperturbed twins.

Simulation only. Exploratory: no hypotheses, no thresholds; definitions below were fixed before any model run.

20 base episodes (seed 4, per-episode numpy default_rng([4, i]) so every condition of base i has the identical
scene, plan and commanded actions). Each base is rendered 7 times:
  none          no change (the twin every other condition is compared with)
  weak_motor    one joint's actuator torque limit x0.15                  } body changes, persistent from onset,
  heavy_link    the link that joint moves x10 mass and inertia           } on one joint drawn per base from
  damped_joint  +500 N m s/rad damping on that joint                     } {2 shoulder, 4 elbow, 6 wrist}
  shove         200 N horizontal force on link 7 for 0.3 s (random direction per base)  } world events
  push          250 N horizontal force on link 7 for 2.4 s (same direction)             } (forces from outside,
  payload       the held cube becomes 40x heavier (0.05 -> 2 kg)                        }  or the object)
Onset: the start of the lift right after the grasp (plan segment 6), the same plan moment in every episode.
Magnitudes were set before any model run, from the physics alone: a physics-only probe on bases 0-2 (no
rendering, no model) showed the first guesses (torque gain x0.3, x3 link, +100 damping, 40 N, 15 N, x10 cube)
moved the end effector by about 1 cm or less, because the arm's position controller is stiff and re-aims every
tick; the values above were the next probe. Their effect is very uneven (heavy_link and payload stay near 1 cm or
less; push moves the arm tens of cm), so every episode records its measured end-effector deviation from its twin
(results/sim_events/manifest.json) and the analysis reports it next to the error changes.
Episodes use long_tail=True (a second carry after the first), so more steps follow the onset.

Each episode stores both possible action inputs: the measured state (for embodiment `franka`, state deltas) and
the commanded target pose + gripper command (`trajectory/action/...`, for `franka_cart_action_key`).
Usage: python sim_events.py <mujoco_menagerie root>
"""
import csv
import json
import os
import sys

import numpy as np

from sim_droidlike import STEP_FRAMES, render_episode

HERE = os.path.dirname(os.path.abspath(__file__))
SEED, N_BASE = 4, 20
CONDS = ["none", "weak_motor", "heavy_link", "damped_joint", "shove", "push", "payload"]
JOINTS = [2, 4, 6]


def main(root):
    out = os.path.join(HERE, "sim_data", "events")
    os.makedirs(out, exist_ok=True)
    rows = []
    for i in range(N_BASE):
        prng = np.random.default_rng([SEED, i, 99])  # perturbation draws, separate from the scene/plan stream
        joint = int(prng.choice(JOINTS))
        ang = prng.uniform(0, 2 * np.pi)
        direction = [float(np.cos(ang)), float(np.sin(ang))]
        base_rng = np.random.default_rng([SEED, i])
        xy = (float(base_rng.uniform(0.45, 0.62)), float(base_rng.uniform(-0.12, 0.12)))
        dy = float(base_rng.choice([-1, 1]) * base_rng.uniform(0.15, 0.28))
        state = base_rng.bit_generator.state
        twin = None
        for c in CONDS:
            rng = np.random.default_rng()
            rng.bit_generator.state = state  # identical stream for every condition of this base
            pert = None if c == "none" else {"kind": c, "joint": joint, "direction": direction}
            name = f"ep{i:02d}_{c}"
            r = render_episode(root, os.path.join(out, name), xy, dy, rng, perturb=pert, long_tail=True)
            if c == "none":
                twin = r
            on = r["onset_frame"]
            n = min(r["T"], twin["T"])
            assert on == twin["onset_frame"] and np.allclose(r["cmd_pose"][:n], twin["cmd_pose"][:n])
            win = slice(on, min(on + 60, n))  # 4 s after onset
            dev = np.linalg.norm(r["pose"][win, :3] - twin["pose"][win, :3], axis=1)
            cdev = abs(max(r["cube_z"][on:n]) - max(twin["cube_z"][on:n]))
            rows.append({"path": name, "base": i, "condition": c, "group": "none" if c == "none" else (
                "body" if c in ("weak_motor", "heavy_link", "damped_joint") else "world"),
                "joint": joint if c in ("weak_motor", "heavy_link", "damped_joint") else None,
                "direction": direction if c in ("shove", "push") else None, "T": r["T"],
                "steps": (r["T"] - 1) // STEP_FRAMES, "onset_frame": on, "onset_step": on / STEP_FRAMES,
                "ee_dev_vs_twin_4s_max_m": round(float(dev.max()), 4),
                "ee_dev_vs_twin_4s_mean_m": round(float(dev.mean()), 4),
                "cube_peak_height_diff_vs_twin_m": round(float(cdev), 4),
                "unstable_sim_warnings": r["unstable"],
                "cube_lifted": bool(max(r["cube_z"]) - float(r["cube0"][2]) > 0.08)})
            print(json.dumps({k: rows[-1][k] for k in ("path", "joint", "steps", "onset_step",
                                                       "ee_dev_vs_twin_4s_max_m", "ee_dev_vs_twin_4s_mean_m",
                                                       "cube_lifted", "unstable_sim_warnings")}), flush=True)
    with open(os.path.join(out, "dataset_index.csv"), "w", newline="") as fh:
        csv.writer(fh).writerows([["path"]] + [[r["path"]] for r in rows])
    os.makedirs(os.path.join(HERE, "results", "sim_events"), exist_ok=True)
    summ = {}
    for c in CONDS:
        x = [r for r in rows if r["condition"] == c]
        summ[c] = {"n": len(x), "lifted": sum(r["cube_lifted"] for r in x),
                   "unstable": sum(r["unstable_sim_warnings"] > 0 for r in x),
                   "ee_dev_max_median_m": float(np.median([r["ee_dev_vs_twin_4s_max_m"] for r in x])),
                   "ee_dev_mean_median_m": float(np.median([r["ee_dev_vs_twin_4s_mean_m"] for r in x]))}
    json.dump({"seed": SEED, "conditions": CONDS, "summary": summ, "episodes": rows},
              open(os.path.join(HERE, "results", "sim_events", "manifest.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])

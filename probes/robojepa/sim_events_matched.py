"""Phase 6: re-render the 20 Phase 4 bases with matched-displacement event strengths (simulation only).

Identical to sim_events.py (same seeds, scene, plans, joints, directions, onset, long_tail) except that each event
uses the strength chosen by phase6_tune.py (results/phase6/tuning.json), passed as perturb["mag"]. Writes
sim_data/events_matched/{epXX_<cond>/, dataset_index.csv, manifest.json}. The healthy twin ("none") is rendered
again (bit-identical inputs to Phase 4's twin) so the set is self-contained.
Usage: python sim_events_matched.py <mujoco_menagerie root>
"""
import csv
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

from phase6_tune import base_setup
from sim_droidlike import STEP_FRAMES, render_episode
from sim_events import CONDS

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "sim_data", "events_matched")
MAGS = None
ROOT = None


def init(root, mags):
    global ROOT, MAGS
    ROOT, MAGS = root, mags


def do_base(i):
    joint, direction, xy, dy, state = base_setup(i)
    rows, twin = [], None
    for c in CONDS:
        rng = np.random.default_rng()
        rng.bit_generator.state = state
        pert = None if c == "none" else {"kind": c, "joint": joint, "direction": direction, "mag": MAGS[c]}
        name = f"ep{i:02d}_{c}"
        r = render_episode(ROOT, os.path.join(OUT, name), xy, dy, rng, perturb=pert, long_tail=True)
        if c == "none":
            twin = r
        on = r["onset_frame"]
        n = min(r["T"], twin["T"])
        assert on == twin["onset_frame"] and np.allclose(r["cmd_pose"][:n], twin["cmd_pose"][:n])
        dev = np.linalg.norm(r["pose"][on:min(on + 60, n), :3] - twin["pose"][on:min(on + 60, n), :3], axis=1)
        rows.append({"path": name, "base": i, "condition": c, "group": "none" if c == "none" else (
            "body" if c in ("weak_motor", "heavy_link", "damped_joint") else "world"),
            "mag": None if c == "none" else MAGS[c],
            "joint": joint if c in ("weak_motor", "heavy_link", "damped_joint") else None,
            "direction": direction if c in ("shove", "push") else None, "T": r["T"],
            "steps": (r["T"] - 1) // STEP_FRAMES, "onset_frame": on, "onset_step": on / STEP_FRAMES,
            "ee_dev_vs_twin_4s_max_m": round(float(dev.max()), 4),
            "ee_dev_vs_twin_4s_mean_m": round(float(dev.mean()), 4),
            "unstable_sim_warnings": r["unstable"],
            "cube_lifted": bool(max(r["cube_z"]) - float(r["cube0"][2]) > 0.08)})
    print(f"base {i} done", flush=True)
    return rows


def main(root):
    tun = json.load(open(os.path.join(HERE, "results", "phase6", "tuning.json")))
    mags = {k: v["chosen"]["mag"] for k, v in tun["events"].items()}
    os.makedirs(OUT, exist_ok=True)
    with Pool(8, initializer=init, initargs=(root, mags)) as pool:
        rows = [r for rs in pool.map(do_base, range(20)) for r in rs]
    with open(os.path.join(OUT, "dataset_index.csv"), "w", newline="") as fh:
        csv.writer(fh).writerows([["path"]] + [[r["path"]] for r in rows])
    summ = {}
    for c in CONDS:
        x = [r for r in rows if r["condition"] == c]
        summ[c] = {"n": len(x), "mag": x[0]["mag"], "lifted": sum(r["cube_lifted"] for r in x),
                   "unstable": sum(r["unstable_sim_warnings"] > 0 for r in x),
                   "ee_dev_max_median_m": float(np.median([r["ee_dev_vs_twin_4s_max_m"] for r in x])),
                   "ee_dev_mean_median_m": float(np.median([r["ee_dev_vs_twin_4s_mean_m"] for r in x]))}
    man = {"mags": mags, "summary": summ, "episodes": rows}
    json.dump(man, open(os.path.join(OUT, "manifest.json"), "w"), indent=1)
    json.dump(man, open(os.path.join(HERE, "results", "phase6", "matched_manifest.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])

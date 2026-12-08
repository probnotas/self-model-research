"""Phase 6, step 1: tune event strengths so each event moves the hand by about 4 cm (simulation only, no model).

Physics only (no rendering, no RoboJEPA). Same 20 bases, joints, shove/push directions and plans as Phase 4
(sim_events.py). Fixed before any Phase 6 model run.

Matching measure (fixed here, before tuning): for each base, the PEAK end-effector (tcp) distance from the healthy
twin over the 4 s after onset (60 frames, the Phase 4 `ee_dev_vs_twin_4s_max_m`); the event's displacement is the
MEDIAN over the 20 bases. Target 4 cm, accepted 3 to 5 cm. Peak rather than mean, because a brief shove cannot
reach a 4 cm 4-second MEAN without a peak many times larger; the mean is reported next to it.
"Breaks the task" = fewer bases with the cube lifted (> 8 cm) than the healthy twin, or any unstable-sim warning.
Search: bisection in log strength (12 steps) on the median peak; if the task breaks before 4 cm, the largest
strength on the search path that kept the task is used and recorded.
One strength per event type (not per base).
Fix (2026-12-08, sim only, before any Phase 6 model run on the matched set): the task check is not monotone in
strength (shove: one of 20 bases drops the cube at 205 to 210 N, but all 20 lift at 245 N). The first version then
fell back to "largest displacement that kept the task" and picked 245 N (10.8 cm, outside the band). Now, if the
bisection ends with nothing in the band but there are working strengths both below and above the band, a linear
scan (16 steps) between the strongest working below-band strength and the weakest working above-band strength is
run, and the in-band working strength closest to 4 cm is used. Only events without an in-band result are re-searched
(`--only`); the others keep their first result.
Usage: python phase6_tune.py <mujoco_menagerie root>  -> results/phase6/tuning.json
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

from sim_droidlike import render_episode

HERE = os.path.dirname(os.path.abspath(__file__))
SEED, N_BASE, JOINTS = 4, 20, [2, 4, 6]
TARGET, LO_OK, HI_OK = 0.04, 0.03, 0.05
# (lo, hi) of the search; "weak_motor" is a torque-limit factor where smaller = stronger
RANGES = {"weak_motor": (0.02, 1.0), "heavy_link": (1.0, 400.0), "damped_joint": (5.0, 3000.0),
          "shove": (20.0, 3000.0), "push": (2.0, 400.0), "payload": (1.0, 400.0)}
PHASE4 = {"weak_motor": 0.15, "heavy_link": 10.0, "damped_joint": 500.0, "shove": 200.0, "push": 250.0,
          "payload": 40.0}
ROOT = None
ONLY = [x for x in sys.argv[2:] if not x.startswith("-")] if __name__ == "__main__" else []


def base_setup(i):
    prng = np.random.default_rng([SEED, i, 99])
    joint = int(prng.choice(JOINTS))
    ang = prng.uniform(0, 2 * np.pi)
    direction = [float(np.cos(ang)), float(np.sin(ang))]
    base_rng = np.random.default_rng([SEED, i])
    xy = (float(base_rng.uniform(0.45, 0.62)), float(base_rng.uniform(-0.12, 0.12)))
    dy = float(base_rng.choice([-1, 1]) * base_rng.uniform(0.15, 0.28))
    return joint, direction, xy, dy, base_rng.bit_generator.state


def run(args):
    i, kind, mag = args
    joint, direction, xy, dy, state = base_setup(i)
    rng = np.random.default_rng()
    rng.bit_generator.state = state
    pert = None if kind == "none" else {"kind": kind, "joint": joint, "direction": direction, "mag": mag}
    r = render_episode(ROOT, None, xy, dy, rng, perturb=pert, long_tail=True)
    return dict(pose=r["pose"][:, :3], onset=r["onset_frame"], T=r["T"], unstable=r["unstable"],
                lifted=bool(max(r["cube_z"]) - float(r["cube0"][2]) > 0.08))


def init(root):
    global ROOT
    ROOT = root


def evaluate(pool, twins, kind, mag):
    rs = pool.map(run, [(i, kind, mag) for i in range(N_BASE)])
    peak, mean = [], []
    for r, tw in zip(rs, twins):
        on = r["onset"]
        n = min(r["T"], tw["T"])
        dev = np.linalg.norm(r["pose"][on:min(on + 60, n)] - tw["pose"][on:min(on + 60, n)], axis=1)
        peak.append(float(dev.max()))
        mean.append(float(dev.mean()))
    return {"mag": mag, "median_peak_m": float(np.median(peak)), "median_mean_m": float(np.median(mean)),
            "peak_iqr_m": [float(np.percentile(peak, 25)), float(np.percentile(peak, 75))],
            "lifted": sum(r["lifted"] for r in rs), "unstable": sum(r["unstable"] > 0 for r in rs),
            "peak_per_base_m": [round(p, 4) for p in peak]}


def main(root):
    out = os.path.join(HERE, "results", "phase6")
    os.makedirs(out, exist_ok=True)
    with Pool(8, initializer=init, initargs=(root,)) as pool:
        twins = pool.map(run, [(i, "none", None) for i in range(N_BASE)])
        twin_lifted = sum(t["lifted"] for t in twins)
        print("twins lifted", twin_lifted, flush=True)
        fp = os.path.join(out, "tuning.json")
        res = json.load(open(fp)) if ONLY else {"twin_lifted": twin_lifted, "events": {}}
        for kind, (lo, hi) in RANGES.items():
            if ONLY and kind not in ONLY:
                continue
            weak = kind == "weak_motor"  # stronger = smaller factor
            ok = lambda e: e["lifted"] >= twin_lifted and e["unstable"] == 0  # noqa: E731
            path = [evaluate(pool, twins, kind, PHASE4[kind])]
            # log-bisection on strength s in [lo, hi]
            a, b = np.log(lo), np.log(hi)
            for _ in range(12):
                m = float(np.exp(0.5 * (a + b)))
                e = evaluate(pool, twins, kind, m)
                path.append(e)
                print(kind, json.dumps({k: e[k] for k in ("mag", "median_peak_m", "median_mean_m", "lifted",
                                                          "unstable")}), flush=True)
                too_strong = (e["median_peak_m"] > TARGET) or not ok(e)
                stronger_is_bigger_mag = not weak
                if too_strong == stronger_is_bigger_mag:
                    b = np.log(m)
                else:
                    a = np.log(m)
            good = [e for e in path if ok(e)]
            if not any(LO_OK <= e["median_peak_m"] <= HI_OK for e in good):
                below = [e for e in good if e["median_peak_m"] < LO_OK]
                above = [e for e in good if e["median_peak_m"] > HI_OK]
                if below and above:
                    m0 = max(below, key=lambda e: e["median_peak_m"])["mag"]
                    m1 = min(above, key=lambda e: e["median_peak_m"])["mag"]
                    for m in np.linspace(m0, m1, 18)[1:-1]:
                        e = evaluate(pool, twins, kind, float(m))
                        e["scan"] = True
                        path.append(e)
                        print(kind, "scan", json.dumps({k: e[k] for k in ("mag", "median_peak_m", "lifted")}), flush=True)
                    good = [e for e in path if ok(e)]
            in_band = [e for e in good if LO_OK <= e["median_peak_m"] <= HI_OK]
            if in_band:
                pick = min(in_band, key=lambda e: abs(e["median_peak_m"] - TARGET))
                status = "matched"
            else:  # cannot reach the band without breaking the task: largest displacement that kept the task
                pick = max(good, key=lambda e: e["median_peak_m"]) if good else None
                status = "max_without_breaking_task" if pick else "no_working_strength"
            res["events"][kind] = {"status": status, "chosen": pick, "phase4_mag": PHASE4[kind], "search": path}
            print("CHOSEN", kind, status, pick and {k: pick[k] for k in ("mag", "median_peak_m", "median_mean_m",
                                                                          "lifted", "unstable")}, flush=True)
            json.dump(res, open(os.path.join(out, "tuning.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])

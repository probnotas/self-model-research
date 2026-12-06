# RoboJEPA probe, Phase 4: body changes vs world events in simulation (built, not yet run on the model)

Exploratory. Simulation only (MuJoCo Menagerie Franka Panda + Robotiq 2F-85 in the Phase 3c DROID-like scene). No
hypotheses, no thresholds. Status 2026-12-06: episodes rendered and analysis written; **no model output exists
yet**. The pod was stopped before the GPU run.

## Design (fixed before any model run)

The full definitions are in the docstrings of `sim_events.py` (episodes) and `phase4_analysis.py` (analysis).

- **Episodes:** 20 base episodes. Each is rendered 7 times with identical scene, plan and commanded actions:
  - **No change:** the twin.
  - **Body changes**, on one joint drawn per base (2 shoulder, 4 elbow, 6 wrist), persistent from onset:
    - weak motor: torque limit x0.15;
    - heavy link: the link that joint moves gets 10x mass;
    - damped joint: +500 N m s/rad.
  - **World events**, at onset:
    - shove: 200 N on link 7 for 0.3 s;
    - push: 250 N for 2.4 s;
    - payload: the held cube becomes 40x heavier (2 kg).
- **Onset:** the start of the lift right after the grasp.
- **Two action inputs.** Every episode stores both:
  - measured state differences (embodiment `franka`, as in Phases 1 to 3), and
  - the commanded target poses (`franka_cart_action_key`; new in `phase1_imagination.py --input command`).

  With the measured-state input, the model is told how the arm actually moved, so body changes are partly given
  to it. The command input tells it only what the arm was asked to do. The command input has no real-data
  baseline yet.
- **Measure:** wrist-camera L1, episode minus twin, at the same step and horizon (1 and 4). It is read next to the
  same difference for "copy last frame", which measures how much the image changed.
  - Summaries are per condition, with a bootstrap over the 20 bases.
  - Body vs world is read as an AUC on the raw difference, and on what is left after removing the part explained
    by image change.

## Event strengths: how they were set

Set from the physics alone (end-effector deviation from the twin; probe on bases 0 to 2, no rendering, no model).

- The first guesses moved the hand about 1 cm or less: torque gain x0.3, 3x link, +100 damping, 40 N, 15 N, 10x
  cube. The arm's position controller is stiff and re-aims every tick.
- Two simulation bugs were found and fixed in the process:
  - Mass edits now refresh MuJoCo's derived constants. Before the fix the cube was flung away.
  - The refresh no longer resets the arm's state.

Measured effect in the final 140 episodes (`results/sim_events/manifest.json`): median end-effector deviation
from the twin over the 4 s after onset, mean / max.

| Condition | Mean | Max | Cube lifted | Unstable sim |
|---|---|---|---|---|
| weak motor | 4.4 cm | 9.4 cm | 20/20 | 0 |
| heavy link | 0.8 cm | 1.0 cm | 20/20 | 0 |
| damped joint | 1.4 cm | 4.7 cm | 20/20 | 0 |
| shove | 0.1 cm | 2.1 cm | 19/20 | 0 |
| push | 27.6 cm | 58.8 cm | 20/20 | 0 |
| payload | 0.2 cm | 0.3 cm | 20/20 | 0 |

- The strengths are very uneven. Heavy link, shove and payload barely move the hand; push moves it far.
- Any body-vs-world difference must be read against this. A condition the hand barely feels can only show up in
  the image if the camera sees it some other way.

## To run (about 20 to 30 min of pod time, mostly setup)

On a new pod:

1. `./pod.sh setup`
2. Regenerate the episodes locally first: `python sim_events.py <mujoco_menagerie root>`. They are git-ignored,
   about 140 episodes.
3. `./pod.sh push`
4. `SIM=events INPUT=state_delta ./pod.sh run run_sim_baseline.sh`, then the same with `INPUT=command`.
5. `./pod.sh fetch`
6. `python phase4_analysis.py`. Fetch already places the results in `results/sim_events_<input>/`.

The episodes also still exist locally in `sim_data/events/`, so step 2 can be skipped on this machine.

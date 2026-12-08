# RoboJEPA probe, Phase 4: body changes vs world events in simulation

Exploratory. Simulation only (MuJoCo Menagerie Franka Panda + Robotiq 2F-85 in the Phase 3c DROID-like scene). No
hypotheses, no thresholds. Episodes rendered and analysis written 2026-12-06; run on the model 2026-12-07 (results
below).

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

## Results (run 2026-12-07)

**Short answer: no. The wrist-camera imagination error does not tell a body change from a world event.** It
rises with how much the hand moved, whatever the cause. This holds for both action inputs.

Run: one RTX 4090, 140 of 140 episodes ok for each input. Measured-state input: 405 s, 11.3 GB peak. Command input:
547 s, 14.9 GB peak. Numbers: `results/phase4_numbers.json`; per-run outputs in `results/sim_events_<input>/`.

### Body vs world, AUC (60 body episodes vs 60 world episodes, 0.5 = coin flip)

Above 0.5 would mean body changes raise error more than world events do.

| Input | Horizon | AUC, raw difference | AUC after removing image change |
|---|---|---|---|
| measured state | 1 (0.8 s) | 0.45 | 0.58 |
| measured state | 4 (3.2 s) | 0.55 | 0.56 |
| command | 1 (0.53 s) | 0.43 | 0.42 |
| command | 4 (2.1 s) | 0.47 | 0.56 |

"After removing image change" fits a line of the model's difference on the copy-last-frame difference (slope 0.53
to 0.63 across the four rows) and scores what is left.

### Per event: mean model difference vs twin over steps 0 to +4 after onset, [95% bootstrap CI over 20 bases]

| Event | Hand moved (median) | State, h1 | State, h4 | Command, h1 | Command, h4 |
|---|---|---|---|---|---|
| weak motor (body) | 4.4 cm | 0.020 [0.008, 0.033] | 0.017 [0.006, 0.029] | 0.016 [0.008, 0.024] | 0.017 [0.007, 0.028] |
| heavy link (body) | 0.8 cm | 0.004 [0.000, 0.009] | 0.002 [-0.002, 0.005] | 0.003 [-0.001, 0.008] | 0.001 [-0.001, 0.004] |
| damped joint (body) | 1.4 cm | 0.003 [-0.001, 0.007] | 0.003 [0.001, 0.006] | 0.002 [-0.001, 0.005] | 0.002 [0.000, 0.005] |
| shove (world) | 0.1 cm | 0.004 [0.002, 0.007] | -0.001 [-0.003, 0.002] | 0.006 [0.002, 0.011] | 0.002 [0.000, 0.004] |
| push (world) | 27.6 cm | 0.039 [0.026, 0.053] | 0.023 [0.012, 0.034] | 0.056 [0.037, 0.074] | 0.036 [0.025, 0.049] |
| payload (world) | 0.2 cm | 0.000 [-0.001, 0.001] | -0.002 [-0.003, -0.001] | 0.000 [-0.001, 0.002] | -0.001 [-0.002, 0.001] |

- The ordering follows how far the hand moved: push, then weak motor, then the rest near zero.
- Copying the last frame shows the same ordering (`post_d_copy` in the JSON), so the model's error is tracking
  image change here, as it did on real data in Phase 2.
- The command input was meant to keep the arm's actual motion out of the model's input. It did not change the
  picture.
  - Caveat from the audit ([PHASE4_AUDIT.md](PHASE4_AUDIT.md)): the two runs differ in five ways, not only the
    stream: absolute vs delta, step length (0.533 vs 0.8 s), embodiment, and whether the measured pose is also
    fed. So this does not isolate commanded vs measured. There was no bug, and the commanded stream is the
    controller's target before tracking.

![Body vs world](figs/p4_body_vs_world.png)

### Noise floor: video compression leaks the event into earlier frames

Before onset, each episode should match its twin exactly. The recorded arm data does (max difference 0 for
the bases checked, ep08 and ep13). The wrist video does not:

- Decoded wrist frames of ep08 are identical to the twin's for the first 56 frames. After that they differ by
  about 0.4 (0 to 255 scale). In the frame just before onset the difference jumps to 3.7 (push) and 1.9 (payload).
- The cause is H.264: some frames are coded from later frames, so the change at onset leaks backwards a little.
  The episodes are written as lossy MP4 to match DROID.
- In model terms, |difference vs twin| before onset has a median of 0.001 to 0.002 and a 90th percentile of 0.003
  to 0.005, depending on input and offset. The largest single value, 0.043, is ep08 with the command input,
  whose step before onset is exactly that leaky frame.
- **So heavy link, damped joint and payload sit at the noise floor.** Two of the three body changes are too small
  for this setup to see at all, and the AUC mostly compares weak motor and push against everything else.

### What this does and does not say

- It says: with event strengths that move the hand by different amounts, the error ranks events by hand
  movement, not by body vs world.
- It does not say whether the error would separate body from world at **matched** hand movement. Only weak motor
  (4.4 cm) and push (27.6 cm) are clearly above the noise, and they are far apart in size.
- Simulation only, one model size (22M), wrist view only, 20 bases.

### Run note

The first try of the command run crashed when the 50 GB pod disk filled up. `phase1_imagination.py` saves the
encoder features of every episode (about 6 GB per run) and never reads them back. I deleted those caches on the
pod (results had already been fetched) and re-ran. A pod for this needs about 60 GB, or the feature saving
turned off.

## To run again (about 30 to 40 min of pod time, mostly setup)

On a new pod:

1. `./pod.sh setup`
2. Regenerate the episodes locally first: `python sim_events.py <mujoco_menagerie root>`. They are git-ignored,
   about 140 episodes.
3. `./pod.sh push`
4. `SIM=events INPUT=state_delta ./pod.sh run run_sim_baseline.sh`, then the same with `INPUT=command`.
5. `./pod.sh fetch`
6. `python phase4_analysis.py`. Fetch already places the results in `results/sim_events_<input>/`.

The episodes also still exist locally in `sim_data/events/`, so step 2 can be skipped on this machine.

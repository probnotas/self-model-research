# Rung 19 results: detection vs sensor noise, two observables, at a matched false-alarm rate (G1)

SIMULATION ONLY (MuJoCo Playground Unitree G1, MJX, RunPod A40). Nothing here ran on hardware.

**Update from Rung 20 (2026-12-21):** on a second set of new test seeds at 1x, the same 0.5 s detector caught 53/60
sudden faults again, but only 37/60 (62%) gradual ones. Pooled over both tests, gradual detection at 1x is 88/120
(73%). Quote that instead of the 85% below. The numbers below are this rung's own and are unchanged.

## Plain-language summary (reusable)
In simulation, a Unitree G1 humanoid's wear detector compares the robot's movements with what its own learned body
model predicted. With the model predicting 0.5 s ahead instead of 0.2 s, it caught 53 of 60 sudden leg faults (88%)
and 51 of 60 slow 40-second faults (85%). That was at our standard (1x) sensor-noise setting (joint position
0.01 rad, joint velocity 0.1 rad/s, gyro 0.05 rad/s), on new test runs, with 1 false alarm in 30 normal one-minute
walks. With the 0.2 s prediction used in Rungs 18b to 18d, it caught 11 of 60 sudden faults at the same noise. Both
detectors were tuned on separate training runs to the same false-alarm budget. Detection is not diagnosis: the 0.5 s
detector also fires on many outside events (22 of 30 pushes, 25 of 30 slippery floors), so a separate body-or-world
classifier is still needed. Public data from real G1 robots suggests real joint-position noise is at least 6 times
below our 1x setting. Real velocity and gyro noise are unknown.

## The curve (test seeds 2050000+, 30 episodes per type; 95% Wilson CIs)
Sudden body changes (weak leg x0.7 or damped leg x8, 60 episodes):

| Noise | `short` (0.2 s) | `window` (0.5 s) |
|---|---|---|
| 0x | 60/60 (100%) | 59/60 (98%) |
| 0.25x | 60/60 (100%) | 59/60 (98%) |
| 0.5x | 60/60 (100%) | 59/60 (98%) |
| 0.75x | 39/60 (65%) [52, 76] | 59/60 (98%) [91, 100] |
| **1x** | **11/60 (18%)** [11, 30] | **53/60 (88%)** [78, 94] |
| 1.5x | 5/60 (8%) [4, 18] | 19/60 (32%) [21, 44] |

Gradual body changes (40 s ramp to the same strengths, 60 episodes):

| Noise | `short` | `window` |
|---|---|---|
| 0x | 60/60 | 60/60 |
| 0.25x | 60/60 | 60/60 |
| 0.5x | 57/60 | 60/60 |
| 0.75x | 15/60 | 56/60 |
| **1x** | **7/60 (12%)** | **51/60 (85%)** [74, 92] |
| 1.5x | 2/60 | 11/60 |

Normal walks triggered (of 30), and per 60 s of walking. The training target was <= 5% per 60 s:

| Noise | `short` | `window` |
|---|---|---|
| 0x to 0.25x | 0, 0 | 0, 0 |
| 0.5x | **3 (0.13 per 60 s)** | 0 |
| 0.75x | 0 | 0 |
| 1x | 0 | 1 (0.045 per 60 s) |
| 1.5x | 2 (0.09 per 60 s) | **4 (0.18 per 60 s)** |

The false-alarm rate was matched on 128 training walks. On 30 test walks it held at 1x for `window`, but was
exceeded at 0.5x for `short` and at 1.5x for `window`.

**Breakdown points** (largest level with >= 85% there and at every lower level):

| | `short` | `window` |
|---|---|---|
| Sudden body | 0.5x | **1.0x** |
| Gradual body | 0.5x | **1.0x** |
| Slippery patch | 0.25x | 0.25x |
| Slippery floor | 0.5x | 0.75x |
| Gradual floor | 0x | 0.25x |
| Push | 0x | 0.5x |

## Hypotheses
| | Prediction | Result | Verdict |
|---|---|---|---|
| H1 (supports E2) | `window`'s sudden-body breakdown at least one step above `short`'s | 1.0x vs 0.5x (two steps) | **PASS** |
| H2 (rejects E2) | equal breakdown points | not equal | **FAIL** |
| H3 (gradual) | `window` detects >= 50% of gradual body changes at its breakdown level (1x) | 51/60 = 85% | **PASS** |
| H4 (specificity, descriptive) | see below | | |

**H4.** At 1x, `window` detects:
- body changes: 88% sudden, 85% gradual;
- slippery floor 25/30, push 22/30, slippery patch 17/30, gradual floor 6/30.

So it is better at body changes than at every world event, but not by much for slippery floors and pushes. The
gate is a detector, not an attributor.

**Detection delay, `window` at 1x:**
- Sudden body: median 4.3 s after onset.
- Gradual body: median 35.7 s after the ramp starts, with misses counted as never. That is past the 30 s bar 18d
  used; it is not a hypothesis here. The change reaches full strength at 40 s.

## What changes in how 18b, 18c and 18d read
- Those rungs "failed at 1x". This run says the failure belongs to the 0.2 s observable, not to detection on a noisy
  walking body as such.
- On the same episodes, with the false-alarm rate matched on training seeds, predicting 0.5 s ahead moved the
  breakdown from 0.5x to 1.0x. That fits E2 (the observable was limiting).
- It does not rule out E1 (1x being too harsh). Both can be true.
- Whether 1x is realistic stays open.
- This is still the same kind of signal (forward self-model prediction error), only over a longer horizon. It was the
  first horizon tried beyond 18c's 1 and 10 steps; no other horizon was tested.

## Anchor marks: real G1 noise (public data, report only)
Data:
- Unitree's `G1_WBT_*` datasets on Hugging Face (Apache-2.0), real G1 teleoperation at 30 fps.
- Two files each of `G1_WBT_SMPL_Brainco_Walk_To_Table_Put_Cups_And_Rack_Plates_In_Dishwasher_v0` and
  `G1_WBT_Brainco_Walk_To_Table_Put_Cups_And_Rack_Plates_In_Dishwasher`, plus 18d's shelf file.
- 593,272 frames, 394 episodes, about 175,000 walking frames.
- Script: `real_noise_walking.py`; output: `results/real_noise_walking.json`.

| Channel | Real G1, upper bound | Our 1x | Real as a fraction of 1x |
|---|---|---|---|
| Leg joint position, all frames (median joint) | 0.000024 to 0.000032 rad | 0.01 rad | about 0.003x |
| Leg joint position, walking frames only (worst joint) | <= 0.0017 rad | 0.01 rad | <= 0.17x |
| Gravity vector, walking frames (worst component) | <= 0.0016 | 0.02 | <= 0.08x |
| Joint velocity, gyro, linear velocity | not recorded in any public G1 data found | 0.1 rad/s, 0.05, 0.05 | unknown |

- The walking-frame numbers are loose upper bounds. At 30 fps, the second difference during walking still contains
  real motion.
- The curve scales all channels together. The measurable channels sit far below 1x, but the curve can't be read at
  one "real" point until velocity and IMU noise are known. Measuring those is the natural next step.

## What ran
Everything followed PREREG.md (commit bf4ef9b). The d and h for each of the 12 cells were chosen on training seeds
and committed before any test episode.
- **Pod:** `28gopv7e9sgih1` (A40, $0.59/hr). Created 00:40 UTC, terminated 01:40 UTC: about 1.0 GPU-hour of the
  3-hour cap, roughly $0.60.
- **Models:** md5 matched the backup.
- **Same-space checks** passed: inverse MLP R2 0.99, forward 0.98.
- **Error rollout:** the forward-model error rollout was rewritten as one jitted GPU function (18d's re-compiled on
  every call). It was checked against 18d's error code on training walks: max relative difference 1.1e-3 at H = 10
  and 2.4e-3 at H = 25. Same maths, float32.
- **Training:** 128 normal walks (no falls) and 240 change episodes (54 fell at some point; errors after a fall are
  not used).
- **Test:** 270 episodes on new seeds, simulated once and scored in all 12 cells. Every cell had eligible settings
  (33 to 43 of 50).

## Limits
- Simulation only: one policy, one robot model, 30 episodes per type.
- Some cells' 95% CIs are wide. At 1x, `window`'s sudden-body CI is 78% to 94%, so its lower end is below 85%.
- The test false-alarm rate exceeded the training target in two cells (see above).
- The push is a steady force over the whole straight (Rung 17's definition), not a brief shove.
- Only two horizons were compared.
- Detection only. End-to-end body/world accuracy with the 18b classifier was not scored in this rung.

## Deviations from PREREG.md
None.

## Housekeeping
- Pod `28gopv7e9sgih1` **terminated**. No new models were trained.
- Gate settings were copied to `brax_ant/g1_models_backup/r19_train19.json` (md5 a53763f5...). `MD5SUMS.txt` there
  lists every backup file.
- No volumes were created. Other pods and volumes were not touched.
- The 18e draft (`rung18e_g1_real_noise/`) was superseded by this rung and is not committed.

## Files
`results/train19.json` (all 12 cells x 50 settings on training seeds), `results/test19.json` (every cell, per type,
with CIs, delays and hypotheses), `results/real_noise_walking.json`, `results/run19.log`.

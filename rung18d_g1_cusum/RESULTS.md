# Rung 18d results: CUSUM wear gate on sudden and gradual changes (G1)

SIMULATION ONLY (MuJoCo Playground Unitree G1, MJX, RunPod A40). Nothing here ran on hardware.

## Plain-language summary (reusable)
In simulation, we tested a slow "wear detector" for a Unitree G1 humanoid. It adds up, over many seconds, how
much the robot's own learned body model fails to predict its movements, compared with that robot's normal
walking at the start of the episode. On clean simulated sensors it caught 100% of training changes, both sudden
faults and slow 40-second wear. At our "realistic" sensor noise level (1x: joint position 0.01 rad, joint
velocity 0.1 rad/s, gyro 0.05 rad/s) it failed. On new test runs it caught 13 of 120 body changes (10.8%), with
no false alarms on 30 normal walks, so the pre-registered stop rule ended the test.

One side finding matters for how to read all of Rungs 18 to 18d. Public recordings from a real G1 show joint
position noise of at most about 0.00003 rad, roughly 300 times smaller than our 1x level. Our 1x level matches
the noise that sim-to-real training papers inject on purpose for robustness. It may overstate real
joint-encoder noise by a wide margin. Joint-velocity and IMU noise could not be checked from that data.

## What ran
Everything followed PREREG.md, committed in bc97ee1 with d and h fixed before any test episode.
- **Pod:** qcrhq2gf28zn5a (A40), created 20:55 UTC and terminated about 22:03 UTC, so about 1.1 GPU-hours of the
  4-hour budget, roughly $0.65 at $0.59/hr.
- **Models:** uploaded from `brax_ant/g1_models_backup/`, with md5 matching the backup.
- **Same-space checks** (held-out training transitions) passed.
  - Inverse MLP: median offset 0.003 sd, sd ratio 1.00, R2 0.99.
  - Forward MLP: median offset 0.001 sd, sd ratio 1.00, R2 0.98.
- **Training (seeds 1860000+ normal walks, 1710000+ sudden, 1940000+ gradual):** 50 settings tried, 41 met the
  1x false-alarm cap (<= 5% per 60 s). The pre-registered rule picked d = 0.5, h = 20.
- **Step 2, gate-only check on test seeds (1950000+, 1x):** the stop rule fired (body detection 10.8% < 50%).
  Full scoring, the exploratory noise levels and terrain were not run, as pre-registered.

## Training seeds, chosen gate (d = 0.5, h = 20)
| | 0x | 0.5x | 1x | 2x |
|---|---|---|---|---|
| Normal-walk triggers per 60 s (128 walks) | 0.366 | 0.052 | 0.031 | 0.021 |
| Body + lasting-world changes detected (of 210) | 100% | 67.6% | 17.6% | 10.0% |

At 1x, by type: weak 6.7%, damped 16.7%, slippery patch 23.3%, slippery floor 53.3%, push 13.3%, gradual weak 3.3%,
gradual damped 13.3%, gradual floor 6.7%.

Every setting that detected more at 1x also fired too often on normal walks. Examples: d = 1, h = 5 detected 67.1% but
triggered 0.85 times per 60 s at 1x. d = 0.25, h = 10 detected 94.3% and triggered 1.17 times per 60 s.

The chosen gate fires on clean sensors more often (0.37 per 60 s) than at 1x. With clean sensors the per-episode
spread is tiny, so ordinary slow drift in a normal walk accumulates quickly. The gate was tuned at 1x only, as
specified.

## Test seeds, 1x noise (gate decisions only, 30 episodes per type)
| Type | Detected |
|---|---|
| Normal walks | 0/30 |
| Weak leg (sudden) | 4/30 |
| Damped leg (sudden) | 6/30 |
| Slippery patch | 10/30 |
| Slippery floor | 13/30 |
| Push | 3/30 |
| Weak leg (gradual) | 1/30 |
| Damped leg (gradual) | 2/30 |
| Slippery floor (gradual) | 1/30 |

Sudden body 10/60 (16.7%); gradual body 3/60 (5.0%); all body 13/120 (10.8%). This matches the training-seed rates.

## Hypotheses (1x, flat)
| | Bar | Result | Verdict |
|---|---|---|---|
| H1 | normal walks triggered <= 10% and called body <= 5% | 0/30 triggered, so 0/30 called body | **PASS** (trivially: the gate barely fires) |
| H2 | >= 85% of sudden body AND >= 85% of gradual body detected | 16.7% and 5.0% | **FAIL** |
| H3 | end-to-end >= 85% over 240 changes | not scored (stopped). Upper bound from gate decisions: 13 body + 24 lasting world + 30 push = 67/240 (27.9%) | cannot pass |
| H4 | median delay, gradual body, <= 30 s (misses = never) | 3/60 detected, so the median is "never" | **FAIL** |

## Side task: real G1 joint-position noise (report only, did not change this rung)
- **Source:** `unitreerobotics/G1_WBT_SMPL_Brainco_Supermarket_Shelf_Organizing` on Hugging Face (Apache-2.0),
  one file (`data/chunk-000/file-001.parquet`, 53.8 MB). It is real G1 whole-body teleoperation at 30 fps:
  111,795 frames, 85 episodes. `observation.state.robot_q_current` has 36 values, read as 7 base values plus 29
  joints.
- **Method** (`real_noise_estimate.py`, output `results/real_noise_estimate.json`): white noise of sd s adds
  6 s^2 to the variance of the second difference. The spread is taken on each joint's stillest 20% of frames, so
  this is an upper bound (some motion remains, and any driver filtering lowers it further).

| | Real G1 (upper bound) | Our 1x |
|---|---|---|
| Joint position noise, median over 12 leg joints | 0.000032 rad | 0.01 rad |
| Joint position noise, worst joint (any) | 0.00015 rad | 0.01 rad |
| Smallest position step in the arm joints | 1.198e-5 rad (= 2 pi / 2^19, a 19-bit encoder) | n/a |
| Joint velocity noise | not recorded in this dataset | 0.1 rad/s |
| IMU noise | not recorded | 0.02 rad, 0.05 rad/s |

- This dataset says real G1 joint-position readings are roughly 70 to 300 times cleaner than our 1x level.
- Joint velocity on the real robot is usually a filtered numerical derivative, and its noise can be much larger
  than the position noise. This data cannot tell us. So these numbers don't show the whole 1x setting is too
  high, only its joint-position part.
- Limits: the data is upper-body teleoperation with the robot mostly standing, not walking. Leg readings while
  standing may be quieter than while walking.

## Honest read
1. **Accumulating over seconds did not rescue the self-model surprise at 1x.** 18c (0.5 s persistence) caught
   10 to 15% at 1x; 18d (CUSUM) caught 10.8% of body changes. At 1x, a 0.7x weak leg or 8x damping shifts the
   10-step prediction error by only a small fraction of its own per-episode spread. The CUSUM drift d has to sit
   above that shift to stop normal walks from triggering. The 10-step errors overlap in time, so normal walks
   drift in long runs, which a CUSUM mistakes for a change.
2. **On clean and half-noise sensors it works.** Training detection was 100% at 0x and 67.6% at 0.5x, including
   gradual 40 s wear.
3. **The noise level is the open question.** For joint positions, real G1 encoders look far cleaner than our 1x.
   If the true sensor noise is nearer our 0x to 0.5x for most channels, the wear detector may already be good
   enough. If joint velocity really is 0.1 rad/s noisy, it is not. The next step is to measure (or obtain)
   real velocity and IMU noise while walking. A "realistic" level should be defined from that, and pre-registered,
   before building more detectors. That would be a spec change, so it is proposed here, not done.

## Limits
- Simulation only, one policy, one robot. Only the 1x gate check ran on test seeds.
- The push is a steady force over the whole straight (Rung 17's definition), not a brief shove.
- Episodes are 72 s (60 s straight, then the turn the frozen classifier's `step` feature needs).
- The exploratory terrain code (100 x 100 m heightfield) was smoke-tested but not run at full scale.

## Deviations
None from PREREG.md.

## Housekeeping
- Pod qcrhq2gf28zn5a **terminated**. No new models were trained. The gate's settings file was copied to
  `brax_ant/g1_models_backup/r18d_train_gate.json` (md5 875ba58f...). `MD5SUMS.txt` in that folder lists every
  backup file.
- No network volumes were created. Other pods and volumes were not touched.

## Files
`results/train_gate.json` (all 50 settings: false-alarm rate and detection by noise level and type),
`results/gatecheck.json`, `results/summary.json`, `results/run18d.log`, `results/real_noise_estimate.json`.

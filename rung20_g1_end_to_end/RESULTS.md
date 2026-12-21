# Rung 20 results: detect, then decide body or world, end to end (G1)

SIMULATION ONLY (MuJoCo Playground Unitree G1, MJX, RunPod A40). Nothing here ran on hardware.

## Plain-language summary (reusable)
In simulation, a Unitree G1 humanoid had to notice by itself that something had changed, then decide whether its own
body was at fault. At our standard (1x) sensor-noise setting (joint position 0.01 rad, joint velocity 0.1 rad/s, gyro
0.05 rad/s), on new test runs, it asked for a repair in 87 of 120 leg faults (72.5%). It never asked for one by mistake:
0 of 120 outside events and 0 of 120 normal one-minute walks. **We had set 75% of faults as the bar in advance, so the
end-to-end claim does not pass.** Of the 33 faults that got no repair request, 30 were never noticed. Slow 40-second
faults were the weak spot: it noticed 37 of 60. When it did notice a fault, it blamed its body 87 times out of 90. The
main classifier uses a perfect foot-slip reading that a real G1 does not have, but a version without that reading did
just as well (88 of 120, also with no false repairs). Every version still uses the robot's own body velocity from the
simulator (with noise added), which a real G1 would have to estimate.

## Hypotheses (arm A, 1x noise, 95% Wilson CIs)
| | Bar | Result | |
|---|---|---|---|
| H1: body changes detected and called body | >= 75% | 87/120 = 72.5% [63.9, 79.7] | **FAIL** |
| H2: world events called body | <= 10% | 0/120 = 0% [0, 3.1] | pass |
| H3: normal walks called body | <= 5% | 0/120 = 0% [0, 3.1] | pass |
| H4: repair-decision accuracy | >= 85% | 207/240 = 86.3% (bootstrap [81.7, 90.4]) | pass |
| **All four (the claim)** | | | **FAIL** |

H1 missed by 3 episodes (90 were needed). H4 passes on its point estimate only: its interval includes values below
85%. A detector that never fires would score 50% on H4.

## Per type (arm A, 1x, 30 episodes each; 120 normal walks)
| Episode | Detected | Called body | Called world | No call (fell in window) |
|---|---|---|---|---|
| Weak leg, sudden | 24 | 23 | 1 | 0 |
| Damped leg, sudden | 29 | 29 | 0 | 0 |
| Weak leg, gradual | 17 | 15 | 2 | 0 |
| Damped leg, gradual | 20 | 20 | 0 | 0 |
| Slippery patch | 13 | 0 | 6 | 7 |
| Slippery floor | 21 | 0 | 10 | 11 |
| Gradual slippery floor | 4 | 0 | 2 | 2 |
| Push | 21 | 0 | 21 | 0 |
| Normal walk (120) | 4 | 0 | 4 | 0 |

- **Where body changes are lost:** 30 missed by the detector, 3 called world, 0 no call. The detector is the limit,
  not the classifier.
- **The zero false repairs are partly silence.** Of the 120 world events, 61 were never detected and 20 were detected
  but the robot fell inside the 10 s window. The classifier judged the other 39 and called all 39 world, including
  all 21 detected pushes, which had been the expected weak point.
- **Classifier on detected change episodes with a full window:** 126/129. AUROC 0.998 (secondary).
- **Time from the change to a decision** (median, misses counted as never): 15.1 s sudden, 48.9 s gradual. The gradual
  decision comes after the 40 s ramp has ended.
- **18d's score** (world events must also be detected): 135/240, against a ceiling of 158/240 from this run's
  detections. The prereg's estimate of the ceiling was 182/240.
- No trigger came before the change. 45 episodes had falls, all on slippery ground.

## Rung 19's gradual detection did not hold up
The same detector with the same settings, on two sets of new test seeds at 1x:

| | Rung 19 test | Rung 20 test | Pooled |
|---|---|---|---|
| Sudden body changes | 53/60 (88%) | 53/60 (88%) | 106/120 (88%) |
| Gradual body changes | 51/60 (85%) | **37/60 (62%)** | 88/120 (73%) |
| Normal walks triggered | 1/30 | 4/120 | 5/150 |

Sudden detection repeated exactly. Gradual detection did not. Rung 20's training seeds gave 40/60, close to this test,
so Rung 19's 85% looks like a lucky draw. **Quote about 73% (pooled) for gradual faults at 1x, not 85%.** H1's bar was
set using Rung 19's figure (a ceiling of about 87%); this run's ceiling was 90/120 (75.0%), so H1 needed every detected
body change to be called body.

## Arms at 1x
| Arm | Body called body | World called body | Normal called body | Repair decision |
|---|---|---|---|---|
| A: frozen 18b classifier | 87/120 | 0/120 | 0/120 | 207/240 (86.3%) |
| B: no slip sensor, refit | 88/120 | 0/120 | 0/120 | 208/240 (86.7%) |
| C: with slip, refit | 88/120 | 0/120 | 0/120 | 208/240 (86.7%) |
| A with the `step` feature (check) | 87/120 | 0/120 | 0/120 | 207/240 (86.3%) |

- **The slip sensor is not needed here.** B, which never sees simulator foot velocity or contact, matches C. The
  "perfect slip sensor" caveat therefore matters little at 1x for these change types. B had no pre-registered bar.
- Refitting at trigger time (C against A) changes one episode.

## Other noise levels (exploratory, same rollouts, arm A)
| Noise | Body called body | World called body | Normal called body | Repair decision |
|---|---|---|---|---|
| 0x | 119/120 | 1/120 | 0/120 | 238/240 (99.2%) |
| 0.5x | 120/120 | 1/120 | 0/120 | 239/240 (99.6%) |
| 0.75x | 114/120 | 1/120 | 0/120 | 233/240 (97.1%) |
| **1x** | **87/120** | **0/120** | **0/120** | **207/240 (86.3%)** |
| 1.5x | 32/120 | 0/120 | 0/120 | 152/240 (63.3%) |

At 0.75x and below, the same pipeline is above all four bars. These levels were declared exploratory, so this is not a
pass. It says noise near 1x is what breaks the pipeline, by hiding faults from the detector.

## Deviations and notes
- None from the pre-registration (commit 988cbca, pushed before any test episode was simulated). The test ran once.
- The prereg records a small training-seed mismatch with Rung 19 at 1x (94 against 92 of 120 detected).
- Saved Wilson lower bounds for 0/120 print as about -3e-18 in `test20.json`; that is rounding error for 0.

## Limits
- Simulation only: one policy, one robot model, and the same change types and strengths used in training.
- Body or world only. It does not say which leg.
- One change per episode. The push is a steady force along the whole straight, not a brief shove.
- Whether 1x is realistic is open: no public G1 data found records joint velocity or gyro noise.
- **Body linear velocity comes from the simulator** (with noise added). It is part of the self-models' input, so the
  detector and all three arms depend on it. A real G1 does not measure it directly and would need a state estimator.
  Arm B removes only the foot-slip signal, not this one. (Added after the results were first committed.)
- Policy inputs stay noise-free; noise is on the self-model, detector and classifier inputs.

## Files
`results/test20.json` (all arms and levels), `results/rows_<level>.json` (every episode's trigger and features),
`results/train20.json` (training checks, B and C weights), `results/run.log`. The raw test rollouts (0.9 GB) were not
kept; they can be simulated again from the seeds, though not bit-identically.

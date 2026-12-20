# Rung 18c results: self-model surprise gate, calibrated per episode (G1)

SIMULATION ONLY (MuJoCo Playground Unitree G1, MJX, RunPod A40). Nothing here ran on hardware.

## Plain-language summary (reusable)
In simulation, we tested a change detector for a Unitree G1 humanoid. It flags a change when the robot's own
learned model of its body keeps failing to predict its next movements, measured against that same robot's
normal walking earlier in the episode. On clean sensors it works well. On training runs it caught 98% of real
changes (a weak or damped leg, a slippery patch or floor) and flagged 0 of 128 normal walks. At realistic sensor noise
(1x) it failed. On new test runs it caught 6 of 60 body changes (10%) and 9 of 60 slippery-ground changes
(15%), while flagging 0 of 30 normal walks. The pre-registered stop rule ended the test there. The noise
hides the change in the prediction error, so the detector stays quiet whether or not something changed.

## What ran
Everything followed PREREG.md, committed in 7a4b5e0 with the gate settings fixed before any test episode.
- New A40 pod 40mk4ukuqx8a6b (created 19:33 UTC, terminated about 20:11 UTC), so about 0.65 GPU-hours of the
  4-hour budget, roughly $0.40 at $0.59/hr.
- Models were uploaded from `brax_ant/g1_models_backup/`, and their md5 matched the backup (walk params
  7edd3c84..., detectors 5a1d7d29..., g1_train.json 0325e096..., 18b gain bb58ff12...).
- Same-space checks on Rung 17's MLPs (held-out training transitions) passed. Inverse: median offset 0.003 sd,
  sd ratio 1.00, R2 0.99. Forward: 0.003, 1.00, 0.98. Nothing needed fixing.
- **Training (seeds 1860000+ normal walks, 1710000+ changes).** 56 settings were tried, and 50 met the
  pass-through cap (<= 10% at every noise level). The pre-registered rule picked H = 10 steps (0.2 s), k = 3,
  P = 0.5 s.
- **Step 2, gate-only check on test seeds (1910000+, 1x noise):** the stop rule fired (body-change detection
  10% < 50%). Steps 3 and 4 (all noise levels, terrain) were not run, as pre-registered.

## Training seeds, chosen setting (H = 10, k = 3, P = 0.5 s)
| | 0x | 0.5x | 1x | 2x |
|---|---|---|---|---|
| Normal walks passed (of 128) | 0.0% | 4.7% | 1.6% | 1.6% |
| Weak leg detected (of 30) | 96.7% | 66.7% | 10.0% | 6.7% |
| Damped leg | 100% | 90.0% | 16.7% | 0% |
| Slippery patch | 100% | 30.0% | 6.7% | 6.7% |
| Slippery floor | 96.7% | 43.3% | 20.0% | 0% |
| Push | 100% | 70.0% | 20.0% | 10.0% |

No setting that met the pass-through cap detected more than 13.3% of body and lasting-world changes at 1x. The
setting with the best 1x detection (H = 10, k = 2, P = 0.25 s: 66.7% at 1x) passed 40.6% of normal walks at 1x
and 44.5% at 0.5x.

## Test seeds, 1x noise (gate decisions only)
| | Detected |
|---|---|
| Normal walks | 0/30 |
| Weak leg | 2/30 |
| Damped leg | 4/30 |
| Slippery patch | 3/30 |
| Slippery floor | 6/30 |
| Push | 8/30 |

Body changes 6/60 (10.0%); lasting world changes 9/60 (15.0%). These match the training-seed rates (10 to 20%).

## Hypotheses
| | Bar | Result | Verdict |
|---|---|---|---|
| H1 gate quiet | normal walks passed <= 10% at 0x, 0.5x, 1x | 1x: 0/30. 0x and 0.5x not run (stopped) | not tested in full (1x part met) |
| H2 gate sensitive | at 1x, >= 85% of body AND of lasting world changes detected | 10.0% and 15.0% | **FAIL** |
| H3 false repair flags | normal walks called body <= 5% | not run (stopped) | not tested |
| H4 end-to-end | >= 85% at 0x, 0.5x, 1x | not run (stopped) | not tested |

## Honest read
1. **Per-episode calibration works on clean sensors.** On training seeds the gate caught 98.3% of changes with
   0 of 128 false passes at 0x. The idea of comparing the robot with its own first 5 s of walking is sound.
2. **Sensor noise swamps the surprise signal.** The forward model is rolled out from a noisy state and compared
   with a noisy state, so its error is dominated by sensor noise at 1x. The per-episode calibration moves the
   threshold up with the noise, which keeps false passes low. But a weak leg or a slippery floor adds too little
   on top to clear it. Detection falls from 98% (0x) to 58% (0.5x) to 13% (1x) on training seeds, and to
   10 to 15% on test.
3. **This is the same wall as 18b, from a different detector.** D0 (18b) and the forward-model surprise (18c)
   both work step by step on raw noisy states and both collapse at 1x. Rung 18b's classifier, which averages
   statistics over 10 s, kept 93% accuracy at 1x. The information is there at 1x, but only after averaging over
   seconds, not within 0.5 s.
4. **Likely next directions** (each needs its own pre-registration):
   - Gate on the same long-window statistics the classifier uses (Rung 17's `size`, calibrated per episode).
   - Smooth the error over several seconds instead of 0.5 s, with persistence measured in seconds.
   - Put a state estimator (a filter) in front of the self-model so it sees denoised states.

## Limits
- Simulation only, one policy, one robot, 30 test episodes per type, and only the 1x gate check ran on test.
- Push in Rung 17 is a steady force while the pelvis is in the patch, not a brief shove (see PREREG.md).
- Changes start at 6 to 8 s, later than in Rungs 17 to 18b (4 to 6 s), so the episode has a healthy calibration
  window.

## Deviations
None from PREREG.md.

## Housekeeping
- Pod 40mk4ukuqx8a6b **terminated**. No new models were trained in this rung. The pod held only the uploaded
  backups (md5 unchanged) and rollout data, so nothing new needed backing up.
- No network volumes were created.

## Files
`results/train_gate.json` (every setting tried, with pass-through and detection by noise level and change),
`results/gatecheck.json` (test-seed trigger times at 1x), `results/summary.json`, `results/run18c.log`.

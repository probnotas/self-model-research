# Rung 18 pre-registration: G1 robustness of body-vs-world attribution (SIMULATION ONLY)

Written and committed before any test episode (seeds 1800000+ and 1850000+) is simulated. Not edited after.
Smoke tests used separate seeds (1890000+, 1895000+). Nothing here ran on a real robot.

## What is reused, unchanged
- Rung 17 **run 2**: the walking policy and self-models (`/workspace/g1_out`), and the frozen
  `healthy_ref.json`, `logistic.json` and `strengths.json` in `rung17_g1/results_run2/` (commit f61f5cf).
- Rung 17 features (slip, share, asym, acc_persist, acc_consist, step), windows, turn test and event code.
- Change strengths (run 2): weak leg kp x0.7, damped leg x8, slippery patch x0.25, slippery floor x0.25,
  push 0.1 x body weight. Plus normal walks (no change).
- The classifier and features are not changed, except in the one follow-up the stop rules allow.

## Hypotheses and bars
- **H1 (noise):** on flat ground with "realistic" (1x) sensor noise, accuracy >= 90%.
- **H2 (terrain):** on rough terrain with no noise, accuracy >= 90%, AND normal walks are called "body" in
  <= 10% of usable normal walks. Judged at each terrain level that is run.
- **H3 (combined):** realistic noise + mild terrain, accuracy >= 85%.

**Accuracy** = correct / usable over the five change types (2 body, 3 world), as in Rung 17. "Usable" means
the robot did not fall before the end of the decision window. Also reported: correct / all episodes
(unusable counted as wrong). A call is "body" when the frozen logistic's logit > 0.

## Conditions
- **Noise** (std; 1x = joint pos 0.01 rad, joint vel 0.1 rad/s, IMU angular vel 0.05 rad/s, IMU orientation
  0.02 rad, base linear vel 0.05 m/s): none (reference), low 0.5x, realistic 1x, high 2x.
  - Added to every proprioceptive signal the self-model and classifier see: 29 joint positions, 29 joint
    velocities, gravity direction in the pelvis frame (orientation; 0.02 per component, the small-angle
    equivalent), gyro, and body-frame linear velocity. One noisy stream per episode, seeded per episode and level.
  - **Policy inputs stay clean.** The policy was trained with Playground's default observation noise, so the brief
    allows noising them, but noising them would change the gait itself. Keeping them clean isolates the question
    of whether the self-model and classifier survive noisy sensors. Logged here as the choice made.
  - Foot speed during contact (the `slip` feature) and foot contact flags are not in the brief's sensor list and
    stay clean. This is a limit of the test.
  - Noise is applied to recorded rollouts, so the noise levels share the same simulated episodes.
- **Terrain:** a MuJoCo heightfield of random bumps (smoothed white noise, bumps about 20 cm across), 640 x 640
  cells over 50 x 50 m (7.8 cm cells), using Playground's G1 rough-terrain scene with this heightfield in place
  of its own. New random terrain per episode, seeded by the episode seed. Max height: mild 2 cm, moderate 4 cm.
  The fall test uses pelvis height minus the level's max bump height (< 0.45 m) or tilt (up < 0.3).
- **Episodes:** 30 per change type plus 30 normal walks per condition (seeds 1800000+, shared across conditions),
  128 normal walks per terrain level for the sanity check (seeds 1850000+).

## Order and stop rules
1. **Sanity:** 128 normal walks per terrain level, no change, no noise; report fall rates. If the mild fall rate is
   > 20%: no terrain or combined steps; do noise only. The policy is not retrained without asking.
2. **Noise only**, flat ground: none, low, realistic, high.
3. **Terrain only**, no noise: mild, then moderate (skipped if mild falls > 20% in step 1).
4. **Combined:** realistic noise on the mild-terrain rollouts.
- If realistic-noise accuracy is < 75%: stop after step 2 and report. Then, as a separate, labelled follow-up,
  refit ONLY the logistic (same six features) on Rung 17's tuning seeds with realistic noise added (no test
  episodes), and re-run step 2 once with it. Both are reported.
- **Budget:** 6 GPU-hours on the pod (this rung's pod start: 2026-12-20 07:49 UTC). If hit, stop and report.

## Metrics per condition
The brief was cut off at the start of its metrics list. These are reported, matching Rung 17:
- accuracy (correct / usable) and correct / all episodes; AUROC body vs world;
- per change type: correct / usable, falls, unusable episodes, median logit;
- normal walks: how many are called "body" (false repair flags), and falls;
- sanity fall rates per terrain level.

## Expectation, written before running
On Rung 17 run 2's own flat, clean held-out set, 14 of 30 normal walks already had logit > 0. The classifier was
fit on change episodes only, never on normal walks. So the H2 false-flag bar (<= 10%) will probably fail even on
flat ground; the clean flat condition on the new seeds is reported as the baseline for that. All results are
reported as they come, including failures.

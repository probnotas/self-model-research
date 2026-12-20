# Rung 18b pre-registration: noise-robust, gated body-vs-world attribution on the G1

SIMULATION ONLY (MuJoCo Playground Unitree G1, MJX, on a RunPod A40). Nothing here runs on hardware.

Written and committed before any test episode is simulated. Not edited after test episodes start; any
deviation goes in RESULTS.md.

## What is reused, frozen
- Rung 17 run-2 walking policy (`/workspace/g1_out/g1_walk_params.pkl`); it is not retrained.
- Rung 17 run-2 self-models (inverse and forward MLPs, `detectors.pkl`); they are not refit.
- Rung 17's change injection and strengths (`rung17_g1/results_run2/strengths.json`): weak leg kp x0.7, damped leg
  x8, slippery patch x0.25, slippery floor x0.25, push 0.1 x body weight. Rung 17's six features (slip, share,
  asym, acc_persist, acc_consist, step).
- Rung 18's sensor-noise model (`NOISE_1X`, applied to the self-model and classifier inputs and to the detector's
  state inputs; the policy's own inputs, foot slip and foot contact stay clean, as in Rung 18) and Rung 18's mild
  terrain (2 cm heightfield).

## The three changes
1. **Gate (change detector).** The attribution classifier only runs on episodes the detector flags.
   - Detector: D0 + persistence, the Rung 12 safety-ladder detector, ported to the G1 with the same recipe.
     g = sum(r_hat . r) / sum(r^2) per actuator group over a trailing 1 s window, where r = executed action minus
     the policy mean and r_hat comes from a gain-inverse MLP on [state, policy mean, next state]. Floor 1e-3.
     z = (log g - nominal mean) / nominal sd. D0 = max over groups |z|. Persistence: S_t = min of D0 over the last
     p steps. An episode is flagged if S_t >= th at any step in [tc, tc + 6 s).
   - Groups: left leg (6), right leg (6), everything else (17).
   - D0 never existed for the G1, so its gain MLP is new. It is fit on Rung 17's healthy det-seed walks (128, clean
     sensors), the same kind of data Rung 12 used.
   - z stats: from 128 new clean normal walks on training seeds (cal, 1860000+).
   - Threshold: for each p in {0.25, 0.5, 1, 2} s, th = the largest, over the four noise levels, of the 95th
     percentile of the per-walk peak S on the cal normal walks. One threshold for all noise levels; the robot does
     not know the noise level.
   - Persistence p: the value with the highest detection rate of change episodes on Rung 17's tuning seeds
     (1710000+), pooled over 0x, 0.5x and 1x noise; ties go to the shorter p.
   - All of this uses training seeds only.
   - **Normalization check.** D0 was checked before (Demo/VIDEOS.md, rung12/common12.py:160): no bug. The Rung 10
     helper `signals.apply_mlp` returns normalized outputs. Rung 17's `mlp_np` and this rung's `mlp_raw`
     un-normalize them. `assert_same_space` checks, on held-out training transitions, that each model's
     predictions have the mean and spread of its targets. It is run on the gain MLP and on Rung 17's inverse and
     forward MLPs, and the run fails on a mismatch.
2. **Mixed-noise training.** One logistic regression (same six features) per window length, fit on Rung 17's
   tuning-seed change episodes, each scored at 0x, 0.5x, 1x and 2x noise (equal shares). It is fit on all usable
   change episodes (not only gated ones). The healthy references are recomputed from the clean cal normal walks.
   No test episodes are used in any fit.
3. **Two window lengths.**
   - Short: the Rung 17 5 s window starting at tc + 1 s.
   - Long: 10 s from tc + 1 s, averaging the five before-window features (slip, share, asym, acc_persist,
     acc_consist) over 10 s, with its own healthy reference. The `step` feature is the same in both.
   - So that 10 s fits before the turn, the turn and step test move from tc + 6 s to tc + 11 s in every Rung 18b
     episode (training and test alike).
   - Both lengths are reported. Neither is picked after seeing test results.

## Seeds
- Test: 1870000+ (30 per condition: 30 normal walks plus 30 of each of the 5 changes). Never used in Rungs 17 or 18.
- Training: Rung 17 det (1700000+) and tune (1710000+) seeds, which were training seeds there too, plus new cal
  seeds 1860000+.
- Smoke runs use 1880000+ / 1885000+, and their results are discarded.

## Hypotheses (flat ground)
- **H1 (gate):** on normal walks, the detector passes <= 10% of walks to the classifier at EVERY noise level
  (0x, 0.5x, 1x, 2x).
- **H2 (end-to-end false flags):** normal walks ending up called "body" (passed by the gate AND logit > 0)
  <= 5% at every noise level.
- **H3 (accuracy):** end-to-end accuracy on change episodes (detected AND correctly attributed; missed or
  unusable episodes count as wrong, denominator = all 150 change episodes) >= 90% at 0x, 0.5x and 1x.
- **H4 (no clean regression):** at 0x, end-to-end accuracy >= 95% and normal walks called body <= 5%.
- 2x noise: exploratory, no bar.
- H2, H3 and H4 are judged separately for each window length. A hypothesis passes for a window only if every
  required noise level passes. Bars are on point estimates; bootstrap 95% CIs (10,000 resamples over episodes)
  are reported alongside.

## Order and stop rules
1. **Train** (training seeds only).
2. **Step 1, detector check:** simulate all flat test episodes once (saved and reused by step 2), and score only the
   gate on the 30 normal walks at all four noise levels. If the gate passes > 30% of normal walks at 1x: STOP and
   report. The detector is not tuned on test seeds.
3. **Step 2:** score every flat test episode at all four noise levels, both windows.
4. **Step 3 (exploratory):** the same test seeds on mild terrain at 1x noise, both windows; only if step 2
   finishes.
- **Budget:** 4 GPU-hours from the start of the training step. If it is hit, stop and report.

## Metrics, per condition and window
- Gate: share of normal walks passed on; share of changes detected (overall and per change type).
- Headline: end-to-end accuracy (correct / all change episodes) with bootstrap 95% CI.
- Per change type: detected, attributed, correct, falls.
- Normal walks ending up called body.
- Secondary: ungated accuracy and AUROC (body vs world, usable change episodes). AUROC is never called "percent
  correct".
- Falls per condition.

## Expectations, written before running
- Rung 18 showed that sensor noise pushes every classifier score toward "world". D0 depends on predicting the
  action noise from noisy states, so noise may lower the measured gain on normal walks too.
- With one threshold for all noise levels, the gate may have to be so strict that it misses many changes.
  World events (slippery floor, push) may barely move command gain at all. If so, H3 fails on missed detections
  even when attribution is right. Results are reported as they come.

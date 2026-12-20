# Rung 18b results: gated, noise-robust body-vs-world attribution on the G1

SIMULATION ONLY (MuJoCo Playground Unitree G1, MJX, RunPod A40). Nothing here ran on hardware.

## Plain-language summary (reusable)
In simulation, we tested a two-stage pipeline on a Unitree G1 humanoid. Stage 1 checks whether anything changed;
stage 2 says whether the change is in the robot's body or in the world. The pipeline as designed failed. With
one alarm threshold set to stay quiet at every sensor noise level, the change detector flagged only 10 of 150
real changes on clean sensors and 16 of 150 at realistic (1x) sensor noise. So end-to-end it got 7 of 150 right
on clean sensors (4.7%) and 13 of 150 at realistic noise (8.7%). It did raise no false repair flags: 0 of 30
normal walks at 1x noise. The second stage on its own is strong: retrained on a mix of noise levels and run on
every episode without the detector, it was correct on 140 of 150 changes at realistic noise (93.3%), including
30 of 30 weak legs, the case that collapsed to 0 of 30 in Rung 18. These second-stage-only numbers were not a
pre-registered hypothesis. The bottleneck is the detector, not the body-vs-world call.

## What ran
Everything followed PREREG.md (committed in e226cfd before any test episode). The pod ran from about 17:30 to
18:50 UTC on 2026-12-20, so about 1.3 GPU-hours of the 4-hour budget, roughly $0.80 at $0.59/hr.
- **Train (training seeds only).** The D0 gain MLP was fit on 128 healthy Rung 17 det-seed walks (179,456
  transitions). Held-out R2 was 0.79.
  - z stats and healthy references came from 128 new clean normal walks (seeds 1860000+). None of them fell.
  - Threshold per persistence (the largest over the four noise levels of the 95th-percentile peak):
    0.25 s: 90.1, 0.5 s: 90.1, 1 s: 52.9, 2 s: 36.6.
  - Training detection of changes (0x, 0.5x, 1x): 0.25 s: 6.7%, 6.7%, 11.3%. Every other persistence was lower.
    By the pre-registered rule, persistence = 0.25 s and threshold = 90.1.
  - Training normal walks passed by the gate: 0% at 0x, 0.5x and 1x; 28.1% at 2x. The 2x level set the
    threshold.
  - Mixed-noise logistics: 588 training rows (short window) and 584 (long), equal shares of 0x, 0.5x, 1x and
    2x. Training AUROC 0.990 (short) and 0.996 (long).
- **Normalization check.** D0 itself was already clean: Rung 12 un-normalizes its MLP outputs
  (`rung12/common12.py:160`; see `Demo/VIDEOS.md`).
  - The new G1 gain MLP and Rung 17's inverse and forward MLPs all passed `assert_same_space`. The median
    |mean offset| / sd was 0.002, 0.000 and 0.001, and the median sd ratio was 0.94, 1.00 and 1.00.
  - No bug, so nothing was fixed. The assertion now runs every time and fails on a mismatch.
- **Step 1 (detector check):** the gate passed 0/30, 0/30, 0/30 and 5/30 test normal walks at 0x, 0.5x, 1x and
  2x. That is under the 30% stop line at 1x, so the run continued.
- **Step 2 (flat, all noise, both windows)** and **step 3 (mild terrain, 1x, exploratory)** both ran to
  completion.

## Headline: end-to-end, flat ground (test seeds 1870000+, 150 change episodes, 30 normal walks per level)
A change counts as correct only if it was detected AND attributed correctly. Missed changes count as wrong. CIs
are bootstrap 95%.

| Noise | Window | End-to-end accuracy | 95% CI | Changes detected | Normal walks passed by gate | Normal walks called body |
|---|---|---|---|---|---|---|
| 0x | 5 s | 7/150 (4.7%) | 1.3 to 8.0% | 10/150 | 0/30 | 0/30 |
| 0x | 10 s | 7/150 (4.7%) | 1.3 to 8.0% | 10/150 | 0/30 | 0/30 |
| 0.5x | 5 s | 11/150 (7.3%) | 3.3 to 12.0% | 14/150 | 0/30 | 0/30 |
| 0.5x | 10 s | 11/150 (7.3%) | 3.3 to 12.0% | 14/150 | 0/30 | 0/30 |
| 1x | 5 s | 13/150 (8.7%) | 4.7 to 13.3% | 16/150 | 0/30 | 0/30 |
| 1x | 10 s | 13/150 (8.7%) | 4.7 to 13.3% | 16/150 | 0/30 | 0/30 |
| 2x (exploratory) | 5 s | 43/150 (28.7%) | 22.0 to 36.0% | 53/150 | 5/30 | 1/30 |
| 2x (exploratory) | 10 s | 44/150 (29.3%) | 22.0 to 36.7% | 53/150 | 5/30 | 0/30 |

## Hypotheses
| | Bar | Result | Verdict |
|---|---|---|---|
| H1 gate | normal walks passed <= 10% at 0x, 0.5x, 1x, 2x | 0%, 0%, 0%, 16.7% | **FAIL** (2x) |
| H2 false flags | normal walks called body <= 5% at every level | 5 s: 0, 0, 0, 3.3%. 10 s: 0, 0, 0, 0 | **PASS** (both windows) |
| H3 accuracy | end-to-end >= 90% at 0x, 0.5x, 1x | 4.7%, 7.3%, 8.7% (both windows) | **FAIL** |
| H4 clean | 0x: accuracy >= 95% and body calls <= 5% | 4.7%; 0/30 | **FAIL** |

H2 passes only because the gate passes almost nothing. It is not evidence that the pipeline works.

## Per change type (flat, 5 s window; detected / correct end-to-end / falls)
| Change | 0x | 0.5x | 1x | 2x |
|---|---|---|---|---|
| Weak leg x0.7 | 0 / 0 / 0 | 2 / 2 / 0 | 2 / 2 / 0 | 16 / 12 / 0 |
| Damped leg x8 | 7 / 7 / 0 | 9 / 9 / 0 | 11 / 11 / 0 | 19 / 18 / 0 |
| Slippery patch x0.25 | 2 / 0 / 11 | 2 / 0 / 11 | 2 / 0 / 11 | 4 / 2 / 11 |
| Slippery floor x0.25 | 1 / 0 / 18 | 1 / 0 / 18 | 1 / 0 / 18 | 6 / 5 / 18 |
| Push 0.1 x weight | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 8 / 6 / 0 |

The 10 s window gave the same end-to-end counts at 0x to 1x (2x: 44 instead of 43). The few slippery episodes
that were detected fell before the attribution window ended, so they could not be attributed. World events
(push, slippery) almost never moved command gain past the threshold.

## Secondary: the mixed-noise classifier alone (no gate; not a pre-registered hypothesis)
Correct over all 150 change episodes (unusable = wrong), plus normal walks with logit > 0.

| Noise | 5 s accuracy | 5 s AUROC | 5 s normal walks called body | 10 s accuracy | 10 s AUROC | 10 s normal walks called body |
|---|---|---|---|---|---|---|
| 0x | 145/150 (96.7%) | 1.000 | 19/30 | 143/150 (95.3%) | 1.000 | 11/30 |
| 0.5x | 136/150 (90.7%) | 0.998 | 8/30 | 134/150 (89.3%) | 1.000 | 0/30 |
| 1x | 140/150 (93.3%) | 0.998 | 7/30 | 139/150 (92.7%) | 1.000 | 0/30 |
| 2x | 125/150 (83.3%) | 0.941 | 6/30 | 129/150 (86.0%) | 0.959 | 0/30 |

- Weak leg: 30/30 called body at 0x, 0.5x and 1x (Rung 18's clean-trained classifier: 0/30 at 1x).
- The errors at 0.5x to 1x are mostly pushes called body (5 s: 19/30 and 23/30 pushes correct).
- On clean sensors, many normal walks still score "body" (19/30 short, 11/30 long). That is why a gate is
  needed. The gate as built, though, also blocks almost every real change.
- AUROC measures ranking, not percent correct.

## Exploratory: mild terrain (2 cm) + 1x noise
End-to-end: 14/150 (9.3%, CI 4.7 to 14.0%) for both windows. 16/150 changes were detected, and 0/30 normal walks
were passed or called body. Without the gate: 142/150 (5 s, AUROC 0.994) and 139/150 (10 s, AUROC 1.000), with
3/30 (5 s) and 0/30 (10 s) normal walks called body.

## Honest read
1. **The detector is the failure.** D0 works by predicting the action noise from the states before and after.
   Sensor noise corrupts those states, so on normal walks the measured gain drops and D0 spikes. A single
   threshold that keeps 2x-noise normal walks quiet (z = 90) is far above what most real changes produce. The
   gate caught 7 to 11% of changes at 0x to 1x on both training and test seeds, so this is not overfitting to
   the test set.
2. **D0 is blind to most world events** (push 0/30, slippery 1 to 2/30 at 0x to 1x). It measures how strongly the
   legs respond to commands, which a push or a slippery floor barely changes. A gate built on it can never pass
   world events to the classifier, so the end-to-end design cannot reach 90% with D0 as the gate, whatever the
   threshold.
3. **The attribution stage is fixed by mixed-noise training.** At 1x noise, without the gate, it reaches
   93.3% / 92.7%, and the weak leg comes back from 0/30 to 30/30. The 10 s window cuts clean-sensor false body
   calls (19 to 11 of 30) and removes them at 0.5x to 2x. These are secondary numbers, not pre-registered bars.
4. **What would likely work next** (needs a new pre-registration): a gate that also sees world events, such as
   the forward-model residual (B2 in Rung 12) or the classifier's own "size" feature. It should also be
   calibrated per noise level, or on noise-robust inputs (for example, filtered joint velocities for D0).

## Limits
- One policy, one robot, simulation only. 30 episodes per cell, so CIs are wide.
- D0 for the G1 is a port; Rung 12 built it for Ant and Humanoid. The gain MLP was new; everything else followed
  Rung 12's recipe.
- The threshold rule (largest 95th percentile over noise levels) was fixed in advance. A per-noise-level threshold
  would do better at low noise but needs the robot to know its noise level.
- The turn was moved to tc + 11 s in all 18b episodes so the 10 s window fits. Episodes differ slightly from
  Rungs 17 and 18.

## Deviations
None from PREREG.md. Tooling only: `pod.sh fetch` was changed to read this rung's results folder.

## Housekeeping
- Pod iod2ol7scxcbn5 (g1-rung17-run2, A40) was **terminated**. Before that, the Rung 17 run-2 policy
  (`g1_walk_params.pkl`), self-models (`detectors.pkl`), `g1_train.json` and the 18b gain MLP were copied to
  `brax_ant/g1_models_backup/` on the laptop (checksums verified). They are not in git.
- No network volume was created by this run.

## Files
`results/`: `gate.json`, `refs.json`, `logistic_mixed.json`, `same_space_checks.json`, `detcheck.json`,
`summary_*.json`, `rows_*.json` (per episode: gate peak, detected, logits, features), `summary.json`,
`run18b.log`.

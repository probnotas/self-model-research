# Rung 18 results: G1 body-vs-world under sensor noise (SIMULATION ONLY)

Pre-registration: `PREREG.md` (commit 36407c3, before any test episode). Run on 2026-12-20, Rung 17 run-2 policy,
self-models and frozen classifier. About 1.2 GPU-hours of the 6-hour budget. Nothing here ran on a real robot.

## Verdict
- **H1 (noise) FAILS.** Realistic (1x) sensor noise on flat ground: accuracy 111/149 = 74.5% (bar: >= 90%).
- **The stop rule fired** (realistic-noise accuracy < 75%), so steps 3 and 4 were not run. **H2 (terrain) and H3
  (combined) were not tested.**
- Step 1 did pass: **0 falls in 128 normal walks on mild bumps (2 cm) and 0 in 128 on moderate bumps (4 cm).**
  The policy can walk on this terrain; the terrain tests are ready to run if wanted.

## Step 2: noise on flat ground (frozen classifier)
| noise | accuracy (correct / usable) | AUROC | weak | damped | slippery patch | slippery floor | push | normal walks called body |
|---|---|---|---|---|---|---|---|---|
| none | 145/149 (97.3%) | 0.999 | 27/30 | 30/30 | 29/29 | 30/30 | 29/30 | 15/30 |
| low 0.5x | 135/149 (90.6%) | 1.000 | 16/30 | 30/30 | 29/29 | 30/30 | 30/30 | 0/30 |
| realistic 1x | 111/149 (74.5%) | 0.996 | **0/30** | 22/30 | 29/29 | 30/30 | 30/30 | 0/30 |
| high 2x | 89/149 (59.7%) | 0.936 | 0/30 | 0/30 | 29/29 | 30/30 | 30/30 | 0/30 |

Accuracy over all episodes (unusable counted wrong) is the same count over 150. Episodes with any fall (all
levels, same rollouts): slippery patch 13, slippery floor 17, push 1, body changes 0, normal walks 0.

**Reading.**
- Every error under noise is a body change called "world". World changes stay 89/89 at every noise level (88/89 with no noise).
- AUROC stays at 0.996 at realistic noise: the classifier still ranks body changes above world changes. The noise
  shifts every score toward "world", so the fixed cutoff misses the body changes. The weak leg goes first: 0 of
  30 at realistic noise.
- The same shift is why false repair flags on normal walks drop from 15/30 (no noise) to 0/30. The clean result
  is the pre-registered expectation: the classifier was never trained on normal walks, and half of them score
  "body" on clean sensors. That alone fails the <= 10% false-flag bar written into H2, on flat ground.

## Follow-up (labelled, allowed by the stop rule): classifier refit on noisy training episodes
The logistic was refit (same six features, same healthy reference) on Rung 17's tuning seeds with realistic noise
added. No test episode was used for the fit. Step 2 was then re-run once on the same test rollouts.

| noise | accuracy | AUROC | weak | damped | slippery patch | slippery floor | push | normal walks called body |
|---|---|---|---|---|---|---|---|---|
| none | 141/149 (94.6%) | 0.999 | 30/30 | 30/30 | 29/29 | 29/30 | 23/30 | 24/30 |
| low 0.5x | 140/149 (94.0%) | 1.000 | 30/30 | 30/30 | 29/29 | 30/30 | 21/30 | 16/30 |
| realistic 1x | **145/149 (97.3%)** | 0.996 | 28/30 | 30/30 | 29/29 | 30/30 | 28/30 | 0/30 |
| high 2x | 105/149 (70.5%) | 0.949 | 3/30 | 15/30 | 29/29 | 30/30 | 28/30 | 0/30 |

**Reading.**
- Refit at realistic noise, the classifier gets 97.3% at that noise level, back to its clean level. The
  information survives the noise; the cutoff learned on clean data is what failed.
- But it is tuned to one noise level. On clean sensors it now flags 24 of 30 normal walks as "body" and calls 7
  pushes "body"; at 2x noise it falls to 70.5%. A robot would need to know its own sensor noise level, or a
  classifier trained across noise levels, before this is usable.
- This refit is a follow-up, not a pre-registered test. Its numbers are on the same test rollouts that triggered
  it, so treat them as encouraging, not confirmed.

## What was done, and its limits
- Noise was added to the proprioceptive signals the self-model and classifier see (joint positions and
  velocities, gravity direction, gyro, body linear velocity), one seeded stream per episode. Policy inputs stayed
  clean, and so did foot slip speed and foot contact flags (not in the brief's sensor list).
- 30 episodes per change type plus 30 normal walks, seeds 1800000+; sanity walks seeds 1850000+.
- One simulated robot, one policy, one classifier; flat ground for every scored result here.

## Files
`results/summary_flat_{none,low,realistic,high}[_refit].json`, `results/rows_*.json`, `results/sanity.json`,
`results/logistic_noisy_refit.json`, `results/run18.log`.

## Follow-up: terrain steps run after the stop rule (deviation, see DEVIATION_TERRAIN.md)

SIMULATION ONLY. The stop rule had fired, so these steps were skipped in the pre-registered run. On 2026-12-20 the
user asked to run them anyway. Same seeds, same frozen clean classifier (not the refit), same policy, PREREG.md
unchanged. These are a labelled follow-up, not a confirmatory test.

| Condition | Accuracy (correct/usable) | AUROC | Normal walks called body | Weak | Damped | Fric local | Fric global | Push |
|---|---|---|---|---|---|---|---|---|
| Flat, no noise (baseline) | 145/149 (97.3%) | 0.999 | 15/30 | 27/30 | 30/30 | 29/29 | 30/30 | 29/30 |
| Mild terrain (2 cm), no noise | 145/147 (98.6%) | 1.000 | 12/30 | 28/30 | 30/30 | 28/28 | 29/29 | 30/30 |
| Moderate terrain (4 cm), no noise | 144/147 (98.0%) | 0.999 | 4/30 | 27/30 | 30/30 | 27/27 | 30/30 | 30/30 |
| Mild terrain + realistic noise | 111/147 (75.5%) | 0.996 | 0/30 | 0/30 | 24/30 | 28/28 | 29/29 | 30/30 |

Falls (all from the floor changes, as on flat ground): mild 6 + 10, moderate 9 + 13 (+1 push), out of 30 each.
No normal walk and no body-change episode fell on either terrain.

- **H2 (terrain accuracy >= 90% and normal walks called body <= 10%): FAILS.** Accuracy passes on both levels
  (98.6%, 98.0%). The false-flag bar fails: 12/30 (40%) on mild, 4/30 (13.3%) on moderate. This was the predicted
  failure; it is already there on flat ground (15/30).
- **H3 (combined >= 85%): FAILS**, 75.5%. Same pattern as flat ground at realistic noise: the weak leg is never
  called body (0/30), world changes stay correct, and AUROC stays 0.996.
- Reading: rough terrain by itself does not hurt the classifier. Sensor noise does, and the false-flag problem
  on normal walks is a classifier-threshold problem that exists on flat ground too.
- Pod time for this follow-up: about 25 minutes on the A40 ($0.59/hr).

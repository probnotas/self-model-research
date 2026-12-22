# Rung 21: end-to-end repair decisions under grounded G1 noise, with better slow-fault detection (preregistration)

*Unitree G1 humanoid, MuJoCo Playground 0.2.0 (MJX), RunPod A40. **Simulation only, never hardware.** Code: `g21.py`.
Committed before any Rung 21 test episode is simulated. All numbers below come from training seeds.*

## Question
Rung 20 narrowly failed at 1x noise (87/120 body faults got a repair request, bar 75%), mainly because slow faults were
missed. (1) Does the full pipeline work when the channels that public G1 data lets us bound are set to those bounds?
(2) Does a longer-horizon or more patient detector catch slow faults better?

## Frozen parts
Rung 17 run-2 walking policy and self-models. Classifier: Rung 20's arm B, which has no foot-slip input (features `share`,
`asym`, `acc_persist`, `acc_consist`; weights in `rung20_g1_end_to_end/results/train20.json`). Body if the logit is > 0,
over the 10 s after the trigger. The code never reads foot velocity or foot contact. Nothing is refit in this rung.

## Noise profiles (multipliers on Rung 18's 1x sigmas)
| channel | 1x sigma | grounded | stress |
|---|---|---|---|
| joint position (29) | 0.01 rad | 0.17 | 1 |
| joint velocity (29) | 0.1 rad/s | 1 | 1 |
| gravity direction (3) | 0.02 | 0.08 | 1 |
| gyro (3) | 0.05 rad/s | 1 | 1 |
| base linear velocity (3) | 0.05 m/s | 1 | 1 |

Only joint position and gravity are grounded in real recordings, and those are upper bounds. The other three were not in
any public G1 data we found, so they stay at 1x. The walking policy's own inputs stay clean, as in Rungs 18 to 20.

## Detectors
All three standardize the self-model prediction error with the same episode's 1 to 5 s, start at 5 s, and accumulate it:
S = max(0, S + z - d), trigger when S > h.

| | error horizon | drift d grid | threshold h grid |
|---|---|---|---|
| A (Rung 20's) | 0.5 s | 0.25, 0.5, 1, 1.5, 2 | 5 to 2560, doubling |
| B | 1.0 s | same as A | same as A |
| C (more patient) | 0.5 s | 0, 0.025, 0.05, 0.1, 0.15, 0.2 | 5 to 2560, steps of sqrt(2) |

**Change from the spec, approved by the user before any code ran:** the spec's variant C (CUSUM on the 0.5 s error,
calibrated from 1 to 5 s) is exactly what Rung 20's detector A already does. C became the same CUSUM with smaller drifts and
finer thresholds. The reason: every noise level in Rung 19 chose d = 0.25, the smallest value allowed.

**Tuning (training seeds, per profile and variant):** among settings with at most 0.05 normal-walk triggers per 60 s (the
limit used in Rungs 18d to 20), take the highest mean detection over the 6 body fault types; ties go to larger h, then
smaller d (Rung 19's rule).
**Primary:** the variant with the highest slow-fault detection (mean of the 4 slow body types) on training seeds at stress;
ties go to A, then B, then C. One primary for both profiles. The other two are exploratory.

## Episodes
| type | kind | strength | ramp |
|---|---|---|---|
| weak leg | body | position gain x0.7, one leg | sudden, 40 s, 120 s |
| damped leg | body | joint damping x8, one leg | sudden, 40 s, 120 s |
| slippery patch | world | friction x0.25 in a corridor | sudden |
| slippery floor | world | friction x0.25 everywhere | sudden, 120 s |
| sustained push | world | 0.1 x body weight, steady | sudden |
| normal walk | none | | |

- Straight walking throughout, no turn (`step`, the only feature that needed one, is not used). Onset at 6 to 8 s.
- The detector may trigger until 30 s after the longest ramp in the episode's class: 70 s after onset (sudden and 40 s
  types, 89 s episodes) or 150 s after onset (120 s types and normal walks, 170 s episodes). Then 10 s for the decision.
- This gives sudden and 40 s faults more time than Rung 20 did (70 s instead of 42.8 s). Comparisons with Rung 20's
  detection rates must say so.
- 30 test episodes per fault or event type (180 body, 120 world) and 120 normal walks: 420 episodes. Each is simulated once
  and scored under both profiles, so the two profiles share episodes and are not independent.

## Seeds
Test: 2300000 + 1000 x type index + i, never used before (the code checks this against Rungs 17 to 20). Training: Rung 18d's
normal walks and tuning episodes, plus 2200000 + 1000 x type index + i for the 120 s types.

## Scoring
Same repair decision as Rung 20.
- Body fault: correct only if noticed and called body.
- World event: wrong only if called body.
- Normal walk: wrong only if called body.
- **No decision:** the robot fell before a call (inside the 10 s after a trigger, or before any trigger). Counted and
  reported separately. A body fault with no decision is wrong. In the headline accuracy a world event with no decision is
  not a false repair, so it is correct, as in Rung 20. Because that is generous, accuracy is also reported with world
  no-decisions counted wrong, and with all no-decisions left out.
- Overall accuracy is over the 300 change episodes. Bars apply to point estimates. 95% CIs are 10,000-sample bootstraps,
  with Wilson intervals added for rates at 0 or 1, where a bootstrap has no width.

## Hypotheses (primary detector)
**Grounded, all four must pass:** G1 body faults with a repair request >= 85% (153/180). G2 world events called body <= 5%
(6/120). G3 normal walks called body <= 5% (6/120). G4 overall accuracy >= 90% (270/300).
**Stress, both must pass:** S1 body faults with a repair request >= 75% (135/180). S2 world events and normal walks called
body <= 10% each (12/120 each).
**No bar:** slow-fault detection and median delay for 40 s and 120 s ramps, at both profiles.

S1 uses Rung 20's percentage but not its mix of faults: a third of these are 120 s ramps, and the time allowed is longer. The
result on Rung 20's mix (sudden and 40 s) is reported too.

## Order and stop rules
1. This file is committed and pushed before any test episode.
2. Grounded first, then stress.
3. If the primary fires on more than 30% of normal test walks at a profile, that profile stops and is reported as stopped.
4. No retuning on test seeds. Cap: 4 GPU-hours. Any deviation goes in RESULTS.md.

## Chosen settings and training results (training seeds only, frozen)
**Primary detector: C.** Slow-fault detection at stress: A 0.858, B 0.883, C 0.967.

| profile | detector | d | h | normal triggers per 60 s | sudden noticed | 40 s noticed | 120 s noticed | repair on body | world called body | normal called body | accuracy |
|---|---|---|---|---|---|---|---|---|---|---|---|
| grounded | A | 0.25 | 320 | 0.000 | 60/60 | 60/60 | 60/60 | 134/180 | 12/120 | 0/128 | 242/300 |
| grounded | B | 0.25 | 160 | 0.000 | 60/60 | 60/60 | 60/60 | 131/180 | 13/120 | 0/128 | 238/300 |
| grounded | C **(primary)** | 0.0 | 1280 | 0.000 | 60/60 | 60/60 | 60/60 | 154/180 | 6/120 | 0/128 | 268/300 |
| stress | A | 0.25 | 40 | 0.012 | 54/60 | 49/60 | 54/60 | 149/180 | 2/120 | 0/128 | 267/300 |
| stress | B | 0.25 | 40 | 0.006 | 53/60 | 50/60 | 56/60 | 144/180 | 5/120 | 0/128 | 259/300 |
| stress | C **(primary)** | 0.1 | 113 | 0.040 | 58/60 | 57/60 | 59/60 | 159/180 | 1/120 | 0/128 | 278/300 |

The detectors were tuned on these same episodes, so the detection numbers are optimistic. C also had more settings to choose
from (114 against 50), which favours it a little.

**Checks.** Self-model same-space R2: inverse 0.990, forward 0.980. Rung 20's exact gate on its own training seeds
detects 0.775 here against 0.783 then (simulation reruns are close, not bit-identical).

## Forecast, written before the test
**The grounded claim is likely to fail.** On training seeds the primary scores 154/180 on G1
(85.6%, bar 85%), which is a coin flip, and 268/300 on G4 (89.3%, bar 90%), which is a miss. False repairs on
world events are 6/120, right at G2's 5% limit.

Detection is not the reason: with less noise every detector notices all 180 body faults. The detector now fires early, while
a slow fault is still mild, and the frozen classifier, fit on windows from stronger faults, calls it world. For the weak leg
over 120 s only 4/30 are called body. All 6 false repairs are steady pushes.

**The stress claim is likely to pass:** S1 159/180 (88.3%, bar 75%), S2 1/120 and 0/128.

The plan is not changed in response: the detector rule, the frozen classifier and the bars are run as specified.

## Limits known in advance
- Simulation only; one policy, one robot model, flat ground; fault types and strengths the same as in training.
- **The detector and classifier use base linear velocity from the simulator plus noise.** A real G1 would have to estimate it.
- "Grounded" covers two of five channels. The noise is independent at every step: no bias, drift or delay.
- Detector settings differ by profile, so a real robot would have to know its noise level.
- Normal walks last 170 s and the false-alarm limit is per 60 s, so a detector at the limit would fire on about 13% of them. The classifier is the second safeguard.

# Rung 21 results: end-to-end repair decisions under grounded G1 noise (simulation only)

**In plain language.** In simulation, a Unitree G1 humanoid walked while we weakened one leg or made its joints drag, made the
floor slippery, or pushed it. The robot had to notice by itself that something changed, then decide whether its own body
needed repair. With joint-position and gravity-sensor noise set from real G1 recordings and the other sensors kept noisy on purpose (the
"grounded" profile), it asked
for a repair in 160 of 180 body faults (88.9%). It wrongly asked for one in 6 of 120 outside events (5.0%) and in 0 of 120
normal walks. With heavier noise on every sensor (the "stress" profile), it also asked in 160 of 180 body faults (88.9%),
with wrong requests in 1 of 120 outside events and 0 of 120 normal walks. Every target set in advance was met. Its weak spot
is a leg that weakens slowly over two minutes, which it usually blamed on the outside world under grounded noise. None of
this has been tested on a real robot.

*Unitree G1, MuJoCo Playground 0.2.0 (MJX). Never hardware. Preregistration: `PREREG.md`, commit 43e2c12, pushed before any
test episode. Numbers: `results/test21.json`; every episode: `results/rows_<profile>_<detector>.json`; recomputed from those
rows by `check21.py`.*

## Verdict: both claims pass
Primary detector C, chosen on training seeds. 180 body faults, 120 world events, 120 normal walks per profile.

| | profile | measure | bar | result | 95% CI (%) | |
|---|---|---|---|---|---|---|
| G1 | grounded | body faults with a repair request | >= 85% | 160/180 = 88.9% | 83.9 to 93.3 | pass |
| G2 | grounded | world events called body | <= 5% | 6/120 = 5.0% | 1.7 to 9.2 | pass |
| G3 | grounded | normal walks called body | <= 5% | 0/120 = 0.0% | 0.0 to 3.1 (Wilson) | pass |
| G4 | grounded | overall repair-decision accuracy | >= 90% | 274/300 = 91.3% | 88.0 to 94.3 | pass |
| S1 | stress | body faults with a repair request | >= 75% | 160/180 = 88.9% | 83.9 to 93.3 | pass |
| S2a | stress | world events called body | <= 10% | 1/120 = 0.8% | 0.0 to 2.5 | pass |
| S2b | stress | normal walks called body | <= 10% | 0/120 = 0.0% | 0.0 to 3.1 (Wilson) | pass |

**How firm this is.** The bars apply to point estimates, and three grounded margins are thin:
- G2 is exactly at its limit: 6/120 allowed, 6/120 seen. One more would have failed it.
- G4 passed by 4 episodes (270 needed, 274 seen) and G1 by 7 (153 needed, 160 seen).
- The 95% intervals for G1, G2 and G4 all include values that would fail.

The stress claim is firmer: S1 needed 135 and got 160, and its whole interval is above the bar.

**My forecast was wrong.** The preregistration said the grounded claim was likely to fail, because on training seeds the primary
scored 154/180 and 268/300. The test came out slightly higher, 160/180 and 274/300. A true rate close to the bars fits both.

## What happened to each type (primary detector)
**Grounded**

| episode | n | noticed | called body | called world | no decision | median time to notice (s) |
|---|---|---|---|---|---|---|
| weak leg, sudden | 30 | 30 | 30 | 0 | 0 | 4.0 |
| damped leg, sudden | 30 | 30 | 30 | 0 | 0 | 3.4 |
| weak leg, 40 s | 30 | 30 | 30 | 0 | 0 | 25.4 |
| damped leg, 40 s | 30 | 30 | 30 | 0 | 0 | 17.8 |
| weak leg, 120 s | 30 | 30 | 10 | 20 | 0 | 54.5 |
| damped leg, 120 s | 30 | 30 | 30 | 0 | 0 | 33.9 |
| slippery patch | 30 | 30 | 0 | 24 | 6 | 10.0 |
| slippery floor, sudden | 30 | 30 | 0 | 23 | 7 | 9.2 |
| slippery floor, 120 s | 30 | 30 | 0 | 30 | 0 | 111.3 |
| steady push | 30 | 22 | 6 | 16 | 0 | 4.1 |
| normal walk | 120 | 0 | 0 | 0 | 0 |  |

**Stress**

| episode | n | noticed | called body | called world | no decision | median time to notice (s) |
|---|---|---|---|---|---|---|
| weak leg, sudden | 30 | 30 | 30 | 0 | 0 | 7.0 |
| damped leg, sudden | 30 | 30 | 30 | 0 | 0 | 7.8 |
| weak leg, 40 s | 30 | 30 | 29 | 1 | 0 | 37.2 |
| damped leg, 40 s | 30 | 27 | 27 | 0 | 0 | 35.9 |
| weak leg, 120 s | 30 | 30 | 16 | 14 | 0 | 90.7 |
| damped leg, 120 s | 30 | 30 | 28 | 2 | 0 | 73.5 |
| slippery patch | 30 | 12 | 0 | 7 | 6 | not reached |
| slippery floor, sudden | 30 | 21 | 0 | 9 | 13 | 32.0 |
| slippery floor, 120 s | 30 | 18 | 0 | 10 | 8 | 138.1 |
| steady push | 30 | 12 | 1 | 11 | 0 | not reached |
| normal walk | 120 | 15 | 0 | 15 | 0 |  |

"Time to notice" runs from onset to the trigger, with misses counted as never. The decision comes 10 s later. "No decision"
means the robot fell first; all of these were on slippery ground.

## The three detectors
Noticed counts, with median time to notice. A and B are exploratory.

| profile | detector | sudden | 40 s ramp | 120 s ramp | repair on body | world called body | normal called body | accuracy | normal walks triggered |
|---|---|---|---|---|---|---|---|---|---|
| grounded | A | 60/60 (1.2 s) | 60/60 (15.1 s) | 60/60 (32.3 s) | 138/180 | 10/120 | 0/120 | 248/300 | 0/120 |
| grounded | B | 60/60 (1.1 s) | 60/60 (12.2 s) | 60/60 (29.6 s) | 130/180 | 11/120 | 0/120 | 239/300 | 0/120 |
| grounded | C **(primary)** | 60/60 (3.4 s) | 60/60 (22.1 s) | 60/60 (43.2 s) | 160/180 | 6/120 | 0/120 | 274/300 | 0/120 |
| stress | A | 55/60 (5.4 s) | 57/60 (38.5 s) | 55/60 (98.6 s) | 155/180 | 1/120 | 0/120 | 274/300 | 9/120 |
| stress | B | 58/60 (3.0 s) | 57/60 (31.0 s) | 54/60 (75.0 s) | 152/180 | 2/120 | 0/120 | 270/300 | 11/120 |
| stress | C **(primary)** | 60/60 (7.5 s) | 57/60 (36.2 s) | 60/60 (78.4 s) | 160/180 | 1/120 | 0/120 | 279/300 | 15/120 |

| profile | detector | repair on body, CI (%) | world called body, CI (%) | accuracy, CI (%) | right when a decision was made | AUROC (not a percent correct) | no decision: body / world / normal |
|---|---|---|---|---|---|---|---|
| grounded | A | 70.0 to 82.8 | 3.3 to 13.3 | 78.3 to 87.0 | 240/292 | 0.911 | 0 / 8 / 0 |
| grounded | B | 65.6 to 78.9 | 4.2 to 14.2 | 75.0 to 84.0 | 227/288 | 0.878 | 0 / 11 / 0 |
| grounded | C | 83.9 to 93.3 | 1.7 to 9.2 | 88.0 to 94.3 | 253/279 | 0.969 | 0 / 13 / 0 |
| stress | A | 80.6 to 91.1 | 0.0 to 2.5 | 88.0 to 94.3 | 204/217 | 0.991 | 0 / 28 / 0 |
| stress | B | 78.9 to 89.4 | 0.0 to 4.2 | 86.3 to 93.3 | 193/212 | 0.983 | 0 / 28 / 0 |
| stress | C | 83.9 to 93.3 | 0.0 to 2.5 | 90.0 to 95.7 | 197/215 | 0.967 | 0 / 27 / 0 |

## Honest read
**1. The patient detector is a real improvement at stress noise.** This rung allowed more time than Rung 20 (70 s after onset
instead of 42.8 s), which helps every detector. On Rung 20's exact terms (sudden and 40 s faults, 42.8 s, 1x noise, same new
walks), C gets a repair request on 107/120 and Rung 20's detector A on 91/120 (paired p = 0.0004). A's 91/120 is close to
Rung 20's 88/120. This comparison was made after seeing the data. C's cost is more triggers on normal walks (15/120 against
9/120 over the full walk), all of which the classifier called world.

With the full time allowed, the gap nearly closes. Detector A would also have met S1 (155/180), and C's lead in slow faults
noticed (117/120 against 112/120) is not conclusive (paired p = 0.06). So part of the jump from Rung 20 is simply more time.

**2. Under grounded noise, blaming is the limit, not noticing.** All three detectors noticed all 180 body faults. C
won because it waits longer: A and B fire earlier, on milder faults, and the classifier then blames the world (repair
requests 138/180 and 130/180). Being faster made the answer worse.

**3. A slowly weakening leg is still a failure.** Over 120 s, only 10/30 were called body under grounded noise and 16/30 under
stress. These are all 20 of the grounded losses. At stress, 0/11 were called body when the trigger came in the first two
thirds of the ramp, and 16/19 after that (post hoc). The classifier was fit on windows from stronger faults and was frozen here.

**4. A steady push can look like a body fault.** All 6 grounded false repairs were pushes (6/30). The other 90 world events
gave none.

**5. Few false repairs partly means few decisions.** At stress, 57/120 world events were never noticed, and 27/120 ended in a fall with no
decision (2 are in both groups). Unnoticed events count as correct, because no repair was asked for.

**Accuracy depends on how falls are counted.** As preregistered, the first column is the one tested:

| profile | headline: a fall on slippery ground is not a false repair | falls counted as wrong | falls left out |
|---|---|---|---|
| grounded | 274/300 (91.3%) | 261/300 (87.0%) | 261/287 (90.9%) |
| stress | 279/300 (93.0%) | 252/300 (84.0%) | 252/273 (92.3%) |

If falls counted as wrong, G4 would have failed (87.0% against 90%).

## Limits
- Simulation only: one policy, one robot model, flat ground, and the same fault types and strengths as in training.
- **Base linear velocity comes from the simulator plus noise.** The detector and classifier both use it. A real G1 does not
  measure it directly and would have to estimate it.
- "Grounded" covers joint position and gravity only. Joint velocity, gyro and linear velocity stay at 1x because no public G1
  data we found recorded them. Whether 1x is right for them is unknown.
- Noise is independent at every step: no bias, drift or delay. The walking policy's own inputs stay clean.
- The detector's settings differ by profile, so a real robot would have to know its noise level.
- The robot is assumed healthy for the first 5 s. One change per episode.
- The same 420 walks were scored under both profiles, so the two claims are not independent evidence.
- The pipeline says body or world, not which leg.

## Deviations and notes
- No deviations from `PREREG.md`. The stop rule was not triggered: the primary fired on 0/120 (grounded) and 15/120 (stress)
  normal test walks, against a limit of 30%.
- Difference from the original spec, approved by the user before any code ran: variant C became a more patient CUSUM, because
  the spec's C was identical to A.
- The grounded settings for A, B and C hit perfect detection in training, so the tie rule (larger threshold) decided them.
- One A40 at $0.59 per hour, rented for about 0.8 hours, roughly $0.50 (cap: 4 GPU-hours).
- The raw test walks (1.8 GB) are not in the repository. They are kept locally with checksums.

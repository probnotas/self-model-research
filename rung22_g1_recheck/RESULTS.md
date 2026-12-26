# Rung 22 results: keep checking before asking for a repair (simulation only)

**In plain language.** In simulation, a Unitree G1 humanoid walked while we weakened a leg, made its joints drag, made the floor
slippery, or pushed it. The robot had to notice by itself, then keep checking every 5 seconds, and ask for a repair only after
deciding three times in a row that its own body was at fault. With joint-position and gravity noise set from real G1 recordings
and the other sensors kept noisy on purpose (the "grounded" profile), it asked for a repair in all 180 body faults. That
includes 30 of 30 legs that weakened slowly over two minutes, which it got right only 5 times out of 30 when it decided just
once. It wrongly asked in 6 of 150 outside events (4.0%), all of them steady pushes, and in 0 of 120 normal walks. On three
kinds of outside event it had never been tuned on, it made 0 wrong requests in 90. With heavier noise on every sensor (the
"stress" profile) it asked in 177 of 180 body faults, with no wrong requests, but it missed most milder faults. None of this
has been tested on a real robot.

*Unitree G1, MuJoCo Playground 0.2.0 (MJX). Never hardware. Preregistration: `PREREG.md`, commit 5f404f8, pushed before any
test walk. Numbers: `results/test22.json`; every walk: `results/rows_<profile>.json`; recomputed from those rows by `check22.py`.*

## Verdict: all three claims pass

| | profile | measure | bar | result | 95% CI, Wilson (%) | 95% CI, bootstrap (%) | |
|---|---|---|---|---|---|---|---|
| G1 | grounded | body faults with a repair request | >= 95% | 180/180 = 100.0% | 97.9 to 100.0 | 100.0 to 100.0 | pass |
| G2 | grounded | world events called body | <= 5% | 6/150 = 4.0% | 1.8 to 8.5 | 1.3 to 7.3 | pass |
| G3 | grounded | normal walks called body | <= 5% | 0/120 = 0.0% | 0.0 to 3.1 | 0.0 to 0.0 | pass |
| G4 | grounded | weak leg over 120 s called body | >= 80% | 30/30 = 100.0% | 88.6 to 100.0 | 100.0 to 100.0 | pass |
| S1 | stress | body faults with a repair request | >= 90% | 177/180 = 98.3% | 95.2 to 99.4 | 96.1 to 100.0 | pass |
| S2 | stress | world events called body | <= 5% | 0/150 = 0.0% | 0.0 to 2.5 | 0.0 to 0.0 | pass |
| S3 | stress | normal walks called body | <= 5% | 0/120 = 0.0% | 0.0 to 3.1 | 0.0 to 0.0 | pass |
| N1 | grounded | new world events called body | <= 10% | 0/90 = 0.0% | 0.0 to 4.1 | 0.0 to 0.0 | pass |

A bootstrap has no width at 0% or 100%, so use the Wilson interval there.

**How firm this is.**
- **G2 is thin.** 7 of 150 were allowed and 6 were seen. Its interval includes failing values.
- G4 and G1 are firm: their whole intervals clear the bar. So are G3, S1, S2, S3 and N1.

## Each type
**Grounded**

| walk | n | noticed | repair requested | with decide-once | robot fell | median time to request (s) |
|---|---|---|---|---|---|---|
| weak leg, sudden | 30 | 30 | 30 | 30 | 0 | 23 |
| damped leg, sudden | 30 | 30 | 30 | 30 | 0 | 23 |
| weak leg, 40 s | 30 | 30 | 30 | 30 | 0 | 46 |
| damped leg, 40 s | 30 | 30 | 30 | 30 | 0 | 38 |
| weak leg, 120 s | 30 | 30 | 30 | 5 | 0 | 88 |
| damped leg, 120 s | 30 | 30 | 30 | 30 | 0 | 54 |
| slippery patch | 30 | 29 | 0 | 0 | 15 |  |
| slippery floor, sudden | 30 | 30 | 0 | 0 | 22 |  |
| slippery floor, 120 s | 30 | 30 | 0 | 0 | 11 |  |
| steady push | 60 | 39 | 6 | 13 | 0 |  |
| normal walk | 120 | 1 | 0 | 0 | 0 |  |
| **new:** slippery strip, one foot | 30 | 29 | 0 | 4 | 9 |  |
| **new:** stronger push | 30 | 27 | 0 | 2 | 6 |  |
| **new:** less slippery floor | 30 | 8 | 0 | 0 | 0 |  |
| **new:** milder weak leg | 30 | 30 | 29 | 27 | 0 | 27 |
| **new:** milder damped leg | 30 | 30 | 30 | 30 | 0 | 27 |

**Stress**

| walk | n | noticed | repair requested | with decide-once | robot fell | median time to request (s) |
|---|---|---|---|---|---|---|
| weak leg, sudden | 30 | 30 | 30 | 30 | 0 | 27 |
| damped leg, sudden | 30 | 30 | 30 | 30 | 0 | 28 |
| weak leg, 40 s | 30 | 30 | 30 | 27 | 0 | 57 |
| damped leg, 40 s | 30 | 30 | 29 | 30 | 0 | 53 |
| weak leg, 120 s | 30 | 29 | 28 | 19 | 0 | 125 |
| damped leg, 120 s | 30 | 30 | 30 | 25 | 0 | 95 |
| slippery patch | 30 | 20 | 0 | 0 | 15 |  |
| slippery floor, sudden | 30 | 23 | 0 | 0 | 22 |  |
| slippery floor, 120 s | 30 | 19 | 0 | 0 | 11 |  |
| steady push | 60 | 19 | 0 | 0 | 0 |  |
| normal walk | 120 | 15 | 0 | 0 | 0 |  |
| **new:** slippery strip, one foot | 30 | 19 | 0 | 2 | 9 |  |
| **new:** stronger push | 30 | 17 | 0 | 3 | 6 |  |
| **new:** less slippery floor | 30 | 6 | 0 | 0 | 0 |  |
| **new:** milder weak leg | 30 | 18 | 10 | 12 | 0 | not reached |
| **new:** milder damped leg | 30 | 15 | 8 | 9 | 0 | not reached |

Time to request runs from onset; walks with no request count as never. Falls count over the whole walk and all happened on slippery ground
or under the stronger push.

## Deciding once against re-checking, on the same walks
Only 3 in a row was tested against bars. The others are exploratory.

| profile | rule | body faults | slow weak leg | world called body | normal called body | new world called body | milder body faults |
|---|---|---|---|---|---|---|---|
| grounded | decide once (Rung 21) | 155/180 | 5/30 | 13/150 | 0/120 | 6/90 | 57/60 |
| grounded | any 1 | 180/180 | 30/30 | 15/150 | 0/120 | 7/90 | 60/60 |
| grounded | 2 in a row | 180/180 | 30/30 | 8/150 | 0/120 | 3/90 | 60/60 |
| grounded | **3 in a row (tested)** | 180/180 | 30/30 | 6/150 | 0/120 | 0/90 | 59/60 |
| grounded | 4 in a row | 180/180 | 30/30 | 6/150 | 0/120 | 0/90 | 58/60 |
| grounded | 6 in a row | 180/180 | 30/30 | 4/150 | 0/120 | 0/90 | 57/60 |
| stress | decide once (Rung 21) | 161/180 | 19/30 | 0/150 | 0/120 | 5/90 | 21/60 |
| stress | any 1 | 179/180 | 29/30 | 3/150 | 0/120 | 5/90 | 24/60 |
| stress | 2 in a row | 179/180 | 29/30 | 0/150 | 0/120 | 0/90 | 21/60 |
| stress | **3 in a row (tested)** | 177/180 | 28/30 | 0/150 | 0/120 | 0/90 | 18/60 |
| stress | 4 in a row | 177/180 | 28/30 | 0/150 | 0/120 | 0/90 | 17/60 |
| stress | 6 in a row | 169/180 | 28/30 | 0/150 | 0/120 | 0/90 | 13/60 |

Paired against deciding once, grounded: 25 body faults gained and 0 lost (p < 0.0001), 7 false repairs on known world events removed and
0 added (p = 0.016). Stress: 18 body faults gained and 2 lost (p = 0.0004).

## Honest read
**1. Re-checking fixed Rung 21's main failure.** The slow weak leg went from 5/30 to 30/30 under grounded noise and from 19/30 to
28/30 under stress. False repairs fell at the same time. Nothing was retrained.

**2. Steady pushes are the remaining false repairs.** All 6 were pushes at the original strength: 6/60, or 10% of pushes. Development
predicted 1/30. The difference is within chance (p = 0.42), but 10% is the better estimate, since these are new walks and there are
more of them. G2 passes partly because the other 90 known world events gave none. The stronger push gave 0/30, so
strength alone does not explain it. We did not find out why.

**3. The one-foot strip did not fool it.** This was the event most likely to look like a bad leg, and the forecast said it could
fail. Deciding once would have made 4/30 wrong requests; re-checking made 0/30.

**4. Part of N1 is silence.** Of the 90 new world events, 26 were never noticed (22 of them the less slippery floor) and 18 more
gave fewer than 3 checks, because the robot fell or noticed too late. Those could not have produced a wrong request. The rule was really
put to the test on 46 of the 90, and got all 46 right.

**5. Under stress noise, milder faults are mostly missed.** Repairs were requested in 18/60, against 59/60 under grounded noise.
Of the 60, 27 were never noticed and 15 more were noticed without a request. Re-checking did not help here (deciding once: 21/60). This had
no bar, but it means the 177/180 at stress holds for the fault strengths it was tuned on, not for weaker ones.

**6. The price is time.** Every request takes at least 20 s from noticing. Under grounded noise a sudden weak leg takes about 23 s from onset and the
120 s weak leg about 88 s, when roughly three quarters of the weakening has already happened. This confirms faults; it is not early warning.

## Falls
The robot fell in 63 of 600 walks. No request after a fall is counted as "no repair", which is right for a world event but is not
a decision the robot made.

| profile | accuracy on known changes, falls count as no repair | falls counted as wrong | falls left out |
|---|---|---|---|
| grounded | 324/330 (98.2%) | 276/330 (83.6%) | 276/282 (97.9%) |
| stress | 327/330 (99.1%) | 279/330 (84.5%) | 279/282 (98.9%) |

These have no bar. The fall-adjusted figures are not comparable with Rung 21's: here a walk counts as a fall if the robot fell at any
time before the deadline without a request, even after it had already judged the event "world".

## Limits
- Simulation only: one policy, one robot model, flat ground.
- **Base linear velocity comes from the simulator plus noise.** A real G1 would have to estimate it.
- "Grounded" covers joint position and gravity only. Joint velocity, gyro and linear velocity stay at an assumed level.
- Detector settings differ by profile, so a real robot would have to know its noise level.
- Noise is independent at every step: no bias, drift or delay. The walking policy's own inputs stay clean.
- The new types are variations on known ones (one foot, stronger, milder), not entirely new kinds of event.
- One change per walk, and it stays. A push that comes and goes was not tested.
- Normal walks last 170 s. The detector fired on 1/120 under grounded noise and 15/120 under stress, so over hours of walking the
  classifier would be asked often. The false repair rate over hours is unknown.
- Both profiles use the same 600 walks, so they are not independent evidence.
- Body or world only, not which leg.

## Deviations and notes
- No deviations from `PREREG.md`. The stop rule was not triggered (limit 30%).
- Before the commit, the reproduction check crashed once on a missing label in Rung 21's saved rows and was fixed. No calculation changed.
- An earlier attempt on 2026-12-25 was stopped by the user during the smoke test. No real test walk had been simulated.
- One A40 at $0.59 per hour for about 0.9 hours, roughly $0.55 (cap: 2 GPU-hours), plus about $0.05 for the stopped attempt.
- The raw test walks (2.3 GB) are not in the repository. They are kept locally with checksums.

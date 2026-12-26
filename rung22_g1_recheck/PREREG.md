# Rung 22: keep checking before asking for a repair (preregistration)

*Unitree G1 humanoid, MuJoCo Playground 0.2.0 (MJX), RunPod A40. **Simulation only, never hardware.** Code: `g22.py`. Committed
and pushed before any Rung 22 test walk is simulated. The user approved this plan as drafted.*

## Question
In Rung 21 the robot decided once, 10 s after noticing a change. A leg that weakens over 120 s was noticed early, while still
mild, and blamed on the world: only 10/30 were called body under grounded noise. Does it get this right if it keeps
checking, and asks for a repair only after several body verdicts in a row? Does that hold for world events it was never
tuned on?

## The rule (the only new part)
1. The detector triggers, as in Rung 21.
2. Classify the 10 s after the trigger, then a new 10 s window every 5 s (windows overlap by half).
3. **Ask for a repair after 3 body verdicts in a row.** The request is final.
4. The last window starts no later than Rung 21's trigger deadline: 70 s after onset for sudden and 40 s faults, 150 s after onset
   for 120 s changes and normal walks. No request by then counts as "no repair".
5. If the robot falls, checking stops. No request means no repair.

The fastest possible request is 20 s after the trigger, against 10 s in Rung 21.

**Frozen:** the walking policy, the self-models, Rung 21's primary detector C with its settings (grounded d 0, h 1280; stress
d 0.1, h 113), Rung 20's no-foot-slip classifier with its cutoff at 0, and both noise profiles. Nothing is refit.

## Why this rule: development on Rung 21's test walks
Those 420 walks are already spent, so they are development data here. They say nothing confirmatory about this rule.
`dev/dev22.py` recomputed the classifier along each walk; at the first window it gave the same call as Rung 21 on all 279
grounded and 230 stress decisions.

| rule | grounded: body | slow weak leg | world called body | stress: body | slow weak leg | world called body |
|---|---|---|---|---|---|---|
| decide once (Rung 21) | 160/180 | 10/30 | 6/120 | 160/180 | 16/30 | 1/120 |
| any 1 body verdict | 180/180 | 30/30 | 6/120 | 177/180 | 30/30 | 2/120 |
| 2 in a row | 180/180 | 30/30 | 3/120 | 177/180 | 30/30 | 2/120 |
| **3 in a row (chosen)** | **180/180** | **30/30** | **1/120** | **176/180** | **29/30** | **0/120** |
| 4 in a row | 180/180 | 30/30 | 1/120 | 176/180 | 29/30 | 0/120 |
| 6 in a row | 180/180 | 30/30 | 1/120 | 169/180 | 28/30 | 0/120 |

- No rule called any of the 120 normal walks body, at either profile.
- Three in a row is the shortest rule with the fewest false repairs. Four gives the same counts, 5 s later.
- **The price is time.** Median time from onset to the request, grounded: sudden weak leg 24 s (was 14 s), 40 s weak leg 45 s
  (was 35 s), 120 s weak leg 85 s (was usually never).
- The rule was picked on these walks, so expect the test to come out somewhat lower.

## Test walks
New seeds: 2500000 + 1000 x type index + i. The code checks them against Rungs 17 to 21. Each walk is simulated once and
scored under both profiles. Episode lengths and timing as in Rung 21.

**Known types** (same strengths as before)

| type | walks |
|---|---|
| weak leg (gain x0.7) and damped leg (damping x8), each sudden, 40 s, 120 s | 30 each, 180 |
| slippery patch, slippery floor, slippery floor over 120 s (friction x0.25) | 30 each, 90 |
| steady push, 0.1 x body weight | 60 |
| normal walk | 120 |

Pushes are doubled because they caused all 6 of Rung 21's grounded false repairs.

**New types, never used to tune the detector, the classifier or this rule**

| type | kind | why | walks |
|---|---|---|---|
| slippery strip under one foot only, friction x0.25 | world | lopsided like a bad leg, so the most likely to fool it | 30 |
| stronger push, 0.15 x body weight | world | pushes are the known weak spot | 30 |
| less slippery floor, friction x0.5 | world | milder than training | 30 |
| milder weak leg, gain x0.8 | body | milder than training | 30 |
| milder damped leg, damping x4 | body | milder than training | 30 |

The new types are all sudden. The one-foot strip is Rung 21's patch corridor, but only the seed's left or right foot loses
grip in it; this is the only change to the simulation code. Rung 17 tested a one-foot strip, but only with the change time given and an older classifier that
used foot slip. Total: 600 walks.

## Hypotheses (the 3-in-a-row rule)
**Claim 1, grounded noise, known types. All four must pass:**
- G1: body faults with a repair request >= 95% (171/180).
- G2: world events called body <= 5% (7/150).
- G3: normal walks called body <= 5% (6/120).
- G4: weak leg over 120 s called body >= 80% (24/30).

**Claim 2, stress noise, known types. All three must pass:**
- S1: body faults with a repair request >= 90% (162/180).
- S2: world events called body <= 5% (7/150).
- S3: normal walks called body <= 5% (6/120).

**Claim 3, grounded noise, new world events:**
- N1: called body <= 10% (9/90).

The claims are separate: each passes or fails on its own. Bars apply to point estimates, with 95% intervals reported.

**No bar, always reported:**
- each new type on its own at both profiles, including the two milder faults;
- the same walks scored with Rung 21's decide-once rule, with a paired McNemar test;
- 1, 2, 4 and 6 in a row (exploratory);
- time to the request; missed, unnoticed and fallen counts; overall accuracy with falls counted as correct, wrong and left out.

**Forecast.** Claims 1 and 2 are likely to pass. Claim 3 is uncertain: there is no data on these events with this pipeline, and
the one-foot strip could well fail.

## Order and stop rules
1. This file and the code are committed and pushed before any test walk. A smoke test uses separate throwaway seeds.
2. Check first that the new code reproduces Rung 21's decisions on its saved walks when set to decide once.
   **Done before this commit (`results/repro22.json`):** every trigger and first verdict matches on all 420 walks at both
   profiles, and the 3-in-a-row counts equal the table above. The smoke test (2 throwaway walks per type) ran end to end.
3. Grounded first, then stress.
4. If the detector fires on more than 30% of normal test walks at a profile, that profile stops and is reported as stopped.
5. One test run. No retuning on test walks. Deviations go in RESULTS.md.

**Cost.** One A40, $0.59 per hour (checked 2026-12-26). Rung 21 took about 0.8 hours for 848 full walks. This has 600
and no training, so expect about the same or less, roughly $0.50. Cap: 2 GPU-hours, about $1.20.

## Limits known in advance
- Simulation only; one policy, one robot model, flat ground.
- **Base linear velocity still comes from the simulator plus noise.** A real G1 would have to estimate it.
- "Grounded" covers joint position and gravity only. Detector settings still differ by profile.
- A slow fault is confirmed only once it has grown, so this is not early warning.
- Known-type results show the rule repeats on new walks, not that it handles new faults. Only claim 3 and the two milder
  faults speak to that.
- More checks mean more chances for a false repair on long walks. Normal walks here last 170 s, not hours.
- Body or world only, not which leg.

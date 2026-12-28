# Rung 26 (Stage 4): follow slow sensor drift without missing slow faults, on 12 simulated bodies. DRAFT

**Draft of 2026-12-28, not a pre-registration yet.** Nothing here is frozen and no test episode exists. **Simulation only.** Nothing has run on hardware.

**Question.** In Rung 25, joint sensors that kept drifting fast made the arms ask for repairs they did not need, in 73 of 108 ten-minute normal runs. Can the method follow that drift and still catch a fault that
grows slowly? And does it hold when the joint servo uses the same wrong sensor?

## What the draft checks showed (practice seeds, small, not evidence)
Six arms, harsh errors, Rung 25's classifiers and normal ranges, nothing refit. Two sensor set-ups:
- **Separate:** only the reading is wrong. The servo knows the true angle (Rung 25's set-up).
- **Shared:** the servo uses the same wrong sensor, offset and drift included. The arm is really driven that way.

| Set-up | Method | Body faults caught | False repairs, world and normal | False repairs, long runs | Weak joint growing over 10 min, caught |
|---|---|---|---|---|---|
| Separate | Rung 25 | 98/108 | 2/72 | **11/24** | 11/18 |
| Separate | Rung 26 draft | 103/108 | 1/72 | **0/24** | 17/18 |
| Shared | Rung 25 | 100/108 | 4/72 | 1/24 | 17/18 |
| Shared | Rung 26 draft | 103/108 | 0/72 | 0/24 | 17/18 |

1. **Following the drift removed the arms' false repairs in long runs,** and slow faults were caught more often, not less. The follow speed was picked once, before looking, and not adjusted.
2. **A shared sensor is not the problem it seemed to be.** Rung 25's write-up first said the arms fail there. That check was wrong and has been corrected (`draft_checks/recheck.py`).
3. **Not checked yet:** legged robots with either change, and faults that take longer than 10 minutes to grow.

## What changes from Rung 25
1. **Drift following (new).** After the 20 s start-up check, each joint's offset moves towards that joint's average forecast error over the last 10 s, updated once a second from past readings only, and never faster than a
   fixed limit: **0.000025 rad/s,** which is 1.5 times the fastest drift in the harsh level. A fault usually moves the error faster than that, so it still shows.
2. **Joints that never move.** Their self-model inputs were divided by almost zero. The near-zero spreads are set to 1, and these joints take their start-up offset from reading minus command.
3. **Classifier, cutoff and normal ranges are refit** on training episodes from both set-ups, at the same three error levels. The method is not told the set-up or the level.

Unchanged and frozen: bodies, walking policies, tasks, faults, self-models, velocity estimators, inverse models, error sizes, the start-up check for moving joints, three verdicts in a row, scoring, time limits.

**The weak point of this idea, stated in advance.** The limit is based on how fast we assume sensors drift. A fault slower than the limit can be learned as drift, and a drift faster than the limit will still cause false
repairs. Both are measured below.

## Episodes
New seeds, never used: test from 8,000,000, training and rehearsal from 7,500,000 to 7,799,999. Per body:
- 30 per change type and 60 normal runs, as in Rung 25.
- 18 normal runs of 10 minutes, and **6 of 30 minutes** in which the drift never stops (up to 0.03 rad at harsh).
- **20 runs with a weak joint or leg that takes 10 minutes to develop** (to 0.7x), and 10 that take 30 minutes (no bar).
- 10 normal runs of 10 minutes with drift at **twice the harsh speed,** above the follow limit (no bar).

Each run is simulated in both set-ups. **The Ant has the separate set-up only,** because its motors are driven by torque, not by a position servo. So: 12 bodies separate, 11 shared.

## Hypotheses (harsh level unless stated)
- **H1, drift:** false repairs in at most 10 of the arms' 108 ten-minute normal runs, separate set-up. Rung 25's method had 73 of 108 on its own test.
- **H2, faults still caught:** accuracy at least 90% on at least 10 of 12 bodies, and none under 80%, separate set-up.
- **H3, slow faults not hidden:** at least 80% of the arms' 120 ten-minute weak-joint runs get a repair request between the onset and 30 s after the joint has fully weakened, separate set-up.
- **H4, shared sensor:** accuracy at least 90% on at least 9 of 11 bodies, and none under 80%.
- **H5, false repairs:** at most 5% on at least 10 of 12 bodies separate, and on at least 9 of 11 shared.

Each passes or fails on its own. Point estimates decide; 95% intervals are reported.

**H2 is harder than Rung 25's harsh bar** (80%). There, 11 of 12 bodies reached 90% at harsh; WidowX had 88.6%.

## Also reported, no bar
- **What following is worth by itself:** the same refit method with following switched off, on the same episodes. Rung 25 changed two things at once and could not separate them.
- The frozen Rung 25 method on the same episodes.
- Moderate errors and no added errors.
- The 30-minute runs, the 30-minute faults and the double-speed drift.
- Faults already present at start-up.

## Order and rules
1. **Build first:** the shared set-up for legged robots, then check that with zero error it reproduces the ordinary runs exactly.
2. **Rehearse** on training seeds: 10 per change type on all 12 bodies. **Stop and report** if H2's bar is missed on more than 3 bodies, or if following hides more than 20% of the arms' slow faults.
3. The follow limit may be changed only during rehearsal, and every value tried is listed in the final file.
4. Final pre-registration, scoring code and checksums are committed and pushed. Then the test runs once per body. Nothing is retuned on test seeds.
5. Signal checks as before: the method gets readings and commands only, and never the set-up, the onset or the true errors.

**Where and cost.** The user's Mac, $0. This is more simulated time than Rung 25, because there are two set-ups and longer runs. The rehearsal will give a time estimate before the test starts.

## Limits known in advance
- Simulation only. **The drift speed is still our own choice, with no published source,** and the follow limit depends on it.
- Drift is a straight line. Real drift follows temperature and usually levels off.
- 30 minutes is not a working day.
- The robot must still be healthy, or clearly faulty, at start-up.
- A still joint told to hold a new angle, or any new arm program, is not covered.
- Walking policies and the arm's planner still read clean values. Only the joint servo shares the wrong sensor.
- Each body has its own models. Body or world only, not which joint.

## Decisions for the user
1. **Drift size.** Recommended: keep Rung 25's harsh drift (up to 0.01 rad per 10 minutes), so the results compare directly. Alternative: a drift that levels off, like a robot warming up.
2. **Bodies.** Recommended: all 12. Alternative: the six arms only, which is quicker, because legged robots had no drift problem.
3. **H1's bar.** Recommended: at most 10 of 108. A stricter choice is 5 of 108.

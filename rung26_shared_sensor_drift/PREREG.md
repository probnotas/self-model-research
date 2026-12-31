# Rung 26 (Stage 4): follow slow sensor drift without missing slow faults, on 12 simulated bodies. Pre-registration

Final, 2026-12-31, committed before any test episode was generated. **Simulation only.** Nothing here has run on hardware.

**Question.** In Rung 25, joint sensors that kept drifting fast made the arms ask for repairs they did not need, in 73 of 108 ten-minute normal runs. Can the method follow that drift and still catch a fault that
grows slowly? And does it hold when the joint servo uses the same wrong sensor?

**Decisions (approved by the user):** Rung 25's drift size, all 12 bodies, at most 10 of 108 for H1, on the user's Mac at no cost.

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
3. **Not covered by the draft checks:** legged robots with either change, and faults that take longer than 10 minutes to grow. The rehearsal below covers both, on few runs.

## What changes from Rung 25
1. **Drift following (new).** After the 20 s start-up check, each joint's offset moves towards that joint's average forecast error over the last 10 s, updated once a second from past readings only, and never faster than a
   fixed limit: **0.000025 rad/s,** which is 1.5 times the fastest drift in the harsh level. A fault usually moves the error faster than that, so it still shows.
2. **Joints that never move.** Their self-model inputs were divided by almost zero. The near-zero spreads are set to 1, and these joints take their start-up offset from reading minus command.
3. **Classifier, cutoff and normal ranges are refit** on training episodes from both set-ups, at the same three error levels. The method is not told the set-up or the level.

Unchanged and frozen: bodies, walking policies, tasks, faults, self-models, velocity estimators, inverse models, error sizes, the start-up check for moving joints, three verdicts in a row, scoring, time limits.

**The weak point of this idea, stated in advance.** The limit is based on how fast we assume sensors drift. A fault slower than the limit can be learned as drift, and a drift faster than the limit will still cause false
repairs. Both are measured below.

**Details fixed while building:**
- Following corrects the joint position forecast error only. The walking robots' other inputs (body speed, turn rate, tilt, and the per-leg inverse model) are not followed.
- The follow limit was not changed. 0.000025 rad/s is the only value that was tried.
- In the shared set-up, the servo gets the offset and the drift. Delay and jitter affect only what the method reads.

## Episodes
New seeds, never used: test from 8,000,000, training and rehearsal from 7,500,000 to 7,799,999. Per body:
- 30 per change type and 60 normal runs, as in Rung 25.
- 18 normal runs of 10 minutes, and **6 of 30 minutes** in which the drift never stops (up to 0.03 rad at harsh).
- **20 runs with a weak joint or leg that takes 10 minutes to develop** (to 0.7x), and 10 that take 30 minutes (no bar).
- 10 normal runs of 10 minutes with drift at **twice the harsh speed,** above the follow limit (no bar).

Each run is simulated in both set-ups. **The Ant has the separate set-up only,** because its motors are driven by torque, not by a position servo. So: 12 bodies separate, 11 shared.

**Clarified before the test:** the 30-minute, slow-fault and double-speed runs are read at the harsh level only. The frozen Rung 25 method is run at harsh only, and not on the 30-minute or double-speed runs.
Each body also gets 20 runs with a weak joint or leg already there at start-up (no bar).

## Hypotheses (harsh level unless stated)
- **H1, drift:** false repairs in at most 10 of the arms' 108 ten-minute normal runs, separate set-up. Rung 25's method had 73 of 108 on its own test.
- **H2, faults still caught:** accuracy at least 90% on at least 10 of 12 bodies, and none under 80%, separate set-up.
- **H3, slow faults not hidden:** at least 80% of the arms' 120 ten-minute weak-joint runs get a repair request between the onset and 30 s after the joint has fully weakened, separate set-up.
- **H4, shared sensor:** accuracy at least 90% on at least 9 of 11 bodies, and none under 80%.
- **H5, false repairs:** at most 5% on at least 10 of 12 bodies separate, and on at least 9 of 11 shared.

Each passes or fails on its own. Point estimates decide; 95% intervals are reported.

**H2 is harder than Rung 25's harsh bar** (80%). There, 11 of 12 bodies reached 90% at harsh; WidowX had 88.6%.

**Scoring.** Core runs use Rung 24's rules unchanged. A slow fault counts as caught if the first repair request comes between the onset and 30 s after the fault is complete. A request before the onset, or a fall before any request, counts as missed.

## Rehearsal (training seeds, not evidence)
10 per change type and 20 normal runs per body. Arms: 8 ten-minute normal runs and 10 slow faults. Walking robots: 3 and 4. Rung 25's frozen method on the same episodes is given for comparison.

| Body | Separate, harsh | Rung 25 method | False repairs | False in 10 min runs (Rung 25) | 10 min faults caught (Rung 25) | Shared, harsh | False repairs, shared |
|---|---|---|---|---|---|---|---|
| G1 | 100.0% | 100.0% | 0/48 | 0/3 (0/3) | 4/4 (4/4) | 100.0% | 0/48 |
| G1, arms in use | 93.8% | 93.8% | 0/33 | 0/3 (0/3) | 4/4 (4/4) | 93.8% | 0/35 |
| H1 | 96.2% | 96.2% | 0/45 | 0/3 (0/3) | 4/4 (4/4) | 84.1% | 1/43 |
| Go1 | 100.0% | 100.0% | 0/60 | 0/3 (0/3) | 4/4 (4/4) | 100.0% | 0/60 |
| ANYmal C | 100.0% | 100.0% | 0/60 | 0/3 (0/3) | 4/4 (4/4) | 100.0% | 0/60 |
| Ant | 100.0% | 98.6% | 0/57 | 0/3 (0/3) | 4/4 (4/4) | not used | not used |
| Franka | 99.2% | 95.0% | 0/40 | 0/8 (4/8) | 10/10 (7/10) | 99.2% | 0/40 |
| WidowX | 100.0% | 93.3% | 0/40 | 0/8 (2/8) | 9/10 (7/10) | 100.0% | 0/40 |
| SO-100 | 97.5% | 100.0% | 1/40 | 0/8 (3/8) | 10/10 (6/10) | 100.0% | 0/40 |
| Kuka iiwa | 95.8% | 90.8% | 0/40 | 0/8 (5/8) | 10/10 (7/10) | 95.8% | 0/40 |
| Sawyer | 100.0% | 97.5% | 0/40 | 0/8 (3/8) | 10/10 (8/10) | 100.0% | 0/40 |
| UR5e | 100.0% | 96.7% | 0/40 | 0/8 (3/8) | 10/10 (6/10) | 100.0% | 0/40 |

**Stop rule: passed.** 0 bodies missed H2's 90% (limit 3), and 1 of 60 slow faults on the arms was missed (limit 20%).

**Following is what helps.** With it switched off and everything else the same, the arms gave false repairs in 19 of 48 ten-minute runs instead of 0, and caught 40 of 60 slow faults instead of 59 (separate, harsh).

**Weak spots seen in rehearsal. Nothing was changed because of them.**
- **H1 with a shared sensor: 84.1%.** It caught 3 of 10 sudden drag faults and 7 of 10 sudden weak legs. Rung 25's method was no better there (82.8%). It also gave a false repair in its only 30-minute run and its only double-speed run; with following off, neither happened.
- **Kuka iiwa** missed 4 of 10 sudden sticky joints.
- **30-minute normal runs, arms, separate:** 2 of 6 had a false repair, although the drift is slower than the follow limit.
- **Double-speed drift, arms, separate:** 5 of 12 normal runs had a false repair. This was expected, because the drift can be faster than the limit.

**Checks before freezing, all passed:** with zero error the shared set-up gives bit-identical runs (11 bodies, every change type). The start-up check gives output identical to Rung 25's on the 5 bodies without never-moving joints. The method called
alone, with readings only, gives bit-identical features and refuses every hidden signal (12 bodies).

**Forecast.** H1, H2, H3 and H5 are likely to pass. **H4 is the least certain:** one bad draw on H1 would put it under 80% and fail the whole hypothesis.

## Also reported, no bar
- The same refit method with following switched off, on the same episodes.
- The frozen Rung 25 method at harsh. Moderate errors and no added errors.
- The 30-minute runs, the 30-minute faults, the double-speed drift, and faults already present at start-up.

## Order and rules
1. `results/frozen_md5.txt` lists the code, models, normal ranges and classifiers. `test_lane.sh` refuses to run if any of them changed.
2. This file is committed and pushed first. Then the test runs once per body. Nothing is retuned on test seeds.
3. If the Mac stops in the middle of a body, that body is run again from the same seeds. Nothing is scored until a body is complete.
4. `report26.py` prints the verdicts and was written before the test.

## Limits known in advance
- Simulation only. **The drift speed is still our own choice, with no published source,** and the follow limit depends on it.
- Drift is a straight line. Real drift follows temperature and usually levels off.
- 30 minutes is not a working day.
- The robot must still be healthy, or clearly faulty, at start-up.
- A still joint told to hold a new angle, or any new arm program, is not covered.
- Walking policies and the arm's planner still read clean values. Only the joint servo shares the wrong sensor.
- Each body has its own models. Body or world only, not which joint.
- Following is tested only against the drift we simulate. The method cannot tell drift from a joint fault that moves the error more slowly than the limit.

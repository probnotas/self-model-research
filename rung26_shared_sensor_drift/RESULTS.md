# Rung 26 (Stage 4): follow slow sensor drift without missing slow faults, on 12 simulated bodies. Results

> **In short.** In Rung 25, joint sensors that kept drifting fast made robot arms ask for repairs they did not need. Rung 26 keeps correcting for that drift while the robot works. On new test runs, the arms gave a false repair request in
> 1 of 108 ten-minute normal runs, against 62 with Rung 25's method on the same runs. They still caught 114 of 120 faults that took ten minutes to grow, against 71. The method also held up when the
> joint servo used the same wrong sensor. **It is not solved for longer runs:** over 30 minutes the arms still gave a false request in 14 of 36 normal runs. The drift speed is our assumption, not a measurement. Nothing here has run on hardware.

**Simulation only.** Pre-registered in `PREREG.md`, commit b5d0081, pushed before any test episode. The method was never given the onset time, the true sensor errors, the error level or the set-up.

Two sensor set-ups. **Separate:** only the reading is wrong, and the servo knows the true angle. **Shared:** the servo uses the same wrong sensor, offset and drift included. The Ant has the separate set-up only.

## Verdict: all five pass
All at the harsh level, the largest sensor errors.

| Hypothesis | Result | Needed | |
|---|---|---|---|
| **H1** arms, false repairs in 10-minute normal runs, separate | 1 of 108 (95% CI 0.2% to 5.1%) | at most 10 | **PASS** |
| **H2** accuracy at least 90%, none under 80%, separate | 12 of 12 bodies; lowest 91.7% | 10 of 12 | **PASS** |
| **H3** arms, 10-minute weak joint caught, separate | 114 of 120 (95% CI 89.5% to 97.7%) | at least 96 | **PASS** |
| **H4** accuracy at least 90%, none under 80%, shared | 11 of 11 bodies; lowest 90.0% | 9 of 11 | **PASS** |
| **H5** false repairs at most 5% | separate 12 of 12, highest 0.8%; shared 11 of 11, highest 0.8% | 10 of 12 and 9 of 11 | **PASS** |

The intervals treat runs as independent, although each arm has its own models.
**H4 passes with no room on one body:** G1 with arms in use scored exactly 90.0% with a shared sensor. One more miss would have put it under 90%. The hypothesis would still have passed (10 of 11).
**These bars do not cover the main weakness, runs longer than 10 minutes** (section after next).

| Body | Separate, harsh (95% CI) | False repairs | Shared, harsh (95% CI) | False repairs | World events counted, separate |
|---|---|---|---|---|---|
| Unitree G1 | **100.0%** (100.0 to 100.0) | 0/155 | **100.0%** (100.0 to 100.0) | 0/156 | 95 of 120 |
| G1, arms in use | **91.7%** (88.3 to 95.0) | 0/99 | **90.0%** (86.2 to 93.3) | 0/97 | 39 of 120 |
| Unitree H1 | **95.0%** (92.1 to 97.5) | 0/136 | **91.9%** (88.6 to 94.9) | 0/130 | 76 of 120 |
| Unitree Go1 | **100.0%** (100.0 to 100.0) | 0/180 | **99.6%** (98.8 to 100.0) | 1/180 | 120 of 120 |
| ANYmal C | **100.0%** (100.0 to 100.0) | 0/180 | **100.0%** (100.0 to 100.0) | 0/180 | 120 of 120 |
| Brax Ant | **100.0%** (100.0 to 100.0) | 0/172 | not used | not used | 116 of 120 |
| Franka Panda | **100.0%** (100.0 to 100.0) | 0/120 | **100.0%** (100.0 to 100.0) | 0/120 | 60 of 60 |
| WidowX 250 | **98.1%** (96.7 to 99.4) | 0/120 | **98.3%** (96.9 to 99.4) | 0/120 | 60 of 60 |
| SO-ARM100 | **100.0%** (100.0 to 100.0) | 0/120 | **100.0%** (100.0 to 100.0) | 0/120 | 60 of 60 |
| Kuka iiwa 14 | **96.9%** (95.0 to 98.6) | 1/120 | **97.2%** (95.6 to 98.6) | 1/120 | 60 of 60 |
| Rethink Sawyer | **99.4%** (98.6 to 100.0) | 0/120 | **98.9%** (96.9 to 100.0) | 1/120 | 60 of 60 |
| UR5e | **100.0%** (100.0 to 100.0) | 0/120 | **100.0%** (100.0 to 100.0) | 0/120 | 60 of 60 |

Accuracy is the average of (body faults that got a repair request in time) and (world events that did not). It is not AUROC. A 100 to 100 interval only means there were no errors to resample.

## What following the drift is worth
Same episodes, harsh level. "Following off" is Rung 26 with only the following switched off, so the difference between the first two columns comes from following alone.

| Arms, separate | Rung 26 | Following off | Rung 25 method |
|---|---|---|---|
| False repairs, 10-minute normal runs | **1/108** | 53/108 | 62/108 |
| Weak joint growing over 10 minutes, caught | **114/120** | 68/120 | 71/120 |
| Body faults caught, core runs | **1,060/1,080** | 1,013/1,080 | 1,014/1,080 |
| False repairs, world and normal runs | **1/720** | 23/720 | 25/720 |
| False repairs, 30-minute normal runs | **14/36** | 28/36 | not run |
| Weak joint growing over 30 minutes, caught | **57/60** | 41/60 | not run |
| False repairs, double-speed drift, 10 minutes | **14/60** | 38/60 | not run |

| Arms, shared | Rung 26 | Following off | Rung 25 method |
|---|---|---|---|
| False repairs, 10-minute normal runs | **0/108** | 1/108 | 6/108 |
| Weak joint growing over 10 minutes, caught | **118/120** | 117/120 | 112/120 |
| Body faults caught, core runs | **1,063/1,080** | 1,051/1,080 | 1,031/1,080 |
| False repairs, world and normal runs | **2/720** | 0/720 | 23/720 |
| False repairs, 30-minute normal runs | **1/36** | 0/36 | not run |
| Weak joint growing over 30 minutes, caught | **60/60** | 59/60 | not run |
| False repairs, double-speed drift, 10 minutes | **0/60** | 0/60 | not run |

| Walking robots, separate (6 bodies) | Rung 26 | Following off | Rung 25 method |
|---|---|---|---|
| False repairs, 10-minute normal runs | **0/107** | 1/107 | 1/107 |
| Weak joint growing over 10 minutes, caught | **118/120** | 118/120 | 118/120 |
| Body faults caught, core runs | **679/711** | 679/711 | 679/711 |
| False repairs, world and normal runs | **0/922** | 0/922 | 1/922 |
| False repairs, 30-minute normal runs | **0/36** | 9/36 | not run |
| Weak joint growing over 30 minutes, caught | **60/60** | 59/60 | not run |
| False repairs, double-speed drift, 10 minutes | **0/60** | 4/60 | not run |

| Walking robots, shared (5 bodies) | Rung 26 | Following off | Rung 25 method |
|---|---|---|---|
| False repairs, 10-minute normal runs | **2/90** | 1/90 | 6/90 |
| Weak joint growing over 10 minutes, caught | **100/100** | 100/100 | 99/100 |
| Body faults caught, core runs | **555/598** | 555/598 | 554/598 |
| False repairs, world and normal runs | **1/743** | 2/743 | 10/743 |
| False repairs, 30-minute normal runs | **9/30** | 6/30 | not run |
| Weak joint growing over 30 minutes, caught | **47/50** | 47/50 | not run |
| False repairs, double-speed drift, 10 minutes | **6/50** | 4/50 | not run |

- **Following matters where the reading alone drifts, and mostly on arms.** With it off, H1 fails (53 of 108) and H3 fails (68 of 120). H2, H4 and H5 pass without it.
- **With a shared sensor, following makes little difference.** On walking robots it was slightly worse in long runs, on small counts: 9 of 30 false in 30-minute runs with it and 6 of 30 without. ANYmal C went from 0 of 6 to 4 of 6.
- Rung 25's method had 73 of 108 on its own test and 62 of 108 on these new episodes.

## The weakness: runs longer than 10 minutes, and faster drift
No bar was set for these. False repairs with Rung 26, harsh level. 6 runs of 30 minutes and 10 double-speed runs per body.

| Body | 30 minutes, separate | 30 minutes, shared | Double-speed drift, separate | Double-speed drift, shared |
|---|---|---|---|---|
| Unitree G1 | 0/6 | 0/6 | 0/10 | 0/10 |
| G1, arms in use | 0/6 | 0/6 | 0/10 | 0/10 |
| Unitree H1 | 0/6 | 3/6 | 0/10 | 4/10 |
| Unitree Go1 | 0/6 | 2/6 | 0/10 | 0/10 |
| ANYmal C | 0/6 | 4/6 | 0/10 | 2/10 |
| Brax Ant | 0/6 | not used | 0/10 | not used |
| Franka Panda | 1/6 | 0/6 | 1/10 | 0/10 |
| WidowX 250 | 4/6 | 0/6 | 1/10 | 0/10 |
| SO-ARM100 | 2/6 | 0/6 | 2/10 | 0/10 |
| Kuka iiwa 14 | 3/6 | 0/6 | 5/10 | 0/10 |
| Rethink Sawyer | 1/6 | 1/6 | 2/10 | 0/10 |
| UR5e | 3/6 | 0/6 | 3/10 | 0/10 |

- **On every arm, at least one 30-minute normal run ended in a false request** (separate set-up). Of the 14 requests, 1 came in the first 10 minutes; the earliest was at 435 s and the middle one at about 1160 s. The drift in these runs is slower than the follow limit, so the limit alone does not explain them. **Cause, found after the test on training seeds:** the drifted reading still goes into the self-model uncorrected (`CAUSE_30MIN.md`).
- **So the H1 result holds for 10 minutes, not for a working shift.** Following cuts the 30-minute problem in half. It does not remove it.
- **Read the 30-minute faults with care.** On arms, 57 of 60 were caught (separate), but normal runs of that length also gave false requests, so some of these catches may be luck.
- **Unitree H1 with a shared sensor** gave false requests in 3 of 6 30-minute runs and 4 of 10 double-speed runs.
- Drift at double speed can be faster than the follow limit, so false requests there were expected.

## Slow faults, per body
A weak joint or leg that fades to 0.7x over 10 minutes (20 runs), harsh level. "Middle time" is from the onset to the request, over the caught runs.

| Body | Separate, caught | Middle time | Shared, caught | Middle time |
|---|---|---|---|---|
| Unitree G1 | 20/20 | 175 s | 20/20 | 167 s |
| G1, arms in use | 20/20 | 197 s | 20/20 | 206 s |
| Unitree H1 | 20/20 | 212 s | 20/20 | 261 s |
| Unitree Go1 | 20/20 | 259 s | 20/20 | 268 s |
| ANYmal C | 20/20 | 209 s | 20/20 | 236 s |
| Brax Ant | 18/20 | 217 s | not used |  |
| Franka Panda | 18/20 | 161 s | 20/20 | 162 s |
| WidowX 250 | 16/20 | 294 s | 18/20 | 290 s |
| SO-ARM100 | 20/20 | 173 s | 20/20 | 182 s |
| Kuka iiwa 14 | 20/20 | 190 s | 20/20 | 188 s |
| Rethink Sawyer | 20/20 | 173 s | 20/20 | 171 s |
| UR5e | 20/20 | 145 s | 20/20 | 127 s |

The weakest arm was WidowX 250. On the Ant, both missed runs were falls in the first two seconds, before the fault began. G1 with arms in use fell in 15 of 20 of these runs (separate), each time after the request.

## Smaller sensor errors
| Body | Separate, moderate | Shared, moderate | No added errors |
|---|---|---|---|
| Unitree G1 | **100.0%** (100.0 to 100.0) | **100.0%** (100.0 to 100.0) | **100.0%** (100.0 to 100.0) |
| G1, arms in use | **91.7%** (88.3 to 95.0) | **90.3%** (85.8 to 94.2) | **90.4%** (85.8 to 94.2) |
| Unitree H1 | **95.0%** (92.1 to 97.5) | **94.5%** (91.6 to 97.1) | **95.0%** (92.1 to 97.5) |
| Unitree Go1 | **100.0%** (100.0 to 100.0) | **100.0%** (100.0 to 100.0) | **100.0%** (100.0 to 100.0) |
| ANYmal C | **100.0%** (100.0 to 100.0) | **100.0%** (100.0 to 100.0) | **100.0%** (100.0 to 100.0) |
| Brax Ant | **100.0%** (100.0 to 100.0) | not used | **100.0%** (100.0 to 100.0) |
| Franka Panda | **100.0%** (100.0 to 100.0) | **100.0%** (100.0 to 100.0) | **100.0%** (100.0 to 100.0) |
| WidowX 250 | **98.3%** (96.9 to 99.4) | **98.3%** (96.9 to 99.4) | **98.3%** (96.9 to 99.4) |
| SO-ARM100 | **100.0%** (100.0 to 100.0) | **100.0%** (100.0 to 100.0) | **100.0%** (100.0 to 100.0) |
| Kuka iiwa 14 | **96.7%** (94.7 to 98.3) | **96.4%** (94.4 to 98.1) | **96.4%** (94.4 to 98.1) |
| Rethink Sawyer | **99.7%** (99.2 to 100.0) | **99.7%** (99.2 to 100.0) | **99.7%** (99.2 to 100.0) |
| UR5e | **99.2%** (97.5 to 100.0) | **100.0%** (100.0 to 100.0) | **100.0%** (100.0 to 100.0) |

False repairs, all bodies: 3/1,642 separate, 2/1,448 shared, 2/1,642 with no added errors. In 10-minute normal runs: 1/215, 1/197 and 1/215.

## A fault already there at start-up (no bar)
Weak joint or leg from the first step, harsh, caught within 120 s: 103/105 on walking robots and 118/120 on arms (separate); 77/80 and 118/120 (shared).
Many walking runs ended too early to count: on G1 with arms in use only 7 of 20 counted (separate), and on H1 only 11 of 20 (shared).

## By change type, harsh (repair requests / counted runs)
For body faults high is good. For everything else low is good. "(+1)" means a request before the change, which is wrong for every type.

**Walking robots, separate**

| Body | Weak | Damped | Slow weak | Slow damped | Patch | Floor | Push | One foot | Normal |
|---|---|---|---|---|---|---|---|---|---|
| Unitree G1 | 30/30 | 30/30 | 30/30 | 30/30 | 0/20 | 0/19 | 0/30 | 0/26 | 0/60 |
| G1, arms in use | 10/30 | 30/30 | 30/30 | 30/30 | 0/4 | 0/0 | 0/26 | 0/9 | 0/60 |
| Unitree H1 | 30/30 | 18/30 | 30/30 | 30/30 | 0/18 | 0/16 | 0/13 | 0/29 | 0/60 |
| Unitree Go1 | 30/30 | 30/30 | 30/30 | 30/30 | 0/30 | 0/30 | 0/30 | 0/30 | 0/60 |
| ANYmal C | 30/30 | 30/30 | 30/30 | 30/30 | 0/30 | 0/30 | 0/30 | 0/30 | 0/60 |
| Brax Ant | 27/27 | 28/28 | 29/29 | 27/27 | 0/28 | 0/30 | 0/30 | 0/28 | 0/56 |

**Walking robots, shared**

| Body | Weak | Damped | Slow weak | Slow damped | Patch | Floor | Push | One foot | Normal |
|---|---|---|---|---|---|---|---|---|---|
| Unitree G1 | 30/30 | 30/30 | 30/30 | 30/30 | 0/22 | 0/20 | 0/30 | 0/24 | 0/60 |
| G1, arms in use | 7/30 | 29/30 | 30/30 | 30/30 | 0/2 | 0/0 | 0/30 | 0/5 | 0/60 |
| Unitree H1 | 24/29 | 17/30 | 29/29 | 29/30 | 0/13 | 0/11 | 0/16 | 0/30 | 0/60 |
| Unitree Go1 | 30/30 | 30/30 | 30/30 | 30/30 | 0/30 | 0/30 | 0/30 | 0/30 (+1) | 0/60 |
| ANYmal C | 30/30 | 30/30 | 30/30 | 30/30 | 0/30 | 0/30 | 0/30 | 0/30 | 0/60 |

**Arms, separate**

| Body | Weak | Damped | Friction | Slow weak | Slow damped | Slow friction | Push | Firm obstacle | Load* | Normal |
|---|---|---|---|---|---|---|---|---|---|---|
| Franka Panda | 30/30 | 30/30 | 30/30 | 30/30 | 30/30 | 30/30 | 0/30 | 0/30 | 0/30 | 0/60 |
| WidowX 250 | 28/30 | 30/30 | 30/30 | 27/30 | 28/30 | 30/30 | 0/30 | 0/30 | 0/30 (+1) | 0/60 |
| SO-ARM100 | 30/30 | 30/30 | 30/30 | 30/30 | 30/30 | 30/30 | 0/30 | 0/30 | 0/30 | 0/60 |
| Kuka iiwa 14 | 30/30 | 29/30 | 27/30 | 29/30 | 30/30 | 24/30 | 0/30 | 0/30 | 0/30 | 1/60 |
| Rethink Sawyer | 30/30 | 30/30 | 29/30 | 29/30 | 30/30 | 30/30 | 0/30 | 0/30 | 3/30 | 0/60 |
| UR5e | 30/30 | 30/30 | 30/30 | 30/30 | 30/30 | 30/30 | 0/30 | 0/30 | 0/30 | 0/60 |

**Arms, shared**

| Body | Weak | Damped | Friction | Slow weak | Slow damped | Slow friction | Push | Firm obstacle | Load* | Normal |
|---|---|---|---|---|---|---|---|---|---|---|
| Franka Panda | 30/30 | 30/30 | 30/30 | 30/30 | 30/30 | 30/30 | 0/30 | 0/30 | 0/30 | 0/60 |
| WidowX 250 | 28/30 | 30/30 | 30/30 | 27/30 | 29/30 | 30/30 | 0/30 | 0/30 | 0/30 (+1) | 0/60 |
| SO-ARM100 | 30/30 | 30/30 | 30/30 | 30/30 | 30/30 | 30/30 | 0/30 | 0/30 | 1/30 | 0/60 |
| Kuka iiwa 14 | 30/30 | 29/30 | 27/30 | 30/30 | 30/30 | 24/30 | 0/30 | 0/30 | 0/30 | 1/60 |
| Rethink Sawyer | 30/30 | 30/30 | 29/30 | 30/30 | 30/30 | 30/30 | 0/30 | 0/30 (+1) | 4/30 | 0/60 |
| UR5e | 30/30 | 30/30 | 30/30 | 30/30 | 30/30 | 30/30 | 0/30 | 0/30 | 0/30 | 0/60 |

*Load is a heavier object in the gripper. It has no right answer here and does not count in the accuracy.

- **G1 with arms in use** still has thin evidence. It caught 10 of 30 sudden weak legs (separate) and 7 of 30 (shared), and only 39 of 120 world events counted, because it usually fell. No floor event counted at all.
- **Unitree H1** caught 18 of 30 sudden damped legs (separate) and 17 of 30 (shared). It scored 91.9% with a shared sensor. The rehearsal's 84.1% had made this the most likely failure.
- **Kuka iiwa 14** missed 6 of 30 slow friction faults in both set-ups.

## Checks
- Checksums of all 105 frozen files matched before and after the test. The test ran once per body and nothing was retuned.
- `recount.py`, written separately from the scoring code, gave the same counts for all 12 bodies, all methods and all levels (139 sets), including the long runs and slow faults. It also confirmed that no verdict was read after a fall.
- Signal checks passed on all 12 bodies before the test: readings and commands only, with no onset, label or true error.
- Classifiers, normal ranges and test scores are backed up, with checksums in `results/backup_md5.txt`.
- Ran on the user's Mac. Cost: $0.

## Limits
- Simulation only. **The drift speed is our own choice, with no published source,** and the follow limit was set from it. Only one follow limit was tried.
- The method cannot tell drift from a joint fault that moves the error more slowly than the limit.
- Drift is a straight line. Real drift follows temperature and usually levels off.
- The longest runs were 30 minutes, with 6 normal runs per body.
- In the shared set-up only the joint servo uses the wrong sensor. Walking policies and the arms' planner still read clean values, and delay and jitter reach only the method.
- The robot must be healthy, or clearly faulty, at start-up. A new arm program is not covered.
- Each body has its own models. Body or world only, not which joint.

## Next
Two open points: correct the drift in the reading before it reaches the self-model, without hiding slow faults (see `CAUSE_30MIN.md`), and measure the drift of a real joint sensor, because every drift result here rests on an assumed speed. Any change to the method needs its own pre-registration.

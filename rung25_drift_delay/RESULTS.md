# Rung 25 (Stage 3): sensor offset, drift and delay, on 12 simulated robot bodies. Results

> **For investors.** In simulation, 12 different robots kept checking themselves while their sensors read slightly wrong, wandered and arrived late, as real sensors do. In its first 20 seconds each robot
> measured its own sensor errors and corrected for them. At the moderate error level, accuracy was 92.1% to 100% on every robot, with 6 wrong repair requests in 1,631 cases. Without that
> start-up check, the previous method fell below 90% on 10 of the 12. **One limit:** when an arm's joint sensors kept drifting fast, the arms often asked for a repair they did not need within ten
> minutes. These tests assume each robot's motor controller still knows the true joint angle. A small extra check on the six arms,
> where the controller used the same wrong sensor, did not show a drop. The error sizes are assumptions, not measurements of these robots. Nothing here has run on hardware.

**Simulation only.** Pre-registered in `PREREG.md`, commit 2074bd3, pushed before any test episode. The method was never given the onset time or the true sensor errors.

## Verdict: all five pass
| Hypothesis | Result | Needed | |
|---|---|---|---|
| **H1** moderate accuracy at least 90%, none under 80% | 12 of 12 bodies; lowest 92.1% | 10 of 12 | **PASS** |
| **H2** moderate false repairs at most 5% | 12 of 12 bodies; highest 2.5% | 10 of 12 | **PASS** |
| **H3** harsh accuracy at least 80% | 12 of 12 bodies; lowest 88.6% | 9 of 12 | **PASS** |
| **H4** long normal operation, moderate | 1 false repair in 35.8 hours | at most 2 | **PASS** |
| **H5** no added errors, accuracy at least 90%, none under 80% | 12 of 12 bodies; lowest 92.1% | 10 of 12 | **PASS** |

**These bars do not cover the main weakness: long runs at the harsh level.** There the arms raised 73 false repairs in 108 ten-minute runs (next section but one).
H4's limit is 2 and not 3 because one Ant run ended in a fall.

| Body | No added errors | Moderate accuracy (95% CI) | Moderate false repairs | Harsh accuracy (95% CI) | Harsh false repairs | World events counted |
|---|---|---|---|---|---|---|
| Unitree G1 | 100.0% | **100.0%** (100.0 to 100.0) | 0/153 | **100.0%** (100.0 to 100.0) | 0/153 | 93 of 120 |
| G1, arms in use | 92.1% | **92.1%** (88.8 to 95.4) | 0/96 | **92.1%** (88.8 to 95.4) | 0/96 | 36 of 120 |
| Unitree H1 | 95.4% | **95.4%** (92.5 to 97.9) | 0/131 | **95.8%** (93.3 to 98.3) | 0/131 | 71 of 120 |
| Unitree Go1 | 100.0% | **100.0%** (100.0 to 100.0) | 0/180 | **100.0%** (100.0 to 100.0) | 0/180 | 120 of 120 |
| ANYmal C | 100.0% | **100.0%** (100.0 to 100.0) | 0/180 | **100.0%** (100.0 to 100.0) | 0/180 | 120 of 120 |
| Brax Ant | 100.0% | **100.0%** (100.0 to 100.0) | 0/171 | **100.0%** (100.0 to 100.0) | 0/171 | 111 of 120 |
| Franka Panda | 98.9% | **98.1%** (95.6 to 100.0) | 3/120 | **98.1%** (95.6 to 100.0) | 5/120 | 60 of 60 |
| WidowX 250 | 93.1% | **93.1%** (90.6 to 95.6) | 0/120 | **88.6%** (85.6 to 91.7) | 8/120 | 60 of 60 |
| SO-ARM100 | 99.4% | **99.7%** (99.2 to 100.0) | 0/120 | **99.2%** (98.1 to 100.0) | 0/120 | 60 of 60 |
| Kuka iiwa 14 | 93.9% | **94.2%** (91.7 to 96.4) | 0/120 | **91.4%** (88.6 to 93.9) | 6/120 | 60 of 60 |
| Rethink Sawyer | 100.0% | **99.7%** (99.2 to 100.0) | 0/120 | **98.1%** (95.8 to 99.7) | 10/120 | 60 of 60 |
| UR5e | 98.6% | **98.6%** (96.7 to 100.0) | 3/120 | **96.9%** (94.2 to 99.2) | 4/120 | 60 of 60 |

Accuracy is the average of (body faults that got a repair request in time) and (world events that did not). All levels read the same episodes, so they are not independent.
A 100 to 100 interval only means there were no errors to resample: with 0 errors in 120 the true rate could still be about 3%.

## What the start-up check is worth
The frozen Stage 2 method, on the same episodes and readings:

| Body | Moderate, Stage 2 method | **Moderate, Stage 3** | Stage 2 method's false repairs | Harsh, Stage 2 method | **Harsh, Stage 3** | Stage 2 method's false repairs |
|---|---|---|---|---|---|---|
| Unitree G1 | 98.1% | 100.0% | 4/154 | 93.7% | 100.0% | 14/155 |
| G1, arms in use | 92.1% | 92.1% | 0/96 | 90.8% | 92.1% | 0/96 |
| Unitree H1 | 89.9% | 95.4% | 10/133 | 67.2% | 95.8% | 47/137 |
| Unitree Go1 | 32.9% | 100.0% | 130/180 | 25.8% | 100.0% | 142/180 |
| ANYmal C | 77.9% | 100.0% | 39/180 | 66.3% | 100.0% | 47/180 |
| Brax Ant | 76.4% | 100.0% | 44/171 | 66.1% | 100.0% | 72/173 |
| Franka Panda | 44.7% | 98.1% | 46/120 | 26.4% | 98.1% | 76/120 |
| WidowX 250 | 50.8% | 93.1% | 30/120 | 34.2% | 88.6% | 71/120 |
| SO-ARM100 | 11.9% | 99.7% | 110/120 | 1.4% | 99.2% | 118/120 |
| Kuka iiwa 14 | 59.2% | 94.2% | 5/120 | 49.7% | 91.4% | 15/120 |
| Rethink Sawyer | 52.5% | 99.7% | 19/120 | 36.9% | 98.1% | 37/120 |
| UR5e | 20.0% | 98.6% | 90/120 | 8.9% | 96.9% | 106/120 |

False repairs over all bodies: 527 of 1,634 against 6 of 1,631 at moderate, 745 of 1,641 against 33 of 1,631 at harsh. So Stage 2's result does not carry over to sensors with these errors without the check.
Part of the gain may come from refitting the classifier and normal ranges on episodes with these errors; the test does not separate the two. On G1 with arms in use, the check made no difference at moderate.

## The weakness: fast joint drift on arms
False repairs in 18 normal runs of 10 minutes per arm (legged bodies: none at any level in the test):

| Arm | No added errors | Moderate | Harsh |
|---|---|---|---|
| Franka Panda | 0 | 0 | 15 |
| WidowX 250 | 0 | 0 | 13 |
| SO-ARM100 | 0 | 0 | 12 |
| Kuka iiwa 14 | 0 | 0 | 10 |
| Rethink Sawyer | 1 | 1 | 9 |
| UR5e | 0 | 0 | 14 |

At harsh, each joint drifts by up to 0.01 rad over the 10 minutes. The check measures errors once and never again, so a growing drift eventually looks like a fault.
The first of these requests came at 165 s, and half had come by 380 s. The drift size is our own choice, with no published source, and drift here never stops.
At the moderate level (0.002 rad over 10 minutes) this did not appear. **Hours of drift were not tested, at any level.**

## Which error does the damage (training seeds, after the test, no bar)
One harsh error at a time, five runs per change type, ten normal and six long runs on each body. Each cell: body faults caught, false repairs on world and normal runs, false repairs in long runs.

| Error | Legged | Arms |
|---|---|---|
| None | 117/120, 0/153, 0/36 | 170/180, 1/120, 0/36 |
| Joint offset | 117/120, 0/153, 0/36 | 170/180, 1/120, 0/36 |
| Joint drift | 117/120, 0/153, 0/36 | 164/180, 8/120, 20/36 |
| IMU offsets | 117/120, 0/153, 0/36 | not used |
| Delay | 117/120, 0/153, 0/36 | 168/180, 1/120, 0/36 |
| Extra IMU delay | 117/120, 0/153, 0/36 | not used |
| Jitter | 117/120, 0/153, 0/36 | 170/180, 1/120, 0/36 |
| All together | 117/120, 0/153, 1/36 | 165/180, 7/120, 21/36 |
| All together, servo also believes the offset (wrong check, see below) | 106/120, 17/158, 4/36 | 25/180, 120/120, 36/36 |

**Drift alone explains the arms' long-run false repairs:** 20 of 36 with drift only, 21 of 36 with every error together, and none with no added errors, offset, delay or jitter. The one legged false repair in a long run was on Go1, with every error together.

### If the servo uses the same wrong sensor
Everywhere else in this rung only the reading was wrong and the joint servo knew the true angle. On many real robots the servo uses the same sensor. This was checked on training seeds at the harsh level, with no bar.

**The first check was wrong, and so was the conclusion that all arms fail.** It did not simulate a servo with a wrong sensor. It took ordinary runs and added the offset to the recorded commands. That also changed the command of joints
that never move, which no longer looked like the arm's normal program. With those still joints left alone, the failure goes away.

The proper check drives the arm with a servo that reads the wrong sensor, offset and drift included, and gives it its usual commands. Same runs, Rung 25's method unchanged. Accuracy, with false repairs on world and normal runs in brackets:

| Arm | First check (wrong) | Same, still joints left alone | Servo really shares the sensor | False repairs in 6 long runs |
|---|---|---|---|---|
| Franka Panda | 10.0% (20/20) | 91.7% (1/20) | **95.0% (0/20)** | 0 |
| WidowX 250 | 8.3% (20/20) | 85.0% (4/20) | **93.3% (0/20)** | 0 |
| SO-ARM100 | 5.0% (20/20) | 100.0% (0/20) | **100.0% (1/20)** | 2 |
| Kuka iiwa 14 | 6.7% (20/20) | 88.3% (0/20) | **91.7% (0/20)** | 0 |
| Rethink Sawyer | 5.0% (20/20) | 100.0% (1/20) | **93.3% (2/20)** | 1 |
| UR5e | 6.7% (20/20) | 93.3% (1/20) | **91.7% (3/20)** | 0 |

- **With a sensor really shared with the servo, the arms work:** 165 of 180 body faults caught, 6 of 120 false repairs, and 3 false repairs in 36 long runs (21 of 36 when only the reading drifts).
- **What the first check did show:** if a joint that never moves is told to hold a slightly different angle than in training, the method fails. Dividing by a near-zero input spread is one part of that. An arm given a new program would need new training or a fix.
- Small samples. The proper check was run on the six arms only; on legged robots a shared sensor has not been properly simulated.

*Corrected twice on 2026-12-28. The first version said all arms and G1 with arms in use fail when the servo believes the wrong angle. The second said G1's failure was a scaling bug but the arms still fail. Both rested on the wrong check
(`extra25.py`, `servo_check.py`). The proper one is `rung26_shared_sensor_drift/draft_checks/recheck.py`.*

## A fault already there at start-up (no bar)
20 runs per body with a weak joint or leg from the first step. Caught means a request within 120 s.

| Body | No added errors | Moderate | Harsh |
|---|---|---|---|
| Unitree G1 | 20/20 | 20/20 | 20/20 |
| G1, arms in use | 3/3 | 3/3 | 3/3 |
| Unitree H1 | 19/19 | 19/19 | 18/19 |
| Unitree Go1 | 20/20 | 20/20 | 20/20 |
| ANYmal C | 20/20 | 20/20 | 20/20 |
| Brax Ant | 20/20 | 20/20 | 20/20 |
| Franka Panda | 20/20 | 20/20 | 20/20 |
| WidowX 250 | 8/20 | 7/20 | 6/20 |
| SO-ARM100 | 20/20 | 20/20 | 20/20 |
| Kuka iiwa 14 | 19/20 | 19/20 | 17/20 |
| Rethink Sawyer | 20/20 | 20/20 | 20/20 |
| UR5e | 19/20 | 19/20 | 20/20 |

At moderate, 207 of 222 counted runs were caught. I had forecast the opposite in the draft. The self-model comes from a healthy robot, so most weak joints still look wrong after the start-up correction. **WidowX is the exception** (7 of 20).
On G1 with arms in use, 17 of 20 runs ended too early to count. Milder faults present at start-up were not tested.

## How well the robots measured their own sensors
Middle value over runs. Offsets are the typical size per joint in thousandths of a radian, before and after the check. The truth was used only for this table.

| Body | Joint offset, moderate | Joint offset, harsh | Delay error, harsh, ms (95% of runs within) |
|---|---|---|---|
| Unitree G1 | 5.7 to 1.0 | 11.5 to 1.0 | 1.5 (3.8) |
| G1, arms in use | 5.8 to 1.0 | 11.6 to 1.0 | 1.3 (2.7) |
| Unitree H1 | 5.8 to 0.5 | 11.5 to 0.6 | 1.1 (3.1) |
| Unitree Go1 | 5.7 to 2.0 | 11.5 to 2.0 | 1.6 (4.3) |
| ANYmal C | 5.8 to 1.8 | 11.4 to 1.9 | 0.4 (1.0) |
| Brax Ant | 5.7 to 4.3 | 11.7 to 5.4 | 0.7 (2.2) |
| Franka Panda | 5.7 to 0.3 | 11.3 to 0.3 | 1.8 (5.5) |
| WidowX 250 | 5.7 to 0.4 | 11.3 to 0.4 | 1.8 (5.9) |
| SO-ARM100 | 5.9 to 0.4 | 11.5 to 0.4 | 1.1 (3.5) |
| Kuka iiwa 14 | 5.8 to 0.4 | 11.5 to 0.5 | 1.7 (5.0) |
| Rethink Sawyer | 5.6 to 0.4 | 11.5 to 0.4 | 1.9 (6.0) |
| UR5e | 5.8 to 0.4 | 11.4 to 0.4 | 1.9 (6.6) |

## By change type (repair requests / counted runs)
For body faults high is good. For everything else low is good. "(+1)" means a request before the change, which is wrong for every type.

**Legged, grounded**

| Body | Weak | Damped | Slow weak | Slow damped | Patch | Floor | Push | One foot | Normal | Long normal |
|---|---|---|---|---|---|---|---|---|---|---|
| Unitree G1 | 30/30 | 30/30 | 30/30 | 30/30 | 0/22 | 0/17 | 0/30 | 0/24 | 0/60 | 0/18 |
| G1, arms in use | 11/30 | 30/30 | 30/30 | 30/30 | 0/3 | 0/0 | 0/27 | 0/6 | 0/60 | 0/18 |
| Unitree H1 | 30/30 | 19/30 | 30/30 | 30/30 | 0/16 | 0/6 | 0/19 | 0/30 | 0/60 | 0/18 |
| Unitree Go1 | 30/30 | 30/30 | 30/30 | 30/30 | 0/30 | 0/30 | 0/30 | 0/30 | 0/60 | 0/18 |
| ANYmal C | 30/30 | 30/30 | 30/30 | 30/30 | 0/30 | 0/30 | 0/30 | 0/30 | 0/60 | 0/18 |
| Brax Ant | 28/28 | 29/29 | 30/30 | 27/27 | 0/28 | 0/29 | 0/28 | 0/26 | 0/60 | 0/17 |

**Legged, moderate**

| Body | Weak | Damped | Slow weak | Slow damped | Patch | Floor | Push | One foot | Normal | Long normal |
|---|---|---|---|---|---|---|---|---|---|---|
| Unitree G1 | 30/30 | 30/30 | 30/30 | 30/30 | 0/22 | 0/17 | 0/30 | 0/24 | 0/60 | 0/18 |
| G1, arms in use | 11/30 | 30/30 | 30/30 | 30/30 | 0/3 | 0/0 | 0/27 | 0/6 | 0/60 | 0/18 |
| Unitree H1 | 30/30 | 19/30 | 30/30 | 30/30 | 0/16 | 0/6 | 0/19 | 0/30 | 0/60 | 0/18 |
| Unitree Go1 | 30/30 | 30/30 | 30/30 | 30/30 | 0/30 | 0/30 | 0/30 | 0/30 | 0/60 | 0/18 |
| ANYmal C | 30/30 | 30/30 | 30/30 | 30/30 | 0/30 | 0/30 | 0/30 | 0/30 | 0/60 | 0/18 |
| Brax Ant | 28/28 | 29/29 | 30/30 | 27/27 | 0/28 | 0/29 | 0/28 | 0/26 | 0/60 | 0/17 |

**Legged, harsh**

| Body | Weak | Damped | Slow weak | Slow damped | Patch | Floor | Push | One foot | Normal | Long normal |
|---|---|---|---|---|---|---|---|---|---|---|
| Unitree G1 | 30/30 | 30/30 | 30/30 | 30/30 | 0/22 | 0/17 | 0/30 | 0/24 | 0/60 | 0/18 |
| G1, arms in use | 11/30 | 30/30 | 30/30 | 30/30 | 0/3 | 0/0 | 0/27 | 0/6 | 0/60 | 0/18 |
| Unitree H1 | 30/30 | 20/30 | 30/30 | 30/30 | 0/16 | 0/6 | 0/19 | 0/30 | 0/60 | 0/18 |
| Unitree Go1 | 30/30 | 30/30 | 30/30 | 30/30 | 0/30 | 0/30 | 0/30 | 0/30 | 0/60 | 0/18 |
| ANYmal C | 30/30 | 30/30 | 30/30 | 30/30 | 0/30 | 0/30 | 0/30 | 0/30 | 0/60 | 0/18 |
| Brax Ant | 28/28 | 29/29 | 30/30 | 27/27 | 0/28 | 0/29 | 0/28 | 0/26 | 0/60 | 0/17 |

**Arms, grounded**

| Body | Weak | Damped | Friction | Slow weak | Slow damped | Slow friction | Push | Firm obstacle | Load* | Normal | Long normal |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Franka Panda | 30/30 | 30/30 | 30/30 | 30/30 | 29/30 | 30/30 | 0/30 | 1/30 | 0/30 | 1/60 | 0/18 |
| WidowX 250 | 22/30 | 27/30 | 27/30 | 20/30 | 30/30 | 29/30 | 0/30 | 0/30 | 0/30 | 0/60 | 0/18 |
| SO-ARM100 | 29/30 | 30/30 | 30/30 | 29/30 | 30/30 | 30/30 | 0/30 | 0/30 | 0/30 | 0/60 | 0/18 |
| Kuka iiwa 14 | 30/30 | 29/30 | 21/30 | 29/30 | 28/30 | 21/30 | 0/30 | 0/30 | 0/30 | 0/60 | 0/18 |
| Rethink Sawyer | 30/30 | 30/30 | 30/30 | 30/30 | 30/30 | 30/30 | 0/30 | 0/30 | 2/30 (+2) | 0/60 | 1/18 |
| UR5e | 30/30 | 29/30 | 29/30 (+1) | 30/30 | 30/30 | 30/30 | 0/30 (+1) | 0/30 | 0/30 | 2/60 | 0/18 |

**Arms, moderate**

| Body | Weak | Damped | Friction | Slow weak | Slow damped | Slow friction | Push | Firm obstacle | Load* | Normal | Long normal |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Franka Panda | 30/30 | 30/30 | 30/30 | 30/30 | 29/30 | 30/30 | 1/30 | 1/30 | 0/30 | 1/60 | 0/18 |
| WidowX 250 | 23/30 | 27/30 | 27/30 | 19/30 | 30/30 | 29/30 | 0/30 | 0/30 | 0/30 | 0/60 | 0/18 |
| SO-ARM100 | 30/30 | 30/30 | 30/30 | 29/30 | 30/30 | 30/30 | 0/30 | 0/30 | 0/30 | 0/60 | 0/18 |
| Kuka iiwa 14 | 30/30 | 29/30 | 21/30 | 29/30 | 28/30 | 22/30 | 0/30 | 0/30 | 0/30 | 0/60 | 0/18 |
| Rethink Sawyer | 30/30 | 30/30 | 30/30 | 30/30 | 29/30 (+1) | 30/30 | 0/30 | 0/30 | 2/30 (+1) | 0/60 | 1/18 |
| UR5e | 30/30 | 29/30 | 29/30 (+1) | 30/30 | 30/30 | 30/30 | 0/30 (+1) | 0/30 | 0/30 | 2/60 | 0/18 |

**Arms, harsh**

| Body | Weak | Damped | Friction | Slow weak | Slow damped | Slow friction | Push | Firm obstacle | Load* | Normal | Long normal |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Franka Panda | 29/30 | 30/30 | 30/30 | 30/30 | 30/30 | 30/30 | 1/30 | 1/30 | 0/30 | 3/60 | 15/18 |
| WidowX 250 | 20/30 | 26/30 | 26/30 | 12/30 | 28/30 | 27/30 | 0/30 | 0/30 | 0/30 | 8/60 | 13/18 |
| SO-ARM100 | 30/30 | 30/30 | 30/30 | 28/30 | 29/30 | 30/30 | 0/30 | 0/30 | 0/30 | 0/60 | 12/18 |
| Kuka iiwa 14 | 30/30 | 29/30 | 19/30 | 28/30 | 26/30 | 17/30 | 0/30 | 0/30 | 1/30 | 6/60 | 10/18 |
| Rethink Sawyer | 30/30 | 28/30 | 30/30 | 30/30 | 28/30 (+1) | 30/30 | 1/30 | 0/30 | 2/30 (+1) | 9/60 | 9/18 |
| UR5e | 30/30 | 29/30 | 29/30 (+1) | 28/30 | 29/30 | 30/30 | 1/30 (+1) | 0/30 | 0/30 | 2/60 | 14/18 |

*Load is a heavier object in the gripper. It has no right answer here and does not count in the accuracy.

- **G1 with arms in use** still has thin evidence: only 36 of 120 world events counted, because it usually fell, and it caught 11 of 30 sudden weak legs. None of this depends on sensor errors.
- **H1** missed 11 of 30 sudden damped legs at moderate.
- **Weakest arms:** slow weakness on WidowX (19 of 30 at moderate, 12 of 30 at harsh) and friction on Kuka iiwa (21 of 30 sudden, 22 of 30 slow at moderate).

## Checks
- Checksums of all 62 frozen files matched before and after the test. The test ran once per body and nothing was retuned.
- A recount written separately from the scoring code (`recount.py`) gave the same counts on all 12 bodies and all three levels.
- The signal checks passed on all 12 bodies before the test: readings only, no onset, label or true error.
- Results, classifiers and normal ranges are backed up, with checksums in `results/backup_md5.txt`.
- Ran on the user's Mac. Cost: $0.

## Limits
- Simulation only. Error sizes come from training ranges in papers, one chip flyer and, for drift, our own choice.
- **The robot has to be healthy, or clearly faulty, at start-up.** The check has no factory record to compare with.
- Delay stays constant within a run, apart from jitter, and all joints share it. No dropped readings.
- **The robots' controllers and servos read clean signals.** A real one may believe the same wrong sensor. A small check on the arms with a shared sensor went well; legged robots were not checked properly.
- Drift is a straight line and long runs are 10 minutes.
- Each body has its own models. Body or world only, not which joint.

## Next
**Follow slow drift** without teaching the robot to ignore a slowly growing fault, and test properly the case where the servo uses the same wrong sensor. Both need their own pre-registration (draft in `rung26_shared_sensor_drift/`).
After that, a real arm would replace this stage's assumed offset, drift and delay with measured ones.

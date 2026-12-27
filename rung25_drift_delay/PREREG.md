# Rung 25 (Stage 3): sensor offset, drift and delay, on 12 simulated robot bodies. Pre-registration

Final, 2026-12-27, committed before any test episode was generated. **Simulation only.** Nothing here has run on hardware.

**Question.** Stages 1 and 2 used sensors whose only fault was random noise. Real sensors also read slightly wrong (offset), wander (drift) and arrive late (delay). Does the
always-on method of Stage 2 (Rung 24) still ask for a repair when the body is at fault, and otherwise stay quiet?

## Decisions (approved by the user before this was built)
1. **Error sizes:** two levels, moderate and harsh (table below).
2. **Joint offset:** only the reading is wrong. The robot's servo is not affected.
3. **Where:** the user's Mac, no cost.

## What the draft checks showed (practice seeds, small, not evidence)
Frozen Stage 2 method, nothing refit, grounded noise. Three legged bodies (G1, Go1, Ant) and three arms (Franka, WidowX, Kuka iiwa), one error at a time.
Each cell: body faults caught, then false repairs on world and normal episodes.

| Error added | Legged | Arms |
|---|---|---|
| None | 12/12, 0/12 | 18/18, 0/18 |
| Joint offset 0.01 rad | 12/12, 3/12 | **2/18**, 3/18 |
| Joint offset 0.02 rad | 10/12, 4/12 | **2/18**, 10/18 |
| Joint drift, 0.01 rad per 10 min | 12/12, 0/12 | 14/18, 0/18 |
| Gyro, accelerometer and tilt offset (both sizes) | 12/12, 0/12 | not used on arms |
| Delay 5 ms | 11/12, 3/12 | 17/18, 2/18 |
| Delay 10 ms | 6/12, **9/12** | 11/18, **10/18** |
| Delay 20 ms | 7/12, 6/12 | 6/18, **15/18** |

**1. As it stands, Stage 2's method would not survive real sensor delay.** 10 ms is enough to break it on Go1, the Ant and the arms. G1 was untouched by every error.
**2. Remembering the start-up error (re-zeroing) helps with offsets:** at 0.01 rad, arms went from 2/18 to 16/18 faults caught, with 2/18 false repairs. At 0.02 rad they reached only 10/18, with 5/18.
**3. Measuring its own delay fixes delay.** The robot tries delays from 0 to 40 ms and keeps the one that best lines its commands up with its movement over the first 20 s. A second check with
fewer episodes used this together with re-zeroing:

| Error added | Legged, as is | Legged, start-up check | Arms, as is | Arms, start-up check |
|---|---|---|---|---|
| None | 8/8, 0/8 | 7/8, 0/8 | 12/12, 0/12 | 12/12, 0/12 |
| Delay 10 ms | 5/8, 6/8 | **8/8, 0/8** | 5/12, 7/12 | **12/12, 0/12** |
| Delay 20 ms | 5/8, 4/8 | **8/8, 0/8** | 4/12, 10/12 | **12/12, 0/12** |
| Everything at once (0.01 rad offset, drift, small IMU offset, 10 ms) | 6/8, 5/8 | **8/8, 0/8** | 2/12, 2/12 | **7/12, 2/12** |

Arms with everything at once were the open problem: an offset also confuses the delay measurement. The start-up check below was built for that.

## Error levels
Each run draws its own values, evenly between zero and the maximum, with random signs and directions. All are added on top of grounded noise.

| | Moderate, up to | Harsh, up to | Basis |
|---|---|---|---|
| Joint offset, per joint | 0.01 rad | 0.02 rad | Range used to prepare humanoid policies for real robots: [0.01](https://arxiv.org/pdf/2611.41643), [0.02](https://arxiv.org/pdf/2611.26293) |
| Joint drift over 10 min, per joint | 0.002 rad | 0.01 rad | **No source.** Our own choice |
| Gyro offset | 0.005 rad/s | 0.0175 rad/s | [Humanoid training range](https://arxiv.org/pdf/2504.00614); [chip maker's lifetime limit](https://www.bosch-sensortec.com/media/boschsensortec/downloads/product_flyer/bst-bmi088-fl000.pdf), 1 degree/s |
| Accelerometer offset | 0.1 m/s2 | 0.3 m/s2 | Same two sources (the chip's limit is 30 mg) |
| Tilt offset | 0.01 | 0.03 | The tilt that accelerometer offset would cause |
| Delay, all sensors | 10 ms | 20 ms | Go1: [about 3 ms measured, 3 to 13 ms used in training](https://arxiv.org/pdf/2501.09905). A newly built humanoid: [13 to 14 ms measured from command to movement](https://arxiv.org/pdf/2612.03747) |
| Extra delay of the body sensor (IMU), legged only | 5 ms | 20 ms | The same humanoid trained with 0 or 20 ms on turn rate and 0, 20 or 40 ms on tilt |
| Delay jitter, step to step (standard deviation) | 1 ms | 2 ms | [About 1 ms on a real robot dog](https://arxiv.org/pdf/2109.14549) |

Every linked source was opened and the figure found in it. The draft also cited warm-up scatter on industrial arms; that could not be confirmed in the source, so it was removed. The offset and IMU delay ranges
are what researchers chose to add in simulation, **not measurements**. The IMU chip is a common one; we do not know which chip these robots use.

## What changes from Stage 2
1. **Start-up check, 20 s instead of 10 s.** The robot is assumed healthy. It works out its joint offsets and its sensor delays, from its commands and readings only, and corrects for them from then on.
2. **Offset and delay are worked out together,** because one confuses the other. Details are in the next section.
3. **It never re-zeroes later.** Doing so would slowly teach it that a growing fault is normal.
4. **Classifier, cutoff and normal ranges are refit** on training episodes with these errors at both levels, and without them. One set for all levels: the robot is not told which applies.

Unchanged and frozen: bodies, walking policies, arm task, faults, obstacles, self-models, velocity estimators, inverse models, the three-in-a-row rule, scoring, time limits. The onset stays
hidden, at 30 to 90 s. The controllers still read clean state, so they are not disturbed by these errors.

## The start-up check, as frozen (`startup` in `core25.py`)
It uses the frozen self-model on the first 20 s, ignoring the first second. Three rounds of:
1. **Offsets:** move each joint's offset by the average gap between the model's position forecast and the reading, three times.
2. **Delay:** try -5 to 35 ms in 5 ms steps, keep the one where the joint position error varies least around its average, and refine between steps. Never below zero.
3. **IMU delay, legged only:** the same with -5 to 30 ms, on the turn-rate and tilt errors.

Then two last offset updates. From there on, offsets are subtracted, commands are shifted to line up with the readings, and the average start-up error of every channel is subtracted. Nothing is updated later.
It was developed on 6 bodies (3 practice runs each). The only change after looking was the "never below zero" limit. Then it was used unchanged on all 12.

**Refit:** normal ranges on 40 normal training runs per body. Classifier and cutoff on 40 normal runs and 20 per change type, all at three levels, with Stage 2's procedure.

## Rehearsal (training seeds, not evidence)
10 per change type and 20 normal runs per body. The stop rule asked for 80% at moderate on at least 9 bodies: **12 of 12 reached it.**

| Body | No added errors | Moderate | Harsh | False repairs, moderate | False repairs, harsh | Stage 2 method, moderate |
|---|---|---|---|---|---|---|
| G1 | 100.0% | 100.0% | 100.0% | 0/55 | 0/55 | 95.9% |
| G1, arms in use | 86.2% | 86.2% | 86.2% | 1/33 | 1/33 | 90.0% |
| H1 | 93.8% | 93.8% | 93.8% | 0/46 | 0/46 | 87.4% |
| Go1 | 100.0% | 100.0% | 100.0% | 0/60 | 0/60 | 27.5% |
| ANYmal C | 100.0% | 100.0% | 100.0% | 0/60 | 0/60 | 65.0% |
| Ant | 100.0% | 100.0% | 100.0% | 0/53 | 0/53 | 74.6% |
| Franka | 99.2% | 99.2% | 99.2% | 0/40 | 0/40 | 53.3% |
| WidowX | 97.5% | 98.3% | 88.3% | 0/40 | 4/40 | 46.7% |
| SO-100 | 100.0% | 100.0% | 97.5% | 0/40 | 1/40 | 16.7% |
| Kuka iiwa | 92.5% | 92.5% | 93.3% | 0/40 | 3/40 | 56.7% |
| Sawyer | 98.3% | 98.3% | 97.5% | 0/40 | 3/40 | 55.8% |
| UR5e | 100.0% | 100.0% | 98.3% | 0/40 | 0/40 | 19.2% |

**G1 with arms in use is the weak body** (86.2%). It loses balance after most sudden weak legs, so there is often too little time for three verdicts, and few of its world events count (13).
Its score does not change with the errors, and there the Stage 2 method did slightly better (90.0%, on the same few episodes).

A weak joint already present at start-up was still caught in every counted run on 11 bodies (5 each, but only 1 counted on G1 with arms in use) and in 3 of 5 on WidowX. This contradicts the draft's expectation.

**Signal checks:** passed on all 12 bodies. The method called alone, with readings only, gave bit-identical features, and refused every hidden signal, including the true offset, delay and drift.

## Episodes
Per body, new seeds. Every episode is read at three levels: **grounded** (Stage 2's, no new errors), **moderate** and **harsh**.
- 30 per change type and 60 normal runs, as in Stage 2.
- 18 long normal runs of 10 minutes: 3 hours per body, 36 in all.
- **No bar:** 20 runs with a **weak joint or leg that is already there at start-up**. The start-up check may learn it as normal. This measures how badly. Caught means a request within the first 120 s.

**Seeds.** Test: 7,000,000 and up, never used. Training and rehearsal: 4,500,000 to 4,799,999. The draft checks used Rung 24's smoke-test range.

## Hypotheses
- **H1:** moderate accuracy at least 90% on at least 10 of 12 bodies, and none under 80%.
- **H2:** moderate false repairs at most 5% on at least 10 of 12 bodies.
- **H3:** harsh accuracy at least 80% on at least 9 of 12 bodies.
- **H4:** at most 3 false repairs in the 36 long normal hours at moderate, all bodies together. If falls shorten the runs: 1 per 12 hours run, rounded down.
- **H5, no harm done:** without the new errors, grounded accuracy is still at least 90% on at least 10 of 12 bodies, and none under 80%.

Each passes or fails on its own. Point estimates decide; 95% intervals are reported.

**Forecast, after rehearsal.** H1, H2, H3 and H5 are likely to pass, but the "none under 80%" part of H1 and H5 is at risk on G1 with arms in use. H4 is the least certain: long runs were not rehearsed beyond a
single 10-minute Franka run, used to check the code. That run was quiet at moderate and gave one false repair at harsh.

## Also reported, no bar
- The frozen Stage 2 method, without the start-up check, on the same episodes: what the check is worth.
- One error at a time at the harsh level, on training seeds, after the test: which one does the damage.
- True against measured delay and offset. The truth is used only for this table.
- The version where the servo also believes the wrong joint reading, on Franka and Go1, on training seeds, after the test.

## Order and rules
1. `results/frozen_md5.txt` lists the code, models, normal ranges and classifiers. `test_lane.sh` refuses to run if any of them changed.
2. This file is committed and pushed first. Then the test runs once per body. Nothing is retuned on test seeds.
3. `report25.py` prints the verdicts and was written before the test.

## Limits known in advance
- Simulation only. The error sizes are borrowed from papers and a chip flyer, not measured on these robots.
- Delays stay the same through a run apart from jitter, and all joints share one. Dropped or out-of-order readings are not simulated.
- Drift runs in a straight line. Real drift follows temperature.
- **A robot must be healthy when it starts.** On a real robot, the offsets and delay could be stored from the factory and compared at each start. That is not tested here.
- Long runs are 10 minutes. Hours of drift are not tested.
- Each body has its own models. Body or world only, not which joint.

# Rung 23 (Stage 1): body or world, on 12 simulated robot bodies. Results

> **For investors.** In simulation, one method told a fault in the robot's own body from an outside event on 12 different robots:
> three humanoid set-ups (Unitree G1, the same robot carrying with its arms, and H1), two robot dogs, a research "ant", and six
> industrial and hobby arms. With realistic sensor noise (the "grounded" profile) accuracy was between 92.5% and 100% on every body, and it
> wrongly blamed the robot in 11 of 1,800 cases (0.6%). With much heavier noise (the "stress" profile) accuracy was between 86.1% and 100%. It used only signals
> a real robot has: joint encoders, its own commands and an inertial sensor. The method was told *when* something changed; it had to
> work out *what kind* of change it was. Each robot had its own trained copy. Nothing here has run on hardware.

**Simulation only.** Pre-registered in `PREREG.md`, committed as cbb45a7 before any test episode. Known onset time. This tests part 2 (body or world) only.

## Verdict
| Hypothesis | Result | Needed | |
|---|---|---|---|
| **H1** grounded accuracy at least 90%, none under 80% | 12 of 12 bodies; lowest 92.5% | 10 of 12 | **PASS** |
| **H2** grounded false repairs at most 5% | 11 of 12 bodies; SO-ARM100 missed at 5.8% | 10 of 12 | **PASS** |
| **H3** stress accuracy at least 80% | 12 of 12 bodies; lowest 86.1% | 9 of 12 | **PASS** |

No body was dropped. Accuracy is the average of (body faults called body) and (world events not called body), as pre-registered.

| Body | Grounded accuracy (95% CI) | Grounded false repairs | Stress accuracy (95% CI) | Stress false repairs |
|---|---|---|---|---|
| Unitree G1 | **100.0%** (100.0 to 100.0) | 0/180 (0.0%) | **100.0%** (100.0 to 100.0) | 0/180 (0.0%) |
| G1, arms in use | **92.5%** (89.2 to 95.4) | 0/180 (0.0%) | **92.5%** (89.2 to 95.4) | 0/180 (0.0%) |
| Unitree H1 | **93.8%** (90.8 to 96.7) | 0/180 (0.0%) | **93.8%** (90.8 to 96.7) | 0/180 (0.0%) |
| Unitree Go1 | **100.0%** (100.0 to 100.0) | 0/180 (0.0%) | **100.0%** (100.0 to 100.0) | 0/180 (0.0%) |
| ANYmal C | **99.6%** (98.8 to 100.0) | 1/180 (0.6%) | **99.6%** (98.8 to 100.0) | 1/180 (0.6%) |
| Brax Ant | **99.6%** (98.8 to 100.0) | 0/180 (0.0%) | **99.2%** (97.9 to 100.0) | 0/180 (0.0%) |
| Franka Panda | **99.2%** (97.5 to 100.0) | 1/120 (0.8%) | **95.8%** (92.8 to 98.3) | 2/120 (1.7%) |
| WidowX 250 | **96.4%** (93.9 to 98.6) | 2/120 (1.7%) | **88.6%** (85.6 to 91.7) | 2/120 (1.7%) |
| SO-ARM100 | **93.9%** (89.4 to 97.5) | 7/120 (5.8%) | **93.6%** (89.4 to 97.2) | 5/120 (4.2%) |
| Kuka iiwa 14 | **96.9%** (95.0 to 98.6) | 0/120 (0.0%) | **86.1%** (82.5 to 89.4) | 1/120 (0.8%) |
| Rethink Sawyer | **98.6%** (97.2 to 99.7) | 0/120 (0.0%) | **97.8%** (96.1 to 99.2) | 0/120 (0.0%) |
| UR5e | **99.4%** (98.6 to 100.0) | 0/120 (0.0%) | **93.9%** (91.4 to 96.1) | 0/120 (0.0%) |

Both noise levels read the same simulated episodes, so the two halves of the table are not independent. A 100% result has an interval of
100 to 100 only because resampling cannot invent errors: with 0 errors in 120, the true rate could still be about 3%.

Over all bodies, grounded: 1,737 of 1,800 body faults called body, 10 of 1,080 world events and 1 of 720 no-change episodes called body.
Stress: 1,630 of 1,800, 9 of 1,080 and 2 of 720.

## Legs against arms
| | Mean accuracy, grounded | Mean accuracy, stress | Body faults caught, grounded | Body faults caught, stress |
|---|---|---|---|---|
| Legged (6) | 97.6% | 97.5% | 686/720 | 685/720 |
| Arms (6) | 97.4% | 92.6% | 1,051/1,080 | 945/1,080 |

**The prediction was that arms would be harder because their world events are contact at the hand. That was half right.** Under grounded
noise there is no real difference. Under stress noise arms are harder, but not for the predicted reason: they rarely mistook the world for the
body (8 of 360). They *missed* body faults, because a faulty arm joint is off by only about 0.005 to 0.02 rad
(seen on Franka and UR5e in development), the same scale as the 0.01 rad stress noise.
The predicted confusion showed up on one arm only: on SO-ARM100, 7 of 30 obstacle contacts were called body faults.

## Honest read
**What holds up.** The method is not just an alarm. A naive rule on the same data, "anything unusual for three checks in a row is a body fault",
scores between 53% and 83% grounded (exploratory, worked out after the test). On G1, Go1 and ANYmal nearly every world event was clearly visible, and only 1 of 360 was
called a body fault. Those are the strongest results here.

| Body | World events visible (grounded) | Of those, called body | Naive rule, grounded | This method, grounded | Naive, stress | This method, stress |
|---|---|---|---|---|---|---|
| Unitree G1 | 104/120 | 0 | 68.8% | 100.0% | 68.8% | 100.0% |
| G1, arms in use | 41/120 | 0 | 82.9% | 92.5% | 82.5% | 92.5% |
| Unitree H1 | 87/120 | 0 | 73.8% | 93.8% | 74.6% | 93.8% |
| Unitree Go1 | 120/120 | 0 | 55.8% | 100.0% | 55.8% | 100.0% |
| ANYmal C | 120/120 | 1 | 58.3% | 99.6% | 58.3% | 99.6% |
| Brax Ant | 62/120 | 0 | 62.9% | 99.6% | 62.9% | 99.2% |
| Franka Panda | 4/60 | 0 | 76.7% | 99.2% | 92.8% | 95.8% |
| WidowX 250 | 31/60 | 0 | 70.0% | 96.4% | 65.6% | 88.6% |
| SO-ARM100 | 57/60 | 7 | 53.3% | 93.9% | 77.2% | 93.6% |
| Kuka iiwa 14 | 32/60 | 0 | 60.6% | 96.9% | 50.0% | 86.1% |
| Rethink Sawyer | 49/60 | 0 | 73.6% | 98.6% | 72.8% | 97.8% |
| UR5e | 32/60 | 0 | 74.4% | 99.4% | 67.2% | 93.9% |

"Visible" means the fingerprint got larger than in 95% of no-change episodes.

**What is weaker than the headline.**
1. **Many world events were not visible, so staying silent was an easy point.** On arms only 205 of 360 were visible (grounded). The obstacle was
   mostly too soft: visible in 0 of 30 episodes on Franka and 2 of 30 on WidowX, iiwa and UR5e. Where it was visible most often (SO-ARM100, 27 of 30), 7 of 30 were
   misread. **Obstacle contact on arms is therefore not settled by this test.** The steady force was visible in every episode on four arms, 29 of 30 on WidowX and
   4 of 30 on Franka, and was never misread under grounded noise.
2. **Falls count as "not body".** That is right for a world event and wrong for a fault. 164 of 720 legged world events ended in a fall before three checks, 81 of
   them on G1 with arms in use. They were scored correct without a real decision. The same rule costs accuracy on faults: every one of the 18 misses on G1 with arms in use and the
   15 on H1 is a robot that fell too soon. Among episodes with at least three checks, both score 100% grounded.
3. **The decision is slow.** The rule needs at least 20 s after onset. Slow faults took about 25 to 80 s (median, grounded).
4. **The onset time was given.** Finding it is the other half of the problem, and is untested on 11 of these 12 bodies.
5. **One classifier per body.** Each was trained on simulated faults of the same kinds and sizes it was tested on.

## Per change type: repair requests
Body columns should be full; world, load and no-change columns should be zero.


**Legged, grounded noise**

| Body | Weak | Damped | Slow weak | Slow damped | Patch | Floor | Push | One foot | No change |
|---|---|---|---|---|---|---|---|---|---|
| Unitree G1 | 30/30 | 30/30 | 30/30 | 30/30 | 0/30 | 0/30 | 0/30 | 0/30 | 0/60 |
| G1, arms in use | 12/30 | 30/30 | 30/30 | 30/30 | 0/30 | 0/30 | 0/30 | 0/30 | 0/60 |
| Unitree H1 | 30/30 | 15/30 | 30/30 | 30/30 | 0/30 | 0/30 | 0/30 | 0/30 | 0/60 |
| Unitree Go1 | 30/30 | 30/30 | 30/30 | 30/30 | 0/30 | 0/30 | 0/30 | 0/30 | 0/60 |
| ANYmal C | 30/30 | 30/30 | 30/30 | 30/30 | 0/30 | 0/30 | 0/30 | 1/30 | 0/60 |
| Brax Ant | 30/30 | 30/30 | 30/30 | 29/30 | 0/30 | 0/30 | 0/30 | 0/30 | 0/60 |

**Legged, stress noise**

| Body | Weak | Damped | Slow weak | Slow damped | Patch | Floor | Push | One foot | No change |
|---|---|---|---|---|---|---|---|---|---|
| Unitree G1 | 30/30 | 30/30 | 30/30 | 30/30 | 0/30 | 0/30 | 0/30 | 0/30 | 0/60 |
| G1, arms in use | 12/30 | 30/30 | 30/30 | 30/30 | 0/30 | 0/30 | 0/30 | 0/30 | 0/60 |
| Unitree H1 | 30/30 | 15/30 | 30/30 | 30/30 | 0/30 | 0/30 | 0/30 | 0/30 | 0/60 |
| Unitree Go1 | 30/30 | 30/30 | 30/30 | 30/30 | 0/30 | 0/30 | 0/30 | 0/30 | 0/60 |
| ANYmal C | 30/30 | 30/30 | 30/30 | 30/30 | 0/30 | 0/30 | 0/30 | 1/30 | 0/60 |
| Brax Ant | 30/30 | 30/30 | 30/30 | 28/30 | 0/30 | 0/30 | 0/30 | 0/30 | 0/60 |

**Arms, grounded noise**

| Body | Weak | Damped | Friction | Slow weak | Slow damped | Slow friction | Force | Obstacle | Load | No change |
|---|---|---|---|---|---|---|---|---|---|---|
| Franka Panda | 30/30 | 30/30 | 30/30 | 30/30 | 30/30 | 30/30 | 0/30 | 1/30 | 0/30 | 0/60 |
| WidowX 250 | 30/30 | 28/30 | 27/30 | 27/30 | 30/30 | 28/30 | 0/30 | 1/30 | 0/30 | 1/60 |
| SO-ARM100 | 30/30 | 30/30 | 30/30 | 30/30 | 29/30 | 30/30 | 0/30 | 7/30 | 0/30 | 0/60 |
| Kuka iiwa 14 | 29/30 | 30/30 | 27/30 | 30/30 | 29/30 | 24/30 | 0/30 | 0/30 | 0/30 | 0/60 |
| Rethink Sawyer | 30/30 | 29/30 | 28/30 | 30/30 | 28/30 | 30/30 | 0/30 | 0/30 | 0/30 | 0/60 |
| UR5e | 29/30 | 30/30 | 30/30 | 29/30 | 30/30 | 30/30 | 0/30 | 0/30 | 0/30 | 0/60 |

**Arms, stress noise**

| Body | Weak | Damped | Friction | Slow weak | Slow damped | Slow friction | Force | Obstacle | Load | No change |
|---|---|---|---|---|---|---|---|---|---|---|
| Franka Panda | 28/30 | 28/30 | 29/30 | 28/30 | 29/30 | 29/30 | 1/30 | 1/30 | 0/30 | 0/60 |
| WidowX 250 | 23/30 | 26/30 | 23/30 | 17/30 | 29/30 | 21/30 | 0/30 | 0/30 | 0/30 | 2/60 |
| SO-ARM100 | 29/30 | 26/30 | 30/30 | 29/30 | 28/30 | 30/30 | 0/30 | 5/30 | 1/30 | 0/60 |
| Kuka iiwa 14 | 26/30 | 26/30 | 19/30 | 26/30 | 22/30 | 14/30 | 1/30 | 0/30 | 0/30 | 0/60 |
| Rethink Sawyer | 30/30 | 28/30 | 30/30 | 30/30 | 24/30 | 30/30 | 0/30 | 0/30 | 0/30 | 0/60 |
| UR5e | 27/30 | 27/30 | 25/30 | 24/30 | 26/30 | 29/30 | 0/30 | 0/30 | 0/30 | 0/60 |

Load (a heavier carried object) is reported separately and not scored: 0 of 180 called body grounded, 1 of 180 stress.

## Time from onset to the repair request
Median seconds, grounded / stress, counting misses as never. "none" means fewer than half were caught by the deadline.

| Body | Weak | Damped | Friction | Slow weak | Slow damped | Slow friction |
|---|---|---|---|---|---|---|
| Unitree G1 | 20 / 20 | 20 / 20 | - | 40 / 45 | 25 / 25 | - |
| G1, arms in use | none / none | 20 / 20 | - | 40 / 45 | 40 / 40 | - |
| Unitree H1 | 20 / 20 | none / none | - | 45 / 55 | 35 / 45 | - |
| Unitree Go1 | 20 / 20 | 20 / 20 | - | 45 / 50 | 45 / 45 | - |
| ANYmal C | 20 / 20 | 20 / 20 | - | 50 / 60 | 35 / 40 | - |
| Brax Ant | 20 / 20 | 20 / 20 | - | 55 / 72.5 | 37.5 / 47.5 | - |
| Franka Panda | 20 / 20 | 20 / 20 | 20 / 20 | 45 / 75 | 32.5 / 55 | 35 / 57.5 |
| WidowX 250 | 20 / 20 | 20 / 20 | 20 / 20 | 77.5 / 122.5 | 35 / 45 | 45 / 90 |
| SO-ARM100 | 20 / 20 | 20 / 20 | 20 / 20 | 55 / 80 | 45 / 67.5 | 52.5 / 70 |
| Kuka iiwa 14 | 20 / 20 | 20 / 20 | 20 / 40 | 55 / 80 | 52.5 / 87.5 | 80 / none |
| Rethink Sawyer | 20 / 20 | 20 / 20 | 20 / 20 | 50 / 75 | 50 / 65 | 35 / 52.5 |
| UR5e | 20 / 20 | 20 / 20 | 20 / 20 | 50 / 67.5 | 40 / 60 | 45 / 62.5 |

## Estimated body velocity (legged)
Root-mean-square error against simulator truth, in m/s: forward / sideways / vertical. The truth is used only to train the estimator on training seeds and for this table.

| Body | Normal, grounded | After a change, grounded | Normal, stress | After a change, stress | Policy falls (acceptance) | Falls, no-change test |
|---|---|---|---|---|---|---|
| Unitree G1 | 0.015 / 0.014 / 0.010 | 0.048 / 0.030 / 0.023 | 0.018 / 0.017 / 0.012 | 0.051 / 0.031 / 0.024 | 0/128 | 0/60 |
| G1, arms in use | 0.015 / 0.013 / 0.010 | 0.085 / 0.057 / 0.052 | 0.020 / 0.017 / 0.014 | 0.088 / 0.059 / 0.053 | 0/128 | 0/60 |
| Unitree H1 | 0.017 / 0.017 / 0.013 | 0.114 / 0.086 / 0.063 | 0.024 / 0.025 / 0.018 | 0.117 / 0.089 / 0.064 | 0/128 | 0/60 |
| Unitree Go1 | 0.011 / 0.009 / 0.014 | 0.021 / 0.015 / 0.022 | 0.013 / 0.011 / 0.017 | 0.022 / 0.017 / 0.024 | 0/128 | 0/60 |
| ANYmal C | 0.007 / 0.007 / 0.008 | 0.010 / 0.012 / 0.010 | 0.009 / 0.010 / 0.011 | 0.011 / 0.014 / 0.012 | 0/128 | 0/60 |
| Brax Ant | 0.081 / 0.081 / 0.070 | 0.136 / 0.133 / 0.108 | 0.090 / 0.088 / 0.084 | 0.143 / 0.138 / 0.117 | 5/128 | 5/60 |

The estimator is 1.1 to 6.7 times worse after a change than in normal walking. The classifier only ever saw the estimate.

## Exploratory: one shared classifier per body type
A single classifier for all six legged bodies scored 91.3% to 100% grounded and 92.1% to 100% stress. One for all six arms scored 93.9% to 99.7% grounded and
83.9% to 97.2% stress. That is close to the separate ones. The self-model and the normal ranges were still each body's own, so this is not transfer to a new robot.
AUROC (a ranking score, not percent correct) was 0.994 or higher on every body grounded and 0.921 or higher under stress.

## Signal rule
All features passed through one gateway that refuses anything outside encoders, commands, gyro, accelerometer and orientation. With all simulator truth replaced by NaN, features were
bit-identical on G1, Franka and ANYmal (`results/signals_*.json`). ANYmal used the final legged features. The other nine bodies run the same code but were not checked separately.

## Added later (2026-12-27): firm contact on Franka
Found while preparing Stage 2, on practice seeds. No number above changes. The test obstacle was too soft to notice on Franka (0 of 30). With one 4 times firmer this same method called it
a **body fault in 6 of 8 episodes**, and at 16 times firmer in 8 of 8. On the other five arms it was 0 to 2 of 8. **Franka's 99.2% therefore does not cover firm contact.** Rung 24 tests firm obstacles directly.
Also, "visible" compared 15 checks on arm events with 31 on normal runs. With equal numbers, 223 of 360 arm events were visible, not 205.

## Limits
- Simulation only, one simulator, and faults that are clean and simple. Damping and friction were sized to match a 30% weaker joint, so they are not independent of the method.
- Sensor noise is independent from step to step. Real sensors also have bias, drift, delay and temperature effects.
- The walking and arm controllers read clean state. Only the attribution method saw noise.
- Arms carry a weight fixed to the hand; there is no real grasping. Arm faults hit only the first four joints.
- One walking policy per robot, on flat ground, straight ahead. ANYmal and Go1 never fell, which makes them easier.

## Deviations and things decided along the way
- **Bodies:** SO-ARM100 for SO-101 (not in the pinned library) and Go1 for Go2, both allowed by the spec.
- **Pilot:** all 12 bodies were rehearsed on training seeds, not only G1 and Franka. Changes made after seeing rehearsals are listed in `PREREG.md`. The biggest for the
  score: G1 with arms in use moved from a fixed x8 damping to a matched smaller one, which raised its rehearsal from 80.0% to 92.5%. With x8 it would probably have scored near 80%.
- **Ant:** its policy needed three trainings and a steadier reward to pass acceptance (5 falls in 128).
- **Order:** both noise levels were scored in the same pass, not grounded on all bodies first.
- **Balanced accuracy** was my choice where the spec was open. Plain accuracy gives the same verdict: at least 92.5% grounded and at least 80.0% stress on every body.
- Nothing was changed after the test began, and each body was tested once.

## Cost and clean-up
Three A40 pods at $0.59/hr for a little over an hour each: about 3.4 GPU-hours and $2.00, worked out from start and stop times (RunPod's bill had not caught up). The cap was 10 GPU-hours.
All three were deleted after 139 files were copied home and matched by checksum.

## Files
`PREREG.md` | `run23.py`, `pipe23.py` (method) | `legs23.py`, `arms23.py` (robots) | `signals23.py` (signal gateway) | `report23.py` (scoring, written before the test) |
`extra23.py` (exploratory, after) | `results/` | `logs/`. Policies, estimators, self-models and classifiers are backed up with checksums in `brax_ant/g1_models_backup/rung23/`.

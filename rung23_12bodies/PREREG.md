# Rung 23 (Stage 1): body or world, on 12 simulated robot bodies. Pre-registration

Committed before any test episode was generated. **Simulation only.** Nothing here has run on hardware.

**Question.** After something changes, can the same method tell a **body fault** from a **world event** on 12 different
robots, using only signals a real robot has? The onset time is **given**. This tests part 2 only (body or world).
Detecting the change as well (parts 1 and 2 together) on 12 bodies is the next stage and is not claimed here.

## Bodies
| Type | Bodies |
|---|---|
| Legged (6) | Unitree G1, G1 with arms in use (carrying pose, arms moving), Unitree H1, Unitree Go1, ANYmal C, Brax Ant |
| Arms (6) | Franka Panda, WidowX 250, SO-ARM100, Kuka iiwa 14, Rethink Sawyer, UR5e |

Choices and substitutions, made before this file was committed:
- **SO-ARM100, not SO-101:** the pinned robot library (MuJoCo Menagerie 1b86ece) has no SO-101. The spec allows either.
- **Go1, not Go2:** the training library has a ready walking task for Go1. The spec allows either.
- **ANYmal C** has no ready walking task, so it was trained on the Go1 task with its own gains (`anymal23.py`).
- **G1 with arms in use** runs the same Rung 17 walking policy, not retrained. The arms are held out in front and moved by
  a script, and the policy is shown its arms where it expects them.

**Controllers.** Legged: Rung 17's G1 policy; H1, Go1, ANYmal and Ant trained for this run with PPO. Arms: a scripted
reach, pick and place cycle with random targets (inverse kinematics plus the arm's own position servos). The object being
carried is a weight added to the hand, not a simulated grasp. The *controllers* read clean simulator state. The
*attribution method* does not.

**Acceptance.** A walking policy is used only if it falls in at most 5% of 128 normal 60 s walks on training seeds.
| Policy | Falls in 128 walks |
|---|---|
| g1 | 0 (0.0%) |
| g1_carry | 0 (0.0%) |
| h1 | 0 (0.0%) |
| go1 | 0 (0.0%) |
| anymal | 0 (0.0%) |
| ant | 5 (3.9%) |

## Signals
Allowed: noisy joint positions, commanded joint targets (torques for the Ant), IMU gyro, accelerometer and orientation, and
anything computed from these. Joint velocity is the finite difference of noisy positions. Body velocity is **estimated**
by a small network trained on training seeds. Everything passes through one gateway (`signals23.py`) that raises an error,
and so fails the run, if anything else is read. Second check: with every simulator truth value replaced by NaN, all
features must come out bit-identical. Both checks passed on G1 and Franka in the pilot, and on ANYmal with the final legged features, before this file was committed.

| Noise (standard deviation) | Joint position | Orientation | Gyro | Accelerometer |
|---|---|---|---|---|
| **Grounded** | 0.0017 rad | 0.0016 | 0.05 rad/s | 0.3 m/s2 |
| **Stress** | 0.01 rad | 0.02 | 0.05 rad/s | 0.3 m/s2 |

The spec's "joint velocity at old 1x" (0.1 rad/s) is not added separately: the rule that velocity must be a finite
difference decides it. That gives about 0.12 rad/s of velocity noise (grounded) and 0.7 rad/s (stress) at 50 Hz, which is
harsher. Accelerometer noise had no earlier value; 0.3 is new. Noise is independent from step to step: no bias, drift or delay.

## Changes
Each lasts to the end of the episode unless said otherwise. Slow versions grow over 120 s.
- **Legged, body:** one leg weak (0.7x strength); one leg with damped joints. Each also slow.
- **Legged, world:** slippery patch (2 m square, friction 0.25x); slippery floor (0.25x everywhere); steady push (0.1x body
  weight, while inside a 2 m square); one-foot slippery strip (0.25x under one foot, same square).
- **Arms, body:** one joint weak (0.7x); damped; with added friction. Each also slow. The joint is one of the first four.
- **Arms, world:** steady force on the hand equal to the rated payload's weight, random direction; an unexpected springy
  obstacle on the path between stations (2x payload weight at 5 cm of push).
- **Arms, load:** a carried object of half the rated payload instead of a tenth. Reported separately, not scored.
- **No change:** normal operation, every body.

**Fault sizes.** Weak is fixed at 0.7x. Damping and friction are the smallest dose on a fixed grid whose fingerprint size is
within 0.3 of the weak fault's on training seeds (the closest dose otherwise). G1 keeps Rungs 17 to 22's x8 damping.

## Method (one procedure per body type; one set of weights per body)
1. **Self-model** predicts the robot's own readings 0.5 s ahead. Trained on normal training episodes only.
2. **Fingerprint** over 10 s: how much of each joint's prediction error an actuator fault would explain, how concentrated it is
   in one leg or joint, and whether it follows effort, speed or neither.
   - *Legs* add the error in estimated velocity, turning and tilt, and a per-leg inverse model (does this leg still move as
     commanded? is it weaker? is it dragging?), as in Rungs 17 to 22.
   - *Arms* add how much of the error a single outside force on the hand would explain, using the arm's known geometry.
3. **Classifier**: logistic regression, body against (world or no change), trained on clean, grounded-noise and stress-noise
   training episodes. The two groups weigh the same. One classifier serves both noise levels.
4. **Re-checking (Rung 22's rule):** classify a new 10 s window every 5 s from onset. **Three body verdicts in a row = "repair".**
   The last check starts 70 s after onset (sudden) or 150 s (slow, no change).
5. **Cutoff:** the lowest that gives at most 2% wrong repair requests on world and no-change *training* episodes, cross-validated.

No answer by the deadline, or a fall before three checks, counts as "not body": wrong for a body fault, right for a world event.

## Hypotheses
**Accuracy** = average of (body faults called body) and (world events not called body). Arms have six body types and two world
types, so a plain average would reward always saying "body". Plain accuracy is also reported. Load and no-change episodes are not in accuracy.
**False repairs** = world and no-change episodes called body, out of all of them.

- **H1:** grounded accuracy at least 90% on at least 10 of 12 bodies, and no body under 80%.
- **H2:** grounded false repairs at most 5% on at least 10 of 12 bodies.
- **H3:** stress accuracy at least 80% on at least 9 of 12 bodies.

Judged on the point estimates. 95% intervals are bootstrapped over episodes. If a body is dropped, the counts become the same
fractions of the remaining n, rounded up (10/12 n, 10/12 n, 9/12 n).

**Prediction (from the spec):** arms will be harder than legs, because their world events are contact at the hand and there are
no feet to localise against. Legged and arm results are reported separately to check this. For the record, the training-seed
rehearsals below point the other way.

**Training-seed rehearsals, seen before this file was committed** (10 episodes per change; not evidence):

| Body | Grounded accuracy | False repairs | Stress accuracy | False repairs | Damping / friction dose |
|---|---|---|---|---|---|
| g1 | 100.0% | 0.0% | 100.0% | 0.0% | x8 (fixed) |
| g1_carry | 92.5% | 0.0% | 92.5% | 0.0% | +2.0x normal |
| h1 | 95.0% | 0.0% | 95.0% | 0.0% | +0.5x normal |
| go1 | 100.0% | 0.0% | 100.0% | 0.0% | +1.0x normal |
| anymal | 100.0% | 0.0% | 100.0% | 0.0% | +2.0x normal |
| ant | 98.8% | 0.0% | 98.8% | 0.0% | +7.0x normal |
| panda | 97.5% | 2.5% | 94.2% | 5.0% | +0.5x normal / 1.2x normal load |
| wx250s | 99.2% | 0.0% | 88.3% | 2.5% | +1.0x normal / 1.2x normal load |
| so100 | 91.7% | 7.5% | 88.3% | 12.5% | +0.5x normal / 1.2x normal load |
| iiwa14 | 95.0% | 0.0% | 82.5% | 5.0% | +0.5x normal / 0.8x normal load |
| sawyer | 100.0% | 0.0% | 98.3% | 0.0% | +0.5x normal / 1.2x normal load |
| ur5e | 99.2% | 0.0% | 94.2% | 0.0% | +0.5x normal / 0.8x normal load |


### What was changed during development, on training seeds only
The spec asked for a pilot on G1 and Franka. All 12 bodies were rehearsed instead, because two wrapper mistakes (H1, Ant) only
showed up that way. Changes made after seeing rehearsals:
- **Fingerprint size** first compared regression coefficients, then the error they explain (Franka, UR5e, SO-ARM100 seen).
- **Per-leg inverse model** was added for all six legged bodies after ANYmal rehearsed at 87.5% grounded and 77.5% stress.
- **G1-carrying's damping** went from G1's fixed x8 to the matched dose used on the other bodies, after rehearsing at 80.0%. With x8 it
  fell every time before three checks. This made its test easier: 92.5% in rehearsal. Its remaining misses are weak-leg falls.
- **Ant's policy** was trained three times. Brax's standard reward (speed only) flipped it over in about 20% of walks, so the final one is paid
  for steady walking up to 1.5 m/s. The same 128 acceptance seeds were used each time.

## Size and seeds
30 episodes per change type and 60 no-change episodes per body: 300 per legged body, 360 per arm. Both noise levels read the
*same* simulated episodes, each with its own noise draw, so H1 and H3 are not independent. Test seeds start at 5,000,000 and
were never used before. All training, sizing, acceptance and rehearsal seeds lie between 3,000,000 and 3,999,999.

## Rules
- The test runs once per body. Nothing is retuned on test seeds. Models are frozen first; checksums are in `results/frozen_md5.txt`.
- A body whose policy misses acceptance within its share of the budget is dropped and recorded.
- Budget: 10 GPU-hours in total. Stop and report if reached.

## Also reported
Per change type: repairs, falls, median time to the repair request. Estimated-velocity error (legged). Policy fall rates. How many
world events were **visible** at all (fingerprint larger than 95% of no-change episodes): staying silent about an event nobody
could see is an easy point. Accuracy among episodes with at least three checks. Exploratory only: one shared classifier per type;
AUROC, never described as percent correct.

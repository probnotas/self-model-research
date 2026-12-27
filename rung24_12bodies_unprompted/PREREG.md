# Rung 24 (Stage 2): notice the change, then body or world, on 12 simulated robot bodies. Pre-registration

Committed before any test episode was generated. **Simulation only.** Nothing here has run on hardware.

**Question.** In Stage 1 (Rung 23) the method was told *when* something changed. Here it is told nothing. Running all the time, does it
ask for a repair when the robot's own body is at fault, and stay quiet in normal operation and when the outside world changed?

## Design choices
The user approved the draft of this plan, with these choices, before any training or rehearsal:
- **How it notices: always checking.** The Stage 1 classifier runs every 5 s, all the time. There is no separate change detector. Rungs 21 and 22 needed different
  detector settings for each noise level, and a robot does not know its own noise level.
- **World events that end in a fall before three checks are left out of accuracy** and reported. Stage 1 counted them as correct.
- **It runs on a Mac (CPU only).** No walking policy needs training.

## What the draft checks showed (practice seeds, small, not evidence)
**1. The frozen Stage 1 method still works without the onset time.** Six bodies, 1 or 2 episodes per change, nothing refit:

| | Body faults called body | World events called body | Normal runs called body | Single checks before onset called body |
|---|---|---|---|---|
| Grounded | 46/48 | 1/24 | 0/9 | 1/454 |
| Stress | 45/48 | 1/24 | 0/9 | 3/454 |

One miss at each noise level was the Ant falling over before its fault began, which needs a rule (see Scoring).

**2. The Stage 1 obstacle hid a real weakness.** Stage 1 reported that the obstacle on the arm's path was mostly too soft to notice. Making it firmer (8 episodes
each, grounded, onset given, Stage 1 models):

| Arm | Stage 1 stiffness: visible / called body | 4x firmer | 16x firmer |
|---|---|---|---|
| Franka Panda | 2 / 1 | 8 / **6** | 8 / **8** |
| WidowX 250 | 8 / 0 | 8 / 0 | 8 / 0 |
| SO-ARM100 | 6 / 2 | 8 / 1 | 8 / 2 |
| Kuka iiwa 14 | 0 / 0 | 1 / 0 | 3 / 0 |
| Rethink Sawyer | 2 / 0 | 7 / 0 | 8 / 0 |
| UR5e | 1 / 0 | 2 / 0 | 6 / 1 |

"Visible" here means larger than the biggest of 8 normal runs, a looser test than Stage 1's, so compare across a row and not with Stage 1's table.
**On Franka, a firm obstacle was usually called a body fault.** Stage 1's 99.2% there is right for the events it tested, but it does not cover firm contact. This is
the main thing Stage 2 has to fix or report.

## What stays and what changes
| | Stage 1 | Stage 2 |
|---|---|---|
| Bodies, walking policies, arm task, fault sizes, noise levels, allowed signals | | same |
| Self-models, velocity estimators, per-leg inverse models, normal ranges | | same, frozen |
| Onset | given, 4 to 12 s in | **not given, random, 30 to 90 s in** |
| Checks | from onset | **every 5 s from 10 s after start-up, all the time** |
| Classifier and cutoff | trained on windows after onset | **refit** on whole training episodes, including windows before and across the onset |
| Obstacle | one soft stiffness | **firm enough to notice**, trained over a range |
| Normal operation | 60 runs of about 2.5 min | the same **plus 3 hours per body** |

**Rule:** three body verdicts in a row = repair request, final. Same as Rungs 22 and 23.
**Start-up:** the robot is assumed healthy for its first 10 s. The legged method measures its own sensor noise then. No change ever starts in this period.
**Training labels:** a window counts as body once its middle is past the onset, or past half of a slow fault's growth. Windows where the fault has barely begun are not
used for training. They are still scored.
**Cutoff:** the lowest that wrongly asks for a repair in at most 2% of world and normal *training* episodes, cross-validated. One cutoff for both noise levels.

**Obstacle.** For each arm, stiffness is the smallest of 1x, 4x, 16x, 64x Stage 1's that is visible in at least 80% of training episodes. If none is, the
largest stable one is used and that arm is marked "obstacle not visible". The classifier trains on that stiffness and on a quarter of it.
"Visible" compares equal numbers of checks. Stage 1 compared 15 checks against 31 for normal runs, which slightly undercounted: 223 of 360 arm
events, not 205.

**New arm features.** Contact comes and goes at one place on the path; a faulty joint is off throughout the motion. Three features were added for all six arms:
`burst` (share of the window's excess error in its worst tenth), `calm_top` (error left in the worst joint during the calmer half) and `joints_in_burst` (how
much one joint dominates the burst). They were written before any Stage 2 rehearsal and not changed since. Legged features are unchanged.

## Episodes
Per body, new seeds, both noise levels read from the same episodes:
- 30 per change type (the same types as Stage 1) and 60 normal runs: 300 per legged body, 360 per arm.
- **Long normal operation:** 18 runs of 10 minutes, 3 hours per body, 36 hours in all.
- **Never trained on, no bar:** 20 with a milder weak joint or leg (0.8x instead of 0.7x), and on arms 20 with an obstacle twice as firm.

A repair request counts if its last window ends within 80 s of onset, or 160 s for slow faults. This is the same time limit as Stage 1.

**Seeds.** Test: 6,000,000 and up, never used. Training and rehearsal: 4,000,000 to 4,999,999. The draft checks used Stage 1's practice range.

## Scoring
**Accuracy** = average of (body faults that got a repair request in time) and (world events that did not), as in Stage 1.
- **A request before the onset is a false repair.** On a body-fault episode it is also a miss.
- **A fall before the onset, or a normal run that falls before three checks:** left out unless a repair was already requested, counted and reported. Mostly the Ant, which falls in about 4% of normal minutes.
- **A fall after a fault, before a request:** a miss.
- **A fall after a world event, before three full checks:** left out unless a repair was already requested. In Stage 1 164 of 720 such events scored a free point. Accuracy by Stage 1's rule is
  reported next to it. If a body keeps fewer than 30 world events, its accuracy is marked unreliable but still counts.

**False repairs** = world and normal episodes with a request at any time, before or after onset, out of all that count.

## Hypotheses
Bars for H1 to H3 are Stage 1's, so the two stages compare directly.
- **H1:** grounded accuracy at least 90% on at least 10 of 12 bodies, and none under 80%.
- **H2:** grounded false repairs at most 5% on at least 10 of 12 bodies.
- **H3:** stress accuracy at least 80% on at least 9 of 12 bodies.
- **H4, long normal operation, grounded:** at most 3 false repairs in the 36 hours, all bodies together. If falls shorten the runs, the limit becomes 1 per 12 hours
  actually run, rounded down.
- **H5, firm obstacle, grounded:** at most 10% called body over the arms where it is visible (18 of 180 if all six), and no arm above 20%.

Each passes or fails on its own. Judged on point estimates, with 95% intervals reported.

**Kuka iiwa** never reached the visibility bar (5 of 10 at the firmest, 64x), so by the rule above it is marked "obstacle not visible" and H5 covers the other five arms:
at most 15 of 150.

### Training-seed rehearsals, seen before this file was committed (10 episodes per change; not evidence)
| Body | Grounded accuracy | Grounded false repairs | Stress accuracy | Stress false repairs | World events counted | Obstacle stiffness | Obstacle called body, grounded |
|---|---|---|---|---|---|---|---|
| Unitree G1 | 100.0% | 0/51 | 100.0% | 0/51 | 31 | - | - |
| G1, arms in use | 87.1% | 1/32 | 91.2% | 0/32 | 12 | - | - |
| Unitree H1 | 93.8% | 0/45 | 92.5% | 0/45 | 25 | - | - |
| Unitree Go1 | 100.0% | 0/60 | 100.0% | 0/60 | 40 | - | - |
| ANYmal C | 100.0% | 0/60 | 100.0% | 0/60 | 40 | - | - |
| Brax Ant | 98.7% | 2/58 | 98.7% | 1/58 | 38 | - | - |
| Franka Panda | 100.0% | 0/40 | 96.7% | 0/40 | 20 | 4x | 0/10 |
| WidowX 250 | 98.3% | 0/40 | 90.0% | 1/40 | 20 | 16x | 0/10 |
| SO-ARM100 | 95.0% | 2/40 | 95.0% | 1/40 | 20 | 1x | 0/10 |
| Kuka iiwa 14 | 97.5% | 0/40 | 83.3% | 2/40 | 20 | 64x, not visible | 0/10 |
| Rethink Sawyer | 100.0% | 0/40 | 97.5% | 1/40 | 20 | 4x | 0/10 |
| UR5e | 99.2% | 0/40 | 87.5% | 4/40 | 20 | 16x | 0/10 |

- **Nothing was changed after these rehearsals.** Each body was refit once and rehearsed once.
- **Franka:** the frozen Stage 1 classifier called the firmer obstacle body in 10 of 10 rehearsals. The refit one did in 0 of 10.
- **G1 with arms in use is the weak spot.** Most of its world events end in a fall, so about 36 will count in the test, and its weak leg usually falls before three checks.

**Forecast, after rehearsal.** H1 is likely to pass on 11 bodies, with G1 with arms in use expected to miss 90%. H2 is likely, with SO-ARM100 a coin flip. H3 is likely, with Kuka iiwa close to
the bar. H4 is likely. H5 is now likely too, but rests on 10 episodes per arm.

## Also reported, no bar
- **Did it notice the world?** Share of world events where the fingerprint left the normal range three checks in a row. Staying quiet about an event it never saw is not
  the same as judging it. This only measures noticing; it does not feed the repair decision.
- Median time from onset to request, per change type. The rule needs three checks, so sudden faults should take roughly 15 to 20 s.
- The frozen Stage 1 classifier on the same episodes, to show what refitting changed.
- The naive rule "anything unusual is a body fault". Load on arms. The two never-trained types. False repairs per hour at stress noise.

## Order and rules
1. A dated note about the Franka obstacle is added to Rung 23's `RESULTS.md`. No Stage 1 number changes.
2. **Signal checks, done on all 12 bodies.** The method's function receives only sensor readings, the noise seed and the noise level to simulate: no onset, no label, no truth.
   Features came out bit-identical when it was called that way, and 10 of 10 forbidden reads (including the onset) were refused.
3. This file, the scoring code (`score24.py`, `report24.py`) and the model checksums (`results/frozen_md5.txt`) are pushed before the test. The test runs once per body.
4. Nothing is retuned on test seeds. Deviations go in `RESULTS.md`.

## Limits known in advance
- Simulation only, one simulator, clean single faults of kinds seen in training. One change per episode.
- Noise is independent from step to step: no bias, drift or delay. Real sensors drift, which matters more for a method that runs all day.
- A robot that is already faulty at start-up is not tested.
- Each body has its own models. This is not transfer to a new robot.
- 36 hours is short next to a working robot's life. Zero false repairs in 36 hours would still allow about 1 every 12 hours.
- The controllers read clean simulator state. Only the attribution method sees noise.
- Body or world only, not which leg or joint.

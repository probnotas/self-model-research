# Rung 24 (Stage 2): notice the change, then body or world, on 12 simulated robot bodies. Results

> **For investors.** In simulation, 12 different robots kept checking themselves while they worked: three humanoid set-ups, two robot dogs, a research "ant" and six robot arms. Nobody
> told them when anything went wrong. When a joint or leg was faulty, the method asked for a repair; when the trouble came from outside (a slippery floor, a push, a firm
> obstacle), it stayed quiet. With realistic sensor noise (the "grounded" profile) accuracy was 92.9% to 100% on every robot, and it wrongly asked for a repair in 6 of 1,634
> cases (0.4%). In 35.7 hours of long normal operation it raised no false repair. With much heavier noise (the "stress" profile) accuracy was 85.6% to 100%, with 4 false repairs in those
> hours. It used only signals a real robot has. Each robot had its own trained copy. Nothing here has run on hardware.

**Simulation only.** Pre-registered in `PREREG.md`, commit fda850a, pushed before any test episode. The method was never given the onset time.

## Verdict: all five pass
| Hypothesis | Result | Needed | |
|---|---|---|---|
| **H1** grounded accuracy at least 90%, none under 80% | 12 of 12 bodies; lowest 92.9% | 10 of 12 | **PASS** |
| **H2** grounded false repairs at most 5% | 12 of 12 bodies; highest 1.7% | 10 of 12 | **PASS** |
| **H3** stress accuracy at least 80% | 12 of 12 bodies; lowest 85.6% | 9 of 12 | **PASS** |
| **H4** long normal operation, grounded | 0 false repairs in 35.7 hours | at most 2 | **PASS** |
| **H5** firm obstacle called body, grounded | 2 of 150; at most 1 of 30 on any arm | at most 15 of 150, 20% per arm | **PASS** |

H4's limit is 2 and not 3 because two Ant runs ended in a fall, leaving under 36 hours. One of H5's two came before the obstacle appeared, so it was a false repair but not a mistake about contact.

| Body | Grounded accuracy (95% CI) | Grounded false repairs | Stress accuracy (95% CI) | Stress false repairs | World events counted |
|---|---|---|---|---|---|
| Unitree G1 | **100.0%** (100.0 to 100.0) | 0/161 | **100.0%** (100.0 to 100.0) | 0/161 | 101 of 120 |
| G1, arms in use | **92.9%** (89.6 to 95.8) | 0/98 | **92.9%** (89.6 to 95.8) | 0/98 | 38 of 120 |
| Unitree H1 | **96.6%** (94.1 to 98.7) | 0/131 | **95.9%** (93.1 to 98.3) | 1/131 | 71 of 120 |
| Unitree Go1 | **100.0%** (100.0 to 100.0) | 0/179 | **100.0%** (100.0 to 100.0) | 0/179 | 119 of 120 |
| ANYmal C | **100.0%** (100.0 to 100.0) | 0/180 | **100.0%** (100.0 to 100.0) | 0/180 | 120 of 120 |
| Brax Ant | **99.5%** (98.6 to 100.0) | 1/165 | **99.5%** (98.6 to 100.0) | 1/165 | 111 of 120 |
| Franka Panda | **99.7%** (99.2 to 100.0) | 0/120 | **95.6%** (92.5 to 98.1) | 3/120 | 60 of 60 |
| WidowX 250 | **98.1%** (96.7 to 99.4) | 2/120 | **88.6%** (85.0 to 91.9) | 4/120 | 60 of 60 |
| SO-ARM100 | **98.3%** (95.8 to 100.0) | 2/120 | **95.6%** (91.9 to 98.6) | 4/120 | 60 of 60 |
| Kuka iiwa 14 | **94.4%** (92.2 to 96.7) | 0/120 | **85.6%** (81.4 to 89.2) | 4/120 | 60 of 60 |
| Rethink Sawyer | **98.6%** (96.7 to 100.0) | 1/120 | **93.6%** (89.4 to 96.9) | 7/120 | 60 of 60 |
| UR5e | **100.0%** (100.0 to 100.0) | 0/120 | **95.0%** (92.2 to 97.5) | 5/120 | 60 of 60 |

Accuracy is the average of (body faults that got a repair request in time) and (world events that did not). Both noise levels read the same episodes, so they are not independent.
A 100 to 100 interval only means there were no errors to resample: with 0 errors in 120 the true rate could still be about 3%.

Over all bodies, grounded: 1,736 of 1,791 body faults got a repair request, as did 4 of 920 world events and 2 of 714 normal runs.
Stress: 1,645 of 1,791, then 17 of 920 and 12 of 714. Some of those false repairs came before the world event even started: 1 of the 4 grounded and 7 of the 17 stress.

## Against Stage 1
| Body | Stage 1, grounded | **Stage 2, grounded** | Stage 1, stress | **Stage 2, stress** | Stage 1 classifier on these episodes (grounded / stress) | "Anything unusual = body" (grounded / stress) |
|---|---|---|---|---|---|---|
| Unitree G1 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% / 100.0% | 56.9% / 56.9% |
| G1, arms in use | 92.5% | 92.9% | 92.5% | 92.9% | 92.9% / 92.9% | 52.5% / 51.2% |
| Unitree H1 | 93.8% | 96.6% | 93.8% | 95.9% | 96.6% / 96.6% | 48.8% / 49.5% |
| Unitree Go1 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% / 100.0% | 50.8% / 49.2% |
| ANYmal C | 99.6% | 100.0% | 99.6% | 100.0% | 99.6% / 99.6% | 51.7% / 51.7% |
| Brax Ant | 99.6% | 99.5% | 99.2% | 99.5% | 100.0% / 100.0% | 68.9% / 69.4% |
| Franka Panda | 99.2% | 99.7% | 95.8% | 95.6% | 80.3% / 78.3% | 56.4% / 69.2% |
| WidowX 250 | 96.4% | 98.1% | 88.6% | 88.6% | 97.2% / 83.3% | 55.8% / 59.7% |
| SO-ARM100 | 93.9% | 98.3% | 93.6% | 95.6% | 91.9% / 90.3% | 60.8% / 73.9% |
| Kuka iiwa 14 | 96.9% | 94.4% | 86.1% | 85.6% | 95.6% / 76.4% | 60.3% / 53.6% |
| Rethink Sawyer | 98.6% | 98.6% | 97.8% | 93.6% | 98.9% / 93.6% | 62.2% / 65.3% |
| UR5e | 99.4% | 100.0% | 93.9% | 95.0% | 99.7% / 85.0% | 53.1% / 54.4% |

- **Not being told the onset cost almost nothing here.** The stages used different episodes, firmer obstacles and a stricter rule for falls, so this is a comparison of results and not a paired test.
- **Refitting mattered most on Franka.** The Stage 1 classifier scored 80.3% on these episodes; the refit one 99.7%. In cross-validation on training episodes, retraining with firm obstacles did nearly
  all of that by itself (98.8%, against 99.2% with the three new contact features). On the legged robots refitting changed little.
- **On Kuka iiwa the refit classifier was slightly worse** under grounded noise (94.4% against 95.6%) and better under stress (85.6% against 76.4%).
- Mean accuracy: legged 98.2% grounded and 98.1% stress; arms 98.2% and 92.3%. As in Stage 1, arms suffer more from heavy noise.

## Honest read
1. **Firm contact on Franka is fixed, for contact like this.** 0 of 30 firm obstacles were called body, and 0 of 20 that were twice as firm as anything in training. In every case it is a ball on a spring touched for a few percent of
   the time, frictionless. A jammed gripper, a wall or a person leaning on the arm would be different.
2. **G1 with arms in use passes on thin evidence.** Only 38 of its 120 world events counted, because the other 82 ended in a fall before three checks: 28 of the 38 are pushes and none is the slippery floor. It caught
   only 13 of 30 sudden weak legs, and all 17 misses are falls. By Stage 1's rule its accuracy is the same, 92.9%.
3. **Falls hide faults.** 25 of the 55 grounded misses are robots that fell before a request (17 on G1 with arms in use, 8 on H1). Overall 152 of 720 legged world events were left out for falling too soon, and
   8 because the Ant fell before anything changed.
4. **Kuka iiwa is the weakest arm.** It caught 19 of 30 slow friction faults grounded and 11 of 30 under stress. Its obstacle never became noticeable enough at any stiffness, so H5 says nothing about it.
5. **Heavy noise brings false repairs on arms.** 27 of 720 at stress, against 5 of 720 grounded, plus 4 in the long normal runs (2 on UR5e, 1 each on SO-ARM100 and Kuka iiwa).
6. **36 hours is not a working life.** Zero in 35.7 hours still allows about one false repair every 12 hours.
7. **Staying quiet is not always judging.** Table below: under grounded noise 765 of 920 counted world events were noticed at all.

## Did it notice the world?
Episodes where the fingerprint left its normal range three checks in a row, out of those counted. This only measures noticing and did not feed the decision.

| Body | World, grounded | Normal runs, grounded | World, stress | Normal runs, stress |
|---|---|---|---|---|
| Unitree G1 | 87/101 | 0/60 | 87/101 | 0/60 |
| G1, arms in use | 31/38 | 0/60 | 32/38 | 1/60 |
| Unitree H1 | 68/71 | 3/60 | 67/71 | 5/60 |
| Unitree Go1 | 117/119 | 3/60 | 119/119 | 3/60 |
| ANYmal C | 115/120 | 1/60 | 115/120 | 1/60 |
| Brax Ant | 67/111 | 0/54 | 67/111 | 0/54 |
| Franka Panda | 51/60 | 3/60 | 27/60 | 4/60 |
| WidowX 250 | 49/60 | 7/60 | 30/60 | 4/60 |
| SO-ARM100 | 47/60 | 2/60 | 23/60 | 2/60 |
| Kuka iiwa 14 | 34/60 | 5/60 | 30/60 | 3/60 |
| Rethink Sawyer | 44/60 | 1/60 | 32/60 | 0/60 |
| UR5e | 55/60 | 1/60 | 46/60 | 7/60 |

Of the 765 noticed under grounded noise, 3 were called body.

## Per change type: repair requests
Requests out of episodes counted. "(+1)" is one more request that came *before* the change, which is a false repair and, for a fault, also a miss. * marks types never used in training, with no bar.

**Legged, grounded noise**

| Body | Weak | Damped | Slow weak | Slow damped | Milder weak* | Patch | Floor | Push | One foot | Normal | Long normal |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Unitree G1 | 30/30 | 30/30 | 30/30 | 30/30 | 20/20 | 0/24 | 0/20 | 0/30 | 0/27 | 0/60 | 0/18 |
| G1, arms in use | 13/30 | 30/30 | 30/30 | 30/30 | 20/20 | 0/1 | 0/0 | 0/28 | 0/9 | 0/60 | 0/18 |
| Unitree H1 | 30/30 | 22/30 | 30/30 | 29/29 | 20/20 | 0/19 | 0/10 | 0/12 | 0/30 | 0/60 | 0/18 |
| Unitree Go1 | 30/30 | 30/30 | 30/30 | 30/30 | 20/20 | 0/29 | 0/30 | 0/30 | 0/30 | 0/60 | 0/18 |
| ANYmal C | 30/30 | 30/30 | 30/30 | 30/30 | 20/20 | 0/30 | 0/30 | 0/30 | 0/30 | 0/60 | 0/18 |
| Brax Ant | 30/30 | 27/27 | 28/28 | 27/27 | 18/18 | 1/27 | 0/29 | 0/28 | 0/27 | 0/54 | 0/16 |

**Legged, stress noise**

| Body | Weak | Damped | Slow weak | Slow damped | Milder weak* | Patch | Floor | Push | One foot | Normal | Long normal |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Unitree G1 | 30/30 | 30/30 | 30/30 | 30/30 | 20/20 | 0/24 | 0/20 | 0/30 | 0/27 | 0/60 | 0/18 |
| G1, arms in use | 13/30 | 30/30 | 30/30 | 30/30 | 20/20 | 0/1 | 0/0 | 0/28 | 0/9 | 0/60 | 0/18 |
| Unitree H1 | 30/30 | 22/30 | 30/30 | 29/29 | 20/20 | 0/19 | 0/10 | 1/12 | 0/30 | 0/60 | 0/18 |
| Unitree Go1 | 30/30 | 30/30 | 30/30 | 30/30 | 20/20 | 0/29 | 0/30 | 0/30 | 0/30 | 0/60 | 0/18 |
| ANYmal C | 30/30 | 30/30 | 30/30 | 30/30 | 20/20 | 0/30 | 0/30 | 0/30 | 0/30 | 0/60 | 0/18 |
| Brax Ant | 30/30 | 27/27 | 28/28 | 27/27 | 18/18 | 1/27 | 0/29 | 0/28 | 0/27 | 0/54 | 0/16 |

**Arms, grounded noise**

| Body | Weak | Damped | Friction | Slow weak | Slow damped | Slow friction | Milder weak* | Force | Obstacle | 2x firmer* | Load | Normal | Long normal |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Franka Panda | 30/30 | 30/30 | 30/30 | 30/30 | 29/30 | 30/30 | 20/20 | 0/30 | 0/30 | 0/20 | 0/30 | 0/60 | 0/18 |
| WidowX 250 | 27/30 | 29/30 (+1) | 28/30 | 29/30 | 30/30 | 30/30 | 17/20 | 0/30 | 0/30 | 0/20 | 0/30 (+1) | 2/60 | 0/18 |
| SO-ARM100 | 30/30 | 30/30 | 30/30 | 30/30 | 30/30 | 30/30 | 20/20 | 1/30 | 1/30 | 2/20 | 2/30 | 0/60 | 0/18 |
| Kuka iiwa 14 | 30/30 | 29/30 | 28/30 | 30/30 | 24/30 | 19/30 | 19/20 | 0/30 | 0/30 | 0/20 | 0/30 | 0/60 | 0/18 |
| Rethink Sawyer | 29/30 | 30/30 | 30/30 | 30/30 | 29/30 | 30/30 | 20/20 | 0/30 | 0/30 (+1) | 0/20 | 0/30 | 0/60 | 0/18 |
| UR5e | 30/30 | 30/30 | 30/30 | 30/30 | 30/30 | 30/30 | 19/20 | 0/30 | 0/30 | 0/20 | 0/30 | 0/60 | 0/18 |

**Arms, stress noise**

| Body | Weak | Damped | Friction | Slow weak | Slow damped | Slow friction | Milder weak* | Force | Obstacle | 2x firmer* | Load | Normal | Long normal |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Franka Panda | 28/30 | 28/30 | 30/30 | 28/30 | 27/30 | 29/30 | 16/20 | 0/30 | 2/30 | 2/20 | 0/30 | 1/60 | 0/18 |
| WidowX 250 | 23/30 | 25/30 (+1) | 25/30 | 21/30 (+2) | 27/30 | 21/30 | 11/20 | 0/30 | 0/30 (+1) | 0/20 | 1/30 (+1) | 3/60 | 0/18 |
| SO-ARM100 | 30/30 | 30/30 | 30/30 | 29/30 (+1) | 27/30 | 30/30 | 15/20 | 2/30 | 2/30 | 1/20 | 0/30 (+2) | 0/60 | 1/18 |
| Kuka iiwa 14 | 28/30 | 25/30 (+1) | 21/30 (+1) | 24/30 | 25/30 | 11/30 | 14/20 | 1/30 | 0/30 (+1) | 0/20 | 0/30 | 2/60 | 1/18 |
| Rethink Sawyer | 30/30 | 27/30 | 30/30 | 30/30 | 25/30 | 30/30 | 18/20 | 1/30 | 0/30 (+4) | 0/20 | 0/30 | 2/60 | 0/18 |
| UR5e | 25/30 (+2) | 28/30 (+1) | 30/30 | 24/30 (+2) | 28/30 (+2) | 30/30 | 16/20 (+2) | 0/30 | 0/30 (+1) | 0/20 | 3/30 (+1) | 4/60 | 2/18 |

**Never-trained types.** Milder faults (0.8x instead of 0.7x): legged 118 of 118 at both noise levels; arms 115 of 120 grounded and 90 of 120 stress. An obstacle twice as firm: called body in 2 of 120 grounded and 3 of 120 stress. **Load** (heavier carried object, not scored): 3 of 180 grounded and 8 of 180 stress.

## Time from the change to the repair request
Median seconds, grounded / stress, counting misses as never. "none" means fewer than half were caught in time.

| Body | Weak | Damped | Friction | Slow weak | Slow damped | Slow friction |
|---|---|---|---|---|---|---|
| Unitree G1 | 14 / 15 | 14 / 15 | - | 39 / 43 | 23 / 26 | - |
| G1, arms in use | none / none | 15 / 15 | - | 42 / 42 | 36 / 40 | - |
| Unitree H1 | 15 / 15 | 16 / 17 | - | 47 / 52 | 39 / 48 | - |
| Unitree Go1 | 14 / 15 | 15 / 15 | - | 49 / 52 | 48 / 47 | - |
| ANYmal C | 15 / 15 | 15 / 15 | - | 42 / 54 | 33 / 38 | - |
| Brax Ant | 16 / 16 | 14 / 16 | - | 64 / 75 | 39 / 45 | - |
| Franka Panda | 16 / 17 | 16 / 17 | 16 / 18 | 52 / 77 | 37 / 61 | 34 / 61 |
| WidowX 250 | 19 / 21 | 18 / 18 | 17 / 21 | 63 / 95 | 33 / 48 | 40 / 90 |
| SO-ARM100 | 18 / 18 | 17 / 18 | 17 / 17 | 52 / 83 | 40 / 68 | 35 / 53 |
| Kuka iiwa 14 | 17 / 18 | 16 / 18 | 16 / 25 | 65 / 83 | 45 / 76 | 66 / none |
| Rethink Sawyer | 17 / 18 | 16 / 18 | 15 / 16 | 48 / 78 | 51 / 66 | 34 / 52 |
| UR5e | 18 / 18 | 17 / 19 | 16 / 18 | 46 / 54 | 33 / 46 | 36 / 54 |

Sudden faults are faster than Stage 1's 20 s because checks no longer start at the onset: a window that is already under way can catch the fault.

## Checks
- **Hidden onset.** The method's function takes only sensor readings, the noise seed and the noise level to simulate. On all 12 bodies its features were bit-identical when called that way, and 10 of 10 forbidden reads were refused.
- **Frozen files.** All 34 code and model checksums matched before and after the test.
- **Recount.** `extra24.py` recomputed accuracy and false repairs from the raw scores with separate code. All 24 results matched.

## Limits
- Simulation only, one simulator, clean single faults of kinds seen in training, one change per episode.
- Sensor noise is independent from step to step. **Real sensors drift, and that matters more for a method that runs all day.** This was not tested.
- The robot is assumed healthy for its first 10 s.
- Each body has its own models and classifier. This is not transfer to a new robot.
- The controllers read clean simulator state; only the attribution method saw noise.
- Body or world only, not which leg or joint.

## Deviations
None from `PREREG.md`. Partial test results were read while the test was running; nothing was changed. `extra24.py` was written after the test.

## Cost and files
Run on a Mac, CPU only: about an hour of training and rehearsal and 70 minutes of test. No pod, $0.
`core24.py` (episodes and the always-on method) | `run24.py` (steps) | `score24.py`, `report24.py` (scoring, before the test) | `extra24.py` (after) | `draft_checks/` | `results/` | `logs/`.
Classifiers and per-episode scores are backed up with checksums in `brax_ant/g1_models_backup/rung24/`.

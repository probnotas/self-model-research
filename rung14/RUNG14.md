# Rung 14: arm attribution with motor current (simulation only)

*MuJoCo 3.17 on CPU. Simulation only, never hardware. No learned model.*
Code: `rung14/arm14.py` (simulation, observer, features, tuning, held-out run), `rung14/analyze14.py` (scoring).
Model: `rung14/model/panda_arm.xml`.

The Setup and Pre-registration sections were written and committed as "rung14 prereg" before any tuning or
held-out run. The only runs before that commit were CPU smoke tests on debug seeds 149000 to 156002 (3
episodes per condition, strengths not tuned). They are used here only to describe what they showed (see
"Known issues before running"). They are not part of any result.

## Question
On a robot arm, can motor current plus joint sensing tell body faults from world events? The test: are the
unexplained joint torques consistent with a single force at the hand?

## Setup

### Robot and controller
- **Robot:** Franka Panda from mujoco_menagerie (`franka_emika_panda/panda.xml`, commit 526cc497,
  Apache-2.0).
  - Kinematics and link inertials are copied unchanged.
  - Meshes and geoms are removed; there is no contact simulation.
  - The fingers are rigid, and their 2 x 0.015 kg is added to the hand.
  - Joint damping is set to 0, because friction is added in code. Armature 0.1 is kept, and it is in the
    nominal model too.
  - Joint limits are not enforced in simulation; the IK clamps waypoints 0.05 rad inside the limits.
  - Timestep 1 ms, implicitfast integrator.
- **Torque control:** a computed-torque controller using the NOMINAL model:
  `tau = M(q)(qdd_d + Kp e + Kd e_dot) + C(q, qd) qd + g(q)`.
  - Gains: Kp = 400, Kd = 40.
  - Output is clipped at the rated peak torques: 87 Nm on joints 1 to 4, 12 Nm on joints 5 to 7.
- **Task:** pick and place.
  - Per seed, the box position is x ~ U(0.40, 0.60), y ~ U(-0.35, -0.10), and the place position is
    x ~ U(0.40, 0.60), y ~ U(0.10, 0.35).
  - The grasp and place height is z = 0.10 m, and the approach height is z = 0.30 m.
  - The hand points straight down. Waypoints come from damped least-squares IK.
  - Segments are quintic in joint space. Schedule (s):

    | time (s) | segment |
    |---|---|
    | 0 to 1.0 | home to above the box |
    | 1.0 to 1.6 | descend |
    | 1.6 to 1.9 | hold; grasp at 1.75 |
    | 1.9 to 2.5 | lift |
    | 2.5 to 5.7 | move |
    | 5.7 to 6.2 | descend |
    | 6.2 to 6.3 | hold; release at 6.25 |
    | 6.3 to 7.0 | retreat |

    The episode ends at 7.0 s.
- **Grasped box:** a 0.5 kg payload body welded 0.13 m below the hand origin, so grasping is not simulated
  by contact.
  - Its mass is 0 before the grasp and after the release in both the plant and the nominal model, and
    0.5 kg while held.
  - The box's inertia is that of a 5 cm cube of the same mass.

### Sensing
- **Current:** each motor's current is `commanded torque / nominal Kt`, plus Gaussian noise with standard
  deviation equal to 2% of full-scale current, drawn independently every 1 ms sample.
  - Nominal Kt is set so that rated peak torque equals a 10 A full scale: Kt = peak / 10 Nm/A.
  - The observer turns current back into torque with the nominal Kt.
- **Joint position and velocity:** taken exactly from the simulator, with no noise added.
- **Unmodeled friction:** applied in every condition, healthy included, on all 7 joints. It is not in the
  nominal model.
  - Formula: `Fc tanh(qd / 0.02) + Fv qd`, with Fc = 4% of peak torque and Fv = 1% of peak torque per rad/s.
  - That is about 5% of peak at 1 rad/s.

### Conditions
Onset is t ~ U(2.5, 3.6) s, during the move segment. The scoring window (onset + 0.2 to 2.0 s) therefore
always ends before 5.7 s, while the box is held. The exception is heavy object (below).

- **Body faults:** one joint at a time, drawn uniformly from joints 1 to 6 per episode. Each starts at onset.
  - **weak motor:** that joint's true Kt x0.7, so the same current gives 30% less torque.
  - **joint friction:** that joint's Fc and Fv x5.
  - **link mass:** +1.0 kg at the centre of mass of link j, the link that joint j moves. This is inside the
    arm, not at the hand. The size (1.0 kg) was set by me; the spec gave none.
- **World events:**
  - **bump:** a half-sine force at the hand, 0.2 s long, in a random 3D direction.
  - **pull:** a constant force at the hand in a random 3D direction, from onset to the end of the episode.
  - **heavy object:** the box's true mass is the multiplier x 0.5 kg, while the nominal model keeps 0.5 kg.
    - Onset is the grasp (1.75 s), because a heavier object is felt when it is picked up. Its window is
      therefore 1.95 to 3.75 s.
  - **slip:** the box's true mass goes to 0 at onset (it drops out). The nominal model keeps 0.5 kg until
    the scheduled release.

### Matched size (tuning seeds only, before any held-out run)
- **Paired run:** every episode is paired with a run that has the same seed and the same random draws
  (trajectory, onset, joint, direction, current noise) but no condition.
- **Extra joint torque:** the RMS over the 1 s after onset of `|r_condition(t) - r_paired(t)|`, the observer
  residual with current.
- **Target:** the median of this size over all 90 body-fault tuning episodes, pooled.
- **Tuned:** bump force, pull force, and the heavy-object multiplier (x2 is the starting point). Each starts
  at bump 200 N, pull 20 N, x2.
  - The rule is `strength *= target / median`, or `(multiplier - 1) *= target / median` for the heavy
    object, for up to 8 rounds.
  - It stops once the median is within 10% of the target, or within 25% after at least 2 rounds.
- **Slip cannot be tuned:** its size is fixed by the 0.5 kg box, so its ratio to the target is reported,
  not tuned.
- Strengths are saved to `results/strengths.json` and frozen before the held-out run.

### Residual
- **Observer:** the standard generalized-momentum observer on the nominal model, with gain K_O = 50 /s:
  `r_k = K_O (p_k - p_0 - sum_i (tau_i + Mdot_i qd_i - n_i + r_{i-1}) dt)`.
  - `p = M(q) qd` and `n = C qd + g`.
  - `Mdot` is a finite difference of M between steps.
- **Two copies run in every episode:**
  - **with current:** tau = nominal Kt x measured current;
  - **without current:** tau = commanded torque only, with no torque-constant information and no noise.

### Seeds
| set | conditions | seeds |
|---|---|---|
| tuning | 30 per condition | 160000 + 1000 x condition index + i |
| held-out | 30 per condition, plus 30 healthy | 170000 + 1000 x condition index + i |
| debug (smoke tests only) | | 149000 to 156002 |

The condition index is 0 for healthy, 1 to 3 for the body faults and 4 to 7 for the world events. Healthy
episodes use a pseudo-onset drawn the same way as the others.

## Pre-registration (fixed before running)

### Score
- **Fit:** at each 1 ms step in onset + 0.2 to 2.0 s, fit a 6D wrench F at the hand (tcp site) by least
  squares, `r ~ J(q)^T F`, with J the 6x7 site Jacobian of the nominal model.
- **R2_wrench:** `1 - |r - J^T F|^2 / |r|^2`.
- **Episode score:** 1 - the median of R2_wrench over the window. High means body.
- **Decision metric:** the score computed with current.

### Decision (GO only if both hold)
1. **AUROC:** body (90 episodes) vs world (120 episodes) AUROC is at least 0.85, and the lower end of the 95%
   bootstrap CI is above 0.70.
   - Bootstrap: 2000 resamples, body and world resampled separately, percentile interval, rng seed 0.
2. **Leave-one-fault-out detection:** for each body fault f, the threshold is the 10th percentile of the
   held-out scores of the other two body faults.
   - The detection rate on f at that threshold must be at least 0.90, for all three faults.
   - The world false-alarm rate (all world events and per event) and the healthy false-alarm rate at that
     threshold are reported, not gated.

### Also reported
- **Per pair:** AUROC for each of the 12 body-fault and world-event pairs.
- **Without current:** the same score and AUROC computed from commanded torque only.
- **Secondary features** (AUROC only, not in the decision):
  - the median share of |r| on the single largest joint;
  - persistence: mean |r| over onset + 1.0 to 2.0 s divided by mean |r| over onset + 0.2 to 1.0 s.
- **Exploratory features** (added after the smoke test, before tuning; not in the decision):
  - the same score with a 3D force-only fit (3 of 7 dimensions explained);
  - the same score after subtracting the mean residual over the 0.5 s before onset.

### Known issues before running (from the CPU smoke test on debug seeds; written before tuning)
- **One unexplained direction.** The arm has 7 joints and the wrench has 6 dimensions, so the 6D fit
  explains any r except along one direction (the null space of J).
  - In the smoke test, healthy episodes scored about 0.001 (R2 about 0.999), and most body faults scored
    under 0.03. One friction fault on joint 3 scored 0.27, and one heavy-object episode 0.18.
  - So the preregistered score is expected to carry little information. It is run as specified anyway.
- **Current is the command plus noise.** By the spec, current is commanded torque / nominal Kt plus noise.
  On this plant it therefore carries no information that the command does not.
  - A weak motor draws the same current for the same command and simply makes less torque.
  - So with and without current are expected to agree up to the 2% noise. The comparison measures the cost
    of that noise, not information gained.
- **Link mass on joints 1 and 2 is nearly invisible.** Link 1 turns about the vertical axis. Link 2's centre
  of mass sits almost on joint 2's axis.
  - In the smoke test, extra mass on those links gave a matched size of 0.000 to 0.001 Nm.
- **Friction dominates the healthy residual.** It is about 7 Nm RMS. The weak-motor smoke sizes were 1.0 to
  1.8 Nm.

## Results (held-out seeds, simulation only)

**Decision: NO-GO.** Body vs world AUROC is 0.445 (95% CI 0.366 to 0.525). That is no better than a coin
flip, and the CI lies under the 0.70 floor. Leave-one-fault-out detection fails for joint friction (0.67),
and every world event raises false alarms at 90 to 100%. Nothing was changed after the held-out run. Two
code fixes were made before the prereg commit, both before any tuning run: a MuJoCo 3.17 API name, and
overlapping seed ranges.

### Matched strengths (tuning seeds, `results/strengths.json`)
- **Target:** 1.445 Nm, the median size over the 90 body-fault tuning episodes.
- **Body-fault medians:** weak motor 1.496, joint friction 0.748, link mass 2.550 Nm.

| world event | frozen strength | tuning median / target |
|---|---|---|
| bump | 7.81 N peak (half-sine, 0.2 s) | 0.92 |
| pull | 2.31 N | 1.00 |
| heavy object | box x1.456 (0.73 kg) | 1.00 |
| slip | not tunable (0.5 kg box) | **2.29, outside +-25%** |

**Held-out median sizes (Nm):**

| condition | size |
|---|---|
| weak motor | 0.94 |
| joint friction | 6.87 |
| link mass | 0.27 |
| bump | 1.25 |
| pull | 1.35 |
| heavy object | 1.49 |
| slip | 3.24 |

The body-fault sizes swing widely between the tuning and held-out sets. They depend mostly on which joint
is drawn. For example, link mass on joints 1 and 2 gives about 0 Nm, and 14 of the 30 held-out link-mass
episodes drew those joints.

### AUROC, body (90) vs world (120)
| feature | AUROC | 95% CI | role |
|---|---|---|---|
| **score (6D wrench), with current** | **0.445** | 0.366 to 0.525 | decision |
| score (6D wrench), commanded torque only | 0.491 | 0.418 to 0.574 | without current |
| largest-joint share of \|r\| | 0.480 | 0.395 to 0.573 | secondary |
| persistence of \|r\| | 0.591 | 0.513 to 0.666 | secondary |
| 3D force-only fit | 0.590 | 0.510 to 0.667 | exploratory |
| baseline-subtracted 6D fit | 0.418 | 0.343 to 0.499 | exploratory |

**Body vs healthy (decision score):** weak motor 0.58, joint friction 0.49, link mass 0.46. So the score does
not even tell a faulty arm from a healthy one.

### Per pair (decision score, with current; without current in brackets)
| body \ world | bump | pull | heavy object | slip |
|---|---|---|---|---|
| weak motor | 0.533 (0.616) | 0.610 (0.694) | **0.102** (0.102) | 0.712 (0.712) |
| joint friction | 0.483 (0.559) | 0.524 (0.612) | **0.246** (0.247) | 0.561 (0.630) |
| link mass | 0.404 (0.491) | 0.500 (0.598) | **0.026** (0.021) | 0.636 (0.614) |

**Where it fails:**
- **Heavy object is backwards against every body fault.** Its AUROCs are 0.03 to 0.25: heavy-object
  episodes look more "body-like" than the body faults. This includes the expected hard case, link mass vs
  heavy object, at 0.026.
- **Slip is the easiest pair** for every fault (0.56 to 0.71). It is also the one event left at 2.3x the
  matched size.
- **Everything else** sits between 0.40 and 0.61.

### Leave-one-fault-out detection (threshold = 10th percentile of the other two faults)
| held-out fault | threshold | detection | world false alarm | healthy false alarm |
|---|---|---|---|---|
| weak motor | 0.00029 | 0.97 | 1.00 (every event 1.00) | 1.00 |
| joint friction | 0.00054 | **0.67** | 0.975 (slip 0.90, others 1.00) | 1.00 |
| link mass | 0.00027 | 1.00 | 1.00 (every event 1.00) | 1.00 |

The thresholds sit at the floor of the score, so "detection" here means flagging nearly everything,
healthy included. That is why two faults reach 90% detection.

### With vs without current
Current made things slightly worse (0.445 vs 0.491 overall, and lower in 9 of the 12 pairs). That was
expected before running. Under this spec, current is the command / nominal Kt plus 2% noise, so it carries
no information that the command does not, and it adds noise. A weak motor draws the same current for the
same command and simply makes less torque. In this setup, current could only help if it measured something
the command does not, such as the drive's own saturation or a torque sensor's output. The spec includes
neither.

### Figure
`figs/r2_wrench_by_condition.png` shows the median R2_wrench per held-out episode, by condition. Healthy and
every condition sit at R2 of about 0.999. There are two exceptions:
- 9 joint-friction episodes at about 0.72 to 0.78. These are faults on joints 1 and 3.
- a spread of heavy-object episodes down to 0.68.

`figs/r2_force3_by_condition_exploratory.png` is the same plot for the exploratory 3D force-only fit.

### Median score by joint (body faults, decision score)
- **Joint friction:** joints 1 and 3 have medians of 0.27 and 0.29; all other joints are below 0.002.
- **Weak motor:** every joint is below 0.023.
- **Link mass:** every joint is below 0.002.

## Confounds and why it failed
1. **One unexplained direction (structural, and known before running).** With 7 joints and a 6D wrench, the
   fit leaves only the null-space direction of J unexplained.
   - A residual is called "not a hand wrench" only to the extent that it points along that one direction.
   - On the Panda with the hand pointing down, that direction is mostly the elbow self-motion (joints 1, 3,
     5, 7). That is why friction faults on joints 1 and 3 are the only body faults the score sees.
2. **Unmodeled friction dominates r.** Healthy |r| is about 7 Nm, against matched fault sizes of about 1.4 Nm.
   So R2 mostly measures how the always-present friction residual lines up with the null direction in the
   current arm pose. It does not measure the condition.
3. **Heavy object's window is a different phase of the task.** It is scored from 0.2 to 2.0 s after the grasp
   (the lift and early move), while every other condition is scored mid-move.
   - Its lower R2 almost certainly reflects pose and phase, not physics: a heavier box is exactly a hand
     wrench.
   - This drives the backward pairs. The design choice was mine, made in the prereg.
4. **Current is the command plus noise,** as described above, so the with-current comparison cannot show a
   gain.
5. **The matched size does not control the per-episode size.** Fault size depends heavily on the joint drawn
   (link mass on joints 1 and 2 is about 0; weak motor on joint 5 is 0.08 Nm). Slip could not be tuned and is
   2.3x the target.
6. **Simulation simplifications:**
   - no contact (the grasp is a payload mass switch);
   - exact joint position and velocity;
   - a nominal model that is exact apart from friction;
   - torque output exactly as commanded apart from the weak-motor fault.

   Each of these favours the method, and it still failed.

## What this means
As preregistered, "is the residual one force at the hand?" does not separate body faults from world events
on this simulated 7-joint arm. AUROC is 0.445, and the score cannot tell faults from healthy either.

The main reason is geometric: a 6D wrench explains 6 of the 7 joint directions. On top of that, unmodeled
friction swamps the signal. The best exploratory variants (3D force-only fit, persistence) reach only 0.59.

A version worth testing would need two changes:
- a residual with the healthy baseline removed by a better friction model (this is a new spec, not tested
  here);
- a test in which the hand-wrench hypothesis is actually restrictive, for example a force-only fit, or
  more joints than wrench dimensions by a wide margin.

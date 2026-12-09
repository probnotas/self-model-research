# Rung 15: cross-context and fleet attribution (simulation only)

*Brax 0.14.2 MJX Ant on CPU (JAX 0.8.2). Simulation only, never hardware. No new learned model.*
Code: `rung15/fleet15.py` (rooms, fleet, changes, rollouts, detector B, tuning), `rung15/analyze15.py`
(features, frozen logistic, AUROC).

The Setup and Pre-registration sections were written and committed as "rung15 prereg" before any tuning or
held-out run. Before that commit, only debug seeds 1590000+ were run: a speed and room check (30 healthy
fleets), and one size check per change at its starting strength (20 seeds each). They are described under
"Known before running" and are not part of any result.

## Question
Can a robot tell a persistent body change from a persistent world change, using only sensors it already
has? The test asks two things:
- **Recurrence:** does the problem follow the robot across rooms?
- **Peer contrast:** does the robot differ from its peers in the same room?

## Setup

### Robot, policy, detector (all reused unchanged)
- **Robot:** Brax MJX Ant, with control dt 0.05 s.
- **Policy:** the Rung 11 walking policy (`rung11/results/ant/policy_params.pkl`, also used by Rungs 12 and
  13). It runs deterministically, plus Gaussian action noise with sigma 0.05, as in Rung 10.
- **Falls:** Rung 10's fall rule applies (torso below 0.25 m, non-finite state, or flipped). On a fall the
  robot is reset and keeps going (the Rung 11 lifetime convention). Transitions from the fall to 1 s after
  the reset are excluded.
- **Detector:** Rung 10 detector B, the inverse-dynamics mismatch `|h(s_t, s_t+1) - a_t|`.
  - h is the Rung 10 inverse MLP, refit in Rung 11 for this policy (`rung11/results/ant/detectors.pkl`,
    key `inverse`). It is used unchanged.
  - The state is Rung 10's proprioceptive state (qpos[2:], qvel). No new sensors are added.
  - Rung 10 has no sensor noise beyond the action noise, and none is added.

### Rooms
- **Six rooms,** each with a ground friction multiplier and a slope:

  | room | friction | slope |
  |---|---|---|
  | R0 | x1.0 | 0 deg |
  | R1 | x0.8 | 0 deg |
  | R2 | x1.2 | 2 deg |
  | R3 | x0.9 | 4 deg |
  | R4 | x1.1 | 6 deg |
  | R5 | x1.0 | 8 deg |

- **How friction works:** it scales every geom's friction, because MJX uses the larger of the two geoms'
  friction for a contact.
- **How slope works:** gravity is tilted by the room's angle, toward a direction drawn per seed and room.
  This matches the dynamics of an inclined plane. Unlike a real incline, though, the torso orientation the
  policy sees is not tilted.
- **No terrain geometry:** a "room" is a set of physics parameters, and the robot walks on one plane
  throughout.

### Fleet and visits
- **Visits:** each seed has 5 robots. Each makes 12 visits of 20 s (400 steps) in its own random order:
  two random permutations of the 6 rooms, back to back. So after 6 visits a robot has seen every room once,
  and after 12, twice.
- **Changes from t = 0:** every change is present from the start and stays (persistent).
- **Target:** robot 0 is the target, and the scores are about it.
- **Per-visit residual:** log of the mean of detector B over the visit, excluding the first 1 s (the room
  switch). A visit counts only if at least 50% of its transitions are valid.

### Changes
- **Body changes** hit robot 0 only. The leg (two actuators) is drawn per seed:
  - **weak:** that leg's actuator gear x0.85.
  - **damp:** that leg's joint damping x8.
  - **payload:** torso mass and inertia x1.5.
  - **weak_slope**, the hard case: a fault that only shows on slopes. It is modelled as weak gear on one
    leg, active only in the rooms with slope of at least 4 deg (R3, R4, R5). This is a stylized stand-in
    for a weakness that only matters under load.
- **World changes** hit all 5 robots:
  - **fric_local:** one room, drawn per seed, has its friction x m for everyone.
  - **fric_global:** every room's friction x m at once.
  - **force_local:** a constant horizontal torso force, at a fraction f of body weight and in a direction
    drawn per seed, acts only in one room (drawn per seed).
- **Starting strengths:** the spec values are x0.85, x8, x1.5, x0.85, x0.5 and x0.7. The force has no spec
  value; it starts at 0.05 x body weight.
- **Healthy** fleets (no change) are run too.

### Matched size (tuning seeds only)
- **Size:** the median, over robot 0's visits in the rooms where the change appears, of the per-visit
  residual minus the healthy median for that room.
  - The healthy reference comes from 30 tuning-seed healthy fleets: all robots and all visits.
  - The size is signed.
- **Anchor:** weak is kept at the spec value x0.85, and the target is |its size|.
- **Matching:** every other change is matched in |size| to the target, by a grid search on 30 tuning
  seeds (robot 0 only). The grids:

  | change | grid |
  |---|---|
  | damp | 1.5 to 24 |
  | payload | 1.25 to 4 |
  | weak_slope | 0.85 to 0.25 |
  | fric_local | 0.9 to 0.3 |
  | fric_global | 0.9 to 0.4 |
  | force_local | 0.05 to 0.8 x body weight |

  Exact grids are in `GRID` in the code.
- **Pick:** the grid value whose |size| is closest to the target in log ratio. Only strengths where at
  most 30% of robot 0's appearing visits contain a fall count.
- **Band:** a +-25% band is the goal. If no grid value reaches it, the closest is used and this is
  recorded.
- **Freeze:** strengths are saved to `results/strengths.json` and frozen.

### Seeds
| set | seeds |
|---|---|
| debug | 1590000+ |
| tuning | 1500000 + 1000 x condition index + i, i < 30 |
| held-out | 1510000 + 1000 x condition index + i, i < 30, new |

The condition order is healthy, weak, damp, payload, weak_slope, fric_local, fric_global, force_local.

## Pre-registration (fixed before running)

### Scores
Each score is computed for robot 0 at horizon n, its first n visits, for n = 1, 2, 4, 8, 12.
- **Room mean:** for each robot, the mean per-visit residual in each room it has visited within its own
  first n visits.
- **Recurrence:** the fraction of distinct rooms robot 0 has visited whose room mean exceeds the healthy
  95th percentile for that room. The percentile is taken over per-visit values from the tuning healthy
  fleets.
- **Peer contrast:** the mean, over those rooms, of robot 0's room mean minus the fleet median room mean.
  - The fleet is all 5 robots, robot 0 included, each using only its own first n visits.
  - The median is over the robots that have visited that room.
- **Combined:** logistic regression on (recurrence, contrast), with features standardized on the tuning
  data and sklearn defaults (C = 1).
  - One model per horizon, fit on tuning-seed fleets: 4 body changes x 30 against 3 world changes x 30.
  - The models are saved to `results/logistic_frozen.json` before the held-out run.

### Main metric
Held-out body (120) vs world (90) AUROC of the combined score at each horizon. Visits-to-0.85 is the
smallest horizon where it reaches 0.85, or "not reached by 12".

### Decision (all three at n = 8)
1. The combined AUROC is at least 0.85, and the lower end of its 95% bootstrap CI is above 0.70.
   - Bootstrap: 2000 resamples, body and world resampled separately, rng seed 0.
2. **Global friction:** the AUROC of all body changes vs fric_global is at least 0.85.
3. **Slope-only:** the AUROC of weak_slope vs all world changes is at least 0.85.

### Also reported
- the AUROCs of recurrence alone and contrast alone;
- the 12 per-pair AUROCs;
- body vs healthy;
- where recurrence alone fails but contrast rescues the pair, and the reverse (pair AUROC under 0.70 for
  one feature and at least 0.85 for the other);
- fall rates.

### Exploratory (not in the decision; added after the debug size check, before tuning)
- recurrence2: a two-sided recurrence, where the room mean falls outside the healthy 2.5th to 97.5th
  percentile;
- contrast_abs: the mean |contrast|;
- combined2: a logistic on (recurrence2, contrast_abs), fit and frozen the same way.

### Known before running (debug seeds, written before tuning)
- **Rooms barely move detector B.** Across 30 healthy debug fleets, the room means of the per-visit log
  residual were 0.692 to 0.700, with a per-visit SD of about 0.04 in every room. A visit with a fall
  happened in 3% to 17% of visits, depending on the room.
- **Changes are small, and some are inverted.** These are debug sizes at the starting strengths (20 seeds,
  robot 0):

  | change | debug size |
  |---|---|
  | weak x0.85 | -0.022 |
  | damp x8 | -0.024 |
  | payload x1.5 | +0.010 |
  | weak_slope x0.85 | -0.010 (slope rooms) |
  | fric_local x0.5 | +0.042 (its room) |
  | fric_global x0.7 | +0.014 |
  | force_local 0.05 | -0.005 |
  | force_local 0.15 | -0.003 |

  Two consequences follow:
  - **Matching is to about half of one visit's healthy SD.** Every change is then smaller than the
    visit-to-visit noise.
  - **Weak and damp lower the residual.** This is the inverted signature already seen in Rung 10. A
    one-sided "exceeds the healthy 95th percentile" recurrence cannot fire for them. And a contrast that
    calls "high" body will read them as "lower than peers". The preregistered scores are run as specified
    anyway, and the two-sided variants are exploratory.

## Results
(Filled in after the held-out run.)

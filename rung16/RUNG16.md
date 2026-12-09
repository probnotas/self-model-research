# Rung 16: attribution from physical fingerprints, plus a step-elsewhere test (simulation only)

*Brax 0.14.2 MJX Ant on CPU (JAX 0.8.2). Simulation only, never hardware.* Code: `rung16/ant16.py`.

The Setup and "Frozen choices" sections were committed before any tuning or held-out run. Before that, only
two kinds of runs were made:
- a 20-seed check of walking speed and steering (debug seeds, not Rung 15's),
- a 3-seed-per-condition smoke test (`SCALE=smoke`; its numbers are not results).

## Question
Generic residuals (Rungs 13 to 15) did not separate persistent body changes from persistent world changes
(AUROC about 0.5). Do physical fingerprints do better? They use only the sensors a cheap humanoid has: joint
encoders, an IMU and foot contact flags, and no force sensors. A step-elsewhere test is added as well.

## Setup

### Robot, policy, self-models (reused unchanged)
- **Ant and policy:** the Brax MJX Ant (control dt 0.05 s) with the Rung 11 walking policy
  (`rung11/results/ant/policy_params.pkl`). It runs deterministically, plus action noise of sigma 0.05.
- **Falls:** the Rung 10 fall rule (torso below 0.25 m, non-finite state, or flipped). An episode ends at its
  first fall; there is no reset.
- **Self-models:** the Rung 10/11 inverse model (detector B) and forward model, refit in Rung 11 for this
  policy (`rung11/results/ant/detectors.pkl`, keys `inverse` and `forward`). Both are used unchanged.
- **Sensors:** the state is Rung 10's proprioceptive state, i.e. joint encoders and IMU (base orientation,
  linear and angular velocity). There is no sensor noise beyond the action noise, as in Rung 10. Foot contact
  flags are the MJX foot-floor contact slots with dist < 0.

### Conditions
These are Rung 15's conditions without its slope-only fault, at Rung 15's frozen strengths
(`rung15/results/strengths.json`, not re-matched).

| condition | type | change (from onset on) |
|---|---|---|
| healthy | none | none |
| weak | body | gear x0.85 on one leg (both actuators; leg drawn per seed) |
| damp | body | joint damping x8 on one leg |
| payload | own category | torso mass and inertia x2 |
| fric_local | world, local | friction x0.7 for feet inside the patch |
| fric_global | world, global | friction x0.7 everywhere |
| force_local | world, local | horizontal torso force 0.2 x body weight, direction drawn per seed, while the torso is inside the patch |

**Rooms are dropped.** The world is Rung 15's flat room R0 (friction x1, no slope), and there is one robot,
not a fleet.

**Patches are corridors** (the user's choice, given the Ant's speed). The Rung 11 Ant walks about 2.4 m/s in a
straight line, so it would cross a 1.5 m-radius disc in about 1.2 s.
- **Shape:** the patch is the set of points within 1.5 m to either side of the robot's walking line at onset,
  starting 1.5 m behind the onset position and running forward without end.
- **Walking line:** through the torso position at onset, along its displacement over the 1 s before onset.
- **Local friction acts per foot.** MJX uses the larger of the two geoms' friction, and the floor and feet are
  both 1.0. So in fric_local the floor is set to x0.7 and each foot is set to x0.7 while it is inside the patch
  and x1 outside. A foot inside the patch then gets 0.7 and a foot outside gets 1.0.
- **Global friction** scales every geom by 0.7, as in Rung 15.

### Episode timeline
| time | event |
|---|---|
| t_c ~ U(4, 6) s (drawn per seed) | onset |
| [t_c + 1 s, t_c + 6 s) | before window (features 1 to 3; the "before" of feature 4) |
| t_c + 6 s | step test |

**Step test** (the user's choice: a fixed time, the same rule for every condition, healthy included):
- **Turn:** at t_c + 6 s the robot turns +90 degrees (left) from its onset walking line.
- **Steering:** the policy has no heading input, so it is steered without retraining. Its observation (base
  yaw and base linear velocity) is rotated by minus the new heading. The policy walks "+x" in the frame it sees,
  so it walks along the new heading.
  - The detector and forward model see the same rotated state, so the turn does not shift them by itself.
  - Debug check: 20 healthy seeds walked at 75 to 108 degrees after the turn (median 1.7 m/s), apart from
    robots that had fallen.
- **Moved:** the first step at which the torso has advanced 2.5 m along the new heading, measured from its
  position at the turn, within 4 s.
- **After window:** 5 s from the moved step, while the robot keeps walking along the new heading. Body
  changes, payload and global friction move with the robot; local patches stay behind.

Episodes run 422 steps (21.1 s).

### Seeds
| set | seeds | runs |
|---|---|---|
| tuning (Rung 15's) | 1500000 + 1000 x (Rung 15 condition index) + i, i < 30 | with the step test |
| held-out (new) | 1610000 + 1000 x (Rung 15 condition index) + i, i < 30 | twice: with the step test and without it (same seed, same noise) |

The per-seed draws (t_c, leg, force direction) come from the seed itself, so they differ from Rung 15's.

## Frozen choices (pre-registration)

### Fix noted before running
Rung 10's `signals.apply_mlp` returns the MLP's **normalized** output, and Rung 10 and Rung 15 subtract raw
actions and state changes from it as they stand. So their detector B and forward residual compare a normalized
prediction with raw values. **Rung 16 un-normalizes the predictions** (x `ys` + `ym`), so detector B here is
the inverse-dynamics mismatch in action units, and the forward residual is in state units. The earlier rungs
are not changed here.

### Features
All are computed over the before window from transitions t to t+1 with no fall.

**1. Foot slip**
- **Foot velocity:** the horizontal speed of each foot geom while its contact flag is on. It is the foot
  position change over the first physics substep (0.01 s) divided by 0.01 s.
  - That equals leg kinematics plus base velocity. With no sensor noise, IMU-integrated base velocity is the
    true base velocity.
- **Stance phase:** a run of consecutive contact samples of one foot inside the window.
- **Value:** the median speed within each stance phase. The episode value is the median over all stance phases
  of all feet.
- **Feature:** log(episode value / healthy median), where the healthy median is over tuning healthy episodes.

**2. Leg locality (detector B, per leg)**
- **Residual:** detector B is the vector h(s_t, s_t+1) - a_t. Each leg's residual is the norm of that leg's
  two components, averaged over the window.
- **r_l** = log(leg residual / healthy mean for that leg). It is two-sided: |r_l| is used where faults push
  residuals in different directions.
- **share** = max_l |r_l| / sum_l |r_l|.
- **asym** = |mean(r over left legs) - mean(r over right legs)|. Left legs are those with hip y > 0 in the
  torso frame.

**3. Whole-body push (torso acceleration residual)**
- **Residual:** r_t = (observed change in base horizontal velocity minus the forward model's predicted change)
  / dt, in the heading frame. The healthy tuning mean residual vector is subtracted.
- **acc_persist** = log ||mean_t r_t||.
- **acc_consist** = ||mean_t r_t|| / mean_t ||r_t||, which is 1 when the push points the same way throughout.

**4. Step-elsewhere ratio**
- **Window statistics:** v = [log slip, log of the 4 leg B residuals, mean torso acceleration residual x and y].
- **Deviation:** z = (v - healthy mean) / healthy SD, from the tuning healthy before windows.
- **step** = log(||z_after|| / ||z_before||). Below log 0.5: the problem stayed behind. Near 0: it follows
  the robot.
- **Missing values:** if the after window does not exist, step = 0 (ratio 1, imputed) and this is counted. The
  after window can be missing because the robot fell before or during it, or did not advance 2.5 m within 4 s.

**Episodes:** an episode is usable when its before window exists, i.e. no fall before t_c + 6 s and at least
one stance phase. Unusable episodes are counted and excluded.

### Classifier (fit on tuning seeds only, frozen before any held-out run)
- **Model:** logistic regression (sklearn defaults, C = 1) on the 6 inputs [slip, share, asym, acc_persist,
  acc_consist, step], standardized with the tuning fit set's mean and SD.
- **Labels:** body = weak + damp (1) vs world = fric_local + fric_global + force_local (0). Payload is not in
  the fit and not in the main score.
- **Per-feature models:** one logistic per feature group, fit the same way: [slip], [share, asym],
  [acc_persist, acc_consist], [step].
- **Saved:** all models, the healthy reference and the frozen strengths go to `results/frozen.json`, committed
  before the held-out run.

### Decision (fixed now)
GO only if both of these hold on held-out:
1. **Overall:** body (weak + damp) vs world (all three) AUROC >= 0.85, with the 95% bootstrap CI lower bound
   > 0.70. The bootstrap uses 10,000 resamples, classes resampled separately, rng seed 0.
2. **Per pair**, AUROC >= 0.80 for each of: fric_local vs weak, fric_local vs damp, force_local vs weak,
   force_local vs damp.

Otherwise NO-GO.

### Also reported
- Global friction separately: body vs fric_global, for the classifier and each feature. The step test is
  expected to fail there; does foot slip rescue it?
- Payload as its own category: vs each world change, vs body, vs healthy, and its median P(body).
- Each feature alone, per pair.
- Falls caused by the step-elsewhere walk: falls after the step time, with vs without the walk, same seeds,
  among episodes upright at the step time in both runs.
- Per condition:
  - usable episodes,
  - falls before the step,
  - missing step ratios,
  - time to move 2.5 m,
  - the fraction of the before window spent inside the patch.
- One figure of foot slip and step ratio by condition.

**Not reported** (it was offered when the trigger was chosen): how often Rung 12's D0 ladder would have reached
careful mode. Rung 12's Ant gain model (`rung12/results/ant/model_gain.pkl`) is not in the repo, so its
calibrated thresholds cannot be applied.

### Rules
- No changes to features, thresholds or the classifier after seeing held-out results.
- If something is broken: fix it, note it, and rerun everything.

### Known before running (smoke test, 3 seeds per condition; not results)
In the smoke test, the torso spent a median of 38% to 100% of the before window inside the 1.5 m corridor,
because the walking line drifts. So local changes act for only part of the window. This is reported per
condition.

## Frozen classifier (tuning seeds, `results/frozen.json`, committed in 82ee676 before the held-out run)
- **Usable tuning episodes:** healthy 27, weak 26, damp 24, payload 26, fric_local 28, fric_global 27,
  force_local 25. The fit set is 50 body vs 80 world.
- **Standardized coefficients** (positive = body):

  | slip | share | asym | acc_persist | acc_consist | step |
  |---|---|---|---|---|---|
  | -0.20 | +1.08 | **+2.36** | -0.64 | -0.36 | +0.32 |

## Results (held-out seeds 1610000+; simulation only)

### Decision: GO
Both pre-registered criteria pass. Nothing was changed after the held-out run.

| | AUROC (95% CI) | n | bar | pass |
|---|---|---|---|---|
| **overall: body (weak + damp) vs world (all three)** | **0.976** (0.952 to 0.994) | 51 / 78 | >= 0.85, CI low > 0.70 | yes |
| fric_local vs weak | 0.956 (0.901 to 0.992) | 27 / 28 | >= 0.80 | yes |
| fric_local vs damp | 0.999 (0.991 to 1.000) | 24 / 28 | >= 0.80 | yes |
| force_local vs weak | 0.956 (0.899 to 0.991) | 27 / 25 | >= 0.80 | yes |
| force_local vs damp | 1.000 (1.000 to 1.000) | 24 / 25 | >= 0.80 | yes |

### Each feature alone (its own frozen logistic), per pair
| pair | 1 foot slip | 2 leg locality | 3 whole-body push | 4 step-elsewhere | all |
|---|---|---|---|---|---|
| fric_local vs weak | 0.46 | **0.96** | 0.82 | 0.70 | 0.956 |
| fric_local vs damp | 0.58 | **1.00** | 0.77 | 0.70 | 0.999 |
| force_local vs weak | 0.38 | **0.97** | 0.77 | 0.73 | 0.956 |
| force_local vs damp | 0.52 | **1.00** | 0.73 | 0.71 | 1.000 |
| fric_global vs weak | 0.56 | **0.95** | 0.85 | 0.53 | 0.959 |
| fric_global vs damp | 0.74 | **1.00** | 0.82 | 0.54 | 0.997 |
| **overall body vs world** | 0.54 | **0.98** | 0.80 | 0.65 | 0.976 |

**Which fingerprint does which job:**
- **Leg locality does almost all of the work.** A one-leg fault concentrates detector B's residual in one leg:
  median share 0.64 (weak) and 0.75 (damp), against 0.43 to 0.44 for healthy and every world change. It also
  makes left and right differ: median asym 0.17 and 0.35, against 0.04 to 0.07.
- **Whole-body push is second** (0.73 to 0.85). The world changes leave a more persistent, more consistently
  directed torso acceleration residual (median acc_persist +0.10 to +0.24, against -0.46 to -0.64 for the body
  faults).
- **The step test is weak** (0.65 overall).
- **Foot slip carries almost nothing** (0.54 overall).

### Global friction (reported separately)
- **Body vs fric_global:** classifier 0.976 (0.944 to 0.997), n 51 / 25.
- **Per feature:** slip 0.64, locality 0.97, push 0.84, step 0.53.

As expected, **the step test fails** on global friction: the median step ratio is 0.97, so it follows the
robot. **Foot slip does not rescue it** (0.64). It is rescued by leg locality instead: global friction acts on
all four legs alike, while the body faults act on one.

### Payload (own category, not in the main score)
| comparison | AUROC |
|---|---|
| payload vs world, pooled | 0.714 (0.592 to 0.822) |
| payload vs fric_local | 0.70 |
| payload vs fric_global | 0.71 |
| payload vs force_local | 0.73 |
| payload vs body | 0.06 |
| payload vs healthy | 0.51 |

- **The classifier sees payload as not body-like:** median P(body) is 0.19, and on the classifier score payload
  is indistinguishable from healthy (0.51).
- **Per feature, payload vs world:** slip 0.31, locality 0.51, push 0.82, step 0.62.
- **Why:** a torso payload is whole-body, so the leg-locality fingerprint is blind to it. Telling payload from
  world would need its own fingerprint, which whole-body push (0.82) hints at.

### Step-elsewhere test
| | healthy | weak | damp | payload | fric_local | fric_global | force_local |
|---|---|---|---|---|---|---|---|
| median step ratio (after / before) | 1.09 | 1.07 | 0.99 | 0.98 | **0.75** | 0.97 | **0.67** |
| missing (imputed 1) | 2 | 0 | 2 | 0 | 1 | 0 | 5 |
| median time to move 2.5 m | 1.88 s | 1.85 s | 1.98 s | 1.95 s | 1.90 s | 2.00 s | 1.73 s |

- **Direction right, size short:** local changes drop the most, and everything that follows the robot stays near
  1. But the local medians (0.75, 0.67) are above the 0.5 "stayed behind" mark.
  - One reason is that the before window is only partly inside the patch. The median fraction is 1.00 for
    fric_local and 0.81 for force_local, but much lower in some episodes.
  - Another is the noise floor: healthy episodes give a ratio near 1, and the deviation vector has 7 noisy
    components.
- **Falls caused by the step walk** (same seeds, upright at the step time in both runs): 7 of 182 fell with the
  walk, against 9 of 182 without it, i.e. **-1.1 pp**. Per condition this ranges from -8 pp (fric_global, 0 vs 2)
  to +4 pp (force_local, 3 vs 2). The walk did not add falls.

### Usable episodes and falls before the step
| | healthy | weak | damp | payload | fric_local | fric_global | force_local |
|---|---|---|---|---|---|---|---|
| usable of 30 | 26 | 27 | 24 | 27 | 28 | 25 | 25 |
| fell before the step (t_c + 6 s) | 4 | 3 | 6 | 3 | 2 | 5 | 5 |
| median share of the before window inside the patch | 0.75 | 0.63 | 0.92 | 1.00 | 1.00 | 0.50 | 0.81 |

The patch share is computed for every condition, but only acts for fric_local and force_local.

**Each condition vs healthy (classifier score):**

| weak | damp | payload | fric_local | fric_global | force_local |
|---|---|---|---|---|---|
| 0.87 | 0.99 | 0.51 | 0.32 | 0.32 | 0.28 |

World changes score lower than healthy, i.e. more "world-like" than doing nothing.

Figure: `figs/slip_and_step.png`, showing foot slip and the step ratio per held-out episode by condition.

## Confounds and limits
- **The win comes from locality, which matches how the faults were built.** Every body fault in this rung hits
  one leg, while every world change hits the whole robot (or, for local friction, whichever feet are in the
  patch). A body change that is whole-body, like payload, is not caught (P(body) 0.19). The same goes for a
  world change that is one-sided, such as one foot on ice or a snag on one leg, which was not tested and would
  likely be called "body". So this shows that **leg locality separates one-leg faults from whole-body world
  changes**. It does not show that body and world are separable in general.
- **Detector B was un-normalized here.** Rung 10 and Rung 15 used the normalized output. Whether Rung 15's
  per-leg signal would have shown the same locality under the old scaling was not tested.
- **Strengths are Rung 15's**, matched on whole-body detector B in rooms, not on these features. They are not
  re-matched.
- **Idealized sensing:** there is no sensor noise, and foot velocity is exact (perfect kinematics and base
  velocity). On hardware, IMU drift would hurt foot slip and the acceleration residual most. Contact flags are
  exact MJX contacts.
- **The step test is steered by rotating the observation.** That is a stand-in for a heading command the policy
  does not have. The corridor patch also only partly contains the robot before the step.
- **No rooms or fleet; flat ground; one policy; Ant only.** The humanoid was not tested.
- **The careful-mode trigger was not tested.** The step test ran at a fixed time, and Rung 12's ladder could not
  be reproduced (its gain model is missing).

## Plain-words summary (simulation only)
In a simulated Ant, a simple fingerprint (does the problem sit in one leg?) tells one-leg motor and joint faults
from friction changes and outside pushes almost perfectly (0.98 against a 0.85 bar; every required pair at least
0.96). That is a pre-registered GO.
But it works because those faults are one-legged: a heavier torso is not recognized as a body change (P(body)
0.19), foot slip added nothing, and the step-elsewhere test points the right way but is weak (0.65).

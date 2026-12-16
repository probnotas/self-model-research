# Rung 17: body vs world on a Unitree G1 humanoid (simulation only)

*MuJoCo Playground 0.2.0 G1 model (`G1JoystickFlatTerrain`), MJX JAX backend, Brax 0.14.2 PPO, MuJoCo 3.17,
JAX 0.8.2, on a RunPod A40. Simulation only, never hardware.* Code: `rung17_g1/g1_17.py`.

This file is written before any tuning or held-out run. The held-out split (seeds 1720000+) is run only after
this file, `results/strengths.json` and `results/logistic.json` are committed and the user has approved.

## Question
Rung 16 told a persistent body change from a persistent world change on the Brax Ant with held-out AUROC 0.976
(91.5% correct at P(body) > 0.5). Does the same method carry over to a humanoid with 29 position-controlled
motors and two feet?

## Robot, policy, self-models
- **Robot and walking policy:** the Playground G1 (29 actuators, control dt 0.02 s), trained here with
  Playground's own tuned PPO settings (200M steps, domain randomization on, seed 17;
  `train_g1.py`). At test time: no random pushes, no sensor noise, deterministic policy plus action noise sigma
  0.05 (as Rung 16).
- **Steering:** the policy takes a joystick command (vx, vy, yaw rate). We command vx = 0.8 m/s and steer by
  heading: yaw rate = clip(2 x heading error, -1, 1), and vx drops to 0.2 m/s while the error is over 0.35 rad.
- **Falls:** pelvis below 0.45 m, pelvis tilted past about 73 degrees (up-axis z < 0.3), or a non-finite state.
  An episode counts as fallen from its first fall.
- **Sensors (self-model state):** joint encoders (29 angles, 29 velocities) and IMU (gravity in the pelvis frame,
  gyro, body-frame linear velocity). Foot contact flags are the model's foot-floor contact sensors.
- **Self-models:** an inverse model (s, s') -> a and a forward model (s, a) -> s' - s, Rung 10's `fit_mlp`,
  trained on 128 healthy G1 episodes (seeds 1700000+, heading changes included). Outputs are un-normalized
  before use (the Rung 10/11/15 bug does not apply).

## Conditions (one leg = 6 actuators: hip pitch, roll, yaw, knee, ankle pitch, roll)
| condition | type | change (from onset on) |
|---|---|---|
| healthy | none | none |
| weak | body | position gain kp x s on one leg's 6 actuators (leg drawn per seed) |
| damp | body | joint damping x s on one leg's 6 joints |
| fric_local | world, local | foot-floor friction x s for a foot while it is inside the patch |
| fric_global | world, global | foot-floor friction x s for both feet |
| force_local | world, local | horizontal pelvis force s x body weight, direction drawn per seed, while the pelvis is inside the patch |

Payload is dropped (it was its own category in Rung 16 and not part of the body-vs-world score).

**Patch:** a corridor 1 m either side of the walking line at onset, starting 1 m behind the onset position
(the G1 walks about 0.8 m/s, so this is scaled down from Rung 16's 1.5 m).

**Weak is a gain cut, not a gear cut.** The G1's motors are position servos, so "weak" lowers kp (stiffness and
torque per unit of position error). This is the closest analogue of Rung 16's gear x0.85.

## Strengths (tuning seeds only, before any held-out run)
- **Anchor:** weak at kp x0.5. Rung 16's x0.85 was tuned for the Ant's direct-torque motors; a position servo
  hides small gain cuts, so a larger cut is used. The anchor is fixed here, not tuned.
- **Amendment (2026-12-15, approved by the user before any held-out run):** on the tuning seeds kp x0.5 made the
  G1 fall in 30 of 30 episodes before the step test (as did x0.35 and x0.25), so it gives no size to match. The
  anchor is changed to kp x0.7, the only grid value with no falls (0/30, median size 85.5). Nothing else changes.
  At their strongest grid value the friction changes reach only about 0.6 of the anchor's size; this is reported,
  not fixed by widening the grid.
- **Size:** the norm of the before-window stat vector (log slip, log per-leg inverse residual, mean
  forward-model velocity residual) in healthy z-units.
- **Matching:** every other change takes the grid value whose median size (30 tuning seeds) is closest in log
  ratio to the weak anchor's, among values with at most 30% falls before the step test.

  | change | grid |
  |---|---|
  | damp | 2, 4, 8, 16, 32 |
  | fric_local, fric_global | 0.7, 0.5, 0.35, 0.25 |
  | force_local | 0.05, 0.1, 0.2, 0.3 x body weight |

- **Freeze:** `results/strengths.json`, committed before the held-out run.

## Episode timeline (as Rung 16)
| time | event |
|---|---|
| t_c ~ U(4, 6) s per seed | onset |
| [t_c + 1 s, t_c + 6 s) | before window |
| t_c + 6 s | step test: turn +90 degrees from the onset walking line, then walk |
| first time 2 m along the new heading (cap 6 s) | start of the 5 s after window |

## Features and classifier (Rung 16's, with 2 legs)
`slip` (median foot speed during contact, log ratio to healthy), `share` (largest per-leg inverse residual
share), `asym` (left-right difference), `acc_persist` and `acc_consist` (forward-model velocity residual: size
and direction consistency), `step` (log ratio of the after-window to before-window deviation; 0 if the step
test was not completed). A logistic regression on these six, body = {weak, damp} vs world = {fric_local,
fric_global, force_local}, is fit on the tuning split (30 seeds per condition, seeds 1710000+) and frozen.

## Held-out test and what counts
- 30 seeds per condition (seeds 1720000+), the frozen strengths and logistic.
- **Primary:** AUROC body vs world, with a 10,000-sample bootstrap 95% CI.
- **Reported:** accuracy at P(body) > 0.5, per-condition correct counts, falls, unusable episodes (a fall in
  the before window).
- **Bar (same reading as Rung 16):** AUROC >= 0.90 is a GO for "the method transfers to a humanoid";
  0.75 to 0.90 is partial; below 0.75 is NO-GO. All numbers are reported as they come, including a NO-GO.
- **Demo clips** come only from held-out episodes the classifier got right, with the overall accuracy shown.

## Follow-up: one-foot slippery patch (added 2026-12-16, after the main held-out result, before running it)
The main test left a gap: every body change hit one leg and every world change hit both feet or the torso, and
the `asym` feature alone separated them. This follow-up asks whether a world change under ONE foot fools it.
- **Condition `fric_one` (world):** the same corridor as `fric_local`, but foot friction drops only for one foot
  (the seed's `leg`, left or right at random) while that foot is in the corridor. Physically: a slippery strip
  under one foot's track.
- **Strengths:** friction x0.25 (primary, same as `fric_local`), plus x0.1 and x0.5 as descriptive variants. The
  same 30 seeds (1736000 to 1736029) are used at each strength.
- **Nothing is refit:** the frozen `logistic.json` and `healthy_ref.json` from the main run are applied as-is.
- **Reported:** per strength, how many usable episodes are called WORLD (logit < 0), falls, unusable
  episodes, median `asym`, and AUROC of the held-out body episodes vs these.
- **Prediction, written before running:** many of these will be called BODY, because the self-model error is
  lopsided between the legs. A result of >= 90% called WORLD at x0.25 would mean the classifier is not just an
  asymmetry detector; anything lower is a known failure mode and is reported as one. This follow-up does not
  change the main GO verdict, which was on the pre-registered conditions.

### Run 2 (added 2026-12-16, before running)
The pod holding the trained policy could not start (no free GPU on its host for about 3 hours), so the user
chose to retrain on a new pod. Run 2 repeats the whole pipeline unchanged (train with seed 17, self-models,
strength matching with the x0.7 anchor, tune fit), writes to `results_run2/`, and commits its strengths and
logistic before running both the main held-out test and the one-foot follow-up on the seeds above. The demo
numbers in `results/` are from run 1 and are not changed.

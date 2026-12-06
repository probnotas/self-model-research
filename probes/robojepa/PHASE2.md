# RoboJEPA probe, Phase 2: does imagination error react to grasps, releases or failures?

Exploratory probe. No hypotheses, no claims, no tuning. Real robot video only (DROID), no simulation and no
hardware of our own. Computed locally on the Phase 1 outputs, no GPU (`phase2_events.py`). Run 2026-12-06.

## Short answer

- **Grasps:** a small, real bump in wrist-camera error at the moment the gripper closes.
  - At 0.8 s horizon it is above the random-time range.
  - But the real video changes about 3 times as much at that moment, and the "copy last frame" baseline rises 3
    times as much.
  - So the bump cannot be told apart from "the picture changed a lot". It does not show the model being
    surprised by the grasp.
- **Releases:** no effect we can separate from random times.
- **Failures:** no difference between failed and successful episodes in the seconds before the episode ends.
  DROID does not say when a failure happens, so this is a weak test.
- **Contact:** not testable. DROID has no force or touch signal.

## Setup (fixed before computing aligned errors)

The full definitions are in the docstring of `phase2_events.py`.

- **Error at a moment:** the error of the prediction of the real frame at step tau, made k steps earlier, for
  horizons k = 1, 4 and 8 (0.8, 3.2 and 6.4 s).
  - Each error series is centered on its own episode mean, separately per horizon and view.
  - So the curves show change from that episode's usual level.
- **Window:** -1.6 s to +2.4 s, in 0.8 s steps. This is the step grid inside the requested -2 s to +3 s.
- **Events,** from the recorded gripper (0 = open, 1 = closed; the values are almost all near 0 or near 1):

  | Event | Definition | Count |
  |---|---|---|
  | Grasp | gripper crosses 0.5 going up | 126 events in 95 episodes |
  | Release | gripper crosses 0.5 going down | 123 events in 92 episodes |
  | Outcome | episode end, success vs failure, aligned to the last frame | |

  - One episode closes the gripper 12 times. Averaging within each episode first keeps it from dominating.
- **Balanced panels:** an event enters a horizon only if the error exists at every offset. So each curve uses the
  same events at every time point. The event count differs by horizon and is printed on each panel.
- **Statistics:**
  - Mean over an episode's events, then over episodes.
  - 95% CI: bootstrap over episodes (2000, seed 0).
- **Random-time null:** each event is moved to a random step of the same episode, repeated 500 times. The light
  gray band is the middle 95% of those mean curves.
- **Comparison curves:**
  - "Copy last frame" error, aligned the same way.
  - Three signals that use no model: gripper value, end-effector speed, and how much the real video features
    change from one step to the next.

## Results

### Grasp (`figs/p2_grasp_aligned.png`)

Wrist camera, horizon 1 (69 episodes, 95 events). All values are L1 minus the episode mean:

| Time from grasp | -1.6 s | -0.8 s | 0 s | +0.8 s | +1.6 s | +2.4 s |
|---|---|---|---|---|---|---|
| Model | -0.016 | -0.007 | **+0.010** [0.005, 0.015] | -0.010 | +0.005 | +0.008 |
| Copy last frame | -0.024 | -0.001 | +0.030 | -0.039 | -0.007 | +0.010 |
| Real video change (wrist) | -0.026 | -0.001 | +0.032 | -0.038 | -0.006 | +0.004 |
| Random-time 95% range | about -0.008 to +0.007 | | -0.008 to +0.006 | | | |

- At the frame where the gripper closes, model error rises to +0.010. That is just outside the random-time range.
  Over the same step, the copy baseline and the real wrist-video change rise by about +0.03, roughly 3 times more.
- One step later, all three drop below the episode mean, and the model drops less (-0.010 vs -0.039).
- Read plainly: the model's error follows how much the wrist image changes, at about a third of the size.
  - The model is better than copying through a grasp.
  - Nothing here separates "the model was surprised" from "a lot of pixels changed".
- **External camera:** error dips before the grasp (horizon 1: -0.013 at 0 s) and rises after it (+0.0025 at
  +1.6 s). This follows the external-video change and the arm's speed.
  - Speed falls from 0.033 m/s at -1.6 s to 0.015 m/s at the grasp, then rises to 0.068 m/s at +1.6 s as the arm
    lifts.
  - The model's swing is about half the copy baseline's swing.
- Horizons 4 and 8 show the same shape: lower than usual before the grasp, rising after. Horizon 8 has only 40
  episodes (61 events), because early grasps leave no 6.4 s of history.

### Release (`figs/p2_release_aligned.png`)

- Fewer usable events at short horizons. Releases happen late, and horizon-1 errors stop 5.6 s before the end of
  each episode. Horizon 1 has 22 episodes (37 events); horizon 8 has 52 (72).
- **Wrist, horizon 1, at the release frame:** +0.015 [0.002, 0.028]. That is at the edge of the random-time
  range (-0.016 to +0.014). The copy baseline rises +0.039 and the real wrist-video change +0.034.
- No panel shows a model curve that clearly leaves the random-time band.

### Success vs failure (`figs/p2_outcome_end_aligned.png`)

- **58 success and 28 failure episodes.** Episodes with fewer than 8 usable steps at the last position could not
  be aligned (11 episodes, all under 21 steps).
- Horizon 8 covers the final 5.6 s up to the last frame. Horizon 1 covers 11.2 s to 5.6 s before the end, because
  the Phase 1 windows need 8 future steps.
- Success and failure curves overlap at every time point, in both views and both horizons. The failure CIs are
  wide; there are only 28 episodes.
  - Wrist, horizon 8: successful episodes rise in the last 1.6 s (+0.011 [0.004, 0.017] at the last frame).
    Failures stay near 0 [-0.026, +0.017].
  - Wrist, horizon 1: one failure point (-0.022 at -9.6 s) has a CI that excludes 0.
  - With about 60 time points across these panels, a few such points are expected by chance. Neither is read
    as an effect.
- This matches Phase 1, where whole-episode averages for success and failure were also the same.

## Confounds

1. **Scene change.**
   - Grasps and releases change the image a lot, most of all in the wrist camera, where the fingers fill much of
     the view.
   - Any frame-prediction error rises when the frame changes a lot, including "copy last frame".
   - Every bump we see lines up with a bump in raw video change. We have no measure that removes this.
2. **Arm speed.** The arm slows to grasp and speeds up to lift or retreat. The dip before a grasp and the rise
   after it follow the speed curve.
3. **The model is told about the grasp.**
   - The action input includes the gripper change. The model is not predicting whether the gripper will close;
     it is told it does.
   - Its error at a grasp is about how the scene responds, not about the command.
4. **Gripper closing is not contact.** Closing on nothing, or on the wrong thing, counts as a grasp here. DROID
   has no force data to check.
5. **Where events sit in the episode.**
   - Grasps come early (median step 12), releases late.
   - The coverage rules make different horizons use different events. Curves should not be compared across
     horizons.
   - Centering on the episode mean absorbs part of any drift over an episode, but not all of it.
6. **Failure timing is unknown.** DROID labels whole episodes. A failure can happen anywhere, and the robot may
   keep moving normally after it. Aligning to the episode end is only a proxy.
7. **Coarse time.** Steps are 0.8 s apart, and an event falls somewhere between two steps. Sub-second effects
   are smeared.
8. **Many comparisons.** 3 events x 2 views x 2 or 3 horizons x 6 to 8 time points. Isolated points outside a CI
   are expected by chance.
9. **Length bias from Phase 1.** The 5 shortest holdout episodes did not run (see PHASE1.md).

## Files

- `phase2_events.py`: definitions, analysis and figures.
- `results/phase2_numbers.json`: every number in this file, including the full CIs and null ranges per panel.
- `figs/p2_grasp_aligned.png`, `figs/p2_release_aligned.png`, `figs/p2_outcome_end_aligned.png`.

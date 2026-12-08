# RoboJEPA probe, Phase 5: does the model use its action input? (action-flip test on real DROID)

Exploratory probe, real DROID video (the authors' held-out "setup room" episodes), RoboJEPA 22M 150k on the frozen
V-JEPA 2.1 ViT-G/384 encoder. No hardware of our own. Weights used under CC BY-NC-SA 4.0 on a rented GPU only.

**Question.** Phase 4 found that giving the model commanded vs measured motion changed nothing, and that its error
tracks how far the hand moved. Is the prediction driven by the action input at all, or mostly by the video
context? If the model ignores actions, no "commanded vs achieved" body-fault detector can be built on it.

Status: action spec and preregistration written and committed 2026-12-07 (610c6ef) before any perturbed rollout;
run the same day. Nothing was changed after the run.

## Step 0: the DROID action format, from the code (robo_jepa at f93106f)

Sources: `app/robo_jepa/datasets/robot_video_dataset.py` (`poses_to_diffs`, `load_element`),
`scripts/evals/eval_droid_holdout.py` (eval constants), `app/robo_jepa/embodiment_preprocessing.py`,
`app/robo_jepa/prop_embedding.py`, `app/robo_jepa/robo_jepa/models/predictor.py`,
`app/robo_jepa/world_model.py` (`compute_new_pose`), released `configs/released/wm-22m/config.json`.

- **Embodiment:** `franka` (id 0), `action_source="state_delta"`. This is the official eval's setting and the
  one Phases 1 and 2 used.
- **Step:** one model step = 12 raw frames at 15 fps = 0.8 s.
- **Source:** actions are not the recorded controller commands. They are finite differences of the recorded
  end-effector state, `observation/robot_state/cartesian_position` (xyz + euler xyz) and `gripper_position`,
  sampled at the step frames.
- **Layout per step j (7 values, then zero-padded to 64 = `action_dim`):**

| Index | Meaning | Units | Absolute or delta |
|---|---|---|---|
| 0, 1, 2 | end-effector x, y, z change, `p_{j+1} - p_j` | meters | delta |
| 3, 4, 5 | rotation change: euler xyz of `R_{j+1} R_j^T` | radians | delta (relative rotation) |
| 6 | gripper closedness change, `g_{j+1} - g_j` | closedness, 0 = open, 1 = closed | delta |
| 7 to 63 | zero padding | | |

- **Alignment:** action `a_j` takes frame `j` to frame `j+1`. Predicting frame `t+1` from context ending at `t`
  uses `a_t`.
- **Gripper:** index 6. Open = 0, closed = 1 for the state. In the action, closing gives a positive delta,
  opening a negative one, and "no change" is 0.
- **Normalization: none.** For `franka` the action preprocessor is plain zero-padding (`pad_preprocess`, the
  default). The predictor's `ProprioceptiveEmbedding` is a learned per-embodiment linear layer
  (`MultiEmbodimentLinear`, since `use_multiembodiment_proj` is true) with no mean or std. So the "model's own
  normalization" is the identity. Every perturbation below is applied to these raw values, and the same padding
  then feeds it to the model. No normalized value is edited by hand.
- **The model also gets the state.** It gets a separate state token: the absolute measured pose
  `[x, y, z, rx, ry, rz, g]`, also zero-padded to 64 (`state_dim`).
  - In the official rollout, which Phase 1 copies, the TRUE measured state is fed at every autoregressive step.
  - So at horizon k >= 2 the model is told the real pose at the frame it predicts from. This leaks the true
    motion up to step `t+k-1`, whatever the actions say.
  - Horizon 1 (0.8 s) has no such leak: the only state it sees is the context's.
  - This is why the decision rule's 0.8 s horizon is the clean test. Longer horizons are reported but are
    confounded by the state.

**Sanity check (Step 0):** condition A must reproduce the Phase 1 wrist-camera numbers on the same windows.

- **Pass:** same set of (episode, window) rows, and the mean wrist L1 per horizon within 0.001 of Phase 1.
- Phase 1 ran on an A40; a different GPU can shift bf16 rounding, so the per-window max difference is reported
  too.
- The script stops before the C rollouts if this fails.

## Step 1: preregistration

The full text is the header of `phase5_action_flip.py`. The statistics and decision rule are in
`phase5_analysis.py`, written and tested on synthetic data before any real run. Summary:

- **Windows:** the Phase 1 windows. 97 episodes, 2418 windows at stride 1, 6 context steps (4.8 s), horizons
  1 to 8 (0.8 to 6.4 s).
- **What is perturbed:** only the actions that drive predicted frames, `a_t .. a_{t+7}`. Context frames,
  context actions and all states stay true and identical across conditions.
- **A. True actions.**
- **B. Gripper flip, on event windows.**
  - Events use the Phase 2 definitions, unchanged: grasp = the gripper crosses 0.5 upward between steps
    `tau0-1` and `tau0`; release = crosses it downward.
  - Event window: any window whose predicted-step actions include the event action `a_{tau0-1}`.
  - Flip: the gripper delta is set to 0 over the event's run, meaning the consecutive steps around `tau0-1` with
    the same sign, inside the predicted span. That is "stay open" for a grasp and "stay closed" for a release.
  - Read at `k* = tau0 - t`, the prediction of the first frame past the crossing.
- **C. Arm shuffled:** arm dims 0 to 5 of `a_t .. a_{t+7}` come from a random window of a different episode.
  3 draws per window, seed 5. Gripper unchanged.
- **D. Null arm:** arm dims 0 to 5 set to 0. With no normalization, 0 is the raw "no motion" value. The holdout
  mean of the arm deltas is reported next to it. Gripper unchanged.
- **E. Time-shifted:** `a_j <- a_{j+4}`, all 7 dims, padded past the last valid action with that action.
- **Measures** (wrist primary, external reported):
  - error vs the real future;
  - sensitivity = mean distance(pred X, pred A) / mean error(A);
  - action benefit = mean(err C - err A) / mean(copy - err A).
- **Statistics:** per episode, then across episodes. Paired bootstrap over episodes (10,000 resamples, seed 0,
  95% CI). Also the fraction of windows where A beats C.
- **Decision:**
  - "Uses arm actions" if the action benefit under C at 0.8 s (wrist) is >= 0.25 with a CI excluding 0.
  - "Uses the gripper action" if, on grasp windows, err B - err A at `k*` (wrist) is > 0 with a CI excluding 0.
  - Otherwise "weak or no action use".

**Choices I made where the brief left room** (fixed now, not after results):

- **Context actions and states stay true.** Changing them would change the context, which the brief holds
  fixed.
- **D uses 0.** The brief's "dataset mean (zero motion in delta terms)" means 0 here, because there is no
  normalization.
- **B's decision horizon is `k*` per window,** pooled over all grasp windows. The `k* = 1` subset is reported
  too.
- **The decision is on grasp windows.** Release windows are reported but not part of the decision.

## Step 2: run

`run_phase5.sh` on one GPU:

- **Downloads:** the same files as Phase 1 (encoder 30.24 GB, predictor 0.10 GB, holdout 13.9 GB). Whole
  episodes are needed because windows run at stride 1.
- **GPU work:** about 7 rollouts over all windows, plus single rollouts for the gripper event windows. Phase 1's
  rollout took 218 s on an A40, so this should be about 30 minutes, inside the 1 GPU-hour budget.
- **Disk:** about 70 GB.

## Results (run 2026-12-07, one A40)

**Decision (preregistered rule): the model uses its arm actions AND its gripper action.** Both pass by a wide
margin. The rule's call is "uses arm actions and uses the gripper action".

- **Sanity check passed exactly.** Condition A reproduces Phase 1 on the same 2418 windows, with identical mean
  wrist L1 at every horizon; the largest per-window difference is 6e-8. A from the two passes is bit-identical.
- **Run:** 97 episodes, 2418 windows; 828 grasp event-windows (123 grasps) and 635 release event-windows (123
  releases), in 92 episodes. GPU rollouts 1960 s, script total 2537 s, peak 20.8 GB. The whole run script took 2747 s (46 min) including
  downloads; with environment setup, about an hour of pod time.
- **Numbers:** `results/phase5_numbers.json`. Raw per-window outputs: `results/phase5/`.

![Action flip](figs/p5_action_flip.png)

### Wrist camera (primary): error vs the real future, mean over episodes [95% CI]

| Condition | 0.8 s | 1.6 s | 3.2 s | 6.4 s |
|---|---|---|---|---|
| A true actions | 0.289 [0.285, 0.292] | 0.313 [0.309, 0.316] | 0.338 [0.334, 0.341] | 0.364 [0.361, 0.368] |
| C arm shuffled (3 draws) | 0.334 [0.330, 0.338] | 0.359 [0.355, 0.363] | 0.380 [0.376, 0.385] | 0.401 [0.397, 0.405] |
| D null arm | 0.335 [0.329, 0.340] | 0.367 [0.361, 0.373] | 0.397 [0.390, 0.403] | 0.430 [0.423, 0.436] |
| E shifted +4 steps | 0.344 [0.340, 0.349] | 0.374 [0.369, 0.379] | 0.402 [0.397, 0.408] | 0.409 [0.405, 0.414] |
| copy last frame | 0.358 [0.350, 0.365] | 0.405 [0.397, 0.412] | 0.451 [0.442, 0.459] | 0.500 [0.491, 0.508] |

| Measure (wrist) | 0.8 s | 1.6 s | 3.2 s | 6.4 s |
|---|---|---|---|---|
| **Action benefit, C** (decision: >= 0.25, CI > 0) | **0.66 [0.62, 0.71]** | 0.50 [0.47, 0.54] | 0.38 [0.35, 0.41] | 0.27 [0.25, 0.29] |
| Same formula, D | 0.67 [0.65, 0.69] | 0.59 [0.57, 0.61] | 0.52 [0.50, 0.54] | 0.48 [0.46, 0.50] |
| Same formula, E | 0.81 [0.77, 0.86] | 0.67 [0.63, 0.70] | 0.57 [0.55, 0.60] | 0.33 [0.32, 0.35] |
| Sensitivity, C | 0.53 [0.51, 0.54] | 0.53 [0.51, 0.54] | 0.50 [0.48, 0.51] | 0.44 [0.43, 0.45] |
| Sensitivity, D | 0.54 [0.52, 0.56] | 0.60 [0.58, 0.62] | 0.63 [0.62, 0.65] | 0.65 [0.63, 0.66] |
| Sensitivity, E | 0.60 [0.58, 0.61] | 0.61 [0.59, 0.63] | 0.61 [0.59, 0.63] | 0.49 [0.47, 0.50] |
| Windows where A beats C | 99.4% | 99.2% | 98.7% | 97.9% |

- **Reading it:**
  - At 0.8 s, shuffling the arm actions erases two thirds of the model's advantage over copying the last frame.
  - Changing the actions moves the prediction by about half as much as the prediction's own error.
  - True actions win in 99% of windows.
  - Zeroing the arm (D) and using the wrong time's actions (E) hurt about as much as, or more than, shuffling.
- **Longer horizons:** the benefit shrinks. That is expected, partly because from 1.6 s on the model is also fed
  the true measured pose (see Step 0), which carries the real motion whatever the actions say.

### Gripper flip (B), at the first frame past the crossing, wrist [95% CI]

| Event | err A | err B | B minus A | Sensitivity | Windows where B is worse |
|---|---|---|---|---|---|
| grasp ("stay open"), decision | 0.329 | 0.369 | **+0.040 [0.038, 0.043]** | 0.39 | 98.2% |
| grasp, only k* = 1 (117 windows) | | | +0.044 [0.041, 0.046] | | |
| release ("stay closed") | 0.361 | 0.397 | +0.035 [0.033, 0.038] | 0.33 | 97.8% |
| release, only k* = 1 (47 windows) | | | +0.044 [0.040, 0.048] | | |

Telling the model the gripper will not close (or not open) makes its wrist prediction clearly worse at the moment
the gripper actually moves. The wrist camera sees the fingers, so this is where the gripper action should matter.

### External camera (reported, not used for the decision)

- **The actions matter much less here.** Sensitivity to C is 0.20 at 0.8 s and 0.29 at 6.4 s (wrist: 0.53 and
  0.44). C adds 0.008 to the error at 0.8 s (wrist: 0.046). A still beats C in 96% of windows.
- **The gripper flip does nothing on this view:** B minus A is 0.000 for grasp and release, sensitivity 0.03.
- **The "action benefit" ratio is not meaningful on this view.** The model is worse than copying the last frame
  at every horizon (as in Phase 1), so the denominator is negative.

### Confounds and limits

1. **Off-distribution inputs.**
   - C, D and E pair the real video and pose with actions that do not match them. A worse prediction shows that
     the action changes the output, but part of the damage could come from the mismatch itself rather than from
     "following" the action.
   - D (a pause) and E (the same episode's own actions, 3.2 s later) are kinds of motion the model has seen, and
     they hurt as much as C. That argues against a pure mismatch effect, but does not rule it out.
2. **The state input leaks the true motion from 1.6 s on.** The official rollout feeds the measured pose at each
   step. So beyond 0.8 s these numbers understate how much the model relies on actions when the pose is unknown.
3. **The "action" is achieved motion, not a command.** For DROID, `franka` actions are differences of the
   measured pose. The model has learned "given how the hand actually moved, predict the view". It was never
   trained here on what the robot was *told* to do. (The commanded-pose embodiment exists; Phase 4 used it in
   sim.)
4. **Wrist camera geometry.** The wrist camera moves with the hand, so hand motion decides most of its next
   view. Strong action use on this view is partly a property of where the camera sits.
5. One model size (22M), one lab's held-out episodes, 0.8 s steps.

### What this means for a commanded-vs-achieved body-fault detector

- **The basic requirement holds.** The model does condition on its action input, strongly on the wrist view. A
  detector that feeds the commanded motion and compares the prediction with what the camera then shows is not
  ruled out by "the model ignores actions". It doesn't.
- **But this test shows why Phase 4 could not separate body from world.** When the hand does not move as
  commanded, prediction error rises, whatever the cause:
  - a weak motor (body), or
  - a push (world).

  The model reports that commanded and achieved motion differ. It has no separate signal for *why*.
- **So error alone cannot be the detector.** A body-fault detector would need a second ingredient that tells the
  two causes apart. One option: compare predictions under the commanded actions and under the measured
  (achieved) motion. That locates *how* the motion differed, but not yet *why*. Telling a weak joint from an
  external force would still need information about the body (for example, which joint lagged), which the image
  model does not provide.
- Simulation and real-data results agree: the model is a good "where will the hand and view be" predictor, not a
  body-vs-world attributor.

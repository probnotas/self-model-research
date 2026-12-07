# RoboJEPA probe, Phase 5: does the model use its action input? (action-flip test on real DROID)

Exploratory probe, real DROID video (the authors' held-out "setup room" episodes), RoboJEPA 22M 150k on the frozen
V-JEPA 2.1 ViT-G/384 encoder. No hardware of our own. Weights used under CC BY-NC-SA 4.0 on a rented GPU only.

**Question.** Phase 4 found that giving the model commanded vs measured motion changed nothing, and that its error
tracks how far the hand moved. Is the prediction driven by the action input at all, or mostly by the video
context? If the model ignores actions, no "commanded vs achieved" body-fault detector can be built on it.

Status: action spec and preregistration written 2026-12-07, before any perturbed rollout. Results below once run.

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

## Results

Not run yet.

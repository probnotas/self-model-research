# RoboJEPA probe, Phase 7: can RoboJEPA learn a new setting without forgetting the old one?

Exploratory test of the core of a lifelong-learning recipe on RoboJEPA itself: updating the world model on new data.
Real robot data only: DROID (old) and Stanford HYDRA (new, Franka, Open X-Embodiment). No hardware of our own.
Model: RoboJEPA 22M (`cooldown_22m_150k`) on the frozen V-JEPA 2.1 ViT-G/384 encoder, the PHASE5 action spec
(embodiment `franka`, measured state deltas, 0.8 s steps), wrist camera primary. Weights are CC BY-NC-SA 4.0 and are
used on a rented GPU only; no weights or fine-tuned checkpoints leave the pod.

Artem Zholus (RoboJEPA first author) said a lifelong recipe on top of RoboJEPA is an open question. This phase asks
the first part of it: does plain fine-tuning on a new setting forget the old one, and do replay, LoRA or a surprise
gate change that?

**Status: preregistration.** Everything below was written and committed before any training or test evaluation.
Results are appended under "Results" after the run, without changing anything above that line.

## 1. Data checks (done before writing code)

**HYDRA is not in RoboJEPA's training mix.**
- Paper (arXiv 2610.10515), Appendix B per-dataset table (p. 73) and its robot-id table: the Open X-Embodiment
  subsets are RT-1, Bridge, Bridge V2, QT-Opt, MT-Opt, RoboNet (Franka, Baxter, Sawyer, WidowX, Kuka), Language Table
  (real, sim), BC-Z and FMB. The word "HYDRA" does not occur in the paper.
- Code (robo_jepa at f93106f): every config under `configs/` (scaling, cooldown, released 22M) lists the same OXE
  subsets (`oxe/bc_z, bridge, bridge2, fmb, language_table(_sim), mtopt, robonet/*`, plus `qtopt`, `rt1`). No config
  names HYDRA. `Lerobot` there is `lerobot/single_arm_labeled` (SO-100/101 arms), not the LeRobot OXE ports.
- So HYDRA is unseen. (The Franka datasets it did see: DROID, RoboMind-Franka, Roboset, OXE-FMB, RoboNet-Franka.)

**DROID splits** (fixed before training; `p7_pick_droid.py`, seed 7):
- **Test (old):** the Phase 1 holdout, REAL lab, building "setup room": 97 usable episodes, 2,418 windows. Never
  trained on, by RoboJEPA or by us.
- **Replay pool:** 70 DROID training episodes (in RoboJEPA's training data, not in the holdout), drawn uniformly at
  random from the 38,250 success episodes in the public `manifest.json`, length >= 300 raw frames, from 10 labs.
  2,015 windows by Phase 1's definition (14-frame windows; about 2,900 7-frame training windows). 14.95 GB.
  `data/droid_p7_replay.json`.
- **Validation:** the next 14 such episodes, 401 windows, 5 labs. 3.73 GB. `data/droid_p7_val.json`.

**HYDRA** (`lerobot/stanford_hydra_dataset`, MIT license, LeRobot v3 copy of the OXE release): 570 episodes, 10 fps,
two 240x320 cameras (external `image`, `wrist_image`), 3 tasks (coffee with a Keurig, toast in an oven, dishes in a
rack). Episodes run 414 to 1,247 frames (51 to 155 steps of 0.8 s).
- **Split by episode, 70/10/20 within each task** (`data/hydra_p7_splits.json`, numpy `default_rng(7)`): train 399
  episodes (31,581 steps), val 57 (4,483), test 114 (8,960).

## 2. The HYDRA converter (`p7_convert_hydra.py`)

What the data is, checked on the full state/action table before writing the converter:
- `observation.state` (8) = `[x, y, z, rx, ry, rz, 0, gripper width (m)]`.
- The euler angles are scipy extrinsic `"xyz"`, the convention DROID and the RoboJEPA loader use. The space-frame
  relative rotation `R_{t+1} R_t^T` matches the recorded rotation action at correlation 0.93, 0.89 and 0.91 (x, y, z).
  The other conventions tried (`XYZ`, `zyx`, `ZYX`, and body-frame versions) give at most 0.4 on at least one axis.
- Positions are in meters: position change vs the action, correlation 0.86, 0.95, 0.89.
- Gripper width runs 0 to 0.081 m (Franka hand; 0.08 m = fully open), and the "open" command raises it.

What it writes (one episode directory in the RoboJEPA format, read by the official loader unchanged):
- **Frames:** only the 0.8 s step frames (source frames 0, 8, 16, ...), for both video and state. The loader then
  runs with `raw_fps = fps = 1.25`: frame step 1, `dt = 0.8 s` (asserted for every episode).
- **Cameras:** external `image` in DROID's "left" view slot, `wrist_image` as "wrist". The AV1 source is decoded by
  ffmpeg to RGB and re-encoded losslessly (libx264rgb, qp 0) at a declared 5/4 fps. Frame k shows state k
  (LeRobot's alignment; DROID's MP4s have one frame fewer than the state file).
- **State:** `cartesian_position = state[0:6]`; `gripper_position` = closedness = `clip(1 - width / 0.08, 0, 1)`
  (DROID: 0 open, 1 closed). Joints are zeros (not in this copy; state_delta does not read them).
- **Actions:** computed by the loader exactly as for DROID: xyz differences, euler xyz of `R_{j+1} R_j^T`, closedness
  difference.
- **Checks:** episode lengths match the timestamps; frame and state counts match; declared fps is exactly 5/4.
  On the pod, for 3 episodes, the loader's frames must equal the source frames normalized by hand (the eval crop is
  a no-op on 4:3 images). A synthetic smoke test (fake AV1 episodes split across files) passed locally.

## 3. Sanity checks and stop rules (run before any training)

1. **Phase 1 reproduction.** The frozen model, run from the cached features on the DROID holdout, must give the same
   2,418 (episode, window) rows as Phase 1 and the same mean L1 at every horizon within 0.001. Otherwise stop
   (exit 3), fix, rerun.
2. **HYDRA is harder.** Frozen teacher-forced 0.8 s wrist error and copy-last-frame error on HYDRA val and DROID val.
   "Harder for the model" = a higher model / copy-last-frame ratio on HYDRA val than on DROID val (scale-free; raw L1
   is reported too). If not, stop (exit 4) and report to the user before any training.

## 4. Conditions (encoder always frozen; only the predictor or adapters train)

| | Trains | On |
|---|---|---|
| 0 | nothing (frozen baseline) | |
| A | all predictor parameters | HYDRA train |
| B | all predictor parameters | each batch 12 HYDRA + 4 DROID replay (25%) |
| C | LoRA rank 8 on the predictor | HYDRA train |
| D | all predictor parameters | gated HYDRA windows only |
| E | all predictor parameters | gated HYDRA windows, 25% replay |

- **Gate (D, E).** The frozen model's teacher-forced 0.8 s wrist error of every HYDRA train window, compared with
  the 90th percentile of the same error over DROID val windows. A window is kept if it is above that threshold and
  part of a run of at least 2 consecutive above-threshold windows (consecutive starts in one episode). The kept
  fraction is recorded.
- **Training (identical for all conditions):**
  - Unit: a 7-frame window (6 context + 1) of 0.8 s steps, both views.
  - Loss: the model's own teacher-forced feature L1 (`compute_loss`, shift 1; `decode_state` is off). The
    pretraining recipe also had a 10-step rollout loss; we leave it out for budget (confound 1).
  - Optimizer: AdamW, betas (0.9, 0.95), weight decay 0.1, eps 1e-8, grad clip 1.0 (the RoboJEPA cooldown
    settings). Linear warmup over the first 10% of steps, then constant (the cooldown schedule is constant).
  - Batch 16 windows, bf16 autocast, fp32 master weights. Windows are drawn without replacement, reshuffled after
    each pass.
- **LoRA (C):** rank 8, alpha 16, on every `nn.Linear` inside the predictor's transformer blocks (attention q, kv,
  proj; MLP fc1, fc2). A is kaiming-uniform, B is zero, the rest is frozen.
- **Equal compute.** A to E all get N gradient steps. D and E are also run for `round(kept fraction x N)` steps
  ("D short", "E short"). Both versions are reported.
- **N** is fixed by a rule decided now and applied to a timing benchmark only, before any training result exists:
  the largest of {2000, 1500, 1000, 600} whose projected time for all training and evaluation fits 3.0 GPU-hours
  (the pod cap is 5). **Changed to 2.0 GPU-hours before any training, with the user's approval (section 9, item 4).**
- **Learning rate**, per condition, from {1e-5, 3e-5, 1e-4}, seed 0, using validation only. Pick the lowest HYDRA val
  wrist error among the rates with DROID val wrist forgetting under 5%; if none qualifies, the lowest HYDRA val
  error. D short and E short use D's and E's rate. The choices file (`results/phase7/p7_choices.json`) is
  committed and pushed before any test evaluation. The pod's final step refuses to run without the committed copy.
- **Seeds:** 3 per condition (0, 1, 2): window order, replay draws and LoRA init. Seed 0 at the chosen rate is the
  learning-rate-search run itself.

## 5. Metrics (test sets only, after the choices are frozen)

- **Test windows.** DROID: the holdout, all 2,418 14-frame windows (Phase 1). HYDRA: the test episodes, 14-frame
  windows at stride 4 (fixed now for budget, about 1,870 windows).
- **Rollout.** Phase 1's own function: horizon 1 teacher-forced, horizons 2 to 8 autoregressive, with true actions
  and measured states fed.
- **Gain (HYDRA):** `100 x (E_frozen - E_cond) / E_frozen`.
- **Forgetting (DROID holdout):** `100 x (E_cond - E_frozen) / E_frozen`.
- **Also reported:**
  - the errors as ratios to copy-last-frame;
  - at 0.8 s (horizon 1) and 6.4 s (horizon 8);
  - wrist camera (primary) and external camera.
- **Verdicts** use wrist, 0.8 s. At 6.4 s the fed measured state leaks the true motion (Phase 5), so it is
  reported, not judged.
- **Seed spread:** per-seed values and min to max.
- **Key plot:** gain (x) vs forgetting (y) per condition, every seed shown.

## 6. Preregistered hypotheses

Each verdict is computed on each seed and on the seed mean (seed s of a condition is paired with seed s of A).
- **Pass:** the criterion holds on the mean and on all 3 seeds.
- **Fail:** it fails on the mean and on all 3 seeds.
- **Inconclusive:** anything else.

If A's mean gain is not positive, H2 to H4 are inconclusive (the gain ratios are undefined).

- **H1:** full fine-tuning (A) forgets: DROID forgetting > 5%.
- **H2:** replay (B) keeps forgetting under 2% while keeping at least 80% of A's gain: forgetting_B < 2 and
  gain_B >= 0.8 x gain_A.
- **H3:** gating (D, equal steps) reaches at least 80% of A's gain using at most 50% of HYDRA windows:
  gain_D >= 0.8 x gain_A and kept fraction <= 0.5. D short is reported beside it as a secondary.
- **H4:** LoRA (C) forgets less than A at similar gain: forgetting_C < forgetting_A, judged only if mean
  gain_C >= 0.8 x mean gain_A. Otherwise H4 is inconclusive ("gain not similar").

No hypothesis, threshold, window set or metric changes after the test evaluation.

## 7. Budget and rules

- **GPU:** at most 5 GPU-hours on one pod. The encoder runs once per frame (feature cache); training and evaluation
  use the cached features.
- **Fixes:** if something is broken, fix it, note it here, and rerun everything it affects.
- **Downloads:** encoder 30.24 GB (approved 2026-12-05), DROID holdout 13.9 GB (Phase 1), DROID replay + val
  18.7 GB, HYDRA about 3.2 GB.

## 8. Known confounds, stated in advance

1. **No rollout loss.** Fine-tuning uses only the teacher-forced loss; the pretraining recipe also had a rollout
   loss, so 6.4 s numbers may move differently than they would under the full recipe.
2. **Replay source.** The replay pool comes from 10 DROID labs; the DROID test is one lab's held-out building.
   Forgetting is measured where neither we nor RoboJEPA trained.
3. **Camera slot.** HYDRA's external camera sits in DROID's "left" view slot and its images are natively 240x320
   (DROID's are 1280x720, cropped and resized to 240x320). Part of any "gain" may be adapting to image statistics,
   not dynamics.
4. **Gate.** The gate uses wrist error only, and DROID val is from other labs than the test building.
5. **One step budget N** for all conditions. More steps could change the ranking.
6. **Gripper conversion.** HYDRA's width-to-closedness conversion is ours (linear, 0.08 m = open).

## 9. Fixes during the run (logged as they happen; nothing above was changed)

1. **DROID download retries** (`fetch_holdout.py`). One replay file download died with a BrokenPipe. The fetcher
   now retries each file up to 6 times and checks its size. Already-finished files were kept. No data changed.
2. **HYDRA video placement** (`p7_convert_hydra.py`). On the real data the LeRobot per-episode video metadata is
   wrong at file boundaries: the last episode listed for each mp4 file actually starts the next file (e.g. image
   file 0 has 97,352 frames but its metadata claims 97,877; file 1's first listed episode starts at 52.5 s = the
   525 frames of that missing episode). Each camera's files, read in order, hold exactly the dataset's 358,234
   frames, all episodes back to back in episode order. The converter now places episodes cumulatively, reports
   which episodes the metadata would have misplaced, and asserts from the pixels that episode boundaries are scene
   cuts (frame difference at boundaries vs within episodes). Nothing had been trained or cached from HYDRA before.
   On the real data: the metadata timestamps agree with the cumulative placement for every episode (only the file
   assignment overflows). Boundary jump / median in-episode jump: external camera median 19.4, 568 of 569 boundaries
   above 3x; wrist median 4.7, 566 of 569 above 3x, and 0.09% of in-episode jumps exceed the median boundary jump.
   My first check (median ratio > 5) was too strict for the wrist view, whose start and end frames look alike; it
   was replaced by "at least 99% of boundaries above 3x and under 1% of in-episode jumps above the median boundary
   jump", which both cameras pass.
3. **HYDRA frame-count check** (`p7_cache.py --check-video`). The loader's frames equal the source frames exactly
   (max difference 0.0000 in normalized units), but it keeps T - 1 of T frames: with video and state both T long
   there are T - 1 actions, and the loader trims to that. DROID's mp4s are already one frame short of the state
   file, so it loses nothing there. Each HYDRA episode therefore uses its first T - 1 step frames. The check
   required equal counts; it now allows exactly this one-frame trim. No data or model changed.
4. **Training budget for the N rule cut from 3.0 to 2.0 GPU-hours** (user-approved, 2026-12-10, before prep ran,
   so before the timing benchmark and before any training). Reason: the pod had already used about 2 GPU-hours on
   the env install over the network volume, three fix-restarts and caching; 3.0 more hours of training and
   evaluation would have exceeded the 5 GPU-hour cap. Only the step count N can change because of this.
5. **Split-file key** (`p7_lifelong.py prep`). The info printout summed every value of the split file, including its
   `_note` text, and crashed before any check ran. It now uses train/val/test only. No data changed.
6. **Cache reading** (`p7_lifelong.py`). The feature caches were memory-mapped; on the pod's network volume each page
   fault is a network round trip, and sanity check 2 stalled at 20% CPU with the GPU idle. Each cache is now read
   into RAM in one sequential pass (the pod has 1 TB). Same bytes, same results; sanity check 1 had already passed
   (max mean difference from Phase 1: 0.000003) and is rerun.
7. **Compute cap raised; design unchanged** (user decision, 2026-12-10, before any training). The timing benchmark
   (0.65 s per training step, 0.10 s per rollout window) projected 6.64 GPU-hours for training and evaluation even at
   the smallest step count, so no N fits the 2.0 (or the original 3.0) hour budget and the rule falls back to its
   smallest value, **N = 600** (N_short = 431 for D and E short). This is the same N the original 3.0-hour rule gives.
   The user chose to run the preregistered design as written and accept the extra GPU time (about 10.5 GPU-hours for
   the whole pod session, over the 5-hour cap in the brief) rather than cut conditions. Nothing else changes.
   The finished prep is reused on restart rather than rerun.
8. **LoRA initialization** (`p7_lifelong.py`). The first LoRA search run crashed: the seeded CPU random generator
   cannot fill a tensor that already lives on the GPU. The LoRA A matrix is now drawn on the CPU with the same seeded
   generator and then moved to the GPU (same rank 8, alpha 16, Kaiming init, zero B). The six finished search runs
   (A and B) are unaffected and kept.

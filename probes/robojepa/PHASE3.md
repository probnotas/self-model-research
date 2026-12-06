# RoboJEPA probe, Phase 3: can we run a forgetting experiment, and can we bridge to simulation?

Exploratory probe. No hypotheses, no claims, no tuning. This phase used no GPU. It read the official repo at
commit `f93106f` and the public Open X-Embodiment bucket, and ran one MuJoCo render on a laptop CPU. Every cost
below that is not marked "measured" is an estimate. Checked 2026-12-06.

## Short answer

- **Forgetting experiment: feasible.** Stanford HYDRA is a public Franka dataset that is not in RoboJEPA's training
  mix and has the same two camera views as the DROID eval at the same 240x320 size.
  - A 20 GB slice (about 190 episodes) fits under our download cap.
  - With the official recipe, a fine-tune with enough steps to matter takes about 3 GPU hours on one A40. That is
    over the 2-hour check-in, so it needs your OK. Estimated total: about 4.5 A40 hours, roughly $2 to $3.
  - We must write one converter ourselves, from HYDRA's format to RoboJEPA's.
- **Sim bridge: the data side works.** A Franka Panda from MuJoCo Menagerie renders into one episode in the exact
  DROID file layout, on a laptop in 24 s. It passes every format check we could run without a GPU.
  - Run through RoboJEPA in Phase 3b (section 5): on 20 plain sim episodes, the model beats copying only on the
    wrist view from 1.6 s ahead, and by less than on real data. Elsewhere it loses.
  - The authors' own simulator route (RoboCasa) needs about 23 GB of assets, and its setup step failed on our pod
    in Phase 1.

## 1. Which datasets RoboJEPA has already seen

From the 22M training config (`configs/scaling/high_compute_cooldown/22m.yaml`) and `docs/data.md`, the mix is:

- DROID, every lab except the REAL "setup room" holdout;
- Roboset, RoboMind (Franka and AgileX), LeRobot SO-100/101, SOAR, RoboCasa (simulation), 1X, AgiBot;
- Open X-Embodiment subsets: RT-1, BC-Z, FMB, QT-Opt, MT-Opt, Bridge v1 and v2, RoboNet, Language Table (real
  and sim).

Any other dataset is unseen in the sense needed here. The RoboJEPA paper does not discuss forgetting or continual
learning (Phase 0).

## 2. Unseen Franka datasets, measured

Sizes are the sum of object sizes in the public bucket `gs://gresearch/robotics/<name>/0.1.0/`. Episode counts
and fields come from each dataset's own `dataset_info.json` and `features.json`. I only checked Franka datasets,
because a Franka with end-effector pose and gripper can use the `franka` embodiment slot (id 0) that the DROID
eval uses. Any other robot would need a new slot, and the new slot's projection would start untrained.

| Dataset | Size | Episodes | External camera | Wrist camera | State has EE pose + gripper |
|---|---|---|---|---|---|
| **Stanford HYDRA** | 77.8 GB | 570 | 240x320 | 240x320 | yes (xyz, quaternion, euler, gripper) |
| IAM Lab CMU pickup-insert | 54.0 GB | 631 | 360x640 | 240x320 | 20-D, fields not read |
| VIOLA | 11.2 GB | 150 | 224x224 | 224x224 | yes (4x4 pose matrix, gripper) |
| UT Austin MUTEX | 22.3 GB | 1,500 | 128x128 | 128x128 | 24-D, fields not read |
| Austin SAILOR | 20.2 GB | 240 | 128x128 | 128x128 | yes |
| Austin Sirius | 7.0 GB | 559 | 84x84 | 84x84 | yes |
| NYU Franka play | 5.6 GB | 456 | 128x128 (2 views) | none | 13-D, fields not read |
| TACO-Play | 51.3 GB | 3,603 | 150x200 | 84x84 | 15-D, fields not read |
| FurnitureBench | 123.5 GB | 5,100 | 224x224 | 224x224 | 35-D, fields not read |
| TOTO | 137.1 GB | 1,003 | 480x640 | none | 7-D, fields not read |

Full listing: `results/phase3_unseen_datasets.txt`.

**HYDRA is the closest match.** Its two views have exactly the DROID eval's crop size. Its state already contains
end-effector xyz, euler angles and the gripper, the inputs `franka` uses.

- It is 77.8 GB in 350 files ("shards"), about 0.17 GB and 1.6 episodes each. Taking about 120 shards gives about
  20 GB and about 190 episodes, under the download cap.
- **Not checked yet:**
  - HYDRA's recording rate and episode lengths. These set how many 0.8 s steps each episode gives.
  - Whether its euler convention and gripper scale match DROID's. The gripper is 3 numbers, not 1.
  - Its license.

  All three can be checked from one 0.17 GB shard on the pod.
- VIOLA is the fallback that fits whole under the cap (11.2 GB). But its 224x224 images would need resizing to
  240x320, which is a second change on top of the new scene.

## 3. Forgetting experiment: what it would take

**Shape of the experiment.**

1. Measure error on two sets: the 102-episode DROID holdout ("old") and a held-out part of HYDRA ("new").
2. Fine-tune the 22M predictor (`cooldown_22m_150k`) on the rest of HYDRA.
3. Measure the same two sets again.
4. Forgetting is the rise in DROID-holdout error. Learning is the fall in HYDRA error.

Phase 1 already gives the "old" baseline at horizons 1 to 8.

**What the official code supports** (`docs/training.md`, read for this phase):

- Resuming from a released checkpoint works: `load_checkpoint: true`, `read_checkpoint`, non-strict loading.
- Training runs on one GPU with `python -m app.main --fname <config> --debug`.
- **The encoder runs on every training batch.** Nothing is cached: each sample pushes 16 frames x 2 views through
  the 2B ViT-G, with a random resized crop each time.
- The 22M cooldown recipe used 64 GPUs (8 nodes x 8) for 100k steps, at 1 to 4 clips per GPU, with a constant
  learning rate of 5e-5 and a 10-step rollout loss. We would run a tiny fraction of that.

**Work we must do ourselves:**

- A converter from HYDRA's RLDS/TFRecord format to RoboJEPA's episode format (`data.h5` plus one mp4 per camera).
  The repo ships converters for DROID and AgiBot only. Estimate: a few hours of coding plus checking.
- A config for one A40 instead of SLURM with S3 paths.

**Cost estimate for one A40.** These are estimates built on one measured rate. In Phase 1 the encoder ran at
7,358 frames in 157 s, about 47 frames/s. One training clip is 32 frames, so about 0.7 s of encoding.

| Item | Estimate |
|---|---|
| Environment setup (measured in Phase 1) | about 16 min |
| Downloads: encoder 30.2 GB, DROID holdout 13.9 GB, HYDRA slice 20 GB | about 6 min at Phase 1's speed |
| Conversion of about 190 HYDRA episodes | about 10 to 20 min |
| Error before fine-tuning: DROID holdout (12.4 min measured) plus the HYDRA held-out part | about 20 min |
| Fine-tune: 2,000 steps x 8 clips = 16,000 clips, at about 0.7 s of encoding each, plus predictor time (not measured) | **about 3 to 3.5 h** |
| Error after fine-tuning, both sets | about 20 min |
| **Total** | **about 4.5 to 5 A40 hours**, roughly $2 to $3 at $0.40 to $0.50 per hour |

- 2,000 steps x 8 clips is a placeholder size, not a tuned choice. Fewer steps cost less but may not move anything.
- **Cheaper variant, but it changes the recipe.**
  - Encode every HYDRA frame once with a fixed crop and cache the features. Then train the predictor on the
    cache.
  - With a fixed crop, encoding is one pass (minutes), and the fine-tune likely drops to under an hour.
  - It drops the official random-crop augmentation, and the training loop would need our own code path. That is
    a spec change, so it is listed here and not chosen.
- **Disk:** a volume of at least 100 GB covers the 64 GB of downloads, the env and the conversion.
- **License:** fine-tuned weights derive from CC BY-NC-SA 4.0 weights, so they stay on the pod or a private disk,
  never in the public repo.

## 4. Sim bridge

**Options.**

- **RoboCasa (the authors' own sim route).** The repo has an env server and four planning tasks with a
  Franka-on-Omron robot. But RoboCasa is in the training mix, so it is not new to the model. Its kitchen assets
  are about 23 GB, over the download cap, and the RoboCasa step of the authors' setup script failed on our pod in
  Phase 1.
- **MuJoCo Menagerie Franka Panda (chosen for the smoke test).** It is the same arm as DROID and is not in any
  training data as rendered images. It needs our own scene, cameras and controller.

**Smoke test, run** (`sim_smoke_menagerie.py`, Menagerie commit `526cc49`, MuJoCo 4.1.0, laptop CPU, 24 s).

- **Scene:** a table, a red cube and two cameras.
  - An external camera, "left", in front of and beside the arm.
  - A wrist camera on the hand.
  - Placement is a rough imitation of DROID. It was not matched to DROID's camera calibration.
- **Motion:** one scripted pick, driven by a simple inverse-kinematics controller: hover, descend, close, lift,
  carry, release.
- **Output:** one episode written in the DROID layout. Checks, from `results/sim_smoke/smoke_checks.json`:

| Check | Result |
|---|---|
| Video size and rate | 320x240 at 15 fps, both views |
| mp4 has one frame fewer than the state file (the DROID convention) | yes, 240 vs 241 |
| Length | 20 steps of 0.8 s; the loader needs at least 16 |
| End-effector roll | median 3.14 rad, as in DROID ("roll near plus or minus pi") |
| Gripper | 0 open; 0.48 when closed on the 4.4 cm cube |
| Arm motion per 0.8 s step | median 0.018 m in z, max 0.164 m; DROID's 99th percentile is about 0.2 m |
| The pick worked | the cube rose 0.18 m and ended 0.25 m from its start |

All 20 steps of both views are in `figs/p3_sim_smoke_frames.png`. No frame was picked.

**Not done in this smoke test:** the official loader and the model. Both were run later, in Phase 3b (section
5): the official loader read all 20 plain sim episodes without error. The renders look clearly synthetic (flat
colors, checker floor, no clutter), and section 5 measures what that does to the model.

## 5. Sim baseline on the GPU (Phase 3b, run 2026-12-06)

**Question:** on plain simulated episodes, does RoboJEPA 22M beat "copy the last frame", as it does on the real
wrist camera?

**What was run:**

- **Episodes:** 20 plain Menagerie episodes from `sim_plain_episodes.py`, run on a laptop CPU.
  - No body change and no world event.
  - Each episode is the same scripted pick. Only the cube start and the carry direction vary, drawn with numpy
    `default_rng(0)` from ranges fixed before any model output existed.
  - All 20 picks lifted the cube (0.18 m). Per-episode checks are in `results/sim_plain/checks.json`.
- **Model run** (`run_sim_baseline.sh`): `phase1_imagination.py` with the same model, settings, windows and copy
  baseline as Phase 1.
  - The one change is a new flag, `--no-holdout-filter`, so the script reads every episode in the folder instead
    of only the DROID holdout.
  - Each episode is 20 steps, which gives 7 windows. That is 140 windows in total.

**Cost (measured):**

- One A40. The run itself took 139 s: model load 54 s, encoding 18 s, rollouts 16 s. Peak memory was 10.2 GB.
- Pod time was about 20 minutes, mostly environment setup, with the 30 GB encoder downloading alongside it.
- This pod had only a 50 GB disk, which was enough. 39 GB were used.

**Result** (`figs/p3b_sim_vs_real_ratio.png`, `results/phase3b_numbers.json`). Model error divided by
copy-last-frame error, mean and 95% CI over episodes. Below 1 means the model beats copying.

| Horizon | External, sim (20) | External, real (97) | Wrist, sim (20) | Wrist, real (97) |
|---|---|---|---|---|
| 1 (0.8 s) | 2.18 [2.13, 2.22] | 1.27 [1.25, 1.29] | 1.11 [1.10, 1.12] | 0.81 [0.80, 0.82] |
| 2 (1.6 s) | 1.66 [1.63, 1.70] | 1.17 [1.15, 1.19] | 0.99 [0.98, 0.99] | 0.78 [0.77, 0.79] |
| 4 (3.2 s) | 1.28 [1.25, 1.32] | 1.09 [1.07, 1.10] | 0.91 [0.90, 0.92] | 0.75 [0.74, 0.76] |
| 8 (6.4 s) | 1.23 [1.18, 1.28] | 1.04 [1.02, 1.05] | 0.85 [0.84, 0.87] | 0.73 [0.72, 0.74] |

- **Wrist camera:**
  - At 0.8 s the model is 11% worse than copying on sim, where on real data it is 19% better.
  - From 1.6 s on it beats copying on sim too, by 15% at 6.4 s, against 27% on real data.
- **External camera:**
  - Copying is a very strong baseline in this sim scene. Copy error at 0.8 s is 0.087, against 0.138 on real data:
    the rendered scene is plain and mostly static.
  - The model's own error is close to its real-data level: 0.188 on sim against 0.173 on real data.
  - So the model loses to copying by a factor of 2.2 at 0.8 s, against 1.27 on real data.
- **Absolute error:** the model's wrist error on sim is 0.305 at 0.8 s and 0.445 at 6.4 s, against 0.289 and 0.364
  on real data.

**Read plainly:** the bridge is only partly usable as it stands.

- The wrist view at 1.6 s and beyond is the only place where the model beats copying on sim. There, any
  body-vs-world comparison would start from a weaker model than on real data.
- The external view and the 0.8 s wrist prediction lose to copying. Error there says little beyond "the picture
  moved".
- We did not test why. Candidates are the flat rendering, the camera placement (not matched to DROID), and the
  scripted, very smooth motion.

## 6. A scene closer to DROID (Phase 3c, run 2026-12-06)

You chose to make the sim scene closer to DROID before the body-vs-world test. Everything below is simulation.

**How the changes were chosen:**

- From real frames, never from model output. I pulled frames from 3 holdout episodes (seeded random draw, numpy
  `default_rng(2027)`; external "left" and wrist camera, at 20%, 50% and 80% of each episode).
- The camera placement was adjusted over 3 rounds of render-and-compare against those frames, before any model
  run.
- The motion settings were adjusted against DROID's published per-step motion statistics.
- The model was then run once, and nothing was changed after seeing its output.

**What changed from 3b** (`sim_droidlike.py`):

1. **Gripper:** a Robotiq 2F-85 (what DROID uses) instead of the Franka hand. Its black fingers now fill the
   lower part of the wrist image, as in DROID.
2. **Video shape:** 16:9 at 640x360, like DROID's 1280x720. The official transform then squashes it to 240x320
   exactly as it does real frames. 3b rendered 4:3 directly.
3. **Wrist camera:** behind the gripper base and off to one side, tilted toward the fingers; 68 deg vertical
   field of view.
4. **External camera:** behind and beside the robot base, looking across the desk; 70 deg.
5. **Room:** a white desk, gray floor and walls, a dark monitor, a chair-like block, a black mug, a pen and a dark
   board. Clutter positions are jittered per episode. Softer light, with one shadow-casting lamp.
6. **Motion:** closer to human teleoperation.
   - Each episode starts from a random pose, with a random wrist yaw and small tilts.
   - It has waypoint errors and corrections, random pauses and speeds, and a slow hand drift.
   - It ends with a retreat to a random pose.

**Checks** (`results/sim_droidlike/checks.json`):

- All 20 picks lifted the cube (0.16 to 0.18 m). Episodes are 18 to 22 steps; the DROID holdout median is 29.
- Motion per 0.8 s step, |change|, median / 99th percentile:

| | x | y | z | rotation x | rotation y | rotation z |
|---|---|---|---|---|---|---|
| Sim, DROID-like (m or rad) | 0.011 / 0.154 | 0.017 / 0.303 | 0.028 / 0.161 | 0.029 / 0.233 | 0.028 / 0.203 | 0.044 / 0.587 |
| DROID (droid.md) | 0.018 / 0.177 | 0.024 / 0.203 | 0.029 / 0.199 | 0.037 / 0.358 | 0.041 / 0.318 | 0.058 / 0.457 |

  - Typical sim motion is still a little smaller than DROID's, except in z.
  - The largest y and z-rotation steps are larger than DROID's.
- Frames of episode 0 (the first of the seeded draw, every step, both views): `figs/p3c_droidlike_frames.png`.

**Model run:** the same as 3b (`SIM=droidlike ./pod.sh run run_sim_baseline.sh`), on the same A40 pod. It took
125 s, with a peak of 10.7 GB, over 20 episodes and 136 windows.

**Result** (`figs/p3c_sim_vs_real_ratio.png`, `results/phase3c_numbers.json`). Model error divided by copy error,
mean [95% CI over episodes]:

| Horizon | External, 3b | External, 3c | External, real | Wrist, 3b | Wrist, 3c | Wrist, real |
|---|---|---|---|---|---|---|
| 1 (0.8 s) | 2.18 | 2.80 [2.66, 2.94] | 1.27 | 1.11 | 0.97 [0.96, 0.98] | 0.81 |
| 2 (1.6 s) | 1.66 | 2.20 [2.10, 2.30] | 1.17 | 0.99 | 0.90 [0.89, 0.91] | 0.78 |
| 4 (3.2 s) | 1.28 | 1.88 [1.78, 1.98] | 1.09 | 0.91 | 0.87 [0.86, 0.88] | 0.75 |
| 8 (6.4 s) | 1.23 | 1.68 [1.60, 1.75] | 1.04 | 0.85 | 0.86 [0.85, 0.87] | 0.73 |

- **Wrist camera: better.** The model now beats copying at every horizon, including 0.8 s, where it lost in 3b.
  - It is 3% better than copying at 0.8 s and 14% at 6.4 s. On real data it is 19% and 27%.
  - Long-horizon wrist results barely moved from 3b.
- **External camera: worse.**
  - The model's own error went down, to 0.147 at 0.8 s against 0.188 in 3b and 0.173 on real data.
  - But copying became much easier: copy error is 0.053, against 0.087 in 3b and 0.138 on real data. In this
    view the robot is small and nothing else moves, so consecutive frames are nearly identical.
  - In the real lab there is more change between frames. We did not measure what it is; camera noise, lighting
    and people are possibilities.
  - So the model-over-copy ratio on this view mostly measures how static the scene is.
- **What this means for the body-vs-world test:**
  - The wrist view is now usable at every horizon, though with a smaller margin over copying than on real data.
  - The external view should not be used as a surprise signal in this sim: copying beats the model by 1.7 to 2.8
    times.

## Files

- `sim_smoke_menagerie.py`: the render and format checks. Usage: `python sim_smoke_menagerie.py
  <mujoco_menagerie>/franka_emika_panda`.
- `results/sim_smoke/`: the episode (`dataset_index.csv`, `ep0/data.h5`, `ep0/recordings/MP4/{left,wrist}.mp4`)
  and `smoke_checks.json`.
- `results/phase3_unseen_datasets.txt`: the bucket listing behind the table in section 2.
- `figs/p3_sim_smoke_frames.png`.
- Phase 3b: `sim_plain_episodes.py` (the 20 episodes; the data itself is git-ignored and is regenerated by this
  script), `run_sim_baseline.sh` (`SIM=plain` or `SIM=droidlike`), `make_figs_phase3b.py` (also makes the 3c figure), `results/sim_plain/` (per-window errors, per-episode
  metadata, run summary, episode checks; the run log `run_sim.log` is kept locally, not committed, as `*.log` is git-ignored), `results/phase3b_numbers.json`, `figs/p3b_sim_vs_real_ratio.png`.
- Phase 3c: `sim_droidlike.py` (scene and 20 episodes; data git-ignored, regenerated by
  `python sim_droidlike.py <mujoco_menagerie root> --n 20 --fig`), `results/sim_droidlike/`,
  `results/phase3c_numbers.json`, `figs/p3c_droidlike_frames.png`, `figs/p3c_sim_vs_real_ratio.png`. Menagerie
  models used: `franka_emika_panda/panda_nohand.xml` and `robotiq_2f85/2f85.xml` at commit `526cc49`.

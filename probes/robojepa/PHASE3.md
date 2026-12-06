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
  - It has not been run through RoboJEPA yet. That needs a pod for about 40 minutes.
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

**Not done:**

- The official loader was not run on this episode (it needs the pod's environment).
- RoboJEPA has not seen these frames, so there is no imagination error on sim yet.
- The renders look clearly synthetic: flat colors, checker floor, no clutter. How far that is from DROID, for the
  model, is the first thing to measure.

**Cost to run it through RoboJEPA:** about 40 min of A40 time. That is setup (about 16 min) plus downloads (30 GB
encoder, about 3 min) plus encoding and rollout of a few rendered episodes (minutes). Under the 2-hour check-in.

## Files

- `sim_smoke_menagerie.py`: the render and format checks. Usage: `python sim_smoke_menagerie.py
  <mujoco_menagerie>/franka_emika_panda`.
- `results/sim_smoke/`: the episode (`dataset_index.csv`, `ep0/data.h5`, `ep0/recordings/MP4/{left,wrist}.mp4`)
  and `smoke_checks.json`.
- `results/phase3_unseen_datasets.txt`: the bucket listing behind the table in section 2.
- `figs/p3_sim_smoke_frames.png`.

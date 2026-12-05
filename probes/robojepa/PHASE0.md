# RoboJEPA probe, Phase 0: what exists and what it costs

Exploratory probe. No hypotheses, no claims. Simulation-free here: this phase only read public pages and file
headers. Nothing over 20 GB was downloaded and no GPU pod was started. Checked 2026-12-04.

## Sources (official only)

- Paper: arXiv 2610.10515, "RoboJEPA: Scaling Robotic Latent World Models", Zholus et al., Meta FAIR.
- Code: github.com/facebookresearch/robo_jepa (created 2026-10-08, last push 2026-10-09).
- Weights: dl.fbaipublicfiles.com/robojepa/... (linked from the repo README).
- Encoder: dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitG_384.pt (linked from the RoboJEPA README and
  github.com/facebookresearch/vjepa2).
- Data: DROID raw 1.0.1 in the public bucket gs://gresearch/robotics/droid_raw/1.0.1.

File sizes below are HTTP Content-Length values. Episode counts come from the DROID metadata files.

## 1. Licenses

- **RoboJEPA code: CC BY-NC-SA 4.0** (repo LICENSE and README). The README applies it to "this project". The weights
  are linked from that README, and no separate weights license is given, so treat the weights as CC BY-NC-SA too.
  - Research use: allowed (non-commercial).
  - Publishing results: allowed, with attribution.
  - Redistribution: anything we redistribute that derives from the code or weights (code, checkpoints, fine-tuned
    weights) must be non-commercial, share-alike and attributed. We will not redistribute weights. Fine-tuned
    weights from Phase 3 should stay off the public repo.
- Third-party code inside the repo keeps MIT or Apache 2.0 (THIRD_PARTY_NOTICES.md).
- **V-JEPA 2.1 encoder:** the facebookresearch/vjepa2 repo is MIT ("the majority", with three Apache 2.0 files).
  No separate weights license is stated.
- **DROID:** public bucket, no login. Its license (CC BY 4.0 per the DROID project, from memory) was not re-checked
  in this phase.
- **Paper:** CC BY 4.0 on arXiv.

## 2. Checkpoints, and what "22M" means

**"22M" is the predictor only.** All RoboJEPA models share one frozen V-JEPA 2.1 ViT-G/16 encoder at 384
resolution: 2B parameters, 1664-dim features. The README says the models "differ in predictor size".

| Model | Width x depth | Final checkpoint (paper's real-robot one) | File size |
|---|---|---|---|
| 22M | 512 x 7 | 150k | 0.10 GB |
| 50M | 640 x 10 | 120k | 0.21 GB |
| 100M | 768 x 14 | 150k | 0.42 GB |
| 300M | 1024 x 24 | 300k | 1.24 GB |
| 1B | 1536 x 40 | 300k | 4.07 GB |
| 2B | 2048 x 40 | 450k | 7.44 GB |
| 4B | 2560 x 52 | 300k | 15.07 GB |
| 8B | 3072 x 72 | 300k | 29.99 GB |
| 8B DROID 3-view 720p finetune | same as 8B | from 200k or 300k | 29.99 GB |

- Every intermediate training checkpoint is also released (7 to 12 per size). Each size has one `config.json`.
- **Encoder file `vjepa2_1_vitG_384.pt` is 30.24 GB.** That is over our 20 GB cap.
  - It is a full training checkpoint. Its key names, read from the first 3 MB of the archive, include `encoder`,
    `target_encoder`, `predictor`, `opt` and `scaler`, and the tensors are fp32.
  - RoboJEPA's `build_encoder` loads only `target_encoder` (with `mmap=True`), so about 8 GB of the file is used
    (2B x 4 bytes, estimated).
  - The file is a stored (uncompressed) zip on a server that accepts HTTP range requests. So the 30 GB could be
    avoided by fetching only the `target_encoder` tensors. I have not tried it.
  - The simple route is to download the whole file on the pod and delete it after the run.
- **Smallest full model = 0.10 GB predictor + 30.24 GB encoder file (about 8 GB used).**
- The optional video decoder (DiT over Cosmos tokens) is not needed for imagination error.

## 3. Inputs

| Item | Paper and released code |
|---|---|
| Cameras | Variable number per batch. The DROID eval uses 2 views: one external (left or right) plus the wrist camera. The real-robot setup uses one left external camera plus the wrist. Config `num_views: 2`, `view_map` has 7 slots. |
| Resolution | Training uses 240x320 and 480x640, cropped. The DROID eval crops to 240x320, which gives a 15x20 token grid per frame per view with 16x16 patches. The 8B finetune uses 720x1280. |
| Frames per clip | 16 (`num_frames: 16`). Attention looks back at most 8 steps (`local_attn_window`). |
| Proprioception | One state token per step. Each embodiment has its own linear projection, zero-padded to 64-D. For DROID (`franka`): end-effector xyz + euler + gripper (0 = open, 1 = closed), 7-D. **Not normalized.** |
| Action | One action token per step, 64-D padded. Default `state_delta`: the difference of consecutive states (xyz delta, relative rotation as euler, gripper delta). Some datasets use the raw controller stream (`action_key`) instead, with a zero state. |
| Control / world-model rate | The step rate is set per dataset. The DROID holdout eval uses one step per 12 raw frames at 15 Hz = **0.8 s per step (1.25 Hz)**. The paper text says "5 Hz" for its main setup. Other datasets in the mixture run at 1 to 10 Hz. |
| Imagination error | Per-token L1 between predicted and encoder features, from a 10-step autoregressive rollout. Steps 1 to 9 are reported, which is 7.2 s of horizon on DROID. Our horizons 1, 2, 4 and 8 fit inside it. |
| Embodiment ids | 26 ids for 12 platforms. For a 7-D end-effector delta at inference, the README's action-space doc says the ids for Franka (DROID, Roboset, RoboMind, FMB), WidowX/Bridge, Google, Kuka, RoboNet and SO-101 are consistent with training. Joint-space, AgiBot, AgileX and 1X ids are "No". |

## 4. Datasets

Training mixture (paper Table 1): 2.87M episodes, 15,022 h of video (6,692 h with actions), from 23 public
datasets:

| Dataset | Episodes | Robot |
|---|---|---|
| DROID | 92k | Franka |
| Roboset | 73k | Franka |
| RoboMind | 35.3k | Franka, AgileX |
| LeRobot | 21.5k | SO-101 |
| RoboCasa365 | 32k | Franka + Omron (sim) |
| 1X | 23.5k | 1X humanoid |
| AgiBot World | 167.5k | AgiBot |
| Open X-Embodiment (9 subsets) | 2.43M | 8 platforms |

- The repo ships converters only for **DROID** and **AgiBot World** (the AgiBot one is gated on Hugging Face). The
  README says "Converters for the other datasets will follow."
- **Held-out eval set: DROID REAL lab, building "setup room".** The scaling runs exclude it from training
  (`eval_droid_holdout.py`). I counted it from the public metadata:
  - **102 episodes: 70 success, 32 failure.**
  - **13.9 GB** without the SVO and stereo files.
  - Median length 342 steps at 15 Hz (about 23 s); range 105 to 2533.
  - Tasks are mostly "move object" (53) and "pen in cup" (46).
  - Index: `data/droid_holdout_setup_room.json`.
- The whole REAL lab is 5,089 episodes and 461 GB (without SVO/stereo). The other DROID labs are larger.
- RoboCasa eval scenes need the RoboCasa simulator plus about 23 GB of kitchen assets. Phase 1 does not need them.
- DROID raw already separates `success/` and `failure/` episodes, and each episode's metadata has a `success`
  flag. The gripper position is in `trajectory.h5`.
- Sizes for the other training datasets were not checked in this phase. That is Phase 3 work.

## 5. Fine-tuning on new data

- **Supported in principle.**
  - Training runs single-GPU (`python -m app.main --fname ... --debug`) or multi-GPU.
  - Resuming from a released checkpoint works with `meta.load_checkpoint: true` plus `meta.read_checkpoint`
    (`load_checkpoint_strict: false`).
  - A worked example exists: `configs/finetuning/droid_8b_3view_720p_2k_from300k.yaml`. It is 8B, sized for
    32 nodes x 8 GPUs.
  - There is a small local test config: 100M, 2k steps, 4 H100s, local tar packs.
- **Gaps:**
  - New data must be converted to the repo's episode format (`data.h5` + mp4 per camera + `dataset_index.csv`)
    with our own converter.
  - A new robot either reuses an existing embodiment id, or needs a new id and projection. With a new id, the
    existing checkpoint loads non-strictly.
  - The configs assume SLURM and S3 paths, so they need editing for a RunPod pod.
  - Forgetting and continual learning are not discussed in the paper.

## 6. Estimated cost of the smallest full model on about 100 episodes

**These are estimates, not measurements. Phase 1 will measure them.** Target: the 22M predictor on the 102-episode
DROID holdout, one A40 (48 GB).

- **GPU memory:**
  - Encoder `target_encoder`: about 8 GB of fp32 weights (about 4 GB if cast to bf16). The eval runs under bf16
    autocast.
  - Activations for 16 frames x 2 views x 300 tokens: a few GB at batch 1.
  - Predictor: negligible.
  - Expect well under 48 GB, probably under 20 GB.
- **Disk:** at least 80 GB of pod volume. That covers the 30.2 GB encoder file, 13.9 GB of DROID, about 15 GB of
  conda env and 0.1 GB of predictor.
- **Time on one A40:**

  | Step | Estimate |
  |---|---|
  | Conda env with the pinned PyTorch 2.7.1 / CUDA 12.6 | 15 to 30 min |
  | Downloads (44 GB, depends on pod bandwidth) | 5 to 20 min |
  | DROID conversion | a few min |
  | Encoding | 10 to 30 min |
  | 22M predictor rollouts | a few min |

  - Encoding: the default 1,024 clips x 16 frames x 2 views is about 33k frames through the 2B ViT-G. Each frame is
    about 1.2 TFLOP at 240x320.
  - **Total about 1 to 1.5 GPU hours, under the 2-hour check-in.** At an A40 rate of roughly $0.40 to $0.50 per
    hour, that is under $1.
  - Larger checkpoints reuse the cached encodings. Each extra predictor adds only its rollout time plus its download
    (0.2 GB to 30 GB).

## What Phase 1 would need from the user

1. **Approval to download the 30.24 GB encoder file** on the pod, and delete it after the run. The alternative is
   letting me try a range-request extract of `target_encoder` only (about 8 GB), which is untested.
2. **A pod:** A40, at least 80 GB volume.
3. **Data:** the 102-episode DROID holdout (13.9 GB, under the cap). Phase 1 would use it as the "held-out slice".
   It is the same holdout the authors use, and it has success/failure labels that Phase 2 can reuse.

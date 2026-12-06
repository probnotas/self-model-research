# RoboJEPA probe, Phase 1: imagination error on held-out real robot data

Exploratory probe. No hypotheses, no claims, no tuning. Real robot video only (DROID), no simulation and no
hardware of our own. Run 2026-12-05 on one RunPod A40.

## What was run

- **Model:** RoboJEPA 22M predictor, final checkpoint `cooldown_22m_150k`, on the frozen V-JEPA 2.1 ViT-G/384
  encoder. Official code at commit `f93106f`. Weights are used on the pod only and are not redistributed
  (CC BY-NC-SA 4.0).
- **Data:** the authors' own DROID holdout (REAL lab, building "setup room"), excluded from RoboJEPA training.
  - 102 episodes, all converted with the official converter, 0 dropped.
  - **97 ran.** The other 5 (3 success, 2 failure) have external-camera videos shorter than the official loader's
    16-step minimum, so the loader refused them. Their indices are listed in `results/phase1_numbers.json`.
  - The 97 that ran: 67 success, 30 failure. Median 29 world-model steps (about 23 s), range 17 to 211.
- **Robot types: only one.** Every holdout episode is a Franka arm. A per-robot-type comparison cannot be made
  from this holdout. The splits below are by camera and by outcome instead.
- **Settings:** the official DROID eval settings.
  - 0.8 s per world-model step.
  - Two views per episode. The external camera is the first sorted one, which is "left" in every episode, plus the
    wrist camera.
  - 240x320 crop, bf16, layer-normed encoder features. Error is mean per-token L1 in encoder feature space.
- **Windows:** in every episode, a window starts at every step. Each window has 6 real context frames, then
  predicts 1 to 8 steps ahead (0.8 to 6.4 s).
  - Horizon 1 is the model's one-step prediction from real frames.
  - Horizons 2 to 8 are an autoregressive rollout on the model's own predictions, driven by the true recorded
    actions. The rollout code is copied from the official `cached_rollout`.
  - 2,418 windows in total.
- **Reference ("copy last frame"):** the L1 between the last real context frame and the real frame k steps later.
  This is what a model that predicts "nothing changes" would score.
- **Statistics:**
  - Every number is averaged within each episode first, then across the 97 episodes.
  - 95% intervals are bootstrap over episodes (2000 resamples, seed 0).
- **Example episodes:** a seeded random draw of 10 (numpy `default_rng(2026)`), not hand-picked: indices 2, 7, 15,
  35, 36, 37, 45, 61, 64, 78.

## Cross-check against the authors' evaluation

On the same holdout, the official `eval_droid_holdout.py` (256 random clips) reports one-step L1 of **0.185**
(external camera) and **0.291** (wrist). Our horizon-1 numbers are **0.173** and **0.289**.

- The official number also averages over clip positions that have less than 6 context frames.
- The official rollout L1 for steps 1 to 9 runs from 0.258 to 0.302 (step 9 = 0.3022).
- Our pipeline reproduces the authors' metric closely. The model numbers below are not an artifact of our own
  code.

## Results

### 1. Growth with horizon (`figs/p1_horizon_growth.png`)

Mean L1, 95% CI over episodes:

| Horizon | External: model | External: copy last frame | External: model / copy | Wrist: model | Wrist: copy last frame | Wrist: model / copy |
|---|---|---|---|---|---|---|
| 1 (0.8 s) | 0.173 | 0.138 | 1.27 [1.25, 1.29] | 0.289 | 0.358 | 0.81 [0.80, 0.82] |
| 2 (1.6 s) | 0.183 | 0.159 | 1.17 [1.15, 1.19] | 0.313 | 0.405 | 0.78 [0.77, 0.79] |
| 4 (3.2 s) | 0.195 | 0.181 | 1.09 [1.07, 1.10] | 0.338 | 0.451 | 0.75 [0.74, 0.76] |
| 8 (6.4 s) | 0.209 | 0.205 | 1.04 [1.02, 1.05] | 0.364 | 0.500 | 0.73 [0.72, 0.74] |

- Error rises with horizon in both views. The rise is steepest over the first 2 steps and flattens after that.
- **Wrist camera:** the model beats "copy last frame" at every horizon, by 19% at 0.8 s and 27% at 6.4 s.
- **External camera:** the model is **worse** than "copy last frame" at every horizon. The gap is largest at
  0.8 s (27% worse) and shrinks to 4% at 6.4 s.
  - The external camera is fixed and most of its scene is static, so copying is a strong baseline there.
  - We did not test why the model loses to it.
  - This matters for any later use of "surprise" from the external view: much of its error is not about what
    changed.
- The external view has much lower error overall than the wrist view (0.17 vs 0.29 at one step). Absolute
  error levels are therefore not comparable across views.

### 2. Error over time in single episodes (`figs/p1_examples_over_time.png`)

Mean of the two views, horizons 1, 2, 4 and 8, plotted at the time of the predicted frame.

- Horizon-1 error moves by about 0.05 to 0.10 from step to step within an episode. Longer horizons are smoother
  and sit higher.
- Some episodes show bumps where all horizons rise together for a few seconds:
  - ep 7 around 17 to 20 s, and a jump at about 31 s;
  - ep 35 and ep 36 around 14 to 19 s.
- **Not examined yet:** whether these bumps line up with grasps or other events. That is Phase 2.
- In several episodes (ep 7, 35, 37), error stays high near the end. Episodes end at different points in the task,
  so this is not read as an end-of-task effect here.

### 3. Distribution by camera and outcome (`figs/p1_distribution_by_view_outcome.png`)

Per-episode mean L1, median [IQR]:

| | External, success (n=67) | External, failure (n=30) | Wrist, success | Wrist, failure |
|---|---|---|---|---|
| Horizon 1 | 0.170 [0.165, 0.176] | 0.171 [0.164, 0.179] | 0.292 [0.281, 0.299] | 0.289 [0.276, 0.298] |
| Horizon 8 | 0.205 [0.195, 0.220] | 0.208 [0.193, 0.220] | 0.367 [0.354, 0.377] | 0.363 [0.351, 0.373] |

- **Averaged over a whole episode, failed and successful episodes look the same.** The medians differ by 0.003 or
  less, and the interquartile ranges overlap almost entirely.
- Whether error differs at the moment a failure happens is a separate question, for Phase 2.
- One failure episode (ep 12) is the top outlier on the external view at both horizons (0.235 at horizon 1, 0.309
  at horizon 8). We have not looked at what happens in it.

## Cost (measured)

- **GPU:** one A40 (48 GB).
  - Peak memory in our run: 17.5 GB.
  - Encoding: 7,358 frames in 157 s. Rollouts: 218 s.
  - Our pass over the 97 episodes took 12.4 min; the official eval sanity check took 16 min.
- **Wall time on the pod:** about 50 min.
  - Environment setup about 16 min.
  - Downloads and conversion about 4 min (about 200 MB/s from the Meta and Google buckets).
  - The run itself 31 min.
- **Disk:** a 140 GB volume was more than enough. The total in use was not measured; the main items are:
  - 30.2 GB encoder file.
  - 13.9 GB raw DROID plus the converted copy.
  - About 7 GB conda env.
  - Cached features.
- **Larger checkpoints:** a larger predictor could reuse the cached features in `/workspace/rj_out/feats`. That
  cache is lost when the pod is terminated.

## Files

- `phase1_imagination.py`: the per-episode rollout.
- `run_phase1.sh`: the pod pipeline.
- `make_figs_phase1.py`: figures and numbers, run locally.
- `results/phase1_22m_150k.npz`: per-window errors, [window, horizon, view].
- `results/phase1_22m_150k_episodes.json`: per-episode metadata and end-effector state, used for Phase 2 grasp
  timing.
- `results/phase1_22m_150k_summary.json`: run summary.
- `results/phase1_numbers.json`: every number in this file.
- `results/official/cooldown_22m_150k.json`: output of the authors' eval.

# RoboJEPA probe, Phase 6: can a frozen RoboJEPA infer the body's gain?

**Simulation only** (MuJoCo Menagerie Franka Panda + Robotiq 2F-85, the Phase 3c/4 DROID-like scene). RoboJEPA
22M 150k on the frozen V-JEPA 2.1 ViT-G encoder. No hardware of our own.

## Why

- **Phase 5** showed the model uses its action input. So its error flags any mismatch between the action it is
  given and what the camera shows.
- **The Phase 4 audit** showed that a weak motor (+7.5 cm) and a push (+8.8 cm) open similar command-vs-achieved
  gaps. That is why error alone cannot tell a body fault from a world event.
- **The hypothesis:**
  - a body fault makes the hand do a scaled-down version of the command (multiplicative, persistent);
  - a world event adds motion unrelated to the command (additive, brief).
- **The question:** can a frozen RoboJEPA recover that difference? We ask the model which gain on the command
  (alpha), or which added motion (d), best explains the next wrist frame.

## Setup (fixed before the model run; full text in the header of `phase6_gain.py`)

- **One pipeline,** the Phase 5 action spec:
  - embodiment `franka`, `state_delta`, 0.8 s steps;
  - the measured pose is fed as the state token, as in the Phase 4 measured run.
- **Only the action stream varies.**
  - **M:** the measured deltas (the reference; the same as the Phase 4 measured run).
  - **C:** position dims 0 to 2 replaced, at every step, by the deltas of the planned target pose. The target
    pose is sampled at the same step frames, and the delta code is the same as the loader's. A check confirms
    that this code reproduces the loader's M deltas to < 1e-4 on every episode.
- **Rotation and gripper stay at the measured value** in C and in every gain condition. The gain is a position
  gain. Healthy rotation tracking in this sim is loose: a 14.5 deg mean gap between commanded and measured,
  per PHASE4_AUDIT. Commanded rotation would therefore add a large mismatch unrelated to any event. The gripper
  command (0/1) never matches the measured closedness around a held cube (a gap of about 0.3 everywhere).
- **Scored prediction:** horizon 1 (0.8 s), wrist camera.
  - At this horizon the pose of the predicted frame is not fed, so the action is the only input telling the
    model how the hand moved.
  - Windows are 7 frames (6 context + 1 target).
  - Steps: Phase 4's onset step u = ceil(onset_frame / 12), target steps u-2 to u+4. "Post-onset" = u to u+4,
    the same 4 s window as Phase 4.
- **Gain search:** only the scored step's position action is changed, to alpha x C, for alpha = 0 to 1.5 in
  steps of 0.05 (31 values in one batch). alpha_hat is the alpha with the lowest wrist error.
- **Extra motion:** with alpha = 1, the scored step's position action is C + d.
  - d is 3 values in metres, fit by Adam on the wrist error with the model frozen: lr 0.01, 15 steps, from 0 (each axis can reach about
    15 cm, about 26 cm in norm).
  - d_hat is the best iterate. Recorded: ||d_hat|| and its cosine to the command.
- **Episode features (post-onset):**
  - median alpha_hat;
  - the fraction of steps with alpha_hat < 0.8;
  - peak ||d_hat||;
  - duration: the steps with ||d_hat|| above the healthy twins' 95th percentile;
  - mean cosine(d_hat, command).

  The same features are computed on each healthy twin, as the noise floor.
- **Preregistered predictions:**
  - body: median alpha_hat < 0.85, sustained, small ||d_hat||;
  - world: alpha_hat near 1, a large, brief ||d_hat||.
- **Score:**
  - Primary: the body-vs-world AUROC of median alpha_hat alone (lower = body), on the matched set (60 vs 60).
    The CI is an episode-level bootstrap (stratified, 10,000 resamples, seed 0).
  - Secondary: a 2-feature logistic regression (median alpha_hat, peak ||d_hat||), leave-one-episode-out.
- **Pass:** a matched AUROC of at least 0.75, with the CI lower bound above 0.5. For comparison, Phase 4 scored
  0.42 to 0.58.
- **Sanity check:** stream M's horizon-1 wrist errors on the unmatched set must match the Phase 4 measured run on
  the same windows (mean difference <= 0.001).

**Two deviations, both made before any event episode went through the model:**

- **A smoke test** on 2 healthy twins (ep00, ep01) was run to debug the script, and its alpha_hat and ||d_hat||
  values were seen.
- **The d fit was cut** from 40 Adam steps at lr 0.005 to 15 steps at lr 0.01, because the first setting would
  have used about 55 of the 60 GPU-minutes. Nothing else was changed after the smoke test.

## Matched-displacement events (tuned with the sim alone, before any Phase 6 model run)

`phase6_tune.py`, physics only, all 20 Phase 4 bases. Numbers: `results/phase6/tuning.json`.

- **Measure:** the peak hand (tcp) distance from the healthy twin over the 4 s after onset, as a median over the
  20 bases. Target 4 cm, accepted 3 to 5 cm.
  - Peak rather than mean, because a brief shove cannot reach a 4 cm mean over 4 s without a far larger peak.
    The mean is reported next to it.
- **"Breaks the task"** = fewer bases lift the cube than the healthy twin (20 of 20), or any unstable-sim warning.
- **One strength per event type,** found by bisection in log strength.

| Event | Phase 4 strength | Phase 6 strength | Median peak | Median mean over 4 s | Cube lifted |
|---|---|---|---|---|---|
| weak motor (body) | torque limit x0.15 | x0.211 | 4.0 cm | 0.55 cm | 20/20 |
| heavy link (body) | mass x10 | x12.4 | 4.0 cm | 1.09 cm | 20/20 |
| damped joint (body) | +500 N m s/rad | +402 | 4.0 cm | 1.14 cm | 20/20 |
| shove (world) | 200 N, 0.3 s | 221 N | 3.95 cm | 0.26 cm | 20/20 |
| push (world) | 250 N, 2.4 s | 162 N | 4.0 cm | 1.50 cm | 20/20 |
| payload (world) | cube x40 | x145 (largest that works) | **0.9 cm** | 0.71 cm | 20/20 |

- **Payload cannot reach 4 cm.** Above about x145 (a 7 kg cube) the cube slips out of the gripper in at least
  one base. Following the brief, the largest strength that keeps the task working is used, and it is recorded
  as unmatched.
- **Displacement is very steep in strength.** For example, push goes from 1.8 cm at 148 N to 17 cm at 175 N, and
  shove from 2.3 cm at 205 N to 10.8 cm at 245 N. So "matched" holds for the median; single bases still vary a lot (IQRs in `tuning.json`).
- **Matching is on displacement, not on how displacement unfolds.** The mean over 4 s still differs: shove and
  weak motor are brief (about 0.3 to 0.6 cm), while push, heavy link and damped joint last longer (1.1 to
  1.5 cm). At the matched strength the weak motor's effect is brief too (I did not check why).
- **A bug in the tuner, fixed before any model run.** The task check is not monotone in strength: one base drops
  the cube at 205 to 210 N, but all 20 lift at 245 N. The first version then fell back to "largest displacement
  that kept the task" and picked 245 N (10.8 cm). The fix adds a linear scan between working strengths on both
  sides of the band, which found 221 N. Only shove was re-searched.

## Run (2026-12-08)

- **GPU:** one A40. Model load 24 s; about 20 s per episode, most of it the d fit.
- **Matched set:** all 140 episodes done, in about 2735 s (46 GPU-minutes).
- **Unmatched Phase 4 set: not run.** It had started, but was cut off after a few episodes with nothing saved. The run had to end when the pod was shut down at a fixed time, right after
  the matched set was written. The second test set therefore has no results. It is the obvious next run, about
  45 GPU-minutes.
- **Sanity check, moved.** The preregistered check (stream M vs the Phase 4 measured run, same windows) was meant
  to use the unmatched set. It was done instead on the matched set's 20 healthy twins (`phase6_sanity_twins.py`).
  - These twins are byte-identical to the Phase 4 twins: the same wrist and external MP4 files (md5) and the
    same h5 arrays (max difference 0). So they are the same model inputs.
  - Result: 136 windows; mean wrist error 0.31250 (Phase 4, RTX 4090) vs 0.31255 (Phase 6, A40). The difference
    of means is 0.00005 (limit 0.001). The largest per-window difference is 0.0027 (bf16 on different GPUs).
    **Pass.**
- **Other checks:**
  - Commanded-delta code: it reproduced the loader's measured deltas to < 1e-4 on all 140 episodes; the script
    asserts this.
  - 952 scored windows (6 or 7 per episode).

## Results

**Short answer: no. The preregistered test fails.** Inferring a gain through the frozen model does not separate
body faults from world events at matched hand displacement.

### Score (matched set, 60 body vs 60 world episodes)

| Score | AUROC | 95% CI | Pass rule |
|---|---|---|---|
| **Primary:** median alpha_hat alone (lower = body) | **0.52** | [0.42, 0.62] | >= 0.75 and CI lower > 0.5: **fail** |
| Secondary: logistic regression (median alpha_hat, peak \|\|d_hat\|\|), leave-one-out | 0.24 | [0.16, 0.33] | |
| Phase 4, for comparison (error difference vs twin) | 0.42 to 0.58 | | |

- **The secondary score of 0.24 is not a reversed signal.** Leave-one-out with features that carry no signal
  predicts systematically below 0.5: each held-out episode is predicted by a model fit without it, which tilts
  toward the other class. Read it as "no signal".
- **Unmatched set:** not run (see Run).

### Per event (episode features over the 5 post-onset steps; medians over 20 episodes)

| Condition | Median alpha_hat | Fraction of steps alpha_hat < 0.8 (mean) | Peak \|\|d_hat\|\| | Steps above the twin 95th pct (mean) | Cosine(d_hat, command) | C minus M wrist error (mean, 95% CI) |
|---|---|---|---|---|---|---|
| healthy twin | 0.55 | 0.72 | 14.4 cm | 0.2 | -0.63 | -0.0002 [-0.0012, 0.0008] |
| weak motor (body) | 0.62 | 0.61 | 15.2 cm | 0.5 | -0.55 | -0.0009 [-0.0018, 0.0000] |
| heavy link (body) | 0.40 | 0.67 | 14.3 cm | 0.6 | -0.54 | -0.0007 [-0.0019, 0.0005] |
| damped joint (body) | 0.65 | 0.62 | 15.9 cm | 0.5 | -0.55 | -0.0009 [-0.0019, 0.0002] |
| shove (world) | 0.55 | 0.66 | 15.4 cm | 0.3 | -0.54 | +0.0003 [-0.0007, 0.0012] |
| push (world) | 0.62 | 0.58 | 18.0 cm | 1.1 | -0.49 | +0.0001 [-0.0010, 0.0015] |
| payload (world, 0.9 cm) | 0.53 | 0.64 | 15.4 cm | 0.3 | -0.51 | -0.0006 [-0.0016, 0.0005] |

- **The predictions did not hold.**
  - Body events were predicted to give alpha_hat < 0.85. They do (0.40 to 0.65), but so do the world events
    (0.53 to 0.62) and the healthy twins (0.55).
  - World events were predicted to give alpha_hat near 1. They do not.
  - ||d_hat|| is large everywhere, healthy included (median peak 14 to 18 cm), and it points against the command
    (cosine about -0.5). That is the same "shrink the command" preference that alpha shows, not extra motion.
- **Push is the only event with a hint of the predicted pattern.** It has the largest peak ||d_hat|| (18.0 cm) and
  the most steps above the twin threshold (1.1 vs 0.2). That is the persistent force adding motion, as
  hypothesized for world events, but it is not enough to separate the classes.
- **C vs M (the single-variable version of Phase 4's commanded-vs-measured test):** swapping the measured
  position deltas for commanded ones changes the horizon-1 wrist error by less than 0.001 for every event, on an
  error of about 0.31. In this setup, which position stream the model gets barely matters.

![Median alpha_hat vs peak d_hat, matched set](figs/p6_alpha_vs_d.png)

![Base 0 traces](figs/p6_traces.png)

The traces are base 0 of each condition, chosen as the first base, not by looking. Each event's alpha_hat and
||d_hat|| follow its healthy twin almost step for step. They track the scene and the plan, not the event.

### Why it failed: two separate reasons (descriptive, after the fact; not part of the preregistration)

From `results/phase6/phase6_matched.json`, 952 windows:

1. **The model's error is nearly flat in alpha.**
   - Mean wrist error across alpha 0 to 1.5: 0.319 (alpha 0), 0.316 (alpha 1), 0.3155 (lowest, at alpha 0.65), 0.319 (alpha 1.5).
   - So the whole range of alpha moves the error by about 1%. The best alpha beats alpha = 1 by a median of
     0.5% of the error.
   - alpha_hat is therefore close to noise. Its correlation with the hand's true per-step gain (measured motion
     projected on the command) is -0.04 over all post-onset steps.
   - The flat curve has a shallow minimum below 1, in healthy episodes too. That explains why alpha_hat sits
     near 0.55 everywhere, and why d_hat points against the command.
   - This sits next to Phase 5, where replacing the whole action with another episode's (C, real DROID) clearly
     mattered. Rescaling a typical 6 cm step barely does.
2. **Even the true gain barely separates the events.** With no model, the median over post-onset steps of the
   measured per-step gain gives an AUROC of only 0.55 [0.44, 0.65] (`results/phase6/phase6_oracle.json`).
   - Median true gain: healthy 0.92; weak motor 0.86; heavy link 0.88; damped joint 0.90; shove 0.92;
     push 0.89; payload 0.89.
   - At a 4 cm peak displacement over 4 s, a body fault in this sim does not turn into a clearly scaled-down
     motion over 0.8 s steps. The hypothesis's premise is weak here before the model is even involved.

### Confounds and limits

- **Simulation only.** One model (22M), the wrist view, horizon 1 only, 20 bases.
- **Matching is on peak displacement, not on time course.** The mean displacement over 4 s still differs by
  event (0.26 to 1.5 cm). Payload could not be matched (0.9 cm).
- **Rotation and gripper stay measured in every condition.** The gain covers position only, by design.
- **Loose sim orientation tracking** (14.5 deg healthy) and sim rendering are unlike a real robot. The commanded
  stream is the IK target before tracking.
- **The d fit is short** (15 Adam steps) and often reaches its limit. ||d_hat|| reached 14 cm or more on 15% of
  steps.
- **Deviations from the preregistration, all listed above:**
  - the smoke test on 2 twins;
  - the shorter d fit;
  - the shove tuner fix;
  - the sanity check moved to the twins;
  - the unmatched set not run.

## Decision

**Fail.** The matched AUROC is 0.52 [0.42, 0.62], far from the 0.75 bar, and no better than Phase 4 (0.42 to
0.58).

The model's horizon-1 error is too flat in the action's scale (about 1% over alpha 0 to 1.5) to read a gain
from. And in this sim, at matched 4 cm displacement, the body faults barely change the hand's per-step gain
anyway (true-gain AUROC 0.55).

## Three-line summary (simulation only)

1. Asking a frozen RoboJEPA which command gain best explains the next wrist frame does not tell body faults from
   world events: AUROC 0.52 [0.42, 0.62] at matched 4 cm hand displacement (bar 0.75).
2. The model's error barely changes with the command's scale (about 1% from gain 0 to 1.5), so the inferred
   gain is noise, around 0.55 even in healthy episodes.
3. Even the true per-step gain separates the events poorly in this sim (0.55), so the premise is weak here too.
   The unmatched Phase 4 set was not run, because the pod time ran out.

## Files

- **Scripts:**
  - `phase6_tune.py`: strength tuning.
  - `sim_events_matched.py`: renders the matched episodes (git-ignored, about 110 MB).
  - `phase6_gain.py`: the model run, with the preregistration in its header.
  - `run_phase6.sh`: the pod pipeline.
  - `phase6_sanity_twins.py`: the moved sanity check.
  - `phase6_analysis.py`: features, scores and figures.
- **Results in `results/phase6/`:**
  - `tuning.json`
  - `matched_manifest.json`
  - `phase6_matched.json`
  - `phase6_sanity.json`
  - `phase6_numbers.json`
  - `phase6_oracle.json`
  - `run.log` (the pod log, kept locally; git-ignored)

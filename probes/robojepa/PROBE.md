# RoboJEPA probe: summary

An exploratory probe of RoboJEPA (Meta FAIR, arXiv 2610.10515) as a possible "imagination error" signal for the
self-model research. No hypotheses were tested and nothing was tuned.

- **What was used:** real robot video (DROID) for Phases 1 and 2, and simulated episodes (MuJoCo) for Phases 3 and 4.
- **No hardware of our own.**
- **Weights:** used under CC BY-NC-SA 4.0 on a rented GPU only, never redistributed.

Details and every number are in the phase reports: [PHASE0.md](PHASE0.md) (what exists), [PHASE1.md](PHASE1.md)
(error on held-out data), [PHASE2.md](PHASE2.md) (error around events), [PHASE3.md](PHASE3.md) (forgetting and
sim), [PHASE4.md](PHASE4.md) (body vs world in sim), [PHASE5.md](PHASE5.md) (does the model use its actions).

## 1. What is runnable, and what it costs

- **Runnable:** the smallest model is the 22M predictor on the frozen 2B V-JEPA 2.1 encoder, with the authors'
  code and their own held-out DROID episodes. Our pipeline reproduces the authors' one-step error closely:
  0.173 vs 0.185 on the external camera, 0.289 vs 0.291 on the wrist camera.
- **Measured cost:** one A40 GPU, 17.5 GB peak memory, about 50 minutes of pod time for all of Phase 1. That
  includes 16 min of setup and the 30 GB encoder download. At roughly $0.40 to $0.50 per hour, under $1.
- **What needs a big download:** the encoder file is 30.2 GB, every run, because it is lost when the pod is
  deleted.
- **Not runnable as shipped:** training on new data without writing our own converter (the repo ships DROID and
  AgiBot only), and the authors' RoboCasa simulator route (its setup step failed, and its assets are about 23 GB).

## 2. How imagination error behaves on real data

On 97 held-out DROID episodes, error rises with how far ahead the model predicts, fastest over the first 1.6 s.

- **Wrist camera:** the model beats the simple baseline "the next frame looks like the last one", by 19% at 0.8 s
  and 27% at 6.4 s ahead.
- **External camera:** the model is worse than that baseline at every horizon, 27% worse at 0.8 s. Most of that
  view is static, so copying wins.
- **Success vs failure:** averaged over a whole episode, failed and successful episodes look the same.
- **Bias:** the 5 shortest holdout episodes could not run (the official loader needs at least 12.8 s). Those 5
  are missing from every number.

![Imagination error grows with horizon](figs/p1_horizon_growth.png)

## 3. Does it react to grasps or failures?

- **Grasps:** a small bump in wrist-camera error when the gripper closes. But the real video changes about 3 times
  as much at that moment, and so does the copy baseline.
  - So the bump looks like "much of the picture changed", not "the model was surprised".
  - The model is also told the gripper is closing, because the gripper command is part of its input.
- **Releases:** nothing we could separate from random times.
- **Failures:** no difference in the final seconds of failed vs successful episodes. DROID does not record when a
  failure happens, so this is a weak test.
- **Contact:** not testable. DROID has no force or touch data.

![Error around grasps](figs/p2_grasp_aligned.png)

## 4. Is a forgetting experiment feasible, and what would it cost?

- **Feasible.** Stanford HYDRA is a public Franka dataset not in RoboJEPA's training mix. Its two camera views have
  the same size as the DROID eval's.
  - A 20 GB slice (about 190 episodes) fits under the download cap.
  - The plan: measure error on DROID (old) and HYDRA (new), fine-tune the 22M model on HYDRA, then measure both
    again.
- **Cost:** about 4.5 to 5 A40 hours with the official recipe, roughly $2 to $3. Most of that is the frozen
  encoder re-running on every training clip.
  - This crosses the 2-hour check-in, so it needs an explicit OK.
  - A cheaper version caches the encoder output once. It probably takes under 1.5 hours, but it drops the
    official random-crop augmentation, which is a spec change.
- **Our own work needed:** a HYDRA-to-RoboJEPA converter, and a config for one GPU.
- **Not checked yet:** HYDRA's recording rate, episode lengths, gripper scale and license. All four can be
  checked from one 0.17 GB file.

## 5. Recommended next experiment: a controlled body-vs-world test in simulation

**What:**

- Render Franka episodes in MuJoCo, where the commanded actions are the same across conditions and we control
  what changes:
  - nothing;
  - a body change (a weak or damped joint, a heavier link);
  - a world event (the cube is shoved, or is heavier than usual).
- Feed them to RoboJEPA and compare imagination error across conditions at known event times.
- The data side of this already works: one Menagerie Franka episode renders in the exact DROID file layout
  (`figs/p3_sim_smoke_frames.png`).

**Why this one:**

- Phase 2's main problem is that error follows how much the image changes, and on real data nothing else can be
  held fixed. In sim, the commands, the scene and the event time are all known. We can also match how much the
  image changes between conditions, and contact is measurable.
- It asks the research question directly: does the model's error tell a change in the robot from a change in the
  world?
- It is cheap: the sim baseline took 139 s of GPU time and about 20 minutes of pod time, mostly setup.
- The forgetting experiment costs about 5 times more, needs a converter first, and answers a side question.

**Step 0 has been run** (PHASE3.md section 5). On 20 plain sim episodes the model beats "copy the last frame"
only on the wrist view, and only from 1.6 s ahead:

- 0.99 of copy error at 1.6 s and 0.85 at 6.4 s. On real data it is 0.78 and 0.73.
- At 0.8 s it is 11% worse than copying.
- On the external view it loses at every horizon, 2.2 times copy error at 0.8 s.

So the sim scene is further from the real data than we would want.

**You chose (b): make the scene closer to DROID first.** That was done in Phase 3c (PHASE3.md section 6).

- I switched to the Robotiq gripper, the 16:9 video shape and DROID-like cameras, added clutter, and made the
  motion more like teleoperation.
- **Wrist view: now usable.** The model beats copying at every horizon: 0.97 at 0.8 s, 0.86 at 6.4 s. On real
  data it is 0.81 and 0.73.
- **External view: worse.** Copying became even easier, because the sim external view barely changes from frame
  to frame. The model loses by 1.7 to 2.8 times.
- **So:** run the body-vs-world test on wrist-camera error only. Report the external view, but do not read it as
  surprise.

![Sim vs real, model over copy](figs/p3c_sim_vs_real_ratio.png)

**The test has now been run** ([PHASE4.md](PHASE4.md)). 20 bases, each rendered 7 ways with identical commands:
no change, three body changes and three world events.

- **Result: no separation.** Body vs world AUC is 0.42 to 0.58 across both action inputs and both horizons
  (0.5 = coin flip), with or without removing image change.
- The error ranks events by how far the hand moved: push (28 cm) and weak motor (4 cm) raise it clearly, the
  rest barely.
- Feeding the model the commanded poses instead of the measured motion did not change this.
  The audit ([PHASE4_AUDIT.md](PHASE4_AUDIT.md)) found no bug, but that comparison changed five things at once
  (stream, absolute vs delta, step length, embodiment, pose input), so it is not a clean commanded-vs-measured test.
- **Limit:** lossy video compression leaks each event into the frames just before it. That sets a noise floor,
  and heavy link, damped joint and payload sit at it. So the test cannot say what happens at matched hand
  movement.
- Simulation only.

![Body vs world](figs/p4_body_vs_world.png)

## 6. Does the model use its action input? (Phase 5, real DROID)

Preregistered action-flip test on the 97 held-out episodes ([PHASE5.md](PHASE5.md)). **Yes, it does.**

- **Arm actions:** at 0.8 s on the wrist camera, shuffling the arm actions erases two thirds of the model's
  advantage over "copy the last frame" (0.66 [0.62, 0.71]; the bar was 0.25). True actions win in 99% of windows.
- **Gripper action:** telling it the gripper stays open during a real grasp raises wrist error by 0.040 [0.038,
  0.043] at the moment of closing.
- **External camera:** much less sensitive, and the gripper flip does nothing there.
- **For a body-fault detector:** the model reacts when the hand does not move as its action input says. That is
  why Phase 4's push and weak motor both raised error. It reports "commanded and achieved differ", not why.
- **Caveat:** the DROID "action" is the measured motion, not a command.

![Action flip](figs/p5_action_flip.png)

## 7. Can the model infer the body's gain? (Phase 6, simulation)

Preregistered test ([PHASE6.md](PHASE6.md)). **No.**

- **Setup:**
  - Event strengths re-tuned so that each event moves the hand about 4 cm (median peak). Payload could only reach
    0.9 cm before the cube slips.
  - For each step after onset, we searched the gain alpha on the commanded position change that best explains the
    next wrist frame, and fit an added motion d.
- **Score:** body-vs-world AUROC of median alpha_hat = **0.52 [0.42, 0.62]** (bar 0.75). No better than Phase 4.
- **Why:**
  - The model's horizon-1 error barely changes with the command's scale: about 1% over alpha 0 to 1.5. So
    alpha_hat is noise, around 0.55 even in healthy episodes.
  - In this sim, even the true per-step gain separates the events poorly (AUROC 0.55).
- **Single-variable commanded vs measured:** swapping which position stream the model gets changes wrist error
  by under 0.001.
- **Not run:** the unmatched Phase 4 episodes, because the pod time ran out.
- Simulation only.

![Gain inference](figs/p6_alpha_vs_d.png)

## Caveats that apply throughout

- One model size (22M) was run. Larger predictors may behave differently. They can reuse the encoded features,
  but only while a pod is alive.
- One robot type (Franka) and one lab's holdout (102 episodes, 97 run).
- Error is measured in the encoder's feature space, not pixels. The two camera views have different typical error
  levels and should not be compared by raw numbers.
- 0.8 s steps are coarse. Anything faster than that is smeared.

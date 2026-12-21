# Rung 20 pre-registration: detect, then decide body or world, end to end (G1)

SIMULATION ONLY (MuJoCo Playground Unitree G1, MJX, RunPod A40). Nothing here runs on hardware.

Status: committed before any test episode is simulated, and not edited after that; deviations go in RESULTS.md. The
smoke test and the training step (seeds below) were run first, and their results are recorded here. Pod: RunPod A40
`tllk6o72znpg34`, created 2026-12-21 22:11 UTC.

## Question
Rung 19's detector (0.5 s prediction window) catches 88% of sudden and 85% of gradual body changes at 1x noise. It
also fires on many world events. If its triggers go to the Rung 18b body-or-world classifier, does the robot ask for
a repair when its body changed, and stay quiet when the world changed?

## What we already know (it shaped this design)
**1. 18d's end-to-end score cannot reach its 85% bar with this detector.** That score needs lasting world changes to
be detected as well as called world. Ceilings from Rung 19's test detections at 1x, assuming a perfect classifier:

| Group | Best possible |
|---|---|
| Body changes | 104/120 (86.7%) |
| Slippery patch, slippery floor, gradual floor | 48/90 (53.3%) |
| Push (ignored counts as correct) | 30/30 |
| **18d score** | **182/240 (75.8%)** |

So the primary score here is a **repair decision**: a missed slippery floor is not a false repair. This is an easier
score for world events than 18d's, and it was chosen after seeing Rung 19. The 18d score is still reported, with its
ceiling, and is not compared with 85%.

**2. The classifier alone scored 139/150 (92.7%) at 1x** in 18b (10 s window, sudden changes only, window starting
1 s after the change). Its 0.5x to 1x errors were mostly pushes called body. It has never been scored on gradual
changes at a detector's trigger time.

**3. One classifier input is noise-free.** The `slip` feature uses the simulator's exact foot velocity and foot
contact. A real G1 does not measure foot slip directly. Every end-to-end number that uses `slip` therefore assumes a
perfect slip sensor. Arm B below measures how much depends on it.

## Frozen
- Rung 17 run-2 policy and self-models, from `brax_ant/g1_models_backup/`, md5 checked after upload. Same-space
  checks as before.
- **Detector:** Rung 19's `window` gate (H = 25 steps, 0.5 s), with its error scale and per-level settings from
  `rung19_g1_noise_curve/results/train19.json`. At 1x: d = 0.25, h = 40. No re-tuning.
- **Classifier (arm A):** Rung 18b's mixed-noise logistic, 10 s window (`logistic_mixed.json`, "long"), with its
  healthy references (`refs.json`). Body if logit > 0.
- Episodes, change types, strengths, 40 s ramps and noise vector: as Rungs 18d and 19. Noise is on the self-model,
  detector and classifier inputs. Policy inputs, foot velocity and contact stay clean.

## Pipeline
1. The detector runs from 5 s to onset + 42.8 s. No trigger means no repair request.
2. At the first trigger, the 10 s window starting there goes to the classifier.
3. Body means "repair request". World means no request.
4. A fall inside the window means no call.

**One change from 18d:** the classifier's `step` feature is set to its existing "missing" value (0). It needs the
turn at about 60 s, so using it would delay every decision until then. Its fitted weight is small (0.025, against 1.5
to 4.4 in size for the others). The decision is then available 10 s after the trigger. Scores with `step` included
are reported as a check.

## Arms
- **A (confirmatory):** the frozen 18b classifier.
- **B (secondary, no bar): no slip sensor.** The same logistic, refit without `slip` and `step`.
- **C (secondary, no bar): matched refit.** All features except `step`, refit.
- B and C are fit on training seeds only (triggers before onset left out), on windows starting at the detector's own triggers, including gradual
  changes, pooled over 0x, 0.5x, 0.75x and 1x. Same `fit_logistic`, no other tuning. B against C shows what the slip
  signal is worth; C against A shows what training at trigger time is worth.

## Seeds
- **Training (B and C only):** Rung 17 sudden tuning seeds (1710000+) and gradual seeds (1940000+), 30 per type.
- **Test:** 2100000 + 1000 x type index + i. 30 per change type (240) plus **120 normal walks**; 360 episodes. The
  extra normal walks are there because 0 or 1 out of 30 says little about a 5% rate. The code checks for overlap with
  every earlier seed before running.
- **Smoke:** 2160000+.

## Scoring (repair decision)
| Episode | Correct if |
|---|---|
| Body change (weak, damped; sudden and gradual), 120 | detected AND called body |
| World event (patch, floor, gradual floor, push), 120 | not called body |
| Normal walk, 120 | not called body |

- **Headline:** repair-decision accuracy over the 240 change episodes, with a bootstrap 95% CI. The two groups are
  equal in size, so a detector that never fires scores 50%, and so does one that always says body.
- Triggers before onset count as detected, as in 18d and 19, and are reported separately.

## Hypotheses (arm A, flat ground, 1x noise)
- **H1 (repairs requested):** >= 75% of the 120 body changes are detected and called body. The ceiling from Rung 19 is
  about 87%.
- **H2 (false repairs, world):** <= 10% of the 120 world events are called body.
- **H3 (false repairs, normal walking):** <= 5% of the 120 normal walks are called body.
- **H4 (headline):** repair-decision accuracy >= 85%.
- All bars apply to point estimates; Wilson 95% CIs are reported beside them. The end-to-end claim needs **all four**
  to pass.

**Exploratory, no bars:** 0x, 0.5x, 0.75x and 1.5x, each with its own Rung 19 gate settings, on the same rollouts.

## Reported
- Per type: detected, called body, called world, no call, falls.
- Where body changes are lost: missed by the detector, called world, or no call.
- False repairs by world event type. Pushes are the expected weak point.
- Time from onset to decision (trigger + 10 s), median, with misses counted as never. Rung 19 implies about 46 s for
  gradual changes at 1x, which is after the 40 s ramp ends.
- Classifier accuracy on detected episodes; AUROC as a secondary number, never called percent correct.
- 18d's score, with its ceiling computed from this run's detections.
- Arms A, B and C side by side.

## Order and stop rules
1. Smoke test on smoke seeds.
2. Training seeds: check that the detector reproduces Rung 19's training triggers, fit B and C, and run arm A once.
   Record arm A's training result here. The bars do not move, whatever it shows.
3. Commit this file, the code and the B and C weights. Then simulate the test seeds once and score everything.
- No stop on poor accuracy. Stop only for implementation failure: a same-space check, the trigger reproduction check,
  non-finite rollouts, or a crash.
- **Compute:** about 1 GPU-hour on one A40, about $0.60 at $0.59/hr (Rung 19 took 1.0 hour, including setup). Hard
  cap 2 GPU-hours. The pod is terminated at the end.

## Training results, recorded before the test (training seeds, not evidence for the hypotheses)
- **Same-space checks:** inverse R2 0.990, forward R2 0.982, both OK.
- **Trigger reproduction** (tolerance, set in the code before this run: body detection and normal-walk triggers per
  60 s each within 0.05 of Rung 19's training values). Exact at 0x, 0.25x, 0.5x, 0.75x and 1.5x. At 1x, body detection
  is 94/120 against Rung 19's 92/120, and triggers per 60 s are 0.010 against 0.021. Settings and code are the same;
  the regenerated rollouts are not bit-identical (the same-space values differ slightly from Rung 19's), which is the
  likely reason episodes near the threshold flip.
- **Arms B and C** were fit on 708 windows (450 body). Weights are in `results/train20.json`.
- **At 1x, 240 change episodes, no normal walks:**

| Arm | Repair decision | Body called body | World called body | Body lost: missed / called world |
|---|---|---|---|---|
| A | 211/240 (87.9%) | 93/120 (77.5%) | 2/120 | 26 / 1 |
| B | 210/240 (87.5%) | 93/120 (77.5%) | 3/120 | 26 / 1 |
| C | 211/240 (87.9%) | 93/120 (77.5%) | 2/120 | 26 / 1 |

- B and C are scored here on the seeds they were fit on, so their numbers are optimistic. Arm A clears H1's bar by
  only 3 episodes on these seeds, so H1 could fail on the test. The bars do not move.

## What each outcome would mean
- **All four pass:** in simulation at 1x noise, with a perfect slip sensor, the robot asks for repairs mostly when its
  own body changed. If arm B is close to A, the slip caveat matters little. If B is much worse, the result depends on
  a sensor the G1 lacks, and the summary paragraph must say so.
- **H1 fails:** the loss table shows whether the detector or the classifier is responsible.
- **H2 fails:** detection works but attribution at trigger time does not. The per-type table shows which event.
- **H3 fails:** ordinary walking drift looks like body damage to the classifier once the detector has selected it.

## Limits known in advance
- Simulation only: one policy, one robot model, and the same change types and strengths used in training.
- Body or world only. It does not say which leg.
- One change per episode. The push is a steady force along the whole straight, not a brief shove.
- Whether 1x noise is realistic is still open: no public G1 data found records joint velocity or gyro.

## Output
`rung20_g1_end_to_end/RESULTS.md`, with a plain-language paragraph at the top (exact numbers, "in simulation", the
noise level, the slip-sensor caveat). Logs are force-added. Commit and push to
`claude/surprise-attribution-experiment-ivcvjp`.

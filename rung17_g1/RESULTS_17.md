# Rung 17 results: body vs world on a simulated Unitree G1

**Simulation only** (MuJoCo Playground 0.2.0 G1 model, MJX/JAX backend). Nothing here ran on hardware.

## Verdict: GO (pre-registered bar AUROC >= 0.90)

| | value |
|---|---|
| Held-out AUROC, body vs world | **1.000** (bootstrap 95% CI 1.000 to 1.000) |
| Held-out accuracy at P(body) > 0.5 | **136 / 136** usable episodes |
| Body episodes / world episodes scored | 60 / 76 |

Per condition (held-out seeds 1720000+, 30 each, frozen strengths and logistic):

| condition | kind | strength | usable | correct | episodes with any fall |
|---|---|---|---|---|---|
| weak leg (stiffness cut, one leg) | body | kp x0.7 | 30 | 30 | 0 |
| damped leg joints (one leg) | body | damping x8 | 30 | 30 | 0 |
| slippery patch | world | friction x0.25 | 27 | 27 | 8 |
| slippery floor | world | friction x0.25 | 23 | 23 | 15 |
| steady push on the torso | world | 0.2 x body weight | 26 | 26 | 7 |
| healthy | none | none | 30 | not scored | 0 |

An episode is unusable when the robot falls before the before-window ends (3, 7 and 4 world episodes).

## How it was run (in order)
1. Walking policy: Playground's G1 joystick PPO config, 202M steps, seed 17, final eval reward 12.52.
   (A first training run on an earlier pod reached 11.88; that pod's machine had no free GPU later, so the
   policy was retrained on a new pod. Only the second policy was used for any result here.)
2. Self-models (inverse and forward) on 128 healthy episodes: 0 falls.
3. Strength matching on tuning seeds. **Amendment, approved by the user before any held-out run:** the
   pre-registered weak anchor kp x0.5 made the G1 fall in 30/30 tuning episodes, so the anchor became kp x0.7
   (0/30 falls). See PREREG_17.md. Chosen: damp 8, both frictions 0.25, push 0.2.
4. Logistic fit on tuning seeds (141 usable episodes), then strengths, logistic and healthy reference
   committed (fb1eb48) before the held-out run.
5. Held-out run and analysis, unchanged from the pre-registration.

## What drives the result (read this before quoting the number)
Single-feature held-out AUROCs: **asym 1.000**, share 0.993, acc_persist 0.747, step 0.637, acc_consist 0.621,
slip 0.282. The left/right asymmetry of the inverse self-model's per-leg error separates the classes on its
own. Every body change in this test hits one leg, and every world change (both frictions, the push) acts on
both feet or the torso, so a one-sided error points to the body. A world change that hits one foot only (one
foot on ice, say) was not tested and could fool this feature. The step test (does the problem follow the robot
after a 90 degree turn) was missing in many episodes because the robot did not finish 2 m in the new direction
(body 22 of 60, world 57 of 76); missing step tests count as 0.

Other caveats:
- The friction changes reached only about 0.6 to 0.75 of the weak anchor's size at the strongest grid value.
- World changes made the robot fall far more often than body changes (30 of 90 vs 0 of 60 episodes).
- 30 seeds per condition; one trained policy; one robot model.

## Demo clip
`results/clip17_web.mp4` (2560x720, 20.6 s): held-out seeds 1721009 (weak leg, BODY, P(body) 0.985) and
1723004 (slippery patch, WORLD, P(body) 0.016). Both were re-simulated with joint positions recorded; only
episodes whose re-simulated logit matched the stored held-out logit (within 0.05, same sign) and whose stored
decision was correct were eligible (30 of 180 matched; GPU recompilation with recording changes later digits).
The patch episode's decision came from the before-window alone (its step test was missing), so its label appears
at the step time. The red leg and blue corridor are drawn for viewers; the classifier sees neither.

## Follow-up: one-foot slippery patch, and run 2 (2026-12-16). SIMULATION ONLY.
The run 1 pod could not start (no free GPU on its host for about 3 hours), so the whole pipeline was rerun on
a new pod with the same code and seeds (run 2, `results_run2/`). Its strengths and logistic were committed
(f61f5cf) before the held-out and one-foot runs, as `PREREG_17.md` says.

**Run 2 setup.** Final eval reward 12.01 at 202M steps (run 1: 12.52); 0 falls in 128 healthy detector
episodes. Chosen strengths by the pre-registered rule: weak 0.7, damp 8, fric_local 0.25, fric_global 0.25,
force_local **0.1** (run 1 picked 0.2; here 0.2 fell in 37% of tuning episodes, over the 30% cap). Tune fit:
145 usable episodes, train AUROC 1.000.

**Run 2 main held-out test (replication).** AUROC 0.9998 (95% CI 0.999 to 1.000), accuracy 145/148: a GO again.

| condition | correct / usable | episodes with a fall | median P(body) logit |
|---|---|---|---|
| weak leg | 27/30 | 0 | 2.65 |
| damped leg | 30/30 | 0 | 7.28 |
| slippery patch (both feet) | 29/29 | 14 | -5.39 |
| slippery floor | 29/29 | 14 | -5.03 |
| push on torso | 30/30 | 0 | -3.06 |

The 3 misses are weak-leg episodes with logits -0.64, -0.58, -0.53 (just on the world side).

**One-foot slippery patch** (friction drops only under one foot; frozen run 2 classifier; seeds 1736000+;
world label, correct = called WORLD):

| friction | called WORLD / usable | episodes with a fall | median size | median asym |
|---|---|---|---|---|
| x0.25 (primary) | **26/26** | 6 | 66.1 | 0.054 |
| x0.1 | 3/3 | 29 | 117.2 | 0.061 |
| x0.5 | 16/30 | 0 | 8.4 | 0.040 |

For reference, median asym is 0.615 for held-out body changes and 0.036 for held-out world changes.

**Reading.**
- **The pre-registered prediction was wrong.** I expected the one-foot patch to look lopsided and be called
  BODY. At the primary strength it was called WORLD in 26 of 26 usable episodes (AUROC 1.000 against held-out
  body changes). Its `asym` stayed at world levels (largest 0.144), far below body changes. A slipping foot
  does not make one leg's actions disagree with the self-model the way a weak or damped joint does, so the
  feature is not a plain "which side is affected" detector.
- **x0.5 is near chance (16/30)**, but that change is tiny: median size 8.4, about a tenth of the weak leg's
  85.2 and close to healthy walking (2.1). Some of those episodes get confident BODY calls (largest logit
  11.25) even though `asym` stays low (largest 0.111), so other features drive those errors. Small world
  changes are not reliably classified.
- **x0.1 knocks the robot over** in 29 of 30 episodes, so it says little.
- The step test was missing for most episodes in run 2 (all 30 healthy episodes; 15 of 26 at x0.25), so
  `step` contributes little here.
- Limits stand: one simulated robot, one policy per run, flat ground, a logistic fit on these change types.

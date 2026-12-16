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

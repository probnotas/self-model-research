# Rung 12 report: a safety ladder that notices a failing body and steps down (simulation only)

*Brax MJX humanoid and Ant, simulation only, never hardware. Pre-registration: `PREREG_12.md` (commit 4428e92),
calibration frozen in commit 6d24ac4 before any test run. Deviations: `DEVIATIONS.md` (#1, #2, both approved
by the PI before any test run). Phase 0 diagnosis: `PHASE0.md`.*

## Bottom line
- **The primary experiment (humanoid) did not run.** Its fallback policy failed the pre-registered adequacy gate
  in all three attempts: 0 of about 120 calibration episodes stayed upright for 10 s each time. As
  pre-registered, the humanoid was not tested. H1 to H4 have no humanoid result.
- **Ant (exploratory, no Holm) ran.** On failing body changes, the ladder had 0 falls in 107 test episodes,
  against 7 of 107 with no ladder. That is 6.5 points fewer falls (95% CI 2.8 to 11.2). The bar of 30 points was
  never reachable on Ant, because the no-ladder fall rate itself was only 6.5%.
- **Three caveats limit the Ant result** (Section 4): the four methods were not truly paired; level 3 (safe
  stop) could never fire; and Ant's "failing" changes barely cause falls.

## 1. What was run
| Phase | What | Result |
|---|---|---|
| 0 | Diagnose Rung 11b's hip_z stiffness blow-up (CPU) | Integrator artifact; hip_z excluded (`PHASE0.md`) |
| 1 | Pre-registration | Commit 4428e92 |
| 2 | Detector models, walking-state bank, fallback PPO, calibration, gate | Humanoid gate failed 3 times; Ant passed 3 times |
| 3 | Test runs, 4 methods x 200 episodes | Ant only (humanoid skipped by the gate) |
| 4 | Pre-registered analysis and figures | Ant only, exploratory |

Compute: one A40 pod. Logged GPU step times: Phase 2 training 1042 s, 550 s and 548 s (three attempts),
Phase 3 140 s, Phase 4 5 s, plus three calibration runs of roughly 9 to 10 minutes each (not logged, because
the run script stopped at the gate before writing their time). Pod time from first run to last result was about
2.2 hours, under the 3-hour check.

## 2. Humanoid: the fallback gate failed three times
The gate asks: if the walker hands over to the fallback after the median alarm latency, does the body stay up
for 10 s in at least 80% of failing-change calibration episodes?

| Attempt | Fallback | Eval episode length during PPO (start, end; steps of 15 ms) | Gate held: payload / weak / joint | Walker alone, same window |
|---|---|---|---|---|
| 1 | From scratch, speed weight 1.0 | 20, 19 | 0/50, 0/44, 0/27 | 0.62, 0.98, 1.00 |
| 2 | From scratch, speed weight 0.1 (DEVIATIONS #1) | 20, 17 | 0/45, 0/43, 0/28 | 0.76, 0.98, 0.93 |
| 3 | Warm start from the walker (DEVIATIONS #2) | **555**, 19 | 0/48, 0/44, 0/28 | 0.79, 1.00, 0.93 |

What went wrong, as far as the evidence shows:
- **Attempt 1: a reward bug.** Episodes start mid-stride, and the speed penalty outweighed the healthy bonus. The
  walker earned -0.26 per step alive in that environment, so falling early was the best strategy
  (`diag_fallback.py`: zero action lasted 20 steps, the trained fallback 18, the walker 295 of 300).
- **Attempt 2: the reward fix was not enough.** Reward rose, but PPO never learned to catch a humanoid mid-stride
  from a random start in 30M steps.
- **Attempt 3: fine-tuning destroyed a working policy.** Starting from the walker's weights, the policy survived
  555 steps on randomized bodies before training. By the first evaluation, 7.5M steps later, it was back to
  about 20. The most likely cause is the freshly initialised value network giving bad advantage estimates early
  on. This was not tested further.
- In every attempt, the walker alone held far better than the fallback did (0.62 to 1.00). **The fallback made
  things worse, not better.**

Humanoid detector numbers from calibration (calibration seeds only; reported, not tested):
- No-ladder falls on failing changes: 47, 41 and 40 of 150 in the three runs, with identical seeds, models and
  code. That spread is GPU numerical nondeterminism amplified by chaotic dynamics.
- Run 3: D0 alarmed before the fall in 29 of 40 falls, at a 9.5% control alarm rate. B2 (tracking error) alarmed
  before 38 of 40, at 10%. So on the humanoid, D0 looked no better than the simpler baseline.

## 3. Ant results (exploratory; test seeds 3800000+; Holm not applied)
200 test episodes per method (40 per condition). 22 fell before the change, which leaves 178 counted: 107 with a
failing change (payload, weak, joint) and 71 controls (nominal, push).

**Falls on failing changes, and distance walked** (figure: `figs/fall_rate_ant.png`):

| Method | Falls / 107 | Fall rate | Mean distance (m) | False stops on controls (level 2+) |
|---|---|---|---|---|
| B0, walker only | 7 | 6.5% | 23.6 | 0 / 71 |
| Ladder | **0** | **0%** (Wilson 95% upper 3.5%) | 20.7 | 3 / 71 (4.2%; 1.4 to 11.7%) |
| B1, stop on D0 alarm | 1 | 0.9% | 16.6 | 9 / 71 (12.7%) |
| B2, stop on tracking error | 4 | 3.7% | 19.5 | 14 / 71 (19.7%) |

Per condition, the B0 falls came from weak 5/36 and joint 2/35. Payload caused none. Controls: B0 nominal 1/34,
push 2/37; ladder nominal 0/34, push 2/37.

**Hypotheses, applied to Ant (exploratory; raw p values):**

| | Test | Result | Pass? |
|---|---|---|---|
| H1 | Falls cut by > 30 points | 6.5 points (95% CI 2.8 to 11.2) | No (could not pass: B0 was 6.5%) |
| H2 | False stops < 10% | 4.2%, one-sided upper 10.6%, p = 0.067 | No (point estimate under the bar, not significant) |
| H3a | Not worse than B1 by 10 points | -0.9 points, upper bound 0.0 | Yes |
| H3b | Walks further than B1 | +4.0 m (95% CI 2.6 to 5.6) | Yes |
| H4 | D0 stop beats tracking-error stop | 2.8 points (95% CI -0.9 to 7.5), p = 0.12 | No |

Secondary measures:
- Relative reduction: 100% (7 to 0), but with 7 events this is fragile.
- Blow-ups: none on Ant, so the sensitivity analysis matches the main one.

**Timing:**
- Weak motor: D0 alarmed in 27 of 36 episodes, median 1.05 s after the change. B0 weak falls came a median
  10.4 s after the change, and the alarm came first in 4 of 5.
- Joint: alarmed in 27 of 35, median 3.2 s. B0 falls came a median 5.15 s after the change; the alarm came
  first in 1 of 2.
- So on Ant, unlike the humanoid in Phase 0, falls were slow enough for the ladder to act.

The tradeoff figure (`figs/tradeoff_ant.png`) shows the ladder with the most falls prevented and the fewest false
stops of the three alarm methods. The timeline (`figs/timeline_ant.png`, seed 3800120, weak actuator 6) shows D0
rising about 2.5 s after the change and the ladder latching at level 2.

## 4. Caveats (read before citing the Ant numbers)
1. **The methods were not truly paired.** The prereg assumed the four methods would run identical episodes until
   the ladder acted. In fact, 166 of 200 ladder episodes (and similar numbers for B1 and B2) diverged from B0
   before the change, with no ladder action at all. Each method compiles to a slightly different GPU program,
   and the tiny numerical differences grow chaotically. So the comparisons are effectively between independent
   samples from the same seeds and conditions. The bootstrap intervals still apply, but the paired design gave
   no extra precision, and part of the 7 vs 0 gap could be run-to-run noise. For scale: in the humanoid
   calibration, B0 falls varied between 40 and 47 of 150 across identical runs.
2. **Level 3 (safe stop) could never fire on Ant.** D0 has a ceiling. The gain ratio is floored at 1e-3, which
   for Ant's most variable leg gives |z| = 19.453. Calibration set th3 to the 2/3 quantile of alarm peaks, and so
   many peaks sat at the ceiling that th3 equalled it. 45 test episodes reached the ceiling, but stored in
   float32 it falls just below th3, so no episode reached level 3. **The Ant "ladder" was in practice walk, then
   a 50/50 blend with the fallback.** This is a calibration design flaw I did not foresee.
3. **Ant's failing changes barely fail.** B0 fell in 6.5% of failing-change episodes, about the same as push
   (5.4%). The Ant sizes came from Rung 11b, where no Ant size caused many falls. H1's 30-point bar was out of
   reach from the start.
4. **The fallback is different on each body.** Ant used a fallback trained from scratch with speed weight 1.0
   (the original spec), which passed its gate. The humanoid deviations did not touch Ant.

## 5. What this means
- **For the brief's question on the humanoid, the answer is "not tested".** The blocker was not the detector but
  the fallback: three PPO attempts produced a policy worse than simply continuing to walk.
- **On Ant there is a hint that a cautious blend helps.** Blending the walker with a "stay up" policy after a D0
  alarm cut falls from 7 to 0 with 4% false stops. Stopping outright (B1) cut falls about as much but walked
  4 m less and stopped falsely three times as often. Given caveats 1 to 3, this is a hypothesis for a future
  pre-registered test, not a finding.
- **D0 did not beat the simpler tracking-error baseline (H4)** on either body's calibration or the Ant test.

## 6. Suggested next steps (each would need its own pre-registration)
1. **A humanoid fallback that passes the gate.** Options: fine-tune the walker with a low learning rate and keep
   the best checkpoint, pre-train the value function before unfreezing the policy, or simply use the unmodified
   walker as the fallback. The walker alone already held 62 to 100%.
2. **Fix the D0 ceiling.** Use a much smaller floor, or put th3 strictly below the cap.
3. **Make the comparisons truly paired.** Run all methods inside one compiled program (a method index as data,
   not as a code branch), so episodes are bit-identical until a response.
4. **Bigger Ant changes, or drop Ant.** At current sizes Ant does not fall enough to test a safety ladder.

## Files
- Prereg, deviations, Phase 0: `PREREG_12.md`, `DEVIATIONS.md`, `PHASE0.md`
- Results: `results/calibration12*.json`, `results/phase2_train.json`, `results/phase3.json`, `results/phase4.json`,
  `results/ant/test_outcomes.json`, `results/ant/test_traces.npz`, `results/humanoid/diag_fallback.json`,
  `results/*/fallback_report*.json`
- Figures: `figs/fall_rate_ant.png`, `figs/tradeoff_ant.png`, `figs/timeline_ant.png`

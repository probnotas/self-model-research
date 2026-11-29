# Rung 10: command gain catches every humanoid body change but also alarms on pushes; on Ant nothing works, and imagination error does not beat inverse mismatch, in simulation

*Simulation only (Brax, MJX backend). No hardware.*

**Provenance:**
- **Pre-registration:** [`PREREG.md`](PREREG.md) (commit `261d6f4`, before any Rung 10 code), plus Amendment 1 (`aa5ee27`, before any GPU run).
- **Code:** `91b0642`, `48b3358` and `8b6289c`, smoke-tested on CPU before any full-scale run.
- **Bug fixes found during the run:** `bca24a2`, `c9b5b25`.
- **Results:** `f76a355`.
- **Every deviation** is in [`DEVIATIONS.md`](DEVIATIONS.md), six in all. Three of them were found after first results had been seen (#3, #4 and #6); they are summarized under Limitations.
- **Raw results:** [`results/phase2.json`](results/phase2.json), [`results/phase3.json`](results/phase3.json), [`results/run.log`](results/run.log).

## What we tested and why

**Where it comes from:** a body-change detector, **command gain (D0)**, passed a pre-registered test on a simulated compliant pendulum. On a rigid Brax Ant it had already failed once in this repo (dev split, AUROC 0.737 against 0.90, [`experiments/brax_ant/RESULTS_RIGID.md`](../experiments/brax_ant/RESULTS_RIGID.md)).

**Rung 10 asks three questions on two Brax bodies, `ant` and `humanoid`:**
1. **H1:** does D0 transfer?
2. **H2:** does a JEPA-style **imagination error (A)** catch different body changes than an **inverse-dynamics mismatch (B)**?
3. **H3:** does the pendulum's "inverted signature" (a body change makes the robot quieter, so its prediction error *drops*) appear in latent space?

**Setup:**
- **Policies:** one PPO policy per body, frozen, run with Gaussian action noise σ = 0.05.
- **Episodes:** 20 s each. A body change, disturbance or delay starts at a random time t_c between 8 and 12 s.
- **Conditions (13 per body):**
  - nominal;
  - payload on the torso, +10, +25 or +50%;
  - one weak motor, at 70, 50 or 30% strength;
  - one joint at 2, 4 or 8× stiffness (humanoid) or 2, 4 or 8× damping (Ant, whose joint stiffness is 0);
  - push (control), a 0.2 s horizontal shove of 0.5 to 1.5× body weight;
  - observation delay (control) of about 50 or 100 ms.
- **Test seeds:** 1040000+, 30 episodes per condition per body, 390 per body. None were used for any choice.
- **Scoring:** every signal is scored the same way, a z against 100 nominal calibration episodes with a 1 s persistence rule. The alarm threshold is the 95th percentile on calibration. The primary analysis uses only episodes that stayed upright until t_c + 8 s.

**Policies:**

| | PPO steps | final eval reward | calibration episodes upright for 20 s | status |
|---|---|---|---|---|
| Ant | 20M | 1636.8 | **80 / 100** | confirmatory, logged in the 70 to 90% band (DEVIATIONS #5) |
| Humanoid | 30M | 8610.8 | **100 / 100** | adequate |

## Results

### H1: does the existing detector (D0) transfer? **FAIL on both bodies**

The pre-registered rule: on each body, D0's AUROC (body change vs nominal, sizes pooled) must be ≥ 0.85 for every change type, **and** its push false-alarm rate must be ≤ 10%.

| body | payload | weak motor | stiffness / damping | push false alarm | nominal false alarm | H1 |
|---|---|---|---|---|---|---|
| Ant | 0.43 (0.29 to 0.57) | 0.75 (0.64 to 0.86) | 0.51 (0.38 to 0.65) | 3.4% (1 of 29) | 4.0% (1 of 25) | **FAIL** (all three types below 0.85) |
| Humanoid | 0.92 (0.86 to 0.96) | 0.99 (0.98 to 1.00) | 1.00 (0.99 to 1.00) | **100% (2 of 2)** | 0.0% (0 of 30) | **FAIL** (push rule) |

AUROC with bootstrap 95% CIs, model seed 0. Model seeds 1 and 2 agree within 0.08 on every cell (Ant: payload 0.44 and 0.41, weak 0.76 and 0.77, damping 0.55 and 0.59; humanoid: payload 0.91 and 0.93, weak 0.98 and 1.00, stiffness 0.99 and 1.00).

![Phase 2 AUROC](figs/phase2_auroc.png)

**Figure 1.** D0's AUROC per condition, in simulation, with 95% CIs. Orange = body change, grey = control. The dashed line is the 0.85 bar. Missing humanoid bars: no delay episode stayed upright.

- **On the humanoid, D0 detects every body change** except the smallest payload (+10%: AUROC 0.76). It alarms on 79 to 100% of upright episodes for the other sizes, with a median time to detect of 1.2 to 3.9 s.
- **The humanoid push result rests on 2 episodes.** The pre-registered push (0.5 to 1.5× body weight for 0.2 s) knocked the humanoid over in **28 of 30** episodes. Both of the 2 that stayed upright alarmed. Counting falls as alarms (the secondary analysis), the rate is also 100%. Whether D0 would stay quiet after a push the humanoid survives is not answered by this run.
- **The humanoid fell in all 60 delay episodes,** so no delay false-alarm rate exists for it. On Ant, D0 alarmed on every upright delay episode (14 of 14 at 50 ms, 4 of 4 at 100 ms).
- **On Ant, D0 only weakly sees a weak motor** (best size, 30% strength: AUROC 0.88, alarm rate 39%). It sees neither payload nor damping. A payload makes D0 *lower* than nominal (AUROC 0.43, below coin-flip).

### H2: do imagination error (A) and inverse mismatch (B) catch different changes? **FAIL**

**The test:** the primary family is A vs B for each change type on each body: 6 paired bootstrap tests, Holm-Bonferroni corrected at family-wise α = 0.05.

AUROC per signal and change type, model seed 0, with 95% CIs:

| body | change | A imagination | B inverse | C state residual | A+B | D0 command gain |
|---|---|---|---|---|---|---|
| Ant | payload | 0.52 (0.39 to 0.64) | 0.52 (0.39 to 0.66) | 0.47 (0.33 to 0.60) | 0.53 | 0.43 |
| Ant | weak motor | 0.58 (0.46 to 0.70) | 0.52 (0.38 to 0.65) | 0.52 (0.39 to 0.66) | 0.56 | **0.75** |
| Ant | damping | **0.60** (0.48 to 0.72) | 0.53 (0.40 to 0.65) | 0.54 (0.38 to 0.69) | 0.59 | 0.51 |
| Humanoid | payload | 0.78 (0.69 to 0.85) | 0.78 (0.70 to 0.86) | 0.63 (0.51 to 0.75) | 0.79 | **0.92** |
| Humanoid | weak motor | 0.77 (0.67 to 0.85) | 0.67 (0.57 to 0.77) | 0.58 (0.47 to 0.69) | 0.76 | **0.99** |
| Humanoid | stiffness | 0.81 (0.72 to 0.89) | 0.75 (0.65 to 0.84) | 0.76 (0.66 to 0.86) | 0.78 | **1.00** |

The primary A vs B tests:

| body | change | predicted | AUROC_A − AUROC_B (95% CI) | p (two-sided) | Holm-significant |
|---|---|---|---|---|---|
| Ant | payload | A > B | −0.007 (−0.19 to 0.17) | 0.93 | no |
| Ant | weak motor | B > A | +0.066 (−0.11 to 0.24) | 0.45 | no |
| Ant | damping | B > A | +0.077 (−0.10 to 0.24) | 0.39 | no |
| Humanoid | payload | A > B | −0.006 (−0.09 to 0.08) | 0.91 | no |
| Humanoid | weak motor | B > A | +0.097 (−0.01 to 0.20) | 0.068 | no |
| Humanoid | stiffness | B > A | +0.064 (−0.02 to 0.15) | 0.15 | no |

- **No test is significant**, even before correction: the smallest p is 0.068, and Holm needs 0.0083 for the first test. With no crossover on either body, **H2 fails.**
- **The predicted directions were wrong where there was any trend.** We predicted B > A for weak motor and stiffness/damping. The point estimates went the other way, A ≥ B, on all four. Payload is a tie on both bodies.
- **Model seeds 1 and 2 show the same pattern:** A ≥ B on weak motor and stiffness/damping on both bodies, and payload within 0.08.

![Phase 3 AUROC](figs/phase3_auroc.png)

**Figure 2.** AUROC per signal and change type, in simulation, model seed 0, with 95% CIs. The dashed line marks 0.85 for reference only (H1's bar, which applies to D0).

**Also answered (exploratory, uncorrected):**
- **D0 is the best signal in 4 of the 6 body × change cases:** Ant weak motor and all three humanoid types. The exceptions are Ant payload, where D0 is last (0.43) and nothing exceeds 0.53, and Ant damping, where A (0.60) is highest but its CI includes 0.5. On the humanoid, D0 beats A by 0.14 to 0.23 AUROC.
- **A+B never beats the better single signal.** Its paired difference against the best of A and B is between −0.03 and +0.01 everywhere, with every CI including 0.
- **False alarms on the controls** (upright episodes):
  - Ant nominal: 4% (A+B, D0), 8% (A, B), 20% (C).
  - Ant push: A 21%, B 7%, C 10%, D0 3%.
  - Ant delay: every signal alarms on 79 to 100%.
  - We predicted B would false-alarm more on delay than A. On Ant at 50 ms it was the reverse: A 100%, B 79% (A − B AUROC difference +0.14, CI 0.01 to 0.31).
- **Pattern classifier** (multinomial logistic regression on the signed late z of A, B, C, D0 and raw motion; trained on seeds 1030000+, tested on 1040000+; chance 0.20):
  - **Ant:** balanced accuracy **0.51** (0.47 to 0.54). It identifies every upright delay episode (18 of 18) but never predicts "push" (0 of 29), and confuses payload with damping.
  - **Humanoid:** **0.37** (0.33 to 0.42). There are no upright delay episodes and only 2 push episodes, so in practice it separates three body-change types.
  - **Both CIs are above chance,** so the pattern "separates conditions" by the pre-registered rule. Most of Ant's score comes from the delay class.

### H3: does the inverted signature appear in latent space? **NULL**

**The rule:** the reference cases are those where the state residual C is inverted (inversion AUROC ≤ 0.40, with an upper bound < 0.50 on a Bonferroni-corrected CI). The candidates are the 6 body × change-type cases, so the CI is (1 − 0.05/6), about 99.2%.

- **No case qualifies,** so there is nothing for A to carry over: **H3 is a null** ("no raw-state inversion to carry over"), as pre-registered.
- **Closest: Ant payload.** C's inversion AUROC is 0.368, and its 95% CI (0.247 to 0.497) excludes 0.5. That would count at 95%, but not at the pre-registered corrected level. Ant weak motor (0.41) and Ant damping (0.38) lean the same way, with CIs including 0.5.
- **Exploratory:** where C leans inverted on Ant, A does not. On Ant weak motor, raw motion (0.40) and C (0.41) lean lower while A goes *up* (0.74). On the humanoid, A's late z rises for every body change (0.83 to 0.90), the opposite of an inversion.

![H3 strip plot](figs/phase3_h3_strip.png)

**Figure 3.** Per-episode signed late z (t_c + 3 s to t_c + 8 s) for raw motion, C and A, one dot per upright episode, in simulation. Below 0 means quieter, or lower error, than healthy.

**Falls** (test, of 30 per condition; the primary analysis excludes them):
- **Ant:** 1 to 7 per condition, including 5 of 30 nominal. Delays: 16 (50 ms) and 26 (100 ms).
- **Humanoid:**
  - 0 for nominal and payload +10 and +25%; 2 for +50%;
  - weak motor and stiffness: 6 to 13 per condition, the most at stiffness 8× (13; any physics blow-ups count as falls under DEVIATIONS #4);
  - push: 28; both delays: 30.

## What it means

- **On the humanoid, command gain is a sensitive body-change detector but not a specific one.** It catches weak motors and stiff joints almost perfectly (AUROC 0.99 to 1.00), and larger payloads too (0.92 pooled). But it alarmed on both pushes the humanoid survived. So the existing detector transfers on sensitivity, but this run can't show it ignores world events. The push test itself was too strong for this body: 28 of 30 pushed humanoids fell.
- **On Ant, nothing here detects payload or damping.** This matches the earlier rigid Ant run (damping 0.614 there, 0.51 here) and the risk disclosed in the pre-registration. This Ant policy is also weak: a reward of 1637 at 20M steps, and 20% of nominal calibration episodes fell. Ant's results may say as much about a marginal gait as about the detectors.
- **Imagination error and inverse mismatch are not complementary here.** They detect about the same things, A is slightly ahead where they differ, and combining them adds nothing. The mechanism behind our predicted B > A for one-joint changes was not borne out in this simulation.
- **The pendulum's inverted signature did not show up in Brax's raw state** at the pre-registered confidence, so the latent-space question (H3) could not be asked. Ant payload came close.

## Limitations

1. **Simulation only:** two stock Brax bodies (MJX), one PPO policy each, one action-noise level. Nothing here transfers directly to hardware.
2. **Three deviations were found after results had been seen**, all as bug fixes; none changed a hypothesis, threshold, seed, signal, window or metric (full details in `DEVIATIONS.md`):
   - **#3:** the humanoid rollout skipped Brax's action scaling, so the humanoid fell in every episode.
   - **#4:** a NaN (blown-up) simulation now counts as a fall. The PI chose this.
   - **#6:** the pod's disk was lost, so everything was regenerated with retrained policies.
   - **Seen before the fixes:** the reported numbers are this regeneration's. The first run's Ant numbers had already been seen (D0 payload 0.58, weak 0.87, damping 0.67, also an H1 fail); they differ because the policies were retrained.
3. **The humanoid push and delay controls are nearly empty:** 2 upright push episodes and no upright delay episodes. So H1's push criterion on the humanoid rests on 2 episodes, and no delay false-alarm rate exists for it.
4. **Ant's policy is marginal:** 80% adequacy and a reward of 1637. A stronger Ant policy might change Ant's results.
5. **Under 8× stiffness, the humanoid simulation sometimes diverges.** Those episodes count as falls (DEVIATIONS #4), which removes them from the primary analysis.
6. **Primary results use one model seed;** seeds 1 and 2 agree closely. The bootstrap CIs resample episodes within conditions and don't cover policy-training variance (one policy per body).

## Next step

Two concrete follow-ups, each needing its own pre-registration (not run here):
1. **Re-test D0's specificity on the humanoid with pushes it can survive.** For example, scale the push to the humanoid's recovery range and choose it on calibration seeds only. Rung 10's push test was too strong to measure false alarms.
2. **Re-test Ant with an adequate policy** (≥ 90% upright, e.g. more PPO steps) before drawing conclusions about payload and damping detection on Ant.

H2's mechanism (one-joint changes favour inverse mismatch) was not supported. Any further A vs B work should start from the observed pattern, A ≥ B, rather than from the original prediction.

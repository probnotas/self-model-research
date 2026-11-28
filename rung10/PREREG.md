# Rung 10 pre-registration: body-change detection in Brax, and imagination error vs inverse-dynamics mismatch

*Simulation only (Brax, MJX backend). Committed before any Rung 10 code exists and before any Rung 10 rollout. This file is not edited once results start; any deviation goes in `rung10/DEVIATIONS.md` with a reason.*

## Questions

1. Does the repo's body-change detector, validated on a simulated compliant pendulum, transfer to two Brax bodies (`ant`, `humanoid`)?
2. When a body changes, which signal catches it better? The candidates are:
   - **A, imagination error:** a JEPA-style latent world model's predicted next latent, compared against the encoded actual next latent.
   - **B, inverse-dynamics mismatch:** the action an inverse model infers from (s, s′), compared against the action commanded.
   - **C, state-space forward-model residual.**
3. Does the "inverted signature" (body change → quieter robot → lower prediction error) appear in latent space?

## Known before running (disclosed; not used to set any bar)

- **Rigid Brax Ant has already been tried in this repo, and it failed** (`experiments/brax_ant/RESULTS_RIGID.md`, dev split only, with a different change set). Command gain scored detection AUC 0.737 against a bar of 0.90:
  - weak motor 0.955;
  - heavier leg 0.637;
  - damped joint 0.614.

  Prediction-error self-models scored 0.742. **H1 below is therefore expected to fail on at least the stiffness/damping change for Ant.**
- **The inverted signature was found on a soft compliant pendulum** (k = 4): median motion 0.0501 → 0.0150, one-step error AUC 0.202. It is body-specific: a medium-stiffness joint got louder instead. Brax bodies are rigid, so it may not appear in raw state at all.
- **Body facts** (read from the Brax models before this pre-registration):

| | ant | humanoid |
|---|---|---|
| control step | 0.05 s | 0.015 s |
| actuators | 8 (all gear 150) | 17 |
| torso / total mass | 0.484 / 0.911 kg | 8.907 / 42.116 kg |
| joint stiffness | 0 everywhere | 0 to 20 |
| joint damping | 1 | 1 to 5 |

## Bodies, policies, episodes

- **Bodies:** `brax.envs.get_environment("ant" | "humanoid", backend="mjx")`, unmodified apart from the edits below.
- **Policies:** Brax PPO, one per body, policy seed 1, with a total budget of about 1 GPU hour for both.
  - **Ant:** the standard Ant settings from `experiments/brax_ant/common.py`, at 20M steps.
  - **Humanoid:** the standard Brax humanoid settings at 30M steps (2048 envs, batch 1024, 32 minibatches, discount 0.97, learning rate 3e-4, entropy 1e-2, reward scaling 0.1, normalized observations).
  - **Afterwards:** each policy is frozen and run deterministically, plus Gaussian action noise σ = 0.05 (as in `experiments/brax_ant`).
  - **Adequacy check, before any detector is fit:** a policy is adequate if ≥ 90% of nominal calibration episodes stay upright for the full 20 s. If one isn't, that's logged in `DEVIATIONS.md` and the body is run anyway, with fall counts reported.
- **Episodes:** 20 s each (ant 400 steps, humanoid 1,333 steps).
  - **The change, disturbance or delay starts at a random time t_c,** uniform on [8 s, 12 s] and drawn from the episode seed.
  - **Nominal episodes** get a pseudo-change time drawn the same way.
- **Fall:**
  - ant: torso height < 0.25 m, or flipped (as in `experiments/brax_ant`);
  - humanoid: torso height < 0.8 m.
- **The state the detectors see** is proprioceptive: joint positions without the global x, y (qpos[2:]) and velocities (qvel). It is taken from the observation the robot actually receives (so it's delayed under the delay control). Humanoid's actuator-force and contact-force observations are excluded, because they would expose a weak motor directly.

## Conditions (13 per body)

| condition | sizes | implementation (applied from t_c to the end) |
|---|---|---|
| nominal | n/a | none |
| payload | +10%, +25%, +50% | torso `body_mass` and `body_inertia` × (1 + p) |
| weak motor | 70%, 50%, 30% | `actuator_gear` of one actuator, chosen uniformly from the seed, × size |
| stiffness | 2×, 4×, 8× | for one actuated joint, chosen from the seed: `jnt_stiffness` and `dof_damping` both × size. Ant's stiffness is 0, so on Ant this acts through damping only |
| push (control) | 1 | horizontal force on the torso for 0.2 s, magnitude 0.5 to 1.5 × total body weight, random direction (as `push_short` in `experiments/brax_ant`) |
| delay (control) | 50 ms, 100 ms | observations delivered k control steps late, with the Rung 9 ramp: the delivered observation is from max(t − k, t_c). Nearest whole control step: ant k = 1, 2 (50, 100 ms); humanoid k = 3, 7 (45, 105 ms). Both the policy and the detectors receive the delayed observation |

Pushes and delays are not body changes. A detector that alarms on pushes fails H1.

## Seeds (all disjoint; checked unused in this repo)

| use | seeds | episodes per body |
|---|---|---|
| model training (nominal only) | 1010000 to 1010255 | 256 |
| calibration (nominal only: z-scores, thresholds, policy adequacy) | 1020000 to 1020099 | 100 |
| classifier training (all 13 conditions) | 1030000 + | 10 per condition |
| test (all 13 conditions) | 1040000 + | **30 per condition** |

Learned models (inverse, forward, JEPA) are fit with model seeds 0, 1 and 2. **Primary results use model seed 0;** seeds 1 and 2 are reported as a robustness check. **No threshold, window or model setting is chosen using test seeds.**

## Detectors and signals

**D0, the existing detector (Phase 2).** This is command gain, ported from `experiments/brax_ant/gain.py` (itself the Brax port of the pendulum detector in `experiments/fixes/`):
- The action noise r = a − π(s) is the probe. An inverse model predicts r_t from (s_t, π(s_t), s_{t+1}).
- Per actuator group, the gain is g = Σ r̂·r / Σ r² over a sliding 1 s window.
  - Ant groups: the 4 legs, as before.
  - Humanoid groups: each of the 17 actuators.
- D0's z is the max over groups of |z(log g)|.
- **Minimal change from the pendulum version:** no active fall probe. Falls are reported, not judged.

**Phase 3 signals.** All models are trained only on nominal model-training episodes:
- **A. Imagination error:** ‖ĝ(z_t, a_t) − f_target(s_{t+1})‖.
  - Encoder f: MLP state → 256 → 256 → 64.
  - Predictor g: MLP (z, a) → 256 → 256 → 64.
  - Target encoder: an EMA of f (decay 0.99).
  - Loss: MSE against the target latent, + 1.0 × VICReg variance hinge (std ≥ 1 per dimension) + 0.04 × VICReg covariance, on the online encoder output.
- **B. Inverse-dynamics mismatch:** ‖h(s_t, s_{t+1}) − a_t‖, where the MLP h predicts the full executed action.
- **C. State residual:** ‖f(s_t, a_t) − s_{t+1}‖, from the existing one-step forward self-model (`experiments/brax_ant/selfmodels.py`, the "one" model).
- **A+B (combination):** the average of |z_A| and |z_B|, window by window.
- **All MLPs** use 3 × 512 GELU layers (except the JEPA sizes above), AdamW, and 30 epochs, as in `experiments/brax_ant/selfmodels.py`. Errors are computed on normalized inputs.

**Scoring, identical for every signal** (the windows are in seconds, so they work for both control steps):
1. **Windowed value:** the mean of the signal over a sliding 1 s window ending at t, then log.
2. **z:** against the mean and SD of all windows in the 100 calibration episodes.
3. **Sustained statistic:** S_t = the minimum of |z| over the last 1 s, so it requires persistence. A brief push spike shouldn't count.
4. **Episode score:** E = the max of S_t for t in [t_c + 1 s, t_c + 8 s].
5. **Alarm threshold:** θ = the 95th percentile of E over the 100 calibration episodes, fixed before test.
6. **Alarm:** E ≥ θ.
7. **Time to detect:** the first t ≥ t_c at which S_t ≥ θ, minus t_c, in seconds and steps. Reported as the detection rate plus the median over detected episodes.
8. **Signed late z:** the z of the log mean signal over [t_c + 3 s, t_c + 8 s]. Used for the direction analysis (H3) and the classifier.

## Primary metrics (per body × signal × condition)

- **Detection AUROC,** body-change episodes vs nominal episodes, using E. Reported per change type (sizes pooled) and per size.
- **Time to detect.**
- **False-alarm rates:** on nominal, on push, and on each delay. False alarm = alarm rate.
- **95% CIs:** bootstrap, resampling seeds within each condition, 10,000 resamples, NumPy `default_rng(0)`. Paired comparisons between signals resample seeds jointly.
- **The primary analysis uses episodes that stay upright** until t_c + 8 s. Falls are reported per condition, and a secondary analysis counts a fall as an alarm.

## Hypotheses and pass/fail thresholds (fixed now)

**H1: the existing detector D0 transfers.**
- **Passes for a body if** both:
  1. D0's AUROC (body change vs nominal) is ≥ 0.85 for **each** of payload, weak motor and stiffness (sizes pooled, point estimate);
  2. D0's push false-alarm rate is ≤ 10%.
- **H1 passes only if both bodies pass.**
- **Reported, but not part of H1:** the nominal false-alarm rate (≈5% by construction) and the delay false-alarm rate.

**H2: imagination error (A) and inverse mismatch (B) catch different change types.**

Predicted direction, per change type, before running:

| change | predicted winner | why |
|---|---|---|
| weak motor | **B > A** | It changes the command-to-motion map at exactly one joint. The inverse model sees that joint move less than commanded every step. In A, a one-joint discrepancy is diluted across a 64-dimensional whole-body latent. |
| stiffness / damping | **B > A** | Same mechanism (the joint answers its command less), but weaker. In this repo's Ant run, the damped joint was the hardest change. |
| payload (torso) | **A > B** | It changes the unactuated torso dynamics and the loads on every leg, not one joint's command map. A whole-body latent prediction should register it. Inverse mismatch spreads thinly across all actuators. |
| push (control) | neither should alarm | It's transient, and the 1 s persistence rule should suppress it. |
| delay (control) | both will false-alarm, B more | A delay persistently misaligns (s, s′) with a, which is what B measures. |

- **H2 passes for a body if there's a crossover:**
  - at least one change type where AUROC_A − AUROC_B > 0 with a paired 95% CI excluding 0, **and**
  - at least one other change type where AUROC_B − AUROC_A > 0 with a paired 95% CI excluding 0.
- **H2 passes overall if it passes on at least one body.** Whether each predicted direction held is reported separately, type by type.

**H3: the inverted signature appears in latent space.**
- **"Signal X is inverted" for a body × change type means:** the one-sided AUROC (score = signed late z, higher = body change) is below 0.5, with its 95% CI entirely below 0.5.
- **H3 passes if,** for at least one body × change type where C (the raw-state residual) is inverted, A is also inverted.
- **If C is inverted nowhere,** H3 can't be tested here. It's reported as a null of the form "no raw-state inversion to carry over", and A's own inversion results are reported anyway.
- **Plot:** the same type as the Report 6 quiet-body figure. Per-episode signed late z, one dot per episode, grouped by condition, for raw motion ‖s′ − s‖, C and A.

**Also answered, with no pass bar:**
- **Which signal wins per change type:** AUROC with CIs and paired-bootstrap differences, for A, B, C and D0.
- **Does A+B beat both A and B?** Yes for a change type if the paired difference against the better single signal has a 95% CI excluding 0.
- **Can the pattern across signals tell conditions apart?**
  - A multinomial logistic regression (scikit-learn defaults, standardized features) on the signed late z of [A, B, C, D0, raw motion].
  - Trained on classifier-training seeds, tested on test seeds.
  - Classes: payload, weak motor, stiffness, push, delay (sizes pooled).
  - Reported: the confusion matrix and balanced accuracy with a bootstrap CI. "The pattern separates conditions" if the CI lower bound is > 0.20 (chance).

## Null results

- **H1 null:** any change type below 0.85 AUROC, or a push false-alarm rate above 10%, on either body. The report says where it breaks (body, change type, size).
- **H2 null:** no crossover on either body, i.e. one signal is at least as good everywhere, or the differences have CIs including 0.
- **H3 null:** C is inverted but A isn't; or C is inverted nowhere.
- **Every null is reported as a null in `REPORT.md`,** with no reframing as a success.

## Reproducibility and budget

- **One command per phase,** with every run's config and seeds logged to `rung10/results/`.
- **GPU time is logged.** Work stops for the PI's approval if the total passes 15 GPU hours.
- **Phase 4 (RoboJEPA) is a stretch goal and not pre-registered.** Nothing is downloaded before support for a simulable embodiment is confirmed, and the PI approves any GPU spend.

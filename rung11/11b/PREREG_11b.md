# Rung 11b pre-registration: fix the baseline, make body changes matter

*Simulation only (Brax MJX, Ant and humanoid). No hardware.* Written and committed before any Rung 11b
calibration, dev or test run. Code: `rung11/11b/` (CPU smoke-tested end to end, including the
baseline-invalid stop path).

## 1. Why this rung exists: the two problems with Rung 11
- **Broken baseline.** Full fine-tuning made the self-model worse than not learning at every learning rate
  tried (grid floor 1e-4). Dev mean imagination error (NIE), best full vs frozen: Ant 0.1129 vs 0.0913,
  humanoid 0.0553 vs 0.0317 (`rung11/results/phase3.json`).
- **H1 and H2 "passed" against that broken baseline.** Targeted updates only had to do less damage than
  full fine-tuning, not adapt. No strategy clearly beat frozen (humanoid: frozen had the lowest E30).
- **Body changes barely mattered.** The frozen model's NIE on a changed body rose only modestly over its
  nominal level: Ant shift 0.0089 / 0.0194 / 0.0109 (X, X+Y, Y) on a reference of 0.0817 (ratio about
  1.1 to 1.2); humanoid 0.0065 / 0.0145 / 0.0093 on 0.0143 (about 1.5 to 2.0). There was little for any
  learner to recover (`rung11/results/phase4.json`).

## 2. Reused from Rung 11 unchanged
Bodies, policies (`rung11/results/<body>/policy_params.pkl`), pretrained JEPAs with body code
(`jepa_code_s{0,1,2}.pkl`, not retrained), push (up to 0.3 x body weight, 0.2 s) and delay (1 control step
for 1 s) calibration, world-event rates and spacing, segment structure (S0 nominal, S1 X, S2 X+Y, S3 Y,
S4 nominal; segments U(45, 75) s), reset on fall with the body state kept, the 1 s post-reset exclusion,
probe sets (4 x 10 s event-free episodes per lifetime and state, 1024 transitions), the updater (tick 1 s,
lag 6 s, buffer 10 s, K = 4 steps of batch 256, AdamW wd 1e-4 for full/replay, Adam for targeted, EMA
target 0.99), the replay mix, all metric definitions (NIE, E30, recovery, forgetting, compute, harm),
the non-inferiority margin, bootstrap (10,000 over lifetimes), Holm-Bonferroni, and the fall-loop rule
(more than 10 falls in one segment). Code: `common11b.py` imports `rung11/common11.py`; `lifelong_11b.py`
and `analysis_11b.py` import Rung 11's Phase 3 and Phase 4 modules and reuse their functions as is.

## 3. Change 1: a working full fine-tune baseline
- **Grid** for full and replay, extended down: {1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3}.
- **No gradient clipping and no change to steps per update** (K = 4 for every strategy). Reason: keeps the
  update procedure, and therefore the H3 compute comparison, identical to Rung 11; the only knob is the
  learning rate.
- **Selection:** Rung 11's rule on the DEV lifetimes only: per body and strategy, the rate with the lowest
  mean NIE on the current body state over all ticks in S1 to S4 (oracle gate, model seed 0).
- **Targeted strategies keep their Rung 11 rates (no retuning):** code: Ant 3e-3, humanoid 3e-2;
  code + LoRA: 1e-3 on both. Their dev scores are logged only.
- **Baseline validity check (pre-registered stop rule):** on each body, full fine-tune at its chosen rate
  must have a strictly lower dev score than the frozen model. If this fails on either body,
  `lifelong_11b.py` writes `phase3b.json` with `baseline_valid: false` and exits (code 3) BEFORE any test
  lifetime is used, and the pipeline stops. I then report that to the PI; H1 to H4a are not run.

## 4. Change 2: body changes that matter (calibration rule; sizes recorded in Section 13 before Phase 1b)
- **Change types (per body):**
  - payload: torso mass and inertia x p;
  - weak motor: gear x g on one actuator drawn uniformly;
  - joint: stiffness and damping x k on the joint of one actuator drawn uniformly (Rung 10's change;
    Ant's joints have zero stiffness, so on Ant it acts as damping and is labelled "damp"; on the
    humanoid it is labelled "stiff").
- **Ladders (mildest first):**
  - payload p: 1.25, 1.5, 2, 3, 4, 6, 8
  - weak g: 0.85, 0.7, 0.5, 0.35, 0.2, 0.1, 0 (0 = dead motor)
  - joint k: 2, 4, 8, 16, 32, 64
- **Calibration episodes** (`cal_11b.py`), calibration seeds only: frozen Rung 11 policy, no reset, no
  world events, 40 s. Nominal until t_c = 10 s, then the change is held on for 30 s (window W). 50 episodes
  per rung, 100 for the no-change rung. Seeds 2500000 + 100000 x body index + 1000 x rung index + episode
  (Ant 2500000 to 2520049, humanoid 2600000 to 2620049).
- **Upright rate:** episodes upright at t_c are counted; an episode is upright if it does not fall in W.
  Wilson 95% CI logged.
- **Imagination-error ratio:** the frozen Rung 11 JEPA (model seed 0, code 0) NIE on all valid transitions
  in W pooled over the rung's counted episodes, divided by the same quantity for the no-change rung.
- **Choice per body and type:** walk the ladder mildest first. The first rung with upright rate >= 0.80
  AND ratio >= 2.0 is chosen ("meets target"). If a rung fails the upright rule before that, the previous
  rung is chosen and labelled "weak change". If the ladder ends without reaching 2.0, its last rung is
  chosen and labelled "weak change". If the mildest rung already fails the upright rule, there is no
  usable size: the pipeline refuses to continue and I ask the PI.
- **Recording:** after calibration I copy the chosen sizes, labels, upright rates and ratios into Section 13
  of this file and commit it as "rung11b sizes" BEFORE Phase 1b (no dev or test data exist until then).
- **Design choice for PI review:** because there are now three change types, each lifetime's (X, Y) is an
  ordered pair of distinct types drawn uniformly from the 6 possible pairs (Rung 11 had 2 types, so its
  pairs were payload/weak in either order). The weak-motor and joint changes draw separate actuators.
- **Single-change calibration only:** X + Y together (S2) is not calibrated; S2 may be harder to stay
  upright in. The fall-loop sensitivity analysis (Section 9) covers lifetimes where that happens.

## 5. Scope
- Strategies: frozen, full, replay, code, code + LoRA.
- Gates: ungated and oracle (Rung 11's oracle: drops [onset, onset + duration + 1 s] of every push and
  delay). No learned gate.
- Model seeds: 0 primary (all strategies x both gates); 1 and 2 robustness (oracle only, point estimates).

## 6. Seeds (fresh; disjoint from Rung 10's 1010000 to 1040389 and every Rung 11 seed)

| set | seeds | n per body |
|---|---|---|
| calibration episodes | 2500000 to 2520049 (Ant), 2600000 to 2620049 (humanoid) | 50 per rung, 100 no-change |
| **test lifetimes** | **2700000 to 2700023** | **24** |
| dev lifetimes (learning rate and baseline check only) | 2710000 to 2710007 | 8 |
| probe episodes | 2800000 + 1000 x (lifetime seed mod 100000) + 10 x state + episode | 4 per state per lifetime |
| nominal pretraining episodes | Rung 11's 2200000 to 2200255, regenerated only as the replay pool | 256 |

Rung 11 used 2110000 to 2227099, 2200000+ (pretraining), 2250000+, 2260000+, 2300000 to 2300023,
2310000 to 2310007, and probe seeds 2400000 to 2423033 and 12400000 to 12407033. The 11b probe seeds are
2800000 to 2823033 (test) and 12800000 to 12807033 (dev).

## 7. Metrics (identical to Rung 11, `rung11/phase4_analysis.py`)
NIE (1 - R^2 in the model's own target space) on four probe sets per lifetime after every tick; ref = the
frozen model's nominal NIE; frozen shift D per state; E30 (mean excess NIE over the first 30 s after each of
the four changes); recovery time (secondary); forgetting on the original body (ends of S1 to S3) and on
earlier bodies (X at the end of S2 and S3, X + Y at the end of S3); trainable parameters, analytic FLOPs per
gradient step, median wall-clock per update tick; harm = mean NIE over S1 to S4 for ungated minus oracle.
**"Did body changes matter" (reported, not a test):** the frozen model's test-probe ratio NIE(state) /
NIE(nominal), per state and per change type, next to the calibration ratio and the Rung 11 values.

## 8. Hypotheses (per body; model seed 0; test lifetimes; oracle gate for H1 to H3)
- **H1 (targeted recovers about as fast as full):** for T in {code, code + LoRA}, the per-lifetime difference
  E30(T) - E30(full) is non-inferior with margin delta = 0.20 x the mean frozen shift (mean of D_X, D_XY,
  D_Y over test lifetimes). Pass if the one-sided 95% bootstrap upper bound <= delta. p = bootstrap fraction
  >= delta. If delta <= 0, not testable (p = 1).
- **H2 (targeted forgets less than full):** for each T, forgetting(T) - forgetting(full) < 0 on the original
  body AND on earlier bodies; p = one-sided bootstrap fraction >= 0; T passes only if both reject after Holm.
- **H3 (targeted update time at most 0.5 x full):** median update wall-clock ratio <= 0.50. A measurement,
  outside Holm; parameters and FLOPs reported alongside.
- **H4a (pushes harm ungated updates; replication):** on full fine-tune, harm = NIE(ungated) - NIE(oracle)
  > 0; p = one-sided bootstrap fraction <= 0.
- **Holm-Bonferroni at alpha = 0.05 over 14 tests:** per body, H1 x 2, H2 x 4, H4a.
- Only interpreted if the baseline validity check (Section 3) passed.

## 9. Sensitivity and robustness (pre-specified)
- **Primary analysis: all test lifetimes.**
- **Fall-loop sensitivity:** H1, H2 and H4a repeated without lifetimes that have more than 10 falls in any
  segment, with their own Holm correction over the same 14 tests. Reported as a sensitivity check.
- **Robustness:** model seeds 1 and 2 (oracle), point estimates of E30 and of the H1 and H2 differences.
- **Exploratory:** ungated minus oracle for every strategy.

## 10. Commands (one per phase)
1. `./pod.sh run run_cal_11b.sh`: Phase 0b calibration. Then fetch, record sizes in Section 13, commit
   "rung11b sizes".
2. `./pod.sh run run_main_11b.sh`: Phase 1b data (`data_11b.py`), Phase 3b dev selection, baseline check
   and test runs (`lifelong_11b.py`; stops with code 3 if the baseline fails), Phase 4b analysis and figures
   (`analysis_11b.py`). Per-phase wall-clock goes to `gpu_time.log`.

## 11. Deliverables
`rung11/11b/REPORT.md` (Report #11b): did the baseline work, did body changes matter, H1 to H4a with CIs,
a side-by-side table against Rung 11, and a 3-sentence "Artem update". Figures in `rung11/11b/figs/`:
`recovery_vs_forgetting.png` (E30 vs forgetting, mean and 95% CI per strategy), `curves_<body>.png`
(error after each change: frozen, full, code + LoRA), `compute.png` (parameters, FLOPs, wall-clock).

## 12. Budget and limitations stated in advance
- Budget: estimated 1 to 1.5 A40 hours (calibration about 30 min, data about 15 min, updating about 15 min).
  I stop and check with the PI past 3 GPU hours.
- Simulation only. Imagination error is a proxy for usefulness (the RoboJEPA assumption, Zholus et al.,
  arXiv 2610.10515); planning and control with the updated models are not tested.
- Larger changes mean more falls; the upright rule is checked on single changes, not on X + Y.
- The weak-motor change on a random actuator mixes harmless and critical actuators (Rung 11 found
  hip-pitch and knee actuators critical on the humanoid); the calibration averages over them.
- A size can reach 2x on calibration episodes and still shift the test probes less (probes start on the
  changed body instead of switching mid-episode); both ratios are reported.
- The baseline check is a point comparison on 8 dev lifetimes; passing it by a small margin would make
  full fine-tuning a weak baseline, which the report will say.

## 13. Calibrated sizes (filled in after Phase 0b, before Phase 1b)
Phase 0b ran on 2026-12-03 on one A40 (745 s). Source: `rung11/11b/results/calibration_11b.json`. No dev or
test lifetime has been simulated yet. Sizes follow the Section 4 rule as written, with no changes.

| body | type | chosen size | label | upright (Wilson 95% CI) | NIE ratio vs no change |
|---|---|---|---|---|---|
| Ant | payload | torso mass x 8 | meets target | 43/43 = 1.00 (0.92 to 1.00) | 2.25 |
| Ant | weak motor | gear x 0 (dead motor) | meets target | 40/46 = 0.87 (0.74 to 0.94) | 2.03 |
| Ant | joint (damp) | x 64 | weak change (ladder ended below 2x) | 38/47 = 0.81 (0.67 to 0.90) | 1.50 |
| humanoid | payload | torso mass x 1.25 | weak change (upright rule failed at x 1.5: 29/50) | 50/50 = 1.00 (0.93 to 1.00) | 1.19 |
| humanoid | weak motor | gear x 0.85 | weak change (upright rule failed at x 0.7: 39/50) | 50/50 = 1.00 (0.93 to 1.00) | 0.94 |
| humanoid | joint (stiff) | x 4 | weak change (upright rule failed at x 8: 24/50) | 40/50 = 0.80 (0.67 to 0.89) | 1.58 |

No-change reference NIE: Ant 0.0823 (81/89 upright), humanoid 0.0198 (100/100 upright).

**Noted before any dev or test data exist:**
- On the humanoid no change type reaches 2x while staying upright; all three are "weak changes", and the
  weak-motor size (ratio 0.94) does not raise the frozen model's error at all on calibration episodes. The
  humanoid arm of 11b therefore cannot answer "do targeted updates recover from changes that matter"; it is
  run as pre-registered and reported with that label.
- Humanoid weak motor: the rule stops at the first upright failure (x 0.7: 39/50 = 0.78), so x 0.85 is
  chosen even though x 0.5 has 40/50 = 0.80. This follows Section 4 as written.
- Humanoid joint x 8 and above: NIE is about 1.0 (R^2 near 0), most likely because the stiff joint drives
  very large state values; those rungs fail the upright rule anyway and are not used.

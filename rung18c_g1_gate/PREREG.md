# Rung 18c pre-registration: a change gate from the self-model's surprise, calibrated per episode (G1)

SIMULATION ONLY (MuJoCo Playground Unitree G1, MJX, RunPod A40). Nothing here runs on hardware.

Committed before any test episode is simulated, with the gate settings (H, k, P) already chosen on training
seeds. Not edited after test episodes start; any deviation goes in RESULTS.md.

## Frozen (no refits in this rung)
- Rung 17 run-2 policy and self-models, from the laptop backup `brax_ant/g1_models_backup/`.
  After upload, md5 matched: walk params 7edd3c84..., detectors 5a1d7d29....
- Rung 17 changes and strengths: weak leg kp x0.7, damped leg x8, slippery patch x0.25, slippery floor x0.25,
  push 0.1 x body weight.
- Rung 18 sensor noise (0x, 0.5x, 1x, 2x; applied to the self-model, gate and classifier inputs; policy inputs,
  foot slip and contact stay clean, as in Rungs 18 and 18b) and mild terrain (2 cm).
- Rung 18b mixed-noise logistic, **10 s window only** (`rung18b_g1_gated/results/logistic_mixed.json`, "long"),
  and its healthy references (`refs.json`).
- `assert_same_space` (from 18b) runs on Rung 17's inverse and forward MLPs on held-out training transitions;
  the run fails on a mismatch. No other neural model is used.

## The gate (the only new component)
- **Signal:** the Rung 17 forward self-model's prediction error on noisy observations.
  - From the observed state at t, roll the forward model H steps open-loop with the executed actions. Compare
    the result with the observed state at t + H, each dimension divided by its healthy spread (the sd of
    s[t+H] - s[t] on clean training normal walks).
  - The error is the norm of that difference, available at time t + H.
  - H is 1 (exactly Rung 12's one-step surprise, B2) or 10 (0.2 s, multi-step), chosen on training seeds below.
  - The error is smoothed by a trailing 0.5 s mean, and steps after a fall are excluded.
- **Per-episode calibration:** changes start at tc ~ U(6, 8) s, so nothing is injected before t = 6 s. From
  t = 1 s to 5 s of the same episode, take the mean m and sd s of the smoothed error.
- **Trigger:** the first time in [5 s, tc + 6 s) at which the smoothed error has stayed above m + k x s for P
  steps in a row. The same span applies to normal walks, which also get a notional tc. Only triggered episodes
  go to the classifier, using the 10 s window starting at the trigger. The `step` feature compares the 5 s
  window at the trigger with the window after the turn, as in 18b. The turn now comes at tc + 16.4 s, so the
  10 s window after any trigger fits before it.
- **Choosing H, k, P (training seeds only):**
  - Grid: H in {1, 10}, k in {2, 3, 4, 5, 6, 8, 10}, P in {0.25, 0.5, 1, 2} s.
  - Eligible: training normal-walk pass-through <= 10% at EACH of 0x, 0.5x, 1x and 2x (128 normal walks,
    seeds 1860000+, training-only in 18b).
  - Among eligible settings, pick the highest mean detection of body + lasting-world changes (Rung 17 tuning
    seeds 1710000+, 30 per change type) over 0x, 0.5x and 1x. Ties go to larger k, then shorter P.
  - If no setting is eligible: stop and report; no test.

**Chosen on training seeds (`results/train_gate.json`), fixed from here on:** H = 10 steps (0.2 s), k = 3,
P = 25 steps (0.5 s). 50 of 56 settings were eligible.

| Training seeds | 0x | 0.5x | 1x | 2x |
|---|---|---|---|---|
| Normal walks passed (of 128) | 0.0% | 4.7% | 1.6% | 1.6% |
| Body + lasting-world changes detected (of 120) | 98.3% | 57.5% | 13.3% | 3.3% |

No eligible setting detected more than 13.3% at 1x on training seeds. So the test is expected to trip the step-2
stop rule (body-change detection < 50% at 1x). It is run anyway as pre-registered, to confirm on new seeds.

## Seeds
Test: 1910000+, 30 per type: normal walks plus weak, damp, slippery patch, slippery floor, push. Never used in
Rungs 17, 18 or 18b. Training: 1860000+ (normal walks) and 1710000+ (changes). Smoke: 1930000+ / 1935000+.

## Scoring rules
- **Body changes** (weak leg, damped leg): correct only if detected AND called body.
- **Lasting world changes** (slippery patch, slippery floor): correct only if detected AND called world.
- **Push:** correct if not detected, or detected and called world. Wrong if called body.
- **Normal walks:** correct if not detected, or detected and called world. Wrong if called body (a false repair
  flag). Normal walks are reported separately, not in the headline.
- **No call:** a detected episode whose 10 s window contains a fall gets no call. That counts as wrong for every
  type, and is reported.
- **Headline:** end-to-end accuracy over the 150 change episodes, with a bootstrap 95% CI (10,000 resamples).
- **Harmful errors:** a body change missed, called world or given no call; or anything else called body.
- **Note on "push".** Rung 17's push is a steady horizontal force applied while the pelvis is inside the patch,
  not a brief shove. With the later turn it lasts until the turn. The push rule above is applied as written.

## Hypotheses (flat ground)
- **H1 (gate quiet):** normal walks passed to the classifier <= 10% at each of 0x, 0.5x, 1x.
- **H2 (gate sensitive):** at 1x, the gate detects >= 85% of body changes AND >= 85% of lasting world changes.
- **H3 (false repair flags):** normal walks called body <= 5% at each of 0x, 0.5x, 1x.
- **H4 (end-to-end):** end-to-end accuracy >= 85% at 0x, 0.5x and 1x.
- 2x noise is exploratory, with no bar. Bars are on point estimates.

## Order and stop rules
1. Train on training seeds, choose H, k and P, write them above, and commit this file. No test seed is touched
   before this.
2. **Gate-only check on test seeds:** simulate all flat test episodes once (saved for step 3), and compute gate
   decisions at 1x only. If normal-walk pass-through > 30% OR body-change detection < 50%: STOP and report. No
   retuning on test seeds.
3. Full flat run: all noise levels, scored on the saved rollouts.
4. Exploratory: mild terrain + 1x noise, only if step 3 completes.
- **Budget:** 4 GPU-hours from pod creation (2026-12-20 19:33 UTC). If it is hit, stop and report.

## Metrics
- Gate: pass-through on normal walks; detection per change type; triggers before onset (counted as detected,
  reported separately); median detection delay after onset.
- End-to-end accuracy (headline) with CI; a per-change-type table; harmful errors; normal walks called body.
- Secondary: classifier accuracy on detected, attributable episodes; AUROC on them. AUROC is never called
  "percent correct".
- Falls per condition.

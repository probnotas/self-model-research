# Rung 18d pre-registration: slow-layer wear detection with a CUSUM gate, sudden and gradual changes (G1)

SIMULATION ONLY (MuJoCo Playground Unitree G1, MJX, RunPod A40). Nothing here runs on hardware.

Committed before any test episode is simulated, with d and h already chosen on training seeds. Not edited
after test episodes start; any deviation goes in RESULTS.md.

## Frozen (no refits)
- Rung 17 run-2 policy and self-models, uploaded from `brax_ant/g1_models_backup/`. md5 matched after upload:
  walk params 7edd3c84..., detectors 5a1d7d29..., g1_train.json 0325e096..., 18b gain bb58ff12... (unused).
- Rung 18b mixed-noise logistic, **10 s window only** (`logistic_mixed.json`, "long"), and its healthy references
  (`refs.json`).
- Rung 17 change strengths; Rung 18 noise (0x, 0.5x, 1x, 2x; on the self-model, gate and classifier inputs;
  policy inputs, foot slip and contact stay clean) and mild terrain.
- `assert_same_space` runs on Rung 17's inverse and forward MLPs on held-out training transitions; the run fails
  on a mismatch. These are the only neural models used.

## Episodes
- Straight walking at 0.8 m/s for about 60 s, then the turn and step test (Rung 17's `step` feature needs the turn).
  - Onset tc ~ U(6, 8) s, so nothing is injected before 6 s.
  - The turn comes at tc + 53 s (59 to 61 s).
  - Total length 72 s.
- **Sudden changes** (as in 18b/18c), at full strength from tc:
  - weak leg kp x0.7; damped leg x8; slippery patch x0.25; slippery floor x0.25;
  - push 0.1 x body weight, a steady force while the pelvis is in the patch corridor. The corridor runs the
    whole straight, so this push is sustained.
- **Gradual changes** (new), ramping linearly from no change at tc to the same full strength at tc + 40 s:
  - weak leg kp 1.0 to 0.7 (one random leg);
  - damping 1x to 8x (one random leg);
  - floor friction 1.0 to 0.25 (whole floor).
- Normal walks: no change.
- **Terrain (exploratory only):** the robot walks about 45 m straight, past the edge of Rung 18's 50 x 50 m
  heightfield. So the heightfield is enlarged to 100 x 100 m (1280 x 1280 cells, the same 7.8 cm cells and the
  same bump recipe, max 2 cm).

## The gate
- **Signal:** the Rung 17 forward self-model's 10-step (0.2 s) open-loop prediction error, as in 18c, on noisy
  observations.
  - The error is the norm over state dimensions of (predicted s[t+10] - observed s[t+10]), each dimension divided
    by its healthy spread (sd of s[t+10] - s[t] on clean training normal walks).
  - Steps after a fall carry no value.
- **Per-episode calibration:** z_t = (e_t - m) / sd, where m and sd are this episode's mean and sd of e over
  t = 1 to 5 s.
- **CUSUM:** S_t = max(0, S_{t-1} + z_t - d), starting from S = 0 at t = 5 s. Steps with no value leave S
  unchanged.
- **Trigger:** the first t in [5 s, tc + 42.8 s] with S_t > h. The triggered episode goes to the classifier with
  the 10 s window starting at the trigger. The `step` feature uses the 5 s window at the trigger and the window
  after the turn, as in 18c. The window always ends before the turn.
- **Choosing d and h (training seeds only, at 1x noise):**
  - Grid: d in {0.25, 0.5, 1, 1.5, 2}; h in {5, 10, 20, 40, 80, 160, 320, 640, 1280, 2560}.
  - Eligible: normal-walk trigger rate <= 5% per 60 s of walking. Rate = (share of the 128 training normal walks
    that trigger) x 60 / (mean search span in s, about 44.8 s).
  - Pick the eligible setting with the highest detection, at 1x, of body plus lasting-world changes (sudden and
    gradual) on training change episodes. Ties go to larger h, then smaller d.
  - If no setting is eligible: stop, no test.

**Chosen on training seeds (`results/train_gate.json`), fixed from here on:** d = 0.5, h = 20. 41 of 50
settings were eligible.

| Training seeds, d = 0.5, h = 20 | 0x | 0.5x | 1x | 2x |
|---|---|---|---|---|
| Normal-walk triggers per 60 s | 0.366 | 0.052 | 0.031 | 0.021 |
| Body + lasting-world changes detected (of 210) | 100% | 67.6% | 17.6% | 10.0% |

At 1x, by type: weak 6.7%, damp 16.7%, slippery patch 23.3%, slippery floor 53.3%, push 13.3%, gradual weak 3.3%,
gradual damp 13.3%, gradual floor 6.7%. Every setting with higher 1x detection triggers more than once per 60 s
on normal walks at 1x. So the test is expected to trip the step-2 stop rule (body detection < 50%). It is run
anyway as pre-registered, to confirm on new seeds.

## Seeds
- **Test:** 1950000 + 1000 x type index + i, 30 per type: normal walk, 5 sudden, 3 gradual (270 episodes). Never
  used in Rungs 17 to 18c.
- **Training:**
  - Normal walks: 1860000+ (128; training-only in 18b/18c).
  - Sudden changes: Rung 17 tuning seeds 1710000+ (30 per type).
  - Gradual changes: 1940000+ (30 per type, new).
- **Smoke:** 1960000+ to 1975000+.

## Scoring
- **Body changes** (weak leg, damped leg; sudden and gradual): correct only if detected AND called body.
- **Lasting world changes** (slippery patch, slippery floor, gradual slippery floor): correct only if detected AND
  called world.
- **Push:** correct if not detected, or detected and called world. Wrong if called body.
- **Normal walks:** correct if not triggered, or triggered and called world. Wrong if called body (a false repair
  flag). Normal walks are reported separately from the headline.
- **No call:** a detected episode whose 10 s window contains a fall gets no call. That counts as wrong for body
  and lasting-world changes and for push, and is reported.
- **Headline:** end-to-end accuracy over the 240 change episodes, with a bootstrap 95% CI.
- **Harmful errors:** a body change missed, called world or given no call; or anything else called body.
- **Detection delay:** trigger time minus onset (ramp start for gradual changes).

## Hypotheses (flat ground, 1x noise)
- **H1:** normal walks triggered <= 10%, AND normal walks called body <= 5%.
- **H2:** detection >= 85% for sudden body changes (weak + damp, 60 episodes) AND >= 85% for gradual body changes
  (60 episodes).
- **H3:** end-to-end accuracy >= 85% over all 240 change episodes.
- **H4:** median detection delay for gradual body changes <= 30 s after the ramp starts. The median is over all 60
  gradual body episodes, with misses counted as never detected. So if more than half are missed, H4 fails.
- **Exploratory, no bars:** 0x, 0.5x and 2x noise; 1x noise + mild terrain.

## Order and stop rules
1. Train on training seeds, choose d and h, write them above, and commit this file before any test episode.
2. **Gate-only check on test seeds:** simulate all flat test episodes once (saved), and compute gate decisions at
   1x. If normal-walk triggering > 30%, OR detection of sudden + gradual body changes (120 episodes) < 50%: STOP
   and report. No retuning on test seeds.
3. Full 1x scoring, then exploratory 0x, 0.5x and 2x (same saved rollouts), then mild terrain + 1x.
- **Budget:** 4 GPU-hours from pod creation (2026-12-20 20:55 UTC). If it is hit, stop and report.

## Metrics
- Gate: normal-walk trigger share and rate per 60 s; detection rate and median delay per change type; triggers
  before onset (counted as detected, reported separately).
- End-to-end accuracy (headline) with CI; a per-type table; harmful errors; normal walks called body.
- Secondary: classifier accuracy on detected, attributable episodes; AUROC on them. AUROC is never called
  "percent correct".
- Falls per type.

## Side task (report only, no effect on this rung)
Real G1 joint-position noise was estimated from a public Unitree dataset, before any training or test. Script:
`real_noise_estimate.py`; output: `results/real_noise_estimate.json`. The noise levels in this rung are unchanged.

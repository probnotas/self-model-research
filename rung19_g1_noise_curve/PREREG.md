# Rung 19 pre-registration: detection vs sensor noise, two observables, at a matched false-alarm rate (G1)

SIMULATION ONLY (MuJoCo Playground Unitree G1, MJX, RunPod A40). Nothing here runs on hardware.

This file is committed, with the gate settings chosen on training seeds filled in, before any test episode. It is
not edited after test episodes start; deviations go in RESULTS.md.

Supersedes the framing of 18b, 18c and 18d. Those were pass/fail tests at "1x" noise. Here they become points on a
detection vs noise curve. Whether 1x is realistic stays open.

## Why
- 18b, 18c and 18d all detect at 0x, partly at 0.5x, and fail at 1x. Two explanations remain:
  - **E1 (noise spec):** 1x is harsher than a real G1. Real G1 joint-position readings (public Unitree data, 18d side
    task) have noise of at most about 0.00003 rad, against 1x's 0.01 rad.
  - **E2 (observable):** the short-horizon prediction error the gates use does not carry the body change on a noisy
    walking body.
    - In the soft-pendulum work, prediction error alone gave inverted AUCs (0.05 to 0.48 across analyses; see
      `surprise_attribution/findings_arc.md` and `experiments/resonance-check/README.md`).
    - Fixes came from changing the feature or its window, not from thresholds or calibration.
- 18d's CUSUM accumulated the same observable more carefully, so it can't tell E1 from E2. This run compares two
  prediction horizons across a noise sweep.

**Correction to the earlier draft:** 18d did not use one-step error. It used the forward self-model's 10-step (0.2 s)
open-loop prediction error. 18c tried horizons of 1 and 10 steps on training seeds and chose 10. So the contrast here
is 0.2 s against 0.5 s.

## Frozen
- Rung 17 run-2 policy and forward/inverse self-models, from `brax_ant/g1_models_backup/`, with md5 checked after
  upload. Same-space checks on the inverse and forward MLPs; the run stops on a mismatch.
- Rung 18 noise vector (1x):
  - joint position 0.01 rad;
  - joint velocity 0.1 rad/s;
  - gravity 0.02;
  - gyro 0.05 rad/s;
  - linear velocity 0.05 m/s.
- Noise goes on the self-model and gate inputs only. The policy's inputs stay clean, as in Rungs 18 to 18d.
- Rung 18d episodes: straight walking at 0.8 m/s, onset U(6, 8) s, about 60 s straight, 72 s in total.
- Change types, as 18d:
  - **sudden:** weak leg kp x0.7; damped leg x8; slippery patch x0.25; slippery floor x0.25; push 0.1 x body weight,
    steady while the pelvis is in the patch corridor (which spans the whole straight, so the push is sustained);
  - **gradual:** linear ramps over 40 s to the same strengths (weak leg, damped leg, slippery floor);
  - normal walks.
- 18d's error and CUSUM code:
  - Error = norm of (predicted s[t+H] - observed s[t+H]), each dimension divided by its spread on clean training
    normal walks.
  - Per-episode z from that episode's 1 to 5 s.
  - S_t = max(0, S_{t-1} + z_t - d) from 5 s; trigger when S_t > h.
  - The trigger may fire up to onset + 42.8 s.
- The classifier is not used. This rung measures detection only.

## Design (paired)
- The same episodes and seeds go into every cell. The noise draws are seeded per episode and level, so both
  observables see the same noisy stream at each level.
- **Factor A, noise:** 0, 0.25x, 0.5x, 0.75x, 1.0x and 1.5x of the 1x vector.
- **Factor B, observable:**
  - `short`: H = 10 control steps (0.2 s), 18d's observable.
  - `window`: H = **25 control steps (0.5 s at 50 Hz)**.
- 12 cells.

## Matched false-alarm rate (training seeds only)
- **Training seeds:** 128 normal walks (1860000+), the Rung 17 sudden-change tuning seeds (1710000+, 30 per type),
  and the 18d gradual training seeds (1940000+, 30 per type).
- **In every cell, pick d and h:**
  - Grid: d in {0.25, 0.5, 1, 1.5, 2}; h in {5, 10, 20, 40, 80, 160, 320, 640, 1280, 2560}.
  - Eligible: training normal-walk triggers <= 5% per 60 s. Rate = (share of the 128 walks that trigger) x 60 / (mean
    search span in s).
  - Choose the eligible setting with the highest detection of body changes (weak and damped, sudden and gradual,
    120 episodes).
  - Ties go to larger h, then smaller d.
- **If no setting is eligible:** the cell's detection is recorded as 0 on test, not as an unconstrained number.
- This applies to `short` too. 18d's d = 0.5, h = 20 is not frozen, because it was matched only at 1x.

**Chosen on training seeds (`results/train19.json`), fixed from here on:**

| Noise | Observable | d | h | Eligible settings | Training triggers / 60 s | Training body detection (of 120) |
|---|---|---|---|---|---|---|
| 0x | short (H = 10) | 0.25 | 640 | 36 of 50 | 0.000 | 1.000 |
| 0x | window (H = 25) | 0.25 | 320 | 33 of 50 | 0.000 | 1.000 |
| 0.25x | short (H = 10) | 0.25 | 320 | 42 of 50 | 0.000 | 1.000 |
| 0.25x | window (H = 25) | 0.25 | 80 | 43 of 50 | 0.000 | 1.000 |
| 0.5x | short (H = 10) | 0.25 | 40 | 42 of 50 | 0.031 | 0.992 |
| 0.5x | window (H = 25) | 0.25 | 160 | 42 of 50 | 0.000 | 0.992 |
| 0.75x | short (H = 10) | 0.25 | 80 | 41 of 50 | 0.010 | 0.425 |
| 0.75x | window (H = 25) | 0.25 | 80 | 41 of 50 | 0.010 | 0.975 |
| 1x | short (H = 10) | 0.25 | 80 | 41 of 50 | 0.000 | 0.117 |
| 1x | window (H = 25) | 0.25 | 40 | 42 of 50 | 0.021 | 0.767 |
| 1.5x | short (H = 10) | 0.5 | 20 | 41 of 50 | 0.042 | 0.033 |
| 1.5x | window (H = 25) | 0.25 | 40 | 42 of 50 | 0.042 | 0.267 |

Implementation checks on training seeds:
- Same-space: inverse MLP R2 0.99, forward MLP R2 0.98.
- The GPU error rollout matches 18d's error code (max relative difference 1.1e-03 at H = 10, 2.4e-03 at H = 25).

## Test
- **New seeds:** 2050000 + 1000 x type index + i, 30 per type (normal walk, 5 sudden, 3 gradual; 270 episodes).
  - Checked against every earlier base (Rungs 17 to 18d: 1700000 to 1975000+). No overlap.
  - Simulated once; every cell is scored on the same saved rollouts.
- **Reported per cell:**
  - Detection rate with a 95% Wilson CI per change type, and for sudden body (weak + damped, 60) and gradual body (60).
  - Test-seed normal-walk triggers (count and per 60 s).
  - Triggers before onset.
  - Median delay, with misses counted as never detected.

## Primary outcome
- Detection vs noise, one curve per observable, at the matched false-alarm rate.
- **Breakdown point** = the largest noise level L such that detection >= 85% at L and at every lower level. Reported
  per observable and per change type. "None" means below 85% even at 0x.

## Hypotheses
- **H1 (supports E2):** for sudden body changes, `window`'s breakdown point is at least one noise step above
  `short`'s. "None" counts as one step below 0x.
- **H2 (rejects E2):** the two breakdown points for sudden body changes are equal. If neither observable reaches 85%
  even at 0x, H2 is "undetermined".
- **H3 (gradual):** `window` detects >= 50% of gradual body changes at its own sudden-body breakdown level. It fails if
  `window` has no breakdown point.
- **H4 (specificity, descriptive, no bar):** at each cell, body-change detection compared with slippery patch,
  slippery floor, gradual floor and push.
- H1 and H2 can't both pass. If `window`'s breakdown is below `short`'s, both fail; that is reported as the
  observable change hurting.

## Stop rule
- No stop on low detection. All 12 cells are run and reported.
- Stop only on implementation failure: a same-space check fails, the code crashes, or the rollouts are not finite. A
  cell with no eligible gate setting is recorded as 0, and the run continues.
- **Compute cap:** 3 GPU-hours from pod creation (2026-12-21 00:40 UTC, pod `28gopv7e9sgih1`, A40, $0.59/hr). Stop
  and report if it is hit. The pod is terminated at the end.

## Anchor marks (not part of the hypotheses)
- Real G1 noise is measured from public Unitree walking data (CPU only). The script is `real_noise_walking.py` (adapted
  from the 18e draft); the output is `results/real_noise_walking.json`.
- It covers leg joint positions (standing and walking) and the body-frame gravity vector (from the base quaternion).
  These are marked on the x-axis as a fraction of 1x for those channels.
- No public G1 data found records joint velocity, gyro or linear velocity, so those channels have no anchor. The curve
  scales every channel together, so it cannot be read at a single "real" point.

## Reporting
- RESULTS.md leads with the curve, not pass/fail, with "simulation only" in the first line.
- It says plainly that 18b, 18c and 18d's "failure at 1x" is reinterpreted, and that whether 1x is realistic remains
  open.
- Logs are force-added. Commit and push to `claude/surprise-attribution-experiment-ivcvjp`.

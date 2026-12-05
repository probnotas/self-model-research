# Rung 12 deviations from PREREG_12.md (simulation only)

## 1. Humanoid fallback reward: speed penalty 1.0 -> 0.1 (approved by the PI on 2026-12-04, before any test run)
- **What the prereg said (Section 6):** reward = healthy bonus 5 - 0.1 x control cost - 1.0 x horizontal torso speed.
- **What happened:** the first humanoid fallback (30M PPO steps) never learned: eval episode length about 20 steps
  (0.3 s) from the first to the last evaluation. The adequacy gate failed with 0 of 121 calibration episodes
  upright (payload 0/50, weak 0/44, joint 0/27), and Phase 2 stopped as pre-registered. No test seeds were used.
- **Diagnosis** (`diag_fallback.py`, `results/humanoid/diag_fallback.json`; 64 exploratory episodes, seeds
  3095000+, 300-step cap, fallback training environment without domain randomization): zero action lasted
  20 steps on average, the trained fallback 18, the walking policy 295 (97% reached the cap). So the environment
  is sound. But the walking policy earned -0.26 reward per step alive: episodes start mid-stride at walking
  speed, and the speed penalty outweighed the healthy bonus, so falling early (which ends the episode at 0
  reward) was the reward-maximizing behaviour. This was a design error in the reward, not in the gate.
- **Change:** humanoid speed weight 1.0 -> 0.1, so staying up always pays. Nothing else changes: same bonus,
  control cost, resets, pushes, domain randomization, PPO settings and seed, gate rule and calibration seeds.
  The detector models and the walking-state bank are reused (they do not depend on the fallback). The Ant
  fallback is unchanged (it passed its gate: 43/43, 45/45, 43/43). Calibration and the gate are re-run in full,
  because the gate and the ladder levels depend on the fallback.
- **Kept for the record:** the first humanoid fallback's report and the failed calibration file are saved as
  `results/humanoid/fallback_report_v1_failed.json` and `results/calibration12_v1_failed.json`.

## 2. Humanoid fallback warm-started from the walking policy (approved by the PI on 2026-12-04, before any test run)
- **What happened after #1:** with the speed penalty at 0.1, eval reward rose (about 12 to about 70 per episode),
  but episode length stayed at about 17 to 20 steps over all 30M PPO steps. The gate failed again: 0 of 116
  calibration episodes upright (payload 0/45, weak 0/43, joint 0/28). Phase 2 stopped as pre-registered; no test
  seeds were used. So the reward was not the only blocker: learning to catch a humanoid mid-stride from a random
  initialisation did not happen in 30M steps. The Ant fallback passed again (45/45, 44/44, 42/42).
- **Change:** the humanoid fallback's PPO starts from the walking policy's policy weights and observation
  normalizer (Brax `restore_params`); the value function is trained fresh, because the reward differs. Everything
  else stays as in #1 (reward with speed weight 0.1, resets, pushes, domain randomization, 30M steps, PPO seed 12).
  CPU smoke test: eval episodes start at about 98 of 100 steps, against about 20 without the warm start.
- **What this changes about the method:** the fallback is now "the walker, fine-tuned to slow down and stay up on
  changed bodies", not a policy learned from scratch to stand still. The report says so.
- **Also recorded (affects how calibration numbers are read):** with identical seeds, models and code, the B0
  calibration run gave different outcomes in the two runs (47 vs 41 of 150 failing-change episodes fell; chosen
  D0 threshold 17.2 vs 9.2). This is GPU numerical nondeterminism amplified by chaotic dynamics. Comparisons within
  one run remain paired, but single calibration numbers carry this run-to-run noise.
- **Kept:** `results/humanoid/fallback_report_v2_failed.json`, `results/calibration12_v2_failed.json`.

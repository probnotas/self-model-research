# Rung 10 deviations from PREREG.md

Each entry: what, why, and when (before or after any result).

1. **Calibration windows after a fall are excluded.** (Implementation clarification, made before any full-scale run.)
   - **What:** `PREREG.md` says z-scores use "all windows in the 100 calibration episodes". Windows that start at or after a calibration episode's fall step are excluded from the calibration mean and SD, and from the late-window statistic.
   - **Why:** calibration is meant to describe nominal behaviour. A body lying on the ground isn't that, and including it would inflate the healthy spread and hide real changes. Found while smoke-testing on CPU with a tiny, untrained humanoid policy that fell in every episode. No full-scale result existed.

2. **How H3's reference cases are chosen, which Amendment 1, item 2 left circular.** (Implementation clarification, made before any full-scale run.)
   - **The problem:** Amendment 1 sets the H3 CI level to 1 − 0.05/k, where k is the number of reference cases, but the reference cases are themselves chosen "by the same rule", which already needs that level.
   - **The resolution:**
     1. Reference cases (C inverted) are selected with a (1 − 0.05/k₀) CI, where k₀ is the number of candidate body × change-type cases on confirmatory bodies (up to 6).
     2. A is then tested in the k selected cases with a (1 − 0.05/k) CI.
   - **This is conservative at both steps,** and it is fixed in `phase3.py` before any real data exists.

3. **Bug fix: the humanoid rollout skipped Brax's action scaling.** (Bug fix, found after the first full run.)
   - **What:** Brax's `Humanoid.step()` rescales each action from [-1, 1] to the actuator control range (±0.4) before stepping the physics. `common.make_rollout` calls the physics pipeline directly, so it sent the raw action. Every humanoid command reached the motors 2.5 times too strong, and anything beyond ±0.4 was clipped. The policy observation's action term was unscaled for the same reason. `common.to_ctrl` now applies Brax's own formula in the rollout loop.
   - **Effect on the first full run:** the humanoid fell in every episode (calibration adequacy 0/100, falling after a median of 166 steps, about 2.5 s), so every humanoid number was NaN and the humanoid was exploratory. The same trained policy, run through Brax's own `env.step` with action noise 0.05, stayed above 0.8 m for all 1333 steps in 4 of 4 test episodes. PPO trained through `env.step`, so the policy itself was fine and is reused.
   - **Ant is unaffected.** `Ant.step()` does no rescaling (its control range is ±1), and the fix leaves Ant's code path unchanged (`scale_action=False`). Ant's rollouts and models are reused, not regenerated.
   - **Rerun:** humanoid rollouts and learned models deleted and regenerated (Phase 1 for the humanoid only), then Phases 2 and 3 for both bodies.
   - **This changes no hypothesis, threshold, seed, signal, window or metric.** It is disclosed because it changes every humanoid number, including whether the humanoid is confirmatory, and because it was found after the first full run's results (both bodies) had been seen.

4. **A simulation that blows up counts as a fall.** (Approved by the PI, found after the first full Phase 2 result.)
   - **What:** under the humanoid's strongest stiffness change (`stiff_8`, and once `stiff_4`), the MJX physics sometimes diverges: the state becomes NaN. A NaN torso height is never "below 0.8 m", so the fall check missed it, and those episodes were counted as upright with NaN signals. That crashed Phase 3's classifier. `common.fall_flags` now treats a non-finite height, up-component or proprio state as a fall at its first non-finite step. Rollouts are not regenerated: fall steps are recomputed when the rollouts are loaded.
   - **How many:** humanoid test 8 of 390 episodes (all `stiff_8`; 5 of them had not been flagged as falls), humanoid classifier-training 3 of 130 (2 `stiff_8`, 1 `stiff_4`). None in humanoid train or calibration, and none in any Ant split. Ant's numbers are unchanged.
   - **Effect:** those episodes leave the primary (upright) analysis and count as falls in the secondary analysis. Humanoid `stiff_8` upright test episodes: 20 of 30 before, 15 of 30 after.
   - **Why:** a diverged simulation is not upright walking, and a NaN signal can't be scored. The PI chose "count as a fall" over "exclude entirely".

5. **Ant policy adequacy is 85%, in the 70% to 90% band.** (Required log entry under the adequacy rule.)
   - **Reported run (the regeneration in #6):** Ant stayed upright for the full 20 s in **80 of 100** calibration episodes (81 of 100 until t_c + 8 s), with PPO at 20M steps and a final eval reward of 1636.8. Under the pre-registration, Ant stays confirmatory, with fall counts reported.
   - First run, superseded by #6: 85 of 100 (88 until t_c + 8 s), eval reward 1686.1.
   - Humanoid, reported run: 100 of 100 (adequate), eval reward 8610.8.

6. **Full regeneration after the pod was stopped.** (Before any result of this regeneration.)
   - **What:** the pod's `/workspace` was container disk, not a network volume, so stopping the pod deleted the policies, rollouts and models. Phases 1 to 3 are rerun in full from commit `bca24a2` (fixes #3 and #4 included), on a new A40 pod, with the same seeds and settings. PPO is retrained.
   - **Effect:** PPO training on a GPU is not bit-for-bit deterministic, so the new policies, and every number, can differ somewhat from the first run's (Ant PPO eval reward 1686.1, adequacy 85/100; humanoid 7633.6, 100/100 after #3). The numbers reported are this regeneration's. Its Ant adequacy is checked against the pre-registered rule again, and #5 is updated if it differs.
   - **GPU time before this regeneration** (its log was lost with the disk): first run phases 1 to 3 = 1363 + 360 + 242 s; humanoid rerun phase 1 = 444 s, phase 2 = 498 s, phase 3 crashed after about 2 to 3 min. About 50 minutes in total.

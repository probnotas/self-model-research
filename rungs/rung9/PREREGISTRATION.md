# Rung 9 pre-registration: can a self-model layer rescue sensor-delay failures?

*Simulation only.* This file is committed on its own, before any Rung 9 code was written and before any Rung 9 episode was run. Changes after this commit need the PI's approval, and any change is logged at the bottom of this file.

## Background

In Rung 8 (`experiments/rung-8-layer/`, pre-registration commit `452f32a`, results `c5b19d8`), the policy alone kept balancing under every body change. The only perturbation that broke it was a 2-step sensor delay: 0/30 successes, 11/30 falls, seeds 882000 to 882029. Neither self-model layer helped. The Rung 8 filter also had two design errors: its threshold was calibrated with the filter switched off, and when it fired it fell back to zero torque. Gravity tilt was infeasible and is out of scope here.

## Held fixed (identical to Rung 8, imported from `experiments/rung-8-layer/rung8.py`, not modified)

- **Body:** `PerturbedCompliant` (soft series-elastic joint, k = 4 N·m/rad, hysteresis, spring damper, motor inertia and friction, joint damping), no sensor noise, Pendulum-v1 m = 1 kg, l = 1 m, dt = 0.05 s, torque limit 2 N·m.
- **Policy:** the CEM model-predictive controller `planner.choose_action` (horizon 20, 100 candidates, 5 iterations, 10 elites), planning through `compliant_models/soft_none.pt`.
- **Self-model:** the same file, `compliant_models/soft_none.pt`. Not retrained, and not trained on delayed data.
- **Episode:** 500 steps (25 s). Start within ±0.2 rad and ±0.2 rad/s of upright, drawn from the seed exactly as in Rung 8. The CEM's random numbers are seeded with `np.random.seed(seed)`.
- **Delay mechanism:** Rung 8's `sensor_delay`, switched on at step 50 through `env.perturb({"delay": k})`. From step 50 on, the policy receives observations k steps old. Because the buffer starts filling at the onset, an observation's age ramps from 0 to k over the first k steps after onset, exactly as in Rung 8.
- **Success (primary metric), the Rung 8 definition:** the arm never passes 90° from upright at any step, and |θ| ≤ 10° on each of the final 50 steps.

## Arms

All arms use the same policy. They differ only in what is handed to it, or in which command is executed.

1. **Policy alone (baseline).** The policy receives the delayed observation and its command is executed.
2. **Policy + fixed filter.** At each step t ≥ 1, compute e_t = ‖o_t − f(o_{t−1}, u_{t−1})‖, where o is the observation the robot receives, u is the executed command, and f is the self-model.
   - If e_t > τ, hold the last executed command: u_t = u_{t−1}. **Never zero torque.**
   - Otherwise, u_t = policy(o_t).
   - **Calibrating τ, with the filter ON:** use delay 0, the healthy body, and calibration seeds 891000 to 891019. Start with τ_0 = ∞. In round i, run all calibration episodes with the filter active at τ_i, then set τ_{i+1} = the 99th percentile of every e_t from that round. Stop when |τ_{i+1} − τ_i| / τ_i < 5%, or after 5 rounds; use the last τ.
   - τ is fixed and saved to `results/calibration.json` before any test episode is run. No test seed is used for calibration.
3. **Policy + state predictor.** Keep a buffer of the executed commands.
   - At each step, take the received observation o and its age a (in steps), and roll it forward a steps through the self-model with the a commands executed since that observation was taken: ŝ = f(…f(f(o, u_{t−a}), u_{t−a+1})…, u_{t−1}).
   - Feed ŝ to the policy.
   - **The age is the layer's only extra information.** It corresponds to a sensor timestamp. The layer is not told the true state, the body parameters, or the hidden motor and spring state.
   - **With a = 0, ŝ = o exactly, so this arm must be bit-identical to the policy alone.** This is checked by a unit test before the main run; if the test fails, the main run doesn't start.
4. **Oracle (upper bound).** The policy receives the true, current, undelayed observation.

## Delay levels

| delay (control steps) | delay (ms) | role |
|---|---|---|
| 0 | 0 | sanity reference (no delay); not part of any pass bar |
| 1 | 50 | smaller than Rung 8 |
| **2** | **100** | **the Rung 8 delay that broke the policy; the primary test** |
| 4 | 200 | larger than Rung 8 |

## Seeds (same held-out protocol as Rung 8: calibration and test seeds disjoint, paired across arms)

- **Filter calibration:** 891000 to 891019 (20 seeds; delay 0; filter arm only).
- **Test:** 892000 to 892049. That's 50 seeds, each run in every arm × delay cell (4 arms × 4 delays × 50 = 800 episodes).
- **Constraints:** no seed in either range has been used by any earlier experiment in this repo. No parameter is tuned on test seeds.

## Hypotheses and pass bars

**H1 (primary).** A state-predictor layer that uses the learned self-model to roll delayed observations forward to the present raises success under sensor delay by at least 15 percentage points over the policy alone.

- **Pass bar, at delay = 2 steps (100 ms) only:** success(predictor) − success(policy alone) ≥ **15 pp**, **and** the paired bootstrap 95% CI of that difference excludes 0 (lower bound > 0).
  - The CI: resample the 50 test seeds with replacement, 10,000 resamples, percentile interval, NumPy `default_rng(0)`.
- **Both conditions are required.** Anything else is a **null** and is reported as one.

**H2 (secondary).** The fixed filter (hold the last command; threshold calibrated with the filter ON) won't hurt, and may help modestly.

- **"Won't hurt" passes** if, at every delay level (0, 1, 2 and 4), the upper bound of the paired bootstrap 95% CI of success(filter) − success(policy alone) is ≥ 0. In other words, there's no significant drop anywhere.
- **"May help" is descriptive only:** the point estimates and CIs are reported, with no pass bar.

## Metrics

- **Primary:** success rate per arm × delay, with a bootstrap 95% CI per cell (same procedure as above).
- **Secondary, all reported per arm × delay:**
  - **Mean tracking error:** mean |θ| in degrees (wrapped to ±180°) over steps 50 to 499.
  - **Fall rate:** passing 90° at any step.
  - **Predictor only:** prediction error of the rolled-forward state against the true current state, mean ‖ŝ_t − s_t‖ on the observation vector [cos θ, sin θ, θ̇] over steps 50 to 499. For comparison, the same error for the raw delayed observation ‖o_t − s_t‖ (what the policy alone is given).
  - **Filter only:** the fraction of steps on which it held the last command.

## Analysis plan

- **Per-delay success with bootstrap CIs,** and paired differences against the policy alone, as defined above. One plot: success vs delay, one line per arm.
- **Delays 0, 1 and 4 are reported descriptively.** Only delay 2 carries the H1 pass bar.
- **No post-hoc metric changes, no extra hypotheses scored as confirmatory, no exclusion of seeds.** Any additional analysis is labelled exploratory.
- **Raw per-episode results are saved as CSV** in `rungs/rung9/results/`.

## Known before running (disclosed, not used to set the bars)

- **Rung 8 baseline:** the policy alone at delay 2 had 0/30 successes and 11/30 falls on different seeds (882000 to 882029).
- **The self-model's floor:** `soft_none.pt` has a known one-step error floor of about 0.09 on the soft body while balancing (`surprise_attribution/findings_arc.md`), larger than the balancing motion itself. Rolling it forward 2 to 4 steps may compound that error, so H1 may fail.
- **What the observation can't show:** the observation doesn't contain the hidden motor and spring state, so the self-model can't predict it.
- **The oracle at any delay** receives exactly what the policy alone receives at delay 0, so it's expected to match the delay-0 policy.

## Change log
(none)

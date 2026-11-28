# Rung 9: a self-model state predictor rescues sensor-delay failures, in simulation

*Simulation only, single joint, no hardware.* The pre-registration is [`PREREGISTRATION.md`](PREREGISTRATION.md) (commit `e275f73`, committed alone before any code or episode). The code, unit test and filter calibration were committed in `6da309c`, and the analysis script in `837c308`, both before any test result existed. Raw results: [`results/episodes.csv`](results/episodes.csv), one row per episode.

## What we tested and why

In [Rung 8](../../experiments/rung-8-layer/RESULTS.md), a model-predictive controller on a simulated soft compliant pendulum kept balancing under every body change we tried. The one perturbation that broke it was a **2-step (100 ms) sensor delay**: 0/30 successes. Neither self-model layer helped. The Rung 8 filter also had two design errors: its threshold was calibrated with the filter switched off, and it fell back to zero torque.

**Rung 9 asks one question:** can a layer between the sensors and the policy, built on the same learned self-model, rescue those delay failures? The body, policy, self-model (`soft_none.pt`, not retrained), start states and success metric are identical to Rung 8. Only the layer changes.

## Arms

| arm | what the policy receives, or which command runs |
|---|---|
| policy alone | the delayed observation |
| fixed filter | if the self-model's one-step prediction misses the next observation by more than τ, hold the last command (never zero torque). τ = 0.242, the 99th percentile of that error on undelayed calibration runs **with the filter on** (seeds 891000 to 891019, converged in 2 rounds) |
| state predictor | the delayed observation, rolled forward through the self-model with the commands sent since it was taken (as many steps as the observation is old) |
| oracle | the true, current, undelayed observation (upper bound) |

**Unit test, passed before the main run:** with no delay, the predictor arm is bit-identical to the policy alone (every angle and command, 3 seeds).

**Test seeds:** 892000 to 892049. That's 50 seeds, paired across all arms and delays, and never used before. The delay switches on at step 50 of 500, as in Rung 8.

**Success** is the Rung 8 definition: the arm never passes 90°, and |θ| ≤ 10° on each of the final 50 steps.

## Results

Success rate, with bootstrap 95% CIs (50 seeds per cell; 10,000 resamples):

| delay | policy alone | fixed filter | state predictor | oracle |
|---|---|---|---|---|
| 0 steps (0 ms) | 100% (100 to 100) | 100% (100 to 100) | 100% (100 to 100) | 100% (100 to 100) |
| 1 step (50 ms) | 88% (78 to 96) | 94% (86 to 100) | 100% (100 to 100) | 100% (100 to 100) |
| **2 steps (100 ms)** | **2% (0 to 6)** | **0% (0 to 0)** | **92% (84 to 98)** | **100% (100 to 100)** |
| 4 steps (200 ms) | 0% (0 to 0) | 0% (0 to 0) | 0% (0 to 0) | 100% (100 to 100) |

![Success vs delay](results/success_vs_delay.png)

**Figure 1.** Success vs sensor delay, one line per arm, in simulation. Error bars are bootstrap 95% CIs. The dotted line marks the delay that broke the policy in Rung 8.

Paired differences from the policy alone (percentage points, bootstrap 95% CI):

| delay | filter | state predictor | oracle |
|---|---|---|---|
| 1 step | +6 (−4 to +16) | +12 (+4 to +22) | +12 (+4 to +22) |
| **2 steps** | −2 (−6 to 0) | **+90 (+82 to +98)** | +98 (+94 to +100) |
| 4 steps | 0 (0 to 0) | 0 (0 to 0) | +100 (+100 to +100) |

Secondary metrics (means over steps 50 to 499; per-arm values are in `results/summary.json`):

| delay | falls: policy / filter / predictor / oracle | mean tracking error, degrees: policy / filter / predictor / oracle |
|---|---|---|
| 1 step | 1 / 0 / 0 / 0 | 3.8 / 3.4 / 2.4 / 1.4 |
| 2 steps | 29 / 33 / **0** / 0 | 56.8 / 80.0 / **3.7** / 1.4 |
| 4 steps | 50 / 50 / 50 / 0 | 160.4 / 161.1 / 131.9 / 1.4 |

- **The filter held the last command on** 1.2% of steps at 0 delay, 7.4% at 1 step, 5.8% at 2 steps and 2.3% at 4 steps.
- **The predictor's estimate is not closer to the true state than the raw delayed observation:** mean prediction error of the rolled-forward state ‖ŝ − s‖ = 0.113 (1 step), 0.224 (2 steps) and 0.280 (4 steps). In the same episodes, the raw delayed observation's error was 0.096, 0.208 and 0.359.

## Did it pass the pre-registered bar?

**H1 (primary): yes.** At the Rung 8 breaking delay (2 steps, 100 ms), the state predictor raised success from 2% to 92%. That's **+90 percentage points (95% CI +82 to +98)**, against a pre-registered bar of at least +15 with a CI excluding 0.

**H2 (secondary, "the fixed filter won't hurt"): yes, but only narrowly.** No delay showed a significant drop. At 2 steps the CI upper bound is exactly 0 (−2 points, CI −6 to 0), so this passes by the letter of the rule with no margin. On "may help", it did not: the filter added nothing significant at any delay (+6 at 1 step, CI −4 to +16), and at 2 steps it fell more often than the policy alone (33 vs 29 falls).

## What this means

- **In this simulation, the delay failures were rescued by rolling the observation forward through the self-model,** not by detecting them. Feeding the policy a self-model estimate of "now" instead of "100 ms ago" rescued 45 of the 49 episodes the policy alone lost (46 of 50 succeeded in total), with no falls.
- **The predictor helps even though its estimate isn't more accurate on average.** Its errors against the true state are about the same size as the raw delayed observation's (exploratory check on 5 seeds at 2 steps: angle error 1.89° vs 1.76°, velocity error 0.19 vs 0.20 rad/s; `results/exploratory_pred_components.json`).
  - **Our interpretation, not tested here:** the benefit comes from making the state the policy sees consistent with the commands it has already sent, the idea behind the classic Smith predictor. Without that, the controller keeps reacting to motion its own in-flight commands are already correcting.
- **Detecting mismatches and holding the command (the fixed filter) is not a fix for delay.** Holding a command doesn't remove the lag.

## What this does NOT show

- **It doesn't rescue larger delays.** At 4 steps (200 ms), the predictor failed in all 50 episodes, like every other non-oracle arm. Its benefit has a ceiling between 100 and 200 ms here, probably set by the self-model's compounding one-step error.
- **It isn't evidence that the predictor knows the true state better.** See the prediction-error numbers above.
- **It says nothing about body changes, noise, or delays that vary.** The delay was constant and known (the layer used each observation's age, as a sensor timestamp would give it), there was no sensor noise, and the body was healthy.
- **The H2 pass isn't evidence the filter is useful.** It passed with no margin and helped nowhere.

## Limitations

1. **Simulation only.** One simulated soft series-elastic joint (k = 4 N·m/rad). Its parameters were chosen, not measured from a device.
2. **Single joint, single policy** (a CEM model-predictive controller), **single self-model** (`soft_none.pt`, one training seed).
3. **The delay switches on mid-episode** (step 50), with the age of observations ramping up over the first steps. That is the Rung 8 mechanism, kept unchanged.
4. **The layer is told each observation's age.** On real hardware that needs reliable timestamps.
5. **50 test seeds per cell.** The 2-step result is far from the bar, but the 1-step differences are small and their CIs are wide.
6. **The component-wise prediction check is exploratory,** on 5 seeds, and wasn't pre-registered.

## Next step

Carry the state predictor onto the real one-joint rig, where the Pi Zero adds genuine I2C/USB sensor and command latency.
- **Measure that rig's actual delay distribution first,** including its jitter.
- **Pre-register the same comparison** (policy alone vs predictor, success and tracking error) at the measured delay.
- **Two things to watch on hardware:**
  - a self-model trained on the rig's own data will have a different error floor, which sets where the 4-step-style collapse happens;
  - the timestamps the predictor relies on have to be real.

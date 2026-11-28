# Rung 9b pre-registration: where does the state predictor break under sensor delay?

*Simulation only.* This file is committed on its own, before any Rung 9b test episode was run. Changes after this commit need the PI's approval and are logged at the bottom.

## Question

At what sensor delay does the self-model state predictor stop rescuing the policy?

[Rung 9](../rung9/REPORT.md) found that it rescues 100 ms (policy alone 2% → predictor 92%) and fails completely at 200 ms (0%). Rung 9b locates the cliff between the two.

**This is a characterization rung, not a pass/fail test. There is no pass bar; the result is the cliff location.**

## Reused unchanged from Rung 9 (`rungs/rung9/`)

- **Environment and policy:**
  - Body: Rung 8's `PerturbedCompliant` physics (soft series-elastic joint, k = 4, no sensor noise).
  - Policy: the CEM model-predictive controller planning through `compliant_models/soft_none.pt`.
  - Self-model: the same file, not retrained.
- **Episodes:** start states, seeding, a 500-step episode, and the delay switching on at step 50 with the same ramp: delivered readings are never older than the onset.
- **The four arms and their code:** policy alone, fixed filter, state predictor, oracle.
- **The filter threshold:** τ = 0.24189328968524929, taken from `rungs/rung9/results/calibration.json`. Not recalibrated.
- **The timestamp setup:** the predictor is told each observation's age.
- **Success,** the Rung 8 and Rung 9 definition: the arm never passes 90°, and |θ| ≤ 10° on each of the final 50 steps.
- **Nothing is retrained or retuned.**

## The only additions (decided by the PI before this pre-registration; needed only because 125 and 175 ms are not whole 50 ms control steps)

1. **Sub-step delay buffer.** The environment records the reading after every 5 ms physics sub-step and delivers the reading from exactly d ms ago. The physics is unchanged.
2. **Fractional roll-forward.** For an observation age of a steps with a fraction (e.g. 2.5), the predictor rolls the observation forward floor(a) steps and ceil(a) steps through the self-model with the commands sent. It blends the two linearly by the fraction, then renormalizes (cos θ, sin θ) to unit length. At whole ages this is Rung 9's predictor exactly.

**Verified before this pre-registration** (`results/verify.json`, on Rung 9 *calibration* seeds 891000 to 891002, never test seeds):
- The new path's physics differs from Rung 8's by 0.0 over 400 random-torque steps.
- At 100 and 200 ms, all 24 episodes (4 arms × 2 delays × 3 seeds) are bit-identical to Rung 9's own code path, in every angle and every command.
- The fractional path was run once at 125 and 175 ms to confirm it executes; no outcome was looked at.

## Design

- **Delays:** 100, 125, 150, 175 and 200 ms, i.e. 2, 2.5, 3, 3.5 and 4 control steps.
  - 100 and 200 ms are anchors that re-test Rung 9's endpoints on fresh seeds.
- **Arms:** policy alone, fixed filter, state predictor, oracle.
- **Seeds:**
  - Test seeds 893000 to 893049 (50, the same count as Rung 9), paired across all arms and delays. That's 4 × 5 × 50 = 1,000 episodes.
  - Checked unused by any earlier rung or experiment in this repo.

## Metrics and defined outputs (fixed now)

**Primary:** success rate per arm per delay, with a bootstrap 95% CI. The bootstrap is the same procedure as Rung 9: resample the 50 seeds with replacement, 10,000 resamples, percentile interval, NumPy `default_rng(0)`.

**Defined outputs:**
1. **Cliff point:** the smallest tested delay at which the predictor's success CI upper bound is below 50%. If no tested delay meets this, the cliff is reported as "beyond 200 ms or not reached", and 200 ms is reported as below 50% only if its CI upper bound is.
2. **Safe-operating limit:** the largest tested delay d at which the predictor's success CI lower bound is ≥ 80%, **at d and at every smaller tested delay**. If 100 ms itself fails this, the limit is reported as "below 100 ms".
3. **Gap closed at each delay:** (predictor − policy) / (oracle − policy), using success rates.
   - The point estimate is reported, with a paired bootstrap 95% CI (resamples where oracle − policy = 0 are dropped).
   - If oracle − policy = 0 in the data, gap closed is "undefined".

**Secondary, reported descriptively** (same definitions as Rung 9): fall rate, mean tracking error, predictor prediction error, raw delayed-observation error, filter hold fraction.

## Reproduction check (done first)

- **What it compares:** for every arm, the 100 ms and 200 ms success point estimates should fall inside the corresponding Rung 9 95% CIs.
  - At 100 ms: policy 0 to 6, filter 0 to 0, predictor 84 to 98, oracle 100 to 100.
  - At 200 ms: policy, filter and predictor 0 to 0, oracle 100 to 100.
- **If any arm falls outside,** this is stated plainly and investigated before anything else is interpreted.
- **Known fragility:** several Rung 9 CIs are degenerate (0 to 0, or 100 to 100). A single episode going the other way on fresh seeds would then count as "outside" without indicating a real change. Any such case is reported with its count.

## Analysis plan

- **Outputs:** per-delay success with CIs; the three defined outputs above; the reproduction check.
- **One plot:** success vs delay, 100 to 200 ms, one line per arm, with CI bands.
- **No post-hoc metric changes and no seed exclusions.** Anything extra is labelled exploratory.

## Known before running (disclosed)

- **Rung 9 numbers:** the predictor had 92% (84 to 98) at 100 ms and 0% at 200 ms. Its mean prediction error was 0.224 at 100 ms and 0.280 at 200 ms, about the size of the raw delayed reading's error.
- **The blend is a heuristic.** The self-model only predicts whole 50 ms steps. A blended rollout isn't an exact prediction at a fractional age, so results at 125 and 175 ms partly reflect this approximation.

## Change log
(none)

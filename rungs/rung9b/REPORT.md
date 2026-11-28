# Rung 9b: the state predictor's delay cliff is between 100 and 125 ms, in simulation

*Simulation only, single joint, no hardware.* The pre-registration is [`PREREGISTRATION.md`](PREREGISTRATION.md) (commit `2335434`, committed alone before any test episode). The code and its verification were committed in `19eeb95`, and the analysis script in `7128c40`, before any result existed. Raw results: [`results/episodes.csv`](results/episodes.csv), one row per episode.

## What we tested and why

[Rung 9](../rung9/REPORT.md) showed that a self-model state predictor (rolling each delayed observation forward to the present through the learned self-model) rescues a simulated compliant pendulum from 100 ms of sensor delay: 2% → 92% success. It fails completely at 200 ms.

**Rung 9b is a characterization rung, not a pass/fail test.** It sweeps 100, 125, 150, 175 and 200 ms to find where the rescue breaks.

**Everything from Rung 9 is reused unchanged:** environment, policy, self-model, the four arms, the filter threshold τ = 0.242 (not recalibrated), the success metric, and the observation-age timestamps. 125 and 175 ms are not whole 50 ms control steps, so two pieces were added, both chosen by the PI before pre-registration:
- **A 5 ms sub-step reading buffer** in the environment.
- **A fractional roll-forward** that blends the floor- and ceil-step rollouts.

At 100 and 200 ms, the new code path was verified bit-identical to Rung 9's in all 24 episodes compared (4 arms × 2 delays × 3 calibration seeds), with unchanged physics (`results/verify.json`).

**Test seeds:** 893000 to 893049. That's 50 seeds, never used before, paired across all 4 arms and 5 delays: 1,000 episodes.

## Reproduction check (pre-registered, done first)

| arm | 100 ms: 9b (Rung 9 CI) | 200 ms: 9b (Rung 9 CI) |
|---|---|---|
| policy alone | 0% (0 to 6) inside | 0% (0 to 0) inside |
| fixed filter | 0% (0 to 0) inside | 0% (0 to 0) inside |
| **state predictor** | **82% (84 to 98) OUTSIDE** | 0% (0 to 0) inside |
| oracle | 100% (100 to 100) inside | 100% (100 to 100) inside |

**The 100 ms predictor result didn't reproduce within Rung 9's CI.** It got 41/50 here vs 46/50 in Rung 9, missing the CI by one episode. Following the pre-registration, this was investigated before anything else:
- **Not a code difference.** At 100 ms this rung's code path is bit-identical to Rung 9's (verified above), and the predictor's mean prediction error is the same (0.2242 vs 0.2244).
- **The same failure type.** 8 of the 9 failures here are near-misses: the arm stayed up but ended 10.1° to 15.2° from upright, against the 10° tolerance. All 4 of Rung 9's failures were near-misses too (10.6° to 12.0°). One Rung 9b episode fell.
- **Consistent with seed-to-seed chance:** Fisher exact test, 46/50 vs 41/50, two-sided p = 0.23.

**Conclusion of the check:** 100 ms is close to the edge for this controller, and a few episodes per 50 seeds land just outside the tolerance by chance. All other anchor cells (7 of 8) reproduced. We interpret the rest with this in mind.

## Results

Success rate, with bootstrap 95% CIs (50 seeds per cell; 10,000 resamples), plus the predictor's gap closed:

| delay | policy alone | fixed filter | state predictor | oracle | gap closed by predictor (95% CI) |
|---|---|---|---|---|---|
| 100 ms (2 steps) | 0% (0 to 0) | 0% (0 to 0) | **82% (70 to 92)** | 100% (100 to 100) | 0.82 (0.70 to 0.92) |
| 125 ms (2.5 steps) | 0% (0 to 0) | 0% (0 to 0) | **6% (0 to 14)** | 100% (100 to 100) | 0.06 (0.00 to 0.14) |
| 150 ms (3 steps) | 0% (0 to 0) | 0% (0 to 0) | 2% (0 to 6) | 100% (100 to 100) | 0.02 (0.00 to 0.06) |
| 175 ms (3.5 steps) | 0% (0 to 0) | 0% (0 to 0) | 0% (0 to 0) | 100% (100 to 100) | 0.00 (0.00 to 0.00) |
| 200 ms (4 steps) | 0% (0 to 0) | 0% (0 to 0) | 0% (0 to 0) | 100% (100 to 100) | 0.00 (0.00 to 0.00) |

Gap closed = (predictor − policy) / (oracle − policy).

![Success vs delay](results/success_vs_delay.png)

**Figure 1.** Success vs sensor delay, in simulation, one line per arm, with bootstrap 95% CI bands. The policy-alone line is hidden under the filter line (both 0% everywhere). The dashed lines are the pre-registered thresholds: 80% (safe limit, CI lower bound) and 50% (cliff, CI upper bound).

**Cliff point: 125 ms**, the smallest tested delay where the predictor's success CI upper bound (14%) falls below 50%.

**Safe-operating limit: below 100 ms.** Even at 100 ms, the smallest tested delay, the predictor's CI lower bound (70%) is under the pre-registered 80%.

**Secondary metrics** (descriptive), state predictor:

| delay | falls (of 50) | mean tracking error (deg) | prediction error ‖ŝ − s‖ | raw delayed reading error ‖o − s‖ |
|---|---|---|---|---|
| 100 ms | 1 | 5.3 | 0.224 | 0.209 |
| 125 ms | 1 | 7.8 | 0.260 | 0.270 |
| 150 ms | 11 | 20.5 | 0.327 | 0.304 |
| 175 ms | 47 | 98.3 | 0.300 | 0.345 |
| 200 ms | 50 | 130.1 | 0.288 | 0.346 |

- **The policy alone and the fixed filter fell in every episode from 125 ms on.** At 100 ms they fell 18 and 36 times. The filter held its last command on 2.3% to 5.9% of steps and didn't help anywhere.
- **The predictor degrades in two stages.** At 125 ms it almost never falls (1 of 50) but stops meeting the ±10° hold, so the pendulum wobbles too much. From 150 to 175 ms it starts falling.

## What it means

- **The predictor's rescue is narrow in delay.** In this simulation it works at 100 ms (82%, and 92% in Rung 9) and has collapsed by 125 ms (6%), only 25 ms later. It isn't a gradual slope.
- **The cliff doesn't depend on the blend heuristic.** 125 and 175 ms use the fractional blend, but 150 ms is a whole 3 steps (no blend) and is also near 0% (2%). So the cliff lies between 100 and 150 ms regardless; the blend only affects whether it sits exactly at 125 ms.
- **For Rung 11's ladder** (compensate → slow down → safe stop):
  - **"Safe stop and flag" must trigger at or before 125 ms** of delay, the cliff point.
  - **"Slow down" must start below 100 ms,** since the pre-registered safe-operating limit wasn't met at any tested delay. Rung 9 (different seeds) found 100% success at 50 ms (CI 100 to 100), so the safe limit lies somewhere between 50 and 100 ms. This rung can't place it more precisely, and Rung 11 would need its own sweep there.
- **Exploratory, not pre-registered:** pooling the two 100 ms runs gives 87/100 successes. This doesn't change the pre-registered safe-limit verdict, which uses this rung's data only.

## Limitations

1. **Simulation only, one joint.** One simulated soft series-elastic pendulum (k = 4 N·m/rad), one controller (CEM model-predictive control), one self-model file. **These delay numbers are specific to this pendulum and this controller, and do NOT transfer directly to real hardware or humanoids.** A different controller rate, body or self-model will move the cliff.
2. **The 100 ms anchor reproduced only marginally** (82% vs Rung 9's CI of 84 to 98). The safe-operating verdict ("below 100 ms") is sensitive to which 50 seeds are drawn.
3. **125 and 175 ms rely on a blend heuristic,** because the self-model only predicts whole 50 ms steps.
4. **The delay is constant and its size is known** through observation timestamps. There's no jitter and no sensor noise, and the delay switches on mid-episode, as in Rungs 8 and 9.
5. **Success is a strict binary metric.** At 125 ms most predictor failures are wobbles that stay upright, not falls; a looser criterion would place the cliff later.

## Next step

**Rung 11: a compensate → slow → safe-stop ladder,** using these numbers as thresholds:
- compensate with the state predictor below the safe-operating limit;
- slow down between the safe-operating limit and the cliff;
- safe stop and flag at the cliff (125 ms here).

Because the safe-operating limit came out "below 100 ms", Rung 11 should first locate it between 50 and 100 ms with its own pre-registered sweep. Every threshold must be re-measured on the real one-joint rig before use there.

# Rung 12 pre-registration: a safety ladder that notices a failing body and steps down before falling

*Simulation only (Brax MJX humanoid; Ant exploratory). No hardware.* Written and committed as "rung12 prereg"
before any result-producing run: no Phase 2 to 4 data exist. The only data seen are Phase 0's exploratory
diagnosis (`PHASE0.md`), on seeds that Rung 12 does not reuse. Code: `rung12/` (CPU smoke-tested end to end).

## 1. Question
Can a robot that notices its own body failing respond in time to avoid falls, without stopping needlessly?
Rung 11b showed that on the humanoid the controller fails before the world model does. Rung 10 showed that
D0 (command gain) detects humanoid body changes well (AUROC 0.92 to 1.00) but also alarms on pushes. Rung 12
tests a graded response ladder built on D0, against no response and two simpler safety stops.

## 2. Reused (summary)
- **Body, physics, walking policy:** Brax MJX humanoid with Rung 10's rollout conventions (proprio state, Brax
  action scaling, action noise 0.05, fall rule: torso below 0.8 m or a non-finite state). The walking policy
  is Rung 11's committed one (`rung11/results/humanoid/policy_params.pkl`, eval reward 7682.8), unchanged.
- **Change types:** Rung 10/11b's payload (torso mass and inertia), weak motor (one actuator's gear), and joint
  change (stiffness and damping of one actuated joint), at the humanoid sizes where Rung 11b's calibration
  first failed the 80% upright rule: payload x1.5, weak x0.7, joint x8.
- **Push calibration:** Rung 11's, U(0.1, 0.3) x body weight on the torso for 0.2 s, random horizontal
  direction (humanoid stayed upright in 46 of 50 calibration episodes at this rung).
- **D0:** Rung 10's command gain. Per actuator (humanoid) or leg (Ant), g = sum(r_hat . r) / sum(r^2) over a
  sliding window, with r = executed action minus policy mean and r_hat from a gain-inverse MLP (3 x 512 GELU,
  `rung10/signals.fit_mlp`) trained on nominal walking. z of log g against nominal calibration; D0 = max |z|.
- **Statistics:** Rung 11's conventions: bootstrap with 10,000 resamples of episodes, Holm-Bonferroni,
  Wilson intervals for rates.

## 3. Phase 0 decision (made before this prereg; details in `PHASE0.md`)
- **Hip_z excluded from the joint change:** stiffness and damping changes on hip_z (humanoid actuators 4
  and 8) are excluded everywhere. There the "failure" is an integrator blow-up:
  - explicit damping goes unstable at x4 (stability number 2.31 > 2);
  - it vanishes at a 5x smaller timestep.
- **Blow-ups elsewhere:** any blow-up that still occurs counts as a fall and is flagged (non-finite, or
  |joint velocity| > 1000 rad/s within 5 steps of the fall). The main tests are repeated without blow-up
  episodes (Section 9).
- **Seen in Phase 0 (exploratory, walking policy only):**
  - x8 joint changes: 7 of 15 joints fell, 0.4 to 2.0 s after the change.
  - Weak x0.7: 4 of 17 actuators fell, 1.3 to 8.3 s after.
  - Payload x1.5: 3 of 17 episodes fell, 1.8 to 6.1 s after.

## 4. Episodes and conditions
- **Episodes:** 25 s each. Onset t_c ~ U(8, 12) s; the change is held to the end of the episode. Scored window
  [t_c, t_c + 12 s].
- **Humanoid conditions (primary):**
  - nominal (no change);
  - push (Section 2);
  - payload x1.5;
  - weak x0.7 on one actuator drawn uniformly from 17;
  - joint x8 on one actuator's joint drawn uniformly from the 15 that are not hip_z.
- **Counted episodes:** only episodes upright at t_c under B0. Methods are identical before their first
  response, so B0 defines the set.
- **Ant (exploratory, reported separately, no hypothesis tests):**
  - same design, at Rung 11b's Ant sizes: payload x8, dead motor (gear x0), damping x64;
  - Ant rarely fell at these sizes in Rung 11b, so it is expected to say little;
  - Ant runs only if its fallback passes the same gate.

## 5. Detector, persistence, thresholds and levels (all chosen on CALIBRATION seeds only; `phase2_calibrate.py`)
- **Calibration set:** walking policy only (B0); nominal 100, push 100, and 50 each of payload, weak and joint
  episodes. Everything below is computed from that one run, offline, with code that mirrors the online
  detector exactly (smoke test: max difference 1.6e-5).
- **z statistics:** per actuator, the mean and SD of log g over every step of the nominal calibration episodes,
  after the window fills and before any fall.
- **Window and persistence grid:**
  - window w in {0.25, 0.5, 1.0} s (Rung 10 used 1.0 s; design choice 1 in Section 14);
  - persistence T in {0.25, 0.5, 1.0, 2.0} s;
  - the sustained statistic is S_t = min of D0 over the last T.
- **Alarm threshold th1:** for each (w, T), the smallest threshold at which at most **10%** of the nominal + push
  calibration episodes alarm (S >= th) anywhere in [0, t_c + 12 s].
- **Choice of (w, T):** the highest share of calibration failing-change episodes that fall under B0 in which the
  alarm comes before the fall. Ties go to the shorter w + T, then the shorter T.
- **Levels:** th1 = the alarm threshold. th2 and th3 = the 1/3 and 2/3 quantiles of the peak S (in the window,
  before any fall) over failing-change calibration episodes that reached th1. Levels latch: once reached, a
  level is never left within an episode.
  - Level 1 (S >= th1), compensate: keep the walking policy.
  - Level 2 (S >= th2), slow down: a = 0.5 x walking mean + 0.5 x fallback mean (+ the same 0.05 noise).
  - Level 3 (S >= th3), safe stop: fallback policy only.
- **B2's tracking error:** the humanoid is torque-controlled, so there are no joint targets to track. B2 uses
  the nearest equivalent: the one-step error of a nominal forward model of the joint state (Rung 10's signal
  C), ||(predicted - actual next state) / state SD||, averaged over its window. It gets its own z, (w, T) and
  threshold by the same rules and the same 10% budget.

## 6. Fallback policy and adequacy gate
- **Policy:** PPO "stand and hold balance" with the walking policy's PPO settings, 30M steps, PPO seed 12.
  Training seeds only:
  - **Reward:** healthy bonus 5, minus 0.1 x control cost, minus 1.0 x horizontal torso speed (humanoid: 0.1, see DEVIATIONS #1). The episode
    ends on a fall.
  - **Resets:** 80% from a bank of the walking policy's own upright states (64 episodes across all five
    conditions, seeds 3150000+), so it learns to take over mid-stride; 20% Brax's default reset.
  - **Pushes:** in half of the episodes, one push as in Section 2.
  - **Domain randomization:** over the same change ranges. Each training body is, with probability 1/4 each,
    nominal, payload x U(1, 1.5), one random actuator's gear x U(0.7, 1), or one random non-hip_z joint's
    stiffness and damping x U(1, 8).
- **Gate (calibration seeds):** rerun the 150 failing-change calibration episodes, switching to the fallback at
  t_c + L, where L = the median D0 alarm latency on those episodes. Among episodes upright at the switch, the
  share upright for at least **10 s** after it must be **>= 80% for each of payload, weak and joint**.
  - **If it fails on the humanoid:** `phase2_calibrate.py` exits (code 4), Phase 3 does not run, and I report
    to the PI.

## 7. Methods (test seeds only; same episodes for all, so the comparisons are paired)
- **B0:** walking policy only.
- **Ladder:** D0 + persistence + the three levels.
- **B1:** the same detector; any alarm (S >= th1) means an immediate safe stop.
- **B2:** the tracking-error detector; any alarm means an immediate safe stop.

## 8. Metrics (per test episode, upright at t_c)
- **Fall:** a fall in [t_c, t_c + 12 s].
- **False stop** (nominal and push episodes): a behaviour-changing response anywhere in [0, t_c + 12 s]. For
  the ladder that is level 2 or 3; for B1 and B2 it is any alarm.
- **Time from change to alarm:** first level 1 minus t_c, failing changes only.
- **Distance walked:** torso x at the earlier of the fall and t_c + 12 s, minus x at t_c.
- **Also reported:**
  - fall rate per condition and method, with Wilson CIs;
  - level-1 alarm rate;
  - blow-up counts;
  - the number of B0 falls in which the alarm came before the fall (falls a response could at most prevent).

## 9. Hypotheses (humanoid, test set; Holm-Bonferroni over 5 tests at alpha 0.05)
Failing = payload, weak and joint episodes pooled (120). Controls = nominal + push (80). Bootstrap = 10,000
resamples of episodes within each condition, paired across methods.
- **H1, the ladder cuts falls by at least 30 points:** fall(B0) - fall(ladder) > 0.30 on failing changes.
  Pass if the one-sided 95% lower bound is above 0.30; p = share of resamples <= 0.30.
- **H2, few false stops:** ladder false-stop rate < 0.10 on controls. Exact one-sided binomial: p = P(X <= k |
  n, 0.10). Pass means the 95% upper bound is below 0.10.
- **H3, as safe as B1 but walks further:** both must pass.
  - H3a: fall(ladder) - fall(B1) < 0.10 on failing changes. Non-inferiority margin 10 points; p = share of
    resamples >= 0.10.
  - H3b: distance(ladder) - distance(B1) > 0 on failing changes; p = share of resamples <= 0.
- **H4, D0 + persistence beats the tracking-error stop:** fall(B2) - fall(B1) > 0 on failing changes;
  p = share of resamples <= 0. Both detectors are held to the same 10% calibration budget.
- **Holm** over {H1, H2, H3a, H3b, H4}.
- **Sensitivity (pre-specified, its own Holm):** H1, H3a and H4 again, without failing episodes in which any
  method's fall was a blow-up.
- **Secondary (outside Holm):**
  - the relative fall reduction, 1 - fall(ladder) / fall(B0), with a CI (see the note below);
  - per-condition results;
  - the share of B0 falls that came after the alarm (the most any response could prevent).

**Prediction stated now, from Phase 0:** H1 is unlikely to pass. If B0's pooled failing-change fall rate is
below about 30%, H1 cannot pass even with zero ladder falls. Phase 0's small exploratory sample suggests
29% (14 of 49), and many of those falls come within 2 s, before an alarm is possible. I keep H1 exactly as
the PI specified and add the relative reduction as a secondary measure (design choice 5).

## 10. Seeds (fresh; disjoint from Rungs 10, 11, 11b and the Phase 0 block 3090000 to 3091999)
| use | humanoid | Ant (+500000) | n |
|---|---|---|---|
| detector models (nominal walking, 20 s) | 3100000 to 3100255 | 3600000 to 3600255 | 256 |
| fallback reset bank | 3150000 to 3150063 | 3650000 to 3650063 | 64 |
| fallback PPO seed / domain randomization | 12 / Brax's PPO rng | same | |
| calibration | 3200000 to 3200349 | 3700000 to 3700349 | 350 (100 / 100 / 50 / 50 / 50) |
| **test** | **3300000 to 3300199** | **3800000 to 3800199** | **200 (40 per condition)** |

## 11. Commands, budget, stopping points
1. `./pod.sh run run_phase2.sh`
   - Runs Phase 2: detector models, fallback PPO, calibration and the gate.
   - It stops with code 4 if the humanoid gate fails.
   - Afterwards I fetch the results, copy the calibrated values into Section 13 and commit "rung12 calibration"
     before any test run.
2. `./pod.sh run run_phase34.sh`
   - Runs the Phase 3 test runs and the Phase 4 analysis and figures.

**Budget:** estimated 1 to 1.5 A40 hours. I stop and check with the PI past 3 GPU hours.

**Reporting:** after each phase, a 3-line summary and the key plot.

## 12. Deliverables
- `rung12/REPORT.md` (Report #12): question, setup, pre-registered predictions, results with CIs, what failed,
  what it means.
- Figures in `rung12/figs/`:
  - `fall_rate_<body>.png`: falls per condition for the ladder, B0, B1 and B2.
  - `tradeoff_<body>.png`: false-stop rate vs falls prevented, one point per method.
  - `timeline_<body>.png`: one example episode (body change, D0, alarm, response level, upright or fallen).
    The example is chosen by a fixed rule: the lowest-seed weak-motor test episode where the ladder reached
    level 2 or higher; else the lowest-seed failing episode with any alarm.
- `rung12/HEADLINE.md`: one sentence for a non-expert.

## 13. Calibrated values (filled in after Phase 2, committed before Phase 3)
Source: `results/calibration12.json` (run 3) and the archived runs 1 and 2 (`results/calibration12_v{1,2}_failed.json`).
Calibration seeds only. Simulation only.

**Humanoid: the fallback gate failed in all three runs, so the humanoid is not tested (Phase 3 skips it).**
See DEVIATIONS #1 and #2 for the two approved fixes between runs.

| Run | Fallback | Gate held >= 10 s: payload / weak / joint | Walking policy alone, same window |
|---|---|---|---|
| 1 | from scratch, speed weight 1.0 | 0/50, 0/44, 0/27 | 0.62, 0.98, 1.00 |
| 2 | from scratch, speed weight 0.1 | 0/45, 0/43, 0/28 | 0.76, 0.98, 0.93 |
| 3 | warm start from walker, speed weight 0.1 | 0/48, 0/44, 0/28 | 0.79, 1.00, 0.93 |

Humanoid detector calibration (reported, not tested): B0 falls on failing changes 47, 41, 40 of 150 in runs 1
to 3 (identical seeds and code; GPU nondeterminism). Run 3: D0 window 0.25 s, persistence 0.5 s, threshold 7.54,
alarm before the fall in 29 of 40, control alarm rate 0.095. B2 window 0.25 s, persistence 0.25 s, threshold
5.00, alarm before the fall in 38 of 40, control alarm rate 0.10.

**Ant (exploratory): gate passed; these values are frozen for its Phase 3.**
- D0: window 0.5 s (10 steps), persistence 0.25 s (5 steps), th1 12.643, th2 16.105, th3 19.453. Control alarm
  rate 0.078; alarm before the fall in 4 of 4 failing-change falls.
- B2: window 0.25 s, persistence 0.25 s, threshold 2.328. Control alarm rate 0.095; alarm before the fall in 3 of 4.
- Gate switch latency 1.70 s (median of 71 alarmed failing episodes).
- Gate: payload 44/44, weak 40/41, joint 43/43 held >= 10 s.
- B0 calibration falls: nominal 4/91, push 9/88, payload 0/44, weak 3/45, joint 1/44.
- Note before testing: Ant's failing changes barely cause falls (4 of 133), fewer than its controls do, so H1 and
  the fall-rate comparisons have almost nothing to work with on Ant. Phase 3 is run anyway, as pre-registered.
- Online/offline detector check: max difference 1.2e-4.

## 14. Design choices for PI review (where the brief left room, or where I depart from it)
1. **Detector window is calibrated too.** Window in {0.25, 0.5, 1.0} s, not fixed at Rung 10's 1 s. Reason:
   Phase 0 falls often come 1 to 2 s after the change, so a 1 s window plus persistence would arrive too
   late by construction. The choice is made on calibration seeds only.
2. **Push strength:** Rung 11's calibrated U(0.1, 0.3) x body weight, not a fixed 0.3, because "as calibrated"
   refers to that distribution.
3. **B2:** forward-model tracking error (Section 5), because there are no joint targets on a torque-controlled
   humanoid.
4. **Ladder details:**
   - Levels latch.
   - A false stop is level 2 or 3; level 1 changes nothing.
   - The gate switches at the median calibration alarm latency.
   - Thresholds th2 and th3 are terciles of the calibration alarm peaks.
5. **H1 kept at 30 points, as specified.** I add the relative reduction as a secondary measure. If you would
   rather make a relative target primary (for example, "halves falls", with a lower bound on the ratio), say
   so before Phase 2.
6. **Ant is exploratory,** at Rung 11b's sizes. Ant barely fell at the largest sizes there, so no Ant size
   "causes falls" as the brief describes. Ant runs only if budget remains after the humanoid.

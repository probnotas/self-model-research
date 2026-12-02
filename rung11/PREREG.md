# Rung 11 pre-registration: a lifelong self-model

*Simulation only (Brax MJX). Nothing here runs on hardware.*

This file is committed as "rung11 prereg" before any Phase 1 to 4 code is run on real (non-smoke) data.
The only results that exist at commit time are from Phase 0: the retrained policies and the control
calibration (`results/phase0_calibration.json`), which the brief requires before this file is written.
Changes after this commit go in `DEVIATIONS.md` with a reason and a note of what had been seen.

## 1. Question
A JEPA-style self-model is trained on one body. The body then changes, and changes back, during a
lifetime. Can the model keep up by updating a small body code (and, optionally, a low-rank adapter on its
action pathway) instead of all its weights? Can it do so without being damaged by world events such as
pushes and sensor delays?

## 2. What is reused from Rung 10
- **Environments:** Brax `ant` and `humanoid` (MJX backend), the same control steps (Ant 0.05 s, humanoid
  0.015 s), Brax's action scaling, the proprioceptive state (joint positions without global x, y, plus
  velocities), and the fall rule. A non-finite simulation counts as a fall (Rung 10 DEVIATIONS #4).
  Post-fall data are masked (Rung 10 DEVIATIONS #1).
- **Policies:** the same PPO settings, retrained in Phase 0 because the Rung 10 files were lost
  (`DEVIATIONS.md` #1): Ant eval reward 1702.1 (Rung 10: 1636.8), humanoid 7682.8 (Rung 10: 8610.8).
- **Body changes:**
  - Torso payload: torso mass and inertia × 1.25 (Rung 10 `payload_25`).
  - Weak motor: one random actuator's gear × 0.5 (Rung 10 `weak_50`).
- **The small JEPA:** Rung 10's encoder (256-256-64 GELU), EMA target (decay 0.99), predictor
  (256-256-64), and loss (prediction + VICReg variance + 0.04 × covariance), trained for 30 epochs on
  nominal data. Section 5 describes the one change.
- **Detectors:** command gain (D0), with its inverse model and actuator groups, plus signals A, B, C and
  motion, and the pattern classifier (logistic regression on signed z features). D0 is changed to
  compare against the recent past (`DEVIATIONS.md` #2, approved by the PI).

## 3. Phase 0 control calibration (done; rule fixed before it ran, commit b27dd90)
- **Episodes:** the frozen nominal policy on the nominal body, one control event at t_c ~ U[8, 12] s.
  - An episode counts if the body was upright at t_c.
  - It passes if it stays upright until t_c + 8 s.
- **Ladders:** strongest first. The chosen value is the first rung with a pass rate of at least 0.80 on
  BOTH bodies.
- **Chosen values:**
  - **Push:** horizontal torso force for 0.2 s, magnitude ~ U(0.1, 0.3) × body weight, random direction.
    - Pass rates: Ant 40/43 (0.93), humanoid 46/50 (0.92).
    - Rung 10's push (up to 1.5 × body weight) passed on Ant (0.91) but not on the humanoid (4/50).
  - **Delay:** a sensor delay of exactly **1 control step** held for **1 s**, then removed. That is 50 ms
    on Ant and 15 ms on the humanoid.
    - Ant's control step is 50 ms, so no shorter delay exists there. The ladder's "15 ms" rung is 1 step
      on both bodies (the code uses at least 1 step).
    - Pass rates: Ant 38/44 (0.86), humanoid 43/49 (0.88).
- **Baseline with no event:** Ant 81/84 (0.96), humanoid 100/100. On Ant, 16 of 100 baseline episodes
  had already fallen before t_c, so its gait is still marginal (as in Rung 10).

## 4. Lifetimes (`common11.lifetime_spec`)
- **Body sequence:** five segments, S0 to S4:
  - S0: nominal
  - S1: X
  - S2: X + Y
  - S3: Y (X removed: first reversal)
  - S4: nominal (Y removed: second reversal)
  - Per lifetime seed, (X, Y) is (payload, weak) or (weak, payload) with probability 1/2 each, and the
    weak actuator is drawn uniformly.
  - Segment lengths are ~ U(45, 75) s.
- **World events:** pushes (Poisson, mean 1 per 12 s) and delays (mean 1 per 20 s), at the Phase 0
  values.
  - At least 4 s between events.
  - None within 5 s of a segment boundary, so body-change onsets are not confounded.
- **Falls:** a fall resets the pose. The current body state and the schedule continue, so a lifetime is
  a stream of episodes on the same body. Transitions within 1 s after a reset are excluded from all
  learning and all metrics.
- **Shared streams:** the policy does not depend on the world model, so each lifetime is simulated once.
  Every strategy and gate then replays the same stream online.
- **Probe sets:** per lifetime and body state (nominal, X, X + Y, Y), 4 held-out event-free episodes of
  10 s. 1024 valid transitions are sampled from them. These are used only for measurement.

**Seeds** (all disjoint from Rung 10's 1010000 to 1040389):

| set | seeds | n per body |
|---|---|---|
| Phase 0 calibration (done) | Ant 2110000 to 2127099, humanoid 2210000 to 2227099 | 50 or 100 per rung |
| nominal pretraining episodes (20 s) | 2200000+ | 256 |
| nominal calibration streams (120 s, no events) | 2250000+ | 16 |
| classifier-training lifetimes | 2260000+ | 8 |
| **test lifetimes** | **2300000+** | **24** |
| dev lifetimes (learning-rate choice only) | 2310000+ | 8 |
| probe episodes | 2400000 + derived | 4 per state per lifetime |
| model seeds | 0 (primary); 1, 2 (robustness) | |

## 5. The self-model with a body code (`models11.py`)
- **Predictor input:** the predictor takes a 16-dim body code c alongside (z, a). Its first layer is
  split into three pathways, Lz z + La a + Lc c, which is the same function as one Dense layer on the
  concatenation.
- **Pretraining:** on nominal transitions only, with c held at 0, so Lc stays at its random
  initialisation.
- **LoRA:** rank 4 on the action pathway, adding (a Aᵀ) Bᵀ.
  - B starts at 0, so LoRA starts as a no-op.
  - A ~ N(0, 1/n_actuators).

## 6. Update strategies (`phase3_lifelong.py`)
- **Update schedule:** once per second of experience (a tick), the updater takes K = 4 gradient steps of
  batch 256, drawn from admitted transitions in [t − 16 s, t − 6 s).
  - The 6 s lag lets the learned gate decide before data are used, and applies to every mode.
  - If the buffer holds no admitted transition, the tick does nothing.

| strategy | trainable | loss | optimizer |
|---|---|---|---|
| 1 frozen | nothing | | |
| 2 full | encoder, predictor, code (EMA target follows) | Rung 10 JEPA loss | AdamW, wd 1e-4 |
| 3 replay | as full; half of each batch is drawn from everything admitted earlier in the lifetime plus the nominal pretraining set (50,000 transitions), in proportion to their sizes | as full | AdamW |
| 4 code | body code c (16 numbers) | prediction loss | Adam |
| 5 code + LoRA | c and LoRA (16 + 4 × (n_actuators + 256)) | prediction loss | Adam |

**Learning rates:**
- Grids:
  - full and replay: {1e-4, 3e-4, 1e-3}
  - code: {3e-3, 1e-2, 3e-2}
  - code + LoRA: {1e-3, 3e-3, 1e-2}
- **Rule:** per body and strategy, pick the rate with the lowest mean imagination error on the current
  body state, over all ticks in segments S1 to S4 of the 8 **dev** lifetimes (oracle gate, model seed 0).
- The chosen rate is then used for every gate and seed on the test lifetimes.

## 7. Gating modes (`phase2_gates.py`)
Every mode drops invalid transitions (falls, resets, the 1 s after a reset).
- **Ungated:** learns from everything else.
- **Oracle-gated:** drops [onset, onset + duration + 1 s] around every true push and delay.
- **Learned-gated:**
  - **WHEN, D0-recent:**
    - Command gain per actuator group in 1 s windows (log).
    - Each window is compared with the mean of the same quantity over [t − 40 s, t − 10 s].
    - The difference is scaled by its SD on the nominal calibration streams.
    - Score = max over groups of |z|, sustained = min over the last 1 s.
    - Alarm when the sustained score ≥ θ, with θ = the 99.5th percentile on the nominal streams.
    - Alarm onset = first crossing after at least 5 s below θ.
  - **WHAT, pattern classifier:** a 4-class logistic regression (payload, weak, push, delay).
    - Features: signed z of A, B, C, D0 (global) and motion. Each is the window mean over [t_a, t_a + 3 s]
      minus its recent-past mean, scaled by its SD on the streams.
    - Trained on the 8 classifier lifetimes. The anchor is the alarm matched to each true event within
      5 s, or onset + 1 s if no alarm matched. Body changes switching off are labelled by their type.
  - **Rule:** an alarm labelled push or delay drops [t_a − 3 s, t_a + 3 s]. All other data are kept.
  - **Gate accuracy:** reported on dev and test lifetimes.
    - **WHEN:** hit rate per event class (alarm within 5 s of onset) and false alarms per minute.
    - **WHAT:** 4-class balanced accuracy and body-vs-world accuracy on matched alarms.
    - Chance for the 4-class balanced accuracy is 0.25.

## 8. Metrics (`phase4_analysis.py`)
- **Primary, normalized imagination error (NIE):** on a probe set,

  mean ‖pred(z, a, c) − target(s′)‖² / mean ‖target(s′) − mean target‖²

  - This is 1 − R² in the model's own target space. It is scale-free, so models whose encoder changed
    (full, replay) can be compared with frozen-encoder models, and a collapsed encoder cannot score well.
  - Measured after every tick on all four probe sets.
- **Reference:** ref = the frozen pretrained model's NIE on the nominal probe set of that lifetime.
- **Frozen shift per state:** D_X, D_XY, D_Y = the frozen model's NIE on that probe set minus ref.
- **E30:** for each change S1 to S4, the mean over the first 30 s of (NIE on the current body state −
  ref), averaged over the four changes. Lower means faster recovery.
- **Recovery time (secondary):** the first tick at which (NIE on the current state − ref) ≤ 0.25 × D for
  that state.
  - For S4 (back to nominal), D is the mean of D_X, D_XY and D_Y.
  - Changes that never recover in their segment are reported as not recovered.
- **Forgetting:**
  - **Original body:** NIE on the nominal probe minus ref. Each value is the mean over the last 5 s of
    S1, S2 and S3; the three values are averaged.
  - **Earlier bodies:** the rise in NIE on an earlier non-nominal state since the end of its own segment.
    The three cases are X at the end of S2, X at the end of S3, and X + Y at the end of S3; they are
    averaged.
- **Compute:**
  - **Trainable parameters:** counted.
  - **FLOPs per gradient step:** counted analytically. Backward = 2 × forward for layers whose weights get
    gradients, and 1 × for layers only passed through.
    - For code and code + LoRA, the frozen encoder's latents are computed once per transition. That cost
      is reported separately as encode FLOPs per transition and encode seconds.
  - **Wall-clock:** the median GPU time of one update tick (K = 4 steps for all 24 lifetimes in
    parallel), excluding evaluation.
- **Harm (H4):** the mean over S1 to S4 ticks of NIE on the current body state's held-out probe, for a
  gate minus the oracle gate.
- **Proxy assumption:** imagination error is a proxy for how useful the self-model is. Section 12 covers
  this.

## 9. Hypotheses (per body; primary model seed 0; test lifetimes; oracle gate for H1 to H3)
- **H1 (targeted recovers about as fast):** for each targeted strategy T in {code, code + LoRA}, the
  per-lifetime difference E30(T) − E30(full) is non-inferior with margin δ = 0.20 × the mean frozen shift
  (mean of D_X, D_XY, D_Y over test lifetimes).
  - Pass if the one-sided 95% bootstrap upper bound of the mean difference is ≤ δ. The test p-value is
    the bootstrap fraction ≥ δ.
  - Null: T is worse than full by δ or more.
  - If δ ≤ 0 (body changes do not raise the frozen model's error), H1 is not testable: p = 1, and the
    report says so.
- **H2 (targeted forgets less):** for each T, forgetting(T) − forgetting(full) < 0, on the original body
  AND on earlier bodies.
  - The test p-value is the one-sided bootstrap fraction ≥ 0.
  - T passes H2 only if both tests reject after Holm.
  - Null: T forgets as much as full or more.
- **H3 (targeted uses far less compute):** T passes if its median update wall-clock is ≤ 0.50 × full's.
  - This is a measurement, not a test across lifetimes, so it is outside Holm.
  - Parameter counts and FLOPs are reported as fixed counts alongside it.
- **H4 (pushes harm ungated updates; gating prevents it):** on full fine-tune.
  - **H4a:** harm = NIE(ungated) − NIE(oracle) > 0. The test p-value is the one-sided bootstrap
    fraction ≤ 0. Null: no harm.
  - **H4b:** (NIE(learned) − NIE(oracle)) − 0.5 × harm < 0, so the learned gate removes at least half the
    harm. The test p-value is the bootstrap fraction ≥ 0.
    - Only interpreted if H4a rejects. Otherwise it is "not testable".
  - The other strategies' gate effects are exploratory.
- **Statistics:**
  - Bootstrap over lifetimes, 10,000 resamples.
  - **Holm-Bonferroni** at α = 0.05 over the 16 tests: H1 × 2, H2 × 4, H4a, H4b, each for Ant and the
    humanoid.
  - Model seeds 1 and 2 (oracle gate) are reported as point estimates for robustness.
- **Adequacy:** falls per minute per body are reported. No lifetime is excluded for falling, because
  resets handle it. Ant's marginal gait (Section 3) is a stated limitation.

## 10. One command per phase (`run_main.sh` runs all four)
- `phase1_data.py`: simulate everything.
- `phase2_gates.py`: pretrain the self-model and detectors; build the gates.
- `phase3_lifelong.py`: learning-rate choice on dev, then all test runs.
- `phase4_analysis.py`: hypotheses and figures.
- Configs, seeds, wall-clock and device are logged in `results/phase*.json` and `gpu_time.log`.
- Every phase was smoke-tested on CPU (`SCALE=smoke`) before any GPU run.

## 11. Budget
- About 1 to 3 GPU hours.
- Stop and ask if total GPU time for Rung 11 passes 15 hours.

## 12. Limitations, stated in advance
- **Simulation only.** Two bodies, one policy each, two body-change types.
- **Imagination error is a proxy.** It is not task performance. We assume a model whose latent
  predictions stay accurate is a better self-model. This is the assumption RoboJEPA makes (Zholus et al.,
  arXiv 2610.10515). Whether lower NIE makes control or detection better is not tested here.
- **The body code is trained at a single value (0) during pretraining.** Its first-layer weights are
  random, so code-only adaptation moves the predictor along a fixed random 16-dim subspace. A code that
  was meta-trained across bodies could do better. This rung tests the specified design.
- **World events are calibrated weak** (pushes up to 0.3 × body weight; a 1-step delay for 1 s) so the
  humanoid stays upright. They may be too weak to harm ungated learning. If so, H4a will be null.
- **Ant's gait is marginal,** with falls even when nothing happens. Its lifetimes contain many resets.

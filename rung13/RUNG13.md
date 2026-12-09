# Rung 13, step 1: physics go/no-go for active self-checks (simulation only)

*Brax MJX Ant and humanoid. Simulation only, never hardware. No learned model in this step.*
Code: `rung13/probe13.py` (its header repeats this setup). This section was written and committed as
"rung13 prereg" before any tuning or probe run on real seeds. The only runs before it were CPU smoke tests
(3 episodes per condition, numbers meaningless, `results_smoke/`, not committed) and a check that the
paired forks are exact: with an event of strength 0, the event and no-event forks agree to 0.0 m.

## Question
If a robot adds a small known probe signal on top of its normal actions, does the joint response separate
body faults from world events, using physics alone? If this oracle cannot separate them, a learned version
cannot either, and we stop.

## Pre-registration (fixed before running)

### Bodies, policies, episodes
- **Policies:** the Rung 11 walking policies used by Rung 12 (`rung11/results/<body>/policy_params.pkl`),
  unchanged. Rung 10 rollout conventions: action noise 0.05, Brax action scaling, fall rule (torso below
  0.25 m Ant or 0.8 m humanoid, non-finite state, Ant flipped). Control dt: Ant 0.05 s, humanoid 0.015 s.
- **Episode:** walk from Brax reset. Onset t_c ~ U(4, 6) s. The condition is applied from t_c to the end.

### Conditions
- **Body faults** (Rung 11b calibrated sizes, `rung11/11b/PREREG_11b.md` Section 13):

  | body | payload (torso mass and inertia) | weak motor (gear of one actuator) | joint change (one actuator's joint) |
  |---|---|---|---|
  | Ant | x8 | x0 (11b's chosen "dead motor") | damping x64 |
  | humanoid | x1.25 | x0.85 | stiffness and damping x4 |

  - The faulted actuator is drawn uniformly from the probed actuators: Ant all 8; humanoid the 14 leg and
    arm actuators. The abdomen is excluded because it is not probed.
  - Humanoid stiffness also excludes hip_z (actuators 4 and 8). Rung 12 Phase 0 showed that stiffness there
    is an integrator blow-up, not physics.
- **World events:**
  - impulse push: Rung 10's push, a horizontal torso force for 0.2 s in a random direction;
  - sustained force: a horizontal torso force in a random direction, held from t_c to the end of the
    episode, so through every probe window;
  - friction drop: all geom friction coefficients x m from t_c on. MJX uses the larger of the two geoms'
    friction for a contact, so scaling only the floor would change nothing.

### Matched strength (phase `tune`; tuning seeds only; before any probe run)
- **Extra torso displacement:** the max over the 1 s after onset of |torso position with the condition minus
  torso position without it|. Both forks start from the same snapshot at t_c, with the same noise.
- **Per condition:** the median over 20 tuning episodes (episodes upright at t_c).
- **Target:** the median of the three body faults' medians. The body-fault sizes are fixed by 11b.
- **Search:** each world event's strength is searched on a coarse log grid, then up to 4 geometric
  bisections, for a median within +-25% of the target.
  - Only strengths where at least 80% of tuning episodes stay upright from t_c to t_c + 7 s count.
  - If no working strength reaches the band, the largest working strength is used (the smallest, if even
    that overshoots), and this is recorded.
- **Grids:**
  - push: 0.002 to 2 x body weight;
  - force: 0.0005 to 0.4 x body weight;
  - friction multiplier: 0.9 down to 0.005.

### Probe
- **Signal:** a sinusoid added to the policy's action, before the [-1, 1] clip, one joint group at a time.
- **Groups:**
  - Ant: each leg's hip and knee (4 groups);
  - humanoid: each leg's hip_x, hip_z, hip_y and knee, and each arm's shoulder1, shoulder2 and elbow (4 groups).
- **Frequency, length, amplitude:** Ant 2 Hz, humanoid 4 Hz; 1 s; amplitude 0.1, which is 5% of the action
  range [-1, 1].
- **Times:** t_c + 0.5 s, + 2 s and + 5 s.
- **Pairing:** at each probe time the sim is snapshotted and forked: one no-probe fork, and one probe fork
  per group. All forks share the noise key and the condition.
  - Each fork runs 2 s: the 1 s probe, then 1 s of follow-up for counting falls.
  - Probe response = joint position difference, probe fork minus no-probe fork.

### Features and reference
- **Lock-in:** over the 1 s probe window, least squares of each joint's difference on
  [sin(wt), cos(wt), 1, t]. Complex response H_j = (a_j + i b_j) / amplitude; H = the vector over the
  group's joints.
- **Reference:** 30 separate healthy seeds, all 3 probe times pooled, per group.
  - Reference gain = geometric mean of |H|.
  - Reference direction u = normalized mean of H / |H|.
  - Spread: SD of the log gain ratio and of the phase difference.
- **Per probe:** gain ratio = |H| / reference gain; phase difference = angle of <u, H>, in (-pi, pi].
- **Valid probe:** the main run is upright at the probe start, and neither fork falls during the 1 s probe.

### Score (fixed now)
- Per episode and probe time: the max over valid groups of |log(gain ratio)| + |phase difference (rad)|.
- That value is averaged over the 2 s and 5 s probes (whichever are valid).
- Episodes with neither probe valid are excluded from AUROC and counted per condition.
- Body faults should score high, world events low.

### Seeds (fresh; disjoint from Rungs 10 to 12 and the Phase 0 block)
| use | humanoid | Ant | n |
|---|---|---|---|
| strength tuning (same seeds for every condition and strength) | 13000000 to 13000019 | 13500000 to 13500019 | 20 |
| healthy reference | 13100000 to 13100029 | 13600000 to 13600029 | 30 |
| held-out (healthy, payload, weak, joint, push, force, friction; 30 each) | 13200000 to 13200209 | 13700000 to 13700209 | 210 |

### Decision (fixed now)
- **Go:** on EACH body separately, both of these hold:
  - body vs world AUROC >= 0.80 with a bootstrap 95% CI lower bound > 0.60. Body = 3 faults pooled (90);
    world = 3 events pooled (90). Bootstrap: 10,000 resamples within each class, percentile CI.
  - Probe-caused falls are at most 5 percentage points: the fall rate within the 2 s fork, probe forks minus
    no-probe forks, pooled over all conditions, probe times and groups, among forks that start upright.
- **Partial:** passes on Ant only; the humanoid probe needs redesigning.
- **No-go:** fails on both. Say plainly that active probing does not separate body from world in this sim,
  and which events overlap.
- **Also reported:**
  - AUROC for each of the 9 body-fault vs world-event pairs, and each condition vs held-out healthy;
  - the 0.5 s probe alone;
  - probe-induced torso displacement;
  - probe clipping.

### Rules
- **Fixed after results:** the score, thresholds, probe design and seeds do not change after seeing results.
  If something is broken, I fix it, note it here, and rerun everything.
- **Compute:** CPU (Apple M2, MJX on CPU); no pod. In the smoke tests a humanoid control step took about
  0.1 ms per environment.

### Seen in smoke tests and tuning checks before the full runs (exploratory, recorded now)
- **Ant divergence:** the Ant's gait diverges fast. On 8 exploratory episodes on tuning seeds, a 0.2 s push
  of 1% of body weight moved the torso a median 0.45 m from the unpushed fork within 1 s (0.0003 m at
  0.01%).
- **Humanoid divergence:** smaller: 0.05 m at 1%, 0.44 m at 20%.
- **What this means:** the matching measure reflects chaotic divergence as much as event size, and the probe
  itself may perturb the Ant's gait as much as the events do. The design is kept as specified; this is a
  confound to report, not a reason to change the probe.

## Matched strengths (phase `tune`; filled in after tuning, committed before any probe run)
Source: `results/tune.json`, log `tune.log`. Tuning seeds only. CPU, Ant 64 s, humanoid 197 s.

| body | target (median of body faults) | band +-25% | condition | strength | median extra displacement, 1 s | upright to t_c + 7 s | note |
|---|---|---|---|---|---|---|---|
| Ant (n = 18 upright at t_c) | 0.604 m | 0.453 to 0.755 m | payload | x8 | 0.570 m | 100% | 11b size |
| | | | dead motor | gear x0 | 0.604 m | 100% | 11b size |
| | | | damping | x64 | 0.643 m | 100% | 11b size |
| | | | impulse push | 0.5 x body weight, 0.2 s | 0.627 m | 94% | matched |
| | | | sustained force | 0.2 x body weight | 0.708 m | 100% | matched |
| | | | friction drop | x0.5 | 0.544 m | 100% | matched |
| humanoid (n = 20) | 0.068 m | 0.051 to 0.085 m | payload | x1.25 | 0.068 m | 100% | 11b size |
| | | | weak motor | gear x0.85 | 0.051 m | 100% | 11b size |
| | | | stiffness | x4 | 0.105 m | 75% | 11b size |
| | | | impulse push | 0.02 x body weight, 0.2 s | 0.073 m | 100% | matched |
| | | | sustained force | 0.005 x body weight | 0.061 m | 100% | matched |
| | | | friction drop | x0.9 | 0.068 m | 100% | matched |

- Every world event reached the band; none had to be capped for falling.
- Ant: displacement grows only slowly with strength (push 0.01 to 2 x body weight gives 0.17 to 1.24 m), so
  on Ant the matching mostly reflects chaotic divergence of the gait, as noted above.
- Humanoid: the matched world events are small, because the 11b body faults move the torso only 5 to 10 cm.

## Results (held-out seeds; simulation only)
Run on CPU (Apple M2): probes Ant 68 s, humanoid 144 s (240 episodes and 3,600 forks per body). Files:
`results/<body>/probes.npz`, `results/analysis.json`, `results/run.log`, `results/analyze.log`,
`figs/gain_ratio.png`. Nothing was changed after the prereg except recording the matched strengths. No fix
or rerun was needed.

### Decision: NO-GO
Active probing, as pre-registered, does not separate body faults from world events in this simulation, on
either body. The score is at chance overall, and its 95% CI includes 0.5 on both bodies. Probe-caused falls
were negligible, so safety is not the problem; separation is.

| body | body vs world AUROC (95% CI) | n body / world | passes AUROC bar? | probe-caused falls (probe minus no-probe) | passes falls bar? |
|---|---|---|---|---|---|
| Ant | 0.492 (0.401 to 0.584) | 80 / 79 | no | +0.09 points (0.62% vs 0.53%) | yes |
| humanoid | 0.506 (0.421 to 0.592) | 86 / 90 | no | +0.12 points (0.93% vs 0.81%) | yes |

### AUROC per pair (2 s and 5 s probes; 95% bootstrap CI)
- **Bar:** a pair would need >= 0.80.
- **Result:** none of the 18 pairs reaches 0.80, and every CI except one includes 0.5. The exception is Ant
  payload vs push, at 0.34, below chance: the payload episodes score lower than the pushes.

| fault vs event | Ant | humanoid |
|---|---|---|
| payload vs push | 0.336 (0.197 to 0.483) | 0.524 (0.376 to 0.673) |
| payload vs force | 0.409 (0.256 to 0.573) | 0.466 (0.324 to 0.617) |
| payload vs friction | 0.455 (0.305 to 0.612) | 0.419 (0.279 to 0.566) |
| weak motor vs push | 0.521 (0.357 to 0.687) | 0.597 (0.450 to 0.738) |
| weak motor vs force | 0.563 (0.397 to 0.725) | 0.537 (0.389 to 0.683) |
| weak motor vs friction | 0.611 (0.454 to 0.761) | 0.509 (0.360 to 0.657) |
| joint vs push | 0.447 (0.291 to 0.605) | 0.547 (0.394 to 0.701) |
| joint vs force | 0.534 (0.370 to 0.691) | 0.495 (0.344 to 0.651) |
| joint vs friction | 0.575 (0.417 to 0.728) | 0.463 (0.314 to 0.623) |

Ant's weak motor is the dead motor (gear x0); its joint change is damping x64. The humanoid's joint change is
stiffness x4.

**Each condition vs held-out healthy (same score):**
- Ant: 0.40 to 0.55.
- Humanoid: 0.54 to 0.67. The highest is the friction drop (0.673, CI 0.529 to 0.803), a world event.

So the score barely tells a faulted body from a healthy one, before even asking about world events.

### The 0.5 s probe alone (secondary)
- Ant body vs world 0.608 (0.519 to 0.696): above chance, but below the 0.80 bar. Its pairs range from 0.54
  to 0.69.
- Humanoid 0.464 (0.377 to 0.550).

### Falls, exclusions, displacement, clipping
- **Probe-caused falls by probe time** (no-probe vs probe forks):
  - Ant: 1.0% vs 1.0% at 0.5 s; 0% vs 0.4% at 2 s; 0.5% vs 0.4% at 5 s.
  - Humanoid: 1.9% vs 1.9%; 0% vs 0.2%; 0.5% vs 0.6%.
  - The only condition with notable fork falls is humanoid stiffness: 6.2% without the probe, 6.8% with it.
- **Episodes excluded** (no valid 2 s or 5 s probe, nearly all because the main run fell):
  - Ant: payload 2, dead motor 5, damping 3, push 3, force 6, friction 2 (healthy 0);
  - humanoid: stiffness 4 (all others 0).
- **Probe-induced torso displacement** (median, 1 s probe vs the no-probe fork):
  - Ant 0.30 to 0.53 m. That is as large as the matched event displacement (0.60 m target): on Ant the probe
    perturbs the gait as much as the events do.
  - Humanoid 0.06 m in every condition, about the matched event size (0.068 m target).
- **Probe clipping** (share of probe steps where a probed actuator hit the [-1, 1] limit): Ant 0.0%;
  humanoid 11 to 15%, similar in every condition.

### Why it fails: the healthy response is not repeatable
- **The healthy reference spread is large:**
  - SD of the log gain ratio per group: Ant 0.46 to 0.81; humanoid legs 0.38 to 0.45, arms 0.16 to 0.26.
  - SD of the phase difference: Ant 0.78 to 1.14 rad; humanoid legs 0.79 to 0.89 rad, arms 0.21 to 0.41 rad.
  - Direction coherence (length of the mean unit response; 1 = identical every time): Ant 0.53 to 0.63;
    humanoid legs 0.51 to 0.61, arms 0.78 to 0.90.
- **Why:** with this spread, the healthy median score is already 2.07 (Ant) and 1.15 (humanoid). The
  response of a walking leg to a 5% probe depends on where in the gait cycle it lands, and the probe itself
  changes the gait (on Ant it moves the torso about 0.5 m in 1 s). So the fork difference is dominated by
  gait-phase and chaotic divergence, not by the body's own parameters.
- **The figure** (`figs/gain_ratio.png`): the healthy, body and world log gain ratios overlap almost
  completely on both bodies.

**Exploratory, not pre-registered, run after the decision** (`diag13.py`, `results/diag_own_joint.json`):
the response of the faulted joint itself, as z against the healthy reference for that joint, 2 s and 5 s
probes.

| body | fault | median z, own joint | share below z = -2 |
|---|---|---|---|
| Ant | dead motor | -2.76 | 72% |
| Ant | damping x64 | -1.33 | 33% |
| humanoid | stiffness x4 | -1.93 | 50% |
| humanoid | weak motor x0.85 | -0.07 | 7% |

So there is a fault signal at the faulted joint for the large faults. The pre-registered group-level max
score drowns it in the spread of the other groups and of phase. This is a hint for a redesign, not evidence
that probing works.

### Which events overlap
- **Ant:** everything overlaps. The payload is lower than the push (0.34).
- **Humanoid:** everything overlaps. The friction drop looks most "body-like": it is the most different from
  healthy (0.67).

### Confounds and limits
- **Ant chaos:** the matching measure on Ant reflects chaotic divergence of the gait as much as event size
  (Section "Seen in smoke tests"). The probe's own disturbance on Ant is as large as the events.
- **Closed loop:** the policy reacts to the probe within the 1 s window, so the response is a closed-loop
  one. A real self-check would face the same issue unless the policy is paused or the probe is filtered
  out of its input.
- **Small humanoid faults:** the 11b sizes are mild. Weak motor x0.85 changes the faulted joint's response
  by less than its healthy spread (exploratory table above). Stronger faults would be easier, but they are
  not the pre-registered ones.
- **Probe design:** one frequency, one amplitude, 1 s, gait-phase unaware. A longer, phase-locked or
  multi-frequency probe, or a probe given while standing still, could behave differently. That would be a
  new design, not this test.
- **Faulted actuators:** drawn from probed actuators only (humanoid abdomen excluded, hip_z excluded for
  stiffness). Friction drop applied to all geoms (MJX max rule).
- **Simulation only** (Brax MJX on CPU); no hardware.

## Plain-words summary (simulation only)
1. Wiggling one leg or arm with a small known signal and watching how it responds did not tell body faults
   from world events. Both robots scored at coin-flip level (Ant 0.49, humanoid 0.51, against a 0.80 bar).
2. The probe was safe (about 0.1 points more falls), but a healthy walking leg answers a different way every
   time, depending on the gait. That noise is bigger than what the faults change.
3. Per the pre-registered rule this is a NO-GO: stop this line, or redesign the probe (for example per
   joint, phase-locked, or while standing) as a new pre-registered test.

# Rung 13, step 2: the same test with a shortened lock-in window, on fresh held-out seeds (simulation only)

## Why a step 2

After step 1 was recorded, two checks were asked for "before the held-out probe runs": (a) how much the probe
response varies across healthy forks, and (b) when the probe and no-probe forks' torso positions start to
differ. A shorter lock-in window was also asked for if they diverge inside the 1 s probe. Step 1's held-out
probes had already run, so changing its window now would be a design change made after seeing results. Step 1's
NO-GO stands as recorded. These checks are applied here instead, set on the reference seeds only, and then the
test runs on held-out seeds that have never been used.

## Pre-run change (set on the 30 healthy reference seeds only, before any step 2 held-out probe)

Code: `step2.py` (phase `diag`). Output: `results_step2/diag.json`. Reference seeds are the same 13100000+
healthy episodes used as step 1's reference. Each body has 3 probe times x 4 groups x 30 episodes = 360 probes.
Valid probes: Ant 300 (14 reference probe slots began after the main run had fallen), humanoid 360.

**(b) Divergence time.** This is the first control step at which the probe fork's torso position (x, y, z)
differs from the no-probe fork's by more than 2 cm.

| | median | IQR | within the 1 s probe | never within 2 s |
|---|---|---|---|---|
| Ant | 0.35 s | 0.25 to 0.45 s | 100% | 0% |
| humanoid | 0.54 s | 0.405 to 0.675 s | 97% | 0% |

The per-group medians are Ant 0.30 to 0.35 s and humanoid 0.435 to 0.66 s (legs earlier than arms). The medians
at the three probe times are similar (Ant 0.30 to 0.35 s; humanoid 0.51 to 0.55 s).

**Window rule.** The rule was written in `step2.py` before `diag` ran. If the median divergence falls inside the
1 s window, the lock-in uses only the samples before it, but never less than one full probe cycle.
- **Humanoid:** 35 samples = 0.525 s, ending before the 0.54 s median. That is about 2.1 cycles of the 4 Hz probe.
- **Ant:** one cycle = 10 samples = 0.5 s. The 0.35 s median divergence is shorter than one 2 Hz cycle, so the
  one-cycle floor wins. Ant's window is 0.5 s, and it ends after the median divergence: about half of Ant's
  probes have already moved the torso by more than 2 cm inside the window. Meeting both conditions on Ant would
  need a higher probe frequency, which is not part of this change.

The probe itself still runs 1 s at the same amplitude and frequency. The validity rule (neither fork falls in the
1 s probe), the score, the reference construction, the thresholds and the decision rule are unchanged from step 1.

**(a) Spread across healthy forks, per joint group.** The table pools the 3 probe times; per-time values are in
`diag.json`. CV is the SD of |H| divided by its mean. Phase SD is in radians. Coherence is the length of the mean
unit response direction, where 1 means every fork responds in the same direction.

| body | group | gain CV, 1 s / chosen | SD log gain, 1 s / chosen | phase SD, 1 s / chosen | coherence, 1 s / chosen |
|---|---|---|---|---|---|
| Ant | leg A | 0.46 / 0.51 | 0.46 / 0.42 | 0.86 / 0.40 | 0.58 / 0.80 |
| Ant | leg B | 0.53 / 0.38 | 0.54 / 0.40 | 1.25 / 0.78 | 0.41 / 0.64 |
| Ant | leg C | 0.49 / 0.52 | 0.50 / 0.63 | 0.97 / 0.79 | 0.54 / 0.60 |
| Ant | leg D | 0.53 / 0.56 | 0.53 / 0.55 | 1.01 / 0.81 | 0.57 / 0.63 |
| humanoid | right leg | 0.45 / 0.41 | 0.43 / 0.39 | 0.94 / 0.78 | 0.60 / 0.59 |
| humanoid | left leg | 0.43 / 0.35 | 0.42 / 0.31 | 0.89 / 0.73 | 0.59 / 0.64 |
| humanoid | right arm | 0.28 / 0.19 | 0.25 / 0.18 | 0.36 / 0.30 | 0.78 / 0.87 |
| humanoid | left arm | 0.19 / 0.13 | 0.18 / 0.12 | 0.21 / 0.17 | 0.86 / 0.93 |

The shorter window mostly tightens the phase and the response direction. The gain spread stays at 0.3 to 0.6
(log units) on every leg group. For scale, step 1's exploratory own-joint check gave the faulted joint's gain a z of
-2.76 (Ant dead motor), -1.33 (Ant damping), -1.93 (humanoid stiffness) and -0.07 (humanoid weak motor).

## Step 2 run (fixed now)

- **Held-out seeds:** 13300000+ (Ant +500000), never used in Rungs 10 to 13 step 1; 7 conditions x 30.
- **World-event strengths:** step 1's `tune.json` (tuning seeds), unchanged.
- **Scoring:** the pre-registered score, AUROC, bootstrap, falls and decision rule from step 1, unchanged
  (`probe13.analyze`).
- **Exclusions, reported per condition:** a probe is invalid if the main run has fallen before that probe starts.
  An episode with no valid 2 s or 5 s probe is excluded from the AUROC. For each condition, the number of held-out
  episodes that fell before the 0.5 s, 2 s and 5 s probes is reported.

## Step 2 results (held-out seeds 13300000+; simulation only)

### Decision: NO-GO (unchanged from step 1)

| | body vs world AUROC (95% CI) | n body / world | probe-caused falls | passes |
|---|---|---|---|---|
| Ant | 0.678 (0.594 to 0.755) | 83 / 82 | -0.13 pp (0.73% probe vs 0.86% no-probe) | no: below 0.80 and CI lower bound below 0.60 |
| humanoid | 0.493 (0.408 to 0.580) | 83 / 90 | +0.33 pp (1.30% vs 0.98%) | no |

The probes are safe, but neither body separates body faults from world events at the pre-registered bar.
- **Ant:** up from 0.492 in step 1 to 0.678 with the shorter window and new seeds. Its CI lower bound (0.594)
  is just under 0.60, and the AUROC is well under 0.80.
- **Humanoid:** no change.

### AUROC per pair (2 s and 5 s probes; 95% bootstrap CI)

| Ant | push | force | friction |
|---|---|---|---|
| payload x8 | 0.629 (0.480 to 0.771) | 0.566 (0.411 to 0.716) | 0.589 (0.437 to 0.740) |
| dead motor | 0.768 (0.634 to 0.883) | 0.730 (0.590 to 0.858) | 0.736 (0.598 to 0.857) |
| damping x64 | 0.725 (0.587 to 0.848) | 0.676 (0.525 to 0.809) | 0.677 (0.524 to 0.818) |

| humanoid | push | force | friction |
|---|---|---|---|
| payload x1.25 | 0.546 (0.396 to 0.693) | 0.487 (0.341 to 0.637) | 0.302 (0.174 to 0.442) |
| weak x0.85 | 0.543 (0.392 to 0.697) | 0.512 (0.360 to 0.664) | 0.381 (0.240 to 0.529) |
| stiffness x4 | 0.658 (0.503 to 0.806) | 0.622 (0.461 to 0.771) | 0.445 (0.287 to 0.606) |

- **Each condition vs healthy:**
  - Ant: dead motor 0.770, damping 0.741, payload 0.647; push 0.531, force 0.590, friction 0.571.
  - Humanoid: 0.389 to 0.642, with the friction drop highest. As in step 1, the friction drop looks more
    "changed" to the probe than any humanoid body fault, so humanoid pairs with friction fall below 0.5.
- **0.5 s probe alone (secondary):** Ant 0.536 (0.449 to 0.625), humanoid 0.472 (0.386 to 0.559).
- **Ant's reading:** the shorter window helps on Ant only where the fault is at a probed joint (dead motor,
  damping). The whole-body payload stays close to the world events.

### Exclusions: held-out episodes fallen before each probe (0.5 s / 2 s / 5 s after onset)

| condition | Ant | humanoid |
|---|---|---|
| healthy | 2 / 2 / 2 | 0 / 0 / 0 |
| payload | 2 / 2 / 2 | 0 / 0 / 0 |
| weak | 2 / 2 / 2 | 0 / 0 / 0 |
| joint | 2 / 3 / 3 | 1 / 7 / 8 |
| push | 1 / 1 / 1 | 0 / 0 / 0 |
| force | 3 / 3 / 3 | 0 / 0 / 0 |
| friction | 4 / 4 / 4 | 0 / 0 / 0 |

Episodes left in the AUROC (out of 30 per condition):
- Ant: 26 to 29 per condition.
- Humanoid: 30, except stiffness, which has 23.

Ant healthy episodes also fall early (2 of 30), so these early falls come partly from the walking policy and
not only from the condition. Fall times before onset were not saved separately.

### Other numbers
- **Healthy reference SD** (2 s / 5 s / 0.5 s probes pooled, chosen window):
  - Ant: log gain 0.46 to 0.63, phase 0.40 to 0.81 rad.
  - Humanoid: legs 0.36 to 0.39 and 0.72 to 0.86 rad; arms 0.14 to 0.20 and 0.18 to 0.26 rad.
- **Probe-induced torso displacement** over the 1 s probe (median): Ant 0.27 to 0.52 m, humanoid 0.06 m.
- **Humanoid probe clipping:** 11 to 18%.

### Confounds (step 2)
- **Ant's window ends after the median divergence.** The one-cycle floor (0.5 s) is longer than the 0.35 s median
  divergence, so the Ant lock-in still includes gait divergence for about half its probes.
- **New seeds and a new window at once.** Both changed together, so the gain from 0.49 to 0.68 on Ant cannot be
  split between them. Since step 1 on 13200000+ was at chance with the 1 s window, the window is the likely cause.
  This was not tested separately.
- **Different reference counts.** The `diag` pass counted 300 valid Ant reference probes; the `run` pass counted
  288 (72 per group). The two passes are the same episodes, batched differently (reference alone vs together with
  the held-out runs). The Ant gait is chaotic enough that tiny numerical differences between batch shapes can
  change which forks fall. The humanoid counts match (360 in both). The window choice used the `diag` numbers.
- **Step 1's confounds still apply:** single policy per body, matched displacement rather than matched energy,
  and humanoid probe clipping.

## Plain-words summary, step 2 (simulation only)
Cutting the measurement window to before the probe knocks the gait off course made the Ant better at telling
body faults from world events (0.68 vs 0.49 in step 1), mostly for broken joints, but not enough to pass the
0.80 bar. The humanoid did not improve (0.49). The decision stays NO-GO; the probe is still safe on both
bodies.

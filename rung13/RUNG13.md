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

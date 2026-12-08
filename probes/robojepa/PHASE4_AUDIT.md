# Phase 4 audit: what did the "commanded" condition actually feed the model?

Simulation only (MuJoCo Franka + Robotiq, the Phase 4 episodes). No model rerun was needed. Script:
`phase4_audit.py`; numbers: `results/phase4_audit.json`; figure: `figs/p4_audit_streams.png`.

**The question.**

- **The two findings that looked contradictory:**
  - Phase 5 showed RoboJEPA clearly uses its actions.
  - Phase 4 reported that feeding commanded instead of measured motion "did not change the picture".
- **Two possible explanations:**
  - the two streams were nearly the same;
  - something overwrote one with the other.

**Verdict: (a). No bug, and the streams really differ after the body events that move the hand.**

- **The commanded stream** is the controller's target *before* tracking. It is not derived from the achieved
  motion.
- **The two runs really used different inputs.**
- **The two findings are compatible.**
  - Phase 4 scored *body vs world separation*, not "does the input change the error".
  - A model that uses its actions reacts to any gap between commanded and achieved motion. Body and world events
    both open that gap, the push most of all.
- **But the audit found a weakness in how Phase 4 framed the comparison** (point 1 below). The Phase 4 conclusion
  stands with a caveat added.

## 1. Code path

| | "measured" run | "commanded" run |
|---|---|---|
| Sim source | `trajectory/observation/robot_state/cartesian_position` + `gripper_position`: the achieved tcp pose and finger closedness, sampled every frame (`sim_droidlike.py` lines 269 to 271) | `trajectory/action/cartesian_position` + `gripper_position`: the operator plan's IK target `[target, euler_xyz(Rt)]` and `g/255`, recorded every frame before the controller acts (lines 248 to 250, 274 to 275) |
| Depends on the event? | yes (it is what the arm did) | no: built only from the plan, so episode and twin are bit-identical (checked: max difference 0 in all 120 pairs) |
| Embodiment, loader | `franka`, `action_source="state_delta"` | `franka_cart_action_key`, `action_source="action_key"`, layout `droid_cart` |
| Step | 12 frames = 0.8 s | 8 frames = 0.533 s (`fps = 15/8`) |
| Transform | `poses_to_diffs` on the measured poses at step frames: xyz delta (m), relative rotation `R_{j+1} R_j^T` as euler xyz (rad), gripper delta | none: the 8 raw absolute target poses (xyz m, euler xyz rad) + gripper command of the step, concatenated (8 x 7 = 56 values) |
| Absolute or delta | delta | absolute |
| Gripper index | 6 | 6, 13, 20, ... (last value of each 7-value sub-step) |
| Normalization | none (zero-pad to 64, then a learned per-embodiment linear layer) | none (same) |
| State (pose) token | the measured absolute pose; the true measured pose is also fed at each rollout step, as in Phase 5 | zeros (the loader sets states to 0 in action_key mode; this embodiment was trained that way) |

- **The "measured" run matches the PHASE5.md Step 0 spec exactly.** It is the same embodiment, loader and
  rollout code. So, as in Phase 5, from the second predicted step on it is given the true measured pose.
- **The "commanded" run does not follow that spec, by design.** It is the other DROID embodiment RoboJEPA was
  trained on: absolute commanded poses, no pose token, so the measured pose leaks nowhere.
- **So the Phase 4 comparison changed five things at once,** not one:
  - the stream (commanded vs measured);
  - absolute vs delta;
  - the step length (0.533 vs 0.8 s);
  - the embodiment slot in the model;
  - whether the measured pose is also fed.

  It was never a clean single-variable test of "commanded vs measured". That is the main caveat this audit adds.
- **Euler convention:** the sim writes euler xyz with `R = Rz Ry Rx` (the `euler_xyz` function), which matches
  scipy's `"xyz"` used by `poses_to_diffs`. Both streams are in the sim world frame, with the robot base at the
  origin. That was not re-verified in this audit, because the Menagerie checkout is gone; it equally affects both
  streams.

## 2. How different are the two streams?

Two measures:
- **Gap at each frame:** commanded vs measured absolute pose (what the commanded run is given, vs where the hand
  is).
- **Per-step motion gap:** `|delta_cmd - delta_meas|` on the measured run's 0.8 s grid, also as a fraction of
  the typical per-step measured motion. In healthy episodes that typical motion is 7.0 cm and 8.1 deg per step.

Each value is the mean over the 20 episodes of a per-episode mean (max over episodes in brackets).

| Condition | Position gap, all frames (cm) | Position gap after onset (cm) | Extra gap vs healthy twin after onset (cm) | Per-step motion gap after onset (cm) | as fraction of typical step |
|---|---|---|---|---|---|
| healthy (twin) | 1.19 [1.49] | 1.31 [1.79] | 0 | 1.46 [1.97] | 0.21 [0.28] |
| weak motor | 6.36 [34.1] | 8.81 [49.2] | **+7.50** [47.5] | 6.42 [49.2] | **0.91** [7.0] |
| heavy link | 1.92 [5.03] | 2.37 [6.94] | +1.05 [5.22] | 2.35 [8.32] | 0.33 [1.18] |
| damped joint | 2.89 [8.31] | 3.81 [11.9] | **+2.50** [10.5] | 3.74 [12.9] | **0.53** [1.84] |
| shove | 1.31 [2.11] | 1.49 [2.67] | +0.17 [1.06] | 1.47 [1.97] | 0.21 [0.28] |
| push | 7.27 [23.8] | 10.1 [33.9] | **+8.80** [32.2] | 8.85 [19.7] | **1.26** [2.80] |
| payload | 1.24 [1.54] | 1.40 [1.86] | +0.08 [0.15] | 1.47 [1.98] | 0.21 [0.28] |

**Rotation** (mean angle between commanded and measured hand orientation):

| Condition | Healthy | Weak motor | Heavy link | Damped joint | Shove | Push | Payload |
|---|---|---|---|---|---|---|---|
| After onset | 14.5 deg | 28.1 | 15.1 | 17.8 | 14.6 | 23.2 | 14.5 |

**Gripper:** the gap is about 0.3 in every condition, healthy included. The command is 0 or 1, but around a
held cube the fingers stop part-closed. It does not change with events.

![Commanded vs measured](figs/p4_audit_streams.png)

The figure shows base 0 of each condition, chosen as the first base, not by looking:
- **Top row:** commanded vs measured hand position along the axis where they differ most after onset.
- **Middle and bottom rows:** the position and rotation gaps, with the healthy twin in gray.

## 3. The three suspected bugs

1. **Is "commanded" computed from the achieved trajectory? No.**
   - `cmd_pose` is `target` and `Rt`, built from the plan before `mj_step`. The arm state never enters them.
   - Evidence 1: commanded and measured differ even in healthy episodes (1.2 cm, 15 deg).
   - Evidence 2: the commanded stream is bit-identical between each event and its twin, while the measured one is
     not.
2. **Does the controller track so tightly that body events open no gap?**
   - **Partly yes for position.** Healthy position tracking is tight (1.2 cm).
   - **Weak motor and damped joint** open clear extra gaps: +7.5 cm and +2.5 cm, or 0.9 and 0.5 of a typical
     step. That is about 4 and 2.5 times the healthy per-step gap.
   - **Heavy link** barely does (+1.05 cm, 0.33 of a step vs 0.21 healthy).
   - **Shove and payload** open none (the same as healthy). That matches Phase 4's finding that they barely move
     the hand.
   - **Orientation tracking is loose everywhere:** 14.5 deg even in healthy episodes, and 20 to 80 deg in base
     0's healthy twin. This sim-controller weakness was not reported in Phase 4. It affects event and twin alike,
     so it cancels in Phase 4's episode-minus-twin score. But it means the commanded orientation often disagrees
     with what the camera shows, more than it would on a real, well-tracked robot.
3. **Were both runs fed the same cached inputs? No.**
   - They ran with different embodiments and step lengths: 1428 windows at 0.8 s vs 3094 at 0.533 s.
   - Each `phase1_22m_150k_summary.json` records its own input and embodiment.
   - They wrote to separate output folders (`sim_events_state_delta`, `sim_events_command`).
   - Their per-window errors differ.
   - The only feature cache (`feats/`) is written but never read.
   - The loader would raise an error if `trajectory/action/...` were missing, and it did not.

## 4. Verdict and what changes in Phase 4

**(a). The streams really differ after the body events that move the hand (weak motor, damped joint), and after
the push. Body-vs-world separation still stayed at chance with either input.** No rerun is called for:
- the commanded stream already is the controller's target before tracking;
- there was no bug.

Why this fits Phase 5:

- **In the commanded run, the event and its healthy twin get identical action inputs.** The model is told the
  same plan in both. Any extra error comes from the video showing a hand that did not follow the plan. That
  happens for a weak motor (body) and a push (world) alike, so the error does not separate them.
- **In the measured run, the model is told the motion that actually happened.** Phase 5 shows it uses that. But
  body and world events both change the achieved motion, so again nothing marks one as "body".
- **Phase 5 says the model reacts to a commanded/achieved mismatch,** which is exactly what both event types
  produce. "Uses actions" and "does not separate body from world" are therefore compatible.

**Changes to the Phase 4 write-up:**

- **The conclusion stands:** wrist error ranks events by how far the hand moved, not by body vs world.
- **One sentence is too strong.** PHASE4.md said the command input "did not change the picture". That remains true
  of the result, but the two runs differ in five ways (stream, absolute vs delta, step length, embodiment slot,
  pose token), so Phase 4 cannot say which of those mattered. PHASE4.md and PROBE.md now point to this audit.
- **Two body events were weak tests in the commanded-input sense.** Heavy link adds almost no commanded/achieved
  gap (0.33 of a step vs 0.21 healthy). Shove and payload add none.

**A cleaner test, if wanted (not run; it would be a new condition, so it needs your OK):**

- Keep one embodiment (`franka`, 0.8 s, deltas) and swap only the action stream: deltas of the commanded target
  vs deltas of the measured pose, with the same pose token.
- That isolates "commanded vs measured" in one variable.
- It would need a small loader change (`poses_to_diffs` on `action/cartesian_position`) and about 15 minutes of
  GPU.

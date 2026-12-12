# Demo videos (Brax MJX Ant, simulation only)

These videos are rendered from simulation. No hardware is involved.

They live in `Demo/` next to the investor demos. On macOS, `demo/` and `Demo/` are the same folder, so these
notes are kept here rather than overwriting `Demo/README.md`.

## Part 1: D0 normalization check (Rung 12 safety ladder)

**Result: D0 did not have the bug, so nothing was re-run and the Rung 12 numbers stand.**

### Why D0 is unaffected
- Rungs 10 and 15 use `rung10/signals.apply_mlp`. It returns the MLP's normalized output, which those rungs
  then compare with raw values. That is the bug.
- Rung 12 does not call that function. It has its own wrapper, `rung12/common12.py:160`:

  ```python
  return lambda x: model.apply(p, (x - xm) / xs) * ys + ym
  ```

  This normalizes the input and un-normalizes the output.
- **D0 (command gain):** line 214 predicts the action noise in raw units:
  `rh = gain_f(concat[s_prev, base_prev, s])`. The model was trained to predict the raw `a - base`
  (`rung12/phase2_train.py:46`). Line 215 multiplies it by the raw noise `r = a_prev - base_prev`, so both
  are in the same units.
- **B2's tracking error** uses the same wrapper (line 216), so it is also unaffected.

### Rung 12 Ant numbers (unchanged)
These are from `rung12/REPORT.md`: 107 failing-change test episodes and 71 controls.

| method | falls / 107 | false stops / 71 |
|---|---|---|
| B0, no ladder | 7 | 0 |
| **Ladder** | **0** | **3** |
| B1, simple D0 threshold (stop on alarm) | 1 | 9 |
| B2, stop on tracking error | 4 | 14 |

Note that 14/71 is B2 (tracking error). The simple D0 threshold (B1) is 9/71.

## Clip A: safety ladder

**Not rendered: the stop rule triggered on the rerun.**

The original Rung 12 Ant gain model and fallback policy were lost with the old pod, so on 2026-12-12 Rung 12 was
rebuilt for Ant only on an A40 (`rung12/run_rebuild_ant.sh`): same code, same seeds, same settings (gain and forward
MLPs retrained, fallback PPO 20M steps retrained, eval reward 903.2; recalibrated, gate PASS; test re-run). Outputs
are in `rung12/results_rebuild/`. Simulation only (Brax MJX Ant).

| run | B0 falls (failing changes) | ladder falls | ladder false stops (controls, level 2+) |
|---|---|---|---|
| original (REPORT.md) | 7 / 107 | 0 / 107 | 3 / 71 |
| rebuild, phase3_test | 2 / 106 | 1 / 107 | 7 / 73 |
| rebuild, recording run (clip12.py, same specs) | 2 | 0 | not computed |

In the rebuild, B0 itself fell far less often (2 instead of 7), so there is little left for the ladder to
prevent, and the ladder's false stops rose from 3 to 7. Two vs one fall is not "clearly beats", so per the stop
rule nothing was rendered. The two recorded runs of the same test list also disagree (ladder 1 vs 0 falls),
consistent with the GPU nondeterminism seen before in Rung 12. Taken together, the original 7-vs-0 result does
not reproduce at the same strength and should be quoted as a single run, not a robust effect.

If a clip were still wanted, the recorded episodes are in `rung12/results_rebuild/ant/clipA_record.npz`
(first weak seed where B0 falls: 3800122) and `Demo/clipA.py` renders them, but it would show a result the rerun
does not support.

## Clip B: body vs world (`Demo/clipB.mp4`)

**Format:** 16.5 s at 30 fps, two 1280x720 panels side by side (2560x720), H.264.

| panel | episode | Rung 16 classifier |
|---|---|---|
| left | held-out seed 1611000 (`weak`, index 0): gear x0.85 on leg 3 (both actuators) from t = 4.55 s | logit +1.78, P(body) 0.86, **BODY** (correct) |
| right | held-out seed 1616000 (`fric_global`, index 0): every geom's friction x0.7 from t = 4.60 s | logit -4.65, P(body) 0.009, **WORLD** (correct) |

### Choosing the episodes
- Both episodes are index 0, the first held-out seed of each condition, and both are classified correctly. No
  search was needed.
- **"Slippery floor"** is the global friction condition (`fric_global`). It is Rung 15's frozen strength,
  x0.7 everywhere.

### Classifier accuracy (do not overclaim)
- **Decision rule:** the frozen Rung 16 logistic, BODY if P(body) > 0.5.
- **Held-out accuracy:** 118 / 129 usable episodes (91.5%).

  | class | correct |
  |---|---|
  | body: weak + damp | 45 / 51 (88%) |
  | world: all three | 73 / 78 (94%) |

  | condition | correct |
  |---|---|
  | weak | 21 / 27 |
  | damp | 24 / 24 |
  | fric_local | 26 / 28 |
  | fric_global | 23 / 25 |
  | force_local | 24 / 25 |

- **Ranking performance:** the held-out AUROC is 0.976.
- **Exclusions:** episodes without a usable before-window (falls before the step test) are excluded, as in
  Rung 16. Payload is not in the classifier's classes.

### Timing
- Each panel runs from 1.5 s before its own onset to 15 s after it, so the two onsets line up on screen.
- The left onset is 4.55 s and the right is 4.60 s, so the panels' sim clocks differ by 0.05 s.
- **Label sequence:**
  1. "watching" before onset;
  2. "gathering evidence" after onset;
  3. at onset + 6 s, the Rung 16 step test: the robot turns 90 degrees left and walks a new direction;
  4. the decision label, from the moment the classifier's last window ends, about 12.6 s after onset.

### Reproduction
- **Check:** the script re-simulates the whole 210-episode held-out batch (`rung16/ant16.py`, turn on).
  - CPU XLA results depend on batch composition: a 2-episode batch diverged (logit 3.64 vs 1.78).
  - The full batch reproduces all 210 stored held-out logits exactly, with and without the qpos recording.
- **Code change:** `rung16/ant16.py` gained an opt-in `record_q` flag, off by default. The frozen rollout is
  unchanged.

## Rendering settings
- **Renderer:** MuJoCo offscreen on the Ant's `mj_model`. On this Mac that is MuJoCo's default (CGL) context,
  because `MUJOCO_GL=egl` is Linux only.
- **Camera:** a tracking camera on the torso with a fixed offset (distance 5.5 m, azimuth 135, elevation
  -25). It never rotates and the clip has no cuts.
- **Floor:** light-grey checker in 1 m squares, with softened lighting.
- **Frames:** qpos is recorded after every 0.01 s physics substep. Each 30 fps frame shows the nearest
  substep.
- **Labels:** Helvetica, drawn with Pillow, because this ffmpeg build has no `drawtext` and OpenCV is not
  installed. Encoded with ffmpeg (libx264, CRF 18).
- **Scripts:** `Demo/clipB.py` and `Demo/render_common.py`.

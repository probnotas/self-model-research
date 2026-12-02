# Rung 11 report: a lifelong self-model (simulation only)

*Everything here is Brax MJX simulation (Ant and humanoid). No hardware was used.* Pre-registration:
`PREREG.md` (commit 96b1e1a). Deviations: `DEVIATIONS.md` (#1 to #4). All numbers below are copied from
`results/phase1_log.json`, `results/phase2.json`, `results/phase3.json` and `results/phase4.json`.
Figures: `figs/recovery_ant.png`, `figs/recovery_humanoid.png`.

## Summary in plain language
1. **Targeted updates (body code, body code + LoRA) beat full fine-tuning on every registered recovery and
   forgetting test, except the code-only strategy on the humanoid.** But the reason matters: full
   fine-tuning made the self-model worse than not learning at all, at every learning rate in the grid.
   The targeted strategies mostly stayed close to the frozen model. H1 and H2 passing therefore says
   "targeted updates do far less damage than full fine-tuning", not "targeted updates adapt well".
2. **No strategy clearly beat the frozen model.** On Ant, code + LoRA and replay brought imagination error a
   little below frozen after each body change; on the humanoid, the frozen model had the lowest error in
   the first 30 s after a change. The body changes raised the frozen model's error only modestly.
3. **Compute (H3):** targeted updates passed the 0.50 wall-clock bar on Ant (0.48 and 0.43) and failed it on
   the humanoid (0.53 and 0.56), although they use about 0.31x the FLOPs per gradient step.
4. **Gating (H4):** ungated full fine-tuning was harmed by world events on both bodies (H4a passes). The
   learned gate did not remove that harm (H4b fails on both); it was worse than ungated. Phase 2 already
   showed why: the learned gate almost never detected body changes and its classifier never named one.
5. **Humanoid fall loops:** a weak motor on a hip-pitch or knee actuator made the humanoid fall about once
   a second in 6 of 24 test lifetimes. In the pre-specified sensitivity analysis without those lifetimes,
   code-only on the humanoid also passes H1 and H2. The registered result (all lifetimes) is the primary one.

## Setup actually run
- Policies (retrained, DEVIATIONS #1): Ant eval reward 1702.1, humanoid 7682.8.
- Phase 0 calibration: push up to 0.3 x body weight for 0.2 s; delay of 1 control step for 1 s
  (DEVIATIONS #3). Payload 1.25 x torso mass; weak motor gear 0.5 on one random actuator.
- 24 test lifetimes per body (seeds 2300000 to 2300023), 8 dev lifetimes for learning-rate selection,
  segments nominal, X, X+Y, Y, nominal. Model seed 0 is primary; seeds 1 and 2 are robustness checks.
- GPU time: Phase 0 996 s; Phase 1 933 s, Phase 2 296 s, Phase 3 597 s, Phase 4 5 s (one A40). Total about
  0.8 GPU hours, well inside the 15 h budget.

## Phase 1: lifetimes and falls
| | Ant | humanoid |
|---|---|---|
| test lifetimes | 24 (119.8 min) | 24 (119.8 min) |
| test falls | 36 (0.30 / min) | 703 (5.87 / min) |
| dev falls | 19 (0.46 / min) | 540 (12.97 / min) |
| test pushes / delays | 318 / 192 | 318 / 192 |

Almost all humanoid falls come from the weak-motor change on actuators 5, 6, 9 or 10, which left the body
unable to stand (42 to 71 falls per segment while it was on). Affected test seeds: 2300003, 2300007,
2300008, 2300014, 2300017, 2300021. All other lifetimes on both bodies had at most 2 falls per segment.
Phase 0 calibrated pushes and delays on the nominal body only, so this was not anticipated (DEVIATIONS #4).

## Phase 2: learned gate (WHEN by recent-past D0, WHAT by the 4-class classifier)
Test split, share of events followed by an alarm:

| | payload | weak motor | push | delay | false alarms / min | WHAT balanced acc. (4 class) |
|---|---|---|---|---|---|---|
| Ant | 4/48 | 10/48 | 25/318 | 127/192 | 0.37 | 0.40 |
| humanoid | 2/48 | 5/48 | 35/318 | 23/192 | 0.39 | 0.42 |

The classifier never predicted payload or weak motor on either body. Body-vs-world accuracy (Ant 0.92,
humanoid 0.89) is high only because nearly every matched alarm was a world event. This is a null for the
learned gate; nothing was tuned after seeing it.

## Phase 3: learning-rate selection on dev (fixed rule: lowest mean dev NIE, oracle gate, seed 0)
| dev mean NIE | Ant | humanoid |
|---|---|---|
| frozen | 0.0913 | 0.0317 |
| full (best: lr 1e-4) | 0.1129 | 0.0553 |
| replay (best: lr 1e-4) | 0.0909 | 0.0392 |
| code (Ant best lr 3e-3; humanoid best lr 3e-2) | 0.0915 | 0.0514 |
| code + LoRA (best: lr 1e-3) | 0.0897 | 0.0318 |

Full fine-tuning was worse than frozen at every learning rate, and its best rate is the lowest in the
pre-registered grid. Lower rates were not tried; that would be a spec change for a future rung.

## Phase 4: hypotheses (test lifetimes, model seed 0, Holm-Bonferroni over 16 tests at alpha 0.05)
Frozen model's shift in NIE when the body changes (state X, X+Y, Y): Ant 0.0089, 0.0194, 0.0109 on a
nominal reference of 0.0817; humanoid 0.0065, 0.0145, 0.0093 on a reference of 0.0143. Non-inferiority
margin delta: Ant 0.00262, humanoid 0.00202.

Mean E30 (excess NIE in the first 30 s after each change; lower is better), oracle gate:

| | frozen | full | replay | code | code + LoRA |
|---|---|---|---|---|---|
| Ant | 0.0098 | 0.0317 | 0.0090 | 0.0100 | 0.0086 |
| humanoid | 0.0076 | 0.0237 | 0.0107 | 0.0176 | 0.0101 |

| Test | Ant | humanoid |
|---|---|---|
| H1 code (E30 code - full, need upper bound <= delta) | -0.0217, upper -0.0204: **pass** | -0.0061, upper 0.0007, p 0.026 vs Holm 0.010: **fail** |
| H1 code + LoRA | -0.0230, upper -0.0220: **pass** | -0.0135, upper -0.0100: **pass** |
| H2 code, original body | -0.0334 [-0.0359, -0.0312] | +0.0466 [-0.0074, 0.1191] |
| H2 code, earlier bodies | -0.0083 [-0.0110, -0.0055] | +0.0189 [-0.0109, 0.0702] |
| H2 code overall | **pass** | **fail** |
| H2 code + LoRA, original body | -0.0293 [-0.0314, -0.0275] | -0.0145 [-0.0191, -0.0099] |
| H2 code + LoRA, earlier bodies | -0.0052 [-0.0077, -0.0028] | -0.0103 [-0.0152, -0.0060] |
| H2 code + LoRA overall | **pass** | **pass** |
| H3 code, wall-clock ratio (bar 0.50) | 0.483: **pass** | 0.529: **fail** |
| H3 code + LoRA | 0.431: **pass** | 0.557: **fail** |
| H4a harm, full ungated - oracle | 0.00090 [0.00012, 0.00195], p 0.0064: **pass** | 0.00761 [0.00457, 0.01107], p < 0.0001: **pass** |
| H4b learned gate removes >= half the harm | learned - oracle 0.00414 (worse than ungated): **fail** | learned - oracle 0.00832 (worse than ungated): **fail** |

Brackets are 95% bootstrap intervals over lifetimes (10,000 resamples). "p < 0.0001" means no bootstrap
resample crossed the null (reported as 0.0 in the JSON). Recovery to within 25% of the frozen shift, out of
96 changes per strategy: Ant frozen 42, full 4, replay 44, code 43, code + LoRA 46; humanoid frozen 26,
full 1, replay 8, code 27, code + LoRA 30. That the frozen model "recovers" this often shows how small
the body-change signal is relative to window-to-window noise.

**Compute (H3 detail).** Trainable parameters: full 194,448 (Ant) / 201,360 (humanoid); code 16; code + LoRA
1,072 / 1,108. FLOPs per gradient step relative to full: about 0.31 for both targeted strategies, plus one
encoder pass per new transition (Ant 355,328 FLOPs, humanoid 373,760). Median update time per 1 s tick (24
lifetimes in parallel, 4 gradient steps): Ant full 7.2 ms, code 3.5 ms, code + LoRA 3.1 ms; humanoid full
7.4 ms, code 3.9 ms, code + LoRA 4.1 ms. At this small model size, fixed per-step overhead keeps wall-clock
savings well short of the FLOP savings.

**Robustness (model seeds 1 and 2, oracle, point estimates).** Same signs as seed 0 for every H1 and H2
difference on both bodies: Ant code H1 -0.0212 / -0.0200, code + LoRA -0.0228 / -0.0218; humanoid code H1
-0.0017 / -0.0070 with forgetting +0.0454 / +0.0316 (original) and +0.0415 / +0.0196 (earlier), code + LoRA H1
-0.0127 / -0.0132 with forgetting -0.0116 / -0.0092 and -0.0060 / -0.0051.

**Pre-specified sensitivity (DEVIATIONS #4: drop lifetimes with more than 10 falls in a segment).** Ant: no
lifetime dropped, results identical. Humanoid: 6 dropped, 18 kept, delta 0.00078. Code-only now passes H1
(-0.0106, upper -0.0079) and both H2 tests (original -0.0152 [-0.0198, -0.0113], earlier -0.0063
[-0.0098, -0.0031]); code + LoRA still passes; H4a still passes; H4b still fails. All tests that reject
also reject after their own Holm correction. So the humanoid code-only failure is driven by the fall-loop
lifetimes, where its larger selected learning rate (3e-2) let the body code overshoot (visible as the
spikes after the reversals in `figs/recovery_humanoid.png`).

## Exploratory (not registered as tests)
Gate effect per strategy, mean NIE minus oracle:
- Ant: ungated / learned, full 0.00090 / 0.00414, replay 0.00058 / 0.00134, code -0.000001 / 0.00014,
  code + LoRA 0.00027 / 0.00077.
- Humanoid: full 0.00761 / 0.00832, replay 0.00225 / 0.00258, code 0.00026 / 0.00034, code + LoRA
  0.00050 / 0.00071.

Targeted updates are almost insensitive to gating, which follows from how little they change the model.

## Interpretation
The registered tests mostly favour targeted updates, but the comparison they rest on is weak: the baseline
(full fine-tuning) harms the self-model under this online regime. The stronger reading is a near-null for
lifelong adaptation itself. The body changes used here move imagination error only a little, the frozen
model already handles them about as well as any learner, and the learned gate cannot tell when the body
changed. What did hold up: a 16-number body code plus a rank-4 LoRA can be updated online without the
forgetting full fine-tuning causes, on both bodies and all three model seeds.

## Limitations
- Simulation only (Brax MJX); nothing was run on hardware.
- Imagination error is a proxy. It assumes that lower latent prediction error means a more useful
  self-model, which RoboJEPA (Zholus et al., arXiv 2610.10515) also relies on; we did not test planning or
  control with the updated models.
- The full fine-tune learning-rate grid bottomed out at 1e-4, and full was still worse than frozen there;
  a lower rate might make it a fairer baseline.
- The humanoid's weak-motor change on leg-pitch actuators produced fall loops in 6 of 24 test lifetimes;
  Phase 0 did not calibrate body changes.
- Body changes raised error modestly (Ant especially), which limits how much any learner could recover.
- Wall-clock ratios at this tiny model size are dominated by fixed overhead and may not transfer to
  larger models.
- Ant's gait is marginal (policy reward 1702.1), as stated in the pre-registration.
- One primary model seed; seeds 1 and 2 are point estimates only.

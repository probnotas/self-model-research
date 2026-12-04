# Report #11b: fixing the baseline and making body changes matter (simulation only)

*Everything here is Brax MJX simulation (Ant and humanoid). No hardware was used.* Pre-registration:
`PREREG_11b.md` (commit ec6a506 "rung11b prereg"; calibrated sizes in Section 13, commit e2616eb
"rung11b sizes", both made before any dev or test lifetime existed). Every number below is copied from
`results/calibration_11b.json`, `results/phase1b_log.json`, `results/phase3b.json` or
`results/phase4b.json`. Figures: `figs/recovery_vs_forgetting.png`, `figs/curves_ant.png`,
`figs/curves_humanoid.png`, `figs/compute.png`. No deviations from the pre-registration.

## Summary in plain language
1. **The baseline now works.** With the learning-rate grid extended down, full fine-tuning beat the frozen
   model on dev on both bodies (Ant at 1e-5: 0.140 vs 0.180; humanoid at 3e-6: 0.0200 vs 0.0217), so the
   pre-registered stop rule did not fire. On the humanoid the margin is small (about 8%).
2. **Body changes now matter on Ant, but not on the humanoid.** On Ant, the frozen model's test-probe error
   rose 2.3 to 4.0x over nominal (Rung 11: about 1.1 to 1.2x). On the humanoid every change big enough to
   matter knocked it over in calibration, so all three humanoid sizes are "weak changes". Its test ratios
   look large (5.7 to 10.9x) only because of 4 of 24 lifetimes where a stiff hip joint left the frozen model
   explaining almost none of the variance; in the other 20 the mean ratio was 1.59.
3. **On Ant, with a working baseline and real changes, the targeted strategies lose.** Full fine-tuning
   and replay recovered clearly (E30 0.081 and 0.063 vs frozen 0.118). Code-only did not recover at all
   (0.123). Code + LoRA recovered partly (0.093) and passed the non-inferiority test (H1), but it forgot
   MORE than full fine-tuning, not less (H2 fails in the wrong direction). Replay was best on both recovery
   and forgetting.
4. **On the humanoid nothing learned anything measurable.** E30 was 0.077 for every strategy, including
   frozen. H1 "passes" there only because all strategies are equal to frozen; it says nothing about
   adaptation.
5. **Compute (H3):** code-only passes the 0.50 wall-clock bar on both bodies (0.45, 0.47); code + LoRA fails
   narrowly (0.54, 0.50), although both use about 0.31x the FLOPs per gradient step.
6. **Gating (H4a):** world events harmed ungated full fine-tuning on the humanoid (passes) but not on Ant
   (ungated was slightly better than oracle; fails). Rung 11 found harm on both.

## Setup actually run
- One A40. GPU time: calibration 745 s, data 662 s, updating 651 s, analysis 6 s; total 2064 s (about
  0.57 GPU hours, inside the 3 h budget).
- Calibrated sizes (Section 13 of the prereg):

| body | payload | weak motor | joint |
|---|---|---|---|
| Ant | torso x 8, ratio 2.25 (meets target) | gear x 0, ratio 2.03 (meets target) | damping x 64, ratio 1.50 (weak change) |
| humanoid | torso x 1.25, ratio 1.19 (weak) | gear x 0.85, ratio 0.94 (weak) | stiffness x 4, ratio 1.58 (weak) |

- 24 test lifetimes per body (seeds 2700000 to 2700023), 8 dev lifetimes (2710000 to 2710007), all 6
  ordered (X, Y) pairs represented (3 to 5 test lifetimes each).
- Learning rates chosen on dev: full Ant 1e-5, humanoid 3e-6; replay Ant 1e-4, humanoid 3e-6. Code and
  code + LoRA kept Rung 11's rates (Ant 3e-3, humanoid 3e-2; 1e-3 on both).

## Did the baseline work?
| | frozen (dev) | full, best rate | full minus frozen | check |
|---|---|---|---|---|
| Ant | 0.1805 | 0.1402 (1e-5) | -0.0402 | pass |
| humanoid | 0.02169 | 0.02001 (3e-6) | -0.00168 | pass |

On Ant, full fine-tuning beat frozen at every rate from 1e-6 to 1e-4 and was worse from 3e-4 up. On the
humanoid it beat frozen only from 1e-6 to 1e-5; Rung 11's grid floor (1e-4) was too high on both bodies.
On test, full beat frozen clearly on Ant (E30 0.081 vs 0.118) and not at all on the humanoid (0.0775 vs
0.0771), so on the humanoid full fine-tuning is a weak baseline, as the prereg warned.

## Did body changes matter?
Frozen model, test probes, NIE(state) / NIE(nominal), mean over lifetimes:

| | X | X + Y | Y | by type: payload / weak / joint | Rung 11 (X, X+Y, Y) |
|---|---|---|---|---|---|
| Ant | 2.44 | 4.04 | 2.26 | 2.22 / 3.24 / 1.69 | 1.11, 1.24, 1.13 |
| humanoid | 5.73 | 10.90 | 7.67 | 1.18 / 1.11 / 16.83 | 1.46, 2.02, 1.65 |

The humanoid joint value is driven by 4 lifetimes (2700000, 2700002, 2700003, 2700006) where the stiffness
change hit a hip_z actuator (right_hip_z in three, left_hip_z in one) and the frozen model's probe NIE
reached 0.49 to 1.11, meaning it explains little or none of the variance. I have not diagnosed why. In
the other 20 humanoid lifetimes the ratio ranged from 0.96 to 3.10 (mean 1.59; computed from
`p3_test_frozen_oracle_s0.npz` for this report, not a pre-registered number). No learner moved those 4
lifetimes, so they add the same large E30 to every strategy and widen every humanoid CI.

Falls: Ant 35 test falls (0.30 / min), close to Rung 11. Humanoid 2279 test falls (19.5 / min; Rung 11:
5.87 / min), almost all in S2 and S3 of lifetimes 2700002 and 2700003 (payload then right_hip_z stiffness).
Fall-loop lifetimes (more than 10 falls in a segment): Ant none; humanoid 2700002, 2700003, 2700009.

## Results (test, oracle gate, model seed 0; mean and 95% bootstrap CI over 24 lifetimes)
| | strategy | E30 | forgetting, original body | forgetting, earlier bodies |
|---|---|---|---|---|
| Ant | frozen | 0.1182 [0.0989, 0.1389] | 0 | 0 |
| | full | 0.0808 [0.0673, 0.0959] | 0.0326 [0.0290, 0.0365] | 0.0217 [0.0165, 0.0269] |
| | replay | 0.0633 [0.0540, 0.0734] | 0.0075 [0.0064, 0.0086] | 0.0166 [0.0128, 0.0201] |
| | code | 0.1229 [0.1006, 0.1467] | 0.0277 [0.0179, 0.0397] | 0.0245 [0.0139, 0.0378] |
| | code + LoRA | 0.0932 [0.0770, 0.1109] | 0.0407 [0.0336, 0.0481] | 0.0438 [0.0357, 0.0525] |
| humanoid | frozen | 0.0771 [0.0118, 0.1536] | 0 | 0 |
| | full | 0.0775 [0.0120, 0.1540] | 0.0030 [0.0024, 0.0037] | 0.0015 [0.0009, 0.0023] |
| | replay | 0.0769 [0.0115, 0.1534] | 0.0016 [0.0011, 0.0023] | 0.0009 [0.0004, 0.0015] |
| | code | 0.0771 [0.0118, 0.1536] | 0.0026 [0.0004, 0.0061] | 0.0023 [0.0003, 0.0056] |
| | code + LoRA | 0.0773 [0.0120, 0.1539] | 0.0060 [0.0031, 0.0095] | 0.0039 [0.0017, 0.0068] |

## Hypotheses (Holm-Bonferroni over 14 tests, alpha 0.05)
Margin delta = 0.20 x mean frozen shift: Ant 0.0315, humanoid 0.0206.

| test | Ant | humanoid |
|---|---|---|
| H1 code: E30(code) - E30(full), upper 95% | +0.0420, 0.0508, p 0.98: **fail** | -0.0004, 0.00005, p 0.00: **pass** |
| H1 code + LoRA | +0.0124, 0.0157, p 0.00: **pass** | -0.0002, 0.0005, p 0.00: **pass** |
| H2 code, original body (diff, CI) | -0.0049 [-0.0146, 0.0074], p 0.18 | -0.0004 [-0.0021, 0.0025], p 0.33 |
| H2 code, earlier bodies | +0.0029 [-0.0098, 0.0186], p 0.62 | +0.0008 [-0.0007, 0.0035], p 0.72 |
| H2 code overall | **fail** | **fail** |
| H2 code + LoRA, original body | +0.0081 [0.0018, 0.0149], p 1.00 | +0.0030 [0.0007, 0.0058], p 1.00 |
| H2 code + LoRA, earlier bodies | +0.0222 [0.0131, 0.0320], p 1.00 | +0.0024 [0.0007, 0.0047], p 1.00 |
| H2 code + LoRA overall | **fail (forgets more than full)** | **fail (forgets more than full)** |
| H3 wall-clock ratio, code / code + LoRA (bar 0.50) | 0.446 pass / 0.535 fail | 0.474 pass / 0.502 fail |
| H3 FLOPs per step ratio, code / code + LoRA | 0.310 / 0.315 | 0.306 / 0.310 |
| H4a harm, full (ungated - oracle) | -0.00049 [-0.00076, -0.00024], p 1.00: **fail** | +0.00168 [0.00084, 0.00304], p 0.00: **pass** |

Holm rejections: 4 of 14 (Ant H1 code + LoRA; humanoid H1 code, H1 code + LoRA, H4a). H3 is a measurement
outside Holm.

**Fall-loop sensitivity (pre-specified; humanoid drops 3 lifetimes, Ant none):** same outcomes, except
humanoid code's forgetting on the original body becomes significantly lower than full (-0.0016
[-0.0023, -0.0007], p 0.0004, rejects after Holm); its earlier-bodies test still fails (p 0.24), so H2
code still fails overall.

**Robustness (model seeds 1 and 2, oracle, point estimates):** Ant E30 frozen / full / replay / code /
code + LoRA = 0.112 / 0.082 / 0.063 / 0.122 / 0.089 (seed 1) and 0.105 / 0.077 / 0.058 / 0.109 / 0.081
(seed 2): same ordering as seed 0. Humanoid E30 between 0.076 and 0.079 for every strategy on both seeds.

**Exploratory (ungated minus oracle, mean NIE S1 to S4):** Ant all strategies slightly negative (-0.0001 to
-0.0005). Humanoid all positive: full 0.0017, replay 0.0011, code 0.0296, code + LoRA 0.0045.

## Side by side with Rung 11 (test, oracle, seed 0)
| | Rung 11 Ant | Rung 11b Ant | Rung 11 humanoid | Rung 11b humanoid |
|---|---|---|---|---|
| frozen ratio (X, X+Y, Y) | 1.11, 1.24, 1.13 | 2.44, 4.04, 2.26 | 1.46, 2.02, 1.65 | 5.73, 10.90, 7.67 (1.59 mean without 4 lifetimes) |
| full lr; dev full vs frozen | 1e-4; 0.1129 vs 0.0913 (worse) | 1e-5; 0.1402 vs 0.1805 (better) | 1e-4; 0.0553 vs 0.0317 (worse) | 3e-6; 0.0200 vs 0.0217 (better) |
| E30 frozen / full / replay | 0.0098 / 0.0317 / 0.0090 | 0.1182 / 0.0808 / 0.0633 | 0.0076 / 0.0237 / 0.0107 | 0.0771 / 0.0775 / 0.0769 |
| E30 code / code + LoRA | 0.0100 / 0.0086 | 0.1229 / 0.0932 | 0.0176 / 0.0101 | 0.0771 / 0.0773 |
| forgetting, original: full / code / code + LoRA | 0.0344 / 0.0010 / 0.0051 | 0.0326 / 0.0277 / 0.0407 | 0.0337 / 0.0802 / 0.0192 | 0.0030 / 0.0026 / 0.0060 |
| H1 code / code + LoRA | pass / pass | fail / pass | fail / pass | pass / pass |
| H2 code / code + LoRA | pass / pass | fail / fail | fail / pass | fail / fail |
| H3 code / code + LoRA | 0.483 pass / 0.431 pass | 0.446 pass / 0.535 fail | 0.529 fail / 0.557 fail | 0.474 pass / 0.502 fail |
| H4a | pass | fail | pass | pass |

E30 and forgetting are not comparable in size across rungs, because the change sizes differ; compare the
orderings within each column.

## What this means
Rung 11's positive H1 and H2 results came from a broken baseline. Once full fine-tuning is tuned properly
and the changes are big enough to matter (Ant), the targeted strategies no longer win. Code-only
does not adapt. Code + LoRA adapts about two thirds as much as full fine-tuning and forgets more. Plain
replay at a low learning rate is the best of the five on both recovery and forgetting. The humanoid cannot
test the question: the Rung 11 policy falls before a change gets large enough to matter, and where a
change did push the frozen model's error up a lot (stiff hip_z), no strategy reduced it. The H1 passes on
the humanoid are passes between equally unchanged models, not evidence of adaptation.

## Limitations
- Simulation only; imagination error is a proxy, and control with the updated models is not tested.
- Only the full and replay learning rates were retuned; code and code + LoRA kept Rung 11's rates, as
  pre-registered. Their dev scores (Ant code 0.1833 vs frozen 0.1805; code + LoRA 0.1554) suggest code-only
  at 3e-3 is not adapting on Ant; a retune could change that and would need a new pre-registration.
- The humanoid baseline check passed by about 8% on 8 dev lifetimes and did not hold on test.
- Ant's joint change stayed a weak change (1.50x in calibration, 1.69x on test probes).
- The humanoid's 4 high-error lifetimes are not diagnosed.

## Artem update
Rung 11b fixed the baseline (full fine-tuning now beats the frozen model on dev on both bodies, at learning
rates 10 to 30x lower than Rung 11's grid floor) and made body changes matter on Ant (2.3 to 4x the frozen
model's nominal error), but not on the humanoid, which falls before any change gets that big. On Ant,
with the working baseline, the targeted strategies lose: code-only does not recover, code + LoRA recovers
less than full fine-tuning and forgets more, and plain replay is best on both; only code + LoRA's
non-inferiority test (H1) passes. On the humanoid every strategy, including frozen, had the same error, so
its passes mean nothing, and Rung 11's positive H1 and H2 results should be read as an artifact of the
broken baseline (simulation only).

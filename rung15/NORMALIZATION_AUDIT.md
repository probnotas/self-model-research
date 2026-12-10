# Normalization audit of detector B (Rung 15, with a check of Rung 10 style B and C)

*Brax 0.14.2 MJX Ant on CPU. Simulation only, never hardware. Read-only analysis: no existing result,
write-up or spec was changed, and nothing here was committed.*

## The issue
`rung10/signals.py` `apply_mlp` returns the MLP's output in normalized units. Its training targets were
`(Y - ym) / ys`, and it never multiplies by `ys` or adds `ym` back. Three places then subtract raw quantities
from that normalized prediction:
- `rung10/signals.py` line 170, detector B: `|apply_mlp(inverse, [S, S2]) - A|`;
- `rung10/signals.py` line 168, detector C: `|(apply_mlp(forward, [S, A]) - (S2 - S)) / state_std|`;
- `rung15/fleet15.py` line 154, `detector_B`: the same as Rung 10's B.

`rung11/phase2_gates.py` lines 90 to 95 do the same for B, C and the D0 gain prediction. The D0 gain in
`rung10/signals.py` line 175 also uses the normalized prediction. This audit does not quantify D0 or Rung 11.

For the inverse model used by Rung 15 (`rung11/results/ant/detectors.pkl`, key `inverse`), the action
`ys` per actuator is 0.161 to 0.317, and `ym` is -0.154 to +0.072. So the normalized prediction is on a
scale about 3 to 6 times larger than the action it is compared with.

## What was run
Scripts and raw outputs are in `rung15/normalization_audit/`.

1. **`audit15.py`: Rung 15 tuning split, as Rung 15 ran it.** It covers 30 healthy fleets (all 5 robots)
   plus 30 seeds of each change at its frozen strength (robot 0). It uses the same seeds, rollout code,
   validity mask, per-visit log residual and per-room healthy median as `fleet15.py`. Detector B is
   computed twice on the same rollouts:
   - **norm** is Rung 15 as run;
   - **raw** un-normalizes the prediction (`* ys + ym`), as Rung 16 did.
2. **`audit_bc.py`: Rung 10 style B and C, normalized and raw.** It uses the inverse and forward models in
   `detectors.pkl` (Rung 10's `fit_mlp` method, refit in Rung 11) on 30 seeds per condition, robot 0 only,
   in the same Rung 15 rooms.
   - Its healthy reference is robot 0 of the 30 healthy fleets, pooled over rooms (not per room).
   - AUC is per visit: the changed robot's visits where the change appears, against all healthy visits.

## Reproduction check
- The normalized healthy per-visit values match `results/healthy_tune.json` exactly (max abs difference 0.0).
- Weak's normalized size matches `strengths.json` exactly (-0.0191).
- The other changes reproduce approximately, not exactly:
  - damp -0.0168 vs saved -0.0187;
  - payload +0.0163 vs +0.0183;
  - weak_slope -0.0233 vs -0.0222;
  - fric_global +0.0114 vs +0.0159;
  - force_local +0.0183 vs +0.0214;
  - fric_local +0.0029 vs +0.0166, the largest gap.
- **Likely cause (not verified):** the saved tuning ran each change's whole strength grid in vmap batches of
  150. Here, only the frozen strength ran, in a batch of 30. Weak was run in a batch of 30 both times, and
  it is the only change that matches exactly. The signs of the normalized sizes all agree with the saved
  ones.

## Rung 15 result: healthy level and visit SD
| | normalized (as run) | un-normalized |
|---|---|---|
| healthy mean B per step | 2.009 | 0.0958 |
| healthy per-room median of log visit residual | 0.693 to 0.703 | -2.368 to -2.347 |
| healthy visit SD (log, around room median) | 0.0486 | 0.0560 |
| healthy 2.5th to 97.5th pct around room median | -0.082 to +0.065 | -0.067 to +0.141 |

## Rung 15 result: signed sizes
Each size is the median over robot 0's visits where the change appears, minus the healthy room median, as
in `fleet15.sizes`. "SD" is the healthy visit SD of that version. "Below median" is the fraction of those
visits under the healthy room median.

| change (frozen strength) | normalized size | SD units | below median | un-normalized size | SD units | below median |
|---|---|---|---|---|---|---|
| weak x0.85 | -0.0191 | -0.39 | 0.71 | **+0.0751** | +1.34 | 0.02 |
| damp x8 | -0.0168 | -0.34 | 0.63 | **+0.3027** | +5.41 | 0.00 |
| payload x2 | +0.0163 | +0.34 | 0.31 | **-0.0109** | -0.19 | 0.63 |
| weak_slope x0.85 (slope rooms) | -0.0233 | -0.48 | 0.73 | **+0.0768** | +1.37 | 0.03 |
| fric_local x0.7 (its room) | +0.0029 | +0.06 | 0.48 | +0.0235 | +0.42 | 0.25 |
| fric_global x0.7 | +0.0114 | +0.24 | 0.40 | +0.0360 | +0.64 | 0.23 |
| force_local 0.2 (its room) | +0.0183 | +0.38 | 0.38 | +0.0298 | +0.53 | 0.20 |

**Weak, damp and weak_slope do NOT lower detector B once it is un-normalized. They raise it.**
- **weak:** at least 97% of the appearing visits are above the healthy room median.
- **damp:** every appearing visit is above it, by 5.4 healthy SDs.
- **weak_slope:** as for weak, at least 97% of visits are above the median.
- **payload:** flips the other way, to a small decrease.
- **World changes:** all three stay positive and become 2 to 8 times larger. In SD units, they are still
  below weak and weak_slope and far below damp.

## Rung 10 style B and C (same models, Rung 15 rooms, robot 0)
| | B norm | B raw | C norm | C raw |
|---|---|---|---|---|
| healthy mean per step | 2.003 | 0.0959 | 23.91 | 0.760 |
| healthy visit SD (log) | 0.0547 | 0.0663 | 0.283 | 0.111 |

Visit AUC, change vs healthy (0.5 = no signal; below 0.5 = the change lowers the signal):

| change | B norm | B raw | C norm | C raw |
|---|---|---|---|---|
| weak | 0.360 | 0.875 | 0.471 | 0.612 |
| damp | 0.409 | 0.982 | 0.294 | 0.833 |
| payload | 0.651 | 0.423 | 0.372 | 0.548 |
| weak_slope | 0.335 | 0.873 | 0.459 | 0.591 |
| fric_global | 0.593 | 0.713 | 0.096 | 0.742 |
| force_local | 0.570 | 0.710 | 0.514 | 0.750 |

**What normalized B tracks.** Normalized B is almost a function of the commanded actions alone.
- The model-free quantity `|(A - ym)/ys - A|` correlates with normalized B at 0.98 per step and 0.99 per
  visit on healthy robot 0. That is what normalized B would equal with a perfect inverse model.
- Normalized and raw B correlate at -0.08 per step and -0.52 per visit.
- Normalized and raw C correlate at 0.25 per step and 0.77 per visit.

**Rung 10's own numbers were not recomputed.** Its trained models and recorded episodes are not on this
machine: `rung10/results/` holds only specs, logs and summary JSON. The table above uses the Rung 11 refit
of the same model types on Rung 15 rollouts. It shows the direction of the effect, not Rung 10's numbers.

## Could the earlier conclusions be affected?
Yes, materially, for anything that relied on the sign or size of detector B, or of C.

- **Rung 15's "inverted signature" is an artifact of the missing un-normalization.** Rung 15 found that
  weak, damp and weak_slope lower B, and built its interpretation on that: the one-sided recurrence cannot
  fire, and "lower than peers" means body. With raw B, all three raise B, and payload lowers it slightly.
- **Rung 15's matched strengths would have been different.** The match was to |weak size| 0.0191 in
  normalized B. In raw B the anchor is 0.0751, and at the frozen strengths:
  - damp is about 4.0 times the anchor;
  - payload is 0.14 times;
  - the world changes are 0.31 to 0.48 times.

  So the frozen strengths are not matched in raw B. Rung 15's held-out NO-GO was measured with a detector
  that mostly reflects the action scale. That result stands as a fact about the detector as specified, but
  it is not evidence about the inverse-dynamics mismatch as intended.
- **This audit does not say Rung 15 would pass with raw B.** No recurrence, contrast, logistic or held-out
  run was redone, and the strengths would need retuning. Doing so would be a spec change and needs your
  decision.
- **Rung 10's H2 (A vs B) and the "inverted signature" in Rung 10** used the same normalized B and C. On
  these models, normalized B ranks weak and damp below healthy (AUC 0.36 and 0.41), while raw B ranks them
  above (0.875 and 0.982). Rung 10's B and C results, and any classifier using their signed z, could be
  affected. That was not recomputed here.
- **Rung 11's gates and the D0 gain** (Rungs 10 and 11) use the same pattern and are unaudited.
- **Rung 16** un-normalized its predictions and is not affected by this issue.

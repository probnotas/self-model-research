# Rung 11 deviations

*Simulation only (Brax MJX).* Every change from the brief or from `PREREG.md` is logged here with its
reason and whether it was made before or after any result was seen.

## 1. Policies retrained (logged before any Rung 11 result)
The brief says to reuse the Rung 10 policies if they were committed. They were not: the
`policy_params.pkl` files lived only on the Rung 10 pod's disk, and that pod was terminated. Phase 0
retrains one policy per body with Rung 10's own `train_policy` function and unchanged PPO settings
(`rung10/common.py`, `BODY[...]["ppo"]`, PPO seed 1). GPU non-determinism means the new policies will
not be bit-identical to Rung 10's; their final eval rewards are reported next to Rung 10's (Ant 1636.8,
humanoid 8610.8). This time the policy files are fetched and committed, so later phases and rungs can
reuse them.

## 2. D0 compares against the recent past, for the learned gate's WHEN (approved by the PI, 2026-12-02; before any Phase 1 to 4 result)
Rung 10's D0 scores each window against nominal calibration. Every Rung 11 lifetime reverses to nominal,
and there that D0 would go quiet, so a learned gate could never see a reversal. With the PI's approval,
the gate's D0 compares each 1 s window with the agent's own mean over [t - 40 s, t - 10 s], in units of
that difference's SD on nominal streams (`phase2_gates.py`). The classifier's features use the same
recent-past reference (Rung 10 used signed z against nominal over t_c + 3 to 8 s), and it decides among
four classes (payload, weak, push, delay) instead of Rung 10's five (no stiffness or damping changes
occur in Rung 11). The inverse model, actuator groups, 1 s windows, 1 s persistence and signals A, B, C
are Rung 10's.

## 3. Delay control defined as 1 control step for 1 s (before any Phase 1 to 4 result)
Phase 0's chosen rung was labelled "15 ms, 1 s". Ant's control step is 50 ms, so the code's
at-least-one-step rule made it 1 step (50 ms) on Ant and 1 step (15 ms) on the humanoid. At the PI's
request it is defined as exactly 1 control step held for 1 s on both bodies, which is what was measured:
Ant 38/44 (0.86), humanoid 43/49 (0.88), both at least 0.80, so delay is testable on both bodies.

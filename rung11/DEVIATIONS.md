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

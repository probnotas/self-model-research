#!/usr/bin/env bash
# After DEVIATIONS.md #3 (humanoid action-scaling fix): re-roll the humanoid only (its policy is reused),
# then Phases 2 and 3 for both bodies. Ant's rollouts and models are reused unchanged.
set -e
cd "$(dirname "$0")"
export OUT=${OUT:-/workspace/rung10_out}
t0=$(date +%s); RUNG10_BODIES=humanoid python phase1.py
echo "phase1-humanoid-rerun seconds $(( $(date +%s) - t0 )) device $(python -c 'import jax; print(jax.devices()[0])')" | tee -a "$OUT/gpu_time.log"
for p in 2 3; do
  t0=$(date +%s); python phase$p.py
  echo "phase$p-rerun seconds $(( $(date +%s) - t0 )) device $(python -c 'import jax; print(jax.devices()[0])')" | tee -a "$OUT/gpu_time.log"
done
echo "RUNG 10 rerun done. Fetch with ./pod.sh fetch"

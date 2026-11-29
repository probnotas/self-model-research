#!/usr/bin/env bash
# Phases 2 and 3 only (rollouts and models reused), after DEVIATIONS.md #4.
set -e
cd "$(dirname "$0")"
export OUT=${OUT:-/workspace/rung10_out}
for p in 2 3; do
  t0=$(date +%s); python phase$p.py
  echo "phase$p-rerun2 seconds $(( $(date +%s) - t0 )) device $(python -c 'import jax; print(jax.devices()[0])')" | tee -a "$OUT/gpu_time.log"
done
echo "RUNG 10 phases 2-3 done. Fetch with ./pod.sh fetch"

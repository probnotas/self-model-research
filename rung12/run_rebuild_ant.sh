#!/usr/bin/env bash
# Rebuild of Rung 12 for Ant only (Dec 2026): the original Ant gain model and fallback policy were lost with the
# pod. Same code, seeds and settings; then the Clip A recording. SIMULATION ONLY.
set -e
cd "$(dirname "$0")"
export OUT=${OUT:-/workspace/rung12_out}
export BODIES=ant
mkdir -p "$OUT"
for step in phase2_train phase2_calibrate phase3_test clip12 phase4_analysis; do
  t0=$(date +%s)
  if [ $step = phase4_analysis ]; then python $step.py || echo "phase4_analysis failed (non-fatal for the rebuild)"; else python $step.py; fi
  echo "$step seconds $(( $(date +%s) - t0 )) device $(python -c 'import jax; print(jax.devices()[0])')" | tee -a "$OUT/gpu_time.log"
done
echo "RUNG 12 ANT REBUILD done"

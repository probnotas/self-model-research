#!/usr/bin/env bash
# Rung 12 Phases 3 and 4: test runs (test seeds) and the pre-registered analysis. Needs calibration12.json with a
# passed gate (humanoid).
set -e
cd "$(dirname "$0")"
export OUT=${OUT:-/workspace/rung12_out}
test -f "$OUT/calibration12.json" || { echo "missing calibration12.json: run run_phase2.sh first"; exit 1; }
for step in phase3_test phase4_analysis; do
  t0=$(date +%s)
  python $step.py
  echo "$step seconds $(( $(date +%s) - t0 )) device $(python -c 'import jax; print(jax.devices()[0])')" | tee -a "$OUT/gpu_time.log"
done
echo "RUNG 12 done. Fetch with ./pod.sh fetch"

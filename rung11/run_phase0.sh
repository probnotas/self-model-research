#!/usr/bin/env bash
# Rung 11 Phase 0 on the GPU pod: retrain policies (Rung 10 settings) + calibrate push and delay.
set -e
cd "$(dirname "$0")"
export OUT=${OUT:-/workspace/rung11_out}
mkdir -p "$OUT"
t0=$(date +%s)
python phase0_calibrate.py
echo "phase0 seconds $(( $(date +%s) - t0 )) device $(python -c 'import jax; print(jax.devices()[0])')" | tee -a "$OUT/gpu_time.log"
echo "RUNG 11 phase 0 done. Fetch with ./pod.sh fetch"

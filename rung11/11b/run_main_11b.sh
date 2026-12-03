#!/usr/bin/env bash
# Rung 11b Phases 1b, 3b, 4b. Runs only after the calibrated sizes are committed to PREREG_11b.md.
# lifelong_11b.py exits with code 3 (and this script stops) if the full fine-tune baseline fails on dev.
set -e
cd "$(dirname "$0")"
export OUT=${OUT:-/workspace/rung11b_out}
test -f "$OUT/calibration_11b.json" || { echo "no calibration_11b.json in $OUT: run run_cal_11b.sh first"; exit 1; }
for p in data_11b lifelong_11b analysis_11b; do
  t0=$(date +%s)
  python $p.py
  echo "$p seconds $(( $(date +%s) - t0 )) device $(python -c 'import jax; print(jax.devices()[0])')" | tee -a "$OUT/gpu_time.log"
done
echo "RUNG 11b done. Fetch with ./pod.sh fetch"

#!/usr/bin/env bash
# Rung 12 Phase 2: detector models + fallback policy (training seeds), then calibration + adequacy gate
# (calibration seeds). Runs only after the "rung12 prereg" commit and the PI's approval. Exit 4 = gate failed.
set -e
cd "$(dirname "$0")"
export OUT=${OUT:-/workspace/rung12_out}
mkdir -p "$OUT"
for step in phase2_train phase2_calibrate; do
  t0=$(date +%s)
  python $step.py
  echo "$step seconds $(( $(date +%s) - t0 )) device $(python -c 'import jax; print(jax.devices()[0])')" | tee -a "$OUT/gpu_time.log"
done
echo "RUNG 12 PHASE 2 done. Fetch, record the calibrated values in PREREG_12.md Section 13, commit, then run run_phase34.sh"

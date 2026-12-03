#!/usr/bin/env bash
# Rung 11b Phase 0b (body-change size calibration, calibration seeds only). Runs after the "rung11b prereg" commit.
set -e
cd "$(dirname "$0")"
export OUT=${OUT:-/workspace/rung11b_out}
for b in ant humanoid; do mkdir -p "$OUT/$b"; cp ../results/$b/policy_params.pkl ../results/$b/jepa_code_s*.pkl "$OUT/$b/"; done   # Rung 11 policies and JEPA (committed)
t0=$(date +%s)
python cal_11b.py
echo "cal_11b seconds $(( $(date +%s) - t0 )) device $(python -c 'import jax; print(jax.devices()[0])')" | tee -a "$OUT/gpu_time.log"
echo "RUNG 11b calibration done. Fetch with ./pod.sh fetch, record sizes in PREREG_11b.md, commit, then run run_main_11b.sh"

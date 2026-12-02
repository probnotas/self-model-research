#!/usr/bin/env bash
# Rung 11 Phases 1-4 on the GPU pod (run only after the "rung11 prereg" commit). Wall-clock per phase is logged.
set -e
cd "$(dirname "$0")"
export OUT=${OUT:-/workspace/rung11_out}
mkdir -p "$OUT"
for b in ant humanoid; do mkdir -p "$OUT/$b"; cp results/$b/policy_params.pkl "$OUT/$b/"; done   # Phase 0 policies (committed)
cp results/phase0_calibration.json "$OUT/"
for p in phase1_data phase2_gates phase3_lifelong phase4_analysis; do
  t0=$(date +%s)
  python $p.py
  echo "$p seconds $(( $(date +%s) - t0 )) device $(python -c 'import jax; print(jax.devices()[0])')" | tee -a "$OUT/gpu_time.log"
done
echo "RUNG 11 phases 1-4 done. Fetch with ./pod.sh fetch"

#!/usr/bin/env bash
# Rung 10 on the GPU pod: Phase 1 (policies + rollouts), Phase 2 (existing detector), Phase 3 (A vs B vs C).
# One command per phase is also fine: python phase1.py / phase2.py / phase3.py. Wall-clock per phase is logged.
set -e
cd "$(dirname "$0")"
export OUT=${OUT:-/workspace/rung10_out}
mkdir -p "$OUT"
for p in 1 2 3; do
  t0=$(date +%s)
  python phase$p.py
  echo "phase$p seconds $(( $(date +%s) - t0 )) device $(python -c 'import jax; print(jax.devices()[0])')" | tee -a "$OUT/gpu_time.log"
done
echo "RUNG 10 phases 1-3 done. Fetch with ./pod.sh fetch"

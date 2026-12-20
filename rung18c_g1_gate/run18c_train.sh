#!/bin/bash
# Rung 18c step 0: training seeds only (choose H, k, P). SIMULATION ONLY.
set -e
cd "$(dirname "$0")"
export SCALE=${SCALE:-full} RES_NAME=results_run2
echo "=== train $(date -u)"; python g18c.py train
echo "RUNG18C TRAIN done"

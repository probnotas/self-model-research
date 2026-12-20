#!/bin/bash
# Rung 18d step 0: training seeds only (choose d, h at 1x). SIMULATION ONLY.
set -e
cd "$(dirname "$0")"
export SCALE=${SCALE:-full} RES_NAME=results_run2
echo "=== train $(date -u)"; python g18d.py train
echo "RUNG18D TRAIN done"

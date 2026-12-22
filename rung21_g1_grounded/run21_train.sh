#!/bin/bash
# Rung 21 train. SIMULATION ONLY. See PREREG.md.
set -e
cd "$(dirname "$0")"
export SCALE=${SCALE:-full} RES_NAME=results_run2
echo "=== train $(date -u)"; python g21.py train

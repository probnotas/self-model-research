#!/bin/bash
# Rung 22 test. SIMULATION ONLY. See PREREG.md.
set -e
cd "$(dirname "$0")"
export SCALE=${SCALE:-full} RES_NAME=results_run2
echo "=== test ($SCALE) $(date -u)"; python g22.py test

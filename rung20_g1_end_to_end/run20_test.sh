#!/bin/bash
# Rung 20 test. SIMULATION ONLY. See PREREG.md.
set -e
cd "$(dirname "$0")"
export SCALE=${SCALE:-full} RES_NAME=results_run2
echo "=== test $(date -u)"; python g20.py test

#!/bin/bash
# Rung 22 repro. SIMULATION ONLY. See PREREG.md.
set -e
cd "$(dirname "$0")"
export SCALE=${SCALE:-full} RES_NAME=results_run2
echo "=== repro ($SCALE) $(date -u)"; python g22.py repro

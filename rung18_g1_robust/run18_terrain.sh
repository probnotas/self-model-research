#!/bin/bash
# Rung 18 deviation (DEVIATION_TERRAIN.md): steps 3-4 run after the stop rule, at the user's request. SIMULATION ONLY.
set -e
cd "$(dirname "$0")"
export SCALE=full RES_NAME=results_run2
echo "=== step 3 mild terrain $(date -u)"; python g18.py terrain mild
echo "=== step 3 moderate terrain $(date -u)"; python g18.py terrain moderate
echo "=== step 4 combined $(date -u)"; python g18.py combined
python g18.py report
echo "RUNG18 TERRAIN done"

#!/bin/bash
# Rung 17: self-models, strength matching, tune split. Stops before held-out (needs user approval).
set -e
export SCALE=full
cd "$(dirname "$0")"
for p in detectors strengths tune; do
  echo "=== phase $p $(date -u)"
  python g1_17.py $p
done
echo "TUNE PHASES done"

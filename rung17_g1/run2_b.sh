#!/bin/bash
# Rung 17 run 2: held-out + one-foot follow-up, only after results_run2 strengths + logistic are committed.
set -e
export SCALE=full RES_NAME=results_run2
cd "$(dirname "$0")"
echo "=== phase heldout $(date -u)"; python g1_17.py heldout
echo "=== phase analyze $(date -u)"; python g1_17.py analyze
echo "=== phase onefoot $(date -u)"; python g1_17.py onefoot
echo "RUN2 HELDOUT+ONEFOOT done"

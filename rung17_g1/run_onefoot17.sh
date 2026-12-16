#!/bin/bash
# Rung 17 follow-up: one-foot slippery patch, frozen classifier, fresh seeds. SIMULATION ONLY.
set -e
export SCALE=full
cd "$(dirname "$0")"
echo "=== phase onefoot $(date -u)"; python g1_17.py onefoot
echo "ONEFOOT done"

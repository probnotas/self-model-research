#!/bin/bash
# Rung 17 on a fresh pod: train the G1 walking policy (skipped if params exist), then tune phases.
set -e
cd "$(dirname "$0")"
bash run_g1.sh
bash run_tune.sh

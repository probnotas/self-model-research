#!/bin/bash
# Rung 17 run 2 (new pod, retrained policy): train, self-models, strengths, tune -> results_run2. SIMULATION ONLY.
set -e
cd "$(dirname "$0")"
export RES_NAME=results_run2
bash run_all17.sh
cp /workspace/g1_out/g1_train.json results_run2/ || true
echo "RUN2 TUNE done"

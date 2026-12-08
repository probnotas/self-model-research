#!/usr/bin/env bash
# Phase 6 (gain inference, simulation only) on the pod. Downloads as Phase 4 (encoder 30.24 GB, 22M predictor).
# Needs sim_data/events (Phase 4, with manifest.json), sim_data/events_matched, and the Phase 4 measured-run
# reference results at $HERE/p4ref/ (uploaded separately: results/ is not pushed). EXTRA passes extra args.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${OUT:-/workspace/rj_out}/phase6${TAG:+_$TAG}
W=/workspace/rj
RJ=/workspace/robo_jepa
PY=/workspace/miniforge3/envs/robo_jepa/bin/python
export PYTHONPATH=$RJ ROBO_JEPA=$RJ TORCH_HOME=/workspace/cache/torch PYTHONNOUSERSITE=1
mkdir -p $OUT $W/models/wm-22m
stamp() { echo "[$(date -u +%H:%M:%S)] $*"; }
T0=$(date +%s)
[ -f $W/models/wm-22m/config.json ] || cp $RJ/configs/released/wm-22m/config.json $W/models/wm-22m/
ENC=$W/vjepa2_1_vitG_384.pt
[ "$(stat -c %s $ENC)" = 30238058912 ] || { echo "encoder missing or incomplete"; exit 1; }
stamp "phase 6 gain inference"
$PY $HERE/phase6_gain.py --models-dir $W/models --encoder $ENC --out-dir $OUT \
   --sets ${SETS:-matched=$HERE/sim_data/events_matched unmatched=$HERE/sim_data/events} \
   --phase4-npz $HERE/p4ref/phase1_22m_150k.npz --phase4-episodes $HERE/p4ref/phase1_22m_150k_episodes.json ${EXTRA:-}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "total seconds: $(( $(date +%s) - T0 ))"
stamp "DONE"

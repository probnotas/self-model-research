#!/usr/bin/env bash
# Phase 3b/3c on the pod: RoboJEPA 22M imagination error on 20 plain MuJoCo Menagerie Franka episodes (simulation).
# SIM=plain (3b, default), droidlike (3c) or events (4) picks the episode folder under sim_data/.
# INPUT=state_delta (default) or command (Phase 4) picks the action input of phase1_imagination.py.
# Same model, settings and windows as Phase 1 (phase1_imagination.py), with the holdout filter off.
# Downloads: encoder file (30.24 GB, as approved for Phase 1) and the 22M predictor (0.10 GB). No DROID download.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
SIM=${SIM:-plain}
INPUT=${INPUT:-state_delta}
OUT=${OUT:-/workspace/rj_out}/sim_$SIM
[ "$SIM" = events ] && OUT=${OUT}_$INPUT
W=/workspace/rj
RJ=/workspace/robo_jepa
PY=/workspace/miniforge3/envs/robo_jepa/bin/python
export PYTHONPATH=$RJ ROBO_JEPA=$RJ TORCH_HOME=/workspace/cache/torch PYTHONNOUSERSITE=1
mkdir -p $OUT $W/models/wm-22m
stamp() { echo "[$(date -u +%H:%M:%S)] $*"; }
T0=$(date +%s)
stamp "downloads"
[ -f $W/models/wm-22m/config.json ] || cp $RJ/configs/released/wm-22m/config.json $W/models/wm-22m/
PRED=$W/models/wm-22m/cooldown_22m_150k.pth.tar
PRED_URL=https://dl.fbaipublicfiles.com/robojepa/wm/wm-22m/cooldown_22m_150k.pth.tar
PRED_SIZE=$(curl -sSfLI $PRED_URL | awk 'tolower($1)=="content-length:"{v=$2} END{print v+0}')
if [ "$(stat -c %s $PRED 2>/dev/null || echo 0)" != "$PRED_SIZE" ]; then curl -sSfL -C - -o $PRED $PRED_URL; fi
ENC=$W/vjepa2_1_vitG_384.pt
if [ "$(stat -c %s $ENC 2>/dev/null || echo 0)" != 30238058912 ]; then
  curl -sSfL -C - -o $ENC https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitG_384.pt
fi
ls -l $ENC $PRED
echo "download seconds: $(( $(date +%s) - T0 ))"
stamp "sim baseline: imagination error on plain sim episodes"
$PY $HERE/phase1_imagination.py --size 22m --step 150 --models-dir $W/models --data $HERE/sim_data/$SIM \
   --encoder $ENC --out-dir $OUT --no-holdout-filter --input $INPUT
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "total seconds: $(( $(date +%s) - T0 ))"
stamp "DONE"

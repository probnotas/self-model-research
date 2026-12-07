#!/usr/bin/env bash
# Phase 5 (action-flip test) on the pod. Same downloads as Phase 1 (encoder 30.24 GB, 22M 150k predictor 0.10 GB,
# DROID REAL "setup room" holdout 13.9 GB: whole episodes are needed because windows run at stride 1).
# Needs the Phase 1 reference results at $HERE/phase1_ref.npz (uploaded separately: results/ is not pushed).
# Disk: about 70 GB (encoder 30, holdout raw + converted, conda env 9, saved features about 6).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${OUT:-/workspace/rj_out}
W=/workspace/rj
RJ=/workspace/robo_jepa
PY=/workspace/miniforge3/envs/robo_jepa/bin/python
export PYTHONPATH=$RJ ROBO_JEPA=$RJ TORCH_HOME=/workspace/cache/torch PYTHONNOUSERSITE=1
mkdir -p $OUT/phase5 $W/models/wm-22m
stamp() { echo "[$(date -u +%H:%M:%S)] $*"; }
T0=$(date +%s)
[ -f $HERE/phase1_ref.npz ] || { echo "missing $HERE/phase1_ref.npz (Phase 1 reference results)"; exit 1; }

stamp "downloads"
[ -f $W/models/wm-22m/config.json ] || cp $RJ/configs/released/wm-22m/config.json $W/models/wm-22m/
PRED=$W/models/wm-22m/cooldown_22m_150k.pth.tar
PRED_URL=https://dl.fbaipublicfiles.com/robojepa/wm/wm-22m/cooldown_22m_150k.pth.tar
PRED_SIZE=$(curl -sSfLI $PRED_URL | awk 'tolower($1)=="content-length:"{v=$2} END{print v+0}')
if [ "$(stat -c %s $PRED 2>/dev/null || echo 0)" != "$PRED_SIZE" ]; then
  curl -sSfL -C - -o $PRED $PRED_URL
fi
ENC=$W/vjepa2_1_vitG_384.pt
if [ "$(stat -c %s $ENC 2>/dev/null || echo 0)" != 30238058912 ]; then
  curl -sSfL -C - -o $ENC https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitG_384.pt
fi
stamp "holdout download"
$PY $HERE/fetch_holdout.py --index $HERE/data/droid_holdout_setup_room.json --dst $W/droid_raw/1.0.1
if [ ! -f $W/droid/dataset_index.csv ]; then
  stamp "convert"
  (cd $RJ && $PY scripts/data_processing/convert_droid.py --src $W/droid_raw/1.0.1 --dst $W/droid --workers 16)
fi
$PY $HERE/prep_index.py $W/droid
echo "download+convert seconds: $(( $(date +%s) - T0 ))"
df -h /workspace | tail -1

stamp "phase 5 action-flip test"
T2=$(date +%s)
$PY $HERE/phase5_action_flip.py --models-dir $W/models --data $W/droid --encoder $ENC --out-dir $OUT/phase5 \
   --phase1-npz $HERE/phase1_ref.npz
echo "phase5 seconds: $(( $(date +%s) - T2 ))"
rm -rf $OUT/phase5/feats5
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "total seconds: $(( $(date +%s) - T0 ))"
stamp "DONE"

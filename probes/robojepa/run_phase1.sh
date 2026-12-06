#!/usr/bin/env bash
# Phase 1 pipeline on the pod. Downloads: V-JEPA 2.1 ViT-G/384 encoder file (30.24 GB, approved by the user
# 2026-12-05), RoboJEPA 22M 150k (0.10 GB), DROID REAL "setup room" holdout (13.9 GB). Steps that are done are skipped.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${OUT:-/workspace/rj_out}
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
if [ "$(stat -c %s $PRED 2>/dev/null || echo 0)" != "$PRED_SIZE" ]; then
  curl -sSfL -C - -o $PRED $PRED_URL
fi
ENC=$W/vjepa2_1_vitG_384.pt
if [ "$(stat -c %s $ENC 2>/dev/null || echo 0)" != 30238058912 ]; then
  curl -sSfL -C - -o $ENC https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitG_384.pt
fi
ls -l $ENC $W/models/wm-22m/
stamp "holdout download"
$PY $HERE/fetch_holdout.py --index $HERE/data/droid_holdout_setup_room.json --dst $W/droid_raw/1.0.1
if [ ! -f $W/droid/dataset_index.csv ]; then
  stamp "convert"
  (cd $RJ && $PY scripts/data_processing/convert_droid.py --src $W/droid_raw/1.0.1 --dst $W/droid --workers 16)
fi
cp $W/droid/dropped_episodes.tsv $OUT/ 2>/dev/null || true
$PY $HERE/prep_index.py $W/droid
echo "download+convert seconds: $(( $(date +%s) - T0 ))"

stamp "official eval (sanity check, 256 clips, 22M 150k)"
T1=$(date +%s)
(cd $RJ && $PY scripts/evals/eval_droid_holdout.py --size 22m --steps 150 --models-dir $W/models --data $W/droid \
   --encoder $ENC --out-dir $OUT/official --n-clips 256)
echo "official eval seconds: $(( $(date +%s) - T1 ))"

stamp "phase 1 imagination error over whole episodes"
T2=$(date +%s)
$PY $HERE/phase1_imagination.py --size 22m --step 150 --models-dir $W/models --data $W/droid --encoder $ENC \
   --out-dir $OUT
echo "phase1 seconds: $(( $(date +%s) - T2 ))"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "total seconds: $(( $(date +%s) - T0 ))"
stamp "DONE"

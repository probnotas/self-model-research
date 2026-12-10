#!/usr/bin/env bash
# Phase 7 (lifelong learning on RoboJEPA 22M; real DROID + Stanford HYDRA) on the pod. TAG selects the part:
#   TAG=a  downloads, conversion, feature cache, prep (sanity checks, gate, timing, N), lr search, lr choice
#   TAG=b  final seeds + test evaluation; refuses to run unless p7ref/p7_choices.json (committed) was pushed
# Downloads: encoder 30.24 GB and 22M predictor (as Phase 1, approved 2026-12-05), DROID setup-room holdout
# 13.9 GB (Phase 1), DROID replay 14.95 GB + val 3.73 GB (data/droid_p7_*.json), HYDRA about 3.2 GB (LeRobot copy).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${OUT:-/workspace/rj_out}/phase7
W=/workspace/rj
RJ=/workspace/robo_jepa
CACHE=/workspace/p7cache
PY=/workspace/miniforge3/envs/robo_jepa/bin/python
export PYTHONPATH=$RJ ROBO_JEPA=$RJ TORCH_HOME=/workspace/cache/torch PYTHONNOUSERSITE=1
mkdir -p $OUT $W/models/wm-22m $CACHE
stamp() { echo "[$(date -u +%H:%M:%S)] $*"; }
T0=$(date +%s)
ENC=$W/vjepa2_1_vitG_384.pt
L7="$PY $HERE/p7_lifelong.py --cache $CACHE --out $OUT --models-dir $W/models --encoder $ENC \
    --phase1-npz $HERE/p7ref/phase1_22m_150k.npz --splits $HERE/data/hydra_p7_splits.json \
    --choices $HERE/p7ref/p7_choices.json"

if [ "${TAG:-}" = a ]; then
  stamp "downloads (model, encoder)"
  [ -f $W/models/wm-22m/config.json ] || cp $RJ/configs/released/wm-22m/config.json $W/models/wm-22m/
  PRED=$W/models/wm-22m/cooldown_22m_150k.pth.tar
  PRED_URL=https://dl.fbaipublicfiles.com/robojepa/wm/wm-22m/cooldown_22m_150k.pth.tar
  PRED_SIZE=$(curl -sSfLI $PRED_URL | awk 'tolower($1)=="content-length:"{v=$2} END{print v+0}')
  [ "$(stat -c %s $PRED 2>/dev/null || echo 0)" = "$PRED_SIZE" ] || curl -sSfL -C - -o $PRED $PRED_URL
  [ "$(stat -c %s $ENC 2>/dev/null || echo 0)" = 30238058912 ] || \
    curl -sSfL -C - -o $ENC https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitG_384.pt &
  ENC_PID=$!

  stamp "DROID: holdout, replay, val (download + official converter)"
  for set in holdout replay val; do
    case $set in
      holdout) IDX=$HERE/data/droid_holdout_setup_room.json; RAW=$W/droid_raw/1.0.1; DST=$W/droid ;;
      replay)  IDX=$HERE/data/droid_p7_replay.json; RAW=$W/p7raw_replay; DST=$W/droid_p7_replay ;;
      val)     IDX=$HERE/data/droid_p7_val.json; RAW=$W/p7raw_val; DST=$W/droid_p7_val ;;
    esac
    $PY $HERE/fetch_holdout.py --index $IDX --dst $RAW
    if [ ! -f $DST/dataset_index.csv ]; then
      (cd $RJ && $PY scripts/data_processing/convert_droid.py --src $RAW --dst $DST --workers 16)
    fi
    [ $set = holdout ] && $PY $HERE/prep_index.py $DST
    cp $DST/dropped_episodes.tsv $OUT/dropped_$set.tsv 2>/dev/null || true
  done

  stamp "HYDRA: download (LeRobot copy) + convert"
  HS=/workspace/hydra_src; HD=/workspace/hydra
  $PY -c "import pyarrow" 2>/dev/null || $PY -m pip install -q pyarrow
  B=https://huggingface.co/datasets/lerobot/stanford_hydra_dataset/resolve/main
  for f in meta/info.json meta/episodes/chunk-000/file-000.parquet data/chunk-000/file-000.parquet \
           videos/observation.images.image/chunk-000/file-00{0,1,2,3}.mp4 \
           videos/observation.images.wrist_image/chunk-000/file-00{0,1,2}.mp4; do
    mkdir -p $HS/$(dirname $f); [ -s $HS/$f ] || curl -sSfL -o $HS/$f $B/$f
  done
  du -sh $HS
  [ -f $HD/dataset_index.csv ] || $PY $HERE/p7_convert_hydra.py --src $HS --dst $HD
  du -sh $HD

  wait $ENC_PID
  [ "$(stat -c %s $ENC)" = 30238058912 ] || { echo "encoder incomplete"; exit 1; }
  stamp "feature cache (encoder runs once per frame)"
  C="$PY $HERE/p7_cache.py --models-dir $W/models --encoder $ENC --out $CACHE"
  $C --name droid_test --data $W/droid
  $C --name droid_replay --data $W/droid_p7_replay --no-holdout-filter
  $C --name droid_val --data $W/droid_p7_val --no-holdout-filter
  $C --name hydra --data $HD --raw-fps 1.25 --no-holdout-filter --check-video
  du -sh $CACHE/*
  stamp "prep: sanity checks, gate, timing, N"
  [ -f $OUT/p7_plan.json ] && echo "prep already done (p7_plan.json present), skipping" || $L7 prep
  stamp "lr search (validation only)"
  $L7 search
  $L7 choose --choices $OUT/p7_choices_proposed.json   # proposal only: part b reads the committed copy in p7ref/
  echo "part a seconds: $(( $(date +%s) - T0 ))"
  stamp "PART A done"
elif [ "${TAG:-}" = b ]; then
  [ -f $HERE/p7ref/p7_choices.json ] || { echo "no committed choices file pushed; refusing"; exit 1; }
  stamp "final seeds + test evaluation"
  $L7 final
  echo "part b seconds: $(( $(date +%s) - T0 ))"
  stamp "PART B done"
else
  echo "set TAG=a or TAG=b"; exit 1
fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

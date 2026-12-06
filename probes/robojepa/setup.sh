#!/usr/bin/env bash
# Pinned robo_jepa clone + the authors' conda env (environment.yml via their scripts/setup_env.sh), all on /workspace.
set -euo pipefail
RJ=/workspace/robo_jepa
SHA=f93106f5f4a451fd526d51778aa8ab7c852eb824   # facebookresearch/robo_jepa HEAD on 2026-12-04
export SCRATCH=/workspace CONDA_ROOT=/workspace/miniforge3 ENV_PREFIX=/workspace/miniforge3/envs/robo_jepa CACHE=/workspace/cache
command -v ffprobe >/dev/null || { apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq ffmpeg >/dev/null; }
ffmpeg -hide_banner -bsfs | grep -q setts || { echo "ffmpeg lacks the setts filter (needs >= 4.4)"; exit 1; }
[ -d $RJ/.git ] || git clone -q https://github.com/facebookresearch/robo_jepa.git $RJ
(cd $RJ && git fetch -q origin && git checkout -q $SHA && echo "robo_jepa at $(git rev-parse --short HEAD)")
if [ -x $ENV_PREFIX/bin/python ] && $ENV_PREFIX/bin/python -c "import torch, xformers, decord, h5py" 2>/dev/null; then
  echo "env already present: $ENV_PREFIX"
else
  (cd $RJ && bash scripts/setup_env.sh)
fi
$ENV_PREFIX/bin/python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU VISIBLE')"

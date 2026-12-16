#!/bin/bash
# Rung 17 held-out (only after strengths.json + logistic.json are committed), analysis, then the demo clip.
set -e
export SCALE=full
cd "$(dirname "$0")"
echo "=== phase heldout $(date -u)"; python g1_17.py heldout
echo "=== phase analyze $(date -u)"; python g1_17.py analyze
echo "HELDOUT done"
echo "=== clip $(date -u)"; MUJOCO_GL=egl python clip17.py 2>&1 | grep -v "eglGetCurrentContext\|Exception ignored\|^Traceback\|^  File\|^    " || true
echo "CLIP step finished"

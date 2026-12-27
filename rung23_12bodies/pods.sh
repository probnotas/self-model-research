#!/usr/bin/env bash
# Rung 23: drive the training pods over SSH. pods.env (git-ignored) has one line per pod: NAME HOST PORT
#   ./pods.sh NAME push | setup | train ROBOT... | log | sh CMD | get
set -euo pipefail
cd "$(dirname "$0")"
read -r _ H P < <(grep "^$1 " pods.env); shift
KEY="$HOME/.ssh/id_ed25519"
SSH=(ssh -i "$KEY" -p "$P" -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 -o ConnectTimeout=15 "root@$H")
c=$1; shift
case "$c" in
  push) (cd .. && COPYFILE_DISABLE=1 tar czf - --no-xattrs --exclude=pod.env --exclude=pods.env --exclude=out --exclude=results --exclude=__pycache__ rung11/setup.sh rung11/requirements-pod.txt rung17_g1/setup_g1.sh rung17_g1/requirements-g1.txt rung23_12bodies ${EXTRA:-}) \
        | "${SSH[@]}" "mkdir -p /workspace/smr && tar xzf - --no-same-owner -C /workspace/smr && echo pushed" ;;
  setup) "${SSH[@]}" "(cd /workspace/smr/rung17_g1; setsid nohup bash setup_g1.sh) > /workspace/setup.log 2>&1 < /dev/null & echo started" ;;
  train) "${SSH[@]}" "mkdir -p /workspace/r23_out; (cd /workspace/smr/rung23_12bodies; for r in $*; do setsid nohup python -u train_legs23.py \$r; done; echo ALLDONE) > /workspace/train.log 2>&1 < /dev/null & echo started" ;;
  cpu) "${SSH[@]}" "(cd /workspace/smr/rung23_12bodies; export XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 POL23=/workspace/pol OUT23=/workspace/r23_out WORKERS=${WORKERS:-8} FAST23=${FAST23:-0} ALLOW_TEST23=${ALLOW_TEST23:-0}; setsid nohup bash -c '$1') > /workspace/$2.log 2>&1 < /dev/null & echo started" ;;
  log) "${SSH[@]}" "grep -hv -i 'warn\|warp' /workspace/setup.log | tail -n 1 | tail -c 200; echo; grep -hv -i 'warn\|warp' /workspace/train.log 2>/dev/null | tail -n ${1:-4}; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader" ;;
  sh) "${SSH[@]}" "$*" ;;
  get) mkdir -p out; "${SSH[@]}" "cd /workspace/r23_out && tar cf - r23_*.pkl r23_*.json" | tar xf - -C out; ls -la out ;;
esac

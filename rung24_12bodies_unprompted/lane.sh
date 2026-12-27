#!/usr/bin/env bash
# ./lane.sh LOG "steps" bodies...   one lane: each step for each body, 3 workers, Mac kept awake only while it runs
cd "$(dirname "$0")"; L=$1; S=$2; shift 2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 JAX_PLATFORMS=cpu XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" WORKERS=${WORKERS:-3}
{ for b in "$@"; do for s in $S; do ../.venv/bin/python run24.py $s $b 2>&1 | grep -v -i "warp\|resource_tracker" || true; done; done; echo LANEDONE; } >> logs/$L.log 2>&1

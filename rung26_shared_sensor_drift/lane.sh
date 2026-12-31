#!/usr/bin/env bash
# (a step whose output exists is skipped, so an interrupted lane can be restarted)  ./lane.sh LOG "steps" bodies...   each step for each body; the Mac is kept awake only while it runs
cd "$(dirname "$0")"; L=$1; S=$2; shift 2; . ./env.sh; export WORKERS=${WORKERS:-3}; export PYTHONUNBUFFERED=1
{ for b in "$@"; do for s in $S; do case $s in normal) f=out/fp_$b.pkl;; *) f=results/${s}_$b.json;; esac; [ -e $f ] && { echo "  [$b $s: already done]"; continue; }; caffeinate -i ../.venv/bin/python run26.py $s $b 2>&1 | grep -v -i "warp\|resource_tracker" || true; done; done; echo LANEDONE; } >> logs/$L.log 2>&1

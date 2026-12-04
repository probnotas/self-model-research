#!/usr/bin/env bash
# Drive the RunPod GPU pod over SSH from your own computer (macOS / Linux / WSL).
#
#   ./pod.sh check            connection + GPU
#   ./pod.sh push             copy rung10/, rung11/ and rung12/ code to /workspace/smr on the pod
#   ./pod.sh setup            install the pinned packages (after every pod start)
#   ./pod.sh run [script]     start a pipeline in the background (default run_phase2.sh)
#   ./pod.sh status           is it still running? + last lines of the log
#   ./pod.sh log [n]          last n log lines (default 40)
#   ./pod.sh fetch            copy results (json, logs) and figs/ back into this folder
#   ./pod.sh sh 'command'     run any command on the pod
#
# Reads pod.env (see pod.env.example). Rung 12: run_phase2.sh (fallback, detector calibration, gate) only after
# the "rung12 prereg" commit and the PI's approval; run_phase34.sh (test + analysis) after the calibration is committed.
set -euo pipefail
cd "$(dirname "$0")"
[ -f pod.env ] || { echo "missing pod.env: copy pod.env.example and fill it in"; exit 1; }
# shellcheck disable=SC1091
source pod.env
KEY="${SSH_KEY/#\~/$HOME}"
REMOTE=/workspace/smr/rung12
OUT=/workspace/rung12_out
LOG=/workspace/rung12_run.log
PID=/workspace/rung12_run.pid
# alive = pid file exists and the process is in any state but Z (containers often don't reap zombies)
ALIVE="[ -f $PID ] && st=\$(awk '/^State:/{print \$2}' /proc/\$(cat $PID)/status 2>/dev/null) && [ -n \"\$st\" ] && [ \"\$st\" != Z ]"
SSH=(ssh -i "$KEY" -p "$POD_PORT" -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 "$POD_USER@$POD_HOST")

cmd="${1:-}"; shift || true
case "$cmd" in
  check)
    "${SSH[@]}" 'echo "connected to $(hostname)"; nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader; df -h /workspace | tail -1; ls '"$OUT"' '"$OUT"'/* 2>/dev/null | head -20 || echo "(no outputs yet)"' ;;
  push)
    # rung11 imports rung10's code, so both folders go up, side by side
    (cd ../.. && COPYFILE_DISABLE=1 tar czf - --no-xattrs --exclude=pod.env --exclude=rung10/results --exclude=results_smoke --exclude=figs_smoke --exclude=rung11/11b/results --exclude=rung12/results --exclude=__pycache__ --exclude='*.zip' rung10 rung11 rung12) \
      | "${SSH[@]}" "mkdir -p /workspace/smr && tar xzf - -C /workspace/smr && echo pushed rung10, rung11 and rung12 to /workspace/smr" ;;
  setup)
    "${SSH[@]}" "cd /workspace/smr/rung11 && bash setup.sh" ;;
  run)
    script="${1:-run_phase2.sh}"
    "${SSH[@]}" "cd $REMOTE && if $ALIVE; then echo 'a pipeline is already running'; exit 1; fi; \
      echo \"=== $script \$(date -u)\" >> $LOG; OUT=$OUT nohup bash $script >> $LOG 2>&1 < /dev/null & echo \$! > $PID; echo started $script, log $LOG" ;;
  status)
    "${SSH[@]}" "if $ALIVE; then echo RUNNING; else echo 'NOT RUNNING (finished or crashed: read the log)'; fi; echo ---; tail -n 15 $LOG 2>/dev/null" ;;
  log)
    "${SSH[@]}" "tail -n ${1:-40} $LOG" ;;
  fetch)
    mkdir -p results figs
    "${SSH[@]}" "cd $OUT && tar czf - --ignore-failed-read *.json */*.json */test_traces.npz */bank.npz *.log 2>/dev/null" | tar xzf - -C results
    "${SSH[@]}" "cd $REMOTE && tar czf - --ignore-failed-read figs 2>/dev/null" | tar xzf - -C .
    "${SSH[@]}" "cat $LOG" > results/run_main.log
    echo "fetched into $(pwd)/results and $(pwd)/figs:"; find results figs -type f | sort ;;
  sh)
    "${SSH[@]}" "$*" ;;
  *)
    sed -n '2,13p' "$0"; exit 1 ;;
esac

#!/usr/bin/env bash
# Drive the RunPod GPU pod for the RoboJEPA probe over SSH (adapted from rung12/pod.sh).
#
#   ./pod.sh check            connection, GPU, disk
#   ./pod.sh push             copy probes/robojepa to /workspace/smr/probes/robojepa
#   ./pod.sh setup            pinned robo_jepa clone + its conda env (env lives on /workspace, survives restarts)
#   ./pod.sh run [script]     start a pipeline in the background (default run_phase1.sh)
#   ./pod.sh status           running or not, plus log tail
#   ./pod.sh log [n]          last n log lines (default 40)
#   ./pod.sh fetch            copy results (json, npz, logs) back into results/
#   ./pod.sh sh 'command'     run any command on the pod
set -euo pipefail
cd "$(dirname "$0")"
[ -f pod.env ] || { echo "missing pod.env: copy pod.env.example and fill it in"; exit 1; }
# shellcheck disable=SC1091
source pod.env
KEY="${SSH_KEY/#\~/$HOME}"
REMOTE=/workspace/smr/probes/robojepa
OUT=/workspace/rj_out
LOG=/workspace/rj_run.log
PID=/workspace/rj_run.pid
ALIVE="[ -f $PID ] && st=\$(awk '/^State:/{print \$2}' /proc/\$(cat $PID)/status 2>/dev/null) && [ -n \"\$st\" ] && [ \"\$st\" != Z ]"
SSH=(ssh -i "$KEY" -p "$POD_PORT" -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 "$POD_USER@$POD_HOST")

cmd="${1:-}"; shift || true
case "$cmd" in
  check)
    "${SSH[@]}" 'echo "connected to $(hostname)"; nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader; df -h /workspace | tail -1; ls '"$OUT"' 2>/dev/null | head -20 || echo "(no outputs yet)"' ;;
  push)
    COPYFILE_DISABLE=1 tar czf - --no-xattrs --exclude=pod.env --exclude=results --exclude=figs --exclude=__pycache__ ${NO_SIM:+--exclude=sim_data} . \
      | "${SSH[@]}" "mkdir -p $REMOTE && tar xzf - --no-same-owner -C $REMOTE && echo pushed to $REMOTE" ;;
  setup)
    "${SSH[@]}" "cd $REMOTE && bash setup.sh" ;;
  run)
    script="${1:-run_phase1.sh}"
    "${SSH[@]}" "cd $REMOTE && if $ALIVE; then echo 'a pipeline is already running'; exit 1; fi; \
      echo \"=== $script \$(date -u)\" >> $LOG; SIM=${SIM:-} INPUT=${INPUT:-} TAG=${TAG:-} SETS=\"${SETS:-}\" OUT=$OUT nohup bash $script >> $LOG 2>&1 < /dev/null & echo \$! > $PID; echo started $script, log $LOG" ;;
  status)
    "${SSH[@]}" "if $ALIVE; then echo RUNNING; else echo 'NOT RUNNING (finished or crashed: read the log)'; fi; echo ---; tail -n 15 $LOG 2>/dev/null" ;;
  log)
    "${SSH[@]}" "tail -n ${1:-40} $LOG" ;;
  fetch)
    mkdir -p results
    "${SSH[@]}" "cd $OUT && tar czf - --ignore-failed-read \$(find . -name '*.json' -o -name '*.npz' -o -name '*.log' -o -name '*.tsv' -o -name '*.csv' | grep -v /feats/) 2>/dev/null" | tar xzf - -C results
    "${SSH[@]}" "cat $LOG" > results/run_main.log
    echo "fetched into $(pwd)/results:"; find results -type f | sort ;;
  sh)
    "${SSH[@]}" "$*" ;;
  *)
    sed -n '2,12p' "$0"; exit 1 ;;
esac

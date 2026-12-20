#!/usr/bin/env bash
# Rung 18 (G1 robustness): drive the RunPod pod over SSH. Same commands as rung12/pod.sh: check, push, setup, run [script],
# status, log [n], fetch, sh. Reads pod.env. SIMULATION ONLY.
set -euo pipefail
cd "$(dirname "$0")"
[ -f pod.env ] || { echo "missing pod.env: copy pod.env.example and fill it in"; exit 1; }
# shellcheck disable=SC1091
source pod.env
KEY="${SSH_KEY/#\~/$HOME}"
REMOTE=/workspace/smr/rung18_g1_robust
OUT=/workspace/g1_out
LOG=/workspace/g1_run.log
PID=/workspace/g1_run.pid
# alive = pid file exists and the process is in any state but Z (containers often don't reap zombies)
ALIVE="[ -f $PID ] && st=\$(awk '/^State:/{print \$2}' /proc/\$(cat $PID)/status 2>/dev/null) && [ -n \"\$st\" ] && [ \"\$st\" != Z ]"
SSH=(ssh -i "$KEY" -p "$POD_PORT" -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 "$POD_USER@$POD_HOST")

cmd="${1:-}"; shift || true
case "$cmd" in
  check)
    "${SSH[@]}" 'echo "connected to $(hostname)"; nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader; df -h /workspace | tail -1; ls '"$OUT"' '"$OUT"'/* 2>/dev/null | head -20 || echo "(no outputs yet)"' ;;
  push)
    # rung11 imports rung10's code, so both folders go up, side by side
    (cd .. && COPYFILE_DISABLE=1 tar czf - --no-xattrs --exclude=pod.env --exclude=rung10/results --exclude=results_smoke --exclude=figs_smoke --exclude=rung11/11b/results --exclude=rung12/results --exclude=__pycache__ --exclude='*.zip' rung10 rung11 rung16 rung17_g1 rung18_g1_robust) \
      | "${SSH[@]}" "mkdir -p /workspace/smr && tar xzf - --no-same-owner -C /workspace/smr && echo pushed rung11, rung16, rung17_g1, rung18_g1_robust" ;;
  setup)
    "${SSH[@]}" "cd /workspace/smr/rung17_g1 && bash setup_g1.sh" ;;
  run)
    script="${1:-run_g1.sh}"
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

#!/usr/bin/env bash
# Rung 23: copy everything worth keeping from one pod and check it file by file.  ./backup.sh NAME
set -euo pipefail; cd "$(dirname "$0")"; D="$HOME/Downloads/brax_ant/g1_models_backup/rung23/$1"; mkdir -p "$D" logs
read -r _ H P < <(grep "^$1 " pods.env); S=(ssh -i "$HOME/.ssh/id_ed25519" -p "$P" "root@$H")
"${S[@]}" "mkdir -p /workspace/r23_out/logs /workspace/r23_out/results; cp /workspace/*.log /workspace/r23_out/logs/; cp /workspace/smr/rung23_12bodies/results/*.json /workspace/r23_out/results/; cd /workspace/r23_out; rm -f md5.txt; find . -type f ! -name md5.txt -exec md5sum {} + > /tmp/m; mv /tmp/m md5.txt"
"${S[@]}" "cd /workspace/r23_out && tar czf - ." | tar xzf - -C "$D"
ok=0; bad=0; while read -r m f; do if [ "$(md5 -q "$D/$f")" = "$m" ]; then ok=$((ok+1)); else bad=$((bad+1)); echo "BAD $f"; fi; done < "$D/md5.txt"
echo "$1: $ok files match, $bad do not"; du -sh "$D"
for f in "$D"/logs/*.log; do grep -av -i 'warp' "$f" | tr -d '\000' > "logs/$1_$(basename "$f")"; done

#!/usr/bin/env bash
# Rung 23: bring one kind of file home from the pod that owns each body.  ./collect.sh train|test
set -euo pipefail; cd "$(dirname "$0")"; mkdir -p out results
while read -r p bs; do
  read -r _ H P < <(grep "^$p " pods.env); S=(-i "$HOME/.ssh/id_ed25519"); O=(); R=()
  for b in $bs; do
    if [ "$1" = train ]; then O+=("r23_model_$b.pkl" "rows_fit_$b.pkl" "rows_dev_$b.pkl"); R+=("train_$b.json" "dev_$b.json"); else O+=("rows_test_$b.pkl"); R+=("test_$b.json"); fi
  done
  ssh "${S[@]}" -p "$P" "root@$H" "cd /workspace/r23_out && md5sum ${O[*]}" < /dev/null > "out/md5_$1_$p"
  ssh "${S[@]}" -p "$P" "root@$H" "cd /workspace/r23_out && tar czf - ${O[*]}" < /dev/null | tar xzf - -C out
  ssh "${S[@]}" -p "$P" "root@$H" "cd /workspace/smr/rung23_12bodies/results && tar czf - ${R[*]}" < /dev/null | tar xzf - -C results
  while read -r m f; do [ "$(md5 -q "out/$f")" = "$m" ] && echo "ok $f" || echo "MISMATCH $f"; done < "out/md5_$1_$p"
done < out/owners

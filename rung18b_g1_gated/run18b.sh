#!/bin/bash
# Rung 18b (PREREG.md): train on training seeds, step 1 gate check with its stop rule, step 2 flat, step 3
# exploratory combined. SIMULATION ONLY.
set -e
cd "$(dirname "$0")"
export SCALE=${SCALE:-full} RES_NAME=results_run2
R=$([ "$SCALE" = full ] && echo results || echo results_smoke)
echo "=== train $(date -u)"; python g18b.py train
echo "=== step 1 detector check $(date -u)"; python g18b.py detcheck
P=$(python -c "import json;print(json.load(open('$R/detcheck.json'))['realistic']['pass_rate'])")
if python -c "import sys;sys.exit(0 if $P > 0.30 else 1)"; then
  echo "STOP RULE: gate passes $P > 0.30 of normal walks at 1x noise; stopping after step 1"
  python g18b.py report; echo "RUNG18B done (stopped after step 1)"; exit 0
fi
echo "=== step 2 flat, all noise levels, both windows $(date -u)"; python g18b.py flat
echo "=== step 3 exploratory: mild terrain + 1x noise $(date -u)"; python g18b.py combined
python g18b.py report
echo "RUNG18B done"

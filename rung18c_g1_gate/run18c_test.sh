#!/bin/bash
# Rung 18c steps 2-4 with the pre-registered stop rule (PREREG.md). Run only after PREREG.md (with H, k, P) is
# committed. SIMULATION ONLY.
set -e
cd "$(dirname "$0")"
export SCALE=${SCALE:-full} RES_NAME=results_run2
R=$([ "$SCALE" = full ] && echo results || echo results_smoke)
echo "=== step 2 gate-only check, 1x $(date -u)"; python g18c.py gatecheck
STOP=$(python -c "import json;g=json.load(open('$R/gatecheck.json'));print(int(g['normal_pass']>0.30 or g['body_detection']<0.50))")
if [ "$STOP" = 1 ]; then
  echo "STOP RULE: normal-walk pass-through > 30% or body-change detection < 50% at 1x; stopping after step 2"
  python g18c.py report; echo "RUNG18C done (stopped after step 2)"; exit 0
fi
echo "=== step 3 flat, all noise levels $(date -u)"; python g18c.py flat
echo "=== step 4 exploratory: mild terrain + 1x $(date -u)"; python g18c.py combined
python g18c.py report
echo "RUNG18C done"

#!/bin/bash
# Rung 18d steps 2-3 with the pre-registered stop rule (PREREG.md). Run only after PREREG.md (with d, h) is
# committed. SIMULATION ONLY.
set -e
cd "$(dirname "$0")"
export SCALE=${SCALE:-full} RES_NAME=results_run2
R=$([ "$SCALE" = full ] && echo results || echo results_smoke)
echo "=== step 2 gate-only check, 1x $(date -u)"; python g18d.py gatecheck
STOP=$(python -c "import json;g=json.load(open('$R/gatecheck.json'));print(int(g['normal_triggered']>0.30 or g['body_detection']<0.50))")
if [ "$STOP" = 1 ]; then
  echo "STOP RULE: normal-walk triggering > 30% or sudden + gradual body detection < 50% at 1x; stopping after step 2"
  python g18d.py report; echo "RUNG18D done (stopped after step 2)"; exit 0
fi
echo "=== step 3 flat: 1x, then exploratory 0x, 0.5x, 2x $(date -u)"; python g18d.py flat
echo "=== exploratory: mild terrain + 1x $(date -u)"; python g18d.py combined
python g18d.py report
echo "RUNG18D done"

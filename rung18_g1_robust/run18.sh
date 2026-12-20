#!/bin/bash
# Rung 18: steps 1-4 with the pre-registered stop rules (PREREG.md). SIMULATION ONLY.
set -e
cd "$(dirname "$0")"
export SCALE=${SCALE:-full} RES_NAME=results_run2
R=$([ "$SCALE" = full ] && echo results || echo results_smoke)
val() { python -c "import json;print(json.load(open('$R/$1'))$2)"; }
echo "=== step 1 sanity $(date -u)"; python g18.py sanity
MILD=$(val sanity.json "['mild']['fall_rate']")
echo "=== step 2 flat + noise $(date -u)"; python g18.py flat
REAL=$(val summary_flat_realistic.json "['accuracy']")
if python -c "import sys;sys.exit(0 if $REAL < 0.75 else 1)"; then
  echo "STOP RULE: realistic-noise accuracy $REAL < 0.75; stopping after step 2, running the classifier refit follow-up"
  echo "=== follow-up refit $(date -u)"; python g18.py refit
  python g18.py report; echo "RUNG18 done (stopped after step 2)"; exit 0
fi
if python -c "import sys;sys.exit(0 if $MILD > 0.20 else 1)"; then
  echo "STOP RULE: mild-terrain fall rate $MILD > 0.20; no terrain or combined steps"
  python g18.py report; echo "RUNG18 done (noise only)"; exit 0
fi
echo "=== step 3 mild terrain $(date -u)"; python g18.py terrain mild
echo "=== step 3 moderate terrain $(date -u)"; python g18.py terrain moderate
echo "=== step 4 combined $(date -u)"; python g18.py combined
python g18.py report
echo "RUNG18 done"

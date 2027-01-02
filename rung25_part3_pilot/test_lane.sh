#!/usr/bin/env bash
# the test, G1 then Franka; refuses if any frozen file changed since the prereg; finished episodes are kept, so it can be restarted
cd "$(dirname "$0")/.."; md5 -r $(cut -d' ' -f2 rung25_part3_pilot/results/frozen_md5.txt) | diff - rung25_part3_pilot/results/frozen_md5.txt || exit 1
cd rung25_part3_pilot; . ./env.sh; unset SET3 METHODS; export ALLOW_TEST3=1 PYTHONPATH=$PWD PYTHONUNBUFFERED=1 WORKERS=${WORKERS:-3}
for b in g1 panda; do for l in moderate grounded; do caffeinate -i ../.venv/bin/python run3.py test $l $b >> logs/test_${l}_$b.log 2>&1; done; done; echo LANEDONE >> logs/test_lane.log

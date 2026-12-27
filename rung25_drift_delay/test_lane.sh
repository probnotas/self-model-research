#!/usr/bin/env bash
# the test, once per body; refuses if any frozen file changed since the prereg
cd "$(dirname "$0")/.."; md5 -r $(cut -d' ' -f2 rung25_drift_delay/results/frozen_md5.txt) | diff - rung25_drift_delay/results/frozen_md5.txt || exit 1
export ALLOW_TEST25=1; exec caffeinate -is rung25_drift_delay/lane.sh "$1" test "${@:2}"

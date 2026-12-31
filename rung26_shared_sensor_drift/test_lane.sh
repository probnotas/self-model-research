#!/usr/bin/env bash
# the test, once per body; refuses if any frozen file changed since the prereg
cd "$(dirname "$0")/.."; md5 -r $(cut -d' ' -f2 rung26_shared_sensor_drift/results/frozen_md5.txt) | diff - rung26_shared_sensor_drift/results/frozen_md5.txt || exit 1
unset RATE26 SMALL26; export ALLOW_TEST26=1; exec rung26_shared_sensor_drift/lane.sh "$1" test "${@:2}"

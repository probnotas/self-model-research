#!/usr/bin/env bash
# the test, once per body; refuses if any frozen file changed since the prereg
cd "$(dirname "$0")/.."; md5 -r $(cut -d' ' -f2 rung24_12bodies_unprompted/results/frozen_md5.txt) | diff - rung24_12bodies_unprompted/results/frozen_md5.txt || exit 1
export ALLOW_TEST24=1; exec caffeinate -is rung24_12bodies_unprompted/lane.sh "$1" test "${@:2}"

#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
export OUT=${OUT:-/workspace/g1_out}
python train_g1.py

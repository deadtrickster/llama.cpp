#!/usr/bin/env bash
# window-a.sh - everything that runs against the layer-split Qwen3.8 server on :8090, in one go.
# Order matters: throughput first (quiet box), then the effort probe, then the arms.
set -u
cd "$(dirname "$0")"
BASE=http://127.0.0.1:8090
step() { echo; echo "########## $* ($(date +%H:%M:%S))"; }

step "throughput layer"
python3 throughput.py --base $BASE --out results/th-layer.json --reps 1 2>&1 | tail -6

step "effort probe (paired: 3 prompts x 3 levels)"
python3 verify_effort.py --base $BASE --out results/effort-q38.json --label q38 2>&1 | tail -12

step "arm low"
./run_arm.sh q38-low $BASE low --no-throughput 2>&1 | tail -30

step "arm medium"
./run_arm.sh q38-medium $BASE medium --no-throughput 2>&1 | tail -30

echo
echo "WINDOW_A_DONE $(date +%H:%M:%S)"

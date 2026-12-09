#!/usr/bin/env bash
# window-b.sh - the xhigh arm alone (window A takes low and medium).
set -u
cd "$(dirname "$0")"
BASE=http://127.0.0.1:8090
echo "########## arm xhigh ($(date +%H:%M:%S))"
./run_arm.sh q38-xhigh $BASE xhigh --no-throughput 2>&1 | tail -30
echo
echo "WINDOW_B_DONE $(date +%H:%M:%S)"

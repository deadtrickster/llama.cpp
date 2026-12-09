#!/usr/bin/env bash
# window-c.sh - the six hard agent tasks at each effort level (the easy twelve saturated).
set -u
cd "$(dirname "$0")"
BASE=http://127.0.0.1:8090
HARD=h-crash-triage,h-refactor-rename,h-log-window,h-aggregate-csv,h-implement-and-test,h-shell-report
for lv in low medium xhigh; do
	echo "########## hard agent set, $lv ($(date +%H:%M:%S))"
	python3 agent_run.py --base $BASE --out results/q38-$lv/agent-hard-q38-$lv.json \
		--tag q38-$lv --effort $lv --tasks $HARD 2>&1 | tail -10
done
echo "WINDOW_C_DONE $(date +%H:%M:%S)"

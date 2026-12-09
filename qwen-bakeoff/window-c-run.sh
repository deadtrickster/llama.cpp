#!/usr/bin/env bash
# window-c-run.sh - one short window: qwen4 down, the six hard agent tasks at each effort on
# Qwen3.8-27B, then qwen4 back and verified. Everything is logged; the last line is the verdict.
set -u
cd "$(dirname "$0")"

echo "== stop qwen4 $(date +%H:%M:%S)"
~/bin/qwen4-server stop
sleep 2

echo "== start qwen3.8 layer $(date +%H:%M:%S)"
QWEN38_POOL=262144 QWEN38_PER_SLOT=131072 setsid nohup ./start-q38.sh layer 8090 \
	>logs/q38-layer-c.log 2>&1 </dev/null &
for _ in $(seq 1 90); do
	curl -sf -m 3 http://127.0.0.1:8090/health >/dev/null && break
	sleep 2
done
curl -sf -m 3 http://127.0.0.1:8090/health >/dev/null && echo "healthy" || { echo "FAIL: qwen3.8 did not come up"; }

./window-c.sh 2>&1

echo "== stop qwen3.8 $(date +%H:%M:%S)"
for p in $(pgrep -x llama-server); do kill "$p"; done
for _ in $(seq 1 60); do pgrep -x llama-server >/dev/null || break; sleep 2; done
for p in $(pgrep -x llama-server); do kill -9 "$p"; done
sleep 3

echo "== restore qwen4 $(date +%H:%M:%S)"
./verify-qwen4.sh 2>&1 | tail -25
echo "WINDOW_C_RUN_DONE $(date +%H:%M:%S)"

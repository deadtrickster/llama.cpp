#!/usr/bin/env bash
# spark2-start.sh: restart darwin on the engram-direct build once the server is idle (rollback: ROLLBACK-engram.txt)
set -euo pipefail
for _ in $(seq 1 360); do
    n=$(curl -s -m 5 localhost:18091/metrics | awk "/^llamacpp:requests_processing/ {print \$2}")
    [[ ${n:-1} == 0 ]] && break
    sleep 5
done
[[ ${n:-1} == 0 ]] || {
    echo "server never idle" >&2
    exit 3
}
systemctl --user stop darwin
systemctl --user reset-failed darwin 2>/dev/null || true
systemd-run --user --unit=darwin -p LimitMEMLOCK=infinity -p LimitCORE=0 \
    --setenv=LLAMA_BIN=/home/dead/src/engram-direct/deploy-121/llama-server --setenv=LLAMA_SEQ_CEILING_FLOOR=4 \
    --setenv=LLAMA_ENGRAM_DIRECT=1 --setenv=LLAMA_ENGRAM_WARM=1 --setenv=LLAMA_ENGRAM_CACHE_MIB=2048 \
    --setenv=LLAMA_ENGRAM_BULK_PCT=100 /home/dead/bin/darwin-spark-server

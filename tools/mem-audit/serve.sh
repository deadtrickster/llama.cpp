#!/usr/bin/env bash
# Start a CPU llama-server under memcount.so. usage: serve.sh <bin dir> <model> <port> <workdir> [server args...]
set -euo pipefail
bin=$1 model=$2 port=$3 work=$4
shift 4
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$work"
rm -f "$work"/mc.txt "$work"/mc.ctl "$work"/mc.txt.stacks.*
echo 0 >"$work/mc.ctl"
MEMCOUNT_OUT="$work/mc.txt" MEMCOUNT_CTL="$work/mc.ctl" LD_PRELOAD="$here/memcount.so" \
    nice -n 10 "$bin/llama-server" -m "$model" --port "$port" --host 127.0.0.1 -t 4 "$@" >"$work/srv.log" 2>&1 &
echo $! >"$work/srv.pid"
for _ in $(seq 1 100); do
    if curl -sf "127.0.0.1:$port/health" >/dev/null; then
        echo "ready pid $(cat "$work/srv.pid")"
        exit 0
    fi
    sleep 0.2
done
echo "server did not come up; see $work/srv.log" >&2
exit 1

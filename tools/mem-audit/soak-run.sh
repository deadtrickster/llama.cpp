#!/usr/bin/env bash
# One soak arm: start a CPU server, run soak.py, stop the server. usage: soak-run.sh <bin dir> <model> <port> <out dir> <convs> [server args...]
# Env: SOAK_ARGS extra soak.py args; any MALLOC_* / LLAMA_* env passes through to the server.
set -euo pipefail
bin=$1 model=$2 port=$3 out=$4 convs=$5
shift 5
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$out"
LLAMA_SERVER_MEM_LOG_MS=${LLAMA_SERVER_MEM_LOG_MS:-1000} nice -n 10 "$bin/llama-server" -m "$model" --port "$port" \
    --host 127.0.0.1 -t 4 "$@" >"$out/srv.log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
for _ in $(seq 1 150); do
    curl -sf "127.0.0.1:$port/health" >/dev/null && break
    sleep 0.2
done
# shellcheck disable=SC2086 # SOAK_ARGS is a list of flags
python3 "$here/soak.py" --port "$port" --pid "$pid" --log "$out/srv.log" --out "$out" --convs "$convs" ${SOAK_ARGS:-} >"$out/summary.line"

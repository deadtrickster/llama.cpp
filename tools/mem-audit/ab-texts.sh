#!/usr/bin/env bash
# Greedy-output md5s for one binary dir across the tiny test models. usage: ab-texts.sh <bin dir> <out file> [server args...]
set -euo pipefail
bin=$1 out=$2
shift 2
here=$(cd "$(dirname "$0")" && pwd)
models=${MODELS:-/build/tmp/mem-audit-models}
port=${PORT:-18741}
: >"$out"
for m in glm5next-moe deepseek41-moe qwen4exp-moe llama-dense; do
    log=$(mktemp)
    nice -n 10 "$bin/llama-server" -m "$models/$m.gguf" --port "$port" --host 127.0.0.1 -t 4 -c 8192 --parallel 4 "$@" >"$log" 2>&1 &
    pid=$!
    ok=0
    for _ in $(seq 1 150); do
        if curl -sf "127.0.0.1:$port/health" >/dev/null; then
            ok=1
            break
        fi
        sleep 0.2
    done
    if [ "$ok" = 1 ]; then
        python3 "$here/texts.py" --port "$port" | sed "s/^/$m /" >>"$out" || echo "$m texts-failed" >>"$out"
    else
        echo "$m server-failed" >>"$out"
        tail -3 "$log" >&2
    fi
    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
    rm -f "$log"
done

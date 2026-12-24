#!/usr/bin/env bash
# test-llama-context with the layers split over two RPC CPU servers, so that graphs have splits on several
# backends with copies between them (layer-yield parts inside splits, nested decodes on a second scheduler).
#
# usage: test-llama-context-rpc.sh RPC_SERVER TEST_LLAMA_CONTEXT MODELS_DIR [extra test-llama-context args]
# env:   TEST_RPC_PORT  first of the two ports (default 52000)
#        TEST_FILTER    --test regex (default: the layer-yield cases)
set -euo pipefail

server=$1
client=$2
models=$3
shift 3

port_a=${TEST_RPC_PORT:-52000}
port_b=$((port_a + 1))
filter=${TEST_FILTER:-^(yield|yield-u|yield-bs)$}
log_dir=$(mktemp -d)

# shellcheck disable=SC2329 # invoked by the EXIT trap
cleanup() {
    kill "${pid_a:-}" "${pid_b:-}" 2>/dev/null || true
    rm -rf "$log_dir"
}
trap cleanup EXIT

port_open() {
    (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null
}

wait_for_port() {
    local port=$1
    for _ in {1..2400}; do
        if port_open "$port"; then
            return 0
        fi
        sleep 0.05
    done
    echo "rpc server on port $port did not start" >&2
    return 1
}

for port in "$port_a" "$port_b"; do
    if port_open "$port"; then
        echo "port $port is in use, set TEST_RPC_PORT" >&2
        exit 1
    fi
done

"$server" --device CPU --host 127.0.0.1 --port "$port_a" -t 2 >"$log_dir/server-a.log" 2>&1 &
pid_a=$!
"$server" --device CPU --host 127.0.0.1 --port "$port_b" -t 2 >"$log_dir/server-b.log" 2>&1 &
pid_b=$!
wait_for_port "$port_a"
wait_for_port "$port_b"

# -ts 1,1 puts the layers on both servers; the output layer and unsupported ops land on the local CPU
status=0
"$client" --models "$models" --rpc "127.0.0.1:$port_a,127.0.0.1:$port_b" -ngl 99 -ts 1,1 -j 1 \
    --test "$filter" "$@" || status=$?

if [ "$status" -ne 0 ]; then
    tail -n 20 "$log_dir/server-a.log" "$log_dir/server-b.log" >&2 || true
fi
exit "$status"

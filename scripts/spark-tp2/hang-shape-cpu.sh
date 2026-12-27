#!/usr/bin/env bash
# The 33k TP2 hang shape on CPU: llama-server in tensor split over two local CPU rpc-servers (pairwise
# communicator, BF16 wire for large partials), and the same model on one CPU device as the control.
#   hang-shape-cpu.sh <bin dir> <model.gguf> [out dir]
# HANG_ARMS (default "tp2 single"), HANG_PORT (server; rpc-servers take +1, +2), HANG_THREADS,
# HANG_STALL (seconds without a streamed byte that count as a hang), HANG_ENV (extra server env).
set -euo pipefail

BIN=${1:?usage: $0 <bin dir> <model.gguf> [out dir]}
MODEL=${2:?usage: $0 <bin dir> <model.gguf> [out dir]}
OUT=${3:-$PWD/hang-$(date +%Y%m%d-%H%M%S)}
ARMS=${HANG_ARMS:-tp2 single}
PORT=${HANG_PORT:-18871}
RPC0=$((PORT + 1))
RPC1=$((PORT + 2))
THREADS=${HANG_THREADS:-4}
STALL=${HANG_STALL:-1800}
read -r -a EXTRA_ENV <<<"${HANG_ENV-}"
SRC=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

# the production pool shape: 4 fixed seats, 8k batch, 2k ubatch
SERVER_ARGS=(-m "$MODEL" --host 127.0.0.1 --port "$PORT" -t "$THREADS" -tb "$THREADS" -fa on -ngl 999 --fit off
    -c 262144 --parallel 4 --parallel-max 4 --pool-static -b 8192 -ub 2048 --cache-ram 0 --metrics)

mkdir -p "$OUT"
pids=()
# shellcheck disable=SC2329 # invoked by the EXIT trap and between arms
stop_all() {
    # newest first: the server still talks to its rpc-servers while it shuts down
    local i
    for ((i = ${#pids[@]} - 1; i >= 0; i--)); do
        kill "${pids[i]}" 2>/dev/null || true
        for _ in $(seq 20); do
            kill -0 "${pids[i]}" 2>/dev/null || break
            sleep 0.5
        done
        kill -9 "${pids[i]}" 2>/dev/null || true
    done
    wait 2>/dev/null || true
    pids=()
}
trap stop_all EXIT

port_free() { ! ss -ltnH "sport = :$1" | grep -q .; }

wait_ready() { # pid
    for _ in $(seq 600); do
        kill -0 "$1" 2>/dev/null || return 1
        # the port must be ours: another server would answer /health too
        if ss -ltnpH "sport = :$PORT" | grep -q "pid=$1," && curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; then
            return 0
        fi
        sleep 1
    done
    return 1
}

for p in "$PORT" "$RPC0" "$RPC1"; do
    port_free "$p" || {
        echo "port $p is taken" >&2
        exit 1
    }
done

fail=0
for arm in $ARMS; do
    dev_args=()
    if [[ $arm == tp2 ]]; then
        for p in "$RPC0" "$RPC1"; do
            "$BIN/ggml-rpc-server" -H 127.0.0.1 -p "$p" -t "$THREADS" -d CPU >"$OUT/rpc-$p.log" 2>&1 &
            pids+=($!)
        done
        sleep 2
        dev_args=(--rpc "127.0.0.1:$RPC0,127.0.0.1:$RPC1" --device "RPC0,RPC1" --split-mode tensor)
    fi
    env "${EXTRA_ENV[@]}" GGML_META_STATS=1 "$BIN/llama-server" "${SERVER_ARGS[@]}" "${dev_args[@]}" >"$OUT/server-$arm.log" 2>&1 &
    spid=$!
    pids+=("$spid")
    if ! wait_ready "$spid"; then
        echo "$arm: server not ready, see $OUT/server-$arm.log" | tee -a "$OUT/summary.txt"
        fail=1
        stop_all
        continue
    fi
    rc=0
    python3 "$SRC/hang-shape.py" "http://127.0.0.1:$PORT" --stall "$STALL" >"$OUT/requests-$arm.jsonl" || rc=$?
    {
        echo "== $arm rc=$rc"
        cat "$OUT/requests-$arm.jsonl"
        grep -hE 'communicator' "$OUT/rpc-$RPC0.log" "$OUT/rpc-$RPC1.log" 2>/dev/null | sort | uniq -c || true
        grep -hE 'meta stats: .*all-reduces' "$OUT/server-$arm.log" | tail -1 || true
    } | tee -a "$OUT/summary.txt"
    ((rc == 0)) || fail=1
    stop_all
    for p in "$RPC0" "$RPC1"; do
        if [[ -f $OUT/rpc-$p.log ]]; then mv "$OUT/rpc-$p.log" "$OUT/rpc-$p-$arm.log"; fi
    done
done
exit "$fail"

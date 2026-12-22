#!/usr/bin/env bash
# Darwin with tensor parallelism across spark1 + spark2 (two rpc-servers, NCCL all-reduce over the CX7),
# measured against the same build on one box. Run on spark1. Stops the darwin unit on both Sparks and
# starts it again on exit, if it was running.
#   run.sh [all|single|tp2|link|comm|serve]
# link: RoCE perftest only. comm: cross-box all-reduce through the two rpc-servers, darwin keeps running.
# serve: TP2 on :$TP2_PORT for TP2_SERVE_S seconds (default 3600), no measurements. TP2_RPC_ENV adds rpc-server env.
set -euo pipefail

MODE=${1:-all}
PEER=${TP2_PEER:-192.168.1.169}
R0=${TP2_RANK0:-10.77.0.1}
R1=${TP2_RANK1:-10.77.0.2}
RPC_PORT=${TP2_RPC_PORT:-50152}
PORT=${TP2_PORT:-18191}
BIN=${TP2_BIN:-$HOME/src/tp2/build-tp2/bin}
BENCH=${TP2_BENCH:-$HOME/darwin/bench}
LAUNCHER=${TP2_LAUNCHER:-$HOME/bin/darwin-spark-server}
# fork paths the meta backend cannot split yet; both phases run them off so they compare like for like
read -r -a TP2_OFF <<<"${TP2_ENV-GGML_HIP_GDN_CONV_DIRECT=0 LLAMA_QWEN4EXP_GDN_BA_STACK=0 LLAMA_QWEN4EXP_GATE_VIEW=0 LLAMA_SNAPSHOT_MAX=0}"
read -r -a RPC_EXTRA <<<"${TP2_RPC_ENV-}"
OUT=${TP2_OUT:-$HOME/darwin/results/tp2-$(date +%Y%m%d-%H%M%S)}
SRC=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

# dual rail, RoCEv2 IPv4 GIDs; channel and buffer caps follow Mia's 2-Spark recipe (shmem per rank)
NCCL_ENV=(
    NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-enp1s0f0np0}"
    NCCL_IB_HCA="${NCCL_IB_HCA:-rocep1s0f0,roceP2p1s0f0}"
    NCCL_IB_GID_INDEX="${NCCL_IB_GID_INDEX:-3}"
    NCCL_CUMEM_ENABLE=0
    NCCL_MAX_NCHANNELS="${NCCL_MAX_NCHANNELS:-4}"
    NCCL_BUFFSIZE="${NCCL_BUFFSIZE:-2097152}"
    NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
    NCCL_DEBUG_SUBSYS="${NCCL_DEBUG_SUBSYS:-INIT,NET}"
)

case $MODE in all | single | tp2 | link | comm | serve) ;; *)
    echo "usage: $0 [all|single|tp2|link|comm|serve]" >&2
    exit 2
    ;;
esac

mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
log() { printf '%s %s\n' "$(date +%T)" "$*"; }
peer() { ssh -n -o BatchMode=yes "$PEER" "$@"; }

[[ -x $BIN/llama-server && -x $BIN/ggml-rpc-server ]] || {
    echo "missing $BIN/llama-server or ggml-rpc-server" >&2
    exit 1
}
peer test -x "$BIN/ggml-rpc-server" || {
    echo "missing $BIN/ggml-rpc-server on $PEER (rsync the build)" >&2
    exit 1
}

link_test() {
    local dev=$1 ip=$2 tool=$3 port=$4
    shift 4
    peer "timeout 60 $tool -d $dev -x 3 -p $port $* >/dev/null 2>&1 &"
    sleep 1.5
    timeout 60 "$tool" -d "$dev" -x 3 -p "$port" "$@" "$ip" | grep -E '^ *[0-9]+ +[0-9]+ '
}

if [[ $MODE == link ]]; then
    log "ib_write_lat 8 B / 24 KiB (one-way us: min max typical avg)"
    link_test rocep1s0f0 "$R1" ib_write_lat 18801 -s 8 -n 10000
    link_test rocep1s0f0 "$R1" ib_write_lat 18802 -s 24576 -n 5000
    log "ib_write_bw one rail (Gb/s)"
    link_test rocep1s0f0 "$R1" ib_write_bw 18803 --report_gbits -s 1048576 -n 5000 -q 4
    exit 0
fi

was_local=0
was_peer=0
if [[ $MODE != comm ]]; then
    systemctl --user is-active -q darwin && was_local=1
    peer systemctl --user is-active -q darwin && was_peer=1
fi
pids=()

cleanup() {
    set +e
    # a signal to the process group also kills tee; writing into its pipe would end the cleanup early
    trap '' PIPE
    exec >>"$OUT/run.log" 2>&1
    log "cleanup"
    for p in "${pids[@]}"; do kill "$p" 2>/dev/null; done
    sleep 2
    for p in "${pids[@]}"; do kill -9 "$p" 2>/dev/null; done
    # shellcheck disable=SC2016 # expands on the peer
    peer 'f=$HOME/logs/tp2-rpc1.pid; [ -f "$f" ] && kill "$(cat "$f")" 2>/dev/null; sleep 2; [ -f "$f" ] && kill -9 "$(cat "$f")" 2>/dev/null; rm -f "$f"'
    # anchored at the binary path, so neither pkill matches the shell that runs it
    pkill -9 -u "$USER" -f "^$BIN/ggml-rpc-server" 2>/dev/null
    peer "pkill -9 -u \$USER -f '^$BIN/ggml-rpc-server'"
    scp -q "$PEER:logs/tp2-rpc1.log" "$OUT/rpc1.log"
    ((was_local)) && systemctl --user start --no-block darwin && log "darwin start queued on spark1"
    ((was_peer)) && peer systemctl --user start --no-block darwin && log "darwin start queued on spark2"
}
trap cleanup EXIT
trap 'exit 130' INT TERM

# runs in the background and waits, so a TERM reaches the trap even while the child hangs
bounded() { # seconds cmd...
    local secs=$1
    shift
    timeout -k 10 "$secs" "$@" &
    wait $!
}

mem_avail_gib() { awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo; }
peer_mem_avail_gib() { peer "awk '/MemAvailable/ {printf \"%d\", \$2/1048576}' /proc/meminfo"; }

# the unit's Environment= plus the launcher's exports, so both phases and the rpc-servers see production flags
read -r -a UNIT_ENV <<<"$(systemctl --user show -p Environment --value darwin)"
# shellcheck disable=SC2016 # expands when the dump script runs
printf '#!/bin/sh\nenv > "$TP2_ENV_OUT"\n' >"$OUT/envdump.sh"
chmod +x "$OUT/envdump.sh"
env "${UNIT_ENV[@]}" LLAMA_BIN="$OUT/envdump.sh" TP2_ENV_OUT="$OUT/launcher.env" "$LAUNCHER" >/dev/null
mapfile -t GGML_ENV < <(grep -E '^GGML_' "$OUT/launcher.env")

start_rpc() {
    peer "mkdir -p ~/logs; nohup env ${GGML_ENV[*]@Q} ${NCCL_ENV[*]@Q} ${RPC_EXTRA[*]@Q} $BIN/ggml-rpc-server -H $R1 -p $RPC_PORT >~/logs/tp2-rpc1.log 2>&1 & echo \$! >~/logs/tp2-rpc1.pid"
    env "${GGML_ENV[@]}" "${NCCL_ENV[@]}" "${RPC_EXTRA[@]}" "$BIN/ggml-rpc-server" -H "$R0" -p "$RPC_PORT" >"$OUT/rpc0.log" 2>&1 &
    pids+=($!)
    sleep 5
    rpc="$R0:$RPC_PORT,$R1:$RPC_PORT"
}

if [[ $MODE == comm ]]; then
    start_rpc
    log "all-reduce correctness, then f32 latency/throughput by size (elements)"
    bounded 300 "$BIN/test-backend-allreduce" test --rpc "$rpc" -d RPC0,RPC1 -t f32 -m native,generic
    bounded 300 "$BIN/test-backend-allreduce" perf --rpc "$rpc" -d RPC0,RPC1 -t f32 -m native,generic -s 2048,8192,32768,131072,1048576
    grep -hE 'Using network|communicator' "$OUT/rpc0.log" | head -8 || true
    exit 0
fi

log "stopping darwin (spark1 was $was_local, spark2 was $was_peer)"
systemctl --user stop darwin || true
peer systemctl --user stop darwin || true
for _ in $(seq 60); do
    (($(mem_avail_gib) > 100)) && (($(peer_mem_avail_gib) > 100)) && break
    sleep 2
done
log "MemAvailable spark1 $(mem_avail_gib) GiB, spark2 $(peer_mem_avail_gib) GiB"

wait_ready() { # pid name
    local pid=$1 name=$2
    for _ in $(seq 900); do
        kill -0 "$pid" 2>/dev/null || {
            log "$name exited during load"
            return 1
        }
        # the port must be ours: a server left from another run would answer /health too
        if ss -ltnpH "sport = :$PORT" | grep -q "pid=$pid," &&
            curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; then
            return 0
        fi
        sleep 1
    done
    log "$name not ready after 900 s"
    return 1
}

measure() { # tag pid
    local tag=$1 pid=$2
    {
        echo "== $tag"
        echo "spark1 MemAvailable $(mem_avail_gib) GiB, spark2 $(peer_mem_avail_gib) GiB"
        curl -s "http://127.0.0.1:$PORT/props" | python3 -c 'import json,sys; d=json.load(sys.stdin); print("props", {k: d.get(k) for k in ("total_slots","n_ctx","seats","n_seq_max") if k in d})' || true
    } | tee -a "$OUT/memory.txt"
    bounded 1800 python3 "$SRC/lp.py" dump "http://127.0.0.1:$PORT" "$BENCH/prompts" "$OUT/lp-$tag.json"
    CMP_LEVELS="1 4" bounded 3600 python3 "$BENCH/spark-cmp.py" "http://127.0.0.1:$PORT" darwin "$BENCH/prompts" "$OUT/cmp-$tag.json"
    kill "$pid"
    wait "$pid" || true
}

launch() { # tag extra-args...
    local tag=$1
    shift
    mkdir -p "$OUT/kv-$tag"
    env "${UNIT_ENV[@]}" "${TP2_OFF[@]}" LLAMA_BIN="$BIN/llama-server" PORT="$PORT" DARWIN_CACHE_DIR="$OUT/kv-$tag" \
        DARWIN_MMPROJ=0 LLAMA_EXTRA="--fit off $*" "$LAUNCHER" >"$OUT/server-$tag.log" 2>&1 &
    LAUNCH_PID=$!
    pids+=("$LAUNCH_PID")
}

if [[ $MODE == all || $MODE == single ]]; then
    log "phase single: one box, same build and flags"
    launch single
    pid=$LAUNCH_PID
    wait_ready "$pid" single
    log "single ready"
    measure single "$pid"
fi

if [[ $MODE == all || $MODE == tp2 || $MODE == serve ]]; then
    log "phase tp2: rpc-server on both boxes, -sm tensor"
    start_rpc
    bounded 60 "$BIN/llama-server" --rpc "$rpc" --list-devices 2>/dev/null | tee "$OUT/devices.txt"
    devs=$(grep -oE '^ *RPC[0-9]+:' "$OUT/devices.txt" | tr -d ' :' | paste -sd, - || true)
    [[ -n $devs ]] || devs=RPC0,RPC1
    log "devices $devs"
    launch tp2 --rpc "$rpc" --device "$devs" --split-mode tensor
    pid=$LAUNCH_PID
    wait_ready "$pid" tp2
    log "tp2 ready; NCCL transport:"
    grep -hE 'NET/IB|NET/Socket|Using network|comm .* rank|pairwise|communicator' "$OUT/rpc0.log" "$OUT/server-tp2.log" | head -8 || true
    if [[ $MODE == serve ]]; then
        log "serving on :$PORT for ${TP2_SERVE_S:-3600} s"
        sleep "${TP2_SERVE_S:-3600}" &
        wait $! || true
    else
        measure tp2 "$pid"
    fi
fi

if [[ -f $OUT/lp-single.json && -f $OUT/lp-tp2.json ]]; then
    log "greedy agreement single vs tp2"
    python3 "$SRC/lp.py" cmp "$OUT/lp-single.json" "$OUT/lp-tp2.json" | tee "$OUT/agreement.txt" || true
fi
log "results in $OUT"

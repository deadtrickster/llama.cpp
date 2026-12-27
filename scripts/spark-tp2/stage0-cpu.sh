#!/usr/bin/env bash
# Track B stage 0 on CPU: DeepSeek V4.1 in Meta (tensor split) mode over two local CPU rpc-servers,
# the pairwise communicator the Sparks fall back to. Each arm must pass test-llama-archs and report
# 0 fallback all-reduces under GGML_META_STATS=1.
#   stage0-cpu.sh <bin dir> [out dir]
# STAGE0_SEEDS, STAGE0_PORT (first of two), STAGE0_THREADS (per rpc-server) override the defaults.
# STAGE0_RPC=host:port,host:port uses running rpc-servers instead (the Sparks' CUDA ones with NCCL) and
# adds an INDEX_TP_SHARD arm, which is exact only under NCCL.
set -euo pipefail

BIN=${1:?usage: $0 <bin dir> [out dir]}
OUT=${2:-$PWD/stage0-$(date +%Y%m%d-%H%M%S)}
SEEDS=${STAGE0_SEEDS:-1 2 3}
PORT0=${STAGE0_PORT:-50871}
PORT1=$((PORT0 + 1))
THREADS=${STAGE0_THREADS:-4}
RPC=${STAGE0_RPC:-}

# production DeepSeek knobs; ATTN_CHUNK 16 splits the test's 64-row ubatch into 4 chunks, 256 is a no-op there.
# INDEX_TP_SHARD stays off: CPU rpc-servers use the pairwise comm, which rounds large partials to BF16
ARMS=(
    "default="
    "prod=LLAMA_DSV4_DEVICE_MASK=1 LLAMA_DSV4_MASK_PRE=1 LLAMA_DSV4_CHUNK_JOIN=1 LLAMA_DSV4_ZERO_LOCAL=1 LLAMA_DSV4_ATTN_CHUNK=256 LLAMA_DSV4_UB_DEPTH=64"
    "chunked=LLAMA_DSV4_DEVICE_MASK=1 LLAMA_DSV4_MASK_PRE=1 LLAMA_DSV4_CHUNK_JOIN=1 LLAMA_DSV4_ZERO_LOCAL=1 LLAMA_DSV4_ATTN_CHUNK=16 LLAMA_DSV4_UB_DEPTH=64"
)
if [[ -n $RPC ]]; then
    ARMS+=("shard=LLAMA_DSV4_DEVICE_MASK=1 LLAMA_DSV4_MASK_PRE=1 LLAMA_DSV4_CHUNK_JOIN=1 LLAMA_DSV4_ZERO_LOCAL=1 LLAMA_DSV4_ATTN_CHUNK=16 LLAMA_DSV4_UB_DEPTH=64 LLAMA_DSV4_INDEX_TP_SHARD=16")
fi

for b in test-llama-archs ggml-rpc-server; do
    [[ -x $BIN/$b ]] || {
        echo "missing $BIN/$b (build with -DGGML_RPC=ON)" >&2
        exit 1
    }
done
mkdir -p "$OUT"

pids=()
# shellcheck disable=SC2329 # invoked by the EXIT trap
cleanup() {
    for p in "${pids[@]}"; do kill "$p" 2>/dev/null || true; done
    wait 2>/dev/null || true
}
trap cleanup EXIT

if [[ -z $RPC ]]; then
    RPC=127.0.0.1:$PORT0,127.0.0.1:$PORT1
    start_local=1
else
    start_local=0
fi
for port in "$PORT0" "$PORT1"; do
    ((start_local)) || break
    if ss -ltnH "sport = :$port" | grep -q .; then
        echo "port $port is taken" >&2
        exit 1
    fi
    "$BIN/ggml-rpc-server" -H 127.0.0.1 -p "$port" -t "$THREADS" -d CPU >"$OUT/rpc-$port.log" 2>&1 &
    pids+=($!)
done
for port in "$PORT0" "$PORT1"; do
    ((start_local)) || break
    for _ in $(seq 50); do
        ss -ltnH "sport = :$port" | grep -q . && break
        sleep 0.2
    done
done

fail=0
for arm in "${ARMS[@]}"; do
    name=${arm%%=*}
    read -r -a arm_env <<<"${arm#*=}"
    for seed in $SEEDS; do
        log=$OUT/$name-s$seed.log
        rc=0
        env "${arm_env[@]}" GGML_META_STATS=1 timeout 1200 "$BIN/test-llama-archs" \
            --rpc "$RPC" -a deepseek41 -s "$seed" -v 3 >"$log" 2>&1 || rc=$?
        # the totals line of the last meta backend freed holds the whole run
        total=$(grep -E 'meta stats: .* fallback \(at free\)' "$log" | tail -1 || true)
        n_all=$(sed -nE 's/.*meta stats: ([0-9]+) all-reduces.*/\1/p' <<<"$total")
        n_fb=$(sed -nE 's/.* ([0-9]+) fallback .*/\1/p' <<<"$total")
        summary=$(grep -E '^Summary' "$log" | tail -1 || true)
        ok=1
        [[ $rc -eq 0 && $summary == *"passed"* ]] || ok=0
        [[ -n $n_all && $n_all -gt 0 && $n_fb == 0 ]] || ok=0
        printf '%-8s seed %-3s rc=%s all-reduces=%s fallback=%s %s %s\n' "$name" "$seed" "$rc" "${n_all:-?}" "${n_fb:-?}" \
            "$summary" "$( ((ok)) && echo OK || echo FAIL)" | tee -a "$OUT/summary.txt"
        ((ok)) || fail=1
    done
done
if ((start_local)); then
    grep -hE 'communicator' "$OUT"/rpc-*.log | sort | uniq -c | tee -a "$OUT/summary.txt" || true
fi
exit "$fail"

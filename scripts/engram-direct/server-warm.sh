#!/usr/bin/env bash
# server-warm.sh <bin> <model> <port>: llama-server on a synthetic qwen4exp model with small batches, so the prompt
# runs in several chunks and the server announces each next chunk (llama_ple_hint). Greedy text with the mapped table
# against LLAMA_ENGRAM_DIRECT=1 with warm on and off; also checks that rows were warmed.
set -uo pipefail
bin=$1
model=$2
port=$3
here=$(cd "$(dirname "$0")" && pwd)
prompt=$(head -c 600 "$here/../../README.md" | jq -Rs .)
fail=0
declare -A sums
for arm in mmap warm nowarm; do
    case $arm in
    mmap) envs=(LLAMA_ENGRAM_DIRECT=0) ;;
    warm) envs=(LLAMA_ENGRAM_DIRECT=1 LLAMA_ENGRAM_WARM=1 LLAMA_ENGRAM_CACHE_ROWS=0) ;;
    nowarm) envs=(LLAMA_ENGRAM_DIRECT=1 LLAMA_ENGRAM_WARM=0 LLAMA_ENGRAM_CACHE_ROWS=0) ;;
    esac
    log=$(mktemp)
    env "${envs[@]}" nice -n 10 "$bin/llama-server" -m "$model" --lazy-mode on -c 256 -b 16 -ub 16 -t 4 \
        --port "$port" -lv 4 >"$log" 2>&1 &
    pid=$!
    for _ in $(seq 1 60); do
        curl -sf -m 2 "localhost:$port/health" >/dev/null && break
        sleep 1
    done
    sum=""
    for r in 1 2; do
        out=$(curl -sf "localhost:$port/completion" -H 'Content-Type: application/json' \
            -d "{\"prompt\": $prompt, \"n_predict\": 24, \"temperature\": 0, \"cache_prompt\": false}" | jq -r .content)
        sum+=$(md5sum <<<"$out" | cut -c1-12)
        [[ $r == 1 ]] && sum+=,
    done
    kill "$pid"
    wait "$pid" 2>/dev/null
    sums[$arm]=$sum
    echo "$arm: $sum; $(grep -a -m1 '\[engram-direct\] final' "$log" | sed 's/.*final: //' | cut -c1-200)"
    if [[ $arm == warm ]] && ! grep -a '\[engram-direct\] final' "$log" | grep -qv ' 0 rows warmed'; then
        echo "warm: no row was warmed"
        fail=1
    fi
    rm -f "$log"
done
for arm in warm nowarm; do
    if [[ ${sums[$arm]} != "${sums[mmap]}" ]]; then
        echo "$arm DIFFERS from mmap"
        fail=1
    fi
done
exit $fail

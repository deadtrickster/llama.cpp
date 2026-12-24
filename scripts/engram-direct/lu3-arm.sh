#!/usr/bin/env bash
# lu3-arm.sh <arm> <tag> <mode>: one darwin load on lubuntu3 with the production flags (launcher copy), the
# engram-direct build, client.py in <mode> (pp or decode), then stop. Arms: A = PLE through the production pread
# path, E = LLAMA_ENGRAM_DIRECT=1 without warm, W = with warm, F = W with an 8 GiB cache that prefill may fill. The PLE shard leaves the page cache before the load, so the first request is
# cold. Takes gpu.lock for this step only; the caller must not hold it and must have stopped darwin-fork.
set -uo pipefail

ARM=${1:?arm}
TAG=${2:?tag}
MODE=${3:?mode}
ROOT=$HOME/darwin-fork
W=$ROOT/engram-direct
SM=$ROOT/strix-mtp
BIN=$W/${ED_BUILD:-build}/bin/llama-server
PORT=18096
RES=$W/results
PLE=$ROOT/model/POCKET-Darwin-180B-UD-Q4_K_XL-00002-of-00004.gguf
LOG=$RES/srv-$ARM-$MODE-$TAG.log
OUT=$RES/res-$ARM-$MODE-$TAG.json
mkdir -p "$RES"

mem_mib() { awk '/^MemAvailable/{print int($2/1024)}' /proc/meminfo; }
pc_mib() { fincore -b -n -o RES "$PLE" | awk '{print int($1/1048576)}'; }

case $ARM in
A) envs=(LLAMA_ENGRAM_DIRECT=0) ;;
E) envs=(LLAMA_ENGRAM_DIRECT=1 LLAMA_ENGRAM_QD=128 LLAMA_ENGRAM_WARM=0) ;;
W) envs=(LLAMA_ENGRAM_DIRECT=1) ;;
F) envs=(LLAMA_ENGRAM_DIRECT=1 LLAMA_ENGRAM_CACHE_MIB=8192 LLAMA_ENGRAM_BULK_PCT=100) ;;
*)
    echo "unknown arm $ARM" >&2
    exit 2
    ;;
esac

if [[ ${ED_IN_LOCK:-} != 1 ]]; then
    ED_IN_LOCK=1 exec flock -w 7200 "$ROOT/gpu.lock" "$0" "$ARM" "$TAG" "$MODE"
fi
if [[ $(systemctl --user is-active darwin-fork) == active ]] || pgrep -x llama-server >/dev/null; then
    echo "$ARM $MODE $TAG ABORT production or another server is running" >>"$RES/speed.log"
    exit 3
fi
free_gb=$(df --output=avail -BG / | tail -1 | tr -dc 0-9)
if ((free_gb < 30)); then
    echo "$ARM $MODE $TAG ABORT root has ${free_gb} GB free" >>"$RES/speed.log"
    exit 3
fi

python3 -I -c 'import os, sys; fd = os.open(sys.argv[1], os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)' "$PLE"
export LD_LIBRARY_PATH=/opt/rocm/core-7.14/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
echo "$ARM $MODE $TAG start $(date -Is) mem=$(mem_mib) ple_cached_mib=$(pc_mib) env=${envs[*]}" >>"$RES/speed.log"
env DARWIN_CORE_LIMIT=0 DARWIN_SHARD=0 PORT="$PORT" LLAMA_BIN="$BIN" DARWIN_FORK_ROOT="$ROOT" DARWIN_CACHE_DIR="$W/kvcache" \
    LLAMA_EXTRA="--cache-ram 0 --cache-tier-disk-mib 0 -lv 4" "${envs[@]}" \
    bash "$SM/darwin-fork-server" >"$LOG" 2>&1 &
srv=$!

ready=0
for _ in $(seq 1 300); do
    kill -0 "$srv" 2>/dev/null || break
    if grep -q "listening on" "$LOG"; then
        ready=1
        break
    fi
    sleep 2
done
rc=5
pc_ready=$(pc_mib)
if ((ready)); then
    python3 "$SM/client.py" "$PORT" "$SM/prompts/short.txt" "$SM/prompts/prompt-8k.txt" \
        "$SM/prompts/prompt-32k.txt" "$OUT" "$MODE" >>"$RES/speed.log" 2>&1
    rc=$?
fi
pc_end=$(pc_mib)
rss=$(awk '/^RssAnon/{print int($2/1024)}' "/proc/$srv/status" 2>/dev/null)
kill -TERM "$srv" 2>/dev/null
for _ in $(seq 1 60); do
    kill -0 "$srv" 2>/dev/null || break
    sleep 2
done
kill -KILL "$srv" 2>/dev/null
wait "$srv" 2>/dev/null
rm -rf "$W/kvcache"
echo "$ARM $MODE $TAG end rc=$rc ready=$ready ple_cached_mib ready=$pc_ready end=$pc_end rss_anon_mib=$rss $(date -Is)" >>"$RES/speed.log"
exit "$rc"

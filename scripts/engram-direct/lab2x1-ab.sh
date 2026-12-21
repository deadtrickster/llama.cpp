#!/usr/bin/env bash
# lab2x1-ab.sh: the LLAMA_ENGRAM_DIRECT A/B on production deepseek41 (lab2x1, :8090), for a night window.
# Arms, one restart each through a drop-in: A = the engram-direct build with the flag off, E = flag on,
# K = flag on with a 25 ms keepalive, then A again for drift. Per arm: wait for the new pid to own the port and
# answer /health, count restores, drop the Engram shard from the page cache, one discarded warm-up run, RUNS
# measured runs (30k-token prompt behind a fresh head, 256 tokens decoded, no prompt cache). Between runs it
# checks for real traffic and, on any, stops and puts production back. The drop-in is removed at exit either way.
# DRY=1 prints the steps without touching the unit.
set -uo pipefail

bin=${ED_BIN:?ED_BIN=<deploy dir>/llama-server of the engram-direct build}
runs=${RUNS:-5}
port=8090
unit=deepseek41.service
dropdir=$HOME/.config/systemd/user/$unit.d
drop=$dropdir/zz-zz-engram-ab.conf
log=$HOME/logs/deepseek41.log
ple=/data/models/DeepSeek-V4.1-Flash-1214/UD-Q4_K_XL/DeepSeek-V4.1-Flash-1214-UD-Q4_K_XL-00008-of-00009.gguf
out=${OUT:-/build/tmp/engram-direct/ab-$(date +%m%d)}
prompt=/build/tmp/engram-direct/ab/prompt-30000.json
mkdir -p "$out"

run() {
    if [[ ${DRY:-0} == 1 ]]; then
        echo "DRY: $*"
    else
        "$@"
    fi
}

busy() {
    local n
    n=$(curl -s -m 5 "localhost:$port/metrics" | awk '/^llamacpp:requests_processing/ {print $2}')
    [[ ${n:-0} != 0 ]]
}

restore_prod() {
    run rm -f "$drop"
    run systemctl --user daemon-reload
    run systemctl --user reset-failed "$unit"
    run systemctl --user restart "$unit"
    echo "production restored $(date -Is)"
}
trap restore_prod EXIT

restart_arm() { # $1 = arm env lines
    run mkdir -p "$dropdir"
    if [[ ${DRY:-0} == 1 ]]; then
        printf 'DRY: drop-in\n[Service]\nEnvironment=LLAMA_BIN=%s\n%s\n' "$bin" "$1"
        return 0
    fi
    printf '[Service]\nEnvironment=LLAMA_BIN=%s\n%s\n' "$bin" "$1" >"$drop"
    systemctl --user daemon-reload
    local mark pid
    mark=$(wc -l <"$log")
    systemctl --user reset-failed "$unit" 2>/dev/null
    systemctl --user restart "$unit"
    pid=$(systemctl --user show -p MainPID --value "$unit")
    for _ in $(seq 1 120); do
        if [[ $(ss -ltnpH "sport = :$port" | grep -o 'pid=[0-9]*' | head -1) == "pid=$pid" ]] &&
            curl -sf -m 5 "localhost:$port/health" >/dev/null; then
            break
        fi
        sleep 5
    done
    echo "pid $pid exe $(readlink "/proc/$pid/exe")"
    # the slot restore runs as its own unit after start
    for _ in $(seq 1 60); do
        systemctl --user is-active --quiet qwen-slots-restore-deepseek41 || break
        sleep 5
    done
    tail -n +"$mark" "$log" | grep -c 'failed to restore' | sed 's/^/failed_to_restore=/'
    tail -n +"$mark" "$log" | grep -E '\[engram-direct\]' | head -3 | cut -c1-220
}

drop_ple() {
    run python3 -I -c 'import os, sys; fd = os.open(sys.argv[1], os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)' "$ple"
}

measure() { # $1 label, $2 runs
    local pid r head body resp in0 in1 f0 f1 ple_mib
    pid=$(systemctl --user show -p MainPID --value "$unit")
    for r in $(seq 1 "$2"); do
        if busy; then
            echo "real traffic during the window, stopping $(date -Is)"
            exit 4
        fi
        head=$(shuf -i 0-29999 -n 8 | paste -sd, -)
        body=$(jq -c --argjson idx "[$head]" '{prompt: ([.[$idx[]]] + .), n_predict: 256, temperature: 0, cache_prompt: false}' "$prompt")
        in0=$(awk '$1 == "pgpgin" {print $2}' /proc/vmstat)
        f0=$(awk '{print $12}' "/proc/$pid/stat")
        if [[ ${DRY:-0} == 1 ]]; then
            echo "DRY: request $1 run $r"
            continue
        fi
        resp=$(curl -sf "localhost:$port/completion" -H 'Content-Type: application/json' -d @- <<<"$body")
        in1=$(awk '$1 == "pgpgin" {print $2}' /proc/vmstat)
        f1=$(awk '{print $12}' "/proc/$pid/stat")
        ple_mib=$(fincore --bytes --noheadings -o RES "$ple" | awk '{print int($1/1048576)}')
        jq -r --arg l "$1" --arg r "$r" --arg in "$(((in1 - in0) / 1024))" --arg mf "$((f1 - f0))" --arg pc "$ple_mib" \
            --arg anon "$(awk '/^RssAnon/ {print int($2/1024)}' "/proc/$pid/status")" \
            '[$l, $r, .timings.prompt_n, (.timings.prompt_per_second | floor), (.timings.predicted_per_second * 10 | floor / 10), $in, $mf, $anon, $pc] | @tsv' \
            <<<"$resp" | tee -a "$out/ab.tsv"
    done
}

arm() { # $1 label, $2 env lines
    echo "=== arm $1 $(date -Is)"
    restart_arm "$2"
    drop_ple
    measure "$1-warm" 1 >/dev/null
    measure "$1" "$runs"
    if [[ ${DRY:-0} != 1 ]]; then
        grep -E '\[engram-direct\] (stats|final)' "$log" | tail -1 | cut -c1-260
    fi
}

if busy; then
    echo "production is busy, not starting" >&2
    trap - EXIT
    exit 3
fi
printf 'label\trun\tprompt_n\tprefill_tps\tdecode_tps\tpgpgin_mib\tmajflt\trss_anon_mib\tple_cached_mib\n' >"$out/ab.tsv"
arm A 'Environment=LLAMA_ENGRAM_DIRECT=0'
arm E 'Environment=LLAMA_ENGRAM_DIRECT=1'
arm K $'Environment=LLAMA_ENGRAM_DIRECT=1\nEnvironment=LLAMA_ENGRAM_KEEPALIVE_MS=25'
arm A2 'Environment=LLAMA_ENGRAM_DIRECT=0'
echo "=== done $(date -Is), results in $out/ab.tsv"

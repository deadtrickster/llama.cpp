#!/usr/bin/env bash
# lu3-run.sh: the lubuntu3 engram-direct A/B. Stops production darwin-fork after an idle check, runs interleaved
# arms (A = pread path, E = LLAMA_ENGRAM_DIRECT=1) in pp and decode mode, then starts production again.
set -uo pipefail
W=$HOME/darwin-fork/engram-direct
reps=${ED_REPS:-2}
idle=$(curl -s -m 5 localhost:18091/metrics | awk '/^llamacpp:requests_processing/{print $2}')
if [[ ${idle:-1} != 0 ]]; then
    echo "production busy (requests_processing=${idle:-?}), not stopping it" >&2
    exit 3
fi
systemctl --user stop darwin-fork
trap 'systemctl --user reset-failed darwin-fork; systemctl --user start darwin-fork' EXIT
if [[ ${ED_BENCH:-1} == 1 ]]; then
    mkdir -p "$W/results"
    flock -w 7200 "$HOME/darwin-fork/gpu.lock" "$W/lu3-bench.sh" "$W/results/bench-ple.tsv"
fi
for r in $(seq 1 "$reps"); do
    order="A E"
    ((r % 2 == 0)) && order="E A"
    for m in pp decode; do
        for a in $order; do
            "$W/lu3-arm.sh" "$a" "r$r" "$m"
        done
    done
done

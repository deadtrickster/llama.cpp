#!/usr/bin/env bash
# CPU ms per generated token of a running llama-server, from /proc utime+stime. usage: cpu-per-tok.sh <pid> <port> <streams> <n>
set -euo pipefail
pid=$1 port=$2 streams=$3 n=$4
ticks() { awk '{print $14 + $15}' "/proc/$pid/stat"; }
hz=$(getconf CLK_TCK)
t0=$(ticks)
for i in $(seq 0 $((streams - 1))); do
    curl -s "127.0.0.1:$port/completion" -d "{\"prompt\":[$((10 + i)),20,30],\"n_predict\":$n,\"ignore_eos\":true,\"cache_prompt\":false,\"temperature\":0}" -o /dev/null &
done
wait
t1=$(ticks)
awk -v d=$((t1 - t0)) -v hz="$hz" -v tok=$((streams * n)) 'BEGIN { printf "%.4f\n", d * 1000 / hz / tok }'

#!/usr/bin/env bash
# spark-qd.sh <bin> <table>: io_uring queue depth and pool size for the prefill and decode shapes, cold.
set -euo pipefail
bin=$1
table=$2
for s in "4096 4" "512 10" "16 100"; do
    read -r tok nb <<<"$s"
    for qd in 32 64 128 256 512 1024; do
        nice -n 10 "$bin/bench-engram-cache" --file "$table" --offs 192 --row-bytes 272 --tokens "$tok" --batches "$nb" \
            --passes 1 --cold --mode direct --io uring --qd "$qd" 2>/dev/null | tail -1 | sed "s/^/qd$qd\t/"
    done
    for th in 64 128; do
        nice -n 10 "$bin/bench-engram-cache" --file "$table" --offs 192 --row-bytes 272 --tokens "$tok" --batches "$nb" \
            --passes 1 --cold --mode direct --io pool --threads "$th" 2>/dev/null | tail -1 | sed "s/^/pool$th\t/"
    done
done

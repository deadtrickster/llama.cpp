#!/usr/bin/env bash
# spark-bench.sh <bin> <table> <out.tsv> [MemoryMax]: the reader microbenchmark on the real DeepSeek V4.1 Engram shard.
# Every arm starts cold (the table dropped from the page cache, a fresh row cache) and runs two passes of the
# same id stream: pass 1 is cold, pass 2 is warm. With MemoryMax the arm runs in a scope with that memory limit,
# which caps the page cache the mmap arms may keep.
set -euo pipefail
bin=$1
table=$2
out=$3
memmax=${4:-}
offs=192
rb=272
shapes=("1 400" "4 300" "16 200" "512 20" "4096 6")
arms=(
    "mmap|--mode mmap"
    "willneed|--mode willneed"
    "direct-uring|--mode direct --io uring"
    "direct-pool|--mode direct --io pool"
)
scope=()
if [[ -n $memmax ]]; then
    scope=(systemd-run --user --scope -q -p "MemoryMax=$memmax" -p MemorySwapMax=0)
fi
first=1
for s in "${shapes[@]}"; do
    read -r tok nb <<<"$s"
    for a in "${arms[@]}"; do
        # shellcheck disable=SC2206 # the arm's flags are a word list
        flags=(${a#*|})
        res=$("${scope[@]}" nice -n 10 "$bin/bench-engram-cache" --file "$table" --offs "$offs" --row-bytes "$rb" \
            --tokens "$tok" --batches "$nb" --passes 2 --threads 16 --cold "${flags[@]}" 2>/dev/null)
        if [[ $first == 1 ]]; then
            printf 'arm\tmemmax\t%s\n' "$(head -1 <<<"$res")" >"$out"
            first=0
        fi
        tail -n +2 <<<"$res" | sed "s/^/${a%%|*}\t${memmax:-none}\t/" >>"$out"
    done
done

#!/usr/bin/env bash
# lu3-bench.sh <out.tsv>: the reader alone on darwin's PLE table (IQ4_NL x 160 = 90-byte rows, 16 ids per token),
# mmap faults vs readahead advice vs the row cache, cold then warm. Run under gpu.lock with nothing else running.
set -euo pipefail
W=$HOME/darwin-fork/engram-direct
ple=$HOME/darwin-fork/model/POCKET-Darwin-180B-UD-Q4_K_XL-00002-of-00004.gguf
out=${1:?out}
: >"$out"
for s in "1 400" "4 300" "16 200" "512 20" "2048 8" "4096 6"; do
    read -r tok nb <<<"$s"
    for a in "mmap" "willneed" "direct --io uring --qd 128"; do
        # shellcheck disable=SC2086 # the arm is a flag list
        nice -n 10 "${ED_BIN_DIR:-$W/build/bin}/bench-engram-cache" --file "$ple" --offs 682453280 --row-bytes 90 --rows 320001536 \
            --ids-per-token 16 --tokens "$tok" --batches "$nb" --passes 2 --threads 16 --cold --mode $a 2>/dev/null |
            tail -n +2 >>"$out"
    done
done

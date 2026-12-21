#!/usr/bin/env bash
# e2e.sh <bin> <workdir>: synthetic deepseek41 and qwen4exp models, every LLAMA_ENGRAM_DIRECT arm against the
# mapped table bit for bit (perplexity logits and a greedy completion), plus the zeroed-table control that must differ.
set -uo pipefail
bin=$1
work=$2
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$work/models" "$work/out"
cd "$work" || exit 1
fail=0

for a in deepseek41 qwen4exp; do
    if [[ ! -s models/$a-moe.gguf ]]; then
        "$bin/test-llama-archs" -a "^$a\$" -o models/ >"models/gen-$a.log" 2>&1
    fi
    if [[ ! -s models/$a-moe-zerople.gguf ]]; then
        python3 -I "$here/zero-ple.py" "models/$a-moe.gguf" "models/$a-moe-zerople.gguf" >/dev/null
    fi
done

# arm name and its environment
arms=(
    "mmap|"
    "uring-big|LLAMA_ENGRAM_DIRECT=1 LLAMA_ENGRAM_IO=uring"
    "uring-0|LLAMA_ENGRAM_DIRECT=1 LLAMA_ENGRAM_IO=uring LLAMA_ENGRAM_CACHE_ROWS=0"
    "pool-0|LLAMA_ENGRAM_DIRECT=1 LLAMA_ENGRAM_IO=pool LLAMA_ENGRAM_CACHE_ROWS=0"
    "pool-mib|LLAMA_ENGRAM_DIRECT=1 LLAMA_ENGRAM_IO=pool LLAMA_ENGRAM_CACHE_MIB=1 LLAMA_ENGRAM_DEMAND_TOKENS=0"
)

run_arm() { # model arm env
    local m=$1 arm=$2 envs=$3 name
    name=$(basename "$m" .gguf)-$arm
    # shellcheck disable=SC2086 # envs is a list of VAR=value words
    env $envs nice -n 10 "$bin/llama-perplexity" -m "$m" -f "$here/../../README.md" --lazy-mode on -t 4 -c 128 -b 128 \
        --chunks 8 -lv 4 --kl-divergence-base "out/$name.logits" >"out/$name.ppl.log" 2>&1
    # shellcheck disable=SC2086
    env $envs nice -n 10 "$bin/llama-completion" -m "$m" -f "$here/prompt.txt" --lazy-mode on -t 4 -c 256 -n 64 \
        --temp 0 -no-cnv --no-display-prompt >"out/$name.gen" 2>"out/$name.gen.log" </dev/null
}

for a in deepseek41 qwen4exp; do
    m=models/$a-moe.gguf
    for spec in "${arms[@]}"; do
        run_arm "$m" "${spec%%|*}" "${spec#*|}"
    done
    run_arm "models/$a-moe-zerople.gguf" mmap ""
    base=out/$a-moe-mmap
    if [[ ! -s out/$a-moe-zerople-mmap.logits ]] || cmp -s "$base.logits" "out/$a-moe-zerople-mmap.logits"; then
        echo "$a: CONTROL FAILED, no logits or a zeroed table gives the same logits"
        fail=1
    else
        echo "$a: control differs, the table reaches the logits"
    fi
    for spec in "${arms[@]:1}"; do
        arm=${spec%%|*}
        f=out/$a-moe-$arm
        on=$(grep -c '\[engram-direct\] .*rows of' "$f.ppl.log")
        stats=$(grep -m1 '\[engram-direct\] final' "$f.ppl.log" | sed 's/.*final: //')
        if [[ -s $f.logits && -s $f.gen ]] && cmp -s "$base.logits" "$f.logits" && cmp -s "$base.gen" "$f.gen" && [[ $on -gt 0 ]]; then
            echo "$a: $arm identical (logits $(md5sum <"$f.logits" | cut -c1-12), greedy $(md5sum <"$f.gen" | cut -c1-12)); $stats"
        else
            echo "$a: $arm DIFFERS or cache off (cache lines $on)"
            fail=1
        fi
    done
done
exit $fail

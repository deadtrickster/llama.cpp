#!/usr/bin/env bash
# One production window on lubuntu1 for ik/strix-shexp-race: the shared-expert MoE fusions (SHEXP_FIRST + MOE_SHEXP_ADD
# over the GUFO_H16 stash) against rel26. Stops darwin-fork (logged in WINDOWS.log) and starts it again on exit,
# as gate.sh does. Uses the strix-mtp bench in ~/darwin-fork/strix-mtp (pp-kl.sh, pp-rounds.sh, pp-arm.sh, *sum.py).
#
#   strix-shexp-race.sh <tag>
#
# BIN       the branch build: llama-server, llama-perplexity, test-moe-h16-det and their libs
#           (default ~/darwin-fork/strix-shexp-race/bin)
# OLD_PPL   a pre-fix llama-perplexity for the red control (optional; skipped when unset)
# LAUNCHER  where the rel26 env is read from (default ~/bin/darwin-fork-server)
# STEPS     any of "unit det kl hash speed timing" (default all)
# ROUNDS    loads per speed arm (default 3)
#
# Steps:
#   unit    test-moe-h16-det: 5 runs, 5 poisoned runs, 2 contexts; GUFO_H16_SHARED=1 with 2 contexts is the red
#           control; GUFO_H16=0 must give the same bits as =1
#   det     5 x llama-perplexity 24 x 2048 with SHEXP_FIRST + MOE_SHEXP_ADD, logits saved; the 5 files must be
#           bit-identical (md5)
#   kl      KL vs Q8 (q8.kld, sha256 prefix f83a5585b8ea): flags off (expect 0.027707 +- 0.000605) and on
#   hash    when det found differing files: two GGML_CUDA_DET_HASH runs of 4 chunks, first differing node
#   speed   pp8k / pp32k / chat_32k (S), greedy texts (D) and decode at 1 and 4 streams (M), rel26 vs the branch
#   timing  node timing (T, NODE_TIMING=3), rel26 vs the branch, one load each
set -uo pipefail

ROOT=$HOME/darwin-fork
W=$ROOT/strix-mtp
TAG=${1:?tag}
BIN=${BIN:-$ROOT/strix-shexp-race/bin}
LAUNCHER=${LAUNCHER:-$HOME/bin/darwin-fork-server}
STEPS=${STEPS:-unit det kl hash speed timing}
OUT=$W/results/shexp-$TAG
KL_REF_SHA=f83a5585b8ea
SA_ENV="LLAMA_QWEN4EXP_SHEXP_FIRST=1 GGML_HIP_MOE_SHEXP_ADD=1"

say() { echo "[shexp-race $TAG] $*" | tee -a "$OUT/summary.txt"; }

want() { [[ " $STEPS " == *" $1 "* ]]; }

restart() {
    systemctl --user reset-failed darwin-fork 2>/dev/null
    systemctl --user start darwin-fork
    echo "strix-shexp-race $TAG: darwin-fork started $(date -Is)" >>"$ROOT/WINDOWS.log"
}

# the kernel and graph flags of the production launcher (export NAME=${NAME:-value}); server and launcher keys
# stay out, llama-perplexity would parse LLAMA_ARG_* as its own arguments
rel_env() {
    sed -n 's/^export \([A-Z0-9_]*\)=\${[A-Z0-9_]*:\{0,1\}-\(.*\)}$/\1=\2/p' "$LAUNCHER" | grep -v '\$' |
        grep -E '^(GGML_|LLAMA_QWEN4EXP_|LLAMA_PLE_|LLAMA_QSA_|LLAMA_PREAD_)' | tr '\n' ' '
}

preflight() {
    local f missing=0
    for f in llama-server llama-perplexity test-moe-h16-det; do
        if [[ ! -x $BIN/$f ]]; then
            say "missing $BIN/$f"
            missing=1
        fi
    done
    ((missing == 0)) || return 1
    # a deployed copy must load its own libggml, not a dev build's (memory deployed-copy-loaded-dev-libs)
    if LD_LIBRARY_PATH=/opt/rocm/core-7.14/lib ldd "$BIN/llama-server" | grep -E 'libggml|libllama' | grep -v "$BIN" | grep -q .; then
        say "WARN: $BIN/llama-server resolves libggml/libllama outside $BIN:"
        LD_LIBRARY_PATH=/opt/rocm/core-7.14/lib ldd "$BIN/llama-server" | grep -E 'libggml|libllama' | tee -a "$OUT/summary.txt"
    fi
    local kld
    kld=$(find "$ROOT" "$W" /data/darwin-fork /mnt/data/darwin-fork -maxdepth 1 -name q8.kld 2>/dev/null | head -1)
    if [[ -z $kld ]]; then
        say "no q8.kld on this box (KL needs lubuntu1)"
        return 1
    fi
    local sha
    sha=$(sha256sum "$kld" | cut -c1-12)
    say "reference $kld sha256 $sha (expected $KL_REF_SHA)"
    [[ $sha == "$KL_REF_SHA" ]] || say "WARN: the reference is not the one the 0.027707 was measured against"
    say "rel env: $(rel_env)"
}

run_unit() {
    local name=$1 log=$OUT/unit-$1.log rc
    shift
    "$@" >"$log" 2>&1
    rc=$?
    say "unit $name: $(grep -E '^test-moe-h16-det:|GGML_ASSERT|GGML_ABORT|error' "$log" | tail -1) rc=$rc"
}

unit_in_lock() {
    local t=$BIN/test-moe-h16-det
    export LD_LIBRARY_PATH=/opt/rocm/core-7.14/lib
    run_unit repeat env GGML_HIP_MOE_SHEXP_ADD=1 "$t" --runs 5
    run_unit poison env GGML_HIP_MOE_SHEXP_ADD=1 "$t" --runs 5 --poison
    run_unit contexts2 env GGML_HIP_MOE_SHEXP_ADD=1 "$t" --runs 5 --contexts 2
    run_unit red-shared env GGML_HIP_MOE_SHEXP_ADD=1 GGML_HIP_MOE_GUFO_H16_SHARED=1 "$t" --runs 5 --contexts 2
    run_unit h16off env GGML_HIP_MOE_SHEXP_ADD=1 GGML_HIP_MOE_GUFO_H16=0 "$t" --runs 2
    local on off
    on=$(awk '/ first /{print $NF}' "$OUT/unit-repeat.log")
    off=$(awk '/ first /{print $NF}' "$OUT/unit-h16off.log")
    say "unit H16 path bit-identical to H16=0: $([[ -n $on && $on == "$off" ]] && echo yes || echo "NO ($on vs $off)")"
}

# llama-perplexity in save mode: the logits of 24 x 2048 go to a file, the md5 compares runs
det_runs() {
    local name=$1 bin=$2 n=$3 k sums=()
    for k in $(seq 1 "$n"); do
        KL_BIN=$bin KL_SAVE=$OUT/$name-$k.kld "$W/pp-kl.sh" "shexp-$TAG-$name-$k:$(rel_env) $SA_ENV" >/dev/null
        sums+=("$(md5sum <"$OUT/$name-$k.kld" | cut -c1-12)")
        rm -f "$OUT/$name-$k.kld"
    done
    local uniq
    uniq=$(printf '%s\n' "${sums[@]}" | sort -u | wc -l)
    say "det $name: ${sums[*]} -> $([[ $uniq == 1 ]] && echo "bit-identical" || echo "DIFFER ($uniq distinct)")"
    [[ $uniq == 1 ]]
}

kl_runs() {
    "$W/pp-kl.sh" "shexp-$TAG-off:$(rel_env)" "shexp-$TAG-sa:$(rel_env) $SA_ENV" >/dev/null
    local a
    for a in off sa; do
        say "kl $a: $(grep -hE 'Mean +KLD|Same top p' "$W/kl/shexp-$TAG-$a.log" | tr -s ' ' | tr '\n' ' ')"
    done
}

# two eager runs with per-node hashes; the first line that differs names the node
hash_runs() {
    local k
    for k in 1 2; do
        KL_BIN=$BIN/llama-perplexity KL_CHUNKS=4 \
            "$W/pp-kl.sh" "shexp-$TAG-hash$k:$(rel_env) $SA_ENV GGML_CUDA_DISABLE_GRAPHS=1 GGML_CUDA_DET_HASH=$OUT/hash$k.txt GGML_CUDA_DET_HASH_GRAPHS=64" >/dev/null
    done
    local first
    first=$(diff <(cut -d' ' -f1-4,6- "$OUT/hash1.txt") <(cut -d' ' -f1-4,6- "$OUT/hash2.txt") | grep -m1 '^<')
    say "hash: first differing record: ${first:-none in 4 chunks}"
}

main() {
    mkdir -p "$OUT"
    cd "$W" || return 1
    if [[ ${SHEXP_IN_LOCK:-} == 1 ]]; then
        unit_in_lock
        return
    fi
    preflight || return 1
    if [[ $(systemctl --user is-active darwin-fork) == active ]]; then
        systemctl --user stop darwin-fork
        echo "strix-shexp-race $TAG: darwin-fork stopped $(date -Is) (steps: $STEPS)" >>"$ROOT/WINDOWS.log"
    fi
    trap restart EXIT

    if want unit; then
        SHEXP_IN_LOCK=1 flock -w 7200 "$ROOT/gpu.lock" "$0" "$TAG"
    fi
    local det_ok=1
    if want det; then
        det_runs new "$BIN/llama-perplexity" 5 || det_ok=0
        if [[ -n ${OLD_PPL:-} ]]; then
            det_runs old "$OLD_PPL" 3 || true
        fi
    fi
    if want kl; then
        KL_BIN=$BIN/llama-perplexity kl_runs
    fi
    if want hash && ((det_ok == 0)); then
        hash_runs
    fi
    if want speed; then
        TAGP=$TAG ROUNDS=${ROUNDS:-3} KV_CLEAR=1 PP_BIN=$BIN/llama-server \
            ARMS="SR26 SB_sa DR26 DB DB_sa MR26 MB_sa" "$W/pp-rounds.sh"
        python3 "$W/csum.py" "$W/results" "$TAG" | tee -a "$OUT/summary.txt"
        python3 "$W/mx-sum.py" "$W/results" "$TAG" | tee -a "$OUT/summary.txt"
    fi
    if want timing; then
        TAGP=${TAG}t ROUNDS=1 KV_CLEAR=1 PP_BIN=$BIN/llama-server ARMS="TR26 TB_sa" "$W/pp-rounds.sh"
        local a
        for a in TR26 TB_sa; do
            say "node timing $a: $W/results/srv-$a-${TAG}t1.log (python3 $W/ntseg.py <log>)"
        done
    fi
    say "done $(date -Is); summary $OUT/summary.txt"
}

main "$@"

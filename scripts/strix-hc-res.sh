#!/usr/bin/env bash
# One production window on a Strix box for ik/strix-hc-res: the deferred attention-side HC residual
# (GGML_HIP_HC_RES_DEFER, exact) and the BF16 residual between combines (GGML_HIP_HC_RES_BF16, KL gate), and the
# GGML_HIP_QSA_PAD_SKIP verdict. Stops darwin-fork (logged in WINDOWS.log) and starts it again on exit, as the other
# strix gates do. Uses the strix-mtp bench in ~/darwin-fork/strix-mtp (pp-kl.sh, pp-arm.sh, depth-gate.sh, *sum.py).
# Run it on a box with q8.kld (the preflight checks; STEPS without kl elsewhere), under systemd-run so the servers
# lock their state slabs:
#
#   systemd-run --user --unit hc-res -p LimitMEMLOCK=infinity ~/darwin-fork/strix-hc-res/strix-hc-res.sh <tag>
#
# BIN       the branch build: llama-server, llama-perplexity, test-backend-ops and their libs
#           (default ~/darwin-fork/strix-hc-res/bin, staged by strix-hc-res-stage.sh)
# OLD_PPL   a llama-perplexity with the old PAD_SKIP repoint, for the red control (default: rel26's, when present)
# LAUNCHER  where the rel26 env is read from (default ~/bin/darwin-fork-server)
# STEPS     any of "tbo kl speed nt texts depth" (default all, in this order)
# ROUNDS    interleaved loads per speed arm (default 3)
#
# Steps:
#   tbo    test-backend-ops on ROCm0 with the rel26 env: QSA_PAD_SKIP (PAD_SKIP=1 must pass, the same graph computed
#          twice), HC_RES_DEFER and HC_RES_BF16 (flags off and on), HC_NORM_INJECT with DEFER; perf at 4096 rows
#   kl     KL vs Q8 24 x 2048 (q8.kld sha256 f83a5585b8ea; rel26 env 0.027707 +- 0.000605): off, DEFER (every
#          statistic equal to off), DEFER+BF16 (gate), PAD_SKIP (equal to off); OLD_PPL with PAD_SKIP, graph reuse
#          on (rel24 saw 1.40) and off (expected ~0.0277): the verdict at model scale
#   speed  pp8k / pp32k / chat_32k (S arms), rel26 / branch off / DEFER / DEFER+BF16, ROUNDS interleaved loads
#   nt     node timing at -ub 4096 (T arms, NODE_TIMING=3), one load each, opmap.py phases (hc read)
#   texts  greedy texts (D arms), 2 interleaved loads: DEFER must equal the branch with the flags off
#   depth  depth gate (r24dg procedure, depth-gate.sh) for DEFER+BF16 against rel26
set -uo pipefail

ROOT=$HOME/darwin-fork
W=$ROOT/strix-mtp
TAG=${1:?tag}
BIN=${BIN:-$ROOT/strix-hc-res/bin}
LAUNCHER=${LAUNCHER:-$HOME/bin/darwin-fork-server}
STEPS=${STEPS:-tbo kl speed nt texts depth}
ROUNDS=${ROUNDS:-3}
OUT=$W/results/hc-res-$TAG
KL_REF_SHA=f83a5585b8ea
DEFER_ENV="GGML_HIP_HC_RES_DEFER=1"
BF16_ENV="GGML_HIP_HC_RES_DEFER=1 GGML_HIP_HC_RES_BF16=1"
OLD_PPL=${OLD_PPL:-$ROOT/deploy-strix-rel26/llama-perplexity}

# arm specs for pp-arm.sh: "<arm suffix> <extra env>"; R26 is rel26's binary, B and A* run $BIN
ARMS=("R26" "B" "Ahrd $DEFER_ENV" "Ahrb $BF16_ENV")

say() { echo "[hc-res $TAG] $*" | tee -a "$OUT/summary.txt"; }

want() { [[ " $STEPS " == *" $1 "* ]]; }

STOPPED=0

stop_prod() {
    if [[ $(systemctl --user is-active darwin-fork) == active ]]; then
        systemctl --user stop darwin-fork
        STOPPED=1
        echo "strix-hc-res $TAG: darwin-fork stopped $(date -Is) ($1)" >>"$ROOT/WINDOWS.log"
    fi
}

# only a run that stopped production starts it again
restart() {
    ((STOPPED == 1)) || return 0
    systemctl --user reset-failed darwin-fork 2>/dev/null
    systemctl --user start darwin-fork
    echo "strix-hc-res $TAG: darwin-fork started $(date -Is)" >>"$ROOT/WINDOWS.log"
}

# the kernel and graph flags of the production launcher (export NAME=${NAME:-value}); server and launcher keys
# stay out, llama-perplexity would parse LLAMA_ARG_* as its own arguments
rel_env() {
    sed -n 's/^export \([A-Z0-9_]*\)=\${[A-Z0-9_]*:\{0,1\}-\(.*\)}$/\1=\2/p' "$LAUNCHER" | grep -v '\$' |
        grep -E '^(GGML_|LLAMA_QWEN4EXP_|LLAMA_PLE_|LLAMA_QSA_|LLAMA_PREAD_)' | tr '\n' ' '
}

preflight() {
    local p f missing=0
    for p in $(pgrep -f 'pp-rounds.sh|pp-arm.sh|depth-gate.sh|pp-kl.sh|morning.sh|strix-shexp-race.sh'); do
        say "ABORT: another bench is running: $(tr '\0' ' ' <"/proc/$p/cmdline" | cut -c1-120)"
        return 1
    done
    for f in llama-server llama-perplexity test-backend-ops; do
        if [[ ! -x $BIN/$f ]]; then
            say "missing $BIN/$f (strix-hc-res-stage.sh from lab2x1)"
            missing=1
        fi
    done
    ((missing == 0)) || return 1
    if [[ -f $BIN/MD5SUMS ]] && ! (cd "$BIN" && md5sum -c --quiet MD5SUMS); then
        say "ABORT: $BIN does not match its MD5SUMS"
        return 1
    fi
    # a deployed copy must load its own libggml, not a dev build's (memory deployed-copy-loaded-dev-libs)
    if LD_LIBRARY_PATH=/opt/rocm/core-7.14/lib ldd "$BIN/llama-server" | grep -E 'libggml|libllama' | grep -v "$BIN" | grep -q .; then
        say "WARN: $BIN/llama-server resolves libggml/libllama outside $BIN:"
        LD_LIBRARY_PATH=/opt/rocm/core-7.14/lib ldd "$BIN/llama-server" | grep -E 'libggml|libllama' | tee -a "$OUT/summary.txt"
    fi
    say "bin $(md5sum "$BIN/llama-server" "$BIN/libggml-hip.so" "$BIN/libllama.so" 2>/dev/null | cut -c1-8 | tr '\n' ' ')"
    say "rel env: $(rel_env)"
    if want kl; then
        local kld sha
        kld=$(find "$ROOT" "$W" /data/darwin-fork /mnt/data/darwin-fork -maxdepth 1 -name q8.kld 2>/dev/null | head -1)
        if [[ -z $kld ]]; then
            say "ABORT: no q8.kld on this box (KL runs where the reference is; STEPS without kl elsewhere)"
            return 1
        fi
        sha=$(sha256sum "$kld" | cut -c1-12)
        say "reference $kld sha256 $sha (expected $KL_REF_SHA)"
        [[ $sha == "$KL_REF_SHA" ]] || say "WARN: the reference is not the one the 0.027707 was measured against"
    fi
}

# one test-backend-ops run in gpu.lock: <name> <op> [-p params] [ENV=value ...]
tbo() {
    local name=$1 op=$2 log=$OUT/tbo-$1.txt
    shift 2
    local args=() envs=()
    if [[ ${1:-} == -p ]]; then
        args=(-p "$2")
        shift 2
    fi
    envs=("$@")
    local rel=()
    read -r -a rel <<<"$(rel_env)"
    flock -w 7200 "$ROOT/gpu.lock" env LD_LIBRARY_PATH=/opt/rocm/core-7.14/lib "${rel[@]}" "${envs[@]}" \
        timeout 3600 nice -n 19 "$BIN/test-backend-ops" -b ROCm0 -o "$op" "${args[@]}" >"$log" 2>&1
    local rc=$?
    say "tbo $name ($op ${envs[*]}) rc=$rc $(grep -E 'tests passed' "$log" | tr -s ' ') hc-res lines: $(grep -c '\[hc-res\]' "$log")"
    grep -E 'FAIL|not deterministic|ERR =|ABORT' "$log" | head -5 | tee -a "$OUT/summary.txt" >/dev/null
}

step_tbo() {
    stop_prod tbo
    tbo pad-on QSA_PAD_SKIP GGML_HIP_QSA_PAD_SKIP=1
    tbo pad-off QSA_PAD_SKIP GGML_HIP_QSA_PAD_SKIP=0
    tbo defer-off HC_RES_DEFER GGML_HIP_HC_RES_DEFER=0
    tbo defer-on HC_RES_DEFER GGML_HIP_HC_RES_DEFER=1
    tbo defer-bf16 HC_RES_DEFER GGML_HIP_HC_RES_DEFER=1 GGML_HIP_HC_RES_BF16=1
    tbo bf16-on HC_RES_BF16 GGML_HIP_HC_RES_DEFER=1 GGML_HIP_HC_RES_BF16=1
    tbo bf16-off HC_RES_BF16 GGML_HIP_HC_RES_DEFER=1 GGML_HIP_HC_RES_BF16=0
    tbo ni-defer HC_NORM_INJECT GGML_HIP_HC_RES_DEFER=1
    # per-kernel cost of the two layers at 4096 rows, us/run
    local e log rel=()
    read -r -a rel <<<"$(rel_env)"
    for e in "GGML_HIP_HC_RES_DEFER=0" "$DEFER_ENV" "$BF16_ENV"; do
        log=$OUT/perf-${e//[ =]/_}.txt
        # shellcheck disable=SC2086 # e is a list of NAME=value pairs
        flock -w 7200 "$ROOT/gpu.lock" env LD_LIBRARY_PATH=/opt/rocm/core-7.14/lib "${rel[@]}" $e \
            timeout 1800 "$BIN/test-backend-ops" perf -b ROCm0 -o HC_RES_BF16 -p 'n_tokens=4096' >"$log" 2>&1
        say "perf HC_RES_BF16 n_tokens=4096 ($e): $(grep -E 'us/run' "$log" | tr -s ' ' | cut -c1-160 | tr '\n' ' ')"
    done
}

kl_line() {
    grep -hE 'Mean +KLD|Same top p|Mean ln\(PPL' "$W/kl/$1.log" 2>/dev/null | tr -s ' ' | tr '\n' ' '
}

# every statistic llama-perplexity prints for the KL run, for an exact comparison
kl_stats() {
    sed -n '/====== Perplexity statistics/,$p' "$W/kl/$1.log" 2>/dev/null | grep -vE 'llama_perf|load time|total time|eval time|sampling time|graphs reused'
}

step_kl() {
    stop_prod kl
    local rel n
    rel=$(rel_env)
    KL_BIN=$BIN/llama-perplexity "$W/pp-kl.sh" "hr-$TAG-off:$rel" "hr-$TAG-defer:$rel $DEFER_ENV" \
        "hr-$TAG-bf16:$rel $BF16_ENV" "hr-$TAG-pad:$rel GGML_HIP_QSA_PAD_SKIP=1" >/dev/null
    for n in off defer bf16 pad; do
        say "kl $n: $(kl_line "hr-$TAG-$n")"
    done
    for n in defer pad; do
        if [[ -n $(kl_stats "hr-$TAG-off") ]] && diff <(kl_stats "hr-$TAG-off") <(kl_stats "hr-$TAG-$n") >/dev/null; then
            say "kl $n: every statistic equal to off (exact)"
        else
            say "kl $n: DIFFERS from off"
        fi
    done
    if [[ -x $OLD_PPL ]]; then
        KL_BIN=$OLD_PPL "$W/pp-kl.sh" "hr-$TAG-padold:$rel GGML_HIP_QSA_PAD_SKIP=1" \
            "hr-$TAG-padold-noreuse:$rel GGML_HIP_QSA_PAD_SKIP=1 LLAMA_GRAPH_REUSE_DISABLE=1" >/dev/null
        for n in padold padold-noreuse; do
            say "kl $n ($OLD_PPL): $(kl_line "hr-$TAG-$n")"
        done
    else
        say "kl padold: skipped, no OLD_PPL at $OLD_PPL"
    fi
}

# one load of every arm per round: <mode letter> <tag prefix> <rounds>
rounds() {
    local mode=$1 tagp=$2 n=$3 r spec arm envs
    for r in $(seq 1 "$n"); do
        for spec in "${ARMS[@]}"; do
            read -r arm envs <<<"$spec"
            # another agent's run may have restarted production between arms
            stop_prod "$mode$arm r$r"
            rm -rf "${W:?}/kvcache"
            PP_BIN=$BIN/llama-server PP_EXTRA_ENV="$envs" "$W/pp-arm.sh" "$mode$arm" "$tagp$r" ||
                say "$mode$arm $tagp$r rc=$?"
        done
    done
}

step_speed() {
    rounds S "$TAG" "$ROUNDS"
    say "speed (S arms: R26 rel26, B flags off, Ahrd DEFER, Ahrb DEFER+BF16; csum.py, median over $ROUNDS loads):"
    python3 "$W/csum.py" "$W/results" "$TAG" | tee -a "$OUT/summary.txt"
    local spec arm
    for spec in "${ARMS[@]}"; do
        read -r arm _ <<<"$spec"
        say "  S$arm compute buffers: $(grep -hE 'compute buffer size' "$W/results/srv-S$arm-${TAG}1.log" 2>/dev/null |
            grep -oE '(ROCm0|CPU|ROCm_Host)[^=]*= *[0-9.]+ MiB' | sort -u | tr -s ' ' | tr '\n' ';')"
    done
}

step_nt() {
    rounds T "${TAG}t" 1
    local spec arm
    for spec in "${ARMS[@]}"; do
        read -r arm _ <<<"$spec"
        say "node timing T$arm (ms per 2048 tokens by phase, opmap.py, prompts of 8000+ tokens):"
        python3 "$W/opmap.py" "$W/results/srv-T$arm-${TAG}t1.log" 8000 2>&1 | tee -a "$OUT/summary.txt" >/dev/null
    done
}

step_texts() {
    rounds D "${TAG}d" 2
    say "greedy texts (D arms; exact_* md5 must match between B and Ahrd):"
    python3 "$W/csum.py" "$W/results" "${TAG}d" | tee -a "$OUT/summary.txt"
}

step_depth() {
    stop_prod depth
    local rel=()
    read -r -a rel <<<"$(rel_env)"
    (
        cd "$W" || exit 1
        export "${rel[@]}"
        # PP_EXTRA_ENV reaches the rel26 arm too, which does not read these flags
        KL_BIN=$BIN/llama-perplexity PP_BIN=$BIN/llama-server PP_EXTRA_ENV="$BF16_ENV" DG_CAND_ENV="$BF16_ENV" \
            DG_BASE_ARM=R26 DG_CAND_ARM=B DG_ROUNDS=2 ./depth-gate.sh "hr${TAG}dg"
    ) >"$OUT/depth.txt" 2>&1
    say "depth gate hr${TAG}dg (DEFER+BF16 vs rel26):"
    tee -a "$OUT/summary.txt" <"$W/results/depth-hr${TAG}dg.txt" >/dev/null
}

main() {
    mkdir -p "$OUT"
    cd "$W" || return 1
    local s
    for s in $STEPS; do
        if ! declare -F "step_$s" >/dev/null; then
            echo "unknown step $s (steps: tbo kl speed nt texts depth)" >&2
            return 2
        fi
    done
    say "start $(date -Is), steps: $STEPS"
    preflight || return 1
    trap restart EXIT
    for s in $STEPS; do
        say "step $s $(date -Is)"
        "step_$s"
    done
    say "done $(date -Is); summary $OUT/summary.txt"
}

main "$@"

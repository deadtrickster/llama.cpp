#!/usr/bin/env bash
# [qsa-sel] Gate for GGML_HIP_QSA_SEL_FUSED (ik/strix-qsa-sel) on a Strix box. Run there from
# ~/darwin-fork/strix-qsa-sel after stage.sh copied the build to ./bin, under systemd-run so the servers can lock
# their state slabs:
#   systemd-run --user --unit qsa-sel -p LimitMEMLOCK=infinity -E QS_GO=1 ~/darwin-fork/strix-qsa-sel/run.sh [step ...]
# Steps, in order: tbo perf nt speed kl depth texts (default all). tbo is the exactness proof; when it fails, the run
# stops (QS_FORCE=1 goes on). Nothing here stops or starts darwin-fork: a step aborts when it is active. Every GPU
# step takes gpu.lock once (pp-arm.sh and pp-kl.sh take it themselves; this script never holds it around them).
# Results: ./results/<run>/SUMMARY.txt. Arms: R26 = deploy-strix-rel26, off = this build, on = this build + the flag.
set -uo pipefail

ROOT=$HOME/darwin-fork
QS=$ROOT/strix-qsa-sel
MTP=$ROOT/strix-mtp
BIN=$QS/bin
RUN=${QS_RUN:-$(date +%m%d-%H%M)}
OUT=$QS/results/$RUN
LOADS=${QS_LOADS:-3}
DEPTH_LOADS=${QS_DEPTH_LOADS:-2}
ROCM_LIB=/opt/rocm/core-7.14/lib

ON="GGML_HIP_QSA_SEL_FUSED=1"
# rel24-26 kernel flags that pp-kl.sh's rel18 list lacks; the KL reference 0.027707 was measured with them
R26KL="GGML_HIP_HC_UPMIX_XN=2 LLAMA_QWEN4EXP_GATE_VIEW=1 LLAMA_PLE_GATHER_SORTED=8 GGML_HIP_SKINNY_SPLIT=8"

log() { echo "$(date +%H:%M:%S) $*" | tee -a "$OUT/SUMMARY.txt"; }

# the launcher's "export NAME=${NAME:-value}" lines as NAME=value: production's env for test-backend-ops
prod_env() {
    sed -n 's/^export \([A-Z0-9_]*\)=\${[A-Z0-9_]*:\{0,1\}-\(.*\)}$/\1=\2/p' "$MTP/darwin-fork-server" | grep -v '\$'
}

# a GPU step may start: production stopped, no other server or bench, memory free
clear_to_run() {
    if [[ $(systemctl --user is-active darwin-fork) == active ]]; then
        log "ABORT: darwin-fork is active; stop it first (this script does not)"
        return 1
    fi
    if pgrep -x llama-server >/dev/null; then
        log "ABORT: a llama-server is running: $(pgrep -ax llama-server | cut -c1-100)"
        return 1
    fi
    local mem
    mem=$(awk '/^MemAvailable/{print int($2/1048576)}' /proc/meminfo)
    if ((mem < 100)); then
        log "ABORT: MemAvailable ${mem} GB < 100"
        return 1
    fi
}

# test-backend-ops under gpu.lock with production's env plus the given pairs: tbo <out> <env pairs> -- <args>
tbo() {
    local out=$1 extra=$2
    shift 3
    local envs=()
    mapfile -t envs < <(prod_env)
    # shellcheck disable=SC2086 # extra is a word list of NAME=value pairs
    flock -w 7200 "$ROOT/gpu.lock" env LD_LIBRARY_PATH="$BIN:$ROCM_LIB" "${envs[@]}" $extra timeout 7200 \
        nice -n 19 "$BIN/test-backend-ops" "$@" >"$out" 2>&1
}

# one pp-arm.sh load: arm <prefix> <cfg> <tag>; cfg R26 runs the rel26 binary, off/on this build
arm() {
    local prefix=$1 cfg=$2 tag=$3
    clear_to_run || return 1
    case "$cfg" in
    R26) (cd "$MTP" && ./pp-arm.sh "${prefix}R26" "$tag") ;;
    off) (cd "$MTP" && PP_BIN=$BIN/llama-server PP_EXTRA_ENV="" ./pp-arm.sh "${prefix}B" "$tag") ;;
    on) (cd "$MTP" && PP_BIN=$BIN/llama-server PP_EXTRA_ENV="$ON" ./pp-arm.sh "${prefix}B" "$tag") ;;
    esac
    local b=B
    [[ $cfg == R26 ]] && b=R26
    local srv=$MTP/results/srv-$prefix$b-$tag.log
    if [[ $cfg == on ]] && ! grep -q 'GGML_HIP_QSA_SEL_FUSED route' "$srv"; then
        log "WARN: $tag: no GGML_HIP_QSA_SEL_FUSED route line in $(basename "$srv"), the flag did not fuse"
    fi
}

# "N/N tests passed" and no FAIL line
all_passed() {
    awk '/tests passed/ { split($1, a, "/"); ok = a[1] == a[2] && a[2] > 0 } /FAIL/ { bad = 1 } END { exit !(ok && !bad) }' "$1"
}

# the exactness proof: fused = unfused picks and group lists at 8k/32k/128k depth, ub 4096, both key types, ties
step_tbo() {
    clear_to_run || return 1
    local depth="GGML_TEST_QSA_DEPTH=1"
    tbo "$OUT/tbo-on.log" "$depth GGML_HIP_QSA_SEL_FUSED=2" -- -b ROCm0 -o QSA_SEL_FUSED
    log "tbo QSA_SEL_FUSED flag on: rc=$? $(grep -E 'tests passed' "$OUT/tbo-on.log" | tr -s ' ')" \
        "fused launches $(grep -c 'GGML_HIP_QSA_SEL_FUSED route' "$OUT/tbo-on.log") (expect 16: every case but the two" \
        "1088-key ones, which must decline: $(grep -c 'declined.*shape or route' "$OUT/tbo-on.log") declines)"
    grep -E 'FAIL|GGML_HIP_QSA_SEL_FUSED route' "$OUT/tbo-on.log" | head -40 >>"$OUT/SUMMARY.txt"
    tbo "$OUT/tbo-off.log" "$depth" -- -b ROCm0 -o QSA_SEL_FUSED
    log "tbo QSA_SEL_FUSED flag off (both paths unfused): rc=$? $(grep -E 'tests passed' "$OUT/tbo-off.log" | tr -s ' ')"
    # the test must be able to fail: one wrong pick per row
    tbo "$OUT/tbo-break.log" "GGML_HIP_QSA_SEL_FUSED=1 GGML_HIP_QSA_SEL_FUSED_BREAK=1" -- -b ROCm0 -o QSA_SEL_FUSED
    log "tbo QSA_SEL_FUSED with one wrong pick per row (the 8 fused small cases must FAIL): $(grep -c 'QSA_SEL_FUSED(.*FAIL' "$OUT/tbo-break.log") failed cases," \
        "$(grep -E 'tests passed' "$OUT/tbo-break.log" | tr -s ' ')"
    # the ops the fused path stands in for, with the flag on (their own graphs never fuse)
    tbo "$OUT/tbo-ops.log" "$ON" -- -b ROCm0 -o 'LIGHTNING_INDEXER,TOP_K,ggml_internal_top_k_rows,QSA_LIVE_PICKS'
    log "tbo LIGHTNING_INDEXER,TOP_K,top_k_rows,QSA_LIVE_PICKS flag on: rc=$? $(grep -E 'tests passed' "$OUT/tbo-ops.log" | tr -s ' ')"
    if ! all_passed "$OUT/tbo-on.log" || ! grep -q 'GGML_HIP_QSA_SEL_FUSED route' "$OUT/tbo-on.log"; then
        log "tbo: the exactness proof failed (or never fused)"
        return 1
    fi
}

# kernel time of the selection (indexer, top-k, group lists) at ub 4096, flag off vs on
step_perf() {
    clear_to_run || return 1
    local g
    for g in 0 1; do
        tbo "$OUT/perf-$g.log" "GGML_HIP_QSA_SEL_FUSED=$g" -- perf -b ROCm0 -o QSA_SEL
        log "perf GGML_HIP_QSA_SEL_FUSED=$g:"
        grep -E 'us/run' "$OUT/perf-$g.log" | sed -E 's/ +/ /g' | tee -a "$OUT/SUMMARY.txt" >/dev/null
    done
}

# node timing at ub 4096 (pp mode, NODE_TIMING=3): ms per 2048 tokens by phase per request, and the selection's ops
step_nt() {
    local cfg srv
    for cfg in R26 off on; do
        arm T "$cfg" "qsnt${cfg}1" || return 1
        srv=$MTP/results/srv-TB-qsnt${cfg}1.log
        [[ $cfg == R26 ]] && srv=$MTP/results/srv-TR26-qsnt${cfg}1.log
        cp "$srv" "$OUT/"
        {
            echo "== node timing $cfg (opmap.py, ms per 2048 tokens)"
            python3 "$MTP/opmap.py" "$srv" 8000
            echo "-- $cfg selection ops, last node-timing block (whole run)"
            awk '/^\[node-timing periodic\]/{blk=""} {blk=blk $0 "\n"} END{printf "%s", blk}' "$srv" |
                grep -E 'LIGHTNING_INDEXER|TOP_K|indexer_sel|indexer_top_k'
        } >>"$OUT/nt.txt" 2>&1
    done
    log "nt: nt.txt (qsa indexer+select per 2048 at 32k: rel26 36-39 ms; the fused node is timed as the indexer)"
    grep -E '^==|tokens wall|qsa indexer' "$OUT/nt.txt" >>"$OUT/SUMMARY.txt"
}

# prefill tok/s: pp8k, pp32k, chat_32k, LOADS interleaved loads per arm
step_speed() {
    local l cfg
    for l in $(seq 1 "$LOADS"); do
        for cfg in R26 off on; do
            arm S "$cfg" "qss${cfg}$l" || return 1
        done
    done
    log "speed (prefill tok/s, median [min-max] over $LOADS loads, 2 requests per load):"
    python3 - "$MTP/results" <<'PY' | tee -a "$OUT/SUMMARY.txt" >/dev/null
import glob, json, os, statistics, sys
for cfg in ("R26", "off", "on"):
    rows = {}
    for f in sorted(glob.glob(os.path.join(sys.argv[1], f"res-S*-qss{cfg}[0-9]*.json"))):
        for x in json.load(open(f))[1:]:
            rows.setdefault(x["label"], []).append((x.get("timings") or {}).get("prompt_per_second") or 0)
    cells = []
    for lab in ("pp8k", "pp32k", "chat_32k"):
        v = rows.get(lab, [])
        cells.append(f"{lab} {statistics.median(v):7.1f} [{min(v):.1f}-{max(v):.1f}] n={len(v)}" if v else f"{lab} -")
    print(f"  {cfg:4s} {' | '.join(cells)}")
PY
}

# KL vs Q8 at 24 x 2048 (q8.kld sha256 f83a5585b8ea; rel24-26 0.027707 +- 0.000605). A 2048-token context has at most
# 576 pools, under the 1024 of the top-k's sort path, so the flag cannot fire here: both arms must match the reference
step_kl() {
    clear_to_run || return 1
    log "kl: q8.kld sha256 $(sha256sum "$MTP/q8.kld" 2>/dev/null | cut -c1-12)"
    (cd "$MTP" && KL_BIN=$BIN/llama-perplexity ./pp-kl.sh "qs-kl-off:$R26KL" "qs-kl-on:$R26KL $ON") |
        grep -v '^KL_DONE' | tee -a "$OUT/SUMMARY.txt" >/dev/null
}

# r24dg without its restart: teacher-forced KL at 16k/32k (on vs off, this build: exact selection gives 0.000000 and
# 100% same top), PPL on corpus-code (rel26 2.0829 / 1.5726), the fixed greedy chat-32k (F) and both needles (G)
step_depth() {
    local ctx base r cfg
    for ctx in 16384 32768; do
        clear_to_run || return 1
        base=$MTP/kl/qs-depth-$ctx.kld
        (cd "$MTP" && KL_BIN=$BIN/llama-perplexity KL_CTX=$ctx KL_UB=4096 KL_CHUNKS=1 KL_SAVE=$base \
            ./pp-kl.sh "qs-depth-$ctx-off:$R26KL" >/dev/null)
        (cd "$MTP" && KL_BIN=$BIN/llama-perplexity KL_CTX=$ctx KL_UB=4096 KL_CHUNKS=1 KL_BASE=$base \
            ./pp-kl.sh "qs-depth-$ctx-on:$R26KL $ON") | grep -v '^KL_DONE' | tee -a "$OUT/depth.txt"
        rm -f "$base"
        (cd "$MTP" && KL_BIN=$BIN/llama-perplexity KL_PPL=1 KL_CORPUS=$MTP/corpus-code.txt KL_CTX=$ctx KL_UB=4096 \
            KL_CHUNKS=2 ./pp-kl.sh "qs-ppl-$ctx-off:$R26KL" "qs-ppl-$ctx-on:$R26KL $ON") | grep -v '^KL_DONE' |
            tee -a "$OUT/depth.txt"
    done
    for r in $(seq 1 "$DEPTH_LOADS"); do
        for cfg in R26 off on; do
            arm F "$cfg" "qsdF${cfg}$r" || return 1
            arm G "$cfg" "qsdG${cfg}$r" || return 1
        done
    done
    for cfg in R26 off on; do
        python3 "$MTP/csum.py" "$MTP/results" "qsdF$cfg" | sed "s/^/F $cfg /" >>"$OUT/depth.txt"
    done
    # each needle must be recalled in every load of every arm; texts compared by md5, never printed
    python3 - "$MTP/results" <<'PY' >>"$OUT/depth.txt"
import glob, hashlib, json, os, re, sys
need = {"needle_salad": "MARIGOLD-4471", "needle_code": "AMBERWREN-5902"}
for f in sorted(glob.glob(os.path.join(sys.argv[1], "res-G*-qsdG*.json"))):
    for x in json.load(open(f))[1:]:
        t = x.get("timings") or {}
        word = need.get(x["label"])
        hit = "" if word is None else (" recalled" if word in x["text"] else " MISSING " + word)
        print("G", os.path.basename(f)[4:-5], x["label"], "pp %.1f" % (t.get("prompt_per_second") or 0),
              "acc %s/%s" % (t.get("draft_n_accepted"), t.get("draft_n")), hashlib.md5(x["text"].encode()).hexdigest()[:8] + hit)
PY
    log "depth: depth.txt"
    tee -a "$OUT/SUMMARY.txt" <"$OUT/depth.txt" >/dev/null
    if grep -q 'MISSING' "$OUT/depth.txt"; then
        log "depth: a needle was not recalled"
    fi
}

# greedy texts at one stream (D mode), DEPTH_LOADS interleaved loads: on must equal off request by request
step_texts() {
    local l cfg
    for l in $(seq 1 "$DEPTH_LOADS"); do
        for cfg in R26 off on; do
            arm D "$cfg" "qstx${cfg}$l" || return 1
        done
    done
    for cfg in R26 off on; do
        python3 "$MTP/csum.py" "$MTP/results" "qstx$cfg" | sed "s/^/$cfg /" >>"$OUT/texts.txt"
    done
    log "texts: texts.txt (md5 per request: on = off is the expectation, R26 for the record)"
    tee -a "$OUT/SUMMARY.txt" <"$OUT/texts.txt" >/dev/null
}

main() {
    if [[ ${QS_GO:-0} != 1 ]]; then
        echo "set QS_GO=1 once the box is handed over (darwin-fork stopped, no other bench)" >&2
        exit 2
    fi
    mkdir -p "$OUT"
    cd "$QS" || exit 1
    local steps=("$@")
    ((${#steps[@]})) || steps=(tbo perf nt speed kl depth texts)
    log "run $RUN, $(cat "$BIN/SOURCE_REV" 2>/dev/null), llama-server $(md5sum "$BIN/llama-server" | cut -c1-8)," \
        "libggml-hip $(md5sum "$BIN/libggml-hip.so" | cut -c1-8), steps ${steps[*]}"
    log "cmdline: $(grep -o 'iommu=[a-z]*' /proc/cmdline | tr '\n' ' ') uptime: $(uptime | cut -c1-60)"
    local s
    for s in "${steps[@]}"; do
        if ! declare -F "step_$s" >/dev/null; then
            log "unknown step $s (steps: tbo perf nt speed kl depth texts)"
            return 2
        fi
    done
    for s in "${steps[@]}"; do
        log "step $s"
        if ! "step_$s"; then
            log "step $s stopped"
            if [[ $s == tbo && ${QS_FORCE:-0} != 1 ]]; then
                log "stopping the run: the fused selection is not exact"
                return 1
            fi
        fi
    done
    log "done"
}

main "$@"

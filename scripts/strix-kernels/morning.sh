#!/usr/bin/env bash
# [skinny] Morning gate for the ik/strix-kernels flags on lubuntu1 (gfx1151). Run on lubuntu1 from
# ~/darwin-fork/strix-kernels after stage.sh copied the build to ./bin:
#   SK_GO=1 ./morning.sh [step ...]   steps: tbo bits perf nt kl texts conc depth (default: all, in that order)
# Every GPU step takes gpu.lock once (pp-arm.sh and pp-kl.sh take it themselves; this script never holds it
# around them). Nothing here stops or starts darwin-fork: a step aborts when it is active. Results: ./results/<run>.
# The depth step runs r24dg's checks itself, since depth-gate.sh restarts darwin-fork and passes no candidate env.
set -uo pipefail

ROOT=$HOME/darwin-fork
SK=$ROOT/strix-kernels
MTP=$ROOT/strix-mtp
BIN=$SK/bin
RUN=${SK_RUN:-$(date +%m%d-%H%M)}
OUT=$SK/results/$RUN
LOADS=${SK_LOADS:-2}
export LD_LIBRARY_PATH=$BIN:/opt/rocm/core-7.14/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}

# the flag sets; FN_FUSE=1 sizes the norm's q8_1 scratch for SKINNY_M32's widths
WIDE="GGML_HIP_HC_DEC_WIDE=1"
MQ8="GGML_HIP_SKINNY_M32=1 GGML_HIP_FN_FUSE=1"
# the f16 router copy up to 32 rows, read by the skinny float kernel
FLT="GGML_HIP_SKINNY_FLOAT=1 LLAMA_QWEN4EXP_ROUTER_ROWS=32"
RTE="GGML_HIP_ROUTE_FUSED=1"
CAND="$WIDE $MQ8 $FLT $RTE"
# every path on at every width it takes, for the kernel tests
ALL="$CAND GGML_HIP_HC_DEC=1 GGML_HIP_HC_DEC_WIDE_MAX=128 GGML_HIP_SKINNY_M32_MAX=128 GGML_HIP_SKINNY_FLOAT_MIN=1
GGML_HIP_SKINNY_FLOAT_MAX=128 GGML_HIP_ROUTE_FUSED_MAX=128"
# rel24-26 kernel flags that pp-kl.sh's rel18 list lacks
R26KL="GGML_HIP_HC_UPMIX_XN=2 LLAMA_QWEN4EXP_GATE_VIEW=1 LLAMA_PLE_GATHER_SORTED=8 GGML_HIP_SKINNY_SPLIT=8"

log() { echo "$(date +%H:%M:%S) $*" | tee -a "$OUT/morning.log"; }

# a GPU step may start: production stopped, no other server, memory free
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

# one gpu.lock step: locked "<VAR=value ...>" command args...
locked() {
    local envs=$1
    shift
    # shellcheck disable=SC2086 # the flag sets are word lists on purpose
    env $envs flock -w 7200 "$ROOT/gpu.lock" "$@"
}

# test-backend-ops: the new cases with every flag off (the cases themselves), then with every path on
step_tbo() {
    local ops='MUL_MAT,HC_DEC,ROUTE_FUSED,TOPK_MOE'
    # the 2D cases at the skinny shapes; other MUL_MAT cases are upstream's
    local p='(type_b=f32,m=[0-9]+,n=[0-9]+,k=[0-9]+,bs=\[1,1\],nr=\[1,1\],per=\[0,1,2,3\],k_v=0,o=1,|n_embd|n_expert|ne=)'
    clear_to_run || return 1
    log "tbo: flags off"
    locked "" "$BIN/test-backend-ops" -b ROCm0 -o "$ops" -p "$p" >"$OUT/tbo-off.log" 2>&1
    log "tbo off rc=$? $(grep -E 'tests passed|FAIL' "$OUT/tbo-off.log" | tail -2 | tr '\n' ' ')"
    log "tbo: every skinny path on"
    locked "$ALL GGML_HIP_SKINNY_DEBUG=1 GGML_HIP_HC_DEC_DEBUG=1" "$BIN/test-backend-ops" -b ROCm0 -o "$ops" -p "$p" \
        >"$OUT/tbo-on.log" 2>&1
    log "tbo on rc=$? $(grep -E 'tests passed|FAIL' "$OUT/tbo-on.log" | tail -2 | tr '\n' ' ')"
    log "tbo dispatch: $(grep -c '^\[skinny\]' "$OUT/tbo-on.log") skinny lines, $(grep -c 'hc_dec: fused' "$OUT/tbo-on.log") hc_dec lines"
    grep -E 'FAIL' "$OUT/tbo-on.log" | head -20 | tee -a "$OUT/morning.log"
}

# ROUTE_FUSED against its unfused twin (bit-equal ids and weights), and column bits across widths
step_bits() {
    clear_to_run || return 1
    local twin="GGML_HIP_SKINNY_FLOAT=1 GGML_HIP_SKINNY_FLOAT_MIN=1"
    locked "$twin" "$BIN/test-skinny-bits" route >"$OUT/bits-route-unfused.log" 2>&1
    locked "$twin $RTE" "$BIN/test-skinny-bits" route >"$OUT/bits-route-fused.log" 2>&1
    if diff "$OUT/bits-route-unfused.log" "$OUT/bits-route-fused.log" >"$OUT/bits-route.diff"; then
        log "bits route: fused = unfused at every width ($(grep -c '^route' "$OUT/bits-route-fused.log") lines)"
    else
        log "bits route: DIFFER, see bits-route.diff"
    fi
    locked "$MQ8 $twin" "$BIN/test-skinny-bits" width 1 >"$OUT/bits-width-on.log" 2>&1
    log "bits width on rc=$? $(grep -cE ' ok$' "$OUT/bits-width-on.log") ok, $(grep -c ' FAIL$' "$OUT/bits-width-on.log") FAIL (q8_0 below 9 columns is MMVQ: FAIL expected there)"
    locked "" "$BIN/test-skinny-bits" width 9 >"$OUT/bits-width-off.log" 2>&1
    log "bits width off (stock paths, for the record) $(grep -cE ' ok$' "$OUT/bits-width-off.log") ok, $(grep -c ' FAIL$' "$OUT/bits-width-off.log") FAIL"
}

# kernel timing at the darwin shapes: stock vs each flag, and the K-split target sweep
step_perf() {
    clear_to_run || return 1
    local p='(type_b=f32,m=[0-9]+,n=(1|5|8|9|12|16|20|24|32|64|128),k=[0-9]+,bs=\[1,1\],nr=\[1,1\],per=\[0,1,2,3\],k_v=0,o=1,|n_embd|n_expert)'
    local arm envs
    for arm in off:"" mq8:"$MQ8" flt:"GGML_HIP_SKINNY_FLOAT=1 GGML_HIP_SKINNY_FLOAT_MIN=1" wide:"GGML_HIP_HC_DEC=1 $WIDE" \
        hcdec:"GGML_HIP_HC_DEC=1" rte:"$RTE" blk64:"$ALL GGML_HIP_SKINNY_BLOCKS=64" blk128:"$ALL GGML_HIP_SKINNY_BLOCKS=128" \
        all:"$ALL"; do
        envs=${arm#*:}
        locked "$envs" "$BIN/test-backend-ops" perf -b ROCm0 -o 'MUL_MAT,HC_DEC,ROUTE_FUSED' -p "$p" >"$OUT/perf-${arm%%:*}.log" 2>&1
        log "perf ${arm%%:*} rc=$?"
    done
    python3 - "$OUT" <<'PY' | tee "$OUT/perf-table.txt"
import glob, os, re, sys
d = sys.argv[1]
arms = [os.path.basename(f)[5:-4] for f in sorted(glob.glob(os.path.join(d, "perf-*.log")))]
us = {}
for a in arms:
    for line in open(os.path.join(d, f"perf-{a}.log"), errors="replace"):
        m = re.match(r"\s+(\S+\(.*\))\s+\d+ runs -\s+([\d.]+) us/run", line)
        if m:
            us.setdefault(m.group(1), {})[a] = float(m.group(2))
print("case".ljust(110), " ".join(a.rjust(8) for a in arms))
for case, v in us.items():
    print(case[:110].ljust(110), " ".join(("%8.1f" % v[a]) if a in v else "       -" for a in arms))
PY
}

# node timing: 1 stream (5-row verify) and 4 streams (16 rows at rel26's depth 4,3,3,3; 20 rows at depth 4)
step_nt() {
    local cfg envs
    for cfg in off:"" cand:"$CAND" wide:"$WIDE" mq8:"$MQ8" flt:"$FLT" rte:"$RTE"; do
        envs=${cfg#*:}
        clear_to_run || return 1
        (cd "$MTP" && PP_BIN=$BIN/llama-server PP_EXTRA_ENV="$envs GGML_HIP_SKINNY_DEBUG=1" ./pp-arm.sh DB_nr5 "skn${cfg%%:*}1")
        (cd "$MTP" && PP_BIN=$BIN/llama-server CONC_N=4 CONC_LEVELS=4 \
            PP_EXTRA_ENV="$envs GGML_HIP_NODE_TIMING=2 GGML_HIP_NODE_TIMING_ROWS=16-16" ./pp-arm.sh YB "skn16${cfg%%:*}1")
        (cd "$MTP" && PP_BIN=$BIN/llama-server CONC_N=4 CONC_LEVELS=4 \
            PP_EXTRA_ENV="$envs LLAMA_MTP_GROUP_DEPTH=4,4,4,4 GGML_HIP_NODE_TIMING=2 GGML_HIP_NODE_TIMING_ROWS=20-20" \
            ./pp-arm.sh YB "skn20${cfg%%:*}1")
        log "nt ${cfg%%:*} done"
    done
    local f w
    for f in "$MTP"/results/srv-DB_nr5-skn*1.log "$MTP"/results/srv-YB-skn16*1.log "$MTP"/results/srv-YB-skn20*1.log; do
        [[ -f $f ]] || continue
        w=r5
        [[ $f == *skn16* ]] && w=r16
        [[ $f == *skn20* ]] && w=r20
        {
            echo "== $(basename "$f")"
            python3 "$MTP/ntlast.py" "$f" "MUL_MAT/q8_0/$w/n248320k2560" 40
        } >>"$OUT/nt.txt" 2>&1
        cp "$f" "$OUT/"
    done
    log "nt: tables in nt.txt (node-ms/graph is the number; per-op lines say which kernel moved)"
}

# KL vs the Q8 reference at 24 x 2048: ub 2048 (prefill, the flags must not move it) and ub 20 (every ubatch is a
# 20-row graph, where the skinny paths run)
step_kl() {
    local ub
    for ub in 2048 20; do
        (cd "$MTP" && KL_BIN=$BIN/llama-perplexity KL_UB=$ub ./pp-kl.sh "skn-kl$ub-off:$R26KL" "skn-kl$ub-cand:$R26KL $CAND") |
            tee -a "$OUT/kl.txt"
    done
    log "kl: rel24-26 reference 0.027707 +- 0.000605 (bin-rel24/25, ub 2048); $(grep -c 'Mean' "$OUT/kl.txt") lines in kl.txt"
}

# greedy texts at one stream (D mode) against rel26, interleaved loads
step_texts() {
    local l cfg
    for l in $(seq 1 "$LOADS"); do
        for cfg in R26:"" off:"" cand:"$CAND" wide:"$WIDE" mq8:"$MQ8" rte:"$RTE"; do
            clear_to_run || return 1
            if [[ ${cfg%%:*} == R26 ]]; then
                (cd "$MTP" && ./pp-arm.sh DR26 "sktxR26$l")
            else
                (cd "$MTP" && PP_BIN=$BIN/llama-server PP_EXTRA_ENV="${cfg#*:}" ./pp-arm.sh DB "sktx${cfg%%:*}$l")
            fi
        done
    done
    for cfg in R26 off cand wide mq8 rte; do
        echo "== $cfg" >>"$OUT/texts.txt"
        python3 "$MTP/csum.py" "$MTP/results" "sktx$cfg" >>"$OUT/texts.txt"
    done
    log "texts: texts.txt (md5 per request; at one stream only ROUTE_FUSED changes the router arithmetic)"
}

# aggregate decode at 1-4 streams, interleaved loads
step_conc() {
    local l cfg
    for l in $(seq 1 "$LOADS"); do
        for cfg in R26:"" off:"" cand:"$CAND"; do
            clear_to_run || return 1
            if [[ ${cfg%%:*} == R26 ]]; then
                (cd "$MTP" && CONC_N=4 ./pp-arm.sh YR26 "skcR26$l")
            else
                (cd "$MTP" && PP_BIN=$BIN/llama-server CONC_N=4 PP_EXTRA_ENV="${cfg#*:}" ./pp-arm.sh YB "skc${cfg%%:*}$l")
            fi
        done
    done
    python3 - "$MTP/results" <<'PY' | tee "$OUT/conc.txt"
import glob, json, os, re, sys
for f in sorted(glob.glob(os.path.join(sys.argv[1], "res-Y*-skc*.json"))):
    rows = json.load(open(f))
    agg = {}
    for r in rows[1:]:
        if "agg_decode" in r:
            agg.setdefault(r["label"], []).append("%d:%.1f" % (r["n"], r["agg_decode"]))
    print(os.path.basename(f), " | ".join(f"{k} {' '.join(v)}" for k, v in agg.items()))
PY
}

# the r24dg checks without its restart: teacher-forced KL at 16k and 32k (candidate vs this build with the flags off),
# PPL on corpus-code, and the fixed greedy chat-32k (F) and needle (G) requests, off and candidate, interleaved
step_depth() {
    local ctx base r cfg
    for ctx in 16384 32768; do
        base=$MTP/kl/skn-depth-$ctx.kld
        (cd "$MTP" && KL_BIN=$BIN/llama-perplexity KL_CTX=$ctx KL_UB=4096 KL_CHUNKS=1 KL_SAVE=$base \
            ./pp-kl.sh "skn-depth-$ctx-off:$R26KL" >/dev/null)
        (cd "$MTP" && KL_BIN=$BIN/llama-perplexity KL_CTX=$ctx KL_UB=4096 KL_CHUNKS=1 KL_BASE=$base \
            ./pp-kl.sh "skn-depth-$ctx-cand:$R26KL $CAND") | tee -a "$OUT/depth.txt"
        rm -f "$base"
        (cd "$MTP" && KL_BIN=$BIN/llama-perplexity KL_PPL=1 KL_CORPUS=$MTP/corpus-code.txt KL_CTX=$ctx KL_UB=4096 KL_CHUNKS=2 \
            ./pp-kl.sh "skn-ppl-$ctx-off:$R26KL" "skn-ppl-$ctx-cand:$R26KL $CAND") | tee -a "$OUT/depth.txt"
    done
    for r in $(seq 1 "$LOADS"); do
        for cfg in off:"" cand:"$CAND"; do
            clear_to_run || return 1
            (cd "$MTP" && PP_BIN=$BIN/llama-server PP_EXTRA_ENV="${cfg#*:}" ./pp-arm.sh FB "skdF${cfg%%:*}$r")
            (cd "$MTP" && PP_BIN=$BIN/llama-server PP_EXTRA_ENV="${cfg#*:}" ./pp-arm.sh GB "skdG${cfg%%:*}$r")
        done
    done
    for cfg in skdFoff skdFcand skdGoff skdGcand; do
        echo "== $cfg" >>"$OUT/depth.txt"
        python3 "$MTP/csum.py" "$MTP/results" "$cfg" >>"$OUT/depth.txt"
    done
    log "depth: depth.txt (needles MARIGOLD-4471 / AMBERWREN-5902 must appear in every G text; F md5 off vs cand)"
}

main() {
    # lubuntu1 runs the Strix agent's overnight flag matrix; this takes the GPU only after the box is handed over
    if [[ ${SK_GO:-0} != 1 ]]; then
        echo "set SK_GO=1 once lubuntu1 is handed over (the overnight matrix reported, darwin-fork stopped)" >&2
        exit 2
    fi
    mkdir -p "$OUT"
    cd "$SK" || exit 1
    log "run $RUN, bin $(md5sum "$BIN/llama-server" | cut -c1-8), steps ${*:-all}"
    local steps=("$@")
    ((${#steps[@]})) || steps=(tbo bits perf nt kl texts conc depth)
    local s
    for s in "${steps[@]}"; do
        "step_$s" || log "step $s stopped"
    done
    log "done"
}

main "$@"

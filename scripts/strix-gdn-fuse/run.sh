#!/usr/bin/env bash
# [gdn-inproj-conv] Gate and speed run for GGML_HIP_GDN_INPROJ_CONV on a Strix box (gfx1151). Run from
# ~/darwin-fork/strix-gdn-fuse after stage.sh copied the build to ./bin:
#   GF_GO=1 ./run.sh [step ...]   steps: tbo perf nt speed kl depth (default: all, in that order)
# Every GPU step takes gpu.lock once (pp-arm.sh and pp-kl.sh take it themselves; this script never holds it around
# them). A step aborts while darwin-fork is active; GF_STOP_PROD=1 stops it once and starts it again at exit, logged
# in WINDOWS.log. Results: ./results/<run>/run.log and one file per step.
# Arms: R26 = deploy-strix-rel26, off = this build with the flag unset, on = this build with the flag set.
set -uo pipefail

ROOT=$HOME/darwin-fork
GF=$ROOT/strix-gdn-fuse
MTP=$ROOT/strix-mtp
BIN=$GF/bin
RUN=${GF_RUN:-$(date +%m%d-%H%M)}
OUT=$GF/results/$RUN
LOADS=${GF_LOADS:-3}
DEPTH_LOADS=${GF_DEPTH_LOADS:-2}
FLAG=GGML_HIP_GDN_INPROJ_CONV
export LD_LIBRARY_PATH=$BIN:/opt/rocm/core-7.14/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}

log() { echo "$(date +%H:%M:%S) $*" | tee -a "$OUT/run.log"; }

# the launcher's "export NAME=${NAME:-value}" lines as NAME=value: production's env for the tools that do not go
# through the launcher (test-backend-ops, llama-perplexity)
prod_env() {
    sed -n 's/^export \([A-Z0-9_]*\)=\${[A-Z0-9_]*:\{0,1\}-\(.*\)}$/\1=\2/p' "$MTP/darwin-fork-server" | grep -v '\$'
}

STOPPED=0

start_prod() {
    if ((STOPPED == 0)); then
        return 0
    fi
    systemctl --user reset-failed darwin-fork 2>/dev/null
    systemctl --user start darwin-fork
    echo "strix-gdn-fuse: darwin-fork started $(date -Is) by run.sh $RUN" >>"$ROOT/WINDOWS.log"
}

# a GPU step may start: production stopped, no other server, memory free
clear_to_run() {
    if [[ $(systemctl --user is-active darwin-fork) == active ]]; then
        if [[ ${GF_STOP_PROD:-0} != 1 ]]; then
            log "ABORT: darwin-fork is active (GF_STOP_PROD=1 lets this run stop it)"
            return 1
        fi
        systemctl --user stop darwin-fork
        STOPPED=1
        echo "strix-gdn-fuse: darwin-fork stopped $(date -Is) by run.sh $RUN" >>"$ROOT/WINDOWS.log"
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

# locked "<NAME=VALUE ...>" cmd...: one gpu.lock step with production's env plus the given pairs
locked() {
    local extra=$1
    shift
    local envs=()
    mapfile -t envs < <(prod_env)
    local more=()
    read -r -a more <<<"$extra"
    flock -w 7200 "$ROOT/gpu.lock" env "${envs[@]}" "${more[@]}" "$@"
}

# test-backend-ops: the GDN_INPROJ_CONV cases against the CPU with the flag off, on, and on with the bit comparison
# against the unfused kernels; the unfused state conv cases with the flag on (the conv op itself must not change)
step_tbo() {
    clear_to_run || return 1
    local m
    for m in 0 1 2; do
        locked "$FLAG=$m" timeout 3600 "$BIN/test-backend-ops" -b ROCm0 -o GDN_INPROJ_CONV >"$OUT/tbo-$m.log" 2>&1
        log "tbo GDN_INPROJ_CONV $FLAG=$m rc=$? $(grep -E 'tests passed' "$OUT/tbo-$m.log" | tr -s ' ')" \
            "fused: $(grep -c '\[gdn-inproj-conv\] fused' "$OUT/tbo-$m.log")" \
            "declined: $(grep '\[gdn-inproj-conv\] declined' "$OUT/tbo-$m.log" | cut -d: -f2- | tr '\n' ';')"
        grep -E 'FAIL' "$OUT/tbo-$m.log" | head -10 | tee -a "$OUT/run.log"
    done
    # every compare line must say 0 values / 0 bits differ, for the outputs and the cells
    log "tbo compare: $(grep -c '\[gdn-inproj-conv\] compare' "$OUT/tbo-2.log") lines," \
        "$(grep '\[gdn-inproj-conv\] compare' "$OUT/tbo-2.log" | grep -vc 'out 0 values / 0 bits differ of [0-9]*, cells 0 / 0 of')" \
        "with a difference"
    grep '\[gdn-inproj-conv\] compare' "$OUT/tbo-2.log" | head -12 | tee -a "$OUT/run.log"
    locked "$FLAG=1" timeout 3600 "$BIN/test-backend-ops" -b ROCm0 -o SSM_CONV_STATE >"$OUT/tbo-state.log" 2>&1
    log "tbo SSM_CONV_STATE $FLAG=1 rc=$? $(grep -E 'tests passed' "$OUT/tbo-state.log" | tr -s ' ')"
}

# the fused GEMM against the GEMM plus the conv kernel at ub 4096 (us/run, the whole test graph)
step_perf() {
    clear_to_run || return 1
    local m r
    for r in 1 2 3; do
        for m in 0 1; do
            locked "$FLAG=$m" timeout 1800 "$BIN/test-backend-ops" perf -b ROCm0 -o GDN_INPROJ_CONV \
                >"$OUT/perf-$m-$r.log" 2>&1
            log "perf $FLAG=$m r$r: $(grep -E 'us/run' "$OUT/perf-$m-$r.log" | tr -s ' ' | cut -c1-200)"
        done
    done
}

# per-node timing at ub 4096 (pp-arm T mode: pp8k x2, pp32k x2, chat_32k x2 under GGML_HIP_NODE_TIMING=3)
step_nt() {
    local cfg
    for cfg in R26 off on; do
        clear_to_run || return 1
        case $cfg in
        R26) (cd "$MTP" && ./pp-arm.sh TR26 "gfnt$cfg") ;;
        off) (cd "$MTP" && PP_BIN=$BIN/llama-server PP_EXTRA_ENV="" ./pp-arm.sh TB "gfnt$cfg") ;;
        on) (cd "$MTP" && PP_BIN=$BIN/llama-server PP_EXTRA_ENV="$FLAG=1" ./pp-arm.sh TB "gfnt$cfg") ;;
        esac
        log "nt $cfg rc=$?"
    done
    local f
    for f in "$MTP/results/srv-TR26-gfntR26.log" "$MTP/results/srv-TB-gfntoff.log" "$MTP/results/srv-TB-gfnton.log"; do
        [[ -f $f ]] || continue
        cp "$f" "$OUT/"
        {
            echo "== $(basename "$f") fused: $(grep -c '\[gdn-inproj-conv\] fused' "$f")" \
                "declined: $(grep '\[gdn-inproj-conv\] declined' "$f" | cut -d: -f2- | tr '\n' ';')"
            python3 - "$f" <<'PY'
import re, sys
# cumulative node totals at the last dump: the qkv GEMM and the conv, or the fused pair, per layer-ubatch and per
# 2048 tokens (36 GDN layers per 4096-token ubatch)
last, cur = {}, None
for line in open(sys.argv[1], errors="replace"):
    if line.startswith("[node-timing periodic]"):
        cur = {}
        continue
    m = re.match(r"\s+(.+?)\s+([\d.]+) ms\s+(\d+) x", line)
    if m and cur is not None:
        cur[m.group(1)] = (float(m.group(2)), int(m.group(3)))
        continue
    if cur is not None:
        last, cur = cur, None
if cur:
    last = cur
rows = [("qkv GEMM", r"^MUL_MAT/q8_0/r4096/n10240k2560$"),
        ("conv+silu", r"^FUSED SSM_CONV\+UNARY:SILU .*\[10240,4096,1\]"),
        ("qkv GEMM+conv fused", r"^FUSED MUL_MAT\+.*SSM_CONV.*\[10240,4096,1\]"),
        ("z GEMM", r"^MUL_MAT/q8_0/r4096/n6144k2560$")]
tot = {}
for name, rx in rows:
    ms = sum(v[0] for k, v in last.items() if re.search(rx, k))
    n = sum(v[1] for k, v in last.items() if re.search(rx, k))
    if n:
        tot[name] = ms / n
        print(f"  {name:22s} {ms / n:7.3f} ms/ea  {n:5d} x  {ms / n * 18:7.1f} ms per 2048")
pair = tot.get("qkv GEMM+conv fused", tot.get("qkv GEMM", 0) + tot.get("conv+silu", 0))
print(f"  {'qkv + conv':22s} {pair:7.3f} ms/ea {'':8s} {pair * 18:7.1f} ms per 2048")
PY
            python3 "$MTP/opmap.py" "$f" 30000
        } >>"$OUT/nt.txt" 2>&1
    done
    log "nt: nt.txt (qkv + conv per layer-ubatch; opmap phases per 32k request)"
}

# pp8k x2, pp32k x2, chat_32k x2 per load, R26 / off / on interleaved over LOADS loads
step_speed() {
    local l cfg
    for l in $(seq 1 "$LOADS"); do
        for cfg in R26 off on; do
            clear_to_run || return 1
            case $cfg in
            R26) (cd "$MTP" && ./pp-arm.sh SR26 "gfs$cfg$l") ;;
            off) (cd "$MTP" && PP_BIN=$BIN/llama-server PP_EXTRA_ENV="" ./pp-arm.sh SB "gfs$cfg$l") ;;
            on) (cd "$MTP" && PP_BIN=$BIN/llama-server PP_EXTRA_ENV="$FLAG=1" ./pp-arm.sh SB "gfs$cfg$l") ;;
            esac
            log "speed $cfg load $l rc=$?"
        done
    done
    log "on-arm logs: fused lines $(cat "$MTP"/results/srv-SB-gfson*.log 2>/dev/null | grep -c '\[gdn-inproj-conv\] fused')," \
        "declined: $(cat "$MTP"/results/srv-SB-gfson*.log 2>/dev/null | grep '\[gdn-inproj-conv\] declined' | sort -u |
            cut -d: -f2- | tr '\n' ';')"
    python3 - "$MTP/results" <<'PY' | tee "$OUT/speed.txt" | tee -a "$OUT/run.log"
import glob, json, os, statistics, sys
res = sys.argv[1]
print("tok/s, median [min-max] over loads x 2 requests")
for cfg, arm in (("R26", "SR26"), ("off", "SB"), ("on", "SB")):
    rows = {}
    for f in sorted(glob.glob(os.path.join(res, f"res-{arm}-gfs{cfg}[0-9]*.json"))):
        for x in json.load(open(f))[1:]:
            rows.setdefault(x["label"], []).append(x["timings"].get("prompt_per_second") or 0)
    cells = []
    for lab in ("pp8k", "pp32k", "chat_32k"):
        v = rows.get(lab, [])
        cells.append(f"{lab} {statistics.median(v):7.1f} [{min(v):.1f}-{max(v):.1f}] n={len(v)}" if v else f"{lab} -")
    print(f"  {cfg:4s} {' | '.join(cells)}")
PY
}

# KL vs the Q8 reference at 24 x 2048 (q8.kld f83a5585b8ea: 0.027707 +- 0.000605); off, on and the compare mode
# must print the same digits, and every compare line 0 differences
step_kl() {
    local envs
    envs=$(prod_env | tr '\n' ' ')
    (cd "$MTP" && KL_BIN=$BIN/llama-perplexity ./pp-kl.sh "gf-kl-off:$envs" "gf-kl-on:$envs $FLAG=1" \
        "gf-kl-cmp:$envs $FLAG=2") | grep -v '^KL_DONE' | tee -a "$OUT/kl.txt" | tee -a "$OUT/run.log"
    cp "$MTP"/kl/gf-kl-{off,on,cmp}.log "$OUT/" 2>/dev/null
    log "kl cmp: $(grep -c '\[gdn-inproj-conv\] compare' "$MTP/kl/gf-kl-cmp.log") compare lines, last:" \
        "$(grep '\[gdn-inproj-conv\] compare' "$MTP/kl/gf-kl-cmp.log" | tail -1)"
}

# the r24dg checks without its restart: teacher-forced KL at 16k and 32k (on vs off, same build), PPL on
# corpus-code, and the fixed greedy chat-32k (F) and needle (G) requests, off and on, interleaved
step_depth() {
    local envs ctx base r cfg
    envs=$(prod_env | tr '\n' ' ')
    for ctx in 16384 32768; do
        clear_to_run || return 1
        base=$MTP/kl/gf-depth-$ctx.kld
        (cd "$MTP" && KL_BIN=$BIN/llama-perplexity KL_CTX=$ctx KL_UB=4096 KL_CHUNKS=1 KL_SAVE=$base \
            ./pp-kl.sh "gf-depth-$ctx-off:$envs" >/dev/null)
        (cd "$MTP" && KL_BIN=$BIN/llama-perplexity KL_CTX=$ctx KL_UB=4096 KL_CHUNKS=1 KL_BASE=$base \
            ./pp-kl.sh "gf-depth-$ctx-on:$envs $FLAG=1") | grep -v '^KL_DONE' | tee -a "$OUT/depth.txt"
        rm -f "$base"
        (cd "$MTP" && KL_BIN=$BIN/llama-perplexity KL_PPL=1 KL_CORPUS=$MTP/corpus-code.txt KL_CTX=$ctx KL_UB=4096 \
            KL_CHUNKS=2 ./pp-kl.sh "gf-ppl-$ctx-off:$envs" "gf-ppl-$ctx-on:$envs $FLAG=1") | grep -v '^KL_DONE' |
            tee -a "$OUT/depth.txt"
    done
    for r in $(seq 1 "$DEPTH_LOADS"); do
        for cfg in off on; do
            clear_to_run || return 1
            local extra=""
            [[ $cfg == on ]] && extra="$FLAG=1"
            (cd "$MTP" && PP_BIN=$BIN/llama-server PP_EXTRA_ENV="$extra" ./pp-arm.sh FB "gfdF$cfg$r")
            (cd "$MTP" && PP_BIN=$BIN/llama-server PP_EXTRA_ENV="$extra" ./pp-arm.sh GB "gfdG$cfg$r")
        done
    done
    for cfg in gfdFoff gfdFon gfdGoff gfdGon; do
        echo "== $cfg" >>"$OUT/depth.txt"
        python3 "$MTP/csum.py" "$MTP/results" "$cfg" >>"$OUT/depth.txt"
    done
    log "depth: depth.txt (KL on vs off 0 when bit-exact; F md5 off = on; needles MARIGOLD-4471 / AMBERWREN-5902 in every G text)"
}

preflight() {
    local f
    for f in llama-server llama-perplexity test-backend-ops libggml-hip.so libllama.so; do
        if [[ ! -e $BIN/$f ]]; then
            log "ABORT: $BIN/$f missing (stage.sh from lab2x1)"
            return 1
        fi
    done
    if ! (cd "$BIN" && md5sum -c --quiet MD5SUMS); then
        log "ABORT: bin does not match MD5SUMS"
        return 1
    fi
    if ldd "$BIN/llama-server" | grep -E 'libggml|libllama' | grep -v "$BIN" >/dev/null; then
        log "ABORT: llama-server resolves ggml/llama outside $BIN: $(ldd "$BIN/llama-server" | grep -E 'libggml|libllama' | tr -s ' ' | tr '\n' ';')"
        return 1
    fi
    log "bin $(cat "$BIN/COMMIT" 2>/dev/null) llama-server $(md5sum "$BIN/llama-server" | cut -c1-8)" \
        "libggml-hip $(md5sum "$BIN/libggml-hip.so" | cut -c1-8); $(grep -o 'iommu=[a-z]*' /proc/cmdline | tr '\n' ' ')"
}

main() {
    if [[ ${GF_GO:-0} != 1 ]]; then
        echo "set GF_GO=1 once the box is handed over (darwin-fork stopped, or GF_STOP_PROD=1)" >&2
        exit 2
    fi
    mkdir -p "$OUT"
    cd "$GF" || exit 1
    local steps=("$@")
    ((${#steps[@]})) || steps=(tbo perf nt speed kl depth)
    local s
    for s in "${steps[@]}"; do
        if ! declare -F "step_$s" >/dev/null; then
            echo "unknown step $s (steps: tbo perf nt speed kl depth)" >&2
            exit 2
        fi
    done
    log "run $RUN, steps ${steps[*]}"
    preflight || exit 1
    trap start_prod EXIT
    for s in "${steps[@]}"; do
        log "step $s"
        "step_$s"
    done
    log "done"
}

main "$@"

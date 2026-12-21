#!/usr/bin/env bash
# strix-decode morning run: the ik/strix-decode flags against strix-rel26 on lubuntu1.
#   on lab2x1:   bench/morning.sh stage          copy the build and this script to lubuntu1
#   on lubuntu1: bench/morning.sh run <tag>      one production window, phases below, production back at the end
# PHASES (default all, in order): tbo miss nt speed kl dg
#   tbo   test-backend-ops for the new ops and kernels, flags off and on
#   miss  two-stage LM head: argmax / top-20 outside the shortlist and listed logits with other bits, llama-perplexity
#         24 x 2048 at ubatch 8 with LLAMA_LM_HEAD_2STAGE_CHECK=1, per screen type; picks the cheapest screen with 0
#   nt    node timing of the 1-row and 5-row verify graphs (ntaudit.py), rel26 and each flag set
#   speed round-prof at 32k, then exact_short/8k/32k decode over ROUNDS interleaved loads, texts vs rel26 (tx.py),
#         zero-acceptance count per server lifetime
#   kl    KL vs the Q8 reference (q8.kld sha256 f83a5585b8ea...), 24 x 2048, each flag set
#   dg    depth gate (depth-gate.sh) for the GDN flag set
# Results: ~/darwin-fork/strix-decode/results/<tag>/SUMMARY.txt and the pp-arm logs under strix-mtp/results.
set -uo pipefail

ROOT=$HOME/darwin-fork
W=$ROOT/strix-mtp
D=$ROOT/strix-decode
BIN=$D/bin

# the flag sets, name=env pairs; the two-stage screen type is filled in by the miss phase
SCREENS=${SCREENS:-q2_K q3_K q4_0}
BLOCKS=${BLOCKS:-64}
SET_LA=${SET_LA:-GGML_HIP_LOOKAHEAD=4,24}
SET_GDN=${SET_GDN:-GGML_HIP_GDN_DEC8=1}
ROUNDS=${ROUNDS:-3}
SCREEN=${SCREEN:-}

# D is the same path on lab2x1 and lubuntu1 (same user), so the remote commands expand it here on purpose
# shellcheck disable=SC2029
stage() {
    local src
    src=$(cd "$(dirname "$0")/.." && pwd)
    local key=$HOME/.config/letibot/keys/lubuntu1
    local ssh_opts=(-i "$key" -o UserKnownHostsFile="$HOME/.config/letibot/known_hosts" -o BatchMode=yes)
    ssh "${ssh_opts[@]}" lubuntu1 "mkdir -p $D/bin $D/results"
    rsync -a -e "ssh ${ssh_opts[*]}" "$src/build-strix/bin/" "lubuntu1:$D/bin/"
    rsync -a -e "ssh ${ssh_opts[*]}" "$src/bench/morning.sh" "$src/bench/ntaudit.py" "lubuntu1:$D/"
    git -C "$src" rev-parse HEAD | ssh "${ssh_opts[@]}" lubuntu1 "cat > $D/bin/COMMIT"
    ssh "${ssh_opts[@]}" lubuntu1 "cd $D/bin && md5sum llama-server llama-perplexity test-backend-ops lib*.so* > MD5SUMS"
}

log() {
    echo "$*" | tee -a "$OUT/SUMMARY.txt"
}

base_env() {
    sed -n 's/^export \([A-Z0-9_]*\)=\${[A-Z0-9_]*:\{0,1\}-\(.*\)}$/\1=\2/p' "$W/darwin-fork-server" | grep -v '\$'
}

restore() {
    pkill -u "$USER" -f "$BIN/llama-server" 2>/dev/null
    systemctl --user reset-failed darwin-fork 2>/dev/null
    systemctl --user start darwin-fork
    local code=000
    for _ in $(seq 1 150); do
        code=$(curl -s -o /dev/null -w '%{http_code}' localhost:18091/health)
        [[ $code == 200 ]] && break
        sleep 2
    done
    echo "strix-decode $TAG: darwin-fork started $(date -Is) health=$code" >>"$ROOT/WINDOWS.log"
    log "production back: health=$code"
}

# one arm through pp-arm.sh with this build (B arms) or rel26 (R26 arms); a set name keeps result files apart
arm() {
    local name=$1 set=$2 envs=$3 tag=$4
    PP_BIN=$BIN/llama-server PP_EXTRA_ENV="$envs" "$W/pp-arm.sh" "$name" "$tag$set" ||
        log "arm $name $tag$set rc=$?"
}

phase_tbo() {
    local b=() f
    mapfile -t b < <(base_env)
    local filters=(ggml_internal_lm_head_blocks ggml_internal_lm_head_rows ggml_internal_lm_head_check) extra=()
    read -r -a extra <<<"${TBO_EXTRA:-GDN_DEC8 GDN_PROLOGUE LOOKAHEAD_CHAIN}"
    filters+=("${extra[@]}")
    for f in "${filters[@]}"; do
        for flags in "" "$SET_LA" "$SET_GDN"; do
            local fe=()
            read -r -a fe <<<"$flags"
            flock -w 7200 "$ROOT/gpu.lock" env "${b[@]}" "${fe[@]}" LD_LIBRARY_PATH=/opt/rocm/core-7.14/lib \
                timeout 1800 "$BIN/test-backend-ops" -b ROCm0 -o "$f" >"$OUT/tbo-$f-${flags%%=*}.txt" 2>&1
            log "tbo $f [${flags:-off}] $(grep -E '[0-9]+/[0-9]+ tests passed' "$OUT/tbo-$f-${flags%%=*}.txt" | tail -1)"
        done
    done
}

phase_miss() {
    local t best=""
    for t in $SCREENS; do
        local name=lm2s-$TAG-$t-b$BLOCKS
        KL_PPL=1 KL_UB=8 KL_BIN=$BIN/llama-perplexity "$W/pp-kl.sh" \
            "$name:LLAMA_LM_HEAD_2STAGE=$t LLAMA_LM_HEAD_2STAGE_BLOCKS=$BLOCKS LLAMA_LM_HEAD_2STAGE_CHECK=1" >/dev/null
        local line
        line=$(grep -h '\[lm-head-2stage\] check target final' "$W/kl/$name.log" | tail -1)
        log "miss $t B=$BLOCKS: ${line:-no check line, see $W/kl/$name.log}"
        local am
        am=$(sed -n 's/.*argmax outside the shortlist \([0-9]*\),.*/\1/p' <<<"$line")
        if [[ -z $best && $am == 0 ]]; then
            best=$t
        fi
    done
    SCREEN=$best
    log "screen picked: ${SCREEN:-none (no type had 0 argmax misses; the two-stage sets are skipped)}"
}

sets() {
    # name:env, rel26 first
    echo "R26:"
    if [[ -n ${SCREEN:-} ]]; then
        echo "LM:LLAMA_LM_HEAD_2STAGE=$SCREEN LLAMA_LM_HEAD_2STAGE_BLOCKS=$BLOCKS LLAMA_MTP_DRAFT_HEAD_2STAGE=$SCREEN"
    fi
    echo "LA:$SET_LA"
    echo "GDN:$SET_GDN"
    local all="$SET_LA $SET_GDN"
    if [[ -n ${SCREEN:-} ]]; then
        all="$all LLAMA_LM_HEAD_2STAGE=$SCREEN LLAMA_LM_HEAD_2STAGE_BLOCKS=$BLOCKS LLAMA_MTP_DRAFT_HEAD_2STAGE=$SCREEN"
    fi
    echo "ALL:$all"
}

# R26 runs the deploy binary with nothing added, every other set this build with its env
arm_for() {
    local mode=$1 set=$2 keys=$3
    if [[ $set == R26 ]]; then
        echo "${mode}R26${keys}"
    else
        echo "${mode}B${keys}"
    fi
}

phase_nt() {
    local s set envs rows keys
    while IFS= read -r s; do
        set=${s%%:*}
        envs=${s#*:}
        for rows in 1 5; do
            if [[ $rows == 1 ]]; then keys=_lq_pmin99_nr1; else keys=_lq_pmin0_nr5; fi
            local a
            a=$(arm_for J "$set" "$keys")
            arm "$a" "$set" "$envs" "${TAG}nt"
            python3 "$D/ntaudit.py" "$W/results/srv-$a-${TAG}nt$set.log" "$rows" >"$OUT/nt-$set-r$rows.md" 2>&1
            log "nt $set rows $rows: $(head -1 "$OUT/nt-$set-r$rows.md")"
        done
    done < <(sets)
}

phase_speed() {
    local s set envs r a
    while IFS= read -r s; do
        set=${s%%:*}
        envs=${s#*:}
        a=$(arm_for H "$set" _rp_lq)
        arm "$a" "$set" "$envs" "${TAG}rp"
        log "round $set: $(grep -h '^round-prof' "$W/results/srv-$a-${TAG}rp$set.log" | tail -1)"
        log "round-width $set: $(grep -h '^round-width' "$W/results/srv-$a-${TAG}rp$set.log" | tail -1)"
    done < <(sets)
    for r in $(seq 1 "$ROUNDS"); do
        while IFS= read -r s; do
            set=${s%%:*}
            envs=${s#*:}
            a=$(arm_for D "$set" "")
            arm "$a" "$set" "$envs" "${TAG}d$r"
        done < <(sets)
    done
    (
        cd "$W" || exit 1
        while IFS= read -r s; do
            set=${s%%:*}
            a=$(arm_for D "$set" "")
            for r in $(seq 1 "$ROUNDS"); do
                python3 tx.py "$a:${TAG}d$r$set"
            done
        done < <(sets)
    ) | tee "$OUT/texts.txt" | while IFS= read -r l; do log "text $l"; done
    local f n
    for f in "$W"/results/srv-*-"${TAG}"*.log; do
        n=$(grep -cE 'draft acceptance = 0\.00000 \( *0 accepted / *[1-9][0-9]+ generated\)' "$f")
        if ((n > 0)); then
            log "zero acceptance: $n task(s) with >= 10 drafted and none accepted in $(basename "$f")"
        fi
    done
    log "acceptance check done (lines above, if any, name the lifetimes with zero acceptance)"
}

phase_kl() {
    local s set envs specs=() base
    # pp-kl.sh's own base is an older production env: the bench launcher's exports go first
    base=$(base_env | tr '\n' ' ')
    while IFS= read -r s; do
        set=${s%%:*}
        envs=${s#*:}
        [[ $set == R26 ]] && continue
        specs+=("kl-$TAG-$set:$base $envs")
    done < <(sets)
    specs+=("kl-$TAG-off:$base")
    KL_BIN=$BIN/llama-perplexity "$W/pp-kl.sh" "${specs[@]}" | grep -v '^KL_DONE' | while IFS= read -r l; do log "kl $l"; done
}

phase_dg() {
    (
        cd "$W" || exit 1
        PP_BIN=$BIN/llama-server KL_BIN=$BIN/llama-perplexity DG_CAND_ENV="$SET_GDN" DG_CAND_ARM=B DG_BASE_ARM=R26 \
            DG_ROUNDS=${DG_ROUNDS:-2} ./depth-gate.sh "${TAG}dg"
    )
    log "depth gate: $W/results/depth-${TAG}dg.txt"
}

run() {
    TAG=${1:?tag}
    OUT=$D/results/$TAG
    mkdir -p "$OUT"
    if pgrep -u "$USER" -f 'mx.sh|pp-rounds.sh|pp-arm.sh' >/dev/null; then
        echo "another bench run is active (mx.sh / pp-rounds.sh / pp-arm.sh), not starting" >&2
        return 3
    fi
    if (($(df --output=avail -BG / | tail -1 | tr -dc 0-9) < 40)); then
        echo "less than 40 GB free on /, the depth gate's reference logits need ~8 GB, not starting" >&2
        return 3
    fi
    if ! diff <(grep '^export' "$W/darwin-fork-server" | sort) <(grep '^export' "$HOME/bin/darwin-fork-server" | sort) >/dev/null; then
        log "WARNING: the bench launcher's exports differ from production's; R26 arms run the bench launcher's env"
    fi
    log "strix-decode morning $TAG $(date -Is) commit $(cat "$BIN/COMMIT" 2>/dev/null)"
    rm -rf "${W:?}/kvcache"
    if [[ $(systemctl --user is-active darwin-fork) == active ]]; then
        systemctl --user stop darwin-fork
        echo "strix-decode $TAG: darwin-fork stopped $(date -Is) (morning.sh PHASES=${PHASES:-all})" >>"$ROOT/WINDOWS.log"
    fi
    trap restore EXIT
    local p
    for p in ${PHASES:-tbo miss nt speed kl dg}; do
        log "== phase $p $(date -Is)"
        "phase_$p"
        rm -rf "${W:?}/kvcache"
    done
    log "== done $(date -Is)"
}

case "${1:-}" in
stage) stage ;;
run)
    shift
    run "$@"
    ;;
*)
    echo "usage: morning.sh stage | morning.sh run <tag>" >&2
    exit 2
    ;;
esac

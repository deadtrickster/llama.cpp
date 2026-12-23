#!/usr/bin/env bash
# [rt-sched] A/B of --rt-sched on a live unit in a test window: the same binary both arms, the flag toggled by a
# drop-in, the unit restored at the end whatever happens. Each arm runs rt_sched_bench.py and the two results
# print side by side.
#
#   rt-sched-window.sh --bin /build/tmp/rt-sched/deploy/llama-server [--unit deepseek41] [--port 8090] \
#       [--deep-tokens 230000] [--chats 2] [--turns 3] [--rt-env "LLAMA_ARG_RT_ITL_MS=20 LLAMA_ARG_RT_BG_SHARE=0.2"]
set -euo pipefail

unit=deepseek41
port=8090
bin=""
deep_tokens=230000
chats=2
turns=3
rt_env="LLAMA_ARG_RT_ITL_MS=20 LLAMA_ARG_RT_BG_SHARE=0.2 LLAMA_ARG_RT_BG_CHUNK=1024"
out_dir="/build/tmp/rt-sched/window-$(date +%Y%m%d-%H%M)"

while [[ $# -gt 0 ]]; do
    case "$1" in
    --bin)
        bin="$2"
        shift 2
        ;;
    --unit)
        unit="$2"
        shift 2
        ;;
    --port)
        port="$2"
        shift 2
        ;;
    --deep-tokens)
        deep_tokens="$2"
        shift 2
        ;;
    --chats)
        chats="$2"
        shift 2
        ;;
    --turns)
        turns="$2"
        shift 2
        ;;
    --rt-env)
        rt_env="$2"
        shift 2
        ;;
    --out)
        out_dir="$2"
        shift 2
        ;;
    *)
        echo "unknown argument: $1" >&2
        exit 2
        ;;
    esac
done

[[ -x "$bin" ]] || {
    echo "--bin must name an executable llama-server built from ik/rt-sched" >&2
    exit 2
}

here=$(cd "$(dirname "$0")" && pwd)
dropin_dir="$HOME/.config/systemd/user/$unit.service.d"
dropin="$dropin_dir/zz-zz-rt-sched.conf"
mkdir -p "$out_dir"

restore() {
    rm -f "$dropin"
    systemctl --user daemon-reload
    # back-to-back runs restart the unit within seconds and trip its start limit
    systemctl --user reset-failed "$unit" 2>/dev/null || true
    systemctl --user restart "$unit" || true
    echo "restored $unit without the drop-in" >&2
}
trap restore EXIT

# /health from the outgoing process can answer after a restart: wait for a new main pid that owns the port and
# answers 200 itself
wait_up() {
    local old_pid=$1 pid deadline
    deadline=$((SECONDS + 900))
    while ((SECONDS < deadline)); do
        pid=$(systemctl --user show -p MainPID --value "$unit")
        if [[ "$pid" != "0" && "$pid" != "$old_pid" ]] &&
            ss -ltnpH "sport = :$port" 2>/dev/null | grep -q "pid=$pid," &&
            [[ $(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$port/health") == 200 ]]; then
            return 0
        fi
        sleep 2
    done
    echo "$unit did not come up on :$port" >&2
    return 1
}

arm() {
    local name=$1 flag=$2 old_pid
    {
        echo "[Service]"
        echo "# rt-sched A/B arm $name, removed by rt-sched-window.sh on exit"
        echo "Environment=LLAMA_BIN=$bin"
        echo "Environment=LLAMA_ARG_RT_SCHED=$flag"
        local kv
        for kv in $rt_env; do
            echo "Environment=$kv"
        done
    } >"$dropin"
    old_pid=$(systemctl --user show -p MainPID --value "$unit")
    systemctl --user daemon-reload
    systemctl --user reset-failed "$unit" 2>/dev/null || true
    systemctl --user restart --no-block "$unit"
    wait_up "$old_pid"
    python3 "$here/rt_sched_bench.py" --url "http://127.0.0.1:$port" --label "$name" \
        --deep-tokens "$deep_tokens" --chats "$chats" --turns "$turns" --out "$out_dir/$name.json"
}

arm off 0
arm on 1

python3 - "$out_dir/off.json" "$out_dir/on.json" <<'EOF'
import json, sys
off, on = (json.load(open(p)) for p in sys.argv[1:3])
rows = [
    ("interactive alone, tok/s", off["solo"]["tok_s_per_seq"], on["solo"]["tok_s_per_seq"]),
    ("interactive tok/s per chat", off["interactive"]["tok_s_per_seq"], on["interactive"]["tok_s_per_seq"]),
    ("interactive ITL p50 ms", off["interactive"]["itl_p50_ms"], on["interactive"]["itl_p50_ms"]),
    ("interactive ITL p95 ms", off["interactive"]["itl_p95_ms"], on["interactive"]["itl_p95_ms"]),
    ("interactive gap p95 ms", off["interactive"]["gap_p95_ms"], on["interactive"]["gap_p95_ms"]),
    ("interactive TTFT p50 ms", off["interactive"]["ttft_p50_ms"], on["interactive"]["ttft_p50_ms"]),
    ("background tok/s", off["background"]["tok_s_per_seq"], on["background"]["tok_s_per_seq"]),
    ("aggregate tok/s", off["aggregate_tok_s"], on["aggregate_tok_s"]),
]
print(f"{'':32} {'off':>10} {'on':>10}")
for name, a, b in rows:
    print(f"{name:32} {str(a):>10} {str(b):>10}")
EOF
echo "results in $out_dir" >&2

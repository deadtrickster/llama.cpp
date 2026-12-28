#!/usr/bin/env bash
set -euo pipefail

server=$1
client=$2

port_used() {
    (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null || return 1
    exec 3>&- 3<&-
    return 0
}

# the pairwise communicator listens on port_a + 1000, so all three must be free
p=$(( 30000 + ($$ * 37) % 20000 ))
port_a=
for _ in {1..200}; do
    if ! port_used "$p" && ! port_used "$((p + 1))" && ! port_used "$((p + 1000))"; then
        port_a=$p
        break
    fi
    p=$((p + 3))
done
if [ -z "$port_a" ]; then
    echo "error: no free ports" >&2
    exit 1
fi
port_b=$((port_a + 1))
endpoint_a="127.0.0.1:${port_a}"
endpoint_b="127.0.0.1:${port_b}"

test_dir=$(mktemp -d)
cleanup() {
    kill "${pid_a:-}" "${pid_b:-}" 2>/dev/null || true
    wait 2>/dev/null || true
    rm -rf "$test_dir"
}
trap cleanup EXIT

wait_for_port() {
    local port=$1
    for _ in {1..2400}; do
        if port_used "$port"; then
            return 0
        fi
        sleep 0.05
    done
    return 1
}

TMPDIR="$test_dir" "$server" -t 2 -H 127.0.0.1 -p "$port_a" >"$test_dir/server-a.log" 2>&1 &
pid_a=$!
TMPDIR="$test_dir" "$server" -t 2 -H 127.0.0.1 -p "$port_b" >"$test_dir/server-b.log" 2>&1 &
pid_b=$!
wait_for_port "$port_a"
wait_for_port "$port_b"

rc=0
TMPDIR="$test_dir" "$client" "$endpoint_a" "$endpoint_b" 65536 || rc=$?
# exactly at the bf16 wire threshold
if [ "$rc" -eq 0 ]; then
    TMPDIR="$test_dir" "$client" "$endpoint_a" "$endpoint_b" 32768 || rc=$?
fi
if [ "$rc" -ne 0 ]; then
    echo "--- server a ---" >&2
    cat "$test_dir/server-a.log" >&2 || true
    echo "--- server b ---" >&2
    cat "$test_dir/server-b.log" >&2 || true
fi
exit "$rc"

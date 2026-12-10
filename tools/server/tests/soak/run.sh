#!/bin/bash
# Agent-soak pre-deploy gate for the darwin llama.cpp fork.
#
#   run.sh <llama-server> [soak.py args...]
#
# Holds /build/tmp/card2.lock for the whole run (the soak is the only GPU work it does), pins the
# CPU set and the nice level the box's rules ask for, runs the traffic of soak.py against the
# binary, and exits nonzero if any invariant was violated or the run never exercised a mechanism.
# Every server it starts is killed inside the flock; the last thing it does is check that nothing
# of this run is left on card 2.
set -uo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
CARD_LOCK=${CARD_LOCK:-/build/tmp/card2.lock}
WORKDIR=${SOAK_WORKDIR:-/build/tmp/soak}
CPU_SET=${SOAK_CPUSET:-24-31}
LOCK_WAIT=${SOAK_LOCK_WAIT:-7200}

if [ $# -lt 1 ]; then
    echo "usage: $0 <llama-server> [soak.py args...]" >&2
    exit 2
fi
BIN=$1
shift
if [ ! -x "$BIN" ]; then
    echo "not an executable: $BIN" >&2
    exit 2
fi

mkdir -p "$WORKDIR"
RUN_ID=$(date +%Y%m%d-%H%M%S)
OUT="$WORKDIR/run-$RUN_ID"
mkdir -p "$OUT"

# the checks themselves first: a gate whose invariants no longer fire is a vacuous green
if ! python3 "$HERE/selftest.py" >"$OUT/selftest.log" 2>&1; then
    echo "soak: the invariants' own self-test failed, refusing to gate: $OUT/selftest.log" >&2
    tail -20 "$OUT/selftest.log" >&2
    exit 5
fi

# what this run must not leave behind: a server of ours, named by our own workdir
leftovers() {
    pgrep -af "llama-server" | grep -F -- "$OUT" || true
}

cleanup() {
    local pids
    pids=$(leftovers | awk '{print $1}')
    if [ -n "$pids" ]; then
        echo "soak: killing server(s) left inside the run: $pids" >&2
        # shellcheck disable=SC2086
        kill -9 $pids 2>/dev/null || true
    fi
}

echo "soak: $BIN"
echo "soak: workdir $OUT, log $OUT/gate.log, card lock $CARD_LOCK"

(
    # a queue on the card lock is silent: no output, no CPU. The gate's own job supervisor reads that
    # as a dead job and kills it (2026-12-10: 30 minutes of waiting, killed). Say so, once a minute.
    (
        exec 9>&- # the child must not keep the lock file open: a finished run would still look like a holder
        while :; do
            sleep 60
            echo "soak: waiting for $CARD_LOCK"
        done
    ) &
    heartbeat=$!
    flock -w "$LOCK_WAIT" 9 || {
        kill "$heartbeat" 2>/dev/null
        echo "soak: could not take $CARD_LOCK within ${LOCK_WAIT}s" >&2
        exit 3
    }
    kill "$heartbeat" 2>/dev/null
    wait "$heartbeat" 2>/dev/null
    echo "soak: card lock taken"
    trap cleanup EXIT INT TERM
    before=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 2 2>/dev/null || echo "?")
    nice -n 19 taskset -c "$CPU_SET" python3 "$HERE/soak.py" \
        --binary "$BIN" --workdir "$OUT" --report "$OUT/report.json" "$@" \
        >"$OUT/gate.log" 2>&1
    rc=$?
    cleanup
    after=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 2 2>/dev/null || echo "?")
    remaining=$(leftovers)
    {
        echo "soak: card 2 memory before ${before} MiB, after ${after} MiB"
        if [ -n "$remaining" ]; then
            echo "soak: a server of this run is STILL RUNNING on card 2"
            echo "$remaining"
        fi
    } | tee -a "$OUT/gate.log"
    if [ -n "$remaining" ]; then
        rc=4
    fi
    echo "soak: verdict log $OUT/gate.log, report $OUT/report.json"
    exit $rc
) 9>"$CARD_LOCK"

rc=$?
if [ $rc -ne 0 ]; then
    echo "GATE FAILED (exit $rc): $OUT/gate.log" >&2
else
    echo "GATE PASSED"
fi
exit $rc

#!/usr/bin/env bash
# [restore-equivalence] Run the restore gate against one llama-server binary: every cache restore path must answer
# with the same greedy tokens and top-k logprobs as a fresh prefill. Prints one summary line, exits non-zero on any
# failure. A release without a knob a case needs skips that case, which is not a failure.
set -uo pipefail

here=$(cd "$(dirname "$0")" && pwd)
bin=${LLAMA_SERVER_BIN_PATH:?set LLAMA_SERVER_BIN_PATH to the llama-server under test}
port_base=${LLAMA_SERVER_TEST_PORT_BASE:-11500}
cpus=${RESTORE_EQ_CPUS:-24-31}
py=${RESTORE_EQ_PYTHON:-/build/tmp/cachetier/venv/bin/python}
basetemp=${RESTORE_EQ_BASETEMP:-/build/tmp/gate-restore-equivalence}

out=$(
    cd "$here" && env \
        LLAMA_SERVER_BIN_PATH="$bin" \
        LLAMA_SERVER_TEST_PORT_BASE="$port_base" \
        LLAMA_ARG_THREADS=4 \
        LLAMA_ARG_THREADS_BATCH=4 \
        LLAMA_TESTS_SKIP_LOAD_ALL=1 \
        CUDA_VISIBLE_DEVICES= \
        nice -n 19 taskset -c "$cpus" \
        "$py" -m pytest -q -p no:randomly --basetemp="$basetemp" \
        unit/test_restore_equivalence.py 2>&1
)
code=$?
printf '%s\n' "$out"

summary=$(printf '%s\n' "$out" | grep -E '^[0-9]+ (passed|failed|error)' | tail -1)
printf 'restore-equivalence: %s (exit %s)\n' "${summary:-no summary line, the run did not reach its report}" "$code"
exit "$code"

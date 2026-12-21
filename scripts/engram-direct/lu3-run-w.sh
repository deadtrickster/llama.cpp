#!/usr/bin/env bash
# lu3-run-w.sh: waits for the A/E window, builds the warm commit into build-w (low priority, under build.lock),
# then stops production after an idle check and runs the reader bench and arms A, W, F interleaved in pp and
# decode mode on that build. Production starts again at exit.
set -uo pipefail
W=$HOME/darwin-fork/engram-direct
while [[ $(systemctl --user is-active engram-direct-ab) == active ]]; do sleep 20; done
(
    cd "$W" || exit 1
    export PATH=/opt/rocm/core-7.14/bin:$PATH
    flock "$HOME/darwin-fork/build.lock" nice -n 19 bash -c '
        cmake -S src -B build-w -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1151 -DGPU_TARGETS=gfx1151 \
            -DCMAKE_HIP_COMPILER=/opt/rocm/core-7.14/lib/llvm/bin/clang -DGGML_HIP_NO_VMM=ON -DGGML_NATIVE=ON \
            -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=ON -DCMAKE_BUILD_RPATH_USE_ORIGIN=ON \
            -DCMAKE_PREFIX_PATH=/opt/rocm/core-7.14 >cmake-w.log 2>&1 &&
            cmake --build build-w -j 8 --target llama-server test-llama-engram-cache bench-engram-cache >build-w.log 2>&1'
) || {
    echo "build-w failed" >&2
    exit 1
}
for _ in $(seq 1 90); do
    curl -s -m 5 localhost:18091/metrics | grep -q '^llamacpp:requests_processing 0' && break
    sleep 10
done
systemctl --user stop darwin-fork
trap 'systemctl --user reset-failed darwin-fork; systemctl --user start darwin-fork' EXIT
# the stop saves slots to the root disk; the reader bench waits for that to finish
sleep 180
flock -w 7200 "$HOME/darwin-fork/gpu.lock" env ED_BIN_DIR="$W/build-w/bin" "$W/lu3-bench.sh" "$W/results/bench-ple2.tsv"
for r in 1 2; do
    order="A W F"
    ((r % 2 == 0)) && order="F W A"
    for m in pp decode; do
        for a in $order; do
            ED_BUILD=build-w "$W/lu3-arm.sh" "$a" "w$r" "$m"
        done
    done
done

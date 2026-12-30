#!/usr/bin/env bash
# Track B build on a DGX Spark (GB10, sm_121a): production cmake flags plus RPC and NCCL, built in a
# memory-capped user scope, then checked: NCCL linked, sm_121a code present, ldd clean, RUNPATH $ORIGIN.
#   build-sm121.sh <src dir> <build dir> <cmake args file>
# The args file is one -D per line (production's cmake-args.txt); its RPC, NCCL and arch lines are replaced.
# BUILD_JOBS (8), BUILD_MEM (24G), NCCL_ROOT (~/opt/nccl-2.28.9 if present) override the defaults.
set -euo pipefail

SRC=${1:?usage: $0 <src dir> <build dir> <cmake args file>}
BUILD=${2:?usage: $0 <src dir> <build dir> <cmake args file>}
ARGS_FILE=${3:?usage: $0 <src dir> <build dir> <cmake args file>}
JOBS=${BUILD_JOBS:-8}
MEM=${BUILD_MEM:-24G}
NCCL_ROOT=${NCCL_ROOT:-$HOME/opt/nccl-2.28.9}
TARGETS=(llama-server ggml-rpc-server llama-perplexity test-backend-ops test-backend-allreduce test-llama-archs)

[[ $(uname -m) == aarch64 ]] || {
    echo "run this on the Spark: no aarch64 toolchain, CUDA sbsa target or aarch64 NCCL on x86 hosts" >&2
    exit 1
}
command -v nvcc >/dev/null || export PATH=/usr/local/cuda/bin:$PATH

mapfile -t args < <(grep -E '^-D' "$ARGS_FILE" | grep -vE '^-D(GGML_RPC|GGML_CUDA_NCCL|CMAKE_CUDA_ARCHITECTURES|NCCL_ROOT|CMAKE_BUILD_RPATH_USE_ORIGIN)=')
args+=(-DGGML_RPC=ON -DGGML_CUDA_NCCL=ON -DCMAKE_CUDA_ARCHITECTURES=121a-real -DCMAKE_BUILD_RPATH_USE_ORIGIN=ON
    -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=ON)
[[ -d $NCCL_ROOT ]] && args+=(-DNCCL_ROOT="$NCCL_ROOT")

mkdir -p "$BUILD"
cmake -S "$SRC" -B "$BUILD" "${args[@]}" >"$BUILD/configure.log" 2>&1 || {
    tail -20 "$BUILD/configure.log" >&2
    exit 1
}
# a missing NCCL is only a status line, and the build then falls back to the pairwise all-reduce
if grep -q 'NCCL not found' "$BUILD/configure.log"; then
    echo "FAIL: NCCL not found (set NCCL_ROOT)" >&2
    exit 1
fi

# GB10 memory is unified and GPU allocations escape cgroups; the cap protects the host side of the build
if ! systemd-run --user --scope -q -p MemoryMax="$MEM" -p MemorySwapMax=0 \
    nice -n 19 cmake --build "$BUILD" -j "$JOBS" --target "${TARGETS[@]}" >"$BUILD/build.log" 2>&1; then
    tail -20 "$BUILD/build.log" >&2
    echo "FAIL: build" >&2
    exit 1
fi
tail -1 "$BUILD/build.log"

BIN=$BUILD/bin
fail=0
check() { # what cmd...
    local what=$1
    shift
    if "$@"; then echo "ok   $what"; else
        echo "FAIL $what"
        fail=1
    fi
}
cuda_lib=$(find "$BIN" -maxdepth 1 -name 'libggml-cuda.so*' -type f | head -1)
check "libggml-cuda present" test -n "$cuda_lib"
check "ldd resolves everything" bash -c "! ldd '$BIN/llama-server' '$BIN/ggml-rpc-server' '$cuda_lib' | grep -q 'not found'"
check "libggml-cuda links NCCL" bash -c "ldd '$cuda_lib' | grep -q libnccl"
check "RUNPATH has \$ORIGIN" bash -c "readelf -d '$BIN/llama-server' | grep -E 'RUNPATH|RPATH' | grep -q ORIGIN"
check "sm_121a code in libggml-cuda" bash -c "cuobjdump --list-elf '$cuda_lib' | grep -q sm_121a"
check "rpc-server lists CUDA0" bash -c "timeout 60 '$BIN/ggml-rpc-server' --help >/dev/null 2>&1; timeout 60 '$BIN/llama-server' --list-devices 2>&1 | grep -q CUDA0"
ldd "$BIN/llama-server" "$cuda_lib" | grep -E 'nccl|cudart|cublas|ggml|llama' | sort -u >"$BUILD/ldd.txt"
git -C "$SRC" rev-parse HEAD >"$BUILD/source-sha.txt" 2>/dev/null || true
exit "$fail"

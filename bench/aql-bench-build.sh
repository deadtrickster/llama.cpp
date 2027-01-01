#!/bin/bash
# Builds the stage-1 AQL dispatch bench for gfx1201. Run on lab1x3 (hipcc + ROCm 7.14).
set -euo pipefail
src=${1:-bench}
out=${2:-/tmp/aql-bench}
hipcc -O3 --offload-arch=gfx1201 -c "$src/aql-bench-kernels.hip" -o "$out-kernels.o"
hipcc -O3 -std=c++17 -c "$src/aql-bench.cpp" -o "$out-host.o"
hipcc -O3 --offload-arch=gfx1201 "$out-host.o" "$out-kernels.o" -o "$out" -I/opt/rocm/include -lhsa-runtime64 -ldl
echo "built $out"

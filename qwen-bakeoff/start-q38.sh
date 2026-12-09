#!/usr/bin/env bash
# start-q38.sh - serve Qwen3.8-27B with the SAME binary, context pool and KV dtype as qwen4 (production).
#
#   start-q38.sh tensor|layer [port]      foreground
#
# Differences from qwen4's cmdline, each forced by the model:
#   --ple/--mmproj/-ot per_layer_token_embd dropped (qwen4-specific: engram PLE and a projector; there is
#   no mmproj for this GGUF on lab1x3), --spec-draft-n-max 6 (the launcher that worked on these cards),
#   --reasoning-budget dropped (no cap in this bake-off), and GGML_CUDA_ALLREDUCE for the tensor arm.
set -euo pipefail

SPLIT=${1:-layer}
PORT=${2:-8090}
ROCM=/opt/rocm/core-7.14
LLAMA=${LLAMA_BIN:-$HOME/darwin-fit/deploy-leakfix384/llama-server}
MODEL=${QWEN38_MODEL:-$HOME/models/Qwen3.8-27B/Qwen3.8-27B-UD-Q6_K_XL.gguf}
CACHE=${QWEN38_CACHE:-$HOME/kvcache/q38}
CACHE_RAM=${QWEN38_CACHE_RAM_MIB:-16384}
SPEC=${QWEN38_SPEC_NMAX:-6}

export LD_LIBRARY_PATH=$ROCM/lib:$ROCM/lib64:/opt/rocm/lib:/opt/rocm/lib64
export GGML_CUDA_SCHEDULE=${GGML_CUDA_SCHEDULE:-blocking}
unset GGML_CUDA_COPY_CHECK GGML_CUDA_POOL_DEBUG AMD_SERIALIZE_KERNEL AMD_SERIALIZE_COPY

case $SPLIT in
layer)
	export HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-0,1}
	split=(-sm layer -ts "0.5,0.5")
	;;
tensor)
	export HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-0,1}
	# RCCL allreduce: atomics are present on both cards here (~/diag/rccl_test: ALL PASS).
	export GGML_CUDA_ALLREDUCE=${GGML_CUDA_ALLREDUCE:-nccl}
	# --fit is not implemented for SPLIT_MODE_TENSOR: an oversized -c hard-OOMs at startup.
	split=(-sm tensor -ts "0.5,0.5" --fit off)
	;;
*)
	echo "split must be layer or tensor" >&2
	exit 2
	;;
esac

args=(
	-m "$MODEL" --alias qwen3.8-27b
	--host "${QWEN38_HOST:-127.0.0.1}" --port "$PORT"
	-c "${QWEN38_POOL:-524288}" --kv-unified --kv-unified-per-slot "${QWEN38_PER_SLOT:-262144}"
	--seq-max-headroom 2048
	-ngl 999 "${split[@]}" -fa on -ctk f16 -ctv f16 --metrics
	--load-mode mmap --lazy-mode on
	--cache-ram "$CACHE_RAM"
	--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
)
if ((CACHE_RAM > 0)); then
	mkdir -p "$CACHE"
	args+=(--cache-dir "$CACHE" --cache-disk "${QWEN38_CACHE_DISK_MIB:-204800}" --slot-save-path "$CACHE")
fi
if ((SPEC > 0)); then
	args+=(--spec-type draft-mtp --spec-draft-n-max "$SPEC")
fi
read -r -a extra <<<"${QWEN38_EXTRA:-}"
args+=("${extra[@]}")

exec "$LLAMA" "${args[@]}"

#pragma once

#include "common-context.cuh"

// GGML_CUDA_DET_HASH=<path>: a hash of every computed node's output (the last node of a fused group) and of the side
// buffers that carry data between nodes, appended to <path> per graph. Two runs diffed give the first node whose
// output differs. Eager graphs only (run with GGML_CUDA_DISABLE_GRAPHS=1); GGML_CUDA_DET_HASH_GRAPHS caps the number
// of graphs written (default 64). Diagnostic, default off.
bool ggml_cuda_det_hash_on();

// queue a hash of n bytes at p on the context's current stream, recorded under idx and tag
void ggml_cuda_det_hash_bytes(ggml_backend_cuda_context & ctx, const void * p, size_t n, int idx, const char * tag);

// queue a hash of a node's output bytes
void ggml_cuda_det_hash_node(ggml_backend_cuda_context & ctx, const ggml_tensor * t, int idx);

// wait for the queued hashes and append them to the file
void ggml_cuda_det_hash_flush(ggml_backend_cuda_context & ctx);

// GGML_CUDA_DET_HASH_SRCS=1: after a fused group, hash again every input it read from outside the group, so a buffer
// changed between its producer and the fused kernel shows as a difference here and not at the producer
void ggml_cuda_det_hash_group_srcs(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i, int n_skip);

// GGML_CUDA_FUSION_OVERLAP_AUDIT=1: log each fused group (by its op sequence, first 3 per sequence) where a node of the
// group shares memory with an input from outside the group. Diagnostic, default off.
void ggml_cuda_fusion_overlap_audit(const ggml_cgraph * cgraph, int i, int n_skip);

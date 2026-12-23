#pragma once

// [l2-warm] GGML_CUDA_L2_WARM=<blocks> (1 = 0.22 per SM): in a decode graph on sm_120, a read-only kernel on a side
// stream pulls the next large weight a matmul reads into L2 while the small ops before that matmul run, so the
// matmul starts from L2 instead of a cold DRAM ramp. It only reads weights, so results do not change.

#include "common.cuh"

struct ggml_backend_cuda_context;
struct ggml_cgraph;

struct ggml_cuda_l2warm;

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// whether t lives in a buffer of this device (defined in ggml-cuda.cu, where the buffer types are)
bool ggml_cuda_tensor_on_device(const ggml_tensor * t, int device);

void ggml_cuda_l2warm_free(ggml_cuda_l2warm * w);

// at the start of a graph and of each capture chunk: plans the graph once per evaluation
void ggml_cuda_l2warm_begin(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);

// before node i is dispatched: starts the reads due at or before it
void ggml_cuda_l2warm_node(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);

// joins the side stream into the compute stream; a capture cannot end before
void ggml_cuda_l2warm_end(ggml_backend_cuda_context & ctx);
#else
static inline void ggml_cuda_l2warm_free(ggml_cuda_l2warm *) {}
static inline void ggml_cuda_l2warm_begin(ggml_backend_cuda_context &, const ggml_cgraph *, int) {}
static inline void ggml_cuda_l2warm_node(ggml_backend_cuda_context &, const ggml_cgraph *, int) {}
static inline void ggml_cuda_l2warm_end(ggml_backend_cuda_context &) {}
#endif

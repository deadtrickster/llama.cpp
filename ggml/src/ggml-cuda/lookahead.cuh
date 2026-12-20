#pragma once

// [lookahead] GGML_HIP_LOOKAHEAD: helper blocks on a side stream read the small weights of the next nodes of a
// decode graph into the MALL while the current node runs. It only reads weights, so results do not change.

#include "common.cuh"

#include <cstdint>

// what a decode-path kernel publishes at its start: the plan offset of the weights it reads (null when off)
struct ggml_cuda_la_pub {
    unsigned long long * progress = nullptr;
    unsigned long long   value    = 0;
};

#if defined(GGML_USE_HIP)
static __device__ __forceinline__ void ggml_cuda_la_publish(const ggml_cuda_la_pub & la) {
    if (la.progress != nullptr && threadIdx.x == 0 && threadIdx.y == 0 && blockIdx.x == 0 && blockIdx.y == 0 &&
            blockIdx.z == 0) {
        atomicMax(la.progress, la.value);
    }
}
#define GGML_CUDA_LA_PUBLISH(fusion) ggml_cuda_la_publish((fusion).la)
#else
#define GGML_CUDA_LA_PUBLISH(fusion) ((void) 0)
#endif

struct ggml_backend_cuda_context;
struct ggml_cgraph;
struct ggml_tensor;

// per backend context: the side stream, its events and the device state the helper and the kernels share
struct ggml_cuda_lookahead;

#if defined(GGML_USE_HIP)
void ggml_cuda_lookahead_free(ggml_cuda_lookahead * la);

// before a graph is run or captured: builds the plan kept for graph `key` and makes it the current one, or clears
// the current plan when the graph does not qualify or will only be replayed
void ggml_cuda_lookahead_prepare(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, uint64_t key, bool will_run);

// start the helper at node i of the current plan, on the side stream forked from the compute stream
void ggml_cuda_lookahead_begin(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);

// before node i is dispatched: what its kernels publish
void ggml_cuda_lookahead_node(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);

// stop the helper and join its stream; a capture cannot end before
void ggml_cuda_lookahead_end(ggml_backend_cuda_context & ctx);
#else
static inline void ggml_cuda_lookahead_prepare(ggml_backend_cuda_context &, const ggml_cgraph *, uint64_t, bool) {}
static inline void ggml_cuda_lookahead_begin(ggml_backend_cuda_context &, const ggml_cgraph *, int) {}
static inline void ggml_cuda_lookahead_node(ggml_backend_cuda_context &, const ggml_cgraph *, int) {}
static inline void ggml_cuda_lookahead_end(ggml_backend_cuda_context &) {}
#endif

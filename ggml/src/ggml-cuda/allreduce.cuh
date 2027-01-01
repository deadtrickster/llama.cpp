#pragma once

#include "common.cuh"
#include "ggml-backend-impl.h"

#include <cstddef>

// Opaque pipeline context -- owns all pinned buffers, streams, and events.
struct ggml_cuda_ar_pipeline;
struct ggml_backend_cuda_context;

// Allocate a pipeline for n_devices GPUs.
// devices[] holds the GPU device IDs in rank order.
// Returns nullptr on allocation failure.
ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_init(
    const int * devices, size_t n_devices);

// Release all resources owned by the pipeline.
void ggml_cuda_ar_pipeline_free(ggml_cuda_ar_pipeline * pipeline);

// Execute an in-place AllReduce (sum) across tensors[0..n_devices-1].
// tensors[i] must live on the device managed by backends[i] and be
// contiguous F32, F16, or BF16.
// Preconditions are checked by the CUDA comm dispatcher before calling this.
// Returns true once the reduction work has been enqueued successfully.
bool ggml_cuda_ar_allreduce(
    ggml_cuda_ar_pipeline * pipeline,
    ggml_backend_t        * backends,
    ggml_tensor           ** tensors);

// the live pipeline of a device (the comm context owns it), or null: ops that exchange inside their own kernel
// (GGML_OP_DSV4_HC_POST_AR) find it by device
void ggml_cuda_ar_pipeline_register(ggml_cuda_ar_pipeline * pipeline);
void ggml_cuda_ar_pipeline_unregister(ggml_cuda_ar_pipeline * pipeline);
ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_find(int device);

// GGML_OP_DSV4_HC_POST_AR: the all-reduce of dst->src[0] fused with the hyper-connection write into dst
// (dst = src[0] * src[2] + src[1], all F32 and contiguous). False when there is no two-device pipeline or the
// shapes do not fit.
bool ggml_cuda_ar_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst);


#pragma once

#include "common-context.cuh"

struct ggml_cuda_topk_moe_args;

// [skinny] MUL_MAT for a batched verify of a few streams (9-128 src1 columns): one weight read serves up to 32
// columns. The K split of a product depends on the weight shape only, so a column's result does not depend on
// how many columns share the launch.

// GGML_HIP_SKINNY_M32: Q8_0 weights x F32 src1. False when off or the shapes do not fit.
bool ggml_cuda_mul_mat_skinny_q8(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// widest src1 the q8_0 path takes, 0 when GGML_HIP_SKINNY_M32 is off
int ggml_cuda_skinny_q8_max_cols();

// GGML_HIP_FN_FUSE=<mask> (default 0), decode fusions after Super Roc's FN_* switches:
//   1: the convert scratch of a fused RMS_NORM -> MUL holds ggml_cuda_skinny_q8_max_cols() rows, so the norm writes
//      the q8_1 rows of a 9-32 row verify for the skinny matmuls as it does for MMVQ's 8
int ggml_cuda_fn_fuse_mask();

// GGML_HIP_SKINNY_FLOAT: F32/F16/BF16 weights x F32 src1 (the router, the GDN beta/alpha, DeepSeek's hc_fn).
bool ggml_cuda_mul_mat_skinny_f(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// K slices of a q8_0 product with nrows weight rows and nblocks_k q8_0 blocks per row
int ggml_cuda_skinny_q8_0_nsplit(int64_t nrows, int64_t nblocks_k);

// q8_0 weights x q8_1 rows sy blocks apart (written by quantize_row_q8_1 or a producer's epilogue). nsplit 1 writes
// out as [ncols][sd]; otherwise out is partial[nsplit][ncols][nrows] for the caller to sum in slice order.
void ggml_cuda_skinny_q8_0(cudaStream_t stream, const ggml_tensor * w, const void * y, int64_t sy, int64_t ncols,
        float * out, int64_t sd, int nsplit);

// GGML_HIP_ROUTE_FUSED: the router MUL_MAT and the top-k chain that topk_moe fuses, in one launch. mm is the router
// MUL_MAT; the other arguments are those of ggml_cuda_op_topk_moe. False when the shapes do not fit.
bool ggml_cuda_route_fused_on();
bool ggml_cuda_skinny_route(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, ggml_tensor * weights, ggml_tensor * ids,
        const ggml_tensor * denom, const ggml_tensor * scale, const ggml_cuda_topk_moe_args & args);

#pragma once

#include "common-context.cuh"

// GGML_HIP_DENSE_F16 (RDNA3, off by default): a dense MUL_MAT whose weight is Q8_0 (or F32, which
// is converted per call) runs as dequantize-to-F16 + a 128x256 f16 WMMA GEMM, Strata's prefill
// dense path, instead of MMQ or the BLAS GEMM.
// Returns true when the pair took the path (the caller then skips MMQ/BLAS).
bool ggml_cuda_mul_mat_dense_f16(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// GGML_HIP_DENSE_DOT (off by default): a tiny-N (<= 8) F32 MUL_MAT, which rocBLAS runs as a
// column-tiled GEMM re-reading the activation row per column, goes to a one-pass dot kernel.
// Returns true when the pair took the path (the caller then skips the BLAS GEMM).
bool ggml_cuda_mul_mat_dense_dot(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// GGML_HIP_F32_SPLIT (RDNA3, off by default): an F32 x F32 MUL_MAT with N >= 128 (the MoE router) as one f16 WMMA GEMM over
// hi/lo f16 splits of both operands (near-F32 accuracy). True when it took the path.
bool ggml_cuda_mul_mat_f32_split(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// GGML_HIP_HC_NORM_XF16 (with STRATA_DENSE + Q8ACT): a buffer for the q8-rounded f16 copy of an F32
// activation [M, K] at row stride *ld, which the next STRATA_DENSE matmul over src takes instead of
// converting. nullptr when off or not applicable. Returns void * so CUDA builds see no _Float16.
void * ggml_cuda_dense_x_prepare(ggml_backend_cuda_context & ctx, const void * src, int64_t M, int64_t K, int64_t * ld);

// GGML_HIP_HC_PRE_GEMM (with STRATA_DENSE + Q8ACT): the hc_up Q8_0 MUL_MAT and the gated DSV4_HC_PRE that
// reads its output in one GEMM with the stream mean as epilogue. True when it ran (pre's output written).
bool ggml_cuda_mul_mat_hc_pre_gemm(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, const ggml_tensor * pre);

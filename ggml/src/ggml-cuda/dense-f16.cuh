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

// GGML_HIP_F32_SKINNY (off by default): an F32 x F32 MUL_MAT with 8 < N <= 96 and M >= 64 on an LDS-tiled F32 kernel.
bool ggml_cuda_mul_mat_f32_skinny(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// GGML_HIP_F32_SPLIT (RDNA3, off by default): an F32 x F32 MUL_MAT with N >= 128 (the MoE router) as one f16 WMMA GEMM over
// hi/lo f16 splits of both operands (near-F32 accuracy). True when it took the path.
bool ggml_cuda_mul_mat_f32_split(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// GGML_HIP_HC_NORM_XF16 (with STRATA_DENSE + Q8ACT): a buffer for the q8-rounded f16 copy of an F32
// activation [M, K] at row stride *ld, which the next STRATA_DENSE matmul over src takes instead of
// converting. nullptr when off or not applicable. Returns void * so CUDA builds see no _Float16.
void * ggml_cuda_dense_x_prepare(ggml_backend_cuda_context & ctx, const void * src, int64_t M, int64_t K, int64_t * ld);
// GGML_HIP_DENSE_W8A8: the buffer prepare returned is Gufo's tiled Q8 layout (w8a8-gufo.cuh), not f16 rows
bool ggml_cuda_dense_x_tiled(const ggml_backend_cuda_context & ctx);
// forget the copy dense_x_prepare announced, when the caller ends up not writing it
void ggml_cuda_dense_x_release(const ggml_backend_cuda_context & ctx);

// GGML_HIP_HC_PRE_GEMM (with STRATA_DENSE + Q8ACT): the hc_up Q8_0 MUL_MAT and the gated DSV4_HC_PRE that
// reads its output in one GEMM with the stream mean as epilogue. True when it ran (pre's output written).
bool ggml_cuda_mul_mat_hc_pre_gemm(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, const ggml_tensor * pre);

// GGML_HIP_HC_XN_SKIP (with HC_NORM_INJECT, HC_NORM_XF16 and HC_UPMIX): the fused HC norm leaves xn unwritten when its
// only readers are the hc_down GEMM (which takes the f16 copy) and the upmix (which recomputes R * rs * w_norm).
struct ggml_cuda_hc_xn_skip {
    const void *  xn = nullptr;
    const float * R  = nullptr;
    int64_t       sr1 = 0, sr2 = 0;
    float *       rs = nullptr; // [nt][hc] rsqrt scales
    const float * w  = nullptr; // [hc][n_embd]
    int64_t       n_embd = 0, nt = 0;
    const void *  x16 = nullptr; // GGML_HIP_HC_UPMIX_XN=1: plain f16 xn rows [nt][hc*n_embd]
    const void *  q8t = nullptr; // GGML_HIP_HC_UPMIX_XN=2: the hc_down GEMM's tiled Q8 xn
};
bool ggml_cuda_hc_xn_skip_on();
// GGML_HIP_HC_UPMIX_XN=1|2 (default 0): the upmix reads xn as f16 rows the norm writes (1) or as the hc_down GEMM's
// tiled Q8 copy (2) instead of recomputing it from the f32 residual. Changes numerics.
int ggml_cuda_hc_upmix_xn_mode();
// the per-device f16 xn buffer for mode 1 (grown as needed, stream-ordered reuse)
void * ggml_cuda_hc_xn_f16(ggml_backend_cuda_context & ctx, int64_t nt, int64_t k);
// the per-device rs buffer for nt tokens (grown as needed, stream-ordered reuse)
float * ggml_cuda_hc_xn_rs(ggml_backend_cuda_context & ctx, int64_t nt);
void ggml_cuda_hc_xn_set(const ggml_backend_cuda_context & ctx, const ggml_cuda_hc_xn_skip & s);
// the record when xn is the skipped tensor's data, else nullptr
const ggml_cuda_hc_xn_skip * ggml_cuda_hc_xn_find(const ggml_backend_cuda_context & ctx, const void * xn);
// the hc_up MUL_MAT + gated HC_PRE pair that GGML_HIP_HC_UPMIX takes (same checks as the launcher)
bool ggml_cuda_hc_upmix_takes(const ggml_tensor * mm, const ggml_tensor * pre, int cc);

// GGML_HIP_DENSE_GU (with STRATA_DENSE + Q8ACT): gate and up Q8_0 MUL_MATs over one src1 and their SwiGLU as one
// GEMM over both weights. True when it ran (glu written).
bool ggml_cuda_mul_mat_dense_gu(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up, ggml_tensor * glu);

// GGML_HIP_GDN_INPROJ_CONV (with STRATA_DENSE, Q8ACT and DENSE_Q8W): the qwen4exp GDN qkv Q8_0 MUL_MAT, the state-form
// SSM_CONV over it and their SILU as one GEMM whose epilogue convolves, plus a kernel for the span edges and the cells.
// 0 off, 1 on, 2 also compares against the unfused kernels. True when it ran (silu and the conv cells written).
int  ggml_cuda_gdn_inproj_conv_mode();
void ggml_cuda_gdn_inproj_conv_decline(const char * why);
bool ggml_cuda_mul_mat_dense_conv(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, const ggml_tensor * conv, ggml_tensor * silu);

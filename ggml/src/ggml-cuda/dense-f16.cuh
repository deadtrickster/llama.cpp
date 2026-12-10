#pragma once

#include "common-context.cuh"

// GGML_HIP_DENSE_F16 (RDNA3, off by default): a dense MUL_MAT whose weight is Q8_0 runs as
// dequantize-to-F16 + a 128x256 f16 WMMA GEMM, Strata's prefill dense path, instead of MMQ.
// Returns true when the pair took the path (the caller then skips MMQ/BLAS).
bool ggml_cuda_mul_mat_dense_f16(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

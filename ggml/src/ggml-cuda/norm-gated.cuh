#pragma once

#include "common-context.cuh"

// GGML_CUDA_NORM_GATE: RMS_NORM -> MUL(weight) -> UNARY(SIGMOID, z) -> MUL in one kernel, qwen4exp's GDN output norm.
// Bit-identical to the fused RMS_NORM+MUL and UNARY+MUL kernels it replaces; false (nothing launched) for a shape
// whose rms_norm would not take the one-vector-per-thread path
bool ggml_cuda_op_rms_norm_gate(ggml_backend_cuda_context & ctx, const ggml_tensor * rms, const ggml_tensor * mul_w,
        const ggml_tensor * sig, ggml_tensor * out);

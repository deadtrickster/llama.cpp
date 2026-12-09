// fp16 WMMA MoE kernel for RDNA3/RDNA3_5, for MUL_MAT_ID with many experts.
//
// Declaration only; the body is HIP-only (see moe-f16.cu). Selected at run time by
// GGML_HIP_STRATA_MOE=1 and returns false when the shapes or types are not supported, so the
// caller can fall through to MMQ.
#pragma once

#include "common.cuh"
#include "mmid.cuh"

// True if the environment asks for this kernel (checked once).
bool ggml_cuda_strata_moe_enabled();

// Runs MUL_MAT_ID with the fp16 WMMA kernel. Returns false without touching dst if this kernel
// cannot handle the operands, in which case the caller must use another path.
bool ggml_cuda_mul_mat_id_f16(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst);

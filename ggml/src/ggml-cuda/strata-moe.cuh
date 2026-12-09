// Strata's prompt MoE kernels for RDNA3.5 (gfx1151), ported to ggml's MUL_MAT_ID.
#pragma once

#include "ggml.h"
#include "common-context.cuh"

#include <cstdint>

// GGML_HIP_STRATA_MOE=1, RDNA3.5, and this MUL_MAT_ID's types and shapes are the ones the ported
// kernel takes (see strata-moe.cu for the list and the reasons for each check).
bool ggml_cuda_strata_moe_ok(const ggml_tensor * dst, int cc);

// One MUL_MAT_ID on the ported kernel: the grouping, the int8 activation record and the GEMM.
void ggml_cuda_mul_mat_id_strata(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

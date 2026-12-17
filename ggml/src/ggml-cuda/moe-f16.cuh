#pragma once

#include "ggml.h"
#include "common-context.cuh"

// prefill MUL_MAT_ID on the gfx11 f16 WMMA, opt-in with GGML_HIP_MOE_F16=1 (see moe-f16.cu)
bool ggml_cuda_moe_f16_ok(const ggml_tensor * dst, int cc);

void ggml_cuda_mul_mat_id_moe_f16(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// gate, up and their SwiGLU as one pass (fusion.cu matches {MUL_MAT_ID, MUL_MAT_ID, GLU})
bool ggml_cuda_moe_f16_gu_ok(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu, int cc);

void ggml_cuda_moe_f16_gu(ggml_backend_cuda_context & ctx, const ggml_tensor * up, const ggml_tensor * gate,
                          ggml_tensor * glu);

// the down MUL_MAT_ID plus the router-weighted expert sum (fusion.cu, GGML_HIP_MOE_F16_REDUCE=1)
bool ggml_cuda_moe_f16_reduce_ok(const ggml_tensor * down, const ggml_tensor * weights, const ggml_tensor * out, int cc);

void ggml_cuda_moe_f16_reduce(ggml_backend_cuda_context & ctx, const ggml_tensor * down, const ggml_tensor * weights,
                              ggml_tensor * out);

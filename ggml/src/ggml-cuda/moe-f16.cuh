#pragma once

#include "ggml.h"
#include "common-context.cuh"

// prefill MUL_MAT_ID on the gfx11 f16 WMMA, opt-in with GGML_HIP_MOE_F16=1 (see moe-f16.cu)
bool ggml_cuda_moe_f16_ok(const ggml_tensor * dst, int cc);

void ggml_cuda_mul_mat_id_moe_f16(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// gate, up and their SwiGLU as one pass (fusion.cu matches {MUL_MAT_ID, MUL_MAT_ID, GLU})
bool ggml_cuda_moe_f16_gu_ok(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu, int cc);

// GGML_HIP_MOE_GUFO_H16: h16 = the GLU's one reader is a down this route takes (ggml_cuda_moe_gufo_h16_down_ok);
// the GLU rows then go out in f16 to a side buffer the down reads, and the F32 tensor is left unwritten
bool ggml_cuda_moe_gufo_h16_down_ok(const ggml_tensor * down);
void ggml_cuda_moe_f16_gu(ggml_backend_cuda_context & ctx, const ggml_tensor * up, const ggml_tensor * gate,
                          ggml_tensor * glu, bool h16 = false);

// the down MUL_MAT_ID plus the router-weighted expert sum (fusion.cu, GGML_HIP_MOE_F16_REDUCE=1)
bool ggml_cuda_moe_f16_reduce_ok(const ggml_tensor * down, const ggml_tensor * weights, const ggml_tensor * out, int cc);

void ggml_cuda_moe_f16_reduce(ggml_backend_cuda_context & ctx, const ggml_tensor * down, const ggml_tensor * weights,
                              ggml_tensor * out);

// GGML_HIP_MOE_SHEXP_ADD: the same sum plus the gated shared expert, written as the ffn_out ADD (shx * sig + sum)
bool ggml_cuda_moe_f16_shexp_add_ok(const ggml_tensor * down, const ggml_tensor * shx, const ggml_tensor * sig,
                                    const ggml_tensor * out);
void ggml_cuda_moe_f16_reduce_shexp(ggml_backend_cuda_context & ctx, const ggml_tensor * down, const ggml_tensor * weights,
                                    const ggml_tensor * shx, const ggml_tensor * sig, ggml_tensor * out);

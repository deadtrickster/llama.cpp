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
// a stream's f16 GLU rows must be read by their down inside the graph that wrote them
void ggml_cuda_moe_gufo_h16_graph_end(ggml_backend_cuda_context & ctx);
// frees the f16 GLU-row stash buffers of ctx, called by the context destructor
void ggml_cuda_moe_h16_free(ggml_backend_cuda_context & ctx);

// the down MUL_MAT_ID plus the router-weighted expert sum (fusion.cu, GGML_HIP_MOE_F16_REDUCE=1)
bool ggml_cuda_moe_f16_reduce_ok(const ggml_tensor * down, const ggml_tensor * weights, const ggml_tensor * out, int cc);

void ggml_cuda_moe_f16_reduce(ggml_backend_cuda_context & ctx, const ggml_tensor * down, const ggml_tensor * weights,
                              ggml_tensor * out);

// GGML_HIP_MOE_SHEXP_ADD: the same sum plus the gated shared expert, written as the ffn_out ADD (shx * sig + sum)
bool ggml_cuda_moe_f16_shexp_add_ok(const ggml_tensor * down, const ggml_tensor * shx, const ggml_tensor * sig,
                                    const ggml_tensor * out);
void ggml_cuda_moe_f16_reduce_shexp(ggml_backend_cuda_context & ctx, const ggml_tensor * down, const ggml_tensor * weights,
                                    const ggml_tensor * shx, const ggml_tensor * sig, ggml_tensor * out);

// GGML_HIP_MOE_SUM_IN_POST=1 (with MOE_SHEXP_ADD, default off): the down leaves its f16 expert rows in a per-device
// buffer and the weighted sum + gated shared expert is computed by the next fused HC post + norm, which reads ffn_out
// only through this record (Gufo's HcCombineMoeF16). Any other reader of key materializes the sum first.
struct ggml_cuda_moe_sum_pending {
    const void *  key    = nullptr; // ffn_out's data, left unwritten
    const void *  h      = nullptr; // [nt * 10][M] f16 expert rows
    const float * w      = nullptr; // [nt][10] router weights
    const float * shx    = nullptr; // [nt][shx_s1] shared expert rows
    int64_t       shx_s1 = 0;
    const float * sig    = nullptr; // [nt] sigmoided shared-expert gate
    int64_t       M      = 0;
    int64_t       nt     = 0;
};
bool ggml_cuda_moe_sum_in_post_on();
void ggml_cuda_moe_f16_reduce_shexp_defer(ggml_backend_cuda_context & ctx, const ggml_tensor * down, const ggml_tensor * weights,
                                          const ggml_tensor * shx, const ggml_tensor * sig, ggml_tensor * out);
// the pending record of this device, or nullptr
const ggml_cuda_moe_sum_pending * ggml_cuda_moe_sum_pending_get(const ggml_backend_cuda_context & ctx);
void ggml_cuda_moe_sum_pending_clear(const ggml_backend_cuda_context & ctx);
// writes the pending sum into its key (for a reader other than the fused post) and clears the record
void ggml_cuda_moe_sum_materialize(ggml_backend_cuda_context & ctx);

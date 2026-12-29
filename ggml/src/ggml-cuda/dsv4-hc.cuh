#include "common-context.cuh"
#include "ggml.h"

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// weights_scale: the SCALE node of a fused MUL -> ADD -> SIGMOID -> SCALE chain feeding src[1]
void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * weights_scale = nullptr);
// the hyper-connection read: the hc_down rows and the hc_inject rows from one pass over the activation
void ggml_cuda_op_dsv4_hc_read(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// gate_scale_in/gate_scale_out: the SCALE nodes of a fused [SCALE ->] SIGMOID -> SCALE chain feeding src[2]
void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in = nullptr, const ggml_tensor * gate_scale_out = nullptr);
// fused MUL(x, scale_in) -> ADD(base) -> SIGMOID -> SCALE, dst is the SCALE node
void ggml_cuda_op_dsv4_hc_weights(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * scale_in,
        const ggml_tensor * base, ggml_tensor * dst);
// [hc-res] GGML_HIP_HC_RES_DEFER: def_post/def_gate_scale_out are the attention-side SIGMOID -> SCALE -> HC_POST
// that post_node's residual is; the kernel computes it from that post's inputs and never writes it. res_unread: no
// node reads post_node outside the group, so the residual is written only when an XN_SKIP upmix reads it. res16: the
// residual goes out as BF16 (GGML_HIP_HC_RES_BF16) for the next fused combines.
struct ggml_cuda_hc_res_opts {
    const ggml_tensor * def_post           = nullptr;
    const ggml_tensor * def_gate_scale_out = nullptr;
    bool                res_unread         = false;
    bool                res16              = false;
};
// [UNARY sigmoid -> SCALE -> HC_POST ->] RMS_NORM -> MUL -> MUL_MAT(f32 inject) -> SCALE in one kernel;
// post_node/gate_scale_out null for the form without HC_POST. False when the shapes do not fit.
bool ggml_cuda_op_dsv4_hc_norm_inject(ggml_backend_cuda_context & ctx, const ggml_tensor * post_node,
        const ggml_tensor * gate_scale_out, const ggml_tensor * rms, const ggml_tensor * mul, const ggml_tensor * mm,
        const ggml_tensor * scale_node, bool skip_xn = false, bool xn_alias = false, const ggml_cuda_hc_res_opts & ro = {});
// the shape, type and alignment checks of ggml_cuda_op_dsv4_hc_norm_inject, without a launch
bool ggml_cuda_dsv4_hc_norm_inject_ok(const ggml_tensor * post_node, const ggml_tensor * gate_scale_out,
        const ggml_tensor * rms, const ggml_tensor * mul, const ggml_tensor * mm, const ggml_tensor * scale_node,
        const ggml_tensor * def_post = nullptr, const ggml_tensor * def_gate_scale_out = nullptr);
// [hc-res] GGML_HIP_HC_RES_DEFER / GGML_HIP_HC_RES_BF16 (default off)
bool ggml_cuda_hc_res_defer_on();
bool ggml_cuda_hc_res_bf16_on();
// [hc-res] the residual a fused combine left as BF16 on this device, or null; reset at the start of a graph
const void * ggml_cuda_hc_res16_get(const ggml_backend_cuda_context & ctx);
void ggml_cuda_hc_res16_reset(const ggml_backend_cuda_context & ctx);
// GGML_HIP_HC_DEC: the hyper-connection read of a graph of up to 8 rows, [HC_POST ->] RMS_NORM .. DSV4_HC_PRE.
// post/post_scale: the SIGMOID -> SCALE -> DSV4_HC_POST in front, or null. False when the shapes do not fit.
bool ggml_cuda_op_dsv4_hc_dec(ggml_backend_cuda_context & ctx, const ggml_tensor * post, const ggml_tensor * post_scale,
        const ggml_tensor * rms, const ggml_tensor * mul,
        const ggml_tensor * inj_mm, const ggml_tensor * inj_sc, const ggml_tensor * down_mm, const ggml_tensor * down_sc,
        const ggml_tensor * up_mm, ggml_tensor * pre);
// GGML_HIP_SHEXP_TAIL: MUL_MAT(f32 gate row) -> SIGMOID -> MUL -> ADD, the shared-expert gate and the FFN sum, in
// one kernel. False when the shapes do not fit.
bool ggml_cuda_op_shexp_tail(ggml_backend_cuda_context & ctx, const ggml_tensor * gate_mm, const ggml_tensor * mul,
        const ggml_tensor * add);

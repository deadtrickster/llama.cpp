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
// [UNARY sigmoid -> SCALE -> HC_POST ->] RMS_NORM -> MUL -> MUL_MAT(f32 inject) -> SCALE in one kernel;
// post_node/gate_scale_out null for the form without HC_POST. False when the shapes do not fit.
bool ggml_cuda_op_dsv4_hc_norm_inject(ggml_backend_cuda_context & ctx, const ggml_tensor * post_node,
        const ggml_tensor * gate_scale_out, const ggml_tensor * rms, const ggml_tensor * mul, const ggml_tensor * mm,
        const ggml_tensor * scale_node);

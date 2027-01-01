#include "common-arch.cuh"
#include "common-context.cuh"
#include "fusion.cuh"
#include "qsa-pad-skip.h"
#include <cstdlib>
#include "graph.cuh"
#include "dsv4-hc.cuh"
#include "fattn.cuh"
#include "dense-f16.cuh"
#include "binbcast.cuh"
#include "fp8.cuh"
#include "gated_delta_net.cuh"
#include "gdn-dec8.cuh"
#include "inkling2.cuh"
#include "internal-ops.cuh"
#include "lightning-indexer.cuh"
#include "mm.cuh"
#include "mmq-few.cuh"
#include "mmvf.cuh"
#include "mmvq.cuh"
#include "moe-weighted-reduction.cuh"
#include "norm.cuh"
#include "norm-gated.cuh"
#include "qsa-sel-fused.cuh"
#include "rope.cuh"
#include "snake.cuh"
#include "softcap.cuh"
#include "affine-sigmoid.cuh"
#include "repeat-mul-add.cuh"
#include "slice-mean.cuh"
#include "ssm-conv.cuh"
#include "ssm-scan.cuh"
#include "strata-moe.cuh"
#include "moe-f16.cuh"
#include "topk-moe.cuh"
#include "skinny.cuh"
#include "hc-wide.cuh"
#include "unary.cuh"

#include <algorithm>
#include <cstring>
#include <initializer_list>
#include <unordered_map>

// GGML_CUDA_GDN_FUSE=1 enables the GDN gate fusions below: a softplus/sigmoid row gate multiplied over
// the token axis of a speculative verify step. Unset is the incumbent graph, and its launches, exactly.
static bool ggml_cuda_gdn_fuse() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_GDN_FUSE");
        return env != nullptr && atoi(env) != 0;
    }();
    return enabled;
}

// a row that broadcasts over the token axis of node: ne[0] is the head axis, ne[1..3] are 1. nb[0] is
// checked too, because the fused kernel reads the row linearly inside a row.
static bool ggml_cuda_gdn_row(const ggml_tensor * b, const ggml_tensor * node) {
    return b != nullptr && b->type == GGML_TYPE_F32 && b->nb[0] == ggml_type_size(b->type) &&
        ggml_is_contiguous_1(b) && b->ne[0] == node->ne[0] &&
        (ggml_are_same_shape(b, node) || (b->ne[1] == 1 && b->ne[2] == 1 && b->ne[3] == 1));
}

// the weight scale forms that the fused gate/up/GLU kernels apply: per-tensor or per-expert, NVFP4 (mmvq/mmq) or F8 (mmvf)
static bool ggml_cuda_mm_weight_scale_fusable(const ggml_tensor * mm) {
    const ggml_tensor * s = ggml_get_src_scale(mm, 0);
    return s && s->type == GGML_TYPE_F32 && ggml_is_contiguous(s) &&
        ggml_nelements(s) == (mm->op == GGML_OP_MUL_MAT_ID ? mm->src[0]->ne[2] : 1) &&
        (mm->src[0]->type == GGML_TYPE_NVFP4 || mm->src[0]->type == GGML_TYPE_F8_E4M3);
}

static bool ggml_cuda_should_fuse_mul_mat(const ggml_tensor * ffn_up,
                                          const ggml_tensor * ffn_gate,
                                          const ggml_tensor * glu,
                                          const ggml_tensor * ffn_up_bias = nullptr,
                                          const ggml_tensor * ffn_gate_bias = nullptr) {
    const bool has_bias = ffn_up_bias != nullptr || ffn_gate_bias != nullptr;

    if (has_bias && (!ffn_up_bias || !ffn_gate_bias)) {
        return false;
    }

    const bool is_mul_mat     = ffn_up->op == GGML_OP_MUL_MAT     && ffn_gate->op == GGML_OP_MUL_MAT     && glu->op == GGML_OP_GLU;
    const bool is_mul_mat_id  = ffn_up->op == GGML_OP_MUL_MAT_ID  && ffn_gate->op == GGML_OP_MUL_MAT_ID  && glu->op == GGML_OP_GLU;

    GGML_ASSERT(ffn_up && ffn_gate && glu);

    if (!is_mul_mat && !is_mul_mat_id) {
        return false;
    }

    if (ggml_get_src_scale(ffn_up, 0) || ggml_get_src_scale(ffn_gate, 0)) {
        if (!ggml_cuda_mm_weight_scale_fusable(ffn_up) || !ggml_cuda_mm_weight_scale_fusable(ffn_gate)) {
            return false;
        }
    }

    const ggml_op expected_bias_op = is_mul_mat ? GGML_OP_ADD : GGML_OP_ADD_ID;
    const ggml_tensor * ffn_up_out   = has_bias ? ffn_up_bias   : ffn_up;
    const ggml_tensor * ffn_gate_out = has_bias ? ffn_gate_bias : ffn_gate;

    if (glu->src[0] != ffn_gate_out || glu->src[1] != ffn_up_out) {
        return false;
    }

    if (has_bias) {
        if (ffn_up_bias->op != expected_bias_op || ffn_gate_bias->op != expected_bias_op) {
            return false;
        }

        if (expected_bias_op == GGML_OP_ADD) {
            const bool up_has_mul   = ffn_up_bias->src[0] == ffn_up || ffn_up_bias->src[1] == ffn_up;
            const bool gate_has_mul = ffn_gate_bias->src[0] == ffn_gate || ffn_gate_bias->src[1] == ffn_gate;
            if (!up_has_mul || !gate_has_mul) {
                return false;
            }
        } else { // GGML_OP_ADD_ID
            if (ffn_up_bias->src[0] != ffn_up || ffn_gate_bias->src[0] != ffn_gate) {
                return false;
            }
            if (ffn_up_bias->src[2] != ffn_up->src[2] || ffn_gate_bias->src[2] != ffn_gate->src[2]) {
                return false;
            }
        }
    }

    if (ffn_up->src[0]->type != ffn_gate->src[0]->type || !ggml_are_same_shape(ffn_up->src[0], ffn_gate->src[0]) ||
        !ggml_are_same_stride(ffn_up->src[0], ffn_gate->src[0])) {
        return false;
    }

    if (ffn_up->src[1] != ffn_gate->src[1]) {
        return false;
    }

    if (is_mul_mat_id && ffn_up->src[2] != ffn_gate->src[2]) {
        return false;
    }

    static constexpr std::array<ggml_glu_op, 4> valid_glu_ops = { GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU_OAI, GGML_GLU_OP_SWIGLU_CLAMP };

    if (std::find(valid_glu_ops.begin(), valid_glu_ops.end(), ggml_get_glu_op(glu)) == valid_glu_ops.end()) {
        return false;
    }

    if (const bool swapped = ggml_get_op_params_i32(glu, 1); swapped) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_mul_mat_vec_f(const ggml_tensor * tensor, const ggml_tensor * gate = nullptr) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool is_mul_mat_id = tensor->op == GGML_OP_MUL_MAT_ID;

    bool use_mul_mat_vec_f =
        (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16 ||
         src0->type == GGML_TYPE_F8_E4M3) &&
        (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) && (dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_BF16);

    const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int64_t ne11  = is_mul_mat_id ? src1->ne[2] : src1->ne[1];
    // a MUL_MAT_ID with an F32 src1 keeps the MUL_MAT rule here, with a BF16 src1 it takes MMVF where
    // ggml_cuda_mul_mat_id does, since MMF can not read a BF16 src1
    const bool mul_mat_id_rule = is_mul_mat_id && src1->type == GGML_TYPE_BF16;
    use_mul_mat_vec_f = use_mul_mat_vec_f &&
        ggml_cuda_should_use_mmvf(src0, src1->type, dst->type, cc, warp_size, ne11, mul_mat_id_rule);

    if (gate && !ggml_cuda_should_use_mmvf(gate->src[0], src1->type, dst->type, cc, warp_size, ne11, mul_mat_id_rule)) {
        return false;
    }

    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] != 1) {
        return false;
    }


    return use_mul_mat_vec_f;
}

bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor, bool has_bias_or_scale) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                                   ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) &&
                                   src0->view_src;

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    bool use_mul_mat_vec_q = ggml_cuda_should_use_mmvq(src0->type, cc, src1->ne[1]) && !bad_padding_clear &&
                             (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) &&
                             (dst->type  == GGML_TYPE_F32 || dst->type  == GGML_TYPE_BF16);

    // fusion is not universally faster on Pascal
    if (cc < GGML_CUDA_CC_VOLTA) {
        return false;
    }
    // MUL_MAT: batches up to MMVQ_MAX_BATCH_SIZE (a speculative verify batch is 2-4 tokens; the
    // shared expert of a MoE layer is 3 mat-vecs per token otherwise) but gate-only past batch 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1 && has_bias_or_scale) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] > get_mmvq_mmid_max_batch(src0->type, cc)) {
        // the grouped kernel takes a fused gate/up when it takes the unfused MUL_MAT_IDs (GGML_CUDA_MOE_GROUPED_FUSE)
        return !has_bias_or_scale && use_mul_mat_vec_q && ggml_cuda_moe_grouped_fuse_ok(tensor);
    }

    // do not fuse the matmuls that few-row MMQ takes in ggml_cuda_mul_mat_id
    if (tensor->op == GGML_OP_MUL_MAT_ID && ggml_cuda_should_use_mmq_few(src0, src1, tensor->src[2], tensor, cc)) {
        return false;
    }

    return use_mul_mat_vec_q;
}

static bool ggml_cuda_match_shared_expert(const ggml_cgraph * graph, int routed_idx, int shared_idx) {
    if (routed_idx + 2 >= graph->n_nodes || shared_idx + 2 >= graph->n_nodes || shared_idx < routed_idx + 3) {
        return false;
    }
    const int nodes[] = { routed_idx, routed_idx + 1, routed_idx + 2, shared_idx, shared_idx + 1, shared_idx + 2 };
    const ggml_op ops[] = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU,
                           GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU };
    const int outputs[] = { routed_idx + 2, shared_idx + 2 };
    if (!ggml_can_fuse_subgraph_ext(graph, nodes, 6, ops, outputs, 2)) {
        return false;
    }

    const ggml_tensor * routed = graph->nodes[routed_idx + 2];
    const ggml_tensor * shared = graph->nodes[shared_idx + 2];
    const ggml_tensor * gate = routed->src[0];
    const ggml_tensor * up = routed->src[1];
    const ggml_tensor * shared_gate = shared->src[0];
    const ggml_tensor * shared_up = shared->src[1];
    const auto is_pair = [&](const ggml_tensor * a, const ggml_tensor * b, int idx) {
        return (a == graph->nodes[idx] && b == graph->nodes[idx + 1]) ||
               (b == graph->nodes[idx] && a == graph->nodes[idx + 1]);
    };
    // only batch-size independent checks here: graph_optimize must produce the same graph topology for every ubatch
    // size, otherwise ggml-alloc has to re-reserve (and the scheduler to synchronize) at runtime.
    // the MMVQ batch size check is done in ggml_cuda_try_fuse
    if (!is_pair(gate, up, routed_idx) || !is_pair(shared_gate, shared_up, shared_idx) ||
            !ggml_cuda_should_fuse_mul_mat(up, gate, routed) ||
            !ggml_cuda_should_fuse_mul_mat(shared_up, shared_gate, shared) ||
            ggml_get_src_scale(up, 0) || ggml_get_src_scale(shared_up, 0) ||
            !up->src[0]->buffer ||
            !ggml_is_quantized(up->src[0]->type)) {
        return false;
    }
    const ggml_tensor * input = up->src[1];
    const ggml_tensor * weight = up->src[0];
    const ggml_tensor * shared_weight = shared_up->src[0];
    if (input->op != GGML_OP_RESHAPE || input->src[0] != shared_up->src[1] ||
            input->ne[1] != 1 || input->ne[3] != 1 || !ggml_is_contiguous(input) ||
            !ggml_is_contiguous(shared_up->src[1]) || !ggml_is_matrix(shared_up->src[1]) ||
            weight->type != shared_weight->type || weight->ne[0] != shared_weight->ne[0] ||
            weight->ne[1] != shared_weight->ne[1] || weight->nb[1] != shared_weight->nb[1] || weight->ne[3] != 1 ||
            !ggml_is_matrix(shared_weight) || !ggml_is_contiguous(shared_weight) ||
            !ggml_is_contiguous(shared_gate->src[0]) || !ggml_is_contiguous(routed) || !ggml_is_contiguous(shared)) {
        return false;
    }
    if (shared_weight->op != GGML_OP_NONE || shared_gate->src[0]->op != GGML_OP_NONE || routed->type != shared->type ||
            ggml_get_glu_op(routed) != ggml_get_glu_op(shared) ||
            ggml_get_op_params_f32(routed, 3) != ggml_get_op_params_f32(shared, 3)) {
        return false;
    }
    return true;
}

// Buffer- and batch-size independent, so graph_optimize produces the same graph topology for every ubatch size (see #29986).
static bool ggml_cuda_mul_mat_q_fusion_matches(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu, const int device) {
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];

    if ((up->op != GGML_OP_MUL_MAT && up->op != GGML_OP_MUL_MAT_ID) || !ggml_cuda_mmq_fusion_supported(x_up->type) ||
            (y->type != GGML_TYPE_F32 && y->type != GGML_TYPE_BF16)) {
        return false;
    }

    // The fused kernel is only compiled for weights whose rows fill whole tiles (no fallback).
    if (ggml_cuda_mmq_needs_fallback(x_up->ne[1])) {
        return false;
    }

    if (!ggml_cuda_should_fuse_mul_mat(up, gate, glu)) {
        return false;
    }

    // The fused kernel runs both MUL_MATs at one src1 precision, see ggml_cuda_mul_mat_q.
    if (ggml_prec_get_src(up, 1) != ggml_prec_get_src(gate, 1)) {
        return false;
    }

    // The fused write-back applies SWIGLU_OAI with the default alpha and limit of ggml_cuda_op_swiglu_oai_single.
    if (ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU_OAI && (ggml_get_op_params_f32(glu, 2) != 1.702f || ggml_get_op_params_f32(glu, 3) != 7.0f)) {
        return false;
    }

    // NVIDIA only: the fused write-back relies on the MMA accumulator layout.
    return turing_mma_available(ggml_cuda_info().devices[device].cc);
}

static bool ggml_cuda_should_fuse_mul_mat_q(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu) {
    // A hinted matmul can be fused, but its unfused path may be faster (e.g. FWHT for GGML_HINT_SRC0_IS_HADAMARD).
    if (ggml_get_op_params_i32(up, 1) != GGML_HINT_NONE || ggml_get_op_params_i32(gate, 1) != GGML_HINT_NONE) {
        return false;
    }

    // The padding of a compute-buffer weight that is a view cannot be cleared, see ggml_cuda_mul_mat.
    const auto bad_padding_clear = [](const ggml_tensor * x) {
        return ggml_backend_buffer_get_usage(x->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
            ggml_nbytes(x) != ggml_backend_buffer_get_alloc_size(x->buffer, x) && x->view_src;
    };
    const int device = ggml_cuda_get_device();
    if (!ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, device) || bad_padding_clear(up->src[0]) || bad_padding_clear(gate->src[0])) {
        return false;
    }

    // The batch size checks are done here, not in ggml_cuda_mul_mat_q_fusion_matches.
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];
    const int           cc   = ggml_cuda_info().devices[device].cc;

    // For MUL_MAT_ID: the MMVQ/MMQ choice of ggml_cuda_mul_mat_id, with the nominal tiles of all experts (the per-expert token counts are only known on the GPU).
    const bool    is_id     = up->op == GGML_OP_MUL_MAT_ID;
    const int64_t ncols     = is_id ? y->ne[2]    : y->ne[1];
    const int64_t nchannels = is_id ? x_up->ne[2] : y->ne[2]*y->ne[3];
    const bool    use_mmvq  = is_id ? ncols <= get_mmvq_mmid_max_batch(x_up->type, cc) : ggml_cuda_should_use_mmvq(x_up->type, cc, ncols);
    // do not fuse the matmuls that few-row MMQ takes in ggml_cuda_mul_mat; for MUL_MAT_ID the fused MMQ keeps the expert gate and up
    if (!is_id && ggml_cuda_should_use_mmq_few(x_up, y, nullptr, up, cc)) {
        return false;
    }
    if (use_mmvq || !ggml_cuda_should_use_mmq(x_up->type, cc, ncols, /*n_experts =*/ is_id ? x_up->ne[2] : 0)) {
        return false;
    }

    // The fused kernel needs one block per tile (no stream-k split), so only fuse if the tiling is efficient.
    return ggml_cuda_mmq_fusion_is_efficient(x_up->type, ggml_prec_get_src(up, 1), x_up->ne[1], ncols, nchannels, device);
}

static bool ggml_cuda_should_fuse_rope_set_rows(const ggml_tensor * rope,
                                                const ggml_tensor * view,
                                                const ggml_tensor * set_rows) {

    if (rope->op != GGML_OP_ROPE || view->op != GGML_OP_VIEW || set_rows->op != GGML_OP_SET_ROWS) {
        return false;
    }
    // ne3 not tested
    if (rope->src[0]->ne[3] != 1) {
        return false;
    }

    if (set_rows->type != GGML_TYPE_F32 && set_rows->type != GGML_TYPE_F16 && set_rows->type != GGML_TYPE_BF16) {
        return false;
    }

    // BF16 rope fuses into an F16 or BF16 cache, other ropes not into a BF16 cache
    if (rope->type == GGML_TYPE_BF16 ? set_rows->type == GGML_TYPE_F32 : set_rows->type == GGML_TYPE_BF16) {
        return false;
    }

    if (set_rows->src[1]->type != GGML_TYPE_I64) {
        return false;
    }

    // The view should flatten two dims of rope into one dim
    if (!ggml_is_contiguous(view) || view->ne[0] != rope->ne[0] * rope->ne[1]) {
        return false;
    }

    // Only norm/neox/multi shaders have the fusion code
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
        mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }

    return true;
}

// a BF16 rope written as F32 (flash attention reads Q as F32)
static bool ggml_cuda_should_fuse_rope_cpy(const ggml_tensor * rope, const ggml_tensor * cpy) {
    if (rope->op != GGML_OP_ROPE || cpy->op != GGML_OP_CPY || cpy->src[0] != rope) {
        return false;
    }

    if (rope->src[0]->type != GGML_TYPE_BF16 || rope->type != GGML_TYPE_BF16 || cpy->type != GGML_TYPE_F32) {
        return false;
    }

    // the kernel writes cpy with the strides of rope
    if (!ggml_is_contiguous(rope) || !ggml_is_contiguous(cpy)) {
        return false;
    }

    const int mode = ((const int32_t *) rope->op_params)[2];
    return mode == GGML_ROPE_TYPE_NORMAL || mode == GGML_ROPE_TYPE_NEOX ||
           mode == GGML_ROPE_TYPE_MROPE  || mode == GGML_ROPE_TYPE_IMROPE;
}

static bool ggml_cuda_should_fuse_rms_norm_mul_rope(const ggml_tensor * rms_norm,
                                                    const ggml_tensor * mul,
                                                    const ggml_tensor * rope) {
    if (rms_norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || rope->op != GGML_OP_ROPE) {
        return false;
    }

    // x is F32 or BF16, the norm weight is F32
    const ggml_type     type    = rms_norm->src[0]->type;
    const ggml_tensor * mul_src = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
    if ((type != GGML_TYPE_F32 && type != GGML_TYPE_BF16) || rms_norm->type != type ||
        mul_src->type != GGML_TYPE_F32 || mul->type != type || rope->type != type) {
        return false;
    }

    if (rope->src[0] != mul) {
        return false;
    }

    // the fused kernel does not write rms_norm or mul, so they cannot be the weight or the freq factors
    if (mul->src[0] == mul->src[1]) {
        return false;
    }
    for (int i = 1; i < GGML_MAX_SRC; ++i) {
        if (rope->src[i] == rms_norm || rope->src[i] == mul) {
            return false;
        }
    }

    //if rms norm is the B operand, then we don't handle broadcast
    if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
        return false;
    }

    if (!ggml_are_same_shape(rms_norm, mul)) {
        return false;
    }

    //rms_norm kernel assumes contiguous rows
    if (!ggml_is_contiguous_rows(rms_norm->src[0]) ||
        !ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
        return false;
    }

    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
        mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }

    if (mode & GGML_ROPE_TYPE_MROPE) {
        int sections[4];
        memcpy(sections, (const int32_t *) rope->op_params + 11, sizeof(int) * 4);
        const int sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
        if ((sections[0] <= 0 && sections[1] <= 0 && sections[2] <= 0) || sect_dims <= 0) {
            return false;
        }
    }

    const int n_dims = ((const int32_t *) rope->op_params)[1];
    if (n_dims % 2 != 0 || rope->src[0]->ne[0] % 2 != 0) {
        return false;
    }

    // ggml_rope_set_offset is not yet supported in the fused kernel
    const int n_offs = ((const int32_t *) rope->op_params)[15];
    if (n_offs != 0) {
        return false;
    }

    return true;
}

// match gated_delta_net + the strided cpy that scatters its state snapshots into the cache
// (slot i -> rollback group i, slot 0 newest), so the kernel can write them and skip the cpy.
static int ggml_cuda_try_gdn_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_gated_delta_net_fused_cache & fused_state_cpy) {
    const ggml_tensor * gdn = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the gdn output must not be a graph output
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 ||
        (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const ggml_tensor * src_v     = gdn->src[2];
    const int64_t       S_v       = src_v->ne[0];
    const int64_t       H         = src_v->ne[1];
    const int64_t       n_tokens  = src_v->ne[2];
    const int64_t       n_seqs    = src_v->ne[3];
    const int64_t       D         = S_v * S_v * H;
    const int64_t       K         = ggml_get_op_params_i32(gdn, 0); // snapshot slot count
    const int64_t       n_written = std::min<int64_t>(n_tokens, K); // newest n_written slots are written

    // snapshot tail starts right after the attention scores
    const size_t tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    // snapshot cpy is the first real node after the gdn (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the gdn snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D (the per-seq stride the kernel
    // assumes). ggml_cpy pins src to the same element count.
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback group 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;

    // rs_replay: the next 4 real nodes may store the k, v, g, beta inputs into the pending rows
    if (gdn->src[6] != nullptr && gdn->src[3]->ne[0] == 1) {
        int    j = node_idx + skip + 1;
        int    skip_in = skip;
        float * in_dst[4];
        int64_t in_nb2[4];
        int64_t in_nb3[4];
        int i = 0;
        for (; i < 4 && j < cgraph->n_nodes; ++j) {
            const ggml_tensor * n = cgraph->nodes[j];
            if (ggml_cuda_is_view_or_noop(n)) {
                continue;
            }
            const ggml_tensor * in = gdn->src[1 + i];
            const ggml_tensor * d  = n->src[1];
            // the cpy reads the whole input, directly or through a view of the same data
            const ggml_tensor * s0 = n->src[0];
            const bool whole_in = s0 == in || (s0 != nullptr && s0->data == in->data && ggml_are_same_shape(s0, in) &&
                                               ggml_are_same_stride(s0, in));
            if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT) || !whole_in ||
                d->type != GGML_TYPE_F32 || d->data == nullptr || !ggml_are_same_shape(d, in) ||
                d->nb[0] != sizeof(float) || d->nb[1] != d->ne[0]*sizeof(float) || d->nb[2] != d->ne[0]*d->ne[1]*sizeof(float)) {
                break;
            }
            in_dst[i] = (float *) d->data;
            in_nb2[i] = d->nb[2] / sizeof(float);
            in_nb3[i] = d->nb[3] / sizeof(float);
            skip_in   = j - node_idx;
            ++i;
        }
        if (i == 4) {
            for (int c = 0; c < 4; ++c) {
                fused_state_cpy.in_dst[c] = in_dst[c];
                fused_state_cpy.in_nb2[c] = in_nb2[c];
                fused_state_cpy.in_nb3[c] = in_nb3[c];
            }
            skip = skip_in;
        }
    }

    return skip;
}

// match ssm_scan + the strided cpy that scatters its state snapshots into the cache, so the kernel writes them and skips the cpy
static int ggml_cuda_try_ssm_scan_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_ssm_scan_fused_cache & fused_state_cpy) {
    const ggml_tensor * ssm = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the scan output must not be a graph output
    if (ssm->op != GGML_OP_SSM_SCAN || ssm->type != GGML_TYPE_F32 || (ssm->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const int64_t K = ggml_get_op_params_i32(ssm, 0); // snapshot slot count

    const ggml_tensor * s = ssm->src[0];
    const ggml_tensor * x = ssm->src[1];
    const ggml_tensor * A = ssm->src[3];

    const int64_t d_state = s->ne[0];
    const int64_t D       = d_state * s->ne[1] * x->ne[1]; // d_state * head_dim * n_head
    const int64_t n_tok   = x->ne[2];
    const int64_t n_seqs  = x->ne[3];

    // only the mamba-2 kernels (group scan and SSD) write to the cache; mamba-1 still uses the cpy
    if (A->nb[1] != sizeof(float) || (d_state != 96 && d_state != 128 && d_state != 256)) {
        return 0;
    }

    // the scan reads its input rows from the cache (picked by ids), so with more than one seq a seq can read a row that another seq writes in the same launch
    if (n_seqs != 1) {
        return 0;
    }

    const int64_t n_written = std::min<int64_t>(n_tok, K);
    const size_t  tail_off  = ggml_row_size(GGML_TYPE_F32, ggml_nelements(x));

    // snapshot cpy is the first real node after the scan (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the scan snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this scan's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != ssm || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D, the per-seq stride the kernel takes from src0->nb[3]
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback slot 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;
    return skip;
}

// expert group selection from build_moe_ffn (n_expert_groups > 1)
// src0/src1 index into this table, -1 is the (biased) probs, -2 is not checked
static const struct {
    ggml_op op;
    int     src0;
    int     src1;
} topk_moe_group_pattern[] = {
    { GGML_OP_RESHAPE,  -1, -2 }, //  0: [n_exp_per_group, n_expert_groups, n_tokens]
    { GGML_OP_RESHAPE,   0, -2 }, //  1: [1, n_exp_per_group, n_expert_groups, n_tokens]
    { GGML_OP_ARGSORT,   0, -2 }, //  2
    { GGML_OP_VIEW,      2, -2 }, //  3: top-2 per group
    { GGML_OP_GET_ROWS,  1,  3 }, //  4
    { GGML_OP_RESHAPE,   4, -2 }, //  5
    { GGML_OP_SUM_ROWS,  5, -2 }, //  6: group scores
    { GGML_OP_RESHAPE,   6, -2 }, //  7
    { GGML_OP_ARGSORT,   7, -2 }, //  8
    { GGML_OP_VIEW,      8, -2 }, //  9: top n_group_used groups
    { GGML_OP_GET_ROWS,  0,  9 }, // 10
    { GGML_OP_FILL,      0, -2 }, // 11
    { GGML_OP_SET_ROWS, 10,  9 }, // 12: unused groups -> -inf
    { GGML_OP_RESHAPE,  12, -2 }, // 13: [n_expert, n_tokens]
};

static bool ggml_cuda_topk_moe_group_fusion(const struct ggml_cgraph * cgraph, int node_idx, const ggml_tensor * selection, ggml_cuda_topk_moe_args & args) {
    const int n_ops = (int) std::size(topk_moe_group_pattern);
    if (node_idx + n_ops > cgraph->n_nodes) {
        return false;
    }

    ggml_tensor ** nodes = cgraph->nodes + node_idx;
    auto src_ok = [&](const ggml_tensor * src, int idx) {
        return idx == -2 || src == (idx == -1 ? selection : nodes[idx]);
    };

    for (int i = 0; i < n_ops; i++) {
        const auto & p = topk_moe_group_pattern[i];
        if (nodes[i]->op != p.op || !src_ok(nodes[i]->src[0], p.src0) || !src_ok(nodes[i]->src[1], p.src1)) {
            return false;
        }
    }

    const int n_groups     = nodes[0]->ne[1];
    const int n_group_used = nodes[9]->ne[0];

    if (nodes[3]->ne[0] != 2 || nodes[12]->src[2] != nodes[11] || ggml_get_op_params_f32(nodes[11], 0) != -INFINITY ||
            n_groups > WARP_SIZE) {
        return false;
    }

    args.n_groups     = n_groups;
    args.n_group_used = n_group_used;
    return true;
}

static bool ggml_cuda_topk_moe_fusion(const struct ggml_cgraph * cgraph, int node_idx, ggml_cuda_topk_moe_args & args) {
    args.sigmoid         = false;
    args.sqrt_softplus   = false;
    args.softmax         = false;
    args.delayed_softmax = false;
    args.prob_bias       = false;
    args.norm            = false;
    args.norm_bias       = false;
    args.n_groups        = 0;
    args.n_group_used    = 0;

    const int      n_nodes = cgraph->n_nodes;
    ggml_tensor ** nodes   = cgraph->nodes;

    if (nodes[node_idx]->op == GGML_OP_SOFT_MAX) {
        args.softmax = true;
    }

    if (nodes[node_idx]->op == GGML_OP_UNARY) {
        const ggml_unary_op unary_op = ggml_get_unary_op(nodes[node_idx]);
        if (unary_op == GGML_UNARY_OP_SIGMOID) {
            args.sigmoid = true;
        } else if (unary_op == GGML_UNARY_OP_SOFTPLUS && node_idx + 1 < n_nodes &&
                   nodes[node_idx + 1]->op == GGML_OP_SQRT && nodes[node_idx + 1]->src[0] == nodes[node_idx]) {
            // sqrt(softplus(x)) scoring (DeepSeek-V4)
            args.sqrt_softplus = true;
            node_idx++;
        } else {
            return false;
        }
    }

    if (nodes[node_idx]->op == GGML_OP_ARGSORT) {
        args.delayed_softmax = true;
    }

    node_idx++;

    if (args.sigmoid || args.sqrt_softplus || args.softmax) {
        // SOFTMAX -> RESHAPE
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_RESHAPE ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx];
        node_idx++;

        if (node_idx >= n_nodes) {
            return false;
        }

        // src of bias add is the unreshaped probs (-2 instead of -1)
        const ggml_tensor * selection = nodes[node_idx - 2];
        if (nodes[node_idx]->op == GGML_OP_ADD && nodes[node_idx]->src[0] == selection) {
            args.prob_bias = true;
            selection = nodes[node_idx];
            node_idx++;
        }

        if (ggml_cuda_topk_moe_group_fusion(cgraph, node_idx, selection, args)) {
            node_idx += (int) std::size(topk_moe_group_pattern);
            selection = nodes[node_idx - 1];
        }

        // RESHAPE/ADD/group mask -> ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_ARGSORT || nodes[node_idx]->src[0] != selection) {
            return false;
        }

        node_idx++;

        // ARGSORT-> VIEW
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }

        // kept groups must hold all used experts
        if (args.n_groups > 0 && nodes[node_idx]->ne[0] > args.n_group_used * (probs_reshaped->ne[1] / args.n_groups)) {
            return false;
        }
        node_idx++;

        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_GET_ROWS) {
            return false;
        }

        // GET_ROWS
        if (nodes[node_idx]->src[0] != probs_reshaped || nodes[node_idx]->src[1] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;
    } else if (args.delayed_softmax) {
        if (node_idx - 2 < 0) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx - 2];

        // VIEW->ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
            nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        // GET_ROWS
        if (node_idx >= n_nodes || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
                nodes[node_idx]->src[0] != probs_reshaped) {
            return false;
        }
        node_idx++;

        static const std::vector<ggml_op> remaining_ops = { GGML_OP_RESHAPE, GGML_OP_SOFT_MAX, GGML_OP_RESHAPE };

        for (const ggml_op op : remaining_ops) {
            if (node_idx >= n_nodes || nodes[node_idx]->op != op || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
                return false;
            }
            node_idx++;
        }
    }

    // At this point we can check for norm + scale. Everything is now at least valid till the norm
    if (node_idx >= n_nodes) {
        return true;
    }

    if (nodes[node_idx]->op == GGML_OP_RESHAPE) {
        //check RESHAPE->SUM_ROWS->CLAMP|SCALE->DIV->RESHAPE
        static const std::vector<ggml_op> norm_ops = { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS };

        args.norm = true;
        for (const ggml_op op : norm_ops) {
            if (node_idx < n_nodes && nodes[node_idx]->op == op && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
                node_idx++;
            } else {
                args.norm = false;
                return true;
            }
        }

        // the sum is clamped from below, or a SCALE with scale 1 adds a bias (DeepSeek-V4.1, Inkling 2)
        const ggml_tensor * denom = node_idx < n_nodes ? nodes[node_idx] : nullptr;
        const bool is_clamp = denom && denom->op == GGML_OP_CLAMP;
        const bool is_bias  = denom && denom->op == GGML_OP_SCALE && ggml_get_op_params_f32(denom, 0) == 1.0f;
        if ((!is_clamp && !is_bias) || denom->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }
        args.norm_bias = is_bias;
        node_idx++;

        // DIV <- CLAMP|SCALE, RESHAPE
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_DIV || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
            nodes[node_idx]->src[0] != nodes[node_idx - 3]) {
            args.norm = false;
            return true;
        }
        node_idx++;

        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_RESHAPE || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }

        node_idx++;
    }

    // a split can end after the norm
    if (node_idx < n_nodes && nodes[node_idx]->op == GGML_OP_SCALE && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
        args.scale = true;
    }

    return true;
}

// The Strata MoE chain declines silently - the graph just runs unfused - so the matcher reports the
// rule that said no under GGML_HIP_STRATA_MOE_DEBUG, once per reason (the reasons are literals, so
// the pointers dedupe them).  A flag that is set and does nothing is a mystery otherwise.
static void strata_moe_fused_no(const ggml_tensor * down, const char * why, int cc) {
    static const bool on = getenv("GGML_HIP_STRATA_MOE_DEBUG") != nullptr;
    if (!on) {
        return;
    }
    static const char * seen[12];
    static int           n_seen = 0;
    for (int k = 0; k < n_seen; ++k) {
        if (seen[k] == why) {
            return;
        }
    }
    if (n_seen < 12) {
        seen[n_seen++] = why;
    }
    const ggml_tensor * w = down->src[0];
    GGML_LOG_INFO("strata-moe fused: declined (%s): cc = %d, down %s, k = %d, m = %d, %d experts, %d used,"
                  " %d tokens\n", why, cc, ggml_type_name(w->type), (int) w->ne[0], (int) w->ne[1],
                  (int) w->ne[2], (int) down->src[2]->ne[0], (int) down->src[1]->ne[2]);
}

// the fused mat-vec kernels read a bias with the element strides of the result
static bool ggml_cuda_bias_has_dst_strides(const ggml_tensor * bias, const ggml_tensor * dst) {
    const size_t ts_bias = ggml_type_size(bias->type);
    const size_t ts_dst  = ggml_type_size(dst->type);
    if (bias->nb[0] != ts_bias || dst->nb[0] != ts_dst) {
        return false;
    }
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        if (bias->nb[i] / ts_bias != dst->nb[i] / ts_dst) {
            return false;
        }
    }
    return true;
}

bool ggml_cuda_check_fusion_memory_ranges(const ggml_cgraph * cgraph,
                                          const int           node_idx,
                                          const int           node_count,
                                          const int *         out_nodes,
                                          const int           out_count,
                                          const ggml_tensor * may_alias,
                                          const bool          check_inputs) {
    auto nodes_overlap = [&](const ggml_tensor * a, const ggml_tensor * b) {
        const int64_t a_start = (int64_t) a->data;
        const int64_t a_end   = a_start + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);

        const int64_t b_start = (int64_t) b->data;
        const int64_t b_end   = b_start + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);

        if ((b_start <= a_start && a_start < b_end) || (a_start <= b_start && b_start < a_end)) {
            return true;
        }

        return false;
    };

    bool is_ok = true;

    for (int i = 0; i < out_count; ++i) {
        const ggml_tensor * dst = cgraph->nodes[out_nodes[i]];

        for (int j = node_idx; j < node_idx + node_count; ++j) {
            // Loop over all srcs of all nodes in the fusion. If the src overlaps
            // the destination and the src is not an intermediate node that's being
            // elided, then disable fusion.

            for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
                const ggml_tensor * src = cgraph->nodes[j]->src[src_idx];

                // src[1] of a CPY is the tensor it writes to, not an input
                if (!src || (src->op == GGML_OP_NONE && (!check_inputs || !src->buffer)) || src == may_alias ||
                    (may_alias && src->data == may_alias->data && src->type == may_alias->type &&
                     ggml_nbytes(src) == ggml_nbytes(may_alias) && ggml_is_contiguous(src) && ggml_is_contiguous(may_alias)) ||
                    (cgraph->nodes[j]->op == GGML_OP_CPY && src_idx == 1)) {
                    continue;
                }

                if (nodes_overlap(dst, src)) {
                    bool found = false;

                    for (int k = node_idx; k < j; ++k) {
                        if (cgraph->nodes[k] == src) {
                            found = true;
                            break;
                        }
                    }

                    if (!found) {
                        is_ok = false;
                        break;
                    }
                }
            }
        }
    }

    return is_ok;
}

// The long form spans 2*k + 1 nodes. ggml_can_fuse_subgraph() accepts at most
// 31 nodes, so k <= 15; larger values use the per-operation path.
static constexpr int MOE_WEIGHTED_REDUCTION_MAX_EXPERTS = 15;

struct ggml_cuda_moe_weighted_reduction_match {
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    ggml_tensor *       dst          = nullptr;
    int                 node_count   = 0;
};

static bool ggml_cuda_match_moe_weighted_reduction(
        const ggml_cgraph * cgraph,
        int node_idx,
        ggml_cuda_moe_weighted_reduction_match & match) {
    // the experts, the products, the views and the sums are all F32 or all BF16, the router weights F32
    const ggml_tensor * first = cgraph->nodes[node_idx];
    if (first->op != GGML_OP_MUL || (first->type != GGML_TYPE_F32 && first->type != GGML_TYPE_BF16) || !ggml_is_contiguous(first)) {
        return false;
    }
    const ggml_type act_type = first->type;

    auto split_mul = [](const ggml_tensor * mul, const ggml_tensor *& full, const ggml_tensor *& broadcast) {
        auto is_weights = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) && tensor->ne[0] == 1 &&
                tensor->ne[1] == mul->ne[1] && tensor->ne[2] == mul->ne[2] && tensor->ne[3] == mul->ne[3];
        };
        auto is_experts = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == mul->type && ggml_is_contiguous(tensor) &&
                ggml_are_same_shape(tensor, mul);
        };

        if (is_experts(mul->src[0]) && is_weights(mul->src[1])) {
            full      = mul->src[0];
            broadcast = mul->src[1];
            return true;
        }
        if (is_experts(mul->src[1]) && is_weights(mul->src[0])) {
            full      = mul->src[1];
            broadcast = mul->src[0];
            return true;
        }
        return false;
    };

    const ggml_tensor * weighted     = first;
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    int                 mul_count    = 1;

    // Match both structural forms:
    //   (experts * expert_scale) * router_weight
    //   experts * router_weight
    // The matcher does not depend on the model or quantization type.
    if (node_idx + 1 < cgraph->n_nodes) {
        const ggml_tensor * second = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scaled = nullptr;
        const ggml_tensor * route  = nullptr;
        const ggml_tensor * raw    = nullptr;
        const ggml_tensor * scale  = nullptr;
        if (second->op == GGML_OP_MUL && second->type == act_type && ggml_is_contiguous(second) &&
                split_mul(second, scaled, route) && scaled == first && split_mul(first, raw, scale)) {
            weighted     = second;
            experts      = raw;
            expert_scale = scale;
            weights      = route;
            mul_count    = 2;
        }
    }

    if (experts == nullptr && !split_mul(first, experts, weights)) {
        return false;
    }

    const int     n_expert_used = (int) weighted->ne[1];
    const int64_t n_tokens      = weighted->ne[2] * weighted->ne[3];
    if (n_expert_used < 2 || n_expert_used > MOE_WEIGHTED_REDUCTION_MAX_EXPERTS) {
        return false;
    }

    const int node_count = 2 * n_expert_used + mul_count - 1;
    if (node_idx + node_count > cgraph->n_nodes) {
        return false;
    }

    std::vector<ggml_op> ops(node_count, GGML_OP_VIEW);
    ops[0] = GGML_OP_MUL;
    if (mul_count == 2) {
        ops[1] = GGML_OP_MUL;
    }
    std::vector<const ggml_tensor *> views;
    views.reserve(n_expert_used);
    const ggml_tensor * previous = nullptr;
    int n_adds = 0;
    for (int offset = mul_count; offset < node_count; ++offset) {
        const ggml_tensor * candidate = cgraph->nodes[node_idx + offset];
        ops[offset] = candidate->op;

        if (candidate->op == GGML_OP_VIEW) {
            const int expert = (int) views.size();
            if (expert >= n_expert_used || candidate->src[0] != weighted || candidate->view_src != weighted ||
                    candidate->type != act_type || candidate->ne[0] != weighted->ne[0] ||
                    candidate->ne[1] != n_tokens || candidate->ne[2] != 1 || candidate->ne[3] != 1 ||
                    candidate->nb[0] != weighted->nb[0] || candidate->nb[1] != weighted->nb[2] ||
                    candidate->view_offs != (size_t) expert * weighted->nb[1]) {
                return false;
            }
            views.push_back(candidate);
            continue;
        }

        if (candidate->op != GGML_OP_ADD || views.size() < 2 || n_adds + 1 >= (int) views.size()) {
            return false;
        }
        const ggml_tensor * lhs = n_adds == 0 ? views[0] : previous;
        const ggml_tensor * rhs = views[n_adds + 1];
        if (candidate->src[0] != lhs || candidate->src[1] != rhs || candidate->type != act_type) {
            return false;
        }
        previous = candidate;
        ++n_adds;
    }

    if ((int) views.size() != n_expert_used || n_adds != n_expert_used - 1 || previous == nullptr) {
        return false;
    }
    if (!ggml_is_contiguous(previous) || previous->ne[0] != weighted->ne[0] ||
            previous->ne[1] != n_tokens || previous->ne[2] != 1 || previous->ne[3] != 1) {
        return false;
    }

    const int output_idx = node_idx + node_count - 1;
    if (!ggml_can_fuse_subgraph(cgraph, node_idx, node_count, ops.data(), &output_idx, 1)) {
        return false;
    }

    match.experts      = experts;
    match.expert_scale = expert_scale;
    match.weights      = weights;
    match.dst          = cgraph->nodes[output_idx];
    match.node_count   = node_count;
    return true;
}

// GGML_HIP_MOE_SHEXP_ADD: the two nodes after a down's weighted sum are MUL(shx, sig) and ADD(sum, MUL) (the order
// LLAMA_QWEN4EXP_SHEXP_FIRST builds), and nothing else reads the sum or the MUL
struct moe_shexp_add_match {
    ggml_tensor * shx = nullptr;
    ggml_tensor * sig = nullptr;
    ggml_tensor * add = nullptr;
};

static bool moe_shexp_add_find(const ggml_cgraph * cgraph, int i, const ggml_cuda_moe_weighted_reduction_match & match,
                               moe_shexp_add_match & out) {
    const int k = i + match.node_count;
    if (k + 2 >= cgraph->n_nodes) {
        return false;
    }
    ggml_tensor * mul = cgraph->nodes[k + 1];
    ggml_tensor * add = cgraph->nodes[k + 2];
    if (mul->op != GGML_OP_MUL || add->op != GGML_OP_ADD || cgraph->nodes[k] != match.dst) {
        return false;
    }
    if (!((add->src[0] == match.dst && add->src[1] == mul) || (add->src[1] == match.dst && add->src[0] == mul))) {
        return false;
    }
    if (ggml_node_get_use_count(cgraph, k) != 1 || ggml_node_get_use_count(cgraph, k + 1) != 1 ||
        (match.dst->flags & GGML_TENSOR_FLAG_OUTPUT) || (mul->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }
    if (!ggml_are_same_shape(mul, add) || !ggml_are_same_shape(mul->src[0], mul) || mul->src[1]->ne[0] != 1) {
        return false;
    }
    if (!ggml_cuda_moe_f16_shexp_add_ok(cgraph->nodes[i], mul->src[0], mul->src[1], add)) {
        return false;
    }
    out.shx = mul->src[0];
    out.sig = mul->src[1];
    out.add = add;
    return true;
}

// GGML_HIP_MOE_SUM_IN_POST: the HC post that is the one reader of the shared-expert ADD (the FFN's block output),
// found within a few nodes after it; -1 when there is none
static int moe_sum_post_find(const ggml_cgraph * cgraph, int k_add, const ggml_tensor * add) {
    if (add->flags & GGML_TENSOR_FLAG_OUTPUT) {
        return -1;
    }
    // LLAMA_QWEN4EXP_HC_POST_HOLD adds the block output to the norm's MUL and the inject's SCALE as unread sources
    int post = -1, seen = 0;
    for (int j = k_add + 1; j < std::min(cgraph->n_nodes, k_add + 16); ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        for (int k = 0; k < GGML_MAX_SRC; ++k) {
            if (n->src[k] != add) {
                continue;
            }
            ++seen;
            if (post < 0 && n->op == GGML_OP_DSV4_HC_POST && k == 0) {
                post = j;
            } else if (post < 0 || !((n->op == GGML_OP_MUL && k >= 2) || (n->op == GGML_OP_SCALE && k >= 1))) {
                return -1;
            }
        }
    }
    return post > 0 && seen == ggml_node_get_use_count(cgraph, k_add) ? post : -1;
}

// GGML_HIP_QSA_PAD_SKIP: a prompt's q PAD that adds no rows (the token count is a multiple of the QSA group) is a
// copy. When its one reader is the permuted view the attention reads, that view is pointed at the PAD's source
// instead and the copy is skipped; the source is kept allocated until the attention (alloc deps).
static bool qsa_pad_skip_on() {
    static const bool on = [] {
        const char * e = getenv("GGML_HIP_QSA_PAD_SKIP");
        return e != nullptr && atoi(e) != 0;
    }();
    return on;
}

// the index of the attention that reads, through a chain of views nodes[i + 1 ..] of PAD nodes[i] (VIEW, PERMUTE),
// the PAD's rows as its q, or -1 when the skip does not apply. *n_views gets the chain length.
static int qsa_pad_skip_match(const ggml_cgraph * cgraph, int i, int * n_views = nullptr) {
    const ggml_tensor * pad = cgraph->nodes[i];
    if (!qsa_pad_skip_on() || pad->op != GGML_OP_PAD || i + 1 >= cgraph->n_nodes) {
        return -1;
    }
    const ggml_tensor * src = pad->src[0];
    if (src == nullptr || src->type != pad->type || !ggml_are_same_shape(src, pad) || !ggml_is_contiguous(src) ||
        !ggml_is_contiguous(pad) || (pad->flags & GGML_TENSOR_FLAG_OUTPUT) || pad->ne[2] <= 8 ||
        ggml_node_get_use_count(cgraph, i) != 1) {
        return -1;
    }
    for (int k = 0; k < GGML_MAX_OP_PARAMS / (int) sizeof(int32_t); ++k) {
        if (ggml_get_op_params_i32(pad, k) != 0) {
            return -1;
        }
    }
    int j = i + 1;
    const ggml_tensor * prev = pad;
    for (; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if ((n->op != GGML_OP_VIEW && n->op != GGML_OP_PERMUTE) || n->src[0] != prev || n->view_src != pad ||
            (n->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, j) != 1) {
            break;
        }
        prev = n;
    }
    if (prev == pad || prev->op != GGML_OP_PERMUTE) {
        return -1;
    }
    const int n_chain = j - (i + 1);
    for (; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        bool reads = false;
        for (int k = 0; k < GGML_MAX_SRC; ++k) {
            reads = reads || n->src[k] == prev;
        }
        if (reads) {
            if (n->op != GGML_OP_FLASH_ATTN_EXT || n->src[0] != prev) {
                return -1;
            }
            if (n_views) {
                *n_views = n_chain;
            }
            return j;
        }
    }
    return -1;
}

static bool ggml_cuda_can_fuse(const struct ggml_cgraph *                cgraph,
                               int                                       node_idx,
                               std::initializer_list<enum ggml_op>       ops,
                               std::initializer_list<enum ggml_unary_op> unary_ops) {
#ifndef NDEBUG
    const size_t num_unary = std::count(ops.begin(), ops.end(), GGML_OP_UNARY);
    GGML_ASSERT(unary_ops.size() == num_unary);
#endif

    const auto is_equal = [](const std::initializer_list<enum ggml_op> & list1,
                             const std::initializer_list<enum ggml_op> & list2) {
        return std::equal(list1.begin(), list1.end(), list2.begin(), list2.end());
    };

    std::initializer_list<enum ggml_op> mul_mat_bias_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_id_bias_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_GLU };

    std::initializer_list<enum ggml_op> mul_mat_id_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_MUL_MAT,    GGML_OP_GLU };

    if ((is_equal(mul_mat_bias_glu_ops, ops) || is_equal(mul_mat_id_bias_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * ffn_gate      = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_gate_bias = cgraph->nodes[node_idx + 1];
        const ggml_tensor * ffn_up        = cgraph->nodes[node_idx + 2];
        const ggml_tensor * ffn_up_bias   = cgraph->nodes[node_idx + 3];
        const ggml_tensor * glu           = cgraph->nodes[node_idx + 4];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu, ffn_up_bias, ffn_gate_bias)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if ((is_equal(mul_mat_id_glu_ops, ops) || is_equal(mul_mat_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * ffn_gate = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_up   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * glu      = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu)) {
            // mmvq quantizes src1 into a pool buffer before the matmul writes, so the output may overlap src1
            const bool src1_quantized = !ggml_cuda_should_fuse_mul_mat_vec_f(ffn_up, ffn_gate) && ggml_cuda_should_fuse_mul_mat_vec_q(ffn_up);
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1, src1_quantized ? ffn_up->src[1] : nullptr);
        }
    }

    std::initializer_list<enum ggml_op> rms_norm_mul_rope_ops          = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE };
    std::initializer_list<enum ggml_op> rms_norm_mul_rope_cpy_ops      = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_CPY };
    std::initializer_list<enum ggml_op> rms_norm_mul_rope_set_rows_ops = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rms_norm_mul_rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 3];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 4];

        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 0, 3}}) &&
            ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope) &&
            ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if (is_equal(rms_norm_mul_rope_cpy_ops, ops) && ggml_can_fuse(cgraph, node_idx, ops)) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];
        const ggml_tensor * cpy      = cgraph->nodes[node_idx + 3];

        if (ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope) && ggml_cuda_should_fuse_rope_cpy(rope, cpy)) {
            // the cpy is allocated after the rope, it may reuse an input that only the fused nodes read (e.g. pos)
            int out_nodes[] = { node_idx + 3 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1, nullptr, true);
        }
        return false;
    }

    if (is_equal(rms_norm_mul_rope_ops, ops) && ggml_can_fuse(cgraph, node_idx, ops)) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope)) {
            // a block reads its row before it writes it, so the output may be the norm input itself but must not overlap it otherwise
            const ggml_tensor * x = rms_norm->src[0];
            const bool x_in_place = x->data == rope->data && ggml_are_same_stride(x, rope);
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1, x_in_place ? x : nullptr);
        }
        return false;
    }

    std::initializer_list<enum ggml_op> rope_set_rows_ops = { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * rope     = cgraph->nodes[node_idx];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 1];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    std::initializer_list<enum ggml_op> rope_cpy_ops = { GGML_OP_ROPE, GGML_OP_CPY };

    if (is_equal(rope_cpy_ops, ops) && ggml_can_fuse(cgraph, node_idx, ops)) {
        const ggml_tensor * rope = cgraph->nodes[node_idx];
        const ggml_tensor * cpy  = cgraph->nodes[node_idx + 1];

        // normal rope stores a pair of F32 values with one 8-byte store
        const bool aligned = ((const int32_t *) rope->op_params)[2] != GGML_ROPE_TYPE_NORMAL || ggml_cuda_is_aligned(cpy, 2*sizeof(float));

        if (ggml_cuda_should_fuse_rope_cpy(rope, cpy) && aligned) {
            // the cpy is allocated after the rope, it may reuse an input that only the rope reads (e.g. pos)
            int out_nodes[] = { node_idx + 1 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1, nullptr, true);
        }
        return false;
    }

    // scale_out*sigmoid(scale_in*post) as the hc_post weights (qwen4exp hc_combine)
    std::initializer_list<enum ggml_op> hc_post_gate_ops = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };

    if (is_equal(hc_post_gate_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 3 })) {
        const ggml_tensor * scale_in  = cgraph->nodes[node_idx];
        const ggml_tensor * sigmoid   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scale_out = cgraph->nodes[node_idx + 2];

        // the chain must feed hc_post->src[2]; a bias on either scale is not handled
        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 2, 2}}) &&
            ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID &&
            ggml_get_op_params_f32(scale_in, 1) == 0.0f && ggml_get_op_params_f32(scale_out, 1) == 0.0f &&
            scale_in->src[0]->type == scale_out->type &&
            ggml_are_same_shape(scale_in->src[0], scale_out)) {
            int out_nodes[] = { node_idx + 3 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    // scale_out*sigmoid(post) as the hc_post weights (qwen4exp hc_combine when inject was already scaled in hc_mix)
    std::initializer_list<enum ggml_op> hc_post_gate_ops_3 = { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };

    if (is_equal(hc_post_gate_ops_3, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * sigmoid   = cgraph->nodes[node_idx];
        const ggml_tensor * scale_out = cgraph->nodes[node_idx + 1];

        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 2, 1}}) &&
            ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID &&
            ggml_get_op_params_f32(scale_out, 1) == 0.0f &&
            sigmoid->src[0]->type == scale_out->type &&
            ggml_are_same_shape(sigmoid->src[0], scale_out)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    if (!ggml_can_fuse(cgraph, node_idx, ops)) {
        return false;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor * norm   = cgraph->nodes[node_idx];
        const ggml_tensor * mul    = cgraph->nodes[node_idx + 1];
        const ggml_tensor * weight = mul->src[0] == norm ? mul->src[1] : mul->src[0];
        if (norm->src[0]->type != GGML_TYPE_F32 || norm->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
            weight->type != GGML_TYPE_F32 || !ggml_is_vector(weight) || weight->ne[0] != norm->ne[0] ||
            !ggml_is_contiguous(weight)) {
            return false;
        }
        if (ops.size() == 3) {
            const ggml_tensor * add  = cgraph->nodes[node_idx + 2];
            const ggml_tensor * bias = add->src[0] == mul ? add->src[1] : add->src[0];
            if (ops.begin()[2] != GGML_OP_ADD || add->type != GGML_TYPE_F32 || bias->type != GGML_TYPE_F32 ||
                !ggml_is_vector(bias) || bias->ne[0] != norm->ne[0] || !ggml_is_contiguous(bias)) {
                return false;
            }
        }
        return true;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor *rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor *mul      = cgraph->nodes[node_idx+1];
        const ggml_tensor *add      = nullptr;

        if (ops.size() == 3 && ops.begin()[2] == GGML_OP_ADD) {
            add = cgraph->nodes[node_idx+2];
        }

        // the mul operand is a norm weight, which model files store as F32;
        // the add operand is an F32 bias or a residual with the type of x
        const ggml_type type = rms_norm->type;
        if ((type != GGML_TYPE_F32 && type != GGML_TYPE_BF16) || rms_norm->src[0]->type != type) {
            return false;
        }

        const ggml_tensor * mul_src = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
        if (mul_src->type != GGML_TYPE_F32 || mul->type != type) {
            return false;
        }

        if (add) {
            const ggml_tensor * add_src = add->src[0] == mul ? add->src[1] : add->src[0];
            if ((add_src->type != GGML_TYPE_F32 && add_src->type != type) || add->type != type) {
                return false;
            }
        }

        //if rms norm is the B operand, then we don't handle broadcast
        if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
            return false;
        }

        //rms_norm kernel assumes contiguous rows
        if (!ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
            return false;
        }

        if (add && (!ggml_is_contiguous(add->src[0]) || !ggml_is_contiguous_rows(add->src[1]))) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_SCALE) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * scale    = cgraph->nodes[node_idx+1];

        if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32) {
            return false;
        }

        float bias;
        memcpy(&bias, (const float *) scale->op_params + 1, sizeof(float));

        return bias == 0.0f && scale->type == GGML_TYPE_F32;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_UNARY
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+1];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if ((ssm_conv->type != GGML_TYPE_F32 && ssm_conv->type != GGML_TYPE_BF16) || silu->type != ssm_conv->type) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_ADD
     && ops.begin()[2] == GGML_OP_UNARY && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * add      = cgraph->nodes[node_idx+1];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+2];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if ((ssm_conv->type != GGML_TYPE_F32 && ssm_conv->type != GGML_TYPE_BF16) || add->type != ssm_conv->type ||
            silu->type != ssm_conv->type) {
            return false;
        }

        // the state-form conv (ggml_ssm_conv_state) has no channel-wise bias in its kernel
        if (ssm_conv->src[2] != nullptr) {
            return false;
        }

        // ADD must consume ssm_conv's output and broadcast a 1-D channel-wise bias.
        const ggml_tensor * bias = (add->src[0] == ssm_conv) ? add->src[1] : add->src[0];
        if (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias)) {
            return false;
        }
        if (ggml_nelements(bias) != ssm_conv->ne[0] || bias->ne[0] != ssm_conv->ne[0]) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_MUL
     && unary_ops.size() == 1 && (unary_ops.begin()[0] == GGML_UNARY_OP_SILU || unary_ops.begin()[0] == GGML_UNARY_OP_SIGMOID || unary_ops.begin()[0] == GGML_UNARY_OP_SOFTPLUS)) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * mul   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != unary_ops.begin()[0]) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16 && unary->type != GGML_TYPE_BF16) {
            return false;
        }

        if (unary->type != mul->type) {
            return false;
        }

        const ggml_tensor * other = (mul->src[0] == unary) ? mul->src[1] : mul->src[0];
        if (other->type != unary->type) {
            return false;
        }
        if (!ggml_is_contiguous_1(other) || !ggml_is_contiguous_1(unary->src[0])) {
            return false;
        }
        // a row over the token axis is the GDN gate at a verify step, where the shapes differ in ne[1]
        if (!ggml_are_same_shape(other, unary) &&
            !(ggml_cuda_gdn_fuse() && ggml_cuda_gdn_row(other, unary) &&
              unary->src[0]->nb[0] == ggml_type_size(unary->src[0]->type))) {
            return false;
        }

        return true;
    }

    // add -> unary -> mul carrying a row on both the add and the mul: the GDN gate of a verify step,
    // add(alpha, ssm_dt) then softplus then mul(ssm_a), which is three launches unfused
    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_ADD && ops.begin()[1] == GGML_OP_UNARY && ops.begin()[2] == GGML_OP_MUL
     && unary_ops.size() == 1 && ggml_cuda_gdn_fuse()
     && (unary_ops.begin()[0] == GGML_UNARY_OP_SOFTPLUS || unary_ops.begin()[0] == GGML_UNARY_OP_SILU || unary_ops.begin()[0] == GGML_UNARY_OP_SIGMOID)) {
        const ggml_tensor * add   = cgraph->nodes[node_idx];
        const ggml_tensor * unary = cgraph->nodes[node_idx+1];
        const ggml_tensor * mul   = cgraph->nodes[node_idx+2];

        if (ggml_get_unary_op(unary) != unary_ops.begin()[0] || unary->src[0] != add) {
            return false;
        }
        if (unary->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32) {
            return false;
        }
        if (unary->type != mul->type || !ggml_is_contiguous(mul)) {
            return false;
        }
        if (mul->src[0] != unary && mul->src[1] != unary) {
            return false;
        }

        const ggml_tensor * bias = ggml_are_same_shape(add->src[0], add) ? add->src[1] : add->src[0];
        const ggml_tensor * gate = (mul->src[0] == unary) ? mul->src[1] : mul->src[0];

        return ggml_cuda_gdn_row(bias, add) && ggml_cuda_gdn_row(gate, mul) &&
            ggml_is_contiguous_1(unary->src[0]) && unary->src[0]->nb[0] == ggml_type_size(unary->src[0]->type) &&
            bias->nb[0] == ggml_type_size(bias->type) && gate->nb[0] == ggml_type_size(gate->type);
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_SQR
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_RELU) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * sqr   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != GGML_UNARY_OP_RELU) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16) {
            return false;
        }

        if (unary->type != sqr->type) {
            return false;
        }

        if (!ggml_is_contiguous(unary->src[0])) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SCALE && ops.begin()[1] == GGML_OP_UNARY && ops.begin()[2] == GGML_OP_SCALE
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_TANH) {
        const ggml_tensor *scale  = cgraph->nodes[node_idx];
        const ggml_tensor *tanh   = cgraph->nodes[node_idx+1];
        const ggml_tensor *scale2 = cgraph->nodes[node_idx+2];

        // the fused softcap kernel is F32 only
        if (scale->src[0]->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32) {
            return false;
        }

        // TODO: make the fused softcap kernel stride aware, it reads src and writes dst as dense
        if (!ggml_is_contiguous(scale->src[0]) || !ggml_is_contiguous(scale2)) {
            return false;
        }

        if (ggml_get_unary_op(tanh) != GGML_UNARY_OP_TANH) {
            return false;
        }

        // Check for bias
        if (ggml_get_op_params_f32(scale, 1) != 0.0f || ggml_get_op_params_f32(scale2, 1) != 0.0f) {
            return false;
        }

        return true;
    }

    // dst = [res +] repeat(b) * c: a hyper-connection block scattered back into the residual streams
    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_REPEAT && ops.begin()[1] == GGML_OP_MUL
     && (ops.size() == 2 || ops.begin()[2] == GGML_OP_ADD)) {
        const ggml_tensor * repeat = cgraph->nodes[node_idx];
        const ggml_tensor * mul    = cgraph->nodes[node_idx+1];
        const ggml_tensor * add    = ops.size() == 3 ? cgraph->nodes[node_idx+2] : nullptr;
        const ggml_tensor * dst    = add ? add : mul;

        const ggml_tensor * b = repeat->src[0];
        const ggml_tensor * c = mul->src[0] == repeat ? mul->src[1] : mul->src[0];

        if (b->type != GGML_TYPE_F32 || c->type != GGML_TYPE_F32 || repeat->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
            return false;
        }
        if (!ggml_is_contiguous(dst) || !ggml_can_repeat(b, dst) || !ggml_can_repeat(c, dst)) {
            return false;
        }
        if (add) {
            const ggml_tensor * res = add->src[0] == mul ? add->src[1] : add->src[0];
            if (res->type != GGML_TYPE_F32 || !ggml_are_same_shape(res, dst)) {
                return false;
            }
        }

        return true;
    }

    // scale -> silu|sigmoid [-> scale]: the low-rank hyper-connection chain runs silu(x/hc) and 2*sigmoid(x/hc)
    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_SCALE && ops.begin()[1] == GGML_OP_UNARY
     && (ops.size() == 2 || ops.begin()[2] == GGML_OP_SCALE)
     && unary_ops.size() == 1 && (unary_ops.begin()[0] == GGML_UNARY_OP_SILU || unary_ops.begin()[0] == GGML_UNARY_OP_SIGMOID)) {
        const ggml_tensor * scale = cgraph->nodes[node_idx];
        const ggml_tensor * unary = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != unary_ops.begin()[0]) {
            return false;
        }

        if (scale->src[0]->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32 || unary->type != GGML_TYPE_F32) {
            return false;
        }

        if (!ggml_is_contiguous(scale->src[0]) || !ggml_is_contiguous(unary)) {
            return false;
        }

        if (ops.size() == 3) {
            const ggml_tensor * scale2 = cgraph->nodes[node_idx+2];
            if (scale2->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale2)) {
                return false;
            }
        }

        return true;
    }

    // dst = sigmoid(x*s + b)*scale, s and b broadcast: the hyper-connection coefficient chain
    if (ops.size() == 4 && ops.begin()[0] == GGML_OP_MUL && ops.begin()[1] == GGML_OP_ADD
     && ops.begin()[2] == GGML_OP_UNARY && ops.begin()[3] == GGML_OP_SCALE
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SIGMOID) {
        const ggml_tensor * mul     = cgraph->nodes[node_idx];
        const ggml_tensor * add     = cgraph->nodes[node_idx+1];
        const ggml_tensor * sigmoid = cgraph->nodes[node_idx+2];
        const ggml_tensor * scale   = cgraph->nodes[node_idx+3];

        // the chain must run through src[0]; the broadcast operands are src[1]
        if (add->src[0] != mul || sigmoid->src[0] != add || scale->src[0] != sigmoid) {
            return false;
        }

        const ggml_tensor * x = mul->src[0];
        const ggml_tensor * s = mul->src[1];
        const ggml_tensor * b = add->src[1];

        if (x->type != GGML_TYPE_F32 || s->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32) {
            return false;
        }

        if (!ggml_can_repeat(s, x) || !ggml_can_repeat(b, x) || !ggml_is_contiguous(scale)) {
            return false;
        }

        return true;
    }

    return false;
}

// ggml_cast: a CPY that is its own src[1]
static bool ggml_cuda_is_cast(const ggml_tensor * t) {
    return t->op == GGML_OP_CPY && t->src[1] == t;
}

// conv history of a recurrent layer (build_conv_state_replay):
// GET_ROWS(hist, cols) -> CONCAT(win, x) -> the store (VIEW, RESHAPE, VIEW, CPY) -> TRANSPOSE -> CONT -> SSM_CONV -> SILU
static int ggml_cuda_try_fuse_ssm_conv_hist(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_GET_ROWS, GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_RESHAPE, GGML_OP_VIEW, GGML_OP_CPY,
        GGML_OP_TRANSPOSE, GGML_OP_CONT, GGML_OP_SSM_CONV, GGML_OP_UNARY,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + i;

    const ggml_tensor * win   = nd[0];
    const ggml_tensor * cat   = nd[1];
    const ggml_tensor * tail  = nd[2];
    const ggml_tensor * store = nd[4];
    const ggml_tensor * conv  = nd[8];
    ggml_tensor *       silu  = nd[9];

    const ggml_tensor * hist = win->src[0];
    const ggml_tensor * cols = win->src[1];
    const ggml_tensor * x    = cat->src[1];
    const ggml_tensor * w    = conv->src[1];

    if (cat->src[0] != win || ggml_get_op_params_i32(cat, 0) != 1 || tail->src[0] != cat || tail->view_src != cat ||
        nd[5]->src[0] != tail || nd[5]->src[1] != store || nd[6]->src[0] != cat || nd[7]->src[0] != nd[6] ||
        conv->src[0] != nd[7] || silu->src[0] != conv || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU) {
        return 0;
    }

    const int64_t C      = cat->ne[0];
    const int64_t n_conv = win->ne[1];
    const int64_t n_t    = x->ne[1];
    const int64_t S      = cat->ne[2];
    const int64_t n_dst  = tail->ne[1];

    for (const ggml_tensor * t : { hist, win, x, cat, tail, store, w, conv, (const ggml_tensor *) silu }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }
    // the kernel takes d_conv 4 and one thread per channel in blocks of 128
    if (n_conv != 3 || w->ne[0] != n_conv + 1 || w->ne[1] != C || C % 128 != 0 || n_t < 1 || cat->ne[3] != 1 ||
        hist->ne[0] != C || hist->ne[2] != S || cols->ne[0] != n_conv || cols->ne[1] != S || cols->nb[0] != sizeof(int32_t) ||
        x->ne[0] != C || x->ne[2] != S || !ggml_is_contiguous(cat) || !ggml_is_contiguous(silu) ||
        silu->ne[0] != C || silu->ne[1] != n_t || silu->ne[2] != S) {
        return 0;
    }
    // the store keeps the last n_dst columns; past 64 tokens tile 0 writes the store, so n_dst must not need window columns
    if (n_dst < 1 || n_dst > n_conv + n_t || (n_t > 64 && n_dst > n_t) || tail->ne[0] != C || tail->ne[2] != S || tail->nb[1] != cat->nb[1] ||
        tail->nb[2] != cat->nb[2] || tail->view_offs != (size_t) (n_conv + n_t - n_dst)*cat->nb[1] || !ggml_are_same_shape(tail, store)) {
        return 0;
    }

    // the store views are views of the history outside the group
    const int     idxs[]    = { i, i + 1, i + 2, i + 5, i + 6, i + 7, i + 8, i + 9 };
    const ggml_op ops_ext[] = { ops[0], ops[1], ops[2], ops[5], ops[6], ops[7], ops[8], ops[9] };
    const int     outs[]    = { i + 5, i + 9 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 8, ops_ext, outs, 2)) {
        return 0;
    }

    // a thread reads the window of its channel before it stores, so the store may be the history itself
    if (hist->data != store->data || hist->nb[1] != store->nb[1] || hist->nb[2] != store->nb[2]) {
        return 0;
    }
    for (const ggml_tensor * src : { hist, cols, x, w }) {
        if (ggml_cuda_tensors_overlap(silu, src) || (src != hist && ggml_cuda_tensors_overlap(store, src))) {
            return 0;
        }
    }

    ggml_cuda_ssm_conv_state<float> args = {};
    args.state    = (const float *) hist->data;
    args.state_sc = 1;
    args.state_sj = hist->nb[1]/sizeof(float);
    args.state_ss = hist->nb[2]/sizeof(float);
    args.cols     = (const int32_t *) cols->data;
    args.cols_ss  = cols->nb[1]/sizeof(int32_t);
    args.x        = (const float *) x->data;
    args.x_st     = x->nb[1]/sizeof(float);
    args.x_ss     = x->nb[2]/sizeof(float);
    args.store    = (float *) store->data;
    args.store_sc = 1;
    args.store_sj = store->nb[1]/sizeof(float);
    args.store_ss = store->nb[2]/sizeof(float);
    args.n_dst    = n_dst;

    ggml_cuda_op_ssm_conv_state(*cuda_ctx, args, w, silu);
    return n - 1;
}

// conv state of a recurrent layer without rollback (build_conv_state):
// CONCAT(state, x^T) -> the store (VIEW, VIEW, CPY) -> SSM_CONV -> SILU
// if x is not F32, a cast of the state to the type of x comes first
static int ggml_cuda_try_fuse_ssm_conv_state(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_UNARY,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    const int n_cast = ggml_cuda_is_cast(cgraph->nodes[i]) ? 1 : 0;
    const int j      = i + n_cast; // the CONCAT
    if (j + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[j + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + j;

    const ggml_tensor * cat   = nd[0];
    const ggml_tensor * tail  = nd[1];
    const ggml_tensor * store = nd[2];
    const ggml_tensor * conv  = nd[4];
    ggml_tensor *       silu  = nd[5];

    const ggml_tensor * state_x = cat->src[0]; // the state as the type of x
    const ggml_tensor * state   = n_cast ? state_x->src[0] : state_x;
    const ggml_tensor * xt      = cat->src[1];
    const ggml_tensor * w       = conv->src[1];

    if ((n_cast && state_x != cgraph->nodes[i]) || ggml_get_op_params_i32(cat, 0) != 0 || xt->op != GGML_OP_TRANSPOSE ||
        tail->src[0] != cat || tail->view_src != cat || nd[3]->src[0] != tail || nd[3]->src[1] != store || conv->src[0] != cat ||
        silu->src[0] != conv || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU) {
        return 0;
    }

    const ggml_tensor * x = xt->src[0];

    const int64_t n_conv = state->ne[0];
    const int64_t C      = cat->ne[1];
    const int64_t S      = cat->ne[2];
    const int64_t n_t    = x->ne[1];

    // the state and the store are F32, x and the conv F32 or BF16
    const ggml_type type_x = x->type;
    if (type_x != GGML_TYPE_F32 && type_x != GGML_TYPE_BF16) {
        return 0;
    }
    for (const ggml_tensor * t : { state, store, w }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }
    for (const ggml_tensor * t : { state_x, x, cat, tail, conv, (const ggml_tensor *) silu }) {
        if (t->type != type_x || t->nb[0] != ggml_type_size(type_x)) {
            return 0;
        }
    }
    // the kernel takes d_conv 4 and one thread per channel in blocks of 128
    if (n_conv != 3 || w->ne[0] != n_conv + 1 || w->ne[1] != C || C % 128 != 0 || n_t < 1 || cat->ne[3] != 1 ||
        state->ne[1] != C || state->ne[2] != S || x->ne[0] != C || x->ne[2] != S || !ggml_is_contiguous(cat) ||
        !ggml_is_contiguous(silu) || silu->ne[0] != C || silu->ne[1] != n_t || silu->ne[2] != S) {
        return 0;
    }
    // the store keeps the last n_conv columns of each channel, one row of the state per seq
    if (tail->ne[0] != n_conv || tail->ne[1] != C || tail->ne[2] != S || tail->nb[1] != cat->nb[1] || tail->nb[2] != cat->nb[2] ||
        tail->view_offs != (size_t) n_t*ggml_type_size(type_x) || store->ne[0] != n_conv*C || store->ne[1] != S || store->ne[2] != 1 || store->ne[3] != 1) {
        return 0;
    }

    // the group: the cast if there is one, and the nodes above except the cell, a view of the state outside the group
    int     idxs[n];
    ggml_op ops_ext[n];
    int     n_sub = 0;
    if (n_cast) {
        idxs[n_sub]      = i;
        ops_ext[n_sub++] = GGML_OP_CPY;
    }
    for (const int k : { 0, 1, 3, 4, 5 }) {
        idxs[n_sub]      = j + k;
        ops_ext[n_sub++] = ops[k];
    }
    const int outs[] = { j + 3, j + 5 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops_ext, outs, 2)) {
        return 0;
    }

    // a thread reads the window of its channel before it stores, so the store may be the state itself
    if (state->data != store->data || state->nb[1] != n_conv*sizeof(float) || state->nb[2] != store->nb[1]) {
        return 0;
    }
    for (const ggml_tensor * src : { state, x, w }) {
        if (ggml_cuda_tensors_overlap(silu, src) || (src != state && ggml_cuda_tensors_overlap(store, src))) {
            return 0;
        }
    }

    const auto launch = [&](auto type_tag) {
        using T = decltype(type_tag);
        ggml_cuda_ssm_conv_state<T> args = {};
        args.state    = (const float *) state->data;
        args.state_sc = n_conv;
        args.state_sj = 1;
        args.state_ss = state->nb[2]/sizeof(float);
        args.x        = (const T *) x->data;
        args.x_st     = x->nb[1]/sizeof(T);
        args.x_ss     = x->nb[2]/sizeof(T);
        args.store    = (float *) store->data;
        args.store_sc = n_conv;
        args.store_sj = 1;
        args.store_ss = store->nb[1]/sizeof(float);
        args.n_dst    = n_conv;
        ggml_cuda_op_ssm_conv_state(*cuda_ctx, args, w, silu);
    };
    switch (type_x) {
        case GGML_TYPE_F32:  launch(float{});       break;
        case GGML_TYPE_BF16: launch(nv_bfloat16{}); break;
        default: GGML_ABORT("unsupported type %s", ggml_type_name(type_x));
    }
    return n_cast + n - 1;
}

static const ggml_tensor * ggml_cuda_view_root(const ggml_tensor * t) {
    while (t->view_src) {
        t = t->view_src;
    }
    return t;
}

// index of t in nodes [lo, hi), -1 if none
static int ggml_cuda_node_idx(const ggml_cgraph * cgraph, const ggml_tensor * t, int lo, int hi) {
    for (int j = std::max(lo, 0); j < std::min(hi, cgraph->n_nodes); ++j) {
        if (cgraph->nodes[j] == t) {
            return j;
        }
    }
    return -1;
}

// move the nodes `moved` (sorted) to right before node `end`, the other nodes keep their order
// state is what the moved nodes write in place (or null): no node in between may read or write it
static bool ggml_cuda_gather_nodes(ggml_cgraph * cgraph, const std::vector<int> & moved, int end, const ggml_tensor * state) {
    const int start = moved.front();

    std::vector<ggml_tensor *> run, kept;
    size_t k = 0;
    for (int j = start; j < end; ++j) {
        if (k < moved.size() && moved[k] == j) {
            run.push_back(cgraph->nodes[j]);
            ++k;
        } else {
            kept.push_back(cgraph->nodes[j]);
        }
    }
    if (k != moved.size()) {
        return false;
    }

    const auto is_moved = [&](const ggml_tensor * t) {
        return t && std::find(run.begin(), run.end(), t) != run.end();
    };
    for (const ggml_tensor * t : kept) {
        if (is_moved(t->view_src) || (state && ggml_cuda_view_root(t) == state)) {
            return false;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = t->src[s];
            if (src && (is_moved(src) || is_moved(src->view_src) || (state && ggml_cuda_view_root(src) == state))) {
                return false;
            }
        }
    }

    std::copy(kept.begin(), kept.end(), cgraph->nodes + start);
    std::copy(run.begin(), run.end(), cgraph->nodes + start + kept.size());
    return true;
}

// gather the nodes of ggml_cuda_try_fuse_ssm_conv_hist or ggml_cuda_try_fuse_ssm_conv_state that end at the SILU at
// silu_idx, and keep x until the SILU
// no batch size checks here, graph_optimize must give the same node order for every ubatch size
static void ggml_cuda_gather_ssm_conv_state(ggml_cgraph * cgraph, int silu_idx, ggml_backend_graph_optimize_params * params) {
    if (silu_idx < 5) {
        return;
    }
    ggml_tensor *       silu = cgraph->nodes[silu_idx];
    const ggml_tensor * conv = cgraph->nodes[silu_idx - 1];
    if (silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || silu->src[0] != conv || conv->op != GGML_OP_SSM_CONV) {
        return;
    }

    // with rollback the conv reads CONT(TRANSPOSE(cat)), without it the concat
    const ggml_tensor * cat = conv->src[0];
    int                 end = silu_idx - 1;
    if (cat->op == GGML_OP_CONT && cat->src[0]->op == GGML_OP_TRANSPOSE && cgraph->nodes[silu_idx - 2] == cat &&
        cgraph->nodes[silu_idx - 3] == cat->src[0]) {
        cat = cat->src[0]->src[0];
        end = silu_idx - 3;
    }
    if (cat->op != GGML_OP_CONCAT) {
        return;
    }
    const bool          hist = end == silu_idx - 3;
    const ggml_tensor * win  = cat->src[0];
    const ggml_tensor * x    = hist ? cat->src[1] : cat->src[1]->src[0];
    // without rollback, an x that is not F32 has a cast of the state in front of the concat
    const ggml_tensor * cast = !hist && ggml_cuda_is_cast(win) ? win : nullptr;
    if (hist ? win->op != GGML_OP_GET_ROWS : cat->src[1]->op != GGML_OP_TRANSPOSE) {
        return;
    }

    const int lo      = end - 128;
    const int cat_idx = ggml_cuda_node_idx(cgraph, cat, lo, end);
    if (cat_idx < 0) {
        return;
    }

    // the store: CPY(VIEW(cat), VIEW(state))
    const ggml_tensor * cpy = nullptr;
    for (int j = cat_idx + 1; j < end && cpy == nullptr; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (t->op == GGML_OP_CPY && t->src[0]->op == GGML_OP_VIEW && t->src[0]->src[0] == cat) {
            cpy = t;
        }
    }
    if (cpy == nullptr || cpy->src[1]->op != GGML_OP_VIEW) {
        return;
    }

    // the gather checks only the state against the nodes in between, so the cast must read the state
    const ggml_tensor * state = ggml_cuda_view_root(cpy->src[1]);
    if (cast && ggml_cuda_view_root(cast->src[0]) != state) {
        return;
    }

    // the nodes of the run in graph order, the view of the state has a RESHAPE in front with rollback
    std::vector<const ggml_tensor *> run = { cat, cpy->src[0], cpy->src[1], cpy };
    if (cast) {
        run.insert(run.begin(), cast);
    }
    if (hist) {
        run.insert(run.begin(), win);
        run.insert(run.begin() + 3, cpy->src[1]->src[0]);
    }
    std::vector<int> moved;
    for (const ggml_tensor * t : run) {
        const int idx = ggml_cuda_node_idx(cgraph, t, moved.empty() ? lo : moved.back() + 1, end);
        if (idx < 0) {
            return;
        }
        moved.push_back(idx);
    }

    if (ggml_cuda_gather_nodes(cgraph, moved, end, state)) {
        params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(x), silu);
    }
}

// the group of ggml_cuda_try_fuse_gdn_prologue, matched but not launched
struct ggml_cuda_gdn_prologue_match {
    static constexpr int max_sub = 48;
    static constexpr int max_out = 16;

    ggml_tensor *                         gdn = nullptr;
    ggml_cuda_gated_delta_net_fused_cache cache;
    ggml_cuda_gated_delta_net_prologue    pro = {};
    int                                   n_skip = 0; // the nodes after node i that the group takes

    int     idxs[max_sub];
    ggml_op ops[max_sub];
    int     outs[max_out];
    int     n_sub = 0;
    int     n_out = 0;
};

// gated delta net with its inputs (single gate):
// RMS_NORM -> SCALE (q), RMS_NORM -> SCALE (k), ADD(alpha, dt) -> SOFTPLUS -> MUL(a) -> RESHAPE (gate), SIGMOID (beta),
// GATED_DELTA_NET -> the stores of ggml_cuda_try_gdn_cache_fusion
// why is set when the nodes are a GDN prologue that cannot fuse, and left alone when they are not one
static bool ggml_cuda_match_gdn_prologue(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i,
        ggml_cuda_gdn_prologue_match & m, const char ** why = nullptr) {
    static constexpr ggml_op ops[] = {
        GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL,
        GGML_OP_RESHAPE, GGML_OP_UNARY, GGML_OP_GATED_DELTA_NET,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    const char * why_local = nullptr;
    const char ** no = why ? why : &why_local;

    if (i + n > cgraph->n_nodes) {
        return false;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return false;
        }
    }

    ggml_tensor ** nd  = cgraph->nodes + i;
    ggml_tensor *  gdn = nd[9];

    if (nd[1]->src[0] != nd[0] || nd[3]->src[0] != nd[2] || nd[5]->src[0] != nd[4] || nd[6]->src[0] != nd[5] || nd[7]->src[0] != nd[6] ||
        ggml_get_unary_op(nd[5]) != GGML_UNARY_OP_SOFTPLUS || ggml_get_unary_op(nd[8]) != GGML_UNARY_OP_SIGMOID ||
        gdn->src[0] != nd[1] || gdn->src[1] != nd[3] || gdn->src[3] != nd[7] || gdn->src[4] != nd[8]) {
        return false;
    }

    const ggml_tensor * q     = nd[0]->src[0];
    const ggml_tensor * k     = nd[2]->src[0];
    const ggml_tensor * v     = gdn->src[2];
    const ggml_tensor * alpha = nd[4]->src[0];
    const ggml_tensor * dt    = nd[4]->src[1];
    const ggml_tensor * a     = nd[6]->src[1];
    const ggml_tensor * beta  = nd[8]->src[0];

    const int64_t S_v      = v->ne[0];
    const int64_t H        = v->ne[1];
    const int64_t n_tokens = v->ne[2];
    const int64_t n_seqs   = v->ne[3];

    // q, k and their norms are F32 or BF16, the rest is F32
    const ggml_type type_qk = q->type;
    if (type_qk != GGML_TYPE_F32 && type_qk != GGML_TYPE_BF16) {
        return 0;
    }
    for (int j = 0; j < n; ++j) {
        if (nd[j]->type != (j < 4 ? type_qk : GGML_TYPE_F32)) {
            *no = "a node of the group is not F32 (or the type of q for the q/k norms)";
            return false;
        }
    }
    for (const ggml_tensor * t : { q, k }) {
        if (t->type != type_qk || t->nb[0] != ggml_type_size(type_qk)) {
            return 0;
        }
    }
    for (const ggml_tensor * t : { alpha, dt, a, beta }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            *no = "an input is not F32 or not contiguous in a row";
            return false;
        }
    }

    // the kernel norms a row of 128 values per warp, as the rms_norm kernel does for aligned rows
    if (S_v != 128 || q->ne[0] != S_v ||
        !ggml_are_same_shape(q, nd[1]) || !ggml_are_same_shape(k, nd[3]) || !ggml_are_same_stride(q, k) ||
        !ggml_cuda_is_aligned(q, 16) || !ggml_cuda_is_aligned(k, 16) ||
        (uintptr_t) nd[1]->data % 16 != 0 || (uintptr_t) nd[3]->data % 16 != 0 ||
        ggml_get_op_params_f32(nd[0], 0) != ggml_get_op_params_f32(nd[2], 0) ||
        ggml_get_op_params_f32(nd[1], 0) != ggml_get_op_params_f32(nd[3], 0) ||
        ggml_get_op_params_f32(nd[1], 1) != 0.0f || ggml_get_op_params_f32(nd[3], 1) != 0.0f) {
        *no = "q, k are not 128-wide aligned rows with the same norm";
        return false;
    }

    // the gate and beta are one value per head, alpha is read with the strides of beta
    if (nd[7]->ne[0] != 1 || nd[7]->ne[1] != H || nd[7]->ne[2] != n_tokens || nd[7]->ne[3] != n_seqs || !ggml_are_same_shape(nd[7], beta) ||
        alpha->ne[0] != H || alpha->ne[1] != n_tokens || alpha->ne[2] != n_seqs || alpha->ne[3] != 1 ||
        !ggml_are_same_shape(alpha, nd[4]) || !ggml_are_same_shape(alpha, nd[6]) ||
        alpha->nb[0] != beta->nb[1] || alpha->nb[1] != beta->nb[2] || alpha->nb[2] != beta->nb[3] ||
        !ggml_is_contiguous(dt) || !ggml_is_contiguous(a) || dt->ne[0] != H || ggml_nelements(dt) != H || a->ne[0] != H || ggml_nelements(a) != H) {
        *no = "the gate or beta is not one value per head";
        return false;
    }

    // only together with the stores, and only where the kernel with the prologue runs
    ggml_cuda_gated_delta_net_fused_cache & cache = m.cache;
    const int skip = ggml_cuda_try_gdn_cache_fusion(cgraph, i + n - 1, cache);
    if (skip == 0 || !ggml_cuda_gated_delta_net_prologue_supported(cuda_ctx->device, gdn, cache)) {
        *no = "the state and input stores do not fuse";
        return false;
    }

    // the group: the nodes above, the stores and their views of the gdn output, k, the gate and beta
    int *     idxs    = m.idxs;
    ggml_op * ops_ext = m.ops;
    int *     outs    = m.outs;
    int       n_sub   = 0;
    int       n_out   = 0;
    for (int j = 0; j < n; ++j) {
        idxs[n_sub]      = i + j;
        ops_ext[n_sub++] = ops[j];
    }
    outs[n_out++] = i + n - 1;
    for (int j = i + n; j <= i + n - 1 + skip; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        const bool is_store = t->op == GGML_OP_CPY;
        const bool is_view  = t->op == GGML_OP_VIEW && (t->view_src == gdn || t->view_src == nd[3] || t->view_src == nd[6] || t->view_src == nd[8]);
        if (!is_store && !is_view) {
            continue;
        }
        if (n_sub == 31 || n_out == 8) {
            *no = "too many nodes in the group";
            return false;
        }
        idxs[n_sub]      = j;
        ops_ext[n_sub++] = t->op;
        if (is_store) {
            outs[n_out++] = j;
        }
    }
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops_ext, outs, n_out)) {
        *no = "a node of the group is read outside it";
        return false;
    }

    for (const ggml_tensor * src : { q, k, alpha, dt, a, beta }) {
        if (ggml_cuda_tensors_overlap(gdn, src)) {
            *no = "the gdn output overlaps an input";
            return false;
        }
    }

    ggml_cuda_gated_delta_net_prologue & pro = m.pro;
    pro.q        = q;
    pro.k        = k;
    pro.eps      = ggml_get_op_params_f32(nd[0], 0);
    pro.qk_scale = ggml_get_op_params_f32(nd[1], 0);
    pro.beta     = (const float *) beta->data;
    pro.sb1      = beta->nb[1]/sizeof(float);
    pro.sb2      = beta->nb[2]/sizeof(float);
    pro.sb3      = beta->nb[3]/sizeof(float);
    pro.alpha    = (const float *) alpha->data;
    pro.dt       = (const float *) dt->data;
    pro.a        = (const float *) a->data;


    m.gdn    = gdn;
    m.n_skip = n - 1 + skip;
    m.n_sub  = n_sub;
    m.n_out  = n_out;
    return true;
}

static int ggml_cuda_try_fuse_gdn_prologue(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    ggml_cuda_gdn_prologue_match m;
    if (!ggml_cuda_match_gdn_prologue(cuda_ctx, cgraph, i, m)) {
        return 0;
    }
    ggml_cuda_op_gated_delta_net_prologue(*cuda_ctx, m.gdn, m.cache, m.pro);
    return m.n_skip;
}

// [gdn-dec8] says once per reason why the verify group did not fuse; the reasons are literals, so the pointers
// dedupe them
static void ggml_cuda_gdn_dec8_no(const char * why) {
    static const char * seen[16];
    static int          n_seen = 0;
    for (int k = 0; k < n_seen; ++k) {
        if (seen[k] == why) {
            return;
        }
    }
    if (n_seen < 16) {
        seen[n_seen++] = why;
    }
    GGML_LOG_INFO("[gdn-dec8] GGML_HIP_GDN_DEC8 declined: %s\n", why);
}

// the index of the next node from j that is not a view or a no-op, n_nodes if none
static int ggml_cuda_next_real_node(const ggml_cgraph * cgraph, int j) {
    while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
        ++j;
    }
    return j;
}

// [gdn-dec8] whether the gathers at gi[0..2] feed only the gdn at gdn_idx: every reader of a gather, directly or
// through views, is in [lo, gdn_idx] and is a view, an empty node or the gdn. Then skipping them is dead code.
static bool ggml_cuda_gdn_dec8_gathers_dead(const ggml_cgraph * cgraph, int lo, int gdn_idx, const int gi[3]) {
    constexpr int max_r = 64;
    int r[max_r];
    int n_r = 0;
    const auto in_r = [&](const ggml_tensor * t) {
        for (int k = 0; k < n_r; ++k) {
            if (cgraph->nodes[r[k]] == t) {
                return true;
            }
        }
        return false;
    };
    for (int j = lo; j < gdn_idx; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        const bool gather = j == gi[0] || j == gi[1] || j == gi[2];
        const bool view   = !ggml_is_empty(t) && ggml_cuda_is_view_or_noop(t) && (in_r(t->view_src) || in_r(t->src[0]));
        if (gather || view) {
            if (n_r == max_r) {
                return false;
            }
            r[n_r++] = j;
        }
    }
    for (int k = 0; k < n_r; ++k) {
        const ggml_tensor * x = cgraph->nodes[r[k]];
        int uses = 0;
        for (int j = lo; j <= gdn_idx; ++j) {
            const ggml_tensor * t = cgraph->nodes[j];
            int n_src = 0;
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                n_src += t->src[s] == x;
            }
            if (n_src > 0 && j != gdn_idx && !ggml_is_empty(t) && !in_r(t)) {
                return false;
            }
            uses += n_src;
        }
        if (uses != ggml_node_get_use_count(cgraph, r[k])) {
            return false;
        }
    }
    return true;
}

// [gdn-dec8] the group of ggml_cuda_try_fuse_gdn_prologue at a verify width, with the gated norm of the output
// (build_norm_gated) after it: VIEW(gdn) -> RMS_NORM -> MUL(w), SIGMOID(z) -> MUL. One kernel instead of three.
// Entered at the first of the gathers of the pending rows (build_recurrent_attn_replay), the group also takes them:
// the kernel then reads the pending rows of the cells in place and orders its stores after the reads.
// [TAG_Q8_1_GDN] the GDN tail: RMS_NORM(x)*w, the sigmoid of a view z, and the MUL by it, one kernel (nodes
// RMS_NORM, MUL, VIEW, VIEW, SIGMOID, MUL), which also writes the q8_1 rows of the MUL output that
// linear_attn_out's mat-vec reads
static int ggml_cuda_try_fuse_gdn_tail(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static const bool off = [] {
        const char * e = getenv("GGML_HIP_GDN_TAIL");
        return e != nullptr && atoi(e) == 0;
    }();
    ggml_tensor * rms = cgraph->nodes[i];
    static const bool dbg = getenv("GGML_HIP_GDN_TAIL_DEBUG") != nullptr;
    if (dbg && rms->op == GGML_OP_RMS_NORM) {
        static int n_dbg = 0;
        if (n_dbg++ < 6) {
            std::string seq;
            for (int q = i; q < std::min(cgraph->n_nodes, i + 7); ++q) {
                seq += std::string(ggml_op_desc(cgraph->nodes[q])) + "(" + cgraph->nodes[q]->name + ") ";
            }
            fprintf(stderr, "gdn_tail: i %d %s\n", i, seq.c_str());
        }
    }
    if (off || rms->op != GGML_OP_RMS_NORM || rms->type != GGML_TYPE_F32 || i + 5 >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor * mul1 = cgraph->nodes[i + 1];
    ggml_tensor * v1   = cgraph->nodes[i + 2];
    ggml_tensor * v2   = cgraph->nodes[i + 3];
    ggml_tensor * sig  = cgraph->nodes[i + 4];
    ggml_tensor * mul2 = cgraph->nodes[i + 5];
    if (mul1->op != GGML_OP_MUL || (mul1->src[0] != rms && mul1->src[1] != rms) ||
            v1->op != GGML_OP_VIEW || v2->op != GGML_OP_VIEW || v2->src[0] != v1 ||
            sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || sig->src[0] != v2 ||
            mul2->op != GGML_OP_MUL || mul2->src[0] != mul1 || mul2->src[1] != sig) {
        return 0;
    }
    // the two views of the qkvz mat-vec are not part of the subgraph: a view of an external tensor cannot be
    // fused (ggml_can_fuse_subgraph_ext), and they are no-ops the backend skips anyway
    const ggml_op ops[4] = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_UNARY, GGML_OP_MUL };
    const int idxs[4]  = { i, i + 1, i + 4, i + 5 };
    const int out = i + 5;
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 4, ops, &out, 1)) {
        return 0;
    }
    if (!ggml_cuda_op_gdn_tail(*cuda_ctx, rms, mul1, v2, sig, mul2)) {
        return 0;
    }
    return 5;
}

// GGML_HIP_SCALE_SILU: the hc_mix chain SCALE (1/hc) -> VIEW (the n_lo rows) -> SILU in one kernel. The
// SCALE output is also an output of the fusion: its tail rows are the inject the hc_post gate reads.
static int ggml_cuda_try_fuse_scale_view_silu(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static const bool off = [] {
        const char * e = getenv("GGML_HIP_SCALE_SILU");
        return e != nullptr && atoi(e) == 0;
    }();
    ggml_tensor * sc = cgraph->nodes[i];
    static const bool dbg = getenv("GGML_HIP_SCALE_SILU_DEBUG") != nullptr;
    if (dbg && sc->op == GGML_OP_SCALE) {
        static int n_dbg = 0;
        if (n_dbg++ < 4) {
            std::string seq;
            for (int q = i; q < std::min(cgraph->n_nodes, i + 4); ++q) {
                seq += std::string(ggml_op_desc(cgraph->nodes[q])) + "(" + cgraph->nodes[q]->name + ") ";
            }
            fprintf(stderr, "scale_silu: i %d %s\n", i, seq.c_str());
        }
    }
    if (off || sc->op != GGML_OP_SCALE || sc->type != GGML_TYPE_F32 || i + 2 >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor * vw = cgraph->nodes[i + 1];
    ggml_tensor * un = cgraph->nodes[i + 2];
    if (vw->op != GGML_OP_VIEW || un->op != GGML_OP_UNARY || ggml_get_unary_op(un) != GGML_UNARY_OP_SILU ||
            vw->src[0] != sc || un->src[0] != vw) {
        return 0;
    }
    const ggml_op ops[3] = { GGML_OP_SCALE, GGML_OP_VIEW, GGML_OP_UNARY };
    const int idxs[3] = { i, i + 1, i + 2 };
    const int outs[2] = { i, i + 2 };
    if (dbg) {
        static int n_dbg2 = 0;
        if (n_dbg2++ < 4) {
            fprintf(stderr, "scale_silu: i %d cand sub %d mem %d ne0 %lld %lld nb1 %zu %zu vsrc %d offs %zu\n", i,
                    (int) ggml_can_fuse_subgraph_ext(cgraph, idxs, 3, ops, outs, 2),
                    (int) ggml_cuda_check_fusion_memory_ranges(cgraph, i, 3, outs, 2),
                    (long long) sc->src[0]->ne[0], (long long) un->ne[0], sc->src[0]->nb[1], vw->nb[1],
                    (int) (vw->view_src == sc), vw->view_offs);
        }
    }
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 3, ops, outs, 2) ||
            !ggml_cuda_check_fusion_memory_ranges(cgraph, i, 3, outs, 2, sc->src[0])) {
        return 0;
    }
    if (!ggml_cuda_op_scale_view_silu(*cuda_ctx, sc, vw, un)) {
        return 0;
    }
    return 3;
}

static int ggml_cuda_try_fuse_gdn_dec8(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int entry) {
    // the gathers sit right before the prologue run (ggml_cuda_gather_gdn_prologue moves it to the gdn)
    int i = entry;
    if (cgraph->nodes[entry]->op == GGML_OP_GET_ROWS) {
        while (i < cgraph->n_nodes && (ggml_cuda_is_view_or_noop(cgraph->nodes[i]) || cgraph->nodes[i]->op == GGML_OP_GET_ROWS)) {
            ++i;
        }
        if (i >= cgraph->n_nodes || cgraph->nodes[i]->op != GGML_OP_RMS_NORM) {
            return 0;
        }
    }

    ggml_cuda_gdn_prologue_match m;
    const char * why = nullptr;
    if (!ggml_cuda_match_gdn_prologue(cuda_ctx, cgraph, i, m, &why)) {
        if (why != nullptr) {
            ggml_cuda_gdn_dec8_no(why);
        }
        return 0;
    }

    ggml_tensor *       gdn = m.gdn;
    const ggml_tensor * q   = cgraph->nodes[i]->src[0];
    const ggml_tensor * v   = gdn->src[2];

    const int64_t S        = v->ne[0];
    const int64_t H        = v->ne[1];
    const int64_t n_tokens = v->ne[2];
    const int64_t n_seqs   = v->ne[3];

    if (gdn->src[6] == nullptr || m.cache.in_dst[0] == nullptr) {
        ggml_cuda_gdn_dec8_no("no replay of pending tokens with fused input stores");
        return 0;
    }
    if (n_tokens > GGML_CUDA_GDN_DEC8_MAX_TOKENS) {
        ggml_cuda_gdn_dec8_no("more than 8 tokens (a prompt)");
        return 0;
    }
    if (ggml_get_op_params_i32(gdn, 0) > 1 || q->ne[3] != n_seqs || H % q->ne[1] != 0) {
        ggml_cuda_gdn_dec8_no("snapshot slots, or q and k shared across seqs");
        return 0;
    }
    for (int s = 6; s <= 8; ++s) {
        const ggml_tensor * t = gdn->src[s];
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float) || t->nb[1] != t->ne[0]*sizeof(float)) {
            ggml_cuda_gdn_dec8_no("a pending input is not F32 rows");
            return 0;
        }
    }
    if (gdn->src[5]->type != GGML_TYPE_F32 || !ggml_is_contiguous(gdn->src[5]) || gdn->src[2]->type != GGML_TYPE_F32 ||
            gdn->src[2]->nb[0] != sizeof(float)) {
        ggml_cuda_gdn_dec8_no("the state or v is not F32");
        return 0;
    }

    // the gated norm: the next four real nodes, in any order the edges allow
    const int last_group = i + m.n_skip;
    int       idx[4];
    int       j = last_group + 1;
    for (int k = 0; k < 4; ++k) {
        j = ggml_cuda_next_real_node(cgraph, j);
        if (j >= cgraph->n_nodes) {
            ggml_cuda_gdn_dec8_no("the graph ends before the gated norm");
            return 0;
        }
        idx[k] = j++;
    }
    ggml_tensor * rn  = nullptr;
    ggml_tensor * sg  = nullptr;
    ggml_tensor * m1  = nullptr;
    ggml_tensor * m2  = nullptr;
    int           i_rn = -1, i_sg = -1, i_m1 = -1, i_m2 = -1;
    for (int k = 0; k < 4; ++k) {
        ggml_tensor * t = cgraph->nodes[idx[k]];
        if (t->op == GGML_OP_RMS_NORM && rn == nullptr) {
            rn = t; i_rn = idx[k];
        } else if (t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == GGML_UNARY_OP_SIGMOID && sg == nullptr) {
            sg = t; i_sg = idx[k];
        } else if (t->op == GGML_OP_MUL && m1 == nullptr) {
            m1 = t; i_m1 = idx[k];
        } else if (t->op == GGML_OP_MUL && m2 == nullptr) {
            m2 = t; i_m2 = idx[k];
        }
    }
    if (rn == nullptr || sg == nullptr || m1 == nullptr || m2 == nullptr) {
        ggml_cuda_gdn_dec8_no("the nodes after the gdn are not RMS_NORM, MUL, SIGMOID, MUL");
        return 0;
    }

    const ggml_tensor * ov = rn->src[0];
    const ggml_tensor * w  = m1->src[0] == rn ? m1->src[1] : m1->src[0];
    const ggml_tensor * z  = sg->src[0];
    const bool edges = ov->op == GGML_OP_VIEW && ov->view_src == gdn && ov->view_offs == 0 &&
                       (m1->src[0] == rn || m1->src[1] == rn) &&
                       ((m2->src[0] == m1 && m2->src[1] == sg) || (m2->src[0] == sg && m2->src[1] == m1));
    if (!edges) {
        ggml_cuda_gdn_dec8_no("the gated norm does not read the gdn output");
        return 0;
    }

    // [S, H, T, n_seqs] rows of S floats: the output, z (strided rows) and the result; w is one row
    const auto rows = [&](const ggml_tensor * t) {
        return t->type == GGML_TYPE_F32 && t->ne[0] == S && t->ne[1] == H && t->ne[2] == n_tokens && t->ne[3] == n_seqs &&
               t->nb[0] == sizeof(float);
    };
    if (!rows(ov) || !rows(z) || !rows(rn) || !rows(m1) || !rows(sg) || !rows(m2) || !ggml_is_contiguous(ov) ||
            !ggml_is_contiguous(m2) || (uintptr_t) m2->data % 16 != 0 || (uintptr_t) gdn->data % 16 != 0 ||
            w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) || ggml_nelements(w) != S || w->ne[0] != S ||
            (uintptr_t) w->data % 16 != 0 || ggml_get_op_params_f32(rn, 0) < 0.0f) {
        ggml_cuda_gdn_dec8_no("the gated norm is not over contiguous F32 rows of 128");
        return 0;
    }

    // the group of the prologue match, then the view of the output and the four nodes
    const int ext_idx[] = { (int) (ggml_cuda_node_idx(cgraph, ov, last_group + 1, i_rn)), i_rn, i_m1, i_sg, i_m2 };
    if (ext_idx[0] < 0 || m.n_sub + 5 > ggml_cuda_gdn_prologue_match::max_sub || m.n_out + 1 > ggml_cuda_gdn_prologue_match::max_out) {
        ggml_cuda_gdn_dec8_no("the view of the gdn output is not between the group and the norm");
        return 0;
    }
    for (int k = 0; k < 5; ++k) {
        m.idxs[m.n_sub] = ext_idx[k];
        m.ops[m.n_sub++] = cgraph->nodes[ext_idx[k]]->op;
    }
    m.outs[m.n_out++] = i_m2;
    if (!ggml_can_fuse_subgraph_ext(cgraph, m.idxs, m.n_sub, m.ops, m.outs, m.n_out)) {
        ggml_cuda_gdn_dec8_no("a node of the gated norm is read outside the group");
        return 0;
    }
    for (const ggml_tensor * src : std::initializer_list<const ggml_tensor *>{
            q, cgraph->nodes[i + 2]->src[0], v, gdn->src[5], gdn->src[6], gdn->src[7], gdn->src[8], z, w }) {
        if (ggml_cuda_tensors_overlap(m2, src) || ((src == z || src == w) && ggml_cuda_tensors_overlap(gdn, src))) {
            ggml_cuda_gdn_dec8_no("the result overlaps an input");
            return 0;
        }
    }

    const ggml_tensor * pk  = gdn->src[6];
    const ggml_tensor * pv  = gdn->src[7];
    const ggml_tensor * pgb = gdn->src[8];
    const int n_pend = ggml_get_op_params_i32(gdn, 1);

    // in place: the three gathers are in [entry, i), they read the rows the stores write, and the state is read from
    // the cache (llama_memory_recurrent_context::get_rs_in_place: then the gathered rows are the cells of the ubatch)
    bool in_place = false;
    if (entry < i) {
        const int gdn_idx = i + 9;
        int gi[3] = { -1, -1, -1 };
        bool ok = ggml_cuda_view_root(gdn->src[5])->op == GGML_OP_NONE;
        for (int s = 0; s < 3 && ok; ++s) {
            const ggml_tensor * g = ggml_cuda_view_root(gdn->src[6 + s]);
            gi[s] = g->op == GGML_OP_GET_ROWS ? ggml_cuda_node_idx(cgraph, g, entry, i) : -1;
            ok = gi[s] >= 0 && g->type == GGML_TYPE_F32 && g->src[0]->type == GGML_TYPE_F32 && g->src[1]->type == GGML_TYPE_I32;
            if (ok) {
                // the stores of this input write into the rows the gather reads
                const ggml_tensor * rows = ggml_cuda_view_root(g->src[0]);
                const char *        lo   = (const char *) rows->data;
                const char *        hi   = lo + ggml_nbytes(rows);
                for (int c : s == 2 ? std::initializer_list<int>{ 2, 3 } : std::initializer_list<int>{ s }) {
                    const char * d = (const char *) m.cache.in_dst[c];
                    ok = ok && rows->op == GGML_OP_NONE && d >= lo && d < hi &&
                         (int64_t) g->src[0]->nb[1] == m.cache.in_nb3[c]*(int64_t) sizeof(float);
                }
            }
        }
        if (gi[0] < 0 || gi[0] != entry) {
            return 0; // not the gathers of this gdn: they run, and the group is tried again at the prologue
        }
        if (!ok || !ggml_cuda_gdn_dec8_gathers_dead(cgraph, entry, gdn_idx, gi)) {
            ggml_cuda_gdn_dec8_no("the pending gathers are not in place or are read outside the gdn");
            return 0;
        }
        in_place = true;
    }

    if (m.pro.q->type != GGML_TYPE_F32 || m.pro.k->type != GGML_TYPE_F32) {
        ggml_cuda_gdn_dec8_no("q or k is not F32");
        return 0;
    }

    ggml_cuda_gdn_dec8_args a = {};
    a.q        = (const float *) m.pro.q->data;
    a.k        = (const float *) m.pro.k->data;
    a.v        = (const float *) v->data;
    a.alpha    = m.pro.alpha;
    a.beta     = m.pro.beta;
    a.dt       = m.pro.dt;
    a.a        = m.pro.a;
    a.sq1      = m.pro.q->nb[1]/sizeof(float);
    a.sq2      = m.pro.q->nb[2]/sizeof(float);
    a.sq3      = m.pro.q->nb[3]/sizeof(float);
    a.sv1      = v->nb[1]/sizeof(float);
    a.sv2      = v->nb[2]/sizeof(float);
    a.sv3      = v->nb[3]/sizeof(float);
    a.sb1      = m.pro.sb1;
    a.sb2      = m.pro.sb2;
    a.sb3      = m.pro.sb3;
    a.eps      = m.pro.eps;
    a.qk_scale = m.pro.qk_scale;
    a.scale    = 1.0f / sqrtf((float) S);

    a.state_in  = (const float *) gdn->src[5]->data;
    a.state_out = m.cache.data;
    a.H         = (int) H;
    a.H_k       = (int) q->ne[1];
    a.n_tokens  = (int) n_tokens;

    a.n_rep = (const int32_t *) gdn->src[9]->data;
    a.keep  = ggml_get_op_params_i32(gdn, 2) != 0;
    for (int c = 0; c < 4; ++c) {
        a.st[c]  = m.cache.in_dst[c];
        a.st2[c] = m.cache.in_nb2[c];
        a.st3[c] = m.cache.in_nb3[c];
    }
    if (in_place) {
        // the rows of the cells, with the layout the stores write
        a.pk  = a.st[0];
        a.pv  = a.st[1];
        a.pg  = a.st[2];
        a.pb  = a.st[3];
        a.pk1 = S;
        a.pk2 = a.st2[0];
        a.pk3 = a.st3[0];
        a.pv1 = S;
        a.pv2 = a.st2[1];
        a.pv3 = a.st3[1];
        a.pg1 = 1;
        a.pg2 = a.st2[2];
        a.pg3 = a.st3[2];
        if (a.st2[3] != a.st2[2] || a.st3[3] != a.st3[2]) {
            ggml_cuda_gdn_dec8_no("the pending gates and betas have different strides");
            return 0;
        }
    } else {
        a.pk  = (const float *) pk->data;
        a.pv  = (const float *) pv->data;
        a.pg  = (const float *) pgb->data;
        a.pb  = (const float *) pgb->data + n_pend*(pgb->nb[2]/sizeof(float));
        a.pk1 = pk->nb[1]/sizeof(float);
        a.pk2 = pk->nb[2]/sizeof(float);
        a.pk3 = pk->nb[3]/sizeof(float);
        a.pv1 = pv->nb[1]/sizeof(float);
        a.pv2 = pv->nb[2]/sizeof(float);
        a.pv3 = pv->nb[3]/sizeof(float);
        a.pg1 = pgb->nb[1]/sizeof(float);
        a.pg2 = pgb->nb[2]/sizeof(float);
        a.pg3 = pgb->nb[3]/sizeof(float);
    }

    a.attn     = (float *) gdn->data;
    a.out      = (float *) m2->data;
    a.z        = (const float *) z->data;
    a.sz1      = z->nb[1]/sizeof(float);
    a.sz2      = z->nb[2]/sizeof(float);
    a.sz3      = z->nb[3]/sizeof(float);
    a.w        = (const float *) w->data;
    a.eps_norm = ggml_get_op_params_f32(rn, 0);

    if (!ggml_cuda_gdn_dec8_launch(*cuda_ctx, a, (int) n_seqs, in_place)) {
        ggml_cuda_gdn_dec8_no("the device is not wave32, or no counter slot is free for this stream");
        return 0;
    }

    static bool said = false;
    if (!said) {
        said = true;
        GGML_LOG_INFO("[gdn-dec8] GGML_HIP_GDN_DEC8 engaged: %lld tokens x %lld heads, %lld seqs, gated norm fused\n",
                      (long long) n_tokens, (long long) H, (long long) n_seqs);
    }
    static bool said_in_place = false;
    if (in_place && !said_in_place) {
        said_in_place = true;
        GGML_LOG_INFO("[gdn-dec8] the pending rows are read in place, their gathers are skipped\n");
    }

    int last = last_group;
    for (int k = 0; k < 5; ++k) {
        last = std::max(last, ext_idx[k]);
    }
    return last - entry;
}

// gather the nodes of ggml_cuda_try_fuse_gdn_prologue in front of the gdn at gdn_idx, and keep what the kernel reads
// in their place until the gdn. no batch size checks here (see ggml_cuda_gather_ssm_conv_state)
static void ggml_cuda_gather_gdn_prologue(ggml_cgraph * cgraph, int gdn_idx, ggml_backend_graph_optimize_params * params) {
    ggml_tensor * gdn = cgraph->nodes[gdn_idx];
    if (gdn->op != GGML_OP_GATED_DELTA_NET) {
        return;
    }

    const ggml_tensor * q    = gdn->src[0];
    const ggml_tensor * k    = gdn->src[1];
    const ggml_tensor * gate = gdn->src[3];
    const ggml_tensor * beta = gdn->src[4];
    if (q->op != GGML_OP_SCALE || q->src[0]->op != GGML_OP_RMS_NORM || k->op != GGML_OP_SCALE || k->src[0]->op != GGML_OP_RMS_NORM ||
        gate->op != GGML_OP_RESHAPE || gate->src[0]->op != GGML_OP_MUL || gate->src[0]->src[0]->op != GGML_OP_UNARY ||
        gate->src[0]->src[0]->src[0]->op != GGML_OP_ADD || beta->op != GGML_OP_UNARY) {
        return;
    }
    const ggml_tensor * mul = gate->src[0];
    const ggml_tensor * add = mul->src[0]->src[0];

    std::vector<int> moved;
    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ q->src[0], q, k->src[0], k, add, mul->src[0], mul, gate, beta }) {
        const int idx = ggml_cuda_node_idx(cgraph, t, moved.empty() ? gdn_idx - 128 : moved.back() + 1, gdn_idx);
        if (idx < 0) {
            return;
        }
        moved.push_back(idx);
    }

    if (ggml_cuda_gather_nodes(cgraph, moved, gdn_idx, nullptr)) {
        for (ggml_tensor * t : { q->src[0]->src[0], k->src[0]->src[0], add->src[0], beta->src[0] }) {
            params->add_alloc_dep(params->user_data, t, gdn);
        }
    }
}

// MUL -> ADD -> SIGMOID -> SCALE of the hyper-connection pre/post weights (deepseek4, glm5-next)
static int ggml_cuda_try_fuse_hc_weights(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_op ops[4] = { GGML_OP_MUL, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_SCALE };
    int idxs[4];

    // the view of the base weights can be between the MUL and the ADD
    int j = i;
    for (int k = 0; k < 4; ++k, ++j) {
        while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            ++j;
        }
        if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != ops[k]) {
            return 0;
        }
        idxs[k] = j;
    }
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 4, ops, &idxs[3], 1)) {
        return 0;
    }

    const ggml_tensor * mul      = cgraph->nodes[idxs[0]];
    const ggml_tensor * add      = cgraph->nodes[idxs[1]];
    const ggml_tensor * sigmoid  = cgraph->nodes[idxs[2]];
    ggml_tensor *       dst      = cgraph->nodes[idxs[3]];
    const ggml_tensor * x        = mul->src[0];
    const ggml_tensor * scale_in = mul->src[1];
    const ggml_tensor * base     = add->src[1];

    // the fused kernel does not write the MUL output, so it cannot be the base
    if (add->src[0] != mul || base == mul || sigmoid->src[0] != add || dst->src[0] != sigmoid ||
        ggml_get_unary_op(sigmoid) != GGML_UNARY_OP_SIGMOID) {
        return 0;
    }
    for (const ggml_tensor * t : { x, scale_in, base, (const ggml_tensor *) dst }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }
    if (!ggml_is_matrix(x) || !ggml_are_same_shape(x, dst) || !ggml_is_scalar(scale_in) ||
        !ggml_is_vector(base) || base->ne[0] != x->ne[0]) {
        return 0;
    }

    // if only HC_PRE uses the weights, it computes them
    while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
        ++j;
    }
    if (j < cgraph->n_nodes && cgraph->nodes[j]->op == GGML_OP_DSV4_HC_PRE && ggml_node_has_n_uses(cgraph, idxs[3], 1)) {
        ggml_tensor * pre   = cgraph->nodes[j];
        const bool    gated = ggml_get_op_params_i32(pre, 1) != 0;
        if (pre->src[1] == dst && pre->type == GGML_TYPE_F32 && !gated && (pre->flags & GGML_TENSOR_FLAG_COMPUTE) &&
            !ggml_cuda_tensors_overlap(x, pre) && !ggml_cuda_tensors_overlap(scale_in, pre) && !ggml_cuda_tensors_overlap(base, pre)) {
            ggml_cuda_op_dsv4_hc_pre(*cuda_ctx, pre, dst);
            return j - i;
        }
    }

    const bool x_in_place = x->data == dst->data && x->nb[1] == dst->nb[1];
    if ((!x_in_place && ggml_cuda_tensors_overlap(x, dst)) || ggml_cuda_tensors_overlap(scale_in, dst) ||
        ggml_cuda_tensors_overlap(base, dst)) {
        return 0;
    }

    ggml_cuda_op_dsv4_hc_weights(*cuda_ctx, x, scale_in, base, dst);
    return idxs[3] - i;
}


// [sigmoid ->] mul -> reshape [n_inner, n_slice, T] -> view slice 0 -> cont -> (view slice c, add)... -> scale:
// the mean over the residual streams of a hyper-connection block's gated input
struct ggml_cuda_slice_mean_match {
    const ggml_tensor * a          = nullptr;
    const ggml_tensor * b          = nullptr; // pre-sigmoid when sigmoid_b
    bool                sigmoid_b  = false;
    int64_t             n_inner    = 0;
    int64_t             n_slice    = 0;
    int64_t             n_tokens   = 0;
    ggml_tensor *       dst        = nullptr;
    int                 node_count = 0;
};

static bool ggml_cuda_match_slice_mean(const ggml_cgraph * cgraph, int node_idx, ggml_cuda_slice_mean_match & match) {
    int i = node_idx;
    if (i >= cgraph->n_nodes) {
        return false;
    }

    const ggml_tensor * sig = nullptr;
    if (cgraph->nodes[i]->op == GGML_OP_UNARY && ggml_get_unary_op(cgraph->nodes[i]) == GGML_UNARY_OP_SIGMOID) {
        sig = cgraph->nodes[i];
        i++;
    }
    if (i >= cgraph->n_nodes) {
        return false;
    }

    const ggml_tensor * mul = cgraph->nodes[i];
    if (mul->op != GGML_OP_MUL || mul->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul)) {
        return false;
    }
    const ggml_tensor * a = mul->src[0];
    const ggml_tensor * b = mul->src[1];
    if (sig) {
        if (b == sig) {
            // a * sigmoid(b)
        } else if (a == sig) {
            std::swap(a, b);
        } else {
            return false;
        }
        b = sig->src[0];
    }
    if (a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || !ggml_is_contiguous(a) || !ggml_is_contiguous(b) ||
            !ggml_are_same_shape(a, mul) || !ggml_are_same_shape(b, mul)) {
        return false;
    }
    i++;

    // reshape to [n_inner, n_slice, T]
    if (i >= cgraph->n_nodes || cgraph->nodes[i]->op != GGML_OP_RESHAPE || cgraph->nodes[i]->src[0] != mul) {
        return false;
    }
    const ggml_tensor * rs = cgraph->nodes[i];
    const int64_t n_inner  = rs->ne[0];
    const int64_t n_slice  = rs->ne[1];
    const int64_t n_tokens = rs->ne[2]*rs->ne[3];
    if (n_slice < 2 || n_slice > 16 || n_inner*n_slice*n_tokens != ggml_nelements(mul)) {
        return false;
    }
    i++;

    auto is_slice = [&](const ggml_tensor * v, int64_t c) {
        return v->op == GGML_OP_VIEW && v->view_src == mul && v->type == GGML_TYPE_F32 &&
            v->ne[0] == n_inner && v->ne[1] == n_tokens && v->ne[2] == 1 && v->ne[3] == 1 &&
            v->nb[0] == sizeof(float) && v->nb[1] == (size_t) n_inner*n_slice*sizeof(float) &&
            v->view_offs == (size_t) c*n_inner*sizeof(float);
    };

    // slice 0 and its cont
    if (i + 1 >= cgraph->n_nodes || !is_slice(cgraph->nodes[i], 0)) {
        return false;
    }
    const ggml_tensor * cont = cgraph->nodes[i + 1];
    if (cont->op != GGML_OP_CONT || cont->src[0] != cgraph->nodes[i] || !ggml_is_contiguous(cont)) {
        return false;
    }
    i += 2;

    const ggml_tensor * prev = cont;
    for (int64_t c = 1; c < n_slice; ++c) {
        if (i + 1 >= cgraph->n_nodes || !is_slice(cgraph->nodes[i], c)) {
            return false;
        }
        const ggml_tensor * add = cgraph->nodes[i + 1];
        if (add->op != GGML_OP_ADD || add->src[0] != prev || add->src[1] != cgraph->nodes[i] || add->type != GGML_TYPE_F32) {
            return false;
        }
        prev = add;
        i += 2;
    }

    if (i >= cgraph->n_nodes || cgraph->nodes[i]->op != GGML_OP_SCALE || cgraph->nodes[i]->src[0] != prev ||
            !ggml_is_contiguous(cgraph->nodes[i])) {
        return false;
    }
    ggml_tensor * scale = cgraph->nodes[i];
    i++;

    const int node_count = i - node_idx;
    std::vector<ggml_op> ops(node_count);
    for (int k = 0; k < node_count; ++k) {
        ops[k] = cgraph->nodes[node_idx + k]->op;
    }
    const int output_idx = i - 1;
    if (!ggml_can_fuse_subgraph(cgraph, node_idx, node_count, ops.data(), &output_idx, 1)) {
        return false;
    }
    // a thread reads other tokens' rows that another thread's write would land on; the alloc deps keep a and b out of
    // the output, this catches a graph that was allocated without them
    if (scale->data != nullptr && !ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, node_count, &output_idx, 1, nullptr, true)) {
        static const bool dbg = getenv("GGML_CUDA_SLICE_MEAN_DEBUG") != nullptr;
        static int        n   = 0;
        if (dbg && n++ < 3) {
            fprintf(stderr, "slice_mean: output overlaps an input, not fused (%s)\n", scale->name);
        }
        return false;
    }

    match.a          = a;
    match.b          = b;
    match.sigmoid_b  = sig != nullptr;
    match.n_inner    = n_inner;
    match.n_slice    = n_slice;
    match.n_tokens   = n_tokens;
    match.dst        = scale;
    match.node_count = node_count;
    return true;
}



static bool ggml_cuda_hc_dec_on() {
    static const bool on = [] {
        const char * e = getenv("GGML_HIP_HC_DEC");
        return e != nullptr && atoi(e) != 0;
    }();
    return on;
}

// GGML_HIP_HC_DEC_NO_POST=1 keeps the HC_POST in front of the read as its own kernel
static bool ggml_cuda_hc_dec_no_post() {
    static const bool off = [] {
        const char * e = getenv("GGML_HIP_HC_DEC_NO_POST");
        return e != nullptr && atoi(e) != 0;
    }();
    return off;
}

static int hc_dec_fail(int why, const ggml_cgraph * cgraph = nullptr, int i = 0) {
    static const bool dbg = getenv("GGML_HIP_HC_DEC_DEBUG") != nullptr;
    static int counts[32] = {};
    if (dbg && why < 32 && counts[why]++ < 3) {
        std::string seq;
        if (cgraph != nullptr) {
            for (int q = i; q < std::min(cgraph->n_nodes, i + 16); ++q) {
                seq += std::string(ggml_op_desc(cgraph->nodes[q])) + "(" + cgraph->nodes[q]->name + ") ";
            }
        }
        fprintf(stderr, "hc_dec: no fuse, reason %d %s\n", why, seq.c_str());
    }
    return 0;
}

// GGML_HIP_HC_DEC: RMS_NORM -> MUL -> {inject MUL_MAT -> SCALE, hc_down MUL_MAT -> SCALE -> SILU -> hc_up MUL_MAT}
// -> DSV4_HC_PRE of a graph of up to 8 rows, see ggml_cuda_op_dsv4_hc_dec; views anywhere in between
static int ggml_cuda_try_fuse_hc_dec(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (!ggml_cuda_hc_dec_on()) {
        return 0;
    }
    // optional SIGMOID -> SCALE -> DSV4_HC_POST in front of the norm
    ggml_tensor * post = nullptr, * post_scale = nullptr;
    int i_rms = i;
    if (cgraph->nodes[i]->op == GGML_OP_UNARY) {
        if (ggml_get_unary_op(cgraph->nodes[i]) != GGML_UNARY_OP_SIGMOID || ggml_cuda_hc_dec_no_post()) {
            return 0;
        }
        ggml_tensor * seq[3] = {};
        int k = 0;
        int jj = i + 1;
        for (; jj < cgraph->n_nodes && jj < i + 12 && k < 3; ++jj) {
            if (ggml_cuda_is_view_or_noop(cgraph->nodes[jj])) {
                continue;
            }
            seq[k++] = cgraph->nodes[jj];
        }
        if (k < 3 || seq[0]->op != GGML_OP_SCALE || seq[0]->src[0] != cgraph->nodes[i] ||
                seq[1]->op != GGML_OP_DSV4_HC_POST || seq[1]->src[2] != seq[0] ||
                seq[2]->op != GGML_OP_RMS_NORM || seq[2]->src[0] != seq[1]) {
            return 0;
        }
        post_scale = seq[0];
        post       = seq[1];
        i_rms      = jj - 1;
    } else if (cgraph->nodes[i]->op != GGML_OP_RMS_NORM) {
        return 0;
    }
    ggml_tensor * rms = cgraph->nodes[i_rms];
    if (rms->src[0]->ne[2] > ggml_cuda_hc_dec_max_rows() || rms->src[0]->ne[1] != 4 || rms->src[0]->ne[3] != 1) {
        return 0;
    }
    auto is_of = [](const ggml_tensor * t, const ggml_tensor * base) {
        while (t != nullptr) {
            if (t == base) {
                return true;
            }
            if (!ggml_cuda_is_view_or_noop(t)) {
                return false;
            }
            t = t->view_src != nullptr ? t->view_src : t->src[0];
        }
        return false;
    };
    ggml_tensor * mul = nullptr, * inj_mm = nullptr, * inj_sc = nullptr, * down_mm = nullptr, * down_sc = nullptr;
    ggml_tensor * silu = nullptr, * up_mm = nullptr, * pre = nullptr;
    int j = i_rms + 1;
    for (; j < cgraph->n_nodes && j < i_rms + 32 && pre == nullptr; ++j) {
        ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (!mul && n->op == GGML_OP_MUL && n->src[0] == rms) {
            mul = n;
        } else if (mul && n->op == GGML_OP_MUL_MAT && n->src[0]->type == GGML_TYPE_F32 && !inj_mm && is_of(n->src[1], mul)) {
            inj_mm = n;
        } else if (inj_mm && !inj_sc && n->op == GGML_OP_SCALE && n->src[0] == inj_mm) {
            inj_sc = n;
        } else if (mul && !down_mm && n->op == GGML_OP_MUL_MAT && n->src[0]->type == GGML_TYPE_Q8_0 && is_of(n->src[1], mul)) {
            down_mm = n;
        } else if (down_mm && !down_sc && n->op == GGML_OP_SCALE && n->src[0] == down_mm) {
            down_sc = n;
        } else if (down_sc && !silu && n->op == GGML_OP_UNARY && ggml_get_unary_op(n) == GGML_UNARY_OP_SILU && n->src[0] == down_sc) {
            silu = n;
        } else if (silu && !up_mm && n->op == GGML_OP_MUL_MAT && n->src[0]->type == GGML_TYPE_Q8_0 && is_of(n->src[1], silu)) {
            up_mm = n;
        } else if (up_mm && inj_sc && n->op == GGML_OP_DSV4_HC_PRE && is_of(n->src[0], mul) && is_of(n->src[1], up_mm)) {
            pre = n;
        } else {
            return hc_dec_fail(2, cgraph, i);
        }
    }
    if (pre == nullptr) {
        return hc_dec_fail(3, cgraph, i);
    }
    const int last = j - 1;
    const int count = last - i + 1;
    if (count > 31) {
        return hc_dec_fail(4);
    }
    int idxs[32];
    ggml_op ops[32];
    for (int k = 0; k < count; ++k) {
        idxs[k] = i + k;
        ops[k]  = cgraph->nodes[i + k]->op;
    }
    int outs[3];
    int n_outs = 0;
    for (int k = 0; k < count; ++k) {
        const ggml_tensor * n = cgraph->nodes[i + k];
        if (n == inj_sc || n == post) {
            outs[n_outs++] = i + k;
        }
    }
    outs[n_outs++] = last;
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, count, ops, outs, n_outs)) {
        return hc_dec_fail(post ? 6 : 5, cgraph, i);
    }
    if (!ggml_cuda_op_dsv4_hc_dec(*cuda_ctx, post, post_scale, rms, mul, inj_mm, inj_sc, down_mm, down_sc, up_mm, pre)) {
        return hc_dec_fail(8);
    }
    {
        static const bool dbg = getenv("GGML_HIP_HC_DEC_DEBUG") != nullptr;
        static int n_ok = 0;
        if (dbg && n_ok++ < 4) {
            fprintf(stderr, "hc_dec: fused %d nodes, T %d, post %d\n", count, (int) rms->src[0]->ne[2], post != nullptr);
        }
    }
    return last - i;
}

// GGML_HIP_ROUTE_FUSED: the router MUL_MAT -> SOFT_MAX|SIGMOID -> RESHAPE -> ARGSORT -> VIEW -> GET_ROWS [-> norm]
// [-> SCALE] chain, the one topk_moe fuses after the router, as one launch (ggml_cuda_skinny_route)
static int ggml_cuda_try_fuse_route(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (!ggml_cuda_route_fused_on() || i + 1 >= cgraph->n_nodes || cgraph->nodes[i]->op != GGML_OP_MUL_MAT) {
        return 0;
    }
    ggml_tensor * mm   = cgraph->nodes[i];
    ggml_tensor * gate = cgraph->nodes[i + 1];
    if ((gate->op != GGML_OP_SOFT_MAX && !(gate->op == GGML_OP_UNARY && ggml_get_unary_op(gate) == GGML_UNARY_OP_SIGMOID)) ||
            gate->src[0] != mm) {
        return 0;
    }
    ggml_cuda_topk_moe_args args;
    if (!ggml_cuda_topk_moe_fusion(cgraph, i + 1, args) || args.delayed_softmax || args.prob_bias || args.n_groups > 0 ||
            args.sqrt_softplus) {
        return 0;
    }
    std::vector<ggml_op> ops = { GGML_OP_MUL_MAT, gate->op, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS };
    int out_nodes[2];
    out_nodes[0] = i + 4;
    ggml_tensor * ids   = cgraph->nodes[i + 4];
    ggml_tensor * denom = nullptr;
    ggml_tensor * scale = nullptr;
    if (args.norm) {
        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, args.norm_bias ? GGML_OP_SCALE : GGML_OP_CLAMP, GGML_OP_DIV,
                                GGML_OP_RESHAPE });
        denom = cgraph->nodes[i + ops.size() - 3];
    }
    if (args.scale) {
        ops.push_back(GGML_OP_SCALE);
        scale = cgraph->nodes[i + ops.size() - 1];
    }
    if (i + (int) ops.size() > cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor * weights = cgraph->nodes[i + ops.size() - 1];
    out_nodes[1] = i + ops.size() - 1;
    if (!ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) ||
            !ggml_cuda_should_use_topk_moe(gate, mm, weights, ids) ||
            !ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, nullptr)) {
        return 0;
    }
    if (!ggml_cuda_skinny_route(*cuda_ctx, mm, weights, ids, denom, scale, args)) {
        return 0;
    }
    return (int) ops.size() - 1;
}

// GGML_HIP_SHEXP_TAIL: MUL_MAT(f32 [n, 1] gate) -> SIGMOID -> MUL(shexp) -> ADD(moe) of a graph of up to 8 rows
static int ggml_cuda_try_fuse_shexp_tail(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static const bool on = [] {
        const char * e = getenv("GGML_HIP_SHEXP_TAIL");
        return e != nullptr && atoi(e) != 0;
    }();
    ggml_tensor * mm = cgraph->nodes[i];
    if (!on || mm->op != GGML_OP_MUL_MAT || mm->src[0]->type != GGML_TYPE_F32 || mm->src[0]->ne[1] != 1 ||
            mm->ne[1] > 8 || i + 3 >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor * sig = cgraph->nodes[i + 1];
    ggml_tensor * mul = cgraph->nodes[i + 2];
    ggml_tensor * add = cgraph->nodes[i + 3];
    if (sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || sig->src[0] != mm ||
            mul->op != GGML_OP_MUL || (mul->src[1] != sig && mul->src[0] != sig) ||
            add->op != GGML_OP_ADD || (add->src[0] != mul && add->src[1] != mul)) {
        return 0;
    }
    const ggml_op ops[4] = { GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD };
    const int out = i + 3;
    if (!ggml_can_fuse_subgraph(cgraph, i, 4, ops, &out, 1)) {
        return 0;
    }
    if (!ggml_cuda_op_shexp_tail(*cuda_ctx, mm, mul, add)) {
        return 0;
    }
    return 3;
}

// GGML_HIP_INDEXER_GATHER: GET_ROWS of the pooled keys -> (views) -> LIGHTNING_INDEXER reads the keys in place.
// =2 takes the f32 route only for prompts (more than 8 tokens): in place it wins on a prompt, and the copy is
// faster for a decode or verify of a few rows.
static int ggml_cuda_try_fuse_indexer_gather(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static const int on = [] {
        const char * e = getenv("GGML_HIP_INDEXER_GATHER");
        return e != nullptr ? atoi(e) : 0;
    }();
    // GGML_HIP_INDEXER_GATHER_F16=1: also an f16 key cache, for up to 8 tokens (decode, verify, draft). The indexer
    // kernels widen f16 keys exactly and the tile kernel rounds f32 keys to f16, so the scores are the same
    static const bool on_f16 = [] {
        const char * e = getenv("GGML_HIP_INDEXER_GATHER_F16");
        return e != nullptr && atoi(e) != 0;
    }();
    ggml_tensor * gr = cgraph->nodes[i];
    if (!(on || on_f16) || gr->op != GGML_OP_GET_ROWS || gr->type != GGML_TYPE_F32) {
        return 0;
    }
    const bool src_f32 = on != 0 && gr->src[0]->type == GGML_TYPE_F32 && gr->src[0]->nb[0] == sizeof(float);
    const bool src_f16 = on_f16 && gr->src[0]->type == GGML_TYPE_F16 && gr->src[0]->nb[0] == sizeof(half);
    if (!(src_f32 || src_f16) ||
            gr->src[1]->type != GGML_TYPE_I32 || gr->src[1]->ne[1] != 1 || gr->src[0]->ne[2] != 1 || gr->src[0]->ne[3] != 1 ||
            gr->src[0]->nb[1] % 16 != 0 || ((uintptr_t) gr->src[0]->data) % 16 != 0 ||
            !ggml_is_contiguous(gr->src[1])) {
        return 0;
    }
    int j = i + 1;
    while (j < cgraph->n_nodes && j < i + 8 && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
        ++j;
    }
    if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != GGML_OP_LIGHTNING_INDEXER) {
        return 0;
    }
    ggml_tensor * li = cgraph->nodes[j];
    const ggml_tensor * k = li->src[1];
    if (!(k->view_src == gr && k->view_offs == 0 && ggml_is_contiguous(k) && k->ne[0] == gr->ne[0] && k->ne[1] == 1 &&
            k->ne[2] == gr->ne[1] && k->ne[3] == 1) || li->src[0]->ne[3] != 1 || (src_f16 && li->src[0]->ne[2] > 8) ||
            (src_f32 && on == 2 && li->src[0]->ne[2] <= 8)) {
        return 0;
    }
    int idxs[8];
    ggml_op ops[8];
    const int count = j - i + 1;
    for (int q = 0; q < count; ++q) {
        idxs[q] = i + q;
        ops[q]  = cgraph->nodes[i + q]->op;
    }
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, count, ops, &j, 1)) {
        return 0;
    }
    static bool logged = false;
    if (!logged) {
        logged = true;
        GGML_LOG_INFO("%s: GGML_HIP_INDEXER_GATHER route, %s keys, %lld tokens x %lld pools\n", __func__,
                ggml_type_name(gr->src[0]->type), (long long) li->src[0]->ne[2], (long long) gr->ne[1]);
    }
    ggml_cuda_lightning_indexer(*cuda_ctx, li, gr->src[0], (const int32_t *) gr->src[1]->data);
    return j - i;
}

// GGML_HIP_QSA_SEL_FUSED: LIGHTNING_INDEXER -> TOP_K of its score in one pass that writes the score at the picks only.
// Fuses when the score's other readers are ggml_internal_top_k_rows of this TOP_K, which read it at the picks alone.
// 2: also log the first declines with the reason
static int ggml_cuda_try_fuse_qsa_sel(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static const int on = [] {
        const char * e = getenv("GGML_HIP_QSA_SEL_FUSED");
        return e != nullptr ? atoi(e) : 0;
    }();
    if (!on || i + 1 >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor * li = cgraph->nodes[i];
    ggml_tensor * tk = cgraph->nodes[i + 1];
    if (li->op != GGML_OP_LIGHTNING_INDEXER || tk->op != GGML_OP_TOP_K || tk->src[0] != li) {
        return 0;
    }
    static int n_said = 0;
    auto decline = [&](const char * why) {
        if (on >= 2 && n_said < 8) {
            ++n_said;
            GGML_LOG_INFO("%s: declined at %s: %s\n", __func__, li->name, why);
        }
        return 0;
    };
    if (li->flags & GGML_TENSOR_FLAG_OUTPUT) {
        return decline("the score is a graph output");
    }
    const int32_t uses = ggml_node_get_use_count(cgraph, i);
    int found = 1;
    for (int j = i + 2; j < cgraph->n_nodes && found < uses; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (n->src[s] != li) {
                continue;
            }
            const char * id = ggml_internal_op_id(n);
            if (s != 1 || n->src[0] != tk || id == nullptr || strcmp(id, "ggml_internal_top_k_rows") != 0) {
                return decline("another node reads the score");
            }
            ++found;
        }
    }
    if (found != uses) {
        return decline("a reader of the score is outside this graph");
    }
    if (!ggml_cuda_qsa_sel_fused(*cuda_ctx, li, tk)) {
        return decline("shape or route");
    }
    return 1;
}

// GGML_CUDA_NORM_GATE: RMS_NORM -> MUL(weight) -> UNARY(SIGMOID, z) -> MUL, qwen4exp's GDN output norm, in one kernel
// (norm-gated.cu). Views between the weight MUL and the sigmoid are skipped, any other node declines. Default off.
static int ggml_cuda_try_fuse_norm_gate(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    // 2: also log the first declines of an RMS_NORM -> MUL with the reason
    static const int on = [] {
        const char * e = getenv("GGML_CUDA_NORM_GATE");
        return e != nullptr ? atoi(e) : 0;
    }();
    static int n_said = 0;
    auto decline = [&](int why) {
        if (on >= 2 && n_said < 8) {
            ++n_said;
            GGML_LOG_INFO("%s: declined (%d) at %s (%s)\n", __func__, why, cgraph->nodes[i]->name,
                    i + 1 < cgraph->n_nodes ? cgraph->nodes[i + 1]->name : "-");
        }
        return 0;
    };
    ggml_tensor * rms = cgraph->nodes[i];
    if (!on || rms->op != GGML_OP_RMS_NORM || i + 3 >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor * mul_w = cgraph->nodes[i + 1];
    if (mul_w->op != GGML_OP_MUL || (mul_w->src[0] != rms && mul_w->src[1] != rms)) {
        return 0;
    }
    if (rms->ne[0] > 4096) {
        return 0;
    }
    int u = i + 2;
    while (u < cgraph->n_nodes && u < i + 8 && ggml_cuda_is_view_or_noop(cgraph->nodes[u])) {
        ++u;
    }
    if (u + 1 >= cgraph->n_nodes) {
        return decline(1);
    }
    ggml_tensor * sig = cgraph->nodes[u];
    ggml_tensor * mul = cgraph->nodes[u + 1];
    if (sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || mul->op != GGML_OP_MUL ||
            !((mul->src[0] == mul_w && mul->src[1] == sig) || (mul->src[0] == sig && mul->src[1] == mul_w))) {
        // the gate's MUL further on: some other node sits between, say which
        for (int j = u; j < cgraph->n_nodes && j < i + 12; ++j) {
            const ggml_tensor * t = cgraph->nodes[j];
            if (t->op == GGML_OP_MUL && (t->src[0] == mul_w || t->src[1] == mul_w)) {
                if (on >= 2 && n_said < 8) {
                    ++n_said;
                    GGML_LOG_INFO("%s: declined (2), node %d after the norm is %s %s\n", __func__, u - i,
                            ggml_op_desc(cgraph->nodes[u]), cgraph->nodes[u]->name);
                }
                break;
            }
        }
        return 0;
    }
    // the views between are of z or of something else: nothing to compute, and none of them reads the fused nodes
    for (int j = i + 2; j < u; ++j) {
        const ggml_tensor * v = cgraph->nodes[j];
        if (v->view_src == rms || v->view_src == mul_w) {
            return decline(3);
        }
    }
    int idxs[4] = { i, i + 1, u, u + 1 };
    const ggml_op ops[4] = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_UNARY, GGML_OP_MUL };
    int out = u + 1;
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 4, ops, &out, 1)) {
        return decline(4);
    }
    if (!ggml_cuda_op_rms_norm_gate(*cuda_ctx, rms, mul_w, sig, mul)) {
        return decline(5);
    }
    static bool logged = false;
    if (!logged) {
        logged = true;
        GGML_LOG_INFO("%s: GGML_CUDA_NORM_GATE route, rows of %lld\n", __func__, (long long) rms->ne[0]);
    }
    return u + 1 - i;
}

// GGML_HIP_QSA_UNION_GATE: FLASH_ATTN_EXT (QSA union route) -> VIEW -> RESHAPE, UNARY(SIGMOID, gate) -> MUL: the union
// kernel multiplies by the gate as it stores and writes the MUL's output; the attention output is never written.
// Views in between are skipped, any other node declines. Default off.
static int ggml_cuda_try_fuse_qsa_union_gate(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static const bool on = [] {
        const char * e = getenv("GGML_HIP_QSA_UNION_GATE");
        return e != nullptr && atoi(e) != 0;
    }();
    ggml_tensor * fa = cgraph->nodes[i];
    if (!on || fa->op != GGML_OP_FLASH_ATTN_EXT || fa->type != GGML_TYPE_F32 || fa->src[5] == nullptr) {
        return 0;
    }
    int idxs[16];
    ggml_op ops[16];
    int n = 0;
    idxs[n] = i;
    ops[n++] = fa->op;
    int u = -1;
    int m = -1;
    for (int j = i + 1; j < cgraph->n_nodes && j < i + 12 && m < 0; ++j) {
        ggml_tensor * t = cgraph->nodes[j];
        if (u < 0 && t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == GGML_UNARY_OP_SIGMOID) {
            u = j;
        } else if (u >= 0 && t->op == GGML_OP_MUL) {
            m = j;
        } else if (!ggml_cuda_is_view_or_noop(t)) {
            return 0;
        } else if (t->view_src != fa) {
            // a view of something else (the gate's view of the projection): nothing to compute, not in the subgraph
            continue;
        }
        idxs[n] = j;
        ops[n++] = t->op;
    }
    if (u < 0 || m < 0) {
        return 0;
    }
    ggml_tensor * sig = cgraph->nodes[u];
    ggml_tensor * mul = cgraph->nodes[m];
    ggml_tensor * att = mul->src[0] == sig ? mul->src[1] : mul->src[0];
    if ((mul->src[0] != sig && mul->src[1] != sig) || att->view_src != fa || att->view_offs != 0 ||
            !ggml_is_contiguous(att) || !ggml_are_same_shape(att, mul) || !ggml_are_same_shape(sig, mul) ||
            mul->type != GGML_TYPE_F32 || sig->type != GGML_TYPE_F32) {
        return 0;
    }
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n, ops, &m, 1)) {
        return 0;
    }
    if (!ggml_cuda_flash_attn_ext_qsa_union_gated(*cuda_ctx, fa, sig->src[0], mul)) {
        return 0;
    }
    return m - i;
}

// GGML_HIP_HC_POST_XN_ALIAS: see ggml_cuda_try_fuse_hc_norm_inject. Default off.
// GGML_HIP_MOE_GUFO_H16: the GLU at glu_idx may stay unwritten when its one reader is the next MUL_MAT_ID, a down
// that the weighted-sum fusion hands to moe-f16's gufo D16 route (the same checks that fusion makes)
static bool ggml_cuda_moe_gufo_h16_reader_ok(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int glu_idx) {
    const ggml_tensor * glu = cgraph->nodes[glu_idx];
    if ((glu->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, glu_idx) != 1) {
        return false;
    }
    int d = glu_idx + 1;
    while (d < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[d])) {
        ++d;
    }
    if (d + 1 >= cgraph->n_nodes) {
        return false;
    }
    ggml_tensor * down = cgraph->nodes[d];
    if (down->op != GGML_OP_MUL_MAT_ID || down->src[1] != glu || !ggml_cuda_moe_gufo_h16_down_ok(down)) {
        return false;
    }
    ggml_cuda_moe_weighted_reduction_match match;
    if (!ggml_cuda_match_moe_weighted_reduction(cgraph, d + 1, match) || match.experts != down || match.expert_scale != nullptr ||
            !ggml_cuda_moe_f16_reduce_ok(down, match.weights, match.dst, ggml_cuda_info().devices[cuda_ctx->device].cc)) {
        return false;
    }
    const int output_idx = d + match.node_count;
    return ggml_cuda_check_fusion_memory_ranges(cgraph, d, match.node_count + 1, &output_idx, 1);
}

static bool ggml_cuda_hc_post_xn_alias_on() {
    static const bool on = [] {
        const char * e = getenv("GGML_HIP_HC_POST_XN_ALIAS");
        return e != nullptr && atoi(e) != 0;
    }();
    return on;
}

static bool ggml_cuda_hc_norm_inject_on() {
    static const bool on = [] {
        const char * e = getenv("GGML_HIP_HC_NORM_INJECT");
        return e != nullptr && atoi(e) != 0;
    }();
    return on;
}

// [UNARY sigmoid -> SCALE -> DSV4_HC_POST ->] RMS_NORM -> MUL -> (views) -> MUL_MAT -> SCALE, the hyper-connection
// norm with the inject projection next to it (qwen4exp builds it there when GGML_HIP_HC_NORM_INJECT is set)
static int hc_ni_fail(int why, bool with_post) {
    static const bool dbg = getenv("GGML_HIP_HC_NORM_INJECT_DEBUG") != nullptr;
    static int counts[64] = {};
    if (dbg && why >= 4 && why < 64 && counts[why]++ < 3) {
        GGML_LOG_INFO("hc_norm_inject: no fuse, reason %d with_post %d\n", why, (int) with_post);
    }
    return 0;
}

// GGML_HIP_HC_XN_SKIP: xn (the norm's MUL output) may stay unwritten when, past the fused group, it is read only by
// one Q8_0 hc_down GEMM (N 128..1023, K >= 8192, which takes the f16 copy) and one gated HC_PRE right after its hc_up
// GEMM that the upmix takes. Anything else reading it keeps the write.
static bool hc_xn_readers_ok(const ggml_cgraph * cgraph, int last, const ggml_tensor * mul, int cc) {
    int n_down = 0, n_pre = 0;
    for (int j = last + 1; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * node = cgraph->nodes[j];
        for (int k = 0; k < GGML_MAX_SRC; ++k) {
            const ggml_tensor * src = node->src[k];
            if (src == nullptr || (src != mul && src->view_src != mul)) {
                continue;
            }
            if (ggml_cuda_is_view_or_noop(node) && node->view_src == mul) {
                continue;
            }
            if (node->op == GGML_OP_MUL_MAT && k == 1 && node->src[0]->type == GGML_TYPE_Q8_0 && node->src[0]->ne[1] >= 128 &&
                    node->src[0]->ne[1] < 1024 && node->src[0]->ne[0] >= 8192 && ggml_is_contiguous(src) && src->data == mul->data) {
                ++n_down;
                continue;
            }
            if (node->op == GGML_OP_DSV4_HC_PRE && k == 0 && (node->flags & GGML_TENSOR_FLAG_COMPUTE)) {
                const ggml_tensor * g  = node->src[1];
                const ggml_tensor * mm = g->view_src ? g->view_src : g;
                // the hc_pre_gemm matcher: hc_up is the last non-view node before the HC_PRE and has one use
                int q = j - 1;
                while (q > last && ggml_cuda_is_view_or_noop(cgraph->nodes[q])) {
                    --q;
                }
                if (mm->op == GGML_OP_MUL_MAT && cgraph->nodes[q] == mm && (g == mm || (g->view_offs == 0 && ggml_is_contiguous(g))) &&
                        ggml_node_has_n_uses(cgraph, q, 1) && !(mm->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                        ggml_cuda_hc_upmix_takes(mm, node, cc)) {
                    ++n_pre;
                    continue;
                }
            }
            return false;
        }
    }
    return n_down == 1 && n_pre == 1;
}

// a matched [UNARY sigmoid -> SCALE -> HC_POST ->] RMS_NORM -> MUL -> MUL_MAT -> SCALE group; under [hc-res] the
// attention-side UNARY -> SCALE -> HC_POST (dsig, dgsc, dpost) may stand in front, the residual of the post
struct hc_ni_group {
    int           idxs[10] = {};
    int           n_ops    = 0;
    ggml_tensor * dsig = nullptr, * dgsc = nullptr, * dpost = nullptr;
    ggml_tensor * sig  = nullptr, * gsc  = nullptr, * post  = nullptr;
    ggml_tensor * rms  = nullptr, * mul  = nullptr, * mm    = nullptr, * sc = nullptr;
    bool          xn_alias = false;

    int last() const { return idxs[n_ops - 1]; }
};

// t is read only by the group's norm (src 0) and by LLAMA_QWEN4EXP_HC_POST_HOLD's unread sources (a MUL past
// src 1, a SCALE past src 0); no view of it is read
static bool hc_res_held_only(const ggml_cgraph * cgraph, int t_idx, const ggml_tensor * reader) {
    const ggml_tensor * t = cgraph->nodes[t_idx];
    if (t->flags & GGML_TENSOR_FLAG_OUTPUT) {
        return false;
    }
    int left = ggml_node_get_use_count(cgraph, t_idx);
    for (int j = t_idx + 1; j < cgraph->n_nodes && left > 0; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        for (int k = 0; k < GGML_MAX_SRC; ++k) {
            if (n->src[k] != t) {
                continue;
            }
            --left;
            const bool held = (n->op == GGML_OP_MUL && k >= 2) || (n->op == GGML_OP_SCALE && k >= 1);
            if (!held && !(n == reader && k == (reader->op == GGML_OP_RMS_NORM ? 0 : 1))) {
                return false;
            }
        }
    }
    return left == 0;
}

// the group starting at i, structure and aliasing only; 0 or the reason it does not fuse (hc_ni_fail codes)
static int hc_ni_find(const ggml_cgraph * cgraph, int i, bool deferred, hc_ni_group & g) {
    const bool with_post = cgraph->nodes[i]->op == GGML_OP_UNARY;
    if (deferred && !with_post) {
        return 2;
    }
    static const ggml_op ops_def[10] = { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST, GGML_OP_UNARY, GGML_OP_SCALE,
                                         GGML_OP_DSV4_HC_POST, GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_MUL_MAT, GGML_OP_SCALE };
    const ggml_op * ops = deferred ? ops_def : with_post ? ops_def + 3 : ops_def + 6;
    const int n_ops = deferred ? 10 : with_post ? 7 : 4;
    if (ops[0] != cgraph->nodes[i]->op) {
        return 2;
    }
    int j = i;
    for (int k = 0; k < n_ops; ++k, ++j) {
        while (k > 0 && j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            ++j;
        }
        if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != ops[k]) {
            return 3;
        }
        g.idxs[k] = j;
    }
    g.n_ops = n_ops;
    const int d = deferred ? 3 : 0;          // the post's first op
    const int b = deferred ? 6 : with_post ? 3 : 0;
    if (deferred) {
        g.dsig  = cgraph->nodes[g.idxs[0]];
        g.dgsc  = cgraph->nodes[g.idxs[1]];
        g.dpost = cgraph->nodes[g.idxs[2]];
    }
    if (with_post) {
        g.sig  = cgraph->nodes[g.idxs[d + 0]];
        g.gsc  = cgraph->nodes[g.idxs[d + 1]];
        g.post = cgraph->nodes[g.idxs[d + 2]];
    }
    g.rms = cgraph->nodes[g.idxs[b + 0]];
    g.mul = cgraph->nodes[g.idxs[b + 1]];
    g.mm  = cgraph->nodes[g.idxs[b + 2]];
    g.sc  = cgraph->nodes[g.idxs[b + 3]];

    if (with_post) {
        if (ggml_get_unary_op(g.sig) != GGML_UNARY_OP_SIGMOID || g.gsc->src[0] != g.sig || g.post->src[2] != g.gsc ||
                ggml_get_op_params_f32(g.gsc, 1) != 0.0f || g.rms->src[0] != g.post) {
            return 4;
        }
    }
    if (deferred) {
        // the post's residual is the attention-side combine, read by nothing else
        if (ggml_get_unary_op(g.dsig) != GGML_UNARY_OP_SIGMOID || g.dgsc->src[0] != g.dsig || g.dpost->src[2] != g.dgsc ||
                ggml_get_op_params_f32(g.dgsc, 1) != 0.0f || g.post->src[1] != g.dpost ||
                !hc_res_held_only(cgraph, g.idxs[2], g.post)) {
            return 14;
        }
    }
    if (g.mul->src[0] != g.rms || g.mm->src[0]->type != GGML_TYPE_F32 || g.sc->src[0] != g.mm) {
        return 5;
    }
    // MUL_MAT reads a reshape of the MUL output
    const ggml_tensor * x1 = g.mm->src[1];
    if (x1 != g.mul && !(x1->view_src == g.mul && x1->view_offs == 0 && ggml_is_contiguous(x1) && ggml_is_contiguous(g.mul))) {
        return 6;
    }
    int outs[3]  = { g.idxs[d + 2], g.idxs[b + 1], g.idxs[b + 3] };
    const int n_outs = with_post ? 3 : 2;
    if (!with_post) {
        outs[0] = g.idxs[b + 1];
        outs[1] = g.idxs[b + 3];
    }
    if (!ggml_can_fuse_subgraph_ext(cgraph, g.idxs, n_ops, ops, outs, n_outs)) {
        return 7;
    }
    // inputs read while the outputs are written; the residual read is the deferred combine's
    const ggml_tensor * res_in = deferred ? g.dpost->src[1] : with_post ? g.post->src[1] : g.rms->src[0];
    const ggml_tensor * xa     = deferred ? g.dpost->src[0] : nullptr;
    const ggml_tensor * pa     = deferred ? g.dsig->src[0] : nullptr;
    auto overlaps = [](const ggml_tensor * out, const ggml_tensor * in) {
        return in != nullptr && ggml_cuda_tensors_overlap(out, in);
    };
    for (const ggml_tensor * out : { (const ggml_tensor *) g.mul, (const ggml_tensor *) g.sc }) {
        if (overlaps(out, res_in) || overlaps(out, g.mul->src[1]) || overlaps(out, g.mm->src[0]) ||
                (with_post && (overlaps(out, g.post->src[0]) || overlaps(out, g.sig->src[0]) || overlaps(out, g.post) ||
                               overlaps(out, xa) || overlaps(out, pa)))) {
            // GGML_HIP_HC_POST_XN_ALIAS: in a prompt the allocator puts xn over the dead block output; the post form
            // still fuses when the kernel leaves xn unwritten (HC_XN_SKIP), checked where that is decided
            if (out == g.mul && with_post && ggml_cuda_hc_post_xn_alias_on() && !overlaps(g.mul, res_in) &&
                    !overlaps(g.mul, g.mul->src[1]) && !overlaps(g.mul, g.mm->src[0])) {
                g.xn_alias = true;
                continue;
            }
            return out == g.mul ? 8 : 12;
        }
    }
    if (ggml_cuda_tensors_overlap(g.mul, g.sc)) {
        return 9;
    }
    if (with_post) {
        // the residual may be updated in place, anything else must not alias it; a deferred post writes away from
        // every input (its BF16 rows are not where the F32 rows of the same token are)
        const bool in_place = !deferred && g.post->data == res_in->data && g.post->nb[1] == res_in->nb[1] &&
                              g.post->nb[2] == res_in->nb[2];
        if ((!in_place && overlaps(g.post, res_in)) || overlaps(g.post, g.post->src[0]) || overlaps(g.post, g.sig->src[0]) ||
                overlaps(g.post, xa) || overlaps(g.post, pa)) {
            return 10;
        }
    }
    return 0;
}

// [hc-res] GGML_HIP_HC_RES_BF16: the residual t at t_idx may go out as BF16 when every reader is a fused combine that
// reads it as such (an attention-side post of a fused norm, or the deferred combine of a fused FFN-side post) or a
// HC_POST_HOLD source that is never read
static bool hc_res16_readers_ok(const ggml_cgraph * cgraph, int t_idx, int group_last) {
    const ggml_tensor * t = cgraph->nodes[t_idx];
    if (t->flags & GGML_TENSOR_FLAG_OUTPUT) {
        return false;
    }
    int left = ggml_node_get_use_count(cgraph, t_idx);
    int n_combines = 0;
    for (int j = t_idx + 1; j < cgraph->n_nodes && left > 0; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        for (int k = 0; k < GGML_MAX_SRC; ++k) {
            if (n->src[k] != t) {
                continue;
            }
            --left;
            // the writing group's own norm reads the F32 values in registers
            if (j <= group_last || (n->op == GGML_OP_MUL && k >= 2) || (n->op == GGML_OP_SCALE && k >= 1)) {
                continue;
            }
            if (n->op != GGML_OP_DSV4_HC_POST || k != 1 || n->src[2] == nullptr || n->src[2]->src[0] == nullptr) {
                return false;
            }
            // the group starts at the post's sigmoid, a few nodes back
            const ggml_tensor * sig = n->src[2]->src[0];
            int q = j - 1;
            while (q > t_idx && j - q < 8 && cgraph->nodes[q] != sig) {
                --q;
            }
            if (cgraph->nodes[q] != sig) {
                return false;
            }
            hc_ni_group g;
            // an aliased xn fuses only when the kernel leaves it unwritten, which is decided later: not counted
            if (hc_ni_find(cgraph, q, true, g) == 0 && g.dpost == n && !g.xn_alias &&
                    ggml_cuda_dsv4_hc_norm_inject_ok(g.post, g.gsc, g.rms, g.mul, g.mm, g.sc, g.dpost, g.dgsc)) {
                ++n_combines;
                continue;
            }
            g = {};
            if (hc_ni_find(cgraph, q, false, g) == 0 && g.post == n && !g.xn_alias &&
                    ggml_cuda_dsv4_hc_norm_inject_ok(g.post, g.gsc, g.rms, g.mul, g.mm, g.sc)) {
                // the deferred form is tried first at q, so this group must not be one
                hc_ni_group gd;
                if (hc_ni_find(cgraph, q, true, gd) != 0) {
                    ++n_combines;
                    continue;
                }
            }
            return false;
        }
    }
    // with no reader in the graph, whoever reads it afterwards reads F32
    return left == 0 && n_combines > 0;
}

static int ggml_cuda_try_fuse_hc_norm_inject(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (!ggml_cuda_hc_norm_inject_on()) {
        return 0;
    }
    const bool with_post = cgraph->nodes[i]->op == GGML_OP_UNARY;
    hc_ni_group g;
    bool deferred = false;
    if (with_post && ggml_cuda_hc_res_defer_on()) {
        deferred = hc_ni_find(cgraph, i, true, g) == 0;
        if (!deferred) {
            g = {};
        }
    }
    if (!deferred) {
        if (const int why = hc_ni_find(cgraph, i, false, g)) {
            if (why == 3) {
                static const bool dbg = getenv("GGML_HIP_HC_NORM_INJECT_DEBUG") != nullptr;
                static int n_dbg = 0;
                if (dbg && with_post && n_dbg++ < 4) {
                    std::string seq;
                    for (int q = i; q < std::min(cgraph->n_nodes, i + 10); ++q) {
                        seq += std::string(ggml_op_desc(cgraph->nodes[q])) + "(" + cgraph->nodes[q]->name + ") ";
                    }
                    GGML_LOG_INFO("hc_norm_inject: op mismatch: %s\n", seq.c_str());
                }
            }
            return hc_ni_fail(why, with_post);
        }
    }
    const bool skip_xn = ggml_cuda_hc_xn_skip_on() && !(g.mul->flags & GGML_TENSOR_FLAG_OUTPUT) &&
        hc_xn_readers_ok(cgraph, g.last(), g.mul, ggml_cuda_info().devices[cuda_ctx->device].cc);
    if (g.xn_alias && !skip_xn) {
        return hc_ni_fail(13, with_post);
    }
    // [hc-res] the attention-side residual is left unwritten when only the norm reads it; the FFN-side one goes out
    // as BF16 when only fused combines read it
    ggml_cuda_hc_res_opts ro;
    if (with_post && ggml_cuda_hc_res_defer_on()) {
        const int post_idx = g.idxs[deferred ? 5 : 2];
        ro.def_post           = g.dpost;
        ro.def_gate_scale_out = g.dgsc;
        ro.res_unread         = !deferred && hc_res_held_only(cgraph, post_idx, g.rms);
        ro.res16              = deferred && ggml_cuda_hc_res_bf16_on() && g.post->ne[2] >= 64 &&
                                hc_res16_readers_ok(cgraph, post_idx, g.last());
    }
    if (!ggml_cuda_op_dsv4_hc_norm_inject(*cuda_ctx, g.post, g.gsc, g.rms, g.mul, g.mm, g.sc, skip_xn, g.xn_alias, ro)) {
        return hc_ni_fail(11, with_post);
    }
    if (with_post && g.mul->ne[2] >= 64) {
        static bool said = false;
        if (!said) {
            said = true;
            fprintf(stderr, "hc_norm_inject: HC_POST fused into the norm, %d tokens\n", (int) g.mul->ne[2]);
        }
    }
    {
        static const bool dbg = getenv("GGML_HIP_HC_NORM_INJECT_DEBUG") != nullptr;
        static int n_ok[2] = {};
        if (dbg && n_ok[with_post]++ < 2) {
            GGML_LOG_INFO("hc_norm_inject: fused, with_post %d, deferred %d, T %d\n", (int) with_post, (int) deferred,
                          (int) g.mul->ne[2]);
        }
    }
    return g.last() - i;
}

// MUL_MAT(hc_up) -> (views) -> DSV4_HC_PRE gated over its output: one GEMM with the stream mean as epilogue
static int hc_pg_fail(int why, const ggml_cgraph * cgraph, int i) {
    static const bool dbg = getenv("GGML_HIP_HC_PRE_GEMM_DEBUG") != nullptr;
    static int counts[16] = {};
    if (dbg && why < 16 && counts[why]++ < 3) {
        std::string seq;
        for (int q = i; q < std::min(cgraph->n_nodes, i + 6); ++q) {
            seq += std::string(ggml_op_desc(cgraph->nodes[q])) + "(" + cgraph->nodes[q]->name + ") ";
        }
        GGML_LOG_INFO("hc_pre_gemm: no fuse, reason %d: %s\n", why, seq.c_str());
    }
    return 0;
}

static int ggml_cuda_try_fuse_hc_pre_gemm(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    ggml_tensor * mm = cgraph->nodes[i];
    if (mm->op != GGML_OP_MUL_MAT || mm->src[0]->type != GGML_TYPE_Q8_0) {
        return 0;
    }
    const bool is_hc_up = mm->src[0]->ne[0] == 320 && strncmp(mm->name, "hc_gate", 7) == 0;
    int j = i + 1;
    while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
        ++j;
    }
    if (j >= cgraph->n_nodes) {
        return is_hc_up ? hc_pg_fail(1, cgraph, i) : 0;
    }
    ggml_tensor * pre = cgraph->nodes[j];
    if (pre->op != GGML_OP_DSV4_HC_PRE || ggml_get_op_params_i32(pre, 1) == 0 || !(pre->flags & GGML_TENSOR_FLAG_COMPUTE)) {
        return is_hc_up ? hc_pg_fail(2, cgraph, i) : 0;
    }
    const ggml_tensor * g = pre->src[1];
    if (!(g == mm || (g->view_src == mm && g->view_offs == 0 && ggml_is_contiguous(g)))) {
        return is_hc_up ? hc_pg_fail(3, cgraph, i) : 0;
    }
    if (!ggml_node_has_n_uses(cgraph, i, 1) || (mm->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return is_hc_up ? hc_pg_fail(4, cgraph, i) : 0;
    }
    for (int q = i + 1; q < j; ++q) {
        if (cgraph->nodes[q] == g && (ggml_node_get_use_count(cgraph, q) != 1 || (g->flags & GGML_TENSOR_FLAG_OUTPUT))) {
            return is_hc_up ? hc_pg_fail(5, cgraph, i) : 0;
        }
    }
    // lo is converted to f16 before the GEMM, so the output may reuse its buffer; xn is read in the epilogue
    // unless HC_XN_SKIP left it unwritten (then the residual is read instead)
    if (ggml_cuda_tensors_overlap(pre, pre->src[0]) && ggml_cuda_hc_xn_find(*cuda_ctx, pre->src[0]->data) == nullptr) {
        return is_hc_up ? hc_pg_fail(6, cgraph, i) : 0;
    }
    if (!ggml_cuda_mul_mat_hc_pre_gemm(*cuda_ctx, mm, pre)) {
        return is_hc_up ? hc_pg_fail(7, cgraph, i) : 0;
    }
    return j - i;
}

// [gdn-inproj-conv] MUL_MAT, its reshapes, the state-form SSM_CONV over them and the SILU (GGML_HIP_GDN_INPROJ_CONV).
// The qwen4exp builder puts the conv's past and cells into the graph first, so only no-op nodes sit in between.
static int ggml_cuda_try_fuse_inproj_conv(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (ggml_cuda_gdn_inproj_conv_mode() == 0 || cgraph->nodes[i]->op != GGML_OP_MUL_MAT) {
        return 0;
    }
    const ggml_tensor * mm = cgraph->nodes[i];
    int k = i + 1;
    while (k < cgraph->n_nodes && k < i + 16 && ggml_op_is_empty(cgraph->nodes[k]->op)) {
        ++k;
    }
    if (k + 1 >= cgraph->n_nodes || cgraph->nodes[k]->op != GGML_OP_SSM_CONV || cgraph->nodes[k]->src[2] == nullptr) {
        return 0;
    }
    ggml_tensor * conv = cgraph->nodes[k];
    ggml_tensor * silu = cgraph->nodes[k + 1];
    if (silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || silu->src[0] != conv) {
        ggml_cuda_gdn_inproj_conv_decline("no silu right after the conv");
        return 0;
    }
    // the view chain from the conv's x back to the matmul, all of it between the two
    int     idxs[20];
    ggml_op ops[20];
    int     n = 0;
    idxs[n] = i;
    ops[n++] = GGML_OP_MUL_MAT;
    for (int j = i + 1; j < k; ++j) {
        const ggml_tensor * v = cgraph->nodes[j];
        for (const ggml_tensor * t = conv->src[0]; t != nullptr && t != mm; t = t->view_src) {
            if (t == v) {
                idxs[n] = j;
                ops[n++] = v->op;
                break;
            }
        }
    }
    const ggml_tensor * root = conv->src[0];
    while (root->view_src != nullptr && root != mm) {
        root = root->view_src;
    }
    if (root != mm) {
        return 0;
    }
    idxs[n] = k;
    ops[n++] = GGML_OP_SSM_CONV;
    idxs[n] = k + 1;
    ops[n++] = GGML_OP_UNARY;
    const int outs[1] = { k + 1 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n, ops, outs, 1)) {
        ggml_cuda_gdn_inproj_conv_decline("the matmul or the conv has another reader");
        return 0;
    }
    if (ggml_cuda_tensors_overlap(silu, mm)) {
        ggml_cuda_gdn_inproj_conv_decline("the silu output overlaps the matmul");
        return 0;
    }
    for (int j = i + 1; j <= k + 1; ++j) {
        if (ggml_cuda_internal_async_reads(*cuda_ctx, cgraph->nodes[j])) {
            ggml_cuda_gdn_inproj_conv_decline("a fused node reads an async fill");
            return 0;
        }
    }
    // the unfused conv would join a pending cache kernel over its state here
    ggml_cuda_internal_async_join(*cuda_ctx, conv);
    if (!ggml_cuda_mul_mat_dense_conv(*cuda_ctx, mm, conv, silu)) {
        return 0;
    }
    static bool logged = false;
    if (!logged) {
        logged = true;
        GGML_LOG_INFO("[gdn-inproj-conv] fused %s .. %s (%d nodes, n_t %lld)\n", mm->name, silu->name, k + 2 - i,
                (long long) conv->src[0]->ne[1]);
    }
    return k + 1 - i;
}

// NVIDIA Volta+ only and not cc 12.1, as device or device code (no decode gain there); GGML_HIP_MMVQ_GROUP=1
// also allows RDNA4, whose MMVQ decode is launch and ramp bound at the small widths the groups batch
// GGML_CUDA_DISABLE_MMVQ_GROUP=1 turns the groups and their reorder off
static bool ggml_cuda_mul_mat_vec_q_group_supported(const int cc) {
    static const bool disabled = getenv("GGML_CUDA_DISABLE_MMVQ_GROUP") != nullptr;
    static const bool hip_group = getenv("GGML_HIP_MMVQ_GROUP") != nullptr && atoi(getenv("GGML_HIP_MMVQ_GROUP")) != 0;
    if (disabled) {
        return false;
    }
    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
        return hip_group;
    }
    return GGML_CUDA_CC_IS_NVIDIA(cc) && cc != GGML_CUDA_CC_GB10 && ggml_cuda_highest_compiled_arch(cc) != GGML_CUDA_CC_GB10 &&
        ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_VOLTA;
}

// a MUL_MAT that an MMVQ group may take, by checks that do not depend on the batch size or GGML_TENSOR_FLAG_COMPUTE
static bool ggml_cuda_mul_mat_vec_q_group_candidate(const ggml_tensor * node) {
    if (node->op != GGML_OP_MUL_MAT || node->type != GGML_TYPE_F32 || node->src[1]->type != GGML_TYPE_F32) {
        return false;
    }
    for (int s = 2; s < GGML_MAX_SRC; ++s) {
        if (node->src[s]) {
            return false;
        }
    }
    const ggml_tensor * src0 = node->src[0];
    // a view gets its buffer at allocation, so take the buffer of the tensor it views
    const ggml_backend_buffer_t buf = (src0->view_src ? src0->view_src : src0)->buffer;
    return ggml_cuda_mul_mat_vec_q_group_supports_type(src0->type) && ggml_is_matrix(src0) && buf &&
        ggml_backend_buffer_get_usage(buf) != GGML_BACKEND_BUFFER_USAGE_COMPUTE;
}

// whether an ADD or GLU in the next two nodes reads node i, a superset of the bias and gate/up fusions of ggml_cuda_try_fuse
static bool ggml_cuda_mul_mat_fused_with_next(const ggml_cgraph * cgraph, int i) {
    for (int k = i + 1; k < std::min(i + 3, cgraph->n_nodes); ++k) {
        const ggml_tensor * next = cgraph->nodes[k];
        if (next->op != GGML_OP_ADD && next->op != GGML_OP_GLU) {
            continue;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (next->src[s] == cgraph->nodes[i]) {
                return true;
            }
        }
    }
    return false;
}

// whether node j can run before nodes [first, j): it reads none of them and none of them may write memory that it reads
static bool ggml_cuda_can_move_before(const ggml_cgraph * cgraph, int first, int j) {
    const ggml_tensor * node = cgraph->nodes[j];
    for (int k = first; k < j; ++k) {
        const ggml_tensor * t = cgraph->nodes[k];
        // these ops can write srcs that their result does not view (e.g. ggml_internal_cache_fill writes src[1], OPT_STEP_ADAMW writes m and v)
        if (t->op == GGML_OP_CUSTOM || t->op == GGML_OP_OPT_STEP_ADAMW) {
            return false;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = node->src[s];
            if (src && (t == src || (!ggml_op_is_empty(t->op) && t->view_src && t->view_src == (src->view_src ? src->view_src : src)))) {
                return false;
            }
        }
    }
    return true;
}

// whether node is a MUL_MAT on src1 that ggml_cuda_mul_mat runs with MMVQ, in the form the group takes (the caller checks that src1 is contiguous and 2D)
static bool ggml_cuda_mul_mat_vec_q_groupable(const ggml_tensor * node, const ggml_tensor * src1, const int cc) {
    if (node->src[1] != src1 || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || ggml_is_empty(node) ||
            !ggml_cuda_mul_mat_vec_q_group_candidate(node)) {
        return false;
    }
    const ggml_tensor * src0 = node->src[0];
    // the shape checks matter for graphs not built by ggml_mul_mat (ggml-rpc); the row bound keeps a launch's summed row blocks and the kernel's int row indices within INT32_MAX
    if (!ggml_is_contiguous(node) || src0->nb[0] != ggml_type_size(src0->type) || src0->ne[0] != src1->ne[0] ||
            node->ne[0] != src0->ne[1] || node->ne[1] != src1->ne[1] || node->ne[0] > INT32_MAX / MMVQ_MAX_GROUP_SIZE) {
        return false;
    }
    // a MUL_MAT that alone takes the MMVQ split-K path keeps it
    if (ggml_cuda_mul_mat_vec_q_group_keeps_split_k(node, ggml_cuda_get_device())) {
        return false;
    }
    // the order of ggml_cuda_mul_mat for a quantized weight: few-row MMQ, then MMVQ
    return ggml_cuda_should_use_mmvq(src0->type, cc, src1->ne[1]) && !ggml_cuda_should_use_mmq_few(src0, src1, nullptr, node, cc);
}

// consecutive MUL_MATs on one src1 in the MMVQ path: src1 is quantized once, the MUL_MATs of each weight type run in one launch
static int ggml_cuda_try_fuse_mul_mat_vec_q_group(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;

    ggml_tensor * const * nodes = cgraph->nodes + i;
    const ggml_tensor *   src1  = nodes[0]->src[1];
    // no group with concurrent events: their nodes run on other streams
    if (!ggml_cuda_mul_mat_vec_q_group_supported(cc) || !cuda_ctx->stream_context().concurrent_events.empty() ||
            !ggml_is_contiguous(src1) || src1->ne[1] > MMVQ_MAX_GROUP_BATCH_SIZE || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return 0;
    }

    int n = 0;
    while (n < MMVQ_MAX_GROUP_SIZE && i + n < cgraph->n_nodes && ggml_cuda_mul_mat_vec_q_groupable(nodes[n], src1, cc)) {
        ++n;
    }
    // the last members stay out when a bias or gate/up + GLU fusion after the group reads them
    while (n > 0 && ggml_cuda_mul_mat_fused_with_next(cgraph, i + n - 1)) {
        --n;
    }
    if (n < 2) {
        return 0;
    }

    int out_nodes[MMVQ_MAX_GROUP_SIZE];
    for (int k = 0; k < n; ++k) {
        out_nodes[k] = i + k;
    }
    // src0 can share memory with a member's output on an RPC server (no buffer is marked COMPUTE there); src1 is read only as q8_1 rows
    if (!ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, out_nodes, n, src1, /*check_inputs =*/ true)) {
        return 0;
    }

    ggml_cuda_mul_mat_vec_q_group(*cuda_ctx, nodes, n);
    return n - 1;
}

// try and fuse nodes and return the number of nodes to skip
int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    // GGML_HIP_MOE_SUM_IN_POST: the deferred sum is read only by the fused HC post + norm; any other reader gets it
    // materialized first
    if (const ggml_cuda_moe_sum_pending * pd = ggml_cuda_moe_sum_pending_get(*cuda_ctx)) {
        bool reads = false;
        for (int j = i; j < std::min(cgraph->n_nodes, i + 4) && !reads; ++j) {
            for (int k = 0; k < GGML_MAX_SRC; ++k) {
                const ggml_tensor * src = cgraph->nodes[j]->src[k];
                reads = reads || (src != nullptr && (src->data == pd->key || (src->view_src && src->view_src->data == pd->key)));
            }
        }
        if (reads) {
            if (int n = ggml_cuda_try_fuse_hc_norm_inject(cuda_ctx, cgraph, i)) {
                if (ggml_cuda_moe_sum_pending_get(*cuda_ctx) == nullptr) {
                    return n;
                }
                GGML_ABORT("moe sum in post: the fused HC post ran without the deferred sum");
            }
            ggml_cuda_moe_sum_materialize(*cuda_ctx);
        }
    }
    // MUL_MAT(up), MUL_MAT(gate), GLU(swiglu): the shared expert's projections as one GEMM (GGML_HIP_DENSE_GU)
    if (i + 2 < cgraph->n_nodes && cgraph->nodes[i]->op == GGML_OP_MUL_MAT && cgraph->nodes[i + 1]->op == GGML_OP_MUL_MAT &&
            cgraph->nodes[i + 2]->op == GGML_OP_GLU) {
        ggml_tensor * glu = cgraph->nodes[i + 2];
        const ggml_op ops[3] = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU };
        int idxs[3] = { i, i + 1, i + 2 };
        int outs[1] = { i + 2 };
        if ((glu->src[0] == cgraph->nodes[i] || glu->src[0] == cgraph->nodes[i + 1]) &&
                ggml_can_fuse_subgraph_ext(cgraph, idxs, 3, ops, outs, 1) &&
                !ggml_cuda_tensors_overlap(glu, cgraph->nodes[i]->src[0]) && !ggml_cuda_tensors_overlap(glu, cgraph->nodes[i + 1]->src[0]) &&
                ggml_cuda_mul_mat_dense_gu(*cuda_ctx, glu->src[0], glu->src[1], glu)) {
            return 2;
        }
    }
    if (int n = ggml_cuda_try_fuse_inproj_conv(cuda_ctx, cgraph, i)) {
        return n;
    }
    if (int n = ggml_cuda_try_fuse_inkling2(cuda_ctx, cgraph, i)) {
        return n;
    }

    if (int n = ggml_cuda_try_fuse_hc_dec(cuda_ctx, cgraph, i)) {
        return n;
    }

    if (int n = ggml_cuda_try_fuse_shexp_tail(cuda_ctx, cgraph, i)) {
        return n;
    }

    if (int n = ggml_cuda_try_fuse_qsa_union_gate(cuda_ctx, cgraph, i)) {
        return n;
    }
    if (int n = ggml_cuda_try_fuse_norm_gate(cuda_ctx, cgraph, i)) {
        return n;
    }
    if (int n = ggml_cuda_try_fuse_route(cuda_ctx, cgraph, i)) {
        return n;
    }

    if (int n = ggml_cuda_try_fuse_indexer_gather(cuda_ctx, cgraph, i)) {
        return n;
    }
    if (int n = ggml_cuda_try_fuse_qsa_sel(cuda_ctx, cgraph, i)) {
        return n;
    }

    if (int n = ggml_cuda_try_fuse_hc_norm_inject(cuda_ctx, cgraph, i)) {
        return n;
    }

    if (int n = ggml_cuda_try_fuse_hc_pre_gemm(cuda_ctx, cgraph, i)) {
        return n;
    }

    {
        ggml_cuda_slice_mean_match match;
        if (ggml_cuda_match_slice_mean(cgraph, i, match)) {
            ggml_cuda_op_slice_mean(*cuda_ctx, match.a, match.b, match.sigmoid_b, match.n_inner, match.n_slice, match.n_tokens, match.dst);
            return match.node_count - 1;
        }
    }

    ggml_tensor * node = cgraph->nodes[i];

    if (node->op == GGML_OP_GET_ROWS) {
        if (ggml_cuda_gdn_dec8_enabled()) {
            if (int n = ggml_cuda_try_fuse_gdn_dec8(cuda_ctx, cgraph, i)) {
                return n;
            }
        }
        if (int n = ggml_cuda_try_fuse_ssm_conv_hist(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    int qsa_pad_views = 0;
    if (node->op == GGML_OP_PAD && qsa_pad_skip_match(cgraph, i, &qsa_pad_views) > 0) {
        for (int v = 1; v <= qsa_pad_views; ++v) {
            ggml_cuda_qsa_pad_skip_repoint(cgraph->nodes[i + v], node);
        }
        static bool said = false;
        if (!said) {
            said = true;
            GGML_LOG_INFO("%s: GGML_HIP_QSA_PAD_SKIP, the attention reads %s in place of its unpadded copy\n", __func__,
                          node->src[0]->name);
        }
        return 1;
    }

    if (node->op == GGML_OP_CONCAT || ggml_cuda_is_cast(node)) {
        if (int n = ggml_cuda_try_fuse_ssm_conv_state(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    if (node->op == GGML_OP_RMS_NORM) {
        if (ggml_cuda_gdn_dec8_enabled()) {
            if (int n = ggml_cuda_try_fuse_gdn_dec8(cuda_ctx, cgraph, i)) {
                return n;
            }
        }
        if (int n = ggml_cuda_try_fuse_gdn_prologue(cuda_ctx, cgraph, i)) {
            return n;
        }
        if (int n = ggml_cuda_try_fuse_gdn_tail(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    if (node->op == GGML_OP_SCALE) {
        if (int n = ggml_cuda_try_fuse_scale_view_silu(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    // a scaled matmul only takes part in the gate/up/GLU fusion, which passes its weight scale on
    const bool scaled_mm = (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) && ggml_get_src_scale(node, 0);

    if (node->op == GGML_OP_MUL_MAT_ID && cuda_ctx->stream_context().concurrent_events.empty() &&
            ggml_cuda_match_shared_expert(cgraph, i, i + 3) &&
            ggml_cuda_should_fuse_mul_mat_vec_q(cgraph->nodes[i + 2]->src[1])) {
        const int outputs[] = { i + 2, i + 5 };
        if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, 6, outputs, 2)) {
            ggml_tensor * routed = cgraph->nodes[i + 2];
            ggml_tensor * shared = cgraph->nodes[i + 5];
            const ggml_tensor * up = routed->src[1];
            ggml_cuda_mm_fusion_args_host fusion{};
            fusion.gate = routed->src[0]->src[0];
            fusion.glu_op = ggml_get_glu_op(routed);
            fusion.glu_limit = ggml_get_op_params_f32(routed, 3);
            fusion.shared_up = shared->src[1]->src[0];
            fusion.shared_gate = shared->src[0]->src[0];
            fusion.shared_dst = shared;
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, up->src[0], up->src[1], up->src[2], routed, &fusion);
            return 5;
        }
    }

    // Strata's fused MoE FFN phase (GGML_HIP_STRATA_MOE_FUSED=1): gate and up as one int8 GEMM whose
    // epilogue writes SwiGLU as the H record, then the down reading that record - so the gate, the up
    // and the GLU are not computed at all.  That is what ggml_can_fuse_subgraph_ext is for here: it
    // says each of the three intermediates has no use outside these four nodes and is not a graph
    // output.  Four nodes, so three are skipped and the down's own write is the chain's only output.
    //
    // A chain that is declined here is silent - the graph just runs unfused - so the reasons are
    // printed under GGML_HIP_STRATA_MOE_DEBUG, once per reason: the person who set the flag and does
    // not see the dispatch line needs the rule that said no, not a mystery.
    if (node->op == GGML_OP_MUL_MAT_ID) {
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        if (!ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU, GGML_OP_MUL_MAT_ID },
                                    { i + 3 })) {
            strata_moe_fused_no(node, "the four nodes are not adjacent and dead", cc);
        } else {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * down = cgraph->nodes[i + 3];

            // build_moe_ffn emits the up first, so the graph order is not the GLU's src order: the two
            // MUL_MAT_IDs only have to be the GLU's sources, and the roles come from the GLU itself.
            const bool sources = (glu->src[0] == cgraph->nodes[i] || glu->src[0] == cgraph->nodes[i + 1]) &&
                                 (glu->src[1] == cgraph->nodes[i] || glu->src[1] == cgraph->nodes[i + 1]) &&
                                 down->src[1] == glu;

            const char * why = nullptr;
            if (!sources) {
                strata_moe_fused_no(down, "the GLU's sources are not the two MUL_MAT_IDs", cc);
            } else if (!ggml_cuda_strata_moe_fused_ok(down, cc, &why)) {
                strata_moe_fused_no(down, why != nullptr ? why : "the chain does not match the port", cc);
            } else {
                int out_nodes[] = { i + 3 };
                if (!ggml_cuda_check_fusion_memory_ranges(cgraph, i, 4, out_nodes, 1)) {
                    strata_moe_fused_no(down, "the down's write overlaps a live source", cc);
                } else {
                    ggml_cuda_mul_mat_id_strata_fused(*cuda_ctx, down);
                    return 3;
                }
            }
        }
    }

    if (node->op == GGML_OP_MUL_MAT_ID && i + 1 < cgraph->n_nodes) {
        ggml_cuda_moe_weighted_reduction_match match;
        if (ggml_cuda_match_moe_weighted_reduction(cgraph, i + 1, match) && match.experts == node &&
                match.expert_scale == nullptr &&
                ggml_cuda_moe_f16_reduce_ok(node, match.weights, match.dst, ggml_cuda_info().devices[cuda_ctx->device].cc)) {
            moe_shexp_add_match sa;
            if (moe_shexp_add_find(cgraph, i, match, sa)) {
                const int out_idx = i + match.node_count + 2;
                const bool sa_ranges_ok = ggml_cuda_check_fusion_memory_ranges(cgraph, i, match.node_count + 3, &out_idx, 1, sa.shx);
                // GGML_HIP_MOE_SHEXP_ADD_DEBUG=1: how often the matched chain fuses and how often the range check
                // declines it, every 256 matches
                static const bool sa_debug = getenv("GGML_HIP_MOE_SHEXP_ADD_DEBUG") != nullptr;
                if (sa_debug) {
                    static long n_match = 0, n_declined = 0;
                    n_match++;
                    n_declined += !sa_ranges_ok;
                    if (n_match % 256 == 0) {
                        fprintf(stderr, "moe shexp add: %ld matched, %ld declined by the range check (last: %lld tokens)\n",
                                      n_match, n_declined, (long long) sa.add->ne[1]);
                    }
                }
                if (sa_ranges_ok) {
                    bool defer = ggml_cuda_moe_sum_in_post_on() && sa.add->ne[1] >= 64 &&
                                 moe_sum_post_find(cgraph, out_idx, sa.add) > 0;
                    if (defer) {
                        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
                        CUDA_CHECK(cudaStreamIsCapturing(cuda_ctx->stream(), &status));
                        defer = status == cudaStreamCaptureStatusNone;
                    }
                    if (defer) {
                        ggml_cuda_moe_f16_reduce_shexp_defer(*cuda_ctx, node, match.weights, sa.shx, sa.sig, sa.add);
                    } else {
                        ggml_cuda_moe_f16_reduce_shexp(*cuda_ctx, node, match.weights, sa.shx, sa.sig, sa.add);
                    }
                    return match.node_count + 2;
                }
            }
            const int output_idx = i + match.node_count;
            if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, match.node_count + 1, &output_idx, 1)) {
                ggml_cuda_moe_f16_reduce(*cuda_ctx, node, match.weights, match.dst);
                return match.node_count;
            }
        }
    }

    if (node->op == GGML_OP_MUL) {
        ggml_cuda_moe_weighted_reduction_match match;
        if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
            const int output_idx = i + match.node_count - 1;
            if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, match.node_count, &output_idx, 1)) {
                ggml_cuda_op_moe_weighted_reduction(
                    *cuda_ctx, match.experts, match.expert_scale, match.weights, match.dst);
                return match.node_count - 1;
            }
        }
    }

    // gated_delta_net -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_GATED_DELTA_NET) {
        ggml_cuda_gated_delta_net_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_gdn_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused gated_delta_net snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_gated_delta_net_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    // ssm_scan -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_SSM_SCAN) {
        ggml_cuda_ssm_scan_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_ssm_scan_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused ssm_scan snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_ssm_scan_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    //topk-moe
    if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
            cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
        ggml_cuda_topk_moe_args args;
        const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
        std::vector<ggml_op>    ops;
        ops.reserve(13);  // max ops; avoids gcc -Wstringop-overflow false positive

        if (can_fuse) {
            const ggml_tensor * logits  = node->src[0];
            ggml_tensor *       weights = nullptr;
            ggml_tensor *       ids     = nullptr;
            const ggml_tensor * bias    = nullptr;
            const ggml_tensor * denom   = nullptr;
            const ggml_tensor * scale   = nullptr;

            // one block reads all logits before it writes, so logits may alias the out nodes
            const ggml_tensor * logits_may_alias = ggml_nrows(node) <= TOPK_MOE_ROWS_PER_BLOCK ? logits : nullptr;

            if (!args.delayed_softmax) {
                int out_nodes[2];  // nodes which can't be elided

                if (args.sigmoid) {
                    ops.insert(ops.end(), { GGML_OP_UNARY });
                } else if (args.sqrt_softplus) {
                    ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                } else {
                    ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                }
                ops.push_back(GGML_OP_RESHAPE);
                if (args.prob_bias) {
                    ops.push_back(GGML_OP_ADD);
                    bias = cgraph->nodes[i + ops.size() - 1]->src[1];
                }
                if (args.n_groups > 0) {
                    for (const auto & p : topk_moe_group_pattern) {
                        ops.push_back(p.op);
                    }
                }
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                out_nodes[0] = i + ops.size() - 2;
                ids = cgraph->nodes[out_nodes[0]];

                if (args.norm) {
                    ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, args.norm_bias ? GGML_OP_SCALE : GGML_OP_CLAMP,
                                            GGML_OP_DIV, GGML_OP_RESHAPE });
                    denom = cgraph->nodes[i + ops.size() - 3];
                }
                if (args.scale) {
                    ops.insert(ops.end(), { GGML_OP_SCALE });
                    scale = cgraph->nodes[i + ops.size() - 1];
                }

                weights      = cgraph->nodes[i + ops.size() - 1];
                out_nodes[1] = i + ops.size() - 1;

                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(node, logits, weights, ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, logits_may_alias)) {
                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, denom, scale, bias, args);
                    return ops.size() - 1;
                }
            } else if (!args.norm && !args.prob_bias) {
                //special case gpt-oss, no norm, no bias.
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
                                        GGML_OP_SOFT_MAX, GGML_OP_RESHAPE });
                weights                     = cgraph->nodes[i + 5];
                ids                         = cgraph->nodes[i + 1];
                const ggml_tensor * softmax = cgraph->nodes[i + 4];

                int out_nodes[2] = { i + 1, i + 5 };
                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(softmax, logits, weights, ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, logits_may_alias)) {
                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, denom, scale, bias, args);
                    return ops.size() - 1;
                }
            }
        }
    }

    //RoPE + view + set-rows
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_tensor * rope     = cgraph->nodes[i];
        ggml_tensor * set_rows = cgraph->nodes[i + 2];

        ggml_cuda_op_rope_fused(*cuda_ctx, rope, set_rows);
        return 2;
    }

    // RoPE + cast
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ROPE, GGML_OP_CPY }, {})) {
        ggml_cuda_op_rope_fused(*cuda_ctx, cgraph->nodes[i], cgraph->nodes[i + 1]);
        return 1;
    }

    // Snake activation: y = x + sin(a*x)^2 * inv_b
    // Naive 5-op decomposition emitted by frontends: mul -> sin -> sqr -> mul -> add
    if (ggml_can_fuse_subgraph(cgraph, i,
            { GGML_OP_MUL, GGML_OP_SIN, GGML_OP_SQR, GGML_OP_MUL, GGML_OP_ADD },
            { i + 4 })) {
        const ggml_tensor * mul0 = cgraph->nodes[i];
        const ggml_tensor * sqr  = cgraph->nodes[i + 2];
        const ggml_tensor * mul1 = cgraph->nodes[i + 3];
        ggml_tensor *       add  = cgraph->nodes[i + 4];

        // x carries the full activation shape, a is the broadcast operand
        const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
        const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];

        // mul1 reads sqr and inv_b in either operand order
        const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

        // closure check: the trailing add must read the same x as the leading mul
        const ggml_tensor * x_in_add = (add->src[0] == mul1) ? add->src[1] : add->src[0];

        // Kernel iterates over total = T * C, so x and add must be 2D and
        // a / inv_b must collapse to [1, C, 1, 1]. Higher dims are not handled.
        const bool dim_ok   = (x->ne[2]   == 1 && x->ne[3]   == 1) &&
                              (add->ne[2] == 1 && add->ne[3] == 1) &&
                              (a->ne[2]   == 1 && a->ne[3]   == 1);
        const bool shape_ok = ggml_are_same_shape(a, inv_b) && a->ne[0] == 1 && a->ne[1] == x->ne[1];

        // x is in the supported whitelist and every chain intermediate shares
        // x's type. launch_snake reads a and inv_b as const float *, so they
        // stay F32.
        const ggml_tensor * sin1 = cgraph->nodes[i + 1];
        const bool types_ok = (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_BF16) &&
                              (a->type    == GGML_TYPE_F32) && (inv_b->type == GGML_TYPE_F32) &&
                              (mul0->type == x->type) && (sin1->type  == x->type) &&
                              (sqr->type  == x->type) && (mul1->type  == x->type) &&
                              (add->type  == x->type);

        // kernel reads x[idx] and a[c] / inv_b[c] linearly, so every operand is contiguous
        const bool contig_ok = ggml_is_contiguous(x) && ggml_is_contiguous(add) &&
                               ggml_is_contiguous(a) && ggml_is_contiguous(inv_b);

        if (types_ok && shape_ok && dim_ok && contig_ok && x_in_add == x) {
            ggml_cuda_op_snake_fused(*cuda_ctx, x, a, inv_b, add);
            return 4;
        }
    }

    // multi-(add or mul)
    if (node->op == GGML_OP_ADD || node->op == GGML_OP_MUL) {
        int     n_fuse = 0;
        ggml_op ops[8];
        std::fill(ops, ops + 8, node->op);

        for (; n_fuse <= 6; ++n_fuse) {
            if (!ggml_can_fuse(cgraph, i + n_fuse, ops + n_fuse, 2)) {
                break;
            }
            if (cgraph->nodes[i + n_fuse] != cgraph->nodes[i + n_fuse + 1]->src[0]) {
                break;
            }
            if (!ggml_are_same_layout(cgraph->nodes[i + n_fuse]->src[1], cgraph->nodes[i + n_fuse + 1]->src[1])) {
                break;
            }
        }

        n_fuse++;

        if (n_fuse > 1) {
            ggml_tensor fused_node;
            memcpy(&fused_node, node, sizeof(ggml_tensor));
            for (int j = 0; j < n_fuse - 1; ++j) {
                fused_node.src[j + 2] = cgraph->nodes[i + j + 1]->src[1];
            }
            fused_node.data = cgraph->nodes[i + n_fuse - 1]->data;
            if (node->op == GGML_OP_ADD) {
                ggml_cuda_op_fused_add(*cuda_ctx, &fused_node, n_fuse);
            } else {
                ggml_cuda_op_fused_mul(*cuda_ctx, &fused_node, n_fuse);
            }
            return n_fuse - 1;
        }
    }

    bool fused_mul_mat_vec = false;
    int  fused_node_count  = 0;

    // the fused kernels read an F32 bias, a BF16 MUL_MAT result may be added to a tensor of another type
    auto get_bias_tensor = [](const ggml_tensor * bias_node, const ggml_tensor * mul_node, ggml_op op_bias) -> const ggml_tensor * {
        const ggml_tensor * bias = nullptr;
        if (op_bias == GGML_OP_ADD) {
            if (bias_node->src[0] == mul_node) {
                bias = bias_node->src[1];
            } else if (bias_node->src[1] == mul_node) {
                bias = bias_node->src[0];
            }
        } else {
            GGML_ASSERT(op_bias == GGML_OP_ADD_ID);
            GGML_ASSERT(bias_node->src[0] == mul_node);
            bias = bias_node->src[1];
        }
        return bias && bias->type == GGML_TYPE_F32 ? bias : nullptr;
    };

    // gate + glu + up, with optional bias on both lanes.
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (ggml_cuda_can_fuse(cgraph, i, { op, bias_op, op, bias_op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu         = cgraph->nodes[i + 4];
            ggml_tensor * gate_bias_n = glu->src[0];
            ggml_tensor * up_bias_n   = glu->src[1];

            //we don't assume the order for {gate, up}. Instead infer it from the bias tensor
            ggml_tensor * gate_n = nullptr;
            ggml_tensor * up_n   = nullptr;

            if (gate_bias_n->src[0] == cgraph->nodes[i] || gate_bias_n->src[1] == cgraph->nodes[i]) {
                gate_n = cgraph->nodes[i];
                up_n   = cgraph->nodes[i + 2];
            } else if (gate_bias_n->src[0] == cgraph->nodes[i + 2] || gate_bias_n->src[1] == cgraph->nodes[i + 2]) {
                gate_n = cgraph->nodes[i + 2];
                up_n   = cgraph->nodes[i];
            } else {
                continue;
            }

            const ggml_tensor * up_bias_tensor   = get_bias_tensor(up_bias_n, up_n, bias_op);
            const ggml_tensor * gate_bias_tensor = get_bias_tensor(gate_bias_n, gate_n, bias_op);

            if (!up_bias_tensor || !gate_bias_tensor) {
                continue;
            }

            // we don't support repeating adds
            if (bias_op == GGML_OP_ADD && (!ggml_are_same_shape(gate_bias_n->src[0], gate_bias_n->src[1]) ||
                                           !ggml_are_same_shape(up_bias_n->src[0], up_bias_n->src[1]))) {
                continue;
            }

            const ggml_tensor * src0 = up_n->src[0];
            const ggml_tensor * src1 = up_n->src[1];
            const ggml_tensor * ids  = op == GGML_OP_MUL_MAT_ID ? up_n->src[2] : nullptr;

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up_n, gate_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias_tensor;
                fusion_data.gate_bias  = gate_bias_tensor;
                fusion_data.x_scale    = ggml_get_src_scale(up_n, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate_n, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n, true)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias_tensor;
                fusion_data.gate_bias  = gate_bias_tensor;
                fusion_data.x_scale    = ggml_get_src_scale(up_n, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate_n, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }
        } else if (ggml_cuda_can_fuse(cgraph, i, { op, op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];

            bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) ||
                      (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);

            if (!ok) {
                continue;
            }

            const ggml_tensor * src0 = up->src[0];
            const ggml_tensor * src1 = up->src[1];
            const ggml_tensor * ids  = op == GGML_OP_MUL_MAT_ID ? up->src[2] : nullptr;

            int glu_idx = i + 2;
            if (op == GGML_OP_MUL_MAT_ID && ggml_cuda_should_fuse_mul_mat(up, gate, glu) &&
                ggml_cuda_moe_f16_gu_ok(up, gate, glu, ggml_cuda_info().devices[cuda_ctx->device].cc) &&
                ggml_cuda_check_fusion_memory_ranges(cgraph, i, 3, &glu_idx, 1)) {
                ggml_cuda_moe_f16_gu(*cuda_ctx, up, gate, glu, ggml_cuda_moe_gufo_h16_reader_ok(cuda_ctx, cgraph, glu_idx));
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up, gate)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate->src[0];
                fusion_data.x_scale    = ggml_get_src_scale(up, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            const bool has_scale = ggml_get_src_scale(up, 0) != nullptr || ggml_get_src_scale(gate, 0) != nullptr;
            if (ggml_cuda_should_fuse_mul_mat_vec_q(up, has_scale)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate->src[0];
                fusion_data.x_scale    = ggml_get_src_scale(up, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_q(up, gate, glu)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate->src[0];
                fusion_data.x_scale    = ggml_get_src_scale(up, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);
                fusion_data.prec_src1  = ggml_prec_get_src(up, 1);

                ggml_cuda_mul_mat_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    if (scaled_mm) {
        return 0;
    }

    // mul_mat + add
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (!ggml_can_fuse(cgraph, i, { op, bias_op })) {
            continue;
        }

        ggml_tensor * mm_node   = cgraph->nodes[i];
        ggml_tensor * bias_node = cgraph->nodes[i + 1];

        ggml_tensor * bias_tensor = nullptr;
        if (bias_op == GGML_OP_ADD) {
            if (bias_node->src[0] == mm_node) {
                bias_tensor = bias_node->src[1];
            } else if (bias_node->src[1] == mm_node) {
                bias_tensor = bias_node->src[0];
            } else {
                continue;
            }
        } else {
            if (bias_node->src[0] != mm_node) {
                continue;
            }
            bias_tensor = bias_node->src[1];
        }

        const ggml_tensor * src0 = mm_node->src[0];
        const ggml_tensor * src1 = mm_node->src[1];
        const ggml_tensor * ids  = mm_node->src[2];

        if (bias_op == GGML_OP_ADD_ID && bias_node->src[2] != ids) {
            continue;
        }

        if (bias_op == GGML_OP_ADD && (!ggml_are_same_shape(bias_node->src[0], bias_node->src[1]) ||
                !ggml_cuda_bias_has_dst_strides(bias_tensor, bias_node))) {
            continue;
        }

        // the fused kernels read an F32 bias; MMVQ and MMVF also read a BF16 bias (e.g. the residual) of a BF16 result
        // the kernels read the bias from memory, so the bias cannot be the matmul result
        const bool bias_bf16 = bias_tensor->type == GGML_TYPE_BF16 && bias_op == GGML_OP_ADD &&
            mm_node->type == GGML_TYPE_BF16 && bias_node->type == GGML_TYPE_BF16;
        if ((bias_tensor->type != GGML_TYPE_F32 && !bias_bf16) || bias_tensor == mm_node) {
            continue;
        }

        ggml_cuda_mm_fusion_args_host fusion_data{};
        fusion_data.x_bias = bias_tensor;

        // MMVF reads all of src1 while it writes the result
        if (ggml_cuda_should_fuse_mul_mat_vec_f(mm_node) && !ggml_cuda_tensors_overlap(bias_node, src1)) {
            ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }

        if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    if (node->op == GGML_OP_MUL_MAT) {
        if (int n = ggml_cuda_try_fuse_mul_mat_vec_q_group(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 4]);
        return 4;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_CPY }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 3]);
        return 3;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], nullptr);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_norm(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_NORM, GGML_OP_MUL }, {})) {
        ggml_cuda_op_norm(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_rms_norm_fused_add(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
        ggml_cuda_op_rms_norm_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_SCALE }, {})) {
        ggml_cuda_op_rms_norm_scale_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, /*bias_add_node=*/ nullptr, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SILU }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SIGMOID }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SOFTPLUS })) {
        ggml_cuda_op_unary_mul(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SOFTPLUS }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SILU }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SIGMOID })) {
        ggml_cuda_op_add_unary_mul(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SQR }, { GGML_UNARY_OP_RELU })) {
        ggml_cuda_op_relu_sqr(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (node->op == GGML_OP_MUL) {
        if (int n = ggml_cuda_try_fuse_hc_weights(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
        ggml_cuda_op_dsv4_hc_post(*cuda_ctx, cgraph->nodes[i + 3], node, cgraph->nodes[i + 2]);
        return 3;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
        ggml_cuda_op_dsv4_hc_post(*cuda_ctx, cgraph->nodes[i + 2], nullptr, cgraph->nodes[i + 1]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE }, { GGML_UNARY_OP_TANH })) {
        ggml_cuda_op_softcap(*cuda_ctx, cgraph->nodes[i + 2], node);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_MUL, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_SCALE }, { GGML_UNARY_OP_SIGMOID })) {
        ggml_cuda_op_affine_sigmoid(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 3]);
        return 3;
    }


    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_REPEAT, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_repeat_mul_add(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_REPEAT, GGML_OP_MUL }, {})) {
        ggml_cuda_op_repeat_mul_add(*cuda_ctx, node, cgraph->nodes[i + 1], nullptr);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE }, { GGML_UNARY_OP_SIGMOID }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_scale_unary(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY }, { GGML_UNARY_OP_SIGMOID }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_scale_unary(*cuda_ctx, node, cgraph->nodes[i + 1], nullptr);
        return 1;
    }

    return 0;
}

void ggml_cuda_fusion_add_alloc_deps(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    auto add_alloc_deps = [&](size_t start, size_t last_node) {

        for (size_t i = start; i < last_node; ++i) {
            params->add_alloc_dep(params->user_data, cgraph->nodes[i], cgraph->nodes[last_node]);

            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                if (cgraph->nodes[i]->src[j]) {
                    params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[j], cgraph->nodes[last_node]);
                }
            }
        }
    };

    ggml_cuda_set_device(cuda_ctx->device);
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_cuda_gather_ssm_conv_state(cgraph, i, params);
        ggml_cuda_gather_gdn_prologue(cgraph, i, params);
        const int fa = qsa_pad_skip_match(cgraph, i);
        if (fa > 0) {
            params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[0], cgraph->nodes[fa]);
        }
        // the slice mean reads every slice of a token while other threads write the output
        ggml_cuda_slice_mean_match sm;
        if (ggml_cuda_match_slice_mean(cgraph, i, sm)) {
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(sm.a), sm.dst);
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(sm.b), sm.dst);
        }
    }
    for (int i = 0; i + 5 < cgraph->n_nodes; ++i) {
        if (cgraph->nodes[i]->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }
        for (int j = i + 3; j + 2 < cgraph->n_nodes; ++j) {
            if (cgraph->nodes[j]->op == GGML_OP_MUL_MAT_ID && cgraph->nodes[j + 1]->op == GGML_OP_MUL_MAT_ID) {
                break;
            }
            if (cgraph->nodes[j]->op != GGML_OP_MUL_MAT || !ggml_cuda_match_shared_expert(cgraph, i, j)) {
                continue;
            }
            // Group both outputs before allocation so the shared result cannot alias intervening nodes.
            std::rotate(cgraph->nodes + i + 3, cgraph->nodes + j, cgraph->nodes + j + 3);
            ggml_tensor * up = cgraph->nodes[i + 2]->src[1];
            params->add_alloc_dep(params->user_data, up->src[1], cgraph->nodes[i + 5]);
            params->add_alloc_dep(params->user_data, up->src[2], cgraph->nodes[i + 5]);
            i += 5;
            break;
        }
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        // Keep the inputs of the fused gate/up/GLU MMQ kernel alive until the GLU so that they cannot alias its output (under op offload the weights are buffer copies).
        // The gate and up outputs are not kept: the fused kernel never writes them, so the GLU output may reuse them in place.
        if (i + 2 < cgraph->n_nodes && cgraph->nodes[i + 2]->op == GGML_OP_GLU) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];
            const bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) || (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);
            if (ok && ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, cuda_ctx->device)) {
                for (const ggml_tensor * mm : { gate, up }) {
                    for (int j = 0; j < GGML_MAX_SRC; ++j) {
                        if (mm->src[j]) {
                            params->add_alloc_dep(params->user_data, mm->src[j], glu);
                        }
                    }
                }
                i += 2;
                continue;
            }
            // the moe-f16 gate/up kernel keeps the full deps: gate and up stay alive until the GLU
            if (ok && ggml_cuda_moe_f16_gu_ok(up, gate, glu, ggml_cuda_info().devices[cuda_ctx->device].cc)) {
                add_alloc_deps(i, i + 2);
                i += 2;
                continue;
            }
        }

        // Keep the inputs of the fused depth mix alive until its output so that they cannot alias it.
        ggml_cuda_depth_mix_match depth_mix;
        if (const int n = ggml_cuda_match_depth_mix(cgraph, i, depth_mix)) {
            for (const ggml_tensor * t : { depth_mix.stack, depth_mix.cur, depth_mix.query }) {
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(t), depth_mix.dst);
            }
            i += n - 1;
            continue;
        }

        ggml_cuda_moe_weighted_reduction_match match;
        // the fused down + weighted sum reads the down's inputs while it writes the sum
        if (cgraph->nodes[i]->op == GGML_OP_MUL_MAT_ID && i + 1 < cgraph->n_nodes &&
                ggml_cuda_match_moe_weighted_reduction(cgraph, i + 1, match) && match.experts == cgraph->nodes[i] &&
                match.expert_scale == nullptr &&
                ggml_cuda_moe_f16_reduce_ok(cgraph->nodes[i], match.weights, match.dst,
                                            ggml_cuda_info().devices[cuda_ctx->device].cc)) {
            for (int j = 0; j < 3; ++j) {
                params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[j], match.dst);
            }
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.weights), match.dst);
            moe_shexp_add_match sa;
            if (moe_shexp_add_find(cgraph, i, match, sa)) {
                // the sum writes the ADD while it reads the down's inputs, the router weights and the gate
                for (int j = 0; j < 3; ++j) {
                    params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[j], sa.add);
                }
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.weights), sa.add);
                params->add_alloc_dep(params->user_data, sa.sig, sa.add);
                params->add_alloc_dep(params->user_data, sa.shx, sa.add);
                // GGML_HIP_MOE_SUM_IN_POST: the post computes the sum, so its inputs live until the post
                const int post = ggml_cuda_moe_sum_in_post_on() ? moe_sum_post_find(cgraph, i + match.node_count + 2, sa.add) : -1;
                if (post > 0) {
                    params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.weights), cgraph->nodes[post]);
                    params->add_alloc_dep(params->user_data, sa.sig, cgraph->nodes[post]);
                    params->add_alloc_dep(params->user_data, sa.shx, cgraph->nodes[post]);
                }
                i += match.node_count + 2;
                continue;
            }
            i += match.node_count;
            continue;
        }
        if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.experts), match.dst);
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.weights), match.dst);
            if (match.expert_scale != nullptr) {
                params->add_alloc_dep(
                    params->user_data, const_cast<ggml_tensor *>(match.expert_scale), match.dst);
            }
            i += match.node_count - 1;
        }

        if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
                cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
            ggml_cuda_topk_moe_args args;
            const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
            std::vector<ggml_op>    ops;
            ops.reserve(13);  // max ops; avoids gcc -Wstringop-overflow false positive

            const ggml_tensor * node = cgraph->nodes[i];

            if (can_fuse) {
                const ggml_tensor * logits  = node->src[0];
                ggml_tensor *       weights = nullptr;
                ggml_tensor *       ids     = nullptr;

                if (!args.delayed_softmax) {
                    int out_nodes[2];  // nodes which can't be elided

                    if (args.sigmoid) {
                        ops.insert(ops.end(), { GGML_OP_UNARY });
                    } else if (args.sqrt_softplus) {
                        ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                    } else {
                        ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                    }
                    const int i_probs = i + (int) ops.size() - 1;  // last node of the gating activation

                    if (args.prob_bias) {
                        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW,
                                                GGML_OP_GET_ROWS });
                        out_nodes[0] = i_probs + 4;
                    } else {
                        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                        out_nodes[0] = i_probs + 3;
                    }
                    ids = cgraph->nodes[out_nodes[0]];

                    if (args.norm) {
                        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS,
                                                args.norm_bias ? GGML_OP_SCALE : GGML_OP_CLAMP, GGML_OP_DIV,
                                                GGML_OP_RESHAPE });
                    }
                    if (args.scale) {
                        ops.insert(ops.end(), { GGML_OP_SCALE });
                    }

                    weights      = cgraph->nodes[i + ops.size() - 1];
                    out_nodes[1] = i + ops.size() - 1;

                    if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                            ggml_cuda_should_use_topk_moe(node, logits, weights, ids)) {

                        add_alloc_deps(i, i + ops.size());
                        i += ops.size() - 1;
                    }
                }
            }
        }
    }
}

// [TAG_CONVERT_SCRATCH]
// the producer of src1: src1 itself or the source of a view/reshape of all of it
static const ggml_tensor * ggml_cuda_convert_producer(const ggml_tensor * src1) {
    if ((src1->op == GGML_OP_VIEW || src1->op == GGML_OP_RESHAPE) && src1->view_src != nullptr && src1->view_offs == 0) {
        return src1->view_src;
    }
    return src1;
}

// the q8_1 rows of the producer serve src1 when src1 has the producer's shape, or when each row of src1 is the
// flatten of k rows of the producer (qwen4 hc_norm: hc rows of n_embd read as one row of hc*n_embd): the blocks are
// the same only while the rows are unpadded, i.e. n_embd is a multiple of MATRIX_ROW_PADDING
static bool ggml_cuda_convert_shape_ok(const ggml_tensor * producer, const ggml_tensor * src1) {
    if (producer->ne[0] == src1->ne[0]) {
        return true;
    }
    const int64_t n_prod = ggml_nrows(producer);
    const int64_t n_src1 = ggml_nrows(src1);
    return n_src1 > 0 && n_prod > n_src1 && n_prod % n_src1 == 0 &&
           src1->ne[0] == producer->ne[0] * (n_prod / n_src1) &&
           GGML_PAD(producer->ne[0], MATRIX_ROW_PADDING) == producer->ne[0];
}

const void * ggml_cuda_convert_lookup(const ggml_backend_cuda_context & ctx, const ggml_tensor * src1, const ggml_type type) {
    static const bool cs_stats = getenv("GGML_CUDA_CONVERT_SCRATCH_STATS") != nullptr;
    if (ctx.curr_stream_no != 0 || !ggml_is_contiguous(src1)) {
        return nullptr;
    }

    const ggml_tensor * producer = ggml_cuda_convert_producer(src1);
    const ggml_tensor * scratch  = ggml_cuda_convert_scratch(producer);
    if (cs_stats) {
        static long long n_l = 0, n_s = 0, n_shape = 0, n_rows = 0;
        n_l++;
        n_s += scratch != nullptr;
        if (scratch != nullptr) {
            n_shape += producer->type == src1->type && producer->data == src1->data &&
                       ggml_nelements(producer) == ggml_nelements(src1) && ggml_cuda_convert_shape_ok(producer, src1);
            const int64_t want = std::max(ggml_nrows(producer), ggml_nrows(src1));
            n_rows += ggml_get_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_NROWS) == want &&
                      ggml_get_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_TYPE) == type;
        }
        if (n_l % 1024 == 0) {
            fprintf(stderr, "convert-scratch-lookup: %lld calls, scratch %lld, shape %lld, rows %lld\n", n_l, n_s, n_shape, n_rows);
        }
    }
    if (scratch == nullptr || producer->type != src1->type || producer->data != src1->data ||
            ggml_nelements(producer) != ggml_nelements(src1) || !ggml_cuda_convert_shape_ok(producer, src1)) {
        return nullptr;
    }

    // written in the current graph_compute call, for all the producer's rows
    const int64_t want_rows = std::max(ggml_nrows(producer), ggml_nrows(src1));
    if (ggml_get_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_NROWS) != want_rows ||
            ggml_get_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_TYPE) != type) {
        return nullptr;
    }

    return scratch->data;
}

// A fused kernel at node j can write the dst of later nodes (bias, GLU, shared expert) while it reads src1.
// Keep the scratch alive over the nodes that depend on j, so those dsts do not overlap it.
static int ggml_cuda_convert_chain_end(const ggml_cgraph * cgraph, int j) {
    constexpr int horizon = 8;

    const ggml_tensor * chain[horizon + 1] = { cgraph->nodes[j] };
    int n_chain = 1;
    int end     = j;

    for (int k = j + 1; k < cgraph->n_nodes && k <= j + horizon; ++k) {
        const ggml_tensor * node = cgraph->nodes[k];
        bool depends = false;
        for (int s = 0; s < GGML_MAX_SRC && !depends; ++s) {
            for (int c = 0; c < n_chain && !depends; ++c) {
                depends = node->src[s] != nullptr && (node->src[s] == chain[c] || node->src[s]->view_src == chain[c]);
            }
        }
        if (depends) {
            chain[n_chain++] = node;
            end = k;
        }
    }

    return end;
}

void ggml_cuda_convert_add_scratch(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_CONVERT_SCRATCH");
        return env == nullptr || atoi(env) != 0;
    }();
    static const bool stats = getenv("GGML_CUDA_CONVERT_SCRATCH_STATS") != nullptr;

    // producers: the MUL of a fused RMS_NORM -> MUL, it writes q8_1 rows for MMVQ
    struct producer_info {
        int     norm; // the RMS_NORM, the MUL is norm + 1
        int     last; // the last node that may read the converted rows, -1 if none
        int64_t wide; // the widest src1 row a reader reads (the flattened hc row is hc times the producer's)
    };
    std::unordered_map<const ggml_tensor *, producer_info> producers;

    for (int i = 0; i + 1 < cgraph->n_nodes; ++i) {
        ggml_tensor * node = cgraph->nodes[i];
        ggml_tensor * mul  = cgraph->nodes[i + 1];
        if (node->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || (mul->src[0] != node && mul->src[1] != node)) {
            continue;
        }
        // a link left from an earlier split of the same graph
        mul->extra = nullptr;

        // only checks that do not depend on the batch size, the norm kernel checks the rest
        const int64_t ne0 = mul->ne[0];
        if (!enabled || (mul->type != GGML_TYPE_F32 && mul->type != GGML_TYPE_BF16) || ne0 % QK8_1 != 0 || ne0 > 4*4096) {
            continue;
        }
        producers[mul] = { i, -1, mul->ne[0] };
    }

    if (producers.empty()) {
        return;
    }

    for (int j = 0; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * node = cgraph->nodes[j];
        if (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }
        const ggml_tensor * src0 = node->src[0];
        const ggml_tensor * src1 = node->src[1];
        if (!ggml_is_quantized(src0->type) || !ggml_is_contiguous(src1)) {
            continue;
        }
        auto it = producers.find(ggml_cuda_convert_producer(src1));
        if (stats && it != producers.end()) {
            static int n_show = 0;
            if (n_show++ < 8) {
                fprintf(stderr, "convert-scratch-reject: %s <- %s src0 %s quant %d contig %d j %d norm %d shape_ok %d nelem %d p[%lld,%lld,%lld,%lld] s[%lld,%lld,%lld,%lld] pad %lld\n",
                        node->name, src1->name, ggml_type_name(src0->type), (int) ggml_is_quantized(src0->type),
                        (int) ggml_is_contiguous(src1), j, it->second.norm, (int) ggml_cuda_convert_shape_ok(it->first, src1),
                        (int) (ggml_nelements(it->first) == ggml_nelements(src1)),
                        (long long) it->first->ne[0], (long long) it->first->ne[1], (long long) it->first->ne[2], (long long) it->first->ne[3],
                        (long long) src1->ne[0], (long long) src1->ne[1], (long long) src1->ne[2], (long long) src1->ne[3],
                        (long long) GGML_PAD(it->first->ne[0], MATRIX_ROW_PADDING));
            }
        }
        if (it != producers.end() && j > it->second.norm + 1 && ggml_cuda_convert_shape_ok(it->first, src1) &&
                ggml_nelements(it->first) == ggml_nelements(src1)) {
            it->second.last = std::max(it->second.last, ggml_cuda_convert_chain_end(cgraph, j));
            it->second.wide = std::max(it->second.wide, src1->ne[0]);
        }
    }

    for (auto & [producer, info] : producers) {
        if (info.last < 0) {
            continue;
        }
        // sized for the largest MMVQ batch, so the size does not depend on the batch size; GGML_HIP_FN_FUSE & 1: for
        // the widest skinny matmul
        const int64_t max_rows   = (ggml_cuda_fn_fuse_mask() & 1) ? std::max<int64_t>(MMVQ_MAX_BATCH_SIZE, ggml_cuda_skinny_q8_max_cols())
                                                                  : MMVQ_MAX_BATCH_SIZE;
        const int64_t ne0_padded = GGML_PAD(info.wide, MATRIX_ROW_PADDING);
        const size_t  nbytes     = (size_t) max_rows * ne0_padded/QK8_1 * sizeof(block_q8_1);
        ggml_tensor * scratch = params->add_scratch(params->user_data, nbytes, cgraph->nodes[info.norm], cgraph->nodes[info.last]);
        const_cast<ggml_tensor *>(producer)->extra = scratch;
        scratch->extra = const_cast<ggml_tensor *>(producer);
        if (stats) {
            fprintf(stderr, "convert-scratch: %s [%lld,%lld] -> last node %d, %zu bytes\n", producer->name,
                    (long long) producer->ne[0], (long long) producer->ne[1], info.last, nbytes);
        }
    }
    if (stats) {
        static int n_calls = 0;
        int n_linked = 0;
        for (const auto & [producer, info] : producers) {
            n_linked += info.last >= 0;
        }
        if (n_calls++ < 24 || n_linked > 0) {
            fprintf(stderr, "convert-scratch-graph: call %d graph %p nodes %d candidates %zu linked %d\n",
                    n_calls, (void *) cgraph, cgraph->n_nodes, producers.size(), n_linked);
        }
    }
}

// the reorder looks for group members in the MMVQ_GROUP_LOOKAHEAD - 1 nodes after the head (like NUM_TO_CHECK in the Vulkan reorder); the farthest member seen so far is 65 nodes away
static constexpr int MMVQ_GROUP_LOOKAHEAD = 80;

bool ggml_cuda_fusion_reorder_mul_mat_vec_q(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph) {
    if (!ggml_cuda_mul_mat_vec_q_group_supported(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
        return false;
    }

    bool grouped = false;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (!ggml_cuda_mul_mat_vec_q_group_candidate(node) || ggml_cuda_mul_mat_fused_with_next(cgraph, i)) {
            continue;
        }
        int n = 1;
        for (int j = i + 1; j < std::min(i + MMVQ_GROUP_LOOKAHEAD, cgraph->n_nodes) && n < MMVQ_MAX_GROUP_SIZE; ++j) {
            const ggml_tensor * cand = cgraph->nodes[j];
            // stop at a SOFT_MAX or MUL_MAT_ID, as moved outputs would stay allocated across their large intermediates
            if (cand->op == GGML_OP_SOFT_MAX || cand->op == GGML_OP_MUL_MAT_ID) {
                break;
            }
            if (cand->src[1] != node->src[1] || !ggml_cuda_mul_mat_vec_q_group_candidate(cand) ||
                    ggml_cuda_mul_mat_fused_with_next(cgraph, j) || !ggml_cuda_can_move_before(cgraph, i + n, j)) {
                continue;
            }
            std::rotate(cgraph->nodes + i + n, cgraph->nodes + j, cgraph->nodes + j + 1);
            ++n;
        }
        grouped = grouped || n > 1;
        i += n - 1;
    }

    return grouped;
}

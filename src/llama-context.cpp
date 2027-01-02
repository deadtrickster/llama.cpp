#include "llama-pread.h"
#include "llama-context.h"
#include "llama-kv-cache-dsv4.h"
#include "llama-memory-hybrid-idx.h"

#include "ggml.h"
#include "llama-arch.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"

#include <bitset>
#include <mutex>
#include <shared_mutex>
#include "llama-lm-head.h"
#include "llama-memory.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-recurrent.h"
#include "llama-mmap.h"
#include "llama-model.h"
#include "llama-moe-cache.h"
#include "llama-ext.h"
#include "llama-sampler.h"
#include "llama.h"

#include <algorithm>
#include <cinttypes>
#include <map>
#include <set>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>

static bool llama_offload_prof();
static bool llama_host_prof();

//
// llama_context
//

// check that each folded weight in the graph gets its Hadamard transform, and each latent lookup gets the inverse
// without this check, an arch that skips the transform helpers loads and computes wrong results
static void llama_verify_hadamard_graph(
        ggml_cgraph * gf,
        const llama_hadamard_rotations & rotations,
        const llama_hadamard_rotations & inverses,
        const llama_moe_cache * moe_cache) {
    // the MoE cache gives the matmul a copy of the expert weights, so the copy also needs the transform of its source
    llama_hadamard_rotations forward = rotations;
    for (const auto & [w, t] : rotations) {
        if (moe_cache != nullptr) {
            for (const ggml_tensor * cached : moe_cache->get_experts_all(w)) {
                forward.emplace(cached, t);
            }
        }
    }

    auto unwrap = [](const ggml_tensor * t) {
        while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW)) {
            t = t->src[0];
        }
        return t;
    };

    std::map<const ggml_tensor *, bool> lookups; // get_rows results of latent tables

    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const ggml_tensor * node = ggml_graph_node(gf, i);

        if (node->op == GGML_OP_GET_ROWS && inverses.count(node->src[0])) {
            lookups.emplace(node, false);
            continue;
        }

        if (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }

        if (node->op == GGML_OP_MUL_MAT && ((const int32_t *) node->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD) {
            const auto lk = lookups.find(unwrap(node->src[1]));
            if (lk != lookups.end()) {
                lk->second = true;
            }
            continue;
        }

        const auto it = forward.find(node->src[0]);
        if (it == forward.end()) {
            if (inverses.count(node->src[0])) {
                throw std::runtime_error(format(
                    "Hadamard-latent table '%s' is used as a head without a forward transform", node->src[0]->name));
            }
            continue;
        }
        const ggml_tensor * src = unwrap(node->src[1]);
        const bool transformed = src && src->op == GGML_OP_MUL_MAT &&
            ((const int32_t *) src->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD &&
            src->src[0] == it->second.rot;
        if (!transformed) {
            throw std::runtime_error(format(
                "Hadamard-folded weight '%s' is consumed without its activation transform; "
                "this graph's matmul path does not support prism.hadamard folding",
                node->src[0]->name));
        }
    }

    for (const auto & [node, ok] : lookups) {
        if (!ok) {
            for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                const ggml_tensor * n2 = ggml_graph_node(gf, i);
                for (int s = 0; s < GGML_MAX_SRC && n2->src[s]; ++s) {
                    if (unwrap(n2->src[s]) == node) {
                        LLAMA_LOG_WARN("%s: latent lookup '%s' consumed by op=%s name='%s' src%d hint=%d\n",
                                __func__, node->name, ggml_op_name(n2->op), n2->name, s,
                                ((const int32_t *) n2->op_params)[1]);
                    }
                }
            }
            throw std::runtime_error(format(
                "Hadamard-latent table '%s' is read without the inverse transform",
                node->src[0]->name));
        }
    }
}

static llm_graph_type ctx_type_to_graph_type(llama_context_type ctx_type) {
    switch (ctx_type) {
        case LLAMA_CONTEXT_TYPE_DEFAULT: return LLM_GRAPH_TYPE_DEFAULT;
        case LLAMA_CONTEXT_TYPE_MTP    : return LLM_GRAPH_TYPE_DECODER_MTP;
    }
    throw std::runtime_error("Unsupported ctx type");
}

struct llm_fused_op_probe {
    llm_fused_op op;
    const char * name;
    uint32_t n_tokens_per_seq;
};

static const llm_fused_op_probe llm_fused_op_flash_attn_probe = {
    /*.op               =*/ LLM_FUSED_OP_FLASH_ATTN,
    /*.name             =*/ "Flash Attention",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_flash_attn_kv_rows_probe = {
    /*.op               =*/ LLM_FUSED_OP_FLASH_ATTN_KV_ROWS,
    /*.name             =*/ "Flash Attention over K/V rows",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_pre_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_PRE,
    /*.name             =*/ "fused DeepSeek V4 HC pre",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_comb_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_COMB,
    /*.name             =*/ "fused DeepSeek V4 HC comb",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_post_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_POST,
    /*.name             =*/ "fused DeepSeek V4 HC post",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_top_k_mask_probe = {
    /*.op               =*/ LLM_FUSED_OP_TOP_K_MASK,
    /*.name             =*/ "fused top-k mask",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_conv_2d_dw_probe = {
    /*.op               =*/ LLM_FUSED_OP_CONV_2D_DW,
    /*.name             =*/ "direct depthwise conv",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_out_prod_probe = {
    /*.op               =*/ LLM_FUSED_OP_OUT_PROD,
    /*.name             =*/ "outer product",
    /*.n_tokens_per_seq =*/ 1,
};

llama_context::llama_context(
        const llama_model & model,
              llama_context_params params) :
    model(model),
    cvec(std::make_unique<llama_adapter_cvec>()),
    loras(std::make_unique<llama_adapter_loras>()),
    // MTP uses the embd input for the hidden state
    balloc(std::make_unique<llama_batch_allocr>(model.hparams.n_pos_per_embd(),
                llm_arch_supports_mixed_batch(model.arch) && params.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT)) {
    // TODO warning when creating llama_context with awkward ctx size that is not a power of 2,
    //     may need to be backend-dependent
    LLAMA_LOG_INFO("%s: constructing llama_context\n", __func__);

    t_start_us = model.t_start_us;
    t_load_us  = model.t_load_us;

    const auto & hparams = model.hparams;

    cparams.n_seq_max = std::max(1u, params.n_seq_max);
    if (cparams.n_seq_max > LLAMA_MAX_SEQ) {
        throw std::runtime_error("n_seq_max must be <= " + std::to_string(LLAMA_MAX_SEQ));
    }

    cparams.n_rs_seq = params.n_rs_seq;
    if (cparams.n_rs_seq > 0 && (!llm_arch_supports_rs_rollback(model.arch) || !hparams.causal_attn)) {
        LLAMA_LOG_DEBUG("%s: n_rs_seq=%u requested but model does not support recurrent partial rollback; clamping to 0\n",
                        __func__, cparams.n_rs_seq);
        cparams.n_rs_seq = 0;
    }

    // TODO: consider a dedicated llm_arch_supports_rs_replay helper for the delta-net architecture list
    // delta-net rollback keeps one state and the inputs of the last ubatch; the gdn op replays the kept tokens before the new ones
    cparams.rs_replay = cparams.n_rs_seq > 0 && (
            model.arch == LLM_ARCH_QWEN35 || model.arch == LLM_ARCH_QWEN35MOE || model.arch == LLM_ARCH_QWEN4EXP ||
            model.arch == LLM_ARCH_CLOVER_MOE || model.arch == LLM_ARCH_NEMOCHONK ||
            // KDA
            model.arch == LLM_ARCH_KIMI_K3 || model.arch == LLM_ARCH_KIMI_K31 || model.arch == LLM_ARCH_GLM5_NEXT || model.arch == LLM_ARCH_GLM5NEXT ||
            model.arch == LLM_ARCH_BAILINGMOE3 || model.arch == LLM_ARCH_RAON1_MINI);

    cparams.n_threads               = params.n_threads;
    cparams.n_threads_batch         = params.n_threads_batch;
    cparams.yarn_ext_factor         = params.yarn_ext_factor  >= 0.0f ? params.yarn_ext_factor  : hparams.yarn_ext_factor;
    cparams.yarn_attn_factor        = params.yarn_attn_factor >= 0.0f ? params.yarn_attn_factor : hparams.yarn_attn_factor;
    cparams.yarn_beta_fast          = params.yarn_beta_fast   >= 0.0f ? params.yarn_beta_fast   : hparams.yarn_beta_fast;
    cparams.yarn_beta_slow          = params.yarn_beta_slow   >= 0.0f ? params.yarn_beta_slow   : hparams.yarn_beta_slow;
    cparams.embeddings              = params.embeddings;
    cparams.embeddings_input_dev    = false;
    cparams.embeddings_nextn        = false;
    cparams.embeddings_nextn_masked = false;
    cparams.lm_head_2stage          = false;
    cparams.lm_head_2stage_topk     = 20;
    cparams.offload_kqv             = params.offload_kqv;
    cparams.no_perf                 = params.no_perf;

    // +1: id n_layer() taps the output of the last layer ("input" of the head)
    cparams.embeddings_layer_inp.resize(hparams.n_layer() + 1, false);
    cparams.embeddings_layer_inp_dev  = false;
    cparams.embeddings_layer_inp_attn = false;
    cparams.embeddings_nextn_dev      = false;
    cparams.ctx_state_src             = nullptr;
    embd_layer_inp.resize(hparams.n_layer() + 1);

    cparams.ctx_type          = params.ctx_type;
    cparams.rope_scaling_type = params.rope_scaling_type;
    cparams.pooling_type      = params.pooling_type;

    cparams.n_ctx            = params.n_ctx           == 0    ? hparams.n_ctx_train           : params.n_ctx;
    cparams.rope_freq_base   = params.rope_freq_base  == 0.0f ? hparams.rope_freq_base_train  : params.rope_freq_base;
    cparams.rope_freq_scale  = params.rope_freq_scale == 0.0f ? hparams.rope_freq_scale_train : params.rope_freq_scale;

    cparams.n_ctx_orig_yarn  = params.yarn_orig_ctx    != 0 ? params.yarn_orig_ctx    :
                               hparams.n_ctx_orig_yarn != 0 ? hparams.n_ctx_orig_yarn :
                                                              hparams.n_ctx_train;

    cparams.cb_eval           = params.cb_eval;
    cparams.cb_eval_user_data = params.cb_eval_user_data;

    cparams.ctx_other = nullptr;

    // kept for every architecture, cparams.ctx_other only for the ones that read the parent's state
    ctx_parent = params.ctx_other;

    // TODO: more generic
    if (model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        if (params.ctx_other == nullptr) {
            // TODO: change from runtime_error to llama_exception to avoid printing error message
            throw std::runtime_error("Gemma4Assistant requires ctx_other to be set (this warning is normal during memory fitting)");
        }

        cparams.ctx_other = params.ctx_other;
    }

    if (model.arch == LLM_ARCH_EAGLE3 || model.arch == LLM_ARCH_DFLASH || model.arch == LLM_ARCH_QWEN4EXP) {
        if (model.tok_embd == nullptr || model.output == nullptr) {
            if (params.ctx_other == nullptr) {
                throw std::runtime_error(model.arch_name() + " requires ctx_other to be set (this warning is normal during memory fitting)");
            }
            cparams.ctx_other = params.ctx_other;
        } else if (model.arch == LLM_ARCH_DFLASH) {
            // used to read the target's layer input device buffer
            cparams.ctx_other = params.ctx_other;
        }

        // draft reads the concatenated target layer features; qwen4exp MTP does not use
        // target_layer_ids (never loaded for it), so the width check does not apply
        if (params.ctx_other && model.arch != LLM_ARCH_QWEN4EXP) {
            const auto & hparams_tgt = llama_get_model(params.ctx_other)->hparams;

            for (const auto id : model.target_layer_ids) {
                if (id < 0 || (uint32_t) id > hparams_tgt.n_layer()) {
                    throw std::runtime_error(format("%s target layer id %d is out of range [0, %u]",
                                                    model.arch_name().c_str(), id, hparams_tgt.n_layer()));
                }
            }

            const uint64_t n_embd_inp_enc = (uint64_t) model.target_layer_ids.size() * hparams_tgt.n_embd;
            if (n_embd_inp_enc != hparams.n_embd_inp_enc()) {
                throw std::runtime_error(model.arch_name() + " encoder width mismatch: draft " +
                                         std::to_string(hparams.n_embd_inp_enc()) + " != target " + std::to_string(n_embd_inp_enc));
            }
        }
    }

    // LLAMA_DRAFT_HEAD_COPY=1: a DFlash/DSpark draft that borrows the target's head gets its own copy on its output
    // device, so the draft logits are computed where the draft runs instead of on the target's head device
    if (model.arch == LLM_ARCH_DFLASH && model.output == nullptr && cparams.ctx_other != nullptr) {
        static const bool head_copy = getenv("LLAMA_DRAFT_HEAD_COPY") != nullptr && atoi(getenv("LLAMA_DRAFT_HEAD_COPY")) != 0;
        if (head_copy) {
            model.copy_head_from(*llama_get_model(cparams.ctx_other));
        }
    }

    // older DFlash GGUFs for M-RoPE targets have no rope sections
    // NeoX rope == degenerate M-RoPE [n_rot/2, 0, 0, 0], so switch the draft to M-RoPE to follow the target positions
    if (model.arch == LLM_ARCH_DFLASH && params.ctx_other != nullptr &&
            params.ctx_other->get_model().hparams.n_pos_per_embd() > 1 &&
            hparams.rope_type == LLAMA_ROPE_TYPE_NEOX && model.layers[0].rope_freqs == nullptr) {
        LLAMA_LOG_WARN("%s: DFlash draft has no rope sections but the target uses M-RoPE, using [%u, 0, 0, 0]\n", __func__, hparams.n_rot_full / 2);
        auto & hparams_mut = const_cast<llama_model &>(model).hparams;
        hparams_mut.rope_sections = { (int) hparams.n_rot_full / 2, 0, 0, 0 };
        hparams_mut.rope_type     = llama_model_rope_type(&model);
        GGML_ASSERT(hparams.rope_type == LLAMA_ROPE_TYPE_MROPE);
        balloc = std::make_unique<llama_batch_allocr>(hparams.n_pos_per_embd(), llm_arch_supports_mixed_batch(model.arch) && params.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT);
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED) {
        cparams.rope_scaling_type = hparams.rope_scaling_type_train;
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_NONE) {
        cparams.rope_freq_scale = 1.0f; // never scale if scaling type is none
    }

    if (cparams.yarn_ext_factor < 0.0f) { // negative indicates 'not set'
        cparams.yarn_ext_factor = cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN ? 1.0f : 0.0f;
    }

    cparams.yarn_attn_factor = model.get_yarn_attn_factor(cparams);
    if (cparams.yarn_ext_factor != 0) {
        const float factor = 1.0f / cparams.rope_freq_scale;
        // ggml re-applies mscale * (1 + 0.1f * logf(1.0f / freq_scale)) when ext_factor != 0, so cancel it here
        // ref: https://github.com/ggml-org/llama.cpp/discussions/7416
        cparams.yarn_attn_factor *= 1.0f / (1.0f + 0.1f * logf(factor));
    }
    cparams.yarn_attn_factor *= hparams.rope_attn_factor;

    if (cparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
        if (hparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
            cparams.pooling_type = LLAMA_POOLING_TYPE_NONE;
        } else {
            cparams.pooling_type = hparams.pooling_type;
        }
    }

    if (params.attention_type == LLAMA_ATTENTION_TYPE_UNSPECIFIED) {
        cparams.causal_attn = hparams.causal_attn;
    } else {
        cparams.causal_attn = params.attention_type == LLAMA_ATTENTION_TYPE_CAUSAL;
    }

    cparams.flash_attn = params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.auto_fa    = params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO;

    // the KV cache is shared with ctx_other, so follow its flash attention setting instead of resolving it here:
    // the probe disables it when the layers and the shared KV are on different devices, which breaks a quantized V cache
    if (model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        const bool flash_attn_other = cparams.ctx_other->get_cparams().flash_attn;
        if (!cparams.auto_fa && cparams.flash_attn != flash_attn_other) {
            LLAMA_LOG_WARN("%s: flash_attn = %d does not match the context the KV cache is shared with, using %d\n",
                    __func__, cparams.flash_attn, flash_attn_other);
        }
        cparams.flash_attn = flash_attn_other;
        cparams.auto_fa    = false;
    }

    {
    }

    cparams.fused_dsv4_hc_pre  = true;
    cparams.fused_dsv4_hc_comb = true;
    cparams.fused_dsv4_hc_post = true;
    cparams.auto_fhc           = true;

    // only the indexer models build this mask, skip the probe for the others
    cparams.fused_top_k_mask = true;
    cparams.auto_ftkm        = hparams.indexer_top_k > 0;

    // only the PLE conv uses it, skip the probe for the other models
    cparams.fused_conv_2d_dw = true;
    cparams.auto_fcdw        = hparams.ple_conv_kernel > 0;

    // only the Inkling 2 depth mix uses it, skip the probe for the other models
    cparams.fused_out_prod = true;
    cparams.auto_fop       = model.arch == LLM_ARCH_INKLING2 || model.arch == LLM_ARCH_INKLING2_LOOP;

    // with causal attention, the batch size is limited by the context size
    cparams.n_batch = cparams.causal_attn ? std::min(cparams.n_ctx, params.n_batch) : params.n_batch;

    cparams.n_ubatch = std::min(cparams.n_batch, params.n_ubatch == 0 ? params.n_batch : params.n_ubatch);

    cparams.n_outputs_max = params.n_outputs_max == 0 || llama_model_has_encoder(&model) ? cparams.n_batch : params.n_outputs_max;
    cparams.n_outputs_max_per_seq = params.n_outputs_max_per_seq == 0 ?
            cparams.n_outputs_max : std::min(params.n_outputs_max_per_seq, cparams.n_outputs_max);
    cparams.n_ctx_seq_max = params.n_ctx_seq_max;

    // Initialize backend samplers here so they are part of the sampling graph
    // before the reserve passes run later in this function. This avoids a later
    // re-reserve when graph nodes change.
    if (params.samplers != nullptr && params.n_samplers > 0) {
        for (size_t i = 0; i < params.n_samplers; ++i) {
            const auto & config = params.samplers[i];

            if (llama_sampler_chain_get(config.sampler, -1) == nullptr) {
                throw std::runtime_error("the backend samplers must be of type llama_sampler_chain");
            }

            if (set_sampler(config.seq_id, config.sampler)) {
                const int n_samplers = llama_sampler_chain_n(config.sampler);

                LLAMA_LOG_INFO("%s: setting backend sampler for seq_id %d (n = %d)\n", __func__, config.seq_id, n_samplers);
            }
        }
    }

    cparams.op_offload     = params.op_offload;
    cparams.kv_unified     = params.kv_unified;
    cparams.kv_quantized   = ggml_is_quantized(params.type_k) || ggml_is_quantized(params.type_v);
    cparams.kv_vmm         = params.kv_vmm;

    // the Hy4 flash pools gather their members from a single KV stream
    if (model.arch == LLM_ARCH_HY_V4_FLASH && !cparams.kv_unified && cparams.n_seq_max > 1) {
        LLAMA_LOG_WARN("%s: %s needs a unified KV cache, the sequences share n_ctx\n", __func__, llm_arch_name(model.arch));
        cparams.kv_unified = true;
    }

    cparams.moe_cache_size      = params.moe_cache_size;
    cparams.moe_cache_cpu_share = params.moe_cache_cpu_share;

    if (params.kv_offload_dir != nullptr && params.kv_offload_dir[0] != '\0') {
#if !defined(__linux__) && !defined(__APPLE__)
        throw std::runtime_error("kv_offload_dir is only supported on Linux and macOS");
#endif
        // the memory of the model decides which layers go to the file, see the check after create_memory
        cparams.kv_offload_dir = params.kv_offload_dir;
    }

    // resolved after flash attention, see resolve_fused_ops()
    {
        cparams.fused_kv_rows = false;

        const char * LLAMA_KV_ROWS_DISABLE = getenv("LLAMA_KV_ROWS_DISABLE");
        if (!LLAMA_KV_ROWS_DISABLE) {
            // a unified cache attends to the cells of each sequence only
            // the k-pool (QSA) selection attends through row lists whenever the cache has a single stream
            cparams.auto_fkvr = (cparams.kv_unified && model.arch != LLM_ARCH_NEMOCHONK) ||
                                (hparams.indexer_kpool > 0 && cparams.n_seq_max == 1);
        } else {
            LLAMA_LOG_INFO("%s: LLAMA_KV_ROWS_DISABLE set, disabling kv_rows\n", __func__);
            cparams.auto_fkvr = false;
        }
    }

    // initialized later
    cparams.pipeline_parallel = false;
    cparams.training = false;

    {
        const char * LLAMA_GRAPH_REUSE_DISABLE = getenv("LLAMA_GRAPH_REUSE_DISABLE");
        graph_reuse_disable = LLAMA_GRAPH_REUSE_DISABLE ? (atoi(LLAMA_GRAPH_REUSE_DISABLE) != 0) : graph_reuse_disable;

        if (graph_reuse_disable) {
            LLAMA_LOG_WARN("%s: graph reuse disabled\n", __func__);
        }
    }

    {
        const char * LLAMA_MOE_RANDOM_ROUTING = getenv("LLAMA_MOE_RANDOM_ROUTING");
        cparams.moe_random_routing = LLAMA_MOE_RANDOM_ROUTING ? (atoi(LLAMA_MOE_RANDOM_ROUTING) != 0) : false;

        if (cparams.moe_random_routing && hparams.n_expert > 0) {
            LLAMA_LOG_WARN("%s: MoE random routing enabled - the output is not valid, use for benchmarks only\n", __func__);
        }
    }

    // ref: https://github.com/ggml-org/llama.cpp/pull/17046#discussion_r2503085732
    cparams.n_ctx = GGML_PAD(cparams.n_ctx, 256);

    if (cparams.kv_unified) {
        cparams.n_ctx_seq = cparams.n_ctx;
    } else {
        cparams.n_ctx_seq = cparams.n_ctx / cparams.n_seq_max;
        cparams.n_ctx_seq = GGML_PAD(cparams.n_ctx_seq, 256);

        if (cparams.n_ctx_seq == 0) {
            throw std::runtime_error("n_ctx_seq == 0");
        }

        if (cparams.n_ctx != cparams.n_ctx_seq * cparams.n_seq_max) {
            cparams.n_ctx =  cparams.n_ctx_seq * cparams.n_seq_max;
            LLAMA_LOG_WARN("%s: n_ctx is not divisible by n_seq_max - rounding down to %u\n", __func__, cparams.n_ctx);
        }
    }

    LLAMA_LOG_INFO("%s: n_seq_max             = %u\n",   __func__, cparams.n_seq_max);
    LLAMA_LOG_INFO("%s: n_ctx                 = %u\n",   __func__, cparams.n_ctx);
    LLAMA_LOG_INFO("%s: n_ctx_seq             = %u\n",   __func__, cparams.n_ctx_seq);
    LLAMA_LOG_INFO("%s: n_batch               = %u\n",   __func__, cparams.n_batch);
    LLAMA_LOG_INFO("%s: n_ubatch              = %u\n",   __func__, cparams.n_ubatch);
    LLAMA_LOG_INFO("%s: causal_attn           = %d\n",   __func__, cparams.causal_attn);
    LLAMA_LOG_INFO("%s: flash_attn            = %s\n",   __func__, llama_flash_attn_type_name(params.flash_attn_type));
    LLAMA_LOG_INFO("%s: kv_unified            = %s\n",   __func__, cparams.kv_unified ? "true" : "false");
    LLAMA_LOG_INFO("%s: freq_base             = %.1f\n", __func__, cparams.rope_freq_base);
    LLAMA_LOG_INFO("%s: freq_scale            = %g\n",   __func__, cparams.rope_freq_scale);
    LLAMA_LOG_INFO("%s: n_rs_seq              = %u\n",   __func__, cparams.n_rs_seq);
    LLAMA_LOG_INFO("%s: rs_replay             = %s\n",   __func__, cparams.rs_replay ? "true" : "false");
    LLAMA_LOG_INFO("%s: n_outputs_max         = %u\n",   __func__, cparams.n_outputs_max);
    LLAMA_LOG_INFO("%s: n_outputs_max_per_seq = %u\n",   __func__, cparams.n_outputs_max_per_seq);
    if (cparams.n_ctx_seq_max > 0) {
        LLAMA_LOG_INFO("%s: n_ctx_seq_max         = %u\n",   __func__, cparams.n_ctx_seq_max);
    }

    if (cparams.n_ctx_seq < hparams.n_ctx_train) {
        LLAMA_LOG_INFO("%s: n_ctx_seq (%u) < n_ctx_train (%u) -- the full capacity of the model will not be utilized\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    if (cparams.n_ctx_seq > hparams.n_ctx_train) {
        LLAMA_LOG_WARN("%s: n_ctx_seq (%u) > n_ctx_train (%u) -- possible training context overflow\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    {
        const int64_t max_nodes = graph_max_nodes();

        gf_res_reserve = std::make_unique<llm_graph_result>(max_nodes);
        for (auto & res : gf_res_prev) {
            res = std::make_unique<llm_graph_result>(max_nodes);
        }
    }

    {
        const char * LLAMA_GRAPH_WIDTH_CACHE = getenv("LLAMA_GRAPH_WIDTH_CACHE");
        const int v = LLAMA_GRAPH_WIDTH_CACHE ? atoi(LLAMA_GRAPH_WIDTH_CACHE) : 0;
        // 1 = widths up to 8, N > 1 = widths up to N
        gf_res_width_max = v <= 0 ? 0 : v == 1 ? 8 : (uint32_t) v;
        // LLAMA_GRAPH_WIDTH_CACHE_CTX: bit mask of the context types that keep graphs (debug), default all
        const char * mask = getenv("LLAMA_GRAPH_WIDTH_CACHE_CTX");
        if (mask && !((atoi(mask) >> (int) cparams.ctx_type) & 1)) {
            gf_res_width_max = 0;
        }
        // the default holds every (n_outputs <= n_tokens, n_tokens) key of one graph type and sequence set
        const char * cap = getenv("LLAMA_GRAPH_WIDTH_CACHE_MAX");
        const size_t n_keys = (size_t) gf_res_width_max * (gf_res_width_max + 3) / 2;
        gf_res_width_cap = cap ? (size_t) std::max(0, atoi(cap)) : std::max<size_t>(48, n_keys);
        // [draft-keep] a drafter's rounds alternate per-sequence injects (no outputs) and the block draft (sampled),
        // so its last graph never matched the next call and every call rebuilt. It keeps one graph per sequence set
        // and shape instead. LLAMA_DRAFT_GRAPH_KEEP=N: widths up to N tokens (default 64), at most
        // LLAMA_DRAFT_GRAPH_KEEP_MAX graphs (default 32); 0 = off
        if (model.arch == LLM_ARCH_DFLASH) {
            const char * dk  = getenv("LLAMA_DRAFT_GRAPH_KEEP");
            const char * dkm = getenv("LLAMA_DRAFT_GRAPH_KEEP_MAX");
            const int n = dk ? atoi(dk) : 64;
            if (n > 0) {
                gf_res_width_max = std::max<uint32_t>(gf_res_width_max, (uint32_t) n);
                gf_res_width_cap = dkm ? (size_t) std::max(0, atoi(dkm)) : 32;
            }
        }
        if (gf_res_width_cap == 1) {
            gf_res_width_cap = 2;
        }
        // LLAMA_GRAPH_WIDTH_CACHE_MAX_MIB: host bytes of the kept graphs (meta buffers and child schedulers);
        // eviction makes room before a graph is admitted, and a graph larger than the cap is not kept
        const char * max_mib = getenv("LLAMA_GRAPH_WIDTH_CACHE_MAX_MIB");
        const long long mib = max_mib ? strtoll(max_mib, nullptr, 10) : 64;
        gf_res_width_bytes_max = mib > 0 ? (size_t) mib << 20 : 0;
        if (gf_res_width_max > 0) {
            LLAMA_LOG_INFO("%s: graph width cache on, n_tokens <= %u, at most %zu graphs, %zu MiB (%zu graph keys at most)\n",
                    __func__, gf_res_width_max, gf_res_width_cap, gf_res_width_bytes_max >> 20, n_keys);
        }
    }

    if (!hparams.vocab_only) {
        // GPU backends
        for (const auto & dev : model.devices) {
            ggml_backend_t backend = ggml_backend_dev_init(dev.dev, nullptr);
            if (backend == nullptr) {
                throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev.dev)));
            }
            backends.emplace_back(backend);
        }

        // tensors of ctx_other (e.g. a shared KV cache) can be on devices that this model does not use
        if (cparams.ctx_other) {
            for (const auto & dev_other : llama_get_model(cparams.ctx_other)->devices) {
                const bool found = std::any_of(model.devices.begin(), model.devices.end(),
                        [&](const llama_device & dev) { return dev.dev == dev_other.dev; });
                if (found) {
                    continue;
                }
                ggml_backend_t backend = ggml_backend_dev_init(dev_other.dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev_other.dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // LLAMA_DRAFT_F32_MMVF=1: a DFlash/DSpark draft context keeps its skinny F32 matmuls (hc_mixes) on MMVF. Its
        // blocks of several streams would reach cuBLAS mid-run, and creating the handle then failed with the card full
        static const bool draft_f32_mmvf = getenv("LLAMA_DRAFT_F32_MMVF") != nullptr && atoi(getenv("LLAMA_DRAFT_F32_MMVF")) != 0;
        if (draft_f32_mmvf && model.arch == LLM_ARCH_DFLASH) {
            for (auto & backend : backends) {
                ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
                ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
                auto * fn = reg ? (void (*)(ggml_backend_t, bool)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_f32_skinny_mmvf") : nullptr;
                if (fn) {
                    fn(backend.get(), true);
                }
            }
        }

        // add ACCEL backends (such as BLAS)
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
                ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // add CPU backend
        backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (backend_cpu == nullptr) {
            throw std::runtime_error("failed to initialize CPU backend");
        }
        backends.emplace_back(backend_cpu);

        // create a list of the set_n_threads functions in the backends
        for (auto & backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            if (reg) {
                auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
                if (ggml_backend_set_n_threads_fn) {
                    set_n_threads_fns.emplace_back(backend.get(), ggml_backend_set_n_threads_fn);
                }
            }
        }

        llama_set_abort_callback(this, params.abort_callback, params.abort_callback_data);

        // graph outputs buffer
        {
            if (output_reserve(params.n_seq_max) < params.n_seq_max) {
                throw std::runtime_error("failed to reserve initial output buffer");
            }

            LLAMA_LOG_INFO("%s: %10s  output buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buffer_name    (buf_output.get()),
                    ggml_backend_buffer_get_size(buf_output.get()) / 1024.0 / 1024.0);
        }
    }

    // init the memory module
    if (!hparams.vocab_only) {
        params_mem = {
            /*.type_k    =*/ params.type_k,
            /*.type_v    =*/ params.type_v,
            /*.swa_full  =*/ params.swa_full,
            /*.ctx_type  =*/ cparams.ctx_type,
            /*.mem_other =*/ llama_get_memory(cparams.ctx_other),
            /*.no_alloc  =*/ model.no_alloc(),
        };

        memory.reset(model.create_memory(params_mem, cparams));

        // the device copies of sequence states follow the sequences that hold them
        if (memory) {
            memory->on_seq_gone = [this](llama_seq_id seq_id) { mem_storage_drop(seq_id); };
            memory->on_seq_kept = [this](llama_seq_id seq_id) { mem_storage_keep(seq_id); };
        }
        {
            const char * max_mib = getenv("LLAMA_STATE_DEVICE_MAX_MIB");
            const long long mib = max_mib ? strtoll(max_mib, nullptr, 10) : 1024;
            mem_storage_bytes_max = mib > 0 ? (size_t) mib << 20 : 0;
        }

        if (auto * mem_hidx = dynamic_cast<llama_memory_hybrid_idx *>(memory.get());
                mem_hidx != nullptr && mem_hidx->get_mem_idx() != nullptr && cparams.kv_unified) {
            mem_hidx->set_n_seq_cells_max(cparams.n_ctx_seq_max);
        }

        // a model whose memory keeps no layer in the file does not support it (the draft heads may have none)
        if (!cparams.kv_offload_dir.empty() && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && params.ctx_other == nullptr &&
                (!memory || memory->n_layers_in_file() == 0)) {
            throw std::runtime_error(std::string("kv_offload_dir is not supported for ") + llm_arch_name(model.arch));
        }
    }

    // init backends
    if (!hparams.vocab_only) {
        LLAMA_LOG_DEBUG("%s: enumerating backends\n", __func__);

        backend_buft.clear();
        backend_ptrs.clear();
        backend_buf_exp_size.clear();

        for (auto & backend : backends) {
            auto * buft = ggml_backend_get_default_buffer_type(backend.get());
            auto backend_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));

            if (backend_type == GGML_BACKEND_DEVICE_TYPE_CPU && !model.devices.empty()) {
                // use the host buffer of the first device CPU for faster transfer of the intermediate state
                const auto & dev = model.devices[0];
                auto * host_buft = ggml_backend_dev_host_buffer_type(dev.dev);
                if (host_buft) {
                    buft = host_buft;
                }
            }

            backend_buft.push_back(buft);
            backend_ptrs.push_back(backend.get());
            backend_buf_exp_size.push_back(0);
        }

        LLAMA_LOG_DEBUG("%s: backend_ptrs.size() = %zu\n", __func__, backend_ptrs.size());

        // TODO: move these checks to ggml_backend_sched
        // enabling pipeline parallelism in the scheduler increases memory usage, so it is only done when necessary
        bool pipeline_parallel =
            model.n_devices() > 1 &&
            model.n_gpu_layers() > llama_model_n_layer_offload(&model) &&
            model.split_mode() == LLAMA_SPLIT_MODE_LAYER &&
            !model.has_meta_device() && // the meta backend has no events
            cparams.offload_kqv &&
            // host-only overrides (a lookup table kept in RAM) leave the device layers in order
            !model.has_device_tensor_overrides() &&
            cparams.moe_cache_size == 0; // not supported by the MoE cache

        // an MTP draft context decodes one to a few tokens at a time, so there is nothing to pipeline, and the
        // double-buffered input copies that pipeline parallelism adds cost it a CUDA graph re-capture on every
        // decode: the context alternates its catch-up and draft graphs, each rebuild sees the other copy's
        // address in its first node, and the backend treats that as a changed graph (measured 2 captures,
        // ~0.5 ms, per verify step)
        if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
            pipeline_parallel = false;
        }

        // pipeline parallelism requires support for async compute and events in all devices
        if (pipeline_parallel) {
            for (auto & backend : backends) {
                auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));
                if (dev_type == GGML_BACKEND_DEVICE_TYPE_CPU) {
                    // ignore CPU backend
                    // TODO: should we ignore ACCEL types too?
                    continue;
                }
                auto * dev = ggml_backend_get_device(backend.get());
                ggml_backend_dev_props props;
                ggml_backend_dev_get_props(dev, &props);
                if (!props.caps.async || !props.caps.events) {
                    // device does not support async compute or events
                    pipeline_parallel = false;
                    break;
                }
            }
        }

        cparams.pipeline_parallel = pipeline_parallel;

        if (cparams.pipeline_parallel) {
            LLAMA_LOG_INFO("%s: pipeline parallelism enabled\n", __func__);
        }

        // LLAMA_MOE_CACHE_IF_REQUIRED=1: no MoE cache for a model whose experts are all in device memory (a draft
        // context inherits the target's cache size); without one its small graphs can be kept (LLAMA_GRAPH_WIDTH_CACHE)
        static const bool cache_if_required = getenv("LLAMA_MOE_CACHE_IF_REQUIRED") != nullptr && atoi(getenv("LLAMA_MOE_CACHE_IF_REQUIRED")) != 0;
        if (cparams.moe_cache_size > 0 && cache_if_required && !llama_moe_cache::required(model)) {
            LLAMA_LOG_INFO("%s: no MoE cache, every expert is in device memory\n", __func__);
        } else if (cparams.moe_cache_size > 0) {
            moe_cache = std::make_unique<llama_moe_cache>(model, model.no_alloc(), backend_ptrs, backend_buft, cparams.moe_cache_size, cparams.moe_cache_cpu_share);
        } else if (llama_moe_cache::required(model)) {
            throw std::runtime_error("the experts that are not in host memory need a MoE cache (moe_cache_size > 0)");
        }

        sched_reserve();

        if (!cparams.flash_attn) {
            if (ggml_is_quantized(params.type_v)) {
                throw std::runtime_error("quantized V cache was requested, but this requires Flash Attention");
            }
        }
    }

    // Initialize the full vocabulary token ids for backend samplers.
    {
        const int n_vocab = model.vocab.n_tokens();

        sampling.token_ids_full_vocab.resize(n_vocab);
        for (int i = 0; i < n_vocab; ++i) {
            sampling.token_ids_full_vocab[i] = i;
        }
    }

    // registered last, so that a constructor that throws leaves no dangling child in the parent
    if (sched_child) {
        ctx_parent->ctx_children.push_back(this);
    }
}

llama_context::~llama_context() {
    // wait for any pending asynchronous copies into the output buffers before they are freed
    synchronize();

    // the memory's sequence hooks read mem_storage, which is destroyed before it
    if (memory) {
        memory->on_seq_gone = nullptr;
        memory->on_seq_kept = nullptr;
    }

    // the MoE cache reads its counters from the devices
    moe_cache.reset();

    // the children allocate their graphs in the compute buffers of this context, they must be freed first
    GGML_ASSERT(ctx_children.empty());

    if (sched_child) {
        auto & children = ctx_parent->ctx_children;
        children.erase(std::remove(children.begin(), children.end(), this), children.end());
    }

    // when training, ggml_opt allocates extra buffers through the scheduler, so the sizes no longer match the expectation
    if (!model.no_alloc() && !opt_ctx) {
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            ggml_backend_t             backend = backend_ptrs[i];
            ggml_backend_buffer_type_t buft    = backend_buft[i];

            const size_t size_exp = backend_buf_exp_size[i];
            const size_t size_act = ggml_backend_sched_get_buffer_size(sched.get(), backend);
            if (size_exp == size_act) {
                LLAMA_LOG_DEBUG("%s: %10s compute buffer size is %8.4f MiB, matches expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            } else if ((sched_child || !ctx_children.empty()) && size_act > size_exp) {
                // shared compute buffers also fit the graphs of the parent or child contexts
                LLAMA_LOG_DEBUG("%s: %10s compute buffer size is %8.4f MiB, shared with the parent or child contexts, expectation %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            } else {
                LLAMA_LOG_WARN("%s: %10s compute buffer size of %8.4f MiB, does not match expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            }
        }
    }
    ggml_opt_free(opt_ctx);
}

bool llama_context::resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs) {
    const char * func = __func__;
    auto resolve = [&](const llm_fused_op_probe & probe, bool & enabled) {
        if (!enabled) {
            return;
        }

        const uint32_t n_tokens_probe = probe.n_tokens_per_seq*n_seqs;

        auto * gf = graph_reserve(n_tokens_probe, n_seqs, n_tokens_probe, mctx, true);
        if (!gf) {
            throw std::runtime_error(std::string("failed to reserve graph for ") + probe.name + " check");
        }

        bool device_mismatch = false;
        for (const auto & node : get_gf_res_reserve()->get_fused_nodes()) {
            if (node.op != probe.op) {
                continue;
            }

            GGML_ASSERT(node.il >= 0);

            ggml_backend_t backend_fused = ggml_backend_sched_get_tensor_backend(sched_cur(), node.tensor);
            ggml_backend_dev_t device_fused = backend_fused ? ggml_backend_get_device(backend_fused) : nullptr;

            // TODO: make this descriptor-specific; model.dev_layer() preserves the current behavior,
            // but is still wrong for cases like --no-kv-offload.
            ggml_backend_dev_t device_layer = model.dev_layer(node.il);

            // LLAMA_FUSED_HC_PRE_BOUNDARY=1: the HC pre at a device boundary is placed with its input on the other GPU;
            // the op is supported there, only its placement differs from the layer's
            static const bool hc_pre_boundary = getenv("LLAMA_FUSED_HC_PRE_BOUNDARY") != nullptr && atoi(getenv("LLAMA_FUSED_HC_PRE_BOUNDARY")) != 0;
            // a tensor-parallel group runs the op on its GPUs, so its meta device counts as one
            if (hc_pre_boundary && probe.op == LLM_FUSED_OP_DSV4_HC_PRE && device_fused != nullptr &&
                    (ggml_backend_dev_type(device_fused) == GGML_BACKEND_DEVICE_TYPE_GPU ||
                     ggml_backend_dev_type(device_fused) == GGML_BACKEND_DEVICE_TYPE_META)) {
                continue;
            }

            // ACCEL devices run ops of the CPU layers
            const bool is_cpu_accel = device_fused && device_layer &&
                ggml_backend_dev_type(device_fused) == GGML_BACKEND_DEVICE_TYPE_ACCEL &&
                ggml_backend_dev_type(device_layer) == GGML_BACKEND_DEVICE_TYPE_CPU;

            if (device_fused != device_layer && !is_cpu_accel) {
                LLAMA_LOG_WARN("%s: layer %d is assigned to device %s but %s "
                        "is assigned to device %s (usually due to missing support)\n",
                        func, node.il,
                        device_layer ? ggml_backend_dev_name(device_layer) : "none",
                        probe.name,
                        device_fused ? ggml_backend_dev_name(device_fused) : "none");
                device_mismatch = true;
                break;
            }
        }

        if (device_mismatch) {
            enabled = false;
            LLAMA_LOG_WARN("%s: %s not supported, set to disabled\n", func, probe.name);
        } else {
            enabled = true;
            LLAMA_LOG_INFO("%s: %s enabled\n", func, probe.name);
        }
    };

    bool fa_auto_disabled = false;
    if (cparams.auto_fa) {
        resolve(llm_fused_op_flash_attn_probe, cparams.flash_attn);
        cparams.auto_fa = false;
        fa_auto_disabled = !cparams.flash_attn;
    }

    // the fallback attends to the whole unified cache with a dense mask
    if (cparams.auto_fkvr) {
        cparams.fused_kv_rows = cparams.flash_attn;
        resolve(llm_fused_op_flash_attn_kv_rows_probe, cparams.fused_kv_rows);
        if (cparams.fused_kv_rows && cparams.kv_unified) {
            for (const auto & node : get_gf_res_reserve()->get_fused_nodes()) {
                if (node.op == LLM_FUSED_OP_FLASH_ATTN) {
                    kv_rows_active = false;
                    break;
                }
                if (node.op == LLM_FUSED_OP_FLASH_ATTN_KV_ROWS) {
                    kv_rows_active = true;
                }
            }
        }
        cparams.auto_fkvr = false;
    }

    if (cparams.auto_fhc) {
        LLAMA_LOG_INFO("%s: resolving fused DeepSeek V4 HC support:\n", func);
        resolve(llm_fused_op_dsv4_hc_pre_probe,  cparams.fused_dsv4_hc_pre);
        resolve(llm_fused_op_dsv4_hc_comb_probe, cparams.fused_dsv4_hc_comb);
        resolve(llm_fused_op_dsv4_hc_post_probe, cparams.fused_dsv4_hc_post);
        cparams.auto_fhc = false;
    }

    if (cparams.auto_ftkm) {
        LLAMA_LOG_INFO("%s: resolving fused top-k mask support:\n", func);
        resolve(llm_fused_op_top_k_mask_probe, cparams.fused_top_k_mask);
        cparams.auto_ftkm = false;
    }

    if (cparams.auto_fcdw) {
        resolve(llm_fused_op_conv_2d_dw_probe, cparams.fused_conv_2d_dw);
        cparams.auto_fcdw = false;
    }

    if (cparams.auto_fop) {
        resolve(llm_fused_op_out_prod_probe, cparams.fused_out_prod);
        cparams.auto_fop = false;
    }

    return fa_auto_disabled;
}

// LLAMA_GRAPH_SIZE_DUMP=N: the N largest compute tensors of each reserved prompt graph, by name across layers, so
// the term that limits a bigger -ub is visible without a device. Sizes, not liveness: the peak is below the sum.
static void llama_graph_size_dump(ggml_cgraph * gf, uint32_t n_tokens) {
    static const int n_top = [] {
        const char * e = getenv("LLAMA_GRAPH_SIZE_DUMP");
        return e != nullptr ? atoi(e) : 0;
    }();
    if (n_top <= 0) {
        return;
    }
    struct entry {
        std::string name;
        ggml_op     op       = GGML_OP_NONE;
        int         count    = 0;
        size_t      max      = 0;
        size_t      sum      = 0;
        bool        is_input = false;
    };
    std::unordered_map<std::string, entry> by_name;
    std::set<const ggml_tensor *> seen;
    size_t total = 0;
    auto add = [&](const ggml_tensor * t) {
        if (t == nullptr || t->buffer != nullptr || t->data != nullptr || t->view_src != nullptr || !seen.insert(t).second) {
            return;
        }
        std::string name = t->name;
        const size_t dash = name.rfind('-');
        if (dash != std::string::npos && dash + 1 < name.size() &&
                name.find_first_not_of("0123456789", dash + 1) == std::string::npos) {
            name.resize(dash);
        }
        if (name.empty()) {
            name = std::string("(") + ggml_op_desc(t) + ")";
        }
        const size_t nb = ggml_nbytes(t);
        entry & e = by_name[name];
        e.name      = name;
        e.op        = t->op;
        e.count    += 1;
        e.max       = std::max(e.max, nb);
        e.sum      += nb;
        e.is_input |= (t->flags & GGML_TENSOR_FLAG_INPUT) != 0;
        total      += nb;
    };
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        add(node);
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            add(node->src[j]);
        }
    }
    std::vector<entry> v;
    v.reserve(by_name.size());
    for (auto & kv : by_name) {
        v.push_back(kv.second);
    }
    std::sort(v.begin(), v.end(), [](const entry & a, const entry & b) { return a.max > b.max; });
    fprintf(stderr, "%s: [size-dump] n_tokens %u, %zu tensors, sum %.1f MiB (not the peak)\n", __func__, n_tokens,
            seen.size(), total/1048576.0);
    for (int i = 0; i < n_top && i < (int) v.size(); ++i) {
        const entry & e = v[i];
        fprintf(stderr, "%s: [size-dump] %-28s %-16s x%-4d max %9.1f MiB  %8.1f KiB/token  sum %9.1f MiB%s\n", __func__,
                e.name.c_str(), ggml_op_name(e.op), e.count, e.max/1048576.0, e.max/1024.0/n_tokens, e.sum/1048576.0,
                e.is_input ? "  input" : "");
    }
}

static int llama_graph_n_input_tensors(ggml_cgraph * gf) {
    std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>> users;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        if (node->flags & GGML_TENSOR_FLAG_INPUT) {
            users[node].push_back(node);
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            ggml_tensor * src = node->src[j];
            if (!src) {
                break;
            }
            if (src->flags & GGML_TENSOR_FLAG_INPUT) {
                users[src].push_back(node);
            }
        }
    }

    for (const auto & [tensor, nodes] : users) {
        GGML_ASSERT(tensor->op == GGML_OP_NONE);
        for (const ggml_tensor * node : nodes) {
            LLAMA_LOG_DEBUG("%s: input tensor '%32s' [%s, ne = { %5" PRId64 ", %5" PRId64 ", %5" PRId64 ", %5" PRId64 " }] is used by node '%s' (%s)\n",
                    __func__, tensor->name, ggml_type_name(tensor->type),
                    tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3],
                    node->name, ggml_op_name(node->op));
        }
    }

    return (int) users.size();
}

void llama_context::sched_new(const sched_params & params) {
    // reusing the scheduler avoids reallocating its buffers (incl. the compute buffers)
    if (sched && params.can_reuse(sched_params_cur)) {
        LLAMA_LOG_DEBUG("%s: reusing scheduler: max_nodes = %zu (current max_nodes = %zu)\n",
                __func__, params.max_nodes, sched_params_cur.max_nodes);
        return;
    }

    // a draft context becomes a child of its parent when its first scheduler is created
    llama_context * parent = sched == nullptr ? sched_shared_parent() : nullptr;

    // the children allocate their graphs in the compute buffers of this scheduler, and a child in the ones of its parent:
    // neither is replaced (only a pipeline parallelism fallback replaces a scheduler, and both run without it)
    GGML_ASSERT(!sched || (ctx_children.empty() && !sched_child));

    ggml_backend_sched_t sched_next = parent != nullptr
        ? ggml_backend_sched_new_child(parent->sched.get(),
                backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), params.max_nodes, params.parallel, params.op_offload)
        : ggml_backend_sched_new(
                backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), params.max_nodes, params.parallel, params.op_offload);

    graph_width_clear();
    sched.reset(sched_next);

    ggml_backend_sched_set_copy_callback(sched.get(), sched_copy_experts, this);
    ggml_backend_sched_set_realloc_callback(sched.get(), sched_graph_realloc, this);

    if (parent != nullptr) {
        sched_child = true;

        LLAMA_LOG_INFO("%s: sharing the compute buffers of the parent context\n", __func__);

        // the first reservation can grow the shared compute buffers
        sched_sync_family();
    }

    sched_params_cur = params;
}

std::vector<std::pair<ggml_backend_t, size_t>> llama_context::moe_cache_borrow_reserve(const llama_memory_context_i * mctx) {
    std::vector<std::pair<ggml_backend_t, size_t>> res;

    const std::vector<ggml_backend_t> backends = moe_cache->borrow_backends();
    if (backends.empty()) {
        return res;
    }

    // a decode step (one token per sequence) must be a small ubatch
    const uint32_t n_tokens = moe_cache->borrow_n_tokens();
    if (n_tokens == 0) {
        LLAMA_LOG_INFO("%s: the MoE cache does not use the compute buffer: every ubatch copies the host experts to the device\n", __func__);
        return res;
    }
    if (std::min(cparams.n_ctx, cparams.n_ubatch) <= n_tokens || cparams.n_seq_max > n_tokens) {
        LLAMA_LOG_INFO("%s: the MoE cache does not use the compute buffer: needs n_ubatch > %u and n_seq_max <= %u\n", __func__, n_tokens, n_tokens);
        return res;
    }

    // the buffers of the new scheduler are still empty, so this reserve gives the size that the small ubatches need
    // a ubatch of all the sequences works with a unified KV cache and with a stream per sequence, the size grows about linearly with its tokens
    const uint32_t n_seqs     = cparams.n_seq_max;
    const uint32_t n_measured = n_tokens/n_seqs*n_seqs;
    // without allocations, the reserve gives the sizes that the buffers would have
    std::vector<size_t> sizes(backend_ptrs.size(), 0);
    if (!graph_reserve(n_measured, n_seqs, std::min(n_measured, cparams.n_outputs_max), mctx, model.no_alloc(), model.no_alloc() ? sizes.data() : nullptr)) {
        LLAMA_LOG_WARN("%s: the MoE cache does not use the compute buffer: failed to reserve a small ubatch graph\n", __func__);
        return res;
    }
    for (ggml_backend_t backend : backends) {
        const size_t ib   = std::find(backend_ptrs.begin(), backend_ptrs.end(), backend) - backend_ptrs.begin();
        const size_t size = model.no_alloc() ? sizes[ib] : ggml_backend_sched_get_buffer_size(sched.get(), backend);
        res.emplace_back(backend, (size_t) ((uint64_t) size*n_tokens/n_measured));
    }
    return res;
}

// what sched_shared_parent needs of each of the two contexts
bool llama_context::sched_shareable() const {
    // also without allocations, where the MoE cache only tells what it would keep in the compute buffers
    if (moe_cache && moe_cache->borrow_size(nullptr) > 0) {
        return false;
    }

    {
        const char * env = getenv("LLAMA_SHARE_COMPUTE_BUFFERS");
        if (env && atoi(env) == 0) {
            return false;
        }
    }

    // pipeline parallelism keeps several copies of the split inputs in flight
    return !cparams.pipeline_parallel;
}

// a context with a parent (the target of a draft context: MTP, DFlash, Eagle3, a draft model) never computes at the same
// time as it, so it can allocate its graphs in the compute buffers of the parent
llama_context * llama_context::sched_shared_parent() const {
    llama_context * parent = ctx_parent;
    if (parent == nullptr) {
        return nullptr;
    }

    // a draft graph would overwrite the activations of a paused ubatch
    if (parent->yield_every > 0) {
        LLAMA_LOG_INFO("%s: the parent yields inside a ubatch, not sharing its compute buffers\n", __func__);
        return nullptr;
    }

    // a draft graph can overwrite the experts that the parent keeps between decode steps
    if (parent->moe_cache && parent->moe_cache->borrow_active()) {
        LLAMA_LOG_INFO("%s: the MoE cache uses the parent compute buffers, not sharing them\n", __func__);
        return nullptr;
    }

    if (!sched_shareable() || !parent->sched_shareable()) {
        return nullptr;
    }

    // the meta backend (split mode tensor) keeps the per-device tensors of a graph in the compute buffer and recycles them
    // when it builds another graph, so every allocation in a shared buffer would force both contexts to rebuild their graphs
    if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR || parent->get_model().split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        LLAMA_LOG_INFO("%s: split mode tensor, not sharing the parent compute buffers\n", __func__);
        return nullptr;
    }

    bool ok = parent->sched != nullptr && parent->backend_ptrs.size() == backend_ptrs.size();

    for (size_t i = 0; ok && i < backend_ptrs.size(); i++) {
        ok = ggml_backend_get_device(backend_ptrs[i]) == ggml_backend_get_device(parent->backend_ptrs[i]) &&
            backend_buft[i] == parent->backend_buft[i];
    }

    if (!ok) {
        LLAMA_LOG_INFO("%s: the parent context uses other backends, not sharing its compute buffers\n", __func__);
        return nullptr;
    }

    return parent;
}

void llama_context::sched_sync_family() {
    llama_context * root = sched_child ? ctx_parent : this;
    if (root != this) {
        ggml_backend_sched_synchronize(root->sched.get());
    }
    for (llama_context * child : root->ctx_children) {
        if (child != this) {
            ggml_backend_sched_synchronize(child->sched.get());
        }
    }
}

void llama_context::sched_reserve() {
    // the contexts that share the compute buffers must be done with them, before this context uses or grows them
    sched_sync_family();

    if (!sched_need_reserve) {
        return;
    }

    sched_need_reserve = false;

    backend_buf_seq_cost_valid = false; // [seq-max] measured against the reserve below
    backend_buf_ctx_cost_valid = false; // [pool] likewise

    LLAMA_LOG_INFO("%s: reserving ...\n", __func__);

    synchronize();

    const int64_t t_start_us = ggml_time_us();

    const uint32_t n_seqs = cparams.n_seq_max;
    const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);

    const size_t max_nodes = this->graph_max_nodes();

    LLAMA_LOG_DEBUG("%s: max_nodes = %zu\n", __func__, max_nodes);

    gf_res_prev_active = nullptr;
    graph_width_clear();

    gf_res_reserve->set_max_nodes(max_nodes);
    gf_res_reserve->reset();
    for (auto & res : gf_res_prev) {
        res->set_max_nodes(max_nodes);
        res->reset();
    }

    // with the MoE cache only the first reserve creates the scheduler (no pipeline parallelism), the later ones reuse it
    const bool sched_created = !sched;

    sched_new({
        /*.max_nodes  =*/ max_nodes,
        /*.parallel   =*/ cparams.pipeline_parallel,
        /*.op_offload =*/ cparams.op_offload,
    });

    llama_memory_context_ptr mctx;
    if (memory) {
        LLAMA_LOG_DEBUG("%s: reserving full memory module\n", __func__);
        mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory module");
        }
    }

    // avoid reserving graphs with zero outputs - assume one output per sequence
    const int n_outputs = n_seqs;

    LLAMA_LOG_DEBUG("%s: worst-case: n_tokens = %d, n_seqs = %d, n_outputs = %d\n", __func__, n_tokens, n_seqs, n_outputs);

    // auto flash attention is resolved only in the first reserve, before anything is stored in the memory
    const bool fa_auto_disabled = resolve_fused_ops(mctx.get(), n_seqs);

    // the memory was created before auto flash attention was resolved, with V laid out for flash attention;
    // without it that layout costs a full V transpose per layer and token, so recreate the (still empty) memory
    if (fa_auto_disabled && memory) {
        LLAMA_LOG_INFO("%s: flash attention disabled, recreating the memory with transposed V\n", __func__);
        mctx.reset();
        memory.reset();
        memory.reset(model.create_memory(params_mem, cparams));
        if (memory) {
            memory->on_seq_gone = [this](llama_seq_id seq_id) { mem_storage_drop(seq_id); };
            memory->on_seq_kept = [this](llama_seq_id seq_id) { mem_storage_keep(seq_id); };
        }
        mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory module");
        }
    }

    // only the recreate above uses the memory parameters
    params_mem.mem_other = nullptr;

    // the MoE cache borrows the part of the compute buffer that only the large ubatches use
    // only the main decoder uses the borrowed layers
    // without allocations nothing is borrowed, the cache only tells what it would borrow (see llama_get_moe_cache_borrow_size)
    std::vector<std::pair<ggml_backend_t, size_t>> borrow_need;
    if (sched_created && !sched_child && moe_cache && memory && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && !cparams.training) {
        borrow_need = moe_cache_borrow_reserve(mctx.get());
    }

    // reserve worst-case graph
    int n_splits_pp        = -1;
    int n_nodes_pp         = -1;
    int n_inputs_pp        = -1;
    int n_input_tensors_pp = -1;

    int n_splits_tg        = -1;
    int n_nodes_tg         = -1;
    int n_inputs_tg        = -1;
    int n_input_tensors_tg = -1;

    const uint32_t n_outputs_pp = std::min(n_tokens, cparams.n_outputs_max);

    // reserve pp (prompt processing) graph first so that buffers are only allocated once
    {
        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(),
                model.no_alloc(), model.no_alloc() ? backend_buf_exp_size.data() : nullptr);
        if (!gf) {
            if (cparams.pipeline_parallel) {
                LLAMA_LOG_WARN("%s: compute buffer allocation failed, retrying without pipeline parallelism\n", __func__);
                cparams.pipeline_parallel = false;
                sched_new({
                    /*.max_nodes  =*/ max_nodes,
                    /*.parallel   =*/ false,
                    /*.op_offload =*/ cparams.op_offload,
                });
                gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get());
            }
            if (!gf) {
                throw std::runtime_error("failed to allocate compute pp buffers");
            }
        }

        n_splits_pp        = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_pp         = ggml_graph_n_nodes(gf);
        n_inputs_pp        = get_gf_res_reserve()->inputs.size();
        n_input_tensors_pp = this->n_input_tensors;

        graph_has_logits = get_gf_res_reserve()->get_logits() != nullptr;
    }

    // [ub-depth] a full-depth seat runs smaller ubatches over the whole view: reserve that shape too, the pp reserve
    // above only reaches the capped depth. before the MoE cache borrow: it must see the larger buffer
    if (const auto * dsv4 = dynamic_cast<const llama_kv_cache_dsv4 *>(memory.get())) {
        const uint32_t n_ub_full = dsv4->get_ub_full_depth();
        if (n_ub_full < n_tokens) {
            auto * gf = graph_reserve(n_ub_full, std::min(n_seqs, n_ub_full), std::min(n_ub_full, n_outputs_pp), mctx.get(), model.no_alloc());
            if (!gf) {
                throw std::runtime_error("failed to allocate compute buffers for the full-depth ubatch");
            }
        }
    }

    // the margin covers the small graphs that need more than the measured one, and the alignment and padding of the banks
    for (const auto & [backend, need] : borrow_need) {
        const size_t ib     = std::find(backend_ptrs.begin(), backend_ptrs.end(), backend) - backend_ptrs.begin();
        const size_t have   = model.no_alloc() ? backend_buf_exp_size[ib] : ggml_backend_sched_get_buffer_size(sched.get(), backend);
        const size_t margin = need/4;
        LLAMA_LOG_INFO("%s: %s compute buffer = %.2f MiB, the small ubatches need %.2f MiB + %.2f MiB margin\n", __func__,
                ggml_backend_name(backend), have/1024.0/1024.0, need/1024.0/1024.0, margin/1024.0/1024.0);
        moe_cache->borrow(backend, have > need + margin ? have - need - margin : 0, model.no_alloc());
    }

    // fill the MoE cache after borrowing, before the first graph; no_alloc probes skip it
    if (sched_created && !sched_child && moe_cache && memory &&
            cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && !cparams.training && !model.no_alloc()) {
        moe_cache->warmup();
    }

    // reserve with tg (token generation) graph to get the number of splits and nodes
    if (cparams.training) {
        // no tg graph for training
        n_splits_tg = n_splits_pp;
        n_nodes_tg  = n_nodes_pp;
    } else {
        auto * gf = graph_reserve(n_seqs, n_seqs, n_seqs, mctx.get(), model.no_alloc());
        if (!gf) {
            throw std::runtime_error("failed to allocate compute tg buffers");
        }

        n_splits_tg        = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_tg         = ggml_graph_n_nodes(gf);
        n_inputs_tg        = get_gf_res_reserve()->inputs.size();
        n_input_tensors_tg = this->n_input_tensors;
    }

    // reserve again with pp graph to avoid ggml-alloc reallocations during inference
    {
        // TODO: the worst case graph is not always reached for `n_seqs > 1`
        //       need to implement a more robust mechanism that tries a few different inputs and analyzes the results
        ggml_cgraph * gf = nullptr;
        switch (model.arch) {
            case LLM_ARCH_KIMI_LINEAR:
            case LLM_ARCH_MINIMAX_01:
                // [TAG_RESERVE_DIAG_DECAY]
                // the `inp_diag_decay` tensor size scales with `n_seq_tokens^2` which
                // makes `n_seqs == 1` use more memory for the compute graph compared to `n_seqs > 1`
                gf = graph_reserve(n_tokens, 1,      n_outputs_pp, mctx.get(), model.no_alloc());
                break;
            default:
                gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(), model.no_alloc());
        };

        if (!gf) {
            throw std::runtime_error("failed to allocate compute pp buffers");
        }
    }

    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
        ggml_backend_t             backend = backend_ptrs[i];
        ggml_backend_buffer_type_t buft    = backend_buft[i];
        if (!model.no_alloc()) {
            backend_buf_exp_size[i] = ggml_backend_sched_get_buffer_size(sched.get(), backend);
        }
        if (backend_buf_exp_size[i] > 1) {
            LLAMA_LOG_INFO("%s: %10s compute buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buft_name(buft),
                    backend_buf_exp_size[i] / 1024.0 / 1024.0);
        }
    }

    if (!model.no_alloc() && cparams.n_ctx >= n_ctx_ceil) {
        if (cparams.n_ctx > n_ctx_ceil || backend_buf_size_ceil.size() != backend_buf_exp_size.size()) {
            backend_buf_size_ceil.assign(backend_buf_exp_size.size(), 0);
        }
        n_ctx_ceil = cparams.n_ctx;
        for (size_t i = 0; i < backend_buf_exp_size.size(); ++i) {
            backend_buf_size_ceil[i] = std::max(backend_buf_size_ceil[i], backend_buf_exp_size[i]);
        }
    }

    {
        const bool diff = n_nodes_pp != n_nodes_tg || n_splits_pp != n_splits_tg ||
                          n_inputs_pp != n_inputs_tg || n_input_tensors_pp != n_input_tensors_tg;

        const auto val = [diff](int v_pp, int v_tg) -> std::string {
            return diff ? format("%d / %d", v_pp, v_tg) : format("%d", v_pp);
        };

        LLAMA_LOG_INFO("%s: graph%s: nodes = %s, splits = %s, input objects = %s, input tensors = %s\n",
                __func__,
                diff ? format(" (pp bs=%d, tg bs=%d)", n_tokens, n_seqs).c_str() : "",
                val(n_nodes_pp, n_nodes_tg).c_str(),
                val(n_splits_pp, n_splits_tg).c_str(),
                val(n_inputs_pp, n_inputs_tg).c_str(),
                val(n_input_tensors_pp, n_input_tensors_tg).c_str());
    }

    const int64_t t_end_us = ggml_time_us();

    LLAMA_LOG_INFO("%s: reserve took %.2f ms, sched copies = %d\n",
            __func__, (t_end_us - t_start_us)/1000.0, ggml_backend_sched_get_n_copies(sched.get()));
}

void llama_context::synchronize() {
    if (!sched) {
        return;
    }

    ggml_backend_sched_synchronize(sched.get());

    // FIXME: if multiple single tokens are evaluated without a synchronization,
    // the stats will be added to the prompt evaluation stats
    // this should only happen when using batch size 1 to evaluate a batch

    // add the evaluation to the stats
    if (n_queued_tokens == 1) {
        if (!cparams.no_perf) {
            t_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_eval++;
    } else if (n_queued_tokens > 1) {
        if (!cparams.no_perf) {
            t_p_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_p_eval += n_queued_tokens;
    }

    // get a more accurate load time, upon first eval
    if (n_queued_tokens > 0 && !has_evaluated_once) {
        t_load_us = ggml_time_us() - t_start_us;
        has_evaluated_once = true;
    }

    n_queued_tokens = 0;
    t_compute_start_us = 0;
}

const llama_model & llama_context::get_model() const {
    return model;
}

const llama_cparams & llama_context::get_cparams() const {
    return cparams;
}

ggml_backend_sched_t llama_context::get_sched() const {
    return sched.get();
}

uint32_t llama_context::n_ctx() const {
    return cparams.n_ctx;
}

uint32_t llama_context::n_ctx_seq() const {
    return cparams.n_ctx_seq;
}

uint32_t llama_context::n_batch() const {
    return cparams.n_batch;
}

uint32_t llama_context::n_ubatch() const {
    return cparams.n_ubatch;
}

uint32_t llama_context::n_seq_max() const {
    return cparams.n_seq_max;
}

// [seq-max] The ceiling is not fixed for the life of the context: llama_memory_recurrent charges every id
// its full state at allocation (GLM-5.3-Flash: 436.7 MiB per id, measured), so a startup ceiling pays for
// sequences that may never exist and a low one caps how many can be resident. This grows or shrinks the
// per-sequence memory and re-reserves the worst-case compute graph for the new n_seqs - now, not at the
// next decode, so an allocation failure is rolled back and reported here instead of surfacing as a
// compute error on somebody's batch. Only with a unified KV cache: one stream per id would need every
// K/V tensor reallocated. The caller guarantees no batch is in flight.
bool llama_context::set_n_seq_max(uint32_t n_seq_max_new) {
    // [layer-yield] a paused graph holds the buffers this would reallocate
    if (yield_depth > 0) {
        LLAMA_LOG_WARN("%s: refused inside a layer-yield pause\n", __func__);
        return false;
    }
    const uint32_t n_seq_max_cur = cparams.n_seq_max;

    if (n_seq_max_new == n_seq_max_cur) {
        return true;
    }

    if (n_seq_max_new < 1 || n_seq_max_new > LLAMA_MAX_SEQ) {
        LLAMA_LOG_ERROR("%s: n_seq_max = %u is out of range [1, %d]\n", __func__, n_seq_max_new, LLAMA_MAX_SEQ);
        return false;
    }

    if (!cparams.kv_unified) {
        LLAMA_LOG_ERROR("%s: the sequence ceiling can only change with a unified KV cache\n", __func__);
        return false;
    }

    if (!memory) {
        LLAMA_LOG_ERROR("%s: no memory module\n", __func__);
        return false;
    }

    synchronize();

    if (!memory->seq_max_resize(n_seq_max_new)) {
        LLAMA_LOG_ERROR("%s: the memory module refused n_seq_max = %u\n", __func__, n_seq_max_new);

        // A refusal can still have MOVED the state: when the module had to free its buffers before it
        // failed, it rebuilt the previous size in fresh ones (on the device, or in host memory). The graph
        // kept for reuse holds the old tensor pointers, and the next decode would read freed memory
        // through them - measured as a SIGSEGV/SIGABRT on the first decode after a refused raise, on
        // both a recurrent and a hybrid model. Re-reserve: it rebuilds the graph and costs a fraction of
        // a second on a refusal, which is rare.
        sched_need_reserve = true;
        try {
            sched_reserve();
        } catch (const std::exception & e) {
            LLAMA_LOG_ERROR("%s: re-reserving compute buffers after the refusal failed (%s); left for the next decode\n", __func__, e.what());
            sched_need_reserve = true;
        }

        return false;
    }

    cparams.n_seq_max = n_seq_max_new;

    // ids at or above the new ceiling can never hold a row again, so a sampler bound for one of them is dead
    // weight the reserve still sizes chains for; a later raise binds a fresh chain for the new ids
    for (auto it = sampling.samplers.begin(); it != sampling.samplers.end(); ) {
        if (it->first >= 0 && (uint32_t) it->first < n_seq_max_new) {
            ++it;
            continue;
        }

        llama_sampler * old = it->second;
        it = sampling.samplers.erase(it);

        const bool still_bound = std::any_of(sampling.samplers.begin(), sampling.samplers.end(),
                [old](const auto & entry) { return entry.second == old; });

        if (!still_bound) {
            llama_sampler_backend_uninit(old);
        }
    }

    // output_reserve() asserts max(n_outputs, n_seq_max) <= n_outputs_max, and callers size n_outputs_max
    // by the ceiling they started with (the server: n_seq_max * outputs per sequence). Widen it with the
    // ceiling; the output buffer grows on demand in output_reserve() and the reserve below covers the graph.
    const uint32_t n_outputs_max_cur = cparams.n_outputs_max;
    cparams.n_outputs_max = std::max(cparams.n_outputs_max, n_seq_max_new * std::max(1u, cparams.n_outputs_max_per_seq));

    sched_need_reserve = true;
    try {
        sched_reserve();
    } catch (const std::exception & e) {
        LLAMA_LOG_ERROR("%s: reserving compute buffers for n_seq_max = %u failed (%s), rolling back to %u\n",
                __func__, n_seq_max_new, e.what(), n_seq_max_cur);

        cparams.n_seq_max     = n_seq_max_cur;
        cparams.n_outputs_max = n_outputs_max_cur;

        bool back = false;
        try {
            // the new ids are empty, so this cannot refuse for state; an allocation can fail here, and then
            // the module has rebuilt its previous buffers (on the device or, failing that, in host memory)
            back = memory->seq_max_resize(n_seq_max_cur);
        } catch (const std::exception & e2) {
            LLAMA_LOG_ERROR("%s: the memory module threw returning to %u ids: %s\n", __func__, n_seq_max_cur, e2.what());
        }
        if (!back) {
            LLAMA_LOG_ERROR("%s: the memory module could not return to %u ids\n", __func__, n_seq_max_cur);
        }

        // this configuration fitted before the call. If it does not now, say so and leave the reserve
        // pending: the next decode retries it and reports its own failure - the caller of a REFUSED raise
        // must never see a throw, that is how a server dies on a ceiling probe.
        sched_need_reserve = true;
        try {
            sched_reserve();
        } catch (const std::exception & e2) {
            LLAMA_LOG_ERROR("%s: re-reserving compute buffers for n_seq_max = %u failed after the rollback (%s); left for the next decode\n",
                    __func__, n_seq_max_cur, e2.what());
            sched_need_reserve = true;
        }

        return false;
    }

    // the MTP draft reads one h row per sequence at n_batch + seq_id; the rows are rewritten each round
    if (h_nextn_dev && h_nextn_dev->ne[1] < (int64_t) (cparams.n_batch + cparams.n_seq_max)) {
        h_nextn_dev_alloc();
    }

    LLAMA_LOG_INFO("%s: n_seq_max %u -> %u\n", __func__, n_seq_max_cur, n_seq_max_new);

    return true;
}

// [seq-max] ggml_gallocr_reserve_n_impl(no_alloc = true) frees a live buffer it finds too small, so the
// dry run goes through a scheduler of its own. graph_reserve() works on this->sched, hence the swap.
// Valid for n_seqs <= the memory's current ceiling: the reserve graph views the memory's state rows
// for n_seqs sequences and cannot be built for more rows than exist.
bool llama_context::compute_size_at(uint32_t n_seqs, std::vector<size_t> & sizes, uint32_t n_kv_limit) {
    if (!memory || n_seqs < 1 || n_seqs > cparams.n_seq_max) {
        return false;
    }

    synchronize();

    // [pool] the dry run may pretend the pool is smaller than it is (never larger: the reserve graph
    // views the real tensors); reset on every way out
    memory->set_n_kv_limit(n_kv_limit);
    struct limit_reset { llama_memory_i * m; ~limit_reset() { m->set_n_kv_limit(0); } } limit_reset_guard { memory.get() };

    const uint32_t n_tokens  = std::min(cparams.n_ctx, cparams.n_ubatch);
    const size_t   max_nodes = this->graph_max_nodes();

    ggml_backend_sched_ptr sched_tmp(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), max_nodes, cparams.pipeline_parallel, cparams.op_offload));
    if (!sched_tmp) {
        return false;
    }

    graph_width_clear();
    std::swap(sched, sched_tmp);

    bool ok = false;
    try {
        auto mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory module");
        }

        const uint32_t n_outputs_pp = std::min(n_tokens, cparams.n_outputs_max);

        std::vector<size_t> sizes_pp(backend_ptrs.size(), 0);
        std::vector<size_t> sizes_tg(backend_ptrs.size(), 0);

        ok = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(), true, sizes_pp.data()) != nullptr &&
             graph_reserve(n_seqs,   n_seqs, n_seqs,       mctx.get(), true, sizes_tg.data()) != nullptr;

        if (ok) {
            sizes.resize(backend_ptrs.size());
            for (size_t i = 0; i < backend_ptrs.size(); ++i) {
                sizes[i] = std::max(sizes_pp[i], sizes_tg[i]);
            }
            if (getenv("LLAMA_SEQ_COST_DEBUG")) {
                for (size_t i = 0; i < backend_ptrs.size(); ++i) {
                    LLAMA_LOG_WARN("%s: [seq-cost] n_seqs %u %s: pp %.1f MiB, tg %.1f MiB, reserved now %.1f MiB\n", __func__, n_seqs,
                            ggml_backend_buft_name(backend_buft[i]), sizes_pp[i] / 1048576.0, sizes_tg[i] / 1048576.0,
                            backend_buf_exp_size[i] / 1048576.0);
                }
            }
        }
    } catch (const std::exception & e) {
        LLAMA_LOG_ERROR("%s: %s\n", __func__, e.what());
        ok = false;
    }

    graph_width_clear();
    std::swap(sched, sched_tmp);

    // graph_reserve() reset gf_res_prev: the next decode rebuilds its graph once, nothing else is affected
    return ok;
}

size_t llama_context::seq_cost_projection(size_t i, uint32_t n_seq_max_new) const {
    if (!backend_buf_seq_cost_valid || i >= backend_buf_size_cur.size() || n_seq_max_new < cparams.n_seq_max) {
        return 0;
    }
    return backend_buf_size_cur[i] + backend_buf_seq_cost[i] * (n_seq_max_new - cparams.n_seq_max);
}

// [seq-max] What one more sequence costs, asked of THIS model: the per-sequence memory exactly (the
// recurrent module knows its rows; a unified attention cache adds nothing), plus the compute buffer's
// marginal cost measured here - the reserved size against a dry run one sequence below. Unknown, and
// reported as nothing, at a ceiling of 1 or when the dry run cannot be made.
std::map<ggml_backend_buffer_type_t, size_t> llama_context::seq_max_cost(uint32_t n_seq_max_new, bool & ok) {
    std::map<ggml_backend_buffer_type_t, size_t> res;

    const uint32_t n_seq_max_cur = cparams.n_seq_max;

    // n_outputs_max is no bound here: set_n_seq_max() widens it with the ceiling
    ok = memory && cparams.kv_unified && n_seq_max_new >= 1 && n_seq_max_new <= LLAMA_MAX_SEQ;
    if (!ok || n_seq_max_new <= n_seq_max_cur) {
        return res;
    }

    res = memory->seq_max_cost(n_seq_max_new);
    if (getenv("LLAMA_SEQ_COST_DEBUG")) {
        for (const auto & [buft, b] : res) {
            LLAMA_LOG_WARN("%s: [seq-cost] memory part for %u -> %u: %s %.1f MiB\n", __func__, n_seq_max_cur, n_seq_max_new,
                    ggml_backend_buft_name(buft), b / 1048576.0);
        }
    }

    if (n_seq_max_cur >= 2 && !model.no_alloc()) {
        // the marginal compute cost is measured between two dry runs at the current ceiling and one below; the
        // buffer may already hold more (reserved at a higher ceiling at load), so only the excess over it is a cost
        if (!backend_buf_seq_cost_valid) {
            std::vector<size_t> at_cur;
            std::vector<size_t> at_prev;
            if (compute_size_at(n_seq_max_cur, at_cur) && compute_size_at(n_seq_max_cur - 1, at_prev)) {
                backend_buf_seq_cost.assign(backend_ptrs.size(), 0);
                backend_buf_size_cur = at_cur;
                for (size_t i = 0; i < backend_ptrs.size(); ++i) {
                    if (at_cur[i] > at_prev[i]) {
                        backend_buf_seq_cost[i] = at_cur[i] - at_prev[i];
                    }
                }
                backend_buf_seq_cost_valid = true;
            }
        }
        if (backend_buf_seq_cost_valid) {
            for (size_t i = 0; i < backend_ptrs.size(); ++i) {
                const size_t need = seq_cost_projection(i, n_seq_max_new);
                size_t have = ggml_backend_sched_get_buffer_size(sched.get(), backend_ptrs[i]);
                // a child allocates in its parent's buffers: whatever the parent's projection asks for is counted there
                if (sched_child && ctx_parent != nullptr && ctx_parent->backend_buf_seq_cost_valid &&
                        i < ctx_parent->backend_ptrs.size()) {
                    have = std::max(have, ctx_parent->seq_cost_projection(i, n_seq_max_new));
                }
                if (need > have) {
                    res[backend_buft[i]] += need - have;
                }
            }
        }
    }

    return res;
}

// [pool] The cell count is not fixed for the life of the context either: -c sizes the KV pool once, by
// OOM-bisection before any conversation exists, and every cell nobody uses is memory a sequence id could
// have had (GLM-5.3-Flash: 1 GiB is 54,613 cells or four more sequences). This grows or shrinks the pool
// of every attention cache, keeping every live cell, and re-reserves the worst-case compute graph for the
// new n_kv - now, so an allocation failure is rolled back and reported here. Unified only, as the
// ceiling is. The caller guarantees no batch is in flight.
bool llama_context::set_n_ctx(uint32_t n_ctx_new) {
    // [layer-yield] a paused graph holds the buffers this would reallocate
    if (yield_depth > 0) {
        LLAMA_LOG_WARN("%s: refused inside a layer-yield pause\n", __func__);
        return false;
    }
    const uint32_t n_ctx_cur = cparams.n_ctx;

    n_ctx_new = GGML_PAD(n_ctx_new, 256);

    // a report describes the resize that ran, never the one before it
    resize_report_str.clear();

    if (n_ctx_new == n_ctx_cur) {
        return true;
    }

    // [pool] the two costs that are this context's own rather than the memory's: draining the device before
    // any tensor moves, and re-reserving the worst-case graph for the new n_kv. Published with the memory's
    // phases so a slow resize names the phase, not just the total.
    const int64_t t_all = ggml_time_us();
    int64_t us_sync = 0;
    int64_t us_sched = 0;
    auto publish = [&](uint32_t n_to) {
        char buf[256];
        const int n = snprintf(buf, sizeof(buf), "resize %u->%u wall=%.1fms sync=%.1fms sched=%.1fms",
                n_ctx_cur, n_to, (ggml_time_us() - t_all) / 1000.0, us_sync / 1000.0, us_sched / 1000.0);
        GGML_ASSERT(n > 0 && (size_t) n < sizeof(buf));

        resize_report_str = buf;

        const std::string mem = memory ? memory->n_ctx_resize_report() : std::string();
        if (!mem.empty()) {
            resize_report_str += ' ';
            resize_report_str += mem;
        }
    };

    if (n_ctx_new < cparams.n_batch) {
        LLAMA_LOG_ERROR("%s: n_ctx = %u is below n_batch = %u\n", __func__, n_ctx_new, cparams.n_batch);
        return false;
    }

    if (!cparams.kv_unified) {
        LLAMA_LOG_ERROR("%s: the cell count can only change with a unified KV cache\n", __func__);
        return false;
    }

    if (!memory) {
        LLAMA_LOG_ERROR("%s: no memory module\n", __func__);
        return false;
    }

    const int64_t t_sync = ggml_time_us();
    synchronize();
    us_sync = ggml_time_us() - t_sync;

    if (!memory->n_ctx_resize(n_ctx_new)) {
        LLAMA_LOG_ERROR("%s: the memory module refused n_ctx = %u\n", __func__, n_ctx_new);

        // as in set_n_seq_max: a refusal can have MOVED the tensors (rebuilt in place, or in host memory),
        // and the graph kept for reuse holds the old pointers
        sched_need_reserve = true;
        const int64_t t_sched = ggml_time_us();
        try {
            sched_reserve();
        } catch (const std::exception & e) {
            LLAMA_LOG_ERROR("%s: re-reserving compute buffers after the refusal failed (%s); left for the next decode\n", __func__, e.what());
            sched_need_reserve = true;
        }
        us_sched = ggml_time_us() - t_sched;

        publish(n_ctx_cur);

        return false;
    }

    cparams.n_ctx     = n_ctx_new;
    cparams.n_ctx_seq = n_ctx_new; // unified: every sequence may use the whole pool

    sched_need_reserve = true;
    const int64_t t_sched = ggml_time_us();
    try {
        sched_reserve();
    } catch (const std::exception & e) {
        us_sched = ggml_time_us() - t_sched; // the reserve that failed also cost its time
        LLAMA_LOG_ERROR("%s: reserving compute buffers for n_ctx = %u failed (%s), rolling back to %u\n",
                __func__, n_ctx_new, e.what(), n_ctx_cur);

        cparams.n_ctx     = n_ctx_cur;
        cparams.n_ctx_seq = n_ctx_cur;

        bool back = false;
        try {
            // every live cell fitted in n_ctx_cur a moment ago, so this cannot refuse for cells; an
            // allocation can fail, and then the module has rebuilt its tensors where it could
            back = memory->n_ctx_resize(n_ctx_cur);
        } catch (const std::exception & e2) {
            LLAMA_LOG_ERROR("%s: the memory module threw returning to %u cells: %s\n", __func__, n_ctx_cur, e2.what());
        }
        if (!back) {
            LLAMA_LOG_ERROR("%s: the memory module could not return to %u cells\n", __func__, n_ctx_cur);
        }

        sched_need_reserve = true;
        const int64_t t_sched2 = ggml_time_us();
        try {
            sched_reserve();
        } catch (const std::exception & e2) {
            LLAMA_LOG_ERROR("%s: re-reserving compute buffers for n_ctx = %u failed after the rollback (%s); left for the next decode\n",
                    __func__, n_ctx_cur, e2.what());
            sched_need_reserve = true;
        }
        us_sched += ggml_time_us() - t_sched2;

        publish(n_ctx_cur);

        return false;
    }
    us_sched = ggml_time_us() - t_sched;

    LLAMA_LOG_INFO("%s: n_ctx %u -> %u\n", __func__, n_ctx_cur, n_ctx_new);

    publish(n_ctx_new);

    return true;
}

// [pool] What one more cell costs, asked of THIS model: the KV rows exactly (every attention cache knows
// its bytes per cell), plus the compute buffers' marginal cost measured here - the reserved size against
// a dry run at half the pool, per cell. The compute term is what the KQ mask, the indexer's scores and
// everything else sized by n_kv add; it is not small (GLM at 327,680 cells: hundreds of MiB).
std::map<ggml_backend_buffer_type_t, size_t> llama_context::n_ctx_cost(uint32_t n_ctx_new, bool & ok) {
    std::map<ggml_backend_buffer_type_t, size_t> res;

    const uint32_t n_ctx_cur = cparams.n_ctx;

    n_ctx_new = GGML_PAD(n_ctx_new, 256);

    ok = memory && cparams.kv_unified;
    if (!ok || n_ctx_new <= n_ctx_cur) {
        return res;
    }

    res = memory->n_ctx_cost(n_ctx_new);

    if (!model.no_alloc()) {
        if (!backend_buf_ctx_cost_valid) {
            const uint32_t n_kv_half = std::max(256u, GGML_PAD(n_ctx_cur / 2, 256));
            std::vector<size_t> sizes;
            if (n_kv_half < n_ctx_cur && compute_size_at(cparams.n_seq_max, sizes, n_kv_half)) {
                backend_buf_ctx_cost.assign(backend_ptrs.size(), 0.0);
                for (size_t i = 0; i < backend_ptrs.size(); ++i) {
                    if (backend_buf_exp_size[i] > sizes[i]) {
                        backend_buf_ctx_cost[i] = (double) (backend_buf_exp_size[i] - sizes[i]) / (n_ctx_cur - n_kv_half);
                    }
                }
                backend_buf_ctx_cost_valid = true;
            }
        }
        if (backend_buf_ctx_cost_valid) {
            // a slope measured between n/2 and n at a small pool is dominated by fixed costs, and stretched
            // over a large grow it refused a 164k-cell restore with 45 GB free; within the ceiling measured
            // at creation the line through the two real sizes bounds it
            const bool have_ceil = n_ctx_ceil > n_ctx_cur && n_ctx_new <= n_ctx_ceil &&
                                   backend_buf_size_ceil.size() == backend_ptrs.size();
            for (size_t i = 0; i < backend_ptrs.size(); ++i) {
                if (backend_buf_ctx_cost[i] <= 0) {
                    continue;
                }
                double cost = backend_buf_ctx_cost[i] * (n_ctx_new - n_ctx_cur);
                if (have_ceil) {
                    const double span = backend_buf_size_ceil[i] > backend_buf_exp_size[i] ?
                            (double) (backend_buf_size_ceil[i] - backend_buf_exp_size[i]) : 0.0;
                    const double line = span * (double) (n_ctx_new - n_ctx_cur) / (double) (n_ctx_ceil - n_ctx_cur);
                    cost = std::min(cost, line);
                }
                res[backend_buft[i]] += (size_t) cost;
            }
        }
    }

    return res;
}

uint32_t llama_context::n_threads() const {
    return cparams.n_threads;
}

uint32_t llama_context::n_threads_batch() const {
    return cparams.n_threads_batch;
}

llama_memory_t llama_context::get_memory() const {
    return memory.get();
}

bool llama_context::memory_update(bool optimize) {
    if (!memory) {
        return false;
    }

    {
        const auto mctx = memory->init_update(this, optimize);
        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                    // noop
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    // no updates need to be performed
                    return false;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: failed to prepare memory update\n", __func__);
                    return false;
                }
        }

        // reset the previous graph results to make sure that they won't be reused
        // TODO: make mctx->apply() report if a graph reserve is needed, then reset graph results only if the memory module reset the scheduler
        for (auto & res : gf_res_prev) {
            res->reset();
        }
        gf_res_prev_active = nullptr;
        graph_width_clear();

        // the memory update graphs use the compute buffer without the MoE cache banks
        if (moe_cache) {
            moe_cache->borrow_invalidate();
        }

        memory->epoch.bump(-1);   // [stream] a shift or a move changes every sequence's cells
        if (!mctx->apply()) {
            LLAMA_LOG_ERROR("%s: failed to apply memory update\n", __func__);
        }
    }

    // if the memory module did any computation, we have to reserve a new worst-case graph
    {
        const auto mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory context");
        }

        const uint32_t n_seqs = cparams.n_seq_max;
        const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);

        const uint32_t n_outputs_max = std::min(n_tokens, cparams.n_outputs_max);

        std::vector<size_t> sizes_prev;
        for (ggml_backend_t backend : backend_ptrs) {
            sizes_prev.push_back(ggml_backend_sched_get_buffer_size(sched.get(), backend));
        }

        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_max, mctx.get());
        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to reserve graph after the memory update\n", __func__);
        }

        // the memory module can raise its worst case with an update
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            const size_t size = ggml_backend_sched_get_buffer_size(sched.get(), backend_ptrs[i]);
            if (size > sizes_prev[i]) {
                backend_buf_exp_size[i] = size;
                LLAMA_LOG_INFO("%s: %10s compute buffer size = %8.2f MiB\n", __func__,
                        ggml_backend_buft_name(backend_buft[i]), size / 1024.0 / 1024.0);
            }
        }
    }

    return true;
}

enum llama_pooling_type llama_context::pooling_type() const {
    return cparams.pooling_type;
}

float * llama_context::get_logits() {
    output_reorder();

    return logits.data;
}

int64_t llama_context::output_resolve_row(int32_t i) const {
    int64_t j = -1;

    // support negative indices (last output row)
    if (i < 0) {
        j = n_outputs + i;
        if (j < 0) {
            throw std::runtime_error(format("negative index out of range [0, %d)", n_outputs));
        }
    } else if ((size_t) i >= output_ids.size()) {
        throw std::runtime_error(format("out of range [0, %zu)", output_ids.size()));
    } else {
        // use output_ids to translate the batch token index into a row number
        // that holds this token's data.
        j = output_ids[i];
    }

    if (j < 0) {
        // the batch token was not configured to output anything
        throw std::runtime_error(format("batch.logits[%d] != true", i));
    }

    if (j >= n_outputs) {
        throw std::runtime_error(format("corrupt output buffer (j=%" PRId64 ", n_outputs=%d)", j, n_outputs));
    }

    return j;
}

float * llama_context::get_logits_ith(int32_t i) {
    output_reorder();

    try {
        if (logits.data == nullptr) {
            throw std::runtime_error("no logits");
        }

        const int64_t j = output_resolve_row(i);
        return logits.data + j*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid logits id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings() {
    output_reorder();

    return embd.data;
}

llama_token * llama_context::get_sampled_tokens()  const{
    return sampling.sampled.data;
}

float * llama_context::get_embeddings_ith(int32_t i) {
    output_reorder();

    try {
        if (embd.data == nullptr) {
            throw std::runtime_error("no embeddings");
        }

        const int64_t j = output_resolve_row(i);
        const uint32_t n_embd_out = model.hparams.n_embd_out();
        return embd.data + j*n_embd_out;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_seq(llama_seq_id seq_id) {
    auto it = embd_seq.find(seq_id);
    if (it == embd_seq.end()) {
        return nullptr;
    }

    return it->second.data();
}

float * llama_context::get_embeddings_span(int32_t span) {
    auto it = embd_span.find(span);
    if (it == embd_span.end()) {
        return nullptr;
    }

    return it->second.data();
}

void llama_context::output_embd_spans(const llama_ubatch & ubatch, ggml_tensor * t_embd_span) {
    ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched_cur(), t_embd_span);
    GGML_ASSERT(backend_embd != nullptr);

    const auto spans = llama_ubatch_get_spans(ubatch);
    GGML_ASSERT((int64_t) spans.size() <= t_embd_span->ne[1]);

    const size_t n_row = t_embd_span->ne[0];
    for (size_t s = 0; s < spans.size(); ++s) {
        auto & out = embd_span[spans[s].id];
        out.resize(n_row);
        ggml_backend_tensor_get_async(backend_embd, t_embd_span, out.data(), s*n_row*sizeof(float), n_row*sizeof(float));
    }
}

float * llama_context::get_embeddings_nextn() {
    output_reorder();

    return embd_nextn.data;
}

float * llama_context::get_embeddings_nextn_ith(int32_t i) {
    output_reorder();

    try {
        if (embd_nextn.data == nullptr) {
            throw std::runtime_error("no nextn embeddings");
        }

        const uint32_t n_embd = model.hparams.n_embd_nextn();

        if (!cparams.embeddings_nextn_masked) {
            // unmasked: nextn rows are stored densely, indexed by raw token position.
            if (i < 0 || (size_t)(i + 1) * n_embd > embd_nextn.size) {
                throw std::runtime_error(format("out of range [0, %zu)", embd_nextn.size / n_embd));
            }
            return embd_nextn.data + (size_t) i * n_embd;
        }

        const int64_t j = output_resolve_row(i);
        return embd_nextn.data + j*n_embd;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid nextn embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_layer_inp(uint32_t lid) {
    output_reorder();

    GGML_ASSERT(lid < embd_layer_inp.size() && embd_layer_inp[lid].has_data());

    return embd_layer_inp[lid].data;
}

llama_token llama_context::get_sampled_token_ith(int32_t idx) {
    output_reorder();

    if (!sampling.sampled.has_data()) {
        return LLAMA_TOKEN_NULL;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        GGML_ASSERT(row < (int64_t) sampling.sampled.size);
        return sampling.sampled.data[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled token id %d, reason: %s\n", __func__, idx, err.what());
        return LLAMA_TOKEN_NULL;
    }
}

float * llama_context::get_sampled_probs_ith(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size() || sampling.probs_count[row] == 0) {
            return nullptr;
        }
        return sampling.probs.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

float * llama_context::get_sampled_logits_ith(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size() || sampling.logits_count[row] == 0) {
            return nullptr;
        }
        return sampling.logits.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

const llama_token * llama_context::get_sampled_candidates_ith(int32_t idx) {
    output_reorder();

    try {
        const int64_t row = output_resolve_row(idx);
        if (sampling.candidates.has_data() &&
            (size_t) row < sampling.candidates_count.size() &&
            sampling.candidates_count[row] > 0) {
            return sampling.candidates.data + row*model.vocab.n_tokens();
        }
    } catch (const std::exception & err) {
        // fallback to full vocab list
        GGML_UNUSED(err);
    }

    return sampling.token_ids_full_vocab.data();
}

size_t llama_context::get_sampled_candidates_count(int32_t idx) {
    output_reorder();

    if (!sampling.candidates.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.candidates_count.size()) {
            return 0;
        }
        return sampling.candidates_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled candidates count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_logits_count(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return model.vocab.n_tokens();
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size()) {
            return 0;
        }
        return sampling.logits_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_probs_count(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size()) {
            return 0;
        }
        return sampling.probs_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}


void llama_context::attach_threadpool(
           ggml_threadpool_t threadpool,
           ggml_threadpool_t threadpool_batch) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = threadpool;
    this->threadpool_batch = threadpool_batch ? threadpool_batch : threadpool;
}

void llama_context::detach_threadpool() {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = nullptr;
    this->threadpool_batch = nullptr;
}

void llama_context::set_n_threads(int32_t n_threads, int32_t n_threads_batch) {
    LLAMA_LOG_DEBUG("%s: n_threads = %d, n_threads_batch = %d\n", __func__, n_threads, n_threads_batch);

    cparams.n_threads       = n_threads;
    cparams.n_threads_batch = n_threads_batch;
}

void llama_context::set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->abort_callback      = abort_callback;
    this->abort_callback_data = abort_callback_data;

    for (auto & backend : backends) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend.get()));
        if (reg) {
            auto * set_abort_callback_fn = (ggml_backend_set_abort_callback_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_abort_callback");
            if (set_abort_callback_fn) {
                set_abort_callback_fn(backend.get(), this->abort_callback, this->abort_callback_data);
            }
        }
    }
}

void llama_context::set_embeddings(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // the toggle changes the graph shape (pooled: logits only; pooling NONE: the reserve graph outputs all tokens,
    // which crashed ggml_gallocr on the first /completion), so re-reserve on every toggle
    if (cparams.embeddings != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings = value;
}

void llama_context::set_embeddings_nextn(bool value, bool masked) {
    LLAMA_LOG_DEBUG("%s: value = %d, masked = %d\n", __func__, value, masked);

    if (cparams.embeddings_nextn != value || cparams.embeddings_nextn_masked != masked) {
        // these flags change the graph shape
        sched_need_reserve = true;
    }

    cparams.embeddings_nextn        = value;
    cparams.embeddings_nextn_masked = masked;

    // the device rows are batch rows of the unmasked extraction
    if (cparams.embeddings_nextn_dev && (!value || masked)) {
        cparams.embeddings_nextn_dev = false;
        h_nextn_dev_alloc();
    }
}

void llama_context::set_embeddings_layer_inp(uint32_t lid, bool enable) {
    LLAMA_LOG_DEBUG("%s: lid = %d, enable = %d\n", __func__, lid, enable);

    GGML_ASSERT(lid <= model.hparams.n_layer());

    cparams.embeddings_layer_inp[lid] = enable;

    // note: without this reserve, the draft acceptance drops to zero. not sure why - this is unexpected
    sched_need_reserve = true;

    if (cparams.embeddings_layer_inp_dev) {
        layer_inp_dev_alloc();
    }
}

bool llama_context::set_embeddings_layer_inp_attn(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // only the hyper-connection graphs have an attention input that differs from the layer input
    if (value && model.arch != LLM_ARCH_QWEN4EXP) {
        return false;
    }

    if (cparams.embeddings_layer_inp_attn != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings_layer_inp_attn = value;

    return true;
}

void llama_context::set_embeddings_layer_inp_dev(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    if (cparams.embeddings_layer_inp_dev != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings_layer_inp_dev = value;

    layer_inp_dev_alloc();
}

bool llama_context::supports_embd_row() const {
    // the DFlash/DSpark decoder graphs read the device buffer
    if (model.arch != LLM_ARCH_DFLASH) {
        return false;
    }

    const ggml_tensor * src = cparams.ctx_other ? cparams.ctx_other->get_layer_inp_dev() : nullptr;
    if (src == nullptr) {
        return false;
    }

    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(src->buffer);
    for (const auto & dev : model.devices) {
        if (ggml_backend_dev_supports_buft(dev.dev, buft)) {
            return true;
        }
    }

    if (backend_cpu && ggml_backend_supports_buft(backend_cpu, buft)) {
        return true;
    }

    // backends also includes the devices added only for ctx_other, e.g. the target's GPU when the draft is on another GPU.
    // On a simple device the rows are gathered there and only they are copied.
    // A meta (tensor split) buffer would be copied whole before GET_ROWS, the host copies are faster then.
    ggml_backend_dev_t src_dev = ggml_backend_buft_get_device(buft);
    if (src_dev == nullptr || ggml_backend_dev_type(src_dev) == GGML_BACKEND_DEVICE_TYPE_META) {
        return false;
    }
    for (const auto & backend : backends) {
        if (ggml_backend_supports_buft(backend.get(), buft)) {
            return true;
        }
    }

    return false;
}

ggml_backend_t llama_context::backend_from_dev(ggml_backend_dev_t dev) const {
    for (const auto & backend : backends) {
        if (ggml_backend_get_device(backend.get()) == dev) {
            return backend.get();
        }
    }
    return nullptr;
}

void llama_context::layer_inp_dev_alloc() {
    synchronize();

    layer_inp_dev     = nullptr;
    layer_inp_dev_dev = nullptr;
    layer_inp_backend = nullptr;
    buf_layer_inp_dev.reset();
    ctx_layer_inp_dev.reset();

    if (!cparams.embeddings_layer_inp_dev) {
        return;
    }

    int64_t n_layer_inp = 0;
    for (bool enabled : cparams.embeddings_layer_inp) {
        n_layer_inp += enabled ? 1 : 0;
    }
    if (n_layer_inp == 0) {
        return;
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx_layer_inp_dev.reset(ggml_init(params));

    layer_inp_dev = ggml_new_tensor_2d(ctx_layer_inp_dev.get(), GGML_TYPE_F32, n_layer_inp*model.hparams.n_embd, cparams.n_batch);
    ggml_set_name(layer_inp_dev, "layer_inp_dev");

    layer_inp_dev_dev = model.dev_output();
    auto * buft = layer_inp_dev_dev ? ggml_backend_dev_buffer_type(layer_inp_dev_dev) : ggml_backend_cpu_buffer_type();

    buf_layer_inp_dev.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_layer_inp_dev.get(), buft));
    if (!buf_layer_inp_dev) {
        // e.g. a large n_batch that does not fit next to the model, keep the host copies
        LLAMA_LOG_WARN("%s: failed to allocate the layer input device buffer, using host copies\n", __func__);
        cparams.embeddings_layer_inp_dev = false;
        layer_inp_dev     = nullptr;
        layer_inp_dev_dev = nullptr;
        ctx_layer_inp_dev.reset();
        return;
    }

    LLAMA_LOG_INFO("%s: %10s layer input buffer size = %8.2f MiB (%d layers)\n", __func__,
            ggml_backend_buffer_name(buf_layer_inp_dev.get()), ggml_backend_buffer_get_size(buf_layer_inp_dev.get())/1024.0/1024.0, (int) n_layer_inp);

    layer_inp_backend = layer_inp_dev_dev ? backend_from_dev(layer_inp_dev_dev) : nullptr;
    if (layer_inp_backend && !ev_layer_inp_written) {
        ev_layer_inp_written.reset(ggml_backend_event_new(layer_inp_dev_dev));
        ev_layer_inp_read.reset(ggml_backend_event_new(layer_inp_dev_dev));
        ev_layer_inp_read_recorded = false;
    }
}

bool llama_context::h_nextn_dev_alloc() {
    synchronize();

    // [seq-max] the draft context reads these rows through h_nextn_src on its own streams and records
    // ev_h_nextn_read for whoever overwrites them; a free overwrites them worst of all, and reset() below
    // drops the flag - so the wait has to happen here, or the buffer is released under an in-flight read
    if (ev_h_nextn_read && ev_h_nextn_read_recorded) {
        ggml_backend_event_synchronize(ev_h_nextn_read.get());
    }

    auto reset = [&]() {
        h_nextn_dev     = nullptr;
        h_nextn_dev_dev = nullptr;
        h_nextn_backend = nullptr;
        buf_h_nextn_dev.reset();
        ctx_h_nextn_dev.reset();
        ev_h_nextn_written_recorded = false;
        ev_h_nextn_read_recorded    = false;
    };

    // __func__ inside the lambda would be "operator()"
    const char * func = __func__;
    auto fail = [&](const char * why) {
        LLAMA_LOG_WARN("%s: %s, extracting the h_nextn rows to host memory\n", func, why);
        cparams.embeddings_nextn_dev = false;
        reset();
        return false;
    };

    reset();

    if (!cparams.embeddings_nextn_dev) {
        return true;
    }

    h_nextn_dev_dev = model.dev_output();
    h_nextn_backend = h_nextn_dev_dev ? backend_from_dev(h_nextn_dev_dev) : nullptr;
    if (h_nextn_backend == nullptr) {
        return fail("no device backend for the model output");
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx_h_nextn_dev.reset(ggml_init(params));

    h_nextn_dev = ggml_new_tensor_2d(ctx_h_nextn_dev.get(), GGML_TYPE_F32, model.hparams.n_embd_nextn(), cparams.n_batch + cparams.n_seq_max);
    ggml_set_name(h_nextn_dev, "h_nextn_dev");

    buf_h_nextn_dev.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_h_nextn_dev.get(), ggml_backend_dev_buffer_type(h_nextn_dev_dev)));
    if (!buf_h_nextn_dev) {
        return fail("failed to allocate the h_nextn device buffer");
    }

    if (!ev_h_nextn_written) {
        ev_h_nextn_written.reset(ggml_backend_event_new(h_nextn_dev_dev));
        ev_h_nextn_read.reset(ggml_backend_event_new(h_nextn_dev_dev));
    }
    if (!ev_h_nextn_written || !ev_h_nextn_read) {
        return fail("the device has no events");
    }

    LLAMA_LOG_INFO("%s: %10s h_nextn buffer size = %8.2f MiB\n", __func__,
            ggml_backend_buffer_name(buf_h_nextn_dev.get()), ggml_backend_buffer_get_size(buf_h_nextn_dev.get())/1024.0/1024.0);

    return true;
}

bool llama_context::set_embeddings_nextn_dev(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // the device rows are batch rows, so the extraction must not be masked
    if (value && (!cparams.embeddings_nextn || cparams.embeddings_nextn_masked)) {
        return false;
    }

    if (cparams.embeddings_nextn_dev != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings_nextn_dev = value;

    return h_nextn_dev_alloc() && cparams.embeddings_nextn_dev == value;
}

bool llama_context::get_h_nextn_rows(int64_t row0, int64_t n_rows, float * out) {
    if (h_nextn_dev == nullptr || row0 < 0 || n_rows < 0 || row0 + n_rows > h_nextn_dev->ne[1]) {
        return false;
    }
    if (ev_h_nextn_written_recorded) {
        ggml_backend_event_synchronize(ev_h_nextn_written.get());
    } else {
        synchronize();
    }
    ggml_backend_tensor_get(h_nextn_dev, out, row0*h_nextn_dev->nb[1], n_rows*h_nextn_dev->nb[1]);
    return true;
}

bool llama_context::set_h_nextn_rows(int64_t row0, int64_t n_rows, const float * data) {
    if (h_nextn_dev == nullptr || row0 < 0 || n_rows < 0 || row0 + n_rows > h_nextn_dev->ne[1]) {
        return false;
    }
    // a reader may still read these rows
    if (ev_h_nextn_read_recorded) {
        ggml_backend_event_synchronize(ev_h_nextn_read.get());
    }
    ggml_backend_tensor_set(h_nextn_dev, data, row0*h_nextn_dev->nb[1], n_rows*h_nextn_dev->nb[1]);
    return true;
}

bool llama_context::set_ctx_state_src(llama_context * ctx_src) {
    if (cparams.ctx_state_src != ctx_src) {
        sched_need_reserve = true;
    }
    cparams.ctx_state_src = ctx_src;
    return supports_state_row();
}

bool llama_context::supports_state_row() const {
    // the MTP graphs read the rows, see llm_graph_context::build_inp_embd_state()
    if (cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP) {
        return false;
    }

    // the rows replace the host state rows, so they must have the width the graph takes for those
    const ggml_tensor * src = cparams.ctx_state_src ? cparams.ctx_state_src->get_h_nextn_dev() : nullptr;
    if (src == nullptr || src->ne[0] != (int64_t) llama_batch_ext_select_n_embd_state(cparams.ctx_type, model.hparams)) {
        return false;
    }

    // one of our backends must be able to read the buffer
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(src->buffer);
    for (const auto & backend : backends) {
        if (ggml_backend_supports_buft(backend.get(), buft)) {
            return true;
        }
    }

    return false;
}

void llama_context::set_nextn_layer_offset(int32_t offset) {
    cparams.nextn_layer_offset = offset;
}

void llama_context::set_causal_attn(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // no scheduler reserve needed because graph shapes must not depend on causal_attn, a flip only rebuilds the graph

    cparams.causal_attn = value;
}

bool llama_context::set_lm_head_2stage(bool allow) {
    // a flip only rebuilds the graph: the two-stage head is a handful of extra nodes on small graphs
    cparams.lm_head_2stage = allow && llama_lm_head_2stage_enabled();
    return llama_lm_head_2stage_enabled();
}

void llama_context::set_lm_head_2stage_topk(int top_k) {
    cparams.lm_head_2stage_topk = std::max(1, std::min(top_k, 20));
}

bool llama_context::get_causal_attn() const {
    return cparams.causal_attn;
}

llama_memory_recurrent * llama_context::snap_mem() const {
    if (auto * h = dynamic_cast<llama_memory_hybrid *>(memory.get())) {
        return h->get_mem_recr();
    }
    return dynamic_cast<llama_memory_recurrent *>(memory.get());
}

int32_t llama_context::snapshot_max() const {
    // LLAMA_SNAPSHOT_MAX=0 turns in-pass checkpoints off
    static const int32_t n_max = [] {
        const char * e = getenv("LLAMA_SNAPSHOT_MAX");
        return e ? std::max(0, atoi(e)) : 4;
    }();
    if (n_max == 0 || model.arch != LLM_ARCH_QWEN4EXP || cparams.ctx_type != LLAMA_CONTEXT_TYPE_DEFAULT) {
        return 0;
    }
    auto * mem = snap_mem();
    if (mem == nullptr || (cparams.n_rs_seq > 0 && !cparams.rs_replay)) {
        return 0;
    }
    // the snapshot planes are allocated when a decode asks for its columns, not here: none is held before one does
    return n_max;
}

void llama_context::snapshot_request(llama_seq_id seq_id, const llama_pos * pos, int32_t n) {
    snap_seq = -1;
    snap_req.clear();
    snap_ok.clear();
    if (n <= 0 || n > snapshot_max()) {
        return;
    }
    if (snap_mem() == nullptr) {
        return;
    }
    // the request only names where; snapshot_plan allocates the columns the ubatch it lands in will take
    snap_seq = seq_id;
    snap_req.assign(pos, pos + n);
    snap_ok.assign(n, false);
}

size_t llama_context::snapshot_bytes() const {
    auto * mem = snap_mem();
    return mem ? mem->snap_bytes() : 0;
}

void llama_context::snapshot_release() {
    snap_seq = -1;
    snap_req.clear();
    snap_ok.clear();
    snap_cur_at.clear();
    snap_cur_base = 0;
    auto * mem = snap_mem();
    if (mem == nullptr || mem->snap_bytes() == 0) {
        return;
    }
    mem->snap_free();
    // the kept graphs and the previous graph name the planes that just went
    graph_width_clear();
    gf_res_prev_active = nullptr;
    if (gf_res_lane) {
        gf_res_lane->reset();
        gf_res_lane_alloc = false;
    }
}

bool llama_context::snapshot_taken(int32_t i) const {
    return i >= 0 && i < (int32_t) snap_ok.size() && snap_ok[i];
}

void llama_context::snapshot_select(int32_t i) {
    if (auto * mem = snap_mem()) {
        // a plane column is the request's index: every ubatch of one decode writes its own columns
        mem->snap_sel = snapshot_taken(i) ? i : -1;
    }
}

bool llama_context::snapshot_pos(llama_pos pos) {
    auto * mem = snap_mem();
    if (mem == nullptr) {
        return true;
    }
    if (mem->has_layers()) {
        return false;
    }
    mem->pos_override = pos;
    return true;
}

void llama_context::snapshot_plan(const llama_ubatch & ubatch) {
    snap_cur_at.clear();
    snap_cur_base = 0;
    // pos[0..n_tokens) is the first position dimension, the one the memory keys on
    if (snap_seq < 0 || ubatch.n_seqs_unq != 1 || ubatch.n_seqs != 1 || ubatch.seq_id_unq[0] != snap_seq ||
            ubatch.n_tokens == 0) {
        return;
    }
    // a ubatch short enough to stay pending is rolled back as a whole, its states are not computed in order
    const int64_t n = ubatch.n_tokens;
    if (cparams.rs_replay && n >= 2 && n <= (int64_t) cparams.n_rs_seq + 1) {
        return;
    }
    auto * mem = snap_mem();
    if (mem == nullptr) {
        return;
    }
    const llama_pos p0 = ubatch.pos[0];
    std::vector<llama_pos> at_pos;
    for (int32_t i = 0; i < (int32_t) snap_req.size(); ++i) {
        const int64_t k = (int64_t) snap_req[i] - p0 + 1;
        if (snap_ok[i] || k < 1 || k > n || (!snap_cur_at.empty() && k <= snap_cur_at.back())) {
            continue;
        }
        if (snap_cur_at.empty()) {
            snap_cur_base = i;
        } else if (i != snap_cur_base + (int32_t) snap_cur_at.size()) {
            break; // the slots of one ubatch are consecutive
        }
        snap_cur_at.push_back((int32_t) k);
        at_pos.push_back(snap_req[i]);
    }
    if (snap_cur_at.empty()) {
        return;
    }
    // the planes hold one column per requested snapshot, so a decode split into several ubatches keeps the
    // snapshots of every ubatch; a decode that takes none allocates none
    const size_t before = mem->snap_bytes();
    if (!mem->snap_alloc((int32_t) snap_req.size())) {
        snap_cur_at.clear();
        snap_cur_base = 0;
        return; // no room for the planes: this decode takes none, the checkpoint is dropped like one not taken
    }
    if (mem->snap_bytes() != before) {
        // the planes moved: the kept graphs and the previous graph name the old ones (a device buffer free drops the
        // captured graphs that named it; the next decode rebuilds either way)
        graph_width_clear();
        gf_res_prev_active = nullptr;
        if (gf_res_lane) {
            gf_res_lane->reset();
            gf_res_lane_alloc = false;
        }
    }
    for (size_t i = 0; i < at_pos.size(); ++i) {
        mem->snap_pos[snap_cur_base + (int32_t) i] = at_pos[i];
    }
}

bool llama_context::set_sampler(llama_seq_id seq_id, llama_sampler * sampler) {
    if (!sampler && sampling.samplers.count(seq_id) == 0) {
        return true;
    }

    // the chain keeps the backend setup as state and the host path skips what the backend ran (see
    // llama_sampler_chain_apply). Dropping the binding therefore has to forget that state, or every later host
    // sample in that request runs with the samplers the backend used to run skipped - measured as a garbage
    // token id right after a mid-reply unbind. A chain another sequence still has bound stays initialised.
    auto unbind = [&](llama_seq_id id) {
        auto it = sampling.samplers.find(id);
        if (it == sampling.samplers.end()) {
            return;
        }

        llama_sampler * old = it->second;
        sampling.samplers.erase(it);

        const bool still_bound = std::any_of(sampling.samplers.begin(), sampling.samplers.end(),
                [old](const auto & entry) { return entry.second == old; });

        if (!still_bound) {
            llama_sampler_backend_uninit(old);
        }

        sched_need_reserve = true;
    };

    LLAMA_LOG_DEBUG("%s: seq_id = %d, sampler = %p\n", __func__, (int) seq_id, (void *) sampler);

    // backend_init probes the chain in a throwaway graph and resets its inputs; a decode inside a layer-yield pause
    // runs before any reserve, so its lane graph must not be reused with them
    sampling_res = nullptr;

    // a hybrid split samples on its output device, which is a plain one unless the last layers are tensor-parallel
    if (sampler && (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR || model.dev_is_meta(model.dev_output()))) {
        static bool warned = false;
        if (!warned) {
            LLAMA_LOG_WARN("%s: backend sampling not supported on a tensor-parallel output device; using CPU\n", __func__);
            warned = true;
        }
        unbind(seq_id);
        return false;
    }

    const bool can_offload =
        sampler &&
        sampler->iface->backend_init &&
        sampler->iface->backend_apply &&
        llama_sampler_chain_n(sampler) > 0;

    if (sampler && can_offload) {
        auto * buft = ggml_backend_dev_buffer_type(model.dev_output());

        unbind(seq_id);

        sampler->iface->backend_init(sampler, buft, cparams.n_outputs_max_per_seq);

        sampling.samplers[seq_id] = sampler;

        sched_need_reserve = true;

        return true;
    }

    if (sampler && !can_offload) {
        LLAMA_LOG_WARN("%s: sampler '%s' for seq_id = %d, cannot be offloaded to the backend\n", __func__, llama_sampler_name(sampler), seq_id);

        unbind(seq_id);

        return false;
    }

    unbind(seq_id);

    sched_need_reserve = true;

    return true;
}

void llama_context::set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    if (adapters_lora_are_same(adapters, n_adapters, scales)) {
        return;
    }

    loras.reset(new llama_adapter_loras());

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] != 0.0f) {
            loras->insert({adapters[i], scales[i]});
        }
    }

    sched_need_reserve = true;
}

bool llama_context::adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    // Adapters with a zero scale are never added to `loras`, so also ignore them for the comparison.
    size_t n_non_zero = 0;

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] == 0.0f) {
            continue;
        }
        n_non_zero++;

        auto it = loras->find(adapters[i]);

        if (it == loras->end() || it->second != scales[i]) {
            return false;
        }
    }

    if (n_non_zero != loras->size()) {
        return false;
    }

    return true;
}

bool llama_context::set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end) {
    LLAMA_LOG_DEBUG("%s: il_start = %d, il_end = %d\n", __func__, il_start, il_end);

    bool res = cvec->apply(model, data, len, n_embd, il_start, il_end);

    sched_need_reserve = true;

    return res;
}

// LLAMA_GRAPH_WIDTH_RECYCLE=1: off by default. The rebuilt graph's nodes sit at the evicted graph's addresses,
// and the CUDA graph key is made of node addresses: other layouts collide, reset warmup and update captures
static bool width_cache_recycle() {
    static const bool recycle = [] {
        const char * e = getenv("LLAMA_GRAPH_WIDTH_RECYCLE");
        return e != nullptr && atoi(e) != 0;
    }();
    return recycle;
}

void llama_context::graph_width_evict_lru(uint64_t keep_key) {
    auto victim = gf_res_width.end();
    for (auto it = gf_res_width.begin(); it != gf_res_width.end(); ++it) {
        if (it->first == keep_key) {
            continue;
        }
        if (victim == gf_res_width.end() || it->second.last_used < victim->second.last_used) {
            victim = it;
        }
    }
    if (victim == gf_res_width.end()) {
        return;
    }
    llama_graph_kept & kept = victim->second;
    // its graph may still be running, and a later graph result at the same address must not pass for it
    ggml_backend_sched_synchronize(kept.sched.get());
    if (sampling_res == kept.res.get()) {
        sampling_res = nullptr;
    }
    if (sched_active == kept.sched.get()) {
        sched_active = nullptr;
    }
    gf_res_width_bytes -= kept.bytes;
    if (width_cache_recycle()) {
        gf_res_width_spare = std::move(kept);
    }
    gf_res_width.erase(victim);
    graph_width_note_peak();
}

size_t llama_context::graph_kept_meta_bytes() const {
    // the meta arena llm_graph_result::reset() holds and the result object itself
    const size_t max_nodes = graph_max_nodes();
    return ggml_tensor_overhead()*max_nodes + ggml_graph_overhead_custom(max_nodes, false) + sizeof(llm_graph_result);
}

size_t llama_context::graph_kept_bytes(const llama_graph_kept & kept) const {
    if (!kept.res) {
        return 0;
    }
    // the meta arena llm_graph_result::reset() holds, the result object itself and its child scheduler; the compute
    // buffers are the parent's, shared
    const size_t max_nodes = (size_t) kept.res->get_max_nodes();
    size_t bytes = ggml_tensor_overhead()*max_nodes + ggml_graph_overhead_custom(max_nodes, false);
    bytes += sizeof(llm_graph_result);
    if (kept.sched) {
        bytes += ggml_backend_sched_bytes(kept.sched.get());
    }
    return bytes;
}

void llama_context::graph_width_drop_pending() {
    for (auto it = gf_res_width.begin(); it != gf_res_width.end(); ) {
        if (!it->second.dropped) {
            ++it;
            continue;
        }
        llama_graph_kept & kept = it->second;
        if (kept.sched) {
            ggml_backend_sched_synchronize(kept.sched.get());
        }
        if (sampling_res == kept.res.get()) {
            sampling_res = nullptr;
        }
        if (sched_active == kept.sched.get()) {
            sched_active = nullptr;
        }
        it = gf_res_width.erase(it);
    }
}

llm_graph_result * llama_context::process_ubatch(const llama_ubatch & ubatch, llm_graph_type gtype, llama_memory_context_i * mctx, ggml_status & ret) {
    int64_t hp_t = hp_on ? ggml_time_us() : 0;
    const auto hp_lap = [&](int i) {
        if (hp_on) {
            const int64_t t = ggml_time_us();
            hp_us[i] += t - hp_t;
            hp_t = t;
        }
    };
    bool hp_reused = false;
    if (mctx && !mctx->apply()) {
        LLAMA_LOG_ERROR("%s: failed to apply memory context\n", __func__);
        ret = GGML_STATUS_FAILED;
        return nullptr;
    }

    graph_width_drop_pending();
    auto * res = get_gf_res_prev();
    ggml_backend_sched_t sched_use = sched.get();
    // the key of the kept graph this ubatch builds or reuses, 0 when it keeps none
    uint64_t keep_key = 0;
    // [layer-yield] inside a pause the paused graph holds sched's buffers
    const bool lane = yield_depth > 0;
    bool keep = !lane && gf_res_width_max > 0 && !graph_reuse_disable && !moe_cache && ubatch.n_tokens <= gf_res_width_max;
    if (lane) {
        if (!sched_lane) {
            sched_lane.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(),
                    graph_max_nodes(), false, cparams.op_offload));
            ggml_backend_sched_set_copy_callback(sched_lane.get(), sched_copy_experts, this);
            ggml_backend_sched_set_realloc_callback(sched_lane.get(), sched_graph_realloc, this);
            gf_res_lane = std::make_unique<llm_graph_result>(graph_max_nodes());
            gf_res_lane_alloc = false;
        }
        res       = gf_res_lane.get();
        sched_use = sched_lane.get();
    } else if (keep) {
        // the key names the graph topology: its type, outputs, width and layout (sequence count and tokens per
        // sequence). The sequence-id set only changes the topology when equal_seqs() (the attention streams are
        // then bound to the sequences): keying on the ids otherwise gave every conversation a kept graph of its
        // own. A collision only costs a rebuild: llm_graph_result::can_reuse() checks the full layout.
        // LLAMA_GRAPH_WIDTH_KEY_SEQS=1: keep the sequence ids in the key for non-equal ubatches too (debug)
        static const bool key_seqs = getenv("LLAMA_GRAPH_WIDTH_KEY_SEQS") != nullptr && atoi(getenv("LLAMA_GRAPH_WIDTH_KEY_SEQS")) != 0;
        uint64_t key = 1469598103934665603ull;
        const auto mix = [&key](uint64_t v) { key = (key ^ v) * 1099511628211ull; };
        mix((uint32_t) gtype);
        mix((uint32_t) std::min<int32_t>(n_outputs, 255));
        mix(ubatch.n_tokens);
        mix(ubatch.n_seqs);
        mix(ubatch.n_seqs_unq);
        mix(ubatch.n_seq_tokens);
        mix(ubatch.equal_seqs() ? 1u : 0u);
        mix(ubatch.has_embd() ? 1u : 0u);
        mix(ubatch.is_mixed() ? 1u : 0u);
        mix(ubatch.embd_state != nullptr ? 1u : 0u);
        mix(ubatch.data && !ubatch.data->embd_row.empty() ? 1u : 0u);
        mix((uint64_t) (int64_t) cparams.nextn_layer_offset);
        if (ubatch.equal_seqs() || key_seqs) {
            for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                mix((uint32_t) ubatch.seq_id_unq[s]);
            }
            mix(0x9e3779b97f4a7c15ull);
        }
        keep_key = key;
        auto it = gf_res_width.find(key);
        if (it == gf_res_width.end()) {
            // the entry's own bytes before it builds: the meta arena, the result object and a fresh child scheduler
            size_t need = graph_kept_meta_bytes();
            bool over = gf_res_width_bytes_max > 0 && need > gf_res_width_bytes_max;
            if (!over) {
                // evict before allocating the meta arena: the entry cap and room for the new entry's bytes
                while (!gf_res_width.empty() &&
                        ((gf_res_width_cap > 0 && gf_res_width.size() >= gf_res_width_cap) ||
                         (gf_res_width_bytes_max > 0 && gf_res_width_bytes + need > gf_res_width_bytes_max))) {
                    const size_t before = gf_res_width.size();
                    graph_width_evict_lru(key);
                    if (gf_res_width.size() == before) {
                        break;
                    }
                }
            }
            // an eviction above left its pair as the spare: the new key rebuilds into it instead of allocating
            const bool recycled = width_cache_recycle() && gf_res_width_spare.res;
            ggml_backend_sched_ptr cand_sched;
            if (!over) {
                if (recycled) {
                    if (gf_res_width_spare.sched) {
                        need += ggml_backend_sched_bytes(gf_res_width_spare.sched.get());
                    }
                } else {
                    // a small hash set to start: the scheduler grows it to the graphs this key holds
                    cand_sched.reset(ggml_backend_sched_new_child(sched.get(), backend_ptrs.data(), backend_buft.data(),
                            backend_ptrs.size(), 256, false, cparams.op_offload));
                    ggml_backend_sched_set_copy_callback(cand_sched.get(), sched_copy_experts, this);
                    ggml_backend_sched_set_realloc_callback(cand_sched.get(), sched_graph_realloc, this);
                    need += ggml_backend_sched_bytes(cand_sched.get());
                }
                over = gf_res_width_bytes_max > 0 && need > gf_res_width_bytes_max;
            }
            if (over) {
                // one graph larger than the cap: build it on the parent scheduler and keep none
                keep = false;
                gf_res_width_dropped++;
            } else {
                // the scheduler bytes may need a little more room before the result is inserted
                while (!gf_res_width.empty() && gf_res_width_bytes_max > 0 &&
                        gf_res_width_bytes + need > gf_res_width_bytes_max) {
                    const size_t before = gf_res_width.size();
                    graph_width_evict_lru(key);
                    if (gf_res_width.size() == before) {
                        break;
                    }
                }
                llama_graph_kept & kept = gf_res_width[key];
                if (width_cache_recycle() && gf_res_width_spare.res) {
                    // the evicted key's result rebuilds for this one: can_reuse() compares the parameters, not the key
                    kept.res   = std::move(gf_res_width_spare.res);
                    kept.sched = std::move(gf_res_width_spare.sched);
                    need = graph_kept_bytes(kept);
                } else {
                    kept.res = std::make_unique<llm_graph_result>(graph_max_nodes());
                    kept.sched = std::move(cand_sched);
                }
                kept.last_used = ++gf_res_width_tick;
                // counted from the start, so a build that throws out of process_ubatch leaves no uncounted entry
                kept.bytes = need;
                gf_res_width_bytes += kept.bytes;
                graph_width_note_peak();
                res = kept.res.get();
                sched_use = kept.sched.get();
            }
        } else {
            it->second.last_used = ++gf_res_width_tick;
            res       = it->second.res.get();
            sched_use = it->second.sched.get();
        }
    }
    sched_active = sched_use;
    auto * gf  = res->get_gf();

    // LLAMA_GRAPH_TIMING=1: host time of the small-batch graphs (n_tokens <= 8) by phase, every 256 graphs
    static const bool graph_timing = getenv("LLAMA_GRAPH_TIMING") != nullptr;
    // a value above 1 is the print period in graphs
    static const int64_t graph_timing_every = [] {
        const char * e = getenv("LLAMA_GRAPH_TIMING");
        return e != nullptr && atoi(e) > 1 ? (int64_t) atoi(e) : (int64_t) 256;
    }();
    struct graph_timing_acc {
        int64_t n = 0, n_built = 0, t_params = 0, t_build = 0, t_alloc = 0, t_inputs = 0, t_compute = 0;
    };
    // LLAMA_PREFILL_HOST_TIMING=1: the same phases for ubatches of >= 256 tokens, one line per graph,
    // with compute synced so host phases and GPU time separate
    static const bool prefill_timing = getenv("LLAMA_PREFILL_HOST_TIMING") != nullptr;
    static graph_timing_acc gt[3];
    const bool timed_pp = prefill_timing && ubatch.n_tokens >= 256;
    const bool timed = (graph_timing && ubatch.n_tokens <= 8) || timed_pp;
    graph_timing_acc & acc = timed_pp ? gt[2] : gt[cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP];
    const graph_timing_acc acc0 = acc;
    int64_t t_ph = timed ? ggml_time_us() : 0;
    auto phase = [&](int64_t & dst) {
        if (timed) {
            const int64_t t = ggml_time_us();
            dst += t - t_ph;
            t_ph = t;
        }
    };

    // the new graph parameters
    // in order to correctly reuse a graph, it's full topology has to be uniquely determined by these parameters
    graph_params_fill(gparams_step, res, ubatch, mctx, gtype, sched_use);
    const auto & gparams = gparams_step;
    phase(acc.t_params);
    hp_lap(3);

    // LLAMA_GRAPH_REUSE_STATS=<n>: why small graphs (<= 64 tokens) were rebuilt, by context type, every n graphs
    static const int64_t reuse_stats_every = [] {
        const char * e = getenv("LLAMA_GRAPH_REUSE_STATS");
        return e != nullptr ? (int64_t) std::max(1, atoi(e)) : (int64_t) 0;
    }();
    std::string reuse_why;
    if (reuse_stats_every > 0 && ubatch.n_tokens <= 64) {
        if (graph_reuse_disable) {
            reuse_why = "disabled";
        } else if (!(keep || gf_res_prev_active == res)) {
            reuse_why = "inactive";
        } else if (res->get_gf() == nullptr || ggml_graph_n_nodes(res->get_gf()) == 0) {
            reuse_why = "empty";
        } else {
            reuse_why = res->reuse_fail_reason(gparams);
            if (reuse_why.empty() && !ggml_backend_sched_can_reuse(sched_use)) {
                reuse_why = "sched";
            }
        }
    }

    // the graph is no longer allocated if a context that shares the compute buffers reallocated them
    if (!graph_reuse_disable && (lane ? gf_res_lane_alloc : (keep || gf_res_prev_active == res)) &&
            (sampling.samplers.empty() || sampling_res == res || !res->sampling_bound) &&
            res->can_reuse(gparams) && ggml_backend_sched_can_reuse(sched_use)) {
        //LLAMA_LOG_DEBUG("%s: reusing previous graph\n", __func__);

        n_reused++;
        hp_reused = true;
    } else {
        // a kept graph leaves the graph of sched allocated
        if (lane) {
            gf_res_lane_alloc = false;
        } else if (!keep) {
            gf_res_prev_active = nullptr;
        }
        res->reset();

        ggml_backend_sched_reset(sched_use);
        ggml_backend_sched_set_eval_callback(sched_use, cparams.cb_eval, cparams.cb_eval_user_data);

        //const auto t_start_us = ggml_time_us();

        try {
            gf = model.build_graph(gparams);
        } catch (const std::exception & err) {
            LLAMA_LOG_ERROR("%s: failed to build graph: %s\n", __func__, err.what());
            gf = nullptr;
        }
        phase(acc.t_build);
        acc.n_built += timed;

        //LLAMA_LOG_INFO("graph build time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);

        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to initialize graph\n", __func__);
            ret = GGML_STATUS_FAILED;
            return nullptr;
        }
        hp_lap(4);

        if (!ggml_backend_sched_alloc_graph(sched_use, gf)) {
            LLAMA_LOG_ERROR("%s: failed to allocate graph\n", __func__);
            // a failed allocation can free the compute buffer, and a new one at the same address does not hold the MoE cache banks
            if (moe_cache) {
                moe_cache->borrow_invalidate();
            }
            ret = GGML_STATUS_ALLOC_FAILED;
            return nullptr;
        }

        if (lane) {
            gf_res_lane_alloc = true;
        } else if (!keep) {
            gf_res_prev_active = res;
        }
        // a graph without logits (no outputs) did not re-point the bound samplers
        if (sampling.samplers.empty()) {
            sampling_res = nullptr;
        } else if (res->sampling_bound) {
            sampling_res = res;
        }
        phase(acc.t_alloc);

        // LLAMA_GRAPH_OPS=1: op histogram of each newly built graph, once per (graph type, n_tokens)
        static const bool graph_ops = getenv("LLAMA_GRAPH_OPS") != nullptr;
        if (graph_ops) {
            static std::set<std::pair<int, uint32_t>> seen;
            if (seen.insert({ (int) cparams.ctx_type * 16 + (int) gtype, ubatch.n_tokens }).second) {
                std::map<std::string, int> hist;
                int n_real = 0;
                for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                    const ggml_tensor * t = ggml_graph_node(gf, i);
                    if (t->op == GGML_OP_NONE || t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE ||
                        t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE) {
                        continue;
                    }
                    hist[ggml_op_desc(t)]++;
                    n_real++;
                }
                std::string line;
                for (const auto & [op, n] : hist) {
                    line += " " + op + "=" + std::to_string(n);
                }
                LLAMA_LOG_INFO("graph-ops: ctx_type %d gtype %d n_tokens %u nodes %d real %d:%s\n",
                        (int) cparams.ctx_type, (int) gtype, ubatch.n_tokens, ggml_graph_n_nodes(gf), n_real, line.c_str());

                // LLAMA_GRAPH_OPS_DIR=<dir>: also every node, one line each, to <dir>/graph-<ctx>-<gtype>-<n_tokens>.txt
                const char * dir = getenv("LLAMA_GRAPH_OPS_DIR");
                if (dir != nullptr) {
                    const std::string path = std::string(dir) + "/graph-" + std::to_string((int) cparams.ctx_type) + "-" +
                        std::to_string((int) gtype) + "-" + std::to_string(ubatch.n_tokens) + ".txt";
                    if (FILE * f = fopen(path.c_str(), "w")) {
                        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                            const ggml_tensor * t = ggml_graph_node(gf, i);
                            fprintf(f, "%d %s %s %s [%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 "] <- %s %s\n", i, ggml_op_desc(t),
                                    t->name, ggml_type_name(t->type), t->ne[0], t->ne[1], t->ne[2], t->ne[3],
                                    t->src[0] ? t->src[0]->name : "-", t->src[1] ? t->src[1]->name : "-");
                        }
                        fclose(f);
                    }
                }
            }
        }
    }
    hp_lap(5);
    if (keep) {
        // the graph result or its child scheduler may have grown while building: make room before counting it, and
        // a graph that alone exceeds the cap is used for this ubatch and dropped at the next call
        auto it = gf_res_width.find(keep_key);
        if (it != gf_res_width.end()) {
            const size_t bytes = graph_kept_bytes(it->second);
            if (gf_res_width_bytes_max > 0 && bytes > gf_res_width_bytes_max) {
                gf_res_width_bytes -= it->second.bytes;
                it->second.bytes = 0;
                it->second.dropped = true;
                gf_res_width_dropped++;
                graph_width_note_peak();
            } else {
                if (gf_res_width_bytes_max > 0) {
                    while (gf_res_width.size() > 1 &&
                            gf_res_width_bytes - it->second.bytes + bytes > gf_res_width_bytes_max) {
                        const size_t before = gf_res_width.size();
                        graph_width_evict_lru(keep_key);
                        if (gf_res_width.size() == before) {
                            break;
                        }
                    }
                }
                if (bytes >= it->second.bytes) {
                    gf_res_width_bytes += bytes - it->second.bytes;
                } else {
                    gf_res_width_bytes -= it->second.bytes - bytes;
                }
                it->second.bytes = bytes;
                graph_width_note_peak();
            }
        }
    }
    if (reuse_stats_every > 0 && ubatch.n_tokens <= 64) {
        static std::map<std::string, int64_t> why_cnt;
        static int64_t n_seen = 0, n_hit = 0;
        const std::string tag = std::string(cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP ? "mtp" : "tgt") + ":";
        n_seen++;
        if (hp_reused) {
            n_hit++;
        } else {
            why_cnt[tag + (reuse_why.empty() ? std::string("?") : reuse_why)]++;
        }
        if (n_seen % reuse_stats_every == 0) {
            std::vector<std::pair<int64_t, std::string>> v;
            for (const auto & [k, c] : why_cnt) {
                v.emplace_back(c, k);
            }
            std::sort(v.rbegin(), v.rend());
            std::string line;
            for (size_t i = 0; i < v.size() && i < 12; ++i) {
                line += " " + v[i].second + "=" + std::to_string(v[i].first);
            }
            LLAMA_LOG_WARN("graph-reuse-stats: %" PRId64 " graphs <= 64 tokens, %" PRId64 " reused, %zu width keys; rebuilt:%s\n",
                    n_seen, n_hit, gf_res_width.size(), line.c_str());
        }
    }

    // set the input data for the input tensors
    {
        //const auto t_start_us = ggml_time_us();

        // FIXME this call causes a crash if any model inputs were not used in the graph and were therefore not allocated
        // the previous graph may still read the device input
        if (ubatch.has_embd() && cparams.embeddings_input_dev) {
            ggml_backend_sched_synchronize(sched.get());
        }
        if (hp_on) {
            llama_hp_active = true;
            llama_hp_detail.clear();
            res->set_inputs(&ubatch, hp_inputs);
            llama_hp_active = false;
            hp_inputs += " |" + llama_hp_detail;
        } else {
            res->set_inputs(&ubatch);
        }
        phase(acc.t_inputs);

        //LLAMA_LOG_INFO("graph set inputs time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);
    }

    hp_lap(6);

    const bool yield_on = !lane && yield_qualifies(ubatch, gtype);
    if (yield_on) {
        yield_mark(res->get_gf());
        yield_seqs.assign(ubatch.seq_id_unq, ubatch.seq_id_unq + ubatch.n_seqs_unq);
        yield_pos_min.assign(yield_seqs.size(), std::numeric_limits<llama_pos>::max());
        for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
            for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
                const auto it = std::find(yield_seqs.begin(), yield_seqs.end(), ubatch.seq_id[i][j]);
                auto & p = yield_pos_min[it - yield_seqs.begin()];
                p = std::min(p, ubatch.pos[i]);
            }
        }
        yield_batched = ubatch.n_tokens > 1;
    }
    ggml_backend_sched_set_yield_callback(sched_use, yield_on ? yield_trampoline : nullptr, this);

    const auto status = graph_compute(res->get_gf(), ubatch.n_tokens > 1);
    ggml_backend_sched_set_yield_callback(sched_use, nullptr, nullptr);
    phase(acc.t_compute);
    if (timed_pp) {
        ggml_backend_sched_synchronize(sched.get());
        int64_t t_gpu = 0;
        phase(t_gpu);
        LLAMA_LOG_INFO("pp-host-timing: ctx_type %d n_tokens %u built %d | ms: params %.2f build %.2f alloc %.2f inputs %.2f enqueue %.2f sync %.2f\n",
                (int) cparams.ctx_type, ubatch.n_tokens, (int) (acc.n_built != acc0.n_built),
                (acc.t_params - acc0.t_params) / 1e3, (acc.t_build - acc0.t_build) / 1e3, (acc.t_alloc - acc0.t_alloc) / 1e3,
                (acc.t_inputs - acc0.t_inputs) / 1e3, (acc.t_compute - acc0.t_compute) / 1e3, t_gpu / 1e3);
    } else if (timed && ++acc.n % graph_timing_every == 0) {
        const double n = (double) acc.n * 1e3;
        LLAMA_LOG_INFO("graph-timing: ctx_type %d graphs %" PRId64 " built %" PRId64 " | per graph ms: params %.2f build %.2f alloc %.2f inputs %.2f compute-enqueue %.2f\n",
                (int) cparams.ctx_type, acc.n, acc.n_built, acc.t_params / n, acc.t_build / n, acc.t_alloc / n, acc.t_inputs / n, acc.t_compute / n);
    }
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: failed to compute graph, compute status: %d\n", __func__, status);
        ret = status;
        return nullptr;
    }
    hp_lap(7);
    if (hp_on) {
        LLAMA_LOG_WARN("host-prof: n_tokens %u, caller %.1f ms, batch %.1f, update %.1f, init_batch %.1f, apply+params %.1f, "
            "build %.1f, alloc %.1f%s, set_inputs %.1f (%s), compute submit %.1f ms\n",
            ubatch.n_tokens, hp_exit_us > 0 ? (ggml_time_us() - hp_exit_us - (hp_us[0]+hp_us[1]+hp_us[2]+hp_us[3]+hp_us[4]+hp_us[5]+hp_us[6]+hp_us[7]))/1e3 : -1.0,
            hp_us[0]/1e3, hp_us[1]/1e3, hp_us[2]/1e3, hp_us[3]/1e3, hp_us[4]/1e3, hp_us[5]/1e3, hp_reused ? " (reused)" : "",
            hp_us[6]/1e3, hp_inputs.c_str(), hp_us[7]/1e3);
        std::fill(std::begin(hp_us), std::end(hp_us), 0);
    }

    ret = GGML_STATUS_SUCCESS;

    return res;
}

int llama_context::encode(const llama_batch_ext & batch_inp) {
    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    const auto & hparams = model.hparams;

    if (batch_inp.n_embd > 0 && batch_inp.n_embd != hparams.n_embd_inp_enc()) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the encoder input %u\n",
                __func__, batch_inp.n_embd, hparams.n_embd_inp_enc());
        return -1;
    }

    if (!batch_inp.tokens.empty() && batch_inp.tokens[0].embd_row >= 0) {
        LLAMA_LOG_ERROR("%s: embd row batches are not supported by encode\n", __func__);
        return -1;
    }

    // eagle3/DFlash: features as encoder input, and non-draft paths fall back to model's input dim
    const int64_t n_vocab = model.vocab.n_tokens();

    if (!cparams.embeddings_input_dev && batch_inp.has_device_embd()) {
        cparams.embeddings_input_dev = true;
        sched_need_reserve = true;
    }

    // note: during encode, we skip position continuity checks and output all tokens
    //       a decoder without memory (see decode()) outputs the marked tokens, unless it extracts embeddings
    if (!balloc->init(batch_inp, model.vocab, memory || cparams.embeddings)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_spans_max = llm_graph_n_spans_max(cparams);
    if (balloc->get_n_spans() > n_spans_max) {
        LLAMA_LOG_ERROR("%s: too many spans, n_spans = %u > %u\n", __func__, balloc->get_n_spans(), n_spans_max);
        return -1;
    }

    const uint32_t n_tokens = balloc->get_n_tokens();

    // [TAG_NO_CACHE_PAD]
    // TODO: add new split mode where we pad the input sequences so that ubatch.equal_seqs == true
    const llama_ubatch ubatch = balloc->split_simple(n_tokens);

    // micro-batching is not possible for non-causal encoding, so we process the batch in a single shot
    if (n_tokens > cparams.n_ubatch) {
        LLAMA_LOG_ERROR("%s: the encoder reads the batch in one pass, n_tokens = %u > n_ubatch = %u, increase n_ubatch (-ub)\n",
                __func__, n_tokens, cparams.n_ubatch);
        return -1;
    }

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty() || !embd_span.empty()) {
        synchronize();
    }
    embd_seq.clear();
    embd_span.clear();

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }

    sched_reserve();

    n_queued_tokens += n_tokens;

    const uint32_t n_outputs_all = balloc->get_n_outputs();

    // reserve output buffer
    if (output_reserve(n_outputs_all) < n_outputs_all) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %u outputs\n", __func__, n_outputs_all);
        return -2;
    };

    const auto & out_ids = balloc->get_out_ids();
    for (uint32_t i = 0; i < n_outputs_all; ++i) {
        output_ids[out_ids[i]] = i;
    }

    n_outputs = n_outputs_all;

    const auto causal_attn_org = cparams.causal_attn;

    // always use non-causal attention for encoder graphs
    // TODO: this is a tmp solution until we have a proper way to support enc-dec models
    //       ref: https://github.com/ggml-org/llama.cpp/pull/12181#issuecomment-2730451223
    cparams.causal_attn = false;

    ggml_status status;
    const auto * res = process_ubatch(ubatch, LLM_GRAPH_TYPE_ENCODER, nullptr, status);

    cparams.causal_attn = causal_attn_org;

    if (!res) {
        switch (status) {
            case GGML_STATUS_ABORTED:      return  2;
            case GGML_STATUS_ALLOC_FAILED: return -2;
            case GGML_STATUS_FAILED:       return -3;
            case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
        }
    }

    auto * t_logits  = res->get_logits();
    auto * t_embd    = res->get_embd_pooled() ? res->get_embd_pooled() : res->get_embd();
    auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn() : nullptr;

    auto * t_embd_span = ubatch.span ? res->get_embd_span() : nullptr;

    // extract logits
    if (logits.data && t_logits) {
        ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched_cur(), t_logits);
        GGML_ASSERT(backend_res != nullptr);
        GGML_ASSERT(logits.data != nullptr);

        ggml_backend_tensor_get_async(backend_res, t_logits, logits.data, 0, n_outputs*n_vocab*sizeof(float));
    }

    // extract embeddings
    if (embd.data && t_embd_span) {
        output_embd_spans(ubatch, t_embd_span);
    } else if (embd.data && t_embd) {
        ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched_cur(), t_embd);
        GGML_ASSERT(backend_embd != nullptr);

        switch (cparams.pooling_type) {
            case LLAMA_POOLING_TYPE_NONE:
                {
                    // extract token embeddings
                    GGML_ASSERT(embd.data != nullptr);
                    const uint32_t n_embd_out = hparams.n_embd_out();

                    GGML_ASSERT(n_outputs*n_embd_out <= (int64_t) embd.size);
                    ggml_backend_tensor_get_async(backend_embd, t_embd, embd.data, 0, n_outputs*n_embd_out*sizeof(float));
                } break;
            case LLAMA_POOLING_TYPE_MEAN:
            case LLAMA_POOLING_TYPE_CLS:
            case LLAMA_POOLING_TYPE_LAST:
                {
                    // extract sequence embeddings
                    auto & embd_seq_out = embd_seq;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        embd_seq_out[seq_id].resize(n_embd_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_RANK:
                {
                    // extract the rerank score - n_cls_out floats per sequence
                    auto & embd_seq_out = embd_seq;

                    const uint32_t n_cls_out = hparams.n_cls_out;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        embd_seq_out[seq_id].resize(n_cls_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_UNSPECIFIED:
                {
                    GGML_ABORT("unknown pooling type");
                }
        }
    }

    // extract nextn embeddings (hidden state before the final output norm)
    if (embd_nextn.data && t_h_nextn && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE) {
        ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched_cur(), t_h_nextn);
        GGML_ASSERT(backend_h != nullptr);

        const uint32_t n_embd = hparams.n_embd_nextn();
        GGML_ASSERT(n_outputs*n_embd <= (int64_t) embd_nextn.size);
        ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn.data, 0, n_outputs*n_embd*sizeof(float));
    }

    // TODO: hacky solution
    if ((model.arch == LLM_ARCH_T5 || model.arch == LLM_ARCH_COHERE_ASR_V2) && t_embd) {
        //cross.t_embd = t_embd;

        synchronize();

        cross.n_embd = t_embd->ne[0];
        cross.n_enc  = t_embd->ne[1];
        cross.v_embd.resize(cross.n_embd*cross.n_enc);
        memcpy(cross.v_embd.data(), embd.data, ggml_nbytes(t_embd));

        const auto & batch = balloc->get_batch();

        // remember the sequence ids used during the encoding - needed for cross attention later
        cross.seq_ids_enc.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; i++) {
            cross.seq_ids_enc[i].clear();

            for (int s = 0; s < batch.n_seq_id[i]; s++) {
                const llama_seq_id seq_id = batch.seq_id[i][s];

                cross.seq_ids_enc[i].insert(seq_id);
            }
        }
    }

    return 0;
}

template<typename T>
static void copy_tensor_async_rows(
    const std::vector<ggml_tensor *> & tensors,
    const buffer_view<T> & dst,
    size_t stride,
    uint32_t row_offset,
    ggml_backend_sched_t sched,
    std::vector<uint32_t> * counts = nullptr) {
    if (!dst.has_data()) {
        return;
    }

    for (size_t i = 0; i < tensors.size(); ++i) {
        auto * tensor = tensors[i];
        if (tensor == nullptr) {
            continue;
        }

        const uint32_t row = row_offset + i;
        const size_t n_elements = ggml_nelements(tensor);
        GGML_ASSERT(ggml_is_contiguous(tensor) && "sampling tensor must be contiguous for async copy");
        GGML_ASSERT(n_elements <= stride);
        GGML_ASSERT((size_t) row * stride + n_elements <= dst.size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, tensor);
        T * row_ptr = dst.data + (size_t) row * stride;
        ggml_backend_tensor_get_async(backend, tensor, row_ptr, 0, ggml_nbytes(tensor));

        if (counts) {
            GGML_ASSERT(row < counts->size());
            (*counts)[row] = n_elements;
        }
    }
}

static bool needs_raw_logits(const llama_ubatch & ubatch, const std::map<llama_seq_id, llama_sampler *> & samplers) {
    for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
        if (!ubatch.output[i]) {
            continue;
        }

        // Check if the output token has at least one sequence without a backend sampler.
        for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
            llama_seq_id seq_id = ubatch.seq_id[i][j];
            if (samplers.find(seq_id) == samplers.end()) {
                return true;
            }
        }
    }
    return false; // all sequences use backend sampling
}

int llama_context::decode(const llama_batch_ext & batch_inp) {
    // a snapshot request is for this decode only, whatever way it leaves
    struct snap_reset {
        llama_context * ctx;
        ~snap_reset() { ctx->snap_seq = -1; ctx->snap_cur_at.clear(); }
    } snap_guard { this };

    if (!memory) {
        LLAMA_LOG_DEBUG("%s: cannot decode batches with this context (calling encode() instead)\n", __func__);
        return encode(batch_inp);
    }

    // LLAMA_DECODE_TIMING=<n>: host time of decode() calls of <= 8 tokens by phase (prep: batch and memory slot,
    // wait: the cross-context event waits, ubatch: process_ubatch and its copies, post), printed every n calls
    static const int decode_timing = [] {
        const char * e = getenv("LLAMA_DECODE_TIMING");
        return e != nullptr ? std::max(1, atoi(e)) : 0;
    }();
    struct decode_timing_t {
        int     every;
        int     ctx_type;
        bool    on   = false;
        int64_t t[5] = {};
        static int64_t (&acc(int ct))[6] {
            static int64_t a[2][6] = {};
            return a[ct];
        }
        void mark(int i) {
            if (on) {
                t[i] = ggml_time_us();
            }
        }
        ~decode_timing_t() {
            if (!on || t[3] == 0) {
                return;
            }
            const int64_t t_end = ggml_time_us();
            auto & a = acc(ctx_type);
            a[0] += t[1] - t[0];
            a[1] += t[2] - t[1];
            a[2] += t[3] - t[2];
            a[3] += t_end - t[3];
            a[4] += t_end - t[0];
            if (++a[5] % every == 0) {
                const double n = (double) a[5] * 1e3;
                LLAMA_LOG_INFO("decode-timing: ctx_type %d calls %" PRId64 " | per call ms: prep %.3f wait %.3f ubatch %.3f post %.3f total %.3f\n",
                        ctx_type, a[5], a[0] / n, a[1] / n, a[2] / n, a[3] / n, a[4] / n);
            }
        }
    } dtime { decode_timing, cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP ? 1 : 0 };
    dtime.on = decode_timing > 0 && batch_inp.tokens.size() <= 8;
    dtime.mark(0);

    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    // [stream] the sequences this batch writes, before anything is written
    {
        std::bitset<256> seen;
        for (const auto & tok : batch_inp.tokens) {
            for (const auto sid : tok.seq_ids) {
                const uint32_t k = (uint32_t) sid % 256;
                if (!seen.test(k)) {
                    seen.set(k);
                    memory->epoch.bump(sid);
                }
            }
        }
    }

    if (batch_inp.n_embd > 0 && batch_inp.n_embd != batch_inp.n_embd_inp) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the decoder input %zu\n",
                __func__, batch_inp.n_embd, batch_inp.n_embd_inp);
        return -1;
    }

    const bool has_embd_row = !batch_inp.tokens.empty() && batch_inp.tokens[0].embd_row >= 0;
    if (has_embd_row && !supports_embd_row()) {
        LLAMA_LOG_ERROR("%s: this context cannot read embd rows (needs a DFlash/DSpark decoder and a layer input device buffer in ctx_other)\n", __func__);
        return -1;
    }

    const bool has_state_row = !batch_inp.tokens.empty() && batch_inp.tokens[0].state_row >= 0;
    if (has_state_row && !supports_state_row()) {
        LLAMA_LOG_ERROR("%s: this context cannot read state rows (needs an MTP context and an h_nextn device buffer in ctx_state_src)\n", __func__);
        return -1;
    }

    const auto & vocab   = model.vocab;
    const auto & hparams = model.hparams;

    const int64_t n_vocab = vocab.n_tokens();

    // when computing embeddings, all tokens are output
    const bool output_all   = cparams.embeddings;
    // non-causal attention needs the whole sequence in one ubatch
    const bool embd_all     = output_all || !cparams.causal_attn;
    const bool has_samplers = !sampling.samplers.empty();

    const uint32_t n_seq_max = cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max;

    // TODO: avoid this workaround in the future
    // embedding contexts output every token even when no token is explicitly marked as output
    if (has_samplers) {
        auto & seq_output_count = seq_output_count_buf;
        seq_output_count.assign(n_seq_max, 0);

        for (const auto & tok : batch_inp.tokens) {
            if (!output_all && !tok.output) {
                continue;
            }

            for (auto seq_id : tok.seq_ids) {
                if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
                    continue;
                }

                seq_output_count[seq_id]++;
                auto sampler = sampling.samplers.find(seq_id);
                if (sampler != sampling.samplers.end() &&
                        seq_output_count[seq_id] > (int32_t) cparams.n_outputs_max_per_seq) {
                    LLAMA_LOG_ERROR("%s: backend sampling supports at most %u outputs per sequence "
                            "(seq_id %d had %d)\n", __func__, cparams.n_outputs_max_per_seq,
                            seq_id, seq_output_count[seq_id]);
                    return -1;
                }
            }
        }
    }

    if (!cparams.embeddings_input_dev && batch_inp.has_device_embd()) {
        cparams.embeddings_input_dev = true;
        sched_need_reserve = true;
    }

    const int64_t hp_t0 = ggml_time_us();
    hp_on = batch_inp.tokens.size() >= 64 && llama_host_prof();
    if (hp_on) {
        std::fill(std::begin(hp_us), std::end(hp_us), 0);
    }

    if (!balloc->init(batch_inp, vocab, output_all)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_tokens_all  = balloc->get_n_tokens();
    const uint32_t n_outputs_all = balloc->get_n_outputs();
    if (hp_on) {
        hp_us[0] = ggml_time_us() - hp_t0;
    }

    if (output_all) {
        // require that all tokens are output
        if (n_outputs_all != n_tokens_all) {
            LLAMA_LOG_ERROR("%s: pooled embedding requires that all tokens are output (n_outputs_all = %d, n_tokens_all = %d)\n",
                    __func__, n_outputs_all, n_tokens_all);
            return -1;
        }
    }

    if (n_tokens_all > cparams.n_batch) {
        LLAMA_LOG_ERROR("%s: n_tokens = %u exceeds n_batch = %u\n",
                __func__, n_tokens_all, cparams.n_batch);
        return -1;
    }

    const uint32_t n_spans_max = llm_graph_n_spans_max(cparams);
    if (balloc->get_n_spans() > n_spans_max) {
        LLAMA_LOG_ERROR("%s: too many spans, n_spans = %u > %u\n", __func__, balloc->get_n_spans(), n_spans_max);
        return -1;
    }

    // a span cannot be split over two ubatches
    if (output_all && balloc->has_spans() && n_tokens_all > cparams.n_ubatch) {
        LLAMA_LOG_ERROR("%s: a batch with spans is read in one pass, n_tokens = %u > n_ubatch = %u, increase n_ubatch (-ub)\n",
                __func__, n_tokens_all, cparams.n_ubatch);
        return -1;
    }

    if (!cparams.causal_attn && n_tokens_all > cparams.n_ubatch) {
        LLAMA_LOG_ERROR("%s: non-causal attention requires n_ubatch >= n_tokens (n_ubatch = %u, n_tokens = %u)\n",
                __func__, cparams.n_ubatch, n_tokens_all);
        return -1;
    }

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty() || !embd_span.empty()) {
        synchronize();
    }
    embd_seq.clear();
    embd_span.clear();

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }
    n_queued_tokens += n_tokens_all;

    output_swaps.clear();
    embd_batch_idxs.clear();

    // [layer-yield] inside a pause: a reserve would reset the scheduler of the paused graph and a memory update would
    // move its cells, both wait for the next decode. The paused sequences are not touched at all
    const bool nested = yield_depth > 0;
    if (nested) {
        for (const auto & tok : batch_inp.tokens) {
            for (auto seq_id : tok.seq_ids) {
                if (std::find(yield_seqs.begin(), yield_seqs.end(), seq_id) != yield_seqs.end()) {
                    LLAMA_LOG_ERROR("%s: sequence %d is paused in a layer yield\n", __func__, seq_id);
                    return -1;
                }
            }
        }
    } else {
        sched_reserve();
    }

    bool did_optimize = nested;

    // handle any pending shifts/copies
    if (!nested) {
        memory_update(false);
    }

    const int64_t hp_t1 = ggml_time_us();
    llama_memory_context_ptr mctx;

    while (true) {
        mctx = memory->init_batch(*balloc, cparams.n_ubatch, embd_all);
        if (!mctx) {
            return -2;
        }

        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    LLAMA_LOG_ERROR("%s: unexpected memory context status: %d\n", __func__, mctx->get_status());

                    return -2;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
                {
                    if (!did_optimize) {
                        did_optimize = true;

                        if (memory_update(true)) {
                            LLAMA_LOG_DEBUG("%s: retrying batch size %d after cache optimization\n", __func__, balloc->get_n_tokens());

                            continue;
                        }
                    }

                    LLAMA_LOG_WARN("%s: failed to find a memory slot for batch of size %d\n", __func__, balloc->get_n_tokens());

                    return 1;
                }
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: compute failed while preparing batch of size %d\n", __func__, balloc->get_n_tokens());

                    return -2;
                }
        }

        break;
    }

    dtime.mark(1);
    if (hp_on) {
        hp_us[1] = hp_t1 - hp_t0 - hp_us[0];
        hp_us[2] = ggml_time_us() - hp_t1;
    }

    // reserve output buffer
    if (output_reserve(n_outputs_all) < n_outputs_all) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
        return -2;
    };

    // start a new sampling transaction for this logical batch; inside a pause, not for the paused sequences, whose
    // draws were generated when the paused graph's inputs were set
    for (const auto & entry : sampling.samplers) {
        if (nested && std::find(yield_seqs.begin(), yield_seqs.end(), entry.first) != yield_seqs.end()) {
            continue;
        }
        llama_sampler_backend_begin(entry.second);
    }

    int64_t n_outputs_prev = 0;
    int64_t n_tokens_prev  = 0;

    // ordering for the layer input device buffer
    llama_context * inject_src     = has_embd_row ? cparams.ctx_other : nullptr;
    ggml_backend_t  inject_backend = nullptr;
    if (inject_src) {
        inject_backend = inject_src->ev_layer_inp_written ? backend_from_dev(inject_src->layer_inp_dev_dev) : nullptr;
        if (inject_backend) {
            // wait on the host: a device-side wait would stall our queue for the whole target batch,
            // which trips the Metal command buffer timeout on long prompts
            ggml_backend_event_synchronize(inject_src->ev_layer_inp_written.get());
        } else {
            inject_src->synchronize();
        }
    }
    if (layer_inp_dev && ev_layer_inp_read && ev_layer_inp_read_recorded) {
        // do not overwrite rows the reader has not consumed yet
        ggml_backend_event_wait(layer_inp_backend, ev_layer_inp_read.get());
    }

    // ordering for the h_nextn device buffer, as for the layer input buffer
    llama_context * state_src     = has_state_row ? cparams.ctx_state_src : nullptr;
    ggml_backend_t  state_backend = nullptr;
    if (state_src) {
        state_backend = backend_from_dev(state_src->h_nextn_dev_dev);
        if (state_src->ev_h_nextn_written_recorded) {
            ggml_backend_event_synchronize(state_src->ev_h_nextn_written.get());
        } else {
            state_src->synchronize();
        }
    }
    const bool write_h_nextn = cparams.embeddings_nextn_dev && h_nextn_dev != nullptr;
    if (write_h_nextn && ev_h_nextn_read_recorded) {
        ggml_backend_event_wait(h_nextn_backend, ev_h_nextn_read.get());
    }

    dtime.mark(2);

    // LLAMA_UBATCH_STATS=<n>: for decode calls of <= 64 tokens holding several sequences, how many ubatches each
    // call split into, printed every n such calls. One ubatch per call is the batched verify; more is a split
    static const int ubatch_stats = [] {
        const char * e = getenv("LLAMA_UBATCH_STATS");
        return e != nullptr ? std::max(1, atoi(e)) : 0;
    }();
    struct ubatch_stats_t {
        int64_t calls = 0, ubatches = 0, seqs = 0, tokens = 0, split = 0;
    };
    static ubatch_stats_t ubs[2];
    const bool ubs_on = ubatch_stats > 0 && n_tokens_all <= 64 && balloc->get_n_used_seqs() > 1;
    int32_t ubs_n = 0;

    do {
        const auto & ubatch = mctx->get_ubatch();
        ubs_n++;

        // count the outputs in this ubatch
        {
            int32_t n_outputs_new = 0;

            if (n_outputs_all == n_tokens_all) {
                n_outputs_new = ubatch.n_tokens;
            } else {
                for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
                    n_outputs_new += (int32_t) (ubatch.output[i] != 0);
                }
            }

            // needs to happen before the graph is built
            n_outputs = n_outputs_new;
        }

        ggml_status status;

        snapshot_plan(ubatch);
        yield_first_ubatch = n_outputs_prev == 0 && n_tokens_prev == 0;
        if (!nested) {
            yield_n_outputs = n_outputs_all;
        }
        const auto * res = process_ubatch(ubatch, ctx_type_to_graph_type(cparams.ctx_type), mctx.get(), status);
        yield_first_ubatch = false;
        if (res) {
            for (size_t i = 0; i < snap_cur_at.size(); ++i) {
                snap_ok[snap_cur_base + i] = true;
            }
        }
        snap_cur_at.clear();

        if (!res) {
            // the last ubatch failed or was aborted -> remove all positions of that ubatch from the memory module
            llama_pos pos_min[LLAMA_MAX_SEQ];
            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                pos_min[s] = std::numeric_limits<llama_pos>::max();
            }

            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                const auto & seq_id = ubatch.seq_id[i][0];

                pos_min[seq_id] = std::min(pos_min[seq_id], ubatch.pos[i]);
            }

            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                if (pos_min[s] == std::numeric_limits<llama_pos>::max()) {
                    continue;
                }

                LLAMA_LOG_WARN("%s: removing memory module entries for seq_id = %d, pos = [%d, +inf)\n", __func__, s, pos_min[s]);

                memory->epoch.bump(s);
                memory->seq_rm(s, pos_min[s], -1);
            }

            switch (status) {
                case GGML_STATUS_ABORTED:      return  2;
                case GGML_STATUS_ALLOC_FAILED: return -2;
                case GGML_STATUS_FAILED:       return -3;
                case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
            }
        }

        // plot the computation graph in dot format (for debugging purposes)
        //if (n_past%100 == 0) {
        //    ggml_graph_dump_dot(gf, NULL, "llama.dot");
        //}

        auto * t_logits  = res->get_logits();
        auto * t_embd    = cparams.embeddings       ? res->get_embd()     : nullptr;
        auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn()  : nullptr;

        if (t_embd && res->get_embd_pooled()) {
            t_embd = res->get_embd_pooled();
        }

        llama_lm_head_2stage_collect(res->get_gf());

        auto * t_embd_span = cparams.embeddings && ubatch.span ? res->get_embd_span() : nullptr;

        // extract logits
        if (logits.data && t_logits && n_outputs > 0 && needs_raw_logits(ubatch, sampling.samplers)) {
            ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched_cur(), t_logits);
            GGML_ASSERT(backend_res != nullptr);
            GGML_ASSERT(logits.data != nullptr);

            float * logits_out = logits.data + n_outputs_prev*n_vocab;

            if (n_outputs) {
                GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                GGML_ASSERT((n_outputs_prev + n_outputs)*n_vocab <= (int64_t) logits.size);
                ggml_backend_tensor_get_async(backend_res, t_logits, logits_out, 0, n_outputs*n_vocab*sizeof(float));
            }
        }

        // extract embeddings
        if (embd.data && t_embd_span) {
            output_embd_spans(ubatch, t_embd_span);
        } else if (embd.data && t_embd && n_outputs > 0) {
            ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched_cur(), t_embd);
            GGML_ASSERT(backend_embd != nullptr);

            switch (cparams.pooling_type) {
                case LLAMA_POOLING_TYPE_NONE:
                    {
                        // extract token embeddings
                        GGML_ASSERT(embd.data != nullptr);
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        float * embd_out = embd.data + n_outputs_prev*n_embd_out;

                        if (n_outputs) {
                            GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                            GGML_ASSERT((n_outputs_prev + n_outputs)*n_embd_out <= (int64_t) embd.size);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_out, 0, n_outputs*n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_MEAN:
                case LLAMA_POOLING_TYPE_CLS:
                case LLAMA_POOLING_TYPE_LAST:
                    {
                        // extract sequence embeddings (cleared before processing each batch)
                        auto & embd_seq_out = embd_seq;

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_embd_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_RANK:
                    {
                        // extract the rerank score - n_cls_out floats per sequence
                        auto & embd_seq_out = embd_seq;

                        const uint32_t n_cls_out = hparams.n_cls_out;

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_cls_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_UNSPECIFIED:
                    {
                        GGML_ABORT("unknown pooling type");
                    }
            }
        }

        // [TAG_EXTRACT_TARGET_EMBEDDINGS]
        bool extract_all_idxs = extract_layer_inputs(res, n_tokens_prev, ubatch.n_tokens);

        // extract nextn embeddings before
        // only meaningful in LLAMA_POOLING_TYPE_NONE (per-token); other pooling modes are ignored.
        {
            const bool masked    = cparams.embeddings_nextn_masked;
            const int64_t n_rows = masked ? n_outputs       : (int64_t) ubatch.n_tokens;
            const int64_t offset = masked ? n_outputs_prev  : n_tokens_prev;

            // the device buffer replaces the host extraction, see build_h_nextn_dev()
            if (embd_nextn.data && t_h_nextn && n_rows > 0 && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE && !write_h_nextn) {
                ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched_cur(), t_h_nextn);
                GGML_ASSERT(backend_h != nullptr);

                const uint32_t n_embd  = hparams.n_embd_nextn();
                float * embd_nextn_out = embd_nextn.data + offset*n_embd;

                GGML_ASSERT((offset + n_rows)*n_embd <= (int64_t) embd_nextn.size);
                ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn_out, 0, n_rows*n_embd*sizeof(float));
                extract_all_idxs = extract_all_idxs || !masked;
            }
        }

        if (extract_all_idxs) {
            GGML_ASSERT(ubatch.data && ubatch.data->batch_idxs.size() == ubatch.n_tokens);
            GGML_ASSERT(embd_batch_idxs.size() == (size_t) n_tokens_prev);
            const auto & batch_idxs = ubatch.data->batch_idxs;
            embd_batch_idxs.insert(embd_batch_idxs.end(), batch_idxs.begin(), batch_idxs.end());
        }

        if (has_samplers) {
            const auto stride = n_vocab;

            // async copy the sampling data from the backend to the host
            copy_tensor_async_rows(res->t_sampled,        sampling.sampled,    1,      n_outputs_prev, sched_cur());
            copy_tensor_async_rows(res->t_sampled_logits, sampling.logits,     stride, n_outputs_prev, sched_cur(), &sampling.logits_count);
            copy_tensor_async_rows(res->t_sampled_probs,  sampling.probs,      stride, n_outputs_prev, sched_cur(), &sampling.probs_count);
            copy_tensor_async_rows(res->t_candidates,     sampling.candidates, stride, n_outputs_prev, sched_cur(), &sampling.candidates_count);
        }

        n_outputs_prev += n_outputs;
        n_tokens_prev  += ubatch.n_tokens;
    } while (mctx->next());
    dtime.mark(3);

    if (ubs_on) {
        auto & u = ubs[cparams.embeddings_nextn_dev ? 1 : 0];
        u.calls++;
        u.ubatches += ubs_n;
        u.seqs     += balloc->get_n_used_seqs();
        u.tokens   += n_tokens_all;
        u.split    += ubs_n > 1;
        if (u.calls % ubatch_stats == 0) {
            LLAMA_LOG_INFO("%s: ubatch-stats: %" PRId64 " multi-seq calls, %.2f seqs and %.1f tokens per call, "
                    "%.2f ubatches per call, %" PRId64 " split\n", __func__, u.calls, (double) u.seqs / u.calls,
                    (double) u.tokens / u.calls, (double) u.ubatches / u.calls, u.split);
        }
    }

    if (layer_inp_dev && ev_layer_inp_written) {
        ggml_backend_event_record(ev_layer_inp_written.get(), layer_inp_backend);
    }
    if (write_h_nextn) {
        ggml_backend_event_record(ev_h_nextn_written.get(), h_nextn_backend);
        ev_h_nextn_written_recorded = true;
    }
    if (state_src) {
        if (state_backend) {
            ggml_backend_event_record(state_src->ev_h_nextn_read.get(), state_backend);
            state_src->ev_h_nextn_read_recorded = true;
        } else {
            synchronize();
        }
    }
    if (inject_src) {
        if (inject_backend) {
            ggml_backend_event_record(inject_src->ev_layer_inp_read.get(), inject_backend);
            inject_src->ev_layer_inp_read_recorded = true;
        } else {
            synchronize();
        }
    }

    // set to total number of outputs in the batch, for use in llama_get_logits_ith
    n_outputs = n_outputs_all;

    // set output mappings
    if (n_outputs > 0) {
        bool sorted_output = true;

        auto & out_ids = balloc->get_out_ids();

        GGML_ASSERT(out_ids.size() == (size_t) n_outputs);

        for (int64_t i = 0; i < n_outputs; ++i) {
            int64_t out_id = out_ids[i];
            output_ids[out_id] = i;
            if (out_id != i) {
                sorted_output = false;
            }
        }

        // make the outputs have the same order they had in the user-provided batch
        // note: this is mostly relevant for recurrent models atm
        if (!sorted_output && n_outputs > 1) {
            GGML_ASSERT((size_t) n_outputs == out_ids.size());

            // TODO: is there something more efficient which also minimizes swaps?
            // selection sort, to minimize swaps (from https://en.wikipedia.org/wiki/Selection_sort)
            for (uint32_t i = 0; i < n_outputs - 1; ++i) {
                uint32_t j_min = i;
                for (uint32_t j = i + 1; j < n_outputs; ++j) {
                    if (out_ids[j] < out_ids[j_min]) {
                        j_min = j;
                    }
                }
                if (j_min == i) {
                    continue;
                }
                std::swap(out_ids[i], out_ids[j_min]);

                // remember the swaps and apply them lazily upon logits/embeddings access
                output_swaps.push_back({ i, j_min });
            }

            std::fill(output_ids.begin(), output_ids.end(), -1);

            for (uint32_t i = 0; i < n_outputs; ++i) {
                output_ids[out_ids[i]] = i;
            }
        }
    }

    // wait for the computation to finish (automatically done when obtaining the model output)
    //synchronize();

    hp_exit_us = ggml_time_us();
    if (hp_on) {
        LLAMA_LOG_WARN("host-prof: decode of %u tokens took %.1f ms on the host\n", n_tokens_all, (hp_exit_us - hp_t0)/1e3);
    }

    return 0;
}

//
// output
//

uint32_t llama_context::output_reserve(int32_t n_outputs) {
    const auto & hparams = model.hparams;
    const auto & vocab   = model.vocab;

    const int64_t n_outputs_max = std::max<int64_t>(n_outputs, n_seq_max());

    const auto n_batch    = cparams.n_batch;
    const auto n_vocab    = vocab.n_tokens();
    const auto n_embd     = hparams.n_embd;
    const auto n_embd_out   = hparams.n_embd_out();
    const auto n_embd_nextn = hparams.n_embd_nextn();

    bool has_logits     = !cparams.embeddings || graph_has_logits;
    bool has_embd       = cparams.embeddings;
    bool has_embd_nextn = cparams.embeddings_nextn;

    // TODO: hacky enc-dec support
    if (model.arch == LLM_ARCH_T5 || model.arch == LLM_ARCH_COHERE_ASR_V2) {
        has_logits = true;
        has_embd   = true;
    }

    size_t backend_float_count = 0;
    size_t backend_token_count = 0;
    size_t embd_layer_inp_float_count = 0;

    logits.size     = has_logits     ? n_vocab*n_outputs_max     : 0;
    embd.size       = has_embd       ? n_embd_out*n_outputs_max  : 0;
    embd_nextn.size = has_embd_nextn ? n_embd_nextn*n_outputs_max : 0;

    if (has_embd_nextn && !cparams.embeddings_nextn_masked) {
        // unmasked: nextn row exists for every token in the batch, not just
        // those flagged via batch.logits[i] -> size by token count instead.
        embd_nextn.size = (size_t) n_embd_nextn * n_batch;
    }

    for (bool enabled : cparams.embeddings_layer_inp) {
        if (enabled && !cparams.embeddings_layer_inp_dev) {
            embd_layer_inp_float_count += (size_t) n_embd * n_batch;
        }
    }

    // Allocate backend sampling output buffers if there are backend samplers configured.
    const bool has_sampling = !sampling.samplers.empty();
    if (has_sampling) {
        backend_float_count = 2 * n_vocab * n_outputs_max;      // logits + probs
        backend_token_count = (1 + n_vocab) * n_outputs_max;    // sampled + candidates
    }

    if (output_ids.empty()) {
        // init, never resized afterwards
        output_ids.resize(n_batch);
    }

    const size_t prev_size = buf_output ? ggml_backend_buffer_get_size(buf_output.get()) : 0;
    const size_t new_size  =
        (logits.size + embd.size + embd_nextn.size + embd_layer_inp_float_count + backend_float_count) * sizeof(float) +
        (                                                                         backend_token_count) * sizeof(llama_token);

    // alloc only when more than the current capacity is required
    // TODO: also consider shrinking the buffer
    if (!buf_output || prev_size < new_size) {
        if (buf_output) {
#ifndef NDEBUG
            // This doesn't happen often, but may be annoying in some cases (like the HellaSwag benchmark)
            LLAMA_LOG_DEBUG("%s: reallocating output buffer from size %.02f MiB to %.02f MiB\n", __func__, prev_size / 1024.0 / 1024.0, new_size / 1024.0 / 1024.0);
#endif
            synchronize();

            // TODO: not needed?
            buf_output = nullptr;
            logits.data = nullptr;
            embd.data = nullptr;
            embd_nextn.data = nullptr;
            for (auto & layer_inp : embd_layer_inp) {
                layer_inp = {nullptr, 0};
            }
        }

        auto * buft = ggml_backend_cpu_buffer_type();
        // try to use the host buffer of the device where the output tensor is allocated for faster transfer to system memory
        auto * output_dev = model.dev_output();
        auto * output_dev_host_buft = output_dev ? ggml_backend_dev_host_buffer_type(output_dev) : nullptr;
        if (output_dev_host_buft) {
            buft = output_dev_host_buft;
        }
        buf_output.reset(ggml_backend_buft_alloc_buffer(buft, new_size));
        if (buf_output == nullptr) {
            LLAMA_LOG_ERROR("%s: failed to allocate output buffer of size %.2f MiB\n", __func__, new_size / (1024.0 * 1024.0));
            return 0;
        }
        ggml_backend_buffer_clear(buf_output.get(), 0);
    }

    float * output_base = (float *) ggml_backend_buffer_get_base(buf_output.get());

    size_t offset = 0;
    uint8_t * base = (uint8_t *) output_base;

    logits = has_logits ? buffer_view<float>{output_base, logits.size} : buffer_view<float>{nullptr, 0};
    offset += logits.size * sizeof(float);

    embd = has_embd ? buffer_view<float>{(float *) (base + offset), embd.size} : buffer_view<float>{nullptr, 0};
    offset += embd.size * sizeof(float);

    embd_nextn = has_embd_nextn ? buffer_view<float>{(float *) (base + offset), embd_nextn.size} : buffer_view<float>{nullptr, 0};
    offset += embd_nextn.size * sizeof(float);

    for (uint32_t il = 0; il < embd_layer_inp.size(); ++il) {
        if (cparams.embeddings_layer_inp[il] && !cparams.embeddings_layer_inp_dev) {
            embd_layer_inp[il] = buffer_view<float>{(float *) (base + offset), (size_t) n_embd * n_batch};
            offset += embd_layer_inp[il].size * sizeof(float);
        } else {
            embd_layer_inp[il] = buffer_view<float>{nullptr, 0};
        }
    }

    if (has_sampling) {
        sampling.logits = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.logits.size * sizeof(float);

        sampling.probs = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.probs.size * sizeof(float);

        sampling.sampled = {(llama_token *) (base + offset), (size_t)n_outputs_max};
        offset += sampling.sampled.size * sizeof(llama_token);

        sampling.candidates = {(llama_token *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.candidates.size * sizeof(llama_token);

        // The count vectors keep track of the actual number of logits/probs/candidates
        // copied from the backend for each output row.

        sampling.logits_count.resize(n_outputs_max);
        sampling.probs_count.resize(n_outputs_max);
        sampling.candidates_count.resize(n_outputs_max);

        std::fill(sampling.logits_count.begin(),     sampling.logits_count.end(),     0);
        std::fill(sampling.probs_count.begin(),      sampling.probs_count.end(),      0);
        std::fill(sampling.candidates_count.begin(), sampling.candidates_count.end(), 0);

        std::fill_n(sampling.sampled.data, sampling.sampled.size, LLAMA_TOKEN_NULL);
    } else {
        sampling.logits     = {nullptr, 0};
        sampling.probs      = {nullptr, 0};
        sampling.sampled    = {nullptr, 0};
        sampling.candidates = {nullptr, 0};

        sampling.logits_count.clear();
        sampling.probs_count.clear();
        sampling.candidates_count.clear();
    }

    // set all ids as invalid (negative)
    std::fill(output_ids.begin(), output_ids.end(), -1);

    this->n_outputs = 0;

    GGML_ASSERT(n_outputs_max <= cparams.n_outputs_max);

    return n_outputs_max;
}

bool llama_context::extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens) {
    bool extracted = false;
    if (cparams.embeddings_layer_inp_dev) {
        return extracted;
    }
    for (uint32_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
        if (!cparams.embeddings_layer_inp[il]) {
            continue;
        }
        if (!embd_layer_inp[il].has_data()) {
            GGML_ABORT("output layer input buffer not allocated");
        }
        ggml_tensor * t = res->get_layer_inp((int) il);
        if (!t) {
            GGML_ABORT("layer input tensor not found");
        }

        const size_t nbytes = ggml_nbytes(t);
        const size_t nfloats = nbytes / sizeof(float);
        GGML_ASSERT(n_tokens > 0);
        GGML_ASSERT(nfloats % n_tokens == 0);

        const size_t row_floats = nfloats / n_tokens;
        GGML_ASSERT(row_floats == model.hparams.n_embd);
        const size_t dst_offset = token_offset * row_floats;
        GGML_ASSERT(dst_offset + nfloats <= embd_layer_inp[il].size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched_cur(), t);
        GGML_ASSERT(backend != nullptr);
        // Tensor-split backends require a zero source offset.
        ggml_backend_tensor_get_async(backend, t, embd_layer_inp[il].data + dst_offset, 0, nbytes);
        extracted = true;
    }
    return extracted;
}

void llama_context::output_reorder() {
    const uint64_t n_vocab     = model.vocab.n_tokens();
    const uint64_t n_embd      = model.hparams.n_embd;
    const uint64_t n_embd_out  = model.hparams.n_embd_out();
    const uint64_t n_embd_nextn = model.hparams.n_embd_nextn();

    for (size_t s = 0; s < output_swaps.size(); ++s) {
        const uint64_t i0 = output_swaps[s].i0;
        const uint64_t i1 = output_swaps[s].i1;

        if (logits.size > 0) {
            for (uint64_t k = 0; k < n_vocab; k++) {
                std::swap(logits.data[i0*n_vocab + k], logits.data[i1*n_vocab + k]);
            }
        }

        if (embd.size > 0) {
            for (uint64_t k = 0; k < n_embd_out; k++) {
                std::swap(embd.data[i0*n_embd_out + k], embd.data[i1*n_embd_out + k]);
            }
        }

        if (embd_nextn.size > 0 && cparams.embeddings_nextn_masked) {
            for (uint64_t k = 0; k < n_embd_nextn; k++) {
                std::swap(embd_nextn.data[i0*n_embd_nextn + k], embd_nextn.data[i1*n_embd_nextn + k]);
            }
        }

        if (!sampling.samplers.empty()) {
            assert(sampling.logits.size > 0);
            assert(sampling.probs.size > 0);
            assert(sampling.candidates.size > 0);
            assert(sampling.sampled.size > 0);
            assert(sampling.logits_count.size() > 0);
            assert(sampling.probs_count.size() > 0);
            assert(sampling.candidates_count.size() > 0);

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.logits.data[i0*n_vocab + k], sampling.logits.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.probs.data[i0*n_vocab + k], sampling.probs.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.candidates.data[i0*n_vocab + k], sampling.candidates.data[i1*n_vocab + k]);
            }

            std::swap(sampling.sampled.data[i0],     sampling.sampled.data[i1]);
            std::swap(sampling.logits_count[i0],     sampling.logits_count[i1]);
            std::swap(sampling.probs_count[i0],      sampling.probs_count[i1]);
            std::swap(sampling.candidates_count[i0], sampling.candidates_count[i1]);
        }
    }

    output_swaps.clear();

    // [TAG_EXTRACT_TARGET_EMBEDDINGS]
    // Layer inputs and unmasked NextN embeddings contain all token rows, independent of logits selection.
    for (size_t i = 0; i < embd_batch_idxs.size(); ++i) {
        while (embd_batch_idxs[i] != (int32_t) i) {
            const int32_t j = embd_batch_idxs[i];
            GGML_ASSERT(j >= 0 && (size_t) j < embd_batch_idxs.size());
            if (embd_nextn.has_data() && !cparams.embeddings_nextn_masked) {
                for (size_t k = 0; k < n_embd_nextn; ++k) {
                    std::swap(embd_nextn.data[i*n_embd_nextn + k], embd_nextn.data[j*n_embd_nextn + k]);
                }
            }
            for (auto & layer : embd_layer_inp) {
                if (layer.has_data()) {
                    for (size_t k = 0; k < n_embd; ++k) {
                        std::swap(layer.data[i*n_embd + k], layer.data[j*n_embd + k]);
                    }
                }
            }
            std::swap(embd_batch_idxs[i], embd_batch_idxs[j]);
        }
    }
    embd_batch_idxs.clear();
}

//
// graph
//

llama_graph_keep_info llama_context::graph_keep_info() const {
    llama_graph_keep_info info;
    info.width_max = gf_res_width_max;
    info.bytes_cap = gf_res_width_bytes_max;
    // the same size llm_graph_result::reset gives its meta buffer
    const size_t max_nodes = graph_max_nodes();
    info.meta_bytes = ggml_tensor_overhead()*max_nodes + ggml_graph_overhead_custom(max_nodes, false);
    info.n_nodes    = graph_nodes_max;
    if (gf_res_width_max > 0) {
        if (gf_res_width_cap > 0) {
            // the entry cap; the byte cap may hold fewer, so this stays an upper bound
            info.capped     = true;
            info.n_keep_max = (uint32_t) gf_res_width_cap;
        } else if (gf_res_width_bytes_max > 0) {
            // no entry cap: every kept graph holds at least its meta buffer, so the byte cap bounds the count
            info.capped     = true;
            info.n_keep_max = (uint32_t) std::min<size_t>(UINT32_MAX,
                    gf_res_width_bytes_max / std::max<size_t>(1, info.meta_bytes));
        } else {
            info.capped     = false;
            info.n_keep_max = gf_res_width_max * (gf_res_width_max + 3) / 2;
        }
    }
    info.n_kept     = (uint32_t) gf_res_width.size();
    info.kept_bytes = gf_res_width_bytes;
    info.kept_bytes_peak = gf_res_width_bytes_peak;
    info.n_kept_peak     = gf_res_width_n_peak;
    info.n_dropped       = gf_res_width_dropped;
    return info;
}

llama_context_mem_info llama_context::mem_info() const {
    llama_context_mem_info info;
    if (balloc) {
        info.ubatch_pool_entries = balloc->udata_pool_size();
        info.ubatch_pool_bytes   = balloc->udata_pool_bytes();
    }
    info.state_device_entries = (uint32_t) mem_storage.size();
    for (const auto & entry : mem_storage) {
        info.state_device_bytes += mem_storage_entry_bytes(entry.second);
    }
    if (sched) {
        ggml_backend_sched_get_hash_info(sched.get(), &info.parent_hash_used, &info.parent_hash_size);
    }
    return info;
}

uint32_t llama_context::graph_max_nodes() const {
    uint32_t res = std::max<uint32_t>(1024u, model.graph_nodes_per_tensor()*model.n_tensors());
    for (const auto & lora : model.loras) {
        res += lora->get_n_nodes();
    }

    // the MoE cache adds a lookup to each MoE layer, and a second expert path with a CPU share (up to ~16 tensors per layer),
    // which the per-tensor estimates above do not cover for models with few tensors per layer
    if (cparams.moe_cache_size > 0) {
        res += 32u*model.hparams.n_layer_all;
    }

    // a quantized KV cache may rotate Q and K (K cache) and V and the attention output (V cache) of each layer,
    // 3 nodes per rotation plus the rotation matrices, which the per-tensor estimate above does not cover for
    // models with few tensors per layer (e.g. fused QKV)
    if (cparams.kv_quantized) {
        res += 16u*model.hparams.n_layer_all;
    }

    // every sampler builds n_outputs_max_per_seq chains, see llm_graph_context::build_sampling
    for (const auto & [seq_id, sampler] : sampling.samplers) {
        res += llama_sampler_backend_n_nodes(sampler) * cparams.n_outputs_max_per_seq;
    }

    if (cparams.training) {
        res *= 4;
    }

    return res;
}

llm_graph_result * llama_context::get_gf_res_reserve() const {
    return static_cast<llm_graph_result *>(gf_res_reserve.get());
}

llm_graph_result * llama_context::get_gf_res_prev() {
    return gf_res_prev[n_outputs > 0].get();
}

// pack sampler outputs into as few sequences as possible before using sequences without samplers
static void ubatch_prepare_reserve(
              llama_ubatch                            & ubatch,
              uint32_t                                  n_outputs,
        const std::map<llama_seq_id, llama_sampler *> & samplers,
              uint32_t                                  n_outputs_max_per_seq) {
    const uint32_t n_seqs       = ubatch.n_seqs;
    const uint32_t n_seq_tokens = ubatch.n_seq_tokens;

    for (uint32_t s = 0; s < n_seqs; ++s) {
        for (uint32_t t = 0; t < n_seq_tokens; ++t) {
            const uint32_t i = s * n_seq_tokens + t;
            ubatch.n_seq_id[i] = 1;
            ubatch.seq_id[i] = &ubatch.seq_id_unq[s];
        }
    }

    // sequences with a sampler that fit in this ubatch
    std::vector<uint32_t> sampler_seqs;
    std::vector<bool> has_sampler(n_seqs, false);
    for (const auto & entry : samplers) {
        const llama_seq_id seq_id = entry.first;
        if (seq_id < 0 || (uint32_t) seq_id >= n_seqs) {
            continue;
        }

        sampler_seqs.push_back(seq_id);
        has_sampler[seq_id] = true;
    }

    uint32_t n_outputs_set = 0;

    const uint32_t n_outputs_per_seq = std::min(n_seq_tokens, n_outputs_max_per_seq);
    for (uint32_t s : sampler_seqs) {
        if (n_outputs_set >= n_outputs) {
            break;
        }

        for (uint32_t t = 0; t < n_outputs_per_seq && n_outputs_set < n_outputs; ++t) {
            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }

    // use sequences without samplers for any remaining outputs
    for (uint32_t t = 0; t < n_seq_tokens && n_outputs_set < n_outputs; ++t) {
        for (uint32_t s = 0; s < n_seqs && n_outputs_set < n_outputs; ++s) {
            if (has_sampler[s]) {
                continue;
            }

            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }
}

ggml_cgraph * llama_context::graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only, size_t * sizes) {
    LLAMA_LOG_DEBUG("%s: reserving a graph for ubatch with n_tokens = %4u, n_seqs = %2u, n_outputs = %4u\n", __func__, n_tokens, n_seqs, n_outputs);
    GGML_ASSERT(n_outputs >= 1);

    if (n_tokens % n_seqs != 0) {
        n_tokens = ((n_tokens + (n_seqs - 1)) / n_seqs) * n_seqs; // round to next multiple of n_seqs
        LLAMA_LOG_DEBUG("%s: making n_tokens a multiple of n_seqs - n_tokens = %u, n_seqs = %u, n_outputs = %u\n", __func__, n_tokens, n_seqs, n_outputs);
    }

    ggml_backend_sched_reset(sched.get());

    // when the scheduler is reset, we cannot reuse old graphs, so we reset the previous graph results
    for (auto & res : gf_res_prev) {
        res->reset();
    }
    gf_res_prev_active = nullptr;
    graph_width_clear();

    // [layer-yield] the lane graph keeps a scheduler of its own, which this reserve leaves alone. It was built
    // against the memory of the cell count before a pool resize (its views reach into the buffers the resize
    // freed), so it is rebuilt at its next use
    if (gf_res_lane) {
        gf_res_lane->reset();
        gf_res_lane_alloc = false;
    }

    // store the n_outputs as it is, and restore it afterwards
    // TODO: not sure if needed, might simplify in the future by removing this
    const auto save_n_outputs = this->n_outputs;

    this->n_outputs = n_outputs;

    llama_batch_allocr balloc(model.hparams.n_pos_per_embd());
    llama_ubatch ubatch = balloc.ubatch_reserve(n_tokens/n_seqs, n_seqs);

    ubatch_prepare_reserve(ubatch, n_outputs, sampling.samplers, cparams.n_outputs_max_per_seq);

    auto * res = gf_res_reserve.get();

    const auto gparams = graph_params(res, ubatch, mctx, ctx_type_to_graph_type(cparams.ctx_type));

    res->reset();

    auto * gf = model.build_graph(gparams);
    if (gf) {
        graph_nodes_max = std::max<uint32_t>(graph_nodes_max, (uint32_t) ggml_graph_n_nodes(gf));
    }

    // the build pointed the bound samplers' inputs at this graph, which is never allocated: no kept graph (the
    // layer-yield lane survives a reserve) may set its sampling inputs again before a rebuild
    sampling_res = nullptr;

    if (gf && n_tokens > n_seqs) {
        llama_graph_size_dump(gf, n_tokens);
    }

    // check the graph before scheduling: cross-backend copies break the producer chain that the check follows
    if (!hadamard_verified && gf && (!model.hdmd.rot.empty() || !model.hdmd.inv.empty())) {
        llama_verify_hadamard_graph(gf, model.hdmd.rot, model.hdmd.inv, moe_cache.get());
        hadamard_verified = true;
    }

    this->n_input_tensors = llama_graph_n_input_tensors(gf);
    this->n_outputs = save_n_outputs;

    // let devices preprocess the graph (e.g. remote devices prefetch supports_op results)
    for (auto & backend : backends) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        auto * graph_preprocess_fn = reg ? (ggml_backend_dev_graph_preprocess_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_graph_preprocess") : nullptr;
        if (graph_preprocess_fn) {
            graph_preprocess_fn(dev, gf);
        }
    }

    // initialize scheduler with the specified graph
    if (split_only) {
        if (sizes) {
            ggml_backend_sched_reserve_size(sched.get(), gf, sizes);
        } else {
            ggml_backend_sched_split_graph(sched.get(), gf);
        }
    } else if (!ggml_backend_sched_reserve(sched.get(), gf)) {
        GGML_ASSERT(!sizes);
        LLAMA_LOG_ERROR("%s: failed to allocate compute buffers\n", __func__);
        // a failed reserve can free the compute buffer, and a new one at the same address does not hold the MoE cache banks
        if (moe_cache) {
            moe_cache->borrow_invalidate();
        }
        return nullptr;
    }

    return gf;
}

llm_graph_params llama_context::graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype) const {
    return {
        /*.model       =*/ &model,
        /*.cparams     =*/ cparams,
        /*.ubatch      =*/ ubatch,
        /*.gtype       =*/ gtype,
        /*.sched       =*/ sched.get(),
        /*.backend_cpu =*/ backend_cpu,
        /*.cvec        =*/ cvec.get(),
        /*.loras       =*/ loras.get(),
        /*.mctx        =*/ mctx,
        /*.cross       =*/ &cross,
        /*.moe_cache   =*/ moe_cache.get(),
        /*.layer_inp_dev =*/ layer_inp_dev,
        /*.layer_inp_src =*/ supports_embd_row() ? cparams.ctx_other->get_layer_inp_dev() : nullptr,
        /*.h_nextn_dev   =*/ cparams.embeddings_nextn_dev ? h_nextn_dev : nullptr,
        /*.h_nextn_src   =*/ supports_state_row() ? cparams.ctx_state_src->get_h_nextn_dev() : nullptr,
        /*.w_scales    =*/ &model.w_scales,
        /*.samplers    =*/ sampling.samplers,
        /*.n_outputs   =*/ n_outputs,
        /*.cb          =*/ graph_get_cb(sched.get()),
        /*.res         =*/ res,
        /*.snap_at     =*/ snap_cur_at,
        /*.snap_base   =*/ snap_cur_base, // a plane column is the request's index
    };
}

void llama_context::graph_params_fill(
                     llm_graph_params & out,
                     llm_graph_result * res,
                   const llama_ubatch & ubatch,
         const llama_memory_context_i * mctx,
                         llm_graph_type gtype,
                ggml_backend_sched_t sched_build) const {
    out.model         = &model;
    out.cparams       = cparams;
    out.ubatch        = ubatch;
    out.gtype         = gtype;
    // the graph is split and allocated by sched_build (a kept graph's child scheduler or the lane's), so the
    // backend assignments made while building it belong in that scheduler, not in the parent's table
    out.sched         = sched_build;
    out.backend_cpu   = backend_cpu;
    out.cvec          = cvec.get();
    out.loras         = loras.get();
    out.mctx          = mctx;
    out.cross         = &cross;
    out.moe_cache     = moe_cache.get();
    out.layer_inp_dev = layer_inp_dev;
    out.layer_inp_src = supports_embd_row() ? cparams.ctx_other->get_layer_inp_dev() : nullptr;
    out.h_nextn_dev   = cparams.embeddings_nextn_dev ? h_nextn_dev : nullptr;
    out.h_nextn_src   = supports_state_row() ? cparams.ctx_state_src->get_h_nextn_dev() : nullptr;
    out.w_scales      = &model.w_scales;
    out.samplers      = sampling.samplers;
    out.n_outputs     = n_outputs;
    out.cb            = graph_get_cb(sched_build);
    out.res           = res;
    out.snap_at       = snap_cur_at;
    out.snap_base     = snap_cur_base; // a plane column is the request's index
}

void llama_context::sched_graph_realloc(ggml_backend_sched_t sched, ggml_cgraph * gf, bool backend_ids_changed, bool graph_size_changed, void * user_data) {
    // reallocating after the backend assignments changed is expected, trace only the unexpected ones
    if (backend_ids_changed) {
        return;
    }

    auto * lctx = static_cast<llama_context *>(user_data);

    if (graph_size_changed) {
        lctx->n_reallocs_diff++;
    } else {
        lctx->n_reallocs_same++;
    }

    LLAMA_LOG_INFO("%s: graph reallocation: nodes = %d (changed = %d), splits = %d, n_same = %d, n_diff = %d\n",
            __func__, ggml_graph_n_nodes(gf), graph_size_changed, ggml_backend_sched_get_n_splits(sched),
            lctx->n_reallocs_same, lctx->n_reallocs_diff);
}

void llama_context::graph_set_threads(bool batched) {
    int n_threads        = batched ? cparams.n_threads_batch : cparams.n_threads;
    ggml_threadpool_t tp = batched ? threadpool_batch        : threadpool;

    if (backend_cpu != nullptr) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
        auto * set_threadpool_fn = (decltype(ggml_backend_cpu_set_threadpool) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool");
        if (set_threadpool_fn) {
            set_threadpool_fn(backend_cpu, tp);
        }
    }

    // set the number of threads for all the backends
    for (const auto & set_n_threads_fn : set_n_threads_fns) {
        set_n_threads_fn.second(set_n_threads_fn.first, n_threads);
    }
}

bool llama_context::set_layer_yield(int32_t every, int32_t min_tokens, llama_yield_callback cb, void * user_data) {
    GGML_ASSERT(yield_depth == 0);
    if (every > 0 && cb != nullptr && !ctx_children.empty()) {
        LLAMA_LOG_WARN("%s: a draft context shares the compute buffers, layer yield stays off\n", __func__);
        return false;
    }
    yield_every = cb != nullptr ? std::max(0, every) : 0;
    yield_min   = std::max(1, min_tokens);
    yield_cb    = cb;
    yield_ud    = user_data;
    if (yield_every > 0) {
        LLAMA_LOG_INFO("%s: layer yield every %d layers for ubatches of %d+ tokens\n", __func__, yield_every, yield_min);
    }
    return true;
}

// the conditions that hold for every ubatch of the context; yield_qualifies adds the per-ubatch ones
bool llama_context::layer_yield_ready() const {
    return yield_every > 0 && yield_cb != nullptr && yield_depth == 0 && memory != nullptr &&
        cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && !cparams.embeddings && !moe_cache;
}

bool llama_context::yield_qualifies(const llama_ubatch & ubatch, llm_graph_type gtype) const {
    // only token input pauses: embeddings (a media chunk) come from helpers the caller cannot step inside
    if (!layer_yield_ready() || !yield_first_ubatch || ubatch.n_tokens < (uint32_t) yield_min || ubatch.token == nullptr || ubatch.has_embd() ||
            !(gtype == LLM_GRAPH_TYPE_DEFAULT || gtype == LLM_GRAPH_TYPE_DECODER) || snap_seq >= 0) {
        return false;
    }
    // a sampler chain of a paused sequence that another sequence also uses would be re-pointed and begun by the
    // decode inside the pause
    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
        const auto it = sampling.samplers.find(ubatch.seq_id_unq[s]);
        if (it == sampling.samplers.end()) {
            continue;
        }
        for (const auto & [seq_id, smpl] : sampling.samplers) {
            if (smpl == it->second && seq_id != it->first &&
                    std::find(ubatch.seq_id_unq, ubatch.seq_id_unq + ubatch.n_seqs_unq, seq_id) == ubatch.seq_id_unq + ubatch.n_seqs_unq) {
                return false;
            }
        }
    }
    return true;
}

// the residual stream after every yield_every-th layer; the graph order makes any node a valid cut
void llama_context::yield_mark(ggml_cgraph * gf) const {
    const int n_layer = (int) model.hparams.n_layer();
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * t = ggml_graph_node(gf, i);
        const char * name = ggml_get_name(t);
        const char * num = nullptr;
        if (strncmp(name, "l_out-", 6) == 0) {
            num = name + 6;
        } else if (strncmp(name, "l_last-", 7) == 0) {
            num = name + 7;
        }
        t->flags &= ~GGML_TENSOR_FLAG_YIELD;
        // the node itself, not a view or reshape of it ("l_out-3 (reshaped)"): a second cut right after the first
        // would pause again with no layer in between
        if (num == nullptr || *num == '\0' || num[strspn(num, "0123456789")] != '\0') {
            continue;
        }
        const int il = atoi(num);
        if ((il + 1) % yield_every == 0 && il + 1 < n_layer) {
            t->flags |= GGML_TENSOR_FLAG_YIELD;
        }
    }
}

void llama_context::yield_trampoline(void * user_data) {
    static_cast<llama_context *>(user_data)->yield_run();
}

// a decode inside the callback rewrites the output bookkeeping, which the paused ubatch fills only after its graph
void llama_context::yield_run() {
    const int32_t        n_outputs_saved    = n_outputs;
    std::vector<int32_t> output_ids_saved   = output_ids;
    auto                 output_swaps_saved = std::move(output_swaps);
    auto                 embd_idxs_saved    = std::move(embd_batch_idxs);
    copy_experts_info    copy_saved         = copy_experts;
    ggml_backend_sched_t sched_saved        = sched_active;
    output_swaps.clear();
    embd_batch_idxs.clear();

    if (!balloc_lane) {
        balloc_lane = std::make_unique<llama_batch_allocr>(model.hparams.n_pos_per_embd(),
                llm_arch_supports_mixed_batch(model.arch) && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT);
    }
    std::swap(balloc, balloc_lane);
    memory->set_pinned_seqs(yield_seqs, yield_pos_min);
    yield_depth++;
    n_yield++;

    yield_cb(yield_ud);

    yield_depth--;
    memory->set_pinned_seqs({}, {});
    std::swap(balloc, balloc_lane);

    // the inner decode sized the output views for its own outputs and left its sampling counts in them; the paused
    // ubatch is the first of its decode, so nothing of its own is in the buffer yet
    output_reserve((int32_t) yield_n_outputs);

    n_outputs       = n_outputs_saved;
    output_ids      = std::move(output_ids_saved);
    output_swaps    = std::move(output_swaps_saved);
    embd_batch_idxs = std::move(embd_idxs_saved);
    copy_experts    = std::move(copy_saved);
    sched_active    = sched_saved;
    graph_set_threads(yield_batched);

    // the reader of the rows the inner decode wrote must finish before the paused ubatch writes its own
    if (layer_inp_dev && ev_layer_inp_read && ev_layer_inp_read_recorded) {
        ggml_backend_event_wait(layer_inp_backend, ev_layer_inp_read.get());
    }
    if (h_nextn_dev != nullptr && ev_h_nextn_read && ev_h_nextn_read_recorded) {
        ggml_backend_event_wait(h_nextn_backend, ev_h_nextn_read.get());
    }
}

ggml_status llama_context::graph_compute(
            ggml_cgraph * gf,
                   bool   batched) {
    ggml_threadpool_t tp = batched ? threadpool_batch        : threadpool;

    decltype(ggml_threadpool_pause) * pause_fn = nullptr;

    if (backend_cpu != nullptr) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
        pause_fn = (decltype(ggml_threadpool_pause) *) ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_pause");
    }

    graph_set_threads(batched);

    copy_experts.reset();

    const bool prof = batched && llama_offload_prof();
    copy_experts.prof_on = prof;
    const int64_t prof_t0 = prof ? ggml_time_us() : 0;

    auto status = ggml_backend_sched_graph_compute_async(sched_cur(), gf);
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: ggml_backend_sched_graph_compute_async failed with error %d\n", __func__, status);
    }

    if (prof && batched) {
        ggml_backend_sched_synchronize(sched_cur());
        size_t bytes = 0;
        int64_t us   = 0;
        std::string per;
        for (int i = 0; i < copy_experts.prof_n; i++) {
            bytes += copy_experts.prof_bytes[i];
            us    += copy_experts.prof_us[i];
            per   += format(" %s %.2f GB in %.1f ms (%.1f GB/s);", ggml_backend_name(copy_experts.prof_backend[i]),
                copy_experts.prof_bytes[i]/1e9, copy_experts.prof_us[i]/1e3,
                copy_experts.prof_us[i] > 0 ? copy_experts.prof_bytes[i]/1e3/copy_experts.prof_us[i] : 0.0);
        }
        if (bytes > 0 || copy_experts.prof_reject > 0) {
            LLAMA_LOG_WARN("offload-prof: graph %.1f ms, host expert uploads %.1f ms, %.2f GB, %d splits:%s %d copies not by the callback (first node %s)\n",
                (ggml_time_us() - prof_t0)/1e3, us/1e3, bytes/1e9, ggml_backend_sched_get_n_splits(sched_cur()), per.c_str(),
                copy_experts.prof_reject, copy_experts.prof_reject_op ? copy_experts.prof_reject_op : "-");
        }
    }

    // stop polling while the other backends wrap up
    if (tp != nullptr && pause_fn != nullptr && ggml_backend_sched_get_n_splits(sched_cur()) > 1) {
        pause_fn(tp);
    }

    // fprintf(stderr, "splits: %d\n", ggml_backend_sched_get_n_splits(sched));

    return status;
}

// LLAMA_HOST_PROF=1|<path>: log the host time of each phase of a decode of 64+ tokens (no synchronization)
static bool llama_host_prof() {
    static const char * env = getenv("LLAMA_HOST_PROF");
    if (env == nullptr || *env == '\0') {
        return false;
    }
    if (env[0] >= '0' && env[0] <= '9') {
        return atoi(env) != 0;
    }
    FILE * f = fopen(env, "r");
    if (f != nullptr) {
        fclose(f);
    }
    return f != nullptr;
}

// LLAMA_OFFLOAD_PROF=1: time the uploads of the host experts and each graph that has them (synchronizes the backends)
// LLAMA_OFFLOAD_PROF=<path>: the same while the file exists
static bool llama_offload_prof() {
    static const char * env = getenv("LLAMA_OFFLOAD_PROF");
    if (env == nullptr || *env == '\0') {
        return false;
    }
    if (env[0] >= '0' && env[0] <= '9') {
        return atoi(env) != 0;
    }
    FILE * f = fopen(env, "r");
    if (f != nullptr) {
        fclose(f);
    }
    return f != nullptr;
}

bool llama_context::sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data) {
    auto * lctx = static_cast<llama_context *>(user_data);

    // the slot maps of the MoE cache
    if (lctx->moe_cache && lctx->moe_cache->copy(backend, src, dst, graph)) {
        return true;
    }

    auto & st = lctx->copy_experts;

    // the ids must be computed before the split starts, so only the first node of the split is considered
    if (ggml_graph_n_nodes(graph) == 0) {
        return false;
    }
    const ggml_tensor * node = ggml_graph_node(graph, 0);
    if (node->op != GGML_OP_MUL_MAT_ID || node->src[0] != dst) {
        if (st.prof_on) {
            st.prof_reject++;
            st.prof_reject_op = ggml_op_desc(node);
        }
        return false;
    }

    // with n_copies > 1, the scheduler shares one device copy across splits, so later passes would miss experts
    if (ggml_backend_sched_get_n_copies(lctx->sched.get()) > 1) {
        return false;
    }

    const ggml_tensor * ids = node->src[2];
    if (ggml_nelements(ids) == 0) {
        return true;
    }

    const int64_t n_expert    = src->ne[2];
    const size_t  expert_size = src->nb[2];

    const bool prof = st.prof_on;
    int64_t prof_t0 = 0;
    if (prof) {
        ggml_backend_synchronize(backend);
        prof_t0 = ggml_time_us();
    }
    size_t prof_bytes = 0;

    if (ids != st.ids || (int64_t) st.used.size() != n_expert) {
        st.ids_data.resize(ggml_nbytes(ids)/sizeof(int32_t));
        ggml_backend_tensor_get_async(backend, ids, st.ids_data.data(), 0, ggml_nbytes(ids));
        ggml_backend_synchronize(backend);

        st.used.assign(n_expert, false);
        for (int64_t i1 = 0; i1 < ids->ne[1]; i1++) {
            for (int64_t i0 = 0; i0 < ids->ne[0]; i0++) {
                const int32_t id = st.ids_data[i1*ids->nb[1]/sizeof(int32_t) + i0*ids->nb[0]/sizeof(int32_t)];
                // -1: a slot computed by another device (LLAMA_OFFLOAD_SPLIT)
                GGML_ASSERT(id >= -1 && id < n_expert);
                if (id >= 0) {
                    st.used[id] = true;
                }
            }
        }

        st.ids = ids;
    }

    // group consecutive experts and copy them together
    for (int64_t first = 0; first < n_expert; ) {
        if (!st.used[first]) {
            first++;
            continue;
        }
        int64_t last = first;
        while (last + 1 < n_expert && st.used[last + 1]) {
            last++;
        }

        // the experts in the MoE cache are copied from device memory, the others are uploaded
        int64_t next = first;
        for (int64_t e = first; e <= last && lctx->moe_cache; ) {
            const int64_t n = lctx->moe_cache->copy_experts(backend, src, dst, e, last);
            if (n == 0) {
                e++;
                continue;
            }
            if (next < e && !lctx->moe_cache->upload_experts(src, dst, next*expert_size, (e - next)*expert_size)) {
                ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + next*expert_size, next*expert_size, (e - next)*expert_size);
            }
            prof_bytes += next < e ? (e - next)*expert_size : 0;
            e   += n;
            next = e;
        }

        // copy a bit extra to ensure there are no NaNs in the padding of the last expert, this is necessary for MMQ in the CUDA backend
        const size_t offset  = next*expert_size;
        const size_t padding = last < n_expert - 1 ? std::min<size_t>(expert_size, 512) : 0;
        const size_t size    = (last + 1 - next)*expert_size + padding;
        if (size > 0 && !(lctx->moe_cache && lctx->moe_cache->upload_experts(src, dst, offset, size))) {
            ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + offset, offset, size);
        }
        prof_bytes += size;

        first = last + 1;
    }

    if (lctx->moe_cache) {
        lctx->moe_cache->flush_uploads(backend);
    }

    if (prof) {
        ggml_backend_synchronize(backend);
        int i = 0;
        while (i < st.prof_n && st.prof_backend[i] != backend) {
            i++;
        }
        if (i == st.prof_n && i < 16) {
            st.prof_backend[st.prof_n++] = backend;
        }
        if (i < 16) {
            st.prof_us[i]    += ggml_time_us() - prof_t0;
            st.prof_bytes[i] += prof_bytes;
        }
    }

    return true;
}

llm_graph_cb llama_context::graph_get_cb(ggml_backend_sched_t sched_build) const {
    return [this, sched_build](const llama_ubatch & ubatch, ggml_tensor * cur, const char * name, int il) {
        if (il >= 0) {
            ggml_format_name(cur, "%s-%d", name, il);
        } else {
            ggml_set_name(cur, name);
        }

        // - norm may be automatically assigned to the backend of the previous layer, increasing data transfer between backends
        // - force the last op of the layer on the specified backend to avoid running it on the backend of the next layer due to scheduling
        // FIXME: fix in ggml_backend_sched
        if (il >= 0 && (strcmp(name, "dsv4_dev_mask") == 0 || strcmp(name, "dsv4_dev_copy") == 0)) {
            const auto & dev_layer = model.dev_layer(il);
            for (const auto & backend : backends) {
                if (ggml_backend_get_device(backend.get()) == dev_layer && ggml_backend_supports_op(backend.get(), cur)) {
                    ggml_backend_sched_set_tensor_backend(sched_build, cur, backend.get());
                }
            }
            return;
        }

        const bool full_offload = model.n_gpu_layers() > llama_model_n_layer_offload(&model);
        if (ubatch.n_tokens < 32 || full_offload) {
            if (il != -1 && (strcmp(name, "norm") == 0 || strcmp(name, "l_last") == 0)) {
                const auto & dev_layer = model.dev_layer(il);
                for (const auto & backend : backends) {
                    if (ggml_backend_get_device(backend.get()) == dev_layer) {
                        if (ggml_backend_supports_op(backend.get(), cur)) {
                            ggml_backend_sched_set_tensor_backend(sched_build, cur, backend.get());
                        }
                    }
                }
            }
        }
    };
}

//
// state save/load
//

class llama_io_write_layout : public llama_io_write_i {
public:
    bool layout_only() const override { return true; }

    void write(const void * src, size_t size) override {
        const auto * bytes = static_cast<const uint8_t *>(src);
        for (size_t i = 0; i < size; ++i) {
            hash ^= bytes[i];
            hash *= 1099511628211ULL;
        }
        size_written += size;
    }

    void write_tensor(ggml_tensor *, size_t, size_t) override {}
    void write_tensor_as(ggml_tensor *, size_t, size_t, ggml_type) override {}

    size_t n_bytes() override { return size_written; }

    uint64_t hash = 14695981039346656037ULL; // FNV-1a
    size_t size_written = 0;
};

uint64_t llama_state_seq_compat_id(const llama_context * ctx) {
    const auto & model   = ctx->get_model();
    const auto & cparams = ctx->get_cparams();

    llama_io_write_layout io;
    const auto add = [&io](const auto & value) {
        io.write(&value, sizeof(value));
    };

    add((uint32_t) LLAMA_STATE_SEQ_VERSION);
    add(model.arch);
    add(cparams.ctx_type);
    add(cparams.n_rs_seq);
    add(cparams.causal_attn);
    add(cparams.rope_freq_base);
    add(cparams.rope_freq_scale);

    for (uint32_t il = 0; il < model.layers.size(); ++il) {
        if (!model.hparams.has_rope(il)) {
            continue;
        }
        const auto rp = model.get_rope_params(cparams, il);
        add(il);
        add(rp.n_rot);
        add(rp.n_offs);
        add(rp.type);
        add(rp.n_ctx_orig);
        add(rp.freq_base);
        add(rp.freq_scale);
        add(rp.ext_factor);
        add(rp.attn_factor);
        add(rp.beta_fast);
        add(rp.beta_slow);
        io.write_string(rp.factors ? ggml_get_name(rp.factors) : "");
    }

    if (const auto * memory = ctx->get_memory()) {
        memory->state_write(io, 0);
    }
    return io.hash;
}

class llama_io_write_dummy : public llama_io_write_i {
public:
    llama_io_write_dummy(bool skip_tensors) : skip_tensors(skip_tensors) {}

    void write(const void * /* src */, size_t size) override {
        size_written += size;
    }

    void write_tensor(ggml_tensor * /* tensor */, size_t /* offset */, size_t size) override {
        if (skip_tensors) {
            return;
        }

        size_written += size;
    }

    void write_tensor_as(ggml_tensor * tensor, size_t /* offset */, size_t size, ggml_type type) override {
        if (skip_tensors) {
            return;
        }

        size_written += llama_io_stored_size(tensor, size, type);
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    const bool skip_tensors;

    size_t size_written = 0;
};

class llama_io_write_host : public llama_io_write_i {
public:
    llama_io_write_host(
            uint8_t * p, size_t len) : ptr(p), base_ptr(p), buf_size(len) {}

    ~llama_io_write_host() {
        if (winfos.empty()) {
            return;
        }

        std::vector<ggml_tensor *> tensors;
        std::vector<size_t> offsets;
        std::vector<size_t> sizes;
        std::vector<size_t> data_offsets;
        tensors.reserve(winfos.size());
        offsets.reserve(winfos.size());
        sizes.reserve(winfos.size());
        data_offsets.reserve(winfos.size());

        for (const auto & winfo : winfos) {
            if (winfo.type != winfo.tensor->type) {
                continue;
            }

            tensors.push_back(winfo.tensor);
            offsets.push_back(winfo.offset);
            sizes.push_back(winfo.size);
            data_offsets.push_back(winfo.data_offset);
        }

        if (!tensors.empty()) {
            std::vector<const ggml_tensor *> const_tensors(tensors.begin(), tensors.end());
            ggml_backend_tensor_get_n(const_tensors.data(), base_ptr, offsets.data(), sizes.data(), data_offsets.data(), tensors.size());
        }

        // a narrowed row: the batched get copies raw bytes, so it cannot be the one that converts
        for (const auto & winfo : winfos) {
            if (winfo.type == winfo.tensor->type) {
                continue;
            }

            narrowed.resize(winfo.size);
            ggml_backend_tensor_get(winfo.tensor, narrowed.data(), winfo.offset, winfo.size);
            llama_io_narrow(winfo.tensor, winfo.type, narrowed.data(), winfo.size, base_ptr + winfo.data_offset);
        }
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save the write for later during destruction
        winfos.push_back({tensor, (size_t) (ptr - base_ptr), size, offset, tensor->type});

        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor_as(ggml_tensor * tensor, size_t offset, size_t size, ggml_type type) override {
        const size_t n = llama_io_stored_size(tensor, size, type);
        if (n > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        winfos.push_back({tensor, (size_t) (ptr - base_ptr), size, offset, type});

        ptr += n;
        size_written += n;
        buf_size -= n;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    uint8_t * base_ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        size_t data_offset;
        size_t size;
        size_t offset;
        ggml_type type; // what the buffer at `offset` holds: the tensor's own type unless the rows were narrowed
    };
    std::vector<write_info> winfos;
    std::vector<uint8_t>    narrowed;
};

class llama_io_read_host : public llama_io_read_i {
public:
    llama_io_read_host(const uint8_t * p, size_t len) : ptr(p), base_ptr(p), buf_size(len) {}

    ~llama_io_read_host() {
        if (rinfos.empty()) {
            return;
        }

        std::vector<ggml_tensor *> tensors;
        std::vector<size_t> offsets;
        std::vector<size_t> sizes;
        std::vector<size_t> data_offsets;
        tensors.reserve(rinfos.size());
        offsets.reserve(rinfos.size());
        sizes.reserve(rinfos.size());
        data_offsets.reserve(rinfos.size());

        for (const auto & rinfo : rinfos) {
            if (rinfo.type != rinfo.tensor->type) {
                // a narrowed row: the batched set copies raw bytes, so it cannot be the one that widens
                widened.resize(llama_io_loaded_size(rinfo.tensor, rinfo.size, rinfo.type));
                llama_io_widen(rinfo.tensor, rinfo.type, base_ptr + rinfo.data_offset, rinfo.size, widened.data());
                ggml_backend_tensor_set(rinfo.tensor, widened.data(), rinfo.offset, widened.size());
                continue;
            }

            tensors.push_back(rinfo.tensor);
            offsets.push_back(rinfo.offset);
            sizes.push_back(rinfo.size);
            data_offsets.push_back(rinfo.data_offset);
        }

        if (!tensors.empty()) {
            ggml_backend_tensor_set_n(tensors.data(), base_ptr, offsets.data(), sizes.data(), data_offsets.data(), tensors.size());
        }
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save for later during destruction
        rinfos.push_back({tensor, (size_t) (ptr - base_ptr), size, offset, tensor->type});

        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor_as(ggml_tensor * tensor, size_t offset, size_t size, ggml_type type) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        rinfos.push_back({tensor, (size_t) (ptr - base_ptr), size, offset, type});

        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void discard() override {
        rinfos.clear();
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    const uint8_t * base_ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        size_t data_offset;
        size_t size;
        size_t offset;
        ggml_type type; // what the source holds: the tensor's own type unless the rows were narrowed
    };
    std::vector<read_info> rinfos;
    std::vector<uint8_t>   widened;
};

// a span whose bytes are not held whole: `pull` fills the caller's buffer a piece at a time as the deserializer
// consumes it, so the memory the read needs is the one buffer whatever the span's size
class llama_io_read_pull : public llama_io_read_i {
public:
    llama_io_read_pull(uint8_t * buf, size_t cap, llama_state_span_pull_fn pull, void * ud, size_t total)
        : buf_(buf), cap_(cap), pull_(pull), ud_(ud), total_(total) {}

    void read(void * dst, size_t size) override {
        uint8_t * out = static_cast<uint8_t *>(dst);

        while (size > 0) {
            fill();

            const size_t n = std::min(left_, size);

            std::memcpy(out, ptr_, n);

            ptr_   += n;
            left_  -= n;
            out    += n;
            size   -= n;
            size_read_ += n;
        }
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        while (size > 0) {
            fill();

            const size_t n = std::min(left_, size);

            ggml_backend_tensor_set(tensor, ptr_, offset, n);

            ptr_   += n;
            left_  -= n;
            offset += n;
            size   -= n;
            size_read_ += n;
        }
    }

    // a narrowed row widens on its own, so it goes a row at a time through the same buffer: the scratch is a row,
    // a model constant, and never the span's size
    void read_tensor_as(ggml_tensor * tensor, size_t offset, size_t size, ggml_type type) override {
        if (type == tensor->type) {
            read_tensor(tensor, offset, size);
            return;
        }

        const size_t row_st = llama_io_row_stored(tensor, type);
        const size_t row_ld = llama_io_row_loaded(tensor, type);

        if (size % row_st != 0) {
            throw std::runtime_error("a narrowed state is not a whole number of rows");
        }

        std::vector<uint8_t> st(row_st);
        std::vector<uint8_t> ld(row_ld);

        while (size > 0) {
            read(st.data(), row_st);
            llama_io_widen(tensor, type, st.data(), row_st, ld.data());
            ggml_backend_tensor_set(tensor, ld.data(), offset, row_ld);

            offset += row_ld;
            size   -= row_st;
        }
    }

    size_t n_bytes() override {
        return size_read_;
    }

private:
    // no byte of the buffer is left: ask the caller for the next piece
    void fill() {
        if (left_ > 0) {
            return;
        }

        if (size_read_ >= total_) {
            throw std::runtime_error("unexpectedly reached end of the span");
        }

        const size_t want = std::min(cap_, total_ - size_read_);
        const size_t got  = pull_(ud_, buf_, want);

        if (got != want) {
            throw std::runtime_error("the span's source ended early");
        }

        ptr_  = buf_;
        left_ = want;
    }

    uint8_t *                 buf_;
    size_t                    cap_;
    llama_state_span_pull_fn  pull_;
    void *                    ud_;
    size_t                    total_;
    const uint8_t *           ptr_  = nullptr;
    size_t                    left_ = 0;
    size_t                    size_read_ = 0;
};

class llama_io_write_file : public llama_io_write_i {
public:
    llama_io_write_file(llama_file * f) : file(f) {}

    void write(const void * src, size_t size) override {
        file->write_raw(src, size);
        size_written += size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        ggml_backend_tensor_get(tensor, temp_buffer.data(), offset, size);
        write(temp_buffer.data(), temp_buffer.size());
    }

    void write_tensor_as(ggml_tensor * tensor, size_t offset, size_t size, ggml_type type) override {
        if (type == tensor->type) {
            write_tensor(tensor, offset, size);
            return;
        }

        const size_t n = llama_io_stored_size(tensor, size, type);
        temp_buffer.resize(size);
        narrowed.resize(n);
        ggml_backend_tensor_get(tensor, temp_buffer.data(), offset, size);
        llama_io_narrow(tensor, type, temp_buffer.data(), size, narrowed.data());
        write(narrowed.data(), n);
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    llama_file * file;
    size_t size_written = 0;
    std::vector<uint8_t> temp_buffer;
    std::vector<uint8_t> narrowed;
};

// [stream] what a host write would lay down, as a plan: framing bytes copied, tensor ranges named for a later read
struct llama_state_plan {
    struct piece {
        ggml_tensor * t;      // nullptr: frame[off, off + n); never touched outside the layout lock
        size_t        off;
        size_t        n;      // source bytes for a tensor range
        ggml_type     type;   // what the range is stored as
        size_t        row_in  = 0;   // a narrowed range: its rows as read and as stored, 0 for a plain one
        size_t        row_out = 0;
    };
    struct section {
        size_t           p0    = 0;
        size_t           p1    = 0;
        size_t           bytes = 0;
        llama_memory_i * mem   = nullptr;   // whose epoch and layout lock the reads answer to
        llama_seq_id     seq   = -1;
        uint64_t         epoch = 0;
    };
    std::vector<uint8_t> frame;
    std::vector<piece>   pieces;
    std::vector<section> sections;

    // the batched read of one buffer, reused
    std::vector<const ggml_tensor *> rt;
    std::vector<size_t>              ro, rs, rd;
    std::vector<uint8_t>             row, narrowed;
};

class llama_io_write_plan : public llama_io_write_i {
public:
    explicit llama_io_write_plan(llama_state_plan & p) : p(p) {}

    void write(const void * src, size_t size) override {
        if (size == 0) {
            return;
        }
        const size_t at = p.frame.size();
        p.frame.insert(p.frame.end(), static_cast<const uint8_t *>(src), static_cast<const uint8_t *>(src) + size);
        if (!p.pieces.empty() && p.pieces.back().t == nullptr && p.pieces.back().off + p.pieces.back().n == at &&
                p.pieces.size() > p.sections.back().p0) {
            p.pieces.back().n += size;
        } else {
            p.pieces.push_back({ nullptr, at, size, GGML_TYPE_COUNT, 0, 0 });
        }
        written += size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > 0) {
            p.pieces.push_back({ tensor, offset, size, tensor->type, 0, 0 });
            written += size;
        }
    }

    void write_tensor_as(ggml_tensor * tensor, size_t offset, size_t size, ggml_type type) override {
        if (size > 0) {
            llama_state_plan::piece pc = { tensor, offset, size, type };
            if (type != tensor->type) {
                pc.row_in  = llama_io_row_loaded(tensor, type);
                pc.row_out = llama_io_row_stored(tensor, type);
            }
            p.pieces.push_back(pc);
            written += type == tensor->type ? size : llama_io_stored_size(tensor, size, type);
        }
    }

    size_t n_bytes() override {
        return written;
    }

private:
    llama_state_plan & p;
    size_t             written = 0;
};

class llama_io_read_file : public llama_io_read_i {
public:
    llama_io_read_file(llama_file * f) : file(f) {}

    void read(void * dst, size_t size) override {
        file->read_raw(dst, size);
        size_read += size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        read(temp_buffer.data(), size);
        ggml_backend_tensor_set(tensor, temp_buffer.data(), offset, size);
    }

    void read_tensor_as(ggml_tensor * tensor, size_t offset, size_t size, ggml_type type) override {
        if (type == tensor->type) {
            read_tensor(tensor, offset, size);
            return;
        }

        const size_t n = llama_io_loaded_size(tensor, size, type);
        temp_buffer.resize(size);
        widened.resize(n);
        read(temp_buffer.data(), size);
        llama_io_widen(tensor, type, temp_buffer.data(), size, widened.data());
        ggml_backend_tensor_set(tensor, widened.data(), offset, n);
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    llama_file * file;
    size_t size_read = 0;
    std::vector<uint8_t> temp_buffer;
    std::vector<uint8_t> widened;
};

class llama_io_write_device : public llama_io_write_i {
public:
    llama_io_write_device(uint8_t * p, size_t len, llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs)  {
    }

    ~llama_io_write_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += winfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ 2*mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
            mbuf.cpy.reserve(mbuf.n_tensors);
        }

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            GGML_ASSERT(winfo.size % ggml_type_size(winfo.tensor->type) == 0);
            const int64_t n = winfo.size/ggml_type_size(winfo.tensor->type)*ggml_blck_size(winfo.tensor->type);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d      (mbuf.ctx.get(), winfo.tensor, n, winfo.offset));
            mbuf.cpy.push_back(ggml_new_tensor_1d(mbuf.ctx.get(), winfo.tensor->type, n));
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            auto & mbuf_cur = mbufs[buft];

            bool need_alloc = false;

            need_alloc = need_alloc || (!mbuf_cur.buf);
            need_alloc = need_alloc || (mbuf_cur.org.size() != mbuf.org.size());
            need_alloc = need_alloc || (mbuf_cur.total_size != mbuf.total_size);

            if (!need_alloc) {
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    auto * org0 = mbuf_cur.org[i];
                    auto * org1 = mbuf.org[i];

                    if (!ggml_are_same_shape(org0, org1)) {
                        need_alloc = true;
                        break;
                    }

                    if (org0->view_src != org1->view_src || org0->view_offs != org1->view_offs) {
                        need_alloc = true;
                        break;
                    }
                }
            }

            if (need_alloc) {
                if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                    mbuf_cur = std::move(mbuf);

                    mbuf_cur.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(mbuf_cur.ctx.get(), buft));

                    LLAMA_LOG_INFO("%s: allocated '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);
                } else {
                    //LLAMA_LOG_INFO("%s: reallocating tensors in '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);

                    // save the old buffer and allocate the new tensors in it
                    auto buf = std::move(mbuf_cur.buf);

                    mbuf_cur = std::move(mbuf);

                    ggml_tallocr talloc = ggml_tallocr_new(buf.get());

                    for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                        ggml_backend_view_init(mbuf_cur.org[i]);
                        ggml_tallocr_alloc(&talloc, mbuf_cur.cpy[i]);
                    }

                    mbuf_cur.buf = std::move(buf);
                }
            }

            std::vector<const ggml_tensor *> srcs(mbuf_cur.org.begin(), mbuf_cur.org.end());
            std::vector<ggml_tensor *> dsts(mbuf_cur.cpy.begin(), mbuf_cur.cpy.end());
            ggml_backend_tensor_copy_n(srcs.data(), dsts.data(), mbuf_cur.org.size());
        }
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save the write for later during destruction
        winfos.push_back({tensor, ptr, size, offset});
    }

    // a narrowed row is a copy through host memory, which is exactly what this path exists to avoid. The recurrent
    // writer passes every row through here, narrowed or not
    void write_tensor_as(ggml_tensor * tensor, size_t offset, size_t size, ggml_type type) override {
        if (type != tensor->type) {
            throw std::runtime_error("an on-device state cannot store a narrowed tensor");
        }
        write_tensor(tensor, offset, size);
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;

    llama_memory_buffers & mbufs;
};

class llama_io_read_device : public llama_io_read_i {
public:
    llama_io_read_device(const uint8_t * p, size_t len, const llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs) {
    }

    ~llama_io_read_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += rinfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
        }

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            GGML_ASSERT(rinfo.size % ggml_type_size(rinfo.tensor->type) == 0);
            const int64_t n = rinfo.size/ggml_type_size(rinfo.tensor->type)*ggml_blck_size(rinfo.tensor->type);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d(mbuf.ctx.get(), rinfo.tensor, n, rinfo.offset));

            ggml_backend_view_init(mbuf.org.back());
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            const auto & mbuf_cur = mbufs.at(buft);

            if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                GGML_ABORT("%s: memory buffer mismatch\n", __func__);
            }

            if (mbuf_cur.n_tensors == mbuf.n_tensors) {
                // an equal tensor count does not imply the same chunking, e.g. save ranges [2,1] vs restore runs [1,2]
                bool same_chunking = true;
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    if (ggml_nbytes(mbuf_cur.cpy[i]) != ggml_nbytes(mbuf.org[i])) {
                        same_chunking = false;
                        break;
                    }
                }

                if (same_chunking) {
                    // same chunking: copy 1:1 by index
                    std::vector<const ggml_tensor *> srcs(mbuf_cur.cpy.begin(), mbuf_cur.cpy.end());
                    std::vector<ggml_tensor *> dsts(mbuf.org.begin(), mbuf.org.end());
                    ggml_backend_tensor_copy_n(srcs.data(), dsts.data(), mbuf_cur.cpy.size());
                    continue;
                }
            }

            // different chunking: copy the write-side data (mbuf_cur.cpy) into the read-side targets (mbuf.org)
            // with a byte cursor. Write and read enumerate the same logical data in the same order but may chunk
            // it differently (even with an equal number of tensors), so copy across tensor boundaries rather than
            // 1:1 by index.
            const size_t total = mbuf_cur.total_size;

            ggml_init_params params_scratch = {
                /*.mem_size   =*/ 2*(mbuf_cur.cpy.size() + mbuf.org.size())*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };
            ggml_context * ctx_scratch = ggml_init(params_scratch);

            size_t src_pos  = 0;
            size_t dst_pos  = 0;
            size_t src_j    = 0;
            size_t dst_i    = 0;
            size_t src_base = 0;
            size_t dst_base = 0;

            std::vector<const ggml_tensor *> chunk_srcs;
            std::vector<ggml_tensor *> chunk_dsts;
            chunk_srcs.reserve(mbuf_cur.cpy.size() + mbuf.org.size());
            chunk_dsts.reserve(mbuf_cur.cpy.size() + mbuf.org.size());

            while (src_pos < total) {
                const auto & src_t = mbuf_cur.cpy[src_j];
                const auto & dst_t = mbuf.org[dst_i];

                const size_t src_size = ggml_nbytes(src_t);
                const size_t dst_size = ggml_nbytes(dst_t);

                const size_t src_off  = src_pos - src_base;
                const size_t dst_off  = dst_pos - dst_base;

                const size_t n_copy = std::min(src_size - src_off, dst_size - dst_off);

                GGML_ASSERT(n_copy % ggml_type_size(src_t->type) == 0);
                const int64_t n_el = n_copy / ggml_type_size(src_t->type) * ggml_blck_size(src_t->type);

                auto * src_v = ggml_view_1d(ctx_scratch, src_t, n_el, src_off);
                ggml_backend_view_init(src_v);
                auto * dst_v = ggml_view_1d(ctx_scratch, dst_t, n_el, dst_off);
                ggml_backend_view_init(dst_v);

                chunk_srcs.push_back(src_v);
                chunk_dsts.push_back(dst_v);

                src_pos += n_copy;
                dst_pos += n_copy;

                if (src_pos - src_base == src_size) {
                    src_base = src_pos;
                    ++src_j;
                }
                if (dst_pos - dst_base == dst_size) {
                    dst_base = dst_pos;
                    ++dst_i;
                }
            }

            GGML_ASSERT(src_pos == total && dst_pos == total);
            // any tensors left unvisited hold no data
            for (size_t i = src_j; i < mbuf_cur.cpy.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf_cur.cpy[i]) == 0);
            }
            for (size_t i = dst_i; i < mbuf.org.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf.org[i]) == 0);
            }

            ggml_backend_tensor_copy_n(chunk_srcs.data(), chunk_dsts.data(), chunk_srcs.size());

            ggml_free(ctx_scratch);
        }

        GGML_ASSERT(buf_size == 0);
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save for later during destruction
        rinfos.push_back({tensor, ptr, size, offset});
    }

    // as write_tensor_as: only a row stored in the tensor's own type can be restored on the device
    void read_tensor_as(ggml_tensor * tensor, size_t offset, size_t size, ggml_type type) override {
        if (type != tensor->type) {
            throw std::runtime_error("an on-device state cannot restore a narrowed tensor");
        }
        read_tensor(tensor, offset, size);
    }

    void discard() override {
        rinfos.clear();
        buf_size = 0;
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        const uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;

    const llama_memory_buffers & mbufs;
};

size_t llama_context::state_get_size() {
    llama_io_write_dummy io(false);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_get_data(uint8_t * dst, size_t size) {
    // a batch with no output is left running on the compute stream (the server syncs only when a batch had
    // one, server-context.cpp:9280) while these rows are copied on the per-thread stream: without this, a
    // save reads what a running prefill is still writing, and the first device call after a fault reports it
    synchronize();

    llama_io_write_host io(dst, size);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_set_data(const uint8_t * src, size_t size) {
    synchronize(); // as state_get_data: a restore must not race a batch that is still running

    llama_io_read_host io(src, size);
    try {
        return state_read_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io.discard();
        return 0;
    }
}

static constexpr uint32_t io_magic = 0xaf143cd8;

// a span of state_write_span: one section per row cache of the model (attention, then the indexer when it has
// one) in the framing state_write() uses, and no io_magic and no seq_id - a group belongs to a model and a window,
// not to a seat, and either identity in the bytes would make the same KV hash differently
bool llama_context::state_seq_span_supported() const {
    return memory != nullptr && memory->state_span_supported();
}

bool llama_context::state_seq_partial_has_rows() const {
    return memory == nullptr || memory->state_partial_has_rows();
}

size_t llama_context::state_seq_get_size_span(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    llama_io_write_dummy io(0);

    try {
        memory->state_write_span(io, seq_id, p0, p1);

        return io.n_bytes();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting span state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_get_data_span(llama_seq_id seq_id, uint8_t * dst, size_t size, llama_pos p0, llama_pos p1) {
    synchronize(); // the rows of a window are as racy as a whole state, see state_get_data

    llama_io_write_host io(dst, size);

    try {
        memory->state_write_span(io, seq_id, p0, p1);

        return io.n_bytes();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting span state: %s\n", __func__, err.what());
        return 0;
    }
}

bool llama_context::state_seq_get_spans(llama_seq_id seq_id, llama_pos p0, llama_pos win, uint32_t n, size_t * sizes, uint8_t * const * dsts) {
    std::vector<llama_state_span_rows> spans(n);

    for (uint32_t i = 0; i < n; ++i) {
        spans[i] = { p0 + (llama_pos) i * win, p0 + (llama_pos) (i + 1) * win, 0, UINT32_MAX };
    }

    return state_seq_get_spans_rows(seq_id, spans.data(), n, sizes, dsts);
}

bool llama_context::state_seq_get_span_n_rows(llama_seq_id seq_id, llama_pos p0, llama_pos win, uint32_t n, uint32_t * counts) {
    try {
        std::fill(counts, counts + n, 0u);

        if (n > 0) {
            memory->state_span_n_rows(seq_id, p0, win, n, counts);
        }

        return true;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error counting span rows: %s\n", __func__, err.what());
        return false;
    }
}

bool llama_context::state_seq_get_spans_rows(llama_seq_id seq_id, const llama_state_span_rows * spans, uint32_t n, size_t * sizes, uint8_t * const * dsts) {
    if (n == 0) {
        return true;
    }

    try {
        if (dsts == nullptr) {
            std::vector<llama_io_write_dummy> ios(n, llama_io_write_dummy(false));
            std::vector<llama_io_write_i *>   ptrs(n);
            for (uint32_t i = 0; i < n; ++i) {
                ptrs[i] = &ios[i];
            }

            memory->state_write_span_rows(ptrs.data(), spans, n, seq_id);

            for (uint32_t i = 0; i < n; ++i) {
                sizes[i] = ios[i].n_bytes();
            }

            return true;
        }

        synchronize(); // as state_seq_get_data_span

        std::vector<size_t> got(n);
        {
            // the hosts' destructors run the deferred tensor reads, so they go out of scope before the sizes count
            std::vector<std::unique_ptr<llama_io_write_host>> ios;
            std::vector<llama_io_write_i *>                   ptrs(n);
            ios.reserve(n);
            for (uint32_t i = 0; i < n; ++i) {
                ios.push_back(std::make_unique<llama_io_write_host>(dsts[i], sizes[i]));
                ptrs[i] = ios.back().get();
            }

            memory->state_write_span_rows(ptrs.data(), spans, n, seq_id);

            for (uint32_t i = 0; i < n; ++i) {
                got[i] = ios[i]->n_bytes();
            }
        }

        for (uint32_t i = 0; i < n; ++i) {
            if (got[i] != sizes[i]) {
                return false;
            }
        }

        return true;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting span states: %s\n", __func__, err.what());
        return false;
    }
}

size_t llama_context::state_seq_set_data_span(llama_seq_id seq_id, const uint8_t * src, size_t size) {
    synchronize(); // as state_set_data

    llama_io_read_host io(src, size);

    return state_seq_set_data_span_io(seq_id, io);
}

size_t llama_context::state_seq_set_data_span_io(llama_seq_id seq_id, llama_io_read_i & io) {
    try {
        memory->epoch.bump(seq_id);
        memory->state_read_span(io, seq_id);

        return io.n_bytes();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error restoring span state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_get_data_io(llama_seq_id seq_id, llama_io_write_i & io, llama_state_seq_flags flags) {
    synchronize(); // as state_seq_get_data

    try {
        io.write(&io_magic, sizeof(io_magic));
        io.write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_get_span_rows_io(llama_seq_id seq_id, const llama_state_span_rows & span, llama_io_write_i & io) {
    synchronize(); // as state_seq_get_data_span

    try {
        llama_io_write_i * ios[1] = { &io };
        memory->state_write_span_rows(ios, &span, 1, seq_id);

        return io.n_bytes();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting span state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_get_data_span_io(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_io_write_i & io) {
    synchronize(); // as state_seq_get_data_span

    try {
        memory->state_write_span(io, seq_id, p0, p1);

        return io.n_bytes();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting span state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags) {
    llama_io_write_dummy io(flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
    try {
        io.write(&io_magic, sizeof(io_magic));
        io.write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::mem_storage_entry_bytes(const llama_memory_buffers & mbufs) const {
    size_t bytes = 0;
    for (const auto & [buft, mbuf] : mbufs) {
        if (mbuf.buf) {
            bytes += ggml_backend_buffer_get_size(mbuf.buf.get());
        }
        if (mbuf.ctx) {
            bytes += ggml_get_mem_size(mbuf.ctx.get());
        }
    }
    return bytes;
}

void llama_context::mem_storage_drop(llama_seq_id seq_id) {
    if (seq_id < 0) {
        mem_storage.clear();
        mem_storage_lru.clear();
        mem_storage_bytes = 0;
        return;
    }

    const auto it = mem_storage.find(seq_id);
    if (it == mem_storage.end()) {
        return;
    }
    mem_storage_bytes -= std::min(mem_storage_bytes, mem_storage_entry_bytes(it->second));
    mem_storage.erase(it);
    mem_storage_lru.erase(seq_id);
}

void llama_context::mem_storage_keep(llama_seq_id seq_id) {
    for (auto it = mem_storage.begin(); it != mem_storage.end();) {
        if (it->first == seq_id) {
            ++it;
            continue;
        }
        mem_storage_bytes -= std::min(mem_storage_bytes, mem_storage_entry_bytes(it->second));
        mem_storage_lru.erase(it->first);
        it = mem_storage.erase(it);
    }
}

size_t llama_context::state_seq_get_data(llama_seq_id seq_id, uint8_t * dst, size_t size, llama_state_seq_flags flags) {
    // the save of a sequence whose seat was just released: the batch that ran before it may still be on the
    // compute stream, and these copies are on the per-thread one - see state_get_data
    synchronize();

    const bool on_device = (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) != 0;

    std::unique_ptr<llama_io_write_i> io;
    if (on_device) {
        io = std::make_unique<llama_io_write_device>(dst, size, mem_storage[seq_id]);
    } else {
        io = std::make_unique<llama_io_write_host>(dst, size);
    }

    size_t n = 0;
    bool failed = false;
    try {
        io->write(&io_magic, sizeof(io_magic));
        io->write(&seq_id, sizeof(seq_id));

        n = state_seq_write_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        failed = true;
    }

    // the device writer copies the tensors in its destructor: the stored entry is whole only after this
    io.reset();

    if (on_device) {
        const auto it = mem_storage.find(seq_id);
        if (it != mem_storage.end()) {
            const size_t bytes = mem_storage_entry_bytes(it->second);
            if (failed) {
                // nothing was stored: the save threw before the first tensor
                mem_storage.erase(it);
                mem_storage_lru.erase(seq_id);
            } else if (bytes == 0) {
                // a model whose sequence state is the header alone (no tensors): the blob still names this
                // sequence and a set_seq_state after a memory clear reads it back, so the entry stays
                mem_storage_lru[seq_id] = ++mem_storage_tick;
            } else {
                mem_storage_lru[seq_id] = ++mem_storage_tick;
                // recompute the total: an entry replaces its own bytes and the others are untouched
                size_t total = 0;
                for (const auto & entry : mem_storage) {
                    total += mem_storage_entry_bytes(entry.second);
                }
                mem_storage_bytes = total;
                // LLAMA_STATE_DEVICE_MAX_MIB: evict the least recently used other sequences past it
                while (mem_storage_bytes_max > 0 && mem_storage_bytes > mem_storage_bytes_max && mem_storage.size() > 1) {
                    auto victim = mem_storage_lru.end();
                    for (auto lit = mem_storage_lru.begin(); lit != mem_storage_lru.end(); ++lit) {
                        if (lit->first == seq_id) {
                            continue;
                        }
                        if (victim == mem_storage_lru.end() || lit->second < victim->second) {
                            victim = lit;
                        }
                    }
                    if (victim == mem_storage_lru.end()) {
                        break;
                    }
                    const llama_seq_id victim_id = victim->first;
                    const auto vit = mem_storage.find(victim_id);
                    const size_t victim_bytes = vit != mem_storage.end() ? mem_storage_entry_bytes(vit->second) : 0;
                    mem_storage.erase(victim_id);
                    mem_storage_lru.erase(victim);
                    mem_storage_bytes -= std::min(mem_storage_bytes, victim_bytes);
                }
            }
        }
    }

    return failed ? 0 : n;
}

size_t llama_context::state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags) {
    synchronize(); // as state_seq_get_data

    const bool on_device = (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) != 0;
    // the sequence whose device copy the blob names (ON_DEVICE), -1 when nothing was read yet
    llama_seq_id src_seq_id = -1;

    std::unique_ptr<llama_io_read_i> io = std::make_unique<llama_io_read_host>(src, size);

    size_t n = 0;
    try {
        if (on_device) {
            // read the magic and the src seq_id with the host io, then switch to the device io
            uint32_t magic_read;
            io->read(&magic_read, sizeof(magic_read));
            if (io_magic != magic_read) {
                throw std::runtime_error("wrong sequence state magic");
            }

            llama_seq_id seq_id_read;
            io->read(&seq_id_read, sizeof(seq_id_read));
            src_seq_id = seq_id_read;

            const auto it = mem_storage.find(seq_id_read);
            if (it == mem_storage.end()) {
                throw std::runtime_error(format("no device state stored for seq_id %d", seq_id_read));
            }

            io = std::make_unique<llama_io_read_device>(src, size, it->second);
            mem_storage_lru[seq_id_read] = ++mem_storage_tick;
        }

        uint32_t magic_read;
        io->read(&magic_read, sizeof(magic_read));
        if (io_magic != magic_read) {
            throw std::runtime_error("wrong sequence state magic");
        }

        llama_seq_id seq_id_read;
        io->read(&seq_id_read, sizeof(seq_id_read));

        n = state_seq_read_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io->discard();
        n = 0;
    }

    // the device reader copies into the memory in its destructor: the restore is whole only after this
    io.reset();

    if (n != 0) {
        // the restore replaced what seq_id held: a device copy of seq_id is stale. The copy read as the source
        // stays, it may be restored again
        if (!on_device || src_seq_id != seq_id) {
            mem_storage_drop(seq_id);
        }
    }

    return n;
}

bool llama_context::state_load_file(const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // sanity checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_SESSION_MAGIC || version != LLAMA_SESSION_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for session file: %08x, %08x\n", __func__, magic, version);
            return false;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in session file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return false;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t n_state_size_cur = file.size() - file.tell();

        llama_io_read_file io( &file);
        const size_t n_read = state_read_data(io);

        if (n_read != n_state_size_cur) {
            LLAMA_LOG_ERROR("%s: did not read all of the session file data! size %zu, got %zu\n", __func__, n_state_size_cur, n_read);
            return false;
        }
    }

    return true;
}

bool llama_context::state_save_file(const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_SESSION_MAGIC);
    file.write_u32(LLAMA_SESSION_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_write_data(io);

    return true;
}

size_t llama_context::state_seq_load_file(llama_seq_id seq_id, const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // version checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_STATE_SEQ_MAGIC || version != LLAMA_STATE_SEQ_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for sequence state file: %08x, %08x\n", __func__, magic, version);
            return 0;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (tokens_out == nullptr) {
            const size_t n_token_max = (file.size() - file.tell()) / sizeof(llama_token);
            if (n_token_count > n_token_max) {
                LLAMA_LOG_ERROR("%s: token count in sequence state file exceeds the file size! %u > %zu\n", __func__, n_token_count, n_token_max);
                return 0;
            }

            *n_token_count_out = n_token_count;
            return file.tell();
        }

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in sequence state file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return 0;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t state_size = file.size() - file.tell();
        llama_io_read_file io(&file);
        const size_t nread = state_seq_read_data(io, seq_id, 0);
        if (!nread) {
            LLAMA_LOG_ERROR("%s: failed to restore sequence state\n", __func__);
            return 0;
        }
        GGML_ASSERT(nread <= state_size);
        GGML_ASSERT(nread + sizeof(uint32_t) * 3 + sizeof(llama_token) * *n_token_count_out == file.tell());
    }

    return file.tell();
}

size_t llama_context::state_seq_save_file(llama_seq_id seq_id, const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_STATE_SEQ_MAGIC);
    file.write_u32(LLAMA_STATE_SEQ_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_seq_write_data(io, seq_id, 0);

    const size_t res = file.tell();
    GGML_ASSERT(res == sizeof(uint32_t) * 3 + sizeof(llama_token) * n_token_count + io.n_bytes());

    return res;
}

size_t llama_context::state_write_data(llama_io_write_i & io) {
    LLAMA_LOG_DEBUG("%s: writing state\n", __func__);

    // write model info
    {
        LLAMA_LOG_DEBUG("%s: - writing model info\n", __func__);

        const std::string arch_str = llm_arch_name(model.arch);
        io.write_string(arch_str);
        // TODO: add more model-specific info which should prevent loading the session file if not identical
    }

    if (memory != nullptr) {
        LLAMA_LOG_DEBUG("%s: - writing memory module\n", __func__);
        memory->state_write(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_read_data(llama_io_read_i & io) {
    LLAMA_LOG_DEBUG("%s: reading state\n", __func__);

    // read model info
    {
        LLAMA_LOG_DEBUG("%s: - reading model info\n", __func__);

        const std::string cur_arch_str = llm_arch_name(model.arch);

        std::string arch_str;
        io.read_string(arch_str);
        if (cur_arch_str != arch_str) {
            throw std::runtime_error(format("wrong model arch: '%s' instead of '%s'", arch_str.c_str(), cur_arch_str.c_str()));
        }
        // TODO: add more info which needs to be identical but which is not verified otherwise
    }

    if (memory) {
        LLAMA_LOG_DEBUG("%s: - reading memory module\n", __func__);

        memory->epoch.bump(-1);
        memory->state_read(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (memory) {
        memory->state_write(io, seq_id, flags);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_read_data(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (memory) {
        memory->epoch.bump(seq_id);
        memory->state_read(io, seq_id, flags);
    }

    return io.n_bytes();
}

//
// perf
//

llama_perf_context_data llama_context::perf_get_data() const {
    llama_perf_context_data data = {};

    data.t_start_ms  = 1e-3 * t_start_us;
    data.t_load_ms   = 1e-3 * t_load_us;
    data.t_p_eval_ms = 1e-3 * t_p_eval_us;
    data.t_eval_ms   = 1e-3 * t_eval_us;
    data.n_p_eval    = std::max(1, n_p_eval);
    data.n_eval      = std::max(1, n_eval);
    data.n_reused    = std::max(0, n_reused);

    data.n_reallocs_same = n_reallocs_same;
    data.n_reallocs_diff = n_reallocs_diff;

    return data;
}

void llama_context::perf_reset() {
    t_start_us  = ggml_time_us();
    t_eval_us   = n_eval = 0;
    t_p_eval_us = n_p_eval = 0;
    n_reused    = 0;

    // note: the reallocation counters are not reset - they track the lifetime totals for this context
}

llama_memory_breakdown llama_context::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data> ret;
    for (const auto & [buft, size] : model.memory_breakdown()) {
        ret[buft].model += size;
    }
    if (memory) {
        for (const auto & [buft, size] : memory->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (moe_cache) {
        for (const auto & [buft, size] : moe_cache->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (model.no_alloc()) {
        for (size_t i = 0; i < backends.size(); ++i) {
            ggml_backend_t             backend = backends[i].get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += backend_buf_exp_size[i];
        }
    } else if (!sched_child) {
        // the compute buffers shared with the parent context are counted by the parent
        for (const auto & backend_ptr : backends) {
            ggml_backend_t             backend = backend_ptr.get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += ggml_backend_sched_get_buffer_size(sched.get(), backend);
        }
    }
    return ret;
}

llama_test_moe_cache_borrow_info llama_context::moe_cache_borrow_info(ggml_backend_dev_t dev) const {
    return moe_cache ? moe_cache->borrow_info(dev) : llama_test_moe_cache_borrow_info{};
}

size_t llama_context::moe_cache_borrow_size(ggml_backend_dev_t dev) const {
    return moe_cache ? moe_cache->borrow_size(dev) : 0;
}

//
// training
//

static void llama_set_param(struct ggml_tensor * tensor, llama_opt_param_filter param_filter, void * userdata) {
    if (!tensor || tensor->type != GGML_TYPE_F32) {
        return;
    }
    if (!param_filter(tensor, userdata)) {
        return;
    }
    if (strcmp(tensor->name, "token_embd.weight") == 0) {
        return; // FIXME
    }
    if (strcmp(tensor->name, "rope_freqs.weight") == 0) {
        return; // FIXME
    }
    ggml_set_param(tensor);
}

void llama_context::opt_init(struct llama_model * model, struct llama_opt_params lopt_params) {
    GGML_ASSERT(!opt_ctx);
    model->hparams.n_ctx_train = lopt_params.n_ctx_train > 0 ? lopt_params.n_ctx_train : n_ctx();
    const uint32_t n_batch     = std::min(this->n_batch(),  model->hparams.n_ctx_train);
    const uint32_t n_ubatch    = std::min(this->n_ubatch(), n_batch);
    GGML_ASSERT(model->hparams.n_ctx_train % n_batch  == 0);
    GGML_ASSERT(n_batch                    % n_ubatch == 0);

    if (cparams.flash_attn) {
        LLAMA_LOG_INFO("%s: disabling flash attention, FLASH_ATTN_EXT has no backward pass\n", __func__);
        cparams.flash_attn = false;
    }

    // gradients cannot flow through the KV cache, so the attention reads the K and V of the current ubatch directly
    if (n_ubatch == cparams.n_ctx) {
        cparams.training = true;
    } else {
        LLAMA_LOG_WARN("%s: n_ubatch (%u) != n_ctx (%u), the K and V projections will not receive gradients\n", __func__, n_ubatch, cparams.n_ctx);
    }

    // the training graph is different, need to reserve again
    sched_need_reserve = true;
    sched_reserve();

    ggml_opt_params opt_params = ggml_opt_default_params(sched.get(), GGML_OPT_LOSS_TYPE_CROSS_ENTROPY);
    opt_params.opt_period      = n_batch / n_ubatch;
    opt_params.get_opt_pars    = lopt_params.get_opt_pars;
    opt_params.get_opt_pars_ud = lopt_params.get_opt_pars_ud;
    opt_params.optimizer       = lopt_params.optimizer_type;
    opt_ctx = ggml_opt_init(opt_params);

    llama_opt_param_filter param_filter = lopt_params.param_filter;
    void * param_filter_ud              = lopt_params.param_filter_ud;

  //llama_set_param(model->tok_embd,        param_filter, param_filter_ud); // FIXME
    llama_set_param(model->type_embd,       param_filter, param_filter_ud);
    llama_set_param(model->pos_embd,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm_b,      param_filter, param_filter_ud);
    llama_set_param(model->output_norm,     param_filter, param_filter_ud);
    llama_set_param(model->output_norm_b,   param_filter, param_filter_ud);
    llama_set_param(model->output,          param_filter, param_filter_ud);
    llama_set_param(model->output_b,        param_filter, param_filter_ud);
    llama_set_param(model->output_norm_enc, param_filter, param_filter_ud);
    llama_set_param(model->cls,             param_filter, param_filter_ud);
    llama_set_param(model->cls_b,           param_filter, param_filter_ud);
    llama_set_param(model->cls_out,         param_filter, param_filter_ud);
    llama_set_param(model->cls_out_b,       param_filter, param_filter_ud);
    llama_set_param(model->cls_norm,        param_filter, param_filter_ud);

    for (struct llama_layer & layer : model->layers) {
        for (size_t i = 0; i < sizeof(layer)/sizeof(struct ggml_tensor *); ++i) {
            llama_set_param(reinterpret_cast<struct ggml_tensor **>(&layer)[i], param_filter, param_filter_ud);
        }
    }
}

void llama_context::opt_epoch_iter(
        ggml_opt_dataset_t               dataset,
        ggml_opt_result_t                result,
        const std::vector<llama_token> & tokens,
        const std::vector<llama_token> & labels_sparse,
        llama_batch_ext                & batch,
        ggml_opt_epoch_callback          callback,
        bool                             train,
        int64_t                          idata_in_loop,
        int64_t                          ndata_in_loop,
        int64_t                          t_loop_start) {
    GGML_ASSERT(opt_ctx);
    const uint32_t n_ctx    = llama_model_n_ctx_train(&model);
    const uint32_t n_batch  = std::min(this->n_batch(),  n_ctx);
    const uint32_t n_ubatch = std::min(this->n_ubatch(), n_batch);

    memory->epoch.bump(-1);
    memory->clear(true);

    for (uint32_t pos_ctx = 0; pos_ctx < n_ctx; pos_ctx += n_batch) {
        batch.clear();
        for (uint32_t pos_batch = 0; pos_batch < n_batch; ++pos_batch) {
            const int32_t   idx = batch.add_token(0);
            const llama_pos pos = pos_ctx + pos_batch;
            if (idx < 0 || !batch.set_token_id(idx, tokens[pos_ctx + pos_batch])) {
                LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
                return;
            }
            batch.set_token_pos(idx, &pos);
            batch.set_output(idx, true);
        }

        if (!balloc->init(batch, model.vocab, true)) {
            LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
            return;
        }

        const uint32_t n_tokens_all = balloc->get_n_tokens();

        n_queued_tokens += n_tokens_all;

        embd_seq.clear();

        uint32_t n_outputs_all = n_tokens_all;

        auto mctx = memory->init_batch(*balloc, cparams.n_ubatch, true);
        if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
            LLAMA_LOG_ERROR("%s: could not initialize batch\n", __func__);
            break;
        }

        // reserve output buffer
        if (output_reserve(n_outputs_all) < n_outputs_all) {
            LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
            GGML_ABORT("TODO: handle this error");
        };

        uint32_t pos_batch = 0;
        do {
            const auto & ubatch = mctx->get_ubatch();

            n_outputs = ubatch.n_tokens;

            if (!mctx->apply()) {
                LLAMA_LOG_ERROR("%s: failed to update the memory context\n", __func__);
                break;
            }

            auto * res = get_gf_res_prev();

            const auto gparams = graph_params(res, ubatch, mctx.get(), ctx_type_to_graph_type(cparams.ctx_type));

            // the optimizer graph is allocated outside sched, so the next decode must rebuild
            gf_res_prev_active = nullptr;
            graph_width_clear();
            res->reset();

            auto * gf = model.build_graph(gparams);

            struct ggml_context * ctx_compute_opt;
            {
                const size_t size_gf = ggml_graph_size(gf);
                const size_t size_meta = 4*size_gf*ggml_tensor_overhead() + 2*ggml_graph_overhead_custom(size_gf, /*grads = */ true);
                struct ggml_init_params params = {
                    /*.mem_size   =*/ size_meta,
                    /*.mem_buffer =*/ nullptr,
                    /*.no_alloc   =*/ true,
                };
                ctx_compute_opt = ggml_init(params);
            }
            ggml_opt_prepare_alloc(opt_ctx, ctx_compute_opt, gf, res->get_inp_tokens(), res->get_logits());
            ggml_opt_alloc(opt_ctx, train);

            res->set_inputs(&ubatch);
            {
                struct ggml_tensor * labels = ggml_opt_labels(opt_ctx);
                GGML_ASSERT(labels->ne[1] == n_ubatch);
                ggml_set_zero(labels);
                const float onef = 1.0f;
                for (uint32_t pos_ubatch = 0; pos_ubatch < n_ubatch; ++pos_ubatch) {
                    const uint32_t ilabel = pos_ctx + pos_batch + pos_ubatch;
                    GGML_ASSERT(labels_sparse[ilabel] < labels->ne[0]);
                    ggml_backend_tensor_set(labels, &onef, (pos_ubatch*labels->ne[0] + labels_sparse[ilabel])*sizeof(float), sizeof(float));
                }
            }
            copy_experts.reset();
            ggml_opt_eval(opt_ctx, result);
            if (callback) {
                callback(train, opt_ctx, dataset, result, idata_in_loop + (pos_ctx + pos_batch)/n_ubatch + 1, ndata_in_loop, t_loop_start);
            }
            ggml_free(ctx_compute_opt);

            pos_batch += ubatch.n_tokens;
        } while (mctx->next());
    }
}

void llama_context::opt_epoch(
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    const uint32_t n_ctx    = this->n_ctx();
    const uint32_t n_batch  = std::min(cparams.n_batch,  n_ctx);
    const uint32_t n_ubatch = std::min(cparams.n_ubatch, n_batch);
    const  int64_t ndata    = ggml_opt_dataset_ndata(dataset);

    GGML_ASSERT(idata_split >= 0);
    GGML_ASSERT(idata_split <= ndata);

    const uint32_t ubatch_per_ctx = n_ctx / n_ubatch;

    llama_batch_ext batch(this);
    std::vector<llama_token>        tokens(n_ctx);
    std::vector<llama_token> labels_sparse(n_ctx);

    int64_t idata = 0;

    int64_t t_loop_start = ggml_time_us();
    int64_t ndata_in_loop = idata_split*ubatch_per_ctx;
    for (; idata < idata_split; ++idata) {
        constexpr bool train = true;
        const int64_t idata_in_loop = idata*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_train, tokens, labels_sparse, batch,
            callback_train, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }

    t_loop_start = ggml_time_us();
    ndata_in_loop = (ndata - idata_split)*ubatch_per_ctx;
    for (; idata < ndata; ++idata) {
        constexpr bool train = false;
        const int64_t idata_in_loop = (idata - idata_split)*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_eval, tokens, labels_sparse, batch,
            callback_eval, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }
}

//
// interface implementation
//

llama_context_params llama_context_default_params() {
    llama_context_params result = {
        /*.n_ctx                       =*/ 512,
        /*.n_batch                     =*/ 2048,
        /*.n_ubatch                    =*/ 512,
        /*.n_seq_max                   =*/ 1,
        /*.n_rs_seq                    =*/ 0,
        /*.n_outputs_max               =*/ 0,
        /*.n_outputs_max_per_seq       =*/ 1,
        /*.n_ctx_seq_max               =*/ 0,
        /*.n_threads                   =*/ GGML_DEFAULT_N_THREADS, // TODO: better default
        /*.n_threads_batch             =*/ GGML_DEFAULT_N_THREADS,
        /*.ctx_type                    =*/ LLAMA_CONTEXT_TYPE_DEFAULT,
        /*.rope_scaling_type           =*/ LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED,
        /*.pooling_type                =*/ LLAMA_POOLING_TYPE_UNSPECIFIED,
        /*.attention_type              =*/ LLAMA_ATTENTION_TYPE_UNSPECIFIED,
        /*.flash_attn_type             =*/ LLAMA_FLASH_ATTN_TYPE_AUTO,
        /*.rope_freq_base              =*/ 0.0f,
        /*.rope_freq_scale             =*/ 0.0f,
        /*.yarn_ext_factor             =*/ -1.0f,
        /*.yarn_attn_factor            =*/ -1.0f,
        /*.yarn_beta_fast              =*/ -1.0f,
        /*.yarn_beta_slow              =*/ -1.0f,
        /*.yarn_orig_ctx               =*/ 0,
        /*.cb_eval                     =*/ nullptr,
        /*.cb_eval_user_data           =*/ nullptr,
        /*.type_k                      =*/ GGML_TYPE_F16,
        /*.type_v                      =*/ GGML_TYPE_F16,
        /*.moe_cache_size              =*/ 0,
        /*.moe_cache_cpu_share         =*/ 0.0f,
        /*.kv_offload_dir              =*/ nullptr,
        /*.abort_callback              =*/ nullptr,
        /*.abort_callback_data         =*/ nullptr,
        /*.embeddings                  =*/ false,
        /*.offload_kqv                 =*/ true,
        /*.no_perf                     =*/ true,
        /*.op_offload                  =*/ true,
        /*.swa_full                    =*/ true,
        /*.kv_unified                  =*/ false,
        /*.kv_vmm                      =*/ false,
        /*.sampler                     =*/ nullptr,
        /*.n_sampler                   =*/ 0,
        /*.ctx_other                   =*/ nullptr,
    };

    return result;
}

llama_context * llama_init_from_model(
                 llama_model * model,
        llama_context_params   params) {
    if (!model) {
        LLAMA_LOG_ERROR("%s: model cannot be NULL\n", __func__);
        return nullptr;
    }

    if (params.n_batch == 0 && params.n_ubatch == 0) {
        LLAMA_LOG_ERROR("%s: n_batch and n_ubatch cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.n_ctx == 0 && model->hparams.n_ctx_train == 0) {
        LLAMA_LOG_ERROR("%s: n_ctx and model->hparams.n_ctx_train cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && model->arch == LLM_ARCH_GROK) {
        LLAMA_LOG_WARN("%s: flash_attn is not compatible with Grok - forcing off\n", __func__);
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }

    if (model->split_mode() == LLAMA_SPLIT_MODE_TENSOR || model->has_meta_device()) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for SPLIT_MODE_TENSOR\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
            LLAMA_LOG_ERROR("%s: SPLIT_MODE_TENSOR requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
        if (model->split_mode() == LLAMA_SPLIT_MODE_TENSOR && model->get_split_state_ud.n_devices == 1) {
            LLAMA_LOG_WARN("%s: SPLIT_MODE_TENSOR being used for a single device is not recommended\n", __func__);
        }
    }

    if ((model->hparams.is_mla() || model->arch == LLM_ARCH_DEEPSEEK4 || model->arch == LLM_ARCH_DEEPSEEK41) && params.type_k != params.type_v) {
        LLAMA_LOG_ERROR("%s: model does not support different K (%s) and V (%s) cache types\n", __func__, ggml_type_name(params.type_k), ggml_type_name(params.type_v));
        return nullptr;
    }

    const bool fp8_cache = params.type_k == GGML_TYPE_F8_E4M3 || params.type_v == GGML_TYPE_F8_E4M3;
    // Direct cache consumers do not use the shared attention scaling helpers.
    if (fp8_cache && (model->hparams.is_mla() ||
            model->arch == LLM_ARCH_DEEPSEEK32 ||
            model->arch == LLM_ARCH_DEEPSEEK4 ||
            model->arch == LLM_ARCH_DEEPSEEK41 ||
            model->arch == LLM_ARCH_GLM_DSA ||
            model->arch == LLM_ARCH_GLM_LOOP ||
            model->arch == LLM_ARCH_GLM5_NEXT ||
            model->arch == LLM_ARCH_DOTS3NOTE ||
            model->arch == LLM_ARCH_MISTRAL_LARGE4 ||
            model->arch == LLM_ARCH_HY_V4 ||
            model->arch == LLM_ARCH_MINIMAX_M3 ||
            model->arch == LLM_ARCH_QWEN4EXP ||
            model->arch == LLM_ARCH_DFLASH)) {
        LLAMA_LOG_ERROR("%s: FP8 cache is not supported for architecture '%s'\n", __func__, llm_arch_name(model->arch));
        return nullptr;
    }

    if (fp8_cache) {
        for (uint32_t il = 0; il < model->hparams.n_layer_all; ++il) {
            if (!model->hparams.has_kv(il)) {
                continue;
            }

            for (ggml_tensor * scale : { model->layers[il].k_cache_s, model->layers[il].v_cache_s }) {
                if (!scale || !scale->data) {
                    continue;
                }

                float value;
                ggml_backend_tensor_get(scale, &value, 0, sizeof(value));
                if (!std::isfinite(value) || value == 0.0f) {
                    LLAMA_LOG_ERROR("%s: FP8 cache scale '%s' must be finite and nonzero\n", __func__, ggml_get_name(scale));
                    return nullptr;
                }
            }
        }
    }

    if (ggml_is_quantized(params.type_v) && params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for quantized V cache\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED) {
            LLAMA_LOG_ERROR("%s: quantized V cache requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_k)) {
        const uint32_t blck_size = ggml_blck_size(params.type_k);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            if (model->hparams.n_embd_head_k(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: K cache type %s with block size %u does not divide n_embd_head_k=%u\n",
                    __func__, ggml_type_name(params.type_k), blck_size, model->hparams.n_embd_head_k(il));
                return nullptr;
            }
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_v)) {
        const uint32_t blck_size = ggml_blck_size(params.type_v);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            if (model->hparams.n_embd_head_v(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: V cache type %s with block size %u does not divide n_embd_head_v=%u\n",
                    __func__, ggml_type_name(params.type_v), blck_size, model->hparams.n_embd_head_v(il));
                return nullptr;
            }
        }
    }

    if (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED &&
        params.pooling_type != model->hparams.pooling_type) {
        //user-specified pooling-type is different from the model default
        LLAMA_LOG_WARN("%s: model default pooling_type is [%d], but [%d] was specified\n", __func__,
                       model->hparams.pooling_type, params.pooling_type);
    }

    // router_layer >= 0 means n_layer_nextn is repurposed for a router layer, not real MTP
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
        (model->hparams.n_layer_nextn == 0 || model->hparams.router_layer >= 0)) {
        LLAMA_LOG_WARN("%s: context type MTP requested but model doesn't contain MTP layers\n", __func__);
        return nullptr;
    }

    try {
        auto * ctx = new llama_context(*model, params);
        const auto & cparams = ctx->get_cparams();

        if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN && cparams.rope_freq_scale != model->hparams.rope_freq_scale_train) {
            LLAMA_LOG_INFO("%s: custom YaRN scaling detected, re-adjusting n_ctx_train(%u)...\n", __func__, model->hparams.n_ctx_train);
            model->hparams.n_ctx_train = cparams.n_ctx_orig_yarn / cparams.rope_freq_scale;
            LLAMA_LOG_INFO("%s: n_ctx_train adjusted to %u\n", __func__, model->hparams.n_ctx_train);
        }

        return ctx;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to initialize the context: %s\n", __func__, err.what());
    }

    return nullptr;
}

void llama_free(llama_context * ctx) {
    delete ctx;
}

uint32_t llama_n_ctx(const llama_context * ctx) {
    return ctx->n_ctx();
}

uint32_t llama_n_ctx_seq(const llama_context * ctx) {
    return ctx->n_ctx_seq();
}

uint32_t llama_n_batch(const llama_context * ctx) {
    return ctx->n_batch();
}

uint32_t llama_n_ubatch(const llama_context * ctx) {
    return ctx->n_ubatch();
}

uint32_t llama_n_seq_max(const llama_context * ctx) {
    return ctx->n_seq_max();
}

bool llama_set_n_seq_max(llama_context * ctx, uint32_t n_seq_max) {
    auto * mem = ctx->get_memory();
    if (mem == nullptr) {
        return ctx->set_n_seq_max(n_seq_max);
    }
    // a plan read on another thread sees the bump under this lock and stops before any tensor moves
    std::unique_lock<std::shared_mutex> lk(mem->layout_mtx);
    mem->epoch.bump(-1);
    return ctx->set_n_seq_max(n_seq_max);
}

bool llama_set_n_ctx(llama_context * ctx, uint32_t n_ctx) {
    auto * mem = ctx->get_memory();
    if (mem == nullptr) {
        return ctx->set_n_ctx(n_ctx);
    }
    // a plan read on another thread sees the bump under this lock and stops before any tensor moves
    std::unique_lock<std::shared_mutex> lk(mem->layout_mtx);
    mem->epoch.bump(-1);
    return ctx->set_n_ctx(n_ctx);
}

// [pool] where the last llama_set_n_ctx() on this context went, as one key=value line (phases in ms). Valid
// until the next resize on the same context; "" before the first one. The server prints it with its own
// [pool] line, which is the only place a resize's cost is visible without --verbose.
const char * llama_get_resize_report(const llama_context * ctx) {
    return ctx->resize_report().c_str();
}

int32_t llama_n_ctx_cost(llama_context * ctx, uint32_t n_ctx, ggml_backend_buffer_type_t * bufts, size_t * sizes, int32_t n_max) {
    bool ok = false;
    const auto cost = ctx->n_ctx_cost(n_ctx, ok);
    if (!ok) {
        return -1;
    }
    int32_t i = 0;
    for (const auto & [buft, bytes] : cost) {
        if (i < n_max) {
            bufts[i] = buft;
            sizes[i] = bytes;
        }
        i++;
    }
    return i;
}

int32_t llama_seq_max_cost(llama_context * ctx, uint32_t n_seq_max, ggml_backend_buffer_type_t * bufts, size_t * sizes, int32_t n_max) {
    bool ok = false;
    const auto cost = ctx->seq_max_cost(n_seq_max, ok);
    if (!ok) {
        return -1;
    }

    int32_t n = 0;
    for (const auto & [buft, size] : cost) {
        if (n < n_max) {
            bufts[n] = buft;
            sizes[n] = size;
        }
        n++;
    }

    return n;
}

uint32_t llama_n_rs_seq(const llama_context * ctx) {
    return ctx->get_cparams().n_rs_seq;
}

bool llama_uses_kv_rows(const llama_context * ctx) {
    return ctx->uses_kv_rows();
}

const llama_model * llama_get_model(const llama_context * ctx) {
    return &ctx->get_model();
}

enum llama_pooling_type llama_pooling_type(const llama_context * ctx) {
    return ctx->pooling_type();
}

void llama_attach_threadpool(
            llama_context * ctx,
        ggml_threadpool_t   threadpool,
        ggml_threadpool_t   threadpool_batch) {
    ctx->attach_threadpool(threadpool, threadpool_batch);
}

void llama_detach_threadpool(llama_context * ctx) {
    ctx->detach_threadpool();
}

void llama_set_n_threads(llama_context * ctx, int32_t n_threads, int32_t n_threads_batch) {
    ctx->set_n_threads(n_threads, n_threads_batch);
}

int32_t llama_n_threads(llama_context * ctx) {
    return ctx->n_threads();
}

int32_t llama_n_threads_batch(llama_context * ctx) {
    return ctx->n_threads_batch();
}

void llama_set_abort_callback(llama_context * ctx, bool (*abort_callback)(void * data), void * abort_callback_data) {
    ctx->set_abort_callback(abort_callback, abort_callback_data);
}

bool llama_set_layer_yield(llama_context * ctx, int32_t every, int32_t min_tokens, llama_yield_callback cb, void * user_data) {
    return ctx->set_layer_yield(every, min_tokens, cb, user_data);
}

bool llama_layer_yield_active(const llama_context * ctx) {
    return ctx->layer_yield_active();
}

bool llama_layer_yield_ready(const llama_context * ctx) {
    return ctx->layer_yield_ready();
}

int64_t llama_layer_yield_count(const llama_context * ctx) {
    return ctx->layer_yield_count();
}

void llama_set_embeddings(llama_context * ctx, bool embeddings) {
    ctx->set_embeddings(embeddings);
}

void llama_set_causal_attn(llama_context * ctx, bool causal_attn) {
    ctx->set_causal_attn(causal_attn);
}

bool llama_set_lm_head_2stage(llama_context * ctx, bool allow) {
    return ctx->set_lm_head_2stage(allow);
}

void llama_set_lm_head_2stage_topk(llama_context * ctx, int32_t top_k) {
    ctx->set_lm_head_2stage_topk(top_k);
}

bool llama_get_causal_attn(const llama_context * ctx) {
    return ctx->get_causal_attn();
}

void llama_ple_hint(llama_context * ctx, llama_seq_id seq_id, llama_pos pos0, const llama_token * tokens, int32_t n_tokens, int32_t n_lead) {
    const llama_model & model = ctx->get_model();
    if ((model.ple_prefetch || model.ple_cache) && model.arch == LLM_ARCH_QWEN4EXP) {
        llama_qwen4exp_ple_hint(model, seq_id, pos0, tokens, n_tokens, n_lead);
    } else if (model.arch == LLM_ARCH_DEEPSEEK41) {
        llama_deepseek41_ple_hint(model, pos0, tokens, n_tokens, n_lead);
    }
}

void llama_ple_launch(llama_context * ctx) {
    const llama_model & model = ctx->get_model();
    if (model.ple_prefetch) {
        model.ple_prefetch->launch();
    }
    model.ple_launch();
}

void llama_synchronize(llama_context * ctx) {
    ctx->synchronize();
}

float * llama_get_logits(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_logits();
}

float * llama_get_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    float * res = nullptr;

    res = ctx->get_sampled_logits_ith(i);

    if (!res) {
        res = ctx->get_logits_ith(i);
    }

    return res;
}

float * llama_get_embeddings(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings();
}

float * llama_get_embeddings_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_ith(i);
}

float * llama_get_embeddings_seq(llama_context * ctx, llama_seq_id seq_id) {
    ctx->synchronize();

    return ctx->get_embeddings_seq(seq_id);
}

uint32_t llama_n_spans_max(const llama_context * ctx) {
    return llm_graph_n_spans_max(ctx->get_cparams());
}

float * llama_get_embeddings_pool_span(llama_context * ctx, int32_t span) {
    ctx->synchronize();

    return ctx->get_embeddings_span(span);
}

void llama_set_embeddings_nextn(llama_context * ctx, bool value, bool masked) {
    ctx->set_embeddings_nextn(value, masked);
}

bool llama_set_embeddings_nextn_dev(llama_context * ctx, bool value) {
    return ctx->set_embeddings_nextn_dev(value);
}

bool llama_get_embeddings_nextn_rows(llama_context * ctx, int64_t row0, int64_t n_rows, float * out) {
    return ctx->get_h_nextn_rows(row0, n_rows, out);
}

bool llama_set_embeddings_nextn_rows(llama_context * ctx, int64_t row0, int64_t n_rows, const float * data) {
    return ctx->set_h_nextn_rows(row0, n_rows, data);
}

bool llama_set_ctx_state_src(llama_context * ctx, llama_context * ctx_src) {
    return ctx->set_ctx_state_src(ctx_src);
}

bool llama_set_embeddings_layer_inp_attn(llama_context * ctx, bool value) {
    return ctx->set_embeddings_layer_inp_attn(value);
}

void llama_set_embeddings_layer_inp_dev(llama_context * ctx, bool value) {
    ctx->set_embeddings_layer_inp_dev(value);
}

bool llama_supports_embd_row(const llama_context * ctx) {
    return ctx->supports_embd_row();
}

void llama_set_embeddings_layer_inp(llama_context * ctx, uint32_t lid, bool value) {
    ctx->set_embeddings_layer_inp(lid, value);
}

void llama_set_nextn_layer_offset(llama_context * ctx, int32_t offset) {
    ctx->set_nextn_layer_offset(offset);
}

llama_memory_t llama_get_memory(const struct llama_context * ctx) {
    if (!ctx) {
        return nullptr;
    }

    return ctx->get_memory();
}

float * llama_get_embeddings_nextn(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings_nextn();
}

float * llama_get_embeddings_nextn_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_nextn_ith(i);
}

float * llama_get_embeddings_layer_inp(llama_context * ctx, uint32_t lid) {
    ctx->synchronize();

    return ctx->get_embeddings_layer_inp(lid);
}

bool llama_set_sampler(llama_context * ctx, llama_seq_id seq_id, llama_sampler * smpl) {
    return ctx->set_sampler(seq_id, smpl);
}

llama_token llama_get_sampled_token_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_token_ith(i);
}

float * llama_get_sampled_probs_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_probs_ith(i);
}

float * llama_get_sampled_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_logits_ith(i);
}

llama_token * llama_get_sampled_candidates_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return const_cast<llama_token *>(ctx->get_sampled_candidates_ith(i));
}

uint32_t llama_get_sampled_candidates_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_candidates_count(i));
}

uint32_t llama_get_sampled_logits_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_logits_count(i));
}

uint32_t llama_get_sampled_probs_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_probs_count(i));
}

struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs) {
    auto memory = ctx->get_memory();
    llama_memory_context_ptr mctx;
    if (memory) {
        mctx = memory->init_full();
    }
    return ctx->graph_reserve(n_tokens, n_seqs, n_outputs, mctx.get());
}

// llama adapter API

int32_t llama_set_adapters_lora(
            llama_context * ctx,
            llama_adapter_lora ** adapters,
            size_t n_adapters,
            float * scales) {
    if (adapters == nullptr || scales == nullptr) {
        GGML_ASSERT(n_adapters == 0 && "invalid llama_set_adapters_lora call");
    }

    ctx->set_adapters_lora(adapters, n_adapters, scales);

    return 0;
}

int32_t llama_set_adapter_cvec(
        llama_context * ctx,
          const float * data,
               size_t   len,
              int32_t   n_embd,
              int32_t   il_start,
              int32_t   il_end) {
    bool res = ctx->set_adapter_cvec(data, len, n_embd, il_start, il_end);

    return res ? 0 : -1;
}

//
// memory
//

void llama_memory_clear(llama_memory_t mem, bool data) {
    if (!mem) {
        return;
    }

    mem->epoch.bump(-1);
    mem->clear(data);
}

bool llama_memory_seq_rm(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return true;
    }

    mem->epoch.bump(seq_id);
    const bool res = mem->seq_rm(seq_id, p0, p1);

    // the whole sequence is gone (seq_id < 0: every sequence): its device state copy is stale
    if (res && (p0 < 0 || p0 == 0) && p1 < 0 && mem->on_seq_gone) {
        mem->on_seq_gone(seq_id);
    }
    return res;
}

void llama_memory_seq_cp(
        llama_memory_t mem,
          llama_seq_id seq_id_src,
          llama_seq_id seq_id_dst,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return;
    }

    mem->epoch.bump(seq_id_dst);
    mem->seq_cp(seq_id_src, seq_id_dst, p0, p1);

    // a whole-sequence copy replaces what the destination held: a device copy of it is stale
    if ((p0 < 0 || p0 == 0) && p1 < 0 && mem->on_seq_gone) {
        mem->on_seq_gone(seq_id_dst);
    }
}

void llama_memory_seq_keep(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return;
    }

    mem->epoch.bump(-1);
    mem->seq_keep(seq_id);

    if (mem->on_seq_kept) {
        mem->on_seq_kept(seq_id);
    }
}

void llama_memory_seq_add(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
             llama_pos delta) {
    if (!mem) {
        return;
    }

    mem->epoch.bump(seq_id);
    mem->seq_add(seq_id, p0, p1, delta);
}

void llama_memory_seq_div(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
                   int d) {
    if (!mem) {
        return;
    }

    mem->epoch.bump(seq_id);
    mem->seq_div(seq_id, p0, p1, d);
}

llama_pos llama_memory_seq_pos_min(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_min(seq_id);
}

llama_pos llama_memory_seq_pos_max(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_max(seq_id);
}

bool llama_memory_can_shift(llama_memory_t mem) {
    if (!mem) {
        return false;
    }

    return mem->get_can_shift();
}

int64_t llama_memory_n_cells_free(llama_memory_t mem) {
    if (!mem) {
        return -1;
    }

    return mem->n_cells_free();
}

int64_t llama_memory_seq_n_cells(llama_memory_t mem, llama_seq_id seq_id) {
    if (!mem || seq_id < 0) {
        return -1;
    }

    return mem->seq_n_cells(seq_id);
}

// llama state API

// Returns the *actual* size of the state.
// Intended to be used when saving to state to a buffer.
size_t llama_state_get_size(llama_context * ctx) {
    return ctx->state_get_size();
}

size_t llama_state_get_data(llama_context * ctx, uint8_t * dst, size_t size) {
    ctx->synchronize();

    return ctx->state_get_data(dst, size);
}

// Sets the state reading from the specified source address
size_t llama_state_set_data(llama_context * ctx, const uint8_t * src, size_t size) {
    ctx->synchronize();

    return ctx->state_set_data(src, size);
}

bool llama_state_load_file(llama_context * ctx, const char * path_session, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_load_file(path_session, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading session file: %s\n", __func__, err.what());
        return false;
    }
}

bool llama_state_save_file(llama_context * ctx, const char * path_session, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_save_file(path_session, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving session file: %s\n", __func__, err.what());
        return false;
    }
}

size_t llama_state_seq_get_size(llama_context * ctx, llama_seq_id seq_id) {
    return llama_state_seq_get_size_ext(ctx, seq_id, 0);
}

size_t llama_state_seq_get_data(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_get_data_ext(ctx, dst, size, seq_id, 0);
}

size_t llama_state_seq_set_data(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_set_data_ext(ctx, src, size, seq_id, 0);
}

size_t llama_state_seq_get_size_ext(llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags) {
    return ctx->state_seq_get_size(seq_id, flags);
}

size_t llama_state_seq_get_data_ext(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_get_data(seq_id, dst, size, flags);
}
size_t llama_state_seq_set_data_ext(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_set_data(seq_id, src, size, flags);
}

// a span over rows: see src/llama-ext.h
bool llama_state_seq_span_supported(llama_context * ctx) {
    return ctx->state_seq_span_supported();
}

bool llama_state_seq_partial_has_rows(llama_context * ctx) {
    return ctx->state_seq_partial_has_rows();
}

size_t llama_state_seq_get_size_span(llama_context * ctx, llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    ctx->synchronize();

    return ctx->state_seq_get_size_span(seq_id, p0, p1);
}

size_t llama_state_seq_get_data_span(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    ctx->synchronize();

    return ctx->state_seq_get_data_span(seq_id, dst, size, p0, p1);
}

bool llama_state_seq_get_spans(llama_context * ctx, llama_seq_id seq_id, llama_pos p0, llama_pos win, uint32_t n, size_t * sizes, uint8_t * const * dsts) {
    ctx->synchronize();

    return ctx->state_seq_get_spans(seq_id, p0, win, n, sizes, dsts);
}

bool llama_state_seq_get_span_n_rows(llama_context * ctx, llama_seq_id seq_id, llama_pos p0, llama_pos win, uint32_t n, uint32_t * counts) {
    ctx->synchronize();

    return ctx->state_seq_get_span_n_rows(seq_id, p0, win, n, counts);
}

bool llama_state_seq_get_spans_rows(llama_context * ctx, llama_seq_id seq_id, const llama_state_span_rows * spans, uint32_t n, size_t * sizes, uint8_t * const * dsts) {
    ctx->synchronize();

    return ctx->state_seq_get_spans_rows(seq_id, spans, n, sizes, dsts);
}

size_t llama_state_seq_set_data_span(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id) {
    ctx->synchronize();

    return ctx->state_seq_set_data_span(seq_id, src, size);
}

size_t llama_state_seq_set_data_span_pull(llama_context * ctx, uint8_t * buf, size_t buf_cap,
                                          llama_state_span_pull_fn pull, void * ud, size_t size, llama_seq_id seq_id) {
    if (ctx == nullptr || buf == nullptr || buf_cap == 0 || pull == nullptr) {
        return 0;
    }

    ctx->synchronize();

    llama_io_read_pull io(buf, buf_cap, pull, ud, size);

    return ctx->state_seq_set_data_span_io(seq_id, io);
}

llama_state_plan * llama_state_plan_init(void) {
    return new llama_state_plan();
}

void llama_state_plan_free(llama_state_plan * plan) {
    delete plan;
}

template <typename F>
static int32_t llama_state_plan_add(llama_state_plan * plan, llama_context * ctx, llama_seq_id seq_id, F && capture) {
    if (plan == nullptr || ctx == nullptr) {
        return -1;
    }
    ctx->synchronize();   // the rows a batch wrote are in place before anyone reads them

    llama_state_plan::section sec;
    sec.p0    = plan->pieces.size();
    sec.mem   = ctx->get_memory();
    sec.seq   = seq_id;
    sec.epoch = sec.mem != nullptr ? sec.mem->epoch.get(seq_id) : 0;
    plan->sections.push_back(sec);
    const size_t frame0 = plan->frame.size();

    llama_io_write_plan io(*plan);
    const size_t n = capture(io);
    if (n == 0) {
        plan->pieces.resize(sec.p0);
        plan->frame.resize(frame0);
        plan->sections.pop_back();
        return -1;
    }
    plan->sections.back().p1    = plan->pieces.size();
    plan->sections.back().bytes = n;
    return (int32_t) plan->sections.size() - 1;
}

int32_t llama_state_plan_add_data(llama_state_plan * plan, llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
        return -1;
    }
    return llama_state_plan_add(plan, ctx, seq_id, [&](llama_io_write_i & io) { return ctx->state_seq_get_data_io(seq_id, io, flags); });
}

int32_t llama_state_plan_add_span_rows(llama_state_plan * plan, llama_context * ctx, llama_seq_id seq_id,
                                       const llama_state_span_rows * span) {
    if (span == nullptr) {
        return -1;
    }
    return llama_state_plan_add(plan, ctx, seq_id, [&](llama_io_write_i & io) { return ctx->state_seq_get_span_rows_io(seq_id, *span, io); });
}

int32_t llama_state_plan_add_data_span(llama_state_plan * plan, llama_context * ctx, llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    return llama_state_plan_add(plan, ctx, seq_id, [&](llama_io_write_i & io) { return ctx->state_seq_get_data_span_io(seq_id, p0, p1, io); });
}

size_t llama_state_plan_size(const llama_state_plan * plan, int32_t section) {
    if (plan == nullptr || section < 0 || (size_t) section >= plan->sections.size()) {
        return 0;
    }
    return plan->sections[section].bytes;
}

static bool llama_state_plan_read_impl(llama_state_plan * plan, int32_t section, uint8_t * buf, size_t cap,
                                       llama_state_push_fn push, void * ud);

bool llama_state_plan_read(llama_state_plan * plan, int32_t section, uint8_t * buf, size_t cap,
                           llama_state_push_fn push, void * ud) {
    try {
        return llama_state_plan_read_impl(plan, section, buf, cap, push, ud);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: %s\n", __func__, err.what());
        return false;
    }
}

static bool llama_state_plan_read_impl(llama_state_plan * plan, int32_t section, uint8_t * buf, size_t cap,
                                       llama_state_push_fn push, void * ud) {
    if (plan == nullptr || section < 0 || (size_t) section >= plan->sections.size() || buf == nullptr || cap == 0 ||
            push == nullptr) {
        return false;
    }
    auto & P = *plan;
    const auto & sec = P.sections[section];

    size_t fill = 0;
    // the epoch is asked under the layout lock before any tensor is touched: a resize or a write to the sequence
    // since the capture ends the read there
    const auto still = [&]() { return sec.mem == nullptr || sec.mem->epoch.get(sec.seq) == sec.epoch; };
    // the device ranges of this buffer, read in one call before it is handed out
    const auto flush_reads = [&]() {
        if (P.rt.empty()) {
            return true;
        }
        bool ok = true;
        {
            std::shared_lock<std::shared_mutex> lk;
            if (sec.mem != nullptr) {
                lk = std::shared_lock<std::shared_mutex>(sec.mem->layout_mtx);
            }
            ok = still();
            if (ok) {
                ggml_backend_tensor_get_n(P.rt.data(), buf, P.ro.data(), P.rs.data(), P.rd.data(), P.rt.size());
            }
        }
        P.rt.clear();
        P.ro.clear();
        P.rs.clear();
        P.rd.clear();
        return ok;
    };
    const auto emit = [&]() {
        if (!flush_reads()) {
            return false;
        }
        const bool ok = push(ud, buf, fill);
        fill = 0;
        return ok;
    };
    const auto copy = [&](const uint8_t * src, size_t n) {
        while (n > 0) {
            const size_t k = std::min(n, cap - fill);
            memcpy(buf + fill, src, k);
            fill += k;
            src  += k;
            n    -= k;
            if (fill == cap && !emit()) {
                return false;
            }
        }
        return true;
    };

    for (size_t i = sec.p0; i < sec.p1; ++i) {
        const auto & pc = P.pieces[i];
        if (pc.t == nullptr) {
            if (!copy(P.frame.data() + pc.off, pc.n)) {
                return false;
            }
            continue;
        }
        if (pc.row_in == 0) {
            size_t off = pc.off;
            size_t n   = pc.n;
            while (n > 0) {
                const size_t k = std::min(n, cap - fill);
                P.rt.push_back(pc.t);
                P.ro.push_back(off);
                P.rs.push_back(k);
                P.rd.push_back(fill);
                fill += k;
                off  += k;
                n    -= k;
                if (fill == cap && !emit()) {
                    return false;
                }
            }
            continue;
        }
        // a narrowed range a row at a time: the narrowing is per row, so the bytes are the whole range's
        const size_t row_in  = pc.row_in;
        const size_t row_out = pc.row_out;
        if (pc.n % row_in != 0) {
            return false;
        }
        P.row.resize(row_in);
        P.narrowed.resize(row_out);
        if (!flush_reads()) {
            return false;
        }
        for (size_t at = 0; at < pc.n; at += row_in) {
            {
                std::shared_lock<std::shared_mutex> lk;
                if (sec.mem != nullptr) {
                    lk = std::shared_lock<std::shared_mutex>(sec.mem->layout_mtx);
                }
                if (!still()) {
                    return false;
                }
                ggml_backend_tensor_get(pc.t, P.row.data(), pc.off + at, row_in);
                llama_io_narrow(pc.t, pc.type, P.row.data(), row_in, P.narrowed.data());
            }
            if (!copy(P.narrowed.data(), row_out)) {
                return false;
            }
        }
    }
    if (fill > 0) {
        return emit();
    }
    return true;
}

uint64_t llama_state_seq_epoch(const llama_context * ctx, llama_seq_id seq_id) {
    const auto * mem = ctx != nullptr ? ctx->get_memory() : nullptr;
    return mem != nullptr ? mem->epoch.get(seq_id) : 0;
}

size_t llama_state_seq_save_file(llama_context * ctx, const char * filepath, llama_seq_id seq_id, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_seq_save_file(seq_id, filepath, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_state_seq_load_file(llama_context * ctx, const char * filepath, llama_seq_id dest_seq_id, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_seq_load_file(dest_seq_id, filepath, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

// compat: llama_batch -> llama_batch_ext -> encode/decode

int llama_context::encode(const llama_batch & batch_inp) {
    llama_batch_compat compat(this, batch_inp, model.hparams.n_embd_inp_enc());
    return encode(*compat.batch_ext);
}

int llama_context::decode(const llama_batch & batch_inp) {
    llama_batch_compat compat(this, batch_inp);
    return decode(*compat.batch_ext);
}

///

int32_t llama_encode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->encode(batch);
    if (ret != 0) {
        LLAMA_LOG_ERROR("%s: failed to encode, ret = %d\n", __func__, ret);
    }

    return ret;
}

int32_t llama_decode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->decode(batch);
    if (ret != 0 && ret != 1) {
        LLAMA_LOG_ERROR("%s: failed to decode, ret = %d\n", __func__, ret);
    }

    return ret;
}

//
// perf
//

llama_perf_context_data llama_perf_context(const llama_context * ctx) {
    llama_perf_context_data data = {};

    if (ctx == nullptr) {
        return data;
    }

    data = ctx->perf_get_data();

    return data;
}

void llama_perf_context_print(const llama_context * ctx) {
    const auto data = llama_perf_context(ctx);

    const double t_end_ms = 1e-3 * ggml_time_us();

    LLAMA_LOG_INFO("%s:        load time = %10.2f ms\n", __func__, data.t_load_ms);
    LLAMA_LOG_INFO("%s: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_p_eval_ms, data.n_p_eval, data.t_p_eval_ms / data.n_p_eval, 1e3 / data.t_p_eval_ms * data.n_p_eval);
    LLAMA_LOG_INFO("%s:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_eval_ms, data.n_eval, data.t_eval_ms / data.n_eval, 1e3 / data.t_eval_ms * data.n_eval);
    LLAMA_LOG_INFO("%s:       total time = %10.2f ms / %5d tokens\n", __func__, (t_end_ms - data.t_start_ms), (data.n_p_eval + data.n_eval));
    LLAMA_LOG_INFO("%s:    graphs reused = %10d\n", __func__, data.n_reused);
    LLAMA_LOG_INFO("%s:   graph reallocs = %10d    / %5d        (same size) / (changed size)\n", __func__, data.n_reallocs_same, data.n_reallocs_diff);
}

void llama_perf_context_reset(llama_context * ctx) {
    ctx->perf_reset();
}

//
// training
//

bool llama_opt_param_filter_all(const struct ggml_tensor * tensor, void * userdata) {
    GGML_UNUSED(tensor);
    GGML_UNUSED(userdata);
    return true;
}

void llama_opt_init(struct llama_context * ctx, struct llama_model * model, struct llama_opt_params lopt_params) {
    ctx->opt_init(model, lopt_params);
}

void llama_opt_epoch(
        struct llama_context    * ctx,
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    ctx->opt_epoch(
        dataset,
        result_train,
        result_eval,
        idata_split,
        callback_train,
        callback_eval);
}

int32_t llama_process(llama_context * ctx, llama_process_type type, llama_batch_ext * batch) {
    switch (type) {
        case LLAMA_PROCESS_TYPE_ENCODE: return ctx->encode(*batch);
        case LLAMA_PROCESS_TYPE_DECODE: return ctx->decode(*batch);
    }
    return -1;
}

//
// ext
//

llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx) {
    return ctx->memory_breakdown();
}

llama_test_moe_cache_borrow_info llama_test_get_moe_cache_borrow_info(const struct llama_context * ctx, ggml_backend_dev_t dev) {
    return ctx->moe_cache_borrow_info(dev);
}

size_t llama_get_moe_cache_borrow_size(const struct llama_context * ctx, ggml_backend_dev_t dev) {
    return ctx->moe_cache_borrow_size(dev);
}

bool llama_get_compute_shareable(const struct llama_context * ctx) {
    return ctx->sched_shareable();
}

llama_graph_keep_info llama_get_graph_keep_info(const struct llama_context * ctx) {
    return ctx->graph_keep_info();
}

llama_context_mem_info llama_get_context_mem_info(const struct llama_context * ctx) {
    return ctx->mem_info();
}

size_t llama_memory_host_bytes(llama_memory_t mem) {
    return mem != nullptr ? mem->memory_host_bytes() : 0;
}

llama_context * llama_get_ctx_other(struct llama_context * ctx) {
    return ctx->get_cparams().ctx_other;
}

int32_t llama_snapshot_max(llama_context * ctx) {
    return ctx->snapshot_max();
}

void llama_snapshot_request(llama_context * ctx, llama_seq_id seq_id, const llama_pos * pos, int32_t n) {
    ctx->snapshot_request(seq_id, pos, n);
}

bool llama_snapshot_taken(llama_context * ctx, int32_t i) {
    return ctx->snapshot_taken(i);
}

void llama_snapshot_select(llama_context * ctx, int32_t i) {
    ctx->synchronize();
    ctx->snapshot_select(i);
}

bool llama_snapshot_pos(llama_context * ctx, llama_pos pos) {
    ctx->synchronize();
    return ctx->snapshot_pos(pos);
}

size_t llama_snapshot_bytes(llama_context * ctx) {
    return ctx->snapshot_bytes();
}

void llama_snapshot_release(llama_context * ctx) {
    ctx->synchronize();
    ctx->snapshot_release();
}

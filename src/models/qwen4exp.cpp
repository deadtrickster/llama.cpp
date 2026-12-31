#include "models.h"
#include "llama-impl.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-pread.h"
#include "llama-memory-recurrent.h"
#include "llama-lm-head.h"

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <vector>

// bad metadata must be catchable: GGML_ASSERT aborts the whole process
static void qwen4exp_require_nonzero(const llama_model_loader & ml, llm_kv kid, uint32_t value) {
    if (value == 0) {
        throw std::runtime_error(format("%s must be greater than zero, got %u", ml.llm_kv(kid).c_str(), value));
    }
}

// get_arr() copies a short array as-is, leaving a zero tail the n-gram hash silently drops
static void qwen4exp_require_arr_len(llama_model_loader & ml, llm_kv kid, uint32_t n_min) {
    uint32_t n_arr = 0;
    ml.get_arr_n(kid, n_arr, true);
    if (n_arr < n_min) {
        throw std::runtime_error(format("%s has %u entries, but at least %u are required",
                                        ml.llm_kv(kid).c_str(), n_arr, n_min));
    }
}

// a draft head may ship without the embeddings and the LM head and borrow the target's instead.
// the target is only reachable at graph build, through the context the draft is speculating for.
// LLAMA_MTP_DRAFT_VOCAB=<file of int32 token ids>: the MTP draft head reads only those rows of the
// LM head (Strata's draft vocabulary). A token outside the subset is never drafted.
// LLAMA_MTP_DRAFT_HEAD_TYPE=<ggml type, e.g. q4_0>: the draft head reads a copy of the LM head in that type
// (Strata's --mtp-q4). The verify still decides every emitted token, so neither changes the output.
// Built once per head tensor, beside it on the same buffer type.
struct qwen4exp_draft_vocab {
    ggml_context *        ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_tensor *         w   = nullptr;   // the subset rows
    ggml_tensor *         ids = nullptr;   // I32 token id of each subset row, nullptr for the full vocab
    ggml_tensor *         neg = nullptr;   // F32 [n_vocab] of -1e30, the logits the subset leaves out
};

static ggml_type qwen4exp_draft_head_type(const ggml_tensor * head) {
    const char * name = getenv("LLAMA_MTP_DRAFT_HEAD_TYPE");
    if (name == nullptr || name[0] == '\0') {
        return head->type;
    }
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
        const char * tn = ggml_type_name((ggml_type) t);
        if (tn != nullptr && strcmp(tn, name) == 0 && ggml_get_type_traits((ggml_type) t)->from_float_ref != nullptr &&
            head->ne[0] % ggml_blck_size((ggml_type) t) == 0) {
            return (ggml_type) t;
        }
    }
    LLAMA_LOG_WARN("%s: LLAMA_MTP_DRAFT_HEAD_TYPE=%s is not a usable type, keeping %s\n", __func__, name, ggml_type_name(head->type));
    return head->type;
}

static const qwen4exp_draft_vocab * qwen4exp_draft_vocab_for(const ggml_tensor * head) {
    static std::mutex mtx;
    static std::map<const ggml_tensor *, qwen4exp_draft_vocab> cache;
    const char * path = getenv("LLAMA_MTP_DRAFT_VOCAB");
    const bool has_path = path != nullptr && path[0] != '\0';
    // a memory-fit dry run builds graphs over unallocated weights: no subset then, and nothing cached
    if (head == nullptr || head->buffer == nullptr || head->data == nullptr || ggml_is_transposed(head)) {
        return nullptr;
    }
    const ggml_type type = qwen4exp_draft_head_type(head);
    if (!has_path && type == head->type) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(mtx);
    auto it = cache.find(head);
    if (it != cache.end()) {
        return it->second.w ? &it->second : nullptr;
    }
    qwen4exp_draft_vocab & dv = cache[head];
    const int64_t n_vocab = head->ne[1], n_embd = head->ne[0];
    std::vector<int32_t> ids;
    if (has_path) {
        if (FILE * f = fopen(path, "rb")) {
            int32_t v;
            while (fread(&v, sizeof(v), 1, f) == 1) {
                if (v >= 0 && v < n_vocab) {
                    ids.push_back(v);
                }
            }
            fclose(f);
        }
        if (ids.empty()) {
            LLAMA_LOG_WARN("%s: no token ids read from %s, drafting over the full vocab\n", __func__, path);
        }
    }
    const bool subset = !ids.empty();
    if (!subset && type == head->type) {
        return nullptr;
    }
    const int64_t n_sub = subset ? (int64_t) ids.size() : n_vocab;
    ggml_init_params ip = { 3 * ggml_tensor_overhead(), nullptr, true };
    dv.ctx = ggml_init(ip);
    dv.w   = ggml_new_tensor_2d(dv.ctx, type, n_embd, n_sub);
    if (subset) {
        dv.ids = ggml_new_tensor_1d(dv.ctx, GGML_TYPE_I32, n_sub);
        dv.neg = ggml_new_tensor_1d(dv.ctx, GGML_TYPE_F32, n_vocab);
    }
    ggml_set_name(dv.w, "output_draft.weight");
    dv.buf = ggml_backend_alloc_ctx_tensors_from_buft(dv.ctx, ggml_backend_buffer_get_type(head->buffer));
    if (dv.buf == nullptr) {
        LLAMA_LOG_WARN("%s: could not allocate the draft head, drafting over the LM head\n", __func__);
        dv.w = nullptr;
        return nullptr;
    }
    // a chunk of rows at a time: read in the head's type, requantize if asked, write
    const size_t  row_src = head->nb[1];
    const size_t  row_dst = ggml_row_size(type, n_embd);
    const int64_t chunk   = 4096;
    const ggml_to_float_t to_f32 = ggml_get_type_traits(head->type)->to_float;
    std::vector<uint8_t> src(row_src * chunk), dst(row_dst * chunk);
    std::vector<float>   f32(type != head->type ? (size_t) n_embd * chunk : 0);
    for (int64_t r0 = 0; r0 < n_sub; r0 += chunk) {
        const int64_t nr = std::min(chunk, n_sub - r0);
        if (subset) {
            for (int64_t i = 0; i < nr; ++i) {
                ggml_backend_tensor_get(head, src.data() + i * row_src, ids[r0 + i] * row_src, row_src);
            }
        } else {
            ggml_backend_tensor_get(head, src.data(), r0 * row_src, nr * row_src);
        }
        if (type == head->type) {
            ggml_backend_tensor_set(dv.w, src.data(), r0 * row_dst, nr * row_dst);
            continue;
        }
        if (head->type == GGML_TYPE_F32) {
            std::memcpy(f32.data(), src.data(), nr * row_src);
        } else {
            GGML_ASSERT(to_f32 != nullptr);
            for (int64_t i = 0; i < nr; ++i) {
                to_f32(src.data() + i * row_src, f32.data() + i * n_embd, n_embd);
            }
        }
        ggml_quantize_chunk(type, f32.data(), dst.data(), 0, nr, n_embd, nullptr);
        ggml_backend_tensor_set(dv.w, dst.data(), r0 * row_dst, nr * row_dst);
    }
    if (subset) {
        ggml_backend_tensor_set(dv.ids, ids.data(), 0, ids.size() * sizeof(int32_t));
        std::vector<float> neg(n_vocab, -1e30f);
        ggml_backend_tensor_set(dv.neg, neg.data(), 0, neg.size() * sizeof(float));
    }
    LLAMA_LOG_INFO("%s: MTP draft head over %" PRId64 " of %" PRId64 " tokens, %s (%.1f MiB per step, was %.1f)\n", __func__,
                   n_sub, n_vocab, ggml_type_name(type), ggml_nbytes(dv.w) / 1048576.0, ggml_nbytes(head) / 1048576.0);
    return &dv;
}

// LLAMA_QWEN4EXP_ROUTER_TYPE=<f16|bf16>: graphs of up to 8 tokens (verify windows, drafts) read a copy of the f32
// router in that type, half the bytes of a bandwidth-bound GEMV (Strata reads it as bf16). Prompts keep the f32
// router unless LLAMA_QWEN4EXP_ROUTER_PROMPT=1. Built once per tensor, beside it on the same buffer type.
static ggml_tensor * qwen4exp_router_copy(ggml_tensor * w, int64_t n_tokens) {
    static const ggml_type type = [] {
        const char * e = getenv("LLAMA_QWEN4EXP_ROUTER_TYPE");
        if (e == nullptr) {
            return GGML_TYPE_COUNT;
        }
        if (strcmp(e, "f16") == 0) {
            return GGML_TYPE_F16;
        }
        if (strcmp(e, "bf16") == 0) {
            return GGML_TYPE_BF16;
        }
        return GGML_TYPE_COUNT;
    }();
    // LLAMA_QWEN4EXP_ROUTER_PROMPT=1: prompts read the copy too (Gufo's F16 router GEMM)
    static const bool prompt = [] {
        const char * e = getenv("LLAMA_QWEN4EXP_ROUTER_PROMPT");
        return e != nullptr && atoi(e) != 0;
    }();
    // LLAMA_QWEN4EXP_ROUTER_ROWS=<n> (default 8): the widest graph that reads the copy, e.g. 32 for a 4-stream verify
    static const int64_t rows = [] {
        const char * e = getenv("LLAMA_QWEN4EXP_ROUTER_ROWS");
        return e != nullptr && atoi(e) > 0 ? (int64_t) atoi(e) : (int64_t) 8;
    }();
    if (type == GGML_TYPE_COUNT || (n_tokens > rows && !prompt) || w == nullptr || w->type != GGML_TYPE_F32 || w->buffer == nullptr ||
            w->data == nullptr || !ggml_is_contiguous(w) || ggml_n_dims(w) != 2) {
        return w;
    }
    struct copy_t {
        ggml_context *        ctx = nullptr;
        ggml_backend_buffer_t buf = nullptr;
        ggml_tensor *         w   = nullptr;
    };
    static std::mutex mtx;
    static std::map<const ggml_tensor *, copy_t> cache;
    std::lock_guard<std::mutex> lock(mtx);
    auto it = cache.find(w);
    if (it != cache.end()) {
        return it->second.w ? it->second.w : w;
    }
    copy_t & c = cache[w];
    ggml_init_params ip = { ggml_tensor_overhead(), nullptr, true };
    c.ctx = ggml_init(ip);
    ggml_tensor * t = ggml_new_tensor_2d(c.ctx, type, w->ne[0], w->ne[1]);
    ggml_format_name(t, "%s.%s", w->name, ggml_type_name(type));
    c.buf = ggml_backend_alloc_ctx_tensors_from_buft(c.ctx, ggml_backend_buffer_get_type(w->buffer));
    if (c.buf == nullptr) {
        return w;
    }
    std::vector<float> f32(ggml_nelements(w));
    std::vector<uint8_t> dst(ggml_nbytes(t));
    ggml_backend_tensor_get(w, f32.data(), 0, ggml_nbytes(w));
    ggml_quantize_chunk(type, f32.data(), dst.data(), 0, w->ne[1], w->ne[0], nullptr);
    ggml_backend_tensor_set(t, dst.data(), 0, dst.size());
    c.w = t;
    return t;
}

// LLAMA_QWEN4EXP_GDN_BA_STACK=1: the GDN beta and alpha weights (F32, separate in the GGUF) stacked into one [n_in,
// 2 * n_v_heads] copy, so a ubatch reads its input once for both (Gufo's stacked alpha/beta GEMM). Built once per
// layer, beside the weights on the same buffer type; nullptr when off or not applicable.
static ggml_tensor * qwen4exp_ba_stack(ggml_tensor * beta, ggml_tensor * alpha) {
    static const bool on = [] {
        const char * e = getenv("LLAMA_QWEN4EXP_GDN_BA_STACK");
        return e != nullptr && atoi(e) != 0;
    }();
    if (!on || beta == nullptr || alpha == nullptr || beta->type != GGML_TYPE_F32 || alpha->type != GGML_TYPE_F32 ||
            beta->buffer == nullptr || alpha->buffer == nullptr || beta->data == nullptr || alpha->data == nullptr ||
            !ggml_is_contiguous(beta) || !ggml_is_contiguous(alpha) || ggml_n_dims(beta) != 2 || ggml_n_dims(alpha) != 2 ||
            beta->ne[0] != alpha->ne[0] || ggml_backend_buffer_get_type(beta->buffer) != ggml_backend_buffer_get_type(alpha->buffer)) {
        return nullptr;
    }
    struct stack_t {
        ggml_context *        ctx = nullptr;
        ggml_backend_buffer_t buf = nullptr;
        ggml_tensor *         w   = nullptr;
    };
    static std::mutex mtx;
    static std::map<const ggml_tensor *, stack_t> cache;
    std::lock_guard<std::mutex> lock(mtx);
    auto it = cache.find(beta);
    if (it != cache.end()) {
        return it->second.w;
    }
    stack_t & c = cache[beta];
    ggml_init_params ip = { ggml_tensor_overhead(), nullptr, true };
    c.ctx = ggml_init(ip);
    ggml_tensor * t = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, beta->ne[0], beta->ne[1] + alpha->ne[1]);
    ggml_format_name(t, "%s.ba_stack", beta->name);
    c.buf = ggml_backend_alloc_ctx_tensors_from_buft(c.ctx, ggml_backend_buffer_get_type(beta->buffer));
    if (c.buf == nullptr) {
        return nullptr;
    }
    std::vector<uint8_t> rows(ggml_nbytes(t));
    ggml_backend_tensor_get(beta, rows.data(), 0, ggml_nbytes(beta));
    ggml_backend_tensor_get(alpha, rows.data() + ggml_nbytes(beta), 0, ggml_nbytes(alpha));
    ggml_backend_tensor_set(t, rows.data(), 0, rows.size());
    c.w = t;
    return t;
}

static const llama_model & qwen4exp_shared_model(const llama_cparams & cparams, const llama_model & model, const char * name) {
    if (cparams.ctx_other == nullptr) {
        throw std::runtime_error(format("QWEN4EXP MTP: this draft head has no '%s' of its own; "
                                        "load it as a draft of its target model (-md), not on its own", name));
    }
    const llama_model & other = *llama_get_model(cparams.ctx_other);
    if (other.hparams.n_embd != model.hparams.n_embd || other.vocab.n_tokens() != model.vocab.n_tokens()) {
        throw std::runtime_error(format("QWEN4EXP MTP: draft and target disagree on the shape of '%s'", name));
    }
    return other;
}

void llama_model_qwen4exp::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all, false);
    ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);

    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS,    hparams.rope_sections, 4, true);

    ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);

    // HC; low_rank is qwen4exp-specific, DeepSeek-V4 leaves it absent (full rank)
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,    hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    // a count of 1 has nothing to mix: transformers configuration_qwen4_exp.py:196, vLLM
    // config.py:49 and SGLang configs/qwen4_exp.py:38 all raise on hc_count <= 1
    if (hparams.dsv4_hc_mult <= 1) {
        throw std::runtime_error(format("%s must be greater than one, got %u",
                                        ml.llm_kv(LLM_KV_HYPER_CONNECTION_COUNT).c_str(), hparams.dsv4_hc_mult));
    }
    qwen4exp_require_nonzero(ml, LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    hparams.n_embd_nextn_impl = hparams.dsv4_hc_mult * hparams.n_embd;

    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    ml.get_key_or_arr(LLM_KV_ATTENTION_COMPRESS_RATIOS, hparams.dsv4_compress_ratios, hparams.n_layer_all, false);

    // QSA pools the indexer keys of blocks of compress_ratio cells, one block size for the whole model
    hparams.indexer_kpool = 0;
    for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
        const uint32_t r = hparams.dsv4_compress_ratios[il];
        if (r == 0) {
            continue;
        }
        if (hparams.indexer_kpool != 0 && r != hparams.indexer_kpool) {
            throw std::runtime_error(format("QSA layers must share one compress ratio, got %u and %u", hparams.indexer_kpool, r));
        }
        hparams.indexer_kpool = r;
    }
    if (hparams.indexer_kpool == 1 || (hparams.indexer_kpool > 0 && hparams.indexer_top_k % hparams.indexer_kpool != 0)) {
        throw std::runtime_error(format("QSA needs a compress ratio above 1 that divides the budget, got %u and %u",
                                        hparams.indexer_kpool, hparams.indexer_top_k));
    }
    // the reference groups the visible tokens in cache order and always keeps the tail
    hparams.indexer_kpool_row         = 2; // raw key | pooled key
    hparams.indexer_kpool_by_order    = true;
    hparams.indexer_kpool_select_tail = true;

    // PLE n-gram hash embeddings; if the key group is absent every field stays zero
    hparams.is_ple_impl.reset();
    hparams.ple_n_heads = 0;

    uint32_t n_ple = 0;
    ml.get_arr_n(LLM_KV_PLE_LAYERS, n_ple, false);
    if (n_ple > 0) {
        std::vector<uint32_t> ple_layers;
        ml.get_arr(LLM_KV_PLE_LAYERS, ple_layers);
        if (n_ple != 1) {
            // hparams holds one set of hash constants, so several PLE modules cannot be represented
            throw std::runtime_error(format("%s lists %u layers, but only one PLE layer is supported",
                                            ml.llm_kv(LLM_KV_PLE_LAYERS).c_str(), n_ple));
        }
        for (uint32_t il : ple_layers) {
            if (il >= hparams.n_layer_all) {
                throw std::runtime_error(format("PLE layer %u is out of range", il));
            }
            hparams.is_ple_impl.set(il);
        }

        ml.get_key(LLM_KV_PLE_NGRAM_SIZE,      hparams.ple_ngram_size);
        ml.get_key(LLM_KV_PLE_HEADS_PER_NGRAM, hparams.ple_heads_per_ngram);
        ml.get_key(LLM_KV_PLE_CONV_KERNEL,     hparams.ple_conv_kernel);
        ml.get_key(LLM_KV_PLE_EOS_TOKEN_ID,    hparams.ple_eos_token_id);
        // optional: files written before this key fall back to the EOS token
        ml.get_key(LLM_KV_PLE_IMAGE_TOKEN_ID,  hparams.ple_image_token_id, false);
        ml.get_key(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, hparams.n_embd_per_layer);
        qwen4exp_require_nonzero(ml, LLM_KV_PLE_CONV_KERNEL,             hparams.ple_conv_kernel);
        qwen4exp_require_nonzero(ml, LLM_KV_EMBEDDING_LENGTH_PER_LAYER,  hparams.n_embd_per_layer);

        hparams.ple_embd_token = hparams.ple_image_token_id != 0
            ? (llama_token) hparams.ple_image_token_id
            : (llama_token) hparams.ple_eos_token_id;
        if (hparams.ple_ngram_size < 2 || hparams.ple_ngram_size > LLAMA_MAX_PLE_NGRAM) {
            throw std::runtime_error(format("PLE n-gram size %u is out of range", hparams.ple_ngram_size));
        }
        const uint64_t ple_n_heads = (uint64_t)(hparams.ple_ngram_size - 1) * hparams.ple_heads_per_ngram;
        if (ple_n_heads == 0 || ple_n_heads > LLAMA_MAX_PLE_HEADS) {
            throw std::runtime_error(format("PLE head count %" PRIu64 " is out of range", ple_n_heads));
        }
        hparams.ple_n_heads  = (uint32_t) ple_n_heads;
        hparams.ple_head_dim = hparams.n_embd_per_layer;

        qwen4exp_require_arr_len(ml, LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_ngram_size);
        qwen4exp_require_arr_len(ml, LLM_KV_PLE_HEAD_OFFSETS,      hparams.ple_n_heads);
        qwen4exp_require_arr_len(ml, LLM_KV_PLE_HEAD_VOCAB_SIZES,  hparams.ple_n_heads);

        ml.get_arr(LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_layer_multipliers);

        // the file stores the head ranges as uint64, so read at that width and narrow to the int32 the gather uses
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_offsets     = {};
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_vocab_sizes = {};
        ml.get_arr(LLM_KV_PLE_HEAD_OFFSETS,     head_offsets);
        ml.get_arr(LLM_KV_PLE_HEAD_VOCAB_SIZES, head_vocab_sizes);
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            if (head_vocab_sizes[h] == 0 ||
                head_offsets[h]     > INT32_MAX ||
                head_vocab_sizes[h] > INT32_MAX ||
                head_offsets[h] + head_vocab_sizes[h] > INT32_MAX) {
                throw std::runtime_error(format("PLE head %u range does not fit the int32 row index", h));
            }
            hparams.ple_head_offsets[h]     = (uint32_t) head_offsets[h];
            hparams.ple_head_vocab_sizes[h] = (uint32_t) head_vocab_sizes[h];
        }

        // each head owns its own rows; overlap means corrupt metadata (e.g. values rounded to bf16 by the converter)
        for (uint32_t a = 0; a < hparams.ple_n_heads; ++a) {
            for (uint32_t b = a + 1; b < hparams.ple_n_heads; ++b) {
                if (head_offsets[a] < head_offsets[b] + head_vocab_sizes[b] &&
                    head_offsets[b] < head_offsets[a] + head_vocab_sizes[a]) {
                    throw std::runtime_error(format(
                        "PLE heads %u and %u have overlapping row ranges [%" PRIu64 ", %" PRIu64 ") and [%" PRIu64 ", %" PRIu64 "); "
                        "the PLE metadata is corrupt (integers rounded through a float type during conversion?)",
                        a, b, head_offsets[a], head_offsets[a] + head_vocab_sizes[a],
                        head_offsets[b], head_offsets[b] + head_vocab_sizes[b]));
                }
            }
        }
    }

    // linear attention everywhere except every full_attention_interval-th layer
    if (!ml.get_key_or_arr(LLM_KV_ATTENTION_RECURRENT_LAYERS, hparams.is_recr_impl, hparams.n_layer_all, false)) {
        uint32_t full_attn_interval = 4;
        ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval, false);
        qwen4exp_require_nonzero(ml, LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval);
        for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
            hparams.is_recr_impl[i] = (i < hparams.n_layer()) && ((i + 1) % full_attn_interval != 0);
        }
    }

    // the PLE conv history is a row of the recurrent cache, which linear layers alone have
    for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
        if (hparams.is_ple(i) && !hparams.is_recr(i)) {
            throw std::runtime_error(format("PLE layer %u is not a linear attention layer", i));
        }
    }

    switch (hparams.n_layer()) {
        case 40: type = LLM_TYPE_35B_A3B; break;
        case 48: type = LLM_TYPE_A3B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_qwen4exp::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t hc_lr  = hparams.hc_low_rank;

    const auto nf = nextn_flags(ml, LLM_TENSOR_HC_ATTN_NORM);
    const int trunk_flags = nf.trunk;
    const int mtp_flags   = nf.mtp;

    // a draft may also drop the embeddings and the head and borrow the target's at graph build
    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, trunk_flags);

    // there is no output_norm: the final hyper-connection mixer carries it
    // the gammas load as [n_embd, hc] so the grouped norm multiplies them without a graph reshape
    hc_head_norm = create_tensor(tn(LLM_TENSOR_HC_HEAD_NORM, "weight"), { n_embd, hc }, trunk_flags | TENSOR_ALLOW_RESHAPE);
    hc_head_down = create_tensor(tn(LLM_TENSOR_HC_HEAD_DOWN, "weight"), { hc_dim, hc_lr }, trunk_flags);
    hc_head_up   = create_tensor(tn(LLM_TENSOR_HC_HEAD_UP,   "weight"), { hc_lr, hc_dim }, trunk_flags);

    if (has_lm_head()) {
        output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);
        // tie_word_embeddings is false here, so this only fires for a file that ships neither; do not
        // tie a borrowing draft's head to a token_embd it does not have either
        if (output == NULL && tok_embd != NULL) {
            output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
        }
    }

    // flat [ple_head_dim, n_rows] gather target
    if (hparams.ple_n_heads > 0) {
        // the head ranges are what the gather indexes, so they set the minimum row count
        int64_t ple_rows = 0;
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            ple_rows = std::max(ple_rows, (int64_t) hparams.ple_head_offsets[h] + hparams.ple_head_vocab_sizes[h]);
        }

        // the converter pads the table; a model synthesised from metadata has no tensor to ask
        const std::string ple_name = tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight").str();
        if (const auto * ple_w = ml.get_weight(ple_name.c_str())) {
            if (ple_w->tensor->ne[1] < ple_rows) {
                throw std::runtime_error(format("%s has %" PRId64 " rows, too few for the PLE head ranges (%" PRId64 ")",
                                                ple_name.c_str(), ple_w->tensor->ne[1], ple_rows));
            }
            ple_rows = ple_w->tensor->ne[1];
        }

        per_layer_tok_embd = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight"),
                                           { hparams.ple_head_dim, ple_rows }, TENSOR_READ_LAZY);
        // an FP8 table keeps its checkpoint bytes, so its per-tensor scale is applied after the gather
        per_layer_tok_embd_s = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "scale"), { 1 }, TENSOR_NOT_REQUIRED);
        if (per_layer_tok_embd_s && per_layer_tok_embd_s->type != GGML_TYPE_F32) {
            throw std::runtime_error(format("%s must be F32", per_layer_tok_embd_s->name));
        }
    }

    auto load_block = [&](int il, int flags) {
        auto & layer = layers[il];

        const int64_t n_ff_exp   = hparams.n_ff_exp() ? hparams.n_ff_exp() : n_ff / std::max<int64_t>(n_expert_used, 1);
        const int64_t n_ff_shexp = hparams.n_ff_shexp ? hparams.n_ff_shexp : n_ff;

        const int64_t head_k_dim = hparams.ssm_d_state;
        const int64_t head_v_dim = hparams.ssm_d_state;
        const int64_t n_k_heads  = hparams.ssm_n_group;
        const int64_t n_v_heads  = hparams.ssm_dt_rank;
        const int64_t key_dim    = head_k_dim * n_k_heads;
        const int64_t value_dim  = head_v_dim * n_v_heads;
        const int64_t conv_dim   = key_dim * 2 + value_dim;

        // matmuls that read the same input: try the merged [a | b] weight the converter writes, else the separate ones
        auto create_merged = [&](llm_tensor t_merged, llm_tensor t_a, llm_tensor t_b, int64_t n_in, int64_t n_a, int64_t n_b,
                ggml_tensor *& merged, ggml_tensor *& a, ggml_tensor *& b) {
            if (flags & TENSOR_SKIP) {
                const int skip = TENSOR_NOT_REQUIRED | TENSOR_SKIP;
                create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, skip | TENSOR_SKIP_IF_VIRTUAL);
                create_tensor(tn(t_a,      "weight", il), { n_in, n_a },       skip);
                create_tensor(tn(t_b,      "weight", il), { n_in, n_b },       skip);
                return;
            }
            merged = create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, flags | TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
            if (!merged) {
                a = create_tensor(tn(t_a, "weight", il), { n_in, n_a }, flags);
                b = create_tensor(tn(t_b, "weight", il), { n_in, n_b }, flags);
            }
        };

        // two HC modules per layer: before the token mixer, before the MoE
        layer.hc_attn_norm   = create_tensor(tn(LLM_TENSOR_HC_ATTN_NORM,   "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.hc_attn_up     = create_tensor(tn(LLM_TENSOR_HC_ATTN_UP,     "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(LLM_TENSOR_HC_ATTN_DOWN_INJECT, LLM_TENSOR_HC_ATTN_DOWN, LLM_TENSOR_HC_ATTN_INJECT, hc_dim, hc_lr, hc,
                layer.hc_attn_down_inject, layer.hc_attn_down, layer.hc_attn_inject);
        layer.hc_ffn_norm    = create_tensor(tn(LLM_TENSOR_HC_FFN_NORM,    "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.hc_ffn_up      = create_tensor(tn(LLM_TENSOR_HC_FFN_UP,      "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(LLM_TENSOR_HC_FFN_DOWN_INJECT, LLM_TENSOR_HC_FFN_DOWN, LLM_TENSOR_HC_FFN_INJECT, hc_dim, hc_lr, hc,
                layer.hc_ffn_down_inject, layer.hc_ffn_down, layer.hc_ffn_inject);

        if (!hparams.is_recr(il)) {
            // full attention: wq holds [q|gate] interleaved per head
            create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, flags);
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), { n_embd_head_k * n_head, n_embd }, flags);

            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, flags);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, flags);

            const int64_t idx_dim = hparams.indexer_head_size;
            layer.index_q_proj = create_tensor(tn(LLM_TENSOR_INDEXER_Q_PROJ, "weight", il), { n_embd, hparams.indexer_n_head * idx_dim }, flags);
            layer.index_k_proj = create_tensor(tn(LLM_TENSOR_INDEXER_K_PROJ, "weight", il), { n_embd, idx_dim }, flags);
            layer.index_q_norm = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM, "weight", il), { idx_dim }, flags);
            layer.index_k_norm = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM, "weight", il), { idx_dim }, flags);
        } else {
            create_merged(LLM_TENSOR_ATTN_QKV_GATE, LLM_TENSOR_ATTN_QKV, LLM_TENSOR_ATTN_GATE, n_embd, key_dim * 2 + value_dim, value_dim,
                    layer.wqkv_z, layer.wqkv, layer.wqkv_gate);
            layer.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D, "weight", il), { hparams.ssm_d_conv, conv_dim }, flags);
            layer.ssm_dt     = create_tensor(tn(LLM_TENSOR_SSM_DT,     "bias",   il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,         il), { hparams.ssm_dt_rank }, flags);
            create_merged(LLM_TENSOR_SSM_BETA_ALPHA_CAT, LLM_TENSOR_SSM_BETA, LLM_TENSOR_SSM_ALPHA, n_embd, n_v_heads, n_v_heads,
                    layer.ssm_beta_alpha_cat, layer.ssm_beta, layer.ssm_alpha);
            layer.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,   "weight", il), { head_v_dim }, flags);
            layer.ssm_out    = create_tensor(tn(LLM_TENSOR_SSM_OUT,    "weight", il), { value_dim, n_embd }, flags);
        }

        if (hparams.is_ple(il)) {
            layer.ple_key        = create_tensor(tn(LLM_TENSOR_PLE_KEY,        "weight", il), { n_embd, hc_dim }, flags);
            layer.ple_value      = create_tensor(tn(LLM_TENSOR_PLE_VALUE,      "weight", il), { n_embd, n_embd }, flags);
            layer.ple_norm_key   = create_tensor(tn(LLM_TENSOR_PLE_NORM_KEY,   "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_norm_query = create_tensor(tn(LLM_TENSOR_PLE_NORM_QUERY, "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_norm_conv  = create_tensor(tn(LLM_TENSOR_PLE_NORM_CONV,  "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_conv1d     = create_tensor(tn(LLM_TENSOR_PLE_CONV1D,     "weight", il), { hparams.ple_conv_kernel, 1, hc_dim }, flags | TENSOR_ALLOW_RESHAPE);
        }

        if (n_expert == 0) {
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), { n_embd, hparams.n_ff(il) }, flags);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", il), { n_embd, hparams.n_ff(il) }, flags);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), { hparams.n_ff(il), n_embd }, flags);
            return;
        }

        if (n_expert == 0) {
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), { n_embd, hparams.n_ff(il) }, flags);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", il), { n_embd, hparams.n_ff(il) }, flags);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), { hparams.n_ff(il), n_embd }, flags);
            return;
        }

        layer.ffn_gate_inp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", il), { n_embd, n_expert }, flags);
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { n_ff_exp, n_embd, n_expert }, flags);
        create_tensor_gate_up_exps(layer, il, n_embd, n_ff_exp, n_expert, flags);

        layer.ffn_gate_inp_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_SHEXP, "weight", il), { n_embd }, flags);
        layer.ffn_gate_shexp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP,     "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_up_shexp       = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,       "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_down_shexp     = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,     "weight", il), { n_ff_shexp, n_embd }, flags);
    };

    for (int il = 0; il < n_layer; ++il) {
        load_block(il, trunk_flags);
    }

    // the MTP block: one full-attention QSA layer fed by [enorm(e) ; hnorm(h)_s] -> eh_proj per hc stream
    for (int il = n_layer; il < n_layer_all; ++il) {
        load_block(il, mtp_flags);

        auto & nextn = layers[il].nextn;
        nextn.eh_proj      = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,      "weight", il), { 2*n_embd, n_embd }, mtp_flags);
        nextn.enorm        = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,        "weight", il), { n_embd }, mtp_flags);
        // one RMS over the whole hc*n_embd trunk residual, not per hc stream (as in the reference MTP)
        nextn.hnorm        = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,        "weight", il), { hc_dim }, mtp_flags);
        nextn.hc_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_NORM, "weight", il), { n_embd, hc }, mtp_flags | TENSOR_ALLOW_RESHAPE);
        nextn.hc_head_down = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_DOWN, "weight", il), { hc_dim, hc_lr }, mtp_flags);
        nextn.hc_head_up   = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_UP,   "weight", il), { hc_lr, hc_dim }, mtp_flags);
    }
}

llama_model::memory_layers llama_model_qwen4exp::get_memory_layers(const llama_memory_params & params, const llama_cparams &) const {
    memory_layers res = get_memory_layers_trunk();

    if (hparams.indexer_head_size > 0) {
        // QSA runs on the dense-attention layers only
        res.idx = [this](uint32_t il) { return il < hparams.n_layer() && !hparams.is_recr(il); };
    }

    // the MTP draft context holds the MTP block alone: its attention and indexer, no recurrent layer
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
        res.attn = [this](uint32_t il) { return il >= hparams.n_layer(); };
        res.recr = [](uint32_t)        { return false; };
        if (res.idx) {
            res.idx = [this](uint32_t il) { return il >= hparams.n_layer(); };
        }
    }

    // a null idx filter means the GGUF has no indexer tensors
    res.use_idx = true;

    return res;
}

std::unique_ptr<llm_graph_context> llama_model_qwen4exp::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return std::make_unique<graph_mtp>(params);
    }
    // a draft-only export declares the trunk but ships the MTP block alone, so the trunk
    // tensors are null and only the MTP graph above is buildable. a self-contained draft
    // keeps token_embd, so it passes the borrow check and would reach here and walk nulls.
    if (hc_head_norm == nullptr) {
        throw std::runtime_error("this model is an MTP draft head without a trunk; "
                                 "load it as a draft of its target model (-md), not on its own");
    }
    return std::make_unique<graph>(params);
}

// DFlash drafters read the layer inputs as [n_embd, T] rows, so collapse the streams
static ggml_tensor * hc_stream_mean(ggml_context * ctx, ggml_tensor * x) {
    const int64_t n_embd = x->ne[0];
    const int64_t hc     = x->ne[1];
    const int64_t nt     = x->ne[2];

    ggml_tensor * acc = ggml_view_2d(ctx, x, n_embd, nt, x->nb[2], 0);
    for (int64_t s = 1; s < hc; ++s) {
        acc = ggml_add(ctx, acc, ggml_view_2d(ctx, x, n_embd, nt, x->nb[2], s*x->nb[1]));
    }

    return ggml_scale(ctx, acc, 1.0f / (float) hc);
}

// Hyper-connections keep hc parallel residual streams [n_embd, hc, T] in place of layer norms.
// build_hc_mix returns the mixed [n_embd, T] stream and the [hc, T] scatter weights.
llama_model_qwen4exp::graph::hc_mix
llama_model_qwen4exp::graph::build_hc_mix(
        ggml_tensor *  x,
        ggml_tensor *  w_norm,
        ggml_tensor *  w_down,
        ggml_tensor *  w_up,
        ggml_tensor *  w_inject,
        ggml_tensor *  w_down_inject,
        int            il) {
    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t nt     = x->ne[2];

    // grouped RMSNorm: reduce over one stream, then scale all streams with the [n_embd, hc] gamma
    // the converter folded each gamma to (1 + w)
    ggml_tensor * xn = ggml_rms_norm(ctx0, x, hparams.f_norm_rms_eps);
    // "norm" keeps the first op of the layer on the layer's device, so only the residual crosses a device boundary
    cb(xn, "norm", il);
    xn = ggml_mul(ctx0, xn, w_norm);

    // LLAMA_QWEN4EXP_HC_POST_HOLD: the HIP backend fuses the HC_POST before this norm into the norm kernel, which
    // reads the block output and the post weights while it writes xn and the inject. An extra (unread) source keeps
    // them allocated until then, so the allocator cannot put xn or the inject over them. Default off.
    static const bool post_hold = [] {
        const char * e = getenv("LLAMA_QWEN4EXP_HC_POST_HOLD");
        return e != nullptr && atoi(e) != 0;
    }();
    ggml_tensor * hold_x   = nullptr; // the block output
    ggml_tensor * hold_res = nullptr; // the residual the post reads
    ggml_tensor * hold_inj = nullptr; // the raw post weights, before their sigmoid and scale
    if (post_hold) {
        ggml_tensor * p = x;
        while (p->op == GGML_OP_RESHAPE || p->op == GGML_OP_VIEW) {
            p = p->src[0];
        }
        if (p->op == GGML_OP_DSV4_HC_POST && p->src[2] != nullptr) {
            // the post weights are scale(sigmoid(raw)); the raw tensor is itself a scale, so unwrap two ops only
            hold_x   = p->src[0];
            hold_res = p->src[1];
            hold_inj = p->src[2];
            if (hold_inj->op == GGML_OP_SCALE) {
                hold_inj = hold_inj->src[0];
            }
            if (hold_inj->op == GGML_OP_UNARY) {
                hold_inj = hold_inj->src[0];
            }
            xn->src[2] = hold_x;
            xn->src[3] = hold_res;
            xn->src[4] = hold_inj;
        }
    }
    xn = ggml_reshape_2d(ctx0, xn, hc_dim, nt);
    cb(xn, "hc_norm", il);

    ggml_tensor * lo = nullptr;
    ggml_tensor * inject = nullptr;
    // GGML_HIP_HC_NORM_INJECT: the inject projection right after the norm, where the HIP backend fuses them
    static const bool inject_early = [] {
        const char * e = getenv("GGML_HIP_HC_NORM_INJECT");
        return e != nullptr && atoi(e) != 0;
    }();
    if (inject_early && !w_down_inject && w_inject) {
        inject = ggml_scale(ctx0, build_lora_mm(w_inject, xn), 1.0f / (float) hc);
        if (hold_x) {
            inject->src[1] = hold_x;
            inject->src[2] = hold_res;
            inject->src[3] = hold_inj;
        }
        cb(inject, "hc_inject", il);
        ggml_build_forward_expand(gf, inject);
    }
    if (w_down_inject) {
        // one matmul for both: the hc_down rows, then the hc_inject rows
        const int64_t n_lo = w_down_inject->ne[1] - hc;
        ggml_tensor * lo_inject = build_lora_mm(w_down_inject, xn);
        // scale the combined rows before the split; both lo and inject use 1/hc
        lo_inject = ggml_scale(ctx0, lo_inject, 1.0f / (float) hc);
        lo     = ggml_view_2d(ctx0, lo_inject, n_lo, nt, lo_inject->nb[1], 0);
        inject = ggml_view_2d(ctx0, lo_inject, hc, nt, lo_inject->nb[1], ggml_row_size(lo_inject->type, n_lo));
        cb(inject, "hc_inject", il);
    } else {
        lo = ggml_scale(ctx0, build_lora_mm(w_down, xn), 1.0f / (float) hc);
    }
    lo = ggml_silu(ctx0, lo);
    ggml_tensor * gate = build_lora_mm(w_up, lo);
    cb(gate, "hc_gate", il);

    ggml_tensor * mixed = nullptr;
    if (cparams.fused_dsv4_hc_pre && il >= 0) {
        // sigmoid gate and mean over the streams in one op
        mixed = ggml_dsv4_hc_pre_gated(ctx0,
                ggml_reshape_3d(ctx0, xn,   n_embd, hc, nt),
                ggml_reshape_3d(ctx0, gate, n_embd, hc, nt), 1.0f / (float) hc);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_PRE, mixed, il});
    } else {
        ggml_tensor * gated = ggml_mul(ctx0, xn, ggml_sigmoid(ctx0, gate));
        gated = ggml_reshape_3d(ctx0, gated, n_embd, hc, nt);

        // collapse the streams by their mean
        mixed = ggml_view_2d(ctx0, gated, n_embd, nt,
                ggml_row_size(gated->type, n_embd) * hc, 0);
        mixed = ggml_cont(ctx0, mixed);
        for (int64_t c = 1; c < hc; ++c) {
            ggml_tensor * s = ggml_view_2d(ctx0, gated, n_embd, nt,
                    ggml_row_size(gated->type, n_embd) * hc,
                    ggml_row_size(gated->type, n_embd) * c);
            mixed = ggml_add(ctx0, mixed, s);
        }
        mixed = ggml_scale(ctx0, mixed, 1.0f / (float) hc);
    }
    cb(mixed, "hc_mixed", il);

    if (!w_down_inject && w_inject && !inject) {
        inject = ggml_scale(ctx0, build_lora_mm(w_inject, xn), 1.0f / (float) hc);
        cb(inject, "hc_inject", il);
    }

    return { mixed, inject };
}

ggml_tensor * llama_model_qwen4exp::graph::build_hc_combine(
        ggml_tensor * residual,
        ggml_tensor * block_out,
        ggml_tensor * inject,
        int           il) {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = residual->ne[2];

    // 2*sigmoid centres the scatter weights on 1, so a zero injection is a plain residual add
    ggml_tensor * w = ggml_sigmoid(ctx0, inject);
    w = ggml_scale(ctx0, w, 2.0f);

    ggml_tensor * cur = nullptr;
    if (cparams.fused_dsv4_hc_post && il >= 0) {
        // identity comb: every stream adds the same block output, scaled by its own weight
        cur = ggml_dsv4_hc_post(ctx0, block_out, residual, w, nullptr);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_POST, cur, il});
    } else {
        w = ggml_reshape_3d(ctx0, w, 1, hc, nt);

        // expand the weight chain first so that repeat, mul and add land next to each other in the
        // graph, where the CUDA backend fuses them into one launch over the wide residual
        ggml_build_forward_expand(gf, w);

        ggml_tensor * b = ggml_reshape_3d(ctx0, block_out, n_embd, 1, nt);
        b = ggml_repeat_4d(ctx0, b, n_embd, hc, nt, 1);

        cur = ggml_add(ctx0, residual, ggml_mul(ctx0, b, w));
    }
    cb(cur, "hc_combine", il);

    return cur;
}

llama_model_qwen4exp::graph::graph(const llm_graph_params & params) :
    llm_build_delta_net_base(params) {
    const int64_t hc = hparams.dsv4_hc_mult;

    GGML_ASSERT(hparams.n_embd_head_v() == hparams.n_embd_head_k());

    auto * inp = build_inp_mem_hybrid();

    // qwen4exp always builds llama_memory_hybrid_idx, so this downcast is safe
    // the indexer cache inside it is absent when the GGUF has no indexer tensors
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx);

    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();
    if (mctx_idx) {
        GGML_ASSERT(mctx_idx->get_n_kv() == inp->mctx->get_attn()->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
    }

    ggml_tensor * ple_emb = nullptr;
    if (hparams.ple_n_heads > 0) {
        ple_emb = build_inp_ple(mctx_hyb);
        // make sure ple_emb and build_inp_embd are in the same graph split
        ggml_build_forward_expand(gf, ple_emb);
    }

    ggml_tensor * inpL = build_inp_embd(model.tok_embd);
    cb(inpL, "model.input_embed", -1);
    ggml_build_forward_expand(gf, inpL);

    // the QSA layers share one set of k-pool inputs
    // the CUDA lightning indexer takes 32 or 64 heads, QSA has a few, so it scores with plain ops
    llm_graph_input_kpool * inp_kpool = nullptr;
    if (mctx_idx && hparams.indexer_kpool > 0) {
        inp_kpool = build_inp_kpool(mctx_hyb);
    }

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // [hc-res] GGML_HIP_HC_RES_DEFER=1 (default 0): in a prompt the attention-side residual is never written; the
    // FFN-side combine of the HIP backend applies both updates from the layer's input residual
    static const bool hc_res_defer_env = [] {
        const char * e = getenv("GGML_HIP_HC_RES_DEFER");
        return e != nullptr && atoi(e) != 0;
    }();
    const bool hc_res_defer = hc_res_defer_env && cparams.fused_dsv4_hc_post && n_tokens >= 64;

    // the wide residual starts as hc identical copies of the embedding
    ggml_tensor * res_hc = ggml_repeat_4d(ctx0,
            ggml_reshape_3d(ctx0, inpL, n_embd, 1, n_tokens),
            n_embd, hc, n_tokens, 1);
    cb(res_hc, "hc_init", -1);
    // make sure hc_init is in the same graph split as the first layer (-sm tensor)
    ggml_build_forward_expand(gf, res_hc);

    for (int il = 0; il < n_layer; ++il) {
        const bool tap_layer_inp = (size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il];

        if (tap_layer_inp && !cparams.embeddings_layer_inp_attn) {
            res->t_layer_inp[il] = hc_stream_mean(ctx0, res_hc);
            cb(res->t_layer_inp[il], "layer_inp", il);
            ggml_build_forward_expand(gf, res->t_layer_inp[il]);
        }

        if (hparams.is_ple(il)) {
            res_hc = build_ple(inp->get_recr(), ple_emb, res_hc, il);
        }

        hc_mix attn_mix = build_hc_mix(res_hc,
                model.layers[il].hc_attn_norm,
                model.layers[il].hc_attn_down,
                model.layers[il].hc_attn_up,
                model.layers[il].hc_attn_inject,
                model.layers[il].hc_attn_down_inject,
                il);
        ggml_tensor * cur = attn_mix.cur;

        if (tap_layer_inp && cparams.embeddings_layer_inp_attn) {
            res->t_layer_inp[il] = cur;
            cb(res->t_layer_inp[il], "layer_inp", il);
        }

        ggml_build_forward_expand(gf, cur);

        if (hparams.is_recr(il)) {
            cur = build_layer_attn_linear(inp->get_recr(), cur, il);
        } else {
            cur = build_layer_attn(inp->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, il);
        }

        if (il == n_layer - 1 && crop_before_nextn(inp_out_ids)) {
            // everything below is per token, so drop the rows that produce no output
            cur = ggml_get_rows(ctx0, cur, inp_out_ids);
            attn_mix.inject = ggml_get_rows(ctx0, attn_mix.inject, inp_out_ids);

            res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
            res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
            res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
        }

        // the inputs of the attention-side combine, which a deferred FFN-side combine reads again
        ggml_tensor * attn_res = res_hc;
        ggml_tensor * attn_out = cur;
        ggml_tensor * attn_inj = attn_mix.inject;
        res_hc = build_hc_combine(res_hc, cur, attn_mix.inject, il);

        hc_mix ffn_mix = build_hc_mix(res_hc,
                model.layers[il].hc_ffn_norm,
                model.layers[il].hc_ffn_down,
                model.layers[il].hc_ffn_up,
                model.layers[il].hc_ffn_inject,
                model.layers[il].hc_ffn_down_inject,
                il);
        cur = ffn_mix.cur;

        cur = build_layer_ffn(cur, il);
        cb(cur, "ffn_out", il);

        if (hc_res_defer) {
            // the FFN-side combine reads its own copy of the attention-side one, so the first copy is read only by the
            // FFN norm and the fused kernels compute the second from attn_res in registers
            ggml_tensor * res_attn = build_hc_combine(attn_res, attn_out, attn_inj, il);
            cb(res_attn, "hc_combine_defer", il);
            res_hc = build_hc_combine(res_attn, cur, ffn_mix.inject, il);
        } else {
            res_hc = build_hc_combine(res_hc, cur, ffn_mix.inject, il);
        }

        res_hc = build_cvec(res_hc, il);
        cb(res_hc, "l_last", il);
    }

    // the MTP head reads the hc-wide residual, before the final mixer
    res->t_h_nextn = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
    cb(res->t_h_nextn, "h_nextn", -1);
    ggml_build_forward_expand(gf, res->t_h_nextn);

    if (crop_after_nextn(inp_out_ids)) {
        res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
        res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
        res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
    }

    // the final mixer is the output norm: there is no separate one
    hc_mix head_mix = build_hc_mix(res_hc,
            model.hc_head_norm, model.hc_head_down, model.hc_head_up,
            nullptr, nullptr, -1);
    ggml_tensor * cur = head_mix.cur;

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // a draft head that ships no LM head borrows the target's at graph build
    ggml_tensor * head_w = model.output;
    if (head_w == nullptr) {
        head_w = qwen4exp_shared_model(cparams, model, "output.weight").output;
        GGML_ASSERT(head_w && "QWEN4EXP MTP: the target model has no LM head to borrow");
    }
    // [lm-head-2stage] only for a plain head: no LoRA, scales or Hadamard-folded input
    ggml_tensor * two = nullptr;
    if (loras->empty() && get_weight_scale(head_w) == nullptr && get_input_scale(head_w) == nullptr &&
            build_hadamard_input(head_w, cur) == cur) {
        two = llama_lm_head_2stage_build(ctx0, gf, head_w, cur, false, cparams.lm_head_2stage, cparams.lm_head_2stage_topk);
    }
    cur = two != nullptr ? two : build_lora_mm(head_w, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

llama_model_qwen4exp::graph_mtp::graph_mtp(const llm_graph_params & params) :
    graph(params, no_build{}) {
    GGML_ASSERT(hparams.n_layer_nextn == 1 && "qwen4exp MTP has a single block");
    ASSERT_EMBD_OR_TOKEN(ubatch);

    const int64_t hc = hparams.dsv4_hc_mult;
    GGML_ASSERT(hparams.n_embd_nextn() == (uint32_t) (n_embd*hc) && "qwen4exp MTP hidden width mismatch");

    const int il = hparams.n_layer();
    const auto & layer = model.layers[il];

    GGML_ASSERT(layer.nextn.eh_proj && layer.nextn.enorm && layer.nextn.hnorm && layer.nextn.hc_head_norm &&
            "MTP block missing, load the model with MTP enabled");

    auto inp = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd_inp(), hparams.n_embd_nextn());

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp(), n_tokens);
    ggml_set_input(inp->embd);

    inp->h = build_inp_embd_state(inp.get(), hparams.n_embd_nextn());

    ggml_tensor * tok_embd;
    if (ubatch.token) {
        ggml_tensor * tok_embd_w = model.tok_embd;
        if (tok_embd_w == nullptr) {
            tok_embd_w = qwen4exp_shared_model(cparams, model, "token_embd.weight").tok_embd;
            GGML_ASSERT(tok_embd_w && "QWEN4EXP MTP: the target model has no token_embd to borrow");
        }
        tok_embd = ggml_get_rows(ctx0, tok_embd_w, inp->tokens);
    } else {
        tok_embd = inp->embd;
    }
    cb(tok_embd, "mtp_tok_embd", il);

    ggml_tensor * h = inp->h;

    res->add_input(std::move(inp));

    auto * inp_hyb = build_inp_mem_hybrid();
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp_hyb->mctx);

    // the draft memory has no recurrent layer, but its input still has to be allocated
    ggml_build_forward_expand(gf, inp_hyb->get_recr()->s_copy);

    // LLAMA_QWEN4EXP_MTP_KV_ONLY: a pass with no output rows (the prompt catch-up and the accepted-token catch-up)
    // only fills the MTP layer's caches: no query, selection, attention, FFN or head (Gufo's KV-only catch-up,
    // executor_passes.cpp:424-431, 2421-2464). Default off.
    static const bool kv_only_on = [] {
        const char * e = getenv("LLAMA_QWEN4EXP_MTP_KV_ONLY");
        return e != nullptr && atoi(e) != 0;
    }();
    const bool kv_only = kv_only_on && n_outputs == 0;

    // only a QSA layer reads the k-pool inputs; built unread, the allocator reuses their memory under other inputs
    llm_graph_input_kpool * inp_kpool = nullptr;
    if (mctx_hyb->get_idx() && hparams.indexer_kpool > 0 && hparams.dsv4_compress_ratios[il] > 0) {
        GGML_ASSERT(mctx_hyb->get_idx()->get_n_kv() == mctx_hyb->get_attn()->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
        inp_kpool = build_inp_kpool(mctx_hyb, kv_only);
    }

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    ggml_tensor * h_norm = build_norm(h, layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    h_norm = ggml_reshape_3d(ctx0, h_norm, n_embd, hc, n_tokens);
    cb(h_norm, "mtp_hnorm", il);

    ggml_tensor * e_norm = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    e_norm = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, e_norm, n_embd, 1, n_tokens), n_embd, hc, n_tokens, 1);
    cb(e_norm, "mtp_enorm", il);

    // one matmul over all hc*n_tokens rows: a 3D input runs as n_tokens matmuls of hc columns each
    ggml_tensor * eh_in  = ggml_concat(ctx0, e_norm, h_norm, 0); // [2*n_embd, hc, n_tokens]
    ggml_tensor * res_hc = build_lora_mm(layer.nextn.eh_proj, ggml_reshape_2d(ctx0, eh_in, 2*n_embd, hc*n_tokens));
    res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, n_tokens);
    cb(res_hc, "mtp_eh_proj", il);

    if (kv_only) {
        // the merged down|inject weight gives the inject rows for free; a separate one is skipped
        hc_mix kv_mix = build_hc_mix(res_hc, layer.hc_attn_norm, layer.hc_attn_down, layer.hc_attn_up,
                layer.hc_attn_down_inject ? layer.hc_attn_inject : nullptr, layer.hc_attn_down_inject, il);
        build_layer_attn_kv_only(inp_hyb->get_attn(), mctx_hyb, inp_kpool, kv_mix.cur, inp_pos, il);
        // no output rows: out_ids is empty, set_input still wants it allocated
        ggml_build_forward_expand(gf, inp_out_ids);
        return;
    }

    hc_mix attn_mix = build_hc_mix(res_hc, layer.hc_attn_norm, layer.hc_attn_down, layer.hc_attn_up, layer.hc_attn_inject, layer.hc_attn_down_inject, il);
    ggml_tensor * cur    = attn_mix.cur;
    cur    = build_layer_attn(inp_hyb->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, il);
    res_hc = build_hc_combine(res_hc, cur, attn_mix.inject, il);

    hc_mix ffn_mix = build_hc_mix(res_hc, layer.hc_ffn_norm, layer.hc_ffn_down, layer.hc_ffn_up, layer.hc_ffn_inject, layer.hc_ffn_down_inject, il);
    cur    = ffn_mix.cur;
    cur    = build_layer_ffn(cur, il);
    res_hc = build_hc_combine(res_hc, cur, ffn_mix.inject, il);

    // the next draft step reads this residual as its h
    ggml_tensor * flat     = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, n_tokens);
    ggml_tensor * flat_out = inp_out_ids ? ggml_get_rows(ctx0, flat, inp_out_ids) : flat;
    res->t_h_nextn = cparams.embeddings_nextn_masked ? flat_out : flat;
    cb(res->t_h_nextn, "h_nextn", il);
    ggml_build_forward_expand(gf, res->t_h_nextn);

    hc_mix head_mix = build_hc_mix(ggml_reshape_3d(ctx0, flat_out, n_embd, hc, flat_out->ne[1]),
            layer.nextn.hc_head_norm, layer.nextn.hc_head_down, layer.nextn.hc_head_up,
            nullptr, nullptr, il);
    cur = head_mix.cur;
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    ggml_tensor * head_w = model.output;
    if (head_w == nullptr) {
        head_w = qwen4exp_shared_model(cparams, model, "output.weight").output;
        GGML_ASSERT(head_w && "QWEN4EXP MTP: the target model has no LM head to borrow");
    }
    // one draft row: the subset's logits scattered into a full row of -1e30, so the sampler is unchanged
    const qwen4exp_draft_vocab * dv = cur->ne[1] == 1 ? qwen4exp_draft_vocab_for(head_w) : nullptr;
    // [lm-head-2stage] the draft only proposes, so a shortlist is always allowed
    const bool plain = loras->empty() && get_weight_scale(head_w) == nullptr && get_input_scale(head_w) == nullptr &&
            build_hadamard_input(head_w, cur) == cur;
    ggml_tensor * two = plain ? llama_lm_head_2stage_build(ctx0, gf, dv != nullptr ? dv->w : head_w, cur, true, true) : nullptr;
    if (dv != nullptr && dv->ids == nullptr) {
        cur = two != nullptr ? two : build_lora_mm(dv->w, cur);
    } else if (dv != nullptr) {
        ggml_tensor * sub  = two != nullptr ? two : build_lora_mm(dv->w, cur);
        ggml_tensor * full = ggml_reshape_2d(ctx0, ggml_dup(ctx0, dv->neg), 1, dv->neg->ne[0]);
        full = ggml_set_rows(ctx0, full, ggml_reshape_2d(ctx0, sub, 1, sub->ne[0]), dv->ids);
        cur  = ggml_reshape_2d(ctx0, full, dv->neg->ne[0], 1);
    } else {
        cur = two != nullptr ? two : build_lora_mm(head_w, cur);
    }
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

std::pair<ggml_tensor *, ggml_tensor *> llama_model_qwen4exp::graph::build_qkvz(
                ggml_tensor * input,
                    int64_t   n_seq_tokens,
                    int64_t   n_seqs,
                        int   il) {
    if (model.layers[il].wqkv_z) {
        // qkv and z read the same input: one matmul, then the qkv rows and the z rows
        ggml_tensor * qkvz = build_lora_mm(model.layers[il].wqkv_z, input);
        cb(qkvz, "linear_attn_qkvz", il);

        const int64_t n_z   = hparams.ssm_d_state * hparams.ssm_dt_rank;
        const int64_t n_qkv = qkvz->ne[0] - n_z;

        ggml_tensor * qkv_mixed = ggml_view_3d(ctx0, qkvz, n_qkv, n_seq_tokens, n_seqs, qkvz->nb[1], qkvz->nb[1] * n_seq_tokens, 0);
        cb(qkv_mixed, "linear_attn_qkv_mixed", il);

        ggml_tensor * z = ggml_view_2d(ctx0, qkvz, n_z, n_seq_tokens * n_seqs, qkvz->nb[1], ggml_row_size(qkvz->type, n_qkv));
        cb(z, "z", il);

        return { qkv_mixed, z };
    }

    ggml_tensor * qkv_mixed = build_lora_mm(model.layers[il].wqkv, input);
    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);
    cb(qkv_mixed, "linear_attn_qkv_mixed", il);

    ggml_tensor * z = build_lora_mm(model.layers[il].wqkv_gate, input);
    cb(z, "z", il);

    return { qkv_mixed, z };
}

ggml_tensor * llama_model_qwen4exp::graph::build_norm_gated(
        ggml_tensor * input,
        ggml_tensor * weights,
        ggml_tensor * gate,
        int           layer) {
    // GGML_CUDA_NORM_GATE (a backend fusion of norm, weight, sigmoid and gate): it needs the four nodes adjacent, so the
    // gate's own projection goes into the graph before the norm instead of between. Order only, same values
    static const bool gate_first = [] {
        const char * e = getenv("GGML_CUDA_NORM_GATE");
        return e != nullptr && atoi(e) != 0;
    }();
    if (gate_first) {
        ggml_build_forward_expand(gf, gate);
    }
    // the one numerical difference from Qwen3.5's GDN: sigmoid output gate, not silu
    ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);
    ggml_tensor * gated = ggml_sigmoid(ctx0, gate);

    return ggml_mul(ctx0, normalized, gated);
}

// QSA k-pool inputs, shared by the QSA layers: blocks of compress_ratio cells in sequence order, see llama_memory_hybrid_idx
class llama_model_qwen4exp::llm_graph_input_kpool : public llm_graph_input_i {
public:
    llm_graph_input_kpool(const llama_memory_hybrid_idx_context * mctx, uint32_t kpool) : mctx(mctx), kpool(kpool) {}
    virtual ~llm_graph_input_kpool() = default;

    void set_input(const llama_ubatch * ubatch) override {
        if (mctx == nullptr) {
            set_input_no_mem(ubatch);
            return;
        }
        mctx->get_idx()->set_input_k_idxs(k_idxs, ubatch);
        mctx->set_input_kpool(pool_cells, pool_idxs, pool_mask, tail_idxs, nullptr, new_pool_idxs, new_pool_rep,
                              ubatch, new_pool_pos, pool_cells_seq, pool_lead, &nv_chunks);
        if (all_ids != nullptr) {
            std::vector<int32_t> ids(ggml_nelements(all_ids));
            for (size_t i = 0; i < ids.size(); ++i) {
                ids[i] = (int32_t) (i % all_ids->ne[0]);
            }
            ggml_backend_tensor_set(all_ids, ids.data(), 0, ggml_nbytes(all_ids));
        }
    }

    // [qsa-all-pools] LLAMA_QSA_ALL_POOLS: when every pool but the unused last one fits in the top-k, the top-k keeps
    // all of them, so the indexer is skipped and the picks are the pools in order. The cache writes stay
    static bool all_pools(uint32_t n_pool, uint32_t kpool, uint32_t top_k) {
        static const bool on = [] {
            const char * e = getenv("LLAMA_QSA_ALL_POOLS");
            return e != nullptr && atoi(e) != 0;
        }();
        return on && n_pool > 0 && n_pool - 1 <= top_k / kpool;
    }

    // [qsa-bd] LLAMA_QSA_BLOCK_DIAG (default 1): a prompt graph scores each sequence's tokens against its own pools
    // only, so the score is n_tokens x the widest sequence's pools, not x the pools of every sequence. Decode graphs
    // (one list per token) keep the dense score, which is a few rows
    static bool block_diag(uint32_t n_group, bool all) {
        static const bool on = [] {
            const char * e = getenv("LLAMA_QSA_BLOCK_DIAG");
            return e == nullptr || atoi(e) != 0;
        }();
        return on && n_group > 1 && !all;
    }

    // the cells are the ubatch tokens, the blocks are kpool consecutive tokens of one sequence
    void set_input_no_mem(const llama_ubatch * ubatch) {
        const int64_t n_tokens = ubatch->n_tokens;
        const int64_t n_pool   = pool_mask->type == GGML_TYPE_MASK_BIT ? ggml_mask_n_kv(pool_mask) : pool_mask->ne[0];

        GGML_ASSERT(n_kv >= n_tokens && pool_mask->ne[1] == n_tokens);

        std::vector<int32_t> pidx(kpool*n_pool, n_kv);
        std::vector<int32_t> tidx((kpool - 1)*n_tokens, n_kv);
        std::vector<int32_t> ppos(4*n_pool, 0);

        std::vector<llama_seq_id> pool_seq;
        std::vector<int32_t>      pool_last; // a block is visible from its last member on

        std::map<llama_seq_id, std::vector<int32_t>> open;
        for (int32_t i = 0; i < n_tokens; ++i) {
            const llama_seq_id s = ubatch->seq_id[i][0];
            auto & members = open[s];
            members.push_back(i);

            if ((int64_t) members.size() < kpool) {
                std::copy(members.begin(), members.end(), tidx.begin() + i*(kpool - 1));
                continue;
            }

            const int64_t b = pool_seq.size();
            GGML_ASSERT(b < n_pool);
            std::copy(members.begin(), members.end(), pidx.begin() + b*kpool);
            for (int64_t k = 0; k < 4; ++k) {
                ppos[k*n_pool + b] = ubatch->pos[k*n_tokens + members[0]];
            }
            pool_seq.push_back(s);
            pool_last.push_back(i);
            members.clear();
        }

        if (pool_mask->type == GGML_TYPE_MASK_BIT) {
            const int64_t n_words = pool_mask->ne[0]/32;
            std::vector<uint32_t> mask(n_words*n_tokens, 0u);
            for (int64_t i = 0; i < n_tokens; ++i) {
                uint32_t * row = mask.data() + i*n_words;
                for (size_t b = 0; b < pool_seq.size(); ++b) {
                    if (pool_seq[b] == ubatch->seq_id[i][0] && pool_last[b] <= i) {
                        row[b >> 5] |= 1u << (b & 31);
                    }
                }
            }
            ggml_backend_tensor_set(pool_mask, mask.data(), 0, ggml_nbytes(pool_mask));
        } else {
            std::vector<ggml_fp16_t> mask(n_pool*n_tokens, ggml_fp32_to_fp16(-INFINITY));
            for (int64_t i = 0; i < n_tokens; ++i) {
                for (size_t b = 0; b < pool_seq.size(); ++b) {
                    if (pool_seq[b] == ubatch->seq_id[i][0] && pool_last[b] <= i) {
                        mask[i*n_pool + b] = ggml_fp32_to_fp16(0.0f);
                    }
                }
            }
            ggml_backend_tensor_set(pool_mask, mask.data(), 0, ggml_nbytes(pool_mask));
        }
        ggml_backend_tensor_set(pool_idxs,    pidx.data(), 0, ggml_nbytes(pool_idxs));
        ggml_backend_tensor_set(tail_idxs,    tidx.data(), 0, ggml_nbytes(tail_idxs));
        ggml_backend_tensor_set(new_pool_pos, ppos.data(), 0, ggml_nbytes(new_pool_pos));
    }

    bool can_reuse(const llm_graph_params & params) override {
        // without memory, the shapes depend only on n_tokens
        if (mctx == nullptr) {
            return params.mctx == nullptr && pool_mask->ne[1] == params.ubatch.n_tokens;
        }

        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx);

        const auto * idx = mctx->get_idx();
        if (idx == nullptr) {
            return false;
        }

        bool res = true;

        res &= (all_ids != nullptr) == all_pools(mctx->get_n_kpool(), kpool, top_k);
        res &= k_idxs->ne[0]     == params.ubatch.n_tokens;
        res &= pool_cells->ne[0] == mctx->get_n_kpool();
        if (!nv_chunks.empty()) {
            uint32_t rows = 0;
            for (ggml_tensor * nc : nv_chunks) {
                res &= nc->type == GGML_TYPE_I32 && nc->ne[0] == 1;
                rows += (uint32_t) nc->ne[1];
            }
            res &= rows == params.ubatch.n_tokens;
        } else {
            res &= pool_mask->ne[1]  == params.ubatch.n_tokens;
        }
        res &= tail_idxs->ne[1]  == params.ubatch.n_tokens;
        // the scatter mask shape follows n_kv
        res &= n_kv              == idx->get_n_kv();
        res &= n_new             == mctx->get_n_kpool_new();
        res &= n_group           == sel_group(params.cparams, params.ubatch);

        if (res && !cache_only) {
            const bool bd = pool_cells_seq != nullptr;
            res &= bd == block_diag(n_group, all_ids != nullptr);
            if (res && bd) {
                const auto & r = mctx->get_kpool_runs();
                res &= pool_cells_seq->ne[0] == mctx->get_n_kpool_seq() && r.size() == runs.size();
                for (size_t i = 0; res && i < r.size(); ++i) {
                    res &= r[i].t0 == runs[i].first && r[i].nt == runs[i].second;
                }
            }
        }

        return res;
    }

    // length of the cell lists in whole flash attention tiles: n_group times one token's selection, which bounds the
    // union of the group's picked blocks plus each token's own tail. a list then takes the same bytes at every group
    // size, so the prompt-size reserve graph covers them all
    static uint32_t n_sel_rows(uint32_t n_sel, uint32_t n_group) {
        return n_group*GGML_PAD(n_sel, 256);
    }

    // tokens per cell list, 0 for the n_kv-wide mask: flash attention reads only the listed rows, so the other
    // sequences of a unified cache cost nothing
    // with few tokens per sequence (decode, drafts) each token has its own list, a prompt shares one list per 8 tokens,
    // the query tile of the flash attention kernels
    // every graph takes the lists, at any cache size: a graph of another shape replaces the reserved allocation, and
    // the growing graphs of a prompt then re-plan it at every ubatch
    static uint32_t sel_group(const llama_cparams & cparams, const llama_ubatch & ubatch) {
        if (!cparams.flash_attn || !cparams.fused_kv_rows || !cparams.fused_top_k_mask) {
            return 0;
        }
        // LLAMA_QSA_PROMPT_GROUP: tokens per list in a prompt. 1 attends each token's own selection, which
        // costs less than the union of 8 when the selections of neighbouring tokens differ
        static const uint32_t prompt_group = [] {
            const char * e = getenv("LLAMA_QSA_PROMPT_GROUP");
            const int g = e != nullptr ? atoi(e) : 8;
            return (uint32_t) (g == 1 || g == 2 || g == 4 || g == 8 ? g : 8);
        }();
        return ubatch.n_tokens <= 8*ubatch.n_seqs_unq && ubatch.n_tokens <= 64 ? 1 : prompt_group;
    }

    // [qsa-bd] LLAMA_QSA_BD_CHUNK: rows scored in one indexer pass of a prompt graph, rounded up to 64 (256 by
    // default, 0 scores a run at once). The score [n_pool_seq, rows] f32 and the mask [n_pool_seq, rows] f16 are
    // then one chunk at a time: at the per-slot cap 256 rows cost 64 + 32 MiB instead of 517 + 258
    static int64_t bd_chunk() {
        static const int64_t rows = [] {
            const char * e = getenv("LLAMA_QSA_BD_CHUNK");
            const int v = e != nullptr ? atoi(e) : 256;
            return (int64_t) (v > 0 ? GGML_PAD(v, 64) : 0);
        }();
        return rows;
    }

    // [qsa-bd] one visible-key count per token and run chunk, in token order: the block-diagonal mask's row is a
    // prefix 0 .. nv-1 of zeros and -inf after, so one I32 per row holds what the n_seq-wide F16 mask spelled out
    std::vector<ggml_tensor *> nv_chunks;

    ggml_tensor * k_idxs        = nullptr; // I64 [n_tokens]
    ggml_tensor * pool_cells    = nullptr; // I32 [n_pool]         cell caching each block's pooled key
    ggml_tensor * pool_idxs     = nullptr; // I32 [kpool, n_pool]  member cells per block, n_kv sentinel for the padded blocks
    ggml_tensor * pool_mask     = nullptr; // F16 [n_pool, n_tokens] dense mask, or the first nv chunk in the bd path
    ggml_tensor * tail_idxs     = nullptr; // I32 [kpool - 1, n_tokens]
    ggml_tensor * new_pool_idxs = nullptr; // I32 [kpool, n_new]   members of the blocks to re-pool this ubatch
    ggml_tensor * new_pool_flat = nullptr; // I32 [kpool*n_new]    view of new_pool_idxs, shared by the QSA layers
    ggml_tensor * new_pool_rep  = nullptr; // I64 [n_new]          cell to write each new pooled key into
    ggml_tensor * new_pool_pos  = nullptr; // I32 [4*n_new]        M-RoPE position of each new block's first member
    ggml_tensor * all_ids       = nullptr; // I32 [n_top_pool, n_tokens] 0..n_top_pool-1, see all_pools
    ggml_tensor * pool_cells_seq = nullptr; // I32 [n_pool_seq, n_runs] [qsa-bd] each run's pools, see block_diag
    ggml_tensor * pool_lead      = nullptr; // I32 [n_tokens]           where the token's run's pools start in the list
    std::vector<std::pair<uint32_t, uint32_t>> runs; // [qsa-bd] first token and token count of each run
    bool cache_only = false;

    const llama_memory_hybrid_idx_context * mctx;
    const uint32_t kpool;
    uint32_t top_k = 0; // hparams.indexer_top_k
    uint32_t n_new = 0; // padded to a stable bound, never below 1
    uint32_t n_sel = 0;
    uint32_t n_kv  = 0;
    uint32_t n_group = 0; // see sel_group

    // LLAMA_QSA_SEL_CHUNK: pool_mask copied once by a compute node, so the chunks' row views live where the indexer
    // runs. A view of the input itself is placed with the input on the CPU and each chunk becomes a split of its own
    ggml_tensor * pool_mask_dev = nullptr;
};

llama_model_qwen4exp::llm_graph_input_kpool * llama_model_qwen4exp::graph::build_inp_kpool(const llama_memory_hybrid_idx_context * mctx_hyb,
        bool cache_only) {
    const auto * mctx_idx = mctx_hyb->get_idx();
    GGML_ASSERT(mctx_idx != nullptr);

    const uint32_t kpool  = hparams.indexer_kpool;
    const uint32_t n_pool = mctx_hyb->get_n_kpool();

    auto inp = std::make_unique<llm_graph_input_kpool>(mctx_hyb, kpool);
    inp->top_k = hparams.indexer_top_k;
    inp->n_group = llm_graph_input_kpool::sel_group(cparams, ubatch);
    inp->cache_only = cache_only;

    const bool bd = !cache_only && llm_graph_input_kpool::block_diag(inp->n_group,
            llm_graph_input_kpool::all_pools(n_pool, kpool, hparams.indexer_top_k));
    const uint32_t n_pool_mask = bd ? mctx_hyb->get_n_kpool_seq() : n_pool;

    inp->k_idxs     = mctx_idx->build_input_k_idxs(ctx0, ubatch);
    inp->pool_cells = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_pool);
    inp->pool_idxs  = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, n_pool);
    inp->tail_idxs  = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool - 1, n_tokens);
    if (bd) {
        for (const auto & r : mctx_hyb->get_kpool_runs()) {
            inp->runs.push_back({ r.t0, r.nt });
        }
        if (inp->runs.empty()) {
            inp->runs.push_back({ 0, (uint32_t) n_tokens }); // the reserve
        }
        static std::atomic<bool> said{false};
        if (!said.exchange(true)) {
            fprintf(stderr, "[qsa-bd] block-diagonal indexer: %u pools per sequence of %u in the list\n", n_pool_mask, n_pool);
        }
        inp->pool_cells_seq = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_pool_mask, (int64_t) inp->runs.size());
        inp->pool_lead      = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
        ggml_set_input(inp->pool_cells_seq);
        ggml_set_input(inp->pool_lead);
        ggml_build_forward_expand(gf, inp->pool_cells_seq);
        ggml_build_forward_expand(gf, inp->pool_lead);
        // the mask is read one chunk of rows at a time (see bd_chunk): one host nv input [1, rows] per run chunk
        const int64_t chunk = llm_graph_input_kpool::bd_chunk() > 0 ? llm_graph_input_kpool::bd_chunk() : (int64_t) n_tokens;
        for (const auto & [t0, nt] : inp->runs) {
            for (uint32_t r = 0; r < nt; r += (uint32_t) chunk) {
                const uint32_t rows = std::min<uint32_t>((uint32_t) chunk, nt - r);
                ggml_tensor * nc = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, 1, (int64_t) rows);
                ggml_set_input(nc);
                ggml_set_name(nc, "kpool_pool_nv");
                inp->nv_chunks.push_back(nc);
            }
        }
        GGML_ASSERT(!inp->nv_chunks.empty());
        inp->pool_mask = inp->nv_chunks.front();
    } else {
        const bool bits = llama_mask_bits_enabled() && !hparams.use_alibi;
        inp->pool_mask = bits ? ggml_new_tensor_mask_2d(ctx0, n_pool_mask, n_tokens)
                              : ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_pool_mask, n_tokens);
        ggml_set_input(inp->pool_mask);
    }
    ggml_set_input(inp->pool_cells);
    ggml_set_input(inp->pool_idxs);
    ggml_set_input(inp->tail_idxs);

    // set_input fills them all, so keep them allocated even when no op reads them; a graph that only writes the
    // cache leaves them out, unallocated, which set_input_kpool reads as "no selection inputs"
    if (!cache_only) {
        ggml_build_forward_expand(gf, inp->pool_cells);
        ggml_build_forward_expand(gf, inp->pool_idxs);
        if (inp->nv_chunks.empty()) {
            ggml_build_forward_expand(gf, inp->pool_mask);
        } else {
            for (ggml_tensor * nc : inp->nv_chunks) {
                ggml_build_forward_expand(gf, nc);
            }
        }
        ggml_build_forward_expand(gf, inp->tail_idxs);
    }

    inp->n_kv  = mctx_idx->get_n_kv();
    inp->n_new = mctx_hyb->get_n_kpool_new();
    // the top blocks plus the tail
    inp->n_sel = kpool*std::min<uint32_t>(n_pool, hparams.indexer_top_k / kpool) + kpool - 1;

    if (!cache_only && llm_graph_input_kpool::all_pools(n_pool, kpool, hparams.indexer_top_k)) {
        inp->all_ids = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, std::min<uint32_t>(n_pool, hparams.indexer_top_k / kpool), n_tokens);
        ggml_set_input(inp->all_ids);
        ggml_build_forward_expand(gf, inp->all_ids);
        static std::atomic<bool> said{false};
        if (!said.exchange(true)) {
            fprintf(stderr, "[qsa-all-pools] %u pools fit in the indexer's top-k, the indexer is skipped\n", n_pool);
        }
    }

    inp->new_pool_idxs = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, inp->n_new);
    ggml_set_input(inp->new_pool_idxs);
    // one view for all layers: each view of a host input is a separate upload
    inp->new_pool_flat = ggml_reshape_1d(ctx0, inp->new_pool_idxs, kpool*inp->n_new);
    // one scatter row per new pool, each a distinct rep row (see kpool_build_state)
    inp->new_pool_rep = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, inp->n_new);
    ggml_set_input(inp->new_pool_rep);
    inp->new_pool_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4*inp->n_new);
    ggml_set_input(inp->new_pool_pos);

    return (llm_graph_input_kpool *) res->add_input(std::move(inp));
}

// same inputs without memory: one block per kpool tokens, new_pool_pos holds the position of each block
llama_model_qwen4exp::llm_graph_input_kpool * llama_model_qwen4exp::graph::build_inp_kpool_no_mem() {
    const uint32_t kpool  = hparams.indexer_kpool;
    const uint32_t n_pool = std::max<uint32_t>(n_tokens / kpool, 1);

    auto inp = std::make_unique<llm_graph_input_kpool>(nullptr, kpool);

    inp->pool_idxs    = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, n_pool);
    inp->pool_mask    = llama_mask_bits_enabled() && !hparams.use_alibi ? ggml_new_tensor_mask_2d(ctx0, n_pool, n_tokens)
                                                  : ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_pool, n_tokens);
    inp->tail_idxs    = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool - 1, n_tokens);
    inp->new_pool_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4*n_pool);
    for (ggml_tensor * t : { inp->pool_idxs, inp->pool_mask, inp->tail_idxs, inp->new_pool_pos }) {
        ggml_set_input(t);
        ggml_build_forward_expand(gf, t);
    }

    // padded as build_attn_inp_no_cache() does, the padded cells are never selected
    inp->n_kv  = GGML_PAD(n_tokens, 256);
    inp->n_sel = kpool*std::min<uint32_t>(n_pool, hparams.indexer_top_k / kpool) + kpool - 1;

    return (llm_graph_input_kpool *) res->add_input(std::move(inp));
}

// the cells that ggml_top_k_mask keeps, as one list per group of n_group rows for ggml_flash_attn_ext_rows
// internal op "ggml_internal_top_k_rows", see ggml_compute_forward_top_k_rows in ggml-cpu/ops.cpp
//
// top_k, score, blocks, extra: as in ggml_top_k_mask
// type I32: [n_res, ceil(ne1/n_group), ne2, ne3] the cells of the picks that are live in any row of the group, in pick
//           order, then the extra cells of each row of the group, then padding. dead picks, cells out of [0, n_kv)
//           and the padding are -1
// F16, F32: [n_res, ceil(ne1/n_group)*n_group, ne2, ne3] the mask of each row over its group's list: 0 where the entry
//           is a cell of a live pick of the row or one of its own extra cells, else -inf. the rows past ne1 that
//           complete the last group are -inf
// a cell that is listed twice is attended twice, the picks and the extra cells of a row must not overlap
static ggml_tensor * qsa_top_k_rows(
        ggml_context * ctx,
         ggml_tensor * top_k,
         ggml_tensor * score,
         ggml_tensor * blocks,
         ggml_tensor * extra,
             int64_t   n_kv,
             int64_t   n_res,
             int64_t   n_group,
           ggml_type   type) {
    GGML_ASSERT(type == GGML_TYPE_I32 || type == GGML_TYPE_F16 || type == GGML_TYPE_F32 || type == GGML_TYPE_MASK_BIT);
    GGML_ASSERT(top_k->type == GGML_TYPE_I32 && score->type == GGML_TYPE_F32);
    GGML_ASSERT(blocks->type == GGML_TYPE_I32 && extra->type == GGML_TYPE_I32);
    GGML_ASSERT(score->ne[1] == top_k->ne[1] && score->ne[2] == top_k->ne[2] && score->ne[3] == top_k->ne[3]);
    GGML_ASSERT(extra->ne[1] == top_k->ne[1] && extra->ne[2] == top_k->ne[2] && extra->ne[3] == top_k->ne[3]);
    GGML_ASSERT(blocks->ne[1] == score->ne[0] && blocks->ne[2] == 1 && blocks->ne[3] == 1);
    GGML_ASSERT(n_kv > 0 && n_kv <= INT32_MAX);
    // a group marks its rows in the bits of one 32-bit word per pick
    GGML_ASSERT(n_group >= 1 && n_group <= 32);
    GGML_ASSERT(n_res >= std::min(blocks->ne[1], n_group*top_k->ne[0])*blocks->ne[0] + n_group*extra->ne[0]);

    const int64_t n_grp1 = (top_k->ne[1] + n_group - 1)/n_group;
    const int64_t ne1    = type == GGML_TYPE_I32 ? n_grp1 : n_grp1*n_group;
    const int64_t ne0    = type == GGML_TYPE_MASK_BIT ? GGML_PAD(n_res, 32) : n_res;

    ggml_tensor * args[] = { top_k, score, blocks, extra };
    ggml_tensor * res = ggml_custom_4d(ctx, type, ne0, ne1, top_k->ne[2], top_k->ne[3], args, 4,
            nullptr, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_top_k_rows"));
    if (type == GGML_TYPE_MASK_BIT) {
        ggml_mask_set_n_kv(res, n_res);
    }
    const int32_t params[2] = { (int32_t) n_kv, (int32_t) n_group };
    memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], params, sizeof(params));

    return res;
}

// LLAMA_QSA_SEL_CHUNK: rows per indexer pass of a prompt graph, 0 (default) scores the whole ubatch at once. The
// score is [n_pool, rows] f32, 256 KiB a row at full depth: the largest tensor of a big ubatch.
static int64_t qsa_sel_chunk() {
    static const int64_t rows = [] {
        const char * e = getenv("LLAMA_QSA_SEL_CHUNK");
        const int v = e != nullptr ? atoi(e) : 0;
        return (int64_t) (v > 0 ? GGML_PAD(v, 64) : 0);
    }();
    return rows;
}

// ggml_top_k of the indexer score, one chunk of query rows at a time, so only one chunk's score is live.
// A pick whose score is -inf (an invisible block) comes back as -1, which ggml_internal_top_k_rows skips,
// so the lists need no score afterwards. Picks are exact small integers, so the f32 round trip keeps them.
static ggml_tensor * qsa_top_k_chunked(
        ggml_context * ctx,
         ggml_tensor * q,          // [idx_dim, n_idx_h, n_tokens]
         ggml_tensor * pooled,     // [idx_dim, 1, n_pool]
         ggml_tensor * weights,    // [n_idx_h, n_tokens]
         ggml_tensor * pool_mask,  // F16 [n_pool, n_tokens]
             int64_t   n_top,
             int64_t   chunk,
                 int   il) {
    const int64_t n_tokens = q->ne[2];
    const int64_t n_pool   = pooled->ne[2];

    std::vector<ggml_tensor *> parts;
    for (int64_t t0 = 0; t0 < n_tokens; t0 += chunk) {
        const int64_t nt = std::min(chunk, n_tokens - t0);

        ggml_tensor * q_c = ggml_view_3d(ctx, q, q->ne[0], q->ne[1], nt, q->nb[1], q->nb[2], t0*q->nb[2]);
        ggml_tensor * w_c = ggml_view_2d(ctx, weights, weights->ne[0], nt, weights->nb[1], t0*weights->nb[1]);
        ggml_tensor * m_c = ggml_view_2d(ctx, pool_mask, pool_mask->ne[0], nt, pool_mask->nb[1], t0*pool_mask->nb[1]);

        ggml_tensor * score = ggml_lightning_indexer(ctx, q_c, pooled, w_c, m_c); // [n_pool, nt]
        ggml_format_name(score, "indexer_score-%d", il);
        ggml_tensor * top_k = ggml_top_k(ctx, score, n_top); // [n_top, nt]
        ggml_format_name(top_k, "indexer_top_k-%d", il);

        // live = 1 for a visible pick (a rectified sum >= 0), 0 for -inf; pick = (p + 1)*live - 1
        ggml_tensor * top_score = ggml_get_rows(ctx, ggml_reshape_3d(ctx, score, 1, n_pool, nt), top_k); // [1, n_top, nt]
        ggml_tensor * live = ggml_clamp(ctx, ggml_scale_bias(ctx, ggml_reshape_2d(ctx, top_score, n_top, nt), 1.0f, 1.0f), 0.0f, 1.0f);
        ggml_tensor * pick = ggml_scale_bias(ctx, ggml_cast(ctx, top_k, GGML_TYPE_F32), 1.0f, 1.0f);
        pick = ggml_scale_bias(ctx, ggml_mul(ctx, pick, live), 1.0f, -1.0f);
        pick = ggml_cast(ctx, pick, GGML_TYPE_I32);
        ggml_format_name(pick, "indexer_top_k_live-%d", il);
        parts.push_back(pick);
    }

    // pairwise, so each pick is copied log2(chunks) times rather than once per later chunk
    while (parts.size() > 1) {
        std::vector<ggml_tensor *> next;
        for (size_t i = 0; i + 1 < parts.size(); i += 2) {
            next.push_back(ggml_concat(ctx, parts[i], parts[i + 1], 1));
        }
        if (parts.size() % 2 != 0) {
            next.push_back(parts.back());
        }
        parts = std::move(next);
    }
    ggml_format_name(parts[0], "indexer_top_k-%d", il);
    return parts[0];
}

// [qsa-bd] ggml_top_k of one run's score [n_seq, nt] as if each row were the whole pool list of n_pool, with the run's
// pools at the row's lead (I32 [nt]) and -inf everywhere else, so the picks are the dense score's, ties included.
// Picks are pool-list indices, -1 for a -inf pick. Internal op "ggml_internal_top_k_lead", see ggml-cpu/ops.cpp
static ggml_tensor * qsa_top_k_lead(ggml_context * ctx, ggml_tensor * score, ggml_tensor * lead, int64_t n_top, int64_t n_pool) {
    GGML_ASSERT(score->type == GGML_TYPE_F32 && lead->type == GGML_TYPE_I32 && lead->ne[0] == score->ne[1]);
    GGML_ASSERT(score->ne[2] == 1 && score->ne[3] == 1 && n_top <= n_pool && n_pool <= INT32_MAX);

    ggml_tensor * args[] = { score, lead };
    ggml_tensor * res = ggml_custom_4d(ctx, GGML_TYPE_I32, n_top, score->ne[1], 1, 1, args, 2,
            nullptr, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_top_k_lead"));
    const int32_t params[1] = { (int32_t) n_pool };
    memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], params, sizeof(params));

    return res;
}

// [qsa-bd] the picks of each run of one sequence's tokens, scored against that sequence's pools only: the score of a
// prompt is n_tokens x n_seq instead of n_tokens x the pools of every sequence in the ubatch, in chunks of bd_chunk
// rows so only one chunk's score is live (see bd_chunk)
static ggml_tensor * qsa_top_k_block_diag(
        ggml_context * ctx,
         ggml_tensor * q,          // [idx_dim, n_idx_h, n_tokens]
         const std::vector<ggml_tensor *> & pooled, // per run [idx_dim, 1, n_seq]
         ggml_tensor * weights,    // [n_idx_h, n_tokens]
         const std::vector<ggml_tensor *> & nv_chunks, // per run chunk I32 [1, rows] visible-key counts, in token order
         ggml_tensor * pool_lead,  // I32 [n_tokens]
         const std::vector<std::pair<uint32_t, uint32_t>> & runs,
             int64_t   n_top,
             int64_t   n_pool,
                 int   il) {
    std::vector<ggml_tensor *> parts;
    size_t   ic = 0;
    uint32_t t  = 0; // first token of the chunk at ic
    for (size_t r = 0; r < runs.size(); ++r) {
        const uint32_t t0 = runs[r].first;
        const uint32_t t1 = t0 + runs[r].second;
        GGML_ASSERT(t0 == t);

        while (t < t1) {
            GGML_ASSERT(ic < nv_chunks.size());
            const int64_t nt = nv_chunks[ic]->ne[1];
            GGML_ASSERT(t + nt <= t1);

            ggml_tensor * q_c = ggml_view_3d(ctx, q, q->ne[0], q->ne[1], nt, q->nb[1], q->nb[2], (size_t) t*q->nb[2]);
            ggml_tensor * w_c = ggml_view_2d(ctx, weights, weights->ne[0], nt, weights->nb[1], (size_t) t*weights->nb[1]);
            ggml_tensor * l_c = ggml_view_1d(ctx, pool_lead, nt, (size_t) t*pool_lead->nb[0]);

            ggml_tensor * score = ggml_lightning_indexer(ctx, q_c, pooled[r], w_c, nv_chunks[ic]); // [n_seq, nt]
            ggml_format_name(score, "indexer_score-%d", il);
            ggml_tensor * pick = qsa_top_k_lead(ctx, score, l_c, n_top, n_pool); // [n_top, nt]
            ggml_format_name(pick, "indexer_top_k_live-%d", il);
            parts.push_back(pick);

            t += (uint32_t) nt;
            ++ic;
        }
    }
    GGML_ASSERT(ic == nv_chunks.size() && t == (uint32_t) q->ne[2]);

    while (parts.size() > 1) {
        std::vector<ggml_tensor *> next;
        for (size_t i = 0; i + 1 < parts.size(); i += 2) {
            next.push_back(ggml_concat(ctx, parts[i], parts[i + 1], 1));
        }
        if (parts.size() % 2 != 0) {
            next.push_back(parts.back());
        }
        parts = std::move(next);
    }
    ggml_format_name(parts[0], "indexer_top_k-%d", il);
    return parts[0];
}

// QSA attends to the top blocks of compress_ratio cells plus the incomplete tail, like the glm5-next k-pool indexer
// a block is scored by one pooled key: the mean of its raw indexer keys, normed and rotated to its first member
// returns the selection mask over the n_kv cells, or with row lists (inp_kpool->n_group > 0) the mask of each row
// over its group's list, and sets *sel_rows to the lists
ggml_tensor * llama_model_qwen4exp::graph::build_qsa_sel(
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *                 inp_kpool,
        ggml_tensor *                           cur,
        ggml_tensor *                           inp_pos,
        ggml_tensor **                          sel_rows,
        int                                     il) {
    const int64_t idx_dim = hparams.indexer_head_size;
    const int64_t n_pool  = inp_kpool->pool_cells->ne[0];

    build_qsa_kstore(mctx_hyb, inp_kpool, cur, il);

    if (inp_kpool->all_ids != nullptr) {
        return build_qsa_mask(inp_kpool, nullptr, cur, inp_pos, sel_rows, il);
    }

    // gather all n_pool pooled keys by cell: the fresh ones build_qsa_kstore just wrote, the older ones from the
    // rows earlier ubatches wrote
    auto kpool_cache = mctx_hyb->get_kpool_access(ctx0, il, idx_dim);

    // [qsa-bd] each run gathers its own sequence's pools
    if (inp_kpool->pool_cells_seq != nullptr) {
        const int64_t n_pool_seq = inp_kpool->pool_cells_seq->ne[0];
        std::vector<ggml_tensor *> pooled_runs;
        for (size_t r = 0; r < inp_kpool->runs.size(); ++r) {
            ggml_tensor * cells = ggml_view_1d(ctx0, inp_kpool->pool_cells_seq, n_pool_seq, r*inp_kpool->pool_cells_seq->nb[1]);
            pooled_runs.push_back(ggml_reshape_3d(ctx0, kpool_cache.gather_pooled(cells), idx_dim, 1, n_pool_seq));
        }
        return build_qsa_mask(inp_kpool, nullptr, cur, inp_pos, sel_rows, il, &pooled_runs);
    }

    ggml_tensor * pooled = kpool_cache.gather_pooled(inp_kpool->pool_cells);
    pooled = ggml_reshape_3d(ctx0, pooled, idx_dim, 1, n_pool);
    cb(pooled, "indexer_k", il);

    return build_qsa_mask(inp_kpool, pooled, cur, inp_pos, sel_rows, il);
}

// the indexer half that writes the cache: raw keys of the ubatch, then the pooled keys of the blocks it completes
void llama_model_qwen4exp::graph::build_qsa_kstore(
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *                 inp_kpool,
        ggml_tensor *                           cur,
        int                                     il) {
    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();

    const int64_t idx_dim = hparams.indexer_head_size;
    const int64_t kpool   = inp_kpool->kpool;
    const int64_t n_new   = inp_kpool->n_new;

    GGML_ASSERT(hparams.dsv4_compress_ratios[il] == kpool);

    // cache rows store raw key | pooled key: pooling precedes norm and rotation, so the raw key gets neither
    ggml_tensor * k_raw = build_lora_mm(model.layers[il].index_k_proj, cur);
    cb(k_raw, "indexer_k_raw", il);

    ggml_tensor * pzero  = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, idx_dim, n_tokens), 0.0f);
    ggml_tensor * packed = ggml_reshape_3d(ctx0, ggml_concat(ctx0, k_raw, pzero, 0), 2*idx_dim, 1, n_tokens);
    ggml_build_forward_expand(gf, mctx_idx->cpy_k(ctx0, packed, inp_kpool->k_idxs, il));

    // the raw keys and the persistent pooled slots, see llama_memory_hybrid_idx::mem_idx_stale
    auto kpool_cache = mctx_hyb->get_kpool_access(ctx0, il, idx_dim);

    // pool only the blocks this ubatch completes or regroups
    ggml_tensor * rows = kpool_cache.gather_key_gate(inp_kpool->new_pool_flat);
    // named so the size dump prices the reserve's new-pool list apart from the rest of the graph
    ggml_set_name(rows, "indexer_pool_k_rows");
    rows = ggml_reshape_3d(ctx0, rows, idx_dim, kpool, n_new);

    // mean over the members; kpool is small, so summing slices beats a transpose plus sum_rows
    ggml_tensor * pooled_new = nullptr;
    for (int64_t i = 0; i < kpool; ++i) {
        ggml_tensor * slice = ggml_view_2d(ctx0, rows, idx_dim, n_new, rows->nb[2], i*rows->nb[1]);
        pooled_new = pooled_new ? ggml_add(ctx0, pooled_new, slice) : ggml_cont(ctx0, slice);
    }
    pooled_new = ggml_scale(ctx0, pooled_new, 1.0f/(float) kpool);
    pooled_new = build_norm(pooled_new, model.layers[il].index_k_norm, nullptr, LLM_NORM_RMS, il);

    pooled_new = ggml_reshape_3d(ctx0, pooled_new, idx_dim, 1, n_new);
    pooled_new = build_rope(pooled_new, inp_kpool->new_pool_pos, il);
    pooled_new = ggml_reshape_2d(ctx0, pooled_new, idx_dim, n_new);
    cb(pooled_new, "indexer_pool_k_new", il);

    // scatter the fresh pooled keys into their rep rows
    ggml_build_forward_expand(gf, kpool_cache.scatter_pooled(pooled_new, inp_kpool->new_pool_rep));
}

// same as build_qsa_sel, without memory: the ubatch holds the whole sequence
ggml_tensor * llama_model_qwen4exp::graph::build_qsa_sel_no_mem(
        llm_graph_input_kpool * inp_kpool,
        ggml_tensor *           cur,
        ggml_tensor *           inp_pos,
        int                     il) {
    const int64_t idx_dim = hparams.indexer_head_size;
    const int64_t kpool   = inp_kpool->kpool;
    const int64_t n_pool  = inp_kpool->pool_mask->type == GGML_TYPE_MASK_BIT ? ggml_mask_n_kv(inp_kpool->pool_mask)
                                                                          : inp_kpool->pool_mask->ne[0];

    GGML_ASSERT(hparams.dsv4_compress_ratios[il] == kpool);

    // zero rows up to the n_kv sentinel of the padded blocks
    ggml_tensor * k_raw = build_lora_mm(model.layers[il].index_k_proj, cur);
    k_raw = ggml_pad(ctx0, k_raw, 0, inp_kpool->n_kv + 1 - n_tokens, 0, 0);
    cb(k_raw, "indexer_k_raw", il);

    ggml_tensor * rows = ggml_get_rows(ctx0, k_raw, ggml_reshape_1d(ctx0, inp_kpool->pool_idxs, kpool*n_pool));
    rows = ggml_reshape_3d(ctx0, rows, idx_dim, kpool, n_pool);

    ggml_tensor * pooled = nullptr;
    for (int64_t i = 0; i < kpool; ++i) {
        ggml_tensor * slice = ggml_view_2d(ctx0, rows, idx_dim, n_pool, rows->nb[2], i*rows->nb[1]);
        pooled = pooled ? ggml_add(ctx0, pooled, slice) : ggml_cont(ctx0, slice);
    }
    pooled = ggml_scale(ctx0, pooled, 1.0f/(float) kpool);
    pooled = build_norm(pooled, model.layers[il].index_k_norm, nullptr, LLM_NORM_RMS, il);

    pooled = ggml_reshape_3d(ctx0, pooled, idx_dim, 1, n_pool);
    pooled = build_rope(pooled, inp_kpool->new_pool_pos, il);
    cb(pooled, "indexer_k", il);

    // n_group is 0 without memory, so there are no row lists
    return build_qsa_mask(inp_kpool, pooled, cur, inp_pos, nullptr, il);
}

// score the pooled keys [idx_dim, 1, n_pool], keep the top blocks and the tail
ggml_tensor * llama_model_qwen4exp::graph::build_qsa_mask(
        llm_graph_input_kpool * inp_kpool,
        ggml_tensor *           pooled,
        ggml_tensor *           cur,
        ggml_tensor *           inp_pos,
        ggml_tensor **          sel_rows,
        int                     il,
        const std::vector<ggml_tensor *> * pooled_runs) {
    const int64_t idx_dim = hparams.indexer_head_size;
    const int64_t n_idx_h = hparams.indexer_n_head;
    const int64_t kpool   = inp_kpool->kpool;
    const int64_t n_pool  = pooled_runs != nullptr ? inp_kpool->pool_cells->ne[0] :
                            pooled != nullptr ? pooled->ne[2] :
                            inp_kpool->pool_mask->type == GGML_TYPE_MASK_BIT ? ggml_mask_n_kv(inp_kpool->pool_mask) : inp_kpool->pool_mask->ne[0];

    const int64_t n_top_pool = std::min<int64_t>(n_pool, hparams.indexer_top_k / kpool);

    ggml_tensor * score = nullptr;
    ggml_tensor * top_k = nullptr;
    // [qsa-all-pools] every pool is picked: the visibility mask stands in for the score (0 visible, -inf not),
    // which is what the liveness checks below read from a rectified indexer score
    if (pooled == nullptr && pooled_runs == nullptr) {
        GGML_ASSERT(inp_kpool->all_ids != nullptr && inp_kpool->all_ids->ne[0] == n_top_pool);
        score = ggml_cast(ctx0, inp_kpool->pool_mask, GGML_TYPE_F32); // [n_pool, n_tokens]
        cb(score, "indexer_score", il);
        top_k = inp_kpool->all_ids;
    } else {

        ggml_tensor * q = build_lora_mm(model.layers[il].index_q_proj, cur);
        q = ggml_reshape_3d(ctx0, q, idx_dim, n_idx_h, n_tokens);
        q = build_norm(q, model.layers[il].index_q_norm, nullptr, LLM_NORM_RMS, il);
        q = build_rope(q, inp_pos, il);
        cb(q, "indexer_q", il);

        // the reference sums the rectified head scores unweighted, scaled by 1/sqrt(head_dim),
        // which is the lightning indexer with every head weight set to that scale
        ggml_tensor * weights = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_idx_h, n_tokens), 1.0f/sqrtf((float) idx_dim));
        // GGML_HIP_INDEXER_GATHER(_F16): the query and the weights go into the graph first, so the pooled-key gather is
        // the last node before the indexer and the backend can fuse the two
        static const bool gather_last = [] {
            for (const char * name : { "GGML_HIP_INDEXER_GATHER", "GGML_HIP_INDEXER_GATHER_F16" }) {
                const char * e = getenv(name);
                if (e != nullptr && atoi(e) != 0) {
                    return true;
                }
            }
            return false;
        }();
        if (gather_last) {
            ggml_build_forward_expand(gf, q);
            ggml_build_forward_expand(gf, weights);
        }

        if (pooled_runs != nullptr) {
            GGML_ASSERT(inp_kpool->n_group > 1 && pooled_runs->size() == inp_kpool->runs.size());
            top_k = qsa_top_k_block_diag(ctx0, q, *pooled_runs, weights, inp_kpool->nv_chunks, inp_kpool->pool_lead,
                    inp_kpool->runs, n_top_pool, n_pool, il);
            // dead picks are -1 already, as in the chunked path
            ggml_tensor * zero = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_pool), 0.0f);
            score = ggml_view_2d(ctx0, zero, n_pool, n_tokens, 0, 0);
        } else if (qsa_sel_chunk() > 0 && inp_kpool->n_group > 1 && n_tokens > qsa_sel_chunk() && !gather_last) {
            if (inp_kpool->pool_mask_dev == nullptr) {
                inp_kpool->pool_mask_dev = ggml_is_mask_bits(inp_kpool->pool_mask->type)
                    ? inp_kpool->pool_mask : ggml_cont(ctx0, inp_kpool->pool_mask);
                ggml_format_name(inp_kpool->pool_mask_dev, "pool_mask_dev");
            }
            top_k = qsa_top_k_chunked(ctx0, q, pooled, weights, inp_kpool->pool_mask_dev, n_top_pool, qsa_sel_chunk(), il);
            // the dead picks are -1 in top_k already: every pick the zero score leaves is live
            ggml_tensor * zero = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_pool), 0.0f);
            score = ggml_view_2d(ctx0, zero, n_pool, n_tokens, 0, 0); // one row for every token
        } else {
            score = ggml_lightning_indexer(ctx0, q, pooled, weights, inp_kpool->pool_mask); // [n_pool, n_tokens]
            cb(score, "indexer_score", il);

            top_k = ggml_top_k(ctx0, score, n_top_pool); // [n_top_pool, n_tokens], unordered
            cb(top_k, "indexer_top_k", il);
        }
    }

    // flash attention requires an f16 mask (bit-packed when enabled, on the paths that produce it directly)
    const bool use_bits = llama_mask_bits_enabled() && !hparams.use_alibi &&
        (inp_kpool->n_group > 0 || cparams.fused_top_k_mask);
    const ggml_type type_mask = use_bits ? GGML_TYPE_MASK_BIT : cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

    // keep the cells of the live picked pools and the tail, -inf elsewhere
    // all retained cells are in the token's sequence, so the kq_mask is not needed
    if (inp_kpool->n_group > 0) {
        GGML_ASSERT(sel_rows != nullptr);
        GGML_ASSERT(kpool*n_top_pool + inp_kpool->tail_idxs->ne[0] == inp_kpool->n_sel);

        const int64_t n_group = inp_kpool->n_group;
        const int64_t n_res   = llm_graph_input_kpool::n_sel_rows(inp_kpool->n_sel, n_group);

        *sel_rows = qsa_top_k_rows(ctx0, top_k, score, inp_kpool->pool_idxs, inp_kpool->tail_idxs,
                inp_kpool->n_kv, n_res, n_group, GGML_TYPE_I32); // [n_res, n_groups]
        cb(*sel_rows, "indexer_sel_rows", il);

        ggml_tensor * sel = qsa_top_k_rows(ctx0, top_k, score, inp_kpool->pool_idxs, inp_kpool->tail_idxs,
                inp_kpool->n_kv, n_res, n_group, type_mask); // [n_res, n_groups*n_group]
        cb(sel, "indexer_sel", il);

        // probed with the row-list attention: a backend without the op keeps the mask path
        res->add_fused_node({LLM_FUSED_OP_FLASH_ATTN_KV_ROWS, *sel_rows, il});
        res->add_fused_node({LLM_FUSED_OP_FLASH_ATTN_KV_ROWS, sel,       il});

        return sel;
    }

    if (cparams.fused_top_k_mask) {
        GGML_ASSERT(kpool*n_top_pool + inp_kpool->tail_idxs->ne[0] == inp_kpool->n_sel);

        ggml_tensor * keep = ggml_fill(ctx0,
                type_mask == GGML_TYPE_MASK_BIT ? ggml_new_tensor_mask_1d(ctx0, inp_kpool->n_kv)
                                                : ggml_new_tensor_1d(ctx0, type_mask, inp_kpool->n_kv), 0.0f);
        ggml_tensor * sel  = ggml_top_k_mask(ctx0, keep, top_k, score, inp_kpool->pool_idxs, inp_kpool->tail_idxs); // [n_kv, n_tokens]
        res->add_fused_node({LLM_FUSED_OP_TOP_K_MASK, sel, il});
        cb(sel, "indexer_sel", il);

        return sel;
    }

    // the top blocks, then the incomplete tail with n_kv for missing cells
    ggml_tensor * sel_idx = ggml_get_rows(ctx0, inp_kpool->pool_idxs,
            ggml_reshape_1d(ctx0, top_k, n_top_pool*n_tokens)); // [kpool, n_top_pool*n_tokens]
    sel_idx = ggml_reshape_2d(ctx0, sel_idx, kpool*n_top_pool, n_tokens);
    sel_idx = ggml_concat(ctx0, sel_idx, inp_kpool->tail_idxs, 0);
    const int64_t n_sel = sel_idx->ne[0];
    GGML_ASSERT(n_sel == inp_kpool->n_sel);

    ggml_build_forward_expand(gf, sel_idx);

    // TODO: figure out to reduce the large copmute buffer that this creates

    // scatter zeros for the selected cells into an all -inf row, each dead slot into its own dump row n_kv + slot
    // seeding from sel_idx ties the scatter storage lifetime to this layer
    const int64_t n_kv = inp_kpool->n_kv;

    ggml_tensor * mask_all = ggml_new_tensor_4d(ctx0, type_mask, n_kv + n_sel, 1, 1, 1);
    mask_all = ggml_fill(ctx0, mask_all, -INFINITY);
    mask_all = ggml_repeat_4d(ctx0, mask_all, n_kv + n_sel, n_tokens, 1, 1);
    mask_all = ggml_reshape_3d(ctx0, mask_all, 1, n_kv + n_sel, n_tokens);

    ggml_tensor * zeros = ggml_new_tensor_4d(ctx0, type_mask, n_sel, 1, 1, 1);
    zeros = ggml_fill(ctx0, zeros, 0.0f);
    zeros = ggml_repeat_4d(ctx0, zeros, n_sel, n_tokens, 1, 1);
    zeros = ggml_reshape_3d(ctx0, zeros, 1, n_sel, n_tokens);

    // live slots address disjoint cells, but padded pools and missing tail cells share the n_kv sentinel, and
    // top_k fills a short selection with invisible pools that can overlap the tail, so the scatter would write
    // some cells from several threads: map every dead slot to its own dump row, idx = dump + live*(idx - dump)
    // a picked pool is live when visible: a visible score is a rectified sum >= 0, an invisible one is -inf
    ggml_tensor * top_score = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, score, 1, n_pool, n_tokens), top_k); // [1, n_top_pool, n_tokens]
    ggml_tensor * live_pool = ggml_clamp(ctx0, ggml_scale_bias(ctx0, top_score, 1.0f, 1.0f), 0.0f, 1.0f);
    live_pool = ggml_reshape_2d(ctx0, ggml_repeat_4d(ctx0, live_pool, kpool, n_top_pool, n_tokens, 1), kpool*n_top_pool, n_tokens);
    // a tail cell is live unless it is the n_kv sentinel
    ggml_tensor * live_tail = ggml_cast(ctx0, inp_kpool->tail_idxs, GGML_TYPE_F32);
    live_tail = ggml_clamp(ctx0, ggml_scale_bias(ctx0, live_tail, -1.0f, (float) n_kv), 0.0f, 1.0f);
    ggml_tensor * live = ggml_concat(ctx0, live_pool, live_tail, 0); // [n_sel, n_tokens]

    // dump rows n_kv + slot as a cumulative sum: the meta backend cannot split an arange, which has no source
    ggml_tensor * dump  = ggml_scale_bias(ctx0, ggml_cumsum(ctx0, ggml_fill(ctx0, live, 1.0f)), 1.0f, (float) (n_kv - 1));
    ggml_tensor * idx_f = ggml_cast(ctx0, sel_idx, GGML_TYPE_F32);
    idx_f   = ggml_add(ctx0, ggml_mul(ctx0, ggml_sub(ctx0, idx_f, dump), live), dump);
    sel_idx = ggml_cast(ctx0, idx_f, GGML_TYPE_I32);

    ggml_tensor * sel = ggml_set_rows(ctx0, mask_all, zeros, ggml_reshape_3d(ctx0, sel_idx, n_sel, n_tokens, 1));

    sel = ggml_view_2d(ctx0, sel, n_kv, n_tokens, sel->nb[2], 0);
    sel = ggml_cont(ctx0, sel);
    cb(sel, "indexer_sel", il);

    return sel;
}

// Dense GQA self-attention over the cells that the QSA mask keeps.
ggml_tensor * llama_model_qwen4exp::graph::build_attn_qsa(
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             q_cur,
        ggml_tensor *             k_cur,
        ggml_tensor *             v_cur,
        ggml_tensor *             sel,
        ggml_tensor *             sel_rows,
        int64_t                   n_sel,
        float                     kq_scale,
        int                       il) {
    // rotate q/k/v before they reach a quantized cache, as the dense path does. the indexer
    // has already scored with its own query in build_qsa_sel, so the selection is unaffected.
    if (inp->self_k_rot[il]) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, inp->self_k_rot[il]);
        k_cur = llama_mul_mat_hadamard(ctx0, k_cur, inp->self_k_rot[il]);
    }

    if (inp->self_v_rot[il]) {
        v_cur = llama_mul_mat_hadamard(ctx0, v_cur, inp->self_v_rot[il]);
    }

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand k later to enable rope fusion which directly writes into k-v cache
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    // with K/V in a mapped file, finish the selection before cpy_k/cpy_v so store + host gather stay in one CPU split.
    // Otherwise k_cur stays next to cpy_k: nodes between them break the fused rope + K store
    if (sel_rows && !cparams.kv_offload_dir.empty()) {
        ggml_build_forward_expand(gf, sel_rows);
        ggml_build_forward_expand(gf, sel);
    }

    const auto * mctx_cur = inp->mctx;

    // store to KV cache
    {
        const auto & k_idxs = inp->get_k_idxs();
        const auto & v_idxs = inp->get_v_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il));
    }

    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = mctx_cur->get_v(ctx0, il);

    ggml_tensor * cur = nullptr;
    if (sel_rows) {
        // one slice per group of tokens over the group's list of cells, K/V are shared by the slices
        const int64_t n_group  = sel->ne[1]/sel_rows->ne[1];
        const int64_t n_tokens = q->ne[2];
        GGML_ASSERT(k->ne[3] == 1 && sel->ne[1] == n_group*sel_rows->ne[1]);
        sel = ggml_reshape_4d(ctx0, sel, sel->ne[0], n_group, 1, sel_rows->ne[1]);
        cb(sel, "kq_mask_qsa", il);

        // pad the queries to whole groups, the padding rows see no cells and are dropped
        // decode pads by 0 rows: every graph then has the nodes of the reserved prompt graph and reuses its allocation,
        // where a view of q in place of the pad would let q's memory be reused before the attention reads it
        // LLAMA_QSA_PAD_ELIDE=1: a prompt of whole groups attends q itself, the reserved prompt graph has no pad either,
        // so no graph reuses an allocation planned with one. Default off
        static const bool pad_elide = [] {
            const char * e = getenv("LLAMA_QSA_PAD_ELIDE");
            return e != nullptr && atoi(e) != 0;
        }();
        const int64_t n_pad = n_group*sel_rows->ne[1] - n_tokens;
        if (!(pad_elide && n_pad == 0 && n_tokens > 64)) {
            q = ggml_pad(ctx0, q, 0, 0, n_pad, 0);
            cb(q, "q_qsa", il);
        }

        cur = build_attn_mha(q, k, v, sel, sel_rows, nullptr, nullptr, nullptr, nullptr, 0, kq_scale, il);
        cur = ggml_view_2d(ctx0, cur, cur->ne[0], n_tokens, cur->nb[1], 0);
    } else {
        // the selection replaces the kq_mask: split it into the streams of the K view
        const int64_t n_stream = k->ne[3];
        if (ggml_is_mask_bits(sel->type)) {
            GGML_ASSERT(sel->ne[0] >= k->ne[2] && ggml_mask_n_kv(sel) == k->ne[2] && sel->ne[1] % n_stream == 0);
        } else {
            GGML_ASSERT(sel->ne[0] == k->ne[2] && sel->ne[1] % n_stream == 0);
        }
        sel = ggml_reshape_4d(ctx0, sel, sel->ne[0], sel->ne[1]/n_stream, 1, n_stream);
        cb(sel, "kq_mask_qsa", il);

        // GGML_CUDA_QSA_SPARSE_IDS: a decode tile builds its sparse list from the selection's ids, so the
        // rows are never read. Marked only where the tile is one query per list; every other tile writes
        // the rows back before it reads them.
        const char * qsa_ids = getenv("GGML_CUDA_QSA_SPARSE_IDS");
        if (qsa_ids != nullptr && atoi(qsa_ids) != 0 && sel->ne[1] <= 4 &&
                sel->src[0]->op == GGML_OP_TOP_K_MASK) {
            sel->src[0]->flags |= GGML_TENSOR_FLAG_IDS_ONLY;
        }

        cur = build_attn_mha(q, k, v, sel, nullptr, nullptr, nullptr, nullptr, nullptr, n_sel, kq_scale, il);
    }
    cb(cur, "kqv_out", il);

    // the rotation is its own inverse, so undo it on the value side of the output
    if (inp->self_v_rot[il]) {
        cur = llama_mul_mat_hadamard(ctx0, cur, inp->self_v_rot[il]);
    }

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn(
        llm_graph_input_attn_kv * inp,
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *   inp_kpool,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        int                       il) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // indexer reads the same block input as q/k/v; no cache or no ratio means dense
    const bool qsa = inp_kpool != nullptr && hparams.dsv4_compress_ratios[il] > 0;

    ggml_tensor * sel_rows = nullptr;
    ggml_tensor * sel = nullptr;
    if (qsa) {
        sel = mctx_hyb ? build_qsa_sel(mctx_hyb, inp_kpool, cur, inp_pos, &sel_rows, il) : build_qsa_sel_no_mem(inp_kpool, cur, inp_pos, il);
    }

    // Each query head packs the query and gate together.
    auto [Qcur_full, Kcur, Vcur] = build_qkv(model.layers[il], cur,
            n_embd_head * 2, n_head,
            n_embd_head,     n_head_kv,
            n_embd_head,     n_head_kv,
            il, false);
    cb(Qcur_full, "Qcur_full", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);
    cb(Qcur, "Qcur_reshaped", il);

    Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);

    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
        ggml_element_size(Qcur_full) * n_embd_head);
    cb(gate, "gate_reshaped", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

    // Apply IMRoPE
    Qcur = build_rope(Qcur, inp_pos, il);
    Kcur = build_rope(Kcur, inp_pos, il);

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    if (inp == nullptr) {
        // no memory: the selection is the mask over the tokens of the ubatch, padded to n_kv
        GGML_ASSERT(sel != nullptr);
        const int64_t n_kv_pad = sel->ne[0] - Kcur->ne[2];
        Kcur = ggml_pad(ctx0, Kcur, 0, 0, n_kv_pad, 0);
        Vcur = ggml_pad(ctx0, Vcur, 0, 0, n_kv_pad, 0);
        cur = build_attn_mha(Qcur, Kcur, Vcur, sel, nullptr, nullptr, nullptr, nullptr, nullptr, 0, kq_scale, il);
    } else if (sel) {
        cur = build_attn_qsa(inp, Qcur, Kcur, Vcur, sel, sel_rows, inp_kpool->n_sel, kq_scale, il);
    } else {
        cur = build_attn(inp,
                    nullptr, nullptr,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    }
    cb(cur, "attn_pregate", il);

    // the sigmoid reads the strided gate view in place: gate the attention output per head
    cur = ggml_reshape_3d(ctx0, cur, n_embd_head, n_head, n_tokens);

    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
    cb(gate_sigmoid, "gate_sigmoid", il);

    cur = ggml_mul(ctx0, cur, gate_sigmoid);
    cur = ggml_reshape_2d(ctx0, cur, n_embd_head * n_head, n_tokens);
    cb(cur, "attn_gated", il);

    cur = build_lora_mm(model.layers[il].wo, cur);
    cb(cur, "attn_output", il);

    return cur;
}

void llama_model_qwen4exp::graph::build_layer_attn_kv_only(
        llm_graph_input_attn_kv * inp,
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *   inp_kpool,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        int                       il) {
    const auto & layer = model.layers[il];
    const int64_t n_embd_head = hparams.n_embd_head_k();

    GGML_ASSERT(inp != nullptr && mctx_hyb != nullptr);
    if (inp_kpool != nullptr && hparams.dsv4_compress_ratios[il] > 0) {
        build_qsa_kstore(mctx_hyb, inp_kpool, cur, il);
    }

    // only the K and V rows of the projection; Q and its gate are never read
    ggml_tensor * Kcur = nullptr;
    ggml_tensor * Vcur = nullptr;
    if (layer.wqkv) {
        GGML_ASSERT(!layer.wqkv_b && !layer.wk_b && !layer.wv_b);
        const int64_t n_q  = n_embd_head * 2 * n_head;
        const int64_t n_kv = n_embd_head * n_head_kv;
        ggml_tensor * w_kv = ggml_view_2d(ctx0, layer.wqkv, layer.wqkv->ne[0], 2*n_kv, layer.wqkv->nb[1], n_q*layer.wqkv->nb[1]);
        ggml_tensor * kv = build_lora_mm(w_kv, cur);
        Kcur = ggml_cont_3d(ctx0, ggml_view_2d(ctx0, kv, n_kv, n_tokens, kv->nb[1], 0), n_embd_head, n_head_kv, n_tokens);
        Vcur = ggml_cont_3d(ctx0, ggml_view_2d(ctx0, kv, n_kv, n_tokens, kv->nb[1], ggml_row_size(kv->type, n_kv)),
                n_embd_head, n_head_kv, n_tokens);
    } else {
        GGML_ASSERT(!layer.wk_b && !layer.wv_b);
        Kcur = ggml_reshape_3d(ctx0, build_lora_mm(layer.wk, cur), n_embd_head, n_head_kv, n_tokens);
        Vcur = ggml_reshape_3d(ctx0, build_lora_mm(layer.wv, cur), n_embd_head, n_head_kv, n_tokens);
    }

    Kcur = build_norm(Kcur, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);
    Kcur = build_rope(Kcur, inp_pos, il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    if (inp->self_k_rot[il]) {
        Kcur = llama_mul_mat_hadamard(ctx0, Kcur, inp->self_k_rot[il]);
    }
    if (inp->self_v_rot[il]) {
        Vcur = llama_mul_mat_hadamard(ctx0, Vcur, inp->self_v_rot[il]);
    }

    const auto * mctx_cur = inp->mctx;
    ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, Kcur, inp->get_k_idxs(), il));
    ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, Vcur, inp->get_v_idxs(), il));
}

// GGML_HIP_GDN_CONV_DIRECT: the conv reads the gathered state and x in place and writes the cells
// itself, so the [state; x^T] concat copy never runs. Default off.
static bool gdn_conv_direct() {
    static const bool on = [] {
        const char * e = getenv("GGML_HIP_GDN_CONV_DIRECT");
        return e != nullptr && atoi(e) != 0;
    }();
    return on;
}

// GGML_HIP_GDN_INPROJ_CONV: the backend runs the qkv matmul, the direct conv and its silu as one GEMM when they are
// adjacent in the graph; the builder then adds the conv's past and cells first. Default off.
static bool gdn_inproj_conv() {
    static const bool on = [] {
        const char * e = getenv("GGML_HIP_GDN_INPROJ_CONV");
        return e != nullptr && atoi(e) != 0;
    }();
    return on;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn_linear(
        llm_graph_input_rs * inp,
        ggml_tensor *        cur,
        int                  il) {
    const auto * mctx_cur = inp ? inp->mctx : nullptr;

    // without memory, the ubatch is one sequence that starts from a zero state
    const int64_t d_inner      = hparams.ssm_d_inner;
    const int64_t n_seqs       = inp ? ubatch.n_seqs : 1;
    const int64_t head_k_dim   = hparams.ssm_d_state;
    const int64_t num_k_heads  = hparams.ssm_n_group;
    const int64_t num_v_heads  = hparams.ssm_dt_rank;
    const int64_t head_v_dim   = hparams.ssm_d_state;
    const int64_t n_seq_tokens = inp ? ubatch.n_seq_tokens : ubatch.n_tokens;

    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(!inp || ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);
    GGML_ASSERT(head_v_dim * num_v_heads == d_inner);

    auto qkvz = build_qkvz(cur, n_seq_tokens, n_seqs, il);
    ggml_tensor * qkv_mixed = qkvz.first;
    ggml_tensor * z         = qkvz.second;

    ggml_tensor * beta  = nullptr;
    ggml_tensor * alpha = nullptr;
    ggml_tensor * ba_w  = model.layers[il].ssm_beta_alpha_cat;
    if (!ba_w) {
        ba_w = qwen4exp_ba_stack(model.layers[il].ssm_beta, model.layers[il].ssm_alpha);
    }
    if (ba_w) {
        // beta and alpha read the same input: one matmul, then the beta rows and the alpha rows
        ggml_tensor * ba = build_lora_mm(ba_w, cur);
        cb(ba, "beta_alpha", il);

        beta  = ggml_view_4d(ctx0, ba, 1, num_v_heads, n_seq_tokens, n_seqs,
                ggml_element_size(ba), ba->nb[1], ba->nb[1] * n_seq_tokens, 0);
        alpha = ggml_view_3d(ctx0, ba, num_v_heads, n_seq_tokens, n_seqs,
                ba->nb[1], ba->nb[1] * n_seq_tokens, ggml_row_size(ba->type, num_v_heads));
    } else {
        beta = build_lora_mm(model.layers[il].ssm_beta, cur);
        beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);

        alpha = build_lora_mm(model.layers[il].ssm_alpha, cur);
        alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);
    }
    cb(beta, "beta", il);
    cb(alpha, "alpha", il);

    beta = ggml_sigmoid(ctx0, beta);
    cb(beta, "beta_sigmoid", il);

    ggml_tensor * alpha_biased   = ggml_add(ctx0, alpha, model.layers[il].ssm_dt);
    ggml_tensor * alpha_softplus = ggml_softplus(ctx0, alpha_biased);
    cb(alpha_softplus, "a_softplus", il);

    ggml_tensor * gate = ggml_mul(ctx0, alpha_softplus, model.layers[il].ssm_a);  // -A_log.exp() * softplus
    cb(gate, "gate", il);

    gate = ggml_reshape_4d(ctx0, gate, 1, num_v_heads, n_seq_tokens, n_seqs);

    ggml_tensor * conv_states_all = mctx_cur ? mctx_cur->get_r_l(il) : nullptr;
    ggml_tensor * ssm_states_all  = mctx_cur ? mctx_cur->get_s_l(il) : nullptr;

    ggml_tensor * conv_kernel      = model.layers[il].ssm_conv1d;
    const int64_t conv_kernel_size = conv_kernel->ne[0];

    // the channels must match how load_arch_tensors sizes wqkv, not ssm_d_inner
    const int64_t conv_channels    = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;

    ggml_tensor * conv_output_proper = nullptr;
    ggml_tensor * conv_input = nullptr;
    // the conv reads its past and writes its cells in place: no concat copy, no store copy. Both state
    // layouts the model can run on are covered; anything else falls back to the concat path.
    if (gdn_conv_direct() && conv_kernel_size >= 2 && conv_kernel_size <= 8 &&
            (cparams.rs_replay || cparams.n_rs_seq == 0)) {
        conv_output_proper = build_conv_state_direct(inp, conv_states_all, qkv_mixed, conv_kernel,
                conv_kernel_size - 1, conv_channels, il);
    }
    if (conv_output_proper == nullptr) {
        conv_input = build_conv_state_at(inp, conv_states_all, qkv_mixed,
                conv_kernel_size - 1, conv_channels, il);
    }

    ggml_tensor * state = nullptr;
    if (inp) {
        state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs);
    } else {
        state = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, hparams.n_embd_s()*n_seqs), 0.0f);
    }
    state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);
    cb(state, "state_predelta", il);

    if (conv_input != nullptr) {
        conv_output_proper = ggml_ssm_conv(ctx0, conv_input, conv_kernel);
    }
    cb(conv_output_proper, "conv_output_raw", il);

    ggml_tensor * conv_output_silu = ggml_silu(ctx0, conv_output_proper);
    cb(conv_output_silu, "conv_output_silu", il);

    // [gdn-inproj-conv] past, the column list and the cells go in before the matmul, so nothing but views separates
    // the matmul from the conv. Order only: the same nodes run.
    if (gdn_inproj_conv() && conv_input == nullptr) {
        for (int si = 2; si <= 4; ++si) {
            if (conv_output_proper->src[si] != nullptr) {
                ggml_build_forward_expand(gf, conv_output_proper->src[si]);
            }
        }
        ggml_build_forward_expand(gf, conv_output_silu);
    }

    ggml_tensor * conv_qkv_mix = conv_output_silu;

    int64_t nb1_qkv = ggml_row_size(conv_qkv_mix->type, conv_channels);

    // Extract the convolved Q, K, V from conv_output
    ggml_tensor * q_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            0);

    ggml_tensor * k_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            head_k_dim * num_k_heads * ggml_element_size(conv_qkv_mix));

    ggml_tensor * v_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_v_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            ggml_row_size(conv_qkv_mix->type, 2 * head_k_dim * num_k_heads));

    cb(q_conv, "q_conv", il);
    cb(k_conv, "k_conv", il);
    cb(v_conv, "v_conv", il);


    const float eps_norm = hparams.f_norm_rms_eps;

    q_conv = build_gdn_l2_norm(ctx0, q_conv, eps_norm);
    k_conv = build_gdn_l2_norm(ctx0, k_conv, eps_norm);

    cb(q_conv, "q_conv_predelta", il);
    cb(k_conv, "k_conv_predelta", il);
    cb(v_conv, "v_conv_predelta", il);

    ggml_tensor * output = nullptr;
    if (inp) {
        output = build_recurrent_attn(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il);
    } else {
        output = build_delta_net(q_conv, k_conv, v_conv, gate, beta, state).first;
    }

    ggml_tensor * z_2d = ggml_view_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(z->type, head_v_dim), z->nb[1], z->nb[1] * n_seq_tokens, 0);

    // gated normalization, as self.norm(core_attn_out, z) in the reference
    ggml_tensor * attn_out_norm = build_norm_gated(output, model.layers[il].ssm_norm, z_2d, il);

    ggml_tensor * final_output = ggml_reshape_2d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens * n_seqs);
    cb(final_output, "final_output", il);

    cur = build_lora_mm(model.layers[il].ssm_out, final_output);
    cb(cur, "linear_attn_out", il);

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_ffn(ggml_tensor * cur, const int il) {
    if (model.layers[il].ffn_gate_inp == nullptr) {
        cur = build_ffn(cur,
            model.layers[il].ffn_up,   NULL,
            model.layers[il].ffn_gate, NULL,
            model.layers[il].ffn_down, NULL,
            NULL,
            LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);
        return cur;
    }

    // LLAMA_QWEN4EXP_SHEXP_FIRST: a prompt's shared expert and its gate run before the routed experts, so the
    // gated MUL and the ffn_out ADD follow the routed down's weighted sum, where the HIP backend folds both into
    // that sum (GGML_HIP_MOE_SHEXP_ADD). Same ops and values, another order. Default off.
    static const bool shexp_first = [] {
        const char * e = getenv("LLAMA_QWEN4EXP_SHEXP_FIRST");
        return e != nullptr && atoi(e) != 0;
    }();
    ggml_tensor * shexp_early = nullptr;
    ggml_tensor * shexp_gate_early = nullptr;
    if (shexp_first && cur->ne[1] > 8 && model.layers[il].ffn_up_shexp != nullptr) {
        shexp_early =
            build_ffn(cur,
                model.layers[il].ffn_up_shexp, NULL,
                model.layers[il].ffn_gate_shexp, NULL,
                model.layers[il].ffn_down_shexp, NULL,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(shexp_early, "ffn_shexp", il);
        shexp_gate_early = build_lora_mm(model.layers[il].ffn_gate_inp_shexp, cur);
        cb(shexp_gate_early, "shared_expert_gate", il);
        shexp_gate_early = ggml_sigmoid(ctx0, shexp_gate_early);
        cb(shexp_gate_early, "shared_expert_gate_sigmoid", il);
        ggml_build_forward_expand(gf, shexp_early);
        ggml_build_forward_expand(gf, shexp_gate_early);
    }

    ggml_tensor * moe_out =
        build_moe_ffn(cur,
            qwen4exp_router_copy(model.layers[il].ffn_gate_inp, cur->ne[1]),
            model.layers[il].ffn_up_exps,
            model.layers[il].ffn_gate_exps,
            model.layers[il].ffn_down_exps,
            nullptr,
            n_expert, n_expert_used,
            LLM_FFN_SILU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il,
            nullptr, model.layers[il].ffn_gate_up_exps);
    cb(moe_out, "ffn_moe_out", il);

    if (shexp_early != nullptr) {
        ggml_tensor * ffn_shexp = ggml_mul(ctx0, shexp_early, shexp_gate_early);
        cb(ffn_shexp, "ffn_shexp_gated", il);
        cur = ggml_add(ctx0, moe_out, ffn_shexp);
        cb(cur, "ffn_out", il);
        return cur;
    }

    // shared experts, as in the Qwen3Next reference
    if (model.layers[il].ffn_up_shexp != nullptr) {
        ggml_tensor * ffn_shexp =
            build_ffn(cur,
                model.layers[il].ffn_up_shexp, NULL,
                model.layers[il].ffn_gate_shexp, NULL,
                model.layers[il].ffn_down_shexp, NULL,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_shexp, "ffn_shexp", il);

        // shared expert has its own sigmoided gate (ffn_gate_inp_shexp, one value per token)
        ggml_tensor * shared_gate = build_lora_mm(model.layers[il].ffn_gate_inp_shexp, cur);
        cb(shared_gate, "shared_expert_gate", il);

        shared_gate = ggml_sigmoid(ctx0, shared_gate);
        cb(shared_gate, "shared_expert_gate_sigmoid", il);

        ffn_shexp = ggml_mul(ctx0, ffn_shexp, shared_gate);
        cb(ffn_shexp, "ffn_shexp_gated", il);

        cur = ggml_add(ctx0, moe_out, ffn_shexp);
        cb(cur, "ffn_out", il);
    } else {
        cur = moe_out;
    }

    return cur;
}

// PLE n-gram hash embedding: each token gathers ple_n_heads rows of a shared table.
//   mixed_n = (t[p]*m[0]) ^ ... ^ (t[p-n+1]*m[n-1]);  row = mixed_n % vocab[h] + offset[h]
// The hash runs host-side because ggml has no int64 and no xor. EOS resets the window.

class llm_graph_input_qwen4exp_ple : public llm_graph_input_i {
public:
    llm_graph_input_qwen4exp_ple(const llama_model & model,
                        const llama_kv_cache_context * mctx) : model(model), mctx(mctx) {}
    virtual ~llm_graph_input_qwen4exp_ple() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override {
        mctx = params.mctx ? static_cast<const llama_memory_hybrid_idx_context *>(params.mctx)->get_attn() : nullptr;

        const int64_t want = (int64_t) model.hparams.ple_n_heads * params.ubatch.n_tokens;
        return rows ? rows->ne[0] == want : emb->ne[1] == want;
    }

    ggml_tensor * rows = nullptr;   // I32 [ple_n_heads * n_tokens] (resident and mmap-lazy tables)
    ggml_tensor * emb  = nullptr;   // F32 [ple_head_dim, ple_n_heads * n_tokens] (pread-lazy; get_rows returns F32 too)

    const llama_model & model;

    // the predecessor tokens live in the attention KV cells (ext.tok), or in the ubatch if there is no memory
    const llama_kv_cache_context * mctx;
};

// set_input scratch: per thread rather than per input, as every rebuilt graph makes a new input
struct qwen4exp_ple_scratch {
    std::vector<llama_token> prev;
    std::vector<int32_t>     idx;   // the n-gram rows this ubatch needs
    std::vector<float>       host;  // gathered rows dequantized to F32, handed to the graph in one copy
    std::vector<int32_t>     miss, mids;
    std::vector<float>       mrows;
};

static qwen4exp_ple_scratch & qwen4exp_ple_scratch_get() {
    static thread_local qwen4exp_ple_scratch s;
    return s;
}

// LLAMA_PLE_SCRATCH_MAX_MIB: bytes of scratch one thread keeps between set_input calls (default 4)
static size_t qwen4exp_ple_scratch_cap_bytes() {
    static const size_t cap = [] {
        const char * e = getenv("LLAMA_PLE_SCRATCH_MAX_MIB");
        const long mib = e != nullptr ? atol(e) : 4;
        return (size_t) std::max(0L, mib) << 20;
    }();
    return cap;
}

// The vectors are only needed during set_input: a thread that handled one large ubatch does not keep its
// high-water mark forever, it keeps at most the cap and releases the rest.
static void qwen4exp_ple_scratch_trim(qwen4exp_ple_scratch & s) {
    const size_t total =
        s.prev.capacity()  * sizeof(llama_token) +
        s.idx.capacity()   * sizeof(int32_t) +
        s.host.capacity()  * sizeof(float) +
        s.miss.capacity()  * sizeof(int32_t) +
        s.mids.capacity()  * sizeof(int32_t) +
        s.mrows.capacity() * sizeof(float);
    if (total <= qwen4exp_ple_scratch_cap_bytes()) {
        return;
    }
    std::vector<llama_token>().swap(s.prev);
    std::vector<int32_t>().swap(s.idx);
    std::vector<float>().swap(s.host);
    std::vector<int32_t>().swap(s.miss);
    std::vector<int32_t>().swap(s.mids);
    std::vector<float>().swap(s.mrows);
}

// observation for the cap test: bytes the thread's set_input scratch still holds
size_t llama_qwen4exp_ple_scratch_bytes() {
    const qwen4exp_ple_scratch & s = qwen4exp_ple_scratch_get();
    return s.prev.capacity()  * sizeof(llama_token) +
           s.idx.capacity()   * sizeof(int32_t) +
           s.host.capacity()  * sizeof(float) +
           s.miss.capacity()  * sizeof(int32_t) +
           s.mids.capacity()  * sizeof(int32_t) +
           s.mrows.capacity() * sizeof(float);
}

// the table rows of one position: tok and its n_gram - 1 predecessors (oldest first, LLAMA_TOKEN_NULL when missing)
static void qwen4exp_ple_ids(const llama_hparams & hparams, llama_token tok, const llama_token * prev, int32_t * out) {
    const int64_t n_gram   = hparams.ple_ngram_size;
    const int64_t per_gram = hparams.ple_heads_per_ngram;
    const int64_t eos      = hparams.ple_eos_token_id;
    const int64_t n_prev   = n_gram - 1;

    // an EOS in the window resets everything at or before it
    // a missing predecessor (before the sequence start, or no cached cell) reads as EOS
    // the EOS of the token itself does not cut its own context, as in the reference
    int64_t ctx[16];
    GGML_ASSERT(n_gram <= 16);
    ctx[0] = tok;
    bool cut = false;
    for (int64_t s = 1; s < n_gram; ++s) {
        const llama_token t = cut ? LLAMA_TOKEN_NULL : prev[n_prev - s];
        cut = cut || t < 0 || t == eos;
        ctx[s] = cut ? eos : t;
    }

    for (int64_t n = 2; n <= n_gram; ++n) {
        uint64_t mixed = (uint64_t) ctx[0] * hparams.ple_layer_multipliers[0];
        for (int64_t j = 1; j < n; ++j) {
            mixed ^= (uint64_t) ctx[j] * hparams.ple_layer_multipliers[j];
        }
        const int64_t base = (n - 2) * per_gram;
        for (int64_t g = 0; g < per_gram; ++g) {
            const int64_t h_i = base + g;
            out[h_i] = (int32_t) (mixed % hparams.ple_head_vocab_sizes[h_i] + hparams.ple_head_offsets[h_i]);
        }
    }
}

void llama_qwen4exp_ple_hint(const llama_model & model, llama_seq_id seq, llama_pos pos0, const llama_token * tokens, int32_t n, int32_t n_lead) {
    auto * pf = model.ple_prefetch.get();
    if ((!pf && !model.ple_cache) || n <= 0) {
        return;
    }
    const auto & hparams = model.hparams;
    const int64_t n_prev  = hparams.ple_ngram_size - 1;
    const int64_t n_heads = hparams.ple_n_heads;

    // a position needs its predecessors in the hint, unless they fall before the sequence start
    const int64_t first = std::max<int64_t>(n_lead, pos0 == 0 ? 0 : n_prev);
    if (first >= n) {
        return;
    }
    // one hint's ids, not a high-water mark kept for the thread: cleared and released past the cap
    static thread_local std::vector<int32_t>     ids;
    static thread_local std::vector<llama_token> prev;
    static const size_t hint_cap = [] {
        const char * e = getenv("LLAMA_PLE_HINT_MAX_MIB");
        const long mib = e != nullptr ? atol(e) : 1;
        return (size_t) std::max(0L, mib) << 20;
    }();
    if (ids.capacity() * sizeof(int32_t) > hint_cap) {
        std::vector<int32_t>().swap(ids);
    }
    ids.resize((size_t) (n - first) * n_heads);
    prev.resize(n_prev);
    for (int64_t i = first; i < n; ++i) {
        for (int64_t s = 1; s <= n_prev; ++s) {
            prev[n_prev - s] = i - s >= 0 ? tokens[i - s] : LLAMA_TOKEN_NULL;
        }
        qwen4exp_ple_ids(hparams, tokens[i], prev.data(), ids.data() + (size_t) (i - first) * n_heads);
    }
    if (pf) {
        pf->announce(seq, pos0 + (int32_t) first, ids, n - first);
    } else {
        model.ple_warm(ids.data(), ids.size()); // [engram-direct] read while the current batch computes
    }
    // announce copies what it keeps; the ids of this hint need not outlive the call
    ids.clear();
    if (ids.capacity() * sizeof(int32_t) > hint_cap) {
        std::vector<int32_t>().swap(ids);
    }
}

void llm_graph_input_qwen4exp_ple::set_input(const llama_ubatch * ubatch) {
    const auto & hparams = model.hparams;

    // an image arrives as an embd batch, so ubatch->token is null, but every position still needs a row for ggml_get_rows
    // stand in the image token id that the reference hashes, or EOS if the file has no such key
    // gemma3n and gemma4 do the same with a hardcoded row 0 of per_layer_token_embd.
    const llama_token img_tok = hparams.ple_image_token_id != 0
        ? (llama_token) hparams.ple_image_token_id
        : (llama_token) hparams.ple_eos_token_id;
    auto tok_of = [&](int64_t k) -> llama_token {
        const bool is_embd = !ubatch->token || (ubatch->is_mixed() && ubatch->type[k]);
        return is_embd ? img_tok : ubatch->token[k];
    };

    const int64_t n_tokens = ubatch->n_tokens;
    const int64_t n_gram   = hparams.ple_ngram_size;
    const int64_t n_heads  = hparams.ple_n_heads;
    const int64_t n_prev   = n_gram - 1;

    qwen4exp_ple_scratch & scr = qwen4exp_ple_scratch_get();
    std::vector<llama_token> & prev = scr.prev;
    std::vector<int32_t>     & idx  = scr.idx;
    std::vector<float>       & host = scr.host;

    idx.resize(n_heads * n_tokens);

    for (int64_t i = 0; i < n_tokens; ++i) {
        // the preceding tokens would be ambiguous, see get_prev_tokens()
        GGML_ASSERT(ubatch->n_seq_id[i] == 1 && "PLE n-gram embeddings do not support tokens shared by multiple sequences");
    }

    if (mctx) {
        // predecessors come from the KV cells (ext.tok); apply_ubatch() already stored this ubatch, so its own tokens count too
        mctx->get_prev_tokens(*ubatch, n_prev, prev);
    } else {
        // the ubatch holds the whole sequences, in order
        prev.assign(n_tokens*n_prev, LLAMA_TOKEN_NULL);
        std::map<llama_seq_id, std::vector<llama_token>> hist;
        for (int64_t i = 0; i < n_tokens; ++i) {
            auto & h = hist[ubatch->seq_id[i][0]];
            std::copy(h.begin(), h.end(), prev.begin() + i*n_prev + (n_prev - (int64_t) h.size()));
            h.push_back(tok_of(i));
            if ((int64_t) h.size() > n_prev) {
                h.erase(h.begin());
            }
        }
    }

    for (int64_t i = 0; i < n_tokens; ++i) {
        qwen4exp_ple_ids(hparams, tok_of(i), prev.data() + i*n_prev, idx.data() + i*n_heads);
    }

    if (model.ple_pread) {
        // the table is neither resident nor mapped: read the rows this ubatch needs from the file and
        // hand them over dequantized, exactly the F32 values ggml_get_rows would have produced
        const ggml_tensor * ple = model.per_layer_tok_embd;
        const size_t row_f = (size_t) n_heads * ple->ne[0];

        host.resize(idx.size() * ple->ne[0]);

        auto * pf = model.ple_prefetch.get();
        llama_seq_id seq = -1;
        if (pf && ubatch->token && !ubatch->is_mixed()) {
            seq = ubatch->seq_id[0][0];
            for (int64_t i = 1; i < n_tokens && seq >= 0; ++i) {
                seq = ubatch->seq_id[i][0] == seq ? seq : -1;
            }
        }

        if (seq < 0) {
            model.ple_pread->gather_f32_par(idx.data(), idx.size(), host.data());
            ggml_backend_tensor_set(emb, host.data(), 0, host.size()*sizeof(float));
        } else {
            const float * direct = nullptr;
            int64_t t_wait = 0;
            std::vector<int32_t> & miss = scr.miss;
            pf->take(seq, ubatch->pos, n_tokens, idx.data(), host.data(), miss, &direct, &t_wait);
            if ((int64_t) miss.size() == n_tokens) {
                model.ple_pread->gather_f32_par(idx.data(), idx.size(), host.data());
            } else if (!miss.empty()) {
                std::vector<int32_t> & mids  = scr.mids;
                std::vector<float>   & mrows = scr.mrows;
                mids.resize(miss.size() * n_heads);
                mrows.resize(mids.size() * ple->ne[0]);
                for (size_t m = 0; m < miss.size(); ++m) {
                    std::copy_n(idx.data() + (size_t) miss[m] * n_heads, n_heads, mids.data() + m * n_heads);
                }
                model.ple_pread->gather_f32_par(mids.data(), mids.size(), mrows.data());
                for (size_t m = 0; m < miss.size(); ++m) {
                    std::copy_n(mrows.data() + m * row_f, row_f, host.data() + (size_t) miss[m] * row_f);
                }
            }
            const float * src = direct ? direct : host.data();
            if (llama_pread_prefetch::mode() == 2) {
                std::vector<float> ref(host.size());
                model.ple_pread->gather_f32(idx.data(), idx.size(), ref.data());
                const bool same = std::memcmp(ref.data(), src, ref.size()*sizeof(float)) == 0;
                LLAMA_LOG_INFO("ple-prefetch check: seq %d pos %d n %" PRId64 " miss %zu direct %d wait %.2f ms %s\n",
                        seq, ubatch->pos[0], n_tokens, miss.size(), direct != nullptr, t_wait / 1e3, same ? "same" : "DIFFERENT");
                GGML_ASSERT(same && "prefetched PLE rows differ from a synchronous gather");
            } else if (n_tokens >= 256) {
                LLAMA_LOG_DEBUG("ple-prefetch: seq %d pos %d n %" PRId64 " miss %zu direct %d wait %.2f ms\n",
                        seq, ubatch->pos[0], n_tokens, miss.size(), direct != nullptr, t_wait / 1e3);
            }
            ggml_backend_tensor_set(emb, src, 0, host.size()*sizeof(float));
            pf->release(seq, ubatch->pos[n_tokens - 1] + 1);
        }
        if (pf) {
            // the next ubatch's rows, announced by llama_ple_hint, are read while this one's graph runs
            pf->launch();
        }
    } else {
        ggml_tensor * ple = model.per_layer_tok_embd;

        if (model.ple_cache) {
            model.ple_map(idx.data(), idx.size(), n_tokens); // [engram-direct] the ids become cache slots
            model.ple_launch();                              // the next batch's announced rows, read during this one
        } else if (model.can_prefetch.count(ple)) {
            llama_prefetch_rows(ple, idx.data(), idx.size());
        }

        ggml_backend_tensor_set(rows, idx.data(), 0, idx.size()*ggml_element_size(rows));
    }

    qwen4exp_ple_scratch_trim(scr);
}

// Read a conv history out of its own recurrent row and write the new tail back.
// The shared build_conv_state cannot do this: qwen4exp has two such rows per layer.

// Same conv as build_conv_state_at reads, without the copies around it: the kernel reads the window
// out of past (through the column list when the model replays) and writes the cells itself.
ggml_tensor * llama_model_qwen4exp::graph::build_conv_state_direct(
        llm_graph_input_rs * inp,
        ggml_tensor *        conv_states_all,
        ggml_tensor *        x,
        ggml_tensor *        conv_kernel,
        int64_t              state_cols,
        int64_t              channels,
        int                  il) {
    const auto * mctx_cur = inp->mctx;

    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;
    const int64_t row_total    = conv_states_all->ne[0];

    if (cparams.rs_replay) {
        // the same history row build_conv_state_replay reads: [window | pending], one row per cell
        const int64_t n_hist = state_cols + cparams.n_rs_seq + 1;
        const int64_t n_dst  = rs_replay_keep(cparams.n_rs_seq, n_seq_tokens) ? state_cols + n_seq_tokens : state_cols;
        if (row_total != channels*n_hist || inp->rep_cols_r == nullptr || inp->rep_cols_r->ne[0] != state_cols) {
            return nullptr;
        }

        ggml_tensor * hist = ggml_reshape_3d(ctx0,
                build_rs(inp, conv_states_all, row_total, n_seqs), channels, n_hist, n_seqs);
        cb(hist, "conv_hist", il);

        // the cells of this ubatch: the head row, the same view build_conv_state_replay copies into
        ggml_tensor * hist_all = ggml_reshape_3d(ctx0, conv_states_all, channels, n_hist, conv_states_all->ne[1]);
        ggml_tensor * cell = ggml_view_3d(ctx0, hist_all, channels, n_dst, n_seqs,
                hist_all->nb[1], hist_all->nb[2], mctx_cur->get_head()*hist_all->nb[2]);

        // [in-pass checkpoint] read before the op writes the cell in place
        if (!snap_at.empty() && n_dst == state_cols) {
            ggml_tensor * win = ggml_get_rows(ctx0, hist, inp->rep_cols_r);
            build_snap_window_split(ggml_reshape_2d(ctx0, win, channels, state_cols),
                    ggml_view_2d(ctx0, x, channels, n_seq_tokens, x->nb[1], 0), state_cols, mctx_cur->get_snap_r_l(il), false);
        }

        return ggml_ssm_conv_state(ctx0, x, conv_kernel, hist, inp->rep_cols_r, cell);
    }

    if (cparams.n_rs_seq != 0) {
        return nullptr; // the snapshot layout with rollback slots has no direct form
    }

    GGML_ASSERT(state_cols * channels == row_total);

    // the same gather the concat path reads: it may be a copy or a view of the cache
    auto it = rs_rows.find(conv_states_all);
    if (it == rs_rows.end()) {
        it = rs_rows.emplace(conv_states_all, build_rs(inp, conv_states_all, row_total, n_seqs)).first;
    }
    ggml_tensor * state = ggml_reshape_3d(ctx0, it->second, state_cols, channels, n_seqs);
    cb(state, "conv_state_at", il);

    // the cells build_conv_state_store copies out of the concat: the last state_cols tokens, written
    // time-major straight into the row the state is read from
    const size_t esz = ggml_element_size(conv_states_all);
    ggml_tensor * cell = ggml_view_3d(ctx0, conv_states_all, state_cols, channels, n_seqs,
            state_cols*esz, conv_states_all->nb[1], mctx_cur->get_head()*conv_states_all->nb[1]);
    GGML_ASSERT(cell->nb[1] == state->nb[1] && cell->nb[2] == state->nb[2]);   // the op wants past's layout

    // [in-pass checkpoint] read before the op writes the cell in place
    if (!snap_at.empty()) {
        build_snap_window_split(ggml_reshape_2d(ctx0, state, state_cols, channels),
                ggml_view_2d(ctx0, x, channels, n_seq_tokens, x->nb[1], 0), state_cols, mctx_cur->get_snap_r_l(il), true);
    }

    return ggml_ssm_conv_state(ctx0, x, conv_kernel, state, nullptr, cell);
}

ggml_tensor * llama_model_qwen4exp::graph::build_conv_state_at(
        llm_graph_input_rs * inp,
        ggml_tensor *        conv_states_all,
        ggml_tensor *        x,
        int64_t              state_cols,
        int64_t              channels,
        int                  il) {
    // without memory, the history is zero
    if (inp == nullptr) {
        ggml_tensor * state = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, state_cols, channels, x->ne[2]), 0.0f);
        return ggml_concat(ctx0, state, ggml_transpose(ctx0, x), 0);
    }

    if (cparams.rs_replay) {
        return build_conv_state_replay(inp, conv_states_all, x, state_cols, channels, il);
    }

    const int64_t n_seqs    = ubatch.n_seqs;
    const int64_t row_total = conv_states_all->ne[0];

    // the row is exactly this convolution's state, so the gather is reused as a whole
    GGML_ASSERT(state_cols * channels == row_total);

    auto it = rs_rows.find(conv_states_all);
    if (it == rs_rows.end()) {
        it = rs_rows.emplace(conv_states_all, build_rs(inp, conv_states_all, row_total, n_seqs)).first;
    }
    ggml_tensor * rows = it->second;

    ggml_tensor * state = ggml_reshape_3d(ctx0, rows, state_cols, channels, n_seqs);
    cb(state, "conv_state_at", il);

    ggml_tensor * conv_input = ggml_concat(ctx0, state, ggml_transpose(ctx0, x), 0);

    if (!snap_at.empty()) {
        const auto * m = inp->mctx;
        ggml_tensor * snap = conv_states_all == m->get_r_l(il) ? m->get_snap_r_l(il)
                           : conv_states_all == m->get_p_l(il) ? m->get_snap_p_l(il) : nullptr;
        build_snap_window(conv_input, state_cols, snap, true);
    }

    build_conv_state_store(inp, conv_states_all, conv_input, state_cols, 0);

    return conv_input;
}

ggml_tensor * llama_model_qwen4exp::graph::build_inp_ple(
        const llama_memory_hybrid_idx_context * mctx_hyb) {
    const int64_t n_heads = hparams.ple_n_heads;

    // the attention cells see every ubatch regardless of the layer types
    auto ple_inp = std::make_unique<llm_graph_input_qwen4exp_ple>(model, mctx_hyb ? mctx_hyb->get_attn() : nullptr);

    ggml_tensor * emb;
    if (model.ple_pread) {
        // the gathered rows are the graph input: the table itself holds no bytes and stays out of the graph
        emb = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.ple_head_dim, n_heads * n_tokens);
        ggml_set_input(emb);
        ple_inp->emb = emb;
    } else {
        model.ple_check(n_heads * n_tokens);
        ple_inp->rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_heads * n_tokens);
        ggml_set_input(ple_inp->rows);

        // gather then flatten the heads: get_rows lays the head dimension out slowest, as the reference does
        emb = ggml_get_rows(ctx0, model.ple_rows_src(), ple_inp->rows);
    }
    res->add_input(std::move(ple_inp));

    if (model.per_layer_tok_embd_s) {
        emb = ggml_scale(ctx0, emb, model.per_layer_tok_embd_scale);
    }
    emb = ggml_reshape_2d(ctx0, emb, hparams.ple_head_dim * n_heads, n_tokens);
    cb(emb, "ple_embd", -1);

    return emb;
}

ggml_tensor * llama_model_qwen4exp::graph::build_ple(
        llm_graph_input_rs * inp,
        ggml_tensor *        emb,
        ggml_tensor *        hidden,
        int                  il) {
    const int64_t hc      = hparams.dsv4_hc_mult;
    const int64_t hc_dim  = hc * n_embd;

    ggml_tensor * key   = build_lora_mm(model.layers[il].ple_key,   emb);
    ggml_tensor * value = build_lora_mm(model.layers[il].ple_value, emb);

    // both norms group over one hc stream, with a [n_embd, hc] weight
    auto grouped_norm = [&](ggml_tensor * x, ggml_tensor * w) {
        ggml_tensor * t = ggml_reshape_3d(ctx0, x, n_embd, hc, n_tokens);
        return ggml_mul(ctx0, ggml_rms_norm(ctx0, t, hparams.f_norm_rms_eps), w);
    };

    key = grouped_norm(key, model.layers[il].ple_norm_key);
    ggml_tensor * query = grouped_norm(hidden, model.layers[il].ple_norm_query);

    // per-stream dot product, then a signed square root before the sigmoid
    ggml_tensor * s = ggml_sum_rows(ctx0, ggml_mul(ctx0, key, query));
    s = ggml_scale(ctx0, s, 1.0f / sqrtf((float) n_embd));

    ggml_tensor * mag  = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_abs(ctx0, s), 1e-6f, INFINITY));
    ggml_tensor * gate = ggml_sigmoid(ctx0, ggml_mul(ctx0, ggml_sgn(ctx0, s), mag));
    cb(gate, "ple_gate", il);

    // [n_embd, 1, T] value broadcast across the hc streams, scaled by the gate
    ggml_tensor * v3 = ggml_reshape_3d(ctx0, value, n_embd, 1, n_tokens);
    v3 = ggml_repeat_4d(ctx0, v3, n_embd, hc, n_tokens, 1);

    ggml_tensor * gated = ggml_mul(ctx0, v3, gate);
    cb(gated, "ple_gated_value", il);

    ggml_tensor * normalized = grouped_norm(
            ggml_reshape_2d(ctx0, gated, hc_dim, n_tokens),
            model.layers[il].ple_norm_conv);
    normalized = ggml_reshape_2d(ctx0, normalized, hc_dim, n_tokens);

    // depthwise causal conv, dilated by the n-gram size:
    //   out[c, t] = sum_k w[k, c] * x[c, t - (K-1-k)*dilation]
    // The history of the earlier ubatches is prepended, so a chunked prefill matches a single-shot one.
    const int64_t kern = hparams.ple_conv_kernel;
    const int64_t dil  = hparams.ple_ngram_size;
    const int64_t hist = (kern - 1) * dil;

    // the conv history is per sequence, so the input carries the sequence axis too
    // without memory, the ubatch is one sequence
    const int64_t n_seqs       = inp ? ubatch.n_seqs : 1;
    const int64_t n_seq_tokens = inp ? ubatch.n_seq_tokens : ubatch.n_tokens;

    // [hist + n_seq_tokens, hc_dim, n_seqs], tokens on ne[0]
    ggml_tensor * padded = build_conv_state_at(inp, inp ? inp->mctx->get_p_l(il) : nullptr,
            ggml_reshape_3d(ctx0, normalized, hc_dim, n_seq_tokens, n_seqs),
            hist, hc_dim, il);

    ggml_tensor * w = model.layers[il].ple_conv1d;

    ggml_tensor * conv_out;
    if (cparams.fused_conv_2d_dw) {
        // each channel is an image of one row, so the direct depthwise conv does the whole convolution in one op
        ggml_tensor * img = ggml_reshape_4d(ctx0, padded, padded->ne[0], 1, hc_dim, n_seqs);
        ggml_tensor * knl = ggml_reshape_4d(ctx0, w, kern, 1, 1, hc_dim);
        ggml_tensor * y   = ggml_conv_2d_dw_direct(ctx0, knl, img, 1, 1, 0, 0, dil, 1);
        res->add_fused_node({LLM_FUSED_OP_CONV_2D_DW, y, il});

        // [n_seq_tokens, hc_dim, n_seqs] -> [hc_dim, n_seq_tokens, n_seqs]
        conv_out = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_reshape_3d(ctx0, y, n_seq_tokens, hc_dim, n_seqs)));
    } else {
        // some backends have no dilated depthwise conv, so they keep the im2col + mul_mat form
        ggml_tensor * padded2 = ggml_reshape_3d(ctx0, padded, padded->ne[0], 1, hc_dim * n_seqs);
        ggml_tensor * kshape = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, kern, 1);
        ggml_tensor * im = ggml_im2col(ctx0, kshape, padded2, 1, 0, 0, 0, dil, 0, false, GGML_TYPE_F32);
        ggml_tensor * x = ggml_reshape_4d(ctx0, im, kern, n_seq_tokens, hc_dim, n_seqs);
        ggml_tensor * y = ggml_mul_mat(ctx0, w, x);
        y = ggml_cont(ctx0, ggml_permute(ctx0, y, 2, 1, 0, 3));
        conv_out = ggml_reshape_3d(ctx0, y, hc_dim, n_seq_tokens, n_seqs);
    }

    conv_out = ggml_silu(ctx0, conv_out);
    conv_out = ggml_reshape_3d(ctx0, conv_out, n_embd, hc, n_tokens);
    cb(conv_out, "ple_conv_out", il);

    return ggml_add(ctx0, hidden, ggml_add(ctx0, gated, conv_out));
}

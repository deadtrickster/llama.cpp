#include "models.h"
#include "llama-impl.h"

#include "llama-kv-cache-dsv4.h"

#include "hash/hash.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

// ref: deepseek-ai/DeepSeek-V4.1-Flash-1017 inference/model.py, engram.py
// LLAMA_DSV41_SPARSE=0 disables the sparse attention path (see build_attention41)
// LLAMA_DSV4_GATHER_ROWS: most query rows per stream for the gather path (default 32, 0 = one row per stream or one stream)
// LLAMA_DSV4_IDX_SKIP=1: no indexer projection, scores or top-k while every compressed row fits in top-k (default off)

static constexpr int64_t DSV41_ENGRAM_DEAD = -1;

static bool dsv41_env_on(const char * name) {
    const char * v = getenv(name);
    return !v || atoi(v) != 0;
}

void llama_model_deepseek41::load_arch_hparams(llama_model_loader & ml) {
    llama_model_deepseek4::load_arch_hparams(ml);

    hparams.n_embd_nextn_impl = 0; // no hc_head
    if (hparams.indexer_top_k == 0) {
        throw std::runtime_error("DeepSeek-V4.1 indexer top_k must be > 0");
    }

    // each compressed layer reads the KV / top-k of the latest source layer at or before it
    std::vector<uint32_t> kv_src;
    std::vector<uint32_t> idx_src;
    ml.get_arr(LLM_KV_ATTENTION_KV_SOURCE_LAYERS,      kv_src);
    ml.get_arr(LLM_KV_ATTENTION_INDEXER_SOURCE_LAYERS, idx_src);

    const uint32_t n_layer = hparams.n_layer();
    const auto out_of_range = [&](const std::vector<uint32_t> & v) {
        return std::any_of(v.begin(), v.end(), [&](uint32_t il) { return il >= n_layer; });
    };
    if (out_of_range(kv_src) || out_of_range(idx_src)) {
        throw std::runtime_error("DeepSeek-V4.1 kv/index source layer out of range");
    }
    hparams.dsv41_kv_src.fill(-1);
    hparams.dsv41_topk_src.fill(-1);
    int32_t last_kv  = -1;
    int32_t last_idx = -1;
    for (uint32_t il = 0; il < n_layer; ++il) {
        const uint32_t ratio = hparams.dsv4_compress_ratios[il];
        const bool is_kv  = std::find(kv_src.begin(),  kv_src.end(),  il) != kv_src.end();
        const bool is_idx = std::find(idx_src.begin(), idx_src.end(), il) != idx_src.end();
        if ((is_kv || is_idx) && ratio == 0) {
            throw std::runtime_error(format("DeepSeek-V4.1 source layer %u has compress ratio 0", il));
        }
        last_kv  = is_kv  ? (int32_t) il : last_kv;
        last_idx = is_idx ? (int32_t) il : last_idx;
        if (ratio == 0) {
            continue;
        }
        if (ratio > 2 || last_kv < 0 || last_idx < last_kv ||
                hparams.dsv4_compress_ratios[last_kv] != ratio || hparams.dsv4_compress_ratios[last_idx] != ratio) {
            throw std::runtime_error(format("DeepSeek-V4.1 layer %u: ratio %u without a matching kv/index source", il, ratio));
        }
        hparams.dsv41_kv_src[il]   = last_kv;
        hparams.dsv41_topk_src[il] = last_idx;
    }

    ml.get_key(LLM_KV_ATTENTION_INDEXER_CANDIDATE_SOURCE_LAYER, hparams.dsv41_cand_src, false);
    if (hparams.dsv41_cand_src >= 0) {
        ml.get_key(LLM_KV_ATTENTION_INDEXER_CANDIDATE_TOP_K_BLOCKS, hparams.dsv41_cand_topk_blocks);
        ml.get_key(LLM_KV_ATTENTION_INDEXER_CANDIDATE_BLOCK_SIZE,   hparams.dsv41_cand_block_size);
        const int32_t cs = hparams.dsv41_cand_src;
        if ((uint32_t) cs >= n_layer || hparams.dsv41_topk_src[cs] != cs || hparams.dsv41_cand_block_size == 0 ||
                hparams.dsv41_cand_topk_blocks == 0) {
            throw std::runtime_error("DeepSeek-V4.1 invalid candidate selection (source must be an index source, block size and top-k blocks > 0)");
        }
        for (uint32_t il = cs + 1; il < n_layer; ++il) {
            if (hparams.dsv41_topk_src[il] == (int32_t) il && hparams.dsv4_compress_ratios[il] != hparams.dsv4_compress_ratios[cs]) {
                throw std::runtime_error("DeepSeek-V4.1 candidate consumers must share the source's compress ratio");
            }
        }
    }

    // Engram: the PLE n-gram hash of qwen4exp with one set of hash constants per Engram layer, stored back to back
    std::vector<uint32_t> e_layers;
    ml.get_arr(LLM_KV_PLE_LAYERS, e_layers, false);
    if (!e_layers.empty()) {
        std::vector<uint64_t> mult;
        std::vector<uint64_t> offsets;
        std::vector<uint64_t> primes;
        ml.get_key(LLM_KV_PLE_NGRAM_SIZE,             hparams.ple_ngram_size);
        ml.get_key(LLM_KV_PLE_HEADS_PER_NGRAM,        hparams.ple_heads_per_ngram);
        ml.get_key(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, hparams.ple_head_dim);
        ml.get_arr(LLM_KV_PLE_LAYER_MULTIPLIERS,      mult);
        ml.get_arr(LLM_KV_PLE_HEAD_OFFSETS,           offsets);
        ml.get_arr(LLM_KV_PLE_HEAD_VOCAB_SIZES,       primes);
        ml.get_key(LLM_KV_ENGRAM_PAD_TOKEN_ID,        hparams.engram_pad_id);
        ml.get_arr(LLM_KV_ENGRAM_TOKEN_MAP,           engram_token_map);

        const size_t n_e    = e_layers.size();
        const size_t n_gram = hparams.ple_ngram_size;
        const size_t n_cols = n_gram >= 2 ? (n_gram - 1)*hparams.ple_heads_per_ngram : 0;
        if (n_cols == 0 || hparams.ple_head_dim == 0 ||
                mult.size() != n_e*n_gram || primes.size() != n_e*n_cols || offsets.size() != n_e*n_cols ||
                mult.size() > LLAMA_MAX_PLE_NGRAM || primes.size() > LLAMA_MAX_PLE_HEADS ||
                hparams.engram_pad_id >= engram_token_map.size()) {
            throw std::runtime_error("DeepSeek-V4.1 engram metadata is inconsistent");
        }
        for (size_t e = 0; e < n_e; ++e) {
            // module e belongs to the e-th Engram layer
            if (e_layers[e] >= n_layer || (e > 0 && e_layers[e] <= e_layers[e - 1])) {
                throw std::runtime_error(format("DeepSeek-V4.1 engram layer %u is out of range or out of order", e_layers[e]));
            }
            hparams.is_ple_impl.set(e_layers[e]);
        }
        for (size_t c = 0; c < n_e*n_cols; ++c) {
            // a bucket count of 0 traps in the hash; row ids are int32
            if (primes[c] < 2 || offsets[c] + primes[c] > (uint64_t) INT32_MAX) {
                throw std::runtime_error(format("DeepSeek-V4.1 engram head %zu: bucket range out of range", c));
            }
            hparams.ple_head_offsets[c]     = (uint32_t) offsets[c];
            hparams.ple_head_vocab_sizes[c] = (uint32_t) primes[c];
        }
        std::copy(mult.begin(), mult.end(), hparams.ple_layer_multipliers.begin());
        hparams.ple_n_heads   = (uint32_t) n_cols;
        hparams.ple_n_modules = (uint32_t) n_e;
    }
}

void llama_model_deepseek41::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t q_lora_rank     = hparams.n_lora_q;
    const int64_t n_ff_exp        = hparams.n_ff_exp();
    const int64_t n_expert_shared = hparams.n_expert_shared;
    const int64_t n_embd_head     = hparams.n_embd_head_k();
    const int64_t o_groups        = hparams.dsv4_o_group_count;
    const int64_t o_lora_rank     = hparams.dsv4_o_lora_rank;
    const int64_t hc_mult         = hparams.dsv4_hc_mult;
    const int64_t hc_dim          = hc_mult * n_embd;
    const int64_t hc_mix_dim      = (2 + hc_mult) * hc_mult;
    const int64_t n_idx_embd      = hparams.indexer_head_size;
    const int64_t n_idx_head      = hparams.indexer_n_head;

    tok_embd    = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,  "weight"), {n_embd, n_vocab}, 0);
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, 0);

    // all Engram tables in one lazily read tensor, like the qwen4exp n-gram table
    if (hparams.ple_n_heads > 0) {
        int64_t n_rows = 0;
        for (size_t c = 0; c < (size_t) hparams.ple_n_modules*hparams.ple_n_heads; ++c) {
            n_rows = std::max(n_rows, (int64_t) hparams.ple_head_offsets[c] + hparams.ple_head_vocab_sizes[c]);
        }
        const std::string name = tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight").str();
        if (const auto * w = ml.get_weight(name.c_str())) {
            if (w->tensor->ne[1] < n_rows) {
                throw std::runtime_error(format("%s has %" PRId64 " rows, too few for the Engram heads (%" PRId64 ")",
                                                name.c_str(), w->tensor->ne[1], n_rows));
            }
            n_rows = w->tensor->ne[1];
        }
        per_layer_tok_embd = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight"), {(int64_t) hparams.ple_head_dim, n_rows}, TENSOR_READ_LAZY);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm     = create_tensor(tn(LLM_TENSOR_ATTN_NORM,     "weight", i), {n_embd}, 0);
        layer.attn_sinks    = create_tensor(tn(LLM_TENSOR_ATTN_SINKS,    "weight", i), {n_head}, 0);
        layer.wq_a          = create_tensor(tn(LLM_TENSOR_ATTN_Q_A,      "weight", i), {n_embd, q_lora_rank}, 0);
        layer.attn_q_a_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_A_NORM, "weight", i), {q_lora_rank}, 0);
        layer.wq_b          = create_tensor(tn(LLM_TENSOR_ATTN_Q_B,      "weight", i), {q_lora_rank, n_head * n_embd_head}, 0);
        layer.wkv           = create_tensor(tn(LLM_TENSOR_ATTN_KV,       "weight", i), {n_embd, n_embd_head}, 0);
        layer.attn_kv_norm  = create_tensor(tn(LLM_TENSOR_ATTN_KV_NORM,  "weight", i), {n_embd_head}, 0);
        layer.wo_a          = create_tensor(tn(LLM_TENSOR_ATTN_OUT_A,    "weight", i), {n_head * n_embd_head / o_groups, o_lora_rank, o_groups}, TENSOR_ALLOW_RESHAPE);
        layer.wo_b          = create_tensor(tn(LLM_TENSOR_ATTN_OUT_B,    "weight", i), {o_groups * o_lora_rank, n_embd}, 0);

        layer.hc_attn_fn    = create_tensor(tn(LLM_TENSOR_HC_ATTN_FN,    "weight", i), {hc_dim, hc_mix_dim}, 0);
        layer.hc_attn_base  = create_tensor(tn(LLM_TENSOR_HC_ATTN_BASE,  "weight", i), {hc_mix_dim}, 0);
        layer.hc_attn_scale = create_tensor(tn(LLM_TENSOR_HC_ATTN_SCALE, "weight", i), {3}, 0);
        layer.hc_ffn_fn     = create_tensor(tn(LLM_TENSOR_HC_FFN_FN,     "weight", i), {hc_dim, hc_mix_dim}, 0);
        layer.hc_ffn_base   = create_tensor(tn(LLM_TENSOR_HC_FFN_BASE,   "weight", i), {hc_mix_dim}, 0);
        layer.hc_ffn_scale  = create_tensor(tn(LLM_TENSOR_HC_FFN_SCALE,  "weight", i), {3}, 0);

        if (hparams.dsv41_kv_src[i] == i) {
            layer.attn_comp_wkv  = create_tensor(tn(LLM_TENSOR_ATTN_COMPRESSOR_WKV,  "weight", i), {n_embd, n_embd_head}, 0);
            layer.attn_comp_norm = create_tensor(tn(LLM_TENSOR_ATTN_COMPRESSOR_NORM, "weight", i), {n_embd_head}, 0);
            if (hparams.dsv4_compress_ratios[i] > 1) {
                layer.attn_comp_wgate = create_tensor(tn(LLM_TENSOR_ATTN_COMPRESSOR_WGATE, "weight", i), {n_embd, n_embd_head}, 0);
            }
            layer.indexer_attn_k = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_K, "weight", i), {n_embd_head, n_idx_embd}, 0);
            layer.indexer_k_norm = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM, "weight", i), {n_idx_embd}, 0);
        }
        if (hparams.dsv41_topk_src[i] == i) {
            layer.indexer_attn_q_b = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_Q_B, "weight", i), {q_lora_rank, n_idx_head * n_idx_embd}, 0);
            layer.indexer_proj     = create_tensor(tn(LLM_TENSOR_INDEXER_PROJ,     "weight", i), {n_embd, n_idx_head}, 0);
        }

        if (engram_index(i) >= 0) {
            layer.engram_kv   = create_tensor(tn(LLM_TENSOR_ENGRAM_KV,   "weight", i), {(int64_t) hparams.ple_n_heads * hparams.ple_head_dim, n_embd * (hc_mult + 1)}, 0);
            layer.engram_gate = create_tensor(tn(LLM_TENSOR_ENGRAM_GATE, "weight", i), {n_embd, hc_mult}, 0);
        }

        layer.ffn_gate_inp    = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,    "weight", i), {n_embd, n_expert}, 0);
        // the reference computes the router in F32: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/1bae0e1088993b9b82de08f59de5be5a34e42170/inference/model.py#L813
        prec_policy.set_acc(layer.ffn_gate_inp, GGML_PREC_F32);
        layer.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias",   i), {n_expert}, 0);
        layer.ffn_exp_probs_b_vl = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B_VL, "bias", i), {n_expert}, TENSOR_NOT_REQUIRED);
        layer.ffn_norm        = create_tensor(tn(LLM_TENSOR_FFN_NORM,        "weight", i), {n_embd}, 0);

        layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i), {n_embd,   n_ff_exp, n_expert}, 0);
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), {n_ff_exp, n_embd,   n_expert}, 0);
        layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", i), {n_embd,   n_ff_exp, n_expert}, 0);

        layer.ffn_gate_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", i), {n_embd, n_ff_exp * n_expert_shared}, 0);
        layer.ffn_down_shexp = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", i), {n_ff_exp * n_expert_shared, n_embd}, 0);
        layer.ffn_up_shexp   = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,   "weight", i), {n_embd, n_ff_exp * n_expert_shared}, 0);
    }

    non_bos_setup();
}

// DeepSeek-V4.1-Flash-1214 keeps position 0's very large activations in these experts. A row of a short prompt routed
// into one breaks the reply ("Hi"). List from sgl-project/sglang#58929, via TensorFold bff83f21cb and Mia 0230
static const struct { int layer; int expert; } DSV41_NON_BOS_EXPERTS[] = {
    { 15, 355 }, { 16,   3 }, { 18, 147 }, { 20, 180 }, { 21, 320 }, { 22, 121 }, { 23, 268 }, { 24, 339 },
    { 25, 244 }, { 26, 170 }, { 27, 223 }, { 28,   7 }, { 29,  18 }, { 29, 243 }, { 30,  50 }, { 31, 370 },
    { 33, 332 }, { 34, 344 }, { 35, 282 }, { 35, 316 }, { 35, 364 }, { 37, 290 },
};

// first 16 bytes of the SHA-256 of each guarded layer's router rows as bf16 [384 x n_embd]: the release's rows, and the
// same rows rounded once more by a 16-bit pack. The list holds only for these weights
static const struct { int layer; const char * published; const char * rounded; } DSV41_NON_BOS_GATES[] = {
    { 15, "1797c19afa3953b49513308c5a611278", "621e40caa3b54d7208ec139a939a99e9" },
    { 16, "c638227fb13fc4a1fca3d75712e8d9be", "bc39630320630eb4e0da94a696b65fdc" },
    { 18, "6b2d3d0f29752e455cc0dcc0cc645d39", "19f6731c21dc4b63434de96069141e47" },
    { 20, "87fefa0056ab93c668d04e408eec54ac", "8e1164e734acf80a44b8930c20d058d3" },
    { 21, "9e5d9bf2f5b89c4b804fe13b4099b848", "10527ac74d0f1901a4bd7d38557bd250" },
    { 22, "06b5fb0f735d994a52df7ca074ad9597", "a24b3ea1b2132dc2a28afd21b79f9d38" },
    { 23, "0aff3dc7a88a36a93ddd3978597c52a6", "13966c0a9500aeeacf6ce2f984e9bd44" },
    { 24, "eebb459b4dbcdf1aa5bdf8b62c611be8", "df254263abc03a728775575f783b9aba" },
    { 25, "f95e07e1d5d05d952fe2d019a7b49202", "a0821c7dbc10af6a9a9f8ff702097a3f" },
    { 26, "3e44db1df7b1dd4f0383cc07f0b389bd", "a3d61d570dcfd67d284d8a3527d84c16" },
    { 27, "2b83cad5abb8c87105d0ae1d569ebbb4", "5461fff1cefabe8791d3bbd0d9ebd903" },
    { 28, "5ae53b0bcc6e51365a0f3bccc4c78526", "2208ac96d1d471d788085527f306efbc" },
    { 29, "df6ee72cb7355429eea69f870d54d56c", "f4341dbeae49b8b29fd3ea6c3866c69b" },
    { 30, "be6e63d3a6df116f86a8e3c2dcbb4e5c", "be2491f83d47a774db1f904c43d3c075" },
    { 31, "9020dc2ba34637a99292883c1a088f60", "d0b5fb5fd6c7e1e77633e58d13d746cb" },
    { 33, "7b960bea1f8f22720261c81b7e76e891", "e2376ae51bb756d03c746f5feb995d01" },
    { 34, "7f95ed049cdd05da2c6ddd069c6b701b", "b942d96683f73c7e1057fcd4f419ba9d" },
    { 35, "fdfb4479b6d9ecb2f940ed5c4551e56c", "3cd9d42a1e41cef02abc4fd1da1ab8bf" },
    { 37, "0c12234f630674ae681a95cf4f6e8ade", "2f2db91b704c96fefbbfae09e65360e6" },
};

// LLAMA_DSV4_NON_BOS_GUARD=1: the 1214 list, gate rows checked before the first graph.
// LLAMA_DSV4_NON_BOS_GUARD_PAIRS=layer:expert,... replaces the list and skips the check (tests)
void llama_model_deepseek41::non_bos_setup() {
    const char * on = getenv("LLAMA_DSV4_NON_BOS_GUARD");
    if (on == nullptr || atoi(on) == 0) {
        return;
    }
    const int64_t n_layer  = hparams.n_layer();
    const int64_t n_expert = hparams.n_expert;

    std::vector<std::pair<int, int>> pairs;
    if (const char * v = getenv("LLAMA_DSV4_NON_BOS_GUARD_PAIRS")) {
        const std::string list = v;
        for (size_t at = 0; at < list.size();) {
            size_t end = list.find(',', at);
            end = end == std::string::npos ? list.size() : end;
            const std::string item = list.substr(at, end - at);
            int l = -1;
            int e = -1;
            if (sscanf(item.c_str(), "%d:%d", &l, &e) != 2 || l < 0 || l >= n_layer || e < 0 || e >= n_expert) {
                throw std::runtime_error(format("LLAMA_DSV4_NON_BOS_GUARD_PAIRS: bad pair '%s'", item.c_str()));
            }
            pairs.emplace_back(l, e);
            at = end + 1;
        }
        LLAMA_LOG_WARN("%s: non-BOS guard on %zu given experts, gate rows not checked\n", __func__, pairs.size());
    } else {
        if (n_expert != 384 || n_layer < 38) {
            throw std::runtime_error(format("LLAMA_DSV4_NON_BOS_GUARD: needs DeepSeek-V4.1-Flash-1214 (384 experts, "
                    "38+ layers), this model has %" PRId64 " experts and %" PRId64 " layers", n_expert, n_layer));
        }
        for (const auto & p : DSV41_NON_BOS_EXPERTS) {
            pairs.emplace_back(p.layer, p.expert);
        }
        non_bos_verify = true;
    }

    non_bos_col.assign(n_layer, -1);
    for (const auto & [l, e] : pairs) {
        if (non_bos_col[l] < 0) {
            non_bos_col[l] = non_bos_n_cols++;
            non_bos_bias.resize((size_t) non_bos_n_cols*n_expert, 0.0f);
        }
        non_bos_bias[(size_t) non_bos_col[l]*n_expert + e] = -10000.0f;
    }
    LLAMA_LOG_INFO("%s: non-BOS guard: %zu experts in %d layers\n", __func__, pairs.size(), non_bos_n_cols);
}

void llama_model_deepseek41::non_bos_check() const {
    if (!non_bos_verify) {
        return;
    }
    std::call_once(non_bos_once, [&] {
        // one form for every layer: a pack holds the release's rows or the rounded ones, never a mix
        int form = -1;
        for (const auto & g : DSV41_NON_BOS_GATES) {
            const ggml_tensor * t = layers[g.layer].ffn_gate_inp;
            if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_BF16) {
                throw std::runtime_error(format("LLAMA_DSV4_NON_BOS_GUARD: layer %d router is %s, not F32 or BF16",
                        g.layer, ggml_type_name(t->type)));
            }
            const size_t n = ggml_nelements(t);
            std::vector<uint16_t> rows(n);
            if (t->type == GGML_TYPE_BF16) {
                ggml_backend_tensor_get(t, rows.data(), 0, n*sizeof(uint16_t));
            } else {
                std::vector<float> f(n);
                ggml_backend_tensor_get(t, f.data(), 0, n*sizeof(float));
                for (size_t i = 0; i < n; ++i) {
                    rows[i] = ggml_fp32_to_bf16(f[i]).bits;
                }
            }
            const std::string sum = hash_sha256_hex(rows.data(), n*sizeof(uint16_t)).substr(0, 32);
            const int f = sum == g.published ? 0 : sum == g.rounded ? 1 : -1;
            if (f < 0 || (form >= 0 && f != form)) {
                throw std::runtime_error(format("LLAMA_DSV4_NON_BOS_GUARD: layer %d router rows are not "
                        "DeepSeek-V4.1-Flash-1214's (sha256 %s), the expert list does not apply", g.layer, sum.c_str()));
            }
            form = f;
        }
        LLAMA_LOG_INFO("%s: non-BOS guard: router rows match DeepSeek-V4.1-Flash-1214 (%s)\n", __func__,
                form == 0 ? "release rows" : "rounded rows");
    });
}

std::unique_ptr<llm_graph_context> llama_model_deepseek41::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        throw std::runtime_error("DeepSeek-V4.1 has no MTP graph: its DSpark draft is a separate DFLASH GGUF "
                "(convert_hf_to_gguf.py --dspark), used with --spec-type draft-dspark");
    }
    return std::make_unique<graph>(params);
}

// Engram n-gram hash (engram.py NgramHashState.forward)
int llama_model_deepseek41::engram_index(int il) const {
    if (hparams.ple_n_heads == 0 || !hparams.is_ple(il)) {
        return -1;
    }
    int e = 0;
    for (int j = 0; j < il; ++j) {
        e += hparams.is_ple(j);
    }
    return e;
}

void llama_model_deepseek41::engram_hash(int e, const llama_ubatch & ubatch, const std::vector<llama_token> & prev, std::vector<int32_t> & out) const {
    const int64_t n_prev = hparams.ple_ngram_size - 1;
    const int64_t n_cols = hparams.ple_n_heads;

    out.resize(ubatch.n_tokens*n_cols);
    for (int64_t i = 0; i < ubatch.n_tokens; ++i) {
        const bool is_embd = !ubatch.token || (ubatch.is_mixed() && ubatch.type[i]);
        engram_hash_one(e, is_embd ? -1 : ubatch.token[i], prev.data() + i*n_prev, ubatch.pos[i], out.data() + i*n_cols);
    }
}

void llama_model_deepseek41::engram_hash_one(int e, llama_token tok, const llama_token * prev, llama_pos pos, int32_t * out) const {
    const int64_t n_gram = hparams.ple_ngram_size;
    const int64_t n_prev = n_gram - 1;
    const int64_t n_head = hparams.ple_heads_per_ngram;
    const int64_t n_cols = hparams.ple_n_heads;

    const uint64_t * mult   = hparams.ple_layer_multipliers.data() + (size_t) e*n_gram;
    const uint32_t * primes = hparams.ple_head_vocab_sizes.data()  + (size_t) e*n_cols;
    const int64_t    pad    = engram_token_map[hparams.engram_pad_id];
    const uint32_t * offs   = hparams.ple_head_offsets.data()      + (size_t) e*n_cols;

    const auto cid = [&](llama_token t) -> int64_t {
        return t < 0 || t >= (llama_token) engram_token_map.size() ? DSV41_ENGRAM_DEAD : engram_token_map[t];
    };

    uint64_t toks[LLAMA_MAX_PLE_NGRAM];
    GGML_ASSERT(n_gram <= LLAMA_MAX_PLE_NGRAM);
    // shift 0 is the token itself; once a shift is blocked (sequence start or dead token) every longer one is too
    int64_t c = cid(tok);
    bool blocked = c == DSV41_ENGRAM_DEAD;
    toks[0] = blocked ? pad : c;
    for (int64_t s = 1; s < n_gram; ++s) {
        c = pos - s < 0 ? DSV41_ENGRAM_DEAD : cid(prev[n_prev - s]);
        blocked = blocked || c == DSV41_ENGRAM_DEAD;
        toks[s] = blocked ? pad : c;
    }

    uint64_t rolling = toks[0]*mult[0];
    for (int64_t o = 1; o < n_gram; ++o) {
        rolling ^= toks[o]*mult[o];
        for (int64_t h = 0; h < n_head; ++h) {
            const int64_t col = (o - 1)*n_head + h;
            out[col] = (int32_t) (rolling % primes[col] + offs[col]);
        }
    }
}

// llama_ple_hint for deepseek41: the announced positions' rows of every module, read ahead into the row cache
// ([engram-direct]) or, from the mapped table, advised ahead (LLAMA_ENGRAM_AHEAD)
void llama_deepseek41_ple_hint(const llama_model & model, llama_pos pos0, const llama_token * tokens, int32_t n, int32_t n_lead) {
    const auto & m = static_cast<const llama_model_deepseek41 &>(model);
    const bool advise = !model.ple_cache && model.can_prefetch.count(model.per_layer_tok_embd) && llama_prefetch_ahead_enabled();
    if (!model.ple_cache && !advise) {
        return;
    }
    const int64_t n_prev = m.hparams.ple_ngram_size - 1;
    const int64_t n_cols = m.hparams.ple_n_heads;
    // a position needs its predecessors in the hint, unless they fall before the sequence start
    const int64_t first = std::max<int64_t>(n_lead, pos0 == 0 ? 0 : n_prev);
    if (n_cols == 0 || first >= n) {
        return;
    }
    std::vector<int32_t>     ids((size_t) (n - first) * n_cols * m.hparams.ple_n_modules);
    std::vector<llama_token> prev(n_prev);
    size_t at = 0;
    for (int e = 0; e < (int) m.hparams.ple_n_modules; ++e) {
        for (int64_t i = first; i < n; ++i) {
            for (int64_t s = 1; s <= n_prev; ++s) {
                prev[n_prev - s] = i - s >= 0 ? tokens[i - s] : LLAMA_TOKEN_NULL;
            }
            m.engram_hash_one(e, tokens[i], prev.data(), pos0 + (llama_pos) i, ids.data() + at);
            at += n_cols;
        }
    }
    if (advise) {
        llama_prefetch_rows_ahead(model.per_layer_tok_embd, ids.data(), ids.size());
    } else {
        model.ple_warm(ids.data(), ids.size());
    }
}

static std::vector<uint8_t> pruning_helper(const llama_ubatch & ubatch, const llama_kv_cache_dsv4_context * mctx, int64_t keep_window) {
    const auto & output_pos = mctx->get_output_pos();
    if (!output_pos.empty()) {
        std::vector<uint8_t> res(ubatch.n_tokens);
        for (uint32_t t = 0; t < ubatch.n_tokens; t++) {
            for (int s = 0; s < ubatch.n_seq_id[t]; s++) {
                const llama_seq_id seq_id = ubatch.seq_id[t][s];
                res[t] |= ((int64_t) output_pos[seq_id] - (int64_t) ubatch.pos[t] < keep_window);
            }
        }
        return res;
    }
    return std::vector<uint8_t>(ubatch.n_tokens, 1);
}

static int64_t get_n_slice_rows(int64_t n_stream, int64_t n_slice_tokens, const std::vector<uint8_t> & keep) {
    int64_t n_slice_rows = 0;
    for (int64_t s = 0; s < n_stream; ++s) {
        int64_t first_kept = n_slice_tokens;
        for (int64_t t = 0; t < n_slice_tokens; ++t) {
            if (keep[s * n_slice_tokens + t] != 0) {
                first_kept = t;
                break;
            }
        }
        n_slice_rows = std::max(n_slice_rows, n_slice_tokens - first_kept);
    }
    return n_slice_rows;
}

static bool has_pruned_prefix(const llama_ubatch & ubatch, const llama_kv_cache_dsv4_context * mctx, int64_t keep_window) {
    const auto & output_pos = mctx->get_output_pos();
    const auto & p_min      = mctx->get_p_min();
    if (output_pos.empty() || p_min.empty()) {
        return false;
    }
    for (uint32_t t = 0; t < ubatch.n_tokens; ++t) {
        for (int s = 0; s < ubatch.n_seq_id[t]; ++s) {
            const llama_seq_id seq_id = ubatch.seq_id[t][s];
            if (p_min[seq_id] != INT32_MAX && output_pos[seq_id] != INT32_MAX) {
                if ((int64_t) output_pos[seq_id] - (int64_t) p_min[seq_id] >= keep_window) {
                    return true;
                }
            }
        }
    }
    return false;
}

// cand_pin: +1e30 on the block with the newest compressed row of each query, so a partly filled block is always kept; the reference uses +inf, but a finite pin keeps fully masked blocks at -inf instead of NaN
class llm_graph_input_dsv41 : public llm_graph_input_i {
public:
    llm_graph_input_dsv41(const llama_model_deepseek41 & model, const llama_kv_cache_dsv4_context * mctx, bool prune_enabled, int64_t n_slice_rows, bool has_outputs) :
        model(model), mctx(mctx), prune_enabled(prune_enabled), n_slice_rows(n_slice_rows), has_outputs(has_outputs) {}

    void set_input(const llama_ubatch * ubatch) override;
    bool can_reuse(const llm_graph_params & params) override;

    std::vector<ggml_tensor *> engram_ids;
    ggml_tensor * engram_keep = nullptr;    // 0 for embedding (image) tokens; only in mixed ubatches
    ggml_tensor * non_bos      = nullptr;   // [n_tokens] 1 for rows at position != 0 (LLAMA_DSV4_NON_BOS_GUARD)
    ggml_tensor * non_bos_bias = nullptr;   // [n_expert, n_cols] the guarded experts' -10000 per layer column
    ggml_tensor * cand_pin = nullptr;
    bool cand_csa = false;

    ggml_tensor * inp_prune_keep = nullptr;
    ggml_tensor * full_k_idxs    = nullptr;
    ggml_tensor * out_k_idxs     = nullptr;
    ggml_tensor * full_raw_mask  = nullptr;
    ggml_tensor * out_raw_mask   = nullptr;

    const llama_model_deepseek41 & model;
    const llama_kv_cache_dsv4_context * mctx;

private:
    const llama_kv_cache_dsv4_context::comp_plan & cand_plan(const llama_ubatch & ubatch) const {
        return cand_csa ? mctx->get_csa_plan(ubatch) : mctx->get_hca_plan(ubatch);
    }
    bool prune_enabled;
    int64_t n_slice_rows;
    bool has_outputs;
};

void llm_graph_input_dsv41::set_input(const llama_ubatch * ubatch) {
    int64_t hp_t = llama_hp_active ? ggml_time_us() : 0;
    if (!engram_ids.empty()) {
        // a token shared by several sequences has the same history in each, so its first sequence resolves it
        std::vector<llama_token> prev;
        mctx->get_raw()->get_prev_tokens(*ubatch, model.hparams.ple_ngram_size - 1, prev);
        // hash all Engram layers first so a lazily read table gets one batched readahead before the first gather
        std::vector<std::vector<int32_t>> ids(engram_ids.size());
        std::vector<int32_t> all;
        for (size_t e = 0; e < engram_ids.size(); ++e) {
            model.engram_hash((int) e, *ubatch, prev, ids[e]);
            all.insert(all.end(), ids[e].begin(), ids[e].end());
        }
        llama_hp_lap(hp_t, "engram hash");
        if (model.ple_cache) {
            // [engram-direct] every module's rows in one batch of reads; the ids become cache slots
            model.ple_map(all.data(), all.size(), ubatch->n_tokens);
            size_t at = 0;
            for (auto & v : ids) {
                std::copy_n(all.data() + at, v.size(), v.data());
                at += v.size();
            }
            model.ple_launch(); // the next batch's announced rows, read during this one
        } else if (model.can_prefetch.count(model.per_layer_tok_embd)) {
            llama_prefetch_rows(model.per_layer_tok_embd, all.data(), all.size());
        }
        llama_hp_lap(hp_t, "engram prefetch");
        for (size_t e = 0; e < engram_ids.size(); ++e) {
            if (engram_ids[e]->buffer) {
                ggml_backend_tensor_set(engram_ids[e], ids[e].data(), 0, ids[e].size()*sizeof(int32_t));
            }
        }
    }

    llama_hp_lap(hp_t, "engram set");

    if (non_bos && non_bos->buffer) {
        std::vector<float> rows(ubatch->n_tokens);
        for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
            rows[i] = ubatch->pos[i] != 0 ? 1.0f : 0.0f;
        }
        ggml_backend_tensor_set(non_bos, rows.data(), 0, rows.size()*sizeof(float));
    }
    if (non_bos_bias && non_bos_bias->buffer) {
        ggml_backend_tensor_set(non_bos_bias, model.non_bos_bias.data(), 0, ggml_nbytes(non_bos_bias));
    }

    // embedding (image) tokens are hashed DEAD and get no Engram contribution (gate 0)
    if (engram_keep && engram_keep->buffer) {
        std::vector<float> keep(ubatch->n_tokens);
        for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
            const bool is_embd = !ubatch->token || (ubatch->is_mixed() && ubatch->type[i]);
            keep[i] = is_embd ? 0.0f : 1.0f;
        }
        ggml_backend_tensor_set(engram_keep, keep.data(), 0, keep.size()*sizeof(float));
    }

    if (cand_pin && cand_pin->buffer) {
        const auto & plan = cand_plan(*ubatch);
        const int64_t n_blk = cand_pin->ne[0];
        const int64_t bs    = model.hparams.dsv41_cand_block_size;
        GGML_ASSERT((int64_t) plan.n_visible.size() == (int64_t) ubatch->n_tokens);
        // [input-threads] a host buffer is filled in place by row ranges, see llama_input_threads()
        if (const int n_threads = llama_input_threads(); n_threads > 0 && ggml_backend_buffer_is_host(cand_pin->buffer)) {
            float * data = (float *) cand_pin->data;
            llama_parallel_rows(ubatch->n_tokens, n_threads, [&](int64_t r0, int64_t r1) {
                std::fill_n(data + r0*n_blk, (r1 - r0)*n_blk, 0.0f);
                for (int64_t i = r0; i < r1; ++i) {
                    const int64_t nv = plan.n_visible[i];
                    if (nv > 0) {
                        GGML_ASSERT((nv - 1)/bs < n_blk);
                        data[i*n_blk + (nv - 1)/bs] = 1e30f;
                    }
                }
            });
        } else {
        std::vector<float> pin(n_blk*ubatch->n_tokens, 0.0f);
        for (int64_t i = 0; i < (int64_t) ubatch->n_tokens; ++i) {
            const int64_t nv = plan.n_visible[i];
            if (nv > 0) {
                GGML_ASSERT((nv - 1)/bs < n_blk);
                pin[i*n_blk + (nv - 1)/bs] = 1e30f;
            }
        }
        ggml_backend_tensor_set(cand_pin, pin.data(), 0, pin.size()*sizeof(float));
        }
    }

    llama_hp_lap(hp_t, "keep+cand_pin");

    if (out_k_idxs || out_raw_mask) {
        const int64_t n_stream       = mctx->get_csa_plan(*ubatch).n_stream;
        const int64_t n_slice_tokens = ubatch->n_tokens / n_stream;
        const int64_t offset         = n_slice_tokens - n_slice_rows;

        std::vector<int32_t> take;
        std::vector<int32_t> keep_out;
        take.reserve(n_stream * n_slice_rows);

        for (int64_t s = 0; s < n_stream; ++s) {
            const int64_t base = s * n_slice_tokens;
            for (int64_t t = offset; t < n_slice_tokens; ++t) {
                const int32_t i = (int32_t) (base + t);
                if (ubatch->output && ubatch->output[i]) {
                    keep_out.push_back((int32_t) take.size());
                }
                take.push_back(i);
            }
        }

        if (inp_prune_keep && inp_prune_keep->buffer) {
            GGML_ASSERT(keep_out.size() == (size_t) inp_prune_keep->ne[0]);
            ggml_backend_tensor_set(inp_prune_keep, keep_out.data(), 0, keep_out.size() * sizeof(int32_t));
        }

        // inp_dsv4 runs before inp41 in res->inputs, so full_k_idxs is already populated on host
        if (out_k_idxs && out_k_idxs->buffer) {
            GGML_ASSERT(full_k_idxs && full_k_idxs->buffer && ggml_backend_buffer_is_host(full_k_idxs->buffer));
            const int64_t * k_src = (const int64_t *) full_k_idxs->data;
            std::vector<int64_t> k_dst(take.size());
            for (size_t j = 0; j < take.size(); ++j) {
                k_dst[j] = k_src[take[j]];
            }
            ggml_backend_tensor_set(out_k_idxs, k_dst.data(), 0, k_dst.size() * sizeof(int64_t));
        }

        // inp_dsv4 runs before inp41 in res->inputs, so full_raw_mask is already populated on host
        if (full_raw_mask && out_raw_mask && out_raw_mask->buffer) {
            GGML_ASSERT(full_raw_mask->buffer && ggml_backend_buffer_is_host(full_raw_mask->buffer));
            const int64_t n_kv      = full_raw_mask->ne[0];
            const size_t  row_bytes = n_kv * ggml_element_size(full_raw_mask);
            const auto  * src       = (const uint8_t *) full_raw_mask->data;
            std::vector<uint8_t> packed(take.size() * row_bytes);

            for (size_t j = 0; j < take.size(); ++j) {
                memcpy(packed.data() + j * row_bytes, src + take[j] * row_bytes, row_bytes);
            }

            const int64_t keep_window = (int64_t) model.hparams.n_swa + (int64_t) mctx->get_n_rs_seq();
            const auto & output_pos   = mctx->get_output_pos();
            const auto & p_min        = mctx->get_p_min();
            if (!output_pos.empty() && !p_min.empty()) {
                std::unordered_map<llama_seq_id, std::vector<uint32_t>> seq_masked_cols;
                for (size_t j = 0; j < take.size(); ++j) {
                    const llama_seq_id seq_id = ubatch->seq_id[take[j]][0];
                    auto [it, inserted] = seq_masked_cols.try_emplace(seq_id);
                    if (inserted && p_min[seq_id] != INT32_MAX && output_pos[seq_id] != INT32_MAX) {
                        const int64_t p_end = (int64_t) output_pos[seq_id] - keep_window + 1;
                        if (p_min[seq_id] < p_end) {
                            // Masking happens only on the current batch's pruned tokens, the tokens from earlier batch still remain visible.
                            // Because of this, the final logits may differ in case of different batch sizes.
                            mctx->get_raw()->get_cells_in_pos_range(seq_id, p_min[seq_id], (llama_pos) p_end, (uint32_t) n_kv, it->second);
                        }
                    }
                    const auto & cols = it->second;
                    if (out_raw_mask->type == GGML_TYPE_F16) {
                        auto * dst_row = ((ggml_fp16_t *) packed.data()) + j * n_kv;
                        const ggml_fp16_t neg_inf = ggml_fp32_to_fp16(-INFINITY);
                        for (uint32_t col : cols) {
                            dst_row[col] = neg_inf;
                        }
                    } else {
                        auto * dst_row = ((float *) packed.data()) + j * n_kv;
                        for (uint32_t col : cols) {
                            dst_row[col] = -INFINITY;
                        }
                    }
                }
            }

            ggml_backend_tensor_set(out_raw_mask, packed.data(), 0, packed.size());
        }
    }
    llama_hp_lap(hp_t, "pruned idxs+mask");
}

bool llm_graph_input_dsv41::can_reuse(const llm_graph_params & params) {
    mctx = static_cast<const llama_kv_cache_dsv4_context *>(params.mctx);

    bool res = true;
    for (auto * t : engram_ids) {
        res &= t->ne[0] == (int64_t) model.hparams.ple_n_heads*params.ubatch.n_tokens;
    }
    res &= (engram_keep != nullptr) == (!engram_ids.empty() && params.ubatch.has_embd());
    if (engram_keep) {
        res &= engram_keep->ne[2] == (int64_t) params.ubatch.n_tokens;
    }
    if (non_bos) {
        res &= non_bos->ne[0] == (int64_t) params.ubatch.n_tokens;
    }
    if (cand_pin) {
        const auto & plan = cand_plan(params.ubatch);
        const int64_t bs = model.hparams.dsv41_cand_block_size;
        res &= plan.n_kv > 0 && cand_pin->ne[0] == (plan.n_kv + bs - 1)/bs;
        res &= cand_pin->ne[1]*cand_pin->ne[3] == (int64_t) params.ubatch.n_tokens;
    }

    int64_t n_stream = mctx->get_csa_plan(params.ubatch).n_stream;
    if (n_stream <= 0 || params.ubatch.n_tokens % n_stream != 0) {
        return false;
    }
    const int64_t n_slice_tokens = params.ubatch.n_tokens / n_stream;
    const int64_t keep_window    = (int64_t) model.hparams.n_swa + (int64_t) mctx->get_n_rs_seq();
    int64_t n_slice_rows_new     = n_slice_tokens;
    bool new_can_prune = prune_enabled && mctx->get_raw()->get_n_write() == params.ubatch.n_tokens;
    if (new_can_prune) {
        const auto keep = pruning_helper(params.ubatch, mctx, keep_window);
        n_slice_rows_new = get_n_slice_rows(n_stream, n_slice_tokens, keep);
    }
    res &= (this->n_slice_rows == n_slice_rows_new);

    const bool need_raw_mask_new = new_can_prune && n_slice_rows_new > 0 &&
            (n_slice_rows_new < n_slice_tokens || has_pruned_prefix(params.ubatch, mctx, keep_window));
    res &= ((out_raw_mask != nullptr) == need_raw_mask_new);

    res &= (this->has_outputs == (params.n_outputs > 0));
    if (inp_prune_keep) {
        res &= (inp_prune_keep->ne[0] == params.n_outputs);
    }

    return res;
}

ggml_tensor * llama_model_deepseek41::graph::build_engram(
        const llama_model_deepseek41 & model,
        ggml_tensor * x,
        ggml_tensor * rows,
        ggml_tensor * keep,
        int il) const {
    const auto & layer = model.layers[il];
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = x->ne[2];

    GGML_ASSERT(rows->ne[0] == (int64_t) (hparams.ple_head_dim*hparams.ple_n_heads) && rows->ne[1] == nt);

    ggml_tensor * kv = build_lora_mm(layer.engram_kv, rows);
    cb(kv, "engram_kv", il);

    ggml_tensor * key   = ggml_cont(ctx0, ggml_view_3d(ctx0, kv, n_embd, hc, nt, ggml_row_size(kv->type, n_embd), kv->nb[1], 0));
    ggml_tensor * value = ggml_cont(ctx0, ggml_view_3d(ctx0, kv, n_embd, 1,  nt, ggml_row_size(kv->type, n_embd), kv->nb[1],
            ggml_row_size(kv->type, hc*n_embd)));

    // quantized copy has no binary-op kernel
    ggml_tensor * egate = ggml_is_quantized(layer.engram_gate->type) ? ggml_cast(ctx0, layer.engram_gate, GGML_TYPE_F32) : layer.engram_gate;
    ggml_tensor * dot = ggml_mul(ctx0, ggml_mul(ctx0, ggml_rms_norm(ctx0, x, norm_rms_eps), ggml_rms_norm(ctx0, key, norm_rms_eps)), egate);
    dot = ggml_scale(ctx0, ggml_sum_rows(ctx0, dot), 1.0f/sqrtf((float) n_embd));
    cb(dot, "engram_dot", il);

    // sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot)); sign(0) = +1 as in copysign
    ggml_tensor * mag  = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_abs(ctx0, dot), 1e-6f, INFINITY));
    ggml_tensor * sign = ggml_scale_bias(ctx0, ggml_step(ctx0, ggml_neg(ctx0, dot)), -2.0f, 1.0f);
    ggml_tensor * gate = ggml_sigmoid(ctx0, ggml_mul(ctx0, mag, sign));
    if (keep) {
        gate = ggml_mul(ctx0, gate, keep);
    }
    cb(gate, "engram_gate", il);

    return ggml_add(ctx0, x, ggml_mul(ctx0, ggml_repeat_4d(ctx0, value, n_embd, hc, nt, 1), gate));
}

std::vector<llama_model_deepseek41::graph::attn_chunk_t> llama_model_deepseek41::graph::attn_chunks(int64_t n_tok, int64_t n_stream) const {
    std::vector<attn_chunk_t> res;
    // about 16 chunks per layer at most: each adds ~20 graph nodes
    if (attn_chunk <= 0 || n_tok*n_stream <= attn_chunk || n_stream > 16) {
        return res;
    }
    const int64_t rows = std::clamp<int64_t>(std::max(attn_chunk, (n_tok*n_stream + 15)/16), 1, n_tok);
    if (rows == n_tok && n_stream == 1) {
        return res;
    }
    for (int64_t s = 0; s < n_stream; ++s) {
        for (int64_t t0 = 0; t0 < n_tok; t0 += rows) {
            res.push_back({ s, t0, std::min(rows, n_tok - t0) });
        }
    }
    return res;
}

ggml_tensor * llama_model_deepseek41::graph::sel_mask_with_window(ggml_tensor * raw_mask, ggml_tensor * kq_mask_c, ggml_tensor * top_k, int il) {
    static const bool pre = [] {
        const char * v = getenv("LLAMA_DSV4_MASK_PRE");
        return v && atoi(v) > 0;
    }();
    if (pre && cparams.fused_top_k_mask && raw_mask->type == kq_mask_c->type) {
        // [window | selection] in one write: the selection op copies the window cells in front, no concat
        top_k = ggml_reshape_4d(ctx0, top_k, top_k->ne[0], kq_mask_c->ne[1], kq_mask_c->ne[2], kq_mask_c->ne[3]);
        ggml_tensor * cur = ggml_top_k_mask_pre(ctx0, raw_mask, kq_mask_c, top_k);
        res->add_fused_node({LLM_FUSED_OP_TOP_K_MASK, cur, il});
        return cur;
    }
    ggml_tensor * sel_mask = build_top_k_mask(kq_mask_c, top_k, "comp_top_k_mask", il);
    return ggml_concat(ctx0, raw_mask, sel_mask, 0);
}

ggml_tensor * llama_model_deepseek41::graph::comp_mask(const llm_graph_input_dsv4::comp_input & ci, int il) {
    if (!ci.kq_lim) {
        return ci.kq_mask;
    }
    // one mask per device that reads it: built from the row limits there, never copied between devices
    ggml_tensor *& m = dev_mask_of[{ ci.kq_lim, model.dev_layer(il) }];
    if (!m) {
        m = ggml_lim_mask(ctx0, ci.kq_lim, ci.kq_mask->ne[0], ci.kq_mask->type);
        cb(m, "dsv4_dev_mask", il);
    }
    return m;
}

ggml_tensor * llama_model_deepseek41::graph::input_rows(ggml_tensor * t, const attn_chunk_t & c) {
    // contiguous, and one view per chunk for all layers: the scheduler copies a view of a host input whole, with its
    // strides, at the start of the split
    GGML_ASSERT(t->ne[2] == 1 && c.t0 + c.nc <= t->ne[1] && c.s < t->ne[3]);
    ggml_tensor *& v = input_rows_of[{ t, c.s, c.t0, c.nc }];
    if (!v) {
        v = ggml_view_4d(ctx0, t, t->ne[0], c.nc, 1, 1, t->nb[1], t->nb[1]*c.nc, t->nb[1]*c.nc, c.s*t->nb[3] + c.t0*t->nb[1]);
    }
    return v;
}

ggml_tensor * llama_model_deepseek41::graph::build_attention41(
        const llama_model_deepseek41 & model,
        llm_graph_input_dsv4 * inp_dsv4,
        ggml_tensor * cur,
        ggml_tensor * inp_pos,
        ggml_tensor * cand_pin,
        int il) {
    const auto & layer = model.layers[il];
    llm_graph_input_dsv4_raw * inp_attn = inp_dsv4->get_raw();

    const int64_t n_embd_head      = hparams.n_embd_head_k();
    const int64_t n_embd_head_rope = hparams.n_rot();
    const int64_t n_embd_head_nope = n_embd_head - n_embd_head_rope;
    const int64_t n_groups         = hparams.dsv4_o_group_count;
    const int64_t o_lora_rank      = hparams.dsv4_o_lora_rank;
    const int64_t n_idx_embd       = hparams.indexer_head_size;
    const int64_t n_idx_head       = hparams.indexer_n_head;
    const int64_t nt               = cur->ne[1];
    const float   kq_scale         = 1.0f/sqrtf(float(n_embd_head));
    const int64_t ratio            = hparams.dsv4_compress_ratios[il];

    const bool    comp_rope     = ratio != 0;
    const float   freq_base_l   = comp_rope ? hparams.dsv4_compress_rope_base : freq_base;
    const float   freq_scale_l  = comp_rope ? freq_scale : 1.0f;
    const float   ext_factor_l  = comp_rope ? ext_factor : 0.0f;
    const float   attn_factor_l = dsv4_rope_attn_factor(freq_scale_l, ext_factor_l);
    const float   beta_fast_l   = comp_rope ? beta_fast : 0.0f;
    const float   beta_slow_l   = comp_rope ? beta_slow : 0.0f;
    const int32_t n_ctx_orig_l  = comp_rope ? n_ctx_orig : 0;

    const auto rope = [&](ggml_tensor * t, ggml_tensor * pos, int64_t n_nope) {
        t = ggml_rope_ext(ctx0, t, pos, nullptr, n_embd_head_rope, rope_type, n_ctx_orig_l,
                freq_base_l, freq_scale_l, ext_factor_l, attn_factor_l, beta_fast_l, beta_slow_l);
        return ggml_rope_set_offset(t, n_nope);
    };

    ggml_tensor * qr = build_norm(build_lora_mm(layer.wq_a, cur), layer.attn_q_a_norm, nullptr, LLM_NORM_RMS, il);
    cb(qr, "qr_norm", il);

    ggml_tensor * q = ggml_reshape_3d(ctx0, build_lora_mm(layer.wq_b, qr), n_embd_head, n_head, nt);
    q = rope(q, inp_pos, n_embd_head_nope);
    cb(q, "q", il);

    ggml_tensor * kv = build_norm(build_lora_mm(layer.wkv, cur), layer.attn_kv_norm, nullptr, LLM_NORM_RMS, il);
    kv = rope(ggml_reshape_3d(ctx0, kv, n_embd_head, 1, nt), inp_pos, n_embd_head_nope);
    cb(kv, "kv", il);

    const auto & ci         = ratio == 2 ? inp_dsv4->get_csa()             : inp_dsv4->get_hca();
    const auto * comp_ctx   = ratio == 2 ? inp_dsv4->mctx->get_csa()       : inp_dsv4->mctx->get_hca();
    const auto * comp_state = ratio == 2 ? inp_dsv4->mctx->get_csa_state() : inp_dsv4->mctx->get_hca_state();

    const int32_t rd = inp_dsv4->mctx->get_comp_read_layer(il);

    if (ratio != 0) {
        GGML_ASSERT(hparams.dsv41_kv_src[il] >= 0 && (int64_t) comp_state->get_ratio() == ratio);

        if (hparams.dsv41_kv_src[il] == il && ci.state_pos) {
            ggml_tensor * state_kv    = build_lora_mm(layer.attn_comp_wkv, cur);
            ggml_tensor * state_score = ratio > 1 ? build_lora_mm(layer.attn_comp_wgate, cur) : ggml_fill(ctx0, state_kv, 0.0f);

            ggml_tensor * restored_kv    = comp_state->get_kv_all(ctx0, il);
            ggml_tensor * restored_score = comp_state->get_score_all(ctx0, il);
            if (ci.state_restore_src_idxs && ci.state_restore_dst_idxs) {
                restored_kv    = comp_state->cpy_kv   (ctx0, ggml_get_rows(ctx0, restored_kv,    ci.state_restore_src_idxs), ci.state_restore_dst_idxs, il);
                restored_score = comp_state->cpy_score(ctx0, ggml_get_rows(ctx0, restored_score, ci.state_restore_src_idxs), ci.state_restore_dst_idxs, il);
            }

            if (ci.state_write_idxs) {
                const int64_t n_blocks = ci.state_write_pos->ne[0];
                const int64_t n_state  = comp_state->get_n_rows();
                GGML_ASSERT(ci.state_read_idxs->ne[0] == ratio*n_blocks);

                ggml_tensor * src_kv    = ggml_concat(ctx0, ggml_view_2d(ctx0, restored_kv,    restored_kv->ne[0],    n_state, restored_kv->nb[1],    0), state_kv,    1);
                ggml_tensor * src_score = ggml_concat(ctx0, ggml_view_2d(ctx0, restored_score, restored_score->ne[0], n_state, restored_score->nb[1], 0), state_score, 1);

                ggml_tensor * v = ggml_get_rows(ctx0, src_kv,    ci.state_read_idxs);
                ggml_tensor * s = ggml_get_rows(ctx0, src_score, ci.state_read_idxs);
                v = ggml_cont(ctx0, ggml_permute(ctx0, ggml_reshape_3d(ctx0, v, n_embd_head, ratio, n_blocks), 1, 0, 2, 3));
                s = ggml_cont(ctx0, ggml_permute(ctx0, ggml_reshape_3d(ctx0, s, n_embd_head, ratio, n_blocks), 1, 0, 2, 3));

                ggml_tensor * comp = ggml_sum_rows(ctx0, ggml_mul(ctx0, v, ggml_soft_max(ctx0, s)));
                comp = ggml_cont(ctx0, ggml_permute(ctx0, comp, 1, 0, 2, 3));
                comp = build_norm(comp, layer.attn_comp_norm, nullptr, LLM_NORM_RMS, il);
                cb(comp, "comp_latent", il);

                // index K from the RoPE-free latent; a latent stands for the first token of its group
                ggml_tensor * ik = build_norm(build_lora_mm(layer.indexer_attn_k, comp), layer.indexer_k_norm, nullptr, LLM_NORM_RMS, il);
                ik = rope(ik, ci.state_write_pos, n_idx_embd - n_embd_head_rope);
                comp = rope(comp, ci.state_write_pos, n_embd_head_nope);

                ggml_tensor * row = ggml_concat(ctx0, comp, ik, 0);
                ggml_build_forward_expand(gf, comp_ctx->cpy_k(ctx0, row, ci.state_write_idxs, il));
                comp_row_of[il] = row;
            }

            if (ci.state_snapshot_src_idxs && ci.state_snapshot_dst_idxs) {
                ggml_tensor * snap_kv    = ggml_concat(ctx0, restored_kv,    state_kv,    1);
                ggml_tensor * snap_score = ggml_concat(ctx0, restored_score, state_score, 1);
                ggml_build_forward_expand(gf, comp_state->cpy_kv   (ctx0, ggml_get_rows(ctx0, snap_kv,    ci.state_snapshot_src_idxs), ci.state_snapshot_dst_idxs, il));
                ggml_build_forward_expand(gf, comp_state->cpy_score(ctx0, ggml_get_rows(ctx0, snap_score, ci.state_snapshot_src_idxs), ci.state_snapshot_dst_idxs, il));
            }
            ggml_build_forward_expand(gf, comp_state->cpy_kv   (ctx0, ggml_get_rows(ctx0, state_kv,    ci.state_persist_src_idxs), ci.state_persist_dst_idxs, il));
            ggml_build_forward_expand(gf, comp_state->cpy_score(ctx0, ggml_get_rows(ctx0, state_score, ci.state_persist_src_idxs), ci.state_persist_dst_idxs, il));
        }

        if (rd == il && hparams.dsv41_kv_src[il] != il && comp_row_of[hparams.dsv41_kv_src[il]]) {
            // first consumer on this device: append the source's new rows to the local mirror
            ggml_build_forward_expand(gf, comp_ctx->cpy_k(ctx0, comp_row_of[hparams.dsv41_kv_src[il]], ci.state_write_idxs, il));
        }
    }

    // [seq-gap] the ubatch's ids skip idle streams: from here the query rows cover every stream of the span
    const bool    gap  = inp_dsv4->gap_expand != nullptr;
    const int64_t nt_a = gap ? inp_dsv4->gap_expand->ne[0] : nt;
    const auto gap_a = [&](ggml_tensor * t) { return gap && t ? gap_rows(inp_dsv4, t) : t; };
    q        = gap_a(q);
    cand_pin = gap_a(cand_pin);

    ggml_tensor * out = nullptr;
    if (ratio == 0 || !ci.kq_mask) {
        // no compressed row visible yet: window only
        out = build_raw_attention(inp_attn, q, kv, layer.attn_sinks, kq_scale, il, gap_a(inp_attn->self_attn_mask.raw));
    } else {
        ggml_tensor * kq_mask_c = gap_a(comp_mask(ci, il));
        const int64_t n_comp = kq_mask_c->ne[0];

        ggml_tensor * comp_all = comp_ctx->get_k(ctx0, rd);
        GGML_ASSERT(comp_all->ne[0] == n_embd_head + n_idx_embd && n_comp <= comp_all->ne[2]);
        const int64_t n_stream = comp_all->ne[3];

        ggml_tensor * top_k = topk_of[hparams.dsv41_topk_src[il]];
        // [idx-skip] every compressed row fits in top-k: the selection is all rows. Consumers sort it or scatter it
        // into a mask, so iota gives the same bytes. The candidate source still scores, its blocks feed later layers
        const bool skip_idx = idx_skip && hparams.dsv41_topk_src[il] == il && n_comp <= (int64_t) hparams.indexer_top_k &&
                !(hparams.dsv41_cand_src == il && cand_pin);
        if (skip_idx) {
            ggml_tensor * ids = ggml_repeat_4d(ctx0, ggml_arange(ctx0, 0.0f, (float) n_comp, 1.0f), n_comp, nt_a/n_stream, 1, n_stream);
            top_k = ggml_cast(ctx0, ids, GGML_TYPE_I32);
            cb(top_k, "idx_top_k_iota", il);
            topk_of[il] = top_k;
        }
        if (hparams.dsv41_topk_src[il] == il && !skip_idx) {
            ggml_tensor * ik = ggml_view_4d(ctx0, comp_all, n_idx_embd, 1, n_comp, n_stream,
                    comp_all->nb[1], comp_all->nb[2], comp_all->nb[3], ggml_row_size(comp_all->type, n_embd_head));
            // the fused indexer reads the strided view in place, the unfused path needs it contiguous; CUDA has no same-type copy of quantized views, so dequantize them
            const bool fused_idx = sparse && kq_mask_c->type == GGML_TYPE_F16;
            if (ggml_is_quantized(ik->type) && !fused_idx) {
                ik = ggml_cast(ctx0, ik, GGML_TYPE_F32);
            } else if (!fused_idx) {
                ik = ggml_cont(ctx0, ik);
            }

            ggml_tensor * iq = ggml_reshape_3d(ctx0, build_lora_mm(layer.indexer_attn_q_b, qr), n_idx_embd, n_idx_head, nt);
            iq = gap_a(rope(iq, inp_pos, n_idx_embd - n_embd_head_rope));
            iq = ggml_view_4d(ctx0, iq, iq->ne[0], iq->ne[1], nt_a/n_stream, n_stream, iq->nb[1], iq->nb[2], iq->nb[2]*(nt_a/n_stream), 0);

            ggml_tensor * iw = gap_a(ggml_scale(ctx0, build_lora_mm(layer.indexer_proj, cur), 1.0f/sqrtf(float(n_idx_embd*n_idx_head))));
            iw = ggml_view_4d(ctx0, iw, iw->ne[0], nt_a/n_stream, 1, n_stream, iw->nb[1], iw->nb[1]*(nt_a/n_stream), iw->nb[1]*(nt_a/n_stream), 0);

            // chunk queries so the [n_ih, tokens, n_comp] scores stay near 2^26 elements (at most 64 chunks); the fused indexer runs as one chunk
            const int64_t n_tok = nt_a/n_stream;
            GGML_ASSERT(kq_mask_c->ne[1] == n_tok);
            const int64_t chunk = fused_idx ? n_tok :
                std::max({ (n_tok + 63)/64, (INT64_C(1) << 26)/(n_idx_head*n_comp*n_stream), INT64_C(1) });

            const int32_t cand_src = hparams.dsv41_cand_src;
            const bool    pick_blk = cand_src == il && cand_pin;              // level one: pick the candidate blocks
            const bool    use_blk  = cand_src >= 0 && cand_src < il && cand_sel; // level two: score inside them
            const int64_t bs       = hparams.dsv41_cand_block_size;
            const int64_t n_blk    = pick_blk || use_blk ? (n_comp + bs - 1)/bs : 0;
            GGML_ASSERT(!pick_blk || cand_pin->ne[0] == n_blk);
            GGML_ASSERT(!use_blk  || cand_n_comp == n_comp);

            ggml_tensor * ik_p = fused_idx ? nullptr : ggml_permute(ctx0, ik, 0, 2, 1, 3);
            std::vector<ggml_tensor *> parts_top_k;
            std::vector<ggml_tensor *> parts_sel;
            const auto chunks = fused_idx ? attn_chunks(n_tok, n_stream) : std::vector<attn_chunk_t>();

            // [index-tp-shard] each TP card scores half of every chunk's rows; the picks are gathered by one exact
            // reduce per layer (zero-filled F32 ids, each written by one card). Plain backends see full views.
            // a graph input is a host tensor the scheduler copies whole: its slices are views of a device copy
            const auto is_input = [](const ggml_tensor * t) { return (t->view_src ? t->view_src : t)->op == GGML_OP_NONE; };
            // LLAMA_DSV4_SHARD_SINGLE=1: single-stream ubatches only
            static const bool shard_single = [] {
                const char * v = getenv("LLAMA_DSV4_SHARD_SINGLE");
                return v != nullptr && atoi(v) != 0;
            }();
            const bool shard = index_tp_shard > 0 && !chunks.empty() && (!use_blk || n_blk*bs == n_comp) && !is_input(kq_mask_c) &&
                (!shard_single || n_stream == 1) &&
                std::all_of(chunks.begin(), chunks.end(), [&](const attn_chunk_t & c) { return c.nc >= index_tp_shard; });
            const auto sh = [&](ggml_tensor * t, int axis) {
                if (!shard) {
                    return t;
                }
                if (is_input(t)) {
                    t = ggml_cont(ctx0, t);
                    cb(t, "dsv4_dev_copy", il); // on the layer's device: a host copy would be mirrored, not split
                }
                return ggml_meta_shard(ctx0, t, axis);
            };
            ggml_tensor * z_top_k = nullptr;
            ggml_tensor * z_sel   = nullptr;
            ggml_tensor * last_top_k = nullptr;
            ggml_tensor * last_sel   = nullptr;
            if (shard) {
                const auto zeros = [&](int64_t ne0) {
                    return ggml_fill(ctx0, ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, ne0, n_tok, 1, n_stream), 0.0f);
                };
                z_top_k = zeros(std::min<int64_t>(n_comp, hparams.indexer_top_k));
                cb(z_top_k, "idx_top_k_gather", il);
                if (pick_blk) {
                    z_sel = zeros(std::min<int64_t>(hparams.dsv41_cand_topk_blocks, n_blk));
                    cb(z_sel, "cand_sel_gather", il);
                }
            }
            // this card's rows of chunk c, written into the gather target z; chained so the copies precede the reduce
            const auto put = [&](ggml_tensor * z, ggml_tensor * part, const attn_chunk_t & c, ggml_tensor *& last) {
                ggml_tensor * dst = ggml_view_4d(ctx0, z, z->ne[0], c.nc, 1, 1, z->nb[1], z->nb[1]*c.nc, z->nb[1]*c.nc,
                        c.s*z->nb[3] + c.t0*z->nb[1]);
                dst = ggml_meta_shard(ctx0, dst, 1);
                dst->src[1] = last;
                last = ggml_cpy(ctx0, part, dst);
                ggml_build_forward_expand(gf, last);
            };

            for (const auto & c : chunks) {
                const int64_t nc = c.nc;
                // one stream's rows of a computed [ne0, n_tok, 1, n_stream] tensor
                const auto rows = [&](ggml_tensor * t) {
                    return ggml_view_4d(ctx0, t, t->ne[0], nc, 1, 1, t->nb[1], t->nb[1]*nc, t->nb[1]*nc, c.s*t->nb[3] + c.t0*t->nb[1]);
                };
                // as the whole-ubatch path: a filled leaf, which takes no split state from the scores
                const auto filled = [&](int64_t ne0, int64_t ne1, float v) {
                    return ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, ne0, ne1), v);
                };

                ggml_tensor * iqc = ggml_view_4d(ctx0, iq, iq->ne[0], iq->ne[1], nc, 1, iq->nb[1], iq->nb[2], iq->nb[2]*nc, c.s*iq->nb[3] + c.t0*iq->nb[2]);
                ggml_tensor * iks = ggml_view_4d(ctx0, ik, ik->ne[0], ik->ne[1], ik->ne[2], 1, ik->nb[1], ik->nb[2], ik->nb[3], c.s*ik->nb[3]);
                ggml_tensor * score = ggml_lightning_indexer(ctx0, sh(iqc, 2), iks, sh(rows(iw), 1), sh(input_rows(kq_mask_c, c), 1));
                cb(score, "idx_score", il);

                if (pick_blk) {
                    ggml_tensor * s2 = ggml_reshape_2d(ctx0, score, n_comp, nc);
                    if (n_blk*bs != n_comp) {
                        s2 = ggml_concat(ctx0, s2, sh(filled(n_blk*bs - n_comp, nc, -INFINITY), 1), 0);
                    }
                    ggml_tensor * bmax = ggml_pool_1d(ctx0, s2, GGML_OP_POOL_MAX, bs, bs, 0);
                    bmax = ggml_add(ctx0, ggml_reshape_4d(ctx0, bmax, n_blk, nc, 1, 1), sh(input_rows(cand_pin, c), 1));
                    cb(bmax, "cand_block_score", il);
                    parts_sel.push_back(ggml_top_k(ctx0, bmax, std::min<int64_t>(hparams.dsv41_cand_topk_blocks, n_blk)));
                    if (shard) {
                        put(z_sel, parts_sel.back(), c, last_sel);
                    }
                } else if (use_blk) {
                    ggml_tensor * bsel = sh(rows(cand_sel), 1);
                    const int64_t k_b = bsel->ne[0];
                    ggml_tensor * zeros = shard ? sh(filled(k_b, nc, 0.0f), 1) : filled(1, k_b*nc, 0.0f);
                    ggml_tensor * bm;
                    if (n_blk*bs == n_comp && ggml_is_contiguous(score)) {
                        bm = ggml_cont(ctx0, ggml_view_3d(ctx0, score, 1, n_blk, nc, bs*ggml_element_size(score), score->nb[1], 0));
                        bm = ggml_fill(ctx0, bm, -INFINITY);
                    } else {
                        bm = ggml_reshape_3d(ctx0, filled(1, n_blk*nc, -INFINITY), 1, n_blk, nc);
                    }
                    bm = ggml_set_rows(ctx0, bm, ggml_reshape_3d(ctx0, zeros, 1, k_b, nc), ggml_reshape_3d(ctx0, bsel, k_b, nc, 1));
                    if (n_blk*bs == n_comp && ggml_is_contiguous(score)) {
                        bm = ggml_reshape_4d(ctx0, bm, 1, n_blk, nc, 1);
                        cb(bm, "cand_mask", il);
                        score = ggml_add(ctx0, ggml_reshape_4d(ctx0, score, bs, n_blk, nc, 1), bm);
                        score = ggml_reshape_4d(ctx0, score, n_comp, nc, 1, 1);
                    } else {
                        bm = ggml_reshape_2d(ctx0, ggml_repeat_4d(ctx0, bm, bs, n_blk, nc, 1), bs*n_blk, nc);
                        bm = ggml_reshape_4d(ctx0, ggml_cont(ctx0, ggml_view_2d(ctx0, bm, n_comp, nc, bm->nb[1], 0)), n_comp, nc, 1, 1);
                        cb(bm, "cand_mask", il);
                        score = ggml_add(ctx0, score, bm);
                    }
                }

                parts_top_k.push_back(ggml_top_k(ctx0, score, std::min<int64_t>(n_comp, hparams.indexer_top_k)));
                if (shard) {
                    put(z_top_k, parts_top_k.back(), c, last_top_k);
                }
                // finish the chunk: else a later consumer keeps every chunk's scores live
                ggml_build_forward_expand(gf, parts_top_k.back());
                if (pick_blk) {
                    ggml_build_forward_expand(gf, parts_sel.back());
                }
            }
            for (int64_t t0 = 0; t0 < n_tok && chunks.empty(); t0 += chunk) {
                const int64_t nc = std::min(chunk, n_tok - t0);
                const auto rows = [&](ggml_tensor * t) {
                    return ggml_view_4d(ctx0, t, t->ne[0], nc, 1, n_stream, t->nb[1], t->nb[2], t->nb[3], t0*t->nb[1]);
                };
                ggml_tensor * score = nullptr;
                if (fused_idx) {
                    score = ggml_lightning_indexer(ctx0, iq, ik, iw, kq_mask_c);
                } else {
                    ggml_tensor * iqc = ggml_view_4d(ctx0, iq, iq->ne[0], iq->ne[1], nc, n_stream, iq->nb[1], iq->nb[2], iq->nb[3], t0*iq->nb[2]);

                    ggml_tensor * kq = ggml_mul_mat(ctx0, ik_p, ggml_permute(ctx0, iqc, 0, 2, 1, 3));
                    kq = ggml_cont(ctx0, ggml_permute(ctx0, kq, 2, 1, 0, 3));
                    score = ggml_sum_rows(ctx0, ggml_mul(ctx0, ggml_relu(ctx0, kq), rows(iw)));
                    ggml_tensor * mask  = rows(kq_mask_c);
                    score = ggml_add(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, score, 2, 1, 0, 3)),
                            mask->type == GGML_TYPE_F32 ? mask : ggml_cast(ctx0, mask, GGML_TYPE_F32));
                }
                cb(score, "idx_score", il);

                if (pick_blk) {
                    // best position per block, pin the newest block, keep the top blocks
                    ggml_tensor * s2 = ggml_reshape_2d(ctx0, score, n_comp, nc*n_stream);
                    if (n_blk*bs != n_comp) {
                        s2 = ggml_concat(ctx0, s2, ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_blk*bs - n_comp, nc*n_stream), -INFINITY), 0);
                    }
                    ggml_tensor * bmax = ggml_pool_1d(ctx0, s2, GGML_OP_POOL_MAX, bs, bs, 0);
                    bmax = ggml_add(ctx0, ggml_reshape_4d(ctx0, bmax, n_blk, nc, 1, n_stream), rows(cand_pin));
                    cb(bmax, "cand_block_score", il);
                    parts_sel.push_back(ggml_top_k(ctx0, bmax, std::min<int64_t>(hparams.dsv41_cand_topk_blocks, n_blk)));
                } else if (use_blk) {
                    // own scores, restricted to the source's candidate blocks: 0 inside them, -inf elsewhere
                    ggml_tensor * bsel = ggml_cont(ctx0, rows(cand_sel));
                    const int64_t k_b = bsel->ne[0];
                    ggml_tensor * zeros = ggml_fill(ctx0, ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, 1, k_b, nc*n_stream, 1), 0.0f);
                    if (n_blk*bs == n_comp && ggml_is_contiguous(score)) {
                        // add the per-block mask with broadcast, in place: no [n_comp, tokens] mask tensor
                        // fill a computed node, not a new leaf: a leaf stays allocated for the whole graph
                        ggml_tensor * bm = ggml_cont(ctx0, ggml_view_3d(ctx0, score, 1, n_blk, nc*n_stream, bs*ggml_element_size(score), score->nb[1], 0));
                        bm = ggml_fill(ctx0, bm, -INFINITY);
                        bm = ggml_set_rows(ctx0, bm, zeros, ggml_reshape_3d(ctx0, bsel, k_b, nc*n_stream, 1));
                        bm = ggml_reshape_4d(ctx0, bm, 1, n_blk, nc, n_stream);
                        cb(bm, "cand_mask", il);
                        score = ggml_add(ctx0, ggml_reshape_4d(ctx0, score, bs, n_blk, nc, n_stream), bm);
                        score = ggml_reshape_4d(ctx0, score, n_comp, nc, 1, n_stream);
                    } else {
                        ggml_tensor * bm = ggml_fill(ctx0, ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, 1, n_blk, nc*n_stream, 1), -INFINITY);
                        bm = ggml_set_rows(ctx0, bm, zeros, ggml_reshape_3d(ctx0, bsel, k_b, nc*n_stream, 1));
                        bm = ggml_reshape_2d(ctx0, ggml_repeat_4d(ctx0, bm, bs, n_blk, nc*n_stream, 1), bs*n_blk, nc*n_stream);
                        bm = ggml_reshape_4d(ctx0, ggml_cont(ctx0, ggml_view_2d(ctx0, bm, n_comp, nc*n_stream, bm->nb[1], 0)), n_comp, nc, 1, n_stream);
                        cb(bm, "cand_mask", il);
                        score = ggml_add(ctx0, score, bm);
                    }
                }

                parts_top_k.push_back(ggml_top_k(ctx0, score, std::min<int64_t>(n_comp, hparams.indexer_top_k)));
            }

            const auto join = [&](std::vector<ggml_tensor *> v) {
                while (v.size() > 1) {
                    std::vector<ggml_tensor *> w;
                    for (size_t i = 0; i < v.size(); i += 2) {
                        w.push_back(i + 1 < v.size() ? ggml_concat(ctx0, v[i], v[i + 1], 1) : v[i]);
                    }
                    v.swap(w);
                }
                return v[0];
            };
            // chunks are stream-major: each stream's rows along dim 1, then the streams along dim 3
            const auto join_chunks = [&](const std::vector<ggml_tensor *> & v) {
                std::vector<ggml_tensor *> per_stream;
                for (size_t i = 0; i < v.size();) {
                    std::vector<ggml_tensor *> rows_s;
                    for (const int64_t s = chunks[i].s; i < v.size() && chunks[i].s == s; ++i) {
                        rows_s.push_back(v[i]);
                    }
                    per_stream.push_back(join(rows_s));
                }
                while (per_stream.size() > 1) {
                    std::vector<ggml_tensor *> w;
                    for (size_t i = 0; i < per_stream.size(); i += 2) {
                        w.push_back(i + 1 < per_stream.size() ? ggml_concat(ctx0, per_stream[i], per_stream[i + 1], 3) : per_stream[i]);
                    }
                    per_stream.swap(w);
                }
                return per_stream[0];
            };
            if (pick_blk) {
                cand_sel    = shard ? ggml_cast(ctx0, ggml_meta_gather(ctx0, z_sel, last_sel), GGML_TYPE_I32) :
                              chunks.empty() ? join(parts_sel) : join_chunks(parts_sel);
                cand_n_comp = n_comp;
                // compute it here: else the scores of this layer stay allocated until the first consumer layer
                ggml_build_forward_expand(gf, cand_sel);
            }
            top_k = shard ? ggml_cast(ctx0, ggml_meta_gather(ctx0, z_top_k, last_top_k), GGML_TYPE_I32) :
                ggml_cont(ctx0, chunks.empty() ? join(parts_top_k) : join_chunks(parts_top_k));
            cb(top_k, "idx_top_k", il);
            topk_of[il] = top_k;
            if (!chunks.empty()) {
                // the scores die here, before the [window | comp] K is allocated
                ggml_build_forward_expand(gf, top_k);
            }
        }
        GGML_ASSERT(top_k && "DeepSeek-V4.1: top-k source layer produced no top-k");

        // a quantized K cache stores the window Hadamard-rotated (as build_raw_attention)
        ggml_tensor * k_rot = inp_attn->self_k_rot[il];
        if (k_rot) {
            q  = llama_mul_mat_hadamard(ctx0, q, k_rot);
            kv = llama_mul_mat_hadamard(ctx0, kv, k_rot);
        }
        // chunked dense attention: q after the [window | comp] K, so K can take the block the scores left
        const bool chunk_attn = sparse && cparams.flash_attn && inp_attn->self_attn_mask.raw->type == GGML_TYPE_F16 &&
                kq_mask_c->type == GGML_TYPE_F16 && !attn_chunks(nt_a/n_stream, n_stream).empty();
        if (!chunk_attn) {
            ggml_build_forward_expand(gf, q);
        }
        ggml_build_forward_expand(gf, kv);
        ggml_build_forward_expand(gf, inp_attn->mctx->cpy_k(ctx0, kv, inp_attn->get_k_idxs(), il));

        ggml_tensor * raw_k    = inp_attn->mctx->get_k(ctx0, il);
        ggml_tensor * raw_mask = gap_a(inp_attn->self_attn_mask.raw);

        const int32_t topk_src = hparams.dsv41_topk_src[il];
        const int64_t k_sel    = top_k->ne[0];
        const int64_t n_raw    = raw_k->ne[2];

        // tokens of each stream are contiguous in the ubatch (split_equal), n_tps per stream
        const int64_t n_tps = nt_a/n_stream;
        GGML_ASSERT(n_tps*n_stream == nt_a);

        static const int64_t gather_rows = [] {
            const char * v = getenv("LLAMA_DSV4_GATHER_ROWS");
            return v ? std::max<int64_t>(0, atoll(v)) : INT64_C(32);
        }();

        // few queries per stream: attend over [window | top-k rows of the query], one FA stream per query; same keys and mask as dense, different key order
        const bool gather = sparse && cparams.flash_attn && raw_mask->type == GGML_TYPE_F16 && kq_mask_c->type == GGML_TYPE_F16 &&
                (gather_rows > 0 ? n_tps <= gather_rows : ((n_stream == 1 && nt_a <= 32) || nt_a == n_stream));

        if (gather) {
            // ggml_top_k returns the rows in no fixed order and FA sums the keys in that order: sort them so the result is deterministic
            ggml_tensor *& sel = gather_sel_of[topk_src];
            if (!sel) {
                GGML_ASSERT(n_comp <= (INT64_C(1) << 24)); // row ids are exact in F32
                ggml_tensor * ids = ggml_reshape_2d(ctx0, top_k, k_sel, nt_a);
                ggml_tensor * ord = ggml_argsort(ctx0, ggml_cast(ctx0, ids, GGML_TYPE_F32), GGML_SORT_ORDER_ASC);
                sel = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, ids, 1, k_sel, nt_a), ord), k_sel, nt_a);
                cb(sel, "comp_top_k_sorted", il);
            }

            // built once per (storage, top-k) pair
            ggml_tensor *& comp_k = gather_k_of[{rd, topk_src}];
            if (!comp_k) {
                // each stream's tokens pick rows of their own stream: [k_sel*n_tps, 1, n_stream] ids into [n_embd_head, n_comp, 1, n_stream]
                ggml_tensor * src_rows = ggml_view_4d(ctx0, comp_all, n_embd_head, n_comp, 1, n_stream,
                        comp_all->nb[2], comp_all->nb[3], comp_all->nb[3], 0);
                comp_k = ggml_get_rows(ctx0, src_rows, ggml_reshape_3d(ctx0, sel, k_sel*n_tps, 1, n_stream));
                comp_k = ggml_reshape_4d(ctx0, comp_k, n_embd_head, 1, k_sel, nt_a); // F32 (get_rows dequantizes)
                if (k_rot) {
                    // quantized K cache: the window is stored rotated, the compressed rows are not
                    comp_k = llama_mul_mat_hadamard(ctx0, comp_k, k_rot);
                }
                if (comp_k->type != raw_k->type) {
                    comp_k = ggml_cast(ctx0, comp_k, raw_k->type); // exact: rows are raw_k->type values
                }
                cb(comp_k, "comp_k_sel", il);
            }

            if (n_tps > 1) {
                // one window copy per query, next to the other queries of its stream: [n_embd_head, n_raw, n_tps, n_stream]
                GGML_ASSERT(raw_k->ne[1] == 1);
                ggml_tensor * win = ggml_view_4d(ctx0, raw_k, n_embd_head, n_raw, 1, n_stream,
                        raw_k->nb[2], raw_k->nb[3], raw_k->nb[3], 0);
                if (ggml_is_quantized(raw_k->type)) {
                    // no REPEAT kernel for quantized types: byte-exact copies by doubling concats
                    ggml_tensor * rep = nullptr;
                    ggml_tensor * pw  = win;
                    for (int64_t n = n_tps; n > 0; n >>= 1) {
                        if (n & 1) {
                            rep = rep ? ggml_concat(ctx0, rep, pw, 2) : pw;
                        }
                        if (n > 1) {
                            pw = ggml_concat(ctx0, pw, pw, 2);
                        }
                    }
                    win = rep;
                } else {
                    win = ggml_repeat_4d(ctx0, win, n_embd_head, n_raw, n_tps, n_stream);
                }
                raw_k = ggml_reshape_4d(ctx0, win, n_embd_head, 1, n_raw, nt_a);
            }
            ggml_tensor * k_all = ggml_concat(ctx0, raw_k, comp_k, 2);

            // window mask, then the comp mask at the selected rows (-inf where top-k picked an invisible row); one per top-k source
            ggml_tensor *& kq_mask = gather_mask_of[topk_src];
            if (!kq_mask) {
                ggml_tensor * sel_mask = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, kq_mask_c, 1, n_comp, nt_a), sel);
                sel_mask = ggml_cast(ctx0, ggml_reshape_4d(ctx0, sel_mask, k_sel, 1, 1, nt_a), GGML_TYPE_F16);
                kq_mask = ggml_concat(ctx0, ggml_reshape_4d(ctx0, raw_mask, raw_mask->ne[0], 1, 1, nt_a), sel_mask, 0);
                cb(kq_mask, "comp_kq_mask_sel", il);
            }

            out = build_attn_mha(q, k_all, k_all, kq_mask, nullptr, nullptr, nullptr, layer.attn_sinks, nullptr, 0, kq_scale, il);
        } else {
            // dense attention over [window | all compressed rows], selection applied as a mask
            const auto chunks = chunk_attn ? attn_chunks(n_tps, n_stream) : std::vector<attn_chunk_t>();
            ggml_tensor * kq_mask = nullptr;
            if (chunks.empty()) {
                // mask first: else the indexer scores and the sel mask are live beside the [window | comp] K copy
                kq_mask = sel_mask_with_window(raw_mask, kq_mask_c, top_k, il);
                cb(kq_mask, "comp_kq_mask", il);
                ggml_build_forward_expand(gf, kq_mask);
            }

            ggml_tensor * comp_k = ggml_view_4d(ctx0, comp_all, n_embd_head, 1, n_comp, n_stream,
                    comp_all->nb[1], comp_all->nb[2], comp_all->nb[3], 0);
            if (k_rot) {
                // compressed rows are stored unrotated: rotate in F32, then cast to the cache type
                comp_k = comp_k->type != GGML_TYPE_F32 ? ggml_cast(ctx0, comp_k, GGML_TYPE_F32) : ggml_cont(ctx0, comp_k);
                comp_k = llama_mul_mat_hadamard(ctx0, comp_k, k_rot);
                if (comp_k->type != raw_k->type) {
                    comp_k = ggml_cast(ctx0, comp_k, raw_k->type);
                }
            } else if (ggml_is_quantized(comp_k->type)) {
                // quantized cache without rotation (LLAMA_ATTN_ROT_DISABLE=1): via F32 for the same reason
                comp_k = ggml_cast(ctx0, ggml_cast(ctx0, comp_k, GGML_TYPE_F32), raw_k->type);
            } else if (comp_k->type != raw_k->type) {
                comp_k = ggml_cast(ctx0, comp_k, raw_k->type);
            }
            // same type: the concat reads the strided view, a contiguous copy of every stream's rows is not needed
            if (comp_k->view_src == nullptr) {
                cb(comp_k, "comp_k", il);
            }
            ggml_tensor * k_all = ggml_concat(ctx0, raw_k, comp_k, 2);

            // at most window + top-k visible columns per query: lets CUDA FA gather only those
            const int64_t n_kv_max = sparse ? std::min<int64_t>(raw_mask->ne[0], hparams.n_swa) + k_sel : 0;
            if (chunks.empty()) {
                out = build_attn_mha(q, k_all, k_all, kq_mask, nullptr, nullptr, nullptr, layer.attn_sinks, nullptr, n_kv_max, kq_scale, il);
            } else {
                ggml_build_forward_expand(gf, k_all);
                // one stream's query rows per chunk: the mask is [window + n_comp, rows], not per ubatch; same ops per row
                static const bool join_q = [] {
                    const char * v = getenv("LLAMA_DSV4_CHUNK_JOIN");
                    return v && atoi(v) > 0;
                }();
                // each chunk's output goes over its own query rows, which only that chunk read: one copy, no concat tree.
                // a set_rows chain, so every write is an input of the next and of the consumers of the result
                ggml_tensor * q2 = join_q && q->type == GGML_TYPE_F32 && ggml_is_contiguous(q) ?
                        ggml_reshape_2d(ctx0, q, q->ne[0]*q->ne[1], q->ne[2]) : nullptr;
                ggml_tensor * row_ids = q2 ? ggml_cast(ctx0, ggml_arange(ctx0, 0.0f, (float) q2->ne[1], 1.0f), GGML_TYPE_I32) : nullptr;
                std::vector<ggml_tensor *> parts;
                for (const auto & c : chunks) {
                    ggml_tensor * top_k_c = ggml_view_4d(ctx0, top_k, top_k->ne[0], c.nc, 1, 1, top_k->nb[1], top_k->nb[1]*c.nc,
                            top_k->nb[1]*c.nc, c.s*top_k->nb[3] + c.t0*top_k->nb[1]);
                    ggml_tensor * mask_c = sel_mask_with_window(input_rows(raw_mask, c), input_rows(kq_mask_c, c), top_k_c, il);
                    cb(mask_c, "comp_kq_mask", il);

                    ggml_tensor * q_c = ggml_view_3d(ctx0, q, q->ne[0], q->ne[1], c.nc, q->nb[1], q->nb[2], (c.s*n_tps + c.t0)*q->nb[2]);
                    ggml_tensor * k_s = ggml_view_4d(ctx0, k_all, k_all->ne[0], k_all->ne[1], k_all->ne[2], 1,
                            k_all->nb[1], k_all->nb[2], k_all->nb[3], c.s*k_all->nb[3]);
                    ggml_tensor * o = build_attn_mha(q_c, k_s, k_s, mask_c, nullptr, nullptr, nullptr, layer.attn_sinks, nullptr, n_kv_max, kq_scale, il);
                    if (q2 && o->type == GGML_TYPE_F32 && o->ne[0] == q2->ne[0]) {
                        ggml_tensor * ids = ggml_view_1d(ctx0, row_ids, c.nc, (c.s*n_tps + c.t0)*row_ids->nb[0]);
                        q2 = ggml_set_rows(ctx0, q2, o, ids);
                        ggml_build_forward_expand(gf, q2);
                    } else {
                        GGML_ASSERT(parts.size() == size_t(&c - chunks.data()));
                        q2 = nullptr;
                        parts.push_back(o);
                    }
                }
                if (q2) {
                    parts.assign(1, q2);
                }
                while (parts.size() > 1) {
                    std::vector<ggml_tensor *> w;
                    for (size_t i = 0; i < parts.size(); i += 2) {
                        w.push_back(i + 1 < parts.size() ? ggml_concat(ctx0, parts[i], parts[i + 1], 1) : parts[i]);
                    }
                    parts.swap(w);
                }
                out = parts[0];
            }
        }
        if (k_rot) {
            out = llama_mul_mat_hadamard(ctx0, out, k_rot);
        }
        cb(out, "attn_comp", il);
    }

    if (gap) {
        out = ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, ggml_is_contiguous(out) ? out : ggml_cont(ctx0, out), n_embd_head*n_head, nt_a),
                inp_dsv4->gap_compact);
    }
    out = ggml_reshape_3d(ctx0, out, n_embd_head, n_head, nt);
    out = ggml_rope_ext_back(ctx0, out, inp_pos, nullptr, n_embd_head_rope, rope_type, n_ctx_orig_l,
            freq_base_l, freq_scale_l, ext_factor_l, attn_factor_l, beta_fast_l, beta_slow_l);
    out = ggml_rope_set_offset(out, n_embd_head_nope);
    cb(out, "attn_derope", il);

    out = ggml_permute(ctx0, ggml_reshape_3d(ctx0, out, n_head/n_groups*n_embd_head, n_groups, nt), 0, 2, 1, 3);
    ggml_tensor * oa = build_lora_mm(layer.wo_a, out);
    cb(oa, "attn_wo_a", il);
    oa = ggml_cont_2d(ctx0, ggml_permute(ctx0, oa, 0, 2, 1, 3), o_lora_rank*n_groups, nt);

    out = build_lora_mm(layer.wo_b, oa);
    cb(out, "attn_out", il);

    return out;
}

ggml_tensor * llama_model_deepseek41::graph::gap_rows(const llm_graph_input_dsv4 * inp_dsv4, ggml_tensor * t) {
    ggml_tensor *& v = gap_rows_of[t];
    if (v) {
        return v;
    }
    const int64_t nt   = inp_dsv4->gap_compact->ne[0];
    const int64_t nt_a = inp_dsv4->gap_expand->ne[0];
    const int64_t span = inp_dsv4->gap_span;

    ggml_tensor * c = ggml_is_contiguous(t) ? t : ggml_cont(ctx0, t);
    ggml_tensor * r;
    if (t->ne[3] > 1) {
        // [ne0, n_tps, 1, n_stream] masks and pins
        GGML_ASSERT(t->ne[2] == 1 && t->ne[1]*t->ne[3] == nt);
        r = ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, c, t->ne[0], nt), inp_dsv4->gap_expand);
        if (r->type != t->type) {
            r = ggml_cast(ctx0, r, t->type); // exact: mask values
        }
        r = ggml_reshape_4d(ctx0, r, t->ne[0], t->ne[1], 1, span);
    } else if (t->ne[2] == nt) {
        r = ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, c, t->ne[0]*t->ne[1], nt), inp_dsv4->gap_expand);
        r = ggml_reshape_3d(ctx0, r, t->ne[0], t->ne[1], nt_a);
    } else {
        GGML_ASSERT(t->ne[1] == nt && t->ne[2] == 1);
        r = ggml_get_rows(ctx0, c, inp_dsv4->gap_expand);
    }
    v = r;
    return v;
}

llama_model_deepseek41::graph::graph(const llm_graph_params & params) :
    llama_model_deepseek4::graph(params, no_build{}) {
    const auto & model = static_cast<const llama_model_deepseek41 &>(this->model);

    static const bool sparse_env = dsv41_env_on("LLAMA_DSV41_SPARSE");
    sparse = sparse_env;
    // read per graph: a test compares both settings in one process
    if (const char * v = getenv("LLAMA_DSV4_ATTN_CHUNK")) {
        attn_chunk = std::max<int64_t>(0, atoll(v));
    }
    // LLAMA_DSV4_INDEX_TP_SHARD=1: chunks of 32+ rows; N > 1: of N+ rows (tests)
    if (const char * v = getenv("LLAMA_DSV4_INDEX_TP_SHARD")) {
        const int64_t n = atoll(v);
        index_tp_shard = n <= 0 ? 0 : n == 1 ? 32 : n;
    }
    if (const char * v = getenv("LLAMA_DSV4_IDX_SKIP")) {
        idx_skip = atoi(v) != 0;
    }

    topk_of.assign(n_layer, nullptr);
    comp_row_of.assign(n_layer, nullptr);

    ggml_tensor * cur;

    ggml_tensor * inp = build_inp_embd(model.tok_embd);
    ggml_tensor * inp_pos = build_inp_pos();
    llm_graph_input_dsv4 * inp_dsv4 = build_inp_dsv4();

    const auto n_stream = inp_dsv4->get_raw()->self_attn_mask.raw->ne[3];
    const int64_t n_slice_tokens = n_tokens / n_stream;
    ggml_build_forward_expand(gf, inp_dsv4->get_raw()->self_attn_mask.raw);

    int prune_layer_id = -1;
    for (int il = 0; il < n_layer; ++il) {
        if (hparams.dsv41_kv_src[il] == il) {
            prune_layer_id = il;
        }
    }

    bool prune_enabled = !cparams.embeddings
            && (hparams.dsv41_cand_src <= prune_layer_id)
            && (prune_layer_id >= 0 && prune_layer_id + 1 < n_layer);

    if (prune_enabled) {
        for (int il = prune_layer_id + 1; il < n_layer; ++il) {
            prune_enabled &= !hparams.is_ple(il);
        }
    }
    const bool can_prune = prune_enabled && (inp_dsv4->mctx->get_raw()->get_n_write() == (uint32_t) n_tokens);
    const int64_t keep_window = (int64_t) hparams.n_swa + (int64_t) inp_dsv4->mctx->get_n_rs_seq();

    int64_t n_slice_rows = n_slice_tokens;
    if (can_prune) {
        const auto & keep = pruning_helper(ubatch, inp_dsv4->mctx, keep_window);
        n_slice_rows = get_n_slice_rows(n_stream, n_slice_tokens, keep);
    }
    const bool need_raw_mask = can_prune && n_slice_rows > 0 &&
            (n_slice_rows < n_slice_tokens || has_pruned_prefix(ubatch, inp_dsv4->mctx, keep_window));

    ggml_tensor * inp_out_ids = (n_slice_rows == n_slice_tokens && n_outputs > 0) ? build_inp_out_ids() : nullptr;

    auto inp41 = std::make_unique<llm_graph_input_dsv41>(model, inp_dsv4->mctx, prune_enabled, n_slice_rows, n_outputs > 0);
    // embedding input has no token ids: it skips Engram, like the reference's masked (image) positions
    // the gathers go right after the token embeddings, so they share the first graph split (the table stays on the host)
    std::vector<ggml_tensor *> engram_rows;
    if (ubatch.token && hparams.ple_n_heads > 0) {
        model.ple_check((int64_t) hparams.ple_n_heads*hparams.ple_n_modules*n_tokens);
    }
    for (int il = 0; ubatch.token && hparams.ple_n_heads > 0 && il < n_layer; ++il) {
        if (!hparams.is_ple(il)) {
            continue;
        }
        ggml_tensor * ids = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, (int64_t) hparams.ple_n_heads*n_tokens);
        ggml_set_name(ids, ("engram_ids-" + std::to_string(il)).c_str());
        ggml_set_input(ids);
        inp41->engram_ids.push_back(ids);

        ggml_tensor * rows = ggml_get_rows(ctx0, model.ple_rows_src(), ids);
        rows = ggml_reshape_2d(ctx0, rows, hparams.ple_head_dim*hparams.ple_n_heads, n_tokens);
        cb(rows, "engram_rows", il);
        ggml_build_forward_expand(gf, rows);
        engram_rows.push_back(rows);
    }
    ggml_tensor * engram_keep = nullptr;
    if (hparams.ple_n_heads > 0 && ubatch.token && ubatch.has_embd()) {
        engram_keep = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, 1, n_tokens);
        ggml_set_input(engram_keep);
        ggml_set_name(engram_keep, "engram_keep");
        inp41->engram_keep = engram_keep;
    }
    ggml_tensor * cand_pin = nullptr;
    if (hparams.dsv41_cand_src >= 0) {
        inp41->cand_csa = hparams.dsv4_compress_ratios[hparams.dsv41_cand_src] == 2;
        const auto & ci = inp41->cand_csa ? inp_dsv4->get_csa() : inp_dsv4->get_hca();
        if (ci.kq_mask) {
            const int64_t bs = hparams.dsv41_cand_block_size;
            cand_pin = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, (ci.kq_mask->ne[0] + bs - 1)/bs, ci.kq_mask->ne[1], 1, ci.kq_mask->ne[3]);
            ggml_set_input(cand_pin);
            ggml_set_name(cand_pin, "cand_pin");
            inp41->cand_pin = cand_pin;
        }
    }
    ggml_tensor * non_bos      = nullptr;
    ggml_tensor * non_bos_bias = nullptr;
    if (model.non_bos_n_cols > 0) {
        model.non_bos_check();
        non_bos = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_tokens);
        ggml_set_input(non_bos);
        ggml_set_name(non_bos, "non_bos");
        non_bos_bias = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_expert, model.non_bos_n_cols);
        ggml_set_input(non_bos_bias);
        ggml_set_name(non_bos_bias, "non_bos_bias");
        inp41->non_bos      = non_bos;
        inp41->non_bos_bias = non_bos_bias;
    }
    auto * inp41_ptr = inp41.get();
    res->add_input(std::move(inp41));

    const int64_t hc = hparams.dsv4_hc_mult;
    ggml_tensor * inpL = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, inp, n_embd, 1, n_tokens), n_embd, hc, n_tokens, 1);
    cb(inpL, "hc_init", -1);

    // single-pass mHC: the pre-mix used to collapse the stream lags one sublayer
    ggml_tensor * pre_prev = nullptr;

    int64_t n_rows = n_tokens;
    std::unique_ptr<llm_graph_input_dsv4> inp_dsv4_pruned;

    for (int il = 0; il < n_layer; ++il) {
        if (il == prune_layer_id + 1 && can_prune && (n_slice_rows < n_slice_tokens || need_raw_mask)) {
            if (n_slice_rows == 0) {
                ggml_tensor * dummy_layer_inp = nullptr;
                for (int jl = il; jl < n_layer; ++jl) {
                    const int64_t ratio  = hparams.dsv4_compress_ratios[jl];
                    const int32_t kv_src = hparams.dsv41_kv_src[jl];
                    if (ratio != 0 && inp_dsv4->mctx->get_comp_read_layer(jl) == jl && kv_src != jl && comp_row_of[kv_src]) {
                        const auto & ci       = ratio == 2 ? inp_dsv4->get_csa()       : inp_dsv4->get_hca();
                        const auto * comp_ctx = ratio == 2 ? inp_dsv4->mctx->get_csa() : inp_dsv4->mctx->get_hca();
                        ggml_build_forward_expand(gf, comp_ctx->cpy_k(ctx0, comp_row_of[kv_src], ci.state_write_idxs, jl));
                    }
                    if ((size_t) jl < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[jl]) {
                        if (!dummy_layer_inp) {
                            // LLAMA_DSV4_ZERO_LOCAL=1: the zeros read one element of inp, not all of it, so the
                            // device that stores them (the output device) is not sent the whole ubatch input
                            static const bool zero_local = [] {
                                const char * v = getenv("LLAMA_DSV4_ZERO_LOCAL");
                                return v != nullptr && atoi(v) != 0;
                            }();
                            if (zero_local) {
                                ggml_tensor * one = ggml_view_1d(ctx0, inp, 1, 0);
                                dummy_layer_inp = ggml_fill_inplace(ctx0,
                                        ggml_repeat_4d(ctx0, one, inp->ne[0], inp->ne[1], inp->ne[2], inp->ne[3]), 0.0f);
                            } else {
                                dummy_layer_inp = ggml_scale(ctx0, inp, 0.0f);
                            }
                            ggml_build_forward_expand(gf, dummy_layer_inp);
                        }
                        res->t_layer_inp[jl] = dummy_layer_inp;
                    }
                }
                break;
            }

            inp41_ptr->full_raw_mask = inp_dsv4->get_raw()->self_attn_mask.raw;
            inp41_ptr->out_raw_mask  = ggml_new_tensor_4d(ctx0, inp41_ptr->full_raw_mask->type,
                    inp41_ptr->full_raw_mask->ne[0], n_slice_rows, 1, n_stream);
            ggml_set_input(inp41_ptr->out_raw_mask);

            // the cached masks contain the window mask that is replaced here
            gather_mask_of.clear();

            auto raw_pruned = std::make_unique<llm_graph_input_dsv4_raw>(*inp_dsv4->get_raw());
            raw_pruned->self_attn_mask.raw = inp41_ptr->out_raw_mask;

            inp_dsv4_pruned = std::make_unique<llm_graph_input_dsv4>(
                    inp_dsv4->cparams, std::move(raw_pruned), inp_dsv4->mctx);
            inp_dsv4_pruned->inp_csa = inp_dsv4->inp_csa;
            inp_dsv4_pruned->inp_hca = inp_dsv4->inp_hca;
            inp_dsv4_pruned->inp_lid = inp_dsv4->inp_lid;
            // [seq-gap] only small per-sequence row counts skip ids, and those keep every row
            GGML_ASSERT(inp_dsv4->gap_span == 0 || n_slice_rows == n_slice_tokens);
            inp_dsv4_pruned->gap_expand  = inp_dsv4->gap_expand;
            inp_dsv4_pruned->gap_compact = inp_dsv4->gap_compact;
            inp_dsv4_pruned->gap_span    = inp_dsv4->gap_span;

            if (n_slice_rows < n_slice_tokens) {
                const int64_t offset = n_slice_tokens - n_slice_rows;
                n_rows = n_stream * n_slice_rows;

                if (n_outputs > 0) {
                    inp41_ptr->inp_prune_keep = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_outputs);
                    ggml_set_input(inp41_ptr->inp_prune_keep);
                }

                inp41_ptr->full_k_idxs = inp_dsv4->get_raw()->get_k_idxs();
                inp41_ptr->out_k_idxs  = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_rows);
                ggml_set_input(inp41_ptr->out_k_idxs);
                inp_dsv4_pruned->get_raw()->self_k_idxs = inp41_ptr->out_k_idxs;

                auto slice_4d = [&](ggml_tensor * t) -> ggml_tensor * {
                    if (!t) {
                        return nullptr;
                    }
                    return ggml_cont(ctx0, ggml_view_4d(ctx0, t,
                            t->ne[0], n_slice_rows, t->ne[2], n_stream,
                            t->nb[1], t->nb[2], t->nb[3], offset * t->nb[1]));
                };

                for (auto * ci : { &inp_dsv4_pruned->inp_csa, &inp_dsv4_pruned->inp_hca }) {
                    if (ci->kq_lim) {
                        ci->kq_lim  = slice_4d(ci->kq_lim);
                        ci->kq_mask = ggml_lim_mask(ctx0, ci->kq_lim, ci->kq_mask->ne[0], ci->kq_mask->type);
                    } else {
                        ci->kq_mask = slice_4d(ci->kq_mask);
                    }
                }

                inpL = ggml_reshape_3d(ctx0, ggml_cont(ctx0, ggml_view_4d(ctx0, inpL,
                        n_embd, hc, n_slice_rows, n_stream,
                        inpL->nb[1], inpL->nb[2], n_slice_tokens * inpL->nb[2],
                        offset * inpL->nb[2])), n_embd, hc, n_rows);

                pre_prev = ggml_reshape_2d(ctx0, ggml_cont(ctx0, ggml_view_3d(ctx0, pre_prev,
                        hc, n_slice_rows, n_stream,
                        pre_prev->nb[1], n_slice_tokens * pre_prev->nb[1],
                        offset * pre_prev->nb[1])), hc, n_rows);

                inp_pos = ggml_reshape_1d(ctx0, ggml_cont(ctx0, ggml_view_2d(ctx0, inp_pos,
                        n_slice_rows, n_stream,
                        n_slice_tokens * inp_pos->nb[0],
                        offset * inp_pos->nb[0])), n_rows);

                if (non_bos) {
                    non_bos = ggml_reshape_1d(ctx0, ggml_cont(ctx0, ggml_view_2d(ctx0, non_bos,
                            n_slice_rows, n_stream,
                            n_slice_tokens * non_bos->nb[0],
                            offset * non_bos->nb[0])), n_rows);
                }

                for (auto *& t : topk_of) {
                    t = slice_4d(t);
                }
                cand_sel = slice_4d(cand_sel);

                gather_k_of.clear();
                gather_sel_of.clear();
            }

            inp_dsv4 = inp_dsv4_pruned.get();
        }
        const auto & layer = model.layers[il];

        const int e = model.engram_index(il);
        if (e >= 0 && !engram_rows.empty()) {
            inpL = build_engram(model, inpL, engram_rows[e], engram_keep, il);
            cb(inpL, "engram_out", il);
        }

        // DSpark target features: mean over the hc copies of the layer input
        if ((size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il]) {
            ggml_tensor * li = build_hc_mean(inpL);
            if (il > prune_layer_id && n_slice_rows < n_slice_tokens) {
                const int64_t offset = n_slice_tokens - n_slice_rows;
                li = ggml_reshape_3d(ctx0, li, n_embd, n_slice_rows, n_stream);
                li = ggml_pad_ext(ctx0, li, 0, 0, offset, 0, 0, 0, 0, 0);
                li = ggml_reshape_2d(ctx0, li, n_embd, n_tokens);
            }
            res->t_layer_inp[il] = li;
            cb(res->t_layer_inp[il], "layer_inp", il);
            ggml_build_forward_expand(gf, res->t_layer_inp[il]);
        }

        ggml_tensor * residual = inpL;
        const hc_mixes attn_mix = build_hc_mixes(inpL, layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base, il);

        // the first layer's attention collapses with the identity pre-mix: copy 0
        cur = pre_prev ? build_hc_pre(inpL, pre_prev, il) : ggml_cont(ctx0, ggml_view_2d(ctx0, inpL, n_embd, n_tokens, inpL->nb[2], 0));
        cb(cur, "hc_attn_pre", il);

        cur = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        cur = build_attention41(model, inp_dsv4, cur, inp_pos, cand_pin, il);

        inpL = build_hc_post(cur, residual, attn_mix.post, attn_mix.comb, il);
        cb(inpL, "hc_attn_post", il);

        residual = inpL;
        const hc_mixes ffn_mix = build_hc_mixes(inpL, layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base, il);
        pre_prev = ffn_mix.pre;

        cur = build_hc_pre(inpL, attn_mix.pre, il);
        cb(cur, "hc_ffn_pre", il);

        ggml_build_forward_expand(gf, residual);
        ggml_build_forward_expand(gf, ffn_mix.post);
        ggml_build_forward_expand(gf, ffn_mix.comb);

        cur = build_norm(cur, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        ggml_tensor * logits = build_lora_mm(layer.ffn_gate_inp, cur);
        cb(logits, "ffn_moe_logits", il);

        // image (embedding) tokens use the vision router bias, as DeepSeek-V4
        ggml_tensor * exp_probs_b = layer.ffn_exp_probs_b;
        if (ubatch.has_embd() && layer.ffn_exp_probs_b_vl) {
            exp_probs_b = layer.ffn_exp_probs_b_vl;
        }
        // the guarded experts are closed to every row but position 0's: a per-row bias [n_expert, n_rows]
        if (non_bos && model.non_bos_col[il] >= 0) {
            const int64_t n_cur = cur->ne[1];
            GGML_ASSERT(non_bos->ne[0] == n_cur);
            ggml_tensor * col  = ggml_view_2d(ctx0, non_bos_bias, n_expert, 1, non_bos_bias->nb[1],
                    (size_t) model.non_bos_col[il]*non_bos_bias->nb[1]);
            ggml_tensor * mask = ggml_mul(ctx0, ggml_repeat_4d(ctx0, col, n_expert, n_cur, 1, 1),
                    ggml_reshape_2d(ctx0, non_bos, 1, n_cur));
            exp_probs_b = ggml_add(ctx0, mask, exp_probs_b);
            cb(exp_probs_b, "ffn_moe_non_bos_bias", il);
        }

        // the reference normalizes only when it routes to more than one expert
        ggml_tensor * moe_out = build_moe_ffn(cur,
                layer.ffn_gate_inp,
                layer.ffn_up_exps,
                layer.ffn_gate_exps,
                layer.ffn_down_exps,
                exp_probs_b,
                n_expert, hparams.n_expert_used(),
                LLM_FFN_SILU, hparams.expert_weights_norm && hparams.n_expert_used() > 1,
                hparams.expert_weights_scale,
                (llama_expert_gating_func_type) hparams.expert_gating_func,
                il, logits);
        cb(moe_out, "ffn_moe_out", il);

        ggml_tensor * ffn_shexp = build_ffn(cur,
                layer.ffn_up_shexp, nullptr,
                layer.ffn_gate_shexp, nullptr,
                layer.ffn_down_shexp, nullptr,
                nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_shexp, "ffn_shexp", il);

        cur = ggml_add(ctx0, moe_out, ffn_shexp);
        cb(cur, "ffn_out", il);

        inpL = build_hc_post(cur, residual, ffn_mix.post, ffn_mix.comb, il);
        inpL = build_cvec(inpL, il);
        cb(inpL, "l_out", il);
    }

    ggml_tensor * out_ids = inp41_ptr->inp_prune_keep ? inp41_ptr->inp_prune_keep : inp_out_ids;

    if (n_outputs > 0) {
        if (out_ids) {
            inpL     = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, inpL, n_embd*hc, n_rows), out_ids), n_embd, hc, out_ids->ne[0]);
            pre_prev = ggml_get_rows(ctx0, pre_prev, out_ids);
        }
        // no hc_head: collapse with the last FFN's pre-mix
        cur = build_hc_pre(inpL, pre_prev, -1);
        cb(cur, "hc_out", -1);

        cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
        cb(cur, "result_norm", -1);
        res->t_embd = cur;

        cur = build_lora_mm(model.output, cur);
        cb(cur, "result_output", -1);
        res->t_logits = cur;
    }
}

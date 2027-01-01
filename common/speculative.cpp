#include "speculative.h"

#include "spec-verify-rows.h"

#include "common.h"
#include "ggml.h"
#include "ggml-cpp.h"
#include "llama.h"
#include "../src/llama-ext.h"
#include "log.h"
#include "ngram-cache.h"
#include "ngram-map.h"
#include "ngram-mod.h"
#include "sampling.h"
#include "spec-policy.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <unordered_map>
#include <random>
#include <cinttypes>

#define SPC_DBG(fmt, ...) LOG_DBG("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_TRC(fmt, ...) LOG_TRC("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_INF(fmt, ...) LOG_INF("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_WRN(fmt, ...) LOG_WRN("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_ERR(fmt, ...) LOG_ERR("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_CNT(fmt, ...) LOG_CNT(""              fmt,               __VA_ARGS__)

#define SPEC_VOCAB_MAX_SIZE_DIFFERENCE  128
#define SPEC_VOCAB_CHECK_START_TOKEN_ID 5

// Rebuild seq_id's draft sampler at the target's temperature: rejection weighs q against p, so
// both have to sample alike. Only temp and seed carry over; the draft keeps its own top_k.
static void spec_retune(
        std::vector<common_sampler_ptr> & smpls,
        std::vector<common_params_sampling> & cfg,
        const llama_model * model,
        llama_seq_id seq_id,
        float temp,
        uint32_t seed) {
    if (cfg.size() != smpls.size()) {
        const size_t n_old = cfg.size();
        cfg.resize(smpls.size());

        // the initial sampler has no temperature, so no request may match the cache and skip a rebuild
        for (size_t i = n_old; i < cfg.size(); ++i) {
            cfg[i].temp = NAN;
        }
    }

    auto & cur = cfg[seq_id];

    if (cur.temp == temp && cur.seed == seed) {
        return;
    }

    cur.temp = temp;
    cur.seed = seed;

    common_params_sampling sparams;
    sparams.no_perf  = false;
    sparams.top_k    = 10;
    sparams.temp     = cur.temp;
    // must be explicit, the default reseeds at random; mixed so it differs from the target's
    sparams.seed     = cur.seed == LLAMA_DEFAULT_SEED ? cur.seed : cur.seed ^ 0x85ebca6bu;
    sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K, COMMON_SAMPLER_TYPE_TEMPERATURE };

    smpls[seq_id].reset(common_sampler_init(model, sparams));
}

const std::map<std::string, common_speculative_type> common_speculative_type_from_name_map = {
    {"none",           COMMON_SPECULATIVE_TYPE_NONE},
    {"draft-simple",   COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE},
    {"draft-eagle3",   COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3},
    {"draft-mtp",      COMMON_SPECULATIVE_TYPE_DRAFT_MTP},
    {"draft-dflash",   COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH},
    {"draft-dspark",   COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK},
    {"draft-dflash2",  COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2},
    {"draft-lilicorr", COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR},
    {"ngram-simple",   COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE},
    {"ngram-map-k",    COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K},
    {"ngram-map-k4v",  COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V},
    {"ngram-mod",      COMMON_SPECULATIVE_TYPE_NGRAM_MOD},
    {"ngram-cache",    COMMON_SPECULATIVE_TYPE_NGRAM_CACHE},
    {"copy",           COMMON_SPECULATIVE_TYPE_COPY}
};

static std::string common_speculative_get_devices_str(const std::vector<ggml_backend_dev_t> & devices) {
    std::string result;
    for (size_t i = 0; i < devices.size(); i++) {
        if (devices[i] == nullptr) {
            continue;
        }
        if (!result.empty()) result += ", ";
        result += ggml_backend_dev_name(devices[i]);
    }
    return result.empty() ? "default" : result;
}

struct common_speculative_config {
    common_speculative_type type;
    common_params_speculative params;

    common_speculative_config(common_speculative_type t,
            const common_params_speculative & p = common_params_speculative{}) : type(t), params(p) {}
};

bool common_speculative_are_compatible(
    const llama_model * model_tgt,
    const llama_model * model_dft) {
    const llama_vocab * vocab_tgt = llama_model_get_vocab(model_tgt);
    const llama_vocab * vocab_dft = llama_model_get_vocab(model_dft);

    const auto vocab_type_tgt = llama_vocab_type(vocab_tgt);
    SPC_DBG("vocab_type tgt: %d\n", vocab_type_tgt);

    const auto vocab_type_dft = llama_vocab_type(vocab_dft);
    SPC_DBG("vocab_type dft: %d\n", vocab_type_dft);

    if (vocab_type_tgt != vocab_type_dft) {
        SPC_WRN("draft model vocab type must match target model to use speculation but "
                "vocab_type_dft = %d while vocab_type_tgt = %d\n", vocab_type_dft, vocab_type_tgt);
        return false;
    }

    if (llama_vocab_get_add_bos(vocab_tgt) != llama_vocab_get_add_bos(vocab_dft) ||
        (llama_vocab_get_add_bos(vocab_tgt) && llama_vocab_bos(vocab_tgt) != llama_vocab_bos(vocab_dft))) {
        SPC_WRN("draft model bos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                llama_vocab_get_add_bos(vocab_tgt), llama_vocab_get_add_bos(vocab_dft),
                llama_vocab_bos(vocab_tgt), llama_vocab_bos(vocab_dft));
        return false;
    }

    if (llama_vocab_get_add_eos(vocab_tgt) != llama_vocab_get_add_eos(vocab_dft) ||
        (llama_vocab_get_add_eos(vocab_tgt) && llama_vocab_eos(vocab_tgt) != llama_vocab_eos(vocab_dft))) {
        SPC_WRN("draft model eos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                llama_vocab_get_add_eos(vocab_tgt), llama_vocab_get_add_eos(vocab_dft),
                llama_vocab_eos(vocab_tgt), llama_vocab_eos(vocab_dft));
        return false;
    }

    {
        const int n_vocab_tgt = llama_vocab_n_tokens(vocab_tgt);
        const int n_vocab_dft = llama_vocab_n_tokens(vocab_dft);
        const int vocab_diff  = n_vocab_tgt > n_vocab_dft
            ? n_vocab_tgt - n_vocab_dft
            : n_vocab_dft - n_vocab_tgt;

        if (vocab_diff > SPEC_VOCAB_MAX_SIZE_DIFFERENCE) {
            SPC_DBG("draft model vocab must closely match target model to use speculation but "
                    "target vocab size %d does not match draft vocab size %d - difference %d, max allowed %d\n",
                    n_vocab_tgt, llama_vocab_n_tokens(vocab_dft), vocab_diff, SPEC_VOCAB_MAX_SIZE_DIFFERENCE);
            return false;
        }

        for (int i = SPEC_VOCAB_CHECK_START_TOKEN_ID; i < std::min(n_vocab_tgt, n_vocab_dft); ++i) {
            const char * token_text_tgt = llama_vocab_get_text(vocab_tgt, i);
            const char * token_text_dft = llama_vocab_get_text(vocab_dft, i);

            if (std::strcmp(token_text_tgt, token_text_dft) != 0) {
                SPC_DBG("draft model vocab must match target model to use speculation but "
                        "token %d content differs - target '%s', draft '%s'\n", i,
                        common_token_to_piece(vocab_tgt, i).c_str(),
                        common_token_to_piece(vocab_dft, i).c_str());
                return false;
            }
        }
    }

    return true;
}

using common_speculative_draft_params_vec = std::vector<common_speculative_draft_params>;

// [spec-ctrl] LLAMA_DSPARK_GREEDY_CONF=1: the DSpark graph packs the argmax probability beside each greedy token
static bool dspark_greedy_conf() {
    static const bool v = [] {
        const char * e = getenv("LLAMA_DSPARK_GREEDY_CONF");
        return e != nullptr && atoi(e) != 0;
    }();
    return v;
}

struct common_spec_ctrl_state;
static void common_spec_ctrl_log(common_spec_ctrl_state & st, int32_t d);

// [spec-ctrl] the evidence the draft-length controller and the copy ladder share: survival calibration per
// regime (greedy, sampled) and the measured verify and draft-step costs
struct common_spec_ctrl_state {
    common_spec_calib calib[2];
    common_spec_cost  cost;
    bool              on = false;

    uint64_t n_rounds = 0;
    uint64_t n_trunc  = 0; // rounds the controller verified fewer tokens than were drafted
    uint64_t n_depth[17] = {};

    float survival(bool sampled, const std::vector<float> & conf, int32_t j) {
        return calib[sampled ? 1 : 0].survival(j < (int32_t) conf.size() ? conf[j] : -1.0f, j);
    }

    // one round in 32 verifies the whole draft: a depth the estimate gave up on is never observed otherwise
    bool explore() const { return n_rounds % 32 == 31; }
};

// state of an implementation of speculative decoding
//
// each implementation has a unique type and a state that is implementation-specific
// in a subclass of common_speculative_impl
struct common_speculative_impl {
    const common_speculative_type type;

    uint32_t n_seq;
    int32_t n_max; // maximum draft length after implementation-specific limits

    size_t n_call_begin  = 0; // number of times this implementation was called for refresh.
    size_t n_call_draft  = 0; // number of times this implementation was called for generation.
    size_t n_call_accept = 0; // number of times this implementation was called for accumulation.

    size_t n_gen_drafts = 0; // number of times a draft or part was generated by this implementation.
    size_t n_acc_drafts = 0; // number of times a draft or part was accepted by the target model.
    size_t n_gen_tokens = 0; // number of tokens generated by this implementation.
    size_t n_acc_tokens = 0; // number of tokens accepted by the target model.

    std::vector<size_t> n_acc_tokens_per_pos; // number of tokens accepted per draft position.

    // TODO: track performance of most recent calls
    const bool gen_perf = true; // whether to generate performance stats.

    int64_t t_begin_us  = 0; // total time spent in refresh of this implementation in microseconds.
    int64_t t_draft_us  = 0; // total time spent in generating drafts in this implementation in microseconds.
    int64_t t_accept_us = 0; // total time spent in accumulation of this implementation in microseconds.

    common_spec_ctrl_state * ctrl = nullptr; // [spec-ctrl] owned by common_speculative, set after init

    common_speculative_impl(common_speculative_type type, uint32_t n_seq, int32_t n_max) : type(type), n_seq(n_seq), n_max(n_max) {}

    virtual ~common_speculative_impl() = default;

    virtual void begin(llama_seq_id seq_id, const llama_tokens & prompt) = 0;

    virtual bool process(const common_batch & batch) = 0;

    virtual void draft(common_speculative_draft_params_vec & dparams) = 0;

    virtual void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) = 0;

    // [spec-copy] the tokens the request predicts its reply to be, empty for none
    virtual void set_prediction(llama_seq_id /*seq_id*/, const llama_tokens & /*pred*/) {}

    // (optional) serialize/restore per-seq internal state (e.g. eagle3's deferred boundary).
    virtual bool get_state(llama_seq_id /*seq_id*/, common_state_buf & /*data*/) const { return false; }
    virtual void set_state(llama_seq_id /*seq_id*/, const common_state_buf & /*data*/) {}

    // [in-pass checkpoint] the state get_state would return had the last target batch ended at batch row `row`.
    // state_by_row: 0 = no state at all, 1 = get_state_row gives it, 2 = a state get_state_row cannot give
    virtual int  state_by_row() const { return 0; }
    virtual bool get_state_row(llama_seq_id /*seq_id*/, int32_t /*row*/, common_state_buf & /*data*/) const { return false; }

    // [mtp-fold] see common_speculative_flush
    virtual void flush(llama_seq_id /*seq_id*/) {}
    virtual void fold_stats(uint64_t & /*n_fold*/, uint64_t & /*n_eager*/) const {}

    // [seq-max] resize the per-seq state. The default keeps the arrays and only lowers the bound, so
    // an implementation without a grow path refuses growth and nothing is left half-resized.
    virtual bool set_n_seq(uint32_t n_seq_new) {
        if (n_seq_new > n_seq) {
            return false;
        }
        n_seq = n_seq_new;
        return true;
    }
};

struct common_speculative_impl_draft_simple : public common_speculative_impl {
    common_params_speculative_draft params;

    common_batch batch;

    // zero row at the draft input width, stands in for target embeddings the draft cannot read
    std::vector<float> zeros;
    bool zeros_warned = false; // the substitution is reported once

    std::vector<common_sampler_ptr> smpls;

    std::vector<common_params_sampling> smpls_cfg;

    common_speculative_impl_draft_simple(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_dft = this->params.ctx_dft;
        auto * ctx_tgt = this->params.ctx_tgt;

        if (!ctx_dft) {
            throw std::runtime_error("draft-simple requires a draft context");
        }

        zeros.assign(llama_model_n_embd_inp(llama_get_model(ctx_dft)), 0.0f);

        SPC_TRC("%s", "adding speculative implementation 'draft-simple'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%f\n", this->params.n_max, this->params.n_min, this->params.p_min);
        SPC_TRC("- gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n",
                this->params.n_gpu_layers,
                ggml_type_name(this->params.cache_type_k),
                ggml_type_name(this->params.cache_type_v),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        batch = common_batch(ctx_dft);

        // TODO: optimize or pass from outside?
        // {
        //     common_params_sampling params;
        //     params.no_perf = false;
        //
        //     params.top_k = 40;
        //     params.top_p = 0.9;
        //
        //     params.samplers = {
        //         COMMON_SAMPLER_TYPE_TOP_K,
        //         COMMON_SAMPLER_TYPE_TOP_P,
        //         COMMON_SAMPLER_TYPE_INFILL,
        //     };
        //
        //     result->smpl = common_sampler_init(llama_get_model(ctx_dft), params);
        // }

        smpls.resize(n_seq);
        for (auto & smpl : smpls) {
            common_params_sampling params;
            params.no_perf = false;
            params.top_k = 10;
            params.samplers.assign(1, COMMON_SAMPLER_TYPE_TOP_K);

            smpl.reset(common_sampler_init(llama_get_model(ctx_dft), params));
        }

        const bool vocab_cmpt = common_speculative_are_compatible(llama_get_model(ctx_tgt), llama_get_model(ctx_dft));
        SPC_DBG("vocab_cmpt = %d\n", vocab_cmpt);

        if (!vocab_cmpt) {
            SPC_ERR("%s", "the target and draft vocabs are not compatible\n");

            throw std::runtime_error("draft model vocab type must match target model to use speculation");
        }

        if (n_seq != llama_n_seq_max(ctx_dft)) {
            SPC_ERR("n_seq mismatch: %d != %d\n", n_seq, llama_n_seq_max(ctx_dft));

            throw std::runtime_error("the draft model number of sequences is incompatible with the speculative n_seq");
        }
    }

    void begin(llama_seq_id seq_id, const llama_tokens & /*prompt*/) override {
        // reset here rather than per round, or two identical requests differ
        common_sampler_reset(smpls[seq_id].get());
    }

    // [seq-max] resize the per-seq state; the default refuses growth, and the seat count grows with residency
    bool set_n_seq(uint32_t n_seq_new) override {
        auto * ctx_dft = this->params.ctx_dft;

        if (n_seq_new != llama_n_seq_max(ctx_dft)) {
            SPC_ERR("n_seq mismatch: %u != %u, resize the draft context first\n", n_seq_new, llama_n_seq_max(ctx_dft));
            return false;
        }

        const size_t n_old = smpls.size();
        smpls.resize(n_seq_new);
        for (size_t i = n_old; i < smpls.size(); ++i) {
            common_params_sampling params;
            params.no_perf = false;
            params.top_k = 10;
            params.samplers = {
                COMMON_SAMPLER_TYPE_TOP_K,
            };
            smpls[i].reset(common_sampler_init(llama_get_model(ctx_dft), params));
        }

        n_seq = n_seq_new;
        return true;
    }

    bool process(const common_batch & batch_in) override {
        auto * ctx_dft = params.ctx_dft;

        // copy the entries to a batch owned by the draft context, only the last token is output
        batch.clear();
        const int32_t n_tokens = batch_in.size();
        for (int32_t k = 0; k < n_tokens; ++k) {
            const auto & t = batch_in.tokens[k];
            const bool output = k == n_tokens - 1;
            if (t.id != LLAMA_TOKEN_NULL) {
                const int32_t idx = batch.add(t.id, t.pos[0], t.seq_id, output);
                if (t.embd.data) {
                    batch.set_embd(idx, t.embd);
                }
            } else {
                // mtmd input is projected by the target encoder, a draft with a different width cannot read it
                // it gets zeros instead, keeping its positions contiguous
                // ref: https://github.com/ggml-org/llama.cpp/pull/29385#discussion_r4124743243
                const size_t n_embd = t.embd.n_rows * t.embd.n_embd;
                const bool same_width = n_embd == zeros.size();
                if (!same_width && !zeros_warned) {
                    SPC_WRN("target embeddings of size %zu do not fit the draft input width %zu, "
                            "the draft receives zero rows for them and drafts after multimodal input will be poor\n",
                            n_embd, zeros.size());
                    zeros_warned = true;
                }
                if (same_width && t.source) {
                    batch.add_embd(*t.source, t.source_row, n_embd, t.pos.data(), t.seq_id, output);
                    continue;
                }
                const llama_embd embd = same_width ? t.embd : llama_embd{ zeros.data(), 1, zeros.size() };
                batch.add_embd(embd, t.pos.data(), t.seq_id, output);
            }
        }

        if (batch.size() == 0) {
            return true;
        }

        const int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());

        if (ret != 0) {
            SPC_ERR("failed to decode draft batch, ret = %d\n", ret);

            return false;
        }

        return true;
    }

    std::vector<bool> drafting_buf; // draft()'s per-sequence flags, kept for its capacity

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        auto & drafting = drafting_buf;
        drafting.assign(n_seq, false);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            // greedy drafting leaves no candidates behind, so the verifier falls back to sample-and-match
            if (!params.probabilistic) {
                dp.result_q = nullptr;
            }

            // result_q is only set when the caller wants rejection, so it also gates the retune
            if (dp.result_q) {
                spec_retune(smpls, smpls_cfg, llama_get_model(ctx_dft), seq_id, dp.temp, dp.seed);
            }

            // a reset reseeds the chain, which breaks probabilistic drafting
            if (!dp.result_q) {
                common_sampler_reset(smpls[seq_id].get());
            }

            batch.add(dp.id_last, dp.pos0, seq_id, true);
        }

        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            SPC_ERR("llama_process returned %d\n", ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                const llama_token id_sampled = common_sampler_sample(smpl, ctx_dft, i_batch, true);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                // add drafted token for each sequence
                const llama_token id = dparams.at(seq_id).result_q ? id_sampled : cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);
                if (dp.result_p) {
                    dp.result_p->push_back(cur_p->data[0].p);
                }

                if (dp.result_q) {
                    dp.result_q->emplace_back(cur_p->data, cur_p->data + cur_p->size);
                }

                if ((params.n_max <= (int) result.size()) ||
                    (dp.n_max > 0 && dp.n_max <= (int) result.size())) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                batch.add(id, dp.pos0 + i + 1, seq_id, true);
            }

            if (batch.size() == 0) {
                break;
            }

            // evaluate the drafted tokens on the draft model
            ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            ++i;
        }

        for (auto & dp : dparams) {
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};


// EAGLE3 speculative decoding state
//
// Input of draft decoder: (This is different compared to MTP)
//   At "pos P", the decoder takes input pair (t_{P+1}, g_P), with RoPE at P.
//     - t_{P+1} = token at sequence pos P+1 (the *next* token after P)
//     - g_P     = encoder output = projection of target's extracted hidden states at P
//
// Deferred boundary (MTP doesn't have this issue):
//   Within a single process() call with n_tokens, we can only write decoder KV for
//   training pos 0..n_tokens-2. The last training pos (n_tokens-1) needs t_{n_tokens}
//   which lies *outside* this batch — it is the token target will sample next or the first token from next ubatch.
//   So the last training pos of each process() call is *deferred* to whichever next call has
//   the missing token in hand:
//     - multi-ubatch prefill: the next process()'s first token completes the pair
//                              (handled by the per-seq "cross-ubatch bridge")
//     - single-ubatch prefill / after verify: draft()'s seed step uses "dp.id_last"
//                              (target's freshest sample) to complete the pair
//
// Per-seq carry-over state:
//   pending_g_last    [n_embd_dec]  ┐  the deferred boundary's (g, pos). Set by
//   pending_pos_last  llama_pos     ┘  process() at end of ubatch (= last row);
//                                       rebased by accept() to first-non-accepted pos.
//   verify_g          [N × n_embd_dec] snapshot of process()'s encoder output;
//   verify_pos_first  llama_pos         consumed by accept() to recover the right
//   verify_g_rows     int32_t           pending_g_last row for any n_accepted value.
//
// Performance is overall good but there is waste in verify cycle:
//   process() runs encoder + decoder on the *full* verify batch including rows for
//   rejected drafts. The KV at those positions is then dropped.
//
// TODO: Not sure if we need optimization for this waste?
// If so we may need hybrid stash:
//      in verify mode, have process() only stash features and let draft() seed run
//      encoder+decoder on n_accepted+1 rows).
struct common_speculative_impl_draft_eagle3 : public common_speculative_impl {
    common_params_speculative_draft params;
    common_batch batch;     // decoder input, (token, g_embd) pairs
    common_batch batch_enc; // encoder input, built from the extracted target features

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd_dec = 0;       // draft hidden size
    int32_t n_embd_enc = 0;       // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;       // target model hidden size
    int32_t n_layer_tgt = 0;      // target model layer count

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;

    // [per-seq] deferred boundary state
    std::vector<std::vector<float>> pending_g_last;
    std::vector<llama_pos>          pending_pos_last;

    // [per-seq] set when process() skipped an embedding (image/audio) batch, so ctx_dft's
    // KV is behind ctx_tgt's by the length of that media span
    std::vector<bool> desync;

    // [per-seq] snapshot of the most recent process()'s encoder output, (n_max + 1) rows a sequence
    std::vector<common_spec_verify_rows> verify_g;     // [n_seq]
    std::vector<llama_pos>          verify_pos_first; // [n_seq] — pos of verify_g[seq][0]

    // scratch buffer for concatenated target features [n_tokens, n_embd_enc]
    std::vector<float> features_buf;
    std::vector<float> g_embd_buf;
    int32_t            n_tokens_cap = 0; // rows features_buf/g_embd_buf hold, fixed at init: the widest target batch

    common_speculative_impl_draft_eagle3(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        SPC_TRC("%s", "adding speculative implementation 'draft-eagle3'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%f, backend_sampling=%d\n", params.draft.n_max, params.draft.n_min, params.draft.p_min, (int) params.draft.backend_sampling);

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        GGML_ASSERT(ctx_tgt && ctx_dft && "EAGLE3 requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        if (target_layer_ids_n != 3) {
            throw std::runtime_error("draft model is not eagle3 (expected 3 extract layers, got " +
                                     std::to_string(target_layer_ids_n) + ")");
        }

        n_embd_tgt = llama_model_n_embd(model_tgt);
        n_embd_dec = llama_model_n_embd(model_dft);
        n_embd_enc = (int32_t) target_layer_ids_n * n_embd_tgt;
        n_layer_tgt = llama_model_n_layer(model_tgt);

        batch     = common_batch(ctx_dft);
        batch_enc = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // turn on extraction of the target layers' hidden states
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            if (target_layer_ids[k] < n_layer_tgt) {
                llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
            } else if (target_layer_ids[k] == n_layer_tgt) {
                llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ false);
            } else {
                GGML_ABORT("EAGLE3: target layer id %d exceeds target n_layer %d", target_layer_ids[k], n_layer_tgt);
            }
        }

        // turn on extraction of the draft model's pre-norm hidden state
        // (used both for the encoder output g_embd and the decoder pre-norm output).
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

        pending_g_last.assign(n_seq, std::vector<float>(n_embd_dec, 0.0f));
        pending_pos_last.assign(n_seq, -1);
        desync.assign(n_seq, false);

        // the per-batch scratch is sized once for the widest batch the target context takes (a ubatch): nothing
        // grows past it, a wider batch is refused instead of allocated
        n_tokens_cap = (int32_t) llama_n_ubatch(ctx_tgt);
        features_buf.assign((size_t) n_tokens_cap * n_embd_enc, 0.0f);
        g_embd_buf.assign((size_t) n_tokens_cap * n_embd_dec, 0.0f);

        // accept() reads row min(n_accepted, n_rows - 1) of verify_g and n_accepted never passes n_max
        verify_g.assign(n_seq, {});
        verify_pos_first.assign(n_seq, -1);
    }

    ~common_speculative_impl_draft_eagle3() override {
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }
        // expected state after prefill: ctx_dft has pos 0..N-2 (last position is deferred to
        // draft()'s seed step). Warn only if more than one position is missing.
        auto * ctx_dft = this->params.ctx_dft;
        if (seq_id >= 0 && seq_id < (llama_seq_id) n_seq && desync[seq_id]) {
            // the prompt ends with a media span that process() had to skip; ctx_dft is
            // known to be behind and is resynced on the next non-embedding batch
            SPC_DBG("ctx_dft is behind by a skipped media span (seq_id=%d) — will resync\n", (int) seq_id);
            return;
        }
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
        if (pos_max < N - 2) {
            SPC_WRN("ctx_dft pos_max=%d < N-2=%d — process() did not run on every prefill ubatch. "
                    "Drafts may degrade.\n",
                    (int) pos_max, N - 2);
        }
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        // an image or audio span from mtmd arrives as an embedding batch. the EAGLE3 decoder is fed
        // (token, g_embd) pairs and there is no token here, so the batch is skipped - but ctx_tgt does
        // consume it, leaving ctx_dft's KV short by the span. record that so the next text batch can
        // repair it, and drop the deferred boundary: its pair belongs to the last pre-media position
        if (!batch_in.has_token() || batch_in.has_embd()) {
            for (int k = 0; k < batch_in.size(); ++k) {
                const llama_seq_id seq_id = batch_in.tokens[k].seq_id;
                if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                    continue;
                }

                desync[seq_id]           = true;
                pending_pos_last[seq_id] = -1;
                verify_g[seq_id].batch(0);
            }

            return true;
        }

        const int32_t n_tokens = batch_in.size();
        if (n_tokens > n_tokens_cap) {
            // the scratch is sized once at init for the widest batch the target context takes: a wider one is not
            // allocated, the batch goes without speculation
            SPC_ERR("EAGLE3: batch of %d tokens does not fit the %d-token scratch\n", (int) n_tokens, (int) n_tokens_cap);
            return false;
        }

        // i_batch_beg[seq] / i_batch_end[seq]: inclusive batch indices of this seq's
        // first/last token in batch_in. Assumes per-seq tokens are contiguous within
        // the ubatch (server's default ordering).
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int k = 0; k < n_tokens; ++k) {
            const llama_seq_id seq_id = batch_in.tokens[k].seq_id;
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        // repair a sequence whose KV was left short by a skipped embedding batch. this batch's
        // positions start past the hole, which llama_batch_allocr either rejects outright or
        // silently accepts as a forward jump, leaving the hole in place. removing the sequence
        // drives seq_pos_max to -1 so the check is skipped and ctx_dft tracks ctx_tgt again from
        // here on. acceptance suffers until the draft has re-seen enough context; correctness
        // does not, since the target verifies every drafted token
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (!desync[seq_id] || i_batch_beg[seq_id] < 0) {
                continue;
            }

            llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, -1, -1);
            desync[seq_id] = false;
        }

        // Interleave each extract_layer's hidden state into a contiguous buffer of
        // shape [n_tokens, target_layer_ids_n * n_embd_tgt]. Then run EAGLE3 encoder
        // to get one g_embd row per token.
        // features_buf and g_embd_buf are sized at init for n_tokens_cap rows: the first n_tokens rows are in use

        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            const float * layer = target_layer_ids[k] < n_layer_tgt
                ? llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k])
                : llama_get_embeddings_nextn(ctx_tgt);
            if (!layer) {
                GGML_ABORT("EAGLE3: target layer %d input not extracted.", target_layer_ids[k]);
            }
            for (int32_t i = 0; i < n_tokens; ++i) {
                float * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                const float * src = layer + (size_t) i * n_embd_tgt;
                std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
            }
        }

        // llama_process() requires the full encoder batch to fit in n_ubatch.
        // Allow batch > ubatch: eagle3's per-token encoder can be chunked safely.
        const int32_t n_ubatch_dft = (int32_t) llama_n_ubatch(ctx_dft);
        for (int32_t i = 0; i < n_tokens; i += n_ubatch_dft) {
            const int32_t n_chunk = std::min(n_ubatch_dft, n_tokens - i);

            // the per-token encoder does not use positions, generate placeholder ones from the memory state
            batch_enc.clear();
            llama_pos pos = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), 0) + 1;
            for (int32_t j = 0; j < n_chunk; ++j) {
                batch_enc.add_embd({ features_buf.data() + (size_t) (i + j) * n_embd_enc, 1, (size_t) n_embd_enc }, &pos, 0, true);
                pos++;
            }

            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_ENCODE, batch_enc.get());
            if (rc != 0) {
                SPC_ERR("llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                        rc, (int) n_chunk, (int) i);
                return false;
            }

            // g_embd has shape [n_chunk, n_embd_dec] in ctx_dft's pre-norm embeddings buffer.
            const float * g_embd_chunk = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(g_embd_chunk && "EAGLE3 encoder produced no output.");
            std::memcpy(g_embd_buf.data() + (size_t) i * n_embd_dec,
                        g_embd_chunk,
                        (size_t) n_chunk * n_embd_dec * sizeof(float));
        }

        const float * g_embd = g_embd_buf.data();

        const size_t row_bytes = (size_t) n_embd_dec * sizeof(float);

        // EAGLE3 decoder input convention: at memory pos P the input pair is
        // (token[P+1], g_embd[P]). This shifts the token index "left by one" relative to g_embd.
        //
        // Per seq, in order:
        //   (a) cross-ubatch bridge — when applicable, write the previously-deferred
        //       pos using this ubatch's first token + pending_g_last.
        //   (b) main write loop — for k in [beg, end-1], write (token[k+1], g_embd[k])
        //       at pos[k]. The last training pos (k=end) is left unwritten = new
        //       deferred boundary, completed by the next process() or draft() call.
        //   (c) refresh deferred state — stash this ubatch's full g_embd into verify_g,
        //       update pending_g_last / pending_pos_last to the last row.
        batch.clear();

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            const int32_t beg = i_batch_beg[seq_id];
            const int32_t end = i_batch_end[seq_id];
            if (beg < 0 || end < 0) {
                continue;
            }

            // cross-ubatch bridge — complete the prior ubatch's deferred boundary.
            // Fires iff all three preconditions hold:
            //   1) pending_pos_last >= 0
            //   2) pending_pos_last + 1 == pos[beg]
            //   3) pending_pos_last > dft_pos_max // TODO: is this check needed?
            const llama_pos pending_pos = pending_pos_last[seq_id];
            if (pending_pos >= 0 && pending_pos + 1 == batch_in.tokens[beg].pos[0]) {
                const llama_pos dft_pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
                if (pending_pos > dft_pos_max) {
                    const int32_t idx = batch.add(batch_in.tokens[beg].id, pending_pos, seq_id, /*output=*/ false);
                    batch.set_embd(idx, { pending_g_last[seq_id].data(), 1, (size_t) n_embd_dec });
                }
            }

            for (int32_t k = beg; k < end; ++k) {
                const int32_t idx = batch.add(batch_in.tokens[k + 1].id, batch_in.tokens[k].pos[0], seq_id, /*output=*/ false);
                batch.set_embd(idx, { g_embd + (size_t) k * n_embd_dec, 1, (size_t) n_embd_dec });
            }

            // refresh deferred state: verify_g holds the rows accept() can read, the last row is kept in
            // pending_g_last straight from this batch
            const int32_t n_rows = end - beg + 1;
            verify_pos_first[seq_id] = batch_in.tokens[beg].pos[0];
            pending_pos_last[seq_id] = batch_in.tokens[end].pos[0];
            auto & vg = verify_g[seq_id];
            vg.batch(n_rows);
            if (vg.cap == 0) {
                vg.init(this->params.n_max, n_embd_dec);
            }
            const int32_t rows_kept = vg.keep();
            std::memcpy(vg.data.data(),          g_embd + (size_t) beg * n_embd_dec, row_bytes * rows_kept);
            std::memcpy(pending_g_last[seq_id].data(), g_embd + (size_t) end * n_embd_dec, row_bytes);
        }

        if (batch.size() > 0) {
            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (rc != 0) {
                SPC_ERR("llama_process(ctx_dft) failed rc=%d (n_tokens=%d, ubatch_pos[0]=%d)\n",
                        rc, (int) batch.size(), (int) batch_in.tokens[0].pos[0]);
                return false;
            }
        }

        return true;
    }

    std::vector<bool> drafting_buf; // draft()'s per-sequence flags, kept for its capacity

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        auto & drafting = drafting_buf;
        drafting.assign(n_seq, false);

        // Complete the deferred boundary pair (dp.id_last, pending_g_last) at memory
        // pos pending_pos_last. dp.id_last is target's freshest sample (= corrected
        // token after verify, or first generated token after prefill), matching the
        // EAGLE3 input convention (token[P+1], g_embd[P]) at pos P.
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }
            if (pending_pos_last[seq_id] < 0) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            common_sampler_reset(smpls[seq_id].get());

            llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, pending_pos_last[seq_id], -1);

            const int32_t idx = batch.add(dp.id_last, pending_pos_last[seq_id], seq_id, true);
            batch.set_embd(idx, { pending_g_last[seq_id].data(), 1, (size_t) n_embd_dec });
        }

        if (batch.size() == 0) {
            return;
        }

        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            SPC_ERR("llama_process returned %d\n", ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                common_sampler_sample(smpl, ctx_dft, i_batch, true);
                // pre-norm hidden state of this position becomes g_embd for the next step
                const float * prenorm = llama_get_embeddings_nextn_ith(ctx_dft, i_batch);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                // (configurable via --spec-draft-p-min, set to 0.0 to disable early-stop)
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (params.n_max <= (int) result.size()) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                const int32_t idx = batch.add(id, pending_pos_last[seq_id] + (i + 1), seq_id, true);
                batch.set_embd(idx, { prenorm, 1, (size_t) n_embd_dec });
            }

            if (batch.size() == 0) {
                break;
            }

            ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            ++i;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool /*is_other*/) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t n_rows = verify_g[seq_id].n_rows;
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_g = std::min<int32_t>(n_accepted, n_rows - 1);
        pending_pos_last[seq_id] = verify_pos_first[seq_id] + i_g;
        // only rows [0, cap) were stashed: the read stays inside the store process() sized
        std::memcpy(pending_g_last[seq_id].data(),
                    verify_g[seq_id].row(verify_g[seq_id].index(i_g)),
                    (size_t) n_embd_dec * sizeof(float));
    }

    // we only need to stash the deferred boundary's g_embd row for recurrent/hybrid targets:
    // their single-position checkpoints drop it on restore
    bool need_boundary_stash() const {
        const llama_model * model_tgt = llama_get_model(params.ctx_tgt);
        return llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt);
    }

    int state_by_row() const override { return need_boundary_stash() ? 2 : 0; }

    bool get_state(llama_seq_id seq_id, common_state_buf & data) const override {
        if (!need_boundary_stash()) {
            return false;
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq || pending_pos_last[seq_id] < 0) {
            return false;
        }

        const llama_pos          pos = pending_pos_last[seq_id];
        const std::vector<float> & g = pending_g_last[seq_id];

        data.resize(sizeof(llama_pos) + g.size() * sizeof(float));
        std::memcpy(data.data(),                     &pos,     sizeof(llama_pos));
        std::memcpy(data.data() + sizeof(llama_pos), g.data(), g.size() * sizeof(float));
        return true;
    }

    void set_state(llama_seq_id seq_id, const common_state_buf & data) override {
        if (!need_boundary_stash()) {
            return;
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        if (data.size() != sizeof(llama_pos) + (size_t) n_embd_dec * sizeof(float)) {
            return;
        }

        llama_pos pos = -1;
        std::memcpy(&pos, data.data(), sizeof(llama_pos));

        pending_pos_last[seq_id] = pos;
        pending_g_last[seq_id].resize(n_embd_dec);
        std::memcpy(pending_g_last[seq_id].data(), data.data() + sizeof(llama_pos), (size_t) n_embd_dec * sizeof(float));
    }
};

// DFlash: block-diffusion drafting with a draft-side KV cache injection
struct common_speculative_impl_draft_dflash : public common_speculative_impl {
    common_params_speculative_draft params;

    common_batch batch;        // noise tokens
    common_batch batch_inject; // target features for KV cache injection

    std::vector<float> features_buf; // [n_chunk, n_embd_enc] gathered target features

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd_dec = 0;  // draft hidden size
    int32_t n_embd_enc = 0;  // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;  // target model hidden size

    int32_t     block_size    = 0;
    llama_token mask_token_id = 0;

    // block-internal attention
    bool causal_attn = false;

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;

    // inject target features from the target's device buffer instead of host copies (env LLAMA_DFLASH_DEV=0 disables)
    bool use_dev_features = false;

    // when positive, use SWA Bounded Replay
    // ref: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf
    int32_t swa_bound = 0;

    common_speculative_impl_draft_dflash(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)
    {
        // DFlash input is [id_last, <mask> * (block_size-1)]: in-place denoising yields at most block_size-1 draft tokens
        init({
            /* .n_draft_max      = */ block_size - 1,
            /* .backend_sampling = */ true,
            /* .dev_features     = */ true,
            /* .nextn_masked     = */ true,
        });
    }

protected:
    // what init() sets up, per draft type
    struct dflash_options {
        int32_t n_draft_max;      // longest draft a block yields, n_max and n_min are clamped to it
        bool    backend_sampling; // the block logits can be sampled on the backend
        bool    dev_features;     // the target features can come from the target's device buffer
        bool    nextn_masked;     // h_nextn is only read at the output rows
    };

    common_speculative_impl_draft_dflash(const common_params_speculative & params, uint32_t n_seq,
            common_speculative_type type)
        : common_speculative_impl(type, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "DFlash requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        GGML_ASSERT(target_layer_ids_n > 0 && "DFlash model has no target_layer_ids");

        n_embd_tgt    = llama_model_n_embd(model_tgt);
        n_embd_dec    = llama_model_n_embd(model_dft);
        n_embd_enc    = (int32_t) target_layer_ids_n * n_embd_tgt;

        // read the trained block size from the dflash.block_size metadata key
        block_size = 16;
        {
            char buf[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.block_size", buf, sizeof(buf)) >= 0) {
                block_size = std::atoi(buf);
            }
            if (llama_model_meta_val_str(model_dft, "dflash.attention.causal", buf, sizeof(buf)) >= 0) {
                causal_attn = std::strcmp(buf, "true") == 0;
            }
        }

        mask_token_id = llama_vocab_mask(llama_model_get_vocab(model_dft));

        LOG_INF("%s: adding speculative implementation '%s'\n", __func__, common_speculative_type_to_str(type).c_str());
        LOG_INF("%s: - n_max=%d, n_min=%d, p_min=%.2f\n", __func__, this->params.n_max, this->params.n_min, this->params.p_min);
        LOG_INF("%s: - block_size=%d, mask_token_id=%d, n_extract=%u\n", __func__,
                block_size, mask_token_id, target_layer_ids_n);
    }

    void init(const dflash_options & opt) {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const llama_model * model_dft = llama_get_model(ctx_dft);

        const int32_t n_swa_dft = llama_model_n_swa(model_dft);

        {
            const bool is_swa_bounded = n_swa_dft > 1 && llama_model_meta_val_str(model_dft, "dflash.hyper_connection.count", nullptr, 0) >= 0;
            if (is_swa_bounded) {
                GGML_ASSERT(llama_model_n_layer(model_dft) == llama_model_n_layer_swa(model_dft));
                swa_bound = n_swa_dft - 1 + (int32_t) llama_n_rs_seq(ctx_tgt);
            }
        }

        const int32_t n_draft_max = opt.n_draft_max;
        if (this->params.n_max > n_draft_max || this->params.n_min > n_draft_max) {
            LOG_WRN("%s: requested draft size (n_max=%d, n_min=%d) exceeds the trained block size %d -- clamping to %d\n",
                    __func__, this->params.n_max, this->params.n_min, block_size, n_draft_max);
            this->params.n_max = std::min(this->params.n_max, n_draft_max);
            this->params.n_min = std::min(this->params.n_min, n_draft_max);
        }
        this->n_max = this->params.n_max;

        batch        = common_batch(ctx_dft);
        batch_inject = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(model_dft, sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling && opt.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // turn on extraction of the target layers' input embeddings
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
        }

        // the hidden state the draft was trained on: the layer input (default) or the attention input
        {
            char tap[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.target_feature_tap", tap, sizeof(tap)) >= 0 &&
                std::strcmp(tap, "layer_input") != 0) {
                if (std::strcmp(tap, "attn_input") != 0) {
                    throw std::runtime_error(std::string("DFlash: unknown target_feature_tap: ") + tap);
                }
                if (!llama_set_embeddings_layer_inp_attn(ctx_tgt, true)) {
                    throw std::runtime_error("DFlash: the draft reads the attention input, which this target does not expose");
                }
            }
        }

        // the device buffer keeps layers in ascending id order, the fc input expects target_layer_ids order
        {
            const char * env = getenv("LLAMA_DFLASH_DEV");
            const bool ascending = std::adjacent_find(target_layer_ids, target_layer_ids + target_layer_ids_n,
                    [](int32_t a, int32_t b) { return a >= b; }) == target_layer_ids + target_layer_ids_n;

            use_dev_features = opt.dev_features && ascending && (env == nullptr || atoi(env) != 0);
            if (use_dev_features) {
                llama_set_embeddings_layer_inp_dev(ctx_tgt, true);
                use_dev_features = llama_supports_embd_row(ctx_dft);
                if (!use_dev_features) {
                    llama_set_embeddings_layer_inp_dev(ctx_tgt, false);
                }
            }
            LOG_INF("%s: DFlash target features via %s\n", __func__, use_dev_features ? "device buffer" : "host copies");
        }

        llama_set_embeddings_nextn(ctx_dft, true, opt.nextn_masked);
        llama_set_causal_attn(ctx_dft, causal_attn); // DFlash needs non-causal attention unless the model says otherwise
    }

    // LiliCorr and the Inkling2 DSpark keep context features from h_nextn; the other heads only need the KV cache
    // called after the injection of a chunk, while h_nextn still holds the context features of batch_inject
    virtual void store_context_features(llama_seq_id /*seq_id*/, int32_t /*n_chunk*/) {}

    // whether store_context_features keeps anything, it reads the rows of one sequence's inject pass
    virtual bool stores_context() const { return false; }

public:
    ~common_speculative_impl_draft_dflash() override {
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }

        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(params.ctx_dft), seq_id);
        if (pos_max < N - 1) {
            LOG_WRN("%s: ctx_dft pos_max=%d < N-1=%d - process() did not run on every prefill ubatch. "
                    "Drafts may degrade.\n",
                    __func__, (int) pos_max, N - 1);
        }
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        // Target prefill may contain token IDs or multimodal embeddings. Both
        // produce the target-layer features used to seed the draft KV cache, so
        // embeddings are injected too, except the pinned ones skipped below.
        // TODO: revisit after https://github.com/ggml-org/llama.cpp/pull/24669 is merged
        const bool has_tokens     = batch_in.has_token();
        const bool has_embeddings = batch_in.has_embd();
        if (has_tokens == has_embeddings) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // per-seq inclusive batch range (assumes each seq's tokens are contiguous in the batch)
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int32_t k = 0; k < n_tokens; ++k) {
            const llama_seq_id seq_id = batch_in.tokens[k].seq_id;
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const int32_t n_ubatch = (int32_t) llama_n_ubatch(ctx_dft);

        // [inject-batch] LLAMA_DFLASH_INJECT_BATCH=1: the rows of every sequence go into one inject pass when they fit
        // one ubatch (decode rounds), instead of one pass per sequence
        static const bool inject_batch = getenv("LLAMA_DFLASH_INJECT_BATCH") != nullptr && atoi(getenv("LLAMA_DFLASH_INJECT_BATCH")) != 0;
        int32_t n_rows_all = 0;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            n_rows_all += i_batch_beg[seq_id] < 0 ? 0 : i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;
        }
        const bool batch_all = inject_batch && use_dev_features && !stores_context() && n_rows_all <= n_ubatch;
        if (batch_all) {
            batch_inject.clear();
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_beg[seq_id] < 0) {
                continue;
            }
            const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;

            // an M-RoPE image pins all its rows to one position, so a windowed draft
            // cache cannot free cells for it - skip it, the draft can jump over the gap
            const bool pos_pinned = batch_in.tokens[i_batch_beg[seq_id]].pos[0] == batch_in.tokens[i_batch_end[seq_id]].pos[0];
            if (has_embeddings && n_rows > 1 && pos_pinned) {
                continue;
            }

            int32_t start_offset = 0;
            if (swa_bound > 0) {
                const llama_pos pos_max = batch_in.tokens[i_batch_end[seq_id]].pos[0];
                start_offset = n_rows;
                while (start_offset > 0 &&
                        (int64_t) pos_max - (int64_t) batch_in.tokens[i_batch_beg[seq_id] + start_offset - 1].pos[0] < swa_bound) {
                    --start_offset;
                }
                if (start_offset > 0) {
                    const llama_pos p_first = batch_in.tokens[i_batch_beg[seq_id] + start_offset].pos[0];
                    const llama_pos p_last  = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
                    if (p_last >= 0 && p_first != p_last + 1) {
                        llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, -1, -1);
                    }
                }
            }
            if (batch_all) {
                for (int32_t i = start_offset; i < n_rows; ++i) {
                    const int32_t   row        = i_batch_beg[seq_id] + i;
                    const llama_pos p          = batch_in.tokens[row].pos[0];
                    const llama_pos pos_arr[4] = { p, p, p, 0 };
                    batch_inject.add_embd_row(row, pos_arr, seq_id, false);
                }
                continue;
            }

            for (int32_t offset = start_offset; offset < n_rows; offset += n_ubatch) {
                const int32_t n_chunk = std::min(n_ubatch, n_rows - offset);

                if (use_dev_features) {
                    // the features are the target batch rows in the target's device buffer
                    batch_inject.clear();
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        const int32_t   row        = i_batch_beg[seq_id] + offset + i;
                        const llama_pos p          = batch_in.tokens[row].pos[0];
                        const llama_pos pos_arr[4] = { p, p, p, 0 };
                        batch_inject.add_embd_row(row, pos_arr, seq_id, false);
                    }

                    const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get());
                    if (rc != 0) {
                        LOG_ERR("%s: llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                                __func__, rc, (int) n_chunk, (int) offset);
                        return false;
                    }
                    store_context_features(seq_id, n_chunk);
                    continue;
                }

                // gather target features per extract layer; the fused decode encodes and
                // injects them into the K/V cache at the target positions
                features_buf.resize((size_t) n_chunk * n_embd_enc);
                for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
                    const float * layer = llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k]);
                    if (!layer) {
                        GGML_ABORT("DFlash: target layer %d input not extracted.", target_layer_ids[k]);
                    }
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        float       * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                        const float * src = layer + (size_t) (i_batch_beg[seq_id] + offset + i) * n_embd_tgt;
                        std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
                    }
                }

                batch_inject.clear();
                for (int32_t i = 0; i < n_chunk; ++i) {
                    const llama_pos p = batch_in.tokens[i_batch_beg[seq_id] + offset + i].pos[0];
                    const llama_pos pos_arr[4] = { p, p, p, 0 };
                    batch_inject.add_embd({ features_buf.data() + (size_t) i * n_embd_enc, 1, (size_t) n_embd_enc }, pos_arr, seq_id, false);
                }
                const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get());
                if (rc != 0) {
                    LOG_ERR("%s: llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                            __func__, rc, (int) n_chunk, (int) offset);
                    return false;
                }
                store_context_features(seq_id, n_chunk);
            }
        }

        if (batch_all && batch_inject.size() > 0) {
            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get());
            if (rc != 0) {
                LOG_ERR("%s: llama_process(ctx_dft) failed rc=%d (n_tokens=%d, batched)\n", __func__, rc, (int) batch_inject.size());
                return false;
            }
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            const int32_t n_draft = params.n_max;
            const int32_t n_block_tokens = n_draft + 1;
            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, true);
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];

            auto * smpl = smpls[seq_id].get();

            auto & result = *dp.result;

            // greedily read the predicted block at this sequence's noise positions 1..n_block_tokens-1
            for (int32_t i = 1; i < n_block_tokens; ++i) {
                common_sampler_sample(smpl, ctx_dft, beg + i, true);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i - 1, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                if (cur_p->data[0].p < params.p_min) {
                    break;
                }

                common_sampler_accept(smpl, id, true);

                result.push_back(id);
                if (dp.result_p) {
                    dp.result_p->push_back(cur_p->data[0].p);
                }
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
            }
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

// DSpark: a semi-autoregressive Markov head (+ Confidence head) on the block, anchor-first block layout
struct common_speculative_impl_draft_dspark final : public common_speculative_impl_draft_dflash {
    // bonus anchor (SpecForge exports) when false: slot 0 is a bonus token, not a prediction slot
    bool sample_from_anchor = true;

    // the Markov head reads the context state of the last committed token (Inkling2 f_rnn)
    // it comes back from the injection as h_nextn, kept for the last ctx_rows positions of each sequence
    bool has_markov_context = false;
    size_t ctx_rows = 0;
    std::vector<float>     ctx_embd;
    std::vector<llama_pos> ctx_pos;

    // per-token state of the block tokens, n_embd_dec wide: the context state on the anchor row, [uniform | 1/temp] on the draft rows, see llama_batch_ext_select_n_embd_state
    // with probabilistic drafting the graph draws each block token from it and returns [token, k, ids, probs] in h_nextn
    std::vector<float>        block_state;
    std::vector<std::mt19937> draw_rng;
    std::vector<int64_t>      draw_seed; // the seed each generator was last seeded with (-1: reseed)

    common_speculative_impl_draft_dspark(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK)
    {
        const llama_model * model_dft = llama_get_model(this->params.ctx_dft);

        {
            char buf[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.sample_from_anchor", buf, sizeof(buf)) >= 0) {
                sample_from_anchor = std::strcmp(buf, "true") == 0;
            }
            if (llama_model_meta_val_str(model_dft, "dflash.has_markov_context", buf, sizeof(buf)) >= 0) {
                has_markov_context = std::strcmp(buf, "true") == 0;
            }
        }

        if (has_markov_context) {
            ctx_rows = (size_t) block_size + 1;
            ctx_embd.resize((size_t) n_seq * ctx_rows * (size_t) n_embd_dec);
            ctx_pos.assign((size_t) n_seq * ctx_rows, -1);
            block_state.reserve((size_t) n_seq * block_size * n_embd_dec);
            draw_rng.resize(n_seq);
            draw_seed.assign(n_seq, -1);
        }

        if (this->params.p_min > 0.0f) {
            char buf[16] = {};
            const bool has_conf =
                llama_model_meta_val_str(model_dft, "dflash.has_confidence_head", buf, sizeof(buf)) < 0 ||
                std::strcmp(buf, "true") == 0;
            if (!has_conf) {
                throw std::runtime_error("DSpark draft has no confidence head: please set --spec-draft-p-min 0");
            }
        }

        LOG_INF("%s: - sample_from_anchor=%s, has_markov_context=%s\n", __func__,
                sample_from_anchor ? "true" : "false", has_markov_context ? "true" : "false");

        // anchor-first DSpark yields a full block_size draft tokens
        // the context state is read back from h_nextn at every injected row
        // the markov context head returns its draft tokens in h_nextn, so its block logits are not sampled
        init({
            /* .n_draft_max      = */ sample_from_anchor ? block_size : block_size - 1,
            /* .backend_sampling = */ !has_markov_context,
            /* .dev_features     = */ true,
            /* .nextn_masked     = */ !has_markov_context,
        });
    }

protected:
    bool stores_context() const override { return has_markov_context; }

    void store_context_features(llama_seq_id seq_id, int32_t n_chunk) override {
        if (!has_markov_context) {
            return;
        }
        const float * state = llama_get_embeddings_nextn(params.ctx_dft);
        if (!state) {
            return;
        }
        const llama_pos pos_min = std::max(0, batch_inject.tokens.back().pos[0] - block_size);
        for (int32_t i = 0; i < n_chunk; ++i) {
            const llama_pos pos = batch_inject.tokens[i].pos[0];
            if (pos < pos_min) {
                continue;
            }
            const size_t slot = (size_t) seq_id * ctx_rows + (size_t) pos % ctx_rows;
            std::memcpy(ctx_embd.data() + slot * (size_t) n_embd_dec, state + (size_t) i * n_embd_dec, (size_t) n_embd_dec * sizeof(float));
            ctx_pos[slot] = pos;
        }
    }

    // context state of the token before the block, nullptr if it was not injected
    const float * get_context_state(llama_seq_id seq_id, llama_pos pos) const {
        if (pos < 0) {
            return nullptr;
        }
        const size_t slot = (size_t) seq_id * ctx_rows + (size_t) pos % ctx_rows;
        return ctx_pos[slot] == pos ? ctx_embd.data() + slot * (size_t) n_embd_dec : nullptr;
    }

public:
    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        // the markov context draws: reseed per request rather than per round, or two identical requests differ
        if (has_markov_context && seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            draw_seed[seq_id] = -1;
        }

        common_speculative_impl_draft_dflash::begin(seq_id, prompt);
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);
        std::vector<bool>    sampled    (n_seq,  false);

        block_state.clear();

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            // the Markov head reads the context state of the token before the block, no draft without it
            const float * state = has_markov_context ? get_context_state(seq_id, dp.pos0 - 1) : nullptr;
            if (has_markov_context && !state) {
                continue;
            }

            // the graph draws the block at the target's temperature, the verifier then does rejection sampling with q
            sampled[seq_id] = has_markov_context && params.probabilistic && dp.result_q && dp.temp > 0.0f && std::isfinite(dp.temp);
            if (sampled[seq_id] && draw_seed[seq_id] != dp.seed) {
                draw_seed[seq_id] = dp.seed;
                // the default seed means random; mixed so it differs from the target's, as in spec_retune
                draw_rng[seq_id].seed(dp.seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : dp.seed ^ 0x85ebca6bu);
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            const int32_t n_draft = params.n_max;
            const int32_t n_block_tokens = n_draft + (sample_from_anchor ? 0 : 1);

            // all blocks share one decode: a block that does not fit in the draft context fails every sequence's draft
            if ((uint64_t) dp.pos0 + n_block_tokens > llama_n_ctx_seq(ctx_dft)) {
                continue;
            }

            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                const int32_t idx = batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, !has_markov_context);
                if (state) {
                    // reserved up front, so the views of the earlier tokens stay valid
                    GGML_ASSERT(block_state.size() + n_embd_dec <= block_state.capacity());
                    float * row = block_state.data() + block_state.size();
                    if (i == 0) {
                        block_state.insert(block_state.end(), state, state + n_embd_dec);
                    } else {
                        block_state.resize(block_state.size() + n_embd_dec, 0.0f);
                        if (sampled[seq_id]) {
                            // u in [0, 1): a draw in double can round up to 1 in float
                            const float u = (float) std::uniform_real_distribution<double>(0.0, 1.0)(draw_rng[seq_id]);
                            row[0] = std::min(u, std::nextafter(1.0f, 0.0f));
                            row[1] = 1.0f / dp.temp;
                        }
                    }
                    batch.set_embd_state(idx, { row, 1, (size_t) n_embd_dec });
                }
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];

            auto * smpl = smpls[seq_id].get();

            auto & result = *dp.result;

            // bonus-anchor drafts read the mask positions only, like DFlash
            const int32_t i_draft_beg = sample_from_anchor ? 0 : 1;

            if (sampled[seq_id]) {
                // the tokens the graph drew, and the distribution q each one was drawn from
                const float * draws = llama_get_embeddings_nextn(ctx_dft);
                GGML_ASSERT(draws && "DSpark draws missing from h_nextn");
                for (int32_t i = i_draft_beg; i < n_block_tokens; ++i) {
                    const float * row = draws + (size_t) (beg + i) * n_embd_dec;
                    const int32_t n_cand = (int32_t) row[1];

                    auto & q = dp.result_q->emplace_back();
                    q.reserve(n_cand);
                    for (int32_t k = 0; k < n_cand; ++k) {
                        const float p = row[2 + n_cand + k];
                        q.push_back({ (llama_token) row[2 + k], std::log(p), p });
                    }
                    result.push_back((llama_token) row[0]);
                    if (dp.result_p && n_cand > 0) {
                        dp.result_p->push_back(row[2 + n_cand]);
                    }
                }
                if (result.size() < (size_t) params.n_min) {
                    result.clear();
                    dp.result_q->clear();
                }
                continue;
            } else if (has_markov_context) {
                // greedy drafts: the tokens the graph drew (argmax), read from h_nextn
                const float * draws = llama_get_embeddings_nextn(ctx_dft);
                GGML_ASSERT(draws && "DSpark draws missing from h_nextn");
                for (int32_t i = i_draft_beg; i < n_block_tokens; ++i) {
                    result.push_back((llama_token) draws[(size_t) (beg + i) * n_embd_dec]);
                    // [spec-ctrl] LLAMA_DSPARK_GREEDY_CONF=1 packs the argmax probability beside the token
                    if (dp.result_p && dspark_greedy_conf()) {
                        dp.result_p->push_back(draws[(size_t) (beg + i) * n_embd_dec + 1]);
                    }
                }
                if (result.size() < (size_t) params.n_min) {
                    result.clear();
                }
                continue;
            }

            // DSpark: read from the first draft slot, truncate below the confidence threshold
            const float * conf = params.p_min > 0.0f ? llama_get_embeddings_nextn(ctx_dft) : nullptr;
            for (int32_t i = i_draft_beg; i < n_block_tokens; ++i) {
                const int32_t idx = beg + i;

                if (conf && conf[(size_t) idx * n_embd_dec] < params.p_min) {
                    break;
                }

                common_sampler_sample(smpl, ctx_dft, idx, true);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                common_sampler_accept(smpl, id, true);

                result.push_back(id);
                if (dp.result_p) {
                    dp.result_p->push_back(cur_p->data[0].p);
                }
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
            }
        }

        // [spec-cap] the block is drafted whole (every sequence shares one decode), but a sequence whose server-side
        // cap (--spec-cost-depth, --spec-adaptive-n-max, --spec-group-rows) is shorter verifies only its first n_max
        if (params.cost_depth_max > 0 || params.adaptive_n_max || params.group_rows > 0) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                auto & dp = dparams[seq_id];
                if (i_block_beg[seq_id] < 0 || dp.n_max <= 0 || dp.result->size() <= (size_t) dp.n_max) {
                    continue;
                }
                dp.result->resize(dp.n_max);
                if (dp.result_q && dp.result_q->size() > (size_t) dp.n_max) {
                    dp.result_q->resize(dp.n_max);
                }
            }
        }
    }
};

// DFlash2: walks the lattice of the selector over the top-k candidates of the block
struct common_speculative_impl_draft_dflash2 final : public common_speculative_impl_draft_dflash {
    int32_t selector_top_k = 0;

    // probabilistic drafting: one generator per sequence and the seed it was last seeded with (-1: reseed)
    std::vector<std::mt19937> dflash2_rng;
    std::vector<int64_t>      dflash2_seed;

    common_speculative_impl_draft_dflash2(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2)
    {
        selector_top_k = llama_model_dflash_selector_top_k(llama_get_model(this->params.ctx_dft));
        dflash2_rng.resize(n_seq);
        dflash2_seed.assign(n_seq, -1);

        // DFlash2 reads its selector lattice from h_nextn and never consumes raw logits
        init({
            /* .n_draft_max      = */ block_size - 1,
            /* .backend_sampling = */ false,
            /* .dev_features     = */ true,
            /* .nextn_masked     = */ false,
        });
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            // reseed per request rather than per round, or two identical requests differ
            dflash2_seed[seq_id] = -1;
        }

        common_speculative_impl_draft_dflash::begin(seq_id, prompt);
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            const int32_t n_draft = params.n_max;
            const int32_t n_block_tokens = n_draft + 1;
            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, false);
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];

            auto & result = *dp.result;

            const float * lattice = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(lattice && "DFlash2 selector produced no lattice");

            // DFlash2 can instead sample each step and hand q to the verifier for rejection sampling
            const bool sample = params.probabilistic && dp.result_q;

            // greedy keeps temperature 1, sampling uses the target's
            const float temp = sample ? dp.temp : 1.0f;

            if (sample && dflash2_seed[seq_id] != dp.seed) {
                dflash2_seed[seq_id] = dp.seed;
                // the default seed means random; mixed so it differs from the target's, as in spec_retune
                dflash2_rng[seq_id].seed(dp.seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : dp.seed ^ 0x85ebca6bu);
            }

            std::vector<float>   probs;
            std::vector<int32_t> sorted_idx;

            int32_t predecessor = 0;
            for (int32_t i = 1; i < n_block_tokens; ++i) {
                const float * row = lattice + (size_t) (beg + i) * n_embd_dec;
                const int32_t top_k = selector_top_k;
                const float * scores = row + top_k + (size_t) predecessor * top_k;

                predecessor = (int32_t) std::distance(scores,
                        std::max_element(scores, scores + top_k));
                if (params.p_min > 0.0f || sample) {
                    // softmax(scores / temp) at the argmax, i.e. 1 / sum(exp((s_k - s_max) / temp))
                    probs.resize(top_k);
                    float sum = 0.0f;
                    for (int32_t k = 0; k < top_k; ++k) {
                        probs[k] = std::exp((scores[k] - scores[predecessor]) / temp);
                        sum += probs[k];
                    }
                    if (1.0f / sum < params.p_min) {
                        break;
                    }
                    for (int32_t k = 0; k < top_k; ++k) {
                        probs[k] /= sum;
                    }
                    if (dp.result_p) {
                        dp.result_p->push_back(1.0f / sum);
                    }
                }
                if (sample) {
                    // ggml_top_k leaves candidates unordered, so walk them by token id to keep a seed's draft stable
                    sorted_idx.resize(top_k);
                    for (int32_t k = 0; k < top_k; ++k) {
                        sorted_idx[k] = k;
                    }
                    std::sort(sorted_idx.begin(), sorted_idx.end(), [row](int32_t a, int32_t b) { return row[a] < row[b]; });

                    // a round-off overshoot keeps the argmax, which has q > 0
                    double u = std::uniform_real_distribution<double>(0.0, 1.0)(dflash2_rng[seq_id]);
                    for (const int32_t k : sorted_idx) {
                        u -= probs[k];
                        if (u < 0.0) {
                            predecessor = k;
                            break;
                        }
                    }

                    auto & q = dp.result_q->emplace_back();
                    q.reserve(top_k);
                    for (int32_t k = 0; k < top_k; ++k) {
                        q.push_back({ (llama_token) row[k], scores[k], probs[k] });
                    }
                }
                result.push_back((llama_token) row[predecessor]);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
                if (sample) {
                    dp.result_q->clear();
                }
            }
        }
    }
};

// LiliCorr: walks the lattice of the scorer over the top-k candidates of the block, which reads the
// context features of the anchor; they come back from the injection and are kept per sequence
struct common_speculative_impl_draft_lilicorr final : public common_speculative_impl_draft_dflash {
    int32_t lilicorr_top_k = 0;

    // context features of the last lilicorr_rows positions of each sequence, indexed by position
    size_t lilicorr_rows = 0;
    std::vector<float> lilicorr_embd;
    std::vector<llama_pos> lilicorr_pos;

    common_speculative_impl_draft_lilicorr(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR)
    {
        char lilicorr_meta[32] = {};
        lilicorr_top_k = llama_model_meta_val_str(llama_get_model(this->params.ctx_dft), "lilicorr.candidate_topk", lilicorr_meta, sizeof(lilicorr_meta)) >= 0
                ? std::atoi(lilicorr_meta) : 0;
        lilicorr_rows = (size_t) block_size + 1;
        const size_t lilicorr_slots = (size_t) n_seq * lilicorr_rows;
        lilicorr_embd.resize(lilicorr_slots * (size_t) n_embd_dec);
        lilicorr_pos.assign(lilicorr_slots, -1);

        // the context features are read back from h_nextn after a host copy injection
        init({
            /* .n_draft_max      = */ block_size - 1,
            /* .backend_sampling = */ false,
            /* .dev_features     = */ false,
            /* .nextn_masked     = */ false,
        });
    }

protected:
    bool stores_context() const override { return true; }

    void store_context_features(llama_seq_id seq_id, int32_t n_chunk) override {
        // Ordinary DFlash can write to the KV cache, but LiliCorr needs to store embeddings across sequences.
        const float * projected = llama_get_embeddings_nextn(params.ctx_dft);
        if (projected) {
            const size_t seq_offset = (size_t) seq_id * lilicorr_rows;
            const llama_pos pos_min = std::max(0, batch_inject.tokens.back().pos[0] - block_size);
            for (int32_t i = 0; i < n_chunk; ++i) {
                const llama_pos pos = batch_inject.tokens[i].pos[0];
                if (pos < pos_min) {
                    continue;
                }
                const size_t slot = seq_offset + (size_t) pos % lilicorr_rows;
                std::memcpy(lilicorr_embd.data() + slot * (size_t) n_embd_dec,
                        projected + (size_t) i * n_embd_dec, (size_t) n_embd_dec * sizeof(float));
                lilicorr_pos[slot] = pos;
            }
        }
    }

public:
    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts, all blocks have the same size
        std::vector<int32_t> i_block_beg(n_seq, -1);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            // the scorer reads a full block
            i_block_beg[seq_id] = batch.size();
            for (int32_t i = 0; i < block_size; ++i) {
                const int32_t idx = batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, false);
                // For LiliCorr drafting batch, set state embeddings for use in the associated transformer head.
                const llama_pos pos = dp.pos0 - 1;
                const size_t slot = (size_t) seq_id * lilicorr_rows + (size_t) pos % lilicorr_rows;
                batch.set_embd_state(idx, { lilicorr_embd.data() + slot * (size_t) n_embd_dec, 1, (size_t) n_embd_dec });
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg = i_block_beg[seq_id];

            auto & result = *dp.result;

            const float * lattice = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(lattice && "LiliCorr scorer produced no lattice");

            int32_t predecessor = 0;
            for (int32_t i = 1; i < params.n_max + 1; ++i) {
                const float * row = lattice + (size_t) (beg + i) * n_embd_dec;
                const int32_t top_k = lilicorr_top_k;
                const float * scores = row + top_k + (size_t) predecessor * top_k;

                predecessor = (int32_t) std::distance(scores,
                        std::max_element(scores, scores + top_k));
                if (params.p_min > 0.0f) {
                    // softmax(scores) at the argmax, i.e. 1 / sum(exp(s_k - s_max))
                    float sum = 0.0f;
                    for (int32_t k = 0; k < top_k; ++k) {
                        sum += std::exp(scores[k] - scores[predecessor]);
                    }
                    if (1.0f / sum < params.p_min) {
                        break;
                    }
                }
                result.push_back((llama_token) row[predecessor]);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
            }
        }
    }
};

struct common_speculative_impl_draft_mtp : public common_speculative_impl {
    common_params_speculative_draft params; // reuses the draft-model params slot (ctx_tgt/ctx_dft)

    common_batch batch;

    std::vector<common_sampler_ptr> smpls;

    std::vector<common_params_sampling> smpls_cfg;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd = 0;

    // One MTP draft driver, three modes (set once in the ctor):
    //   is_mem_shared (gemma4): shares the target KV, runs all heads in one graph.
    //   chain_heads (step35): n_mtp_layers trained heads, one per draft step.
    //   neither (qwen35 / qwen35moe): a single trained MTP head.
    int32_t n_mtp_layers  = 1;
    bool    is_mem_shared = false;   // gemma4
    bool    chain_heads   = false;   // derived in the ctor: n_mtp_layers > 1 && !is_mem_shared

    // Per-sequence cross-batch carryover: pair (h_p, x_{p+1}) at MTP pos p+1.
    // The last h-row of one process() call needs the first token of the NEXT
    // call to pair with, so it's stashed here until that next call fires.
    std::vector<std::vector<float>> pending_h;   // [n_seq][n_embd]

    std::vector<int32_t> i_batch_beg;
    std::vector<int32_t> i_batch_end;

    // Hidden rows from the most recent target verification batch, grouped by seq.
    // Row 0 corresponds to the sampled token, row N to the Nth accepted draft token. (n_max + 1) rows a sequence,
    // sized once: accept() never reads further (common/spec-verify-rows.h)
    std::vector<common_spec_verify_rows> verify_h;

    std::vector<int>                i_last;
    std::vector<std::vector<float>> chain_h;

    // target h rows on the device (llama_set_embeddings_nextn_dev): the catch-up in process() reads row k - 1 of the last
    // target decode in place, and row n_batch_tgt + seq_id for the first token of seq_id, uploaded from pending_h
    // pending_h stays on the host: process() and accept() fetch it before the next target decode overwrites the rows
    bool    dev_rows    = false;
    // the verify graph decides the round on the card (llama_set_spec_accept_dev): it writes the state slot and
    // copies the accepted h row to the scratch row itself, so pending_h never comes to the host between rounds
    bool    dev_accept  = false;
    int32_t n_batch_tgt = 0;
    int32_t n_seq_max_tgt = 0;
    std::vector<int32_t> verify_row0; // [n_seq] device row of the first verify row, see verify_h

    // [mtp-fold] LLAMA_MTP_FOLD=1: a decode/verify batch's catch-up waits for the next draft(), whose round-1 pass
    // carries the kept rows in front of the round-1 row: one pass fewer per step and no work on rejected rows
    struct fold_rows {
        int32_t   n_rows   = 0;  // 0: nothing deferred
        int32_t   n_kept   = -1; // set by accept(); -1 keeps every row the target memory still holds
        llama_pos pos0     = 0;
        int32_t   row0     = -1; // dev_rows: target row of row 0
        int32_t   pend_row = -1; // dev_rows: target row equal to pending_h
        uint64_t  epoch    = 0;  // dev_rows: the rows live until the next target decode
        std::vector<llama_token> ids;
        std::vector<float>       h0; // pending_h when deferred: row 0's pair
    };
    bool     fold_on      = false;
    bool     fold_warned  = false;
    bool     fold_warned_gap = false;
    uint64_t fold_epoch   = 0;
    uint64_t fold_n_pass  = 0;
    uint64_t fold_n_eager = 0;
    std::vector<fold_rows> fold;

    common_speculative_impl_draft_mtp(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_MTP, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "MTP requires ctx_tgt and ctx_dft to be set");

        n_embd = llama_model_n_embd_nextn(llama_get_model(ctx_dft));
        GGML_ASSERT(n_embd == llama_model_n_embd_nextn(llama_get_model(ctx_tgt)) &&
                "MTP input row width must match the target h_nextn width");
        n_mtp_layers = std::max(1, (int) llama_model_n_layer_nextn(llama_get_model(ctx_dft)));

        SPC_TRC("%s", "adding speculative implementation 'draft-mtp'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%.2f, n_embd=%d, backend_sampling=%d\n", this->params.n_max, this->params.n_min, this->params.p_min, n_embd, (int) this->params.backend_sampling);
        SPC_TRC("- gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n",
                this->params.n_gpu_layers,
                ggml_type_name(this->params.cache_type_k),
                ggml_type_name(this->params.cache_type_v),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        batch = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // only gemma4-assistant shares the target KV: a draft that borrows just the embeddings sets
        // ctx_other too, but keeps its own memory and must be caught up and rolled back like any draft
        char arch[64] = {0};
        llama_model_meta_val_str(llama_get_model(ctx_dft), "general.architecture", arch, sizeof(arch));
        is_mem_shared = llama_get_ctx_other(ctx_dft) == ctx_tgt && std::strcmp(arch, "gemma4-assistant") == 0;
        chain_heads   = n_mtp_layers > 1 && !is_mem_shared;

        llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ is_mem_shared);
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

        if (chain_heads) {
            this->params.n_max = std::min(this->params.n_max, n_mtp_layers);

            chain_h.assign(n_seq, {});
            for (auto & c : chain_h) {
                c.reserve((size_t) (this->params.n_max + 1) * n_embd);
            }
        }
        this->n_max = this->params.n_max;

        pending_h.assign(n_seq, std::vector<float>(n_embd, 0.0f));

        i_last.assign(n_seq, -1);
        i_batch_beg.assign(n_seq, -1);
        i_batch_end.assign(n_seq, -1);

        // the host verify rows cost (n_max + 1) x n_embd floats a sequence, not one prefill batch's worth: accept()
        // takes row min(n_accepted, n_rows - 1) and n_accepted never passes n_max, and the last row goes to
        // pending_h straight from the batch. the stores are allocated on their first batch, never grown
        verify_h.assign(n_seq, {});

        n_batch_tgt = (int32_t) llama_n_batch(ctx_tgt);
        n_seq_max_tgt = (int32_t) llama_n_seq_max(ctx_tgt);
        verify_row0.assign(n_seq, -1);

        // shared memory and chained heads keep the host rows
        if (!is_mem_shared && !chain_heads) {
            dev_rows = llama_set_embeddings_nextn_dev(ctx_tgt, true) && llama_set_ctx_state_src(ctx_dft, ctx_tgt);
            if (!dev_rows) {
                llama_set_ctx_state_src(ctx_dft, nullptr);
                llama_set_embeddings_nextn_dev(ctx_tgt, false);
            }
        }
        SPC_TRC("- target h rows on the device: %s\n", dev_rows ? "yes" : "no");

        // LLAMA_SPEC_DEVICE_ACCEPT=1: the greedy accept runs in the verify graph. It needs the device rows, the
        // scratch row it copies to is what the draft reads
        static const bool dev_accept_env = getenv("LLAMA_SPEC_DEVICE_ACCEPT") != nullptr && atoi(getenv("LLAMA_SPEC_DEVICE_ACCEPT")) != 0;
        if (dev_rows && dev_accept_env) {
            dev_accept = llama_set_spec_accept_dev(ctx_tgt, true);
            if (!dev_accept) {
                SPC_WRN("%s", "[spec-accept] the target refused the device accept, the round stays on the host\n");
            }
        }
        SPC_TRC("- speculative accept on the device: %s\n", dev_accept ? "yes" : "no");

        static const bool fold_env = getenv("LLAMA_MTP_FOLD") != nullptr && atoi(getenv("LLAMA_MTP_FOLD")) != 0;
        if (fold_env) {
            fold_on = !is_mem_shared && !chain_heads && n_mtp_layers == 1 && llama_n_rs_seq(ctx_dft) == 0 && !dev_accept;
            fold.resize(n_seq);
            SPC_INF("[mtp-fold] %s\n", fold_on ? "on" : "requested, off: needs one MTP head with its own KV");
        }
    }

    ~common_speculative_impl_draft_mtp() override {
        auto * ctx_dft = this->params.ctx_dft;
        if (dev_accept) {
            llama_set_spec_accept_dev(this->params.ctx_tgt, false);
        }
        if (dev_rows) {
            llama_set_ctx_state_src(ctx_dft, nullptr);
            llama_set_embeddings_nextn_dev(this->params.ctx_tgt, false);
        }
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    bool set_n_seq(uint32_t n_seq_new) override {
        auto * ctx_dft = this->params.ctx_dft;

        flush(-1);
        if (fold_on) {
            fold.resize(n_seq_new);
        }

        // backend chains above the new bound are released; new ids get one like the constructor gave
        for (llama_seq_id seq_id = (llama_seq_id) n_seq_new; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            llama_set_sampler(ctx_dft, seq_id, nullptr);
            llama_sampler_free(backend_chains[seq_id]);
            backend_chains[seq_id] = nullptr;
        }

        const size_t n_old = smpls.size();

        smpls.resize(n_seq_new);
        for (size_t i = n_old; i < smpls.size(); ++i) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            smpls[i].reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        backend_chains.resize(n_seq_new, nullptr);
        if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = (llama_seq_id) n_old; seq_id < (llama_seq_id) n_seq_new; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        if (chain_heads) {
            chain_h.resize(n_seq_new);
            for (auto & c : chain_h) {
                c.reserve((size_t) (this->params.n_max + 1) * n_embd);
            }
        }

        pending_h.resize(n_seq_new, std::vector<float>(n_embd, 0.0f));

        i_last.resize(n_seq_new, -1);
        i_batch_beg.resize(n_seq_new, -1);
        i_batch_end.resize(n_seq_new, -1);

        verify_h.resize(n_seq_new);
        verify_row0.resize(n_seq_new, -1);

        n_seq = n_seq_new;
        return true;
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        flush(seq_id);

        // reset here rather than per round, or two identical requests differ
        common_sampler_reset(smpls[seq_id].get());

        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }

        auto * ctx_dft = this->params.ctx_dft;
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);

        if (pos_max < N - 1 && !is_mem_shared) {
            SPC_WRN("ctx_dft pos_max=%d < N-1=%d - "
                    "process() hook may not have run on every prefill ubatch "
                    "(need_embd / output flag on every prompt position?). "
                    "Drafts may degrade.\n",
                    (int) pos_max, N - 1);
        }
    }

    std::vector<uint8_t>   fold_defer; // process() scratch: the sequences whose catch-up waits
    std::vector<llama_pos> fold_cap;   // the last position a catch-up may write, per sequence

    void fold_warn(llama_seq_id seq_id, const char * why, int a, int b) {
        if (!fold_warned) {
            fold_warned = true;
            SPC_WRN("[mtp-fold] seq %d: %s (%d vs %d), its deferred rows are dropped; logged once\n", seq_id, why, a, b);
        }
    }

    // the rows of a deferred batch still kept: the verdict's, none past the target memory or cap
    int32_t fold_n_keep(llama_seq_id seq_id, llama_pos cap) const {
        const auto & f = fold[seq_id];
        const int32_t n = f.n_kept >= 0 ? std::min(f.n_kept, f.n_rows) : f.n_rows;
        const llama_pos last = std::min(cap, llama_memory_seq_pos_max(llama_get_memory(params.ctx_tgt), seq_id));
        return std::max<int32_t>(0, std::min<int32_t>(n, last - f.pos0 + 1));
    }

    // append seq_id's kept rows, paired as the eager catch-up pairs them, and clear the deferral. Returns the
    // rows added, -1 when they no longer line up with the draft memory or the device rows were overwritten
    int32_t fold_take(llama_seq_id seq_id, llama_pos cap) {
        auto & f = fold[seq_id];
        if (f.n_rows == 0) {
            return 0;
        }
        const int32_t n = fold_n_keep(seq_id, cap);
        f.n_rows = 0;
        if (dev_rows && f.epoch != fold_epoch) {
            fold_warn(seq_id, "a target decode overwrote the device rows", (int) f.epoch, (int) fold_epoch);
            return -1;
        }
        if (n == 0) {
            return 0;
        }
        const llama_pos dft_max = llama_memory_seq_pos_max(llama_get_memory(params.ctx_dft), seq_id);
        if (dft_max != f.pos0 - 1) {
            fold_warn(seq_id, "draft memory pos_max does not precede the rows", (int) dft_max, (int) f.pos0);
            return -1;
        }
        for (int32_t j = 0; j < n; ++j) {
            const int32_t idx = batch.add(f.ids[j], f.pos0 + j, seq_id, false);
            if (dev_rows) {
                batch.set_embd_state_row(idx, j == 0 ? n_batch_tgt + seq_id : f.row0 + j - 1);
            } else {
                const float * h = j == 0 ? f.h0.data() : verify_h[seq_id].row(j - 1);
                batch.set_embd_state(idx, { h, 1, (size_t) n_embd });
            }
        }
        return n;
    }

    // the eager catch-up of the deferred rows of seq_id (-1: all), each capped at cap (nullptr: no cap)
    void fold_run_eager(llama_seq_id only, const std::vector<llama_pos> * cap) {
        batch.clear();
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) fold.size(); ++seq_id) {
            if (only < 0 || seq_id == only) {
                fold_take(seq_id, cap ? (*cap)[seq_id] : std::numeric_limits<llama_pos>::max());
            }
        }
        if (batch.size() == 0) {
            return;
        }
        fold_n_eager++;
        const int32_t rc = llama_process(params.ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (rc != 0) {
            SPC_ERR("[mtp-fold] catch-up llama_process(ctx_dft) failed rc=%d\n", (int) rc);
        }
    }

    void flush(llama_seq_id seq_id) override {
        if (fold_on && seq_id < (llama_seq_id) fold.size()) {
            fold_run_eager(seq_id, nullptr);
        }
    }

    void fold_stats(uint64_t & n_fold, uint64_t & n_eager) const override {
        n_fold  += fold_n_pass;
        n_eager += fold_n_eager;
    }

    // a sequence defers when its rows are a decode/verify batch: plain ids, all outputs, consecutive positions
    // right after what the draft memory holds. Prompt rows have their outputs off and catch up eagerly
    void fold_pick(const common_batch & b) {
        fold_defer.assign(n_seq, 0);
        auto * mem_dft = llama_get_memory(params.ctx_dft);
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            const int32_t beg = i_batch_beg[seq_id];
            if (beg < 0) {
                continue;
            }
            const llama_pos p0 = b.tokens[beg].pos[0];
            bool ok = true;
            for (int32_t k = beg; k <= i_batch_end[seq_id] && ok; ++k) {
                const auto & t = b.tokens[k];
                ok = t.seq_id == seq_id && t.id != LLAMA_TOKEN_NULL && t.output && t.pos[0] == p0 + (k - beg);
            }
            fold_defer[seq_id] = ok && llama_memory_seq_pos_max(mem_dft, seq_id) == p0 - 1;
        }
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        if (!batch_in.has_token() && !batch_in.has_embd()) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // remember the first and last batch index for each sequence
        std::fill(i_batch_beg.begin(), i_batch_beg.end(), -1);
        std::fill(i_batch_end.begin(), i_batch_end.end(), -1);

        for (int k = 0; k < n_tokens; ++k) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (batch_in.tokens[k].seq_id == seq_id) {
                    i_batch_end[seq_id] = k;
                    if (i_batch_beg[seq_id] < 0) {
                        i_batch_beg[seq_id] = k;
                    }
                }
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const size_t row_bytes = (size_t) n_embd * sizeof(float);

        // [mtp-fold] rows still deferred catch up first, up to where this batch restarts their sequence
        if (fold_on) {
            fold_epoch++;
            fold_cap.assign(n_seq, std::numeric_limits<llama_pos>::max());
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (i_batch_beg[seq_id] >= 0) {
                    fold_cap[seq_id] = batch_in.tokens[i_batch_beg[seq_id]].pos[0] - 1;
                }
            }
            fold_run_eager(-1, &fold_cap);
            fold_pick(batch_in);
        }

        // the device accept copies the accepted h row to the scratch row itself; when its node did not take
        // this batch (a mixed batch, an unbound sampler) the row is uploaded from pending_h as before
        const bool dev_scratch = dev_accept && llama_spec_accept_ran(ctx_tgt);
        if (dev_accept) {
            static bool accept_ran_logged = false;
            if (!accept_ran_logged && dev_scratch) {
                accept_ran_logged = true;
                SPC_INF("%s", "[spec-accept] the verify graph decides the round on the device\n");
            }
        }

        // if kv is shared with target (e.g Gemma4), then we can skip this catch-up decode
        if (!is_mem_shared) {
            batch.clear();

            // pair each token with the tgt embedding shifted right by one position, and
            // the first token of each sequence with the pending embedding from a previous run
            // assumes that the tokens in the batch are sequential for each sequence
            // i.e. we cannot have seq_id like this: [0, 0, 0, 1, 1, 0, 1, 1]
            //                                                       ^--- this is a problem
            // TODO:this is generally true, but would be nice to assert it
            if (dev_rows && !dev_scratch) {
                GGML_ASSERT(n_tokens <= n_batch_tgt && "the target batch exceeds the h_nextn device buffer");
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (i_batch_beg[seq_id] >= 0) {
                        llama_set_embeddings_nextn_rows(ctx_tgt, n_batch_tgt + seq_id, 1, pending_h[seq_id].data());
                    }
                }
            }

            const float * h_tgt = dev_rows ? nullptr : llama_get_embeddings_nextn(ctx_tgt);

            for (int k = 0; k < n_tokens; ++k) {
                const auto & t = batch_in.tokens[k];

                const llama_seq_id seq_id = t.seq_id;
                if (fold_on && fold_defer[seq_id]) {
                    continue;
                }

                // vision tokens carry an embedding instead of an id
                int32_t idx;
                if (t.id != LLAMA_TOKEN_NULL) {
                    idx = batch.add(t.id, t.pos[0], seq_id, false);
                } else if (t.source) {
                    idx = batch.add_embd(*t.source, t.source_row, t.embd.n_embd, t.pos.data(), seq_id, false);
                } else {
                    idx = batch.add_embd(t.embd, t.pos.data(), seq_id, false);
                }

                if (dev_rows) {
                    // with the device accept the catch-up's first token reads the accepted row of the round before
                    // (the accept node kept it in the second scratch row), else the one the host uploaded
                    batch.set_embd_state_row(idx, k == i_batch_beg[seq_id]
                            ? n_batch_tgt + (dev_scratch ? n_seq_max_tgt : 0) + seq_id : k - 1);
                    continue;
                }

                const float * h_row = k == i_batch_beg[seq_id]
                    ? pending_h[seq_id].data()
                    : h_tgt + (size_t) (k - 1) * n_embd;

                batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
            }

            auto * mem_dft = llama_get_memory(ctx_dft);

            if (fold_on) {
                fold_n_eager += batch.size() > 0 ? 1 : 0;
            }

            bool ok = true;
            for (int head = 0; head < n_mtp_layers && batch.size() > 0; ++head) {
                if (chain_heads) {
                    // ref: https://github.com/ggml-org/llama.cpp/pull/24340/changes#r3413498544
                    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                        if (i_batch_beg[seq_id] < 0) {
                            continue;
                        }
                        llama_memory_seq_rm(mem_dft, seq_id, batch_in.tokens[i_batch_beg[seq_id]].pos[0], -1);
                    }
                    llama_set_nextn_layer_offset(ctx_dft, head);
                }

                const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
                if (rc != 0) {
                    SPC_ERR("llama_process(ctx_dft) head=%d failed rc=%d (pos=%d)\n",
                            head, (int) rc, (int) batch_in.tokens[0].pos[0]);
                    ok = false;
                    break;
                }
            }

            if (chain_heads) {
                llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes
            }
            if (!ok) {
                return false;
            }
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_end[seq_id] < 0) {
                continue;
            }

            const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;
            if (fold_on && fold_defer[seq_id]) {
                auto & f = fold[seq_id];
                f.n_rows   = n_rows;
                f.n_kept   = -1;
                f.pos0     = batch_in.tokens[i_batch_beg[seq_id]].pos[0];
                f.row0     = i_batch_beg[seq_id];
                f.pend_row = i_batch_end[seq_id];
                f.epoch    = fold_epoch;
                f.ids.resize(n_rows);
                for (int32_t j = 0; j < n_rows; ++j) {
                    f.ids[j] = batch_in.tokens[i_batch_beg[seq_id] + j].id;
                }
                if (!dev_rows) {
                    f.h0.assign(pending_h[seq_id].begin(), pending_h[seq_id].end());
                }
            }
            if (is_mem_shared && !batch_in.tokens[i_batch_end[seq_id]].output) {
                verify_h[seq_id].batch(0);
                continue;
            }

            const bool all_rows_output = std::all_of(
                    batch_in.tokens.begin() + i_batch_beg[seq_id],
                    batch_in.tokens.begin() + i_batch_end[seq_id] + 1,
                    [](const common_batch::token & token) { return token.output; });
            const int32_t h_rows = is_mem_shared && !all_rows_output ? 1 : n_rows;
            const int32_t h_offset = is_mem_shared && !all_rows_output ? i_batch_end[seq_id] : i_batch_beg[seq_id];

            auto & vh = verify_h[seq_id];
            vh.batch(h_rows);

            if (dev_rows) {
                // the rows stay on the device until the next target decode, only the pending row comes to the host
                // (the device accept copies it to the scratch row itself, so it never leaves the card)
                verify_row0[seq_id] = h_offset;
                if (!dev_scratch) {
                    llama_get_embeddings_nextn_rows(ctx_tgt, h_offset + h_rows - 1, 1, pending_h[seq_id].data());
                }
                continue;
            }

            // rows [0, cap) go where accept() can read them, the last row seeds pending_h from the batch: a 2048-row
            // prefill leaves (n_max + 1) rows a sequence, not one per batch row
            if (vh.cap == 0) {
                vh.init(this->n_max, n_embd);
            }

            const int32_t rows_kept = vh.keep();
            for (int32_t i = 0; i < rows_kept; ++i) {
                const float * h = llama_get_embeddings_nextn_ith(ctx_tgt, h_offset + i);
                std::memcpy(vh.row(i), h, row_bytes);
            }

            const float * h_last = rows_kept == h_rows
                ? vh.row(h_rows - 1)
                : llama_get_embeddings_nextn_ith(ctx_tgt, h_offset + h_rows - 1);
            std::memcpy(pending_h[seq_id].data(), h_last, row_bytes);
        }

        return true;
    }

    // LLAMA_MTP_GATE=<p>: Gufo's chain gate (gufo-org/gufo, MIT). A proposal under the gate is still verified and
    // ends the chain, in place of p_min dropping it. GATE_STEP raises the gate per depth, GATE_MARGIN gates on
    // p1 - p2, GATE_DROP drops a proposal under it once GATE_DROP_MIN drafts are in.
    struct chain_gate {
        bool  on       = getenv("LLAMA_MTP_GATE") != nullptr;
        float base     = env_f("LLAMA_MTP_GATE", 0.75f);
        float step     = env_f("LLAMA_MTP_GATE_STEP", 0.0f);
        bool  margin   = env_f("LLAMA_MTP_GATE_MARGIN", 0.0f) != 0.0f;
        float drop     = env_f("LLAMA_MTP_GATE_DROP", 0.0f);
        int   drop_min = (int) env_f("LLAMA_MTP_GATE_DROP_MIN", 2.0f);
        // LLAMA_MTP_DEEP=<ctx>:<n>: from position ctx on, a draft is at most n long (a verify row costs more at depth)
        int   deep_ctx = 0;
        int   deep_n   = 0;

        chain_gate() {
            const char * v = getenv("LLAMA_MTP_DEEP");
            if (v == nullptr || sscanf(v, "%d:%d", &deep_ctx, &deep_n) != 2) {
                deep_ctx = deep_n = 0;
            }
        }

        static float env_f(const char * name, float def) {
            const char * v = getenv(name);
            return v && *v ? std::strtof(v, nullptr) : def;
        }
    } gate;

    std::vector<bool> started; // [spec-ctrl] the sequences this round's chain began with

    // LLAMA_MTP_STEP_PROF=1: host/device split of the draft loop, printed every 64 rounds
    struct step_prof {
        bool    on = getenv("LLAMA_MTP_STEP_PROF") != nullptr;
        int64_t n_rounds = 0, n_steps = 0;
        int64_t t_round = 0, t_proc = 0, t_sync = 0, t_sample = 0, t_gap = 0, t_last_end = 0;
    } prof;

    std::vector<bool> drafting_buf; // draft()'s per-sequence flags, kept for its capacity

    // whether a deferred batch rides this round-1 pass. One whose kept rows do not end right before its round-1 row,
    // or a round with nothing drafting, catches up eagerly
    bool fold_pre(const common_speculative_draft_params_vec & dparams) {
        bool any_drafting = false;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            any_drafting |= dparams[seq_id].drafting;
        }
        bool any = false;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            const auto & f = fold[seq_id];
            if (f.n_rows == 0) {
                continue;
            }
            const auto & dp = dparams[seq_id];
            if (!any_drafting ||
                (dp.drafting && f.pos0 + fold_n_keep(seq_id, std::numeric_limits<llama_pos>::max()) != dp.pos0)) {
                if (dp.drafting && !fold_warned_gap) {
                    fold_warned_gap = true;
                    SPC_WRN("[mtp-fold] seq %d: kept rows end at %d, round 1 is at %d; caught up eagerly, logged once\n",
                            seq_id, (int) (f.pos0 + fold_n_keep(seq_id, std::numeric_limits<llama_pos>::max())) - 1,
                            (int) dp.pos0);
                }
                fold_run_eager(seq_id, nullptr);
                continue;
            }
            any = true;
        }
        return any;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        const int64_t t_round0 = prof.on ? ggml_time_us() : 0;
        if (prof.on && prof.t_last_end) {
            prof.t_gap += t_round0 - prof.t_last_end;
        }

        // [mtp-fold] deferred rows ride the round-1 pass
        const bool folding = fold_on && fold_pre(dparams);

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        auto & drafting = drafting_buf;
        drafting.assign(n_seq, false);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            // greedy drafting leaves no candidates behind, so the verifier falls back to sample-and-match
            if (!params.probabilistic) {
                dp.result_q = nullptr;
            }

            // result_q is only set when the caller wants rejection, so it also gates the retune
            if (dp.result_q) {
                spec_retune(smpls, smpls_cfg, llama_get_model(ctx_dft), seq_id, dp.temp, dp.seed);
            }

            // a reset reseeds the chain, which breaks probabilistic drafting
            if (!dp.result_q) {
                common_sampler_reset(smpls[seq_id].get());
            }

            const bool    deferred = folding && fold[seq_id].n_rows > 0;
            const int32_t n_fold   = deferred ? fold_take(seq_id, dp.pos0 - 1) : 0;
            const int32_t idx = batch.add(dp.id_last, dp.pos0, seq_id, true);
            if (folding && dev_rows) {
                // a batch reads all its states from host memory or all from device rows
                int32_t row = fold[seq_id].pend_row;
                if (!deferred || n_fold < 0) {
                    row = n_batch_tgt + seq_id;
                    llama_set_embeddings_nextn_rows(params.ctx_tgt, row, 1, pending_h[seq_id].data());
                }
                batch.set_embd_state_row(idx, row);
            } else if (dev_rows && dev_accept && llama_spec_accept_ran(params.ctx_tgt)) {
                // round 1 reads the scratch row the verify graph's accept copied the accepted h row to; a batch whose
                // graph had no accept node (the prompt) left that row stale, so the host row is the one to read
                batch.set_embd_state_row(idx, n_batch_tgt + seq_id);
            } else {
                batch.set_embd_state(idx, { pending_h[seq_id].data(), 1, (size_t) n_embd });
            }

            i_last[seq_id] = idx;

            if (chain_heads) {
                chain_h[seq_id].assign(pending_h[seq_id].begin(), pending_h[seq_id].end());
            }
        }

        // a sequence that does not draft this round brings its deferred rows along, outputs off
        for (llama_seq_id seq_id = 0; folding && seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (!drafting[seq_id]) {
                fold_take(seq_id, std::numeric_limits<llama_pos>::max());
            }
        }
        const bool fold_rows_in = folding && batch.size() > n_drafting;

        // LLAMA_MTP_GROUP_EQUAL=1: with several sequences drafting, none stops early on p_min or the gate, so every
        // verify is the same width and the hybrid memory's equal split keeps them in one ubatch. Unequal widths split
        // the verify into one ubatch per sequence, which reads the weights once per stream
        static const bool group_equal_env = getenv("LLAMA_MTP_GROUP_EQUAL") != nullptr &&
                                            atoi(getenv("LLAMA_MTP_GROUP_EQUAL")) != 0;
        const bool group_equal = group_equal_env && n_drafting > 1;
        // LLAMA_MTP_GROUP_DEPTH="d1,d2,...": with k sequences drafting, each drafts at most dk (the last entry for
        // more). A verify of k x (d + 1) rows reads more distinct experts as k grows, so a shallower draft pays sooner
        static const std::vector<int> group_depth_tab = [] {
            std::vector<int> v;
            const char * e = getenv("LLAMA_MTP_GROUP_DEPTH");
            for (const char * p = e; p != nullptr && *p != '\0';) {
                v.push_back(atoi(p));
                p = strchr(p, ',');
                p = p != nullptr ? p + 1 : nullptr;
            }
            return v;
        }();
        const int group_cap = group_depth_tab.empty() ? 0
                                                      : group_depth_tab[std::min<size_t>(n_drafting, group_depth_tab.size()) - 1];

        // [spec-ctrl] the chain stops when one more step does not pay for the group, and the verified depth is picked
        // after; the drafted sequences share that depth so their verifies stay one ubatch
        const bool ctrl_on = ctrl != nullptr && ctrl->on;
        const int64_t t_ctrl0 = ctrl_on ? ggml_time_us() : 0;
        int32_t ctrl_ctx = 0;
        if (ctrl_on) {
            started = drafting;
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (started[seq_id]) {
                    ctrl_ctx = std::max<int32_t>(ctrl_ctx, dparams[seq_id].pos0);
                }
            }
        }

        int i = 0;

        while (n_drafting > 0) {
            const int64_t t_step0 = ctrl_on ? ggml_time_us() : 0;
            const int     k_step  = n_drafting;
            // each step decodes under a different head, i.e. a different decoder layer, and
            // KV is per layer. process() filled this layer's KV only for positions < pos0
            // (prompt + accepted prefix) — nothing in the draft region yet. so reset the
            // draft region (the seq_rm lower bound is pos0, leaving the prompt KV intact)
            // and select head i so it rebuilds its own layer's KV there; decoding just the
            // latest token would leave its attention reading cells only another head wrote.
            if (chain_heads) {
                auto * mem_dft = llama_get_memory(ctx_dft);
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (drafting[seq_id]) {
                        llama_memory_seq_rm(mem_dft, seq_id, dparams[seq_id].pos0, -1);
                    }
                }
                llama_set_nextn_layer_offset(ctx_dft, i);
            }

            const int64_t t_p0 = prof.on ? ggml_time_us() : 0;
            int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }
            fold_n_pass += fold_rows_in && i == 0 ? 1 : 0;

            // the verify's tokens known so far, hinted while this step runs on the GPU
            if (ple_verify_hint && !chain_heads && !is_mem_shared && params.ctx_tgt) {
                hint_verify_ple(dparams, drafting, i == 0);
            }
            int64_t t_p1 = 0;
            if (prof.on) {
                t_p1 = ggml_time_us();
                llama_synchronize(ctx_dft);
                const int64_t t_p2 = ggml_time_us();
                prof.t_proc += t_p1 - t_p0;
                prof.t_sync += t_p2 - t_p1;
                prof.n_steps++;
                t_p1 = t_p2;
            }

            // rebuild the batch for the next step: the growing-KV paths re-add only the
            // new token (the KV already holds the prefix), while chained heads re-add the
            // whole prefix at the next head. dropped sequences are simply not re-added.
            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                const llama_token id_sampled = common_sampler_sample(smpl, ctx_dft, i_last[seq_id], true);
                const float * h_row = llama_get_embeddings_nextn_ith(ctx_dft, i_last[seq_id]);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                // add drafted token for each sequence
                const llama_token id = dparams.at(seq_id).result_q ? id_sampled : cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                bool gate_stop = false;
                if (group_equal || ctrl_on) {
                    // drafts to n_max: a low-confidence proposal costs one verify row, a split costs a weight pass
                } else if (gate.on) {
                    const int   depth = (int) dparams.at(seq_id).result->size();
                    const float p1    = cur_p->data[0].p;
                    const float conf  = gate.margin ? p1 - (cur_p->size > 1 ? cur_p->data[1].p : 0.0f) : p1;
                    if (conf < gate.drop && depth >= gate.drop_min) {
                        drafting[seq_id] = false;
                        n_drafting--;
                        continue;
                    }
                    gate_stop = conf < gate.base + gate.step * (float) depth;
                } else if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);
                if (dp.result_p) {
                    dp.result_p->push_back(cur_p->data[0].p);
                }

                if (dp.result_q) {
                    dp.result_q->emplace_back(cur_p->data, cur_p->data + cur_p->size);
                }

                // the caller may cap this step's draft per sequence (--spec-adaptive-n-max); dp.n_max <= 0 is no cap
                if (gate_stop || params.n_max <= (int) result.size() || (group_cap > 0 && group_cap <= (int) result.size()) ||
                    (gate.deep_n > 0 && dp.pos0 >= gate.deep_ctx && gate.deep_n <= (int) result.size()) ||
                    (dp.n_max > 0 && dp.n_max <= (int) result.size())) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                if (chain_heads) {
                    // ref: https://github.com/ggml-org/llama.cpp/pull/24340#discussion_r3448031546
                    chain_h[seq_id].insert(chain_h[seq_id].end(), h_row, h_row + n_embd);

                    const int n_rows = (int) result.size() + 1; // id_last + tokens drafted so far
                    for (int t = 0; t < n_rows; ++t) {
                        const llama_token tok = (t == 0) ? dp.id_last : result[t - 1];
                        const int32_t idx = batch.add(tok, dp.pos0 + t, seq_id, t == n_rows - 1);
                        batch.set_embd_state(idx, { chain_h[seq_id].data() + (size_t) t * n_embd, 1, (size_t) n_embd });
                        i_last[seq_id] = idx;
                    }
                } else if (is_mem_shared) {
                    // note: with shared memory (e.g. Gemma4 assistants) we use the same position for all draft tokens
                    // ref: https://github.com/huggingface/transformers/blob/effde20942e3f82a1b97449f60b3a48c5ff96145/docs/source/en/model_doc/gemma4_assistant.md?plain=1#L36-L37
                    const int32_t idx = batch.add(id, dp.pos0, seq_id, true);
                    batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
                    i_last[seq_id] = idx;
                } else {
                    const int32_t idx = batch.add(id, dp.pos0 + i + 1, seq_id, true);
                    if (dev_accept) {
                        // round 2 reads the row the round-1 draft graph wrote into the target's h_nextn buffer
                        batch.set_embd_state_row(idx, n_batch_tgt + 2*n_seq_max_tgt + seq_id);
                    } else {
                        batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
                    }
                    i_last[seq_id] = idx;
                }
            }

            if (prof.on) {
                prof.t_sample += ggml_time_us() - t_p1;
            }

            if (ctrl_on) {
                const int64_t t_now = ggml_time_us();
                ctrl->cost.add_draft_step(k_step, (float) (t_now - t_step0) / 1000.0f);
                if (batch.size() > 0 && !ctrl->explore() && !ctrl_extend(dparams, started, drafting, ctrl_ctx, (double) (t_now - t_ctrl0) / 1000.0)) {
                    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                        drafting[seq_id] = false;
                    }
                    n_drafting = 0;
                    batch.clear();
                }
            }

            if (batch.size() == 0) {
                break;
            }

            ++i;
        }

        if (ctrl_on) {
            ctrl_cut(dparams, started, ctrl_ctx, (double) (ggml_time_us() - t_ctrl0) / 1000.0);
        }

        if (prof.on) {
            prof.t_last_end = ggml_time_us();
            prof.t_round += prof.t_last_end - t_round0;
            if (++prof.n_rounds % 64 == 0) {
                const double ns = std::max<int64_t>(1, prof.n_steps), nr = prof.n_rounds;
                fprintf(stderr, "mtp-prof: rounds %" PRId64 " steps/round %.2f | draft %.2f ms/round, between %.2f ms/round | per step: process %.2f sync %.2f sample+h %.2f ms\n",
                        prof.n_rounds, ns / nr, prof.t_round / nr / 1e3, prof.t_gap / std::max(1.0, nr - 1) / 1e3,
                        prof.t_proc / ns / 1e3, prof.t_sync / ns / 1e3, prof.t_sample / ns / 1e3);
            }
        }

        if (chain_heads) {
            llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    // [spec-ctrl] survival of every token drafted so far, per started sequence
    std::vector<std::vector<float>> ctrl_surv(const common_speculative_draft_params_vec & dparams, const std::vector<bool> & started) const {
        std::vector<std::vector<float>> surv;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (!started[seq_id]) {
                continue;
            }
            const auto & dp   = dparams[seq_id];
            const bool   smp  = dp.result_q != nullptr;
            const auto & conf = dp.result_p ? *dp.result_p : std::vector<float>();
            std::vector<float> sv(dp.result->size());
            for (size_t j = 0; j < sv.size(); ++j) {
                sv[j] = ctrl->survival(smp, conf, (int32_t) j);
            }
            surv.push_back(std::move(sv));
        }
        return surv;
    }

    // one more step pays when its predicted tokens per ms beat the best depth drafted so far; a sequence's next
    // token is predicted at its latest confidence
    bool ctrl_extend(const common_speculative_draft_params_vec & dparams, const std::vector<bool> & started,
            const std::vector<bool> & drafting, int32_t n_ctx, double spent_ms) const {
        std::vector<std::vector<float>> surv = ctrl_surv(dparams, started);
        std::vector<float> next;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (!started[seq_id]) {
                continue;
            }
            const auto & dp = dparams[seq_id];
            if (!drafting[seq_id] || !dp.result_p || dp.result_p->empty()) {
                next.push_back(drafting[seq_id] ? ctrl->survival(dp.result_q != nullptr, {}, (int32_t) dp.result->size()) : -1.0f);
                continue;
            }
            next.push_back(ctrl->calib[dp.result_q != nullptr ? 1 : 0].survival(dp.result_p->back(), (int32_t) dp.result->size()));
        }
        return common_spec_ctrl_extend(surv, next, ctrl->cost, n_ctx, spent_ms);
    }

    void ctrl_cut(common_speculative_draft_params_vec & dparams, const std::vector<bool> & started, int32_t n_ctx, double spent_ms) {
        const auto surv = ctrl_surv(dparams, started);
        int32_t d_max = 0;
        for (const auto & sv : surv) {
            d_max = std::max<int32_t>(d_max, (int32_t) sv.size());
        }
        if (surv.empty() || d_max == 0) {
            return;
        }
        const int32_t d = ctrl->explore() ? d_max : common_spec_ctrl_pick(surv, d_max, ctrl->cost, n_ctx, spent_ms);
        bool cut = false;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!started[seq_id] || (int32_t) dp.result->size() <= d) {
                continue;
            }
            dp.result->resize(d);
            if (dp.result_q && (int32_t) dp.result_q->size() > d) {
                dp.result_q->resize(d);
            }
            if (dp.result_p && (int32_t) dp.result_p->size() > d) {
                dp.result_p->resize(d);
            }
            cut = true;
        }
        ctrl->n_trunc += cut ? 1 : 0;
        common_spec_ctrl_log(*ctrl, d);
    }

    // LLAMA_PLE_VERIFY_HINT=1: the verify batch [id_last, drafts...] has its PLE rows read during the draft, a
    // position as soon as its token is drafted. The verify takes a row only when its ids match, so the bytes are
    // the ones it would have read itself
    const bool ple_verify_hint = [] {
        const char * e = getenv("LLAMA_PLE_VERIFY_HINT");
        return e != nullptr && atoi(e) != 0;
    }();

    void hint_verify_ple(const common_speculative_draft_params_vec & dparams, const std::vector<bool> & drafting, bool first) {
        constexpr int32_t n_lead_max = 4; // n-gram predecessors from the prompt
        bool any = false;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            const auto & dp = dparams[seq_id];
            if (!drafting[seq_id] || !dp.prompt || !dp.result || (int32_t) dp.prompt->size() != dp.pos0) {
                continue;
            }
            if (!first && dp.result->empty()) {
                continue;
            }
            const int32_t n_lead = std::min<int32_t>(n_lead_max, dp.pos0);
            std::vector<llama_token> toks(dp.prompt->end() - n_lead, dp.prompt->end());
            toks.push_back(dp.id_last);
            toks.insert(toks.end(), dp.result->begin(), dp.result->end());
            // positions already queued are skipped, so each call reads only the newest token's rows
            llama_ple_hint(params.ctx_tgt, seq_id, dp.pos0 - n_lead, toks.data(), (int32_t) toks.size(), n_lead);
            any = true;
        }
        if (any) {
            llama_ple_launch(params.ctx_tgt);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool /*is_other*/) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t n_rows = verify_h[seq_id].n_rows;
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_h = std::min<int32_t>(n_accepted, n_rows - 1);
        if (fold_on && fold[seq_id].n_rows > 0) {
            fold[seq_id].n_kept   = i_h + 1;
            fold[seq_id].pend_row = verify_row0[seq_id] + i_h;
        }
        if (dev_rows) {
            // process() already fetched the last row, and the device accept copies the accepted row to the
            // scratch row itself, so there is nothing left for the host to fetch
            if (!(dev_accept && llama_spec_accept_ran(params.ctx_tgt)) && i_h != n_rows - 1) {
                llama_get_embeddings_nextn_rows(params.ctx_tgt, verify_row0[seq_id] + i_h, 1, pending_h[seq_id].data());
            }
            return;
        }
        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        // only rows [0, cap) were stashed: the read stays inside the store process() sized
        std::memcpy(pending_h[seq_id].data(), verify_h[seq_id].row(verify_h[seq_id].index(i_h)), row_bytes);
    }

    bool get_state(llama_seq_id seq_id, common_state_buf & data) const override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return false;
        }

        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        data.resize(row_bytes);
        // with the device accept pending_h is not kept on the host: the scratch row holds the accepted h row
        if (dev_accept) {
            return llama_get_embeddings_nextn_rows(params.ctx_tgt, n_batch_tgt + seq_id, 1, (float *) data.data());
        }
        std::memcpy(data.data(), pending_h[seq_id].data(), row_bytes);
        return true;
    }

    // pending_h is the h_nextn row of the last token of a batch, so mid-batch it is that token's row; a shared
    // memory keeps only the output rows
    int state_by_row() const override { return is_mem_shared ? 2 : 1; }

    bool get_state_row(llama_seq_id seq_id, int32_t row, common_state_buf & data) const override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq || row < 0) {
            return false;
        }

        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        data.resize(row_bytes);
        if (dev_rows) {
            llama_get_embeddings_nextn_rows(params.ctx_tgt, row, 1, (float *) data.data());
            return true;
        }
        const float * h = llama_get_embeddings_nextn_ith(params.ctx_tgt, row);
        if (h == nullptr) {
            return false;
        }
        std::memcpy(data.data(), h, row_bytes);
        return true;
    }

    void set_state(llama_seq_id seq_id, const common_state_buf & data) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        if (data.size() != row_bytes) {
            return;
        }
        flush(seq_id);
        if (dev_accept) {
            llama_set_embeddings_nextn_rows(params.ctx_tgt, n_batch_tgt + seq_id, 1, (const float *) data.data());
            return;
        }
        std::memcpy(pending_h[seq_id].data(), data.data(), row_bytes);
    }
};

// state of self-speculation (simple implementation, not ngram-map)
struct common_speculative_impl_ngram_simple : public common_speculative_impl {
    common_params_speculative_ngram_map params;

    // shared across all sequences
    common_ngram_simple_config config;

    common_speculative_impl_ngram_simple(
            const common_params_speculative & params, uint32_t n_seq,
            common_ngram_simple_config config)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE, n_seq, params.ngram_simple.size_m)
        , params(params.ngram_simple)
        , config(config)
    {
        SPC_TRC("%s", "adding speculative implementation 'ngram-simple'\n");
        SPC_TRC("- size_n=%d, size_m=%d, min_hits=%d\n",
                this->params.size_n, this->params.size_m, this->params.min_hits);
    }

    void begin(llama_seq_id /*seq_id*/, const llama_tokens & /*prompt*/) override {
        // noop
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            *dp.result = common_ngram_simple_draft(config, *dp.prompt, dp.id_last);
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

struct common_speculative_impl_ngram_map_k : public common_speculative_impl {
    // n_seq configs
    std::vector<common_ngram_map> config;

    common_speculative_impl_ngram_map_k(
            const common_ngram_map & config,
            uint32_t n_seq)
        : common_speculative_impl(config.key_only ? COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K
            : COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V, n_seq, config.size_value)
    {
        for (uint32_t i = 0; i < n_seq; i++) {
            this->config.push_back(config);
        }

        SPC_TRC("adding speculative implementation '%s'\n", common_speculative_type_to_str(this->type).c_str());
        SPC_TRC("- size_key=%d, size_value=%d, key_only=%d, min_hits=%d\n",
                config.size_key, config.size_value, config.key_only, config.min_hits);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        GGML_ASSERT(seq_id < (llama_seq_id) n_seq);

        common_ngram_map_begin(config[seq_id], prompt);
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_ngram_map_draft(config[seq_id], *dp.prompt, dp.id_last, *dp.result);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        GGML_ASSERT((seq_id < (llama_seq_id) config.size()));

        if (is_other) {
            return;
        }

        common_ngram_map_accept(config[seq_id], n_accepted);
    }
};

struct common_speculative_impl_ngram_mod : public common_speculative_impl {
    common_params_speculative_ngram_mod params;

    // shared across all sequences
    common_ngram_mod mod;

    // enable trace logging if LLAMA_TRACE is set
    const bool verbose;

    struct seq_info {
        // the last position in the prompt that was added to the ngram container
        size_t i_last = 0;

        // length of the last drafted n-gram (number of tokens returned by draft)
        size_t n_draft_last = 0;

        // consecutive accept rounds with low acceptance fraction (< 0.5)
        int n_low = 0;
    };

    std::vector<seq_info> sinfos;

    common_speculative_impl_ngram_mod(
            const common_params_speculative & params,
            uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_MOD, n_seq, params.ngram_mod.n_max)
        , params(params.ngram_mod)
        , mod(params.ngram_mod.n_match, 4*1024*1024)
        , verbose(std::getenv("LLAMA_TRACE") != nullptr) {
        static_assert(sizeof(llama_token) == sizeof(common_ngram_mod::entry_t));

        SPC_TRC("%s", "adding speculative implementation 'ngram-mod'\n");
        SPC_TRC("- n_match=%d, n_max=%d, n_min=%d\n",
                this->params.n_match, this->params.n_max, this->params.n_min);
        SPC_TRC("- mod size=%zu (%.3f MB)\n",
                mod.size(), (float)(mod.size_bytes())/1024/1024);

        if (this->params.n_match < 16) {
            SPC_WRN("ngram_mod n_match=%d is too small - poor quality is possible, "
                    "see: https://github.com/ggml-org/llama.cpp/pull/19164\n", this->params.n_match);
        }

        sinfos.resize(n_seq);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        auto & sinfo = sinfos[seq_id];

        sinfo.i_last = 0;
        sinfo.n_draft_last = 0;

        const size_t n = mod.get_n();
        if (prompt.size() < n) {
            return;
        }

        for (size_t i = 0; i < prompt.size() - n; ++i) {
            mod.add(prompt.data() + i);
        }

        sinfo.i_last = prompt.size() - n;

        const double f = (double)mod.get_used() / (double)mod.size();
        SPC_TRC("ngram_mod occupancy = %zu/%zu (%.2f)\n", mod.get_used(), mod.size(), f);

        constexpr double f_thold = 0.25;
        if (f > f_thold) {
            SPC_WRN("ngram_mod occupancy %.2f exceeds threshold (%.2f) - resetting\n", f, f_thold);

            mod.reset();
        }
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        sinfo.n_draft_last = 0;

        const size_t cur_len = prompt.size();
        if (cur_len < mod.get_n()) {
            return;
        }

        const size_t n = mod.get_n();

        // add new ngrams in chunks
        if (sinfo.i_last + 32 < cur_len) {
            for (size_t i = sinfo.i_last; i < cur_len - n; ++i) {
                mod.add(prompt.data() + i);
            }

            sinfo.i_last = cur_len - n;
        }

        result.resize(n + params.n_max);
        for (size_t i = 0; i < n - 1; ++i) {
            result[i] = prompt.at(cur_len - n + 1 + i);
        }
        result[n - 1] = dparams.id_last;

        for (int i = 0; i < params.n_max; ++i) {
            const llama_token token = mod.get(result.data() + i);
            if (token == common_ngram_mod::EMPTY) {
                if (i < params.n_min) {
                    result.clear();
                    return;
                }

                result.resize(n + i);
                break;
            }
            result[n + i] = token;
        }

        // only return the m tokens that were drafted
        for (size_t i = 0; n + i < result.size(); ++i) {
            result[i] = result[n + i];
        }
        result.resize(result.size() - n);

        // store length of drafted n-gram for later acceptance analysis
        sinfo.n_draft_last = result.size();
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (is_other) {
            return;
        }

        auto & sinfo = sinfos[seq_id];

        // compute acceptance fraction if we have a recorded draft length
        if (sinfo.n_draft_last > 0) {
            const double f_acc = (double)n_accepted / (double)sinfo.n_draft_last;
            if (f_acc < 0.25) {
                sinfo.n_low++;
                if (sinfo.n_low >= 5) {
                    if (verbose) {
                        SPC_TRC("low acceptance streak (%d) - resetting ngram_mod\n", sinfo.n_low);
                    }

                    mod.reset();
                    sinfo.n_low = 0;
                    sinfo.i_last = 0;
                }
            } else {
                sinfo.n_low = 0;
            }
        }
    }
};

struct common_speculative_impl_ngram_cache : public common_speculative_impl {
    common_params_speculative_ngram_cache params;

    uint16_t n_draft;

    // the context cache is a window of the conversation and is bounded in bytes: one distinct n-gram costs its map
    // node, its key and the following-token counts (~192 B), and a token adds at most one n-gram per size. Past the
    // budget, or at a new conversation, the cache is rebuilt from the tail of the window
    static constexpr size_t k_context_max_bytes = 4ull << 20;
    static constexpr size_t k_entry_bytes       = 192;
    static constexpr size_t k_context_max_tokens = k_context_max_bytes / (k_entry_bytes * (LLAMA_NGRAM_MAX - LLAMA_NGRAM_MIN + 1));

    struct seq_info {
        size_t cache_size = 0; // number of tokens in n-gram cache

        common_ngram_cache ngram_cache_context;
        common_ngram_cache ngram_cache_dynamic;
        common_ngram_cache ngram_cache_static;
    };

    std::vector<seq_info> sinfos;

    common_speculative_impl_ngram_cache(
            const common_params_speculative & params,
            uint32_t n_seq,
            uint16_t n_draft)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE, n_seq, n_draft)
        , params(params.ngram_cache)
        , n_draft(n_draft)
    {
        const auto & ngram = params.ngram_cache;

        SPC_TRC("%s", "adding speculative implementation 'ngram-cache'\n");
        SPC_TRC("- n_draft=%d, cache_static=%s, cache_dynamic=%s\n",
                n_draft,
                ngram.lookup_cache_static.empty() ? "none" : ngram.lookup_cache_static.c_str(),
                ngram.lookup_cache_dynamic.empty() ? "none" : ngram.lookup_cache_dynamic.c_str());

        sinfos.resize(n_seq);

        if (!ngram.lookup_cache_static.empty()) {
            try {
                auto ngram_cache_static = common_ngram_cache_load(ngram.lookup_cache_static);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_static = ngram_cache_static;
                }
            } catch (const std::ifstream::failure &) {
                SPC_ERR("failed to open static lookup cache: %s\n", ngram.lookup_cache_static.c_str());
                GGML_ABORT("Couldn't read static lookup cache");
            }
        }

        if (!ngram.lookup_cache_dynamic.empty()) {
            try {
                auto ngram_cache_dynamic = common_ngram_cache_load(ngram.lookup_cache_dynamic);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_dynamic = ngram_cache_dynamic;
                }
            } catch (const std::ifstream::failure &) {
                std::error_code ec;
                const bool exists = std::filesystem::exists(ngram.lookup_cache_dynamic, ec);
                if (!exists && !ec) {
                    // missing file is created on destruction
                    SPC_WRN("dynamic lookup cache file does not exist: %s, starting with empty cache\n",
                            ngram.lookup_cache_dynamic.c_str());
                } else {
                    SPC_ERR("failed to open dynamic lookup cache: %s\n", ngram.lookup_cache_dynamic.c_str());
                    GGML_ABORT("Couldn't read dynamic lookup cache");
                }
            }
        }
    }

    ~common_speculative_impl_ngram_cache() override {
        if (params.lookup_cache_dynamic.empty() || sinfos.empty()) {
            return;
        }

        auto & dynamic_cache = sinfos.front().ngram_cache_dynamic;
        for (auto & sinfo : sinfos) {
            common_ngram_cache_merge(dynamic_cache, sinfo.ngram_cache_context);
        }

        SPC_INF("saving dynamic lookup cache at %s\n", params.lookup_cache_dynamic.c_str());
        common_ngram_cache_save(dynamic_cache, params.lookup_cache_dynamic);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & /*prompt*/) override {
        // a new conversation starts from an empty context cache: the previous one's n-grams are not its history,
        // and the map only ever grew before this
        sinfos[seq_id].cache_size = 0;
        sinfos[seq_id].ngram_cache_context.clear();
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        llama_tokens inp;
        inp.reserve(prompt.size() + 1);
        for (size_t j = 0; j < prompt.size(); ++j) {
            inp.push_back(prompt[j]);
        }
        inp.push_back(dparams.id_last);

        if (sinfo.cache_size < inp.size()) {
            // Update context ngram cache with the full history so n-grams
            // ending at the new tokens have their preceding context
            common_ngram_cache_update(
                    sinfo.ngram_cache_context,
                    LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                    inp, inp.size() - sinfo.cache_size, false);
            sinfo.cache_size = inp.size();

            // the map has no eviction: past the byte budget it is rebuilt from the tail of the conversation it can
            // hold, so its size is bounded by the window and not by the conversation
            if (sinfo.ngram_cache_context.size() > k_context_max_bytes / k_entry_bytes) {
                const size_t n_keep = std::min(inp.size(), k_context_max_tokens);
                llama_tokens tail(inp.end() - (ptrdiff_t) n_keep, inp.end());

                sinfo.ngram_cache_context.clear();
                common_ngram_cache_update(
                        sinfo.ngram_cache_context,
                        LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                        tail, tail.size(), false);
                sinfo.cache_size = inp.size();
            }
        }

        result.push_back(dparams.id_last);

        common_ngram_cache_draft(
                inp, result, n_draft, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                sinfo.ngram_cache_context,
                sinfo.ngram_cache_dynamic,
                sinfo.ngram_cache_static);

        if (result.size() > 0) {
            // delete first token in result (which is the id_last token)
            result.erase(result.begin());
        }
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

// [spec-copy] copy drafting: a trigram index over the request's prediction (and, with from_prompt, over the prompt and
// the reply so far). The candidate whose preceding tokens match the tail longest is copied forward. A lone generating
// sequence may draft up to copy.n_max, so a verify can be longer than the drafter's; a group drafts at its depth.
struct common_speculative_impl_copy : public common_speculative_impl {
    common_params_speculative_copy params;

    static constexpr size_t n_pos_key = 8; // positions kept per trigram, the most recent ones

    struct index {
        std::unordered_map<uint64_t, std::vector<uint32_t>> pos; // trigram -> positions of the token after it
        size_t n_done = 0;                                       // tokens indexed

        void clear() {
            pos.clear();
            n_done = 0;
        }

        static uint64_t key(llama_token a, llama_token b, llama_token c) {
            return ((uint64_t) (uint32_t) a * 0x9E3779B97F4A7C15ull) ^ ((uint64_t) (uint32_t) b << 21) ^ (uint64_t) (uint32_t) c;
        }

        // index the trigrams of src[0..n) whose next token is known
        void extend(const llama_tokens & src, size_t n) {
            for (size_t p = std::max<size_t>(n_done, 3); p < n; ++p) {
                auto & v = pos[key(src[p - 3], src[p - 2], src[p - 1])];
                if (v.size() >= n_pos_key) {
                    v.erase(v.begin());
                }
                v.push_back((uint32_t) p);
            }
            n_done = std::max(n_done, n);
        }
    };

    struct seq_state {
        llama_tokens pred;
        index        idx_pred;
        index        idx_ctx;
        llama_tokens ctx;      // prompt + reply + the last sampled token, the text a match is checked against
        int32_t      offer    = 0;
        int32_t      n_last   = 0;
        int32_t      cooldown = 0;
        int32_t      ctx_cooldown = 0; // rounds without context matches after a context copy failed
        bool         last_ctx     = false;

        // [spec-copy-agree] this round's best context match of at least the agreement minimum, 0 = none
        size_t       agree_q = 0;
        int32_t      agree_m = 0;
    };

    const int32_t agree_min = common_spec_copy_agree_min();

    // [spec-copy-wide] the length ladder and its evidence, shared by every sequence
    common_spec_copy_width wide;
    const common_spec_cost * cost = nullptr;
    mutable int32_t wide_last = 0; // the widened length last logged
    static constexpr int32_t wide_base = 16;

    uint64_t n_agree_offered = 0; // agreement copies that replaced the drafter's draft
    uint64_t n_agree_refused = 0; // candidates whose first token disagreed

    std::vector<seq_state> seqs;

    common_speculative_impl_copy(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_COPY, n_seq, params.copy.n_max)
        , params(params.copy) {
        seqs.resize(n_seq);
        for (auto & s : seqs) {
            s.offer = this->params.n_first;
        }
        wide.max_len = std::min(common_spec_copy_width::env_max(), this->params.n_max);
        LOG_INF("%s: adding speculative implementation 'copy': n_max %d, first offer %d, context match %d, from prompt %d, "
                "agree match %d, wide %d\n",
                __func__, this->params.n_max, this->params.n_first, this->params.min_match, this->params.from_prompt ? 1 : 0,
                agree_min, wide.max_len);
        if (common_spec_copy_width::env_max() > this->params.n_max) {
            LOG_WRN("%s: [spec-copy-wide] LLAMA_SPEC_COPY_WIDE=%d is capped by --spec-copy-n-max %d\n",
                    __func__, common_spec_copy_width::env_max(), this->params.n_max);
        }
    }

    bool set_n_seq(uint32_t n_seq_new) override {
        seqs.resize(n_seq_new);
        for (uint32_t i = n_seq; i < n_seq_new; ++i) {
            seqs[i].offer = params.n_first;
        }
        n_seq = n_seq_new;
        return true;
    }

    void begin(llama_seq_id seq_id, const llama_tokens & /*prompt*/) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) seqs.size()) {
            return;
        }
        auto & s = seqs[seq_id];
        s.idx_ctx.clear();
        s.ctx.clear();
        s.offer        = params.n_first;
        s.n_last       = 0;
        s.cooldown     = 0;
        s.ctx_cooldown = 0;
    }

    void set_prediction(llama_seq_id seq_id, const llama_tokens & pred) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) seqs.size()) {
            return;
        }
        auto & s = seqs[seq_id];
        s.pred = pred;
        s.idx_pred.clear();
        s.idx_pred.extend(s.pred, s.pred.size());
    }

    bool process(const common_batch & /*batch*/) override {
        return true;
    }

    // tokens before src[q] that match the tail of ctx, at most 64
    static int32_t match_len(const llama_tokens & src, size_t q, const llama_tokens & ctx) {
        int32_t m = 0;
        while (m < 64 && (size_t) m < q && (size_t) m < ctx.size() && src[q - 1 - m] == ctx[ctx.size() - 1 - m]) {
            ++m;
        }
        return m;
    }

    void draft_one(seq_state & s, common_speculative_draft_params & dp) {
        const llama_tokens & prompt = *dp.prompt;

        // ctx is prompt + id_last; when it no longer starts with what was indexed (a rollback, a new turn), reindex
        llama_tokens nctx;
        nctx.reserve(prompt.size() + 1);
        nctx.assign(prompt.begin(), prompt.end());
        nctx.push_back(dp.id_last);
        const size_t nd = s.idx_ctx.n_done;
        if (nd > 0 && (nd > nctx.size() || nd > s.ctx.size() || !std::equal(s.ctx.begin(), s.ctx.begin() + nd, nctx.begin()))) {
            s.idx_ctx.clear();
        }
        s.ctx.swap(nctx);

        const size_t n = s.ctx.size();
        if (n < 3) {
            return;
        }
        s.agree_m = 0;
        if (params.from_prompt || agree_min > 0) {
            // the trigram ending at the tail itself is not indexed: its next token is the one being drafted
            s.idx_ctx.extend(s.ctx, n);
        }

        // test hook: LLAMA_SPEC_COPY_TEST=1 offers the last cap tokens of the context as the copy every round, so a
        // model whose replies never repeat still runs long verifies, partial accepts and their rollback
        static const bool copy_test = getenv("LLAMA_SPEC_COPY_TEST") != nullptr;
        if (copy_test && n > 8) {
            const int32_t cap = std::min<int32_t>({dp.n_max_copy > 0 ? dp.n_max_copy : dp.n_max, params.n_max, (int32_t) n - 1});
            if (cap > 0) {
                dp.result->assign(s.ctx.end() - cap - 1, s.ctx.end() - 1);
                s.n_last = cap;
            }
            return;
        }

        if (s.cooldown > 0) {
            s.cooldown--;
            return;
        }
        if (s.ctx_cooldown > 0) {
            s.ctx_cooldown--;
        }

        const uint64_t k = index::key(s.ctx[n - 3], s.ctx[n - 2], s.ctx[n - 1]);

        const llama_tokens * best_src = nullptr;
        size_t  best_q = 0;
        int32_t best_m = 0;
        auto scan = [&](const index & idx, const llama_tokens & src, int32_t m_min, size_t q_end) {
            auto it = idx.pos.find(k);
            if (it == idx.pos.end()) {
                return;
            }
            for (auto rit = it->second.rbegin(); rit != it->second.rend(); ++rit) {
                const size_t q = *rit;
                if (q >= q_end) {
                    continue;
                }
                const int32_t m = match_len(src, q, s.ctx);
                // [spec-copy-wide] an equal match further back has more text after it to copy
                const bool longer = wide.max_len > 0 && best_src != nullptr && m == best_m && src.size() - q > best_src->size() - best_q;
                if (m >= m_min && (m > best_m || longer)) {
                    best_m = m;
                    best_q = q;
                    best_src = &src;
                }
            }
        };
        if (!s.pred.empty()) {
            scan(s.idx_pred, s.pred, 3, s.pred.size());
        }
        // a group verifies at the drafter's depth, where a context match has little to gain over the drafter and a
        // false one costs every stream its round: only the prediction there
        const bool alone = dp.n_max_copy > 0;
        if (params.from_prompt && alone && s.ctx_cooldown == 0) {
            scan(s.idx_ctx, s.ctx, params.min_match, n);
        }
        if (best_src == nullptr) {
            // [spec-copy-agree] a shorter context match waits for the drafter's first token
            if (agree_min > 0 && alone) {
                const llama_tokens * keep_src = best_src;
                scan(s.idx_ctx, s.ctx, agree_min, n);
                if (best_src != nullptr) {
                    s.agree_q = best_q;
                    s.agree_m = best_m;
                }
                best_src = keep_src;
            }
            return;
        }

        const int32_t cap = std::min<int32_t>(dp.n_max_copy > 0 ? dp.n_max_copy : dp.n_max, s.offer);
        const int32_t len = copy_len(s, dp, best_src->size() - best_q, best_m);

        // alone, a copy shorter than 4 is left to the drafter; in a group the copy must fill the group's depth, else
        // the verify ubatch splits
        const int32_t len_min = std::max(1, std::min(4, dp.n_max_copy > 0 ? cap : dp.n_max));
        if (len < len_min) {
            return;
        }
        dp.result->assign(best_src->begin() + best_q, best_src->begin() + best_q + len);
        s.n_last   = len;
        s.last_ctx = best_src == &s.ctx;
    }

    // the offer, raised along the [spec-copy-wide] ladder when the evidence pays for a longer verify
    int32_t copy_len(const seq_state & s, const common_speculative_draft_params & dp, size_t avail, int32_t match) const {
        int32_t cap = std::min<int32_t>(dp.n_max_copy > 0 ? dp.n_max_copy : dp.n_max, s.offer);
        // with the ladder on, a full accept raises the offer to the narrow base only; every longer verify is priced
        if (wide.max_len > 0) {
            cap = std::min(cap, wide_base);
        }
        int32_t len = (int32_t) std::min<size_t>(avail, (size_t) std::max(0, cap));
        if (wide.max_len > 0 && dp.n_max_copy > 0 && cost != nullptr) {
            const int32_t w = wide.pick(len, (int32_t) std::min<size_t>(avail, (size_t) dp.n_max_copy), match, *cost, dp.pos0);
            len = std::max(len, std::min(w, dp.n_max_copy));
            if (len > cap && len != wide_last) {
                LOG_INF("[spec-copy-wide] copy verify widened to %d tokens (offer %d, survival %.3f, streak %d)\n",
                        len, cap, (double) wide.survival(), wide.streak);
                wide_last = len;
            }
        }
        return len;
    }

    // [mtp-suffix] a drafter chain's tail, ctx + chain, matched at least min_len tokens back in the context: the text
    // that followed it there is appended, up to the copy cap in all. Costs no draft pass, the verify decides
    int32_t n_suffix_ext    = 0;
    int64_t n_suffix_tokens = 0;

    int32_t extend_tail(llama_seq_id seq_id, common_speculative_draft_params & dp, int32_t min_len) {
        if (seq_id < 0 || seq_id >= (llama_seq_id) seqs.size() || dp.result == nullptr || dp.n_max <= 0) {
            return 0;
        }
        auto & s = seqs[seq_id];
        llama_tokens & chain = *dp.result;
        const size_t n = s.ctx.size();
        // no longer than a copy draft could be: dp.n_max is the context room, not a depth, and the server sizes the
        // batch for 1 + the longest drafter or copy per seat
        const int32_t cap = dp.n_max_copy > 0 ? dp.n_max_copy : std::min(dp.n_max, params.n_max);
        // the context of this round: the copy drafter saw it before the drafter ran
        if (chain.size() < 2 || (int32_t) chain.size() >= cap || n < 3 || n != dp.prompt->size() + 1 || s.ctx.back() != dp.id_last) {
            return 0;
        }
        s.idx_ctx.extend(s.ctx, n);

        const size_t nv = n + chain.size();
        const auto at = [&](size_t i) { return i < n ? s.ctx[i] : chain[i - n]; };
        const uint64_t k = index::key(at(nv - 3), at(nv - 2), at(nv - 1));
        auto it = s.idx_ctx.pos.find(k);
        if (it == s.idx_ctx.pos.end()) {
            return 0;
        }
        size_t  best_q = 0;
        int32_t best_m = 0;
        for (const uint32_t q : it->second) {
            int32_t m = 0;
            while (m < 64 && (size_t) m < q && s.ctx[q - 1 - m] == at(nv - 1 - m)) {
                ++m;
            }
            if (m > best_m || (m == best_m && q > best_q)) {
                best_m = m;
                best_q = q;
            }
        }
        if (best_m < min_len) {
            return 0;
        }
        const int32_t room = std::min<int32_t>(cap - (int32_t) chain.size(), (int32_t) (n - best_q));
        for (int32_t i = 0; i < room; ++i) {
            chain.push_back(s.ctx[best_q + i]);
            if (dp.result_q != nullptr && !dp.result_q->empty()) {
                dp.result_q->push_back({ llama_token_data{ s.ctx[best_q + i], 0.0f, 1.0f } });
            }
        }
        n_suffix_ext++;
        n_suffix_tokens += room;
        if ((n_suffix_ext & (n_suffix_ext - 1)) == 0) {
            LOG_INF("[mtp-suffix] %d chains extended so far, %lld tokens, last %d over a %d-token match\n",
                    n_suffix_ext, (long long) n_suffix_tokens, room, best_m);
        }
        return room;
    }

    // [spec-copy-agree] the drafter has drafted; this round's short context match replaces its draft when the
    // match's first token is the drafter's first. Agreement is what makes a 3-4 token match safe to verify
    bool agree_one(llama_seq_id seq_id, common_speculative_draft_params & dp) {
        if (agree_min <= 0 || seq_id < 0 || seq_id >= (llama_seq_id) seqs.size() || dp.n_max_copy <= 0) {
            return false;
        }
        auto & s = seqs[seq_id];
        if (s.agree_m <= 0 || dp.result == nullptr || dp.result->empty()) {
            return false;
        }
        const size_t  q   = s.agree_q;
        const int32_t len = copy_len(s, dp, s.ctx.size() - q, s.agree_m);
        if (len <= 0) {
            return false;
        }
        const int32_t len_min = std::min(4, dp.n_max_copy);
        if (!common_spec_copy_agrees(s.ctx.data() + q, len, dp.result->data(), (int32_t) dp.result->size(), len_min)) {
            n_agree_refused += s.ctx[q] != (*dp.result)[0] ? 1 : 0;
            return false;
        }
        dp.result->assign(s.ctx.begin() + q, s.ctx.begin() + q + len);
        if (dp.result_q) {
            dp.result_q->clear(); // the drafter's distributions do not describe the copy; it verifies by match
        }
        s.n_last   = len;
        s.last_ctx = true;
        n_agree_offered++;
        // at powers of two, so a long run logs a dozen lines
        if ((n_agree_offered & (n_agree_offered - 1)) == 0) {
            LOG_INF("[spec-copy-agree] %llu agreement copies so far, %llu candidates refused, last %d tokens over a %d-token match\n",
                    (unsigned long long) n_agree_offered, (unsigned long long) n_agree_refused, len, s.agree_m);
        }
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) std::min<size_t>(dparams.size(), seqs.size()); ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }
            seqs[seq_id].n_last  = 0;
            seqs[seq_id].agree_m = 0;
            draft_one(seqs[seq_id], dp);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (is_other || seq_id < 0 || seq_id >= (llama_seq_id) seqs.size()) {
            return;
        }
        auto & s = seqs[seq_id];
        if (s.n_last <= 0) {
            return;
        }
        wide.observe(s.n_last, n_accepted);
        if (n_accepted >= s.n_last) {
            s.offer = params.n_max;
        } else {
            s.offer = std::max<int32_t>(params.n_first / 2, n_accepted + 1);
            if (n_accepted == 0) {
                s.cooldown = 4;
            }
            if (s.last_ctx && 2*n_accepted < s.n_last) {
                s.ctx_cooldown = 16;
            }
        }
        s.n_last = 0;
    }
};

struct common_speculative {
    common_speculative_draft_params_vec dparams;

    // list of implementations to use and their states
    std::vector<std::unique_ptr<common_speculative_impl>> impls;

    // which implementaion was used for a given seq_id
    std::vector<common_speculative_impl *> impl_last;

    std::vector<double> synth_probs;

    // [spec-ctrl] per seq: the drafter's confidence per token of the last draft and whether it was sampled
    std::vector<std::vector<float>> conf;
    std::vector<uint8_t>            conf_sampled;

    std::unique_ptr<common_spec_ctrl_state> ctrl;

    // per-round scratch, kept so a round allocates nothing
    std::vector<uint8_t> was_drafting;
    std::vector<uint8_t> in_call;
};

static bool common_spec_ctrl_post_hoc(common_speculative_type t) {
    return t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH || t == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK ||
           t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 || t == COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR ||
           t == COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE || t == COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3;
}

static void common_spec_ctrl_log(common_spec_ctrl_state & st, int32_t d) {
    st.n_rounds++;
    st.n_depth[std::min(std::max(d, 0), 16)]++;
    if (st.n_rounds % 1024 == 0) {
        std::string h;
        for (int i = 0; i <= 16; ++i) {
            if (st.n_depth[i] > 0) {
                h += string_format(" d%d:%" PRIu64, i, st.n_depth[i]);
            }
        }
        SPC_INF("[spec-ctrl] %" PRIu64 " rounds, %" PRIu64 " cut short, depths%s\n", st.n_rounds, st.n_trunc, h.c_str());
    }
}

// [spec-ctrl] one depth for every sequence the call drafted: their verifies share a ubatch, and equal depths keep
// it whole. fixed_ms is the block already paid, so it weighs every depth alike
static void common_spec_ctrl_truncate(common_speculative & spec, const std::vector<uint8_t> & in_call, double fixed_ms) {
    auto & st = *spec.ctrl;
    std::vector<std::vector<float>> surv;
    std::vector<llama_seq_id>       ids;
    int32_t d_max = 0;
    int32_t n_ctx = 0;
    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) spec.dparams.size(); ++seq_id) {
        auto & dp = spec.dparams[seq_id];
        if (!in_call[seq_id] || dp.result == nullptr || dp.result->empty()) {
            continue;
        }
        const bool    sampled = dp.result_q != nullptr && !dp.result_q->empty();
        const int32_t len     = (int32_t) dp.result->size();
        std::vector<float> sv(len);
        for (int32_t j = 0; j < len; ++j) {
            sv[j] = st.survival(sampled, spec.conf[seq_id], j);
        }
        surv.push_back(std::move(sv));
        ids.push_back(seq_id);
        d_max = std::max(d_max, len);
        n_ctx = std::max<int32_t>(n_ctx, dp.pos0);
    }
    if (ids.empty()) {
        return;
    }
    const int32_t d = st.explore() ? d_max : common_spec_ctrl_pick(surv, d_max, st.cost, n_ctx, fixed_ms);
    bool cut = false;
    for (const llama_seq_id seq_id : ids) {
        auto & dp = spec.dparams[seq_id];
        if ((int32_t) dp.result->size() > d) {
            dp.result->resize(d);
            if (dp.result_q && (int32_t) dp.result_q->size() > d) {
                dp.result_q->resize(d);
            }
            if ((int32_t) spec.conf[seq_id].size() > d) {
                spec.conf[seq_id].resize(d);
            }
            cut = true;
        }
    }
    st.n_trunc += cut ? 1 : 0;
    common_spec_ctrl_log(st, d);
}

static common_ngram_map get_common_ngram_map(
        common_speculative_type type,
        const common_params_speculative_ngram_map & config) {
    uint16_t size_key   = config.size_n;
    uint16_t size_value = config.size_m;
    bool     key_only   = type == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K;
    uint16_t min_hits   = config.min_hits;

    return common_ngram_map(size_key, size_value, key_only, min_hits);
}

static std::unique_ptr<common_speculative_impl_ngram_cache> create_state_ngram_cache(
        const common_speculative_config & config,
        uint32_t n_seq) {
    uint16_t n_draft = 8; // TODO get from config?

    return std::make_unique<common_speculative_impl_ngram_cache>(config.params, n_seq, n_draft);
}

std::string common_speculative_type_name_str(const std::vector<common_speculative_type> & types) {
    std::string result;

    for (size_t i = 0; i < types.size(); i++) {
        if (i > 0) {
            result += ",";
        }
        result += common_speculative_type_to_str(types[i]);
    }
    return result;
}

const char * common_speculative_all_types_str() {
    static std::string all_types_str = []() {
        std::vector<common_speculative_type> types;
        types.reserve(COMMON_SPECULATIVE_TYPE_COUNT);
        for (int i = 0; i < COMMON_SPECULATIVE_TYPE_COUNT; i++) {
            types.push_back((common_speculative_type) i);
        }
        return common_speculative_type_name_str(types);
    }();
    return all_types_str.c_str();
}

std::string common_speculative_type_to_str(common_speculative_type type) {
    switch (type) {
        case COMMON_SPECULATIVE_TYPE_NONE:           return "none";
        case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:   return "draft-simple";
        case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:   return "draft-eagle3";
        case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:      return "draft-mtp";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:   return "draft-dflash";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:   return "draft-dspark";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:  return "draft-dflash2";
        case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR: return "draft-lilicorr";
        case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:   return "ngram-simple";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:    return "ngram-map-k";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:  return "ngram-map-k4v";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:      return "ngram-mod";
        case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:    return "ngram-cache";
        case COMMON_SPECULATIVE_TYPE_COPY:           return "copy";
        default:                                     return "unknown";
    }
}

std::vector<common_speculative_type> common_speculative_types_from_names(const std::vector<std::string> & names) {
    std::vector<common_speculative_type> types;
    types.reserve(names.size());

    for (const auto & name : names) {
        auto type = common_speculative_type_from_name_map.find(name);
        if (type != common_speculative_type_from_name_map.end()) {
            if (type->second == COMMON_SPECULATIVE_TYPE_NONE) {
                return std::vector<common_speculative_type> { COMMON_SPECULATIVE_TYPE_NONE };
            }
            types.push_back(type->second);
            continue;
        }
        throw std::invalid_argument("unknown speculative type: " + name);
    }

    return types;
}

common_speculative_type common_speculative_type_from_name(const std::string & name) {
    const auto it = common_speculative_type_from_name_map.find(name);
    if (it == common_speculative_type_from_name_map.end()) {
        return COMMON_SPECULATIVE_TYPE_COUNT;
    }
    return it->second;
}

std::vector<common_speculative_type> common_speculative_types_from_gguf(const std::string & path) {
    struct gguf_init_params gguf_params = {
        /* .no_alloc = */ true,
        /* .ctx      = */ nullptr,
    };

    gguf_context_ptr gguf_ctx(gguf_init_from_file(path.c_str(), gguf_params));
    if (!gguf_ctx) {
        return {};
    }

    const int64_t arch_id = gguf_find_key(gguf_ctx.get(), "general.architecture");
    if (arch_id < 0 || gguf_get_kv_type(gguf_ctx.get(), arch_id) != GGUF_TYPE_STRING) {
        return {};
    }

    const std::string arch = gguf_get_val_str(gguf_ctx.get(), arch_id);
    if (arch != "dflash") {
        const uint32_t block_count = gguf_get_val_u32(gguf_ctx.get(), gguf_find_key(gguf_ctx.get(), (arch + ".block_count").c_str()));

        if (gguf_find_tensor(gguf_ctx.get(), ("blk." + std::to_string(block_count - 1) + ".nextn.eh_proj.weight").c_str()) >= 0) {
            return { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        }

        return {};
    }

    // draft-dflash runs every DFlash family draft, the head of the loaded draft picks the driver
    const auto type = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;

    SPC_INF("auto-detected speculative type '%s' from the draft model metadata\n", common_speculative_type_to_str(type).c_str());

    return { type };
}

static uint32_t common_get_enabled_speculative_configs(const std::vector<common_speculative_type> & configs) {
    uint32_t result = 0;
    for (size_t i = 0; i < configs.size(); i++) {
        result |= (1u << configs[i]);
    }
    return result;
}

int32_t common_speculative_n_max(const common_params_speculative * spec) {
    int32_t n_max = 0;

    for (const auto type : spec->types) {
        switch (type) {
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
            case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR:
                n_max = std::max(n_max, std::max(0, spec->draft.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
                n_max = std::max(n_max, (int32_t) spec->ngram_simple.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k4v.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
                n_max = std::max(n_max, std::max(0, spec->ngram_mod.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
                n_max = std::max(n_max, (int32_t) 8);
                break;
            case COMMON_SPECULATIVE_TYPE_COPY:
                n_max = std::max(n_max, std::max(0, spec->copy.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NONE:
            case COMMON_SPECULATIVE_TYPE_COUNT:
                break;
        }
    }

    return n_max;
}

int32_t common_speculative_n_max(const common_speculative * spec) {
    int32_t n_max = 0;

    if (spec == nullptr) {
        return n_max;
    }

    for (const auto & impl : spec->impls) {
        n_max = std::max(n_max, std::max(0, impl->n_max));
    }

    return n_max;
}

std::vector<double> common_speculative_synth_rates_resolve(const common_params_speculative * spec, int32_t n_max) {
    const bool has_length = spec->synth_len != -1.0;
    const bool has_rates  = !spec->synth_rates.empty();

    if (!has_length && !has_rates) {
        return {};
    }
    if (has_length && has_rates) {
        throw std::invalid_argument("synthetic acceptance length and rates are mutually exclusive");
    }

    if (n_max <= 0) {
        throw std::invalid_argument("synthetic acceptance requires at least one speculative token");
    }

    if (has_rates) {
        const auto & rates = spec->synth_rates;
        if (rates.size() != (size_t) n_max) {
            throw std::invalid_argument(string_format(
                    "synthetic acceptance rates must contain %d values, got %zu", n_max, rates.size()));
        }

        for (size_t i = 0; i < rates.size(); ++i) {
            if (!std::isfinite(rates[i]) || rates[i] < 0.0 || rates[i] > 1.0) {
                throw std::invalid_argument("synthetic acceptance rates must be finite and within [0, 1]");
            }
            if (i > 0 && rates[i] > rates[i - 1]) {
                throw std::invalid_argument("synthetic acceptance rates must be monotonically non-increasing");
            }
        }

        return rates;
    }

    const double length = spec->synth_len;
    const double length_max = (double) n_max + 1.0;
    if (!std::isfinite(length) || length < 1.0 || length > length_max) {
        throw std::invalid_argument(string_format(
                "synthetic acceptance length must be finite and within [1, %.0f]", length_max));
    }

    double p = 0.0;
    if (length == length_max) {
        p = 1.0;
    } else if (length > 1.0) {
        double p_min = 0.0;
        double p_max = 1.0;
        for (int i = 0; i < 32; ++i) {
            const double p_mid = 0.5 * (p_min + p_max);
            double sum = 0.0;
            double term = p_mid;
            for (int32_t j = 0; j < n_max; ++j) {
                sum += term;
                term *= p_mid;
            }

            if (sum < length - 1.0) {
                p_min = p_mid;
            } else {
                p_max = p_mid;
            }
        }
        p = 0.5 * (p_min + p_max);
    }

    std::vector<double> rates;
    rates.reserve(n_max);
    double rate = p;
    for (int32_t i = 0; i < n_max; ++i) {
        rates.push_back(rate);
        rate *= p;
    }

    return rates;
}

const std::vector<double> & common_speculative_get_synth_probs(const common_speculative * spec) {
    GGML_ASSERT(spec);
    return spec->synth_probs;
}

common_params common_base_params_to_speculative(const common_params & params) {
    const bool has_draft = params.speculative.has_dft();

    const auto & params_spec = params.speculative.draft;
    common_params result = params;

    // the draft does not take the tensor-parallel groups: it layer-splits over their members and the plain
    // devices, and each group's share of -ts is divided evenly among its members
    if (!result.tp_groups.empty()) {
        if (result.tp_devices.empty()) {
            common_build_tp_devices(result);
        }
        std::vector<ggml_backend_dev_t> devs;
        std::vector<float> split;
        for (size_t g = 0; g < result.tp_groups.size(); ++g) {
            for (ggml_backend_dev_t dev : result.tp_groups[g]) {
                devs.push_back(dev);
                split.push_back(params.tensor_split[g] / result.tp_groups[g].size());
            }
        }
        size_t i_model = result.tp_groups.size();
        for (size_t i = 0; i < result.tp_device_groups.size(); ++i) {
            if (result.tp_device_groups[i] < 0) {
                devs.push_back(result.tp_devices[i]);
                split.push_back(i_model < 128 ? params.tensor_split[i_model] : 0.0f);
                i_model++;
            }
        }
        devs.push_back(nullptr);
        result.devices = devs;
        for (size_t i = 0; i < 128; ++i) {
            result.tensor_split[i] = i < split.size() ? split[i] : 0.0f;
        }
        result.tp_groups.clear();
        result.tp_devices.clear();
        result.tp_device_groups.clear();
    }

    result.embedding    = false;
    result.pooling_type = LLAMA_POOLING_TYPE_UNSPECIFIED;

    if (has_draft) {
        // default to global devices value
        if (!params_spec.devices.empty()) {
            result.devices           = params_spec.devices;
        }
        result.model                 = params_spec.mparams;
        result.n_gpu_layers          = params_spec.n_gpu_layers;
        result.tensor_buft_overrides = params_spec.tensor_buft_overrides;
        // the mapped K/V file is for the target model (and its MTP head)
        result.kv_offload_dir.clear();

        // a draft pinned to a single device doesn't need the meta wrapper an inherited -sm tensor would give it
        // (the device list is null-terminated, so a single device means size 2)
        const size_t n_devs = std::count_if(params_spec.devices.begin(), params_spec.devices.end(),
                [](ggml_backend_dev_t d) { return d != nullptr; });
        if (n_devs == 1) {
            result.split_mode = LLAMA_SPLIT_MODE_LAYER;
        }

        if (params_spec.cpuparams.n_threads > 0) {
            result.cpuparams.n_threads       = params_spec.cpuparams.n_threads;
            result.cpuparams_batch.n_threads = params_spec.cpuparams_batch.n_threads;
        }
    }

    result.cache_type_k  = params_spec.cache_type_k;
    result.cache_type_v  = params_spec.cache_type_v;
    result.n_outputs_max = params.n_seq_max_eff(); // not n_parallel: llama reserves n_seq_max outputs and asserts on it
    result.n_outputs_max_per_seq = 1;

    if (params_spec.n_ubatch > 0) {
        result.n_ubatch = params_spec.n_ubatch;
    }

    // the MoE cache is only used by the target context
    result.moe_cache_size = 0;
    result.moe_cache_fit  = false;

    // dflash/dspark decode the whole noise block in a single pass and sample every block position on the backend
    // TODO: refactor such properties to be announced by the speculative types
    //       something like `struct common_speculative_type_props common_speculative_type_get_props(...);`
    const bool has_block_draft = std::any_of(
        params.speculative.types.begin(), params.speculative.types.end(),
        [](common_speculative_type t) {
            return t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH  ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK  ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR;
        });
    if (has_block_draft) {
        // per-seq output positions: DFlash decodes anchor + n_max masks (n_max + 1); DSpark n_max -> +1 covers both
        const int32_t per_seq = std::max(1, params_spec.n_max + 1);
        result.n_outputs_max = params.n_seq_max_eff() * per_seq;
        if (params_spec.backend_sampling) {
            result.n_outputs_max_per_seq = per_seq;
        }
    }

    return result;
}

struct common_speculative_init_result::impl {
    impl() = default;
    ~impl() = default;

    // note: the order in which model, context, etc. are declared matters because their destructors will be called bottom-to-top
    llama_model_ptr   model;
    llama_context_ptr context;
};

common_speculative_init_result::common_speculative_init_result(
    common_params & params,
      llama_model * model_tgt,
    llama_context * ctx_tgt) :
    pimpl(new impl{}) {
    const bool has_draft = params.speculative.has_dft();
    const bool spec_mtp = std::find(params.speculative.types.begin(),
                                    params.speculative.types.end(),
                                    COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();

    auto mparams = common_model_params_to_llama(params);
    auto cparams = common_context_params_to_llama(params);

    if (spec_mtp) {
        cparams.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    }

    // the draft context holds as many tokens per sequence as the target context
    cparams.n_ctx = llama_n_ctx(ctx_tgt);

    // note: for small models maybe we can set this to the maximum possible draft from all speculative types
    //       the extra memory for small models is likely negligible?
    cparams.n_rs_seq  = 0;
    cparams.ctx_other = ctx_tgt;

    std::string model_path;
    if (has_draft) {
        model_path = params.speculative.draft.mparams.path;
        LOG_INF("%s: loading draft model '%s'\n", __func__, model_path.c_str());

        llama_model * model_dft = common_model_load(params.speculative.draft.mparams.get_paths(), mparams);
        if (model_dft == NULL) {
            LOG_ERR("%s: failed to load draft model, '%s'\n", __func__, model_path.c_str());
            return;
        }

        pimpl->model.reset(model_dft);

        llama_context * ctx_dft = llama_init_from_model(model_dft, cparams);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create MTP context\n", __func__);
            return;
        }

        pimpl->context.reset(ctx_dft);
    } else if (spec_mtp) {
        model_path = params.model.path;

        LOG_INF("%s: creating MTP draft context against the target model '%s'\n", __func__, model_path.c_str());

        llama_context * ctx_dft = llama_init_from_model(model_tgt, cparams);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create MTP context\n", __func__);
            return;
        }

        pimpl->context.reset(ctx_dft);
    }
}

common_speculative_init_result::~common_speculative_init_result() = default;

llama_model * common_speculative_init_result::model() {
    return pimpl->model.get();
}

llama_context * common_speculative_init_result::context() {
    return pimpl->context.get();
}

common_speculative_init_result_ptr common_speculative_init_from_params(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt) {
    return std::make_unique<common_speculative_init_result>(params, model_tgt, ctx_tgt);
}

common_speculative_output_limits common_speculative_get_output_limits(
        int32_t n_batch, int32_t n_parallel, int32_t n_draft) {
    const int64_t per_seq = 1 + (int64_t) std::max(0, n_draft);
    const int64_t total   = (int64_t) n_parallel * per_seq;

    return {
        /* .total   = */ (int32_t) std::min<int64_t>(n_batch, total),
        /* .per_seq = */ (int32_t) std::min<int64_t>(n_batch, per_seq),
    };
}

// initialization of the speculative decoding system
//
common_speculative * common_speculative_init(common_params_speculative & params, uint32_t n_seq) {
    // Compute the implementations to use based on the config and their order of preference
    std::vector<common_speculative_config> configs = {}; // list of speculative configs to try
    {
        uint32_t enabled_configs = common_get_enabled_speculative_configs(params.types);

        // the DFlash family types share the draft context, so one run uses at most one of them
        const uint32_t dflash_configs = enabled_configs & (
                (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)  | (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK) |
                (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2) | (1u << COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR));
        if (dflash_configs & (dflash_configs - 1)) {
            throw std::runtime_error("draft-dflash, draft-dflash2, draft-dspark and draft-lilicorr cannot be combined");
        }

        auto add_config_if_enabled = [&](common_speculative_type type, bool available = true) {
            if (available && (enabled_configs & (1u << type))) {
                configs.emplace_back(type, params);
            }
        };

        // when adding a new type - update here the logic above
        static_assert(COMMON_SPECULATIVE_TYPE_COUNT == 14);

        // this list here defines the priority of the speculators
        // the one with highest priority are listed first
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_COPY);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MOD);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE);

        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3,   params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_MTP,      params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH,   params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK,   params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2,  params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR, params.draft.ctx_dft != nullptr);
    }

    std::vector<std::unique_ptr<common_speculative_impl>> impls = {};

    for (const common_speculative_config & config : configs) {
        switch (config.type) {
            case COMMON_SPECULATIVE_TYPE_NONE:
                break;
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_simple>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_eagle3>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_mtp>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
            case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR: {
                common_speculative_type type_model = COMMON_SPECULATIVE_TYPE_NONE;
                switch (llama_model_dflash_variant(llama_get_model(config.params.draft.ctx_dft))) {
                    case LLAMA_DFLASH_VARIANT_DFLASH:   type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;   break;
                    case LLAMA_DFLASH_VARIANT_DFLASH2:  type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2;  break;
                    case LLAMA_DFLASH_VARIANT_DSPARK:   type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK;   break;
                    case LLAMA_DFLASH_VARIANT_LILICORR: type_model = COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR; break;
                    case LLAMA_DFLASH_VARIANT_NONE:     break;
                }
                if (type_model == COMMON_SPECULATIVE_TYPE_NONE) {
                    throw std::runtime_error(string_format("--spec-type %s requires a DFlash draft model",
                            common_speculative_type_to_str(config.type).c_str()));
                }

                // draft-dflash runs every DFlash family draft, the other types must match the head of the draft
                if (config.type != COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH && config.type != type_model) {
                    throw std::runtime_error(string_format("--spec-type %s does not match the draft model: use %s",
                            common_speculative_type_to_str(config.type).c_str(), common_speculative_type_to_str(type_model).c_str()));
                }

                switch (type_model) {
                    case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_dspark>(config.params, n_seq));
                        break;
                    case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_dflash2>(config.params, n_seq));
                        break;
                    case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_lilicorr>(config.params, n_seq));
                        break;
                    default:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_dflash>(config.params, n_seq));
                        break;
                }
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE: {
                common_ngram_map ngram_map = get_common_ngram_map(config.type, config.params.ngram_simple);

                uint16_t ngram_size_key   = ngram_map.size_key;
                uint16_t mgram_size_value = ngram_map.size_value;

                auto config_simple = common_ngram_simple_config {
                    /* .size_ngram = */ ngram_size_key,
                    /* .size_mgram = */ mgram_size_value
                };
                auto state = std::make_unique<common_speculative_impl_ngram_simple>(
                    /* .params = */ config.params,
                    /* .n_seq  = */ n_seq,
                    /* .state  = */ config_simple
                );
                impls.push_back(std::move(state));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k4v), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_mod>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE: {
                impls.push_back(create_state_ngram_cache(config, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_COPY: {
                impls.push_back(std::make_unique<common_speculative_impl_copy>(config.params, n_seq));
                break;
            }
            default:
                break;
        }
    }

    if (impls.empty()) {
        SPC_TRC("%s", "no implementations specified for speculative decoding\n");
        return nullptr;
    }

    // the n-gram drafters ignore p_min, and DSpark uses it as the cutoff of its confidence head
    const bool uses_p_min = std::any_of(impls.begin(), impls.end(), [](const auto & impl) {
        switch (impl->type) {
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
            case COMMON_SPECULATIVE_TYPE_COPY:
                return false;
            default:
                return true;
        }
    });

    if (params.draft.probabilistic && params.draft.p_min > 0.0f && uses_p_min) {
        LOG_WRN("%s: --spec-draft-p-min %.2f stops sampled drafts early, consider setting it to 0 with --spec-draft-sampling probabilistic\n",
                __func__, (double) params.draft.p_min);
    }

    common_speculative_ptr result(new common_speculative {
        /* .dparams     = */ common_speculative_draft_params_vec(n_seq),
        /* .impls       = */ std::move(impls),
        /* .impl_last   = */ std::vector<common_speculative_impl *>(n_seq, nullptr),
        /* .synth_probs = */ {},
        /* .conf        = */ {},
        /* .conf_sampled= */ {},
        /* .ctrl        = */ nullptr,
        /* .was_drafting= */ {},
        /* .in_call     = */ {},
    });

    {
        const auto & cfg = common_spec_ctrl_cfg::env();
        result->ctrl = std::make_unique<common_spec_ctrl_state>();
        result->ctrl->on   = cfg.on;
        result->ctrl->cost = cfg.cost_prior;
        for (auto & k : result->ctrl->calib) {
            k.a = cfg.a;
            k.b = cfg.b;
            k.c = cfg.c;
        }
        result->conf.resize(n_seq);
        result->conf_sampled.resize(n_seq, 0);
        for (auto & impl : result->impls) {
            impl->ctrl = result->ctrl.get();
            if (impl->type == COMMON_SPECULATIVE_TYPE_COPY) {
                static_cast<common_speculative_impl_copy *>(impl.get())->cost = &result->ctrl->cost;
            }
        }
        if (cfg.on) {
            SPC_INF("[spec-ctrl] on: prior a %.3f b %.3f c %.3f, cost prior %.1f + %.2f/row ms, draft step %.2f ms\n",
                    cfg.a, cfg.b, cfg.c, cfg.cost_prior.c0, cfg.cost_prior.c_row, cfg.cost_prior.c_draft);
        }
        const auto & ad = common_spec_adapt_cfg::env();
        if (ad.on()) {
            SPC_INF("[spec-adapt] on: window %d rounds, threshold %.2f, serial %d tokens\n", ad.window, ad.thresh, ad.serial);
        }
    }

    const int32_t n_max_configured = common_speculative_n_max(&params);
    const int32_t n_max_effective  = common_speculative_n_max(result.get());
    const auto rates = common_speculative_synth_rates_resolve(&params, n_max_effective);

    std::vector<std::string> rates_str;
    rates_str.reserve(rates.size());
    result->synth_probs.reserve(rates.size());
    double rate_prev = 1.0;
    double acceptance_length = 1.0;
    for (const double rate : rates) {
        result->synth_probs.push_back(rate_prev > 0.0 ? rate / rate_prev : 0.0);
        rates_str.push_back(string_format("%.6g", rate));
        rate_prev = rate;
        acceptance_length += rate;
    }
    if (!result->synth_probs.empty()) {
        SPC_WRN("%s", "synthetic speculative acceptance is enabled for benchmarking; generated output is not valid\n");
        if (n_max_effective != n_max_configured) {
            SPC_WRN("synthetic acceptance draft limit was reduced from %d to %d by the initialized speculative implementations\n",
                    n_max_configured, n_max_effective);
        }
        SPC_INF("synthetic acceptance: n_max = %zu, mean length = %.6f, rates = [%s]\n",
                rates.size(), acceptance_length, string_join(rates_str, ", ").c_str());
    }

    return result.release();
}

void common_speculative_free(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    delete spec;
}

uint32_t common_speculative_n_seq(const common_speculative * spec) {
    return spec ? (uint32_t) spec->dparams.size() : 0;
}

bool common_speculative_set_n_seq(common_speculative * spec, uint32_t n_seq) {
    if (spec == nullptr) {
        return true;
    }

    const uint32_t n_seq_old = spec->dparams.size();
    if (n_seq == n_seq_old) {
        return true;
    }

    // ask every implementation first; on a refusal put back the ones already resized, so a
    // mixed set never ends up partly resized
    for (size_t i = 0; i < spec->impls.size(); ++i) {
        if (!spec->impls[i]->set_n_seq(n_seq)) {
            SPC_WRN("implementation '%s' cannot take n_seq = %u, keeping %u\n",
                    common_speculative_type_to_str(spec->impls[i]->type).c_str(), n_seq, n_seq_old);
            for (size_t j = 0; j < i; ++j) {
                spec->impls[j]->set_n_seq(n_seq_old);
            }
            return false;
        }
    }

    spec->dparams.resize(n_seq);
    spec->impl_last.resize(n_seq, nullptr);
    spec->conf.resize(n_seq);
    spec->conf_sampled.resize(n_seq, 0);

    return true;
}

common_speculative_draft_params & common_speculative_get_draft_params(
        common_speculative * spec,
        llama_seq_id seq_id) {
    GGML_ASSERT(spec);
    GGML_ASSERT(seq_id < (llama_seq_id) spec->dparams.size());

    return spec->dparams[seq_id];
}

void common_speculative_set_prediction(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & pred) {
    if (spec == nullptr) {
        return;
    }
    for (auto & impl : spec->impls) {
        impl->set_prediction(seq_id, pred);
    }
}

bool common_speculative_has_copy(const common_speculative * spec) {
    return spec != nullptr && std::any_of(spec->impls.begin(), spec->impls.end(), [](const auto & impl) {
        return impl->type == COMMON_SPECULATIVE_TYPE_COPY;
    });
}

const char * common_speculative_last_type(const common_speculative * spec, llama_seq_id seq_id) {
    if (spec == nullptr || seq_id < 0 || seq_id >= (llama_seq_id) spec->impl_last.size() || spec->impl_last[seq_id] == nullptr) {
        return "";
    }
    return spec->impl_last[seq_id]->type == COMMON_SPECULATIVE_TYPE_COPY ? "copy" : "draft";
}

void common_speculative_begin(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & prompt) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        common_time_meas tm(impl->t_begin_us, !impl->gen_perf);
        impl->begin(seq_id, prompt);
        impl->n_call_begin++;
    }
}

bool common_speculative_process(common_speculative * spec, const common_batch & batch) {
    bool result = true;

    if (spec == nullptr) {
        return result;
    }

    for (auto & impl : spec->impls) {
        result = result && impl->process(batch);
    }

    return result;
}

void common_speculative_draft(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    auto & dparams = spec->dparams;

    {
        int n_drafting = 0;

        for (auto & dp : dparams) {
            GGML_ASSERT(!dp.drafting || dp.result->empty());

            if (dp.drafting) {
                n_drafting++;
            }
        }

        if (n_drafting == 0) {
            return;
        }
    }

    // [spec-ctrl] confidences land beside the draft; a drafter that reports none leaves them empty
    auto & was_drafting = spec->was_drafting;
    was_drafting.assign(dparams.size(), 0);
    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
        auto & dp = dparams[seq_id];
        if (seq_id < (llama_seq_id) spec->conf.size()) {
            spec->conf[seq_id].clear();
            dp.result_p = &spec->conf[seq_id];
        }
        was_drafting[seq_id] = dp.drafting ? 1 : 0;
    }

    for (auto & impl : spec->impls) {
        auto & in_call = spec->in_call;
        in_call.assign(dparams.size(), 0);
        for (size_t i = 0; i < dparams.size(); ++i) {
            in_call[i] = dparams[i].drafting ? 1 : 0;
        }
        const int64_t t_call_us = ggml_time_us();
        {
            common_time_meas tm(impl->t_draft_us, !impl->gen_perf);
            impl->draft(dparams);
            impl->n_call_draft++;
        }

        // [spec-ctrl] a block drafter drafts its block whole, and a draft model chains on its own: the depth is
        // chosen after, with the draft paid. MTP chooses step by step inside its chain
        if (spec->ctrl && spec->ctrl->on && common_spec_ctrl_post_hoc(impl->type)) {
            common_spec_ctrl_truncate(*spec, in_call, (double) (ggml_time_us() - t_call_us) / 1000.0);
        }

        int n_drafting = 0;

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            auto & result = *dp.result;

            // a new draft has been sampled
            if (dp.drafting && !result.empty()) {
                dp.drafting = false;

                const int32_t n_cap = impl->type == COMMON_SPECULATIVE_TYPE_COPY && dp.n_max_copy > 0 ? dp.n_max_copy : dp.n_max;
                if (n_cap > 0) {
                    if (!result.empty() && (int) result.size() > n_cap) {
                        SPC_DBG("truncating draft to %d tokens\n", n_cap);
                        result.resize(n_cap);

                        // trim the candidates only if the drafter produced them (n-gram drafters do not)
                        if (dp.result_q && !dp.result_q->empty()) {
                            dp.result_q->resize(n_cap);
                        }
                    }
                }

                if (!result.empty()) {
                    SPC_DBG("called impl %s, hist size = %zu, call_count = %zu, gen = %zu\n",
                            common_speculative_type_to_str(impl.get()->type).c_str(), dp.prompt->size(),
                            impl.get()->n_call_draft, result.size());

                    // remember which implementation was used
                    spec->impl_last[seq_id] = impl.get();

                    impl->n_gen_drafts++;
                    impl->n_gen_tokens += result.size();
                }
            }

            if (dp.drafting) {
                n_drafting++;
            }
        }

        if (n_drafting == 0) {
            break;
        }
    }

    // these sequences failed to generate a draft
    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
        auto & dp = dparams[seq_id];

        if (dp.drafting) {
            dp.drafting = false;
        }
    }

    // [spec-copy-agree] the copy drafter saw this round's context first; a drafter's draft whose first token it
    // shares is replaced by the longer copy
    common_speculative_impl_copy * copy = nullptr;
    for (auto & impl : spec->impls) {
        if (impl->type == COMMON_SPECULATIVE_TYPE_COPY) {
            copy = static_cast<common_speculative_impl_copy *>(impl.get());
        }
    }
    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
        auto & dp = dparams[seq_id];
        if (!was_drafting[seq_id] || dp.result == nullptr || dp.result->empty() || seq_id >= (llama_seq_id) spec->impl_last.size()) {
            continue;
        }
        common_speculative_impl * last = spec->impl_last[seq_id];
        const size_t n_prev = dp.result->size();
        if (copy != nullptr && last != nullptr && last->type != COMMON_SPECULATIVE_TYPE_COPY && copy->agree_one(seq_id, dp)) {
            last->n_gen_drafts--;
            last->n_gen_tokens -= std::min(last->n_gen_tokens, n_prev);
            spec->impl_last[seq_id] = copy;
            copy->n_gen_drafts++;
            copy->n_gen_tokens += dp.result->size();
            spec->conf[seq_id].clear();
        }
        // [mtp-suffix] LLAMA_SPEC_MTP_SUFFIX=<min match> (1 = 5), LLAMA_SPEC_MTP_SUFFIX_JOINT=<p> (default 0.45): a
        // chain the drafter is jointly that sure of, whose tail re-enters the context, takes the text after it.
        // Needs --spec-copy, whose context index it reads
        static const int32_t sfx_min = [] {
            const char * e = getenv("LLAMA_SPEC_MTP_SUFFIX");
            const int v = e != nullptr ? atoi(e) : 0;
            return v <= 0 ? 0 : (v == 1 ? 5 : std::max(3, v));
        }();
        static const double sfx_joint = [] {
            const char * e = getenv("LLAMA_SPEC_MTP_SUFFIX_JOINT");
            return e != nullptr ? atof(e) : 0.45;
        }();
        last = spec->impl_last[seq_id];
        // a model drafter's chain: MTP, a draft model or a block drafter; the n-gram drafters copy context themselves
        const bool model_drafter = last != nullptr && last->type >= COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE &&
                last->type <= COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR;
        if (sfx_min > 0 && copy != nullptr && model_drafter) {
            double joint = 1.0;
            for (const float p : spec->conf[seq_id]) {
                joint *= p;
            }
            // a drafter that reports no confidence is not gated: the match length is the evidence
            if (joint >= sfx_joint) {
                last->n_gen_tokens += copy->extend_tail(seq_id, dp, sfx_min);
            }
        }
        // the calibration reads one confidence per verified token
        if (spec->conf[seq_id].size() > dp.result->size()) {
            spec->conf[seq_id].resize(dp.result->size());
        }
        spec->conf_sampled[seq_id] = dp.result_q != nullptr && !dp.result_q->empty() ? 1 : 0;
    }
    for (auto & dp : dparams) {
        dp.result_p = nullptr;
    }
}

void common_speculative_observe(common_speculative * spec, llama_seq_id seq_id, int32_t n_draft, int32_t n_accepted) {
    if (spec == nullptr || !spec->ctrl || seq_id < 0 || seq_id >= (llama_seq_id) spec->impl_last.size() || n_draft <= 0) {
        return;
    }
    const common_speculative_impl * last = spec->impl_last[seq_id];
    if (last == nullptr || last->type == COMMON_SPECULATIVE_TYPE_COPY) {
        return; // copies keep their own evidence (the ladder), drafter confidences do not describe them
    }
    if (!spec->ctrl->on) {
        return;
    }
    const auto & conf = spec->conf[seq_id];
    spec->ctrl->calib[spec->conf_sampled[seq_id] ? 1 : 0].observe(conf.data(), (int32_t) conf.size(), n_draft, n_accepted);
}

void common_speculative_observe_verify(common_speculative * spec, int32_t rows, int32_t n_ctx, float ms) {
    if (spec != nullptr && spec->ctrl) {
        spec->ctrl->cost.add_verify(rows, n_ctx, ms);
    }
}

bool common_speculative_wants_cost(const common_speculative * spec) {
    return spec != nullptr && spec->ctrl && (spec->ctrl->on || common_spec_copy_width::env_max() > 0);
}

void common_speculative_accept(common_speculative * spec, llama_seq_id seq_id, uint16_t n_accepted) {
    common_speculative_impl * impl = spec->impl_last[seq_id];

    if (impl == nullptr) {
        GGML_ASSERT(n_accepted == 0);
        return;
    }

    {
        common_time_meas tm(impl->t_accept_us, !impl->gen_perf);

        if (impl->n_acc_tokens_per_pos.size() < n_accepted) {
            impl->n_acc_tokens_per_pos.resize(n_accepted, 0);
        }

        for (size_t i = 0; i < n_accepted; ++i) {
            impl->n_acc_tokens_per_pos[i]++;
        }

        if (n_accepted > 0) {
            impl->n_acc_drafts++;
            impl->n_acc_tokens += n_accepted;
        }

        impl->accept(seq_id, n_accepted, false);
        impl->n_call_accept++;
    }

    // accept with the rest of the implementations, using is_other == true
    for (auto & impl_other : spec->impls) {
        if (impl_other.get() != impl) {
            impl_other->accept(seq_id, n_accepted, true);
        }
    }
}

// TODO: support the case of more than one speculative implementations having a state
bool common_speculative_get_state(common_speculative * spec, llama_seq_id seq_id, common_state_buf & data) {
    if (spec == nullptr) {
        return false;
    }

    for (auto & impl : spec->impls) {
        if (impl->get_state(seq_id, data)) {
            return true;
        }
    }

    return false;
}

bool common_speculative_state_by_row(const common_speculative * spec) {
    if (spec == nullptr) {
        return true;
    }
    for (const auto & impl : spec->impls) {
        if (impl->state_by_row() == 2) {
            return false;
        }
    }
    return true;
}

bool common_speculative_get_state_row(common_speculative * spec, llama_seq_id seq_id, int32_t row, common_state_buf & data) {
    if (spec == nullptr) {
        return false;
    }
    for (auto & impl : spec->impls) {
        if (impl->state_by_row() == 1) {
            return impl->get_state_row(seq_id, row, data);
        }
    }
    return false;
}

void common_speculative_set_state(common_speculative * spec, llama_seq_id seq_id, const common_state_buf & data) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        impl->set_state(seq_id, data);
    }
}

void common_speculative_flush(common_speculative * spec, llama_seq_id seq_id) {
    if (spec == nullptr) {
        return;
    }
    for (auto & impl : spec->impls) {
        impl->flush(seq_id);
    }
}

void common_speculative_fold_stats(const common_speculative * spec, uint64_t & n_fold, uint64_t & n_eager) {
    n_fold  = 0;
    n_eager = 0;
    if (spec == nullptr) {
        return;
    }
    for (const auto & impl : spec->impls) {
        impl->fold_stats(n_fold, n_eager);
    }
}

void common_speculative_print_stats(const common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    for (const auto & impl : spec->impls) {
        std::string str_perf;
        if (impl->gen_perf) {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(3) << impl->t_begin_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_draft_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_accept_us / 1000.0;
            str_perf = ", dur(b,g,a) = " + oss.str() + " ms";
        } else {
            str_perf = "";
        }

        std::string str_stats;
        if (impl->n_call_accept > 0) {
            const double mean =
                1.0 + (double) impl->n_acc_tokens / (double) impl->n_call_accept;
            std::ostringstream tmp;
            tmp << std::fixed << std::setprecision(3);
            for (size_t i = 0; i < impl->n_acc_tokens_per_pos.size(); ++i) {
                if (i > 0) {
                    tmp << ", ";
                }
                tmp << (double) impl->n_acc_tokens_per_pos[i] / (double) impl->n_call_accept;
            }
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(2) << mean;
            str_stats = ", #mean acc len = " + oss.str() + ", #acc rate/pos = (" + tmp.str() + ")";
        }

        SPC_TRC("statistics %16s: #calls(b,g,a) = %4zu %6zu %6zu, #gen drafts = %6zu, #acc drafts = %5zu, #gen tokens = %6zu, #acc tokens = %5zu%s%s\n",
                common_speculative_type_to_str(impl->type).c_str(),
                impl->n_call_begin, impl->n_call_draft, impl->n_call_accept,
                impl->n_gen_drafts,
                impl->n_acc_drafts,
                impl->n_gen_tokens,
                impl->n_acc_tokens,
                str_stats.c_str(),
                str_perf.c_str());
    }
}

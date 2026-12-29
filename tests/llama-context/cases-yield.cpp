// layer-yield cases: a long ubatch pauses between layer groups and other sequences decode inside the pause

#include "test-case.h"

#include "test-log.h"
#include "test-util.h"

#include "common.h"

#include <cmath>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace {

constexpr llama_seq_id YIELD_SEQ_PREFILL = 1;
constexpr llama_seq_id YIELD_SEQ_DEC[2]  = { 0, 2 };

// what the decoders produce, step by step, and the prefill's last row
struct yield_trace {
    std::vector<std::vector<float>> dec;     // [step] n_vocab * 2 logits, seq 0 then seq 2
    std::vector<float>              prefill; // the last prompt row of seq 1
    std::vector<float>              after;   // one more step of all three sequences
};

struct yield_state {
    llama_context * ctx      = nullptr;
    int32_t         n_vocab  = 0;
    llama_pos       pos      = 0;   // next position of the decoders
    int32_t         n_steps  = 0;   // decoder steps left to run inside pauses
    int32_t         n_calls  = 0;
    bool            ok       = true;
    bool            refused  = false; // a decode of the paused sequence was refused
    bool            bs       = false; // backend samplers bound: rows are sampled tokens and probs, not logits
    yield_trace *   trace    = nullptr;
};

// the outputs of a decode, by batch index: the logits, or with backend sampling the sampled token and its probs
bool read_rows(llama_context * ctx, int32_t n_vocab, bool bs, const std::vector<int32_t> & idxs, std::vector<float> & out) {
    out.clear();
    for (int32_t i : idxs) {
        if (bs) {
            const llama_token tok = llama_get_sampled_token_ith(ctx, i);
            const float *     p   = llama_get_sampled_probs_ith(ctx, i);
            const uint32_t    n   = llama_get_sampled_probs_count_ith(ctx, i);
            if (tok == LLAMA_TOKEN_NULL || p == nullptr || n == 0) {
                return false;
            }
            out.push_back((float) tok);
            out.insert(out.end(), p, p + n);
        } else {
            const float * l = llama_get_logits_ith(ctx, i);
            if (l == nullptr) {
                return false;
            }
            out.insert(out.end(), l, l + n_vocab);
        }
    }
    return true;
}

bool decode_step(llama_context * ctx, int32_t n_vocab, bool bs, llama_pos pos, std::vector<float> & out) {
    common_batch batch(ctx);
    for (llama_seq_id s : YIELD_SEQ_DEC) {
        batch.add(gen_token(n_vocab, s, pos), pos, s, true);
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
        return false;
    }
    return read_rows(ctx, n_vocab, bs, { 0, 1 }, out);
}

void yield_cb(void * user_data) {
    auto * st = static_cast<yield_state *>(user_data);
    st->n_calls++;
    if (!st->ok || st->n_steps == 0) {
        return;
    }

    // the first pause also checks that the paused sequence is refused
    if (st->n_calls == 1) {
        common_batch batch(st->ctx);
        batch.add(gen_token(st->n_vocab, YIELD_SEQ_PREFILL, 1000), 1000, YIELD_SEQ_PREFILL, true);
        st->refused = llama_process(st->ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0;
    }

    st->trace->dec.emplace_back();
    st->ok = decode_step(st->ctx, st->n_vocab, st->bs, st->pos, st->trace->dec.back());
    st->pos++;
    st->n_steps--;
}

bool rows_equal(const std::vector<float> & a, const std::vector<float> & b, logits_diff & diff) {
    if (a.size() != b.size() || a.empty()) {
        return false;
    }
    diff.add(a.data(), b.data(), a.size());
    return std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// decoders 0 and 2 step while seq 1 prefills `parts` ubatches: inside each part's pauses (yield) or right after
// the part (reference), so both runs place the same cells in the same order. With backend sampling every sequence
// has a top-k + dist chain bound and the second part reuses the main graph after lane graphs used the same chains
// gap: seq 1 decodes a prompt between the decoders' prompts, so a recurrent cache puts the paused sequence's cell
// between the decoders' cells and a step inside a pause cannot gather them around it
struct case_layer_yield : ctx_test {
    bool     unified;
    bool     bs;
    int32_t  parts;
    uint32_t n_ctx;
    bool     gap;
    uint32_t n_seq;

    case_layer_yield(bool unified, bool bs, int32_t parts, uint32_t n_ctx, bool gap = false, uint32_t n_seq = 3) :
        unified(unified), bs(bs), parts(parts), n_ctx(n_ctx), gap(gap), n_seq(n_seq) {}

    const char * name() const override {
        return gap ? (n_seq > 3 ? "yield-gap4" : "yield-gap") : bs ? "yield-bs" : unified ? "yield-u" : "yield";
    }

    const char * description() const override {
        return gap     ? (n_seq > 3 ? "the paused cell between the decoders' cells, a free cell to gather into: bit-identical"
                                    : "the paused cell between the decoders' cells, no free cell: one sequence per ubatch")
             : bs      ? "decode inside layer-yield pauses of a prefill, backend samplers bound: tokens and probs bit-identical"
             : unified ? "decode inside the pauses of 3 prefill ubatches, unified KV in 512 cells (SWA cells are reused inside pauses)"
                       : "decode inside layer-yield pauses of a prefill: bit-identical to running them apart";
    }

    case_result run(model_run & mr) const override {
        const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));
        const int32_t n_layer = llama_model_n_layer(mr.model);

        constexpr llama_pos n_dec_prompt = 8;
        constexpr llama_pos n_prefill = 64;
        const llama_pos     pre0 = gap ? n_dec_prompt : 0; // first position of the paused prefill

        if (n_layer < 2) {
            return case_result::skip("one layer: nothing to pause between");
        }
        if (arch_reserves_single_seq(mr.model)) {
            return case_result::skip("the graph reserve takes one sequence");
        }
        const int32_t n_parts = parts;
        const int32_t n_steps = n_parts * (n_layer - 1); // one pause per layer boundary with every = 1

        // a chain per sequence, freed after the contexts that point at them
        std::vector<llama_sampler_ptr> chains;
        const auto bind = [&](llama_context * ctx) {
            for (llama_seq_id s : { YIELD_SEQ_DEC[0], YIELD_SEQ_PREFILL, YIELD_SEQ_DEC[1] }) {
                chains.emplace_back(llama_sampler_chain_init(llama_sampler_chain_default_params()));
                llama_sampler_chain_add(chains.back().get(), llama_sampler_init_top_k(16));
                llama_sampler_chain_add(chains.back().get(), llama_sampler_init_dist(1234 + s));
                if (!llama_set_sampler(ctx, s, chains.back().get())) {
                    return false;
                }
            }
            return true;
        };

        const auto make = [&]() {
            ctx_opts opts;
            opts.n_ctx      = n_ctx;
            opts.n_batch    = 128;
            opts.n_ubatch   = 64;
            opts.n_seq_max  = n_seq;
            opts.kv_unified = unified ? 1 : 0;
            return mr.ctx(opts);
        };

        // n_parts decodes of n_prefill tokens. The last rows are outputs: more of them than the decode inside a
        // pause has, whose output reserve must not shrink the views the paused ubatch fills (one per sequence with
        // backend sampling)
        const int32_t n_out = bs ? 1 : 5;
        std::vector<int32_t> out_idxs;
        for (int32_t i = n_prefill - n_out; i < n_prefill; ++i) {
            out_idxs.push_back(i);
        }
        // after_part(part) runs once a part is decoded (the reference steps its decoders there)
        const auto prefill = [&](llama_context * ctx, std::vector<float> & out, const std::function<bool(int32_t)> & after_part) {
            out.clear();
            for (int32_t part = 0; part < n_parts; ++part) {
                common_batch batch(ctx);
                for (llama_pos i = 0; i < n_prefill; ++i) {
                    const llama_pos pos = pre0 + part * n_prefill + i;
                    batch.add(gen_token(n_vocab, YIELD_SEQ_PREFILL, pos), pos, YIELD_SEQ_PREFILL, i >= n_prefill - n_out);
                }
                if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                    return false;
                }
                std::vector<float> rows;
                if (!read_rows(ctx, n_vocab, bs, out_idxs, rows)) {
                    return false;
                }
                out.insert(out.end(), rows.begin(), rows.end());
                if (after_part && !after_part(part)) {
                    return false;
                }
            }
            return true;
        };

        const auto after = [&](llama_context * ctx, llama_pos pos_dec, std::vector<float> & out) {
            common_batch batch(ctx);
            for (llama_seq_id s : { YIELD_SEQ_DEC[0], YIELD_SEQ_PREFILL, YIELD_SEQ_DEC[1] }) {
                const llama_pos pos = s == YIELD_SEQ_PREFILL ? pre0 + n_parts * n_prefill : pos_dec;
                batch.add(gen_token(n_vocab, s, pos), pos, s, true);
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                return false;
            }
            return read_rows(ctx, n_vocab, bs, { 0, 1, 2 }, out);
        };

        const auto warm = [&](llama_context * ctx) {
            bool ok = decode_gen(ctx, n_vocab, YIELD_SEQ_DEC[0], 0, n_dec_prompt);
            ok = ok && (!gap || decode_gen(ctx, n_vocab, YIELD_SEQ_PREFILL, 0, n_dec_prompt));
            return ok && decode_gen(ctx, n_vocab, YIELD_SEQ_DEC[1], 0, n_dec_prompt);
        };

        // reference: each prefill part, then the decoder steps that run inside its pauses, so that the cache holds
        // the same cells when the next part runs
        yield_trace ref;
        {
            llama_context_ptr ctx = make();
            if (!ctx) {
                return case_result::fail("context init failed");
            }
            if (llama_get_memory(ctx.get()) == nullptr) {
                return case_result::skip("no memory: nothing to decode beside a prefill");
            }
            if (bs && !bind(ctx.get())) {
                return case_result::skip("backend sampling is not available");
            }
            CTX_REQUIRE(warm(ctx.get()), "reference: decoder prompts failed");
            int32_t k = 0;
            const auto steps = [&](int32_t) {
                for (int32_t j = 0; j < n_steps / n_parts; ++j, ++k) {
                    ref.dec.emplace_back();
                    if (!decode_step(ctx.get(), n_vocab, bs, n_dec_prompt + k, ref.dec.back())) {
                        return false;
                    }
                }
                return true;
            };
            CTX_REQUIRE(prefill(ctx.get(), ref.prefill, steps), "reference: prefill or decode step failed");
            CTX_REQUIRE(after(ctx.get(), n_dec_prompt + n_steps, ref.after), "reference: final step failed");
        }

        // the same work with the decoder steps inside the prefill's pauses
        yield_trace got;
        int64_t n_yield  = 0;
        int32_t n_inside = 0;
        yield_state st;
        {
            llama_context_ptr ctx = make();
            if (!ctx) {
                return case_result::fail("context init failed");
            }
            CTX_REQUIRE(!bs || bind(ctx.get()), "yield: binding the samplers failed");
            CTX_REQUIRE(warm(ctx.get()), "yield: decoder prompts failed");

            st.ctx     = ctx.get();
            st.bs      = bs;
            st.n_vocab = n_vocab;
            st.pos     = n_dec_prompt;
            st.n_steps = n_steps;
            st.trace   = &got;
            CTX_REQUIRE(llama_set_layer_yield(ctx.get(), 1, 32, yield_cb, &st), "llama_set_layer_yield refused");
            if (!llama_layer_yield_ready(ctx.get()) || llama_get_memory(ctx.get()) == nullptr) {
                return case_result::skip("the context cannot pause (no memory or a refusing configuration)");
            }

            CTX_REQUIRE(prefill(ctx.get(), got.prefill, nullptr), "yield: prefill failed");
            CTX_REQUIRE(st.ok, "yield: a decode step inside a pause failed");
            n_yield  = llama_layer_yield_count(ctx.get());
            n_inside = n_steps - st.n_steps;

            llama_set_layer_yield(ctx.get(), 0, 0, nullptr, nullptr);
            // the steps the pauses did not run, so both runs end at the same place
            while (st.n_steps > 0) {
                got.dec.emplace_back();
                CTX_REQUIRE(decode_step(ctx.get(), n_vocab, bs, st.pos, got.dec.back()), "yield: decode step failed");
                st.pos++;
                st.n_steps--;
            }
            CTX_REQUIRE(after(ctx.get(), n_dec_prompt + n_steps, got.after), "yield: final step failed");
        }

        if (n_yield == 0) {
            // the cuts are the nodes named l_out-<il> / l_last-<il>; a graph that names neither never pauses
            return case_result::skip("no l_out-<il> or l_last-<il> node in the graph");
        }
        // every = 1: one pause per layer boundary of each prefill ubatch, no more
        CTX_REQUIRE(n_yield == n_steps, std::to_string(n_yield) + " pauses, expected " + std::to_string(n_steps));
        CTX_REQUIRE(n_inside == n_steps, "only " + std::to_string(n_inside) + " of " + std::to_string(n_steps) +
                " decoder steps ran inside the pauses");
        CTX_REQUIRE(st.refused, "a decode of the paused sequence was not refused");
        CTX_REQUIRE(got.dec.size() == ref.dec.size(), "step count differs");

        logits_diff diff;
        CTX_REQUIRE(rows_equal(got.prefill, ref.prefill, diff),
                "prefill logits differ (max diff " + std::to_string(diff.diff_max) + ", first at " +
                std::to_string(diff.i_first) + ", size " + std::to_string(got.prefill.size()) + " vs " + std::to_string(ref.prefill.size()) + ", " +
                std::to_string(diff.n_nan) + " nan)");
        // gap: the decoders step one sequence per ubatch inside the pauses and two per ubatch in the reference, so
        // their rows match to rounding, not bit for bit
        const auto rows_match = [&](const std::vector<float> & a, const std::vector<float> & b, logits_diff & d) {
            const bool same = rows_equal(a, b, d);
            return same || (gap && n_seq <= 3 && a.size() == b.size() && d.n_nan == 0 && d.diff_max <= 1e-3f);
        };
        for (size_t k = 0; k < ref.dec.size(); ++k) {
            logits_diff d;
            CTX_REQUIRE(rows_match(got.dec[k], ref.dec[k], d),
                    "decoder step " + std::to_string(k) + " differs (max diff " + std::to_string(d.diff_max) + ")");
        }
        logits_diff da;
        CTX_REQUIRE(rows_match(got.after, ref.after, da),
                "the step after the prefill differs (max diff " + std::to_string(da.diff_max) + ")");

        TLOG_INF("%s: %s: %lld pauses, %d decoder steps inside them, all logits bit-identical\n", __func__, name(),
                (long long) n_yield, n_inside);

        return case_result::pass();
    }
};

// the server's shape at saturation: a prompt prefills in ubatches without outputs while decoders step inside the
// pauses with logit-bias chains bound, and one of them is released inside a pause. The next prompt ubatch re-reserves
// the scheduler, which builds the samplers into the reserve graph; a lane graph reused after that wrote the
// reserve graph's never-allocated inputs
struct case_layer_yield_unbind : ctx_test {
    const char * name() const override { return "yield-bs-unbind"; }

    const char * description() const override {
        return "a sampler released inside a pause, then a re-reserve between prompt ubatches without outputs: the lane "
               "graph is rebuilt, tokens and probs bit-identical";
    }

    case_result run(model_run & mr) const override {
        const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));
        const int32_t n_layer = llama_model_n_layer(mr.model);

        constexpr llama_pos    n_dec_prompt = 8;
        constexpr llama_pos    n_part       = 64;
        constexpr int32_t      n_parts      = 3;
        constexpr llama_seq_id seq_free     = 3;

        if (n_layer < 2) {
            return case_result::skip("one layer: nothing to pause between");
        }
        if (arch_reserves_single_seq(mr.model)) {
            return case_result::skip("the graph reserve takes one sequence");
        }

        std::vector<llama_sampler_ptr> chains;
        const auto bind = [&](llama_context * ctx) {
            const llama_logit_bias lb = { 1, -INFINITY };
            for (llama_seq_id s : { YIELD_SEQ_DEC[0], YIELD_SEQ_PREFILL, YIELD_SEQ_DEC[1], seq_free }) {
                chains.emplace_back(llama_sampler_chain_init(llama_sampler_chain_default_params()));
                llama_sampler_chain_add(chains.back().get(), llama_sampler_init_logit_bias(n_vocab, 1, &lb));
                llama_sampler_chain_add(chains.back().get(), llama_sampler_init_top_k(16));
                llama_sampler_chain_add(chains.back().get(), llama_sampler_init_dist(1234 + s));
                if (!llama_set_sampler(ctx, s, chains.back().get())) {
                    return false;
                }
            }
            return true;
        };

        const auto make = [&]() {
            ctx_opts opts;
            opts.n_ctx      = 1024;
            opts.n_batch    = n_part;
            opts.n_ubatch   = n_part;
            opts.n_seq_max  = 4;
            opts.kv_unified = 0;
            return mr.ctx(opts);
        };

        // one prompt ubatch, an output only on the last row of the last part
        const auto part = [&](llama_context * ctx, int32_t p) {
            common_batch batch(ctx);
            for (llama_pos i = 0; i < n_part; ++i) {
                const llama_pos pos = p * n_part + i;
                batch.add(gen_token(n_vocab, YIELD_SEQ_PREFILL, pos), pos, YIELD_SEQ_PREFILL,
                        p == n_parts - 1 && i == n_part - 1);
            }
            return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
        };

        const auto warm = [&](llama_context * ctx) {
            return decode_gen(ctx, n_vocab, YIELD_SEQ_DEC[0], 0, n_dec_prompt) &&
                   decode_gen(ctx, n_vocab, YIELD_SEQ_DEC[1], 0, n_dec_prompt);
        };

        // the decoder work of one pause: two steps, and in the first pause the release of seq_free between them
        struct run_state {
            llama_context *                 ctx = nullptr;
            int32_t                         n_vocab = 0;
            llama_pos                       pos = n_dec_prompt;
            int32_t                         n_pause = 0;
            bool                            ok = true;
            std::vector<std::vector<float>> dec;
        };
        const auto pause_work = [](run_state & st) {
            for (int k = 0; k < 2 && st.ok; ++k) {
                if (k == 1 && st.n_pause == 0) {
                    st.ok = llama_set_sampler(st.ctx, seq_free, nullptr);
                }
                st.dec.emplace_back();
                st.ok = st.ok && decode_step(st.ctx, st.n_vocab, true, st.pos, st.dec.back());
                st.pos++;
            }
            st.n_pause++;
        };

        // reference: the same steps after each part, without pauses
        run_state ref;
        {
            llama_context_ptr ctx = make();
            if (!ctx) {
                return case_result::fail("context init failed");
            }
            if (llama_get_memory(ctx.get()) == nullptr) {
                return case_result::skip("no memory: nothing to decode beside a prefill");
            }
            if (!bind(ctx.get())) {
                return case_result::skip("backend sampling is not available");
            }
            CTX_REQUIRE(warm(ctx.get()), "reference: decoder prompts failed");
            ref.ctx     = ctx.get();
            ref.n_vocab = n_vocab;
            for (int32_t p = 0; p < n_parts; ++p) {
                CTX_REQUIRE(part(ctx.get(), p), "reference: prompt part failed");
                for (int32_t i = 0; i < n_layer - 1; ++i) {
                    pause_work(ref);
                }
                CTX_REQUIRE(ref.ok, "reference: decoder step failed");
            }
        }

        run_state got;
        int64_t   n_yield = 0;
        {
            llama_context_ptr ctx = make();
            if (!ctx) {
                return case_result::fail("context init failed");
            }
            chains.clear();
            CTX_REQUIRE(bind(ctx.get()), "yield: binding the samplers failed");
            CTX_REQUIRE(warm(ctx.get()), "yield: decoder prompts failed");
            got.ctx     = ctx.get();
            got.n_vocab = n_vocab;

            const llama_yield_callback cb = [](void * ud) {
                auto * st = static_cast<std::pair<run_state *, decltype(pause_work) *> *>(ud);
                (*st->second)(*st->first);
            };
            std::pair<run_state *, decltype(pause_work) *> ud = { &got, &pause_work };
            CTX_REQUIRE(llama_set_layer_yield(ctx.get(), 1, 32, cb, &ud), "llama_set_layer_yield refused");
            if (!llama_layer_yield_ready(ctx.get())) {
                return case_result::skip("the context cannot pause");
            }
            for (int32_t p = 0; p < n_parts; ++p) {
                CTX_REQUIRE(part(ctx.get(), p), "yield: prompt part failed");
                CTX_REQUIRE(got.ok, "yield: a decode step inside a pause failed");
            }
            n_yield = llama_layer_yield_count(ctx.get());
            llama_set_layer_yield(ctx.get(), 0, 0, nullptr, nullptr);
        }

        if (n_yield == 0) {
            return case_result::skip("no l_out-<il> or l_last-<il> node in the graph");
        }
        CTX_REQUIRE(n_yield == n_parts * (n_layer - 1),
                std::to_string(n_yield) + " pauses, expected " + std::to_string(n_parts * (n_layer - 1)));
        CTX_REQUIRE(got.dec.size() == ref.dec.size(), "step count differs");
        for (size_t k = 0; k < ref.dec.size(); ++k) {
            logits_diff d;
            CTX_REQUIRE(rows_equal(got.dec[k], ref.dec[k], d),
                    "decoder step " + std::to_string(k) + " differs (max diff " + std::to_string(d.diff_max) + ")");
        }

        TLOG_INF("%s: %s: %lld pauses, %zu decoder steps, all bit-identical\n", __func__, name(), (long long) n_yield,
                got.dec.size());

        return case_result::pass();
    }
};

// the server's speculative step inside a pause: a decoder verifies two drafts, both are rejected (seq_rm), and a seat
// is released, which frees low cells. The re-drafted tokens land in other cells at the same positions, so the
// sequence keeps its cell count while its cells change. Edits made inside the pause must survive the paused decode
struct case_layer_yield_draft_rm : ctx_test {
    const char * name() const override { return "yield-draft-rm"; }

    const char * description() const override {
        return "drafts rejected and a seat released inside a pause, re-drafted into other cells: logits bit-identical";
    }

    case_result run(model_run & mr) const override {
        const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));
        const int32_t n_layer = llama_model_n_layer(mr.model);

        constexpr llama_seq_id seq_dec  = 0;
        constexpr llama_seq_id seq_pre  = 1;
        constexpr llama_seq_id seq_free = 2;
        constexpr llama_pos    n_free   = 4;
        constexpr llama_pos    n_dec    = 8;
        constexpr llama_pos    n_pre    = 64;
        constexpr llama_pos    n_draft  = 2;

        if (n_layer < 2) {
            return case_result::skip("one layer: nothing to pause between");
        }
        if (arch_reserves_single_seq(mr.model)) {
            return case_result::skip("the graph reserve takes one sequence");
        }

        const auto make = [&]() {
            ctx_opts opts;
            opts.n_ctx      = 1024;
            opts.n_batch    = n_pre;
            opts.n_ubatch   = n_pre;
            opts.n_seq_max  = 3;
            opts.n_rs_seq   = 4;
            opts.kv_unified = 1;
            return mr.ctx(opts);
        };

        // the released seat's cells first, so they are the low hole the re-drafted tokens fill
        const auto warm = [&](llama_context * ctx) {
            return decode_gen(ctx, n_vocab, seq_free, 0, n_free) && decode_gen(ctx, n_vocab, seq_dec, 0, n_dec);
        };

        const auto prefill = [&](llama_context * ctx) {
            common_batch batch(ctx);
            for (llama_pos i = 0; i < n_pre; ++i) {
                batch.add(gen_token(n_vocab, seq_pre, i), i, seq_pre, i == n_pre - 1);
            }
            return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
        };

        // the accepted token and two drafts, then the drafts rejected and the other seat released
        // 0 done, 1 the decode failed, 2 the memory refused the partial removal (recurrent state without rollback)
        const auto step = [&](llama_context * ctx) {
            common_batch batch(ctx);
            for (llama_pos p = n_dec; p <= n_dec + n_draft; ++p) {
                batch.add(gen_token(n_vocab, seq_dec, p), p, seq_dec, true);
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                return 1;
            }
            llama_memory_t mem = llama_get_memory(ctx);
            if (!llama_memory_seq_rm(mem, seq_dec, n_dec + 1, -1)) {
                return 2;
            }
            return llama_memory_seq_rm(mem, seq_free, -1, -1) ? 0 : 1;
        };

        // the re-drafted tokens at the rejected positions
        const auto redraft = [&](llama_context * ctx, std::vector<float> & out) {
            common_batch batch(ctx);
            for (llama_pos p = n_dec + 1; p <= n_dec + n_draft; ++p) {
                batch.add(gen_token(n_vocab, seq_dec, p + 1000), p, seq_dec, true);
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                return false;
            }
            return read_rows(ctx, n_vocab, false, { 0, 1 }, out);
        };

        std::vector<float> ref;
        {
            llama_context_ptr ctx = make();
            if (!ctx) {
                return case_result::fail("context init failed");
            }
            if (llama_get_memory(ctx.get()) == nullptr) {
                return case_result::skip("no memory: nothing to decode beside a prefill");
            }
            CTX_REQUIRE(warm(ctx.get()), "reference: prompts failed");
            CTX_REQUIRE(prefill(ctx.get()), "reference: prefill failed");
            const int rc = step(ctx.get());
            if (rc == 2) {
                return case_result::skip("the memory refuses a partial removal");
            }
            CTX_REQUIRE(rc == 0, "reference: draft step failed");
            CTX_REQUIRE(redraft(ctx.get(), ref), "reference: re-draft failed");
        }

        struct run_state {
            llama_context * ctx = nullptr;
            const std::function<int(llama_context *)> * step = nullptr;
            int32_t n_calls = 0;
            bool    ok      = false;
        };

        std::vector<float> got;
        run_state st;
        int64_t   n_yield = 0;
        {
            llama_context_ptr ctx = make();
            if (!ctx) {
                return case_result::fail("context init failed");
            }
            CTX_REQUIRE(warm(ctx.get()), "yield: prompts failed");

            const std::function<int(llama_context *)> step_fn = step;
            st.ctx  = ctx.get();
            st.step = &step_fn;
            const llama_yield_callback cb = [](void * ud) {
                auto * s = static_cast<run_state *>(ud);
                if (s->n_calls++ == 0) {
                    s->ok = (*s->step)(s->ctx) == 0;
                }
            };
            CTX_REQUIRE(llama_set_layer_yield(ctx.get(), 1, 32, cb, &st), "llama_set_layer_yield refused");
            if (!llama_layer_yield_ready(ctx.get())) {
                return case_result::skip("the context cannot pause");
            }
            CTX_REQUIRE(prefill(ctx.get()), "yield: prefill failed");
            n_yield = llama_layer_yield_count(ctx.get());
            llama_set_layer_yield(ctx.get(), 0, 0, nullptr, nullptr);
            if (n_yield == 0) {
                return case_result::skip("no l_out-<il> or l_last-<il> node in the graph");
            }
            CTX_REQUIRE(st.ok, "yield: the draft step inside the pause failed");
            CTX_REQUIRE(redraft(ctx.get(), got), "yield: re-draft failed");
        }

        logits_diff diff;
        CTX_REQUIRE(rows_equal(got, ref, diff),
                "re-drafted logits differ (max diff " + std::to_string(diff.diff_max) + ", " + std::to_string(diff.n_nan) + " nan)");

        TLOG_INF("%s: %s: %lld pauses, re-drafted logits bit-identical\n", __func__, name(), (long long) n_yield);

        return case_result::pass();
    }
};

// a step inside a pause gathers its decoders around the paused cell into a free cell that holds a zero state. The
// decoder's old cell is left empty outside the gathered range, and must not keep that free cell as its copy source:
// restore: a seat is released and a saved state restored into the freed cell (the zero state is needed there)
// fresh:   a new sequence takes the left-behind cell and must start from a zero state
// rs: with rollback snapshots, as the server keeps them for drafts
struct case_layer_yield_stale_src : ctx_test {
    bool restore;
    bool rs;

    case_layer_yield_stale_src(bool restore, bool rs) : restore(restore), rs(rs) {}

    const char * name() const override {
        return restore ? (rs ? "yield-src-restore-rs" : "yield-src-restore") : (rs ? "yield-src-fresh-rs" : "yield-src-fresh");
    }

    const char * description() const override {
        return restore ? "decoders gathered around a paused cell, then a seat released and restored into its cell"
                       : "decoders gathered around a paused cell, then a new sequence in the cell left behind";
    }

    std::string skip_reason(model_run & mr) const override {
        if (!mr.is_recurrent()) {
            return "no recurrent state";
        }
        return ctx_test::skip_reason(mr);
    }

    case_result run(model_run & mr) const override {
        const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));
        const int32_t n_layer = llama_model_n_layer(mr.model);

        constexpr llama_seq_id seq_a   = 0; // decoder, gathered into the free cell inside the pause
        constexpr llama_seq_id seq_p   = 1; // paused prefill
        constexpr llama_seq_id seq_b   = 2; // decoder
        constexpr llama_seq_id seq_t   = 3; // released first: its cell becomes the free cell
        constexpr llama_pos    n_dec   = 8;
        constexpr llama_pos    n_pre   = 64;

        if (n_layer < 2) {
            return case_result::skip("one layer: nothing to pause between");
        }
        if (arch_reserves_single_seq(mr.model)) {
            return case_result::skip("the graph reserve takes one sequence");
        }

        const auto make = [&]() {
            ctx_opts opts;
            opts.n_ctx      = 1024;
            opts.n_batch    = n_pre;
            opts.n_ubatch   = n_pre;
            opts.n_seq_max  = 4;
            opts.n_rs_seq   = rs ? 4 : 0;
            opts.kv_unified = 1;
            return mr.ctx(opts);
        };

        const auto step2 = [&](llama_context * ctx, llama_seq_id s0, llama_pos p0, llama_seq_id s1, llama_pos p1) {
            common_batch batch(ctx);
            batch.add(gen_token(n_vocab, s0, p0), p0, s0, true);
            batch.add(gen_token(n_vocab, s1, p1), p1, s1, true);
            return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
        };

        // last-token logits of a prompt of seq_t
        const auto prompt_t = [&](llama_context * ctx, std::vector<float> & out) {
            return decode_gen(ctx, n_vocab, seq_t, 0, n_dec - 1) &&
                   decode_one(ctx, gen_token(n_vocab, seq_t, n_dec - 1), n_dec - 1, seq_t) &&
                   get_current_logits(ctx, out);
        };

        std::vector<float> ref_t;
        {
            llama_context_ptr ctx = make();
            if (!ctx) {
                return case_result::fail("context init failed");
            }
            if (llama_get_memory(ctx.get()) == nullptr) {
                return case_result::skip("no memory");
            }
            CTX_REQUIRE(prompt_t(ctx.get(), ref_t), "reference: prompt failed");
        }

        llama_context_ptr ctx = make();
        if (!ctx) {
            return case_result::fail("context init failed");
        }
        llama_context * c = ctx.get();

        // cells: a, p, t, b; t released, then two gathers leave a, p, free, b with a zero state in the free cell
        CTX_REQUIRE(decode_gen(c, n_vocab, seq_a, 0, n_dec) && decode_gen(c, n_vocab, seq_p, 0, n_dec) &&
                    decode_gen(c, n_vocab, seq_t, 0, n_dec) && decode_gen(c, n_vocab, seq_b, 0, n_dec),
                "prompts failed");
        CTX_REQUIRE(seq_rm(c, seq_t), "releasing seq_t failed");
        CTX_REQUIRE(step2(c, seq_a, n_dec, seq_b, n_dec), "a + b step failed");
        CTX_REQUIRE(step2(c, seq_a, n_dec + 1, seq_p, n_dec), "a + p step failed");

        struct run_state {
            llama_context * ctx     = nullptr;
            const std::function<bool(llama_context *)> * step = nullptr;
            int32_t         n_calls = 0;
            bool            ok      = false;
        };
        // inside the first pause, a and b step around the paused cell
        const std::function<bool(llama_context *)> step_fn = [&](llama_context * x) {
            return step2(x, seq_a, n_dec + 2, seq_b, n_dec + 1);
        };
        run_state st;
        st.ctx  = c;
        st.step = &step_fn;
        const llama_yield_callback cb = [](void * ud) {
            auto * s = static_cast<run_state *>(ud);
            if (s->n_calls++ == 0) {
                s->ok = (*s->step)(s->ctx);
            }
        };
        CTX_REQUIRE(llama_set_layer_yield(c, 1, 32, cb, &st), "llama_set_layer_yield refused");
        if (!llama_layer_yield_ready(c)) {
            return case_result::skip("the context cannot pause");
        }
        {
            common_batch batch(c);
            for (llama_pos i = 0; i < n_pre; ++i) {
                const llama_pos pos = n_dec + 1 + i;
                batch.add(gen_token(n_vocab, seq_p, pos), pos, seq_p, i == n_pre - 1);
            }
            CTX_REQUIRE(llama_process(c, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "paused prefill failed");
        }
        const int64_t n_yield = llama_layer_yield_count(c);
        llama_set_layer_yield(c, 0, 0, nullptr, nullptr);
        if (n_yield == 0) {
            return case_result::skip("no l_out-<il> or l_last-<il> node in the graph");
        }
        CTX_REQUIRE(st.ok, "the step inside the pause failed");

        if (!restore) {
            std::vector<float> got_t;
            CTX_REQUIRE(prompt_t(c, got_t), "new sequence prompt failed");
            const logits_diff d = compare_logits(ref_t.data(), got_t.data(), ref_t.size());
            CTX_REQUIRE(d.nmse() <= NMSE_THRESHOLD,
                    "a new sequence did not start from a zero state (nmse " + std::to_string(d.nmse()) + ")");
            TLOG_INF("%s: %s: new sequence matches a fresh context, nmse %g\n", __func__, name(), d.nmse());
            return case_result::pass();
        }

        // b's state restored into a's freed cell, then both take the same token at the same position
        std::vector<uint8_t> blob;
        CTX_REQUIRE(get_seq_state(c, seq_b, 0, blob), "saving seq_b failed");
        CTX_REQUIRE(seq_rm(c, seq_a), "releasing seq_a failed");
        CTX_REQUIRE(set_seq_state(c, seq_a, 0, blob), "restoring into seq_a failed");

        const llama_token tok = gen_token(n_vocab, seq_b, n_dec + 2);
        std::vector<float> got_a;
        std::vector<float> got_b;
        CTX_REQUIRE(decode_one(c, tok, n_dec + 2, seq_a) && get_current_logits(c, got_a), "restored step failed");
        CTX_REQUIRE(decode_one(c, tok, n_dec + 2, seq_b) && get_current_logits(c, got_b), "source step failed");
        const logits_diff d = compare_logits(got_b.data(), got_a.data(), got_b.size());
        CTX_REQUIRE(d.nmse() <= NMSE_THRESHOLD, "restored sequence differs (nmse " + std::to_string(d.nmse()) + ")");
        TLOG_INF("%s: %s: restored sequence matches its source, nmse %g\n", __func__, name(), d.nmse());

        return case_result::pass();
    }
};

// a pool grow between two prefill parts. The lane graph that stepped inside the first part's pauses keeps its own
// scheduler, which the reserve of the grow leaves alone: built against the KV tensors of the old cell count, which
// the grow frees, it must not be reused for the steps inside the next part's pauses. The reference steps right
// after each part, with the same grow at the same point, so both runs hold the same cells in the same order
struct case_layer_yield_resize : ctx_test {
    const char * name() const override { return "yield-resize"; }

    const char * description() const override {
        return "the pool grows between two prefill parts: the steps inside the next part's pauses are bit-identical";
    }

    case_result run(model_run & mr) const override {
        const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));
        const int32_t n_layer = llama_model_n_layer(mr.model);

        constexpr llama_pos    n_dec_prompt = 8;
        constexpr llama_pos    n_prefill    = 64;
        constexpr int32_t      n_parts      = 3;
        constexpr uint32_t     n_ctx0       = 512;
        constexpr uint32_t     n_grow       = 256;

        if (n_layer < 2) {
            return case_result::skip("one layer: nothing to pause between");
        }
        if (arch_reserves_single_seq(mr.model)) {
            return case_result::skip("the graph reserve takes one sequence");
        }
        const int32_t n_steps = n_parts * (n_layer - 1); // one pause per layer boundary with every = 1

        const auto make = [&]() {
            ctx_opts opts;
            opts.n_ctx      = n_ctx0;
            opts.n_batch    = 128;
            opts.n_ubatch   = 64;
            opts.n_seq_max  = 3;
            opts.kv_unified = 1;
            return mr.ctx(opts);
        };

        const auto grow = [&](llama_context * ctx) {
            return llama_set_n_ctx(ctx, n_ctx0 + n_grow) && llama_n_ctx(ctx) == n_ctx0 + n_grow;
        };

        // n_parts decodes of n_prefill tokens; after_part runs once a part is decoded, outside every pause
        const int32_t n_out = 5;
        std::vector<int32_t> out_idxs;
        for (int32_t i = n_prefill - n_out; i < n_prefill; ++i) {
            out_idxs.push_back(i);
        }
        const auto prefill = [&](llama_context * ctx, std::vector<float> & out, const std::function<bool(int32_t)> & after_part) {
            out.clear();
            for (int32_t part = 0; part < n_parts; ++part) {
                common_batch batch(ctx);
                for (llama_pos i = 0; i < n_prefill; ++i) {
                    const llama_pos pos = part * n_prefill + i;
                    batch.add(gen_token(n_vocab, YIELD_SEQ_PREFILL, pos), pos, YIELD_SEQ_PREFILL, i >= n_prefill - n_out);
                }
                if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                    return false;
                }
                std::vector<float> rows;
                if (!read_rows(ctx, n_vocab, false, out_idxs, rows)) {
                    return false;
                }
                out.insert(out.end(), rows.begin(), rows.end());
                if (after_part && !after_part(part)) {
                    return false;
                }
            }
            return true;
        };

        const auto after = [&](llama_context * ctx, llama_pos pos_dec, std::vector<float> & out) {
            common_batch batch(ctx);
            for (llama_seq_id s : { YIELD_SEQ_DEC[0], YIELD_SEQ_PREFILL, YIELD_SEQ_DEC[1] }) {
                const llama_pos pos = s == YIELD_SEQ_PREFILL ? n_parts * n_prefill : pos_dec;
                batch.add(gen_token(n_vocab, s, pos), pos, s, true);
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                return false;
            }
            return read_rows(ctx, n_vocab, false, { 0, 1, 2 }, out);
        };

        const auto warm = [&](llama_context * ctx) {
            return decode_gen(ctx, n_vocab, YIELD_SEQ_DEC[0], 0, n_dec_prompt) &&
                   decode_gen(ctx, n_vocab, YIELD_SEQ_DEC[1], 0, n_dec_prompt);
        };

        // reference: each prefill part, then the decoder steps that run inside its pauses, the pool growing
        // after the first part's steps
        yield_trace ref;
        bool grew = false;
        {
            llama_context_ptr ctx = make();
            if (!ctx) {
                return case_result::fail("context init failed");
            }
            if (llama_get_memory(ctx.get()) == nullptr) {
                return case_result::skip("no memory: nothing to decode beside a prefill");
            }
            CTX_REQUIRE(warm(ctx.get()), "reference: decoder prompts failed");
            int32_t k = 0;
            const auto steps = [&](int32_t part) {
                for (int32_t j = 0; j < n_steps / n_parts; ++j, ++k) {
                    ref.dec.emplace_back();
                    if (!decode_step(ctx.get(), n_vocab, false, n_dec_prompt + k, ref.dec.back())) {
                        return false;
                    }
                }
                if (part == 0) {
                    grew = grow(ctx.get());
                }
                return true;
            };
            CTX_REQUIRE(prefill(ctx.get(), ref.prefill, steps), "reference: prefill or decode step failed");
            if (!grew) {
                return case_result::skip("the pool of this model does not grow");
            }
            CTX_REQUIRE(after(ctx.get(), n_dec_prompt + n_steps, ref.after), "reference: final step failed");
        }

        // the same work with the decoder steps inside the prefill's pauses, the pool growing after the first part
        yield_trace got;
        int64_t n_yield  = 0;
        int32_t n_inside = 0;
        yield_state st;
        {
            llama_context_ptr ctx = make();
            if (!ctx) {
                return case_result::fail("context init failed");
            }
            CTX_REQUIRE(warm(ctx.get()), "yield: decoder prompts failed");

            st.ctx     = ctx.get();
            st.bs      = false;
            st.n_vocab = n_vocab;
            st.pos     = n_dec_prompt;
            st.n_steps = n_steps;
            st.trace   = &got;
            CTX_REQUIRE(llama_set_layer_yield(ctx.get(), 1, 32, yield_cb, &st), "llama_set_layer_yield refused");
            if (!llama_layer_yield_ready(ctx.get()) || llama_get_memory(ctx.get()) == nullptr) {
                return case_result::skip("the context cannot pause (no memory or a refusing configuration)");
            }

            const auto grow_after_first = [&](int32_t part) { return part != 0 || grow(ctx.get()); };
            CTX_REQUIRE(prefill(ctx.get(), got.prefill, grow_after_first), "yield: prefill or grow failed");
            CTX_REQUIRE(st.ok, "yield: a decode step inside a pause failed");
            n_yield  = llama_layer_yield_count(ctx.get());
            n_inside = n_steps - st.n_steps;

            llama_set_layer_yield(ctx.get(), 0, 0, nullptr, nullptr);
            // the steps the pauses did not run, so both runs end at the same place
            while (st.n_steps > 0) {
                got.dec.emplace_back();
                CTX_REQUIRE(decode_step(ctx.get(), n_vocab, false, st.pos, got.dec.back()), "yield: decode step failed");
                st.pos++;
                st.n_steps--;
            }
            CTX_REQUIRE(after(ctx.get(), n_dec_prompt + n_steps, got.after), "yield: final step failed");
        }

        if (n_yield == 0) {
            return case_result::skip("no l_out-<il> or l_last-<il> node in the graph");
        }
        CTX_REQUIRE(n_yield == n_steps, std::to_string(n_yield) + " pauses, expected " + std::to_string(n_steps));
        CTX_REQUIRE(n_inside == n_steps, "only " + std::to_string(n_inside) + " of " + std::to_string(n_steps) +
                " decoder steps ran inside the pauses");
        CTX_REQUIRE(st.refused, "a decode of the paused sequence was not refused");
        CTX_REQUIRE(got.dec.size() == ref.dec.size(), "step count differs");

        logits_diff diff;
        CTX_REQUIRE(rows_equal(got.prefill, ref.prefill, diff),
                "prefill logits differ (max diff " + std::to_string(diff.diff_max) + ")");
        for (size_t k = 0; k < ref.dec.size(); ++k) {
            logits_diff d;
            CTX_REQUIRE(rows_equal(got.dec[k], ref.dec[k], d),
                    "decoder step " + std::to_string(k) + " differs (max diff " + std::to_string(d.diff_max) + ")");
        }
        logits_diff da;
        CTX_REQUIRE(rows_equal(got.after, ref.after, da),
                "the step after the prefill differs (max diff " + std::to_string(da.diff_max) + ")");

        TLOG_INF("%s: %s: the pool grew %u -> %u cells after the first part, %lld pauses, %d decoder steps inside them, all logits bit-identical\n",
                __func__, name(), n_ctx0, n_ctx0 + n_grow, (long long) n_yield, n_inside);

        return case_result::pass();
    }
};

} // namespace

std::vector<ctx_test_ptr> make_yield_cases() {
    std::vector<ctx_test_ptr> res;
    res.emplace_back(new case_layer_yield(false, false, 1, 1024));
    res.emplace_back(new case_layer_yield(true,  false, 3, 512));
    res.emplace_back(new case_layer_yield(false, true,  2, 1024));
    res.emplace_back(new case_layer_yield(true,  false, 1, 1024, true));
    res.emplace_back(new case_layer_yield(true,  false, 1, 1024, true, 4));
    res.emplace_back(new case_layer_yield_unbind());
    res.emplace_back(new case_layer_yield_draft_rm());
    res.emplace_back(new case_layer_yield_resize());
    res.emplace_back(new case_layer_yield_stale_src(true,  false));
    res.emplace_back(new case_layer_yield_stale_src(false, false));
    res.emplace_back(new case_layer_yield_stale_src(true,  true));
    res.emplace_back(new case_layer_yield_stale_src(false, true));
    return res;
}

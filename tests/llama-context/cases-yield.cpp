// layer-yield cases: a long ubatch pauses between layer groups and other sequences decode inside the pause

#include "test-case.h"

#include "test-log.h"
#include "test-util.h"

#include "common.h"

#include <cstring>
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
    yield_trace *   trace    = nullptr;
};

bool decode_step(llama_context * ctx, int32_t n_vocab, llama_pos pos, std::vector<float> & out) {
    common_batch batch(ctx);
    for (llama_seq_id s : YIELD_SEQ_DEC) {
        batch.add(gen_token(n_vocab, s, pos), pos, s, true);
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
        return false;
    }
    out.resize(2 * (size_t) n_vocab);
    for (int i = 0; i < 2; ++i) {
        const float * l = llama_get_logits_ith(ctx, i);
        if (l == nullptr) {
            return false;
        }
        std::memcpy(out.data() + (size_t) i * n_vocab, l, n_vocab * sizeof(float));
    }
    return true;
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
    st->ok = decode_step(st->ctx, st->n_vocab, st->pos, st->trace->dec.back());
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

// decoders 0 and 2 run n_steps steps while seq 1 prefills one ubatch: inside its pauses (yield) or after it (reference)
struct case_layer_yield : ctx_test {
    bool unified;

    explicit case_layer_yield(bool unified) : unified(unified) {}

    const char * name() const override { return unified ? "yield-u" : "yield"; }

    const char * description() const override {
        return unified ? "decode inside layer-yield pauses of a prefill, unified KV: bit-identical to running them apart"
                       : "decode inside layer-yield pauses of a prefill: bit-identical to running them apart";
    }

    case_result run(model_run & mr) const override {
        const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));
        const int32_t n_layer = llama_model_n_layer(mr.model);

        constexpr llama_pos n_dec_prompt = 8;
        constexpr llama_pos n_prefill    = 64;

        if (n_layer < 2) {
            return case_result::skip("one layer: nothing to pause between");
        }
        const int32_t n_steps = n_layer - 1; // one pause per layer boundary with every = 1

        const auto make = [&]() {
            ctx_opts opts;
            opts.n_ctx      = 1024;
            opts.n_batch    = 128;
            opts.n_ubatch   = 64;
            opts.n_seq_max  = 3;
            opts.kv_unified = unified ? 1 : 0;
            return mr.ctx(opts);
        };

        const auto prefill = [&](llama_context * ctx, std::vector<float> & out) {
            common_batch batch(ctx);
            for (llama_pos pos = 0; pos < n_prefill; ++pos) {
                batch.add(gen_token(n_vocab, YIELD_SEQ_PREFILL, pos), pos, YIELD_SEQ_PREFILL, pos == n_prefill - 1);
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                return false;
            }
            const float * l = llama_get_logits_ith(ctx, n_prefill - 1);
            if (l == nullptr) {
                return false;
            }
            out.assign(l, l + n_vocab);
            return true;
        };

        const auto after = [&](llama_context * ctx, llama_pos pos_dec, std::vector<float> & out) {
            common_batch batch(ctx);
            for (llama_seq_id s : { YIELD_SEQ_DEC[0], YIELD_SEQ_PREFILL, YIELD_SEQ_DEC[1] }) {
                const llama_pos pos = s == YIELD_SEQ_PREFILL ? n_prefill : pos_dec;
                batch.add(gen_token(n_vocab, s, pos), pos, s, true);
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                return false;
            }
            out.clear();
            for (int i = 0; i < 3; ++i) {
                const float * l = llama_get_logits_ith(ctx, i);
                if (l == nullptr) {
                    return false;
                }
                out.insert(out.end(), l, l + n_vocab);
            }
            return true;
        };

        const auto warm = [&](llama_context * ctx) {
            bool ok = true;
            for (llama_seq_id s : YIELD_SEQ_DEC) {
                ok = ok && decode_gen(ctx, n_vocab, s, 0, n_dec_prompt);
            }
            return ok;
        };

        // reference: the prefill, then the decoder steps
        yield_trace ref;
        {
            llama_context_ptr ctx = make();
            if (!ctx) {
                return case_result::fail("context init failed");
            }
            CTX_REQUIRE(warm(ctx.get()), "reference: decoder prompts failed");
            CTX_REQUIRE(prefill(ctx.get(), ref.prefill), "reference: prefill failed");
            for (int32_t k = 0; k < n_steps; ++k) {
                ref.dec.emplace_back();
                CTX_REQUIRE(decode_step(ctx.get(), n_vocab, n_dec_prompt + k, ref.dec.back()), "reference: decode step failed");
            }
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
            CTX_REQUIRE(warm(ctx.get()), "yield: decoder prompts failed");

            st.ctx     = ctx.get();
            st.n_vocab = n_vocab;
            st.pos     = n_dec_prompt;
            st.n_steps = n_steps;
            st.trace   = &got;
            CTX_REQUIRE(llama_set_layer_yield(ctx.get(), 1, 32, yield_cb, &st), "llama_set_layer_yield refused");

            CTX_REQUIRE(prefill(ctx.get(), got.prefill), "yield: prefill failed");
            CTX_REQUIRE(st.ok, "yield: a decode step inside a pause failed");
            n_yield  = llama_layer_yield_count(ctx.get());
            n_inside = n_steps - st.n_steps;

            llama_set_layer_yield(ctx.get(), 0, 0, nullptr, nullptr);
            // the steps the pauses did not run, so both runs end at the same place
            while (st.n_steps > 0) {
                got.dec.emplace_back();
                CTX_REQUIRE(decode_step(ctx.get(), n_vocab, st.pos, got.dec.back()), "yield: decode step failed");
                st.pos++;
                st.n_steps--;
            }
            CTX_REQUIRE(after(ctx.get(), n_dec_prompt + n_steps, got.after), "yield: final step failed");
        }

        CTX_REQUIRE(n_yield > 0, "the prefill never paused");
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

        TLOG_INF("%s: %s: %lld pauses, %d decoder steps inside them, all logits bit-identical\n", __func__, name(),
                (long long) n_yield, n_inside);

        return case_result::pass();
    }
};

} // namespace

std::vector<ctx_test_ptr> make_yield_cases() {
    std::vector<ctx_test_ptr> res;
    res.emplace_back(new case_layer_yield(false));
    res.emplace_back(new case_layer_yield(true));
    return res;
}

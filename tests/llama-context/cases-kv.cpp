// KV cache state cases
//
#include "test-case.h"

#include "test-log.h"
#include "test-util.h"

#include "common.h"
#include "fit.h"

#include "../../src/llama-ext.h" // llama_model_set_attn_rot, llama_arch_from_string

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

//
// reference run
//

// - decode all but the last token, saving the state to disk
// - decode the last token
// - generate n_predict tokens
// the logits it produces are the reference of every case with needs_baseline()
struct case_baseline : ctx_test {
    const char * name() const override { return "baseline"; }

    const char * description() const override {
        return "reference generation over the whole prompt, saves the state before the last token";
    }

    case_result run(model_run & mr) const override {
        ctx_opts opts;
        opts.n_seq_max = 2;

        auto ctx  = mr.ctx(opts);
        auto smpl = mr.sampler();
        if (!ctx) {
            return case_result::fail();
        }

        auto n_past = 0;
        if (!common_prompt_batch_decode(ctx.get(), mr.tokens, (int) mr.tokens.size(), n_past, mr.params.n_batch, mr.params.out_file, true)) {
            TLOG_ERR("%s: failed to decode the prompt\n", __func__);
            return case_result::fail();
        }

        generation_result result;
        if (!generate_tokens(ctx.get(), smpl.get(), n_past, mr.params.n_predict, 0, result)) {
            return case_result::fail();
        }
        if (result.empty()) {
            return case_result::fail();
        }

        mr.baseline      = std::move(result);
        mr.have_baseline = true;

        return case_result::pass();
    }
};

//
// sequences
//

// - decode the same prefix into two sequences
// - remove sequence 0
// - verify that sequence 1 remains unchanged
struct case_seq_rm_isolated : ctx_test {
    const char * name() const override { return "seq_rm"; }

    const char * description() const override {
        return "removing one sequence leaves the state of the other sequences untouched";
    }

    case_result run(model_run & mr) const override {
        ctx_opts opts;
        opts.n_ctx      = 256;
        opts.n_seq_max  = 2;
        opts.kv_unified = 1;

        auto ctx = mr.ctx(opts);
        if (!ctx) {
            return case_result::fail();
        }

        const size_t n_tokens = std::min<size_t>(mr.tokens.size(), 128);
        for (llama_seq_id seq_id = 0; seq_id < 2; ++seq_id) {
            if (!decode_seq(ctx.get(), mr.tokens, 0, (llama_pos) n_tokens, seq_id, true)) {
                TLOG_ERR("%s: failed to decode the prompt for sequence %d\n", __func__, seq_id);
                return case_result::fail();
            }
        }

        std::vector<uint8_t> before;
        if (!get_seq_state(ctx.get(), 1, LLAMA_STATE_SEQ_FLAGS_NONE, before)) {
            return case_result::fail();
        }

        if (!seq_rm(ctx.get(), 0)) {
            return case_result::fail();
        }

        std::vector<uint8_t> after;
        if (!get_seq_state(ctx.get(), 1, LLAMA_STATE_SEQ_FLAGS_NONE, after)) {
            return case_result::fail();
        }

        CTX_REQUIRE(blobs_equal(before, after), "removing seq 0 changed the state of seq 1");

        return case_result::pass();
    }
};

// - load the state saved by the baseline case
// - replay its last token
// - generate again and compare against the baseline logits
struct case_state_load : ctx_test {
    const char * name() const override { return "state_load"; }

    const char * description() const override {
        return "a saved session replays to the same logits as the run that saved it";
    }

    bool needs_baseline() const override { return true; }

    case_result run(model_run & mr) const override {
        ctx_opts opts;
        opts.n_seq_max = 2;

        auto ctx  = mr.ctx(opts);
        auto smpl = mr.sampler();
        if (!ctx) {
            return case_result::fail();
        }

        int n_past = 0;
        if (!load_state_replay_last(ctx.get(), mr.params.out_file, mr.tokens, n_past)) {
            return case_result::fail();
        }

        if (!generate_tokens_compare(ctx.get(), smpl.get(), n_past, mr.params.n_predict, 0, mr.baseline, NMSE_THRESHOLD)) {
            return case_result::fail();
        }

        return case_result::pass();
    }
};

// - load the state saved by the baseline case and replay its last token
// - copy sequence 0 to sequence 1 over the given io path, clearing the cache in between
// - continue on sequence 1 and compare against the baseline logits
struct case_seq_cp : ctx_test {
    explicit case_seq_cp(bool on_device_) : on_device(on_device_) {}

    const char * name() const override { return on_device ? "cp_d" : "cp_h"; }

    const char * description() const override {
        return on_device ? "copying a sequence over the device io path keeps its state"
                         : "copying a sequence over the host io path keeps its state";
    }

    bool needs_baseline() const override { return true; }

    case_result run(model_run & mr) const override {
        ctx_opts opts;
        opts.n_seq_max = 2;

        auto ctx  = mr.ctx(opts);
        auto smpl = mr.sampler();
        if (!ctx) {
            return case_result::fail();
        }

        const uint32_t flags = on_device ? LLAMA_STATE_SEQ_FLAGS_ON_DEVICE : LLAMA_STATE_SEQ_FLAGS_NONE;
        TLOG_INF("io path: %s\n", on_device ? "device" : "host");

        int n_past = 0;
        if (!load_state_replay_last(ctx.get(), mr.params.out_file, mr.tokens, n_past)) {
            return case_result::fail();
        }

        {
            std::vector<uint8_t> seq_store;
            if (!get_seq_state(ctx.get(), 0, flags, seq_store)) {
                return case_result::fail();
            }
            TLOG_TRC("%s: seq 0 copied, %zu bytes\n", __func__, seq_store.size());

            llama_memory_clear(llama_get_memory(ctx.get()), true);
            TLOG_TRC("%s: kv cache cleared\n", __func__);

            if (!set_seq_state(ctx.get(), 1, flags, seq_store)) {
                return case_result::fail();
            }
            TLOG_TRC("%s: seq 1 restored, %zu bytes\n", __func__, seq_store.size());
        }

        if (!generate_tokens_compare(ctx.get(), smpl.get(), n_past, mr.params.n_predict, 1, mr.baseline, NMSE_THRESHOLD)) {
            return case_result::fail();
        }

        return case_result::pass();
    }

private:
    bool on_device;
};

// - decode the same prefix on two sequences, interleaving seq 0 cells between the seq 1 cells
// - save the seq 1 state, free the interleaved seq 0 cells, and restore via the given io path
// - the restore destination is non-contiguous: scatter reads are batched per contiguous run
// - save again on the host and compare the two blobs byte for byte
struct case_seq_cp_scatter : ctx_test {
    explicit case_seq_cp_scatter(bool on_device_) : on_device(on_device_) {}

    const char * name() const override { return on_device ? "cp_d_s" : "cp_h_s"; }

    const char * description() const override {
        return "saving and restoring a sequence with a fragmented (scattered) cell range";
    }

    case_result run(model_run & mr) const override {
        ctx_opts opts;
        opts.n_ctx      = 256;
        opts.n_seq_max  = 2;
        opts.kv_unified = 1;

        auto ctx = mr.ctx(opts);
        if (!ctx) {
            return case_result::fail();
        }

        const uint32_t flags = on_device ? LLAMA_STATE_SEQ_FLAGS_ON_DEVICE : LLAMA_STATE_SEQ_FLAGS_NONE;
        TLOG_INF("io path: %s\n", on_device ? "device" : "host");

        // seq 0 cells 0,1,4 interleave the seq 1 cells 2,3,5
        if (!decode_one(ctx.get(), mr.tokens[0], 0, 0) ||
            !decode_one(ctx.get(), mr.tokens[1], 1, 0) ||
            !decode_one(ctx.get(), mr.tokens[0], 0, 1) ||
            !decode_one(ctx.get(), mr.tokens[1], 1, 1) ||
            !decode_one(ctx.get(), mr.tokens[2], 2, 0) ||
            !decode_one(ctx.get(), mr.tokens[2], 2, 1)) {
            TLOG_ERR("%s: failed to build the interleaved state\n", __func__);
            return case_result::fail();
        }

        // host blob: contains the KV data, used for the byte-for-byte comparison
        std::vector<uint8_t> state_before;
        if (!get_seq_state(ctx.get(), 1, LLAMA_STATE_SEQ_FLAGS_NONE, state_before)) {
            return case_result::fail();
        }

        // save via the io path under test
        std::vector<uint8_t> state_save;
        if (!get_seq_state(ctx.get(), 1, flags, state_save)) {
            return case_result::fail();
        }
        TLOG_TRC("%s: seq 1 saved via %s, %zu bytes\n", __func__, on_device ? "device" : "host", state_save.size());

        // free seq 0's cells so the ring is fragmented: the restore destination (seq 1's interleaved cells) stays non-contiguous
        if (!seq_rm(ctx.get(), 0)) {
            return case_result::fail();
        }

        // restore via the io path under test
        if (!set_seq_state(ctx.get(), 1, flags, state_save)) {
            return case_result::fail();
        }
        TLOG_TRC("%s: seq 1 restored via %s, %zu bytes\n", __func__, on_device ? "device" : "host", state_save.size());

        std::vector<uint8_t> state_after;
        if (!get_seq_state(ctx.get(), 1, LLAMA_STATE_SEQ_FLAGS_NONE, state_after)) {
            return case_result::fail();
        }

        // the blob is serialized in sequence cell order, so identical bytes iff the restore wrote the same KV
        CTX_REQUIRE(blobs_equal(state_before, state_after), "the restored KV state is not byte-identical to the saved state");

        return case_result::pass();
    }

private:
    bool on_device;
};

//
// sessions
//

// - save a sequence, erase it, restore it, save it again
// - the two blobs must be identical
// compares blobs rather than generated text: a partially restored cell still decodes to plausible tokens
struct case_state_roundtrip : ctx_test {
    const char * name() const override { return "rt"; }

    const char * description() const override {
        return "save, erase, restore, save again - the two blobs must be identical";
    }

    case_result run(model_run & mr) const override {
        auto ctx = mr.ctx();
        if (!ctx) {
            return case_result::fail();
        }

        common_batch batch = common_batch_get_one(ctx.get(), mr.tokens);
        if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            TLOG_ERR("%s: failed to decode the prompt\n", __func__);
            return case_result::fail();
        }

        std::vector<uint8_t> blob_a;
        if (!get_seq_state(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE, blob_a)) {
            return case_result::fail();
        }

        if (!seq_rm(ctx.get(), 0)) {
            return case_result::fail();
        }

        if (!set_seq_state(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE, blob_a)) {
            TLOG_ERR("%s: failed to restore seq 0\n", __func__);
            return case_result::fail();
        }

        std::vector<uint8_t> blob_b;
        if (!get_seq_state(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE, blob_b)) {
            return case_result::fail();
        }

        CTX_REQUIRE(blobs_equal(blob_a, blob_b), "the state changed across a save / erase / restore cycle");

        return case_result::pass();
    }
};

// the partial state holds what seq_rm cannot roll back: recurrent states and SWA windows
struct case_state_partial_size : ctx_test {
    const char * name() const override { return "ps"; }

    const char * description() const override {
        return "the partial state is not larger than the full state";
    }

    case_result run(model_run & mr) const override {
        auto ctx = mr.ctx();
        if (!ctx) {
            return case_result::fail();
        }

        const llama_pos n_tokens = mr.tokens.size();
        const llama_pos n_half   = n_tokens / 2;

        if (!decode_seq(ctx.get(), mr.tokens, 0, n_half, 0, true)) {
            return case_result::fail();
        }

        const size_t partial_a = llama_state_seq_get_size_ext(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        const size_t full_a    = llama_state_seq_get_size_ext(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE);

        if (!decode_seq(ctx.get(), mr.tokens, n_half, n_tokens, 0, true)) {
            return case_result::fail();
        }

        const size_t partial_b = llama_state_seq_get_size_ext(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        const size_t full_b    = llama_state_seq_get_size_ext(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE);

        TLOG_INF("%s: partial %zu -> %zu, full %zu -> %zu\n", __func__, partial_a, partial_b, full_a, full_b);

        CTX_REQUIRE(partial_a <= full_a && partial_b <= full_b, "the partial state is larger than the full state");

        return case_result::pass();
    }
};

// a failed restore must leave the sequence empty and must not change the logits of other sequences
struct case_state_restore_failure : ctx_test {
    const char * name() const override { return "rf"; }

    const char * description() const override {
        return "restoring a corrupted state fails and leaves the other sequences untouched";
    }

    case_result run(model_run & mr) const override {
        ctx_opts opts;
        opts.n_ctx      = 256;
        opts.n_seq_max  = 4;
        opts.kv_unified = 1;

        // without flash attention, corrupted data left behind by the restore shows up as NaN logits on the other sequences
        opts.fa = LLAMA_FLASH_ATTN_TYPE_DISABLED;

        auto ctx = mr.ctx(opts);
        if (!ctx) {
            return case_result::fail();
        }

        llama_memory_t mem = llama_get_memory(ctx.get());
        if (mem == nullptr) {
            TLOG_INF("no memory to test\n");
            return case_result::pass();
        }

        const auto decode = [&](const llama_tokens & inp, llama_seq_id seq_id, std::vector<float> * logits_out) {
            if (!decode_tokens(ctx.get(), inp, seq_id)) {
                TLOG_ERR("%s: failed to decode on sequence %d\n", __func__, seq_id);
                return false;
            }

            if (logits_out && !get_current_logits(ctx.get(), *logits_out)) {
                TLOG_ERR("%s: failed to get logits\n", __func__);
                return false;
            }

            return true;
        };

        const llama_tokens tokens_save  (mr.tokens.begin(), mr.tokens.begin() + std::min<size_t>(24, mr.tokens.size()));
        const llama_tokens tokens_verify(mr.tokens.end() - std::min<size_t>(8, mr.tokens.size()), mr.tokens.end());

        // the cases share a working directory, so the state file is named after the model
        const std::string path = "state-restore-failure." + mr.name + ".tmp.bin";

        llama_memory_clear(mem, true);

        std::vector<float> baseline;
        if (!decode(tokens_verify, 1, &baseline)) {
            return case_result::fail();
        }

        // a save that fails throws: the runner records the case as failed and goes on with the next one
        const std::vector<std::pair<const char *, std::function<bool()>>> sub_cases = {
            { "buffer", [&]() {
                std::vector<uint8_t> state(llama_state_seq_get_size(ctx.get(), 0));
                if (llama_state_seq_get_data(ctx.get(), state.data(), state.size(), 0) != state.size()) {
                    throw std::runtime_error("buffer: saving the state failed");
                }
                llama_memory_seq_rm(mem, 0, -1, -1);

                if (!corrupt_state(state)) {
                    return false;
                }

                return llama_state_seq_set_data(ctx.get(), state.data(), state.size(), 0) == 0;
            }},
            { "file", [&]() {
                if (llama_state_seq_save_file(ctx.get(), path.c_str(), 0, tokens_save.data(), tokens_save.size()) == 0) {
                    throw std::runtime_error("file: saving the state failed");
                }
                llama_memory_seq_rm(mem, 0, -1, -1);

                std::vector<uint8_t> data;
                {
                    std::ifstream f(path, std::ios::binary);
                    data.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
                }

                if (!corrupt_state(data)) {
                    std::remove(path.c_str());
                    return false;
                }

                {
                    std::ofstream f(path, std::ios::binary);
                    f.write((const char *) data.data(), data.size());
                }

                llama_tokens tokens_out(tokens_save.size());
                size_t n_token_count = 0;
                const size_t nread = llama_state_seq_load_file(ctx.get(), path.c_str(), 0, tokens_out.data(), tokens_out.size(), &n_token_count);
                std::remove(path.c_str());

                return nread == 0;
            }},
            { "device", [&]() {
                std::vector<uint8_t> state(llama_state_seq_get_size_ext(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_ON_DEVICE));
                if (llama_state_seq_get_data_ext(ctx.get(), state.data(), state.size(), 0, LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) != state.size()) {
                    throw std::runtime_error("device: saving the state failed");
                }
                llama_memory_seq_rm(mem, 0, -1, -1);

                // the state starts with the magic and the source seq_id; the seq_id selects the stored device data
                const llama_seq_id seq_id_unknown = 3;

                std::vector<std::vector<uint8_t>> inputs(5, state);
                inputs[0][0] ^= 0xff;
                inputs[1].resize(sizeof(uint32_t) / 2);
                inputs[2].resize(sizeof(uint32_t) + sizeof(llama_seq_id) / 2);
                memcpy(inputs[3].data() + sizeof(uint32_t), &seq_id_unknown, sizeof(seq_id_unknown));
                inputs[4].resize(sizeof(uint32_t) + sizeof(llama_seq_id) + 1);

                for (const auto & data : inputs) {
                    if (llama_state_seq_set_data_ext(ctx.get(), data.data(), data.size(), 0, LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) != 0) {
                        return false;
                    }
                }

                return true;
            }},
        };

        for (const auto & [name, restore_failed] : sub_cases) {
            llama_memory_clear(mem, true);

            if (!decode(tokens_save, 0, nullptr)) {
                return case_result::fail();
            }

            CTX_REQUIRE(restore_failed(), std::string(name) + ": restoring a corrupted state did not fail");

            CTX_REQUIRE(llama_memory_seq_pos_max(mem, 0) == -1,
                    std::string(name) + ": the sequence is not empty after a failed restore");

            std::vector<float> logits;
            if (!decode(tokens_verify, 1, &logits)) {
                return case_result::fail();
            }

            const logits_diff diff = compare_logits(baseline.data(), logits.data(), logits.size());

            CTX_REQUIRE(diff.n_nan == 0 && diff.diff_max <= 1e-6f,
                    std::string(name) + ": the logits changed after a failed restore (max diff = " +
                        std::to_string(diff.diff_max) + ", nan = " + std::to_string(diff.n_nan) + ")");

            TLOG_TRC("%s: %s: logits match (max diff = %g)\n", __func__, name, (double) diff.diff_max);
        }

        return case_result::pass();
    }
};

// a KV state saved with attention rotation enabled must restore only into a context with the
// same setting
// note: rotation is only active for quantized KV caches with a head size that is a multiple of
//       64, for other models the restore into the rotation-disabled context is valid and the
//       test passes vacuously
struct case_state_rotation : ctx_test {
    const char * name() const override { return "rot"; }

    const char * description() const override {
        return "a state saved with attention rotation restores only into a matching context";
    }

    case_result run(model_run & mr) const override {
        const auto make_context = [&](ggml_type type_k, ggml_type type_v, bool disable_rotation) {
            // a setting of the model, not of the process - a sweep that runs several models at a
            //   time must not let this leak into the contexts of another model
            llama_model_set_attn_rot(mr.model, !disable_rotation);

            ctx_opts opts;
            opts.n_ctx    = 32;
            opts.n_batch  = 1;
            opts.n_ubatch = 1;
            opts.type_k   = type_k;
            opts.type_v   = type_v;
            opts.fa       = LLAMA_FLASH_ATTN_TYPE_ENABLED;

            // probing whether this KV type is supported is expected to fail for some models
            opts.quiet = true;

            return mr.ctx(opts);
        };

        std::vector<std::pair<ggml_type, ggml_type>> type_pairs;
        for (const auto & types : { std::pair{GGML_TYPE_Q8_0, GGML_TYPE_Q8_0} }) {
            if (make_context(types.first, types.second, false)) {
                type_pairs.push_back(types);
            }
        }
        if (type_pairs.empty()) {
            return case_result::skip("no supported quantized KV cache type combination");
        }

        bool success = true;
        for (const auto & types : type_pairs) {
            auto src = make_context(types.first, types.second, false);
            if (!src) {
                TLOG_ERR("%s: failed to create the source context\n", __func__);
                success = false;
                break;
            }

            const uint64_t id = llama_state_seq_compat_id(src.get());
            llama_token token = 0;
            common_batch batch = common_batch_get_one(src.get(), &token, 1);
            if (llama_process(src.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                TLOG_ERR("%s: failed to decode a token\n", __func__);
                success = false;
                break;
            }

            std::vector<uint8_t> state;
            if (!get_seq_state(src.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE, state)) {
                if (state.empty()) {
                    continue; // no KV state to test
                }
                success = false;
                break;
            }

            auto matching = make_context(types.first, types.second, false);
            if (!matching || llama_state_seq_compat_id(src.get()) != id || llama_state_seq_compat_id(matching.get()) != id ||
                    !set_seq_state(matching.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE, state)) {
                TLOG_ERR("%s: failed to restore a matching rotation\n", __func__);
                success = false;
                break;
            }

            auto mismatched = make_context(types.first, types.second, true);
            if (!mismatched) {
                TLOG_ERR("%s: failed to create a mismatched rotation context\n", __func__);
                success = false;
                break;
            }
            // a model that does not use attention rotation accepts the mismatched restore
            const bool compatible = llama_state_seq_compat_id(mismatched.get()) == id;
            if (set_seq_state(mismatched.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE, state) != compatible) {
                TLOG_ERR("%s: state compatibility id disagrees with restore\n", __func__);
                success = false;
                break;
            }
            if (compatible) {
                TLOG_TRC("%s: state restored into rotation-disabled context, model does not use attention rotation\n", __func__);
            }
        }

        llama_model_set_attn_rot(mr.model, true); // the default, the cases that follow rely on it

        if (!success) {
            return case_result::fail();
        }

        return case_result::pass();
    }
};

// restore a sequence into a fragmented cache: the slots freed by the removed sequence are
// scattered between live cells of the other sequences, so the restore cannot claim one
// contiguous block
// the restored state must come back byte for byte, and the sequence must continue to behave
// exactly as the same sequence in a context where it was never removed
// ref: https://github.com/ggml-org/llama.cpp/issues/17527
struct case_state_restore_fragmented : ctx_test {
    const char * name() const override { return "frag"; }

    const char * description() const override {
        return "restore a sequence into a cache fragmented by the removal of another sequence";
    }

    std::string skip_reason(model_run & mr) const override {
        if (arch_reserves_single_seq(mr.model)) {
            return "the interleaved batch is a multi-seq graph";
        }

        return ctx_test::skip_reason(mr);
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        ctx_opts opts;
        opts.n_ctx      = 256;
        opts.n_seq_max  = 3;
        opts.kv_unified = 1;
        opts.n_batch    = 3*70;
        opts.n_ubatch   = 3*70; // the interleaved prompt is a single multi-seq batch

        // ctx removes and restores seq 1, ctx_keep keeps it untouched as the reference
        llama_context_ptr ctx      = mr.ctx(opts);
        llama_context_ptr ctx_keep = mr.ctx(opts);
        if (!ctx || !ctx_keep) {
            return case_result::fail();
        }

        const llama_pos n_tokens = (llama_pos) std::min<size_t>(70, mr.tokens.size());

        // interleave the 3 sequences: 01201230123... - seq 1 owns every third cell
        const auto decode_interleaved = [&](llama_context * cur) {
            common_batch batch(cur);
            for (llama_pos i = 0; i < n_tokens; i++) {
                for (llama_seq_id s = 0; s < 3; ++s) {
                    batch.add(mr.tokens[i], i, s, false);
                }
            }
            batch.set_output(batch.size() - 1, true);

            return llama_process(cur, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
        };

        if (!decode_interleaved(ctx.get()) || !decode_interleaved(ctx_keep.get())) {
            TLOG_ERR("%s: failed to decode the interleaved prompt\n", __func__);
            return case_result::fail();
        }

        TLOG_INF("%s: processed the prompt on seq 0, 1, 2 (%d tokens each)\n", __func__, n_tokens);

        std::vector<uint8_t> state_before;
        if (!get_seq_state(ctx.get(), 1, LLAMA_STATE_SEQ_FLAGS_NONE, state_before)) {
            return case_result::fail();
        }

        // clearing seq 1 leaves holes where its cells were - no contiguous block large enough
        // for the seq 1 state is left in the cache
        llama_memory_seq_rm(llama_get_memory(ctx.get()), 1, -1, -1);

        if (!set_seq_state(ctx.get(), 1, LLAMA_STATE_SEQ_FLAGS_NONE, state_before)) {
            TLOG_ERR("%s: failed to restore the seq state into a fragmented cache\n", __func__);
            return case_result::fail();
        }

        TLOG_INF("%s: restored seq 1 into a fragmented cache, %zu bytes\n", __func__, state_before.size());

        // the restore has to be lossless - the cells the sequence ends up in are irrelevant, its
        //   state has to come back exactly as it was saved
        std::vector<uint8_t> state_after;
        if (!get_seq_state(ctx.get(), 1, LLAMA_STATE_SEQ_FLAGS_NONE, state_after)) {
            return case_result::fail();
        }

        CTX_REQUIRE(blobs_equal(state_before, state_after), "restoring into a fragmented cache changed the state of seq 1");

        // the restored sequence must continue exactly as the untouched one - decode the same token
        //   on seq 1 in both contexts and compare the logits they produce
        const llama_token token = gen_token(n_vocab, 1, n_tokens);

        if (!decode_one(ctx.get(), token, n_tokens, 1) || !decode_one(ctx_keep.get(), token, n_tokens, 1)) {
            TLOG_ERR("%s: failed to decode with the restored state\n", __func__);
            return case_result::fail();
        }

        const float * logits      = llama_get_logits(ctx.get());
        const float * logits_keep = llama_get_logits(ctx_keep.get());
        if (!logits || !logits_keep) {
            TLOG_ERR("%s: missing logits after the restore\n", __func__);
            return case_result::fail();
        }

        const logits_diff diff = compare_logits(logits, logits_keep, n_vocab);

        CTX_REQUIRE(diff.nmse() <= NMSE_THRESHOLD,
                "the logits of the restored seq 1 differ from the reference: nmse " + std::to_string(diff.nmse()));

        TLOG_INF("%s: restored seq 1 continued identically to the reference, nmse %g\n", __func__, diff.nmse());

        return case_result::pass();
    }
};

//
// no_alloc
//

// - load a second instance of the model with no_alloc, so the tensor data stays on disk
// - create a context from it, which reserves the compute graphs over the dummy buffers
// - the memory use must still be reported, and nothing real may be allocated for the memory
struct case_noalloc : ctx_test {
    const char * name() const override { return "noalloc"; }

    const char * description() const override {
        return "with no_alloc the memory use is simulated: non-zero breakdown, null buffer bases";
    }

    case_result run(model_run & mr) const override {
        const std::string & path = mr.params.model.path;
        CTX_REQUIRE(!path.empty(), "the model path is not known");

        llama_model_params mparams = llama_model_default_params();
        mparams.no_alloc  = true;
        mparams.load_mode = LLAMA_LOAD_MODE_NONE;

        llama_model_ptr model(llama_model_load_from_file(path.c_str(), mparams));
        CTX_REQUIRE(model, "failed to load the model with no_alloc");

        auto ctx = init_ctx(model.get(), common_context_params_to_llama(mr.params), 0);
        CTX_REQUIRE(ctx, "failed to create the context with no_alloc");

        size_t n_ctx_mem = 0;
        for (const auto & [_, data] : llama_get_memory_breakdown(ctx.get())) {
            n_ctx_mem += data.context;
        }

        // models without a memory module (BERT, diffusion) have a null memory
        if (llama_get_memory(ctx.get()) != nullptr) {
            CTX_REQUIRE(n_ctx_mem > 0, "the simulated memory breakdown is zero");
        } else {
            CTX_REQUIRE(n_ctx_mem == 0, "a model without memory reported context memory");
        }

        for (ggml_backend_buffer_t buf : llama_memory_get_buffers(llama_get_memory(ctx.get()))) {
            CTX_REQUIRE(ggml_backend_buffer_get_base(buf) == nullptr, "a memory buffer was really allocated");
        }

        return case_result::pass();
    }
};

struct case_comp_padding : ctx_test {
    const char * name() const override { return "comp_padding"; }

    const char * description() const override {
        return "fixed-sized DeepSeek batches reuse the compressed-cache graph";
    }

    std::string skip_reason(model_run & mr) const override {
        char arch_name[64] = {};
        llama_model_meta_val_str(mr.model, "general.architecture", arch_name, sizeof(arch_name));
        const llm_arch arch = llama_arch_from_string(arch_name);
        return arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41 ? "" : "requires DeepSeek V4 or V4.1";
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        for (const uint32_t n_seq : { 1u, 2u }) {
            ctx_opts opts;
            opts.n_ctx      = 256*n_seq;
            opts.n_batch    = 64;
            // Reserve the DSV4.1 small-batch attention graph when n_seq == 1.
            opts.n_ubatch   = 32;
            opts.n_seq_max  = n_seq;
            opts.kv_unified = n_seq == 1;

            for (const uint32_t n_tokens : { 3u, 5u, 6u, 7u }) {
                auto ctx = mr.ctx(opts);
                CTX_REQUIRE(ctx, "failed to create the context");
                std::vector<llama_pos> pos(n_seq);
                for (uint32_t s = 0; s < n_seq; ++s) {
                    pos[s] = 32 + s;
                    CTX_REQUIRE(decode_gen(ctx.get(), n_vocab, s, 0, pos[s]), "prefill failed");
                }

                // Stay inside the same attention-cache size while crossing compressor boundaries.
                for (int step = 0; step < 3; ++step) {
                    common_batch batch(ctx.get());
                    // Equal lengths keep multiple sequences in one ubatch.
                    for (uint32_t s = 0; s < n_seq; ++s) {
                        for (uint32_t i = 0; i < n_tokens; ++i, ++pos[s]) {
                            batch.add(gen_token(n_vocab, s, pos[s]), pos[s], s, true);
                        }
                    }
                    const int32_t n_reused = llama_perf_context(ctx.get()).n_reused;
                    CTX_REQUIRE(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "decode failed");
                    if (step > 0) {
                        CTX_REQUIRE(llama_perf_context(ctx.get()).n_reused == n_reused + 1,
                                "compressed-cache graph was rebuilt for " + std::to_string(n_tokens) + " tokens and " + std::to_string(n_seq) + " sequences");
                    }
                }
            }
        }

        return case_result::pass();
    }
};

// a ubatch does not compute all window rows of the layers after the last KV source
// the later ubatches of the same batch must not read these rows
struct case_skipped_rows : ctx_test {
    const char * name() const override { return "skipped_rows"; }

    const char * description() const override {
        return "a short last ubatch does not read the DeepSeek V4.1 window rows that were not computed";
    }

    bool uses_fill() const override { return true; }

    std::string skip_reason(model_run & mr) const override {
        char arch_name[64] = {};
        llama_model_meta_val_str(mr.model, "general.architecture", arch_name, sizeof(arch_name));
        return llama_arch_from_string(arch_name) == LLM_ARCH_DEEPSEEK41 ? "" : "requires DeepSeek V4.1";
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        // up to 32 tokens use the small-batch attention graph
        for (const llama_pos n_last : { 2, 16, 32 }) {
            llama_tokens tokens;
            for (llama_pos pos = 0; pos < 64 + n_last; ++pos) {
                tokens.push_back(gen_token(n_vocab, 0, pos));
            }

            // the reference computes the batch in a single ubatch
            std::vector<float> logits_ref;
            std::vector<float> logits;

            for (const uint32_t n_ubatch : { 128u, 64u }) {
                ctx_opts opts;
                opts.n_ctx     = 256;
                opts.n_batch   = 128;
                opts.n_ubatch  = n_ubatch;
                opts.n_seq_max = 1;

                auto ctx = mr.ctx(opts);
                CTX_REQUIRE(ctx, "failed to create the context");
                CTX_REQUIRE(decode_tokens(ctx.get(), tokens), "decode failed");
                CTX_REQUIRE(get_current_logits(ctx.get(), n_ubatch == 128 ? logits_ref : logits), "missing logits");
            }

            const logits_diff diff = compare_logits(logits_ref.data(), logits.data(), logits.size());

            TLOG_INF("%s: last ubatch of %d tokens, nmse %g\n", __func__, n_last, diff.nmse());

            CTX_REQUIRE(diff.nmse() <= NMSE_THRESHOLD,
                    "a last ubatch of " + std::to_string(n_last) + " tokens changed the logits: nmse " + std::to_string(diff.nmse()));
        }

        return case_result::pass();
    }
};

// a state read into a fresh sequence refills the per-device mirrors of the shared compressed KV with the rows it
// wrote, not whole tensors: the first decode of a restored conversation pays for its own depth, never the context's.
// Sets LLAMA_DSV4_MIRROR_ALL, so run it on its own.
struct case_mirror_refill : ctx_test {
    const char * name() const override { return "mirror_refill"; }

    const char * description() const override {
        return "DeepSeek V4.1 mirrors refill only the rows a state read wrote and decode the same logits";
    }

    std::string skip_reason(model_run & mr) const override {
        char arch_name[64] = {};
        llama_model_meta_val_str(mr.model, "general.architecture", arch_name, sizeof(arch_name));
        return llama_arch_from_string(arch_name) == LLM_ARCH_DEEPSEEK41 ? "" : "requires DeepSeek V4.1";
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        struct env_scope {
            std::string prev;
            bool        had;
            env_scope() {
                const char * v = getenv("LLAMA_DSV4_MIRROR_ALL");
                had  = v != nullptr;
                prev = had ? v : "";
                setenv("LLAMA_DSV4_MIRROR_ALL", "1", 1);
            }
            ~env_scope() {
                if (had) {
                    setenv("LLAMA_DSV4_MIRROR_ALL", prev.c_str(), 1);
                } else {
                    unsetenv("LLAMA_DSV4_MIRROR_ALL");
                }
            }
        } env;

        // bytes refilled for a restore of n_past tokens, for two context sizes
        std::map<std::pair<uint32_t, llama_pos>, size_t> refilled;

        for (const uint32_t n_ctx_seq : { 1024u, 16384u }) {
            for (const llama_pos n_past : { 40, 200 }) {
                ctx_opts opts;
                opts.n_ctx     = 2*n_ctx_seq;
                opts.n_batch   = 256;
                opts.n_ubatch  = 256;
                opts.n_seq_max = 2;

                auto ctx = mr.ctx(opts);
                CTX_REQUIRE(ctx, "failed to create the context");
                llama_memory_t mem = llama_get_memory(ctx.get());

                CTX_REQUIRE(decode_gen(ctx.get(), n_vocab, 0, 0, n_past), "prefill failed");

                std::vector<uint8_t> state;
                CTX_REQUIRE(get_seq_state(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE, state), "state save failed");

                const size_t before = llama_test_dsv4_mirror_refill_bytes(mem);
                CTX_REQUIRE(set_seq_state(ctx.get(), 1, LLAMA_STATE_SEQ_FLAGS_NONE, state), "state restore failed");

                // the same next tokens on the original and the restored sequence, the restored one reads its mirrors
                std::vector<float> logits[2];
                double ms[2] = {};
                for (const llama_seq_id s : { 1, 0 }) {
                    const int64_t t0 = ggml_time_us();
                    for (llama_pos p = n_past; p < n_past + 4; ++p) {
                        CTX_REQUIRE(decode_one(ctx.get(), gen_token(n_vocab, 0, p), p, s), "decode failed");
                        std::vector<float> l;
                        CTX_REQUIRE(get_current_logits(ctx.get(), l), "missing logits");
                        logits[s].insert(logits[s].end(), l.begin(), l.end());
                    }
                    ms[s] = (ggml_time_us() - t0)/1000.0;
                }

                const size_t bytes = llama_test_dsv4_mirror_refill_bytes(mem) - before;
                refilled[std::make_pair(n_ctx_seq, n_past)] = bytes;

                const logits_diff diff = compare_logits(logits[0].data(), logits[1].data(), logits[0].size());
                TLOG_INF("%s: %u cells per seq, %d restored: mirrors refilled %zu bytes, 4 decodes %.2f ms restored vs %.2f ms "
                        "resident, max diff %g\n", __func__, n_ctx_seq, n_past, bytes, ms[1], ms[0], (double) diff.diff_max);

                CTX_REQUIRE(bytes > 0, "the restore refilled no mirror rows: the model has no mirrors");
                CTX_REQUIRE(diff.n_nan == 0 && diff.nmse() <= NMSE_THRESHOLD,
                        "the restored sequence decodes other logits than the original: nmse " + std::to_string(diff.nmse()));
            }
        }

        // the refill follows the restored depth, the context size does not enter it
        const auto at = [&](uint32_t n_ctx_seq, llama_pos n_past) { return refilled[std::make_pair(n_ctx_seq, n_past)]; };
        for (const llama_pos n_past : { 40, 200 }) {
            CTX_REQUIRE(at(1024, n_past) == at(16384, n_past),
                    "the refill of " + std::to_string(n_past) + " tokens grew with the context: " +
                    std::to_string(at(1024, n_past)) + " -> " + std::to_string(at(16384, n_past)) + " bytes");
        }
        CTX_REQUIRE(at(1024, 40) < at(1024, 200), "a deeper restore did not refill more rows");

        return case_result::pass();
    }
};

// decoders on non-consecutive sequence ids (a finished conversation left a hole) share one ubatch: the graph is
// reused every step, the logits are those of the per-run split, and the resident idle sequence is left untouched.
// Sets LLAMA_DSV4_GAP_SPLIT, so run it on its own.
struct case_seq_gap : ctx_test {
    const char * name() const override { return "seq_gap"; }

    const char * description() const override {
        return "DeepSeek V4.1 decoders on sequence ids with a hole run as one ubatch with the split's logits";
    }

    std::string skip_reason(model_run & mr) const override {
        char arch_name[64] = {};
        llama_model_meta_val_str(mr.model, "general.architecture", arch_name, sizeof(arch_name));
        return llama_arch_from_string(arch_name) == LLM_ARCH_DEEPSEEK41 ? "" : "requires DeepSeek V4.1";
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        // running ids; the others are resident and idle. A single output row in a ubatch takes the CPU's
        // vector kernel for the head, so the split is compared with at least two output rows per sequence
        const std::vector<std::vector<llama_seq_id>> layouts = { { 0, 2, 3 }, { 0, 3 }, { 1, 3 } };

        for (const auto & run_ids : layouts) {
            for (const bool all_out : { true, false }) {
                std::vector<float> logits[2];
                int32_t reused[2] = {};
                for (int arm = 0; arm < 2; ++arm) {
                    struct env_scope {
                        explicit env_scope(const char * v) { setenv("LLAMA_DSV4_GAP_SPLIT", v, 1); }
                        ~env_scope() { unsetenv("LLAMA_DSV4_GAP_SPLIT"); }
                    } env(arm == 0 ? "0" : "16");

                    ctx_opts opts;
                    opts.n_ctx     = 4*512;
                    opts.n_batch   = 128;
                    opts.n_ubatch  = 32;
                    opts.n_seq_max = 4;

                    auto ctx = mr.ctx(opts);
                    CTX_REQUIRE(ctx, "failed to create the context");

                    std::vector<llama_pos> pos(4);
                    for (llama_seq_id s = 0; s < 4; ++s) {
                        pos[s] = 70 + 13*s;
                        CTX_REQUIRE(decode_gen(ctx.get(), n_vocab, s, 0, pos[s]), "prefill failed");
                    }

                    // verify-like steps of 3 rows per sequence, across compressor block boundaries
                    for (int step = 0; step < 6; ++step) {
                        common_batch batch(ctx.get());
                        for (const llama_seq_id s : run_ids) {
                            for (int i = 0; i < 3; ++i, ++pos[s]) {
                                batch.add(gen_token(n_vocab, s, pos[s]), pos[s], s, all_out || i > 0);
                            }
                        }
                        const int32_t n_reused = llama_perf_context(ctx.get()).n_reused;
                        CTX_REQUIRE(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "decode failed");
                        if (step > 0) {
                            reused[arm] += llama_perf_context(ctx.get()).n_reused - n_reused;
                        }
                        for (int32_t j = 0; j < (int32_t) run_ids.size()*3; ++j) {
                            if (!all_out && j % 3 == 0) {
                                continue;
                            }
                            const float * l = llama_get_logits_ith(ctx.get(), j);
                            CTX_REQUIRE(l != nullptr, "missing logits");
                            logits[arm].insert(logits[arm].end(), l, l + n_vocab);
                        }
                    }

                    // every idle sequence continues from its untouched state
                    for (llama_seq_id s = 0; s < 4; ++s) {
                        if (std::find(run_ids.begin(), run_ids.end(), s) != run_ids.end()) {
                            continue;
                        }
                        CTX_REQUIRE(decode_one(ctx.get(), gen_token(n_vocab, s, pos[s]), pos[s], s), "idle decode failed");
                        std::vector<float> l;
                        CTX_REQUIRE(get_current_logits(ctx.get(), l), "missing idle logits");
                        logits[arm].insert(logits[arm].end(), l.begin(), l.end());
                    }
                }

                std::string ids;
                for (const llama_seq_id s : run_ids) {
                    ids += std::to_string(s) + " ";
                }
                const logits_diff diff = compare_logits(logits[0].data(), logits[1].data(), logits[0].size());
                TLOG_INF("%s: running ids %s%s: graphs reused %d split, %d gap; max diff %g\n", __func__, ids.c_str(),
                        all_out ? "all rows out" : "rows 1, 2 out", reused[0], reused[1], diff.diff_max);

                CTX_REQUIRE(logits[0].size() == logits[1].size(), "different logit counts");
                CTX_REQUIRE(diff.diff_max == 0.0, "the gap ubatch changed the logits: max diff " + std::to_string(diff.diff_max) +
                        " for running ids " + ids);
                CTX_REQUIRE(reused[1] == 5, "the gap ubatch graph was rebuilt: reused " + std::to_string(reused[1]) +
                        " of 5 steps for running ids " + ids);
            }
        }

        return case_result::pass();
    }
};

// a drafter round: per-sequence injects without outputs, then one sampled decode of every sequence. Kept graphs
// (LLAMA_GRAPH_WIDTH_CACHE) are keyed by their sequences, and a graph without outputs leaves the bound samplers
// alone, so after the first round every call reuses its graph; the samples match a run without reuse.
// Sets LLAMA_GRAPH_WIDTH_CACHE and LLAMA_GRAPH_REUSE_DISABLE, so run it on its own.
struct case_keep_per_seq : ctx_test {
    const char * name() const override { return "keep_per_seq"; }

    const char * description() const override {
        return "per-sequence decodes beside a sampled decode reuse their kept graphs, same samples";
    }

    // the environment is process-wide and models run in parallel: one architecture runs it, as attn_chunk
    std::string skip_reason(model_run & mr) const override {
        char arch_name[64] = {};
        llama_model_meta_val_str(mr.model, "general.architecture", arch_name, sizeof(arch_name));
        return llama_arch_from_string(arch_name) == LLM_ARCH_DEEPSEEK41 ? "" : "requires DeepSeek V4.1 (sets process environment)";
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));
        if (arch_reserves_single_seq(mr.model)) {
            return case_result::skip("the graph reserve takes one sequence");
        }
        const int n_seq = 3;
        const int n_rounds = 6;

        std::vector<float> out[2];
        int32_t reused[2] = {};
        for (int arm = 0; arm < 2; ++arm) {
            struct env_scope {
                const char * name;
                env_scope(const char * n, const char * v) : name(n) { setenv(n, v, 1); }
                ~env_scope() { unsetenv(name); }
            } keep("LLAMA_GRAPH_WIDTH_CACHE", "8"), off("LLAMA_GRAPH_REUSE_DISABLE", arm == 0 ? "1" : "0");

            ctx_opts opts;
            opts.n_ctx     = 4*256;
            opts.n_batch   = 64;
            opts.n_ubatch  = 32;
            opts.n_seq_max = 4;

            auto ctx = mr.ctx(opts);
            CTX_REQUIRE(ctx, "failed to create the context");
            if (llama_get_memory(ctx.get()) == nullptr) {
                return case_result::skip("no memory");
            }

            std::vector<llama_pos> pos(n_seq);
            for (llama_seq_id s = 0; s < n_seq; ++s) {
                pos[s] = 40;
                CTX_REQUIRE(decode_gen(ctx.get(), n_vocab, s, 0, pos[s]), "prefill failed");
            }

            // a model whose graph inputs never allow reuse (e.g. some MoE routing inputs) has nothing to keep
            {
                int32_t n_same = 0;
                for (int i = 0; i < 3; ++i, ++pos[0]) {
                    const int32_t n_reused = llama_perf_context(ctx.get()).n_reused;
                    CTX_REQUIRE(decode_one(ctx.get(), gen_token(n_vocab, 0, pos[0]), pos[0], 0), "probe failed");
                    n_same += llama_perf_context(ctx.get()).n_reused - n_reused;
                }
                if (arm == 1 && n_same == 0) {
                    return case_result::skip("the model rebuilds the same single-token graph");
                }
            }

            std::vector<llama_sampler_ptr> chains;
            for (llama_seq_id s = 0; s < n_seq; ++s) {
                chains.emplace_back(llama_sampler_chain_init(llama_sampler_chain_default_params()));
                llama_sampler_chain_add(chains.back().get(), llama_sampler_init_top_k(16));
                llama_sampler_chain_add(chains.back().get(), llama_sampler_init_dist(1234 + s));
                if (!llama_set_sampler(ctx.get(), s, chains.back().get())) {
                    return case_result::skip("backend sampling is not available");
                }
            }

            for (int r = 0; r < n_rounds; ++r) {
                const int32_t n_reused = llama_perf_context(ctx.get()).n_reused;
                for (llama_seq_id s = 0; s < n_seq; ++s) {
                    common_batch batch(ctx.get());
                    for (int i = 0; i < 2; ++i, ++pos[s]) {
                        batch.add(gen_token(n_vocab, s, pos[s]), pos[s], s, false);
                    }
                    CTX_REQUIRE(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "inject failed");
                }
                common_batch batch(ctx.get());
                for (llama_seq_id s = 0; s < n_seq; ++s) {
                    batch.add(gen_token(n_vocab, s, pos[s]), pos[s], s, true);
                    ++pos[s];
                }
                CTX_REQUIRE(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "draft failed");
                for (int32_t i = 0; i < n_seq; ++i) {
                    const llama_token tok = llama_get_sampled_token_ith(ctx.get(), i);
                    const float *     p   = llama_get_sampled_probs_ith(ctx.get(), i);
                    const uint32_t    n   = llama_get_sampled_probs_count_ith(ctx.get(), i);
                    CTX_REQUIRE(tok != LLAMA_TOKEN_NULL && p != nullptr && n > 0, "missing samples");
                    out[arm].push_back((float) tok);
                    out[arm].insert(out[arm].end(), p, p + n);
                }
                if (r > 0) {
                    reused[arm] += llama_perf_context(ctx.get()).n_reused - n_reused;
                }
            }
        }

        TLOG_INF("%s: graphs reused in rounds 2-%d: %d without reuse, %d kept (of %d calls)\n", __func__, n_rounds,
                reused[0], reused[1], (n_rounds - 1)*(n_seq + 1));
        CTX_REQUIRE(out[0].size() == out[1].size() && std::memcmp(out[0].data(), out[1].data(), out[0].size()*sizeof(float)) == 0,
                "kept graphs changed the samples");
        CTX_REQUIRE(reused[1] == (n_rounds - 1)*(n_seq + 1),
                "kept graphs were rebuilt: " + std::to_string(reused[1]) + " of " + std::to_string((n_rounds - 1)*(n_seq + 1)) + " reused");

        return case_result::pass();
    }
};

// LLAMA_ENGRAM_AHEAD: the next chunk's Engram rows get readahead advice while this chunk runs, as the server hints
// them. Advice only, so the logits of a chunked prefill are those without it. Sets the variable, so run it on its own.
struct case_engram_ahead : ctx_test {
    const char * name() const override { return "engram_ahead"; }

    const char * description() const override {
        return "hinting the next chunk's Engram rows leaves the logits unchanged";
    }

    std::string skip_reason(model_run & mr) const override {
        char arch_name[64] = {};
        llama_model_meta_val_str(mr.model, "general.architecture", arch_name, sizeof(arch_name));
        return llama_arch_from_string(arch_name) == LLM_ARCH_DEEPSEEK41 ? "" : "requires DeepSeek V4.1 (sets process environment)";
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));
        const int n_chunk = 32;
        const int n_prompt = 4*n_chunk;
        const int n_gen = 4;

        std::vector<llama_token> prompt(n_prompt);
        for (int p = 0; p < n_prompt; ++p) {
            prompt[p] = gen_token(n_vocab, 0, p);
        }

        std::vector<float> out[2];
        for (int arm = 0; arm < 2; ++arm) {
            struct env_scope {
                const char * name;
                env_scope(const char * n, const char * v) : name(n) { setenv(n, v, 1); }
                ~env_scope() { unsetenv(name); }
            } ahead("LLAMA_ENGRAM_AHEAD", arm == 0 ? "0" : "1");

            ctx_opts opts;
            opts.n_ctx    = 512;
            opts.n_batch  = n_chunk;
            opts.n_ubatch = n_chunk;

            auto ctx = mr.ctx(opts);
            CTX_REQUIRE(ctx, "failed to create the context");
            const int n_out = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

            for (int p0 = 0; p0 < n_prompt; p0 += n_chunk) {
                common_batch batch(ctx.get());
                for (int p = p0; p < p0 + n_chunk; ++p) {
                    batch.add(prompt[p], p, 0, p == p0 + n_chunk - 1);
                }
                // as the server: the next chunk with 16 predecessors, while this one is decoded
                const int p_next = p0 + n_chunk;
                if (p_next < n_prompt) {
                    const int p_lead = std::max(0, p_next - 16);
                    llama_ple_hint(ctx.get(), 0, p_lead, prompt.data() + p_lead, n_prompt - p_lead, p_next - p_lead);
                }
                CTX_REQUIRE(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "prefill failed");
                const float * lg = llama_get_logits_ith(ctx.get(), -1);
                CTX_REQUIRE(lg != nullptr, "missing logits");
                out[arm].insert(out[arm].end(), lg, lg + n_out);
            }
            for (int i = 0; i < n_gen; ++i) {
                const llama_pos p = n_prompt + i;
                CTX_REQUIRE(decode_one(ctx.get(), gen_token(n_vocab, 0, p), p, 0), "decode failed");
                const float * lg = llama_get_logits_ith(ctx.get(), -1);
                CTX_REQUIRE(lg != nullptr, "missing logits");
                out[arm].insert(out[arm].end(), lg, lg + n_out);
            }
        }

        CTX_REQUIRE(out[0].size() == out[1].size() && std::memcmp(out[0].data(), out[1].data(), out[0].size()*sizeof(float)) == 0,
                "the Engram hint changed the logits");
        TLOG_INF("%s: %zu logits identical with and without the hint\n", __func__, out[0].size());

        return case_result::pass();
    }
};

// LLAMA_DSV4_ATTN_CHUNK splits the indexer and the dense compressed attention into query-row chunks: every row's
// logits stay those of the whole ubatch and the compute buffer shrinks. Sets the variable, so run it on its own.
struct case_attn_chunk : ctx_test {
    const char * name() const override { return "attn_chunk"; }

    const char * description() const override {
        return "chunked DeepSeek V4.1 compressed attention: same logits, smaller compute buffer";
    }

    std::string skip_reason(model_run & mr) const override {
        char arch_name[64] = {};
        llama_model_meta_val_str(mr.model, "general.architecture", arch_name, sizeof(arch_name));
        return llama_arch_from_string(arch_name) == LLM_ARCH_DEEPSEEK41 ? "" : "requires DeepSeek V4.1";
    }

    static size_t compute_bytes(const llama_context * ctx) {
        size_t n = 0;
        for (const auto & row : common_memory_breakdown_rows(ctx)) {
            n += row.compute;
        }
        return n;
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));
        const char * dump = getenv("LLAMA_TEST_ATTN_CHUNK_DUMP"); // the unchunked logits, to compare builds

        // checked after both runs, so a dump has both
        std::string fail;
        for (const uint32_t n_seq : { 1u, 2u }) {
            const llama_pos n_pos = 1200;

            std::vector<float> logits[2];
            size_t compute[2] = {};
            for (int i = 0; i < 2; ++i) {
                struct env_scope {
                    explicit env_scope(const char * v) { setenv("LLAMA_DSV4_ATTN_CHUNK", v, 1); }
                    ~env_scope() { unsetenv("LLAMA_DSV4_ATTN_CHUNK"); }
                } env(i == 0 ? "0" : "64");

                ctx_opts opts;
                opts.n_ctx     = 4096;
                opts.n_batch   = 4096;
                opts.n_ubatch  = 512;
                opts.n_seq_max = 2;

                auto ctx = mr.ctx(opts);
                CTX_REQUIRE(ctx, "failed to create the context");
                compute[i] = compute_bytes(ctx.get());

                // equal lengths: the sequences share each ubatch as streams
                common_batch batch(ctx.get());
                for (llama_seq_id s = 0; s < (llama_seq_id) n_seq; ++s) {
                    for (llama_pos pos = 0; pos < n_pos; ++pos) {
                        batch.add(gen_token(n_vocab, s, pos), pos, s, true);
                    }
                }
                CTX_REQUIRE(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "decode failed");

                for (int32_t j = 0; j < (int32_t) (n_seq*n_pos); ++j) {
                    const float * l = llama_get_logits_ith(ctx.get(), j);
                    CTX_REQUIRE(l != nullptr, "missing logits");
                    logits[i].insert(logits[i].end(), l, l + n_vocab);
                }
            }

            if (dump) {
                const std::string path = std::string(dump) + "-" + std::to_string(n_seq);
                std::ofstream f(path, std::ios::binary);
                f.write((const char *) logits[0].data(), logits[0].size()*sizeof(float));
                CTX_REQUIRE(f.good(), "failed to write " + path);
            }

            const logits_diff diff = compare_logits(logits[0].data(), logits[1].data(), logits[0].size());
            TLOG_INF("%s: %u sequences: compute %.2f MiB whole, %.2f MiB chunked, nmse %g, max diff %g\n", __func__, n_seq,
                    compute[0]/1048576.0, compute[1]/1048576.0, diff.nmse(), diff.diff_max);

            if (fail.empty() && diff.nmse() > NMSE_THRESHOLD) {
                fail = "chunking changed the logits: nmse " + std::to_string(diff.nmse());
            }
            if (fail.empty() && compute[1] >= compute[0]) {
                fail = "chunking did not shrink the compute buffer";
            }
        }
        CTX_REQUIRE(fail.empty(), fail);

        return case_result::pass();
    }
};

// LLAMA_DSV4_IDX_CAND_ONLY=1: byte-equal logits below and past the depth where candidates leave blocks out, over
// streams, a short stream (-inf picks), gap ubatches, chunks and the index shard. Needs 256 candidate rows and top-k
// 64 (see tests/CMakeLists.txt). Sets the variables, so run it on its own.
struct case_idx_cand_only : ctx_test {
    const char * name() const override { return "idx_cand_only"; }

    const char * description() const override {
        return "DeepSeek V4.1 candidate-only indexer scores: byte-equal logits, fewer scored rows";
    }

    std::string skip_reason(model_run & mr) const override {
        char arch_name[64] = {};
        llama_model_meta_val_str(mr.model, "general.architecture", arch_name, sizeof(arch_name));
        return llama_arch_from_string(arch_name) == LLM_ARCH_DEEPSEEK41 ? "" : "requires DeepSeek V4.1";
    }

    struct env_scope {
        const char * name;
        env_scope(const char * name, const char * v) : name(name) { if (v) { setenv(name, v, 1); } else { unsetenv(name); } }
        ~env_scope() { unsetenv(name); }
    };

    struct counts {
        int64_t full = 0; // indexer nodes over every compressed row
        int64_t cand = 0; // indexer nodes over the candidate rows
    };
    using layer_counts = std::map<std::string, counts>; // by node name, one per layer

    // counts evaluated indexer nodes per layer; asks for no data, so the splits stay as without a callback
    static bool count_scores(ggml_tensor * t, bool ask, void * user_data) {
        if (ask && t->op == GGML_OP_LIGHTNING_INDEXER) {
            counts & c = (*(layer_counts *) user_data)[t->name];
            ++(t->src[4] ? c.cand : c.full);
        }
        return !ask;
    }

    struct shape {
        const char * label;
        uint32_t     n_seq_max;
        uint32_t     n_ubatch;
        const char * gap_split;
        const char * attn_chunk;
        const char * shard;
        bool         short_seq; // the second sequence sees fewer rows than top-k: its picks include -inf rows
    };

    // prefill each sequence in ubatches (the first ones below the threshold), then verify-like steps of 3 rows
    static bool run_shape(model_run & mr, const shape & sh, bool on, bool count, std::vector<float> & logits, layer_counts & n) {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));
        env_scope e_on("LLAMA_DSV4_IDX_CAND_ONLY", on ? "1" : "0");
        env_scope e_gap("LLAMA_DSV4_GAP_SPLIT", sh.gap_split);
        env_scope e_chunk("LLAMA_DSV4_ATTN_CHUNK", sh.attn_chunk);
        env_scope e_shard("LLAMA_DSV4_INDEX_TP_SHARD", sh.shard);

        common_params p = mr.params;
        p.cb_eval           = count ? count_scores : nullptr;
        p.cb_eval_user_data = count ? &n : nullptr;

        ctx_opts opts;
        opts.n_ctx     = 1024*sh.n_seq_max;
        opts.n_batch   = 4096;
        opts.n_ubatch  = sh.n_ubatch;
        opts.n_seq_max = sh.n_seq_max;
        opts.fill      = mr.fill;

        auto ctx = make_ctx(mr.model, p, opts);
        if (!ctx) {
            return false;
        }

        const auto collect = [&](int32_t n_out) {
            for (int32_t j = 0; j < n_out; ++j) {
                const float * l = llama_get_logits_ith(ctx.get(), j);
                if (!l) {
                    return false;
                }
                logits.insert(logits.end(), l, l + n_vocab);
            }
            return true;
        };

        std::vector<llama_pos> pos(sh.n_seq_max);
        {
            common_batch batch(ctx.get());
            for (llama_seq_id s = 0; s < (llama_seq_id) sh.n_seq_max; ++s) {
                for (; pos[s] < (sh.short_seq && s == 1 ? 20 : 600 + 40*s); ++pos[s]) {
                    batch.add(gen_token(n_vocab, s, pos[s]), pos[s], s, true);
                }
            }
            if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0 || !collect(batch.size())) {
                return false;
            }
        }

        // with a gap split the middle sequence idles: the running ids have a hole
        std::vector<llama_seq_id> run_ids;
        for (llama_seq_id s = 0; s < (llama_seq_id) sh.n_seq_max; ++s) {
            if (!(sh.gap_split && sh.n_seq_max > 2 && s == 1)) {
                run_ids.push_back(s);
            }
        }
        for (int step = 0; step < 4; ++step) {
            common_batch batch(ctx.get());
            for (const llama_seq_id s : run_ids) {
                for (int i = 0; i < 3; ++i, ++pos[s]) {
                    batch.add(gen_token(n_vocab, s, pos[s]), pos[s], s, true);
                }
            }
            if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0 || !collect(batch.size())) {
                return false;
            }
        }
        return true;
    }

    case_result run(model_run & mr) const override {
        const shape shapes[] = {
            { "one stream",    1,  64, nullptr, nullptr, nullptr, false },
            { "two streams",   2,  64, nullptr, nullptr, nullptr, false },
            { "short stream",  2,  64, nullptr, nullptr, nullptr, true  },
            { "gap ubatches",  4, 128, "16",    nullptr, nullptr, false },
            { "query chunks",  2, 128, nullptr, "16",    nullptr, false },
            { "index shard",   2, 128, nullptr, "16",    "8",     false },
        };
        // -inf picks equal only where top-k keeps the lowest column of a tie: the CPU (also behind RPC), not the short
        // rows of CUDA's bitonic route
        bool gpu = false;
        for (const char * reg : { "CUDA", "ROCm", "MUSA" }) {
            gpu |= mr.params.n_gpu_layers != 0 && ggml_backend_reg_by_name(reg) != nullptr;
        }
        for (const auto & sh : shapes) {
            if (sh.short_seq && gpu) {
                TLOG_INF("%s: %s: skipped on a GPU\n", __func__, sh.label);
                continue;
            }
            std::vector<float> logits[4];
            layer_counts n[4];
            for (int arm = 0; arm < 4; ++arm) {
                CTX_REQUIRE(run_shape(mr, sh, arm & 1, arm & 2, logits[arm], n[arm]), std::string("decode failed: ") + sh.label);
            }
            // a consumer layer scores the candidate rows past the threshold and every row below it
            int64_t n_cand_off = 0;
            int n_cand_layers  = 0;
            int n_both_layers  = 0;
            std::string per_layer;
            for (const auto & [name, c] : n[3]) {
                const counts off = n[2].count(name) ? n[2].at(name) : counts();
                n_cand_off    += off.cand;
                n_cand_layers += c.cand > 0;
                n_both_layers += c.cand > 0 && c.full > 0 && c.full + c.cand == off.full;
                per_layer += " " + name + " " + std::to_string(off.full) + "/" + std::to_string(c.full) + "+" + std::to_string(c.cand);
            }
            TLOG_INF("%s: %s: %zu logits, indexer nodes off/on full+cand:%s\n", __func__, sh.label, logits[0].size(),
                    per_layer.c_str());
            int bad_arm = 0;
            for (int arm = 1; arm < 4; ++arm) {
                CTX_REQUIRE(logits[arm].size() == logits[0].size(), std::string("different logit counts: ") + sh.label);
                if (std::memcmp(logits[arm].data(), logits[0].data(), logits[0].size()*sizeof(float)) != 0) {
                    const logits_diff diff = compare_logits(logits[0].data(), logits[arm].data(), logits[0].size());
                    TLOG_ERR("%s: %s, arm %d (cand-only %d, counted %d): max diff %g, nmse %g\n", __func__, sh.label, arm,
                            arm & 1, (arm & 2) != 0, diff.diff_max, diff.nmse());
                    bad_arm = bad_arm ? bad_arm : arm;
                }
            }
            CTX_REQUIRE(bad_arm == 0, std::string("candidate-only scores changed the logits: ") + sh.label + ", arm " + std::to_string(bad_arm));
            CTX_REQUIRE(n_cand_off == 0, std::string("candidate scores with the flag off: ") + sh.label);
            CTX_REQUIRE(n_cand_layers > 0, std::string("candidate-only scores never ran: ") + sh.label);
            CTX_REQUIRE(n_both_layers == n_cand_layers, std::string("no ubatch below the threshold: ") + sh.label);
        }

        return case_result::pass();
    }
};

// LLAMA_DSV4_IDX_CAND_ONLY=1 per ubatch shape: one stream prefilled to twice the candidate rows in calls of 4 ubatches
// (past the last KV source only the call's tail rows are computed), then decode (1 row) and verify (4 rows) steps.
// Without GGML_CUDA_INDEXER_ROWS every step past the candidate rows takes the candidate path; with it, only steps
// narrower than GGML_CUDA_INDEXER_ROWS_MIN rows (8 here: above the verify width, below the tail). Logits byte-equal.
struct case_idx_cand_shapes : ctx_test {
    const char * name() const override { return "idx_cand_shapes"; }

    const char * description() const override {
        return "DeepSeek V4.1 candidate-only indexer: which ubatch shapes take it, byte-equal logits";
    }

    std::string skip_reason(model_run & mr) const override {
        return case_idx_cand_only().skip_reason(mr);
    }

    static int64_t kv_int(const model_run & mr, const char * key) {
        for (const auto & o : mr.params.kv_overrides) {
            if (o.tag == LLAMA_KV_OVERRIDE_TYPE_INT && strcmp(o.key, key) == 0) {
                return o.val_i64;
            }
        }
        char buf[64] = {};
        return llama_model_meta_val_str(mr.model, key, buf, sizeof(buf)) > 0 ? atoll(buf) : -1;
    }

    static constexpr int32_t ROWS_MIN = 8;

    struct step {
        int32_t     rows = 0;
        int32_t     end  = 0; // positions after the step
        int64_t     full = 0;
        int64_t     cand = 0;
        std::string layers;
    };

    // arm 0: flag off, 1: on without the tile rule, 2: on with GGML_CUDA_INDEXER_ROWS=2
    static bool run_arm(model_run & mr, int arm, int32_t depth, int32_t n_ub, std::vector<step> & steps, std::vector<float> & logits) {
        using base = case_idx_cand_only;
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));
        const std::string rows_min = std::to_string(ROWS_MIN);
        base::env_scope e_on("LLAMA_DSV4_IDX_CAND_ONLY", arm ? "1" : "0");
        base::env_scope e_rows("GGML_CUDA_INDEXER_ROWS", arm == 2 ? "2" : nullptr);
        base::env_scope e_min("GGML_CUDA_INDEXER_ROWS_MIN", arm == 2 ? rows_min.c_str() : nullptr);

        base::layer_counts n;
        common_params p = mr.params;
        p.cb_eval           = base::count_scores;
        p.cb_eval_user_data = &n;

        const int32_t n_call = 4*n_ub;
        ctx_opts opts;
        opts.n_ctx     = depth + 256;
        opts.n_batch   = n_call;
        opts.n_ubatch  = n_ub;
        opts.n_seq_max = 1;
        opts.fill      = mr.fill;

        auto ctx = make_ctx(mr.model, p, opts);
        if (!ctx) {
            return false;
        }

        std::vector<int32_t> widths(depth / n_call, n_call);
        for (const int32_t w : { 1, 1, 1, 4, 4, 4 }) {
            widths.push_back(w);
        }

        llama_pos pos = 0;
        for (const int32_t w : widths) {
            n.clear();
            const bool all = w < ROWS_MIN;
            common_batch batch(ctx.get());
            for (int32_t i = 0; i < w; ++i, ++pos) {
                batch.add(gen_token(n_vocab, 0, pos), pos, 0, all || i == w - 1);
            }
            if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                return false;
            }
            for (int32_t j = all ? 0 : w - 1; j < w; ++j) {
                const float * l = llama_get_logits_ith(ctx.get(), j);
                if (!l) {
                    return false;
                }
                logits.insert(logits.end(), l, l + n_vocab);
            }
            step st;
            st.rows = w;
            st.end  = pos;
            for (const auto & [name, c] : n) {
                st.full += c.full;
                st.cand += c.cand;
                st.layers += " " + name + " " + std::to_string(c.full) + "+" + std::to_string(c.cand);
            }
            steps.push_back(st);
        }
        return true;
    }

    case_result run(model_run & mr) const override {
        const int64_t n_blocks = kv_int(mr, "deepseek41.attention.indexer.candidate_top_k_blocks");
        const int64_t bs       = kv_int(mr, "deepseek41.attention.indexer.candidate_block_size");
        CTX_REQUIRE(n_blocks > 0 && bs > 0, "no candidate blocks in the model");
        // the candidate rows, a multiple of the 256-row compressed view: the ratio-1 layers switch past them
        const int32_t n_rows = (int32_t) (n_blocks*bs);
        CTX_REQUIRE(n_rows % 256 == 0, "candidate rows not a multiple of 256");
        const int32_t depth = 2*n_rows;
        const int32_t n_ub  = std::max(32, depth/16);

        std::vector<step>  steps[3];
        std::vector<float> logits[3];
        for (int arm = 0; arm < 3; ++arm) {
            CTX_REQUIRE(run_arm(mr, arm, depth, n_ub, steps[arm], logits[arm]), "decode failed, arm " + std::to_string(arm));
        }

        std::string fail;
        int n_old = 0;
        int n_new = 0;
        for (size_t i = 0; i < steps[0].size(); ++i) {
            const step & a = steps[0][i];
            const step & b = steps[1][i];
            const step & c = steps[2][i];
            TLOG_INF("%s: rows %5d, end %6d: indexer nodes full+cand: off%s | on%s | on, rows min %d%s\n", __func__,
                    a.rows, a.end, a.layers.c_str(), b.layers.c_str(), ROWS_MIN, c.layers.c_str());
            const bool past = a.end > n_rows;
            n_old += b.cand > 0;
            n_new += c.cand > 0;
            if (fail.empty() && a.cand != 0) {
                fail = "candidate scores with the flag off";
            }
            if (fail.empty() && (b.cand > 0) != past) {
                fail = "the candidate path without the tile rule does not follow the depth, end " + std::to_string(a.end);
            }
            if (fail.empty() && (c.cand > 0) != (past && a.rows < ROWS_MIN)) {
                fail = "the candidate path with the tile rule does not follow the ubatch width, rows " +
                    std::to_string(a.rows) + ", end " + std::to_string(a.end);
            }
            if (fail.empty() && (a.full + a.cand != b.full + b.cand || a.full + a.cand != c.full + c.cand)) {
                fail = "different indexer node counts";
            }
        }
        CTX_REQUIRE(fail.empty(), fail);
        CTX_REQUIRE(n_new > 0 && n_old > n_new, "the shapes did not cover both rules");

        for (int arm = 1; arm < 3; ++arm) {
            CTX_REQUIRE(logits[arm].size() == logits[0].size(), "different logit counts");
            if (std::memcmp(logits[arm].data(), logits[0].data(), logits[0].size()*sizeof(float)) != 0) {
                const logits_diff diff = compare_logits(logits[0].data(), logits[arm].data(), logits[0].size());
                return case_result::fail("arm " + std::to_string(arm) + " changed the logits: max diff " +
                        std::to_string(diff.diff_max) + ", nmse " + std::to_string(diff.nmse()));
            }
        }
        TLOG_INF("%s: %zu logits byte-equal in all arms; candidate steps %d without the tile rule, %d with it\n", __func__,
                logits[0].size(), n_old, n_new);

        return case_result::pass();
    }
};

// the row store's round trip: read a position window's rows, write them into a sequence that already holds other
// rows, generate, compare. A span carries no recurrent state (a hybrid needs its PARTIAL_ONLY state alongside),
// arrival order must not matter, and a window's bytes must not depend on how the pool placed the rows.
struct case_kv_span : ctx_test {
    const char * name() const override { return "kv_span"; }

    const char * description() const override {
        return "rows moved through a position window: whole, in reverse order, and byte-stable across cell order";
    }

    bool needs_baseline() const override { return true; }

    case_result run(model_run & mr) const override {
        ctx_opts opts;
        opts.n_seq_max = 2;

        auto ctx_src = mr.ctx(opts);
        if (!ctx_src) {
            return case_result::fail();
        }

        if (!llama_state_seq_span_supported(ctx_src.get())) {
            return case_result::skip("the model has no row-addressable state to group");
        }

        // decode everything but the last token: a record is written at that depth, where its rows and its
        // recurrent state both sit. The last token is replayed after each restore, which is also what produces
        // the logits buffer generate_tokens_compare() reads. Not common_prompt_batch_decode: it takes the LAST
        // n_new tokens of the list.
        llama_tokens prefix(mr.tokens.begin(), mr.tokens.end() - 1);

        {
            common_batch batch = common_batch_get_one(ctx_src.get(), prefix);

            if (llama_process(ctx_src.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                return case_result::fail("failed to decode the prompt");
            }
        }

        const int n_past = (int) prefix.size();

        if (n_past < 4) {
            return case_result::skip("the prompt is too short to split into two windows");
        }

        const llama_pos p1 = n_past;
        const llama_pos ph = p1 / 2;

        // PARTIAL_ONLY is only "the half a span never carries" where it carries no rows. a windowed cache
        // puts the window's own rows in it - llama_state_seq_partial_has_rows is true for any sliding window,
        // not only for a recurrent model - so composing it with spans over the same positions writes those
        // rows twice, and the conversation attends its window twice. that composition is what the grouped
        // store would have to write, which is why server_prompt_cache::groups_enabled() refuses to save both
        // halves of a cache whose partial has rows. mirror that decision here.
        const llama_model * model = llama_get_model(ctx_src.get());
        const bool          partial_has_rows = llama_state_seq_partial_has_rows(ctx_src.get());

        if (partial_has_rows && (llama_model_is_recurrent(model) || llama_model_is_hybrid(model))) {
            // the partial is the recurrent state AND the window rows at once, so there is nothing to name
            // "the rows-free half" - and dropping it would compare a conversation with no recurrent state.
            // a recurrent state is covered by the whole-blob cases (state_load, seq_cp).
            return case_result::skip("the partial carries both the recurrent state and the window rows, so it cannot be composed with spans");
        }

        // the source's cell census, as the size of its whole-state blob: a restore that covers a position
        // twice makes a bigger one, and a conversation with its window doubled still decodes to plausible
        // tokens, so the logits alone do not say so
        const size_t n_full_src = llama_state_seq_get_size_ext(ctx_src.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE);

        // the recurrent half of the state, which a span never carries - only where that is what it is. an
        // attention-only model has none, and PARTIAL_ONLY over its cache writes nothing at all; a windowed
        // one has the window's rows there, and the spans below already carry them.
        std::vector<uint8_t> recr;
        const size_t n_recr_src = llama_state_seq_get_size_ext(ctx_src.get(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);

        if (!partial_has_rows && n_recr_src > 0) {
            recr.resize(n_recr_src);
            if (llama_state_seq_get_data_ext(ctx_src.get(), recr.data(), recr.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) != n_recr_src) {
                return case_result::fail("failed to read the partial (recurrent) state");
            }
        }

        std::vector<uint8_t> span_all, span_lo, span_hi;
        if (!span_get_range(ctx_src.get(), 0, 0, p1, span_all) ||
            !span_get_range(ctx_src.get(), 0, 0,  ph, span_lo) ||
            !span_get_range(ctx_src.get(), 0, ph, p1, span_hi)) {
            return case_result::fail("failed to read the spans");
        }

        TLOG_INF("%s: n_past = %d; [%d,%d) = %zu B, [%d,%d) = %zu B, [%d,%d) = %zu B, partial = %zu B (%s)\n",
                __func__, n_past, 0, p1, span_all.size(), 0, ph, span_lo.size(), ph, p1, span_hi.size(), n_recr_src,
                partial_has_rows ? "the window's own rows, left to the spans" : "composed with the spans");

        // 1. one span, and the conversation comes back
        {
            auto ctx  = mr.ctx(opts);
            auto smpl = mr.sampler();
            if (!ctx) {
                return case_result::fail();
            }

            if (!restore(ctx.get(), recr, span_all, nullptr, n_full_src)) {
                return case_result::fail("failed to restore the whole span");
            }

            if (!common_replay_last_token(ctx.get(), mr.tokens.back(), p1)) {
                return case_result::fail("failed to replay the last token over the restored rows");
            }

            int np = n_past + 1;
            if (!generate_tokens_compare(ctx.get(), smpl.get(), np, mr.params.n_predict, 0, mr.baseline, NMSE_THRESHOLD)) {
                return case_result::fail("a conversation restored from one span did not replay the baseline");
            }
        }

        // 2. the same rows in the other order
        {
            auto ctx  = mr.ctx(opts);
            auto smpl = mr.sampler();
            if (!ctx) {
                return case_result::fail();
            }

            if (!restore(ctx.get(), recr, span_hi, &span_lo, n_full_src)) {
                return case_result::fail("failed to restore the spans in reverse order");
            }

            if (!common_replay_last_token(ctx.get(), mr.tokens.back(), p1)) {
                return case_result::fail("failed to replay the last token over the restored rows");
            }

            int np = n_past + 1;
            if (!generate_tokens_compare(ctx.get(), smpl.get(), np, mr.params.n_predict, 0, mr.baseline, NMSE_THRESHOLD)) {
                return case_result::fail("a conversation restored from two spans in reverse order did not replay the baseline");
            }
        }

        // 3. the bytes of a window are the conversation's, not the pool's
        {
            auto ctx = mr.ctx(opts);
            if (!ctx) {
                return case_result::fail();
            }

            if (!restore(ctx.get(), recr, span_hi, &span_lo, n_full_src)) {
                return case_result::fail("failed to rebuild the conversation from two spans");
            }

            std::vector<uint8_t> again;
            if (!span_get_range(ctx.get(), 0, 0, p1, again)) {
                return case_result::fail("failed to re-read the whole span");
            }

            if (!blobs_equal(again, span_all)) {
                return case_result::fail("the same window read from a context whose rows were placed in the other "
                        "order differs byte for byte: a content-addressed store would keep two copies of one conversation");
            }
        }

        return case_result::pass();
    }

private:
    static bool span_get_range(llama_context * ctx, llama_seq_id seq_id, llama_pos p0, llama_pos p1, std::vector<uint8_t> & out) {
        const size_t n = llama_state_seq_get_size_span(ctx, seq_id, p0, p1);
        if (n == 0) {
            TLOG_ERR("%s: span [%d, %d) is empty\n", __func__, p0, p1);
            return false;
        }

        out.resize(n);
        if (llama_state_seq_get_data_span(ctx, out.data(), out.size(), seq_id, p0, p1) != out.size()) {
            TLOG_ERR("%s: span [%d, %d) did not write the promised %zu bytes\n", __func__, p0, p1, out.size());
            return false;
        }

        return true;
    }

    // the recurrent state first, then the rows: two different caches, and neither reads the other's bytes.
    // n_full_src is the census of the context those bytes came from: the destination must hold the same
    // cells, and no position twice.
    static bool restore(llama_context * ctx, const std::vector<uint8_t> & recr,
                        const std::vector<uint8_t> & a, const std::vector<uint8_t> * b, size_t n_full_src) {
        if (!recr.empty() && llama_state_seq_set_data_ext(ctx, recr.data(), recr.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) != recr.size()) {
            TLOG_ERR("%s: failed to restore the partial (recurrent) state\n", __func__);
            return false;
        }

        if (llama_state_seq_set_data_span(ctx, a.data(), a.size(), 0) != a.size()) {
            TLOG_ERR("%s: failed to restore the first span (%zu bytes)\n", __func__, a.size());
            return false;
        }

        if (b != nullptr && llama_state_seq_set_data_span(ctx, b->data(), b->size(), 0) != b->size()) {
            TLOG_ERR("%s: failed to restore the second span (%zu bytes)\n", __func__, b->size());
            return false;
        }

        const size_t n_full_dst = llama_state_seq_get_size_ext(ctx, 0, LLAMA_STATE_SEQ_FLAGS_NONE);
        if (n_full_dst != n_full_src) {
            TLOG_ERR("%s: the restored sequence holds %zu B of state where the source held %zu B - some positions are covered twice\n",
                     __func__, n_full_dst, n_full_src);
            return false;
        }

        return true;
    }
};

// a window cut into runs of rows, the unit the disk tier bounds its groups by: rows [0, inf) are the whole window
// byte for byte, the counts are the cells, the runs installed in reverse order rebuild the same window bytes and
// replay the conversation, and a whole-state blob cut the same way gives the live bytes of every run
struct case_kv_span_rows : ctx_test {
    const char * name() const override { return "kv_span_rows"; }

    const char * description() const override {
        return "a window's rows in runs: whole equals the span, runs in reverse rebuild it, the blob cuts them alike";
    }

    bool needs_baseline() const override { return true; }

    case_result run(model_run & mr) const override {
        ctx_opts opts;
        opts.n_seq_max = 2;

        auto ctx_src = mr.ctx(opts);
        if (!ctx_src) {
            return case_result::fail();
        }

        if (!llama_state_seq_span_supported(ctx_src.get())) {
            return case_result::skip("the model has no row-addressable state to group");
        }

        const llama_model * model = llama_get_model(ctx_src.get());
        const bool partial_has_rows = llama_state_seq_partial_has_rows(ctx_src.get());

        if (partial_has_rows && (llama_model_is_recurrent(model) || llama_model_is_hybrid(model))) {
            return case_result::skip("the partial carries both the recurrent state and the window rows, so it cannot be composed with spans");
        }

        // another sequence first, so this one's cells do not start at 0
        llama_tokens other(mr.tokens.begin(), mr.tokens.begin() + std::min<size_t>(3, mr.tokens.size()));
        llama_tokens prefix(mr.tokens.begin(), mr.tokens.end() - 1);

        if (prefix.size() < 6) {
            return case_result::skip("the prompt is too short to split into windows");
        }

        for (const auto & [seq, toks] : { std::make_pair(1, &other), std::make_pair(0, &prefix) }) {
            common_batch batch(ctx_src.get());
            for (size_t i = 0; i < toks->size(); ++i) {
                batch.add((*toks)[i], (llama_pos) i, (llama_seq_id) seq, i + 1 == toks->size());
            }
            if (llama_process(ctx_src.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                return case_result::fail("failed to decode");
            }
        }

        const int n_past = (int) prefix.size();

        // up to the last position the sequence holds: a model with a delayed output holds others than the tokens'
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_src.get()), 0);

        const llama_pos win   = 4;
        const uint32_t  run   = 3;
        const uint32_t  n_win = (uint32_t) ((pos_max + 1 + win - 1) / win);

        std::vector<uint32_t> counts(n_win, 0);
        if (!llama_state_seq_get_span_n_rows(ctx_src.get(), 0, 0, win, n_win, counts.data())) {
            return case_result::fail("failed to count the rows");
        }

        std::vector<llama_state_span_rows> runs;
        std::vector<llama_state_span_rows> whole(n_win);
        std::vector<llama_state_span_rows> probe;

        uint32_t n_rows = 0;

        for (uint32_t w = 0; w < n_win; ++w) {
            const llama_pos p0 = (llama_pos) w * win;
            const llama_pos p1 = p0 + win;

            n_rows += counts[w];

            whole[w] = { p0, p1, 0, UINT32_MAX };

            for (uint32_t r = 0; r < counts[w]; r += run) {
                runs.push_back({ p0, p1, r, r + run >= counts[w] ? UINT32_MAX : r + run });
            }

            // the count is exact by the slicing's own measure: a last row, and nothing past it
            probe.push_back({ p0, p1, counts[w] > 0 ? counts[w] - 1 : 0, counts[w] });
            probe.push_back({ p0, p1, counts[w], UINT32_MAX });
        }

        if (n_rows == 0) {
            return case_result::fail("no window counts a row");
        }

        {
            std::vector<llama_state_span_rows> none = { { 0, 0, 0, UINT32_MAX } };
            std::vector<std::vector<uint8_t>>  empty, got;
            if (!get_rows(ctx_src.get(), none, empty) || !get_rows(ctx_src.get(), probe, got)) {
                return case_result::fail("failed to read the probes");
            }

            for (uint32_t w = 0; w < n_win; ++w) {
                const bool last_has_row = counts[w] == 0 || got[2 * w].size() > empty[0].size();
                const bool past_is_none = blobs_equal(got[2 * w + 1], empty[0]);

                if (!last_has_row || !past_is_none) {
                    TLOG_ERR("%s: window %u counts %u rows: last row %s, rows past it %s\n", __func__, w, counts[w],
                            last_has_row ? "there" : "missing", past_is_none ? "none" : "present");
                    return case_result::fail("a window's row count is not its rows");
                }
            }
        }

        std::vector<std::vector<uint8_t>> bytes_whole, bytes_runs, bytes_spans;
        if (!get_rows(ctx_src.get(), whole, bytes_whole) || !get_rows(ctx_src.get(), runs, bytes_runs)) {
            return case_result::fail("failed to read the rows");
        }

        for (uint32_t w = 0; w < n_win; ++w) {
            const llama_pos p0 = (llama_pos) w * win;

            std::vector<uint8_t> span(llama_state_seq_get_size_span(ctx_src.get(), 0, p0, p0 + win));
            if (span.empty() || llama_state_seq_get_data_span(ctx_src.get(), span.data(), span.size(), 0, p0, p0 + win) != span.size()) {
                return case_result::fail("failed to read a span");
            }

            if (!blobs_equal(span, bytes_whole[w])) {
                return case_result::fail("rows [0, inf) of a window are not the window's span");
            }

            bytes_spans.push_back(std::move(span));
        }

        const size_t n_full_src = llama_state_seq_get_size_ext(ctx_src.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE);

        std::vector<uint8_t> recr;
        const size_t n_recr = llama_state_seq_get_size_ext(ctx_src.get(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        if (!partial_has_rows && n_recr > 0) {
            recr.resize(n_recr);
            if (llama_state_seq_get_data_ext(ctx_src.get(), recr.data(), recr.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) != n_recr) {
                return case_result::fail("failed to read the partial state");
            }
        }

        // the runs installed last to first, into a context whose pool places them differently
        {
            auto ctx  = mr.ctx(opts);
            auto smpl = mr.sampler();
            if (!ctx) {
                return case_result::fail();
            }

            if (!recr.empty() && llama_state_seq_set_data_ext(ctx.get(), recr.data(), recr.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) != recr.size()) {
                return case_result::fail("failed to restore the partial state");
            }

            for (size_t i = bytes_runs.size(); i-- > 0;) {
                const auto & b = bytes_runs[i];
                if (llama_state_seq_set_data_span(ctx.get(), b.data(), b.size(), 0) != b.size()) {
                    TLOG_ERR("%s: run %zu [%d, %d) rows [%u, %u) did not install\n", __func__, i, runs[i].p0, runs[i].p1, runs[i].r0, runs[i].r1);
                    return case_result::fail("a run of rows did not install");
                }
            }

            if (llama_state_seq_get_size_ext(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE) != n_full_src) {
                return case_result::fail("the runs installed a state of another size: a row twice or a row missing");
            }

            std::vector<std::vector<uint8_t>> again;
            if (!get_rows(ctx.get(), whole, again)) {
                return case_result::fail("failed to re-read the windows");
            }

            for (uint32_t w = 0; w < n_win; ++w) {
                if (!blobs_equal(again[w], bytes_spans[w])) {
                    return case_result::fail("a window rebuilt from its runs differs byte for byte from the original");
                }
            }

            if (!common_replay_last_token(ctx.get(), mr.tokens.back(), n_past)) {
                return case_result::fail("failed to replay the last token over the restored rows");
            }

            int np = n_past + 1;
            if (!generate_tokens_compare(ctx.get(), smpl.get(), np, mr.params.n_predict, 0, mr.baseline, NMSE_THRESHOLD)) {
                return case_result::fail("a conversation rebuilt from runs of rows did not replay the baseline");
            }
        }

        // the off-seat split cuts a whole-state blob into the same runs
        if (!partial_has_rows) {
            std::vector<uint8_t> state(llama_state_seq_get_size_ext(ctx_src.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE));
            if (state.empty() || llama_state_seq_get_data_ext(ctx_src.get(), state.data(), state.size(), 0, LLAMA_STATE_SEQ_FLAGS_NONE) != state.size()) {
                return case_result::fail("failed to read the whole state");
            }

            std::unique_ptr<llama_state_blob, decltype(&llama_state_blob_free)> blob(
                    llama_state_blob_init(ctx_src.get(), state.data(), state.size()), llama_state_blob_free);
            if (!blob) {
                return case_result::fail("the whole state could not be indexed");
            }

            for (uint32_t w = 0; w < n_win; ++w) {
                const llama_pos p0 = (llama_pos) w * win;
                if (llama_state_blob_n_rows(blob.get(), p0, p0 + win) != counts[w]) {
                    return case_result::fail("the blob counts a window's rows differently from the live sequence");
                }
            }

            for (size_t i = 0; i < runs.size(); ++i) {
                const auto & sp = runs[i];
                std::vector<uint8_t> got(llama_state_blob_get_size_span_rows(blob.get(), sp.p0, sp.p1, sp.r0, sp.r1));
                if (llama_state_blob_get_data_span_rows(blob.get(), got.data(), got.size(), sp.p0, sp.p1, sp.r0, sp.r1) != got.size() ||
                        !blobs_equal(got, bytes_runs[i])) {
                    TLOG_ERR("%s: run %zu [%d, %d) rows [%u, %u): %zu bytes from the blob, %zu live\n", __func__, i,
                            sp.p0, sp.p1, sp.r0, sp.r1, got.size(), bytes_runs[i].size());
                    return case_result::fail("a run cut from the blob is not the live run");
                }
            }
        }

        return case_result::pass();
    }

private:
    static bool get_rows(llama_context * ctx, const std::vector<llama_state_span_rows> & spans, std::vector<std::vector<uint8_t>> & out) {
        const uint32_t n = (uint32_t) spans.size();

        std::vector<size_t> sizes(n);
        if (!llama_state_seq_get_spans_rows(ctx, 0, spans.data(), n, sizes.data(), nullptr)) {
            return false;
        }

        out.assign(n, {});
        std::vector<uint8_t *> dsts(n);
        for (uint32_t i = 0; i < n; ++i) {
            out[i].resize(sizes[i]);
            dsts[i] = out[i].data();
        }

        return llama_state_seq_get_spans_rows(ctx, 0, spans.data(), n, sizes.data(), dsts.data());
    }
};

std::vector<ctx_test_ptr> make_kv_cases() {
    std::vector<ctx_test_ptr> cases;

// [wear] a whole-state blob split the way the live sequence is: every window's span and the PARTIAL_ONLY state must
// be the bytes the seat itself writes, or a store naming rows by their hash never dedups an off-seat state. The
// sequence is decoded after another one, so its cells do not start at 0 and the blob's cell order is not position order
struct case_kv_blob_split : ctx_test {
    const char * name() const override { return "kv_blob_split"; }

    const char * description() const override {
        return "a whole-state blob split by window gives the bytes of the live sequence's spans and partial state";
    }

    case_result run(model_run & mr) const override {
        ctx_opts opts;
        opts.n_seq_max = 2;

        auto ctx = mr.ctx(opts);
        if (!ctx) {
            return case_result::fail();
        }

        if (!llama_state_seq_span_supported(ctx.get()) || llama_state_seq_partial_has_rows(ctx.get())) {
            return case_result::skip("the model's state is not split into spans and a partial");
        }

        llama_tokens other(mr.tokens.begin(), mr.tokens.begin() + std::min<size_t>(3, mr.tokens.size()));
        llama_tokens prefix(mr.tokens.begin(), mr.tokens.end() - 1);

        if (prefix.size() < 6) {
            return case_result::skip("the prompt is too short to split into windows");
        }

        for (const auto & [seq, toks] : { std::make_pair(1, &other), std::make_pair(0, &prefix) }) {
            common_batch batch(ctx.get());
            for (size_t i = 0; i < toks->size(); ++i) {
                batch.add((*toks)[i], (llama_pos) i, (llama_seq_id) seq, i + 1 == toks->size());
            }
            if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                return case_result::fail("failed to decode");
            }
        }

        std::vector<uint8_t> whole(llama_state_seq_get_size_ext(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE));
        if (whole.empty() || llama_state_seq_get_data_ext(ctx.get(), whole.data(), whole.size(), 0, LLAMA_STATE_SEQ_FLAGS_NONE) != whole.size()) {
            return case_result::fail("failed to read the whole state");
        }

        std::unique_ptr<llama_state_blob, decltype(&llama_state_blob_free)> blob(
                llama_state_blob_init(ctx.get(), whole.data(), whole.size()), llama_state_blob_free);
        if (!blob) {
            return case_result::fail("the whole state could not be indexed");
        }

        const llama_pos n  = (llama_pos) prefix.size();
        const llama_pos gt = 4;

        for (llama_pos p0 = 0; p0 < n + gt; p0 += gt) {
            const llama_pos p1 = p0 + gt;

            std::vector<uint8_t> live(llama_state_seq_get_size_span(ctx.get(), 0, p0, p1));
            llama_state_seq_get_data_span(ctx.get(), live.data(), live.size(), 0, p0, p1);

            std::vector<uint8_t> got(llama_state_blob_get_size_span(blob.get(), p0, p1));
            llama_state_blob_get_data_span(blob.get(), got.data(), got.size(), p0, p1);

            if (got != live) {
                TLOG_ERR("%s: window [%d, %d): %zu bytes from the blob, %zu live\n", __func__, p0, p1, got.size(), live.size());
                return case_result::fail("a window split from the blob is not the live span");
            }
        }

        std::vector<uint8_t> live(llama_state_seq_get_size_ext(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
        llama_state_seq_get_data_ext(ctx.get(), live.data(), live.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);

        std::vector<uint8_t> got(llama_state_blob_get_size_partial(blob.get()));
        llama_state_blob_get_data_partial(blob.get(), got.data(), got.size());

        if (got != live) {
            TLOG_ERR("%s: partial: %zu bytes from the blob, %zu live\n", __func__, got.size(), live.size());
            return case_result::fail("the partial state split from the blob is not the live one");
        }

        return case_result::pass();
    }
};

    cases.push_back(std::make_unique<case_baseline>());
    cases.push_back(std::make_unique<case_seq_rm_isolated>());
    cases.push_back(std::make_unique<case_state_load>());
    cases.push_back(std::make_unique<case_seq_cp>(false));
    cases.push_back(std::make_unique<case_seq_cp>(true));
    cases.push_back(std::make_unique<case_seq_cp_scatter>(false));
    cases.push_back(std::make_unique<case_seq_cp_scatter>(true));
    cases.push_back(std::make_unique<case_state_roundtrip>());
    cases.push_back(std::make_unique<case_state_partial_size>());
    cases.push_back(std::make_unique<case_state_restore_failure>());
    cases.push_back(std::make_unique<case_state_rotation>());
    cases.push_back(std::make_unique<case_state_restore_fragmented>());
    cases.push_back(std::make_unique<case_kv_span>());
    cases.push_back(std::make_unique<case_kv_blob_split>());
    cases.push_back(std::make_unique<case_kv_span_rows>());
    cases.push_back(std::make_unique<case_noalloc>());
    cases.push_back(std::make_unique<case_comp_padding>());
    cases.push_back(std::make_unique<case_skipped_rows>());
    cases.push_back(std::make_unique<case_attn_chunk>());
    cases.push_back(std::make_unique<case_seq_gap>());
    cases.push_back(std::make_unique<case_mirror_refill>());
    cases.push_back(std::make_unique<case_idx_cand_only>());
    cases.push_back(std::make_unique<case_idx_cand_shapes>());
    cases.push_back(std::make_unique<case_keep_per_seq>());
    cases.push_back(std::make_unique<case_engram_ahead>());

    return cases;
}

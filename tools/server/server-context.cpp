#include <array>
#include <deque>
#include <list>
#include <map>
#include "server-context.h"
#include <atomic>
#include <thread>
#include "base64.hpp"
#include "server-chat.h"
#include "server-common.h"
#include "server-decision.h"
#include "server-http.h"
#include "server-task.h"
#include "server-queue.h"
#include "server-realtime.h"
#include "server-schema.h"
#include "server-slot-sched.h"
#include "server-rt-trace.h"
#include "server-loop-guard.h"
#include "cache-vfs.h"
#include "gguf.h"
#include "server-stream.h"
#include "server-ingest-chat.h"

#include "../../src/llama-ext.h" // staging API: the row-window serializer the slot file's draft half is read with

#include "build-info.h"
#include "common.h"
#include "fit.h"
#include "llama.h"
#include "../../src/llama-ext.h" // staging API: llama_get_embeddings_pool_span
#include "log.h"
#include "sampling.h"
#include "speculative.h"
#include "spec-policy.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "base64.hpp"
#include "hash/hash.h"

#include <algorithm>
#include <cstdarg>
#include <dlfcn.h>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <cinttypes>
#include <chrono>
#include <deque>

#if defined(__unix__) || defined(__APPLE__)
#include <malloc.h>
#include <unistd.h>
#endif
#include <exception>
#include <memory>
#include <filesystem>
#include <random>
#include <regex>
#include <utility>
#include <fstream>

// fix problem with std::min and std::max
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <windows.h>
#endif

constexpr int HTTP_POLLING_SECONDS = 1;

// [hint] the harness's private hint, out of the completion body (docs/HARNESS-HINTS.md). Every field is
// optional and anything this server does not recognise is ignored, so a request without one, or with a
// newer shape, is served exactly as it was before the hint existed.
struct spec_round_prof_t {
    bool    on = getenv("LLAMA_SPEC_ROUND_PROF") != nullptr;
    int64_t n = 0, loop = 0, draft = 0, tgt_launch = 0, tgt_sync = 0, proc = 0;
    int64_t cur_draft = 0, cur_tgt_launch = 0, cur_tgt_sync = 0, cur_proc = 0;
    // between passes: the gap from one update_slots to the next, and publish_live inside it
    int64_t t_prev_end = 0, cur_gap = 0, gap = 0, cur_pub = 0, pub = 0;
    // target launch + sync by batch width (1..8 tokens): the verify cost per row
    int64_t w_us[9] = {}, w_n[9] = {};
};

static spec_round_prof_t & spec_round_prof() {
    static spec_round_prof_t p;
    return p;
}

// LLAMA_SPEC_ROUND_PROF: the rest of a round by section of update_slots, keyed by the source line that ends it
struct spec_round_laps_t {
    int64_t                     t_last = 0;
    std::map<int, int64_t>      cur, acc;
};

static spec_round_laps_t & spec_round_laps() {
    static spec_round_laps_t l;
    return l;
}

static void spec_round_lap(int line) {
    if (!spec_round_prof().on) {
        return;
    }
    auto &        l = spec_round_laps();
    const int64_t t = ggml_time_us();
    l.cur[line] += t - l.t_last;
    l.t_last = t;
}

static void read_hint(const json & body, server_task & task) {
    if (!body.contains("x_hint") || !body.at("x_hint").is_object()) {
        return;
    }
    const json & hint = body.at("x_hint");

    // lane: 0 interactive, 1 result, 2 background. The words are the protocol; the numbers are accepted
    // so a caller can be terse
    const json lane = hint.contains("lane") ? hint.at("lane") : json();
    if (lane.is_string()) {
        const std::string w = lane.get<std::string>();
        if      (w == "interactive") { task.lane = 0; }
        else if (w == "result")      { task.lane = 1; }
        else if (w == "background")  { task.lane = 2; }
    } else if (lane.is_number_integer()) {
        const int v = lane.get<int>();
        if (v >= 0 && v <= 2) {
            task.lane = v;
        }
    }

    if (hint.contains("human_waiting") && hint.at("human_waiting").is_boolean()) {
        task.human_waiting = hint.at("human_waiting").get<bool>();
    }

    // [hint] next_turn_s: when this conversation's next turn is expected, as an absolute instant so it
    // expires by itself. A number is that many seconds (0 or negative: not soon), the string "not_soon" is
    // the same, absent is unknown
    if (hint.contains("next_turn_s")) {
        const json & n = hint.at("next_turn_s");
        if (n.is_number()) {
            const double s = n.get<double>();
            task.next_turn_at = s > 0.0 ? ggml_time_ms() + (int64_t) (s * 1000.0) : 0;
        } else if (n.is_string() && n.get<std::string>() == "not_soon") {
            task.next_turn_at = 0;
        }
    }

    task.has_hint = true;
}

// [priority] the class of prefill work the client asked for: the X-Llama-Priority header first, then the
// body field "priority". Absent or unrecognized is interactive, so only an explicit demotion ever loses
// a pass and a misspelled word is served as if nothing was said. --prefill-priority and --rt-sched read it
static void read_priority(const std::map<std::string, std::string> & headers, const json & body, server_task & task) {
    auto lower = [](std::string s) {
        std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return (char) std::tolower(c); });
        return s;
    };
    std::string v;
    for (const auto & h : headers) {
        if (lower(h.first) == "x-llama-priority") {
            v = h.second;
            break;
        }
    }
    if (v.empty() && body.contains("priority") && body.at("priority").is_string()) {
        v = body.at("priority").get<std::string>();
    }
    if (lower(v) == "batch" || lower(v) == "background") {
        task.priority = 1;
    }
}


// [expert-tap] distinct experts a MoE layer reads, by the rows of the window. Every buffer is sized here: the
// callback runs once per layer per decode and allocates nothing
struct server_expert_tap {
    static constexpr int32_t MAX_ROWS   = 64;
    static constexpr int32_t MAX_LAYERS = 256;
    static constexpr int32_t MAX_EXPERT = 4096;
    static constexpr int32_t MAX_USED   = 64;

    std::vector<double>   sum;   // [rows][layer] distinct experts summed over windows
    std::vector<int64_t>  cnt;   // [rows][layer] windows
    std::vector<int32_t>  ids;   // one window's picks
    std::vector<uint64_t> seen;  // expert bitset
    int64_t n_skipped = 0;       // layers whose picks did not fit the buffers

    server_expert_tap() :
        sum((size_t) (MAX_ROWS + 1) * MAX_LAYERS, 0.0),
        cnt((size_t) (MAX_ROWS + 1) * MAX_LAYERS, 0),
        ids((size_t) MAX_ROWS * MAX_USED),
        seen(MAX_EXPERT / 64) {}

    static bool cb(ggml_tensor * t, bool ask, void * user_data) {
        if (std::strncmp(t->name, "ffn_moe_topk-", 13) != 0 || t->type != GGML_TYPE_I32) {
            return false;
        }
        const int64_t n_used = t->ne[0];
        const int64_t n_rows = ggml_nrows(t);
        if (ask) {
            return n_rows <= MAX_ROWS;
        }
        auto * tap = (server_expert_tap *) user_data;
        const int il = std::atoi(t->name + 13);
        if (n_rows > MAX_ROWS || n_used > MAX_USED || il < 0 || il >= MAX_LAYERS || t->nb[0] != sizeof(int32_t)) {
            tap->n_skipped++;
            return true;
        }
        for (int64_t r = 0; r < n_rows; r++) {
            ggml_backend_tensor_get(t, tap->ids.data() + r * n_used, r * t->nb[1], n_used * sizeof(int32_t));
        }
        std::fill(tap->seen.begin(), tap->seen.end(), 0);
        int32_t n_distinct = 0;
        for (int64_t i = 0; i < n_rows * n_used; i++) {
            const int32_t e = tap->ids[i];
            if (e < 0 || e >= MAX_EXPERT) {
                continue;
            }
            const uint64_t bit = 1ull << (e % 64);
            if (!(tap->seen[e / 64] & bit)) {
                tap->seen[e / 64] |= bit;
                n_distinct++;
            }
        }
        const size_t k = (size_t) n_rows * MAX_LAYERS + il;
        tap->sum[k] += n_distinct;
        tap->cnt[k] += 1;
        return true;
    }

    void log() const {
        for (int32_t r = 1; r <= MAX_ROWS; r++) {
            double  s = 0.0, lo = INFINITY, hi = 0.0;
            int64_t n = 0, n_layers = 0;
            for (int32_t il = 0; il < MAX_LAYERS; il++) {
                const size_t k = (size_t) r * MAX_LAYERS + il;
                if (cnt[k] == 0) {
                    continue;
                }
                const double m = sum[k] / cnt[k];
                s += sum[k];
                n += cnt[k];
                lo = std::min(lo, m);
                hi = std::max(hi, m);
                n_layers++;
            }
            if (n > 0) {
                SRV_INF("expert tap: rows %2d: %" PRId64 " layer windows over %" PRId64 " layers, distinct experts a layer mean %.2f (layer means %.2f-%.2f)\n",
                        r, n, n_layers, s / n, lo, hi);
            }
        }
        if (n_skipped > 0) {
            SRV_WRN("expert tap: %" PRId64 " layer windows did not fit the tap and were skipped\n", n_skipped);
        }
    }
};

static common_speculative_output_limits server_output_limits(const common_params & params) {
    if (!params.mmproj.path.empty()) {
        const auto mcaps = mtmd_get_cap_from_file(params.mmproj.path.c_str());
        if (mcaps.gen_audio) {
            // some TTS models decode with embeddings output for the whole batch
            return { params.n_batch, params.n_batch };
        }
    }

    if (params.embedding ||
            (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED && params.pooling_type != LLAMA_POOLING_TYPE_NONE)) {
        return { params.n_batch, 1 };
    }

    // sized by the sequence ceiling, not the slot count: llama_context::output_reserve(n_seq_max)
    // asserts n_seq_max <= n_outputs_max (the two are equal unless --seq-max is set)
    auto result = common_speculative_get_output_limits(
            params.n_batch, params.n_seq_max_eff(), common_speculative_n_max(&params.speculative));

    result.total   = std::max<int32_t>(1, result.total);
    result.per_seq = std::max<int32_t>(1, result.per_seq);

    // [prompt-logprobs] the scored prompt rows of a batch come on top of the generating rows
    if (params.prompt_logprobs_rows > 0) {
        result.total = std::min<int32_t>(std::max<int32_t>(result.total, params.n_batch),
                result.total + params.prompt_logprobs_rows);
    }
    return result;
}

// [prompt-logprobs] the log-probability of `next` under one row's logits, and the n_top most likely tokens
static json server_prompt_logprob(const llama_context * ctx, const float * logits, int32_t n_vocab, llama_token next, int32_t n_top) {
    float max_l = -INFINITY;
    for (int32_t i = 0; i < n_vocab; i++) {
        max_l = std::max(max_l, logits[i]);
    }
    double sum = 0.0;
    for (int32_t i = 0; i < n_vocab; i++) {
        sum += std::exp((double) logits[i] - max_l);
    }
    const double lse = max_l + std::log(sum);

    json entry = {
        {"id",      next},
        {"token",   common_token_to_piece(ctx, next, true)},
        {"logprob", (double) logits[next] - lse},
    };
    if (n_top > 0) {
        // ties keep the lower id first, so two runs over the same bits list the same tokens
        std::vector<llama_token> top;
        top.reserve(n_top + 1);
        for (int32_t i = 0; i < n_vocab; i++) {
            if ((int32_t) top.size() == n_top && logits[i] <= logits[top.back()]) {
                continue;
            }
            auto it = std::upper_bound(top.begin(), top.end(), i, [&](llama_token a, llama_token b) {
                return logits[a] > logits[b];
            });
            top.insert(it, i);
            if ((int32_t) top.size() > n_top) {
                top.pop_back();
            }
        }
        json alts = json::array();
        for (const llama_token t : top) {
            alts.push_back({
                {"id",      t},
                {"token",   common_token_to_piece(ctx, t, true)},
                {"logprob", (double) logits[t] - lse},
            });
        }
        entry["top_logprobs"] = std::move(alts);
    }
    return entry;
}

// a checkpoint restore dropped tokens the target had accepted - re-accept them rather than verify again
static std::vector<llama_token> server_accept_replay(
        common_sampler * smpl,
        llama_context * ctx,
        const std::vector<int32_t> & idxs,
        const llama_tokens & draft) {
    GGML_ASSERT(idxs.size() == draft.size() + 1);

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    for (size_t i = 0; i < draft.size(); ++i) {
        // the token is discarded - the call is what advances the sampler over this position
        common_sampler_sample(smpl, ctx, idxs[i]);
        common_sampler_accept(smpl, draft[i], true);
        result.push_back(draft[i]);
    }

    const llama_token id = common_sampler_sample(smpl, ctx, idxs[draft.size()]);
    common_sampler_accept(smpl, id, true);
    result.push_back(id);

    return result;
}

// synthetic draft verification for benchmarking - accept draft tokens at random instead of by match with the target
// on replay the draft was already accepted before a context checkpoint restore, so repeat the same decisions
static std::vector<llama_token> server_sample_and_accept_synth(
        common_sampler * smpl,
        llama_context * ctx,
        const std::vector<int32_t> & idxs,
        const llama_tokens & draft,
        const std::vector<double> & synth_probs,
        std::mt19937 & rng,
        bool is_replay) {
    GGML_ASSERT(idxs.size() == draft.size() + 1);
    GGML_ASSERT(synth_probs.size() >= draft.size());

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    for (size_t i = 0; i < draft.size(); ++i) {
        const llama_token id = common_sampler_sample(smpl, ctx, idxs[i]);
        const bool accept = is_replay || dist(rng) < synth_probs[i];
        // do not accept a drafted EOG token - it would end the generation early
        // on replay the last token is from the target and can be EOG, so skip this check
        if (accept && (is_replay || !llama_vocab_is_eog(vocab, draft[i]))) {
            // synthetic draft tokens do not advance grammar or reasoning state
            // the last replay token is from the target and must advance both
            const bool is_replay_target = is_replay && i + 1 == draft.size();
            common_sampler_accept(smpl, draft[i], is_replay_target);
            result.push_back(draft[i]);
            continue;
        }

        common_sampler_accept(smpl, id, true);
        result.push_back(id);
        return result;
    }

    const llama_token id = common_sampler_sample(smpl, ctx, idxs[draft.size()]);
    common_sampler_accept(smpl, id, true);
    result.push_back(id);

    return result;
}

// how long /metrics and /slots wait for the loop before answering from the last iteration: long enough that an
// idle server always answers from live data, short enough to be invisible to a client polling during a prefill
static constexpr int LIVE_READ_MS = 25;

// state diagram: https://github.com/ggml-org/llama.cpp/pull/9283
enum slot_state {
    SLOT_STATE_IDLE,
    SLOT_STATE_WAIT_OTHER, // after assigning a task, but waiting for the parent or donor slot to process prompt
    SLOT_STATE_STARTED,    // after assigning a task and about to process prompt
    SLOT_STATE_PROCESSING_PROMPT,
    SLOT_STATE_DONE_PROMPT,
    SLOT_STATE_GENERATING,
    SLOT_STATE_PREEMPTED,  // KV cells freed because the cache was full
};

struct server_slot; // forward declaration

struct server_mbatch {
    std::shared_ptr<mtmd_batch> batch;
    size_t first = 0;
    size_t last = 0;

    bool contains(size_t idx) const {
        return batch && first <= idx && idx <= last;
    }
};

struct server_media : common_batch::embd_source {
    std::shared_ptr<mtmd_batch> batch;
    const mtmd_input_chunk * chunk;
    llama_pos pos;
    const mtmd_image_tokens * image;

    server_media(const server_mbatch & src, const mtmd_input_chunk * chunk, llama_pos pos, bool mrope) :
        batch(src.batch), chunk(chunk), pos(pos), image(mrope ? mtmd_input_chunk_get_tokens_image(chunk) : nullptr) {}

    int32_t transfer(llama_batch_ext * dst, llama_seq_id seq_id, int32_t offset, int32_t n) const override {
        return mtmd_batch_transfer_output(batch.get(), chunk, dst, seq_id, pos, offset, n);
    }

    void add(common_batch & dst, int32_t row, size_t width, llama_seq_id seq_id, bool output) const {
        const llama_pos p = pos + row;
        llama_pos positions[GGML_MROPE_SECTIONS] = { p, p, p, p };
        if (image) {
            const auto v = mtmd_image_tokens_get_decoder_pos(image, pos, row);
            positions[0] = v.t;
            positions[1] = v.y;
            positions[2] = v.x;
            positions[3] = v.z;
        }
        dst.add_embd(*this, row, width, positions, seq_id, output);
    }
};

struct server_batch {
    common_batch view; // the rendered sub-batch [off, off + n_tokens), see render()

    struct token {
        llama_seq_id seq_id;
        llama_token token;
        std::array<llama_pos, GGML_MROPE_SECTIONS> pos; // only pos[0] is used for text tokens
        bool output;
        bool is_prompt; // for stats tracking
        int32_t span = 0;
        int32_t span_type = 0;
        int32_t attn_scope = 0;
        int32_t i_embd = -1;
        const server_media * media = nullptr;
    };
    std::vector<token> tokens;
    int32_t n_tokens_alloc = 0;
    int32_t n_embd = 0;

    // track if given slot can be batched with slots already in the batch
    server_slot * slot_batched = nullptr;

    // embedding entries, they can be mixed with tokens if the context supports it
    std::vector<float> embd; // n_embd per row
    std::deque<server_media> media;

    float  alora_scale       = -1.0f;
    size_t alora_disabled_id = 0;

    void init(llama_context * ctx, int32_t n_tokens_alloc, int32_t n_embd) {
        this->n_tokens_alloc = n_tokens_alloc;
        this->n_embd = n_embd;
        view = common_batch(ctx);
        tokens.reserve(n_tokens_alloc);
    }

    bool add(llama_seq_id seq_id, llama_token token, llama_pos pos, bool output, bool is_prompt) {
        if ((int32_t)tokens.size() >= n_tokens_alloc) {
            return false;
        }
        tokens.push_back({ seq_id, token, { pos, 0, 0, 0 }, output, is_prompt });
        return true;
    }

    // embd_in has n_embd values, pos has GGML_MROPE_SECTIONS values
    bool add_embd(llama_seq_id seq_id, const float * embd_in, const llama_pos * pos, bool output, bool is_prompt) {
        if ((int32_t)tokens.size() >= n_tokens_alloc) {
            return false;
        }
        tokens.push_back({ seq_id, LLAMA_TOKEN_NULL, { pos[0], pos[1], pos[2], pos[3] }, output, is_prompt });
        tokens.back().i_embd = (int32_t) (embd.size() / n_embd);
        embd.insert(embd.end(), embd_in, embd_in + n_embd);
        return true;
    }

    bool add_media(int32_t id_slot, const server_media & src, bool output) {
        const size_t n = mtmd_input_chunk_get_n_tokens(src.chunk);
        if (n > (size_t) (n_tokens_alloc - size())) {
            return false;
        }
        media.push_back(src);
        for (size_t i = 0; i < n; ++i) {
            tokens.push_back({ id_slot, LLAMA_TOKEN_NULL, {}, output, true });
            tokens.back().i_embd = i;
            tokens.back().media = &media.back();
        }
        return true;
    }

    bool has_embd() const {
        return !embd.empty() || !media.empty();
    }

    void clear() {
        tokens.clear();
        embd.clear();
        view.clear();
        media.clear();
        slot_batched      = nullptr;
        alora_scale       = -1.0f;
        alora_disabled_id = 0;
    }

    int32_t size() const {
        return (int32_t)tokens.size();
    }

    // remove the entries after the first n
    void truncate(int32_t n) {
        GGML_ASSERT(n >= 0 && n <= size());
        for (int32_t i = size() - 1; i >= n; --i) {
            if (tokens[i].media && tokens[i].i_embd == 0) {
                media.pop_back();
            } else if (!tokens[i].media && tokens[i].i_embd >= 0) {
                embd.resize((size_t) tokens[i].i_embd * n_embd);
            }
        }
        tokens.resize(n);
    }

    // remove the entries of a slot from index `from` on, only for slots that feed tokens, not embeddings
    void remove_slot(int32_t id_slot, int32_t from) {
        tokens.erase(std::remove_if(tokens.begin() + from, tokens.end(), [&](const auto & t) {
            GGML_ASSERT(t.seq_id != id_slot || t.i_embd < 0);
            return t.seq_id == id_slot;
        }), tokens.end());
    }

    void set_output(int32_t idx, bool output) {
        GGML_ASSERT(idx >= 0 && idx < (int32_t)tokens.size());
        tokens[idx].output = output;
    }

    void set_span(int32_t idx, int32_t span, int32_t type) {
        GGML_ASSERT(idx >= 0 && idx < (int32_t)tokens.size());
        tokens[idx].span      = span;
        tokens[idx].span_type = type;
    }

    void set_attn_scope(int32_t idx, int32_t scope) {
        GGML_ASSERT(idx >= 0 && idx < (int32_t)tokens.size());
        tokens[idx].attn_scope = scope;
    }

    // remove the tokens of a slot from index `from` on. the caller re-renders afterwards.
    // returns old index -> new index, -1 for removed tokens, so the caller can remap slot batch indices
    // [scheduler] also called while the batch is still being BUILT (pool_make_room takes a victim's pending
    // tokens out before decode): then there is nothing to re-render, the normal render before decode does it
    std::vector<int32_t> remove_from(llama_seq_id seq_id, int32_t from) {
        std::vector<int32_t> map(tokens.size(), -1);
        std::vector<token>   kept;
        std::vector<float>   embd_kept;

        kept.reserve(tokens.size());
        for (int32_t i = 0; i < size(); i++) {
            if (i >= from && tokens[i].seq_id == seq_id) {
                continue;
            }
            map[i] = (int32_t) kept.size();
            kept.push_back(tokens[i]);
            // a media entry indexes the rows of its chunk, which stay in `media`
            if (tokens[i].i_embd >= 0 && !tokens[i].media) {
                kept.back().i_embd = (int32_t) (embd_kept.size() / n_embd);
                embd_kept.insert(embd_kept.end(), embd.begin() + tokens[i].i_embd*n_embd, embd.begin() + (tokens[i].i_embd + 1)*n_embd);
            }
        }

        tokens = std::move(kept);
        embd   = std::move(embd_kept);

        return map;
    }

    // render the sub-batch [off, off + n_tokens) into view, index i in view is index off + i here
    void render(int32_t off, int32_t n_tokens) {
        GGML_ASSERT(off >= 0 && off < size());
        GGML_ASSERT(n_tokens > 0 && off + n_tokens <= size());

        view.clear();
        for (int32_t i = off; i < off + n_tokens; i++) {
            const auto & t = tokens[i];
            if (t.media) {
                t.media->add(view, t.i_embd, n_embd, t.seq_id, t.output);
            } else if (t.i_embd >= 0) {
                view.add_embd({ embd.data() + (size_t) t.i_embd * n_embd, 1, (size_t) n_embd }, t.pos.data(), t.seq_id, t.output);
            } else {
                view.add(t.token, t.pos[0], t.seq_id, t.output);
            }
            view.tokens.back().span       = t.span;
            view.tokens.back().span_type  = t.span_type;
            view.tokens.back().attn_scope = t.attn_scope;
        }
    }
};

// [state-dtype] the flags a state capture on this server carries. --cache-tier-state-dtype decides what a stored state's
// recurrent half is kept as, and a capture's size must be priced with the same flags it is written with
static llama_state_seq_flags state_flags(const common_params & params, llama_state_seq_flags base = LLAMA_STATE_SEQ_FLAGS_NONE) {
    return server_state_flags(params.cache_state_dtype, base);
}

// save a sequence's state into the prompt cache, straight from the contexts. false = nothing to save, already
// cached, or refused (over the limit, or the tier full of entries waiting for the disk unless must_save, for a
// caller that cannot keep it otherwise); contains() tells the first two apart. n_written: rows already in a file
// [alloc-count] what the server was doing, for the shim's big-allocation log (LLAMA_ALLOC_BIG_LOG). Read from
// inside malloc on any thread, so plain atomics and a formatter that never allocates
static std::atomic<int> g_actx_processing{0};
static std::atomic<int> g_actx_deferred{0};
static std::atomic<int> g_actx_installing{0};

// [stall] progress age for /health and /metrics: the last decode or slot launch. Waiting work with no progress
// for the bound means the server cannot serve, whatever the process looks like
static std::atomic<int64_t> g_progress_ms{0};

static void progress_mark() {
    g_progress_ms.store(ggml_time_ms(), std::memory_order_relaxed);
}

static int64_t health_stall_ms() {
    static const int64_t v = [] {
        const char * e = std::getenv("LLAMA_SERVER_HEALTH_STALL_MS");
        return e != nullptr ? std::max<int64_t>(0, std::atoll(e)) : (int64_t) 60000;
    }();
    return v;
}

struct server_stall {
    bool    stalled   = false;
    int64_t age_ms    = 0;
    int     n_waiting = 0;   // deferred tasks plus requests waiting at the HTTP admission gate
};

static server_stall server_stall_now() {
    server_stall st;
    const int64_t t = g_progress_ms.load(std::memory_order_relaxed);
    st.age_ms = t > 0 ? ggml_time_ms() - t : 0;

    int n_in = 0, n_wait = 0;
    size_t b_in = 0, b_wait = 0;
    server_http_admit_stats(n_in, b_in, n_wait, b_wait);
    st.n_waiting = g_actx_deferred.load() + n_wait;

    st.stalled = health_stall_ms() > 0 && t > 0 && st.n_waiting > 0 && st.age_ms >= health_stall_ms();
    return st;
}

static std::string server_stall_metrics(server_queue & queue_tasks) {
    const server_stall st = server_stall_now();
    std::string out = string_format(
        "# HELP llamacpp:progress_age_seconds Time since the last decode or slot launch\n"
        "# TYPE llamacpp:progress_age_seconds gauge\n"
        "llamacpp:progress_age_seconds %.3f\n"
        "# HELP llamacpp:stalled 1 when requests wait and nothing progressed for LLAMA_SERVER_HEALTH_STALL_MS\n"
        "# TYPE llamacpp:stalled gauge\n"
        "llamacpp:stalled %d\n", st.age_ms / 1000.0, st.stalled ? 1 : 0);
    // [queue-pos] the depth a queued stream is told, and how long requests waited for a seat
    int n_in = 0, n_wait = 0;
    size_t b_in = 0, b_wait = 0;
    server_http_admit_stats(n_in, b_in, n_wait, b_wait);
    queue_tasks.wait_metrics(out, n_wait);
    return out;
}
static thread_local int g_actx_task   = -1;
static thread_local int g_actx_prompt = -1;

static void alloc_ctx_format(char * buf, size_t n) {
    snprintf(buf, n, "processing=%d deferred=%d installing=%d thread_task=%d thread_task_prompt=%d",
             g_actx_processing.load(), g_actx_deferred.load(), g_actx_installing.load(), g_actx_task, g_actx_prompt);
}

// [mtmd-records] a grouped written point counts positions, a record's cut counts tokens; the two differ past a media
// chunk. The tokens whose rows a sequence holds (pos_max from the memory), and the positions n tokens span
static int wt_tokens_held(const server_tokens & tokens, llama_pos pos_max) {
    if (pos_max < 0) {
        return 0;
    }
    return tokens.has_media() ? (int) tokens.n_tokens_below_pos(pos_max + 1)
                              : std::min<int>((int) pos_max + 1, (int) tokens.size());
}

static int wt_pos_of(const server_tokens & tokens, int n) {
    return tokens.has_media() ? (int) tokens.n_pos_of((size_t) std::max(n, 0)) : n;
}

// a tip record from a seat, in pieces of --cache-tier-wt-stage-mib when it is over that. Only a caller that may wait
// for each piece to land takes the pieces (`wait_pieces`); the others are told "not now" and nothing is staged.
// True when the record was staged
static bool prompt_write_tip_groups(server_prompt_cache & prompt_cache, llama_context * ctx_tgt, llama_context * ctx_dft,
        llama_seq_id seq_id, const server_prompt & prompt, const std::vector<cache_group_id> & groups_in,
        const std::vector<cache_group_id> & draft_in, int ckpt_tokens, int recorded_ckpt, bool wait_pieces) {
    std::vector<cache_group_id> groups = groups_in;
    std::vector<cache_group_id> draft  = draft_in;

    const int n     = (int) prompt.tokens.size();
    const int limit = prompt_cache.group_tokens > 0 ? n / prompt_cache.group_tokens + 2 : 2;

    for (int piece = 0; piece < limit; ++piece) {
        std::vector<cache_group_id> groups_out;
        std::vector<cache_group_id> draft_out;
        server_prompt_cache::wt_record rec;

        const size_t staged = prompt_cache.write_through_groups(prompt, n, groups, ctx_tgt, ctx_dft, seq_id, groups_out,
                /*tail*/ true, 0, -1, draft, &draft_out, &rec, L2_WEAR_EVICT, ckpt_tokens,
                recorded_ckpt, /*chosen_ckpt*/ nullptr, /*split_tail*/ wait_pieces);
        if (staged == 0) {
            return false;
        }
        if (rec.written) {
            return true;
        }

        // a rows-only piece: the next one continues from it once it has landed, so one piece is staged at a time
        groups = std::move(groups_out);
        draft  = std::move(draft_out);
        prompt_cache.wait_writes();
        prompt_cache.poll_writes();
    }

    return false;
}

static bool prompt_state_save(server_prompt_cache & prompt_cache, llama_context * ctx_tgt, llama_context * ctx_dft, llama_seq_id seq_id, const server_prompt & prompt, int n_written = 0,
        const std::vector<cache_group_id> * wt_groups = nullptr, const std::vector<cache_group_id> * wt_draft_groups = nullptr, bool must_save = false,
        int ckpt_tokens = -1, int recorded_ckpt = 0, bool wait_pieces = false) {
    if (prompt.tokens.size() == 0) {
        return false;
    }

    // a write-through file whose write has not been applied yet is not adoptable, and the server thread is
    // what applies it: settle the queue first, so the eviction takes the file instead of copying the rows
    prompt_cache.poll_writes();

    // [ram-first] the disk copy of this very prompt is insurance, not the home: the RAM tier takes the state and
    // the entry names that file, so a restore reads RAM and nothing is written again
    const bool ram_first = prompt_cache.ram_first && prompt_cache.ram_tier;
    if (ram_first && n_written == (int) prompt.tokens.size()) {
        const size_t sz_tgt = llama_state_seq_get_size_ext(ctx_tgt, seq_id, prompt_cache.state_flags());
        const size_t sz_dft = ctx_dft ? llama_state_seq_get_size_ext(ctx_dft, seq_id, prompt_cache.state_flags()) : 0;
        if (auto * cur = prompt_cache.readopt(prompt, sz_tgt, sz_dft)) {
            llama_state_seq_get_data_ext(ctx_tgt, cur->data.main.data(), sz_tgt, seq_id, prompt_cache.state_flags());
            if (ctx_dft) {
                llama_state_seq_get_data_ext(ctx_dft, cur->data.drft.data(), sz_dft, seq_id, prompt_cache.state_flags());
            }
            return true;
        }
    }

    // the rows are already on disk: the entry takes this prompt's metadata and the eviction copies nothing
    // out of the pool a second time
    if (prompt_cache.adopt_disk_copy(prompt, n_written)) {
        return true;
    }

    // the seat's rows are already in the packs up to the last whole window; the tip record names those groups
    // and carries the rows past the boundary itself, so the release copies nothing a group already holds.
    // 0 = nothing to write this way and the whole state below is saved exactly as it always was.
    // A list can predate media that joined later; its windows no longer match the token indices.
    // With the RAM tier off there is no entry to hold the state, so this is the only way to the disk and an empty
    // list means "every window is still to write", not "nothing to write": alloc() refuses a resident entry there
    static const std::vector<cache_group_id> l2_no_groups;

    const std::vector<cache_group_id> & groups_in = wt_groups != nullptr ? *wt_groups : l2_no_groups;

    const bool no_media = !prompt.tokens.has_media();

    // [hold-tip] the state of a conversation leaving its seat is kept in RAM until the conversation itself leaves
    // RAM: a resident entry is what the next turn replaces, and an eviction, the idle clock, an unload or a shutdown
    // writes it once. A conversation with media is written as it leaves instead, and a tier that cannot take the
    // entry (a refusal below) still writes it, since the seat is what it is being taken from
    const bool hold = (prompt_cache.hold_tip || ram_first) && no_media;

    // the seat's rows go to the packs in the configured shape: the grouped shape names its windows, the whole shape
    // writes the state it cannot name. Used by both the seat that has rows already and the tier that refused one.
    // A whole state with media is the RAM tier's to write: its split windows it by position
    const auto write_from_seat = [&]() -> bool {
        if (prompt_cache.record_grouped) {
            return prompt_write_tip_groups(prompt_cache, ctx_tgt, ctx_dft, seq_id, prompt, groups_in,
                        wt_draft_groups != nullptr ? *wt_draft_groups : std::vector<cache_group_id>(),
                        ckpt_tokens, recorded_ckpt, wait_pieces);
        }
        if (!no_media) {
            return false;
        }
        return prompt_cache.write_through(prompt, (int) prompt.tokens.size(), ctx_tgt, ctx_dft, seq_id,
                                          ckpt_tokens, recorded_ckpt, /*chosen_ckpt*/ nullptr,
                                          /*from_seat*/ true) > 0;
    };

    // which writer runs here, in this order. A seat that has written through already has rows in the packs, and the
    // record extends them whatever the shape says. Otherwise the RAM tier takes the state as an entry and nothing
    // reaches the disk, whatever the shape. Only a state the tier refuses (no tier, or over its limit) is written
    // from the seat, in the configured shape: a tier kept from writing what it could hold is wear nothing asked for
    if (wt_groups != nullptr && !hold) {
        if (prompt_write_tip_groups(prompt_cache, ctx_tgt, ctx_dft, seq_id, prompt, groups_in,
                    wt_draft_groups != nullptr ? *wt_draft_groups : std::vector<cache_group_id>(),
                    ckpt_tokens, recorded_ckpt, wait_pieces)) {
            return true;
        }
    }

    // [wear] the disk already covers this conversation, so the release writes only what is past its record, and
    // nothing when the record is as long. A copy taken whole here is what an eviction writes out whole again - one
    // growing conversation on darwin-0 paid 5-8 GiB a turn for a prefix its own records already held
    if (prompt_cache.covered_release && !hold && prompt_cache.groups_enabled(ctx_tgt)) {
        const auto cover = prompt_cache.covered_by(prompt);

        if (cover.covered >= (int) prompt.tokens.size()) {
            SRV_INF(" - L2: %d tokens of this conversation are on disk already, the release writes nothing\n",
                    (int) prompt.tokens.size());
            return true;
        }

        // only when the seat itself is further behind than the disk is: a seat that has written past the record
        // already has a list, and the pass above is the one that continues it
        if (cover.covered > n_written) {
            if (prompt_write_tip_groups(prompt_cache, ctx_tgt, ctx_dft, seq_id, prompt, cover.groups,
                        cover.draft_groups, ckpt_tokens, recorded_ckpt, wait_pieces)) {
                SRV_INF(" - L2: the release wrote only the rows past the record of %d tokens, %d token(s) on disk\n",
                        cover.covered, (int) prompt.tokens.size() - cover.covered);
                return true;
            }
        }
    }

    const size_t cur_size_tgt =           llama_state_seq_get_size_ext(ctx_tgt, seq_id, prompt_cache.state_flags());
    const size_t cur_size_dft = ctx_dft ? llama_state_seq_get_size_ext(ctx_dft, seq_id, prompt_cache.state_flags()) : 0;
    const size_t cur_size = cur_size_tgt + cur_size_dft;

    SRV_TRC(" - saving prompt with length %d, total state size = %.3f MiB (draft: %.3f MiB)\n",
            (int) prompt.tokens.size(), cur_size / (1024.0 * 1024.0), cur_size_dft / (1024.0 * 1024.0));

    if (prompt_cache.ram_tier) {
        auto * cur = prompt_cache.alloc(prompt, cur_size_tgt, cur_size_dft, /*refuse_when_full*/ !must_save);
        if (cur != nullptr) {
            llama_state_seq_get_data_ext(ctx_tgt, cur->data.main.data(), cur_size_tgt, seq_id, prompt_cache.state_flags());
            if (ctx_dft) {
                llama_state_seq_get_data_ext(ctx_dft, cur->data.drft.data(), cur_size_dft, seq_id, prompt_cache.state_flags());
            }

            // [wear] the disk's copy is taken here too, while the rows are still addressable. An entry the RAM tier
            // takes is a serialized state and nothing else: what leaves it later, at the idle clock or at an
            // eviction, can only be written whole, and that is the write that cost a conversation its state on
            // every turn. Writing it from the seat now costs the rows the packs do not hold, once
            if (!hold && prompt_cache.covered_release && prompt_cache.groups_enabled(ctx_tgt) && !prompt_cache.disk_dir.empty()) {
                write_from_seat();
            }

            return true;
        }
    }

    if (ram_first && prompt.batch && prompt_cache.batch_drop) {
        return false; // [ram-first] --cache-tier-batch-drop: a batch conversation the RAM tier cannot take is let go
    }

    return write_from_seat();
}

struct server_slot;

// [seq] One record per live sequence (T2.3). A sequence is a llama_seq_id and the KV cells it holds; a
// seat (server_slot) is a batch position that drives one sequence at a time. The record is what outlives
// the seat:

//
//   RUNNING    seated and the seat is processing          cells + a seat
//   RESIDENT   holds cells under seq_id, nobody decoding    cells, no seat needed - seated-idle (the seat
//              that last drove it still points at it) or unseated (the seat moved on)
//   OFFLOADED  no cells, no id: a yielded generation whose id was needed by someone else, held in
//              data_tgt/data_dft until an id frees up (T2.7 routes this through the prompt cache)
//
// The state is derived from the facts (seq_id, slot, task), never stored.
//
// While a sequence is SEATED its prompt and generation state live in the slot, as they always did; they
// move here when the seat is released and back when one is acquired. The moves are cheap (vectors); the
// KV never moves while the sequence keeps its id - that is the whole point.
//
// Everything reset() clears and seat_acquire() does not restore is silent corruption of a resumed
// generation, visible only as a subtly different completion, so the mid-flight fields mirror reset() exactly.
struct server_sequence {
    llama_seq_id  seq_id = -1;      // -1: OFFLOADED, no cells
    server_slot * slot   = nullptr; // the seat, while seated (idle or running)

    // LRU for eviction: last launch, release or re-seat
    int64_t t_last_used = 0;

    // [hint] the conversation's own hint, carried from the request that last ran on it: the absolute instant
    // its next turn is expected at. 0 not soon, > 0 that instant, -1 unknown. The pool's eviction order reads
    // it, and an instant in the past has expired into "not soon" by itself
    int64_t hint_next_turn_at = -1;

    // valid while UNSEATED; a seated sequence's prompt is slot->prompt
    server_prompt prompt;

    // how far write-through had reached when the seat handed the prompt over; the seat's own count is the
    // live one, this one waits with the prompt and returns on re-seat
    int wt_n_tokens = 0;

    // [wear] a write-through record held back by --cache-tier-wt-delay, carried with the prompt like the cursor above
    int     wt_pending_tokens = 0;
    int64_t wt_pending_due_ms = 0;
    int     wt_ckpt_depth     = 0;   // and the newest checkpoint state the disk holds for it

    // the whole windows the seat had seen at its last write-through pass: the ones it has written fewer than are
    // its backlog, which a pass walks a chunk of; the rest it made whole itself and writes in full
    int wt_n_whole = 0;

    // the row groups of those same tokens, and therefore the window the next snapshot continues at; it
    // travels with wt_n_tokens because both describe the same written point
    std::vector<cache_group_id> wt_groups;

    // the draft's own cursor, in the same store
    std::vector<cache_group_id> wt_draft_groups;

    // tokens the conversation's newest record names
    int wt_n_recorded = 0;
    // [shard] the length of a tip record a takeover or a fallback wrote here: a release at that length adopts it
    int wt_tip_at = 0;

    // mid-flight generation: non-null while a yielded task waits for a seat
    std::unique_ptr<const server_task> task;

    // [park] the task was still prefilling when it left its seat: `prompt` is the prefix of its prompt that
    // is in the state, and the resume goes back through the prompt loop, not the generation loop
    bool in_prefill = false;

    // [restore-slice] a grouped restore is putting this sequence's rows in, slice by slice, between the decode
    // steps. While it is set the sequence is neither this conversation nor empty, so it is in no batch, is never
    // saved to the cache and is never evicted - and only while it is set may the install roll the sequence back:
    // an id that changed hands would lose somebody else's conversation
    bool installing = false;

    // a tip record over --cache-tier-wt-stage-mib went out as its first piece: the rest follow a pass at a time
    bool    pieces_owed        = false;
    int64_t t_release_moved_ms = 0;   // when its pieces last staged something

    // a conversation wants these cells and this one is not on disk yet: it is written in pieces, and the deferred
    // launch is retried once its record has landed. `release_free`: a drain that made no progress gave up
    bool release_owed = false;
    bool release_free = false;

    // OFFLOADED only: the whole KV state, target and draft. A shared buffer, so a flush can hand these bytes to the
    // prompt cache instead of copying them at the one moment a process holds the most of them
    common_state_buf data_tgt;
    common_state_buf data_dft;

    // [host-ram] the prompt cache entry the budget wrote this generation into when it gave the vectors back;
    // 0 means its state is here in the vectors
    uint64_t cache_uid = 0;

    // sampler: repetition penalties, grammar position, RNG
    common_sampler_ptr smpl;

    // generation progress - mirrors reset()
    size_t       last_nl_pos = 0;
    common_chat_input generated;
    bool         has_new_line = false;
    bool         truncated    = false;
    stop_type    stop         = STOP_TYPE_NONE;
    std::string  stopping_word;
    size_t       n_sent_text  = 0;
    llama_tokens generated_tokens;
    std::vector<completion_token_output> generated_token_probs;
    json         lp_entries;
    int32_t      lp_from = -1;
    json         json_schema;
    llama_token  sampled = 0;
    int32_t      n_predict_max = -1;
    int32_t      alora_invocation_start = -1;

    // speculative decoding
    bool                     spec_is_replay = false;
    // [draft-state] the sequence's draft has no rows below the restored target: nothing drafts for it until a
    // prefill fills one (see prompt_load). Kept with the sequence, because the draft that is short is the id's
    bool                     spec_off = false;
    // [spec-adaptive] the draft cap the sequence earned from its own acceptance travels with it across a suspend
    int                      spec_adapt_level = 0;
    int                      spec_adapt_cap   = 0;
    llama_tokens             spec_draft;
    llama_tokens             spec_prompt;
    std::vector<int32_t>     spec_i_batch;
    common_prompt_checkpoint spec_ckpt;
    std::mt19937             spec_synth_rng;

    server_slot_stats     stats;
    std::vector<uint64_t> n_accepted_per_pos;
    std::vector<uint64_t> n_draft_pos_attempt;

    std::vector<common_adapter_lora_info> lora;

    int64_t t_suspended_ms = 0;
    int     n_decoded_at_suspend = 0;

    // [draft-price] the cells the offloaded draft state occupied, measured on the draft's own memory as the state
    // was copied out. The pool counts a sequence in the target's tokens, and a draft model can occupy more cells
    // per token than the target does, so the resume half has nothing else to price that half against.
    size_t  n_cells_dft = 0;

    uint64_t next_yield_at = 0;

    // how many times a restore of the offloaded state has failed. The resume pass retries
    // once and then answers the task instead of dropping it.
    int n_resume_failures = 0;

    // [pool] not before this instant is another resume attempted for this sequence: a wait that costs a pass every
    // pass is a spin, and the backoff doubles per failed attempt. 0 = no wait running
    int64_t t_next_resume_ms = 0;

    bool seated()     const { return slot != nullptr; }
    bool mid_flight() const { return task != nullptr; }
    bool offloaded()  const { return seq_id < 0; }

    // forget the task (cancelled or aborted): what is left is a finished conversation
    void drop_mid_flight() {
        task.reset();
        smpl.reset();
        generated = {};
        generated_tokens.clear();
        generated_token_probs.clear();
        lp_entries = nullptr;
        lp_from    = -1;
        spec_draft.clear();
        spec_prompt.clear();
        spec_i_batch.clear();
        spec_ckpt.clear();
        stats = {};
        n_accepted_per_pos.clear();
        n_draft_pos_attempt.clear();
    }
};


// [divergence] a window of a cached or an incoming prompt as text, escaped so one line stays one line, and
// cut to that line's byte budget by dropping the far end of the window, never the tokens at the seam
static std::string div_tokens_text(const llama_context * ctx, const server_tokens & toks, int lo, int hi, bool keep_end) {
    lo = std::max(lo, 0);
    hi = std::min(hi, (int) toks.size());

    std::string esc;
    for (int i = lo; i < hi; i++) {
        const llama_token t = toks[i];
        const std::string raw = t == LLAMA_TOKEN_NULL ? std::string() : common_token_to_piece(ctx, t);
        for (unsigned char c : raw) {
            if      (c == '\n') esc += "\\n";
            else if (c == '\r') esc += "\\r";
            else if (c == '\t') esc += "\\t";
            else if (c == '\\') esc += "\\\\";
            else if (c == '\'') esc += "\\'"; // the window's own delimiter, so a reader can find its end
            else if (c < 0x20)  esc += string_format("\\x%02x", (int) c);
            else                esc += (char) c;
        }
    }

    const size_t cap = 96; // ~600 bytes is the whole line's budget
    if (esc.size() > cap) {
        esc = keep_end ? "..." + esc.substr(esc.size() - cap) : esc.substr(0, cap) + "...";
    }
    return esc;
}

static std::string div_token_ids(const server_tokens & toks, int lo, int n) {
    std::string out;
    for (int i = lo; i < lo + n && i < (int) toks.size(); i++) {
        out += string_format("%s%d", out.empty() ? "" : " ", (int) toks[i]);
    }
    return out;
}

// What a speculative round costs, measured rather than modelled: the wall ms of a round at a given number of
// verify rows and a given KV depth. A deeper draft adds a row per token to the verify batch and one more draft
// pass, and the step is not linear in rows - at a few rows the weights are read once per row, past a cliff the
// group shares the read - so the cheapest draft per token moves with the concurrency and is not the deepest
struct server_round_cost {
    static constexpr int n_row    = 32; // verify rows in the group
    static constexpr int n_bucket = 32; // how deep the seats are, 8192 tokens per bucket

    // ewma of the round's ms; 0 means this shape has never run
    float ms[n_row][n_bucket] = {};

    static int row_of(int n) {
        if (n < 0) {
            return 0;
        }
        return n < n_row ? n : n_row - 1;
    }

    static int bucket_of(int n_tokens) {
        const int b = n_tokens / 8192;
        return b < n_bucket ? b : n_bucket - 1;
    }

    void add(int n_rows, int n_tokens, float ms_round) {
        float & cell = ms[row_of(n_rows)][bucket_of(n_tokens)];
        cell = cell > 0.0f ? 0.9f * cell + 0.1f * ms_round : ms_round;
    }

    // exact shape or nothing: a marginal cost made of two different shapes is not a price
    float at(int n_rows, int n_tokens) const {
        return ms[row_of(n_rows)][bucket_of(n_tokens)];
    }
};

struct server_slot {
    int id;

    // the llama_seq_id this slot drives in ctx_tgt/ctx_dft (batch, memory, sampler, state, checkpoints, spec).
    // -1 while the seat holds no sequence; always == seq->seq_id otherwise
    llama_seq_id seq_id = -1;

    // [seq] the registry record this seat drives, idle or running; nullptr when it holds none
    server_sequence * seq = nullptr;

    bool bound() const { return seq != nullptr; }

    // [restore-slice] the seat is filling its sequence from a record, in slices. The batch builder never sees a
    // seat without a task, so the restoring seat is out of the batch by that rule alone; what this flag adds is
    // that no other task may take the seat while the install holds it, and that the sequence it holds is not a
    // candidate for eviction or for the cache's idle sweep
    bool installing_restore = false;

    llama_context * ctx_tgt = nullptr;
    llama_context * ctx_dft = nullptr;

    common_memory mem;

    // multimodal
    mtmd_context * mctx = nullptr;
    server_mbatch mbatch;

    struct tts_ctx {
        mtmd_helper::gen_audio ctx;
        std::vector<float> h_state_prompt; // the first h_state after step_prompt done
        const float * h_state;
        llama_token   sampled;
        int32_t       n_decoded;
        bool          stop;
        bool is_supported() const {
            return ctx.valid();
        }
        void reset() {
            ctx.reset();
            h_state_prompt.clear();
            h_state   = nullptr;
            sampled   = LLAMA_TOKEN_NULL;
            n_decoded = 0;
            stop      = false;
        }
    };
    tts_ctx tts;

    // speculative decoding
    common_speculative * spec;

    llama_tokens spec_draft;

    // draft candidates per token in spec_draft; only draft-simple and draft-mtp fill it
    std::vector<std::vector<llama_token_data>> spec_draft_q;
    llama_tokens spec_prompt;
    std::vector<int32_t> spec_i_batch;

    // the verify's second buffers: the round swaps into these instead of moving out, so no buffer loses its capacity
    std::vector<int32_t> spec_i_batch_cur;
    llama_tokens         spec_accepted;
    llama_tokens         spec_ids;
    common_prompt_checkpoint spec_ckpt;
    bool spec_is_replay = false;

    // [draft-heal] acceptance over a rolling window of drafted tokens, per seat. A draft KV that does not track
    // the target rejects every speculative batch, and a seat keeps doing it for every task it takes afterwards
    // (production: 93 tasks over 30 minutes, 57 after one restore). A window below the floor drops the draft
    // and lets it re-warm instead of waiting for a restore to replace it by accident
    int         draft_win_n   = 0;     // drafted tokens in the current window
    int         draft_win_acc = 0;     // of which accepted
    int         draft_after   = 0;     // 1: a heal ran, the window in flight is the re-warm; 2: report the next one
    int         draft_low_windows = 0; // consecutive windows under the floor; survives seat hits on purpose

    // [spec-adaptive] the draft cap this sequence's recent acceptance earned: 0 = the full --spec-draft-n-max,
    // else the literal cap. One rung down per window under 0.25 accepted, one up per window at/above 0.50
    int         spec_adapt_level = 0;
    int         spec_adapt_cap   = 0;

    // [spec-adapt] LLAMA_SPEC_ADAPT: a window of rounds under the threshold decodes serially for a while
    common_spec_adapt spec_serial;

    // [--spec-cost-depth] the shape this seat's last round ran at, so a pick prices one more draft token against
    // a round that happened rather than against a model
    int         cost_last_rows  = 0;
    int         cost_last_draft = 0;

    // [--spec-device-round] this seat reads its round's verdict from the device's own picks. Config, not state:
    // every seat has it, and a round that cannot (a grammar, pre-sampling logprobs, rejection) falls back
    bool        spec_device_round = false;

    // [--spec-device-round-lazy] the round was bound under the lazy rule: the chain is offloaded although the
    // sampler carries a lazy grammar or a budget. spec_round_bound tracks that binding, because the mask can
    // turn on mid-request and the bound chain must be gone before the decode that would need it
    bool        spec_device_round_lazy = false;
    bool        spec_round_bound = false;
    std::string admit;                 // how this conversation reached the seat, for the heal line
    bool        draft_poison_pending  = false; // self-test hook: punch the installed draft's rows once
    int32_t     last_spans_task        = -1;    // the last task whose message spans this seat reported
    int64_t     reprefill_from         = -1;    // the prefix a refused reuse shared with the cached prompt

    // [draft-state] the restored state came without a draft, so this seat drafts nothing: a draft over a hole below
    // its own rows is rejected on every step, and the calls are the only cost speculation still has. A prefill
    // (prompt_clear) or a record that brings its draft clears this
    bool        spec_off = false;

    // [park] this seat resumed a parked prefill: the prefix in `prompt` is reused whatever cache_prompt says
    bool prefill_resumed = false;
    bool pool_waiting = false; // refused admission this tick (pool_admit); the wait is logged once per episode
    std::mt19937 spec_synth_rng;

    // TODO: move members that belong to the task (such as `generated`, `has_new_line`) to task_results_state
    //       see https://github.com/ggml-org/llama.cpp/pull/18283#issuecomment-3710175837
    std::unique_ptr<const server_task> task;
    std::unique_ptr<const server_task> task_prev; // used for debugging

    // used to determine the slot that has been used the longest
    int64_t t_last_used = -1;

    // [deadline] when the current occupant took the seat (launch or resume): the one that has had compute the
    // longest is the one a sequence past its suspension deadline takes the seat from
    int64_t t_seated_us = 0;

    // generation props
    int32_t n_ctx   = 0;  // context size per slot
    int32_t n_keep  = 0;
    int32_t i_batch = -1;

    // effective generation limit for the current task, -1 means unlimited
    int32_t n_predict_max = -1;

    size_t last_nl_pos = 0;

    common_chat_input generated;
    std::string  debug_generated_text;
    llama_tokens generated_tokens;
    size_t n_sent_text = 0; // number of sent text character (i.e. handle partial UTF-8 on streaming)

    std::vector<completion_token_output> generated_token_probs;

    // [prompt-logprobs] one entry per prompt token from lp_from on, null where its row was not scored; lp_rows are
    // the rows of the batch being built that are scored (batch index, prompt index of the row)
    json    lp_entries;
    int32_t lp_from = -1;
    std::vector<std::pair<int32_t, int32_t>> lp_rows;

    bool has_next_token = true;
    bool has_new_line   = false;
    bool truncated      = false;

    stop_type stop;

    std::string stopping_word;

    server_loop_guard loop_guard;

    // state
    slot_state state = SLOT_STATE_IDLE;

    server_prompt prompt;

    // how far this seat's prompt has been written through to the disk tier; the seat owns it because during
    // prefill the conversation has no cache entry - the KV is in the pool
    int wt_n_tokens = 0;
    // the slot waits for the task of another slot to process the start of the prompt, then copies it
    int     id_slot_donor  = -1;
    int     id_task_donor  = -1;
    int32_t n_tokens_donor = 0;

    // the batch of the prompt ends at this point: a waiting slot copies the state from here, -1 if none
    int32_t n_tokens_split = -1;

    // some cells of the sequence may belong to another slot too, they must not be shifted
    // set on both slots by copy_prefix_to(), stays until the sequence is removed
    bool shares_cells = false;
    // KV preemption: tokens to recompute, the state to go back to and the number of releases seen when it was paused
    // the checkpoints stay valid, the recompute makes the same tokens
    llama_tokens preempt_tokens;
    decltype(server_prompt::checkpoints) preempt_checkpoints;
    slot_state   preempt_state = SLOT_STATE_IDLE;
    uint64_t     preempt_epoch = 0;

    // [wear] a write-through record held back by --cache-tier-wt-delay: the length it would be written at, and when
    // its clock runs out. A newer record replaces it and restarts the clock; 0 tokens = nothing waiting
    int     wt_pending_tokens = 0;
    int64_t wt_pending_due_ms = 0;

    // [wear] the depth of the newest checkpoint state this conversation has written to the disk tier, which is
    // where --cache-tier-ckpt-tokens counts its next interval from. 0 = none yet
    int     wt_ckpt_depth = 0;

    // the groups covering those tokens, in window order. Empty unless --cache-tier-group-tokens is set
    std::vector<cache_group_id> wt_groups;

    // the same cursor for the draft model's rows, which are their own groups in the same store
    std::vector<cache_group_id> wt_draft_groups;

    // tokens the conversation's newest record names, which is where the next one starts counting from
    int wt_n_recorded = 0;
    // [shard] the length of a tip record a takeover or a fallback wrote here: a release at that length adopts it
    int wt_tip_at = 0;

    // [shard] a takeover in progress: the old owner's directory and the record this seat was restored from
    std::string takeover_owner;
    std::string takeover_record;

    // the whole windows seen at the last write-through pass, the line between the backlog and this pass's own windows
    int wt_n_whole = 0;

    bool prompt_save(server_prompt_cache & prompt_cache, bool must_save = false, bool wait_pieces = false) const {
        // [draft-state] a seat that drafts nothing records no draft either: a draft with no rows below the
        // conversation is what a later restore cannot use, so it is left out and the record stays one that a
        // restore can bring whole (see prompt_load)
        //
        // [wear] with --cache-tier-record-at-tip the reply-end record already covers this conversation to its tip, so the
        // release offers the tier the depth that record reached rather than its own window-rounded cursor: that is
        // what makes the file adoptable, and the release then copies nothing a second time
        // a media record is only ever cut at the tip, so its length is one to adopt as well
        const bool adopt     = prompt_cache.record_at_tip || prompt_cache.tip_records || (wt_tip_at > 0 && wt_tip_at == wt_n_recorded) ||
                               prompt.tokens.has_media();
        const int  n_written = adopt ? std::max(wt_n_tokens, wt_n_recorded) : wt_n_tokens;

        return prompt_state_save(prompt_cache, ctx_tgt, spec_off ? nullptr : ctx_dft, seq_id, prompt, n_written,
                wt_groups.empty() ? nullptr : &wt_groups,
                wt_draft_groups.empty() ? nullptr : &wt_draft_groups, must_save,
                prompt_cache.ckpt_tokens, wt_ckpt_depth, wait_pieces);
    }

    // [mover] `not_ready`: the record is being read on the mover thread and the caller must hand the seat back and
    // defer the task. False is a completed attempt - restored, or a miss that prefills
    bool prompt_load(server_prompt_cache & prompt_cache, const server_tokens & tokens, const std::vector<common_adapter_lora_info> & lora_new, size_t cells_avail, size_t n_seqs, bool * not_ready, uint64_t * fetch_key) {
        bool res = prompt_cache.load(prompt, tokens, lora_new, ctx_tgt, ctx_dft, seq_id, not_ready, fetch_key, cells_avail, n_seqs);
        tr_restored = res && prompt_cache.loaded_state ? prompt.n_tokens() : 0;
        tr_peer     = res && prompt_cache.loaded_state && prompt_cache.loaded_from_peer;
        if (res) {
            // [draft-heal] a new admission starts a clean window, and the heal line reports how the conversation
            // reached the seat: lying in it, from a whole-state record, or from row groups
            admit         = "seat";
            draft_win_n   = 0;
            draft_win_acc = 0;
            draft_after   = 0;
            draft_low_windows = 0;
            spec_serial.reset();

            // only a load that installed a state says where the seat's written point is: one that installed nothing
            // leaves the KV as it was, and the cursor describing it has to stay put, or the next boundary
            // re-extracts the whole conversation on the server thread to write nothing new
            if (prompt_cache.loaded_state) {
                // a grouped record carries row groups and a whole-state record does not, which is the difference
                // the heal line needs: the two install a draft in different shapes
                admit = prompt_cache.loaded_groups.empty() ? "restore-whole" : "restore-grouped";

                // [draft-state] the target came back but its draft did not: the draft's rows are only ever written
                // by decoding the tokens they stand for, so nothing rebuilds the ones below this seat, and every
                // proposal over that hole is rejected. One line, and this seat drafts nothing until it prefills
                if (prompt_cache.loaded_no_draft && ctx_dft != nullptr) {
                    spec_off = true;
                    SLT_WRN(*this, "the restored record left the draft with no rows below the %d restored: drafting "
                            "is off for this sequence until it is prefilled again (the restore itself stands)\n",
                            prompt.n_tokens());
                } else {
                    spec_off = false;
                }

                // [draft-heal] self-test hook: a draft KV that does not track the target is the one fault a test
                // cannot reach from outside the process - there is no way over HTTP to remove a range of the
                // draft's rows - so the server can punch one itself once the install is done
                draft_poison_pending = getenv("LLAMA_SERVER_DRAFT_HEAL_TEST") != nullptr;

                // those rows are on disk (or came from an entry the seat wrote itself), so the cursor starts where
                // the state starts, not at 0; and when the entry names its groups, that list is part of the written
                // point too: it ends at the cursor unless the record carries a tail, whose rows are on disk as well
                wt_groups = prompt_cache.loaded_groups;
                wt_draft_groups = prompt_cache.loaded_draft_groups;

                // a peer's groups are the peer's: our records name none of them, so our write-through copies the
                // windows into our own store instead of pointing at a pack we do not own
                if (prompt_cache.loaded_from_peer) {
                    wt_groups.clear();
                    wt_draft_groups.clear();
                }

                // a record naming its groups covers whole windows plus a tail shorter than one, so its length is a
                // written point the list can vouch for. One naming none (a slot save, a whole-state spill) holds
                // rows no window names, so the cursor starts at the boundary the list does cover instead.
                // A grouped cursor counts positions; past a media chunk they are fewer than tokens
                const bool grouped = prompt_cache.groups_enabled(ctx_tgt);
                const bool media   = prompt.tokens.has_media();

                wt_n_tokens = grouped
                    ? (int) wt_groups.size() * prompt_cache.group_tokens
                    : prompt.n_tokens();

                // the windows the state arrived with were whole before the seat's first pass: they are the backlog
                wt_n_whole = grouped ? wt_pos_of(prompt.tokens, prompt.n_tokens()) / prompt_cache.group_tokens : 0;

                // the record this came from is the newest one there is. A media record is cut at its tip only
                wt_n_recorded = grouped && !media ? (int) wt_groups.size() * prompt_cache.group_tokens : prompt.n_tokens();
            }

            // a load that installed nothing leaves the KV where it was, so the written point may only survive as
            // far as this request still agrees with that KV: past the shared prefix the rows the cursor names
            // belong to a conversation this prompt never had
            if (!prompt_cache.loaded_state) {
                wt_cut((int) prompt.tokens.get_common_prefix(tokens), prompt_cache.group_tokens);
            }

            prompt_cache.loaded_groups.clear();
            prompt_cache.loaded_draft_groups.clear();
            prompt_cache.loaded_state = false;
        } else {
            SLT_WRN(*this, "%s", "failed to load prompt from cache\n");
        }

        return res;
    }

    // the seat keeps only its rows below p0: every cursor and list naming a window past it names another
    // conversation's rows, and the next record built on them would restore that session's K/V into this one
    void wt_cut(int p0, int group_tokens) {
        p0 = std::max(p0, 0);
        // the group list is cut by position, the token cursors by token
        const int    p0_pos   = wt_pos_of(prompt.tokens, std::min(p0, (int) prompt.tokens.size()));
        const size_t n_groups = group_tokens > 0 ? (size_t) (p0_pos / group_tokens) : 0;
        if (wt_groups.size() > n_groups) {
            wt_groups.resize(n_groups);
        }
        if (wt_draft_groups.size() > n_groups) {
            wt_draft_groups.resize(n_groups);
        }
        wt_n_tokens = std::min(wt_n_tokens, group_tokens > 0 ? (int) n_groups * group_tokens : p0);
        wt_n_whole  = std::min(wt_n_whole, (int) n_groups);
        if (wt_n_recorded > p0) {
            wt_n_recorded = prompt.tokens.has_media() ? 0 : wt_n_tokens;
        }
        if (wt_pending_tokens > p0) {
            wt_pending_tokens = 0;
            wt_pending_due_ms = 0;
        }
        if (wt_ckpt_depth > p0) {
            wt_ckpt_depth = 0;
        }
    }

    void prompt_clear() {
        SLT_TRC(*this, "clearing prompt with %zu tokens\n", prompt.tokens.size());

        // an unbound seat holds no cells, and seq_rm(-1) would remove everyone's
        if (seq_id >= 0) {
            mem.seq_rm(seq_id, -1, -1);
        }

        prompt_tokens_clear();
    }

    // [restore-slice] the token list and the write cursors go, the cells stay: this seat is being filled from a
    // record, slice by slice, and what its prompt named is a conversation whose rows are on their way in. Clearing
    // the list is what keeps a half-installed sequence unsavable - an empty prompt writes no record - and clearing
    // the cursors keeps a snapshot from naming windows the install has not reached yet
    void prompt_tokens_clear() {
        prompt.clear();
        wt_n_tokens = 0; // the state is gone, so the written point is too
        wt_groups.clear();
        wt_draft_groups.clear();
        wt_n_recorded = 0;
        wt_n_whole = 0;
        wt_pending_tokens = 0; // and so is a record that was waiting to be written from it
        wt_pending_due_ms = 0;
        // [draft-heal] the seat holds no conversation now, so it has no window and no heal to report
        draft_win_n   = 0;
        draft_win_acc = 0;
        draft_after   = 0;
        draft_low_windows = 0;
        spec_serial.reset();
        admit.clear();
        // [draft-state] and its draft is gone with the cells, so the next prompt fills one from the start
        spec_off = false;
        // [spec-adaptive] and the next conversation starts at the full length: the acceptance that earned a
        // shorter one belonged to the conversation that just left
        spec_adapt_level = 0;
        spec_adapt_cap   = 0;

        shares_cells = false;
    }

    // [divergence] why a returning turn kept less of its cached prompt than it had cached: the client
    // re-renders the conversation each turn, and one token of drift inside the previous reply costs every
    // token after it. One line on the miss, at the seam where the two sequences part.
    void log_diverge(const server_tokens & incoming, int lcp) const {
        const int n_cached = (int) prompt.tokens.size();
        // 0 shared is a different conversation, not a conversation that drifted, and a full reuse lost nothing
        if (lcp <= 0 || lcp >= n_cached) {
            return;
        }

        // the reply starts where the previous task's prompt ended; a state that came off the disk carries no
        // such boundary, and then the line says how the conversation reached the seat instead of guessing it
        const int n_reply = task_prev != nullptr ? (int) task_prev->n_tokens() : -1;

        std::string where;
        if (n_reply > 0 && n_reply < n_cached) {
            where = lcp < n_reply
                ? string_format("starts at %d, lcp %d before it", n_reply, n_reply - lcp)
                : string_format("starts at %d, lcp %d inside it", n_reply, lcp - n_reply);
        } else {
            where = string_format("unknown (this seat came %s)", admit.empty() ? "in place" : admit.c_str());
        }

        SLT_INF(*this, "prompt diverges from the cached one at %d of %d tokens: the reply %s | cached before '%s' after '%s' | new before '%s' after '%s' | ids cached %s | new %s\n",
                lcp, n_cached, where.c_str(),
                div_tokens_text(ctx_tgt, prompt.tokens, lcp - 24, lcp, true).c_str(),
                div_tokens_text(ctx_tgt, prompt.tokens, lcp, lcp + 24, false).c_str(),
                div_tokens_text(ctx_tgt, incoming,     lcp - 24, lcp, true).c_str(),
                div_tokens_text(ctx_tgt, incoming,     lcp, lcp + 24, false).c_str(),
                div_token_ids(prompt.tokens, lcp, 8).c_str(),
                div_token_ids(incoming, lcp, 8).c_str());
    }

    std::vector<common_adapter_lora_info> lora;
    int32_t alora_invocation_start = -1;

    // sampling
    json json_schema;

    common_sampler_ptr smpl;

    llama_token sampled = LLAMA_TOKEN_NULL; // in speculative mode, this is the last accepted token

    // for TTS models, this is the embd generated from prev step, decode this to generate next hidden state
    // corresponding to one token position (size = n_embd)
    // for realtime transcription, these are the rows from the last audio stream step (size = n_rows * n_embd)
    std::vector<float> inp_embd;

    // realtime transcription, see SERVER_TASK_TYPE_TRANSCRIBE_RT
    mtmd::audio_stream_ptr audio_stream;
    bool audio_wait = false; // the stream needs more audio before it can produce rows
    std::deque<int64_t> audio_commit_rows; // end row of each non-final commit not yet completed

    // realtime conversation, see SERVER_TASK_TYPE_REALTIME
    std::unique_ptr<server_realtime_slot> rt;

    server_slot_stats stats;

    // accepted tokens per draft position
    // not in server_slot_stats to avoid copying to every task result
    std::vector<uint64_t> n_accepted_per_pos;

    // draft tokens offered at each position. A depth that was never offered has no acceptance and must not be
    // divided by the steps that ran at another depth, so the two counters travel together
    std::vector<uint64_t> n_draft_pos_attempt;

    // [spec-group-depth] decayed per-position offers and acceptances, for the depth the whole group drafts at
    std::vector<float> gd_att;
    std::vector<float> gd_acc;

    std::function<void(int /* id_slot */)>   callback_on_release;
    std::function<void(const server_slot &)> callback_on_reset; // called before reset()

    // [rt-trace] tokens the prompt cache installed at this task's launch, and whether a peer's record
    int64_t tr_restored = 0;
    bool    tr_peer     = false;
    // [metrics-live] called from print_timings_tg() with the window of generation
    // since the last flush (n_delta tokens, t_delta_us), so the throughput gauge
    // reads the live rate during a long generation instead of 0 until reset()
    std::function<void(const server_slot &, uint64_t /* n_delta */, uint64_t /* t_delta_us */)> callback_on_timing;

    // this is for printing timings with slot progress, not part of metrics
    int64_t t_print_last = 0;
    int32_t n_gen_last = 0;

    // [preempt] n_gen at which the --slot-quantum trigger next considers
    // yielding. A threshold, not `n_gen % quantum == 0`: a speculative step
    // advances n_gen by 1 + n_accepted, which steps over multiples of the
    // quantum. 0 = not yet armed for this generation.
    uint64_t next_yield_at = 0;

    // [pool-admit] n_gen this seat must reach before the pool may take it again. Set when a generation is resumed
    // from an offload, so the copy it just cost is paid for by the turn before it is taken twice. 0 = not floored.
    int64_t n_gen_floor = 0;

    // [prefill-fair] the ms at which this prompt last had a chunk in a capped pass. 0 = never, so a prompt that
    // just arrived is served before one that has been passing the pass around. Reset with the seat.
    int64_t t_last_chunk_ms = 0;

    // [srf] the ms at which this prompt was first seen waiting for a chunk. t_last_chunk_ms is 0 until one lands,
    // and a prompt that never had one has been waiting since it arrived - that is the wait shortest-first ages on.
    int64_t t_prompt_start_ms = 0;

    // [srf] the n_prefill_passes at which this prompt started waiting for a chunk, or last got one: ageing counts
    // the capped passes it was passed over, which a long pass does not exhaust. -1 = not seen yet
    int64_t p_prompt_wait_base = -1;

    // [divergence-checkpoint] token count at which the current prompt diverged from the cached one
    // while no checkpoint sat at or below it; the re-prefill breaks a batch there and pins a
    // checkpoint, so the next prompt sharing that prefix restores instead of re-prefilling.
    // -1: none pending
    int64_t divergence_n = -1;

    // [in-pass checkpoint] checkpoints taken at a depth inside the batch being decoded, filled from its snapshots
    struct snap_pending_t {
        std::shared_ptr<common_prompt_checkpoint> ckpt;
        llama_pos pos; // the position of the checkpoint's last token
        int32_t   row; // that token's index in the batch
    };
    std::vector<snap_pending_t> snap_pending;

    // [balanced ub] the batch layout the unbalanced flow would take, carried across batches so that every
    // checkpoint decision sees the segment it would have seen. Valid only while prompt.n_tokens() == at
    struct bal_state_t {
        int     id_task   = -1;
        int64_t at        = -1;
        int64_t g_start   = 0;  // start of the unbalanced batch
        int64_t g_fill    = 0;  // where it would end full
        int32_t g_virt    = 0;  // its in-pass breaks so far
        int64_t g_seg     = 0;  // start of the current checkpoint segment
        int64_t next      = -1; // end of a segment already decided: the next boundary
        bool    next_phys = false;
    };
    bal_state_t bal;

    void reset() {
        SLT_DBG(*this, "%s", "\n");

        bal = {};

        spec_is_replay = false;
        prefill_resumed = false;
        pool_waiting   = false;
        divergence_n   = -1;

        last_nl_pos    = 0;
        generated      = {};
        has_new_line   = false;
        truncated      = false;
        stop           = STOP_TYPE_NONE;
        stopping_word  = "";
        n_sent_text    = 0;
        loop_guard.reset();

        id_slot_donor  = -1;
        id_task_donor  = -1;
        n_tokens_donor = 0;
        n_tokens_split = -1;

        if (can_speculate()) {
            spec_draft.clear();
            spec_i_batch.clear();
            spec_ckpt.clear();
        }
        generated_tokens.clear();
        generated_token_probs.clear();
        lp_entries = nullptr;
        lp_from    = -1;
        lp_rows.clear();
        json_schema = json();

        preempt_tokens.clear();
        preempt_checkpoints.clear();

        task_prev = std::move(task);
        task.reset();

        // note: callback_on_reset() must have run before this, see release()
        stats = {};
        n_accepted_per_pos.clear();
        gd_att.clear();
        gd_acc.clear();
        next_yield_at = 0;
        n_gen_floor   = 0;
        t_last_chunk_ms = 0;
        t_prompt_start_ms = 0;
        p_prompt_wait_base = -1;

        n_predict_max = -1;

        if (seq_id >= 0) {
            llama_set_sampler(ctx_tgt, seq_id, nullptr);
        }

        spec_round_bound = false;

        // clear alora start
        alora_invocation_start = -1;

        // clear multimodal state
        mbatch = {};

        tts.reset();

        audio_stream.reset();
        audio_wait = false;
        audio_commit_rows.clear();
        inp_embd.clear();
        rt.reset();
    }

    // The same decision sampler_bind() makes at launch, for a decode inside the task: the round's own verdict,
    // nothing masking right now, and the request did not ask for the backend itself (that binding is not ours)
    bool spec_round_bound_wanted(const server_task & t) const {
        if (!spec_device_round_lazy || !smpl || !t.need_sampling()) {
            return false;
        }
        if (t.params.sampling.backend_sampling) {
            return false;
        }
        if (t.params.prompt_logprobs >= 0) {
            return false;
        }
        if (t.type == SERVER_TASK_TYPE_TTS) {
            return false;
        }
        if (t.params.sampling.n_probs > 0 && !t.params.post_sampling_probs) {
            return false;
        }
        return common_sampler_backend_sampling(smpl.get(), true);
    }

    // bind the chain the round asked for, not the request: the verdict is the device's while no mask is on. The
    // launch path below sets the same state; this is the mid-task half, used when a mask that paused the round ends
    void round_bind() {
        spec_round_bound = true;
        common_sampler_set_backend_masks_lazy(smpl.get(), true);
        llama_set_sampler(ctx_tgt, seq_id, common_sampler_get(smpl.get()));
    }

    // Bind the backend sampler for `t`, or unbind it. reset() nulls the binding,
    // so both a fresh launch and resume() have to redo it - a resumed slot that
    // skipped this silently fell back to CPU sampling under --backend-sampling.
    void sampler_bind(const server_task & t) {
        llama_sampler * backend = nullptr;

        // a bind is a fresh verdict on the masks: the lazy flag travels with the binding it belongs to, and
        // nothing written before this point survives it
        spec_round_bound = false;
        common_sampler_set_backend_masks_lazy(smpl.get(), false);

        if (t.need_sampling() && smpl) {
            const bool need_pre_sample_logits = t.params.sampling.n_probs > 0 && !t.params.post_sampling_probs;

            bool use_backend_sampling = t.params.sampling.backend_sampling;

            // [prompt-logprobs] a bound chain caps the outputs of its sequence, the scored prompt rows go past it
            use_backend_sampling &= t.params.prompt_logprobs < 0;

            // the round asks for device sampling even when the request did not: a speculative round costs a
            // vocab of logits per verify row on the host. The sampler's own veto still wins - a grammar or a
            // reasoning budget masks the distribution host-side, and a chain bound then would pick a token
            // that mask never saw. Under the lazy rule only a mask that is on right now vetoes
            use_backend_sampling |= spec_device_round && common_sampler_backend_sampling(smpl.get(), spec_device_round_lazy);

            // TODO: getting pre sampling logits is not yet supported with backend sampling
            use_backend_sampling &= !need_pre_sample_logits;

            // TODO: check verify if this actually works with TTS
            use_backend_sampling &= t.type != SERVER_TASK_TYPE_TTS;

            if (use_backend_sampling) {
                backend = common_sampler_get(smpl.get());

                // the round's binding, not the request's own flag: only then does a grammar or a budget sit
                // in this sampler beside the picks, and common_sampler_sample has to read the state as one
                // that knows why (it answers with the host chain whenever a mask is on)
                spec_round_bound = spec_device_round_lazy && !t.params.sampling.backend_sampling;
                common_sampler_set_backend_masks_lazy(smpl.get(), spec_round_bound);
            }
        }

        llama_set_sampler(ctx_tgt, seq_id, backend);
    }

    void init_sampler() const {
        common_sampler_reset(smpl.get());

        if (!task->need_sampling()) {
            return;
        }

        const int64_t t_start = ggml_time_us();

        int n_text = 0;

        for (int i = 0; i < (int) prompt.tokens.size(); i++) {
            const llama_token id = prompt.tokens[i];

            if (id != LLAMA_TOKEN_NULL) {
                common_sampler_accept(smpl.get(), id, false);
                n_text++;
            }
        }

        SLT_TRC(*this, "init sampler, took %0.2f ms, tokens: text = %d, total = %d\n",
                (ggml_time_us() - t_start) / 1000.0, n_text, (int) prompt.tokens.size());
    }

    bool need_embd() const {
        GGML_ASSERT(task);
        return task->need_embd();
    }

    bool can_split() const {
        GGML_ASSERT(task);
        // a decision over a non-causal context reads the whole prompt in one batch
        if (task->type == SERVER_TASK_TYPE_DECISION && !llama_get_causal_attn(ctx_tgt)) {
            return false;
        }
        // MTP supports splitting - uses task->need_embd() not need_embd()
        if (!task->need_embd()) {
            return true;
        }
        // if the context does not have a memory module then all embeddings have to be computed within a single ubatch
        if (!llama_get_memory(ctx_tgt)) {
            return false;
        }
        // the spans of a batch are lost when the next one is decoded
        if (!task->pool.span.empty()) {
            return false;
        }
        // context can be chunked/split if the pooling type is LAST
        const auto pooling = llama_pooling_type(ctx_tgt);
        if (pooling == LLAMA_POOLING_TYPE_LAST) {
            return true;
        }
        // causal rerankers read the last token and have a KV cache, so they can also be chunked/split.
        if (pooling == LLAMA_POOLING_TYPE_RANK && llama_get_causal_attn(ctx_tgt)) {
            return true;
        }
        // a decision task reads its outputs from the last batch
        if (task->type == SERVER_TASK_TYPE_DECISION) {
            return true;
        }
        return false;
    }

    // set the span and attn scope of the last entry from prompt token i
    void set_batch_span(server_batch & batch, int32_t i) const {
        const auto & decision = task->decision;
        if (!decision.span.empty() && decision.span[i] != 0) {
            batch.set_span(batch.size() - 1, decision.span[i], decision.span_types[decision.span[i] - 1]);
        }
        if (!decision.attn_scope.empty()) {
            batch.set_attn_scope(batch.size() - 1, decision.attn_scope[i]);
        }
        if (!task->pool.span.empty() && task->pool.span[i] != 0) {
            batch.set_span(batch.size() - 1, task->pool.span[i], LLAMA_POOL_SPAN_TYPE_DEFAULT);
        }
    }

    bool can_batch_with(server_slot & other_slot) const {
        GGML_ASSERT(task);

        // span ids are per batch, the spans of two tasks would mix
        if (!task->decision.span.empty() || !other_slot.task->decision.span.empty() ||
            !task->pool.span.empty()     || !other_slot.task->pool.span.empty()) {
            return false;
        }

        // lfm3 d1 has no memory, its prompt is read as one flat ubatch and the short convs would mix the sequences
        // TODO: batch them along the sequence dimension, this needs ubatches of sequences with unequal lengths
        if (task->decision.no_batching || other_slot.task->decision.no_batching) {
            return false;
        }

        return task->type == other_slot.task->type
            && inp_embd.size() == other_slot.inp_embd.size()
            && are_lora_equal(lora, other_slot.lora);
    }

    // returns -1 if the generation is limitless
    int32_t n_remaining() const {
        return n_predict_max == -1 ? -1 : n_predict_max - (int32_t) stats.n_gen;
    }

    bool has_budget() const {
        return n_predict_max == -1 || n_remaining() > 0;
    }

    bool is_processing() const {
        return state != SLOT_STATE_IDLE;
    }

    bool can_speculate() const {
        return !!spec;
    }

    // at temp 0 both p and q are point masses, so rejection is the same as sample-and-match
    bool use_spec_rejection() const {
        return task && task->params.sampling.temp > 0.0f;
    }

    void add_token(const completion_token_output & token) {
        if (!is_processing()) {
            SLT_WRN(*this, "%s", "slot is not processing\n");
            return;
        }

        generated_token_probs.push_back(token);
    }

    int get_n_draft_max() const {
        GGML_ASSERT(task);

        if (!can_speculate()) {
            return 0;
        }

        // determine the max draft that fits the current slot state
        // note: slot.prompt is not yet expanded with the `id` token sampled above
        //       also, need to leave space for 1 extra token to allow context shifts
        int n_draft_max = n_ctx - prompt.n_tokens() - 2;

        if (n_remaining() > 0) {
            n_draft_max = std::min(n_draft_max, n_remaining() - 1);
        }

        SLT_DBG(*this, "max possible draft: %d\n", n_draft_max);

        return n_draft_max;
    }

    // add sampled token of this slot to the batch, optionally add the speculative draft tokens if any
    void handle_last_sampled_token(server_batch & batch) {
        // self-test hook: LLAMA_SERVER_UNBIND_TEST=N[:seat] drops this seat's backend sampler N generated
        // tokens into the reply. A request that stops backend sampling mid-flight is a state transition with
        // no test of its own, and the lazy rounds depend on it (tests/unit/test_backend_unbind.py)
        if (const char * e = getenv("LLAMA_SERVER_UNBIND_TEST")) {
            static const int at   = atoi(e);
            const char * colon = strchr(e, ':');
            const int    seat  = colon != nullptr ? atoi(colon + 1) : -1;

            if (at > 0 && (int) stats.n_gen == at && (seat < 0 || seat == id) && seq_id >= 0) {
                SLT_INF(*this, "unbind-test: dropping the backend sampler after %d tokens\n", at);
                llama_set_sampler(ctx_tgt, seq_id, nullptr);
            }
        }

        // a lazy round's binding outlives its masks: an accept can wake the grammar or start the budget
        // forcing, and the bound chain picks without the mask the host chain now applies. Unbind before the
        // decode that batch feeds - the host path runs as today for the rest of the request
        if (spec_round_bound && !common_sampler_backend_sampling(smpl.get(), true)) {
            llama_set_sampler(ctx_tgt, seq_id, nullptr);
            spec_round_bound = false;
        } else if (!spec_round_bound && task && spec_round_bound_wanted(*task)) {
            // and the round comes back: a mask that ends (a budget done forcing, a grammar finished with its
            // segment) leaves nothing masking, so the next decode's verdict is the device's again
            round_bind();
        }

        bool add_ok = true;
        // the audio stream has no token before the first step, track the position with a dummy token
        const llama_token tok_track = sampled == LLAMA_TOKEN_NULL ? 0 : sampled;
        if (spec_draft.empty()) {
            // no speculative decoding
            i_batch = batch.size();

            if (!inp_embd.empty()) {
                const int32_t n_rows = (int32_t) inp_embd.size() / batch.n_embd;
                GGML_ASSERT((int32_t) inp_embd.size() == n_rows * batch.n_embd);
                i_batch = batch.size() + n_rows - 1;
                for (int32_t i = 0; i < n_rows; i++) {
                    // text embeddings broadcast the same position across the M-RoPE sections
                    const llama_pos p = prompt.tokens.pos_next();
                    const llama_pos pos[GGML_MROPE_SECTIONS] = { p, p, p, 0 };
                    add_ok &= batch.add_embd(seq_id, inp_embd.data() + (size_t) i * batch.n_embd, pos, i == n_rows - 1, false);
                    if (i < n_rows - 1) {
                        prompt.tokens.push_back(tok_track);
                    }
                }
                if (audio_stream) {
                    inp_embd.clear(); // rows are consumed, the next step produces new ones
                }
            } else {
                add_ok &= batch.add(seq_id, sampled, prompt.tokens.pos_next(), true, false);
            }

            SLT_DBG(*this, "slot decode token, id=%d, n_ctx = %d, n_tokens = %d, truncated = %d\n",
                    sampled, n_ctx, prompt.n_tokens(), truncated);
        } else {
            SLT_DBG(*this, "generate_draft: id=%d, #tokens=%zu, #draft=%zu, pos_next=%d\n",
                    sampled, prompt.tokens.size(), spec_draft.size(), prompt.tokens.pos_next());

            GGML_ASSERT(spec_i_batch.empty());

            spec_i_batch.push_back(batch.size());
            for (size_t i = 0; i < spec_draft.size(); i++) {
                spec_i_batch.push_back(batch.size() + i + 1);
            }

            auto pos0 = prompt.tokens.pos_next();

            add_ok &= batch.add(seq_id, sampled, pos0++, true, false);
            for (auto token : spec_draft) {
                add_ok &= batch.add(seq_id, token, pos0++, true, false);
            }
        }

        GGML_ASSERT(add_ok && "batch must be large enough to hold the sampled and draft tokens");

        prompt.tokens.push_back(tok_track);
        prompt.tokens.insert(spec_draft);
    }

    // [seq] Hand the seat back and leave the sequence where it is: the cells stay under seq_id, the record
    // keeps the id, nothing is copied (T2.4). An idle seat moves its prompt into the record; a generating
    // seat moves the mid-flight state too, so a later seat_acquire() produces the identical continuation -
    // which is why the field list mirrors reset() exactly. Never during prefill: the prompt is only half in
    // the KV, so that returns false and changes nothing.
    bool seat_release() {
        GGML_ASSERT(seq && seq->slot == this);

        // [park] a prefill can leave too: what is in the KV is the prompt's first prompt.n_tokens() tokens
        // (the batch's pending ones were cut off by slot_drop_pending), a state the prompt loop resumes from
        // exactly as it continues a cached prefix
        // (SLOT_STATE_DONE_PROMPT is a prefill whose last chunk is in the batch: once that is cut off it is
        // a prefill again) [park] STARTED is a prefill too: a resumed one must come back through the prompt
        // loop, not the generation one
        const bool in_prefill = state == SLOT_STATE_PROCESSING_PROMPT || state == SLOT_STATE_DONE_PROMPT ||
                                state == SLOT_STATE_STARTED;

        if (is_processing() && ((state != SLOT_STATE_GENERATING && !in_prefill) || !task)) {
            return false;
        }

        server_sequence & s = *seq;

        const bool mid_flight = is_processing();

        s.in_prefill = mid_flight && in_prefill;

        // the backend sampler binding belongs to the id; seat_acquire() or the next launch on this id re-binds it
        llama_set_sampler(ctx_tgt, seq_id, nullptr);

        s.prompt = std::move(prompt);   // move-only: server_tokens deletes copy-assign
        prompt.clear();
        prompt.tokens.has_mtmd = mctx != nullptr;

        s.wt_n_tokens = wt_n_tokens;    // the written point belongs to the conversation, not the seat
        wt_n_tokens   = 0;
        s.wt_groups   = std::move(wt_groups);
        wt_groups.clear();
        s.wt_draft_groups = std::move(wt_draft_groups);
        wt_draft_groups.clear();
        s.wt_n_recorded = wt_n_recorded;
        wt_n_recorded   = 0;
        s.wt_tip_at     = wt_tip_at;
        wt_tip_at       = 0;
        s.wt_ckpt_depth = wt_ckpt_depth;   // and where the checkpoint interval has got to
        wt_ckpt_depth   = 0;
        s.wt_n_whole  = wt_n_whole;
        wt_n_whole    = 0;
        s.wt_pending_tokens = wt_pending_tokens;   // a held record travels with the conversation too
        s.wt_pending_due_ms = wt_pending_due_ms;
        wt_pending_tokens   = 0;
        wt_pending_due_ms   = 0;

        if (mid_flight) {
            // a clone, not a move: llama_set_sampler() initializes a backend sampler chain and asserts on a second
            // init, and seat_acquire() binds again. The clone starts uninitialized and carries the sampling state
            // (repetition penalties, grammar position, RNG) - without it the continuation diverges on identical KV
            s.smpl.reset(common_sampler_clone(smpl.get()));
            s.last_nl_pos            = last_nl_pos;
            s.generated              = std::move(generated);
            s.has_new_line           = has_new_line;
            s.truncated              = truncated;
            s.stop                   = stop;
            s.stopping_word          = stopping_word;
            s.n_sent_text            = n_sent_text;
            s.generated_tokens       = generated_tokens;
            s.generated_token_probs  = generated_token_probs;
            s.lp_entries             = std::move(lp_entries);
            s.lp_from                = lp_from;
            s.json_schema            = json_schema;
            s.sampled                = sampled;
            s.n_predict_max          = n_predict_max;
            s.alora_invocation_start = alora_invocation_start;
            s.spec_is_replay         = spec_is_replay;
            s.spec_off               = spec_off;
            s.spec_adapt_level       = spec_adapt_level;
            s.spec_adapt_cap         = spec_adapt_cap;
            s.spec_draft             = spec_draft;
            s.spec_prompt            = spec_prompt;
            s.spec_i_batch           = spec_i_batch;
            s.spec_ckpt              = spec_ckpt;
            s.spec_synth_rng         = spec_synth_rng;
            s.stats                  = stats;
            s.n_accepted_per_pos     = n_accepted_per_pos;
            s.n_draft_pos_attempt    = n_draft_pos_attempt;
            s.lora                   = lora;
            s.n_decoded_at_suspend   = (int) stats.n_gen;
            s.next_yield_at          = next_yield_at;
            s.t_suspended_ms         = ggml_time_ms();
            s.task                   = std::move(task);
        }

        s.slot        = nullptr;
        s.t_last_used = ggml_time_us();

        seq    = nullptr;
        seq_id = -1;

        if (mid_flight) {
            if (s.in_prefill) {
                SLT_INF(*this, "parked at %d of %d prompt tokens (sequence %d stays resident, zero copy)\n",
                        s.prompt.n_tokens(), s.task->n_tokens(), s.seq_id);
            } else {
                SLT_INF(*this, "suspended after %d generated tokens (sequence %d stays resident, zero copy)\n",
                        s.n_decoded_at_suspend, s.seq_id);
            }

            // hand the seat back WITHOUT release(): task has already moved out, and callback_on_reset() must
            // NOT run - it publishes a FINISHED generation's stats. seat_acquire() restores `stats`; the final
            // release() counts them once.
            state = SLOT_STATE_IDLE;
            t_last_used = ggml_time_us();
            reset();
            callback_on_release(id);
        }

        return true;
    }

    // [seq] Drive `s` from this seat, the inverse of seat_release(). The seat must be idle and unbound, `s`
    // unseated and holding an id. A finished record is just re-seated (its next task goes through the normal
    // launch); a mid-flight one resumes generating where it stopped. No KV moves.
    void seat_acquire(server_sequence & s) {
        GGML_ASSERT(!seq && !is_processing());
        GGML_ASSERT(!s.seated() && !s.offloaded());

        seq    = &s;
        seq_id = s.seq_id;

        s.slot        = this;
        s.t_last_used = ggml_time_us();

        prompt = std::move(s.prompt);
        s.prompt.clear();
        prompt.tokens.has_mtmd = mctx != nullptr;

        // what the sequence brought to the seat, before any reuse touches it: a conversation restored with four
        // states and seated with one lost them on the way here, and nothing else says so at INFO
        if (!prompt.checkpoints.empty()) {
            std::string depths;
            for (const auto & c : prompt.checkpoints) {
                depths += string_format("%s[n=%" PRId64 " task %d]", depths.empty() ? "" : " ", c->n_tokens, c->id_task);
            }
            SLT_INF(*this, "seated with %d checkpoint state(s) of %d tokens:%s\n",
                    (int) prompt.checkpoints.size(), prompt.n_tokens(), depths.c_str());
        }

        wt_n_tokens   = s.wt_n_tokens;  // and it comes back with the prompt it describes
        s.wt_n_tokens = 0;
        wt_groups     = std::move(s.wt_groups);
        s.wt_groups.clear();
        wt_draft_groups   = std::move(s.wt_draft_groups);
        s.wt_draft_groups.clear();
        wt_n_recorded = s.wt_n_recorded;   // and the record the conversation's rows were named by
        s.wt_n_recorded = 0;
        wt_tip_at     = s.wt_tip_at;
        s.wt_tip_at   = 0;
        wt_ckpt_depth = s.wt_ckpt_depth;
        s.wt_ckpt_depth = 0;
        wt_n_whole    = s.wt_n_whole;
        s.wt_n_whole  = 0;
        wt_pending_tokens = s.wt_pending_tokens;   // and a record that was waiting to be written from it
        s.wt_pending_tokens = 0;
        wt_pending_due_ms = s.wt_pending_due_ms;
        s.wt_pending_due_ms = 0;

        if (!s.mid_flight()) {
            // [spec-adaptive] a new conversation gets a clean slate: the cap the previous occupant earned
            // belongs to the conversation that just left, and its acceptance says nothing about this one
            spec_adapt_level = 0;
            spec_adapt_cap   = 0;
            return;
        }

        last_nl_pos            = s.last_nl_pos;
        generated              = std::move(s.generated);
        has_new_line           = s.has_new_line;
        truncated              = s.truncated;
        stop                   = s.stop;
        stopping_word          = s.stopping_word;
        n_sent_text            = s.n_sent_text;
        generated_tokens       = s.generated_tokens;
        generated_token_probs  = s.generated_token_probs;
        lp_entries             = std::move(s.lp_entries);
        lp_from                = s.lp_from;
        json_schema            = s.json_schema;
        sampled                = s.sampled;
        n_predict_max          = s.n_predict_max;
        alora_invocation_start = s.alora_invocation_start;
        spec_is_replay         = s.spec_is_replay;
        spec_off               = s.spec_off;
        spec_adapt_level       = s.spec_adapt_level;
        spec_adapt_cap         = s.spec_adapt_cap;
        spec_draft             = s.spec_draft;
        spec_prompt            = s.spec_prompt;
        spec_i_batch           = s.spec_i_batch;
        spec_ckpt              = s.spec_ckpt;
        spec_synth_rng         = s.spec_synth_rng;
        stats                  = s.stats;
        n_accepted_per_pos     = s.n_accepted_per_pos;
        n_draft_pos_attempt    = s.n_draft_pos_attempt;
        lora                   = s.lora;
        next_yield_at          = s.next_yield_at;

        smpl = std::move(s.smpl);
        task = std::move(s.task);

        // the seat's reset() unbound the backend sampler; bind the restored one
        sampler_bind(*task);

        has_next_token = true;
        t_seated_us    = ggml_time_us();

        if (s.in_prefill) {
            // [park] back to the prompt loop: it finds `prompt` as a prefix of the task's tokens and continues
            // from there, the way it continues any cached prefix
            state = SLOT_STATE_STARTED;
            s.in_prefill = false;
            prefill_resumed = true;

            SLT_INF(*this, "resumed prefill at %d of %d prompt tokens after %" PRId64 " ms parked (sequence %d)\n",
                    prompt.n_tokens(), task->n_tokens(), ggml_time_ms() - s.t_suspended_ms, seq_id);
            return;
        }

        state = SLOT_STATE_GENERATING;

        SLT_INF(*this, "resumed at %d generated tokens after %" PRId64 " ms suspended (sequence %d)\n",
                s.n_decoded_at_suspend, ggml_time_ms() - s.t_suspended_ms, seq_id);
    }


    void release() {
        if (is_processing()) {
            GGML_ASSERT(task);

            SLT_INF(*this, "stop processing: n_tokens = %d, truncated = %d\n", prompt.n_tokens(), truncated);

            t_last_used = ggml_time_us();

            state = SLOT_STATE_IDLE;

            // do not keep context of the child slots - the parent's context is enough
            // nor of the stateless slots - no task ever reuses it - nor of a request that asked for no caching:
            // kept, its state is written to the disk tier and restored for the next one that asks the same
            if (task->is_child() || task->is_stateless() || audio_stream || task->type == SERVER_TASK_TYPE_REALTIME
                    || (task->type == SERVER_TASK_TYPE_COMPLETION && !task->params.cache_prompt)) {
                prompt_clear();
            }

            // mtmd_helper always re-eval the whole prompt
            if (task->type == SERVER_TASK_TYPE_TTS) {
                prompt_clear();
            }

            callback_on_reset(*this);

            reset();

            callback_on_release(id);
        }
    }

    size_t find_stopping_strings(const std::string & text, const size_t last_token_size, bool is_full_stop) {
        GGML_ASSERT(task);

        size_t stop_pos = std::string::npos;

        for (const std::string & word : task->params.antiprompt) {
            if (word.empty()) {
                continue;
            }

            size_t pos;

            if (is_full_stop) {
                const size_t tmp      = word.size() + last_token_size;
                const size_t from_pos = text.size() > tmp ? text.size() - tmp : 0;

                pos = text.find(word, from_pos);
            } else {
                // otherwise, partial stop
                pos = string_find_partial_stop(text, word);
            }

            if (pos != std::string::npos && (stop_pos == std::string::npos || pos < stop_pos)) {
                if (is_full_stop) {
                    stop           = STOP_TYPE_WORD;
                    stopping_word  = word;
                    has_next_token = false;
                }
                stop_pos = pos;
            }
        }

        return stop_pos;
    }

    void print_timings_tg() {
        if (stats.n_gen < 100) {
            return;
        }

        const int64_t t_now = ggml_time_us();

        if (t_now - t_print_last < 3*1000*1000) {
            return;
        }

        const double n_gen_second     = stats.n_gen_tps();
        const double n_gen_second_win = 1e6 / (t_now - t_print_last) * (stats.n_gen - n_gen_last);

        // [metrics-live] hand the window to the server's rate bucket before advancing the
        // print cursor, so a long reasoning generation is reflected in the throughput
        // gauge while it is still running rather than only after the slot resets
        if (callback_on_timing) {
            callback_on_timing(*this, (uint64_t) (stats.n_gen - n_gen_last), (uint64_t) (t_now - t_print_last));
        }

        t_print_last = t_now;
        n_gen_last = stats.n_gen;

        SLT_INF(*this, "n_gen = %6d, tg = %6.2f t/s, tg_3s = %6.2f t/s\n", (int) stats.n_gen, n_gen_second, n_gen_second_win);
    }

    void print_timings_pp() const {
        const double t_prompt_total = stats.t_prompt_ms();

        if (t_prompt_total < 3000.0) {
            return;
        }

        const double n_prompt_second = stats.n_prompt_tps();
        const double f_progress = task->n_tokens() > 0 ? (double) prompt.n_tokens() / task->n_tokens() : 0.0;

        SLT_INF(*this, "prompt processing, n_tokens = %6d, progress = %.2f, t = %6.2f s / %.2f tokens per second\n",
                (int) stats.n_prompt_processed, f_progress, t_prompt_total / 1e3, n_prompt_second);
    }

    void print_timings() const {
        const double t_prompt_total = stats.t_prompt_ms();
        const double t_gen_total    = stats.t_gen_ms();

        const double t_prompt        = stats.t_prompt_per_token_ms();
        const double n_prompt_second = stats.n_prompt_tps();

        const double t_gen        = stats.t_gen_per_token_ms();
        const double n_gen_second = stats.n_gen_tps();

        SLT_INF(*this,
                "prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                t_prompt_total, (int) stats.n_prompt_processed, t_prompt, n_prompt_second);

        SLT_INF(*this,
                "       eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                t_gen_total, (int) stats.n_gen, t_gen, n_gen_second);

        SLT_INF(*this,
                "      total time = %10.2f ms / %5d tokens\n",
                t_prompt_total + t_gen_total, (int) (stats.n_prompt_processed + stats.n_gen));

        SLT_INF(*this,
                "   graphs reused = %10d\n",
                llama_perf_context(ctx_tgt).n_reused);

        SLT_INF(*this,
                "  graph reallocs = %10d    / %5d        (same size) / (changed size)\n",
                llama_perf_context(ctx_tgt).n_reallocs_same, llama_perf_context(ctx_tgt).n_reallocs_diff);

        const int32_t n_draft_total       = stats.n_draft_tokens;
        const int32_t n_draft_accepted    = stats.n_draft_accepted;
        const int32_t n_draft_verif_steps = stats.n_draft_verif_steps;

        if (n_draft_total > 0) {
            const float  draft_ratio  = (float) n_draft_accepted / n_draft_total;
            const double mean_acc_len = n_draft_verif_steps > 0 ? 1.0 + (double) n_draft_accepted / (double) n_draft_verif_steps : 1.0;

            std::string acceptance_rates_per_pos;
            if (n_draft_verif_steps > 0) {
                for (size_t i = 0; i < n_accepted_per_pos.size(); ++i) {
                    if (i > 0) {
                        acceptance_rates_per_pos += ", ";
                    }
                    acceptance_rates_per_pos += string_format("%.3f", (double) n_accepted_per_pos[i] / (double) n_draft_verif_steps);
                }
            }

            SLT_INF(*this,
                    "draft acceptance = %0.5f (%5d accepted / %5d generated), mean len = %5.2f\n",
                    draft_ratio, n_draft_accepted, n_draft_total, mean_acc_len);
            SLT_TRC(*this,
                    "     acc per pos = (%s)\n", acceptance_rates_per_pos.c_str());

            // [spec-depth] LLAMA_SPEC_DEPTH_STATS=1: accepted / drafted per draft position, and the conditional
            // acceptance of each position given the one before it was accepted
            static const bool depth_stats = [] {
                const char * e = getenv("LLAMA_SPEC_DEPTH_STATS");
                return e != nullptr && atoi(e) != 0;
            }();
            if (depth_stats) {
                std::string line;
                uint64_t prev_acc = 0;
                for (size_t i = 0; i < n_accepted_per_pos.size(); ++i) {
                    const uint64_t acc = n_accepted_per_pos[i];
                    const uint64_t att = i < n_draft_pos_attempt.size() ? n_draft_pos_attempt[i] : 0;
                    // the position is offered only after the one before it was drafted; conditional on acceptance
                    // of the previous one it is acc / prev_acc when every accepted prefix is extended
                    line += string_format(" d%zu %llu/%llu", i + 1, (unsigned long long) acc, (unsigned long long) att);
                    if (i > 0 && prev_acc > 0) {
                        line += string_format(" (%.3f)", (double) acc / (double) prev_acc);
                    }
                    prev_acc = acc;
                }
                SLT_INF(*this, "[spec-depth] accepted/drafted per position:%s\n", line.c_str());
            }
        }

        common_speculative_print_stats(spec);
    }

    json to_json(bool only_metrics = false) const {
        json res;

        res = {
            {"id",            id},
            {"n_ctx",         n_ctx},
            {"speculative",   can_speculate()},
            {"is_processing", is_processing()},
        };

        const auto & ptask = task ? task : task_prev;

        if (ptask) {
            res["id_task"] = ptask->id;
            res["n_prompt_tokens"]           = (int32_t) prompt.tokens.size();
            res["n_prompt_tokens_processed"] = stats.n_prompt_processed;
            res["n_prompt_tokens_cache"]     = stats.n_prompt_cached;
            // [priority] the class this seat's request asked for; only --prefill-priority acts on it
            res["priority"] = ptask->priority ? "batch" : "interactive";
            res["params"] = ptask->params.to_json(only_metrics);
            res["next_token"] = json::array({
                {
                    {"has_next_token", has_next_token},
                    {"has_new_line",   has_new_line},
                    {"n_remain",       n_remaining()},
                    {"n_decoded",      stats.n_gen},
                }
            });

            if (!only_metrics) {
                res["prompt"] = ptask->tokens.detokenize(ctx_tgt, true);
                res["generated"] = generated.empty() ? debug_generated_text : generated.text;
            }
        }

        return res;
    }

    // the other slot continues from the tokens processed so far
    void copy_prompt_to(server_slot & other) const {
        mem.seq_rm(other.id,     -1, -1);
        mem.seq_cp(seq_id, other.seq_id, -1, -1);

        other.prompt = prompt.clone();
        // the copy's written point is not this seat's: its records name nothing yet
        other.wt_cut(0, 0);
    }

    // the other slot continues from the first n_tokens tokens, no data is copied: the cells are shared
    // only for a unified KV cache, see can_share_prompt
    void copy_prefix_to(server_slot & other, int32_t n_tokens, bool exact) {
        mem.seq_rm(other.seq_id, -1, -1);

        other.prompt.tokens = prompt.tokens.clone();
        other.prompt.checkpoints = prompt.checkpoints;

        if (exact || n_tokens == prompt.n_tokens()) {
            // the receiving slot restores the checkpoint before trimming the KV
            mem.seq_cp(seq_id, other.seq_id, -1, -1);
        } else {
            other.prompt.tokens.keep_first(n_tokens);
            mem.seq_cp(seq_id, other.seq_id, 0, other.prompt.tokens.pos_next());
        }

        shares_cells       = true;
        other.shares_cells = true;
    }

    void copy_state_to(server_slot & other) const {
        GGML_ASSERT(state == SLOT_STATE_DONE_PROMPT);

        mem.seq_rm(other.seq_id,     -1, -1);
        mem.seq_cp(seq_id, other.seq_id, -1, -1);

        other.i_batch = i_batch;

        other.stats = stats;

        other.prompt = prompt.clone();
        other.wt_cut(0, 0);
        other.init_sampler();
    }
};

// encode the mtmd chunk at idx, batched with as many of the next chunks as possible
// returns 0 on success
static int encode_mtmd_chunk(const server_slot & slot, server_mbatch & cache, size_t idx) {
    if (cache.contains(idx)) {
        return 0;
    }
    const auto & mctx = slot.mctx;
    const auto & input_tokens = slot.task->tokens;
    const auto & chunk = input_tokens.find_chunk(idx);

    mtmd::batch_ptr mbatch(mtmd_batch_init(mctx));
    int32_t res = mtmd_batch_add_chunk(mbatch.get(), chunk.get());
    GGML_ASSERT(res == 0); // we should never have an empty batch

    // try batching as much as possible
    int n_added = 1;
    size_t idx_cur = idx;
    while (res == 0) {
        auto [next_chunk, next_idx] = input_tokens.find_next_media_chunk(idx_cur);
        if (next_chunk == nullptr) {
            break;
        }
        res = mtmd_batch_add_chunk(mbatch.get(), next_chunk->get());
        if (res == 0) {
            n_added++;
            idx_cur = next_idx;
        }
        SLT_DBG(slot, "try adding media chunk idx = %zu to batch, res = %d\n", next_idx, res);
        // if res != 0, batch is full or chunk is not compatible -> this loop breaks
    }

    // TODO @ngxson : move this log line to debug when it become more stable
    SLT_TRC(slot, "encoding mtmd batch from idx = %zu, n_chunks = %d\n", idx, n_added);

    cache = {};
    res = mtmd_batch_encode(mbatch.get());
    if (res != 0) {
        SLT_ERR(slot, "failed to encode mtmd batch for chunk idx = %zu, res = %d\n", idx, res);
        return -1;
    }

    cache = { std::move(mbatch), idx, idx_cur };
    return 0;
}

// returns 0 on success
// caller need to update prompt.tokens after a successful call to keep track of the processing progress
// note: this is not a member of server_slot because we want to run it inside yield_to_queue
//       slot is passed as const to avoid accidental modification of the slot state
//       some pointers are allowed to be used, they are not used by to_json()
static int process_mtmd_chunk(const server_slot & slot, server_mbatch & mbatch, size_t idx, size_t & n_tokens_out) {
    GGML_ASSERT(slot.mctx);
    const auto & mctx = slot.mctx;
    const auto & input_tokens = slot.task->tokens;
    const auto & chunk = input_tokens.find_chunk(idx);
    if (encode_mtmd_chunk(slot, mbatch, idx) != 0) {
        return -1;
    }

    const llama_pos pos = slot.prompt.tokens.pos_next();
    struct cb_data_t {
        const server_slot & slot;
        server_media media;
    } data = { slot, { mbatch, chunk.get(), pos, mtmd_decode_use_mrope(mctx) } };

    static mtmd_helper_post_decode_range_callback cb = [](int32_t offset, int32_t n, void * user_data) {
        const auto & data = *static_cast<cb_data_t *>(user_data);
        common_batch batch(data.slot.ctx_tgt);
        const size_t width = llama_model_n_embd_inp(llama_get_model(data.slot.ctx_tgt));
        for (int32_t i = 0; i < n; ++i) {
            data.media.add(batch, offset + i, width, data.slot.seq_id, false);
        }
        try {
            return common_speculative_process(data.slot.spec, batch) ? 0 : 1;
        } catch (const std::exception & e) {
            SLT_ERR(data.slot, "failed to process speculative batch: %s\n", e.what());
            return -1;
        }
    };

    llama_pos new_n_past;
    n_tokens_out = mtmd_input_chunk_get_n_tokens(chunk.get());
    return mtmd_helper_decode_batch_chunk(mctx, slot.ctx_tgt, chunk.get(), mbatch.batch.get(), pos, slot.seq_id,
            llama_n_batch(slot.ctx_tgt), &new_n_past, slot.spec ? cb : nullptr, &data);
}

//
// server_context_impl (private implementation)
//

struct server_context_impl {
    friend struct server_context;

public:
    // only use these pointers outside of this class:
    //  - when not in sleeping state
    //  - and, with thread-safe APIs (e.g., tokenizer calls)
    llama_model * model_tgt = nullptr;

    mtmd_context * mctx = nullptr;
    mtmd_helper_cap mtmd_cap = {};
    // note: video_params.ffmpeg_bin_dir points into params_base, which outlives this struct
    mtmd_helper_init_opt init_opt = mtmd_helper_init_opt_default();
    const llama_vocab * vocab = nullptr;

    // prompt of the "asr" chat template, for live ASR
    llama_tokens asr_prompt;

    // its cross attention state is not part of the cached prompt, and it is shared by the slots
    bool is_enc_dec = false;

    bool has_cap_tts() const {
        return mtmd_cap.audio_gen;
    }

    bool has_cap_chat() const {
        return mtmd_cap.chat;
    }

    server_decision_context decision;

    server_queue    queue_tasks;
    server_response queue_results;

    // note: chat_params must not be refreshed upon existing sleeping state
    server_chat_params chat_params;

    server_state_callback_t callback_state = [](server_state, json) -> void {};

    server_context_impl() {
        mtmd_helper_log_set(common_log_default_callback, nullptr);
    }

    ~server_context_impl() {
        if (!sleeping) {
            // destroy() is already called when entering sleeping state
            // we don't call it again here to avoid double free
            destroy();
        }
    }

    server_metrics get_metrics() const {
        return metrics;
    }

    void reset_metrics_bucket() {
        metrics.reset_bucket();
    }

private:
    // note: accessing these fields outside of this class is not thread-safe
    // use server_context methods instead

    common_params params_base;

    // note: keep these alive - they determine the lifetime of the model, context, etc.
    // [expert-tap] declared before llama_init: the context reads it until the context is freed
    std::unique_ptr<server_expert_tap> expert_tap;
    int64_t n_expert_tap_decodes = 0;

    common_init_result_ptr llama_init;

    llama_context * ctx_tgt = nullptr;

    server_batch batch;
    int32_t      n_lp_batch = 0; // [prompt-logprobs] prompt rows scored in the batch being built

    // [layer-yield] see --prefill-yield-layers. A hold tick's batch is a prefill alone: the generating slots step
    // inside its pauses, each step in batch_yield while the prefill's batch stays as llama_decode read it
    server_batch batch_yield;
    bool         yield_hold    = false;
    bool         yield_nested  = false;
    uint64_t     n_yield_steps = 0;
    int64_t      yield_n_pauses_hold = -1;   // the context's pause count when the last hold tick began, -1 if none

    llama_model   * model_dft = nullptr;
    llama_context * ctx_dft   = nullptr;

    common_speculative_init_result_ptr spec_init;

    common_context_seq_rm_type ctx_tgt_seq_rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_NO;

    common_context_seq_rm_type ctx_dft_seq_rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_NO;

    // a new task can wait for a busy slot with the same prompt prefix and copy it, see find_donor()
    bool can_share_prompt = false;

    // the memory has no partial copy: the donor splits its prompt at the end of the shared tokens, see n_tokens_split
    bool share_prompt_exact = false;

    common_speculative_ptr spec;

    // [in-pass checkpoint] snapshots per decode (0 = checkpoints break the batch, as before), and whether the batch
    // being built holds a slot that takes them
    int32_t snap_max_n = -1;
    bool    snap_locked = false;

    // [chunk] the smallest capped prefill chunk: n_ubatch, because the near-end checkpoint 4 + n_ubatch tokens from
    // the tip must stay reachable. LLAMA_PREFILL_CHUNK_BELOW_UB=1 lets --prefill-chunk go below a big -ub where that
    // checkpoint is not taken (a checkpoint grid, no in-pass snapshots, no LLAMA_SERVER_CKPT_UB_TAIL). Default off.
    int32_t prefill_chunk_floor() {
        static const bool below_ub = [] {
            const char * e = getenv("LLAMA_PREFILL_CHUNK_BELOW_UB");
            return e != nullptr && atoi(e) != 0;
        }();
        static const bool ub_tail = getenv("LLAMA_SERVER_CKPT_UB_TAIL") != nullptr;
        const int32_t n_ubatch = (int32_t) llama_n_ubatch(ctx_tgt);
        if (!below_ub) {
            return n_ubatch;
        }
        const bool ok = params_base.prefill_chunk > 0 && params_base.checkpoint_grid > 0 && !ub_tail && snap_max() == 0;
        static bool logged = false;
        if (!logged) {
            logged = true;
            SRV_INF("[chunk] LLAMA_PREFILL_CHUNK_BELOW_UB: %s (prefill chunk %d, n_ubatch %d, grid %d, ub tail %d, "
                    "in-pass snapshots %d)\n", ok ? "chunks may be smaller than n_ubatch" : "declined",
                    params_base.prefill_chunk, n_ubatch, params_base.checkpoint_grid, (int) ub_tail, snap_max());
        }
        return ok ? std::min(n_ubatch, params_base.prefill_chunk) : n_ubatch;
    }

    int32_t snap_max() {
        if (snap_max_n >= 0) {
            return snap_max_n;
        }
        snap_max_n = 0;
        // one ubatch per decode keeps every snapshot of a batch in one graph; the draft must keep no recurrent
        // rows (an MTP layer keeps only KV) and its per-seq state must be readable at a batch row
        const bool dft_rows = ctx_dft == nullptr || llama_snapshot_pos(ctx_dft, -1);
        const bool one_ub = llama_n_batch(ctx_tgt) <= llama_n_ubatch(ctx_tgt);
        const bool by_row = common_speculative_state_by_row(spec.get());
        if (one_ub && dft_rows && by_row) {
            snap_max_n = std::max(0, llama_snapshot_max(ctx_tgt));
        }
        SRV_INF("in-pass checkpoints: %d snapshot(s) per decode%s (one ubatch %d, draft rows only %d, draft state by row %d)\n",
                snap_max_n, snap_max_n == 0 ? ", off: checkpoints break the batch" : "", one_ub, dft_rows, by_row);
        return snap_max_n;
    }

    // LLAMA_CKPT_DUMP_DIR=<dir>: every target checkpoint state as <dir>/ckpt-<n_tokens>.bin, to compare states
    static void ckpt_dump(const common_prompt_checkpoint & c) {
        static const char * dir = getenv("LLAMA_CKPT_DUMP_DIR");
        if (dir == nullptr) {
            return;
        }
        const std::string path = std::string(dir) + "/ckpt-" + std::to_string(c.n_tokens) + ".bin";
        if (FILE * f = fopen(path.c_str(), "wb")) {
            fwrite(c.data_tgt.data(), 1, c.data_tgt.size(), f);
            fclose(f);
        }
    }

    // ask the decode of [off, off + n) for the snapshots its checkpoints need
    void request_snap_checkpoints(int32_t off, int32_t n) {
        std::vector<llama_pos> pos;
        llama_seq_id seq = -1;
        for (auto & slot : slots) {
            for (const auto & e : slot.snap_pending) {
                if (e.row >= off && e.row < off + n) {
                    pos.push_back(e.pos);
                    seq = slot.seq_id;
                }
            }
        }
        if (!pos.empty()) {
            llama_snapshot_request(ctx_tgt, seq, pos.data(), (int32_t) pos.size());
        }
    }

    // after the decode of [off, off + n): fill the checkpoints from its snapshots; one it did not take is dropped
    void fill_snap_checkpoints(int32_t off, int32_t n, bool ok) {
        const auto flags = state_flags(params_base, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        for (auto & slot : slots) {
            int32_t i = 0;
            for (auto it = slot.snap_pending.begin(); it != slot.snap_pending.end(); ) {
                if (ok && (it->row < off || it->row >= off + n)) {
                    ++it;
                    continue; // a later view
                }
                auto & cur = *it->ckpt;
                const bool taken = ok && llama_snapshot_taken(ctx_tgt, i++);
                bool filled = false;
                if (taken) {
                    // [arena] no room for the copy now: the checkpoint is dropped like one the decode did not take
                    try {
                        llama_snapshot_select(ctx_tgt, i - 1);
                        cur.update_tgt(ctx_tgt, slot.seq_id, flags);
                        llama_snapshot_select(ctx_tgt, -1);
                        if (ctx_dft != nullptr) {
                            llama_snapshot_pos(ctx_dft, it->pos);
                            cur.update_dft(ctx_dft, slot.seq_id, flags);
                            llama_snapshot_pos(ctx_dft, -1);
                        }
                        common_speculative_get_state_row(spec.get(), slot.seq_id, it->row - off, cur.data_spec);
                        filled = true;
                    } catch (const common_state_buf_full &) {
                        llama_snapshot_select(ctx_tgt, -1);
                        if (ctx_dft != nullptr) {
                            llama_snapshot_pos(ctx_dft, -1);
                        }
                    }
                }
                if (filled) {
                    ckpt_dump(cur);
                    SLT_TRC(slot, "filled context checkpoint at n_tokens = %" PRId64 " from an in-pass snapshot (%.3f MiB)\n",
                            cur.n_tokens, (float) cur.size() / 1024 / 1024);
                } else {
                    auto & cks = slot.prompt.checkpoints;
                    cks.remove_if([&](const auto & c) { return c.get() == it->ckpt.get(); });
                    SLT_WRN(slot, "dropped the context checkpoint at n_tokens = %" PRId64 ": the decode took no snapshot there\n", cur.n_tokens);
                }
                it = slot.snap_pending.erase(it);
            }
        }
    }

    bool add_bos_token = true;

    int32_t n_ctx; // total context for all clients / slots

    // set to llama_model_n_swa(model)
    // if swa_full is enabled, this is set to 0 to simulate a non-SWA model
    int32_t n_swa;

    // n_swa for server_prompt::get_reuse(): 0 with a recurrent state, which holds one position only
    int32_t n_swa_reuse;
    // the target memory holds state that is a function of the token history rather than
    // per-token entries (a recurrent or hybrid model). such state cannot be shifted along
    // with the KV: after an edit it is only valid up to the point the old and new prompts share
    bool ctx_tgt_has_recurrent_state = false;

    // [seats] the batch positions. Their number FOLLOWS residency (seat_add / seat_shrink): --parallel is the floor,
    // never the governing number. A std::deque because sequences point at their seat and a vector would move every
    // seat on growth.
    std::deque<server_slot> slots;

    // [seq] the sequence registry (T2.3): one record per live sequence in any state. Walked by everything
    // that used to walk `slots` and miss what was not in one: flush, sleep, shutdown, cancel, abort,
    // metrics, eviction. A std::list because seats point into it.
    std::list<server_sequence> seqs;

    // seq_rm/seq_cp on both contexts for records that have no seat
    common_memory seq_mem;

    int trace = 0;        // env: LLAMA_TRACE
    int slots_debug = 0;  // env: LLAMA_SERVER_SLOTS_DEBUG
    int slots_n_diff = 0; // env: LLAMA_SERVER_SLOTS_N_DIFF

    int n_empty_consecutive = 0;

    // [ratio] decode-only batches run since the last prefill batch, while both kinds of work exist
    int n_decode_only = 0;

    // [ratio] ms of forward time spent on decode-only batches since the last batch that carried a prefill chunk;
    // --decode-share-ms pays the generating slots in wall time instead of a count of these batches
    int64_t decode_ms_since_prefill = 0;

    // KV preemption: number of released slots, a paused request retries only after this changes
    uint64_t n_slot_release = 0;

    std::unique_ptr<server_prompt_cache> prompt_cache;

    // [shard] the read-only record endpoints (--cache-tier-serve), and the model's content id, computed once
    std::unique_ptr<cache_vfs_server> cache_serve_srv;
    mutable std::string               content_id_cache;

    server_metrics metrics;

public:
    // [shard] X-Cache-Owner-Now for a request, read on the HTTP thread: "" unless --cache-tier-peer-fallback moved it here
    std::string cache_owner_now(const server_tokens & tokens, std::string & was) const {
        if (!prompt_cache || !prompt_cache->peer_fallback) {
            return std::string();
        }
        return prompt_cache->owner_now_for(tokens, was);
    }

    // [fast-read] the pool's size and the cells its sequences hold, published at the end of every iteration. A
    // scrape during a long prefill otherwise waits for the loop: measured 1.5 s on /slots, which is one batch
    std::atomic<uint32_t> pool_size_pub{0};
    std::atomic<uint32_t> pool_cells_held_pub{0};

    // [priority] the same tally the metrics task answers with, published so a scrape during a long
    // prefill sees the queue the batch is starving instead of zero
    std::atomic<int64_t> prefill_queued_inter_pub{0};
    std::atomic<int64_t> prefill_queued_batch_pub{0};

    // [fast-read] the rest of what those two endpoints carry, as of the last iteration. Copied under live_mtx, and
    // read by an HTTP thread that could not reach the loop within its deadline
    std::mutex  live_mtx;
    server_metrics live_metrics;
    json        live_slots        = json::array();
    int         live_n_idle_slots = 0;
    int         live_n_processing = 0;
    int64_t     live_slots_t_us         = 0;  // when live_slots was last rebuilt
    int         live_slots_n_processing = -1; // the processing count it was rebuilt at
    int         live_n_deferred   = 0;

private:

    // how long /metrics and /slots wait for the loop before answering from the last iteration: long enough that
    // an idle server always answers from live data, short enough to be invisible to a client

    // queued prompt stats - llama_decode() is async, so the timing is only valid after a sync
    // note: kept out of server_metrics, which is copied as-is into the task result
    int64_t  t_decode_start  = 0; // start of the last submitted decode
    int64_t  t_prompt_start  = 0; // start of the oldest queued prompt decode
    uint64_t n_prompt_queued = 0;

    json json_ui_settings = json::object();

    server_slot_sched slot_sched;

    // [rt-sched] this tick's plan, what the built batch actually held, and when the stats were last summarized
    server_rt_sched rt_sched;
    server_rt_plan  rt_plan;
    server_rt_kind  rt_actual      = RT_ALL;
    bool            rt_force_all   = false;
    int64_t         rt_stats_t_us  = 0;

    // [rt-trace] the record of the step under way; admit and holder are what pre_decode_once decided
    std::unique_ptr<server_rt_trace> rt_trace;
    server_rt_trace_rec rt_tr;
    bool    rt_tr_on       = false;
    bool    rt_tr_admit    = true;
    int     rt_tr_holder   = -1;
    int64_t rt_tr_ub_depth = 0;

    std::string model_name; // name of the loaded model, to be used by API
    std::set<std::string> model_aliases; // additional names for the model
    std::set<std::string> model_tags;    // informational tags

    bool sleeping = false;

    int64_t t_last_load_progress_ms = 0;

    // [srf] how many capped prefill passes have been served since the server started: --prefill-max-wait-passes
    // ages a waiting prompt against it
    int64_t n_prefill_passes = 0;

    // [l2-spill] last time the periodic mirror ran, 0 until the first. --cache-tier-spill-seconds drives how often
    int64_t t_last_cache_spill_ms = 0;
    int64_t t_last_mem_log_ms     = 0; // [mem] the once-a-minute memory line
    // [restore-wait] restores the pool refused and deferred, and the two ways one still ends in a prefill
    uint64_t n_restore_waits = 0, n_restore_timeouts = 0, n_install_lost = 0;
    // [release] launches that waited for the sequence they take over to reach the disk, and drains that gave up
    uint64_t n_release_waits = 0, n_release_abandoned = 0;
    int64_t t_last_pool_trim_ms   = 0; // [state-buf-pool] the pass that hands freed slabs back to the OS
    int64_t t_last_host_budget_ms = 0; // [host-ram] the pass that measures live + pooled + staging
    int64_t t_last_abandon_ms     = 0; // [pool-suspend] the pass that frees copies nobody resumed
    int     n_host_ram_over       = 0; // [host-ram] consecutive passes over the budget: one spike must not shed
    bool    n_host_ram_stalled    = false; // [host-ram] the last over-budget pass could give nothing back
    int64_t t_last_suspend_over_ms = 0; // [pool-suspend] a slot at the wall asks every tick; say so once a second
    int64_t t_last_wear_log_ms    = 0; // [l2-wear] the once-a-minute line of what the disk tier wrote

    // [pool] a refused grow, remembered so the wall is not priced again on every tick. Keyed on the pool size,
    // so anything that actually moved the cell count asks anew; 0 ms means never remember (--pool-grow-refuse-ms 0)
    int64_t  t_pool_grow_refused_ms  = 0;
    uint32_t pool_grow_refused_cells = 0;

    void destroy() {
        // [shard] peers stop reading (and forwarding) before the cache they read is torn down
        cache_serve_srv.reset();

        // [mover] a read in flight must not outlive the context, and nothing may be installed after this
        if (prompt_cache) {
            prompt_cache->stop_mover();

            // [restore-slice] and an install that was half done goes back to empty: the sequence it was filling
            // must not outlive the context, and its entry's hold has to be released before the cache is spilled
            prompt_cache->install_abort_all();
        }

        // [l2-persist] this runs on the sleep path too, where the model is unloaded
        // and reloaded around a swap. Without this the whole cache is discarded and
        // every conversation pays a full re-prefill on its next turn.
        if (prompt_cache) {
            prompt_cache->spill_all();
        }

        // [seq] the context goes and every record holding cells with it; offloaded ones live in RAM and stay.
        // Seats are rebuilt by load_model(); one still processing at exit is unbound like any other.
        for (auto & slot : slots) {
            slot.seq    = nullptr;
            slot.seq_id = -1;
        }
        seqs.remove_if([](const server_sequence & s) { return !s.offloaded(); });

        spec.reset();
        spec_init.reset();

        ctx_dft   = nullptr;
        model_dft = nullptr;

        llama_init.reset();

        ctx_tgt = nullptr;
        model_tgt = nullptr;

        mtmd_free(mctx);
        mctx = nullptr;
    }

    // [l2-spill] save what the SLOTS are holding into the prompt cache, then
    // spill the cache to disk. spill_all() writes only what the cache already
    // contains, and a slot's conversation is copied into the cache lazily - on
    // a later get_available_slot() pass. A conversation that has had no
    // successor is therefore still only in its slot, and a spill without this
    // walk correctly writes nothing and loses it. Runs on both the exit path
    // (clean_up) and the sleep path (handle_sleeping_state), before destroy()
    // frees the context the slots' state lives in.
    void flush_prompt_cache(bool exiting = true) {
        if (!prompt_cache) {
            return;
        }

        // [ram-first] at exit a batch conversation is not worth its write; a sleep keeps it in the RAM tier
        const auto skip_batch = [&](const server_prompt & p) {
            return exiting && prompt_cache->ram_first && p.batch && !prompt_cache->batch_shutdown_write;
        };

        // [seq] one walk over the registry, whatever state each sequence is in. An offloaded generation's
        // state is already a byte blob in exactly the shape the cache stores and needs no context; the rest
        // is read out of the contexts, so it is skipped when the context is gone (a shutdown while sleeping:
        // destroy() freed it, and the sleep path flushed before the free). The records stay: on the exit path
        // nothing reads them again, on the sleep path a waiting task is not this function's to drop.
        int n_live       = 0;
        int n_saved      = 0;
        int n_cached     = 0;
        int n_offl       = 0;
        int n_offl_saved = 0;

        // [suspended-flush] a suspended generation goes down first, and the biggest of them first of all: it is the
        // largest state a shutdown can lose and the only class with no seat to be written out of, so the writer's
        // queue carries it before the conversations that could be rebuilt from a record already on disk.
        // The tier's own entry when it takes one, else the same bytes shared into an index entry: either way the
        // spill below writes it with the record writer a live sequence uses - rows, checkpoint states, the preamble
        // rung, the draft - where a refusal here used to leave nothing on disk and the client re-prefilled 183k
        // tokens of a 235k-token conversation at the next restart
        std::vector<server_sequence *> suspended;
        for (auto & s : seqs) {
            if (s.offloaded() && !s.prompt.tokens.empty()) {
                suspended.push_back(&s);
            }
        }
        std::stable_sort(suspended.begin(), suspended.end(), [](const server_sequence * a, const server_sequence * b) {
            return a->data_tgt.size() + a->data_dft.size() > b->data_tgt.size() + b->data_dft.size();
        });

        for (auto * s : suspended) {
            n_offl++;

            if (skip_batch(s->prompt)) {
                continue;
            }

            if (prompt_cache->contains(s->prompt)) {
                n_cached++;
                continue;
            }

            // a resident entry is what makes a wake from sleeping a copy out of RAM instead of a read of the record
            auto * cur = s->data_tgt.empty() ? nullptr : prompt_cache->alloc(s->prompt, s->data_tgt.size(), s->data_dft.size());
            if (cur == nullptr && !s->data_tgt.empty()) {
                // refused: over the tier's limit, or full of entries already waiting for the disk. The sequence's
                // buffers become the entry itself - shared, not copied, and not weighed, because these bytes are
                // mapped already - and spill_all() writes the record from them
                cur = prompt_cache->adopt(s->prompt, s->data_tgt, s->data_dft);
            } else if (cur != nullptr) {
                std::memcpy(cur->data.main.data(), s->data_tgt.data(), s->data_tgt.size());
                if (!s->data_dft.empty()) {
                    std::memcpy(cur->data.drft.data(), s->data_dft.data(), s->data_dft.size());
                }
            }

            if (cur != nullptr) {
                n_offl_saved++;
            } else {
                SRV_WRN("flush: suspended task %d holds %d tokens and cannot be written down (no disk tier?)\n",
                        s->task != nullptr ? s->task->id : -1, s->prompt.n_tokens());
            }
        }

        for (auto & s : seqs) {
            if (s.offloaded()) {
                continue;   // above
            }

            if (ctx_tgt == nullptr) {
                continue;
            }

            const auto & prompt = seq_prompt(s);

            const int nt = prompt.n_tokens();
            if (nt == 0 || skip_batch(prompt)) {
                continue;
            }

            n_live++;
            // the sequence's own write-through cursor: a conversation whose rows the request already wrote to
            // disk is adopted here instead of copied out of the pool a second time, which is what makes the
            // flush cheap - idle sleep and shutdown are the two moments the file has to be complete
            if (prompt_state_save(*prompt_cache, ctx_tgt, ctx_dft, s.seq_id, prompt, seq_wt_written(s), seq_wt_groups(s),
                                    seq_wt_draft_groups(s), /*must_save*/ true,
                                    prompt_cache->ckpt_tokens, 0, /*wait_pieces*/ true)) {
                n_saved++;
            } else if (prompt_cache->contains(prompt)) {
                // the normal case: this conversation is already in the cache, so declining
                // is not a refusal and warning about it sends readers looking for a size
                // limit that never applied
                n_cached++;
                SRV_DBG("flush: sequence %d holds %d tokens, already in the cache\n", s.seq_id, nt);
            } else {
                SRV_WRN("flush: sequence %d holds %d tokens but prompt_save() refused it (state over the cache size limit?)\n", s.seq_id, nt);
            }
        }

        if (ctx_tgt == nullptr) {
            SRV_INF("flush: context is gone (%s), only offloaded state could be saved\n", sleeping ? "sleeping" : "not loaded");
        }
        SRV_INF("flush: %d sequence(s) with tokens, %d saved, %d already cached, %d offloaded (%d saved), cache now %zu entries / %.1f MiB\n",
                n_live, n_saved, n_cached, n_offl, n_offl_saved, prompt_cache->states.size(),
                prompt_cache->size() / 1048576.0);
        if (n_saved > 0 || n_offl_saved > 0) {
            prompt_cache->update();
        }

        flush_grouped_slots();
        prompt_cache->spill_all();

        // and the tier's own accounting for it: the line is printed on a cadence, so without this one the last
        // figure an operator reads predates the largest writes of the process's life
        SRV_INF("%s\n", prompt_cache->wear_line().c_str());
    }

    // every seat that holds a conversation writes its snapshot now, in the configured shape: grouped is the row
    // groups write-through would have written, so a conversation whose turn ended and then lost its seat restores
    // through the row-group path. A seat that can no longer produce its rows (no store, media, a sliding window)
    // gives nothing, and the spill below writes that entry whole in the same pass
    void flush_grouped_slots() {
        if (!prompt_cache || !prompt_cache->record_grouped) {
            return;
        }

        for (auto & slot : slots) {
            prompt_write_through_slot(slot, /*force*/ true);
        }

        // the grouped records must land before the spill runs: an entry whose record is on disk is spilled by
        // dropping its RAM, and one whose record did not land is written whole in that same pass
        prompt_cache->wait_writes();
    }

    void handle_sleeping_state(bool new_state) {
        GGML_ASSERT(sleeping != new_state);
        if (new_state) {
            if (callback_state) {
                callback_state(SERVER_STATE_SLEEPING, {});
                // note: for sleeping == false, event is emitted by load_model()
            }
            SRV_INF("%s", "server is entering sleeping state\n");
            // the slots are rebuilt empty on reload, so anything still only in
            // a slot has to reach the cache now or it is gone
            flush_prompt_cache(/*exiting*/ false);
            // a yielded generation's cells die with the context; copy them out so it can resume after the wake
            for (auto * s : seq_mid_flight(/*resident_only*/ true)) {
                seq_offload(*s);
            }
            destroy();
        } else {
            SRV_INF("%s", "server is exiting sleeping state\n");
            if (!load_model(params_base)) {
                GGML_ABORT("failed to reload model after sleeping");
            }
        }
        sleeping = new_state;
    }

    struct load_progress_data {
        server_context_impl * ctx;
        std::string stage;
        std::vector<std::string> stages;
        int64_t t_last_load_progress_ms = 0;
        load_progress_data(server_context_impl * ctx, const std::string & stage) : ctx(ctx), stage(stage) {}
    };
    static bool load_progress_callback(float progress, void * user_data) {
        auto * d = static_cast<load_progress_data *>(user_data);
        GGML_ASSERT(d);
        // always emit the first and final sample; throttle the rest to one per 200ms
        {
            auto & t_last = d->t_last_load_progress_ms;
            const int64_t t_now = ggml_time_ms();
            const bool first = t_last == 0;
            const bool done  = progress >= 1.0f;
            const bool throttled = !first && !done && (t_now - t_last) < 200;
            if (throttled) {
                return true;
            }
            t_last = t_now;
        }
        if (d->ctx->callback_state) {
            d->ctx->callback_state(SERVER_STATE_LOADING, {
                {"stages", d->stages},
                {"current", d->stage},
                {"value", progress},
            });
        }
        return true;
    }

    // [l2-name] Key identifying the KV state this server produces, used to name the
    // prompt cache's spill files. Two servers sharing a --slot-save-path must never
    // read each other's entries: a foreign KV blob passes the size checks in
    // llama_state_seq_set_data_ext and then decodes as garbage, with no error.
    //
    // The existing /slots save path is no help here - it takes its filename straight
    // from the request body, so the <alias>-<hash> convention seen in practice lives
    // in the caller, not in the server. This builds its own key instead, and hashes
    // everything that changes the shape or the meaning of a sequence state buffer:
    // the model's architecture, parameter count, quantization and geometry (all of
    // which llama_model_desc summarizes, with n_embd/n_layer/n_vocab spelled out),
    // the file it came from, the KV cache element types, the context size, and the
    // draft model if one is attached, since data.drft belongs to that context.
    // [shard] the model by its bytes, not its name: a <model>.cache-id sidecar if there is one, else every shard's
    // GGUF header (metadata and tensor table, which holds the data offsets) and 16 x 64 KiB of its tensor data
    static std::string model_content_id(const std::string & path) {
        {
            std::ifstream side(path + ".cache-id");
            std::string   id;
            if (side && std::getline(side, id) && !id.empty()) {
                return "sidecar:" + id;
            }
        }

        std::vector<std::string> shards = { path };
        {
            static const std::regex re(R"(-(\d{5})-of-(\d{5})\.gguf$)");
            std::smatch m;
            if (std::regex_search(path, m, re) && std::stoi(m[1].str()) == 1) {
                const int n = std::stoi(m[2].str());
                char prefix[4096];
                if (llama_split_prefix(prefix, sizeof(prefix), path.c_str(), 1, n) > 0) {
                    for (int i = 2; i <= n; ++i) {
                        char sp[4096];
                        llama_split_path(sp, sizeof(sp), prefix, i, n);
                        shards.push_back(sp);
                    }
                }
            }
        }

        std::string digest;

        for (const auto & sh : shards) {
            gguf_init_params gp = { /*no_alloc*/ true, /*ctx*/ nullptr };
            gguf_context * g = gguf_init_from_file(sh.c_str(), gp);
            if (g == nullptr) {
                return "";
            }
            const uint64_t data_at = gguf_get_data_offset(g);
            gguf_free(g);

            std::error_code ec;
            const uint64_t size = std::filesystem::file_size(sh, ec);
            std::ifstream f(sh, std::ios::binary);
            if (ec || !f || data_at > size) {
                return "";
            }

            std::vector<char> buf(data_at);
            if (!f.read(buf.data(), (std::streamsize) buf.size())) {
                return "";
            }

            const uint64_t span = size - data_at;
            const size_t   blk  = 64 * 1024;
            for (int k = 0; k < 16 && span >= blk; ++k) {
                const uint64_t at = data_at + (span - blk) / 15 * (uint64_t) k;
                const size_t   n0 = buf.size();
                buf.resize(n0 + blk);
                f.seekg((std::streamoff) at);
                if (!f.read(buf.data() + n0, (std::streamsize) blk)) {
                    return "";
                }
            }

            uint64_t hi = 0;
            uint64_t lo = 0;
            cache_pack_store::hash128(buf.data(), buf.size(), hi, lo);
            digest += string_format("%llu:%016llx%016llx;", (unsigned long long) size, (unsigned long long) hi,
                                    (unsigned long long) lo);
        }

        return digest;
    }

    // [shard] serve this box's records read-only on every --cache-tier-serve address. The names it serves are this
    // model's (either key), nothing else in the directories
    void start_cache_serve() {
        std::vector<std::string> keys = { prompt_cache->model_key };
        keys.insert(keys.end(), prompt_cache->model_key_aliases.begin(), prompt_cache->model_key_aliases.end());

        const auto accept = [keys](const std::string & name) {
            const auto ends = [&](const char * suf) {
                const size_t n = strlen(suf);
                return name.size() > n && name.compare(name.size() - n, n, suf) == 0;
            };
            for (const auto & k : keys) {
                if ((name.rfind("l2p-" + k + "-", 0) == 0 && ends(".spill")) ||
                    ((name.rfind("pkp-" + k + "-", 0) == 0 || name.rfind("pkc-" + k + "-", 0) == 0) &&
                     (ends(".pack") || ends(".log")))) {
                    return true;
                }
            }
            return false;
        };

        cache_vfs_server::ingest_fn ingest;
        if (params_base.cache_serve_ingest) {
            ingest = [this](const cache_vfs_server::body_reader & read, std::string & reply) {
                return prompt_cache->ingest(read, reply);
            };
        }

        cache_vfs_server::release_fn release;
        if (params_base.cache_serve_ingest) {
            release = [this](const std::string & name, std::string & reply) { return prompt_cache->release(name, reply); };
        }

        cache_serve_srv = std::make_unique<cache_vfs_server>(prompt_cache->own_dirs(), accept, ingest, release);

        for (const auto & addr : params_base.cache_serve) {
            std::string err;
            if (cache_serve_srv->start(addr, err)) {
                SRV_INF(" - L2: serving this box's records read-only on %s%s\n", addr.c_str(),
                        ingest ? " (and taking forwarded records)" : "");
            } else {
                SRV_WRN(" - L2: --cache-tier-serve %s: %s\n", addr.c_str(), err.c_str());
            }
        }
    }

    // LLAMA_CACHE_KEY_BUILD: unset or 0 = off, 1 = this binary's build number and commit, else the value itself
    static std::string prompt_cache_build_identity() {
        const char * e = getenv("LLAMA_CACHE_KEY_BUILD");
        if (e == nullptr || *e == '\0' || strcmp(e, "0") == 0) {
            return "";
        }
        return strcmp(e, "1") == 0 ? std::string(llama_build_info()) : std::string(e);
    }

    std::string build_prompt_cache_model_key(bool legacy = false) const {
        std::string desc;
        {
            char buf[256] = {0};
            llama_model_desc(model_tgt, buf, sizeof(buf));
            desc = buf;
        }

        std::string fp;
        // [shard] --cache-tier-model-key content leaves the path and the file stamps out, and names the bytes instead
        // [portable] content, plus the --shard files, without the context size and the slot count: a sequence's
        // state does not depend on them, so boxes of different memory sizes read each other's records
        const bool portable   = !legacy && params_base.cache_model_key == "portable";
        const bool by_content = !legacy && (params_base.cache_model_key == "content" || portable);

        fp += desc;
        if (!by_content) {
            fp += "|path="   + params_base.model.path;
        }
        fp += "|n_embd=" + std::to_string(llama_model_n_embd(model_tgt));
        fp += "|n_layer=" + std::to_string(llama_model_n_layer(model_tgt));
        fp += "|n_vocab=" + std::to_string(llama_vocab_n_tokens(llama_model_get_vocab(model_tgt)));
        fp += "|n_params=" + std::to_string(llama_model_n_params(model_tgt));
        if (!portable) {
            fp += "|n_ctx="  + std::to_string(n_ctx);
        }
        fp += "|type_k=" + std::to_string((int) params_base.cache_type_k);
        fp += "|type_v=" + std::to_string((int) params_base.cache_type_v);
        fp += "|kvu="    + std::to_string((int) params_base.kv_unified);

        // how many sequences share the context: the same total split over a different number of slots is a
        // different layout per slot, and a state buffer written for one does not fit the other
        if (!portable) {
            fp += "|n_seq="  + std::to_string(params_base.n_parallel);
        }

        // the speculative draft's window. Its rows are laid out for it - the recurrent ones among them - and
        // changing this alone re-shaped them under the files already written: every snapshot then failed with
        // "state_read_data: mismatched r row size" and the slot restore script deleted the slot files it could
        // not read. Anything that changes a row is part of what a record is keyed by
        fp += "|n_max="  + std::to_string(params_base.speculative.draft.n_max);
        fp += "|n_min="  + std::to_string(params_base.speculative.draft.n_min);

        for (const auto & type : params_base.speculative.types) {
            fp += "|spec=" + type;
        }

        // [build-key] another build's kernels may write the same shapes with different contents, so its records
        // are not read here. Opt-in: a rebuild then orphans the whole disk tier
        if (const std::string build = prompt_cache_build_identity(); !build.empty()) {
            fp += "|build=" + build;
        }

        // the file's own identity. Everything above describes the shape of a state buffer, and two different
        // models of the same architecture and geometry produce identical shapes whose KV is not interchangeable:
        // a foreign blob passes the size checks and decodes as garbage, so size and mtime are in the key too.
        const auto stamp = [](const std::string & path) {
            std::error_code ec;
            const auto st = std::filesystem::status(path, ec);
            if (ec || !std::filesystem::is_regular_file(st)) {
                return std::string("unreadable");
            }
            const auto mt = std::filesystem::last_write_time(path, ec);
            const long long ns = ec ? 0
                : (long long) std::chrono::duration_cast<std::chrono::nanoseconds>(mt.time_since_epoch()).count();
            return std::to_string((long long) std::filesystem::file_size(path, ec)) + ":" + std::to_string(ns);
        };

        if (by_content) {
            if (content_id_cache.empty()) {
                content_id_cache = model_content_id(params_base.model.path);
                if (model_dft) {
                    content_id_cache += "|dft:" + model_content_id(params_base.speculative.draft.mparams.path);
                }
                if (portable) {
                    for (const auto & sh : params_base.model.shards) {
                        content_id_cache += "|shard:" + model_content_id(sh);
                    }
                }
                SRV_INF("[shard] model content id: %s\n", content_id_cache.c_str());
            }
            fp += "|content=" + content_id_cache;
        } else {
            fp += "|file=" + stamp(params_base.model.path);
        }

        if (model_dft) {
            char buf[256] = {0};
            llama_model_desc(model_dft, buf, sizeof(buf));
            fp += "|dft=";
            fp += buf;
            if (!by_content) {
                fp += "|dffile=" + stamp(params_base.speculative.draft.mparams.path);
            }
        }

        // FNV-1a, same as the spill-name hash
        uint64_t h = 0xcbf29ce484222325ull;
        for (unsigned char c : fp) {
            h ^= c;
            h *= 0x100000001b3ull;
        }

        char hex[17];
        snprintf(hex, sizeof(hex), "%016llx", (unsigned long long) h);

        // the alias reaches this from the command line, and the key goes into a
        // path - keep only characters that cannot mean anything to a filesystem
        std::string tag;
        for (char c : model_name) {
            if (tag.size() >= 48) {
                break;
            }
            const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                            (c >= '0' && c <= '9') || c == '.' || c == '_';
            tag += ok ? c : '_';
        }
        if (tag.empty() || tag.find_first_not_of('.') == std::string::npos) {
            tag = "model";
        }

        return tag + "-" + hex;
    }

    // [boot-digest] the logits of fixed decode windows, hashed: 1..16 rows in one sequence, 2..16 over two and
    // 17..32 over four, as verify rounds read them. Runs before any task, on sequences it empties again
    void boot_digest(int32_t repeats) {
        constexpr int32_t n_prefix = 64;
        constexpr int32_t n_rows   = 16;

        const int32_t n_seq = std::min<int32_t>(4, (int32_t) llama_n_seq_max(ctx_tgt));
        llama_memory_t mem  = llama_get_memory(ctx_tgt);
        if (mem == nullptr) {
            SRV_WRN("%s", "boot digest: the context has no memory, skipped\n");
            return;
        }
        for (int32_t s = 0; s < n_seq; s++) {
            if (llama_memory_seq_pos_max(mem, s) >= 0) {
                SRV_WRN("boot digest: sequence %d is not empty, skipped\n", s);
                return;
            }
        }

        static const char * text =
            "The river turns west below the mill, and the old road follows it as far as the ferry. In winter the "
            "keeper hangs a lantern on the gate, and the climbers who come down from the high path at noon stop "
            "there to count the boats. Nobody remembers who built the bridge, only that it was rebuilt three times "
            "after the spring floods, each time a little higher than before. 1, 2, 3, 5, 8, 13, 21, 34, 55, 89.";
        llama_tokens toks = common_tokenize(vocab, text, false, false);
        if (toks.empty()) {
            SRV_WRN("%s", "boot digest: the text tokenized to nothing, skipped\n");
            return;
        }
        const size_t n_text = toks.size();
        while (toks.size() < (size_t) (n_prefix + 4 * 7 + n_rows * 2 + 4 * 5)) {
            toks.insert(toks.end(), toks.begin(), toks.begin() + n_text);
        }

        struct digest_case {
            int32_t rows[4] = { 0, 0, 0, 0 };
        };
        std::vector<digest_case> cases;
        for (int32_t r = 1; r <= n_rows; r++) {
            cases.push_back({ { r, 0, 0, 0 } });
        }
        if (n_seq >= 2) {
            for (int32_t t = 2; t <= n_rows; t++) {
                cases.push_back({ { t / 2, t - t / 2, 0, 0 } });
            }
        }
        if (n_seq >= 4) {
            for (int32_t t = n_rows + 1; t <= std::min<int32_t>(2 * n_rows, (int32_t) llama_n_batch(ctx_tgt)); t++) {
                cases.push_back({ { t / 4, (t + 1) / 4, (t + 2) / 4, (t + 3) / 4 } });
            }
        }

        const int32_t n_chunk = std::max<int32_t>(1, (int32_t) llama_n_batch(ctx_tgt));
        const auto prefill = [&](int32_t s) {
            for (int32_t i0 = 0; i0 < n_prefix; i0 += n_chunk) {
                common_batch b(ctx_tgt);
                for (int32_t i = i0; i < std::min(n_prefix, i0 + n_chunk); i++) {
                    b.add(toks[s * 7 + i], i, s, i == n_prefix - 1);
                }
                if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) {
                    return false;
                }
            }
            return true;
        };
        const auto clear = [&]() {
            for (int32_t s = 0; s < n_seq; s++) {
                llama_memory_seq_rm(mem, s, -1, -1);
            }
        };

        for (int32_t s = 0; s < n_seq; s++) {
            if (!prefill(s)) {
                SRV_ERR("boot digest: the prefix of sequence %d failed to decode, skipped\n", s);
                clear();
                return;
            }
        }

        const int32_t n_vocab = llama_vocab_n_tokens(vocab);
        std::vector<server_tokens::prompt_hash> first(cases.size());
        std::vector<int32_t> differ(cases.size(), 0);
        std::vector<uint8_t> row_digests;

        for (int32_t rep = 0; rep < repeats; rep++) {
            for (size_t ci = 0; ci < cases.size(); ci++) {
                const auto & c = cases[ci];
                // the last rows of each sequence give logits, as many as a verify round reads out of it
                common_batch b(ctx_tgt);
                int32_t n_out_left = std::max<int32_t>(1, params_base.n_outputs_max);
                for (int32_t s = 0; s < 4; s++) {
                    const int32_t n_out = std::min({ c.rows[s], std::max<int32_t>(1, params_base.n_outputs_max_per_seq), n_out_left });
                    n_out_left -= n_out;
                    for (int32_t j = 0; j < c.rows[s]; j++) {
                        b.add(toks[n_prefix + s * 5 + j], n_prefix + j, s, j >= c.rows[s] - n_out);
                    }
                }
                if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) {
                    SRV_ERR("boot digest: window %d+%d+%d+%d failed to decode, stopped\n", c.rows[0], c.rows[1], c.rows[2], c.rows[3]);
                    clear();
                    return;
                }
                row_digests.clear();
                for (int32_t i = 0; i < b.size(); i++) {
                    if (!b.tokens[i].output) {
                        continue;
                    }
                    const float * logits = llama_get_logits_ith(ctx_tgt, i);
                    if (logits == nullptr) {
                        SRV_ERR("%s", "boot digest: no logits for a window row, stopped\n");
                        clear();
                        return;
                    }
                    const auto d = hash_sha256(logits, (size_t) n_vocab * sizeof(float));
                    row_digests.insert(row_digests.end(), d.begin(), d.end());
                }
                const auto d = hash_sha256(row_digests.data(), row_digests.size());
                if (rep == 0) {
                    first[ci] = d;
                } else if (d != first[ci]) {
                    differ[ci]++;
                }
                // a memory that cannot cut its tail (a recurrent state) is rebuilt from the prefix
                for (int32_t s = 0; s < 4; s++) {
                    if (c.rows[s] > 0 && !llama_memory_seq_rm(mem, s, n_prefix, -1)) {
                        llama_memory_seq_rm(mem, s, -1, -1);
                        if (!prefill(s)) {
                            SRV_ERR("boot digest: the prefix of sequence %d failed to decode, stopped\n", s);
                            clear();
                            return;
                        }
                    }
                }
            }
        }
        clear();

        const auto hex = [](const server_tokens::prompt_hash & h, size_t n) {
            std::string out;
            for (size_t i = 0; i < n; i++) {
                out += string_format("%02x", h[i]);
            }
            return out;
        };
        std::vector<uint8_t> all;
        int32_t n_differ = 0;
        for (size_t ci = 0; ci < cases.size(); ci++) {
            const auto & c = cases[ci];
            SRV_INF("boot digest: rows %d+%d+%d+%d logits %s repeats %d differ %d\n", c.rows[0], c.rows[1], c.rows[2],
                    c.rows[3], hex(first[ci], first[ci].size()).c_str(), repeats, differ[ci]);
            all.insert(all.end(), first[ci].begin(), first[ci].end());
            n_differ += differ[ci];
        }
        const auto text_d = hash_sha256(toks.data(), toks.size() * sizeof(llama_token));
        SRV_INF("boot digest: all %s over %d windows of %zu cases, text %s\n",
                hex(hash_sha256(all.data(), all.size()), 32).c_str(), repeats * (int32_t) cases.size(), cases.size(),
                hex(text_d, 8).c_str());
        if (n_differ > 0) {
            SRV_ERR("boot digest: %d repeats gave other bits than their first run: this build does not repeat itself\n", n_differ);
        }
    }

    // load the model and initialize llama_context
    // this may also be called to resume from sleeping state
    bool load_model(common_params & params) {
        load_progress_data load_progress_text  (this, "text_model");
        load_progress_data load_progress_mmproj(this, "mmproj_model");
        load_progress_data load_progress_spec  (this, "spec_model");

        const bool is_resume = sleeping;

        params_base = params;

        // [portable] a record keyed without the slot count may come from a box with another stream count
        if (params_base.cache_model_key == "portable") {
            setenv("LLAMA_STATE_STREAM_REMAP", "1", 0);
        }

        const auto output_limits = server_output_limits(params_base);
        params_base.n_outputs_max = output_limits.total;
        params_base.n_outputs_max_per_seq = output_limits.per_seq;

        // [--spec-cost-depth] the ceiling it asks for is folded into n_max here, at the point where every buffer
        // that depends on the depth is still ahead: the rollback rows a draft needs are laid out from n_max and
        // are part of the state blob's shape, so a depth chosen later could not grow them. The picker then only
        // ever shortens a draft, and the cache key that names n_max names the deepest round too
        if (params_base.speculative.draft.cost_depth_max > params_base.speculative.draft.n_max) {
            SRV_INF("spec: --spec-cost-depth %d is above --spec-draft-n-max %d, drafting to %d and sizing the "
                    "state rows for it\n", params_base.speculative.draft.cost_depth_max,
                    params_base.speculative.draft.n_max, params_base.speculative.draft.cost_depth_max);
            params_base.speculative.draft.n_max = params_base.speculative.draft.cost_depth_max;
        }

        const bool has_mmproj = !params.mmproj.path.empty();
        const bool has_draft = params.speculative.has_dft();
        const bool spec_mtp = std::find(params_base.speculative.types.begin(),
                                        params_base.speculative.types.end(),
                                        COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params_base.speculative.types.end();
        const bool has_spec = has_draft || spec_mtp;

        if (callback_state) {
            std::vector<std::string> stages = {"text_model"};
            if (has_spec) {
                stages.push_back("spec_model");
            }
            if (has_mmproj) {
                stages.push_back("mmproj_model");
            }
            load_progress_text.stages   = stages;
            load_progress_mmproj.stages = stages;
            load_progress_spec.stages   = stages;

            // trigger 0% progress
            load_progress_callback(0.0f, &load_progress_text);
        }


        SRV_INF("loading model '%s'\n", params.model.get_name().c_str());
        SRV_TRC("local path '%s'\n", params.model.path.c_str());

        std::string & mmproj_path = params_base.mmproj.path;
        const std::string media_marker = get_media_marker();
        mtmd_context_params mparams = mtmd_context_params_default();
        if (has_mmproj) {
            mparams.use_gpu          = params_base.mmproj_use_gpu;
            mparams.device           = params_base.mmproj_device;
            mparams.print_timings    = false;
            mparams.n_threads        = params_base.cpuparams.n_threads;
            mparams.flash_attn_type  = params_base.flash_attn_type;
            mparams.warmup           = params_base.warmup;
            mparams.image_min_tokens = params_base.image_min_tokens;
            mparams.image_max_tokens = params_base.image_max_tokens;
            mparams.batch_max_tokens = params_base.mtmd_batch_max_tokens;
            mparams.media_marker     = media_marker.c_str();
            // progress callback
            mparams.progress_callback           = load_progress_callback;
            mparams.progress_callback_user_data = &load_progress_mmproj;
        }

        // get the memory usage of mmproj, also used to check image_max_tokens against n_ubatch
        mtmd_memory_usage mmproj_usage = {{}, -1, false};
        int64_t mmproj_usage_t_us = 0;
        if (has_mmproj) {
            int64_t t_start = ggml_time_us();
            mmproj_usage = mtmd_get_memory_usage(mmproj_path.c_str(), mparams);
            mmproj_usage_t_us = ggml_time_us() - t_start;
        }

        // optionally fit mmproj memory usage, also read by --moe-cache-fit as its margin
        // on resume params_base already holds the margin from the first load
        if (has_mmproj && (params_base.fit_params || params_base.moe_cache_fit) && !is_resume) {
            const auto & mmproj_mem = mmproj_usage.backend_mem_usage;
            const int64_t t_elapsed = mmproj_usage_t_us;
            if (!mmproj_mem.empty()) {
                size_t total = 0;
                for (auto & [dev, size] : mmproj_mem) {
                    total += size;
                }
                SRV_TRC("[mtmd] estimated worst-case memory usage of mmproj is %.2f MiB (took %.2f ms)\n", total / (1024.0 * 1024.0), t_elapsed / 1000.0);
                GGML_ASSERT(!params_base.fit_params_target.empty());
                for (auto & [dev, size] : mmproj_mem) {
                    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
                        if (ggml_backend_dev_get(i) == dev) {
                            if (i < params_base.fit_params_target.size()) {
                                SRV_DBG("[mtmd] adding %.2f MiB to fit_params_target for device %s\n", size / (1024.0 * 1024.0), ggml_backend_dev_name(dev));
                                params_base.fit_params_target[i] += size;
                            }
                            break;
                        }
                    }
                }
            } else {
                SRV_ERR("%s", "[mtmd] failed to get memory usage of mmproj\n");
            }
        }

        // note: the draft / MTP context is fitted together with the target model, see common_fit_extra_model
        // it is created with the target context as its ctx_other below (common_speculative_init_from_params)
        params_base.speculative.draft.ctx_paired = true;

        // attach a progress callback
        {
            params_base.load_progress_callback = load_progress_callback;
            params_base.load_progress_callback_user_data = &load_progress_text;
        }

        // [expert-tap] the target context only: the draft contexts are made from params_base further down
        if (params_base.expert_tap > 0) {
            if (!expert_tap) {
                expert_tap = std::make_unique<server_expert_tap>();
            }
            params_base.cb_eval           = server_expert_tap::cb;
            params_base.cb_eval_user_data = expert_tap.get();
        }

        llama_init = common_init_from_params(params_base);

        if (params_base.expert_tap > 0) {
            params_base.cb_eval           = nullptr;
            params_base.cb_eval_user_data = nullptr;
        }

        model_tgt = llama_init->model();
        ctx_tgt   = llama_init->context();

        if (model_tgt == nullptr) {
            SRV_ERR("failed to load model, '%s'\n", params_base.model.path.c_str());
            return false;
        }

        if (ctx_tgt == nullptr) {
            SRV_ERR("failed to create_context with model '%s'\n", params_base.model.path.c_str());
            return false;
        }

        // [layer-yield] before the draft context is created: it must not share the compute buffers of a paused graph
        if (params_base.prefill_yield_layers > 0 &&
                !llama_set_layer_yield(ctx_tgt, params_base.prefill_yield_layers, params_base.prefill_yield_min, yield_trampoline, this)) {
            SRV_WRN("%s", "--prefill-yield-layers: the context refused, off\n");
            params_base.prefill_yield_layers = 0;
        }

        vocab = llama_model_get_vocab(model_tgt);

        is_enc_dec = llama_model_has_encoder(model_tgt) && llama_model_has_decoder(model_tgt);
        if (is_enc_dec && params_base.n_parallel != 1) {
            SRV_ERR("%s", "encoder-decoder models only support one slot (-np 1)\n");
            return false;
        }

        try {
            decision.init(model_tgt);
            decision.n_spans_max = llama_n_spans_max(ctx_tgt);
        } catch (const std::exception & e) {
            SRV_ERR("failed to init decision model: %s\n", e.what());
            return false;
        }

        n_ctx = llama_n_ctx(ctx_tgt);

        add_bos_token = llama_vocab_get_add_bos(vocab);

        if (has_spec) {
            // spec_mtp doesn't use load a model internally, so we report 0.0 and 1.0 manually
            load_progress_callback(0.0f, &load_progress_spec);
            load_progress_spec.t_last_load_progress_ms = 0;  // reset so internal cbs aren't delayed

            {
                common_params params_dft = common_base_params_to_speculative(params_base);

                // progress callback
                params_dft.load_progress_callback           = load_progress_callback;
                params_dft.load_progress_callback_user_data = &load_progress_spec;

                spec_init = common_speculative_init_from_params(params_dft, model_tgt, ctx_tgt);
                model_dft = spec_init->model();
                ctx_dft   = spec_init->context();

                if (has_draft && model_dft == nullptr) {
                    SRV_ERR("failed to load draft model, '%s'\n", params_dft.model.path.c_str());
                    return false;
                }

                if (ctx_dft == nullptr) {
                    SRV_ERR("%s", "failed to create MTP context\n");
                    return false;
                }

                params_base.speculative.draft.ctx_tgt = ctx_tgt;
                params_base.speculative.draft.ctx_dft = ctx_dft;
            }

            load_progress_callback(1.0f, &load_progress_spec);
        }

        if (has_mmproj) {
            if (!is_resume) {
                mtmd_helper_log_set(common_log_default_callback, nullptr);
            }

            // the image must fit in one ubatch if the model needs non-causal attention on it
            // a non-causal model also has the text of the prompt in that ubatch, leave half of it to the text
            {
                const int n_ubatch = llama_n_ubatch(ctx_tgt);
                const bool is_mixed = use_mixed_batch();
                if (is_mixed || mmproj_usage.use_non_causal) {
                    const int n_max = is_mixed ? n_ubatch / 2 : n_ubatch;
                    if (mmproj_usage.image_max_tokens > n_max) {
                        SRV_WRN("cap image_max_tokens (original=%d) to %d (n_ubatch = %d) because %s\n", mmproj_usage.image_max_tokens, n_max, n_ubatch,
                                is_mixed ? "the model processes the prompt in one ubatch" : "model needs non-causal attention on image");
                        SRV_WRN("%s\n", "increase n_ubatch (-ub) to increase vision token budget");
                        mparams.image_max_tokens = n_max;
                        mparams.image_min_tokens = std::min(mparams.image_min_tokens, n_max);
                    }
                }
            }

            mctx = mtmd_init_from_file(mmproj_path.c_str(), model_tgt, mparams);
            if (mctx == nullptr) {
                SRV_ERR("failed to load multimodal model, '%s'\n", mmproj_path.c_str());
                return false;
            }
            SRV_INF("loaded multimodal model, '%s'\n", mmproj_path.c_str());

            init_opt.video_params.fps_target = params_base.video_fps;
            init_opt.video_params.timestamp_interval_ms = params_base.video_timestamp_interval_ms;
            init_opt.video_params.ffmpeg_bin_dir = params_base.video_ffmpeg_bin_dir.empty()
                                ? nullptr : params_base.video_ffmpeg_bin_dir.c_str();

            if (params_base.ctx_shift) {
                params_base.ctx_shift = false;
                SRV_WRN("%s\n", "ctx_shift is not supported by multimodal, it will be disabled");
            }
        }

        mtmd_cap = mtmd_helper_get_capabilities(model_tgt, mctx);
        // the helper only knows about the built-in video decoder
        mtmd_cap.video = mtmd_cap.video || (mtmd_cap.vision && init_opt.video_params.decoder != nullptr);

        if (!llama_memory_can_shift(llama_get_memory(ctx_tgt))) {
            if (params_base.ctx_shift) {
                params_base.ctx_shift = false;
                SRV_WRN("%s\n", "ctx_shift is not supported by this context, it will be disabled");
            }

            if (params_base.n_cache_reuse) {
                params_base.n_cache_reuse = 0;
                SRV_WRN("%s\n", "cache_reuse is not supported by this context, it will be disabled");
            }
        }

        if (llama_model_n_swa(model_tgt) == 0) {
            if (params_base.swa_full) {
                params_base.swa_full = false;
                SRV_WRN("%s\n", "swa_full is not supported by this model, it will be disabled");
            }
        }

        n_swa = params_base.swa_full ? 0 : llama_model_n_swa(model_tgt);

        // the min position of a hybrid memory is the position of its recurrent state, not the start of the SWA window
        n_swa_reuse = llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt) ? 0 : n_swa;
        ctx_tgt_has_recurrent_state = llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt);

        // a matching chunk past an edit is not shifted into place on such a model: its recurrent state was computed
        // over the old history and cannot be moved, so the prompt is rebuilt from the edit instead
        if (ctx_tgt_has_recurrent_state && params_base.n_cache_reuse > 0) {
            SRV_INF("cache_reuse = %d on a model with recurrent state: a chunk that matches past an edit is rebuilt, not shifted\n",
                    params_base.n_cache_reuse);
        }

        // Necessary similarity of prompt for slot selection
        slot_sched.slot_prompt_similarity = params_base.slot_prompt_similarity;

        const int n_ctx_train = llama_model_n_ctx_train(model_tgt);

        {
            // note: the capping itself is done in n_ctx_slot(), here we only report it
            const int n_ctx_seq = llama_n_ctx_seq(ctx_tgt);

            if (params_base.kv_unified_per_slot > 0) {
                if (n_ctx_seq > params_base.kv_unified_per_slot) {
                    SRV_INF("capping per-slot context (%d) to --kv-unified-per-slot (%d)\n",
                            n_ctx_seq, params_base.kv_unified_per_slot);
                } else if (params_base.kv_unified_per_slot > n_ctx_seq) {
                    // cap is above the per-slot pool capacity, so it can never bind
                    SRV_WRN(
                        "--kv-unified-per-slot (%d) exceeds the per-slot pool capacity (%d) - cap has no effect, "
                        "slots are limited to %d (raise the KV pool with -c, or unset -c to size it to "
                        "n_parallel * kv_unified_per_slot)\n",
                        params_base.kv_unified_per_slot, n_ctx_seq, n_ctx_seq);
                }
            }

            const int n_ctx_capped = params_base.kv_unified_per_slot > 0 ?
                std::min(n_ctx_seq, params_base.kv_unified_per_slot) : n_ctx_seq;

            if (n_ctx_capped > n_ctx_train) {
                SRV_WRN("the slot context (%d) exceeds the training context of the model (%d) - capping\n",
                        n_ctx_capped, n_ctx_train);
            }
        }

        slots.clear();

        ctx_tgt_seq_rm_type = common_context_can_seq_rm(ctx_tgt);
        if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
            SRV_WRN("%s", "speculative decoding not supported by this context\n");
        }

        if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL) {
            SRV_TRC("%s", "speculative decoding will use checkpoints\n");
        }

        // the number of sequence ids the context was allocated for (--seq-max, default n_parallel). Seats are
        // bound to ids as sequences need them; the ceiling moves at runtime and the seat count follows it
        const uint32_t n_seq_max = llama_n_seq_max(ctx_tgt);
        GGML_ASSERT(n_seq_max >= (uint32_t) params_base.n_parallel);

        // the context starts with a default backend chain bound to every sequence id (common_init). Seats bind ids
        // as they need them, and an id no task bound kept sampling with that default chain on the device
        if (params_base.sampling.backend_sampling && getenv("LLAMA_SERVER_BS_UNBIND_IDLE") != nullptr &&
                atoi(getenv("LLAMA_SERVER_BS_UNBIND_IDLE")) != 0) {
            for (uint32_t s = 0; s < n_seq_max; ++s) {
                llama_set_sampler(ctx_tgt, (llama_seq_id) s, nullptr);
            }
        }

        // setup slots
        SRV_INF("initializing, n_slots = %d, n_seq_max = %u, n_ctx_slot = %d, kv_unified = '%s', kv_vmm = '%s'\n",
                params_base.n_parallel, n_seq_max, n_ctx_slot(), params_base.kv_unified ? "true" : "false",
                params_base.kv_vmm ? "true" : "false");

        if (pool_elastic()) {
            // [pool] start minimal and grow on demand. -c only sizes the ceiling
            // (the KV buffer); pre-allocating it and then shrinking was the path
            // that got a deep conversation stuck: the pool shrank to hand cells
            // back for sequence ids and could not grow back past the headroom.
            // Starting at the floor means the pool only ever grows with the
            // conversation, so there is nothing to "grow back".
            const uint32_t n_start = pool_min_ctx();
            if (n_start < pool_size()) {
                pool_resize(n_start, "starting minimal, growing on demand");
            }
            SRV_INF("[pool] elastic: starts at %u cells, one conversation always has room for one id and %u cells (%s)\n",
                    pool_size(), pool_min_ctx(), params_base.pool_min_ctx > 0 ? "--pool-min-ctx" : "derived from n_batch");
            {
                // [pool] say where the cell count comes from: the memory itself (the truth), or the server's
                // held-count when the memory has no token cells to report
                const int64_t f = llama_memory_n_cells_free(llama_get_memory(ctx_tgt));
                SRV_INF("[pool] free cells are counted by %s (%lld free now)\n",
                        f >= 0 ? "the KV memory (size - used, min over its parts)" : "the server's held-count (the memory reports no token cells)",
                        (long long) (f >= 0 ? f : (int64_t) pool_cells_free()));
            }
            if (pool_selftest().on) {
                SRV_WRN("[pool] SELF-TEST: buffer types without a device are priced at %.2f MiB with %.2f MiB per id (LLAMA_SERVER_POOL_SELFTEST) - never in production\n",
                        pool_selftest().budget / 1048576.0, pool_selftest().id_bytes / 1048576.0);
            }
        } else if (params_base.kv_unified) {
            SRV_INF("[pool] static: %u cells for the life of the server (%s)\n", pool_size(),
                    params_base.pool_static ? "--pool-static" : "the draft shares the target's KV tensors");
        }

        // try speculative decoding
        if (ctx_tgt_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
            try {
                spec.reset(common_speculative_init(params_base.speculative, n_seq_max));
            } catch (const std::exception & e) {
                SRV_ERR("failed to initialize speculative decoding context: %s\n", e.what());
                if (params_base.speculative.has_synth()) {
                    return false;
                }
            }
        }

        if (ctx_dft) {
            ctx_dft_seq_rm_type = common_context_can_seq_rm(ctx_dft);
        }

        if (spec) {
            SRV_TRC("%s", "speculative decoding context initialized\n");
        } else {
            spec_init.reset();
            ctx_dft   = nullptr;
            model_dft = nullptr;
        }

        if (!spec && params_base.speculative.has_synth()) {
            SRV_ERR("%s", "synthetic acceptance requires an initialized speculative decoding context\n");
            return false;
        }

        seq_mem.init(ctx_tgt, ctx_dft);

        // the copy shares the KV cells between 2 slots, and shifting a shared cell would move it for both
        {
            // a part of a sequence can be copied only if all of its cells are kept
            const auto is_exact = [](common_context_seq_rm_type type) {
                return type != COMMON_CONTEXT_SEQ_RM_TYPE_PART;
            };
            share_prompt_exact = is_exact(ctx_tgt_seq_rm_type) || (ctx_dft && is_exact(ctx_dft_seq_rm_type));

            // TODO: test the memory with a bounded rollback (RS), then enable it
            const auto is_supported = [](common_context_seq_rm_type type) {
                return type == COMMON_CONTEXT_SEQ_RM_TYPE_PART || type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
            };

            const char * reason = nullptr;
            // seats here bind sequence ids dynamically and the pool resizes them, which upstream's sharing does not
            // know about: opt in only
            const char * share_env = getenv("LLAMA_SERVER_SHARE_PROMPT");
            if (share_env == nullptr || std::string(share_env) == "0") {
                reason = "off unless LLAMA_SERVER_SHARE_PROMPT=1";
            } else if (params_base.n_parallel < 2) {
                reason = "single slot";
            } else if (!params_base.kv_unified) {
                reason = "it needs --kv-unified";
            } else if (params_base.ctx_shift) {
                reason = "not compatible with --context-shift";
            } else if (params_base.n_cache_reuse > 0) {
                reason = "not compatible with --cache-reuse";
            } else if (n_swa > 0) {
                // TODO: the SWA cache reuses a cell only if it has 1 sequence, so the shared cells fill it up
                reason = "not supported with a sliding window, it needs --swa-full";
            } else if (!is_supported(ctx_tgt_seq_rm_type)) {
                reason = "not supported by the memory of this model";
            } else if (ctx_dft && !is_supported(ctx_dft_seq_rm_type)) {
                reason = "not supported by the memory of the draft model";
            } else if (!llama_uses_kv_rows(ctx_tgt)) {
                reason = "the model does not use KV rows";
            } else if (ctx_dft && !llama_uses_kv_rows(ctx_dft)) {
                reason = "the draft model does not use KV rows";
            }

            can_share_prompt = reason == nullptr;
            slot_sched.donor_exact = share_prompt_exact;

            if (can_share_prompt) {
                SRV_INF("prompt sharing between slots is enabled%s\n", share_prompt_exact ? " (copy at the end of the shared tokens only)" : "");
            } else {
                SRV_INF("prompt sharing between slots is disabled: %s\n", reason);
            }
        }

        // [seats] the floor: --parallel seats exist from the start. Everything above follows residency
        for (int i = 0; i < params_base.n_parallel; i++) {
            if (seat_add("the floor") == nullptr) {
                SRV_ERR("could not create the %d floor seats (cap %u; or the context cannot run this model's audio generation)\n", params_base.n_parallel, seat_cap());
                return false;
            }
        }

        SRV_INF("seats: floor %u, cap %u (ceiling cap %u, %d per seat in a batch of %d)\n",
                seat_floor(), seat_cap(), seq_ceiling_cap(), seat_tokens_per_batch(), llama_n_batch(ctx_tgt));

        // [seq-max] LLAMA_SEQ_CEILING_FLOOR: the ids paid for at load and never given back, so a new conversation
        // does not wait for a resize and a compute re-reserve (2.3 s on Strix) when the ceiling had shrunk
        while (seq_ceiling() < seq_ceiling_floor()) {
            if (!seq_ceiling_raise()) {
                SRV_WRN("sequence ceiling floor %u not reached, staying at %u\n", seq_ceiling_floor(), seq_ceiling());
                break;
            }
        }

        {
            const char * LLAMA_TRACE = getenv("LLAMA_TRACE");
            trace = LLAMA_TRACE ? atoi(LLAMA_TRACE) : 0;

            if (trace) {
                SRV_WRN("LLAMA_TRACE = %d\n", trace);
            }
        }

        {
            const char * LLAMA_SERVER_SLOTS_DEBUG = getenv("LLAMA_SERVER_SLOTS_DEBUG");
            slots_debug = LLAMA_SERVER_SLOTS_DEBUG ? atoi(LLAMA_SERVER_SLOTS_DEBUG) : 0;

            if (slots_debug) {
                SRV_WRN("LLAMA_SERVER_SLOTS_DEBUG = %d\n", slots_debug);
            }
        }

        {
            const char * LLAMA_SERVER_SLOTS_N_DIFF = getenv("LLAMA_SERVER_SLOTS_N_DIFF");
            slots_n_diff = LLAMA_SERVER_SLOTS_N_DIFF ? atoi(LLAMA_SERVER_SLOTS_N_DIFF) : 0;

            if (slots_n_diff) {
                SRV_WRN("LLAMA_SERVER_SLOTS_N_DIFF = %d\n", slots_n_diff);
            }
        }

        // the update_slots() logic will always submit a maximum of n_batch tokens, plus what every seat adds for
        // its generation step (seat_cap() is bounded so that this fits one n_batch view - see seat_cap)
        // note that n_batch can be > n_ctx (e.g. for non-causal attention models such as BERT where the KV cache is not used)
        {
            const int32_t n_batch = llama_n_batch(ctx_tgt);
            const int32_t n_embd  = llama_model_n_embd_inp(model_tgt);
            batch.init(ctx_tgt, std::max(n_batch, (int32_t) seat_cap() * seat_tokens_per_batch()), n_embd);
            if (params_base.prefill_yield_layers > 0) {
                batch_yield.init(ctx_tgt, std::max(n_batch, (int32_t) seat_cap() * seat_tokens_per_batch()), n_embd);
            }
        }

        // decision requests rarely repeat a state, the prompt cache is opt-in for decision models
        if (decision.type != COMMON_DECISION_TYPE_NONE && !params_base.cache_ram_explicit) {
            SRV_INF("%s", "decision model: prompt cache disabled by default, use `--cache-ram N` to enable it\n");
            params_base.cache_ram_mib    = 0;
            params_base.cache_idle_slots = false;
        }

        model_name = server_get_model_name(params_base);

        model_aliases = params_base.model_alias;
        model_tags    = params_base.model_tags;

        // a disk tier without a RAM tier is a configuration, not a contradiction: --cache-ram 0 with a disk
        // destination sends a conversation straight to the disk when it leaves its seat. Without one there is no
        // cache at all, which is what --cache-ram 0 has always meant
        const bool disk_tier = !params_base.slot_save_path.empty() || !params_base.cache_dirs.empty()
                            || params_base.cache_disk_mib != 0;

        // upstream's disk prompt cache would be a second disk tier beside this one, with its own eviction: refused
        // rather than ignored, so a launcher that passes it learns which flags this server reads
        if (!params_base.cache_disk_path.empty()) {
            SRV_ERR("%s", "--cache-disk (upstream disk prompt cache) is not supported by this server, use --cache-tier-dir and --cache-tier-disk-mib\n");
            return false;
        }

        if (params_base.cache_ram_mib != 0 || disk_tier) {
            if (params_base.cache_ram_mib < 0) {
                SRV_TRC("prompt cache is enabled, size limit: %s\n", "no limit");
            } else if (params_base.cache_ram_mib > 0) {
                SRV_TRC("prompt cache is enabled, size limit: %d MiB\n", params_base.cache_ram_mib);
            } else {
                SRV_INF("%s", "prompt cache: the RAM tier is off (--cache-ram 0), the disk tier is on\n");
            }
            if (!disk_tier) {
                SRV_TRC("%s", "use `--cache-ram 0` to disable the prompt cache\n");
            }

            prompt_cache = std::make_unique<server_prompt_cache>(params_base.cache_ram_mib, n_ctx, params_base.slot_save_path, params_base.cache_disk_mib);
            // the pool: the directories this replica writes, --slot-save-path first. The parser gives slot_save_path
            // a trailing separator and a --cache-tier-dir may name the same directory without one, so they are compared
            // as directories and not as strings: as strings the first directory was in the pool twice - two devices
            // where there is one, its records indexed twice, its bytes charged twice against the budget
            const auto same_path = [](const std::string & a, const std::string & b) {
                return l2_same_directory(a, b);
            };

            std::vector<std::string> pool_dirs;

            for (const auto & d : params_base.cache_dirs) {
                if (std::none_of(pool_dirs.begin(), pool_dirs.end(), [&](const std::string & x) { return same_path(x, d); })) {
                    pool_dirs.push_back(d);
                }
            }

            if (std::none_of(pool_dirs.begin(), pool_dirs.end(), [&](const std::string & x) { return same_path(x, params_base.slot_save_path); })) {
                pool_dirs.insert(pool_dirs.begin(), params_base.slot_save_path);
            }

            prompt_cache->disk_dirs = std::move(pool_dirs);
            prompt_cache->model_key      = build_prompt_cache_model_key();
            if (const std::string build = prompt_cache_build_identity(); !build.empty()) {
                SRV_INF(" - L2: model key %s carries build %s\n", prompt_cache->model_key.c_str(), build.c_str());
            }
            // [shard] records under the path key stay readable, and are written over under the content key
            if (params_base.cache_model_key == "content" || params_base.cache_model_key == "portable") {
                const std::string legacy = build_prompt_cache_model_key(/*legacy*/ true);
                if (legacy != prompt_cache->model_key) {
                    prompt_cache->model_key_aliases = { legacy };
                }
                SRV_INF(" - L2: model key %s (%s), also reading %s (path)\n", prompt_cache->model_key.c_str(),
                        params_base.cache_model_key.c_str(), legacy.c_str());
            }
            prompt_cache->has_mtmd       = mctx != nullptr;
            prompt_cache->state_dtype    = params_base.cache_state_dtype;
            // what a match is worth depends on what the state is: per-token rows match at any prefix, one
            // position per sequence only at a depth the entry holds a state at
            prompt_cache->state_recurrent = ctx_tgt_has_recurrent_state;
            prompt_cache->restore_min_tokens = params_base.cache_restore_min_tokens;
            prompt_cache->restore_ckpt_lcp   = params_base.cache_restore_ckpt_lcp;
            prompt_cache->active_seconds = params_base.cache_active_seconds;
            prompt_cache->reap_seconds   = params_base.cache_reap_seconds;
            prompt_cache->active_seconds = params_base.cache_active_seconds;
            prompt_cache->reap_seconds   = params_base.cache_reap_seconds;
            prompt_cache->stale_key_seconds = params_base.cache_stale_key_seconds;
            // write-through is inert without a disk tier: the writer has nowhere to write. -1 means auto: the
            // boundary is priced from the first grouped snapshot's own sizes, and a start value keeps the cadence
            // from being every group until then. Auto with no row groups writes nothing at all
            prompt_cache->wt_auto         = params_base.cache_wt_tokens < 0;
            prompt_cache->wt_tokens       = params_base.cache_wt_tokens >= 0
                ? params_base.cache_wt_tokens
                : server_prompt_cache::WT_AUTO_START;
            prompt_cache->wt_permit_bytes = params_base.cache_wt_permit_mib > 0
                ? 1024ull*1024ull*(size_t) params_base.cache_wt_permit_mib
                : server_prompt_cache_wt_permit_default();
            prompt_cache->wt_stage_cap = 1024ull*1024ull*(size_t) std::max(0, params_base.cache_wt_stage_mib);
            // a test sizes the cap in bytes: a MiB never bites on a test model's rows (4 KiB a window)
            if (const char * v = std::getenv("LLAMA_SERVER_L2_WT_STAGE_BYTES")) {
                const long long n = std::strtoll(v, nullptr, 10);
                if (n > 0) {
                    prompt_cache->wt_stage_cap = (size_t) n;
                }
            }
            // the row-group store sits beside the spill files and needs the same disk tier; a store that will
            // not open is a warning and a whole-state cache, not a failed start
            prompt_cache->group_tokens = params_base.cache_group_tokens;
            prompt_cache->disk_peers   = params_base.cache_disk_peer;
            // [shard] another box's directories, one per directory it serves; a box that does not answer yet is
            // taken to serve one, which is every box without a pool
            for (const auto & url_in : params_base.cache_peer_url) {
                std::string url = url_in;
                while (!url.empty() && url.back() == '/') {
                    url.pop_back();
                }
                std::string err;
                int n_dirs = cache_vfs_dirs(url, err);
                if (n_dirs <= 0) {
                    SRV_WRN(" - L2: peer %s does not answer (%s): reading its first directory\n", url.c_str(), err.c_str());
                    n_dirs = 1;
                }
                for (int d = 0; d < n_dirs; ++d) {
                    prompt_cache->disk_peers.push_back(url + "/d" + std::to_string(d));
                }
                SRV_INF(" - L2: peer %s serves %d director%s\n", url.c_str(), n_dirs, n_dirs == 1 ? "y" : "ies");
            }
            prompt_cache->peer_forward = params_base.cache_peer_forward;
            prompt_cache->peer_ckpt_max = params_base.cache_peer_ckpt;
            cache_vfs_set_rate((double) params_base.cache_peer_mbps);
            prompt_cache->peer_ckpt_lcp       = params_base.cache_peer_ckpt_lcp;
            prompt_cache->peer_whole          = params_base.cache_peer_whole;
            prompt_cache->peer_fallback       = params_base.cache_peer_fallback;
            prompt_cache->fwd_batch_bytes     = (size_t) params_base.cache_peer_forward_batch_mib << 20;
            if (!params_base.cache_serve.empty()) {
                prompt_cache->serve_url = "http://" + params_base.cache_serve[0];
            }
            if (params_base.cache_wire_zstd) {
                if (cache_vfs_set_compress(true)) {
                    SRV_INF("%s", " - L2: wire compression on: byte-shuffle + zstd-1 on fetches, asked and served\n");
                } else {
                    SRV_WRN("%s", " - L2: --cache-tier-wire-zstd: this build has no zstd, fetches stay uncompressed\n");
                }
            }
            cache_vfs_set_streams(params_base.cache_peer_streams);
            for (const auto & spec : params_base.cache_peer_alt) {
                std::vector<std::string> urls;
                std::string cur;
                for (char c : spec + ",") {
                    if (c == ',') {
                        while (!cur.empty() && cur.back() == '/') {
                            cur.pop_back();
                        }
                        if (!cur.empty()) {
                            urls.push_back(cur);
                        }
                        cur.clear();
                    } else {
                        cur += c;
                    }
                }
                for (size_t i = 1; i < urls.size(); ++i) {
                    cache_vfs_add_path(urls[0], urls[i]);
                    SRV_INF(" - L2: peer %s also over %s\n", urls[0].c_str(), urls[i].c_str());
                }
            }
            prompt_cache->tip_records       = params_base.cache_tip_records;
            prompt_cache->tip_budget_bytes  = (size_t) params_base.cache_tip_budget_mib * 1024ull * 1024ull;
            prompt_cache->tip_window_us     = (int64_t) params_base.cache_tip_window_s * 1000 * 1000;
            prompt_cache->tip_mib_per_token = params_base.cache_tip_mib_per_token;
            prompt_cache->tip_idle_us       = (int64_t) params_base.cache_tip_idle_s * 1000 * 1000;
            if (prompt_cache->tip_records) {
                SRV_INF(" - L2: tip records on: at most %d MiB per %d s%s, idle seats after %d s\n",
                        params_base.cache_tip_budget_mib, params_base.cache_tip_window_s,
                        params_base.cache_tip_mib_per_token > 0 ? string_format(", %.3f MiB/token", params_base.cache_tip_mib_per_token).c_str() : "",
                        params_base.cache_tip_idle_s);
            }
            prompt_cache->peer_refresh_ms = params_base.cache_peer_refresh_ms;
            prompt_cache->record_tokens = params_base.cache_record_tokens;
            // the shape of the snapshot an eviction, a shutdown or the end of a turn writes
            prompt_cache->record_grouped = params_base.cache_record_grouped;
            prompt_cache->write_at_reply_end = params_base.cache_write_at_reply_end;
            // the knobs that decide what a pass writes and whether it may: a refused permit is otherwise silent
            // until a whole-state copy appears in the tier, which is a GPU run to read off a skip line
            SRV_INF(" - L2: write permit %zu MiB, write-through %s, records %s, covered release %s\n",
                    prompt_cache->wt_permit_bytes >> 20,
                    params_base.cache_wt_tokens == 0 ? "off" : params_base.cache_wt_tokens < 0 ? "auto" : "on",
                    prompt_cache->record_grouped ? "grouped" : "whole",
                    prompt_cache->covered_release ? "on" : "off");
            // [wear] the two write-policy knobs: how long a record waits, and the shortest prompt worth chunking
            prompt_cache->wt_delay_ms  = 1000 * std::max(0, params_base.cache_wt_delay_s);
            prompt_cache->chunk_tokens = params_base.cache_chunk_tokens;
            prompt_cache->idle_write_ms = 1000 * std::max(0, params_base.cache_idle_write_seconds);
            prompt_cache->disk_direct            = params_base.cache_disk_direct;
            prompt_cache->ram_first              = params_base.cache_ram_first;
            prompt_cache->disk_interval_ms       = 1000ll * params_base.cache_disk_interval_s;
            prompt_cache->disk_batch_interval_ms = 1000ll * params_base.cache_disk_batch_interval_s;
            prompt_cache->batch_active_ms        = 1000ll * params_base.cache_batch_active_s;
            prompt_cache->batch_drop             = params_base.cache_batch_drop;
            prompt_cache->limit_size_cfg         = prompt_cache->limit_size;
            prompt_cache->min_free_bytes         = (size_t) params_base.cache_ram_min_free_mib << 20;
            prompt_cache->batch_shutdown_write   = params_base.cache_disk_batch_shutdown;
            prompt_cache->disk_bytes_per_ms      = params_base.cache_disk_mib_per_s * 1048576.0 / 1000.0;
            if (prompt_cache->ram_first) {
                // the per-turn record is the write this mode exists to avoid
                prompt_cache->write_at_reply_end = false;
                SRV_INF(" - L2: RAM first: %.1f MiB of RAM tier (shrinks under %d MiB available), disk checkpoints "
                        "every %d s (batch %s), paced to %d MiB/s; batch evicted from RAM is %s, at shutdown %s\n",
                        prompt_cache->limit_size / 1048576.0, params_base.cache_ram_min_free_mib,
                        params_base.cache_disk_interval_s,
                        params_base.cache_disk_batch_interval_s > 0 ? string_format("every %d s", params_base.cache_disk_batch_interval_s).c_str() : "never",
                        params_base.cache_disk_mib_per_s,
                        params_base.cache_batch_drop ? "dropped" : "written",
                        params_base.cache_disk_batch_shutdown ? "written" : "dropped");
            }
            prompt_cache->ckpt_tokens  = params_base.cache_ckpt_tokens;
            if (prompt_cache->group_tokens > 0) {
                std::string packs_err;

                if (!prompt_cache->open_packs(packs_err)) {
                    SRV_WRN(" - L2: cannot open the row-group store (%s), write-through keeps whole states\n",
                            packs_err.c_str());
                }
            }
            {
                // the checkpoint states have their own store, whatever the row-group setting: a record that
                // names them carries none of their bytes
                std::string ckpt_err;

                if (!prompt_cache->open_ckpt_store(ckpt_err)) {
                    SRV_WRN(" - L2: cannot open the checkpoint store (%s), records carry checkpoint states inline\n",
                            ckpt_err.c_str());
                }
            }
            // the restore runs on the server thread, so it is read in units with the task queue drained around
            // each one: a cancel or a /slots request is answered between units, not after the whole state arrived
            prompt_cache->restore_unit_mib = params_base.cache_restore_unit_mib;
            // a spill file carries this much checkpoint state per entry, and that is what a conversation restored
            // after a restart resumes from; the writer copies it out of the checkpoints the slot already holds, so
            // the file's size is bounded here, not by how many checkpoints the conversation accumulated
            prompt_cache->spill_ckpt_bytes = 1024ull*1024ull*(size_t) (params_base.cache_spill_ckpt_mib < 0 ? 0 : params_base.cache_spill_ckpt_mib);
            // [cache-trail] and whether a record carries the states this store lacks too, which is what keeps a
            // conversation's resume points through a replica hop or a disk round trip
            prompt_cache->carry_ckpt_trail = params_base.cache_carry_ckpt_trail;
            // [budget] and whether the ceiling may take a resume point no record gives back rather than refuse the
            // next conversation: a read at the next restore costs less than an entry nothing can be admitted into
            prompt_cache->shed_unwritten       = params_base.cache_shed_unwritten_ckpt;
            // [wear] and how many of a superseded record's states the successor holds for it, so the next record
            // names those depths instead of writing them again, and whether a closed --cache-tier-ckpt-tokens gate keeps
            // naming the states the store already holds (naming one writes nothing)
            prompt_cache->ckpt_trail_keep      = params_base.cache_ckpt_trail_keep;
            prompt_cache->ckpt_interval_names  = params_base.cache_ckpt_interval_names;
            // [wear] and the same for a superseded record's row groups, which a whole-state successor names none of
            prompt_cache->wt_trail_keep        = params_base.cache_wt_trail_keep;
            // [near-superseded] how much of an older record a longer one must cover for the older one to be a stale
            // depth of it (0 = exact prefixes only), and the least number of tokens that may be covered
            prompt_cache->near_superseded_pct        = params_base.cache_near_superseded_pct;
            prompt_cache->near_superseded_min_tokens = params_base.cache_near_superseded_min_tokens;
            // [wear] and whether the reply-end record is the conversation's tip record, which is what lets the
            // release adopt it rather than write the same state again
            prompt_cache->record_at_tip        = params_base.cache_record_at_tip;
            // [hold-tip] and whether that state is kept in RAM instead, until the conversation leaves it. Without a
            // RAM tier there is nowhere to hold it: the seat is the only copy, so every write happens as before
            prompt_cache->hold_tip             = params_base.cache_hold_tip && prompt_cache->ram_tier;
            if (params_base.cache_hold_tip && !prompt_cache->ram_tier) {
                SRV_WRN(" - L2: %s", "--cache-tier-hold-tip needs --cache-ram (a state is held in a resident entry): the "
                        "flag is inert, one record per turn as before\n");
            }
            if (prompt_cache->hold_tip) {
                SRV_INF(" - L2: %s", "the tip state is held in RAM: a conversation writes its record when it leaves "
                        "RAM, and a crash loses at most one --cache-tier-ckpt-tokens interval of it\n");
            }
            // [wear] and whether a release the disk already covers writes only the rows past its record
            prompt_cache->covered_release      = params_base.cache_covered_release;
            // [wear] and whether a state off its seat is written as the row groups a seat would write
            prompt_cache->spill_grouped        = params_base.cache_spill_grouped;
            prompt_cache->split_ctx            = [this](bool dft) { return dft ? ctx_dft : ctx_tgt; };
            // the dense band at the top of a record's trail is one grid span: that is the depth promise the grid
            // makes to a reader, and with the grid off the min-step is the only spacing the seat is held to
            prompt_cache->ckpt_band_tokens = params_base.checkpoint_grid > 0
                ? params_base.checkpoint_grid : params_base.checkpoint_min_step;
            // the rung that sheds RAM leaves the entry its draft state unless asked not to: a record without it
            // restores a seat that cannot speculate, and no prefill of it is cheap at the depth a spill is for
            prompt_cache->degrade_keep_draft = params_base.cache_degrade_keep_draft;
            prompt_cache->restore_yield    = [this](const std::function<void()> & work) {
                queue_tasks.yield_to_queue(work);
            };
            // [mover] a read finished on the mover thread: wake the loop so it polls, pops the deferred task that
            // was waiting for it, and installs from the staging
            prompt_cache->fetch_wake       = [this]() {
                server_task task(SERVER_TASK_TYPE_NEXT_RESPONSE);
                task.id = queue_tasks.get_new_id();
                queue_tasks.post(std::move(task));
            };
            // [writer] the same for a finished write: poll_writes() runs on an update, so a write that lands while
            // every seat is idle waits for the next request - its buffers mapped and its entry stuck on "writing"
            prompt_cache->write_wake       = [this]() {
                server_task task(SERVER_TASK_TYPE_NEXT_RESPONSE);
                task.id = queue_tasks.get_new_id();
                queue_tasks.post(std::move(task));
            };
            // a staged read nobody is waiting for any more is dropped (cancelled, relaunched elsewhere,
            // answered). Wired here, with fetch_wake, and not in init(): load_model() runs again on every wake
            // from sleep and builds a new cache, which would otherwise have no idea what the queue is waiting for
            prompt_cache->task_waiting     = [this](uint64_t key) { return queue_tasks.deferred_with_fetch(key); };
            prompt_cache->task_cancelled   = [this](uint64_t key) { return queue_tasks.fetch_cancelled(key); };
            // [restore-slice] the budget one pass of the loop spends installing a restore. With it the install runs
            // between decode steps instead of holding the loop; 0 is the one blocking call it has always been
            prompt_cache->install_slice_us = (int64_t) params_base.restore_install_slice_ms * 1000;
            if (prompt_cache->install_slice_us > 0) {
                SRV_INF(" - L2: %s", "a restore is installed in slices between the decode steps, so the seats that "
                        "are generating keep generating while one seat is being filled\n");
            }
            prompt_cache->sweep_orphans();
            // [mover] the read side of a restore runs here from now on: its own thread, and the host buffer type
            // the device offers so the install copies from pinned memory
            prompt_cache->open_peers();
            // the staging budget: its own flag, else a share of the RAM tier - floored so a small tier still stages
            // one record, and capped so --cache-ram -1 (no limit) does not become an unbounded promise
            if (params_base.cache_stage_mib > 0) {
                prompt_cache->stage_bytes_cap = (size_t) params_base.cache_stage_mib * 1024ull * 1024ull;
            } else if (params_base.cache_ram_mib > 0) {
                prompt_cache->stage_bytes_cap = std::min<size_t>(2ull * 1024 * 1024 * 1024,
                        std::max<size_t>(64ull * 1024 * 1024,
                                         (size_t) params_base.cache_ram_mib * 1024ull * 1024ull / 8));
            } else {
                prompt_cache->stage_bytes_cap = 64ull * 1024 * 1024;   // no tier: one small record at a time
            }
            prompt_cache->start_mover();

            // [l2-persist] adopt whatever the previous run (or the pre-sleep cache)
            // left behind for this exact model. Only headers are read here; the KV
            // bulk stays on disk until an entry actually wins a prefix match.
            prompt_cache->index_disk();

            // every record on disk has now said which groups it names, so from here a group with no record naming
            // it really is free and trim_disk() may punch one. Until this line the store treats every group as
            // referenced, because at startup every one of them looks free - punching then deletes conversations
            if (prompt_cache->packs) {
                prompt_cache->packs->mark_seeded();
            }
            if (prompt_cache->packs_ckpt) {
                prompt_cache->packs_ckpt->mark_seeded();
            }

            // and give back what no record names, now that the records have spoken: a directory that took a
            // crash, or a replica that punched late, otherwise holds its dead groups until some request happens
            // to run trim_disk() - which on an idle server is never
            if (prompt_cache->bytes_reclaimable() > 0) {
                prompt_cache->reclaim_packs();
            }

            // [shard] the records this box writes, served read-only to the other boxes
            if (!params_base.cache_serve.empty()) {
                start_cache_serve();
            }
        } else {
            SRV_TRC("%s", "prompt cache is disabled - use `--cache-ram N` to enable it\n");
        }
        SRV_TRC("%s", "for more info see https://github.com/ggml-org/llama.cpp/pull/16391\n");

        if (params_base.n_ctx_checkpoints > 0) {
            SRV_TRC("context checkpoints enabled, max = %d, min spacing = %d, grid = %d\n",
                    params_base.n_ctx_checkpoints, params_base.checkpoint_min_step, params_base.checkpoint_grid);
        } else {
            SRV_TRC("%s", "context checkpoints disabled\n");
        }

        if (params_base.boot_digest > 0 && !is_resume) {
            boot_digest(params_base.boot_digest);
        }

        // propagate new defaults back to caller
        params = params_base;

        if (!is_resume) {
            return init();
        }

        if (callback_state) {
            callback_state(SERVER_STATE_READY, {});
        }

        return true;
    }

    // unlike load_model(), this is only called once during initialization
    bool init() {
        GGML_ASSERT(ctx_tgt   != nullptr);
        GGML_ASSERT(model_tgt != nullptr);

        GGML_ASSERT(!sleeping);

        // wiring up server queues
        queue_tasks.on_new_task([this](server_task && task, bool is_yielding) {
            return process_single_task(std::move(task), is_yielding);
        });
        // [admission] how long a deferred task may lose the seat to a cheaper one (see pop_deferred_task)
        queue_tasks.deferred_aging_ms = params_base.slot_defer_aging_ms;
        // [mover] a deferred task that is waiting for a record to be read is not a candidate until it is
        queue_tasks.fetch_ready = [this](uint64_t key) { return prompt_cache && prompt_cache->fetch_ready(key); };
        queue_tasks.on_update_slots([this]() {
            update_slots();
        });
        queue_tasks.on_sleeping_state([this](bool sleeping) {
            handle_sleeping_state(sleeping);
        });

        metrics.init();

        // [srf] the order decides who spends a capped pass; with no cap the whole batch goes to one prompt, so a
        // server started this way runs the old rule while reading like shortest-first
        if (params_base.prefill_order_policy == 1 && params_base.prefill_chunk <= 0) {
            SRV_WRN("%s", "--prefill-order srf has no effect without --prefill-chunk\n");
        }
        {
            server_rt_params rp;
            rp.on          = params_base.rt_sched;
            rp.itl_ms      = params_base.rt_itl_ms;
            rp.bg_share    = params_base.rt_bg_share;
            rp.split_ratio = params_base.rt_split_ratio;
            rp.burst       = params_base.rt_burst;
            rp.deep_min    = params_base.rt_deep_min;
            rp.bg_chunk    = params_base.rt_bg_chunk;
            rt_sched = server_rt_sched(rp);
            if (rp.on) {
                SRV_INF("[rt-sched] on: itl %.1f ms, background floor %.2f, split at %.1fx, deep past %d tokens, background chunk %d\n",
                        (double) rp.itl_ms, (double) rp.bg_share, (double) rp.split_ratio, rp.deep_min, rp.bg_chunk);
            }
        }
        rt_trace_init();
        // darwin runs --prefill-fair, and srf's aged key replaces the rotation it chooses with, so fair adds
        // nothing while srf is set: say which rule is in force instead of letting the flags argue silently
        if (params_base.prefill_order_policy == 1 && params_base.prefill_fair) {
            SRV_WRN("%s", "--prefill-order srf picks the holder; --prefill-fair is ignored while it is set\n");
        }
        // the pass bound is srf's ageing bound only: with the rotation in force nothing counts passes
        if (params_base.prefill_order_policy != 1 && params_base.prefill_max_wait_passes >= 0) {
            SRV_WRN("%s", "--prefill-max-wait-passes has no effect without --prefill-order srf\n");
        }

        if (params_base.cache_idle_slots) {
            if (params_base.cache_ram_mib == 0) {
                SRV_WRN("%s", "--cache-idle-slots requires --cache-ram, disabling\n");
                params_base.cache_idle_slots = false;
            } else {
                if (params_base.kv_unified) {
                    SRV_TRC("%s", "idle slots will be saved to prompt cache and cleared upon starting a new task\n");
                } else {
                    // without a unified KV cache, clearing a slot frees no reusable room, so we only
                    // publish a RAM-cache copy of idle slots (their KV stays in VRAM) [TAG_IDLE_SLOT_CLEAR]
                    SRV_TRC("%s", "idle slots will be saved to prompt cache upon starting a new task\n");
                }
                SRV_DBG("%s", "__TEST_TAG_CACHE_IDLE_SLOTS_ENABLED__\n");
            }
        }

        {
            const std::string & cfg = params_base.ui_config_json;
            if (!cfg.empty()) {
                try {
                    json json_settings = json::parse(cfg);
                    json_ui_settings = json_settings;
                } catch (const std::exception & e) {
                    SRV_ERR("%s: failed to parse UI config: %s\n", __func__, e.what());
                    return false;
                }
            }
        }

        // populate chat template params
        {
            common_chat_templates_ptr chat_templates;
            bool enable_thinking = false;

            try {
                chat_templates = common_chat_templates_init(model_tgt, params_base.chat_template);

                SRV_TRC("%s: chat template, example_format: '%s'\n", __func__,
                    common_chat_format_example(chat_templates.get(), params_base.use_jinja, params_base.default_template_kwargs).c_str());

                // thinking is enabled if:
                // 1. It's not explicitly disabled via --reasoning off
                // 2. The chat template supports it
                const bool template_supports_thinking = params_base.use_jinja && common_chat_templates_support_enable_thinking(chat_templates.get());
                enable_thinking = params_base.enable_reasoning != 0 && template_supports_thinking;
                SRV_TRC("%s: chat template, thinking = %d\n", __func__, enable_thinking);
            } catch (const std::exception & e) {
                SRV_ERR("%s: chat template parsing error: %s\n", __func__, e.what());
                SRV_ERR("%s: please consider disabling jinja via --no-jinja, or use a custom chat template via --chat-template\n", __func__);
                SRV_ERR("%s: for example: --no-jinja --chat-template chatml\n", __func__);
                return false;
            }

            try {
                asr_prompt = server_chat_get_asr_prompt(model_tgt);
            } catch (const std::exception & e) {
                SRV_ERR("%s: \"asr\" chat template error: %s\n", __func__, e.what());
                return false;
            }

            // IMPORTANT: chat_params is reused across sleeping / resuming states,
            //            never store llama_context/llama_model pointers in chat_params,
            //            as they may be invalidated after sleeping
            chat_params = {
                /* use_jinja             */ params_base.use_jinja,
                /* prefill_assistant     */ params_base.prefill_assistant,
                /* reasoning_format      */ params_base.reasoning_format,
                /* chat_template_kwargs  */ params_base.default_template_kwargs,
                /* tmpls                 */ std::move(chat_templates),
                /* allow_image           */ mtmd_cap.vision,
                /* allow_audio           */ mtmd_cap.audio,
                /* allow_video           */ mtmd_cap.video,
                /* enable_thinking       */ enable_thinking,
                /* reasoning_budget      */ params_base.sampling.reasoning_budget_tokens,
                /* reasoning_budget_msg  */ params_base.sampling.reasoning_budget_message,
                /* media_path            */ params_base.media_path,
                /* media_allow_private   */ params_base.media_allow_private_urls,
                /* force_pure_content    */ params_base.force_pure_content_parser,
                /* tool_grammar_lazy     */ params_base.tool_grammar_lazy,
                /* json_schema           */ params_base.sampling.json_schema
            };
            chat_params.tool_none_strip = params_base.tool_none_strip;
            chat_params.tool_none_reminder = params_base.tool_none_reminder;
            chat_params.reasoning_budget_low    = params_base.sampling.reasoning_budget_low;
            chat_params.reasoning_budget_medium = params_base.sampling.reasoning_budget_medium;
            chat_params.prompt_hints    = params_base.prompt_hints;

            {
                auto caps = common_chat_templates_get_caps(chat_params.tmpls.get());
                auto it = params_base.default_template_kwargs.find("preserve_reasoning");
                bool supported = caps.at("supports_preserve_reasoning").get<bool>();
                bool specified = params_base.preserve_reasoning_specified;
                // note: the kwarg is enabled by default if not specified explicitly, so check the value
                bool enabled = it != params_base.default_template_kwargs.end() && it->second == "true";
                if (supported) {
                    SRV_TRC("preserve_reasoning kwarg: %s\n",
                            it == params_base.default_template_kwargs.end() ? "unset (template default)" : it->second.c_str());
                } else {
                    SRV_TRC("%s", "preserve_reasoning kwarg: not supported by template\n");
                }
                if (supported && !specified) {
                    SRV_WRN("%s", "chat template supports preserving reasoning, it is enabled by default (may use more tokens, disable via --no-reasoning-preserve)\n");
                }
                if (supported && !enabled) {
                    SRV_INF("%s", "chat template supports preserving reasoning, consider enabling it via --reasoning-preserve\n");
                }
                if (!supported && specified && enabled) {
                    SRV_WRN("%s", "chat template does NOT support preserving reasoning, --reasoning-preserve has no effect\n");
                }
            }
        }

        return true;
    }

    server_slot * get_slot_by_id(int id_slot) {
        // [seats] a pinned id names a seat by index, and seats above the floor come and go. Rather than wrap onto
        // a different seat (a save on 3 restored onto 0), an id below the cap gets its seats back; one above it is refused
        while (id_slot >= 0 && (size_t) id_slot >= slots.size() && seat_add("a pinned slot id") != nullptr) {
        }

        for (server_slot & slot : slots) {
            if (slot.id == id_slot) {
                return &slot;
            }
        }

        return nullptr;
    }

    // the slot currently driving a sequence, or nullptr. A batch token carries a seq id, not a slot index,
    // and the seat can have let the sequence go (finished, cancelled, yielded) before the metrics see the batch
    server_slot * get_slot_by_seq_id(llama_seq_id seq_id) {
        for (server_slot & slot : slots) {
            if (slot.bound() && slot.seq_id == seq_id) {
                return &slot;
            }
        }

        return nullptr;
    }

    //
    // [seq] the registry: sequences outlive seats (T2.3), and the ceiling of ids moves with them (seq-max)
    //

    bool seq_running(const server_sequence & s) const {
        return s.slot != nullptr && s.slot->is_processing();
    }

    // [restore-slice] a sequence whose rows are being put in, slice by slice, is neither a finished conversation nor
    // an empty one: it is not evicted, not saved, not matched to another task, and not priced as a resident
    bool seq_installing(const server_sequence & s) const {
        return s.installing || (s.slot != nullptr && s.slot->installing_restore);
    }

    const server_prompt & seq_prompt(const server_sequence & s) const {
        return s.slot != nullptr ? s.slot->prompt : s.prompt;
    }

    // how far this conversation is known to have reached the disk tier, from whichever side holds its prompt:
    // the seat while it is driven, the record while it waits
    int seq_wt_written(const server_sequence & s) const {
        const int cursor   = s.slot != nullptr ? s.slot->wt_n_tokens   : s.wt_n_tokens;
        const int recorded = s.slot != nullptr ? s.slot->wt_n_recorded : s.wt_n_recorded;
        const int tip_at   = s.slot != nullptr ? s.slot->wt_tip_at : s.wt_tip_at;

        // [wear] --cache-tier-record-at-tip: a reply-end record reaches the conversation's tip, past the last whole window
        // the cursor counts, so that file is the one the release should take instead of writing the state again
        // [shard] and so does the tip record a takeover or a fallback wrote
        const bool adopt = prompt_cache != nullptr &&
            (prompt_cache->record_at_tip || prompt_cache->tip_records || (tip_at > 0 && tip_at == recorded) ||
             seq_prompt(s).tokens.has_media());
        return adopt ? std::max(cursor, recorded) : cursor;
    }

    // the groups that written point was made of, or null when the conversation was written as whole states; the
    // two travel together, and a save that had the count without the list would write a whole state over rows
    // the packs already hold
    const std::vector<cache_group_id> * seq_wt_groups(const server_sequence & s) const {
        const std::vector<cache_group_id> & g = s.slot != nullptr ? s.slot->wt_groups : s.wt_groups;
        return g.empty() ? nullptr : &g;
    }

    const std::vector<cache_group_id> * seq_wt_draft_groups(const server_sequence & s) const {
        const std::vector<cache_group_id> & g = s.slot != nullptr ? s.slot->wt_draft_groups : s.wt_draft_groups;
        return g.empty() ? nullptr : &g;
    }

    // what the context says right now, never a cached copy: it moves
    uint32_t seq_ceiling() const {
        return llama_n_seq_max(ctx_tgt);
    }

    // how far the ceiling may be raised: --seq-max when given, else the library maximum
    static uint32_t seq_ceiling_floor() {
        static const uint32_t floor = [] {
            const char * e = std::getenv("LLAMA_SEQ_CEILING_FLOOR");
            return e != nullptr ? (uint32_t) std::max(0, std::atoi(e)) : 0u;
        }();
        return floor;
    }

    uint32_t seq_ceiling_cap() const {
        return params_base.n_seq_max > 0 ? (uint32_t) params_base.n_seq_max : (uint32_t) llama_max_parallel_sequences();
    }

    server_sequence * seq_by_id(llama_seq_id id) {
        for (auto & s : seqs) {
            if (s.seq_id == id) {
                return &s;
            }
        }
        return nullptr;
    }

    // [seq] an id handed out for a restore that has not landed yet: no record holds it, but the ceiling must
    // not drop below it and nobody else may be given it. Measured 2026-09-17: the resume of a 200k-token
    // generation acquired id 3 by raising the ceiling to 4, the pool grow that followed found the id idle
    // (seq_id_highest() saw 2) and lowered the ceiling to 3, the restore into id 3 failed, and the clean-up
    // seq_rm(3) aborted the server
    llama_seq_id seq_id_reserved = -1;

    llama_seq_id seq_id_free() {
        const uint32_t n = seq_ceiling();
        for (uint32_t id = 0; id < n; ++id) {
            if ((llama_seq_id) id != seq_id_reserved && seq_by_id(id) == nullptr) {
                return id;
            }
        }
        return -1;
    }

    llama_seq_id seq_id_highest() const {
        llama_seq_id res = seq_id_reserved;
        for (const auto & s : seqs) {
            res = std::max(res, s.seq_id);
        }
        return res;
    }

    server_sequence & seq_create(llama_seq_id id) {
        GGML_ASSERT(id >= 0 && seq_by_id(id) == nullptr);

        seqs.emplace_back();
        auto & s = seqs.back();

        s.seq_id      = id;
        s.t_last_used = ggml_time_us();
        s.prompt.tokens.has_mtmd = mctx != nullptr;

        return s;
    }

    // drop a record: unseat it, remove its cells (unless the context is already gone), forget it
    void seq_erase(server_sequence & s, bool rm_cells = true) {
        if (s.slot != nullptr) {
            auto & slot = *s.slot;
            GGML_ASSERT(!slot.is_processing());
            slot.prompt.clear();
            slot.wt_n_tokens = 0; // the seat holds no conversation now, so it has written nothing
            slot.wt_groups.clear();
            slot.wt_draft_groups.clear();
            slot.wt_n_whole = 0;
            slot.prompt.tokens.has_mtmd = mctx != nullptr;
            slot.seq    = nullptr;
            slot.seq_id = -1;
        }

        if (rm_cells && s.seq_id >= 0 && ctx_tgt != nullptr) {
            seq_mem.seq_rm(s.seq_id, -1, -1);
        }

        for (auto it = seqs.begin(); it != seqs.end(); ++it) {
            if (&*it == &s) {
                seqs.erase(it);
                return;
            }
        }

        GGML_ABORT("sequence is not in the registry");
    }

    // [evict] what an eviction is FOR decides who goes. A resident sequence has two costs and only one scales
    // with depth: a FIXED cost per id (its state rows and compute-buffer share, which llama_seq_max_cost prices
    // per device - ~437 MiB on GLM, the same at 1 token or 250k) and its cells, one per token. Rebuild is linear
    // in tokens (prefill), so per MiB HELD a deep context is worth ~10x a shallow one: the shallow one pays the
    // whole fixed cost for a few cells. Hence two orders, by which resource is short:
    //   SEQ_NEED_ID     every eviction frees the same fixed cost; the only question is who is needed next: LRU
    //   SEQ_NEED_CELLS  cells are short, the fixed cost is not; the shallowest go first, as many as it takes,
    //                   rather than one deep victim that costs the most to rebuild
    // Empty sequences go first either way: they hold an id and nothing else. The inputs are logged at the
    // eviction (seq_evict) so the choice can be read back and argued with.
    enum seq_need {
        SEQ_NEED_ID,
        SEQ_NEED_CELLS,
    };

    static const char * seq_need_str(seq_need need) {
        return need == SEQ_NEED_ID ? "id-bound" : "token-bound";
    }

    // finished sequences nobody is decoding, cheapest to give up first for `need`
    std::vector<server_sequence *> seq_evictable(seq_need need = SEQ_NEED_ID) {
        std::vector<server_sequence *> res;
        for (auto & s : seqs) {
            if (s.offloaded() || s.mid_flight() || seq_running(s) || seq_installing(s)) {
                continue;
            }
            res.push_back(&s);
        }
        std::sort(res.begin(), res.end(), [&](const server_sequence * a, const server_sequence * b) {
            // [hint] what the conversation said about its next turn outranks how cheap it is to drop: one
            // that is not coming back goes first (0), one nobody said anything about keeps the order it
            // always had (1, so an unhinted server is unchanged), one that is expected back is kept as
            // long as anything else can go (2)
            const auto hint_key = [](const server_sequence * s) {
                if (s->hint_next_turn_at < 0) {
                    return 1;   // nobody said anything: today's order
                }
                if (s->hint_next_turn_at == 0 || s->hint_next_turn_at <= ggml_time_ms()) {
                    return 0;   // not soon, or the instant it expected has passed: it goes first
                }
                return 2;       // expected back: keep it while anything else can go
            };
            const int ka = hint_key(a);
            const int kb = hint_key(b);
            if (ka != kb) {
                return ka < kb;
            }
            const size_t na = seq_prompt(*a).tokens.size();
            const size_t nb = seq_prompt(*b).tokens.size();
            if ((na == 0) != (nb == 0)) {
                return na == 0;
            }
            if (need == SEQ_NEED_CELLS && na != nb) {
                return na < nb;
            }
            return a->t_last_used < b->t_last_used;
        });
        return res;
    }

    // the fixed cost of one more id, summed over devices, as the loaded model prices it right now (arithmetic on
    // a cached measurement, no allocation). -1: the context cannot say
    double seq_fixed_cost_mib() const {
        ggml_backend_buffer_type_t bufts[16];
        size_t sizes[16];
        const int32_t n = llama_seq_max_cost(ctx_tgt, seq_ceiling() + 1, bufts, sizes, 16);
        if (n < 0) {
            return -1.0;
        }
        size_t total = 0;
        for (int32_t i = 0; i < std::min<int32_t>(n, 16); ++i) {
            total += sizes[i];
        }
        return total / 1048576.0;
    }

    // yielded generations waiting for a seat, oldest suspension first
    std::vector<server_sequence *> seq_mid_flight(bool resident_only) {
        std::vector<server_sequence *> res;
        for (auto & s : seqs) {
            if (!s.mid_flight() || s.seated()) {
                continue;
            }
            if (resident_only && s.offloaded()) {
                continue;
            }
            res.push_back(&s);
        }
        std::sort(res.begin(), res.end(), [](const server_sequence * a, const server_sequence * b) {
            return a->t_suspended_ms < b->t_suspended_ms;
        });
        return res;
    }

    // [pool] the resume backoff's own wake. Deferring a refused resume until `t_next_resume_ms` takes the attempt
    // out of the pass, and the queue's idle wait does not run update_slots() - so without a wake of its own the
    // retry only happens when the *next* request arrives, and a request waiting for exactly that resume waits
    // forever on a quiet server. The queue consults this once a second (max_wait_time in server-queue.cpp), which
    // is the floor the backoff is measured against anyway: the point of the backoff is that a refused resume costs
    // one pass a second at most, and this is what makes it one a second *at least* too.
    bool resume_backoff_due() const {
        const int64_t now = ggml_time_ms();
        for (const auto & s : seqs) {
            if (s.t_next_resume_ms != 0 && s.t_next_resume_ms <= now) {
                return true;
            }
        }
        return false;
    }

    // [seq] a finished conversation leaves the KV: into the prompt cache when there is one and it takes it,
    // then its cells go and the record with them. A refused save (state over the cache limit) keeps the
    // sequence unless `force` - the caller decided losing it beats the alternative. No cache at all means
    // the conversation is lost, as it always was, and the log says so.
    bool seq_evict(server_sequence & s, bool force, const char * why, seq_need need = SEQ_NEED_ID) {
        GGML_ASSERT(!s.offloaded() && !s.mid_flight() && !seq_running(s));

        const auto & prompt = seq_prompt(s);
        const size_t nt = prompt.tokens.size();

        if (nt > 0) {
            const char * where = s.slot != nullptr ? "slot" : "sequence";
            const int    which = s.slot != nullptr ? s.slot->id : s.seq_id;

            // [evict] the inputs to the choice, in one line: what the victim holds, what it costs to bring back at
            // the measured prefill rate, how long it has been idle, and the regime the pool is in
            {
                const double tps     = metrics.prompt.time > 0 ? (double) metrics.prompt.count / metrics.prompt.time * 1e6 : 0.0;
                const double rebuild = tps > 0 ? nt / tps : -1.0;
                size_t n_ids = 0;
                for (const auto & o : seqs) {
                    n_ids += o.seq_id >= 0;
                }
                SRV_INF("evicting sequence %d [%s]: %zu tokens, idle %.1f s, rebuild ~%.1f s at %.0f t/s; pool: %zu ids of %u at ~%.0f MiB fixed each, %zu cells held of %d (%s)\n",
                        s.seq_id, seq_need_str(need), nt, (ggml_time_us() - s.t_last_used) / 1e6, rebuild, tps,
                        n_ids, seq_ceiling(), seq_fixed_cost_mib(), pool_cells_held(), llama_n_ctx(ctx_tgt), why);
            }

            if (prompt_cache) {
                // the seat's written point travels with the save: rows already on disk are adopted, not copied
                // out of the pool a second time
                // a forced eviction loses the conversation unless the save lands, so it waits for its pieces
                const bool saved = prompt_state_save(*prompt_cache, ctx_tgt, ctx_dft, s.seq_id, prompt,
                                                      seq_wt_written(s), seq_wt_groups(s), seq_wt_draft_groups(s), /*must_save*/ force,
                                                      prompt_cache->ckpt_tokens, 0, /*wait_pieces*/ force);
                if (saved) {
                    prompt_cache->update();
                }
                if (saved || prompt_cache->contains(prompt)) {
                    SRV_WRN("purging %s %d with %zu tokens (saved to the prompt cache, %s)\n", where, which, nt, why);
                } else if (!force) {
                    SRV_WRN("%s %d: state exceeds the prompt cache limit - keeping its context instead of purging it\n", where, which);
                    // written in pieces on the passes that follow, so a later eviction finds it on disk
                    s.pieces_owed = s.pieces_owed || seq_drain_possible(s);
                    return false;
                } else {
                    SRV_WRN("purging %s %d with %zu tokens (the prompt cache refused it, conversation lost, %s)\n", where, which, nt, why);
                }
            } else {
                SRV_WRN("purging %s %d with %zu tokens (no prompt cache, conversation lost, %s)\n", where, which, nt, why);
            }
        }

        seq_erase(s);

        return true;
    }

    // [probe] what a request with these tokens would find, without touching anything: no load, no spill, no
    // cell, no LRU move. Four tiers - the cells of a resident sequence, a prompt-cache entry in RAM, a record
    // spilled to this replica's disk, a record in a peer's directory - with the depth each would actually
    // resume from and what that costs. Read-only by construction: every call here is const on the cache and
    // reads sequences and nothing else. See docs/HARNESS-HINTS.md
    json cache_probe(const server_tokens & tokens, bool media) {
        // measured on this box: a host-to-device copy of a whole state, and one stream of buffered NVMe
        constexpr double copy_bps = 25e9;
        constexpr double disk_bps = 8e9;

        json per_tier = json::array();
        int  best     = 0;
        const char * best_tier = "none";
        double best_ms = 0.0;

        auto offer = [&](const char * tier, int depth, double ms) {
            per_tier.push_back({{ "tier", tier }, { "tokens", depth }});
            if (depth > best) {
                best      = depth;
                best_tier = tier;
                best_ms   = ms;
            }
        };

        // vram: a live sequence's cells. The depth is what the seat's own reuse would serve: the prefix, and
        // on a hybrid/recurrent model the deepest checkpoint the sequence can rewind to. A sequence that is
        // being decoded right now is included: its cells are the warmest state there is
        int vram = 0;
        for (const auto & s : seqs) {
            if (s.offloaded() || s.mid_flight()) {
                continue;
            }
            const auto & p = seq_prompt(s).tokens;
            if (p.empty()) {
                continue;
            }
            const int lcp = (int) p.get_common_prefix(tokens);

            int depth = std::min(lcp, (int) p.size());
            if (ctx_tgt_has_recurrent_state && lcp < (int) p.size()) {
                depth = 0;
                for (const auto & ck : seq_prompt(s).checkpoints) {
                    if ((int) ck->n_tokens <= lcp && (int) ck->n_tokens > depth) {
                        depth = (int) ck->n_tokens;
                    }
                }
            }
            vram = std::max(vram, depth);
        }
        offer("vram", vram, 0.0);

        // ram, disk and peer: the prompt cache's own entries, ranked the way a launch ranks them - the keep
        // floor of find_better(), the lora of this configuration, and the depth a restore would actually resume
        // from (a recurrent state resumes at a checkpoint, never at a prefix)
        int ram = 0, disk = 0, peer = 0;
        size_t ram_bytes = 0, disk_bytes = 0, peer_bytes = 0;
        if (prompt_cache) {
            for (const auto & st : prompt_cache->states) {
                if (st.dropped || st.broken) {
                    continue;   // a launch clears a dropped entry and cannot install one whose rows are gone
                }
                if (lora_should_clear_cache(st.prompt.lora, params_base.lora_adapters)) {
                    continue;   // made under another lora config: a launch would clear it
                }
                const int lcp = (int) st.prompt.tokens.get_common_prefix(tokens);
                if (lcp == 0) {
                    continue;
                }
                const int depth = prompt_cache->restorable_depth(st, lcp);
                // find_better()'s floor and its recurrent exception, from the same function: an entry the probe
                // rejects here while load() takes it is a miss reported for a prompt the server then serves
                if (!l2_keep_candidate(st.prompt.tokens.size(), lcp, depth, prompt_cache->state_recurrent)) {
                    continue;
                }
                if (depth == 0) {
                    continue;   // nothing of this request would resume there
                }
                const size_t bytes = st.spilled() ? st.spill_bytes : (st.data.main.size() + st.data.drft.size());
                auto & tier_depth = st.from_peer ? peer : (st.spilled() ? disk : ram);
                auto & tier_bytes = st.from_peer ? peer_bytes : (st.spilled() ? disk_bytes : ram_bytes);
                if (depth > tier_depth) {
                    tier_depth = depth;
                    tier_bytes = bytes;
                }
            }
        }
        offer("ram",  ram,  1000.0 * (double) ram_bytes  / copy_bps);
        offer("disk", disk, 1000.0 * (double) disk_bytes / disk_bps + 1000.0 * (double) disk_bytes / copy_bps);
        offer("peer", peer, 1000.0 * (double) peer_bytes / disk_bps + 1000.0 * (double) peer_bytes / copy_bps);

        json out;
        out["prompt_tokens"] = (int) tokens.size();
        out["media"] = media;
        out["best"] = {{ "tier", best_tier }, { "tokens", best }, { "est_restore_ms", best_ms }};

        // what a launch would actually do with this prompt, from an empty seat: per_tier answers "what is
        // warm somewhere", this answers "would this request reuse anything". A ratio of best to prompt_tokens
        // cannot tell a restore from a preamble matching a preamble, which is how a 158/208 "Warm" read
        // ended in a 212k-token prefill
        const auto choice = prompt_cache
            ? prompt_cache->probe_choice(tokens, params_base.lora_adapters, ctx_tgt)
            : server_prompt_cache::l2_choice{};

        out["best_lcp_tokens"]   = choice.lcp;
        out["best_entry_tokens"] = choice.entry_tokens;
        out["f_keep"]            = choice.f_keep;
        out["f_sim"]             = choice.f_sim;
        out["would_restore"]     = choice.would_restore;
        out["reuse_tokens"]      = choice.reuse;

        out["per_tier"] = per_tier;
        return out;
    }

    // [pool-suspend] the host bytes the suspended generations hold: the copies the registry keeps for conversations
    // off their seat. This is the figure the [mem] line prints as `sequence copies`, and the one --pool-suspend-host-max-mib caps
    size_t seq_copies_bytes() const {
        size_t n = 0;
        for (const auto & s : seqs) {
            n += s.data_tgt.capacity() + s.data_dft.capacity();
        }
        return n;
    }

    // [pool-suspend] what suspending `s` would cost the host, asked before the copy exists: the size llama would write,
    // which is the same query seq_offload makes and touches no state
    size_t seq_suspend_cost(const server_sequence & s) const {
        if (s.seq_id < 0) {
            return 0;
        }
        size_t n = llama_state_seq_get_size_ext(ctx_tgt, s.seq_id, state_flags(params_base));
        if (ctx_dft != nullptr) {
            n += llama_state_seq_get_size_ext(ctx_dft, s.seq_id, state_flags(params_base));
        }
        return n;
    }

    // [pool-suspend] --pool-suspend-host-max-mib: over the ceiling the oldest RAM copy is written down to a record.
    // When nothing can be written down the copy is taken over the ceiling: a refusal here has no end and 500s the
    // waiter, so the ceiling may cost disk reads but never a generation
    void pool_suspend_admit(server_sequence & s, const char * why) {
        if (params_base.pool_suspend_host_max_mib <= 0) {
            return;
        }

        const size_t cap  = (size_t) params_base.pool_suspend_host_max_mib << 20;
        const size_t need = seq_suspend_cost(s);
        size_t held = seq_copies_bytes();
        bool   wrote = false;

        while (held + need > cap) {
            server_sequence * oldest = nullptr;
            for (auto & c : seqs) {
                if (&c == &s || !c.mid_flight() || !c.offloaded() || c.cache_uid != 0 || c.data_tgt.empty()) {
                    continue;
                }
                if (oldest == nullptr || c.t_suspended_ms < oldest->t_suspended_ms) {
                    oldest = &c;
                }
            }

            const bool disk_tier = prompt_cache != nullptr && !prompt_cache->disk_dir.empty();
            if (oldest == nullptr && disk_tier) {
                return;   // nothing older to give back: pool_suspend_settle() writes this copy down once it exists
            }
            if (oldest == nullptr || seq_write_down(*oldest) == 0) {
                // a slot at the wall asks on every tick, so the line is once a second
                const char * reason  = !disk_tier ? "there is no disk tier to write a copy to"
                                                  : "the write-down did not land";
                const int64_t now = ggml_time_ms();
                if (t_last_suspend_over_ms == 0 || now - t_last_suspend_over_ms >= 1000) {
                    t_last_suspend_over_ms = now;
                    SRV_WRN("[pool-suspend] over the %d MiB ceiling (%.1f held + %.1f for %s): taking the copy anyway, "
                            "%s\n",
                            params_base.pool_suspend_host_max_mib, held / 1048576.0, need / 1048576.0, why, reason);
                }
                return;
            }
            wrote = true;
            held = seq_copies_bytes();
        }

        if (wrote) {
            SRV_INF("[pool-suspend] a copy of %.1f MiB fits %.1f MiB of a %d MiB ceiling: the oldest was written down\n",
                    need / 1048576.0, held / 1048576.0, params_base.pool_suspend_host_max_mib);
        }
    }

    // [pool-suspend] free a suspended copy's RAM. A copy read back from its record for a resume that failed is
    // still on disk, so its bytes are simply dropped; any other copy is written down first
    size_t seq_give_back(server_sequence & s) {
        if (s.cache_uid == 0) {
            return seq_write_down(s);
        }
        const size_t held = s.data_tgt.capacity() + s.data_dft.capacity();
        s.data_tgt.clear();
        s.data_tgt.shrink_to_fit();
        s.data_dft.clear();
        s.data_dft.shrink_to_fit();
        return held;
    }

    static bool seq_holds_copy(const server_sequence & s) {
        return s.mid_flight() && s.offloaded() && !s.data_tgt.empty();
    }

    // [pool-suspend] after a copy is taken: the admit check runs before the copy exists, so a copy alone over the
    // ceiling had nothing older to write down. Write copies down, oldest first, until the held bytes fit
    void pool_suspend_settle() {
        if (params_base.pool_suspend_host_max_mib <= 0) {
            return;
        }
        const size_t cap = (size_t) params_base.pool_suspend_host_max_mib << 20;
        while (seq_copies_bytes() > cap) {
            server_sequence * oldest = nullptr;
            for (auto & c : seqs) {
                if (!seq_holds_copy(c)) {
                    continue;
                }
                if (oldest == nullptr || c.t_suspended_ms < oldest->t_suspended_ms) {
                    oldest = &c;
                }
            }
            if (oldest == nullptr || seq_give_back(*oldest) == 0) {
                const int64_t now = ggml_time_ms();
                if (oldest != nullptr && (t_last_suspend_over_ms == 0 || now - t_last_suspend_over_ms >= 1000)) {
                    t_last_suspend_over_ms = now;
                    SRV_WRN("[pool-suspend] over the %d MiB ceiling (%.1f held) after taking a copy: keeping it in RAM, "
                            "the write-down did not land\n",
                            params_base.pool_suspend_host_max_mib, seq_copies_bytes() / 1048576.0);
                }
                return;
            }
        }
    }

    // [pool-suspend] a client can drop a session without closing its connection, and then no cancel ever arrives.
    // A host copy not resumed within --pool-suspend-abandon-s is written down, or answered with an error and freed.
    // The ms env override is for tests
    int64_t pool_suspend_abandon_ms() const {
        if (const char * v = std::getenv("LLAMA_SERVER_POOL_SUSPEND_ABANDON_MS")) {
            const int64_t n = std::strtoll(v, nullptr, 10);
            if (n > 0) {
                return n;
            }
        }
        return (int64_t) params_base.pool_suspend_abandon_s * 1000;
    }

    static bool pool_suspend_abandoned(const server_sequence & s, int64_t now, int64_t age_ms) {
        return age_ms > 0 && seq_holds_copy(s) && now - s.t_suspended_ms >= age_ms;
    }

    // the queue's idle wait does not run update_slots(): a quiet server is exactly where an abandoned copy sits
    bool pool_suspend_abandon_due() const {
        const int64_t age_ms = pool_suspend_abandon_ms();
        const int64_t now    = ggml_time_ms();
        for (const auto & s : seqs) {
            if (pool_suspend_abandoned(s, now, age_ms)) {
                return true;
            }
        }
        return false;
    }

    void pool_suspend_abandon_pass() {
        const int64_t age_ms = pool_suspend_abandon_ms();
        const int64_t now    = ggml_time_ms();
        std::vector<server_sequence *> stale;
        for (auto & s : seqs) {
            if (pool_suspend_abandoned(s, now, age_ms)) {
                stale.push_back(&s);
            }
        }

        for (auto * s : stale) {
            const size_t  held    = s->data_tgt.capacity() + s->data_dft.capacity();
            const int     id_task = s->task->id;
            const int64_t age     = now - s->t_suspended_ms;
            if (seq_give_back(*s) > 0) {
                SRV_WRN("[pool-suspend] task %d was not resumed in %" PRId64 " ms: its %.1f MiB copy is on disk now\n",
                        id_task, age, held / 1048576.0);
                continue;
            }
            SRV_WRN("[pool-suspend] task %d was not resumed in %" PRId64 " ms and its %.1f MiB copy cannot be written "
                    "down: dropping it\n", id_task, age, held / 1048576.0);
            send_error(*s->task, "the suspended generation was not resumed in time and was dropped", ERROR_TYPE_SERVER);
            seq_erase(*s);
        }
    }

    // [move] give a yielded generation's id and cells up through the disk tier instead of a host copy: its state is
    // written as a grouped record at its tip, the cells go, and the resume installs that record the way a cached
    // prompt's restore does. The host holds no copy, so a full KV pool costs a write and a read, never a multi-GiB
    // allocation. False = not possible here (no grouped disk tier, media, the write did not land): the caller copies
    bool seq_move_to_disk(server_sequence & s) {
        GGML_ASSERT(!s.seated() && !s.offloaded() && s.mid_flight());

        static const bool off = [] {
            const char * v = std::getenv("LLAMA_SERVER_MOVE_TO_DISK");
            return v != nullptr && std::atoi(v) == 0;
        }();
        if (off || prompt_cache == nullptr || ctx_tgt == nullptr || prompt_cache->disk_dir.empty() ||
                !prompt_cache->groups_enabled(ctx_tgt)) {
            return false;
        }

        // a conversation another box owns would be forwarded there; the move is this box's own resume point, so the
        // conversation is written here and this box writes it from now on, as --cache-peer-fallback makes it do
        if (!prompt_cache->forward_of(s.prompt).empty()) {
            SRV_INF("[move] task %d's conversation was owned by %s: it is written here from now on\n", s.task->id,
                    s.prompt.owner.c_str());
            s.prompt.owner.clear();
        }
        const server_prompt & prompt = s.prompt;
        const int n = (int) prompt.tokens.size();
        if (n <= 0 || prompt.tokens.has_media()) {
            return false;
        }

        llama_context * dft = s.spec_off ? nullptr : ctx_dft;

        prompt_cache->poll_writes();

        // continue from the longest list the disk holds for this prompt: a seat restored from another record has an
        // empty cursor, and walking every window again would stage the whole conversation in host memory
        std::vector<cache_group_id> groups_in = s.wt_groups;
        std::vector<cache_group_id> draft_in  = s.wt_draft_groups;
        {
            auto cover = prompt_cache->covered_by(prompt);
            if (cover.groups.size() > groups_in.size()) {
                groups_in = std::move(cover.groups);
                draft_in  = std::move(cover.draft_groups);
            }
        }

        std::vector<cache_group_id> groups_out;
        std::vector<cache_group_id> draft_out;
        server_prompt_cache::wt_record rec;

        const auto write = [&]() -> size_t {
            groups_out.clear();
            draft_out.clear();
            rec = {};
            return prompt_cache->write_through_groups(prompt, n, groups_in, ctx_tgt, dft, s.seq_id, groups_out,
                    /*tail*/ true, 0, -1, draft_in, &draft_out, &rec,
                    /*trigger*/ L2_WEAR_EVICT, prompt_cache->ckpt_tokens, s.wt_ckpt_depth);
        };

        // over --cache-tier-wt-stage-mib the record comes as rows-only pieces and then the record: one piece staged at
        // a time, each landing before the next
        size_t staged = 0;
        const int limit = n / std::max(1, prompt_cache->group_tokens) + 2;
        for (int piece = 0; piece < limit; ++piece) {
            staged = write();
            if (staged == 0 && prompt_cache->wt_staged_bytes > 0) {
                prompt_cache->wait_writes();   // the permit was full: let the writes in flight land, then once more
                prompt_cache->poll_writes();
                staged = write();
            }
            if (staged == 0 || rec.written) {
                break;
            }
            groups_in = std::move(groups_out);
            draft_in  = std::move(draft_out);
            prompt_cache->wait_writes();
            prompt_cache->poll_writes();
        }
        if (staged == 0 || !rec.written || prompt_cache->states.empty()) {
            return false;
        }

        server_prompt_cache_state & st = prompt_cache->states.back();
        if ((int) st.prompt.n_tokens() != n || st.uid == 0) {
            return false;
        }
        const uint64_t uid = st.uid;

        prompt_cache->wait_write(st);

        bool landed = false;
        for (const auto & e : prompt_cache->states) {
            if (e.uid == uid) {
                landed = e.spilled() && !e.resident;
                break;
            }
        }
        if (!landed) {
            return false;
        }

        const int64_t free_tgt_before = llama_memory_n_cells_free(llama_get_memory(ctx_tgt));
        const int64_t free_dft_before = ctx_dft ? llama_memory_n_cells_free(llama_get_memory(ctx_dft)) : -1;

        seq_mem.seq_rm(s.seq_id, -1, -1);

        const int64_t free_tgt_after = llama_memory_n_cells_free(llama_get_memory(ctx_tgt));
        const int64_t free_dft_after = ctx_dft ? llama_memory_n_cells_free(llama_get_memory(ctx_dft)) : -1;
        const size_t  n_cells_tgt    = free_tgt_after > free_tgt_before ? (size_t) (free_tgt_after - free_tgt_before) : 0;
        s.n_cells_dft = free_dft_before >= 0 && free_dft_after > free_dft_before
                ? (size_t) (free_dft_after - free_dft_before) : 0;

        s.cache_uid = uid;

        SRV_INF("[move] sequence %d mid-flight (task %d, %d tokens, %zu cells) went to disk as record %llu "
                "(%.1f MiB staged), no host copy\n", s.seq_id, s.task->id, n, n_cells_tgt, (unsigned long long) uid,
                staged / 1048576.0);

        s.seq_id = -1;
        return true;
    }

    // a mid-flight generation off its seat and its id for longer than --slot-resume-after
    bool seq_offloaded_aged() const {
        if (params_base.slot_resume_after_ms < 0) {
            return false;
        }
        const int64_t now = ggml_time_ms();
        for (const auto & s : seqs) {
            if (s.mid_flight() && s.offloaded() && now - s.t_suspended_ms >= params_base.slot_resume_after_ms) {
                return true;
            }
        }
        return false;
    }

    // the disk move when it is possible, the host copy otherwise
    // false: neither was possible now, and the sequence is still resident under its id
    bool seq_move_out(server_sequence & s) {
        if (seq_move_to_disk(s)) {
            return true;
        }
        return seq_offload(s);
    }

    // [seq] copy a yielded generation's state out and give up its id: the last rung, taken only when no id
    // can be had any other way. This is the 1.4-13 GB path on GLM; T2.7 routes it through the prompt cache.
    bool seq_offload(server_sequence & s) {
        GGML_ASSERT(!s.seated() && !s.offloaded() && s.mid_flight());

        const size_t sz_tgt =           llama_state_seq_get_size_ext(ctx_tgt, s.seq_id, state_flags(params_base));
        const size_t sz_dft = ctx_dft ? llama_state_seq_get_size_ext(ctx_dft, s.seq_id, state_flags(params_base)) : 0;

        // [arena] no room for the copy: the sequence stays resident under its id, and the caller waits
        try {
            s.data_tgt.resize(sz_tgt);
            if (sz_dft > 0) {
                s.data_dft.resize(sz_dft);
            }
        } catch (const common_state_buf_full &) {
            s.data_tgt = common_state_buf();
            s.data_dft = common_state_buf();
            SRV_WRN("[arena] no room to copy sequence %d (%.1f MiB) now: it stays resident\n", s.seq_id,
                    (sz_tgt + sz_dft) / 1048576.0);
            return false;
        }
        llama_state_seq_get_data_ext(ctx_tgt, s.data_tgt.data(), sz_tgt, s.seq_id, state_flags(params_base));
        if (sz_dft > 0) {
            llama_state_seq_get_data_ext(ctx_dft, s.data_dft.data(), sz_dft, s.seq_id, state_flags(params_base));
        }

        const int64_t free_tgt_before = llama_memory_n_cells_free(llama_get_memory(ctx_tgt));
        const int64_t free_dft_before = ctx_dft ? llama_memory_n_cells_free(llama_get_memory(ctx_dft)) : -1;

        seq_mem.seq_rm(s.seq_id, -1, -1);

        // [draft-price] what the draft half cost in cells, from the memory that held it, while it is still known:
        // the resume cannot ask a state that is sitting in RAM how many cells it will want
        const int64_t free_tgt_after = llama_memory_n_cells_free(llama_get_memory(ctx_tgt));
        const int64_t free_dft_after = ctx_dft ? llama_memory_n_cells_free(llama_get_memory(ctx_dft)) : -1;
        const size_t  n_cells_tgt    = free_tgt_after > free_tgt_before
                ? (size_t) (free_tgt_after - free_tgt_before) : 0;
        s.n_cells_dft = free_dft_before >= 0 && free_dft_after > free_dft_before
                ? (size_t) (free_dft_after - free_dft_before) : 0;

        // [draft-reinstall] the draft holds one row per position plus the speculative window; a count beyond
        // that is rows stacked at the same positions (the darwin 2x states: 280132 cells for 141887 tokens),
        // and a state that carries them can never be installed again. Save no draft half instead of pricing a
        // resume that will meet --pool-resume-draft-drop anyway - dropping is lossless but for proposals
        const size_t draft_slack = (size_t) std::max(0, params_base.speculative.draft.n_max) + 16;
        if (s.n_cells_dft > n_cells_tgt + draft_slack) {
            SRV_WRN("[pool] offloaded sequence %d: the draft half names %zu cells for %zu target cells - more "
                    "than one row per position and its speculative window - not saving it, the resume will come "
                    "back without the draft\n",
                    s.seq_id, s.n_cells_dft, n_cells_tgt);
            s.data_dft.clear();
            s.data_dft.shrink_to_fit();   // clear() alone keeps the mapping, and the copy figure with it
            s.n_cells_dft = 0;
        }

        SRV_INF("offloaded sequence %d mid-flight (task %d, %zu tokens in, %.1f MiB target + %.1f MiB draft state, %zu draft cells)\n",
                s.seq_id, s.task->id, seq_prompt(s).tokens.size(), sz_tgt / 1048576.0, s.data_dft.size() / 1048576.0, s.n_cells_dft);

        s.seq_id = -1;

        pool_suspend_settle();
        return true;
    }

    // [host-ram] rung 2: a suspended generation's copy is the largest class with no ceiling of its own, and it is
    // state this process can write down. The entry it lands in is the tier's own, so the resume reads it back like
    // any record; a write that does not land leaves the vectors alone, because keeping the state beats losing it
    size_t seq_write_down(server_sequence & s) {
        if (prompt_cache == nullptr || prompt_cache->disk_dir.empty() || s.data_tgt.empty()) {
            return 0;
        }

        // the entry shares these bytes instead of copying them: the write reads them once, and the sequence keeps its
        // own reference, so a write that does not land leaves the state where it was
        auto * cur = prompt_cache->adopt(s.prompt, s.data_tgt, s.data_dft);
        if (cur == nullptr) {
            return 0;   // the tier already holds this conversation
        }

        const size_t held = s.data_tgt.size() + s.data_dft.size();

        const size_t staged = prompt_cache->spill(*cur, /*release_ram*/ true, L2_WEAR_EVICT);

        // spill() names the entry only once it has a job to submit: it returns 0 without naming anything when the
        // disk already covers this conversation, when what the entry holds cannot be written whole, when its tokens
        // would not serialize. The uid is then 0 - and an entry with no uid is not this sequence's record, it is
        // the first unnamed entry in the list (every one index_disk() built is unnamed), so searching the list by
        // that uid found a record some other conversation had written and cleared the bytes behind it. A write-down
        // is accepted only for the entry spill() named and wrote; anything else keeps the host copy, as it always
        // did, and the entry adopt() just added goes with it: it shares the sequence's buffers by reference, so an
        // entry no write ever names would hold them mapped past the give-back the write-down was about
        const uint64_t uid = cur->uid;
        if (staged == 0 || uid == 0) {
            for (auto it = prompt_cache->states.begin(); it != prompt_cache->states.end(); ++it) {
                if (&*it == cur) {
                    prompt_cache->erase(it);
                    break;
                }
            }
            return 0;
        }

        prompt_cache->wait_write(*cur);   // cur is dead after the release, and nothing below reads it

        bool landed = false;
        for (const auto & st : prompt_cache->states) {
            if (st.uid == uid) {
                // spilled and not resident is a write that landed and released its buffers
                landed = st.spilled() && !st.resident;
                break;
            }
        }

        if (!landed) {
            return 0;   // the write did not land: the sequence keeps the bytes it has
        }

        s.cache_uid = uid;
        s.data_tgt.clear();
        s.data_tgt.shrink_to_fit();
        s.data_dft.clear();
        s.data_dft.shrink_to_fit();

        SRV_WRN("[host-ram] wrote task %d's %.1f MiB suspended state down to a record of its own and gave the bytes back\n",
                s.task->id, held / 1048576.0);

        return held;
    }

    // [host-ram] what the record a write-down named has for the resume
    enum seq_cache_restore {
        SEQ_CACHE_TRANSIENT,   // the read failed and the record is still there: the resume pass retries
        SEQ_CACHE_WHOLE,       // the bytes are in the sequence's vectors, for the whole-state install the caller does
        SEQ_CACHE_GROUPED,     // the grouped shape: install_groups() has put the state under the sequence id already
        SEQ_CACHE_LOST,        // the entry is gone, holds no state, or would not install: the prompt is prefilled again
    };

    // [host-ram] the state a budget pass wrote down, read back into the resume: the entry is the one the write-down
    // named, and what it costs is the record's own read. The prompt cache is read by uid only - a uid of 0 is no
    // entry (the write-down is not accepted without one), never the first unnamed record in the list
    seq_cache_restore seq_restore_from_cache(server_sequence & s, llama_seq_id id, size_t & bytes_in, size_t & groups_in) {
        if (prompt_cache == nullptr || s.cache_uid == 0) {
            return SEQ_CACHE_LOST;
        }

        for (auto it = prompt_cache->states.begin(); it != prompt_cache->states.end(); ++it) {
            server_prompt_cache_state & st = *it;
            if (st.uid != s.cache_uid) {
                continue;
            }

            const auto read = prompt_cache->unspill(st);
            if (read == server_prompt_cache::L2_READ_TRANSIENT) {
                return SEQ_CACHE_TRANSIENT;   // the resume pass retries and the record is still there
            }
            if (read != server_prompt_cache::L2_READ_OK) {
                return SEQ_CACHE_LOST;        // corrupt or gone: nothing here will ever install
            }

            // [wear] a grouped record keeps its rows in the packs and `data.main` is only what a span cannot carry.
            // That blob is not a state: read as one its section table names cells that are not there (production:
            // "invalid seq_id-agnostic kv cell", then 1090 failed restores of the same 68777192 bytes), so the
            // resume takes the row-group install a cached prompt's restore takes and the conversation comes back
            if (st.main_is_partial || !st.groups.empty()) {
                if (!prompt_cache->install_groups(it, ctx_tgt, ctx_dft, id, nullptr)) {
                    SRV_WRN("[host-ram] task %d's record would not install from its %zu row groups under sequence %d\n",
                            s.task->id, st.groups.size(), id);
                    return SEQ_CACHE_LOST;
                }

                bytes_in  = st.spill_bytes;
                groups_in = st.groups.size();
                return SEQ_CACHE_GROUPED;
            }

            try {
                if (st.data.main.size() > 0) {
                    s.data_tgt.resize(st.data.main.size());
                    std::memcpy(s.data_tgt.data(), st.data.main.data(), st.data.main.size());
                }
                if (st.data.drft.size() > 0) {
                    s.data_dft.resize(st.data.drft.size());
                    std::memcpy(s.data_dft.data(), st.data.drft.data(), st.data.drft.size());
                }
            } catch (const common_state_buf_full &) {
                s.data_tgt = common_state_buf();
                s.data_dft = common_state_buf();
                return SEQ_CACHE_TRANSIENT;   // [arena] no room now: the resume pass retries
            }

            bytes_in = s.data_tgt.size() + s.data_dft.size();
            return s.data_tgt.empty() ? SEQ_CACHE_LOST : SEQ_CACHE_WHOLE;
        }

        return SEQ_CACHE_LOST;   // the record the write-down named is no longer in the tier
    }

    // [host-ram] the state a generation was written down to is gone - its record was released under a newer one,
    // evicted, read back corrupt, or never held a whole state. The waiter is not answered with an error and the
    // conversation is not lost: nothing is in the KV under the id any more, so the prompt is processed again, the
    // way a prompt-cache miss is served, and the generation continues from that state. Costs a prefill; the answer
    // is the one the uninterrupted turn gives
    void seq_reprefill(server_sequence & s) {
        s.cache_uid = 0;
        s.data_tgt.clear();
        s.data_tgt.shrink_to_fit();
        s.data_dft.clear();
        s.data_dft.shrink_to_fit();

        // the cells the prompt's tokens and the checkpoints stood for are gone with the id: the prompt loop has to
        // find nothing cached and evaluate the whole prompt from position 0 (a kept prefix would be read as in the
        // KV and never computed)
        s.prompt.clear();
        s.prompt.pinned_n_tokens.clear();
        s.prompt.turn_start_n_tokens.clear();
        s.prompt.deep_reuse = false;
        s.wt_n_tokens       = 0;
        s.wt_n_whole        = 0;
        s.wt_n_recorded     = 0;
        s.wt_ckpt_depth     = 0;
        s.wt_pending_tokens = 0;
        s.wt_pending_due_ms = 0;
        s.wt_groups.clear();
        s.wt_draft_groups.clear();

        // a turn that was generating starts again from its prompt: what it had generated is not continued across a
        // state that is not there, so its text, its sampler and its counts start from the prompt as a new launch's
        s.generated = {};
        s.generated_tokens.clear();
        s.generated_token_probs.clear();
        s.has_new_line           = false;
        s.truncated              = false;
        s.stop                   = STOP_TYPE_NONE;
        s.stopping_word.clear();
        s.n_sent_text            = 0;
        s.last_nl_pos            = 0;
        s.sampled                = LLAMA_TOKEN_NULL;
        s.spec_draft.clear();
        s.spec_prompt.clear();
        s.spec_i_batch.clear();
        s.spec_ckpt.clear();
        s.spec_off               = false;
        s.spec_is_replay         = false;
        s.json_schema            = json();
        s.stats                  = {};
        s.n_accepted_per_pos.clear();
        s.n_draft_pos_attempt.clear();
        s.n_decoded_at_suspend   = 0;
        s.n_cells_dft            = 0;
        s.next_yield_at          = 0;
        s.n_resume_failures      = 0;
        s.t_next_resume_ms       = 0;

        // back through the prompt loop, not the generation one: seat_acquire() puts the seat in STARTED
        s.in_prefill = true;
    }

    // [host-ram] the rungs, asked for `want` bytes: pooled slabs, written-down batch entries, recorded cache RAM,
    // off-seat checkpoints, suspended copies. Returns what is still missing. Used by the budget pass and by the state
    // arena when it cannot place a request (on this thread only), so the arena evicts instead of mapping more
    size_t host_reclaim(size_t want) {
        size_t n_pooled = 0, pooled = 0;
        common_state_buf_pool_stats(n_pooled, pooled);
        size_t deficit = want;

        // rung -1: freed slabs nobody owns; what is lost is the next save's page faults
        {
            const size_t freed = common_state_buf_pool_release(pooled > want ? pooled - want : 0);
            deficit = freed >= deficit ? 0 : deficit - freed;
        }

        // [ram-first] rung 0: batch conversations, idle ones first, written down before their RAM goes
        if (prompt_cache != nullptr) {
            while (deficit > 0) {
                const size_t before = prompt_cache->size_mapped();
                if (!prompt_cache->evict_batch_one()) {
                    break;
                }
                const size_t after = prompt_cache->size_mapped();
                if (after >= before) {
                    break; // a write in flight frees nothing until it lands
                }
                deficit = before - after >= deficit ? 0 : deficit - (before - after);
            }
        }

        // rung 1: the RAM of cache entries whose own records already hold them - a read, no fidelity, no write
        if (prompt_cache != nullptr) {
            const size_t freed = prompt_cache->shed_recorded(deficit);
            deficit = freed >= deficit ? 0 : deficit - freed;
        }

        // rung 1b: checkpoints of conversations off their seat, the least recently used conversation first and its
        // oldest checkpoint first. A rollback below what is left restores from the record's states or re-prefills
        while (deficit > 0) {
            server_sequence * victim = nullptr;
            for (auto & s : seqs) {
                if (s.slot != nullptr || s.prompt.checkpoints.empty()) {
                    continue;
                }
                if (victim == nullptr || s.t_last_used < victim->t_last_used) {
                    victim = &s;
                }
            }
            if (victim == nullptr) {
                break;
            }
            size_t n0 = 0, live0 = 0, n1 = 0, live1 = 0;
            common_state_buf_live_stats(n0, live0);
            victim->prompt.checkpoints.pop_front();
            common_state_buf_live_stats(n1, live1);
            const size_t freed = live0 > live1 ? live0 - live1 : 0;
            deficit = freed >= deficit ? 0 : deficit - freed;
        }

        // rung 2: the oldest suspended generation, written down to a record of its own and only then dropped
        while (deficit > 0) {
            server_sequence * oldest = nullptr;

            for (auto & s : seqs) {
                if (!s.mid_flight() || !s.offloaded() || s.cache_uid != 0 || s.data_tgt.empty()) {
                    continue;
                }
                if (oldest == nullptr || s.t_suspended_ms < oldest->t_suspended_ms) {
                    oldest = &s;
                }
            }

            if (oldest == nullptr) {
                break;   // nothing left this process can write down: the rest waits for the next pass
            }

            const size_t n = seq_write_down(*oldest);
            if (n == 0) {
                break;   // it would not land, and dropping a state nobody wrote loses the conversation
            }

            deficit = n >= deficit ? 0 : deficit - n;
        }

        return deficit;
    }

    // [host-ram] the process's own ceiling (--host-ram-budget-mib). live + pooled + staging is exactly what this
    // process maps for state, which is the same figure the [mem] line prints, so the number the operator tunes is
    // the number the ladder acts on. Two rungs: what a record already holds, then the oldest suspended generation
    void host_budget_pass() {
        if (params_base.host_ram_budget_mib <= 0) {
            return;
        }

        const size_t budget = (size_t) params_base.host_ram_budget_mib << 20;

        size_t n_live = 0, live = 0, n_pooled = 0, pooled = 0;
        common_state_buf_live_stats(n_live, live);
        common_state_buf_pool_stats(n_pooled, pooled);
        const size_t staging = prompt_cache ? prompt_cache->stage_bytes.load() : 0;
        const size_t mapped  = live + pooled + staging;

        // a single spike must not shed a gigabyte: the overshoot has to survive two passes
        if (mapped <= budget) {
            n_host_ram_over = 0;
            return;
        }
        if (++n_host_ram_over < 2) {
            return;
        }

        const size_t want    = mapped - budget;
        const size_t deficit = host_reclaim(want);

        // one line per pass that gives something back; a stall where the rungs are spent says so once, not
        // every pass - the bytes that are left belong to seats and checkpoints, which this ladder cannot take
        const size_t gave_back = want - deficit;
        if (gave_back > 0) {
            n_host_ram_stalled = false;
        }
        if (gave_back > 0 || !n_host_ram_stalled) {
            SRV_WRN("[host-ram] mapped %.1f MiB of a %d MiB budget (live %.1f, pooled %.1f, staging %.1f): answering %.1f MiB\n",
                    mapped / 1048576.0, params_base.host_ram_budget_mib, live / 1048576.0, pooled / 1048576.0,
                    staging / 1048576.0, want / 1048576.0);
            n_host_ram_stalled = gave_back == 0;
        }
    }

    // [seq] the inverse: an offloaded generation gets its state back under `id`. state_read_meta() does
    // seq_rm(dest) before it reads, so on failure the id's cells are gone whatever else says: the record
    // stays offloaded with its bytes intact and the id is left free. (T1.4)
    bool seq_restore(server_sequence & s, llama_seq_id id) {
        GGML_ASSERT(s.offloaded() && s.mid_flight());

        // a budget pass wrote this state down and gave its bytes back: it comes back out of the entry it named,
        // which is the record's own read and never a second sampling of anything. A read that failed while the
        // record is still there is the resume pass's retry; a record that is gone, holds no state or would not
        // install has nothing to install under the id, and the prompt is processed again from the start
        size_t shed_bytes  = 0;
        size_t shed_groups = 0;
        seq_cache_restore shed = SEQ_CACHE_WHOLE;
        if (s.data_tgt.empty()) {
            shed = s.cache_uid != 0 ? seq_restore_from_cache(s, id, shed_bytes, shed_groups) : SEQ_CACHE_LOST;
        }
        if (shed == SEQ_CACHE_TRANSIENT) {
            SRV_WRN("restore: task %d's state is not in the entry the host budget wrote it to (%llu) yet\n",
                    s.task->id, (unsigned long long) s.cache_uid);
            return false;
        }
        if (shed == SEQ_CACHE_LOST) {
            // a write-down is accepted only for a record that landed, so this is the state itself gone (released,
            // evicted, unreadable) and never a uid of 0 taken for one: nothing is installed, and the id the pool
            // was asked for is given the prompt the normal way instead of the waiter being answered with an error
            SRV_WRN("restore: task %d's state is gone (%llu) - prefilling the prompt again for sequence %d\n",
                    s.task->id, (unsigned long long) s.cache_uid, id);
            seq_reprefill(s);
            s.seq_id = id;
            return true;
        }

        // a grouped install put the target's rows, the state a span cannot carry and the draft's half under `id`
        // already. Handing that record's partial blob to the whole-state reader is what refused it and threw the
        // conversation away, so both installs below are skipped for it
        if (shed != SEQ_CACHE_GROUPED) {
            if (s.data_tgt.empty() ||
                llama_state_seq_set_data_ext(ctx_tgt, s.data_tgt.data(), s.data_tgt.size(), id,
                        LLAMA_STATE_SEQ_FLAGS_NONE) == 0) {
                SRV_ERR("restore: failed to restore target KV state (%zu bytes) for task %d\n", s.data_tgt.size(), s.task->id);
                // an id past the ceiling (the restore failed for that very reason) has nothing to clear, and
                // common_memory::seq_rm aborts on it
                if ((uint32_t) id < seq_ceiling()) {
                    seq_mem.seq_rm(id, -1, -1);
                }
                // the bytes are in hand and do not install: nothing a retry would change, so the prompt is
                // processed again rather than the waiter failing on a state that never will
                seq_reprefill(s);
                s.seq_id = id;
                return true;
            }
        }
        if (shed != SEQ_CACHE_GROUPED && ctx_dft && !s.data_dft.empty()) {
            // [draft-price] test hook: every CPU model here has one geometry, so a draft half that does not fit
            // while the target's does cannot be produced from outside the process any other way
            static const bool test_dft_fail = getenv("LLAMA_SERVER_DRAFT_RESTORE_TEST") != nullptr;
            const size_t n_dft = test_dft_fail ? 0 : llama_state_seq_set_data_ext(ctx_dft, s.data_dft.data(),
                    s.data_dft.size(), id, LLAMA_STATE_SEQ_FLAGS_NONE);
            if (n_dft != s.data_dft.size()) {
                if (!params_base.pool_resume_draft_drop) {
                    // the target half is in; half a state is worse than none
                    SRV_ERR("restore: failed to restore draft KV state (%zu bytes) for task %d\n", s.data_dft.size(), s.task->id);
                    if ((uint32_t) id < seq_ceiling()) {
                        seq_mem.seq_rm(id, -1, -1);
                    }
                    return false;
                }

                // the target half is the conversation; a draft's rows only come back by decoding the tokens they
                // stand for, so the seat stops drafting (spec_off travels with the sequence) rather than lose the
                // restore: the rollback retried it every tick for 58 s on darwin-0 (task 24024), 2241 MiB a time
                SRV_WRN("restore: the draft KV state (%zu bytes, %zu cells) did not install under sequence %d for task %d - "
                        "keeping the restored target and dropping the draft\n",
                        s.data_dft.size(), s.n_cells_dft, id, s.task->id);
                llama_memory_seq_rm(llama_get_memory(ctx_dft), id, -1, -1);
                s.spec_off = true;
            }
        }

        SRV_INF("restored task %d under sequence %d (%.1f MiB target + %.1f MiB draft state%s)\n",
                s.task->id, id, s.data_tgt.size() / 1048576.0, s.data_dft.size() / 1048576.0,
                shed == SEQ_CACHE_GROUPED ? string_format(", %zu row groups and %.1f MiB read from its record",
                        shed_groups, shed_bytes / 1048576.0).c_str() : "");

        s.seq_id = id;
        s.cache_uid = 0;   // the state is in the pool now, so nothing has to read that entry again
        s.data_tgt.clear();
        s.data_tgt.shrink_to_fit();
        s.data_dft.clear();
        s.data_dft.shrink_to_fit();

        return true;
    }

    // [seq-max] one more id, paid for now. Asks the loaded model what one more sequence costs (its state rows,
    // exact; its compute-buffer share, measured) and the devices what they have free, then raises the ceiling
    // on every context that shares the ids and on the speculative state - all or nothing.
    bool seq_ceiling_raise(bool urgent = false) {
        const uint32_t n_cur = seq_ceiling();
        const uint32_t n_new = n_cur + 1;

        if (!params_base.kv_unified) {
            return false;
        }
        if (n_new > seq_ceiling_cap()) {
            SRV_DBG("sequence ceiling stays at %u: the cap is %u\n", n_cur, seq_ceiling_cap());
            return false;
        }

        std::map<ggml_backend_buffer_type_t, size_t> need;
        for (llama_context * ctx : { ctx_tgt, ctx_dft }) {
            if (ctx == nullptr) {
                continue;
            }
            ggml_backend_buffer_type_t bufts[16];
            size_t sizes[16];
            const int32_t n = llama_seq_max_cost(ctx, n_new, bufts, sizes, 16);
            if (n < 0) {
                SRV_INF("sequence ceiling stays at %u: the %s context cannot change it\n", n_cur, ctx == ctx_tgt ? "target" : "draft");
                return false;
            }
            for (int32_t i = 0; i < std::min<int32_t>(n, 16); ++i) {
                need[bufts[i]] += sizes[i];
            }
        }
        pool_selftest_id_cost(need);

        // [pool] the raise must leave the floor: one more id after this one (this one takes the free id) and
        // --pool-min-ctx cells. When the device says no, cells nobody holds are given back and it is asked again;
        // past a deadline (urgent) the reserve itself may be spent
        const pool_cost_t reserve = urgent ? pool_cost_t{} : pool_reserve(/*ids_free_after*/ 0, pool_cells_free(), pool_size());

        std::string cost_str;
        if (!pool_fits(need, reserve, cost_str)) {
            pool_cost_t need_all = need;
            for (const auto & [buft, bytes] : reserve) {
                need_all[buft] += bytes;
            }
            if (!pool_shrink_for(need_all, "one more sequence id") || !pool_fits(need, reserve, cost_str)) {
                SRV_INF("sequence ceiling stays at %u: one more sequence needs %s\n", n_cur, cost_str.c_str());
                return false;
            }
        }

        // the raise resizes every context that shares the ids, all or nothing
        const int armed = resize_fail_arm();
        bool ok = llama_set_n_seq_max(ctx_tgt, n_new);
        if (ok && ctx_dft != nullptr && !llama_set_n_seq_max(ctx_dft, n_new)) {
            llama_set_n_seq_max(ctx_tgt, n_cur);
            ok = false;
        }
        if (ok && spec && !common_speculative_set_n_seq(spec.get(), n_new)) {
            if (ctx_dft != nullptr) {
                llama_set_n_seq_max(ctx_dft, n_cur);
            }
            llama_set_n_seq_max(ctx_tgt, n_cur);
            ok = false;
        }
        resize_fail_disarm(armed);
        if (!ok) {
            return false;
        }

        SRV_INF("raised the sequence ceiling to %u (%s)\n", n_new, cost_str.empty() ? "no per-sequence cost reported" : cost_str.c_str());

        return true;
    }

    // [seq-max] give ids back when nothing needs them: down to the highest live id, never below the seat
    // count. Each step is a reallocation and a re-reserve, so this runs in the quiet moment when every seat
    // is idle and nothing waits, not on every release.
    bool seq_ceiling_shrink() {
        if (!params_base.kv_unified) {
            return false;
        }

        const uint32_t n_cur = seq_ceiling();
        const uint32_t n_new = std::max<uint32_t>({ (uint32_t) params_base.n_parallel, (uint32_t) (seq_id_highest() + 1),
                                                    seq_ceiling_floor() });
        if (n_new >= n_cur) {
            return false;
        }

        if (!llama_set_n_seq_max(ctx_tgt, n_new)) {
            return false;
        }
        if (ctx_dft != nullptr && !llama_set_n_seq_max(ctx_dft, n_new)) {
            llama_set_n_seq_max(ctx_tgt, n_cur);
            return false;
        }
        if (spec) {
            common_speculative_set_n_seq(spec.get(), n_new);
        }

        SRV_INF("lowered the sequence ceiling to %u\n", n_new);

        return true;
    }

    //
    // [pool] ONE budget. The operator's design: "there is VRAM and model weight and the rest is well - a pool";
    // "i want a pool and whatever fits in here gets batched"; "i dont want to care about presizing".
    //
    // Two things draw from it and only one scales with depth: a sequence id (its state rows and compute share,
    // llama_seq_max_cost: 437 MiB on GLM, the same at 1 token or 250k) and its cells (llama_n_ctx_cost: 19.25 KiB
    // each on GLM). Before this the cells were carved out ONCE by -c and the ids competed for what was left - on
    // GLM the ceiling stopped at 5 while 1 GiB of the pool held 54,613 cells nobody used, which is four more ids.
    // Now the cell count moves too, and the trade is made at the margin in whichever direction is short:
    //
    //   cells short   grow the pool (a conversation's prompt, a batch that found no room, a state coming back);
    //                 if the device has nothing, idle ids are given back first (seq_ceiling_shrink) and asked again
    //   ids short     shrink the pool: cells nobody holds go back to the device, and the raise is asked again
    //
    // Ids and cells are not interchangeable at the margin - an id cannot be subdivided and a pool grown by less
    // than one id's worth frees no id - and they do not have to be, because of THE FLOOR, the one constant left:
    //
    //   reserve   one conversation's worth, PER DEVICE: one more id's fixed cost (unless an id is free) plus
    //             --pool-min-ctx cells (unless that many are free in the pool). --pool-min-ctx derives from
    //             n_batch: the largest step the batch builder places at once, so the smallest pool in which any
    //             request makes progress. It is the only knob; --seq-max-headroom stays what it was, the
    //             allocator's own slack (measured: the CUDA pool grows once on the first big prefill).
    //   rule      an ordinary grow or raise must leave the reserve on every device. Admission that needs nothing
    //             new never consults it. The deadline path (RULE 1, a sequence past its sleep bound) may spend it:
    //             that is what it is for - forward progress is structural, not something eviction has to be
    //             clever enough to preserve.
    //
    // Nothing here caps a conversation to protect concurrency: one conversation taking the whole pool is correct,
    // and concurrency is what yields (the ladder: evict, offload, suspend). The system never refuses; it degrades
    // to swapping. -c is where the pool STARTS, nothing more; --pool-static pins it for anyone who wants that.
    //
    // A resize moves the live cells (on the device when both tensor sets fit, through host memory when they do
    // not) and re-reserves the compute buffers, so it is not free: growth takes a quarter of the pool at a time
    // and a shrink gives back at least half the idle cells, so the next request does not resize again.
    //

    using pool_cost_t = std::map<ggml_backend_buffer_type_t, size_t>;

    bool pool_elastic() const {
        if (!params_base.kv_unified || params_base.pool_static) {
            return false;
        }
        // a draft that VIEWS the target's KV tensors (gemma4-assistant) would be left pointing at freed memory
        if (ctx_dft != nullptr) {
            char arch[64] = {0};
            llama_model_meta_val_str(llama_get_model(ctx_dft), "general.architecture", arch, sizeof(arch));
            if (std::strcmp(arch, "gemma4-assistant") == 0) {
                return false;
            }
        }
        return true;
    }

    uint32_t pool_size() const {
        return llama_n_ctx(ctx_tgt);
    }

    // [pool] SELF-TEST. The id trade - a raise refused by the device, cells given back, the raise asked
    // again - cannot be driven in the CPU suite: the CPU buffer type reports no device (ggml-backend.cpp,
    // ".device = NULL // FIXME"), so pool_fits() has nobody to ask and never says no, and a plain-KV model
    // prices an id at nothing (a unified attention cache adds no per-sequence rows). Until 2026-09-07 that
    // path had run on CUDA only, and the production log is where its first defect was found.
    //
    // LLAMA_SERVER_POOL_SELFTEST=<budget_mib>:<id_mib> prices a buffer type WITHOUT a device as one with
    // <budget_mib> in total, of which the pool's cells (at the pool's own per-cell cost, the same number
    // pool_shrink_for uses) and <id_mib> per id of the ceiling are spent; the id charge is added to what the
    // model reports. Buffer types with a real device are untouched, so this is inert on CUDA. Test scaffolding
    // only (tools/server/tests/unit/test_pool_elastic.py), never set in production.
    struct pool_selftest_t {
        bool   on       = false;
        size_t budget   = 0;
        size_t id_bytes = 0;
    };

    static const pool_selftest_t & pool_selftest() {
        static const pool_selftest_t st = []() {
            pool_selftest_t res;
            const char * e = std::getenv("LLAMA_SERVER_POOL_SELFTEST");
            if (e == nullptr) {
                return res;
            }
            double budget = 0.0;
            double id     = 0.0;
            if (sscanf(e, "%lf:%lf", &budget, &id) == 2 && budget >= 0.0 && id >= 0.0) {
                res.on       = true;
                res.budget   = (size_t) (budget * 1048576.0);
                res.id_bytes = (size_t) (id     * 1048576.0);
            }
            return res;
        }();
        return st;
    }

    // bytes one cell costs on `buft`, from what one padding step would add; 0 when the cells live elsewhere
    size_t pool_cell_bytes(ggml_backend_buffer_type_t buft) const {
        pool_cost_t step;
        if (!pool_grow_cost(pool_pad(pool_size() + 256), step)) {
            return 0;
        }
        return step.count(buft) ? step.at(buft) / 256 : 0;
    }

    // what `buft` has free: its device's answer, or under the self-test a priced answer for a buffer type
    // that has no device. false: nobody to ask (the resize will attempt and see)
    bool pool_buft_free(ggml_backend_buffer_type_t buft, size_t & free) const {
        auto * dev = ggml_backend_buft_get_device(buft);
        if (dev != nullptr) {
            size_t total = 0;
            ggml_backend_dev_memory(dev, &free, &total);
            return true;
        }
        const auto & st = pool_selftest();
        if (!st.on) {
            return false;
        }
        const size_t spent = pool_cell_bytes(buft) * pool_size() + st.id_bytes * seq_ceiling();
        free = spent >= st.budget ? 0 : st.budget - spent;
        return true;
    }

    // the self-test's charge for one more id, on every device-less buffer type that holds cells
    void pool_selftest_id_cost(pool_cost_t & need) const {
        const auto & st = pool_selftest();
        if (!st.on || st.id_bytes == 0) {
            return;
        }
        pool_cost_t step;
        if (!pool_grow_cost(pool_pad(pool_size() + 256), step)) {
            return;
        }
        for (const auto & [buft, bytes] : step) {
            if (ggml_backend_buft_get_device(buft) == nullptr) {
                need[buft] += st.id_bytes;
            }
            GGML_UNUSED(bytes);
        }
    }


    // [pool] free cells as the MEMORY counts them (size - used, min over target and a lockstep draft),
    // falling back to the server's held-count only when the memory has no token cells to report (-1).
    // The server's count and the KV cache's placement disagreed in every pool failure of 2026-09-17/18;
    // this is the first step of tools/server/POOL-SCHEDULER.md: one truth for cells.
    size_t pool_cells_free() const {
        int64_t free = llama_memory_n_cells_free(llama_get_memory(ctx_tgt));
        if (ctx_dft != nullptr && llama_n_ctx(ctx_dft) == llama_n_ctx(ctx_tgt)) {
            const int64_t f_dft = llama_memory_n_cells_free(llama_get_memory(ctx_dft));
            if (f_dft >= 0) {
                free = free < 0 ? f_dft : std::min(free, f_dft);
            }
        }

        size_t cells;
        if (free >= 0) {
            cells = (size_t) free;
        } else {
            const size_t held = pool_cells_held();
            const size_t n    = pool_size();
            cells = held >= n ? 0 : n - held;
        }

        // [restore-slice] what an install in flight still means to fill is not free either. The launch grants a
        // restore its room as accounting, and a sliced install fills it across passes: between two spans the
        // cells are physically there, and a seat that decodes takes them, so a later group's find_slot fails
        // (production darwin @1: `failed to find 256 available cells`, 1 in 90 restores). Subtracting the
        // install's remaining claim here - the one place "free cells" is answered - sends every other seat
        // through the pool's pressure ladder instead. Only the sliced flag: a one-call install holds its cells
        // inside the pass that fills them, so with the flag off this number stays what it always was
        if (prompt_cache != nullptr && params_base.restore_install_slice_ms > 0) {
            const size_t reserved = prompt_cache->install_reserved_cells();
            cells = cells > reserved ? cells - reserved : 0;
        }

        return cells;
    }

    uint32_t pool_min_ctx() const {
        return params_base.pool_min_ctx > 0 ? (uint32_t) params_base.pool_min_ctx : (uint32_t) llama_n_batch(ctx_tgt);
    }

    // [pool-restore] the cells a shrink must leave FREE beyond what is held. --pool-min-ctx, or what the largest
    // conversation the prompt cache could hand back needs to come back - its tokens plus the batch margin -
    // whichever is more. `n_largest` says which entry set it (0: --pool-min-ctx did).
    //
    // Why an entry at all: unheld cells are not idle. They are the capacity a cached conversation needs to
    // return, and a restore is all-or-nothing - state_read_meta finds every one of its cells or fails, and the
    // conversation is then prefilled from scratch (GLM, 2026-09-07: 141k tokens, 8.4 minutes, past the client's
    // timeout, looping). The shrink that caused it looked at 157 cache entries' worth of capacity and saw idle.
    //
    // Why the LARGEST single entry and not the sum: a shrink leaves room for any ONE of them to come back, which
    // is what a restore is; the sum would pin the pool at the size of everything ever cached and undo the trade.
    // Why the RAM tier only: --cache-ram is the operator's statement of what is hot, LRU-bounded, so the floor
    // moves with the workload; the disk tier is bounded only by --cache-tier-disk-mib (1 TiB in production) and adopts
    // files from previous runs, so "largest on disk" is the deepest conversation this model has ever seen on
    // this machine - a permanent pin. An entry that comes back from disk still gets its cells: the restore path
    // grows the pool for it (pool_room_for_restore), so the cost of being outside the floor is a resize plus
    // idle ids given back, not a reprefill. The floor is per device by construction: a cell count is one span
    // across every device that holds cells, so keeping N cells keeps their bytes on each of them.
    uint32_t pool_restore_floor(size_t & n_largest) const {
        n_largest = prompt_cache ? prompt_cache->n_tokens_largest_resident() : 0;

        const size_t min_ctx = pool_min_ctx();
        if (n_largest == 0) {
            return (uint32_t) min_ctx;
        }

        return (uint32_t) std::max<size_t>(min_ctx, n_largest + 1 + slots.size());
    }

    static uint32_t pool_pad(size_t n) {
        return (uint32_t) GGML_PAD(std::max<size_t>(n, 256), 256);
    }

    size_t seq_ids_free() const {
        size_t in_use = 0;
        for (const auto & s : seqs) {
            in_use += s.seq_id >= 0;
        }
        const uint32_t n = seq_ceiling();
        return in_use >= n ? 0 : n - in_use;
    }

    // what growing the pool to n_new cells costs, on every context that holds cells. false: a context cannot
    bool pool_grow_cost(uint32_t n_new, pool_cost_t & need) const {
        for (llama_context * ctx : { ctx_tgt, ctx_dft }) {
            if (ctx == nullptr) {
                continue;
            }
            if (ctx == ctx_dft && llama_n_ctx(ctx_dft) != llama_n_ctx(ctx_tgt)) {
                continue; // not in lockstep with the target: it is not resized either
            }
            ggml_backend_buffer_type_t bufts[16];
            size_t sizes[16];
            const int32_t n = llama_n_ctx_cost(ctx, n_new, bufts, sizes, 16);
            if (n < 0) {
                return false;
            }
            for (int32_t i = 0; i < std::min<int32_t>(n, 16); ++i) {
                need[bufts[i]] += sizes[i];
            }
        }
        return true;
    }

    // what one more id costs, on every context that shares the ids. false: a context cannot
    bool pool_id_cost(pool_cost_t & need) const {
        for (llama_context * ctx : { ctx_tgt, ctx_dft }) {
            if (ctx == nullptr) {
                continue;
            }
            ggml_backend_buffer_type_t bufts[16];
            size_t sizes[16];
            const int32_t n = llama_seq_max_cost(ctx, seq_ceiling() + 1, bufts, sizes, 16);
            if (n < 0) {
                return false;
            }
            for (int32_t i = 0; i < std::min<int32_t>(n, 16); ++i) {
                need[bufts[i]] += sizes[i];
            }
        }
        pool_selftest_id_cost(need);
        return true;
    }

    // the floor: one conversation's worth held back per device, given how many ids and cells would be free
    pool_cost_t pool_reserve(size_t ids_free_after, size_t cells_free_after, uint32_t n_pool_after) const {
        pool_cost_t res;
        if (ids_free_after == 0) {
            pool_id_cost(res);
        }
        const uint32_t min_ctx = pool_min_ctx();
        if (cells_free_after < min_ctx) {
            pool_grow_cost(pool_pad(n_pool_after + (min_ctx - cells_free_after)), res);
        }
        return res;
    }

    // does `need` fit on every device next to `reserve` and the headroom? `str` says what was asked; the
    // headroom is named, or a refusal reads as arithmetic that fits
    bool pool_fits(const pool_cost_t & need, const pool_cost_t & reserve, std::string & str) const {
        const size_t headroom = (size_t) params_base.seq_max_headroom_mib * 1024 * 1024;
        const std::string headroom_str = headroom > 0
            ? string_format(" + %.1f MiB --seq-max-headroom", headroom / 1048576.0)
            : std::string();

        pool_cost_t all = need;
        for (const auto & [buft, bytes] : reserve) {
            all[buft] += 0; // make sure the device is listed even when the need there is zero
        }

        bool fits = true;
        str.clear();
        for (const auto & [buft, bytes] : all) {
            const size_t res = reserve.count(buft) ? reserve.at(buft) : 0;

            // [seq-max] the headroom is room left on the device for its compute graph. A host buffer type is not
            // device memory, and its buft answers for the GPU: ggml_backend_cuda_device_get_host_buffer_type hands
            // out a buft whose device is the CUDA device, so pool_buft_free(CUDA_Host) reports free VRAM - which is
            // why a refusal for a pinned host allocation quotes the card's space. Charging it the card's headroom
            // refuses an allocation the host could have made, so a host buffer type is charged none. The allocation
            // is still attempted, and still fails if the host cannot supply it
            const bool   host    = ggml_backend_buft_is_host(buft);
            const size_t hr      = host ? 0 : headroom;
            const std::string hr_str = headroom == 0
                ? std::string()
                : (host ? std::string(" (host buffer: no --seq-max-headroom charge)") : headroom_str);

            size_t free = 0;
            if (!pool_buft_free(buft, free)) {
                // no device to ask (the CPU buffer type reports none): attempt and see, as the resize does
                str += string_format("%s%s %.1f MiB + %.1f MiB reserve%s (no device to ask)", str.empty() ? "" : ", ",
                        ggml_backend_buft_name(buft), bytes / 1048576.0, res / 1048576.0, hr_str.c_str());
                continue;
            }
            str += string_format("%s%s %.1f MiB + %.1f MiB reserve%s (%.1f MiB free)", str.empty() ? "" : ", ",
                    ggml_backend_buft_name(buft), bytes / 1048576.0, res / 1048576.0, hr_str.c_str(),
                    free / 1048576.0);
            if (bytes + res + hr > free) {
                fits = false;
            }
        }
        return fits;
    }

    // [pool] SELF-TEST, test-only: LLAMA_SERVER_RESIZE_FAIL=<n> makes the next n buffer allocations of
    // every pool resize fail, so the fallback branches a device at its memory wall takes - the
    // side-by-side probe, the build in the old tensors' place, the rebuild of the old size in host memory -
    // run on a box whose device never says no. The budget is cleared after each call: a resize that
    // allocates nothing (the ceiling is already where it was asked to go) must not leave it armed for
    // whatever allocates next. Inert when unset.
    static int resize_fail_arm() {
        static const int n = []() {
            const char * e = std::getenv("LLAMA_SERVER_RESIZE_FAIL");
            return e != nullptr ? atoi(e) : 0;
        }();
        if (n > 0) {
            ggml_backend_alloc_fail_next(n);
        }
        return n;
    }

    static void resize_fail_disarm(int n) {
        if (n > 0) {
            ggml_backend_alloc_fail_next(0);
        }
    }

    // the cell count of every context that holds cells moves together, all or nothing
    bool pool_resize(uint32_t n_new, const char * why) {
        const uint32_t n_cur = pool_size();
        const bool dft_too = ctx_dft != nullptr && llama_n_ctx(ctx_dft) == n_cur;

        // a resize re-stages every live cell, so what it costs is the number that decides whether a grow or a move
        // is the cheaper rung of the ladder. Logged on every resize: it is the only place the cost is known
        const int64_t t_start = ggml_time_us();

        const int armed = resize_fail_arm();
        const bool ok = [&]() {
            if (!llama_set_n_ctx(ctx_tgt, n_new)) {
                return false;
            }
            if (dft_too && !llama_set_n_ctx(ctx_dft, n_new)) {
                llama_set_n_ctx(ctx_tgt, n_cur);
                return false;
            }
            return true;
        }();
        resize_fail_disarm(armed);
        if (!ok) {
            return false;
        }

        // [pool] where the milliseconds went, in the contexts' own words. libllama logs its phases at INFO, which
        // the server's verbosity drops (common/log.cpp), so without this a slow resize is one number with no parts.
        std::string phases  = llama_get_resize_report(ctx_tgt);
        if (dft_too) {
            const std::string phases_dft = llama_get_resize_report(ctx_dft);
            if (!phases_dft.empty()) {   // an empty one contributes nothing, as it does inside the library
                phases += phases.empty() ? "dft[" + phases_dft + ']' : " dft[" + phases_dft + ']';
            }
        }

        SRV_INF("[pool] %u -> %u cells (%zu held, %zu ids of %u, %.1f ms): %s | %s\n", n_cur, n_new, pool_cells_held(),
                seq_ceiling() - seq_ids_free(), seq_ceiling(), (ggml_time_us() - t_start) / 1000.0, why, phases.c_str());
        SRV_DBG("%s", n_new > n_cur ? "__TEST_TAG_POOL_GROW__\n" : "__TEST_TAG_POOL_SHRINK__\n");

        return true;
    }

    // [pool] the fewest cells a grow may add: --pool-min-grow, or one batch and never less than a 64th of the pool. A resize re-stages every live cell (3.2 s for 460k cells on the production box), so a grow that adds less pays more than it buys.
    uint32_t pool_min_grow_cells() const {
        if (params_base.pool_min_grow > 0) {
            return (uint32_t) params_base.pool_min_grow;
        }
        return std::max<uint32_t>((uint32_t) llama_n_batch(ctx_tgt), pool_size() / 64);
    }

    // cells are short by n_more: grow the pool if the device (after idle ids are given back) can pay for it and
    // the reserve stays. `urgent` may spend the reserve (RULE 1). false: not grown, nothing changed
    bool pool_grow(size_t n_more, bool urgent, const char * why) {
        if (!pool_elastic() || n_more == 0) {
            return false;
        }

        const uint32_t n_cur = pool_size();
        const size_t   held  = pool_cells_held();

        // [pool] at the device wall every tick asks the same question and pays for the pricing (and the id-shrink
        // pass behind it) again - measured 159k refusals and 163k log lines in 65 h. The answer is remembered for
        // --pool-grow-refuse-ms unless the pool size moved, which is the only thing that can change it.
        if (params_base.pool_grow_refuse_ms > 0 && t_pool_grow_refused_ms > 0 &&
                pool_grow_refused_cells == n_cur &&
                ggml_time_ms() - t_pool_grow_refused_ms < params_base.pool_grow_refuse_ms) {
            return false;
        }

        // every refusal below is remembered with the size it was refused at
        const auto refuse = [&]() {
            t_pool_grow_refused_ms  = ggml_time_ms();
            pool_grow_refused_cells = n_cur;
            return false;
        };

        size_t n_holders = 0;
        for (const auto & s : seqs) {
            n_holders += s.seq_id >= 0 && !seq_prompt(s).tokens.empty();
        }

        // [pool] the crumb rule: at the wall the quarter step is refused and a 256-cell crumb still fits - taken every ~5 s at 3.2 s a resize, 300 of them, 668 s, ~60% of decode stalled. A crumb is refused only while another sequence holds cells the ladder can move; a lone conversation has no rung that frees its cells, so it keeps its crumbs.
        const size_t min_grow = n_holders >= 2 ? (size_t) pool_min_grow_cells() : 1;
        const size_t smallest = std::max(n_more, min_grow);

        // [pool] geometric, and capped by the device: a quarter of the pool, then half of that, ..., never below what this request needs or what the staging is worth. The largest step that fits is the grow; when none does the caller's ladder moves a sequence (pool_make_room, pool_room_for).
        std::vector<uint32_t> targets;
        for (size_t step = std::max<size_t>(n_more, n_cur / 4); ; step = std::max(smallest, step / 2)) {
            const uint32_t n_new = pool_pad(n_cur + step);
            if (targets.empty() || targets.back() != n_new) {
                targets.push_back(n_new);
            }
            if (step <= smallest) {
                break;
            }
        }

        // [selftest] LLAMA_SERVER_POOL_CRUMB_TEST=1 keeps only the smallest candidate, so every grow takes the fallback path a card's wall produces in production and the CPU suite (no device to say no) can see it. Test scaffolding only.
        static const bool crumb_test = std::getenv("LLAMA_SERVER_POOL_CRUMB_TEST") != nullptr;

        std::string last_str;
        for (int pass = 0; pass < 2; ++pass) {
            for (size_t i = 0; i < targets.size(); ++i) {
                const uint32_t n_new = targets[i];
                const bool   smallest_step = i + 1 == targets.size();
                if (crumb_test && !smallest_step) {
                    SRV_DBG("[pool] %u -> %u cells skipped: only the smallest step is in the test's way\n", n_cur, n_new);
                    continue;
                }
                pool_cost_t need;
                if (!pool_grow_cost(n_new, need)) {
                    SRV_INF("[pool] stays at %u cells: a context cannot change its cell count\n", n_cur);
                    return false;
                }
                const pool_cost_t reserve = urgent ? pool_cost_t{} : pool_reserve(seq_ids_free(), n_new > held ? n_new - held : 0, n_new);

                std::string str;
                if (pool_fits(need, reserve, str)) {
                    // [pool] the smallest step the rule allows: a finished conversation gives its cells up for a copy instead, which is cheaper than this resize
                    if (i > 0 && params_base.pool_free_idle_first && pool_evict_resident(/*force*/ false, why)) {
                        SRV_INF("[pool] stays at %u cells: freed a finished conversation's cells instead of growing "
                                "%u -> %u by a crumb (%s)\n", n_cur, n_cur, n_new, why);
                        SRV_DBG("%s", "__TEST_TAG_POOL_CRUMB_FREED__\n");
                        return false;
                    }
                    if (pool_resize(n_new, why)) {
                        SRV_INF("[pool] grew for %zu more cells: %s\n", n_more, str.c_str());
                        t_pool_grow_refused_ms = 0;   // a grow landed: the wall moved
                        return true;
                    }
                    return refuse();
                }
                SRV_DBG("[pool] %u -> %u cells does not fit: %s\n", n_cur, n_new, str.c_str());
                last_str = string_format("%u -> %u cells asked %s", n_cur, n_new, str.c_str());
            }
            // cells short, ids idle: give the idle ids back and ask once more
            if (pass == 0 && !seq_ceiling_shrink()) {
                break;
            }
        }

        SRV_INF("[pool] stays at %u cells: %zu more do not fit (%s): %s\n", n_cur, n_more, why, last_str.c_str());

        // [pool] the crumb rule is a reason only when the crumb itself would have fitted: at a wall that
        // refuses more than a crumb it was never in play, and saying it hid the real refusal
        if (min_grow > n_more && n_holders >= 2) {
            const uint32_t  n_crumb = pool_pad(n_cur + n_more);
            pool_cost_t     crumb_need;
            bool            crumb_fits = false;
            if (pool_grow_cost(n_crumb, crumb_need)) {
                const pool_cost_t crumb_res = urgent ? pool_cost_t{}
                    : pool_reserve(seq_ids_free(), n_crumb > held ? n_crumb - held : 0, n_crumb);
                std::string       crumb_str;
                crumb_fits = pool_fits(crumb_need, crumb_res, crumb_str);
            }
            if (crumb_fits) {
                SRV_INF("[pool] stays at %u cells: a crumb under --pool-min-grow %zu with %zu sequences holding cells is not worth a resize\n",
                        n_cur, min_grow, n_holders);
                SRV_DBG("%s", "__TEST_TAG_POOL_CRUMB_REFUSED__\n");
            }
        }
        return refuse();
    }

    // ids are short by `need` bytes per device: shrink the pool so the cells nobody holds pay for it, keeping
    // --pool-min-ctx free. false: not shrunk, nothing changed
    bool pool_shrink_for(const pool_cost_t & need, const char * why) {
        if (!pool_elastic()) {
            return false;
        }

        // [restore-slice] the cells an install in flight holds are not idle to give back: a shrink that cuts
        // into them puts a later group under the same "no cells" a decoding seat does. The raise that asks for
        // this shrink is answered "not now", and asks again once the install is claimed
        if (prompt_cache != nullptr && params_base.restore_install_slice_ms > 0 && prompt_cache->install_in_flight()) {
            SRV_INF("[pool] stays at %u cells: an install is in flight and holds the cells its spans will fill (%s)\n",
                    pool_size(), why);
            return false;
        }

        const uint32_t n_cur    = pool_size();
        const size_t   held     = pool_cells_held();
        const size_t   headroom = (size_t) params_base.seq_max_headroom_mib * 1024 * 1024;

        // [pool-restore] what stays free: --pool-min-ctx, or the largest cached conversation's way back
        size_t n_largest = 0;
        const uint32_t floor = pool_restore_floor(n_largest);
        const std::string floor_str = n_largest > 0
            ? string_format("the floor of %u: a %zu-token cached conversation plus the batch margin", floor, n_largest)
            : string_format("the floor of %u: --pool-min-ctx", floor);

        if (n_cur <= held + floor) {
            SRV_INF("[pool] stays at %u cells: %zu held, nothing idle beyond %s (%s)\n", n_cur, held, floor_str.c_str(), why);
            return false;
        }
        const size_t idle = n_cur - held - floor; // cells that could go

        // per-cell cost per device, from what one padding step would add
        pool_cost_t step;
        if (!pool_grow_cost(pool_pad(n_cur + 256), step)) {
            return false;
        }

        // cells to give back so every device gains what it lacks
        size_t n_give = 0;
        for (const auto & [buft, bytes] : need) {
            size_t free = 0;
            if (!pool_buft_free(buft, free)) {
                continue;
            }
            if (bytes + headroom <= free) {
                continue;
            }
            const size_t lack = bytes + headroom - free;
            const size_t per_cell = step.count(buft) ? step.at(buft) / 256 : 0;
            if (per_cell == 0) {
                SRV_INF("[pool] stays at %u cells: %s lacks %.1f MiB and holds no cells\n", n_cur, ggml_backend_buft_name(buft), lack / 1048576.0);
                return false; // the cells live elsewhere; giving them back helps nothing here
            }
            n_give = std::max(n_give, (lack + per_cell - 1) / per_cell);
        }
        if (n_give == 0) {
            return false;
        }
        if (n_give > idle) {
            SRV_INF("[pool] stays at %u cells: %zu would have to go and only %zu are idle beyond %s (%s)\n", n_cur, n_give, idle, floor_str.c_str(), why);
            return false;
        }

        // at least half the idle cells, so the next id does not resize again
        n_give = std::max(n_give, idle / 2);

        const uint32_t n_new = pool_pad(n_cur - n_give);
        if (n_new >= n_cur) {
            return false;
        }

        if (!pool_resize(n_new, why)) {
            return false;
        }
        {
            std::string bytes_str;
            for (const auto & [buft, per_cell] : step) {
                bytes_str += string_format("%s%s %.1f MiB", bytes_str.empty() ? "" : ", ", ggml_backend_buft_name(buft), (n_cur - n_new) * (per_cell / 256) / 1048576.0);
            }
            SRV_INF("[pool] gave back %u cells (%s) for %s, keeping %zu held and %s\n", n_cur - n_new, bytes_str.c_str(), why, held, floor_str.c_str());
        }
        return true;
    }

    // [pool] admission asks whether the WHOLE conversation fits - its id (if none is free) and its cells (if the
    // pool has too few), together, next to the reserve - and grows the pool for the cells when it does. When it
    // does not, nothing is refused here: the id path evicts an idle conversation for its id and the batch ladder
    // evicts for cells; the pool is grown then, at need, if it can be.
    void pool_admit(size_t n_tokens, const char * why) {
        if (!pool_elastic()) {
            return;
        }

        const size_t free_cells = pool_cells_free();
        const size_t margin     = 1 + slots.size(); // the next token of every seat, and this one's
        if (n_tokens + margin <= free_cells) {
            return; // cells are there; the id path asks its own question
        }

        const size_t n_more = n_tokens + margin - free_cells;
        const uint32_t n_new = pool_pad(pool_size() + n_more);

        pool_cost_t need;
        if (seq_ids_free() == 0 && !pool_id_cost(need)) {
            return;
        }
        if (!pool_grow_cost(n_new, need)) {
            return;
        }
        const pool_cost_t reserve = pool_reserve(seq_ids_free() > 0 ? seq_ids_free() - 1 : 0, 0, n_new);

        std::string str;
        if (!pool_fits(need, reserve, str)) {
            SRV_INF("[pool] %s (%zu tokens) does not fit whole: %s; it will be packed by eviction\n", why, n_tokens, str.c_str());
            return;
        }

        pool_grow(n_more, /*urgent*/ false, why);
    }

    // [seq] an id for a new sequence, in rising order of cost: one nobody holds; one more from the model if the
    // device has room (the ceiling grows); the LRU finished conversation's, which goes to the prompt cache; and
    // last a yielded generation's, whose state is copied out and back later - the price of having no room for
    // another id. -1 when even that is not allowed or possible.
    // [seq-pack] does `id` keep the running sequences one consecutive range? A non-unified DSV4 ubatch holds only
    // consecutive sequence ids, so two generations on ids 0 and 2 run as two ubatches, one weight pass each
    bool seq_id_packs(llama_seq_id id) const {
        llama_seq_id lo = id;
        llama_seq_id hi = id;
        int          n  = 1;
        for (const auto & s : seqs) {
            if (s.seq_id >= 0 && s.seq_id != id && seq_running(s)) {
                lo = std::min(lo, s.seq_id);
                hi = std::max(hi, s.seq_id);
                n++;
            }
        }
        return hi - lo + 1 == n;
    }

    llama_seq_id seq_id_acquire(bool allow_offload, const char * why, bool urgent = false) {
        llama_seq_id id = seq_id_free();
        if (id >= 0 && params_base.seq_pack && !seq_id_packs(id)) {
            const uint32_t n = seq_ceiling();
            for (uint32_t c = 0; c < n; ++c) {
                if ((llama_seq_id) c != seq_id_reserved && seq_by_id(c) == nullptr && seq_id_packs(c)) {
                    id = c;
                    break;
                }
            }
        }
        if (id >= 0) {
            return id;
        }

        // [seq-pack] among equals, the ids that keep the running set consecutive go first; the order is kept inside
        const auto evictable_ordered = [&]() {
            auto res = seq_evictable();
            if (params_base.seq_pack) {
                std::stable_partition(res.begin(), res.end(),
                    [&](const server_sequence * s) { return seq_id_packs(s->seq_id); });
            }
            return res;
        };

        // an id holding nothing (a cleared or erased conversation) costs nothing to take back, and less than a raise
        for (auto * s : evictable_ordered()) {
            if (seq_prompt(*s).tokens.empty()) {
                id = s->seq_id;
                seq_evict(*s, /*force*/ true, why);
                return id;
            }
        }

        if (seq_ceiling_raise(urgent)) {
            id = seq_id_free();
            GGML_ASSERT(id >= 0);
            return id;
        }

        // a state the cache refuses is skipped on the first pass; if every candidate is refused the LRU one goes
        // anyway, as the launch path always did, because refusing the request is worse
        for (int pass = 0; pass < 2; ++pass) {
            for (auto * s : evictable_ordered()) {
                id = s->seq_id;
                if (seq_evict(*s, /*force*/ pass == 1, why)) {
                    return id;
                }
            }
        }

        if (allow_offload) {
            auto cands = seq_mid_flight(/*resident_only*/ true);
            if (!cands.empty()) {
                // [pool-suspend] the third place a pool reason makes a copy: handing this sequence's id over
                pool_suspend_admit(*cands.front(), "a sequence id for another conversation");
                id = cands.front()->seq_id;
                if (seq_move_out(*cands.front())) {
                    return id;
                }
            }
        }

        return -1;
    }

    //
    // [seats] batch positions follow residency. The operator's spec: "i want a pool and whatever fits in here gets
    // batched." A seat is a host-side struct (a sampler, a prompt, pointers); the SEQUENCE it drives is what costs
    // memory (its state rows and compute-buffer share, which llama_seq_max_cost prices per device). So the seat
    // count is a consequence of what is resident and runnable, never a setting:
    //
    //   floor    --parallel: seats that always exist (the value nobody has to set; 1 is fine)
    //   cap      the ceiling cap (--seq-max, else the library maximum), and what one n_batch view can hold
    //            when every seat adds its sampled token and its draft
    //   growth   a seat is added FOR a sequence: a resident one with a new turn or a resume (it has an id), or a
    //            new conversation whose id the pool can hand out right now (seq_id_acquire, which asks the cost
    //            query before evicting anything and never displaces a mid-flight generation for a newcomer)
    //   shrink   the quiet moment gives seats above the floor back; their idle sequences stay resident
    //
    // Seats are cheap; sequences are not. Growing seats never grows the ceiling by itself: the ceiling only
    // moves through seq_ceiling_raise(), and only when the device says one more sequence fits.
    //

    uint32_t seat_floor() const {
        return (uint32_t) std::max(1, params_base.n_parallel);
    }

    // tokens one generating seat puts in a batch: its sampled token and at most n_draft_max drafted ones
    int32_t seat_tokens_per_batch() const {
        return 1 + std::max(0, common_speculative_n_max(&params_base.speculative));
    }

    // the most seats there can be: no more than there can be ids, no more than fit one n_batch view when all of
    // them generate at once (a seat's tokens straddling a view boundary is not a case the decode loop handles),
    // and no more than --parallel-max when someone wants the batch held narrower than the pool. The floor always
    // exists, as it always did, whatever the batch says.
    uint32_t seat_cap() const {
        const int32_t  n_batch  = llama_n_batch(ctx_tgt);
        const uint32_t by_batch = (uint32_t) std::max<int32_t>(1, n_batch / seat_tokens_per_batch());
        uint32_t cap = std::min(seq_ceiling_cap(), by_batch);
        if (params_base.n_parallel_max > 0) {
            cap = std::min(cap, (uint32_t) params_base.n_parallel_max);
        }
        return std::max(seat_floor(), cap);
    }

    // an idle seat: one holding nothing first, else the least recently used. nullptr when all are processing
    server_slot * seat_idle_pick() {
        server_slot * res = nullptr;
        for (auto & cand : slots) {
            if (cand.is_processing()) {
                continue;
            }
            if (res == nullptr ||
                (!cand.bound() && res->bound()) ||
                (cand.bound() == res->bound() && cand.t_last_used < res->t_last_used)) {
                res = &cand;
            }
        }
        return res;
    }

    bool seat_init(server_slot & slot, int id) {
        slot.id      = id;
        slot.seq_id  = -1; // a sequence is bound at the first launch
        slot.ctx_tgt = ctx_tgt;
        slot.ctx_dft = ctx_dft;
        slot.mem.init(ctx_tgt, ctx_dft);
        slot.spec    = spec.get();
        slot.n_ctx   = n_ctx_slot();
        slot.spec_device_round = params_base.speculative.device_round;
        slot.spec_device_round_lazy = params_base.speculative.device_round_lazy;

        slot.mctx                   = mctx;
        slot.prompt.tokens.has_mtmd = mctx != nullptr;

        if (has_cap_tts()) {
            slot.tts.ctx.init(ctx_tgt, mctx);
            if (!slot.tts.is_supported()) {
                SRV_ERR("%s", "the context cannot run the audio generation of this model\n");
                return false;
            }
        }

        SLT_TRC(slot, "new slot, n_ctx = %d\n", slot.n_ctx);

        slot.callback_on_release = [this](int id_slot) {
            n_slot_release++;
            queue_tasks.pop_deferred_task(id_slot, [this](const server_task & t) { return admission_rank(t); });
            // [restore-wait] a finished seat's cells are evictable now: a restore waiting for cells asks again
            queue_tasks.pop_restore_waits();
        };

        slot.callback_on_reset = [this](const server_slot & slot) {
            // flush the generated token stats before reset()
            if (slot.stats.n_gen > 0) {
                metrics_on_prediction(slot);
            }
            if (rt_trace) {
                rt_trace_req(slot, "end");
            }
        };

        slot.callback_on_timing = [this](const server_slot & slot, uint64_t n_delta, uint64_t t_delta_us) {
            metrics_on_prediction_window(slot, n_delta, t_delta_us);
        };

        slot.reset();

        return true;
    }

    // one more seat. nullptr at the cap - the caller then waits for one to free up, as every request used to
    server_slot * seat_add(const char * why) {
        if (slots.size() >= seat_cap()) {
            SRV_DBG("seats stay at %zu: the cap is %u (%s)\n", slots.size(), seat_cap(), why);
            return nullptr;
        }

        slots.emplace_back();
        server_slot & slot = slots.back();
        if (!seat_init(slot, (int) slots.size() - 1)) {
            slots.pop_back();
            return nullptr;
        }

        if (slots.size() > seat_floor()) {
            SRV_INF("seats: %zu (grew for %s; floor %u, cap %u, ceiling %u)\n",
                    slots.size(), why, seat_floor(), seat_cap(), seq_ceiling());
        }

        return &slot;
    }

    // the quiet moment: seats above the floor go, from the back. An idle seat's sequence stays resident without
    // one (seat_release, zero copy) and is re-seated by its next turn. Only the ids and the pool cost anything,
    // and neither moves here.
    void seat_shrink() {
        const size_t n_before = slots.size();

        while (slots.size() > seat_floor()) {
            server_slot & slot = slots.back();
            if (slot.is_processing()) {
                break;
            }
            if (slot.bound() && !slot.seat_release()) {
                break; // an idle seat always releases; if it ever does not, keep it rather than lose its sequence
            }
            slots.pop_back();
        }

        if (slots.size() != n_before) {
            SRV_INF("seats: %zu (shrunk from %zu to the floor)\n", slots.size(), n_before);
        }
    }

    // [deadline] RULE 1 of the scheduler: a sequence past --slot-resume-after gets compute regardless. This takes
    // it from the running generation that has had its seat the longest (fair, and the one most likely to be
    // past its own turn): the seat is released, and with `offload` the sequence's state is copied out too, which
    // frees its id and its cells. A prefill cannot be taken (half its prompt is in the KV; seat_release refuses)
    // nor a parent or child (shared cells). nullptr when nothing running can be taken this pass.
    server_slot * pool_preempt_running(bool offload, const server_sequence & waiting, const char * why) {
        server_slot * victim = nullptr;
        for (auto & slot : slots) {
            if (slot.state != SLOT_STATE_GENERATING || !slot.task) {
                continue;
            }
            if (slot.task->is_parent() || slot.task->is_child()) {
                continue;
            }
            if (victim == nullptr || slot.t_seated_us < victim->t_seated_us) {
                victim = &slot;
            }
        }
        if (victim == nullptr) {
            return nullptr;
        }

        server_sequence * v = victim->seq;
        const int64_t t_now = ggml_time_us();

        SLT_WRN(*victim, "preempted after %d generated tokens and %" PRId64 " ms on the seat: task %d %s (suspended %" PRId64 " ms)\n",
                (int) victim->stats.n_gen, (t_now - victim->t_seated_us) / 1000,
                waiting.task ? waiting.task->id : -1, why, ggml_time_ms() - waiting.t_suspended_ms);

        if (!victim->seat_release()) {
            // a generating seat with a task always releases; if it ever does not, nothing was touched
            return nullptr;
        }

        if (offload) {
            seq_move_out(*v);
        }

        SRV_DBG("%s", "__TEST_TAG_DEADLINE_PREEMPT__\n");

        return victim;
    }

    // [seq] a fresh sequence on this seat; whatever idle sequence the seat held stays resident
    server_sequence * seq_new_for(server_slot & slot, const char * why, bool allow_offload = true) {
        const llama_seq_id id = seq_id_acquire(allow_offload, why);
        if (id < 0) {
            return nullptr;
        }

        if (slot.bound()) {
            slot.seat_release();
        }

        auto & s = seq_create(id);
        slot.seat_acquire(s);

        return &s;
    }

    bool seat_ensure_bound(server_slot & slot) {
        return slot.bound() || seq_new_for(slot, "slot action") != nullptr;
    }

    //
    // [seq] T2.5 the pressure ladder. llama_decode() could not place a batch and the pool has to give something
    // up. It runs per BATCH, not per launch: sequences grow after admission, and the production case (two
    // seats, both deep) exhausts the pool with nothing resident to evict. Rungs, in rising order of cost:
    //   0  defer     this batch already placed some tokens: the rest waits for the next one (nothing moves)
    //   1  evict     the LRU finished conversation, to the prompt cache (a copy, nothing was running)
    //   1b offload   a yielded generation waiting for a seat, to RAM (a copy, nothing was running)
    //   2  suspend   the largest RUNNING generation, with a copy - the 13 GB path on GLM. It WILL fire on that
    //                box and that is the design working, not failing: the alternative is rung 3
    //   3  fail      ONE sequence, the largest pending, spilled not destroyed (T0.3) - only when nothing above
    //                can move
    // One move per call; the caller retries the batch. Only under --kv-unified: without it every id has its own
    // stream, and one sequence's wall is nobody else's.
    //

    // rung 1: a finished conversation with cells leaves the pool - the shallowest first, cells being what is
    // short here (SEQ_NEED_CELLS, see seq_evictable). A refused save keeps it unless `force`. `keep` is a seat
    // being prepared for a task, whose own sequence is not a candidate (the restore drops its cells anyway)
    bool pool_evict_resident(bool force, const char * why, const server_slot * keep = nullptr) {
        if (!params_base.kv_unified) {
            return false;
        }

        for (auto * s : seq_evictable(SEQ_NEED_CELLS)) {
            if (seq_prompt(*s).tokens.empty()) {
                continue;
            }
            if (keep != nullptr && s->slot == keep) {
                continue;
            }
            if (seq_evict(*s, force, why, SEQ_NEED_CELLS)) {
                return true;
            }
        }

        return false;
    }

    // rung 1b: a yielded generation that holds cells while waiting for a seat gives them up
    bool pool_offload_waiting() {
        if (!params_base.kv_unified) {
            return false;
        }

        auto cands = seq_mid_flight(/*resident_only*/ true);
        if (cands.empty()) {
            return false;
        }
        // [pool-suspend] this rung copies a yielded generation out for another job's cells, so it is one of the
        // places --pool-suspend-host-max-mib applies
        pool_suspend_admit(*cands.front(), "a yielded generation giving its cells up");

        return seq_move_out(*cands.front());
    }

    // the cells the sequences with an id occupy: one per token under --kv-unified, where the pool is one span
    // and the server knows who holds what. Cells a parent shares with its children are counted once per
    // holder, so this over-counts them, which errs on the side of waiting. T2.6 makes it exact.
    size_t pool_cells_held() const {
        size_t n = 0;
        for (const auto & s : seqs) {
            if (s.seq_id >= 0) {
                n += seq_prompt(s).tokens.size();
            }
        }
        return n;
    }

    // room for a state, plus the next token of every running sequence and of itself: a state restored into
    // exactly its own cells is suspended again on the next batch, a copy each way for nothing. Without
    // --kv-unified only the restore itself can tell.
    // [pool] the cells a state coming back needs: its own, the next token of every running sequence and of
    // itself, and a batch of growth (pool_resume_margin). Measured 2026-09-17 15:32-15:47 on GLM without the
    // last term: a 128k generation was restored into exactly its own cells plus the 256 the pool had just
    // grown by, decoded 16 tokens, and was suspended again - 2.5 GB out, 1.6 s of KV staging, 2.5 GB back,
    // every 6 s, with a third conversation decoding at 3 t/s through it. A state that would fill its room
    // in a few tokens waits for the other conversation to finish instead.
    size_t pool_resume_margin() const {
        size_t margin = 1;
        for (const auto & slot : slots) {
            if (slot.is_processing()) {
                margin++;
            }
        }
        // a batch of growth, but never more than an eighth of the pool: a 256-cell test pool with -b 2048
        // would otherwise never seat a resume again
        return margin + std::min<size_t>(llama_n_batch(ctx_tgt), std::max<size_t>(16, pool_size() / 8));
    }

    bool pool_has_room_for(const server_sequence & s) const {
        if (!params_base.kv_unified) {
            return true;
        }

        return pool_cells_held() + s.prompt.tokens.size() + pool_resume_margin() <= (size_t) llama_n_ctx(ctx_tgt);
    }

    // the processing slots with tokens pending in the batch from `off` on, with how many each
    // [spec] a sub-batch must not end inside a slot's speculative group (its sampled token plus the drafts it
    // verifies): post_decode samples and accepts the group as one, and refuses a split one. The halving
    // retry under pool pressure cut exactly there - measured 2026-09-17 on the production server: two slots
    // with three tokens each, a 6-token batch with no room, n_batch halved to 4, HTTP 500 "speculative
    // batch index 4 is not inside the current sub-batch [0, 4)". Move the cut back to the group's start,
    // or, when the group opens the sub-batch, past its end: a group is decoded whole or not at all.
    int32_t batch_cut_off_spec_groups(int32_t off, int32_t n) const {
        int32_t cut = off + n;
        if (cut >= batch.size()) {
            return n;
        }
        for (const auto & slot : slots) {
            // a speculative group is described by spec_i_batch alone: i_batch stays -1 for it (measured
            // 2026-09-17 23:3x on GLM with draft-mtp - this skipped every group, the cut never moved, and the
            // 500 came back as "speculative batch index 2 is not inside the current sub-batch [0, 2)")
            if (slot.spec_i_batch.empty()) {
                continue;
            }
            int32_t lo = slot.spec_i_batch.front();
            int32_t hi = slot.spec_i_batch.front();
            for (const auto i : slot.spec_i_batch) {
                lo = std::min(lo, i);
                hi = std::max(hi, i);
            }
            if (slot.i_batch >= 0) {
                lo = std::min(lo, slot.i_batch);
                hi = std::max(hi, slot.i_batch);
            }
            if (lo < cut && cut <= hi) {
                const int32_t moved = lo > off ? lo : hi + 1;
                SRV_DBG("[spec] sub-batch cut moved from %d to %d: slot %d's group is [%d, %d]\n", cut, moved, slot.id, lo, hi);
                cut = moved;
                break;
            }
        }
        return cut - off;
    }

    std::vector<std::pair<server_slot *, int32_t>> batch_pending_slots(int32_t off) {
        std::vector<std::pair<server_slot *, int32_t>> res;
        for (auto & slot : slots) {
            if (!slot.is_processing()) {
                continue;
            }
            int32_t n = 0;
            for (int32_t i = off; i < batch.size(); i++) {
                if (batch.tokens[i].seq_id == slot.seq_id) {
                    n++;
                }
            }
            if (n > 0) {
                res.emplace_back(&slot, n);
            }
        }
        return res;
    }

    // a slot's last n_pending batch tokens were never decoded: cut the prompt back so it says what the KV holds
    // (checkpoints past the cut go with it). false when the cut lands inside a media chunk - keep_first()
    // refuses before touching anything, so the prompt is as it was.
    bool slot_drop_pending(server_slot & slot, int32_t n_pending) {
        const int n_kv = slot.prompt.n_tokens() - n_pending;

        try {
            slot.prompt.tokens.keep_first(n_kv);
            slot.wt_cut(n_kv, prompt_cache ? prompt_cache->group_tokens : 0);
        } catch (const std::exception & e) {
            SLT_WRN(slot, "cannot cut the prompt back to %d tokens: %s\n", n_kv, e.what());
            return false;
        }

        slot.prompt.checkpoints.remove_if([&](const auto & ckpt) {
            return ckpt->n_tokens > n_kv;
        });

        return true;
    }

    // take a slot's pending tokens out of the batch and remap the batch indices of everyone else
    void batch_drop_pending(server_slot & slot, int32_t off) {
        slot.i_batch = -1;

        const auto map = batch.remove_from(slot.seq_id, off);

        for (auto & s : slots) {
            if (s.i_batch >= 0) {
                s.i_batch = map[s.i_batch];
            }
            for (auto & i : s.spec_i_batch) {
                i = map[i];
            }
        }
    }

    // [seq] the restore side of the ladder: an offloaded generation's state comes back under `id` once the pool
    // has room for it. Finished residents are evicted to make that room (rung 1; a refused save is forced on the
    // second pass, as everywhere). false: not restored, the record untouched, the id left free. `may_wait` says
    // whether the room can still appear on its own - something is running, or a resident yielded generation is
    // waiting for a seat and will finish - as opposed to a state that does not fit an empty pool.
    bool seq_restore_with_room(server_sequence & s, llama_seq_id id, bool & may_wait) {
        GGML_ASSERT(s.offloaded() && s.mid_flight());

        for (int pass = 0; pass < 2; ++pass) {
            for (;;) {
                if (!pool_has_room_for(s)) {
                    // [pool] the cells it needs, from the device first
                    const size_t need = s.prompt.tokens.size() + pool_resume_margin();
                    const size_t have = pool_cells_free();
                    if (need > have) {
                        pool_grow(need - have, /*urgent*/ false, "resuming a suspended generation");
                    }
                }
                if (pool_has_room_for(s) && seq_restore(s, id)) {
                    return true;
                }
                // nothing is evicted for a state that does not fit even after every resident is gone: the
                // room comes from a running generation finishing, and the residents are worth more waiting
                {
                    size_t reach = pool_cells_free();
                    for (const auto & o : seqs) {
                        if (o.seq_id >= 0 && !o.offloaded() && !o.mid_flight() && !seq_running(o)) {
                            reach += seq_prompt(o).tokens.size();
                        }
                    }
                    if (s.prompt.tokens.size() + 1 + slots.size() > reach) {
                        break;
                    }
                }
                if (!pool_evict_resident(/*force*/ pass == 1, "resuming a suspended generation")) {
                    break;
                }
            }
        }

        may_wait = false;
        for (const auto & slot : slots) {
            may_wait |= slot.is_processing();
        }
        for (const auto & o : seqs) {
            may_wait |= &o != &s && o.mid_flight() && !o.seated() && !o.offloaded();
        }

        return false;
    }

    // [pool-restore] the prompt-cache restore side of the ladder, defect (b) of the 2026-09-07 incident: a cached
    // conversation about to be loaded into `slot` (prompt_load -> state_seq_set_data -> state_read_meta) needs
    // its cells BEFORE state_read_meta asks for them - it finds them all or fails, and the fallback is a full
    // prefill (141k tokens, 8.4 minutes on GLM, past the client's timeout, looping). pool_admit (then the ret = 1 ladder's pool_grow_pending)
    // and seq_restore_with_room were pool-grow hooks; this path was not. Room is made the way the ladder makes
    // it: the pool grown from the device (idle ids given back first when the device says no - pool_grow's two
    // passes), then finished residents evicted for their cells, the shallowest first; a refused save is forced
    // on the second pass, as for a suspended generation coming back. The seat's own cells count as room: the
    // restore replaces them (state_read_meta seq_rm's the destination first). The entry is looked up again
    // after every step - an eviction's save can reshape the cache. false: the conversation will be prefilled,
    // and the log says why.
    // [pool-restore] the prompt-cache restore side of the ladder, defect (b) of the 2026-09-07 incident: a cached
    // conversation about to be loaded into `slot` (prompt_load -> state_seq_set_data -> state_read_meta) needs
    // its cells BEFORE state_read_meta asks for them - it finds them all or fails, and the fallback is a full
    // prefill (141k tokens, 8.4 minutes on GLM, past the client's timeout, looping). pool_admit, pool_grow_pending
    // and seq_restore_with_room were pool-grow hooks; this path was not. Room is made the way the ladder makes
    // it: the pool grown from the device (idle ids given back first when the device says no - pool_grow's two
    // passes), then finished residents evicted for their cells, the shallowest first; a refused save is forced
    // on the second pass, as for a suspended generation coming back. The seat's own cells count as room: the
    // restore replaces them (state_read_meta seq_rm's the destination first). The entry is looked up again
    // after every step - an eviction's save can reshape the cache. false: the conversation will be prefilled,
    // and the log says why.
    // [pool-restore] the cells a state coming back can have, beyond the free ones: the seat's own, every finished
    // resident's (evictable, rung 1) and every running generation's (suspendable with a copy, rung 3). What is
    // held by a parent/child task or by a prefill in progress stays. This is the ceiling the ladder can reach:
    // asking for more than this evicts and copies for a restore that then fails anyway (measured 2026-09-17: a
    // 33k-token resident was purged for a 115k restore that could not fit, and rebuilt later at 136 s)
    size_t pool_cells_reclaimable(const server_slot & keep) const {
        size_t n = pool_cells_free() + (keep.bound() ? (size_t) keep.prompt.n_tokens() : 0);
        // [park] a prefill in progress can be parked, so its cells are reachable. Asked of the SLOTS: a
        // seated conversation's task and prompt live in the slot, not in its sequence
        for (const auto & slot : slots) {
            if (pool_parkable(slot, &keep, &keep)) {
                n += slot.prompt.n_tokens();
            }
        }
        for (const auto & s : seqs) {
            if (s.seq_id < 0 || s.offloaded() || s.slot == &keep) {
                continue;
            }
            // [pool-restore] a generation that yielded its seat and waits resident holds cells it gives up
            // with one copy (rung 1b, pool_offload_waiting). Measured 2026-10-07 on GLM: two of them held
            // 308k of 334k cells, this count said 25k reachable, and a 152k-token restore was refused and
            // prefilled for 11 minutes
            if (s.mid_flight() && !s.seated()) {
                n += seq_prompt(s).tokens.size();
                continue;
            }
            if (s.mid_flight()) {
                continue;
            }
            if (seq_running(s)) {
                const server_slot * slot = s.slot;
                if (slot == nullptr || slot->state != SLOT_STATE_GENERATING || !slot->task ||
                    slot->task->is_parent() || slot->task->is_child()) {
                    continue;
                }
            }
            n += seq_prompt(s).tokens.size();
        }
        return n;
    }

    // [pool-admit] the turn a generation resumed from a copy is owed before the pool may take it again: the copy
    // out and back is a few percent of it then (POOL-SCHEDULER.md), so a pool at the wall cannot copy it out again
    // before that copy is paid for. --pool-turn-tokens 0 turns the floor off; negative derives it from the size.
    int64_t pool_turn_tokens_for(size_t n_tokens) const {
        const int32_t v = params_base.pool_turn_tokens;
        if (v == 0) {
            return 0;
        }
        if (v > 0) {
            return v;
        }
        const int64_t q = std::max<int64_t>(params_base.slot_quantum, (int64_t) n_tokens / 40);
        return std::min<int64_t>(q, 8192);
    }

    // [pool-admit] may a runner be taken for room? `quantum` says yes (past its turn floor); `wait`, the default,
    // says no - the caller parks a prefill instead, or moves the asker itself as the last rung.
    bool pool_may_take_runner(const server_slot & victim, const server_slot * asker) const {
        if (params_base.pool_admit_policy == 0) {
            return false;
        }
        (void) asker;
        return victim.n_gen_floor <= 0 || (int64_t) victim.stats.n_gen >= victim.n_gen_floor;
    }

    // [pool-restore] rung 3 of the restore ladder: the pool cannot grow and no finished resident is left, yet
    // the state coming back does not fit beside the running generations. Prefilling it instead does not fit
    // either - the prefill fills the pool and the batch ladder suspends a running generation THEN, minutes in
    // (measured 2026-09-17: a 115k-token conversation with a perfect cache hit was refused here and prefilled;
    // 61k tokens and 5 minutes later pool_suspend_running took the 200k generation whose cells the restore
    // needed). So the suspension the batch ladder would take later is taken now, and the restore lands.
    // The victim: the smallest running generation that alone makes the room; else the largest, and again.
    // false: nothing suspended - no running generation can be, or the caller keeps the only one
    bool pool_suspend_for_room(size_t n_more, const server_slot & keep, const char * why) {
        if (!params_base.kv_unified) {
            return false;
        }

        // [pool-admit] under the default policy a restore does not take a running generation: it is refused here
        // and this conversation prefills instead, waiting behind the runners - the newcomer pays, not the runner
        if (params_base.pool_admit_policy == 0) {
            SRV_INF("[pool-admit] %zu more cells for %s: refused, no running generation is suspended under --pool-admit wait\n",
                    n_more, why);
            return false;
        }

        std::vector<server_slot *> cands;
        for (auto & slot : slots) {
            if (&slot == &keep || slot.state != SLOT_STATE_GENERATING || !slot.task || !slot.bound()) {
                continue;
            }
            if (slot.task->is_parent() || slot.task->is_child()) {
                continue;
            }
            if (!pool_may_take_runner(slot, nullptr)) {
                continue;
            }
            cands.push_back(&slot);
        }
        if (cands.empty()) {
            return false;
        }

        std::sort(cands.begin(), cands.end(), [](const server_slot * a, const server_slot * b) {
            return a->prompt.n_tokens() < b->prompt.n_tokens();
        });

        server_slot * victim = nullptr;
        for (auto * slot : cands) {
            if ((size_t) slot->prompt.n_tokens() >= n_more) {
                victim = slot;
                break;
            }
        }
        if (victim == nullptr) {
            victim = cands.back();
        }

        server_slot &     slot = *victim;
        server_sequence * s    = slot.seq;

        SLT_WRN(slot, "KV pool full: suspending this running generation with a copy (%d tokens in the KV, %zu more cells needed) - %s\n",
                slot.prompt.n_tokens(), n_more, why);

        if (!slot.seat_release()) {
            // a generating seat with a task always releases; if it ever does not, nothing was touched
            return false;
        }

        // [arena] no room to move it now: the seat is given up zero-copy, the sequence stays resident, no room made
        if (!seq_move_out(*s)) {
            return false;
        }

        SRV_DBG("%s", "__TEST_TAG_POOL_SUSPEND_FOR_ROOM__\n");

        return true;
    }

    // [park] a prefill that may be parked: its prompt is in the KV (a fresh launch holds none, and parking it
    // would free nothing) and its state is one the prompt loop sits in. Never the asker under --pool-admit
    // wait: its own cells are what it is asking for
    bool pool_parkable(const server_slot & slot, const server_slot * keep, const server_slot * asker) const {
        if (&slot == keep || !slot.is_processing() || !slot.task || !slot.bound() || slot.prompt.n_tokens() <= 0) {
            return false;
        }
        if (slot.state != SLOT_STATE_PROCESSING_PROMPT && slot.state != SLOT_STATE_DONE_PROMPT &&
            slot.state != SLOT_STATE_STARTED) {
            return false;
        }
        if (slot.task->is_parent() || slot.task->is_child()) {
            return false;
        }
        if (params_base.pool_admit_policy == 0 && &slot == asker) {
            return false;
        }
        return true;
    }

    // [scheduler] make `n_more` cells free for `keep` before a batch is built: grow, then move the cheapest
    // thing that holds cells - a yielded resident (a copy nobody is computing on), a finished resident (to the
    // prompt cache), a running generation (a copy), a prefill (parked). The victim's pending tokens leave the
    // batch. Decided BEFORE llama_decode, against the memory's own count, so decode never returns "no room"
    // in steady state and there is no batch to repair mid-flight (tools/server/POOL-SCHEDULER.md, stage 2).
    bool pool_make_room(size_t n_more, const server_slot * keep, const char * why, const server_slot * asker = nullptr) {
        static const bool no_suspend = std::getenv("LLAMA_SERVER_POOL_NO_SUSPEND") != nullptr;
        static const bool no_park    = std::getenv("LLAMA_SERVER_POOL_NO_PARK") != nullptr;

        if (pool_grow(n_more, /*urgent*/ true, why)) {
            return true;
        }
        if (pool_offload_waiting()) {
            return true;
        }
        for (int pass = 0; pass < 2; ++pass) {
            if (pool_evict_resident(/*force*/ pass == 1, why, keep)) {
                return true;
            }
        }

        // [pool-admit] the rungs that move a computing slot. `quantum` keeps the order it always had: any running
        // generation, the asker included, largest first, then a parked prefill. `wait` takes no runner for another
        // job's room at all - it parks a prefill, and only then moves the asker itself, which cannot help but is
        // the alternative to an empty batch.
        const bool wait_policy = params_base.pool_admit_policy == 0;

        const auto pick_running = [&](bool self) -> server_slot * {
            if (no_suspend) {
                return nullptr;
            }
            server_slot * pick = nullptr;
            for (auto & slot : slots) {
                if (!slot.is_processing() || slot.state != SLOT_STATE_GENERATING || !slot.task || !slot.bound()) {
                    continue;
                }
                if (slot.task->is_parent() || slot.task->is_child()) {
                    continue;
                }
                if (self ? (&slot != asker) : (&slot == keep || !pool_may_take_runner(slot, asker))) {
                    continue;
                }
                if (!pick || slot.prompt.n_tokens() > pick->prompt.n_tokens()) {
                    pick = &slot;
                }
            }
            return pick;
        };

        server_slot * victim  = wait_policy ? nullptr : pick_running(/*self*/ false);
        bool          parking = false;
        if (!victim && !no_park) {
            for (auto & slot : slots) {
                if (!pool_parkable(slot, keep, asker)) {
                    continue;
                }
                if (!victim || slot.prompt.n_tokens() > victim->prompt.n_tokens()) {
                    victim = &slot;
                }
            }
            parking = victim != nullptr;
        }
        if (!victim) {
            victim = pick_running(/*self*/ true);
        }
        if (!victim) {
            return false;
        }

        return pool_move_victim(*victim, parking, n_more, why);
    }

    // [park] the one tail that moves a computing slot's cells out with a copy, shared by both ladders so a
    // restore frees exactly what the same request's prefill would
    bool pool_move_victim(server_slot & slot, bool parking, size_t n_more, const char * why) {
        // [pool-suspend] the copy this would make is what the host ceiling pays for: it writes an older one down
        // first, or takes this one over the ceiling, and never refuses - so nothing below is skipped
        if (slot.seq != nullptr) {
            pool_suspend_admit(*slot.seq, why);
        }

        // its tokens in the batch built so far were never decoded: cut the prompt back to the KV
        int32_t n_pending = 0;
        for (int32_t i = 0; i < batch.size(); i++) {
            n_pending += batch.tokens[i].seq_id == slot.seq_id;
        }
        if (!slot_drop_pending(slot, n_pending)) {
            return false;
        }
        slot.spec_draft.clear();
        slot.spec_i_batch.clear();
        batch_drop_pending(slot, 0);

        if (parking) {
            SLT_WRN(slot, "KV pool full: parking the largest prefill with a copy (%d of %d prompt tokens in the KV, %d pending, %zu more cells needed) - %s\n",
                    slot.prompt.n_tokens(), slot.task->n_tokens(), n_pending, n_more, why);
        } else {
            SLT_WRN(slot, "KV pool full: suspending the largest running generation with a copy (%d tokens in the KV, %d pending, %zu more cells needed) - %s\n",
                    slot.prompt.n_tokens(), n_pending, n_more, why);
        }

        // the batch's compatibility anchor (lora, embeddings) must stay a seated slot with tokens in the batch
        if (batch.slot_batched == &slot) {
            batch.slot_batched = nullptr;
            for (auto & other : slots) {
                if (&other == &slot || !other.is_processing() || !other.task) {
                    continue;
                }
                for (const auto & t : batch.tokens) {
                    if (t.seq_id == other.seq_id) {
                        batch.slot_batched = &other;
                        break;
                    }
                }
                if (batch.slot_batched) {
                    break;
                }
            }
        }

        server_sequence * s = slot.seq;
        const bool released = slot.seat_release();
        GGML_ASSERT(released);
        if (!seq_move_out(*s)) {
            return false;   // [arena] parked zero-copy and still resident: no room was made
        }

        SRV_DBG("%s", parking ? "__TEST_TAG_POOL_PARK_PREFILL__\n" : "__TEST_TAG_POOL_SUSPEND__\n");
        return true;
    }

    // [park] the restore ladder's rung: the largest prefill in progress gives its cells up with a copy, as the
    // batch ladder's last resort does for the same request. Never deferred: freed now, or the next rung decides
    bool pool_park_prefill_for_room(size_t n_more, const server_slot * keep, const server_slot * asker, const char * why) {
        static const bool no_park = std::getenv("LLAMA_SERVER_POOL_NO_PARK") != nullptr;
        if (no_park) {
            return false;
        }
        server_slot * victim = nullptr;
        for (auto & slot : slots) {
            if (!pool_parkable(slot, keep, asker)) {
                continue;
            }
            if (victim == nullptr || slot.prompt.n_tokens() > victim->prompt.n_tokens()) {
                victim = &slot;
            }
        }
        if (victim == nullptr) {
            return false;
        }
        return pool_move_victim(*victim, /*parking*/ true, n_more, why);
    }

    // [scheduler] may `slot` put `n_need` more tokens in the batch this tick? Every token in the batch needs a
    // cell, so the batch built so far counts against the free cells. Room is made if it can be; false means the
    // slot simply is not in this batch and tries again next tick - nothing is halved, nothing is failed.
    bool pool_admit(server_slot & slot, int32_t n_need, const char * why) {
        if (!params_base.kv_unified || n_need <= 0) {
            return true;
        }
        // [layer-yield] inside a pause nothing is moved for room: a slot that does not fit waits for the tick
        if (yield_nested) {
            return (size_t) batch.size() + (size_t) n_need <= pool_cells_free();
        }
        for (;;) {
            const size_t need = (size_t) batch.size() + (size_t) n_need;
            const size_t free = pool_cells_free();
            if (need <= free) {
                slot.pool_waiting = false;
                return true;
            }
            // the victim is chosen by cost alone (POOL-SCHEDULER.md: the largest C_j), the asking slot included:
            // a deep generation asking for its next cell beside a shallow one is the one to move out
            if (!pool_make_room(need - free, nullptr, why, &slot)) {
                // once per wait, not per tick: a slot refused every tick beside a running decode is normal,
                // and the line per tick was measured at 49 GB of log in one test (2026-09-18)
                if (!slot.pool_waiting) {
                    SLT_WRN(slot, "KV pool full: %s waits (%d cells needed, %zu free, %d in the batch)\n",
                            why, n_need, free, batch.size());
                    SRV_DBG("%s", "__TEST_TAG_POOL_ADMIT_WAIT__\n");
                    slot.pool_waiting = true;
                }
                return false;
            }
            if (!slot.is_processing() || !slot.task) {
                return false; // it was the victim: suspended or parked, nothing of it goes in the batch
            }
        }
    }

    // [pool-restore] the ladder for a state coming back into `slot`: the pool grows for it (rung 0), finished
    // residents are evicted (rung 1, a refused save forced on the second pass), running generations are
    // suspended with a copy (rung 3). The seat's own cells count as room: a re-seated conversation's state
    // replaces what the slot holds. `need_more` says how many cells are still missing, 0 when it fits.
    // false: it does not fit and the ladder cannot make it fit; nothing was evicted or copied for it then
    bool pool_room_for(server_slot & slot, const std::function<size_t()> & need_more, size_t n_tokens, const char * why) {
        size_t n_more = need_more();
        if (n_more == 0) {
            return true;
        }

        SRV_INF("[pool] %s: %zu tokens, %zu more cells than the pool has free\n", why, n_tokens, n_more);

        for (int pass = 0; pass < 2; ++pass) {
            for (;;) {
                // urgent: the reserve (an id and --pool-min-ctx cells for a newcomer) is not held back from a
                // restore, because a restore refused for it is prefilled into the same cells a moment later,
                // by a batch that grows the pool urgently anyway (measured 2026-09-17: a 1943-token restore was
                // refused by 0.4 MiB of reserve and the prefill that replaced it grew the pool past it)
                if (pool_grow(n_more, /*urgent*/ true, why)) {
                    n_more = need_more();
                    if (n_more == 0) {
                        return true;
                    }
                    continue;
                }
                if (pass == 0) {
                    // nothing is given up for a restore that cannot fit even after everything is given up
                    const size_t reach = pool_cells_reclaimable(slot);
                    const size_t need  = n_tokens + 1 + slots.size();
                    if (need > reach) {
                        SRV_WRN("[pool] %s: %zu tokens do not fit and the pool cannot grow (%u cells, %zu held, %zu free, %zu reachable); the restore waits\n",
                                why, n_tokens, pool_size(), pool_cells_held(), pool_cells_free(), reach);
                        return false;
                    }
                }
                if (!pool_evict_resident(/*force*/ pass == 1, why, &slot)) {
                    break;
                }
                n_more = need_more();
                if (n_more == 0) {
                    return true;
                }
            }
        }

        // rung 1b: a generation that yielded its seat and waits resident gives its cells up with a copy, as it
        // does for the batch ladder (pool_make_room). Under --parallel-max 1 nothing is seated when a turn
        // comes back, so without this rung the ladder fell straight to "it will be prefilled" (2026-10-07)
        while (n_more > 0 && pool_offload_waiting()) {
            SRV_WRN("[pool] %s: offloaded a waiting resident generation for it (%zu more cells were needed)\n", why, n_more);
            SRV_DBG("%s", "__TEST_TAG_POOL_OFFLOAD_WAITING_FOR_ROOM__\n");
            n_more = need_more();
            if (n_more == 0) {
                return true;
            }
        }

        // rung 2b [park]: a prefill in progress gives its cells up with a copy. Immediate - the cells are
        // freed now, or nothing is touched and the policy-gated suspend decides
        while (n_more > 0 && pool_park_prefill_for_room(n_more, &slot, &slot, why)) {
            n_more = need_more();
            if (n_more == 0) {
                return true;
            }
        }

        while (pool_suspend_for_room(n_more, slot, why)) {
            n_more = need_more();
            if (n_more == 0) {
                return true;
            }
        }

        SRV_WRN("[pool] %s: %zu tokens do not fit and the pool cannot grow (%u cells, %zu held, %zu free); the restore waits\n",
                why, n_tokens, pool_size(), pool_cells_held(), pool_cells_free());
        return false;
    }

    // [pool-restore-wait] the flag's hard ceiling: a wait the client will not stay for only defers the
    // fallback prefill, and every resend of it is a fresh chance to defer it again
    static constexpr int64_t pool_restore_wait_max_ms = 15000;

    // [restore-wait] free cells when the loop last looked, so a growth retries the launches waiting for cells
    size_t restore_wait_free_seen = 0;

    // [restore-wait] what an admitted restore keeps free past its record and tail: a decode margin, at most an
    // eighth of the pool, so a small pool is not asked for more than it has
    size_t restore_margin() const {
        return std::min<size_t>(2048, std::max<size_t>(16, pool_size() / 8)) + 1 + slots.size();
    }

    // [pool-restore] a cached conversation coming back into `slot` for a prompt `tokens_new`: room for the entry
    // find() would pick. A static pool (--pool-static) skips the grow rung on its own and still evicts and
    // suspends for it; without --kv-unified the server does not know who holds what, and the restore is
    // attempted as before
    bool pool_room_for_restore(server_slot & slot, const server_tokens & tokens_new, int64_t * wait_deadline_ms,
                               int64_t * wait_started_ms) {
        if (!params_base.kv_unified || !prompt_cache) {
            return true;
        }

        const server_prompt_cache_state * cand = prompt_cache->find(slot.prompt, tokens_new, slot.prompt.lora);
        if (cand == nullptr) {
            return true;
        }

        const size_t n_tokens = cand->prompt.tokens.size();
        // taken now: the ladder below evicts entries and the one it prices can be one of them
        const size_t entry_bytes = cand->spill_bytes;

        // honest read size and source, re-found whenever asked: the ladder evicts entries. spill_bytes alone
        // misses a grouped record's rows and is 0 for a RAM-tier entry
        const auto read_now = [&]() -> size_t {
            const server_prompt_cache_state * cur = prompt_cache->find(slot.prompt, tokens_new, slot.prompt.lora);
            return cur != nullptr ? prompt_cache->bytes_to_restore(*cur) : entry_bytes;
        };
        const auto read_src = [&]() -> const char * {
            const server_prompt_cache_state * cur = prompt_cache->find(slot.prompt, tokens_new, slot.prompt.lora);
            return cur != nullptr && !cur->spilled() ? "from the RAM tier" : "from the disk tier";
        };

        // [pool-restore-wait] a restore that lands after its wait says so, as its timeout does below: the
        // two lines are how rescued restores are counted against timed-out ones
        const auto wait_landed = [&]() {
            if (wait_deadline_ms != nullptr && *wait_deadline_ms != 0) {
                const int64_t waited = wait_started_ms != nullptr && *wait_started_ms != 0
                    ? ggml_time_ms() - *wait_started_ms : 0;
                SRV_WRN("[pool] restore after waiting %lld ms: %zu tokens, reading %.3f MiB %s\n",
                        (long long) waited, n_tokens, read_now() / (1024.0 * 1024.0), read_src());
                SRV_DBG("%s", "__TEST_TAG_POOL_RESTORE_WAIT_LANDED__\n");
                *wait_deadline_ms = 0;
                if (wait_started_ms != nullptr) {
                    *wait_started_ms = 0;
                }
            }
        };

        // a restore costs what a prefill of the same tokens costs: one cell per position, plus the next token of
        // every sequence. A recurrent model's non-row state is one row per sequence, not one per position, so the
        // second cell per token it was once priced as refused conversations the pool had room for
        // found again on every step: an eviction on the way saves a state into the cache and can change the pick
        auto need_more = [&]() -> size_t {
            const server_prompt_cache_state * cur = prompt_cache->find(slot.prompt, tokens_new, slot.prompt.lora);
            if (cur == nullptr) {
                return 0;
            }
            // [restore-wait] admitted only with room for the whole request: the record, the new tail and a decode margin,
            // so a seat that took the restore does not sit on it waiting for the next cells
            const size_t tail = tokens_new.size() > cur->prompt.tokens.size() ? tokens_new.size() - cur->prompt.tokens.size() : 0;
            const size_t need = cur->prompt.tokens.size() + tail + restore_margin();
            const size_t have = pool_cells_free() + (slot.bound() ? (size_t) slot.prompt.n_tokens() : 0);
            return need > have ? need - have : 0;
        };

        // [restore-wait] a static pool smaller than what the admission asks for never admits it: waiting is a hang
        const auto never_fits = [&]() -> bool {
            const server_prompt_cache_state * cur = prompt_cache->find(slot.prompt, tokens_new, slot.prompt.lora);
            if (cur == nullptr || pool_elastic()) {
                return false;
            }
            const size_t tail = tokens_new.size() > cur->prompt.tokens.size() ? tokens_new.size() - cur->prompt.tokens.size() : 0;
            return cur->prompt.tokens.size() + tail + restore_margin() > (size_t) pool_size();
        };

        if (!pool_room_for(slot, need_more, n_tokens, "a cached conversation coming back")) {
            // [pool-restore-evict] the same routine the prefill of this very request rides: its chunks go in
            // through pool_admit -> pool_make_room, which - when the grow fails and eviction runs out - parks a
            // prefill and suspends the largest running generation as its last resort. Asked for, the restore
            // drives that routine for itself until the record fits or nothing can move, so a restore never
            // loses to the prefill it replaces: the cells the refusal protected were taken a moment later
            // anyway, by the same rungs, with the record dropped in between. The wait below stays the last
            // rung. Off by default (--pool-restore-evict): this is the ladder, not the fallback, and a deploy
            // opts into a restore that can move a running generation for its cells.
            if (params_base.pool_restore_evict) {
                size_t n_more;
                while ((n_more = need_more()) > 0 &&
                       pool_make_room(n_more, &slot, "a cached conversation coming back", &slot)) {
                    SRV_DBG("%s", "__TEST_TAG_POOL_RESTORE_EVICT__\n");
                }
                if (need_more() == 0) {
                    SRV_WRN("[pool] restore took the cells its own prefill would have taken: %zu tokens, "
                            "reading %.3f MiB %s\n", n_tokens, read_now() / (1024.0 * 1024.0), read_src());
                    wait_landed();
                    return true;
                }
            }
            // [pool-restore-wait] the prefill this refusal replaces gets the same cells through the batch ladder,
            // and waits for them there. Asked for, the restore waits too: the launch is deferred and retried
            // when the bound passes - bounded by the prefill it replaces, since reading the record beats
            // computing the tokens again, so a longer wait is pointless - capped by --pool-restore-wait-ms
            // and by pool_restore_wait_max_ms. Non-zero on return means "defer and retry by then"; zero means
            // prefill now
            // [restore-wait] a saved state is never discarded for a prefill while it can still come back: the wait is
            // the flag's time cap alone (an escape hatch), every resend waits again, and a fallthrough is logged
            const int64_t cap_ms = params_base.pool_restore_wait_ms;
            if (cap_ms > 0 && wait_deadline_ms != nullptr && never_fits()) {
                SRV_WRN("[pool] restore of %zu tokens can never be admitted in a %u-cell pool: prefilling now\n",
                        n_tokens, pool_size());
                SRV_DBG("%s", "__TEST_TAG_POOL_RESTORE_NEVER_FITS__\n");
                *wait_deadline_ms = 0;
                if (wait_started_ms != nullptr) {
                    *wait_started_ms = 0;
                }
            } else if (cap_ms > 0 && wait_deadline_ms != nullptr) {
                const int64_t now_ms = ggml_time_ms();
                if (*wait_deadline_ms == 0) {
                    // [pool-restore-wait] the budget belongs to the CONVERSATION, not the task: a resend is a
                    // new task, and a per-task budget would arm a fresh wait every time, so the prefill the
                    // wait exists for would never run
                    const server_prompt_cache_state * live = prompt_cache->find(slot.prompt, tokens_new, slot.prompt.lora);
                    if (false && live != nullptr && live->restore_wait_spent) {
                        SRV_WRN("[pool] restore wait budget already spent for this conversation: prefilling now (%zu tokens, reading %.3f MiB %s)\n",
                                n_tokens, read_now() / (1024.0 * 1024.0), read_src());
                        SRV_DBG("%s", "__TEST_TAG_POOL_RESTORE_NO_WAIT__\n");
                    } else {
                        const double tps = metrics.prompt.time > 0
                            ? (double) metrics.prompt.count / metrics.prompt.time * 1e6
                            : 0.0;
                        const int64_t est_ms   = tps > 0.0 ? (int64_t) (n_tokens / tps * 1000.0) : cap_ms;
                        (void) est_ms;
                        const int64_t bound_ms = cap_ms;
                        if (bound_ms > 0) {
                            if (live != nullptr) {
                                live->restore_wait_spent = true;
                            }
                            *wait_deadline_ms = now_ms + bound_ms;
                            if (wait_started_ms != nullptr) {
                                *wait_started_ms = now_ms;
                            }
                            if (tps > 0.0) {
                                SRV_WRN("[pool] restore waiting for pool cells: %zu tokens, reading %.3f MiB %s; deferring the launch for up to %lld ms instead of prefilling at %.1f t/s (~%.1f s)\n",
                                        n_tokens, read_now() / (1024.0 * 1024.0), read_src(),
                                        (long long) bound_ms, tps, n_tokens / tps);
                            } else {
                                SRV_WRN("[pool] restore waiting for pool cells: %zu tokens, reading %.3f MiB %s; deferring the launch for up to %lld ms with no prefill rate measured yet\n",
                                        n_tokens, read_now() / (1024.0 * 1024.0), read_src(), (long long) bound_ms);
                            }
                            SRV_DBG("%s", "__TEST_TAG_POOL_RESTORE_WAIT__\n");
                            n_restore_waits++;
                            return false;
                        }
                    }
                } else if (now_ms < *wait_deadline_ms) {
                    SRV_DBG("[pool] restore still waiting for pool cells, %lld ms left\n",
                            (long long) (*wait_deadline_ms - now_ms));
                    return false;
                } else {
                    // the bound passed: the wait is over and the prefill starts now
                    const int64_t waited = wait_started_ms != nullptr && *wait_started_ms != 0
                        ? now_ms - *wait_started_ms : 0;
                    n_restore_timeouts++;
                    SRV_WRN("[pool] restore wait timed out after %lld ms: prefilling %zu tokens now\n",
                            (long long) waited, n_tokens);
                    SRV_DBG("%s", "__TEST_TAG_POOL_RESTORE_WAIT_TIMEOUT__\n");
                    *wait_deadline_ms = 0;
                    if (wait_started_ms != nullptr) {
                        *wait_started_ms = 0;
                    }
                }
            }
            // the two ways these rows come back, in the units each is measured in - but the refusal is a room
            // verdict first: how short, at what wall, with what rungs left
            const double tps = metrics.prompt.time > 0
                ? (double) metrics.prompt.count / metrics.prompt.time * 1e6
                : 0.0;

            const size_t n_short = need_more();
            std::string  rungs   = "grow refused";
            if (params_base.seq_max_headroom_mib > 0) {
                rungs += string_format(" (%d MiB --seq-max-headroom held back)", params_base.seq_max_headroom_mib);
            }
            rungs += ", nothing left to evict";
            if (params_base.pool_admit_policy == 0) {
                rungs += ", runners kept by --pool-admit wait";
            }
            if (!params_base.pool_restore_evict) {
                rungs += ", --pool-restore-evict off";
            }

            if (tps > 0.0) {
                SRV_WRN("[pool] restore refused: %zu cells short of the pool's wall (%u cells, %zu held, %zu free); ladder: %s; reading %.3f MiB %s vs prefilling %zu tokens at %.1f t/s (~%.1f s); the entry is kept\n",
                        n_short, pool_size(), pool_cells_held(), pool_cells_free(), rungs.c_str(),
                        read_now() / (1024.0 * 1024.0), read_src(), n_tokens, tps, n_tokens / tps);
            } else {
                SRV_WRN("[pool] restore refused: %zu cells short of the pool's wall (%u cells, %zu held, %zu free); ladder: %s; reading %.3f MiB %s vs prefilling %zu tokens with no rate measured yet; the entry is kept\n",
                        n_short, pool_size(), pool_cells_held(), pool_cells_free(), rungs.c_str(),
                        read_now() / (1024.0 * 1024.0), read_src(), n_tokens);
            }
            return false;
        }

        wait_landed();
        return true;
    }

    // [pool-restore] the same ladder for a state whose size is known up front: a slot file (SLOT_RESTORE)
    bool pool_room_for_tokens(server_slot & slot, size_t n_tokens, const char * why) {
        if (!params_base.kv_unified) {
            return true;
        }

        auto need_more = [&]() -> size_t {
            const size_t need = n_tokens + 1 + slots.size();
            const size_t have = pool_cells_free() + (slot.bound() ? (size_t) slot.prompt.n_tokens() : 0);
            return need > have ? need - have : 0;
        };

        return pool_room_for(slot, need_more, n_tokens, why);
    }

    server_slot * get_slot_by_cmpl_id(const std::string & cmpl_id) {
        if (cmpl_id.empty()) {
            return nullptr;
        }

        for (server_slot & slot : slots) {
            if (slot.is_processing() && slot.task && slot.task->params.oaicompat_cmpl_id == cmpl_id) {
                return &slot;
            }
        }

        return nullptr;
    }

    // the tasks that can give or take the start of a prompt
    static bool can_share_task(const server_task & task) {
        return (task.type == SERVER_TASK_TYPE_COMPLETION || task.type == SERVER_TASK_TYPE_INFILL)
            && !task.is_parent()
            && !task.is_child()
            && !task.is_stateless()
            && task.params.cache_prompt
            && task.n_tokens_shared == 0;
    }

    // a busy slot that the task can copy the start of its prompt from, call after the prompt cache update
    server_slot_donor find_donor(const server_slot & slot, const server_task & task) {
        if (!can_share_prompt || !can_share_task(task)) {
            return {};
        }

        // the state is only valid for the same adapters, see launch_slot_with_task()
        const auto task_loras = get_task_lora(task);
        if (lora_all_alora(task_loras)) {
            return {};
        }

        auto infos = get_slot_infos();
        for (size_t i = 0; i < infos.size(); i++) {
            const server_slot & other = slots[i];
            infos[i].can_donate = other.is_processing()
                && other.task->type == task.type
                && can_share_task(*other.task)
                && are_lora_equal(other.lora, task_loras);

            const bool is_started = other.state != SLOT_STATE_IDLE && other.state != SLOT_STATE_WAIT_OTHER && other.state != SLOT_STATE_STARTED;
            infos[i].n_task_done = is_started ? other.prompt.n_tokens() : -1;
        }

        // the cached tokens are kept only if the adapters do not change
        const int32_t n_have = are_lora_equal(slot.lora, task_loras) ? slot.prompt.get_shareable_prefix(task.tokens, share_prompt_exact) : 0;

        return slot_sched.select_donor(infos, task, slot.id, n_have);
    }

    // start the slots that wait for a donor, with the start of the prompt copied from it if possible
    // call only when no token is pending in the batch: the copy takes the cells that exist now
    void start_waiting_slots() {
        for (auto & slot : slots) {
            slot.n_tokens_split = -1;
        }

        for (auto & slot : slots) {
            if (slot.state != SLOT_STATE_WAIT_OTHER || slot.id_slot_donor == -1) {
                continue;
            }

            server_slot & donor = *get_slot_by_id(slot.id_slot_donor);

            const bool same_task = donor.is_processing() && donor.task->id == slot.id_task_donor;
            const bool is_pending = same_task &&
                (donor.state == SLOT_STATE_WAIT_OTHER || donor.state == SLOT_STATE_STARTED || donor.state == SLOT_STATE_PROCESSING_PROMPT);

            const int32_t n_donor = same_task && are_lora_equal(donor.lora, slot.lora)
                ? donor.prompt.get_shareable_prefix(slot.task->tokens, share_prompt_exact) : 0;

            const bool past_split = donor.state == SLOT_STATE_PROCESSING_PROMPT && donor.prompt.n_tokens() > slot.n_tokens_donor;
            if (is_pending && n_donor < slot.n_tokens_donor && !past_split) {
                // the nearest split first, the donor goes on to the next one after the copy
                if (share_prompt_exact && (donor.n_tokens_split == -1 || donor.n_tokens_split > slot.n_tokens_donor)) {
                    donor.n_tokens_split = slot.n_tokens_donor;
                }
                continue;
            }

            const int32_t n_have = slot.prompt.get_shareable_prefix(slot.task->tokens, share_prompt_exact);

            if (n_donor > n_have) {
                SLT_INF(slot, "copying the first %d tokens of the prompt from slot %d (n_have = %d, n_wait = %d)\n", n_donor, donor.id, n_have, slot.n_tokens_donor);
                SLT_DBG(slot, "%s", "__TEST_TAG_SHARE_PROMPT__\n");

                donor.copy_prefix_to(slot, n_donor, share_prompt_exact);
            } else {
                SLT_WRN(slot, "nothing to copy from slot %d (n_donor = %d, n_have = %d, n_wait = %d)\n", donor.id, n_donor, n_have, slot.n_tokens_donor);
            }

            slot.id_slot_donor  = -1;
            slot.id_task_donor  = -1;
            slot.n_tokens_donor = 0;

            slot.state = SLOT_STATE_STARTED;
        }
    }

    // save idle sequences (except the one on id_slot_keep) to the prompt cache; with a unified KV cache, also
    // drop their cells. With a unified cache this is the eager pressure valve: nothing stays resident past a
    // launch (T2.5 makes it lazy); --no-cache-idle-slots keeps residents until an id or the pool is needed.
    // for_cells: the pool needs the cells now, so a conversation mid-walk is evicted like the rest; the eager
    // valve leaves it for the walk to finish, see seq_walk_pending()
    void cache_idle_slots(int32_t id_slot_keep = -1, bool for_cells = false) {
        if (!params_base.cache_idle_slots) {
            return;
        }

        for (auto * s : seq_evictable()) {
            if (s->slot != nullptr && s->slot->id == id_slot_keep) {
                continue;
            }

            // evicting it now would walk what is left in one call on the server thread, at the launch of the
            // next request; its cells are worth less than that until the pool needs them
            if (!for_cells && seq_walk_pending(*s)) {
                SRV_INF("sequence %d keeps its cells: its walk has %d window(s) left\n", s->seq_id,
                        seq_windows_left(*s));
                continue;
            }

            const auto & prompt = seq_prompt(*s);

            SRV_TRC("saving idle sequence %d to prompt cache\n", s->seq_id);

            const bool saved = prompt_state_save(*prompt_cache, ctx_tgt, ctx_dft, s->seq_id, prompt,
                                                 seq_wt_written(*s), seq_wt_groups(*s), seq_wt_draft_groups(*s),
                                                 /*must_save*/ false, prompt_cache->ckpt_tokens);
            if (saved) {
                SRV_DBG("%s", "__TEST_TAG_CACHE_IDLE_SLOT__\n");
                prompt_cache->update();
            }

            if (params_base.kv_unified) {
                // [TAG_IDLE_SLOT_CLEAR] only discard the context once it is safely stored. prompt_state_save()
                // returns false when the state exceeds the cache size limit; clearing anyway threw away a
                // conversation that was never cached, and the skip is only logged inside the cache. an empty
                // sequence also returns false and has nothing to keep or clear
                if (saved) {
                    seq_erase(*s);
                } else if (prompt.tokens.size() > 0) {
                    SRV_WRN("sequence %d: state exceeds the prompt cache limit - keeping its context instead of clearing it\n", s->seq_id);
                    s->pieces_owed = s->pieces_owed || seq_drain_possible(*s);
                }
            }
        }
    }

    // what selecting a seat decided about the prompt cache, so that the work itself can wait until the
    // caller has committed to launching on that seat - see launch_prompt_cache()
    struct slot_cache_io {
        bool  update_cache = false;   // the seat is about to lose context worth keeping
        float f_keep_sel   = -1.0f;   // carried out only so the decision can be logged
        float f_sim_sel    = -1.0f;
    };

    // [admission] what serving this deferred task costs, from where its conversation's state lives. The queue
    // asks this when a seat frees up, not when the task was queued: a rank stamped at defer time is stale by
    // the time it matters. -1 means "this server is not ranking": the queue then keeps arrival order, exactly
    // as before hints and this option existed. Ranking is on for a task that carried a hint, or for everyone
    // with --slot-defer-rank - off by default, because it changes when requests are served.
    // The rank is the depth THIS conversation would resume from, as a fraction of its own prompt: a shared
    // 20k system prompt makes every conversation a prefix match of every other, and that is not what is
    // being priced.
    int admission_rank(const server_task & task) {
        if (!params_base.slot_defer_rank && !task.has_hint) {
            return -1;
        }
        // only a completion is in the prompt cache and only its cells are a sequence's
        if (task.type != SERVER_TASK_TYPE_COMPLETION || task.tokens.empty()) {
            return 3;
        }

        const int n = (int) task.tokens.size();
        int best_depth = 0;
        int best_tier  = 3;   // 0 vram, 1 ram, 2 disk/peer, 3 nothing

        auto offer = [&](int depth, int tier) {
            if (depth > best_depth) {
                best_depth = depth;
                best_tier  = tier;
            }
        };

        // a resident sequence: the cells are here, so its restorable depth is the prefix it holds (and, on a
        // recurrent model, the deepest checkpoint below it). A sequence being installed holds cells that are not a
        // conversation yet, so it prices nothing ([restore-slice])
        for (const auto & s : seqs) {
            if (s.offloaded() || s.mid_flight() || seq_running(s) || seq_installing(s)) {
                continue;
            }
            const auto & p = seq_prompt(s).tokens;
            if (p.empty()) {
                continue;
            }
            const int lcp = (int) p.get_common_prefix(task.tokens);
            if (lcp == 0) {
                continue;
            }
            int depth = std::min(lcp, (int) p.size());
            if (ctx_tgt_has_recurrent_state && lcp < (int) p.size()) {
                depth = 0;
                for (const auto & ck : seq_prompt(s).checkpoints) {
                    if ((int) ck->n_tokens <= lcp && (int) ck->n_tokens > depth) {
                        depth = (int) ck->n_tokens;
                    }
                }
            }
            offer(depth, 0);
        }

        // the prompt cache's entries, by the depth a restore would actually resume from - the same question a
        // launch asks, asked quietly: this runs on every seat handover and must not log per entry
        if (prompt_cache) {
            for (const auto & st : prompt_cache->states) {
                const int lcp = (int) st.prompt.tokens.get_common_prefix(task.tokens);
                if (lcp == 0) {
                    continue;
                }
                offer(prompt_cache->restorable_depth(st, lcp), st.spilled() ? 2 : 1);
            }
        }

        // half the prompt is the floor: a state that would resume from less costs more to bring back than the
        // prefill it saves, and this is a preference, not a promise
        if (best_depth < n / 2) {
            return 3;
        }
        return best_tier;
    }

    server_slot * get_available_slot(const server_task & task, slot_cache_io * io = nullptr) {
        server_slot     * ret   = nullptr;
        server_sequence * match = nullptr;

        bool update_cache = false;

        // carried out of the LCP block purely so the decision can be logged below
        float f_keep_sel = -1.0f;
        float f_sim_sel  = -1.0f;

        // if a specific slot is requested, use it (still goes through cache update logic below)
        if (task.id_slot != -1) {
            ret = get_slot_by_id(task.id_slot);
            if (ret) {
                SLT_INF(*ret, "selected slot by id (%d)\n", task.id_slot);
                if (ret->is_processing()) {
                    return ret; // the caller defers the task; nothing below may touch a running seat
                }
            }
        }

        // find the sequence that has at least n% prompt similarity: any finished one nobody is decoding, seated
        // or not - never a yielded generation, whose prompt is a task in progress. A requested slot pins the
        // conversation to that seat (slot save/restore relies on it), so another seat's sequence does not
        // qualify then; one that has no seat does, it was pushed off some seat and is nobody's.
        if (params_base.slot_prompt_similarity != 0.0f) {
            float f_sim_best = 0;
            float f_sim_pack = 0;
            server_sequence * match_pack = nullptr;

            for (auto & s : seqs) {
                if (s.offloaded() || s.mid_flight() || seq_running(s) || seq_installing(s)) {
                    continue;
                }
                if (task.id_slot != -1 && s.slot != nullptr && s.slot != ret) {
                    continue;
                }

                const auto & tokens = seq_prompt(s).tokens;

                if (tokens.empty()) {
                    continue;
                }

                // fraction of the Longest Common Prefix length with respect to the input prompt length
                const size_t lcp_len = tokens.get_common_prefix(task.tokens);
                const float f_sim_cur = float(lcp_len) / task.tokens.size();

                SRV_TRC(" - sequence %d: checking sim = %.3f (%zu/%zu) > %.3f\n", s.seq_id, f_sim_cur, lcp_len, task.tokens.size(), params_base.slot_prompt_similarity);

                if (f_sim_cur > f_sim_best && f_sim_cur > params_base.slot_prompt_similarity) {
                    f_sim_best = f_sim_cur;

                    match = &s;
                }

                // [seq-pack] the best match among the ids that keep the running set consecutive
                if (params_base.seq_pack && f_sim_cur > f_sim_pack && f_sim_cur > params_base.slot_prompt_similarity &&
                        seq_id_packs(s.seq_id)) {
                    f_sim_pack = f_sim_cur;
                    match_pack = &s;
                }
            }

            // [seq-pack] a match that keeps nearly as much is worth more than one that splits the round in two:
            // a weak match (a shared system prompt) throws most of its sequence away either way
            if (match != nullptr && match_pack != nullptr && match_pack != match &&
                    f_sim_pack * task.tokens.size() + 256.0f >= f_sim_best * task.tokens.size()) {
                match      = match_pack;
                f_sim_best = f_sim_pack;
            }

            // [seq-relocate] a resident match on an id that splits the running set goes through the prompt cache, and
            // the load lands on a free id that keeps the set consecutive: one copy out and back, instead of a second
            // ubatch every round of its generation
            if (match != nullptr && params_base.seq_relocate && prompt_cache && task.id_slot == -1 &&
                    !seq_id_packs(match->seq_id)) {
                llama_seq_id to = -1;
                for (uint32_t c = 0; c < seq_ceiling(); ++c) {
                    if ((llama_seq_id) c != seq_id_reserved && seq_by_id(c) == nullptr && seq_id_packs(c)) {
                        to = c;
                        break;
                    }
                }
                // no free id packs: a finished conversation on one that does goes to the prompt cache first
                if (to < 0) {
                    for (auto * s : seq_evictable()) {
                        if (s != match && s->seq_id != seq_id_reserved && seq_id_packs(s->seq_id)) {
                            const llama_seq_id id = s->seq_id;
                            if (seq_evict(*s, /*force*/ false, "[seq-relocate] to free an id that keeps the running ids consecutive")) {
                                to = id;
                            }
                            break;
                        }
                    }
                }
                if (to >= 0) {
                    const llama_seq_id from = match->seq_id;
                    if (seq_evict(*match, /*force*/ false, "[seq-relocate] to keep the running ids consecutive")) {
                        SRV_INF("[seq-relocate] sequence %d splits the running ids: through the prompt cache to id %d\n",
                                from, to);
                        match = nullptr;
                    }
                }
            }

            if (match != nullptr) {
                const float f_keep = (f_sim_best*task.tokens.size()) / seq_prompt(*match).tokens.size();

                SRV_INF("selected sequence %d by LCP similarity, f_sim_best = %.3f (> %.3f thold), f_keep = %.3f, %s\n",
                        match->seq_id, f_sim_best, params_base.slot_prompt_similarity, f_keep,
                        match->slot != nullptr ? "on its seat" : "resident without a seat");

                f_keep_sel = f_keep;
                f_sim_sel  = f_sim_best;

                // save whenever ANYTHING is lost. everything in the sequence past the
                // common prefix is destroyed further down by keep_first()/seq_rm(),
                // so f_keep is the fraction PRESERVED - not evidence that this is
                // the same conversation continuing.
                //
                // with a large shared system prompt that distinction matters: two
                // unrelated conversations sharing a 6.5k preamble score f_keep > 0.9
                // while the entire distinguishing tail is thrown away. at 0.5f every
                // conversation shorter than ~13k tokens looked like a continuation
                // of every other one.
                //
                // f_keep == 1.0 is the genuine continuation: the sequence is a strict
                // prefix of the incoming prompt, nothing is lost, nothing to save.
                if (f_keep < 1.0f) {
                    update_cache = true;
                }

                // a seated match is used from its own seat
                if (match->slot != nullptr) {
                    ret = match->slot;
                }
            }
        }

        // find the slot that has been least recently used
        if (ret == nullptr) {
            int64_t t_last = -1;

            for (server_slot & slot : slots) {
                // skip the slot if it is not available
                if (slot.is_processing()) {
                    continue;
                }

                // [restore-slice] a seat whose sequence is being filled from a record is not available either: it
                // belongs to the task that asked for the restore, and handing it to anybody else would either lose
                // the install or leave a half-installed conversation sitting on it
                if (slot.installing_restore) {
                    continue;
                }

                // select the current slot if the criteria match
                if (!ret || slot.t_last_used <= t_last) {
                    t_last = slot.t_last_used;
                    ret = &slot;
                }
            }

            if (ret != nullptr) {
                SLT_INF(*ret, "selected slot by LRU, t_last = %" PRId64 "\n", t_last);
            }
        }

        // [seats] every seat is busy. A pinned request waits for its seat. Anyone else gets a new one if the pool
        // has room for their sequence: a resident match needs no id (it holds one already - "resident without a
        // seat" is exactly what a seat is for); a new conversation asks for an id without displacing anything
        // mid-flight - a yielded generation is only offloaded for a newcomer by a seat that has freed up.
        bool bound_here = false;
        if (ret == nullptr && task.id_slot == -1 && slots.size() < seat_cap()) {
            if (match != nullptr) {
                ret = seat_add("a resident conversation with a new turn");
            } else {
                pool_admit(task.n_tokens(), "a new conversation");
                const llama_seq_id id = seq_id_acquire(/*allow_offload*/ false, "a new conversation");
                if (id >= 0) {
                    ret = seat_add("a new conversation");
                    if (ret != nullptr) {
                        ret->seat_acquire(seq_create(id));
                        bound_here = true;
                    }
                    // else: the id stays free, nothing holds it; the task is deferred like any other
                }
            }
        }

        if (ret == nullptr) {
            return nullptr;
        }

        if (match != nullptr) {
            if (match->slot != ret) {
                if (ret->bound()) {
                    ret->seat_release();
                }
                ret->seat_acquire(*match);
                SLT_INF(*ret, "re-seated resident sequence %d (%d tokens, zero copy)\n", ret->seq_id, ret->prompt.n_tokens());
            }
        } else if (!bound_here && seq_new_for(*ret, "new conversation") == nullptr) {
            SLT_ERR(*ret, "%s", "no sequence id could be acquired for the task\n");
            return nullptr;
        }

        // [seq-pack-all] whatever path seated the task (an LRU seat, a re-seat, a weak match), an id that splits the
        // running ones moves before the task starts: its sequence goes through the prompt cache to a free id beside
        // them, or the task takes a fresh id there. The rest of a split costs a second ubatch every round
        if (params_base.seq_pack_all && task.id_slot == -1 && ret->bound() && !seq_id_packs(ret->seq_id)) {
            llama_seq_id to = -1;
            for (uint32_t c = 0; c < seq_ceiling(); ++c) {
                if ((llama_seq_id) c != seq_id_reserved && seq_by_id(c) == nullptr && seq_id_packs(c)) {
                    to = c;
                    break;
                }
            }
            if (to < 0) {
                for (auto * e : seq_evictable()) {
                    if (e->slot != ret && e->seq_id != seq_id_reserved && seq_id_packs(e->seq_id)) {
                        const llama_seq_id id = e->seq_id;
                        if (seq_evict(*e, /*force*/ false, "[seq-pack-all] to free an id beside the running ones")) {
                            to = id;
                        }
                        break;
                    }
                }
            }
            server_sequence * cur = seq_by_id(ret->seq_id);
            if (to >= 0 && cur != nullptr && !seq_running(*cur) && !cur->offloaded() && !cur->mid_flight() && !seq_installing(*cur)) {
                const llama_seq_id from = cur->seq_id;
                const bool had_tokens = !seq_prompt(*cur).tokens.empty();
                if (!had_tokens || seq_evict(*cur, /*force*/ false, "[seq-pack-all] its id splits the running ones")) {
                    if (ret->bound()) {
                        ret->seat_release();
                    }
                    if (seq_new_for(*ret, "[seq-pack-all] an id beside the running ones") != nullptr) {
                        SLT_INF(*ret, "[seq-pack-all] sequence %d split the running ids: the task runs on id %d%s\n",
                                from, ret->seq_id, had_tokens ? " (its state went through the prompt cache)" : "");
                        update_cache = false;
                    } else {
                        SLT_ERR(*ret, "%s", "[seq-pack-all] no id after the move\n");
                        return nullptr;
                    }
                }
            }
        }

        if (ret && io) {
            io->update_cache = update_cache;
            io->f_keep_sel   = f_keep_sel;
            io->f_sim_sel    = f_sim_sel;
        }

        return ret;
    }

    // [respell] the prompt of a returning conversation, spelled the way the sequence it is about to reuse already
    // holds it. A reply's tokens are the model's own split of the text, and a client that re-sends that text gets a
    // slightly different one, so the prompt diverges inside the reply and every per-turn record stays a branch
    // nobody reads. Runs once, before the cache is consulted, so the restore and the write both see the longer
    // prefix. Returns the tokens it took from the cached spelling (0 = the prompt is left exactly as it arrived)
    int respell_prompt(server_slot & slot, server_task & task) {
        if (!params_base.cache_respell || prompt_cache == nullptr || task.type != SERVER_TASK_TYPE_COMPLETION ||
            task.prompt_ids || task.is_parent() || task.is_child() || !task.params.cache_prompt ||
            task.tokens.empty() || task.tokens.has_media()) {
            return 0;
        }

        // the seat's own sequence first - a conversation that comes back to its seat reuses it directly - and then
        // the record the cache would hand a fresh seat. Each attempt only lengthens the prefix
        int taken = 0;
        size_t best = 0;

        const auto take = [&](const server_tokens & cached) {
            if (taken > 0 && cached.get_common_prefix(task.tokens) <= best) {
                return; // shorter than what this prompt already holds: nothing to gain, and a walk to pay for
            }

            auto r = task.tokens.respell(ctx_tgt, cached, params_base.cache_respell_control);

            // the extra tokens are the cached spelling's, not the client's: they may not push the prompt past what
            // this seat can hold. Nothing is taken from n_predict to make room
            if (r.cached_taken == 0 || r.tokens.size() >= (size_t) slot.n_ctx) {
                return;
            }

            taken += r.cached_taken;
            best   = std::max(best, (size_t) r.lcp + (size_t) r.cached_taken);

            SLT_INF(slot, "respelled %d token(s) of the cached sequence: shared prefix %d, took %d cached token(s), "
                    "%+d token(s) overall\n", r.old_taken, r.lcp, r.cached_taken, r.added);

            // every index the prefill reads off these spans (a user turn's start, the preamble's end) has to keep
            // pointing at the same text: below the divergence nothing moved, and past the cached run everything
            // moved by the tokens it took and gave back
            const std::vector<int32_t> lead_ends = task.params.message_spans.lead_ends;
            const auto shift = [&](int64_t i) -> int64_t {
                if (i < 0 || i <= r.lcp) {
                    return i;
                }
                const int64_t old_end = r.lcp + r.old_taken;
                if (i < old_end) {
                    return r.lcp;
                }
                return i - r.old_taken + r.cached_taken;
            };

            for (auto & span : task.params.message_spans.spans) {
                span.pos = (size_t) shift((int64_t) span.pos);
            }
            task.params.message_spans.preamble_end = (int32_t) shift(task.params.message_spans.preamble_end);
            task.params.message_spans.lead_ends.clear();
            for (const auto at : lead_ends) {
                task.params.message_spans.lead_ends.push_back((int32_t) shift(at));
            }

            const uint64_t salt = task.tokens.salt();
            task.tokens = server_tokens(r.tokens, task.tokens.has_mtmd);
            task.tokens.set_salt(salt);
        };

        take(slot.prompt.tokens);

        if (const auto * st = prompt_cache->best_for(task.tokens, get_task_lora(task))) {
            take(st->prompt.tokens);
        }

        return taken;
    }

    // [restore-slice] the seat an install is filling, for a task that was deferred while it ran. The install owns
    // that seat (its rows went into this sequence), so this task skips the seat hunt entirely. Gives the install up
    // - what it wrote goes back to empty - if the seat is no longer the one it was started on, which the guards on
    // a seat with an install on it are meant to make impossible
    server_slot * resume_install_slot(server_task & task) {
        if (!prompt_cache || task.fetch_key == 0 || (task.fetch_key & server_prompt_cache::install_key_bit) == 0) {
            return nullptr;
        }

        llama_seq_id seq_id = -1;

        if (!prompt_cache->install_job(task.fetch_key, &seq_id)) {
            // the install is gone - dropped as unwanted, rolled back, or ended by a teardown. What it wrote is
            // already rolled back, so the key is stale: clear it and let this task launch from the top
            task.fetch_key = 0;

            return nullptr;
        }

        // the sequence is the install's identity, and the seat is whichever one holds it
        server_sequence * seq  = seq_by_id(seq_id);
        server_slot     * slot = seq != nullptr ? seq->slot : nullptr;

        if (slot == nullptr || !slot->bound() || slot->seq_id != seq_id || slot->is_processing()
                || !seq->installing) {
            SRV_WRN("install %llu: sequence %d is no longer the seat's - giving the restore up, id_task = %d\n",
                    (unsigned long long) task.fetch_key, (int) seq_id, task.id);

            prompt_cache->install_give_up(task.fetch_key);
            task.fetch_key = 0;

            return nullptr;
        }

        return slot;
    }

    // The prompt cache is consulted here and not inside get_available_slot(), because the caller can still
    // defer the task after the seat has been chosen: a parent task whose child completions cannot all be
    // seated is deferred at the scheduling check below. Restoring before that installs the whole
    // conversation into a seat the task then hands back, and every later pass that finds a seat for the
    // parent installs it again - measured on a request with n=6 over a seat cap of 3, which logged
    // "restored 138 tokens as 4 row groups" and was deferred 26 times. The install is not wrong (it
    // starts by emptying the sequence) it is just 0.5 s and a pass over every group, paid again.
    bool launch_prompt_cache(server_slot & slot, server_task & task, const slot_cache_io & io, uint64_t * fetch_key,
            bool * seat_held = nullptr, bool resuming = false) {
        // cache prompts only for completion tasks
        const bool cache_usable = prompt_cache && task.type == SERVER_TASK_TYPE_COMPLETION;
        if (!resuming) {
            slot.tr_restored = 0;
            slot.tr_peer     = false;
        }

        // THESE ARE TWO DIFFERENT QUESTIONS and they had one answer.
        //
        //   do_save: is this slot about to lose context worth keeping?
        //   do_load: is there something in the cache better than what it holds?
        //
        // sharing a flag meant a high f_keep silently skipped the LOOKUP as
        // well as the save, so a conversation could sit in the cache, be a
        // perfect match for the incoming prompt, and never be consulted.
        //
        // consulting is unconditionally safe: load() seeds its comparison with
        // the slot's OWN f_keep/f_sim and only replaces the prompt if some
        // entry strictly beats it on both.
        const bool do_save = cache_usable && io.update_cache;
        // a request that asked for no caching prefills from the top: a restore would be read and then dropped
        const bool do_load = cache_usable && task.params.cache_prompt;

        // [restore-slice] resuming the task whose grouped restore is being installed between decodes. The save, the
        // peer list and the room check were all paid when the install was started, and the record is already chosen
        // and half in the KV; what is left is to ask whether the install is finished - the same question a fetch key
        // answers for a read on the mover thread. prompt_load's post-processing then runs on the result exactly as
        // it would on a restore that completed in one go, so the seat ends in one state either way
        if (resuming) {
            bool not_ready = false;

            if (!slot.prompt_load(*prompt_cache, task.tokens, get_task_lora(task), /*cells_avail*/ 0,
                    slots.size(), &not_ready, fetch_key)) {
                // the install is gone (it was cancelled, or its seat could not be held): what it wrote is already
                // rolled back, and the caller prefills this prompt from the top
                n_install_lost++;
                SLT_WRN(slot, "%s", "[restore-wait] the install was lost: this prompt is prefilled from the top\n");
                slot.prompt_clear();
            }

            prompt_cache->update();

            if (not_ready) {
                if (seat_held != nullptr) {
                    *seat_held = true;
                }

                return false;
            }

            slot.installing_restore = false;

            if (slot.seq != nullptr) {
                slot.seq->installing = false;
            }

            take_over(slot, task);

            return true;
        }

        // the save/load decision is otherwise invisible below INFO: every step of
        // it logs at SRV_TRC (verbosity 4), and when update_cache is false
        // NOTHING is emitted at all - the skip has to be inferred from the
        // absence of a line. That made a regression costing 72% of all prefill
        // indistinguishable from the cache simply not being there.
        if (cache_usable) {
            SLT_INF(slot, "prompt cache: save = %d, load = %d, f_keep = %.3f, f_sim = %.3f, %zu entries / %.1f MiB (%.1f MiB mapped)\n",
                    do_save, do_load, io.f_keep_sel, io.f_sim_sel,
                    prompt_cache->states.size(),
                    prompt_cache->size() / 1048576.0,
                    prompt_cache->mapped() / 1048576.0);
        }

        if (do_save || do_load) {
            SRV_TRC("%s", "updating prompt cache\n");

            const int64_t t_start = ggml_time_us();

            if (do_save) {
                // the cells go to this task only once the conversation that holds them is kept somewhere. A save the
                // tier cannot take now (arena, permit, a record over the stage cap) is "not now": the task waits for
                // its seat while the sequence is written in pieces, and nothing is dropped
                if (!slot.prompt_save(*prompt_cache, /*must_save*/ true) && !prompt_cache->contains(slot.prompt) &&
                        slot.seq != nullptr && !slot.seq->release_free && seq_drain_possible(*slot.seq)) {
                    server_sequence & owed = *slot.seq;
                    if (!owed.release_owed) {
                        owed.release_owed        = true;
                        owed.t_release_moved_ms = ggml_time_ms();
                        n_release_waits++;
                        SLT_INF(slot, "sequence %d holds %d tokens that are not on disk yet: the task waits while they "
                                "are written\n", owed.seq_id, slot.prompt.n_tokens());
                    }
                    return false;
                }
            }

            // the peers are listed before the restore is priced: a record the other replica wrote since this one last looked is longer than anything indexed here, and pricing the stale pick refuses a restore that would have fitted
            if (do_load) {
                prompt_cache->refresh_peers_for(task.tokens, task.cache_owner);
            }

            // the cells are decided before any byte is read: a restore that cannot have them costs the
            // comparison in the log and nothing else, and its entry stays on disk for the next turn instead
            // of being read and then refused by the KV cache
            bool load_now = do_load;
            size_t cells_avail = 0;
            if (load_now) {
                int64_t restore_wait_ms         = task.restore_wait_deadline_ms;
                int64_t restore_wait_started_ms = task.restore_wait_started_ms;
                load_now = pool_room_for_restore(slot, task.tokens, &restore_wait_ms, &restore_wait_started_ms);
                task.restore_wait_deadline_ms = restore_wait_ms;
                task.restore_wait_started_ms  = restore_wait_started_ms;
                if (load_now && params_base.kv_unified) {
                    // [pool] what a retry may install into: the cells free right now plus this seat's own bound cells,
                    // which the install frees before it writes. The room check priced the entry find() picks; the record
                    // that superseded it is deeper, and the retry is allowed whatever the room actually holds
                    cells_avail = pool_cells_free() + (slot.bound() ? (size_t) slot.prompt.n_tokens() : 0);
                }
                if (!load_now && restore_wait_ms != 0) {
                    // [pool-restore-wait] the pool is short: the caller gives the seat back and defers the task,
                    // as it does for a record still being read on the mover thread. The launch is retried when
                    // the bound passes, and restores or prefills then depending on whether the room came
                    return false;
                }
            }

            const auto lora = get_task_lora(task);

            bool not_ready = false;

            if (load_now && !slot.prompt_load(*prompt_cache, task.tokens, lora, cells_avail, slots.size(), &not_ready, fetch_key)) {
                slot.prompt_clear();

                // with a unified KV cache, the restore can fail because idle sequences still hold the cells
                // it needs; the cache entry is kept on failure, so free those and retry once
                if (params_base.kv_unified && params_base.cache_idle_slots) {
                    cache_idle_slots(slot.id, /*for_cells*/ true);

                    SLT_INF(slot, "%s", "retrying prompt restore after clearing idle sequences\n");

                    if (!slot.prompt_load(*prompt_cache, task.tokens, lora, cells_avail, slots.size(), &not_ready, fetch_key)) {
                        slot.prompt_clear();
                    }
                }
            }

            prompt_cache->update();

            SRV_TRC("prompt cache update took %.2f ms\n", (ggml_time_us() - t_start) / 1000.0);

            // [mover] the record is being read off the loop: hand the seat back, take it out of the batch path,
            // and let the fetch's completion put the task back in line
            if (not_ready) {
                if (fetch_key != nullptr && (*fetch_key & server_prompt_cache::install_key_bit) != 0) {
                    // [restore-slice] a grouped restore running on the loop, not a mover read: the seat stays with
                    // this task (the install is filling *its* sequence), the prompt that described what the seat
                    // held before goes with the rows that no longer are it, and the room the pool granted is kept -
                    // the same task asks for it again when the install ends
                    slot.prompt_tokens_clear();

                    slot.installing_restore = true;

                    if (slot.seq != nullptr) {
                        slot.seq->installing = true;
                    }

                    task.restore_wait_deadline_ms = 0;

                    if (seat_held != nullptr) {
                        *seat_held = true;
                    }
                }

                return false;
            }
        }

        take_over(slot, task);

        return true;
    }

    // [shard] X-Cache-Takeover: this box becomes the writer of a conversation it just restored from another box.
    // The seat writes its own rows from here, its reply ends in a record at the tip, and once that record lands
    // the old owner is told to drop its copy - the wear of the move lands once, here
    void take_over(server_slot & slot, const server_task & task) {
        if (!task.cache_takeover || !prompt_cache || slot.prompt.owner.empty()) {
            return;
        }

        slot.takeover_owner  = slot.prompt.owner;
        slot.takeover_record = prompt_cache->loaded_spill_path;
        slot.prompt.owner.clear();
        slot.wt_groups.clear();
        slot.wt_draft_groups.clear();
        slot.wt_n_tokens   = 0;
        slot.wt_n_recorded = 0;

        SLT_INF(slot, "taking over %d tokens from %s (%s)\n", slot.prompt.n_tokens(), slot.takeover_owner.c_str(),
                slot.takeover_record.c_str());
    }

    // the pool has no room for even one token (n_batch == 1, ret == 1). fail ONE slot and let the others retry.
    // returns false if no processing slot has tokens pending in the batch
    bool fail_slot_under_pressure(int32_t off, const std::string & err) {
        // every pending token is unplaceable, so "the one that did not fit" is not defined by position:
        // batch.tokens[off] is just whichever slot was batched first. free the most room instead.
        server_slot * victim = nullptr;
        for (int32_t i = off; i < batch.size(); i++) {
            for (auto & slot : slots) {
                if (slot.seq_id == batch.tokens[i].seq_id && slot.is_processing()) {
                    if (!victim || slot.prompt.n_tokens() > victim->prompt.n_tokens()) {
                        victim = &slot;
                    }
                }
            }
        }

        if (!victim) {
            return false;
        }

        int32_t n_pending = 0;
        for (int32_t i = off; i < batch.size(); i++) {
            if (batch.tokens[i].seq_id == victim->seq_id) {
                n_pending++;
            }
        }

        return fail_slot_under_pressure(*victim, n_pending, off, err);
    }

    // fail `slot` with `err`: its KV up to the pending tokens is spilled to the prompt cache, its pending
    // tokens (n_pending of them, from batch offset `off` on) leave the batch
    bool fail_slot_under_pressure(server_slot & slot, int32_t n_pending, int32_t off, const std::string & err) {
        SLT_ERR(slot, "%s n_tokens = %d, n_pending = %d\n", err.c_str(), slot.prompt.n_tokens(), n_pending);

        send_error(slot, err);

        // the KV holds everything up to the pending tokens. spill that, do not destroy it.
        if (prompt_cache && slot.task->type == SERVER_TASK_TYPE_COMPLETION) {
            const int n_kv = slot.prompt.n_tokens() - n_pending;
            try {
                slot.prompt.tokens.keep_first(n_kv);
                slot.wt_cut(n_kv, prompt_cache->group_tokens);
                slot.prompt.checkpoints.remove_if([&](const auto & ckpt) {
                    return ckpt->n_tokens > n_kv;
                });

                if (slot.prompt_save(*prompt_cache, /*must_save*/ false, /*wait_pieces*/ true)) {
                    prompt_cache->update();
                    SLT_WRN(slot, "spilled %d tokens to the prompt cache\n", n_kv);
                    SLT_DBG(slot, "%s", "__TEST_TAG_POOL_EXHAUSTED_SPILL__\n");
                }
            } catch (const std::exception & e) {
                // keep_first() refuses to cut inside a media chunk
                SLT_WRN(slot, "cannot spill: %s\n", e.what());
            }
        }

        slot.release();
        slot.prompt_clear();
        slot.i_batch = -1;

        if (n_pending > 0) {
            const auto map = batch.remove_from(slot.seq_id, off);

            for (auto & s : slots) {
                if (s.i_batch >= 0) {
                    s.i_batch = map[s.i_batch];
                }
                for (auto & i : s.spec_i_batch) {
                    i = map[i];
                }
            }
        }

        return true;
    }

    std::vector<common_adapter_lora_info> construct_lora_list(const std::map<int, float> & config) const {
        std::vector<common_adapter_lora_info> output = params_base.lora_adapters; // copy
        for (size_t i = 0; i < output.size(); ++i) {
            auto it = config.find(i);
            if (it != config.end()) {
                output[i].scale = it->second;
            } else {
                output[i].scale = 0.0f;
            }
        }
        return output;
    }

    // per-request lora if given, otherwise the global config
    std::vector<common_adapter_lora_info> get_task_lora(const server_task & task) const {
        return task.params.lora.empty() ? params_base.lora_adapters : construct_lora_list(task.params.lora);
    }

    bool launch_slot_with_task(server_slot & slot, server_task && task) {
        // a seat launched outside get_available_slot() (child tasks) may hold no sequence yet
        if (!slot.bound() && seq_new_for(slot, "launch") == nullptr) {
            send_error(task, "no sequence id is available for this request", ERROR_TYPE_SERVER);
            return false;
        }

        auto task_loras = get_task_lora(task);

        // the state can come from the prompt cache, so it is compared with its own lora config, not with the one of the last task
        if (!are_lora_equal(task_loras, slot.prompt.lora)) {
            // if lora has changed, check to see if the cache should be cleared
            if (lora_should_clear_cache(slot.prompt.lora, task_loras)) {
                SLT_TRC(slot, "clearing cache for lora change. %zu loras -> %zu loras\n", slot.prompt.lora.size(), task_loras.size());
                slot.prompt.clear();
            } else {
                SLT_TRC(slot, "keeping cache for alora. %zu target loras\n", task_loras.size());
            }
        }
        slot.lora = task_loras;

        // if using alora, make sure it's only a single one requested and active
        size_t alora_invocation_start = task.tokens.size();
        if (lora_all_alora(slot.lora)) {
            const auto & enabled_ids = lora_get_enabled_ids(slot.lora);
            // TODO: This will error out if a user requests two aloras, but only
            // provides the activation string for one. We could, instead search
            // for all requested alora activation strings and then either keep
            // only the last one, or reject if multiple are found.
            if (enabled_ids.size() != 1) {
                send_error(task, "Cannot run multiple aLoRAs in a single request", ERROR_TYPE_INVALID_REQUEST);
                return false;
            }
            const auto & lora = slot.lora[enabled_ids[0]].ptr;

            // get the pointer and count for the invocation tokens
            const uint64_t      n_invocation_tokens = llama_adapter_get_alora_n_invocation_tokens(lora);
            const llama_token * invocation_tokens   = llama_adapter_get_alora_invocation_tokens  (lora);

            // scan backwards through the prompt tokens to find the last
            // occurrence of the invocation sequence
            int match_idx = static_cast<int>(n_invocation_tokens) - 1;
            for (int i = task.tokens.size() - 1; i >= 0; --i) {
                // the token in this position matches the next token to find in
                // the invocation sequence
                if (task.tokens[i] == invocation_tokens[match_idx]) {
                    // if it's a full match, we've found the start
                    if (match_idx == 0) {
                        alora_invocation_start = i;
                        break;
                    }
                    // otherwise, check the next token in the sequence
                    --match_idx;
                } else {
                    // no match in this position, so start looking over again
                    match_idx = static_cast<int>(n_invocation_tokens) - 1;
                }
            }

            // if the activation string is not found, disable the alora
            if (alora_invocation_start == task.tokens.size()) {
                SLT_DBG(slot, "alora %zu requested, but not found. deactivating\n", enabled_ids[0]);
                slot.lora[enabled_ids[0]].scale = 0.0f;
            } else {
                SLT_DBG(slot, "alora %zu activated starting at %zu\n", enabled_ids[0], alora_invocation_start);
                slot.alora_invocation_start = alora_invocation_start;
            }
        }

        slot.prompt.lora = slot.lora;

        slot.prompt.n_system = -1;
        slot.prompt.last_user_pos = task.params.message_spans.last_user_message_pos();
        for (const auto & span : task.params.message_spans.spans) {
            if (span.role == COMMON_CHAT_ROLE_USER) {
                slot.prompt.n_system = (int32_t) span.pos;
                break;
            }
        }

        if (!task.tokens.validate(ctx_tgt)) {
            send_error(task, "Prompt contains invalid tokens", ERROR_TYPE_INVALID_REQUEST);
            return false;
        }

        SLT_DBG(slot, "launching slot : %s\n", safe_json_to_str(slot.to_json()).c_str());

        if (task.type == SERVER_TASK_TYPE_TTS) {
            GGML_ASSERT(has_cap_tts()); // should already checked in route handler
            if (!slot.tts.is_supported()) {
                slot.tts.ctx.init(ctx_tgt, slot.mctx);
            }
            // mtmd_helper always re-eval the whole prompt
            slot.prompt_clear();
            task.tts_inp.data.seq_id = slot.seq_id;
            const int32_t ret = slot.tts.ctx.set_input(task.tts_inp.get());
            if (ret == 2) {
                send_error(task, "invalid TTS input: the model may not support \"speed\", \"loudness\", \"cfg_scale\" or \"flow_steps\", see the server log", ERROR_TYPE_INVALID_REQUEST);
                return false;
            }
            if (ret != 0) {
                send_error(task, "failed to process TTS prompt", ERROR_TYPE_SERVER);
                return false;
            }
        }

        // realtime transcription: the rows come from the audio stream, the helper may bias some tokens
        if (task.type == SERVER_TASK_TYPE_TRANSCRIBE_RT) {
            auto sparams = mtmd_audio_stream_params_default();
            sparams.prompt   = asr_prompt.data();
            sparams.n_prompt = asr_prompt.size();
            slot.audio_stream.reset(mtmd_audio_stream_init(mctx, sparams));
            if (!slot.audio_stream) {
                send_error(task, "failed to initialize the audio stream", ERROR_TYPE_SERVER);
                return false;
            }
            if (!asr_prompt.empty()) {
                for (const auto & b : mtmd_helper::audio_stream_logit_bias(mctx, model_tgt)) {
                    task.params.sampling.logit_bias.push_back(b);
                }
            }
        }

        // initialize samplers
        if (task.need_sampling()) {
            try {
                slot.smpl.reset(common_sampler_init(model_tgt, task.params.sampling));
            } catch (std::exception & e) {
                std::string err_msg = std::string("Failed to initialize samplers: ") + e.what();
                send_error(task, err_msg, ERROR_TYPE_INVALID_REQUEST);
                return false;
            }

            // TODO: tmp until backend sampling is fully implemented
            slot.sampler_bind(task);

            SLT_TRC(slot, "sampler chain: %s\n", common_sampler_print(slot.smpl.get()).c_str());
            SLT_TRC(slot, "sampler params: \n%s\n", task.params.sampling.print().c_str());

            if (spec && !common_speculative_get_synth_probs(spec.get()).empty()) {
                const uint32_t seed = task.params.sampling.seed == LLAMA_DEFAULT_SEED
                    ? std::random_device{}()
                    : task.params.sampling.seed;
                slot.spec_synth_rng.seed(seed);
            }
        } else {
            slot.smpl.reset();
        }

        // the server's own -n is a cap, not a default: a request may ask for less, never for more, and -1 (no
        // limit of its own) means the cap. A client that asks for everything used to run until it ran out of
        // context, which on a long conversation is thousands of tokens. 0 is not a limit but a request for no
        // generation at all, and keeps meaning that
        const int32_t n_asked = task.params.n_predict;

        if (n_asked == 0) {
            slot.n_predict_max = 0;
        } else if (params_base.n_predict > 0) {
            slot.n_predict_max = n_asked > 0 ? std::min(n_asked, params_base.n_predict) : params_base.n_predict;
        } else {
            slot.n_predict_max = n_asked;
        }

        slot.task = std::make_unique<const server_task>(std::move(task));

        // [ram-first] the conversation takes the class of its newest request, and this turn adds state the disk
        // does not hold
        slot.prompt.batch = slot.task->priority == 1;
        if (slot.prompt.t_unsaved_ms == 0) {
            slot.prompt.t_unsaved_ms = ggml_time_ms();
        }

        if (slot.task->type == SERVER_TASK_TYPE_TTS) {
            slot.state = SLOT_STATE_PROCESSING_PROMPT;
        } else {
            slot.state = slot.task->is_child()
                ? SLOT_STATE_WAIT_OTHER // wait for the parent to process prompt
                : SLOT_STATE_STARTED;
        }

        // no prompt, the rows come from the audio stream, which audio controls reach from now on
        if (slot.task->type == SERVER_TASK_TYPE_TRANSCRIBE_RT) {
            slot.prompt_clear();
            slot.init_sampler();
            slot.sampled = LLAMA_TOKEN_NULL;
            slot.i_batch = -1;
            slot.stats.update_prompt_start();
            slot.state = SLOT_STATE_GENERATING;
            send_partial_response(slot, {}, false, true);
        }

        // no prompt either, the session appends text and audio and asks for responses with its controls
        if (slot.task->type == SERVER_TASK_TYPE_REALTIME) {
            slot.rt = std::make_unique<server_realtime_slot>(ctx_tgt, mctx, slot.seq_id, slot.n_ctx, slot.task->params.sampling,
                                                             queue_results, slot.task->id, slot.task->index);
            slot.prompt_clear();
            slot.stats.update_prompt_start();
            slot.state      = SLOT_STATE_GENERATING;
            slot.audio_wait = true;
            send_partial_response(slot, {}, false, true);
        }
        slot.t_seated_us = ggml_time_us();

        // [queue-pos] the wait ends here: the timings carry it, the histogram counts it, the stream says so
        if (slot.task->t_arrive_us > 0) {
            slot.stats.t_queued_us = slot.t_seated_us - slot.task->t_arrive_us;
            if (!slot.task->is_child()) {
                queue_tasks.observe_wait(slot.stats.t_queued_us);
            }
        }
        if (slot.task->watch) {
            slot.task->watch->phase.store(SERVER_TASK_PHASE_SEATED, std::memory_order_release);
        }

        // reset server kill-switch counter
        n_empty_consecutive = 0;

        SLT_INF(slot, "processing task, is_child = %d\n", slot.task->is_child());
        progress_mark();
        return true;
    }

    bool process_token(completion_token_output & result, server_slot & slot) {
        // remember which tokens were sampled - used for repetition penalties during sampling
        const std::string token_str = result.text_to_send;
        slot.sampled = result.tok;

        slot.generated.append(token_str, result.tok);
        if (slot.task->params.return_tokens) {
            slot.generated_tokens.push_back(result.tok);
        }
        slot.has_next_token = true;

        // check if there is incomplete UTF-8 character at the end
        bool incomplete = validate_utf8(slot.generated.text) < slot.generated.text.size();

        // search stop word and delete it
        if (!incomplete) {
            size_t pos = std::min(slot.n_sent_text, slot.generated.text.size());

            const std::string str_test = slot.generated.text.substr(pos);
            bool send_text = true;

            size_t stop_pos = slot.find_stopping_strings(str_test, token_str.size(), true);
            if (stop_pos != std::string::npos) {
                slot.generated.truncate(pos + stop_pos);
                pos = std::min(slot.n_sent_text, slot.generated.text.size());
            } else if (slot.has_next_token && !llama_vocab_is_eog(vocab, result.tok) ) {
                stop_pos = slot.find_stopping_strings(str_test, token_str.size(), false);
                send_text = stop_pos == std::string::npos;
            }

            // check if there is any token to predict
            if (send_text) {
                // no send the stop word in the response
                result.text_to_send = slot.generated.text.substr(pos, std::string::npos);
                slot.n_sent_text += result.text_to_send.size();
                // add the token to slot queue and cache
            } else {
                result.text_to_send = "";
            }
        } else {
            // the token ends the text with a partial UTF-8 character, so no text can be sent yet.
            // still emit the token: stats.n_gen was already advanced for it, and in stream mode the
            // final response carries no tokens, so a skipped token here is never sent at all
            result.text_to_send = "";
        }

        slot.add_token(result);
        if (slot.task->params.stream) {
            send_partial_response(slot, result, false);
        }

        if (incomplete) {
            slot.has_next_token = true;
        }

        // if context shifting is disabled, make sure that we don't run out of context
        if (!params_base.ctx_shift && slot.prompt.n_tokens() + 1 >= slot.n_ctx) {
            slot.truncated      = true;
            slot.stop           = STOP_TYPE_LIMIT_CONTEXT;
            slot.has_next_token = false;

            SLT_DBG(slot, "stopped due to running out of context capacity, prompt.n_tokens() = %d, task.n_tokens = %d, n_gen = %d, n_ctx = %d\n",
                    slot.prompt.n_tokens(), slot.task->n_tokens(), (int) slot.stats.n_gen, slot.n_ctx);
        }

        // check the limits
        if (slot.stats.n_gen > 0 && slot.has_next_token && !slot.has_budget()) {
            slot.stop           = STOP_TYPE_LIMIT_TOKEN;
            slot.has_next_token = false;

            SLT_DBG(slot, "stopped by limit, n_gen = %d, n_predict = %d\n", (int) slot.stats.n_gen, slot.task->params.n_predict);
        }

        if (server_loop_guard::env_window() > 0 && slot.has_next_token) {
            slot.loop_guard.configure(server_loop_guard::env_window());
            const int32_t period = slot.loop_guard.push(result.tok);
            if (period > 0) {
                slot.stop           = STOP_TYPE_LIMIT_TOKEN;
                slot.has_next_token = false;
                SLT_WRN(slot, "loop guard: a period of %d tokens repeats, stopped at n_gen = %d\n", period, (int) slot.stats.n_gen);
            }
        }

        const bool hit_token_or_context_limit = slot.stop == STOP_TYPE_LIMIT_TOKEN || slot.stop == STOP_TYPE_LIMIT_CONTEXT;

        if (slot.has_new_line) {
            // require that each new line has a whitespace prefix (i.e. indentation) of at least slot.params.n_indent
            if (slot.task->params.n_indent > 0) {
                // check the current indentation
                // TODO: improve by not doing it more than once for each new line
                if (slot.last_nl_pos > 0) {
                    size_t pos = slot.last_nl_pos;

                    int n_indent = 0;
                    while (pos < slot.generated.text.size() && (slot.generated.text[pos] == ' ' || slot.generated.text[pos] == '\t')) {
                        n_indent++;
                        pos++;
                    }

                    if (pos < slot.generated.text.size() && n_indent < slot.task->params.n_indent) {
                        // Still trim the line if the token or context limit stopped generation.
                        if (!hit_token_or_context_limit) {
                            slot.stop = STOP_TYPE_LIMIT_INDENTATION;
                            SLT_DBG(slot, "stopped by indentation limit, n_gen = %d, n_indent = %d\n", (int) slot.stats.n_gen, n_indent);
                        }
                        slot.has_next_token = false;

                        // cut the last line
                        slot.generated.truncate(pos);
                    }
                }

                // find the next new line
                {
                    const size_t pos = slot.generated.text.find('\n', slot.last_nl_pos);

                    if (pos != std::string::npos) {
                        slot.last_nl_pos = pos + 1;
                    }
                }
            }
        }

        // check if there is a new line in the generated text
        if (result.text_to_send.find('\n') != std::string::npos) {
            slot.has_new_line = true;

            // if we have seen a new line, we stop after a certain time limit, but only upon another new line
            if (slot.stop == STOP_TYPE_NONE && slot.task->params.t_max_predict_ms > 0 && slot.stats.t_gen_ms() > slot.task->params.t_max_predict_ms) {
                slot.stop           = STOP_TYPE_LIMIT_TIME;
                slot.has_next_token = false;

                SLT_DBG(slot, "stopped by time limit, n_gen = %d, t_max_predict_ms = %d ms\n", (int) slot.stats.n_gen, (int) slot.task->params.t_max_predict_ms);
            }
        }

        if (llama_vocab_is_eog(vocab, result.tok)) {
            slot.stop           = STOP_TYPE_EOS;
            slot.has_next_token = false;

            SLT_DBG(slot, "%s", "stopped by EOS\n");
        }

        SLT_DBG(slot, "n_gen = %d, n_remaining = %d, next token: %5d '%s'\n", (int) slot.stats.n_gen, slot.n_remaining(), result.tok, token_str.c_str());

        return slot.has_next_token; // continue
    }

    void populate_token_probs(const server_slot & slot, completion_token_output & result, bool post_sampling, bool special, int idx) const {
        const size_t n_probs_request = slot.task->params.sampling.n_probs;

        if (post_sampling) {
            const auto * cur_p = common_sampler_get_candidates(slot.smpl.get(), true);
            const size_t max_probs = cur_p->size;
            const size_t n_probs = std::min(max_probs, n_probs_request);

            // set probability for sampled token
            for (size_t i = 0; i < max_probs; i++) {
                if (cur_p->data[i].id == result.tok) {
                    result.prob = cur_p->data[i].p;
                    break;
                }
            }

            // set probability for top n_probs tokens
            result.probs.reserve(n_probs);
            for (size_t i = 0; i < n_probs; i++) {
                // Some samplers do return 0.0 probabilities, others don't.
                // Filter 0.0 probailities, to ensure the behavior is consistent.
                if (cur_p->data[i].p == 0.0) {
                    break;
                }

                result.probs.push_back({
                    cur_p->data[i].id,
                    common_token_to_piece(ctx_tgt, cur_p->data[i].id, special),
                    cur_p->data[i].p
                });
            }
        } else {
            std::vector<llama_token_data> cur = get_token_probabilities(ctx_tgt, idx, n_probs_request);
            const size_t max_probs = cur.size();
            const size_t n_probs = std::min(max_probs, n_probs_request);

            // set probability for sampled token
            for (size_t i = 0; i < max_probs; i++) {
                // set probability for sampled token
                if (cur[i].id == result.tok) {
                    result.prob = cur[i].p;
                    break;
                }
            }

            // set probability for top n_probs tokens
            result.probs.reserve(n_probs);
            for (size_t i = 0; i < n_probs; i++) {
                result.probs.push_back({
                    cur[i].id,
                    common_token_to_piece(ctx_tgt, cur[i].id, special),
                    cur[i].p
                });
            }
        }
    }

    void send_error(const server_task & task, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER) {
        send_error(task.id, error, type);
    }

    void send_error(const server_slot & slot, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER) {
        send_error(slot.task->id, error, type, slot.task->n_tokens(), slot.n_ctx);
    }

    void send_error(const int id_task, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER, const int32_t n_prompt_tokens = 0, const int32_t n_ctx = 0) {
        SRV_ERR("task id = %d, error: %s\n", id_task, error.c_str());

        if (type == ERROR_TYPE_EXCEED_CONTEXT_SIZE) {
            GGML_ASSERT(n_ctx > 0 && n_prompt_tokens > 0);
        }

        auto res = std::make_unique<server_task_result_error>();
        res->id              = id_task;
        res->err_type        = type;
        res->err_msg         = error;
        res->n_prompt_tokens = n_prompt_tokens;
        res->n_ctx           = n_ctx;

        queue_results.send(std::move(res));
    }

    void send_partial_response(server_slot & slot, const completion_token_output & tkn, bool is_progress, bool is_begin = false) {
        auto res = server_task_result_cmpl_partial::acquire();

        res->id    = slot.task->id;
        res->index = slot.task->index;

        if (is_progress) {
            res->is_progress        = true;
            res->progress.total     = slot.task->n_tokens();
            res->progress.cache     = slot.stats.n_prompt_cached;
            res->progress.processed = slot.prompt.tokens.size();
            res->progress.time_ms   = slot.stats.t_elapsed_us() / 1000;
        }
        if (is_begin) {
            res->is_begin = true;
        } else {
            // into the result's own buffers, what generated.substr() gives
            const size_t pos = slot.n_sent_text - tkn.text_to_send.size();
            res->content.text.assign(slot.generated.text, pos, tkn.text_to_send.size());
            res->content.tokens.assign(slot.generated.tokens.begin() + pos, slot.generated.tokens.begin() + pos + res->content.text.size());
            res->tokens.assign(1, tkn.tok);
        }

        res->n_decoded             = slot.stats.n_gen;
        res->n_prompt_tokens       = slot.task->n_tokens();
        res->n_prompt_tokens_cache = slot.stats.n_prompt_cached;
        res->post_sampling_probs   = slot.task->params.post_sampling_probs;

        res->verbose           = slot.task->params.verbose;
        res->res_type          = slot.task->params.res_type;
        res->oaicompat_model   = slot.task->params.oaicompat_model;
        res->oaicompat_cmpl_id = slot.task->params.oaicompat_cmpl_id;

        // populate res.probs_output
        if (slot.task->params.sampling.n_probs > 0) {
            res->prob_output = tkn; // copy the token probs
        }

        // populate timings if this is final response or timings_per_token is enabled
        if (slot.stop != STOP_TYPE_NONE || slot.task->params.timings_per_token) {
            res->stats = slot.stats;
        }

        queue_results.send(std::move(res));
    }

    void send_tts_result(server_slot & slot, int32_t sample_rate, const char * data, size_t data_len, bool final) {
        auto res = std::make_unique<server_task_result_tts>();

        res->id          = slot.task->id;
        res->index       = slot.task->index;
        res->sample_rate = sample_rate;
        res->audio.assign(data, data_len);
        res->final       = final;

        queue_results.send(std::move(res));
    }

    void send_final_response(server_slot & slot) {
        auto res = std::make_unique<server_task_result_cmpl_final>();

        res->id      = slot.task->id;
        res->id_slot = slot.id;

        res->index = slot.task->index;

        // keep copy of last generated text for debugging purposes
        if (slots_debug) {
            slot.debug_generated_text = slot.generated.text;
        }

        // in stream mode, content and tokens are already in last partial chunk
        if (slot.task->params.stream) {
            res->content     = {};
            res->tokens      = llama_tokens{};
        } else {
            res->content     = std::move(slot.generated);
            res->tokens      = std::move(slot.generated_tokens);
        }
        res->stats           = slot.stats;
        res->prompt          = slot.task->tokens.detokenize(ctx_tgt, true);
        res->response_fields = std::move(slot.task->params.response_fields);

        res->truncated             = slot.truncated;
        res->n_decoded             = slot.stats.n_gen;
        res->n_prompt_tokens       = slot.task->n_tokens();
        res->n_prompt_tokens_cache = slot.stats.n_prompt_cached;
        res->n_tokens_cached       = slot.prompt.n_tokens();
        res->has_new_line          = slot.has_new_line;
        res->stopping_word         = slot.stopping_word;
        res->stop                  = slot.stop;
        res->drop_cut_calls        = params_base.drop_cut_calls;
        res->post_sampling_probs   = slot.task->params.post_sampling_probs;

        res->verbose           = slot.task->params.verbose;
        res->stream            = slot.task->params.stream;
        res->include_usage     = slot.task->params.include_usage;
        res->res_type          = slot.task->params.res_type;
        res->oaicompat_model   = slot.task->params.oaicompat_model;
        res->oaicompat_cmpl_id = slot.task->params.oaicompat_cmpl_id;

        // populate res.probs_output
        if (slot.task->params.sampling.n_probs > 0) {
            if (!slot.task->params.stream && slot.stop == STOP_TYPE_WORD) {
                const llama_tokens stop_word_toks = common_tokenize(ctx_tgt, slot.stopping_word, false);

                size_t safe_offset = std::min(slot.generated_token_probs.size(), stop_word_toks.size());
                res->probs_output = std::vector<completion_token_output>(
                        slot.generated_token_probs.begin(),
                        slot.generated_token_probs.end() - safe_offset);
            } else {
                res->probs_output = std::vector<completion_token_output>(
                        slot.generated_token_probs.begin(),
                        slot.generated_token_probs.end());
            }
        }

        res->generation_params = slot.task->params; // copy the parameters

        if (slot.lp_from >= 0) {
            res->prompt_logprobs = {
                {"from",     slot.lp_from},
                {"n_cached", slot.stats.n_prompt_cached},
                {"content",  slot.lp_entries},
            };
        }

        queue_results.send(std::move(res));
    }

    void send_embedding(const server_slot & slot, const common_batch & batch) {
        auto res = std::make_unique<server_task_result_embd>();
        res->id        = slot.task->id;
        res->index     = slot.task->index;
        res->n_tokens  = slot.task->n_tokens();
        res->res_type  = slot.task->params.res_type;

        const int n_embd_out = llama_model_n_embd_out(model_tgt);

        std::vector<float> embd_res(n_embd_out, 0.0f);

        const auto & pool = slot.task->pool;
        if (!pool.groups.empty()) {
            // join the spans of each group: mean weighted by n_tokens, or the first / last span for cls / last
            const auto pooling = llama_pooling_type(slot.ctx_tgt);
            std::vector<int32_t> n_span_tokens(LLAMA_MAX_POOL_SPANS + 1, 0);
            for (const int32_t id : pool.span) {
                n_span_tokens[id]++;
            }
            for (const auto & group : pool.groups) {
                std::vector<float> sum(n_embd_out, 0.0f);
                int32_t n_tokens = 0;
                for (size_t k = 0; k < group.size(); k++) {
                    const int32_t id = group[k];
                    const float * embd = llama_get_embeddings_pool_span(slot.ctx_tgt, id);
                    if (embd == nullptr) {
                        send_error(slot, "failed to get the embeddings of a pool group", ERROR_TYPE_SERVER);
                        return;
                    }
                    if (pooling == LLAMA_POOLING_TYPE_MEAN) {
                        for (int j = 0; j < n_embd_out; j++) {
                            sum[j] += embd[j] * n_span_tokens[id];
                        }
                        n_tokens += n_span_tokens[id];
                    } else if ((pooling == LLAMA_POOLING_TYPE_CLS && k == 0) || (pooling == LLAMA_POOLING_TYPE_LAST && k + 1 == group.size())) {
                        std::copy(embd, embd + n_embd_out, sum.begin());
                    }
                }
                if (pooling == LLAMA_POOLING_TYPE_MEAN) {
                    for (float & v : sum) {
                        v /= n_tokens;
                    }
                }
                common_embd_normalize(sum.data(), embd_res.data(), n_embd_out, slot.task->params.embd_normalize);
                res->embedding.push_back(embd_res);
            }
            queue_results.send(std::move(res));
            return;
        }

        for (int i = 0; i < batch.size(); ++i) {
            if (!batch.tokens[i].output || batch.tokens[i].seq_id != slot.seq_id) {
                continue;
            }

            const float * embd = nullptr;
            if (llama_pooling_type(slot.ctx_tgt) == LLAMA_POOLING_TYPE_NONE) {
                embd = llama_get_embeddings_ith(slot.ctx_tgt, i);
            } else {
                embd = llama_get_embeddings_seq(slot.ctx_tgt, batch.tokens[i].seq_id);
            }

            if (embd == nullptr) {
                SLT_ERR(slot, "failed to get embeddings, token = %d, seq_id = %d\n", batch.tokens[i].id, batch.tokens[i].seq_id);

                res->embedding.push_back(std::vector<float>(n_embd_out, 0.0f));
                continue;
            }

            // normalize only when there is pooling
            if (llama_pooling_type(slot.ctx_tgt) != LLAMA_POOLING_TYPE_NONE) {
                common_embd_normalize(embd, embd_res.data(), n_embd_out, slot.task->params.embd_normalize);
                res->embedding.push_back(embd_res);
                break;
            }

            res->embedding.emplace_back(embd, embd + n_embd_out);
        }

        SLT_DBG(slot, "%s", "sending embeddings\n");

        queue_results.send(std::move(res));
    }

    void send_decision(const server_slot & slot, const common_batch & batch, int32_t i_batch) {
        auto res = std::make_unique<server_task_result_decision>();
        res->id       = slot.task->id;
        res->index    = slot.task->index;
        res->n_tokens = slot.task->n_tokens();

        const auto & decision = slot.task->decision;

        if (decision.pooled) {
            const float * embd = llama_get_embeddings_seq(slot.ctx_tgt, slot.id);
            if (embd == nullptr) {
                send_error(slot, "failed to get the class scores", ERROR_TYPE_SERVER);
                return;
            }
            res->scores.assign(embd, embd + llama_model_n_embd_out(model_tgt));
        } else if (!decision.labels.empty()) {
            const int32_t n_vocab = llama_vocab_n_tokens(vocab);
            const size_t  n_out   = decision.label_groups.empty() ? decision.labels.size() : decision.label_groups.size();
            GGML_ASSERT(decision.label_pos.empty() || decision.label_pos.size() == n_out);
            size_t i = 0;
            for (size_t o = 0; o < n_out; o++) {
                const int32_t i_out  = decision.label_pos.empty() ? i_batch : i_batch - (slot.task->n_tokens() - 1 - decision.label_pos[o]);
                const float * logits = llama_get_logits_ith(slot.ctx_tgt, i_out);
                if (logits == nullptr) {
                    send_error(slot, "failed to get logits", ERROR_TYPE_SERVER);
                    return;
                }
                const size_t n = decision.label_groups.empty() ? 1 : decision.label_groups[o];
                GGML_ASSERT(n > 0 && i + n <= decision.labels.size());
                float score = -INFINITY;
                for (size_t j = i; j < i + n; j++) {
                    GGML_ASSERT(decision.labels[j] >= 0 && decision.labels[j] < n_vocab);
                    score = std::max(score, logits[decision.labels[j]]);
                }
                res->scores.push_back(score);
                i += n;
            }
        } else {
            // the outputs of this slot in this batch are the last tokens of the prompt
            std::vector<int32_t> idx;
            for (int i = 0; i < batch.size(); ++i) {
                if (batch.tokens[i].output && batch.tokens[i].seq_id == slot.id) {
                    idx.push_back(i);
                }
            }
            const int32_t pos_first = slot.prompt.n_tokens() - (int32_t) idx.size();
            auto get_embd = [&](int32_t pos) -> const float * {
                const int32_t i = pos - pos_first;
                return i >= 0 && i < (int32_t) idx.size() ? llama_get_embeddings_ith(slot.ctx_tgt, idx[i]) : nullptr;
            };

            // joint head (decision model): one score per option span
            for (size_t i = 0; i < decision.span_types.size(); i++) {
                if (decision.span_types[i] != LLAMA_POOL_SPAN_TYPE_DECISION_OPTION) {
                    continue;
                }
                const float * embd = llama_get_embeddings_pool_span(slot.ctx_tgt, i + 1);
                if (embd == nullptr) {
                    send_error(slot, "failed to get embeddings", ERROR_TYPE_SERVER);
                    return;
                }
                res->scores.push_back(embd[0]);
            }

            const int32_t n_embd_out = llama_model_n_embd_out(model_tgt);
            const int32_t n_pointer  = n_embd_out / 2;
            const float * embd_q = decision.pointer >= 0 ? get_embd(decision.pointer) : nullptr;
            GGML_ASSERT(decision.column >= 0 && decision.column < n_embd_out);

            for (const int32_t marker : decision.markers) {
                const float * embd = get_embd(marker);
                if (embd == nullptr || (decision.pointer >= 0 && embd_q == nullptr)) {
                    send_error(slot, "failed to get embeddings, the question and its options must fit in one batch", ERROR_TYPE_SERVER);
                    return;
                }
                if (decision.pointer < 0) {
                    res->scores.push_back(embd[decision.column]);
                    continue;
                }
                float dot = 0.0f;
                for (int32_t i = 0; i < n_pointer; i++) {
                    dot += embd_q[i] * embd[n_pointer + i];
                }
                res->scores.push_back(dot / sqrtf((float) n_pointer));
            }
        }

        SLT_DBG(slot, "%s", "sending decision result\n");

        queue_results.send(std::move(res));
    }

    void send_rerank(const server_slot & slot, const common_batch & batch) {
        auto res = std::make_unique<server_task_result_rerank>();
        res->id       = slot.task->id;
        res->index    = slot.task->index;
        res->n_tokens = slot.task->n_tokens();

        for (int i = 0; i < batch.size(); ++i) {
            if (!batch.tokens[i].output || batch.tokens[i].seq_id != slot.seq_id) {
                continue;
            }

            const float * embd = llama_get_embeddings_seq(ctx_tgt, batch.tokens[i].seq_id);
            if (embd == NULL) {
                embd = llama_get_embeddings_ith(ctx_tgt, i);
            }

            if (embd == NULL) {
                SLT_ERR(slot, "failed to get embeddings, token = %d, seq_id = %d\n", batch.tokens[i].id, batch.tokens[i].seq_id);

                res->score = -1e6;
                continue;
            }

            res->score = embd[0];
        }

        SLT_DBG(slot, "sending rerank result, res.score = %f\n", res->score);

        queue_results.send(std::move(res));
    }

    //
    // Functions to process the task
    //

    // tokenize the input if it's set by CLI, return false on error
    bool tokenize_cli_input(server_task & task) {
        try {
            auto & prompt = task.cli_prompt;
            if (mctx != nullptr) {
                task.tokens = process_mtmd_prompt(mctx, prompt, task.cli_files, init_opt);
            } else {
                task.tokens = std::move(tokenize_input_prompts(vocab, mctx, prompt, true, true, init_opt)[0]);
            }
            task.cli_prompt.clear();
            task.cli_files.clear();
        } catch (const std::exception & e) {
            send_error(task, std::string("Failed to format input: ") + e.what(), ERROR_TYPE_INVALID_REQUEST);
            return false;
        }
        return true;
    }

    std::vector<server_slot_info> get_slot_infos() const {
        std::vector<server_slot_info> res;
        for (const server_slot & slot : slots) {
            // [restore-slice] a seat whose sequence is being filled from a record is busy: the task that asked for
            // the restore owns it, and a child completion handed to it would change the sequence under the install
            server_slot_info info = { slot.id, slot.task.get(), slot.is_processing() || slot.installing_restore, slot.t_last_used, &slot.prompt, slot.n_ctx };

            info.is_running = slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_DONE_PROMPT || slot.state == SLOT_STATE_GENERATING;
            info.is_paused = slot.state == SLOT_STATE_PREEMPTED;
            info.is_alora = lora_all_alora(slot.lora);
            info.is_text_only = slot.prompt.tokens.n_media() == 0;
            info.audio_wait = slot.audio_wait;
            info.preempt_epoch = slot.preempt_epoch;
            info.n_preempt_tokens = (int32_t) slot.preempt_tokens.size();

            res.push_back(info);
        }
        return res;
    }

    std::vector<server_slot *> get_free_slots(size_t n_slots_needed, int exclude_id_slot) {
        std::vector<server_slot *> free_slots;
        for (int id : slot_sched.get_free_slots(get_slot_infos(), n_slots_needed, exclude_id_slot)) {
            free_slots.push_back(get_slot_by_id(id));
        }
        // [seats] child completions get seats like anyone else; their ids are acquired at launch
        while (free_slots.size() < n_slots_needed) {
            server_slot * slot = seat_add("child completions");
            if (slot == nullptr) {
                break;
            }
            free_slots.push_back(slot);
        }
        return free_slots;
    }

    // launch multiple slots for parent + child tasks
    bool launch_slots_with_parent_task(server_slot & parent_slot, std::vector<server_slot *> & child_slots, server_task && parent_task) {
        GGML_ASSERT(!parent_slot.is_processing());
        GGML_ASSERT(parent_task.is_parent());
        GGML_ASSERT(child_slots.size() == parent_task.child_tasks.size());

        int id_parent = parent_task.id;

        SRV_TRC("launching slots for parent task id_task = %d with %zu child tasks\n", id_parent, parent_task.child_tasks.size());

        // to be called in case of failure to release all launched slots
        auto release_slots = [this, id_parent]() {
            for (auto & slot : slots) {
                if (slot.is_processing() && (
                        slot.task->id == id_parent ||
                        slot.task->id_parent == id_parent
                )) {
                    slot.release();
                }
            }
        };

        // launch all child tasks first
        size_t idx = 0;
        GGML_ASSERT(child_slots.size() == parent_task.child_tasks.size());
        for (auto * slot : child_slots) {
            // keep the state that the child task is about to overwrite
            if (prompt_cache && slot->prompt_save(*prompt_cache)) {
                prompt_cache->update();
            }

            int id_child = parent_task.child_tasks[idx].id;
            if (!launch_slot_with_task(*slot, std::move(parent_task.child_tasks[idx]))) {
                SRV_ERR("failed to launch slot with child task, id_task = %d\n", id_child);
                release_slots();
                return false;
            }
            idx++;
        }

        // finally, launch the parent task
        if (!launch_slot_with_task(parent_slot, std::move(parent_task))) {
            SRV_ERR("failed to launch slot with task, id_task = %d\n", id_parent);
            release_slots();
            return false;
        }

        return true;
    }

    // [checkpoint-exp] each retained checkpoint sits at least this many times further
    // from the tip than the one after it. 2 gives 8k/16k/32k/64k/128k on min-step 8192.
    static constexpr int64_t CHECKPOINT_EXP_FACTOR = 2;

    // [preamble] the seat's whole state at the end of the shared head, as a prompt-cache entry of its own. A pin
    // lives in one conversation and goes with it; this outlives the seat, so a new conversation of the same
    // client resumes here from any seat, after an eviction or from disk. Taken before the batch at n_tokens runs
    void save_preamble_entry(server_slot & slot, int64_t n_tokens, llama_pos pos_max) {
        // a head shorter than this prefills faster than its state is copied out and back
        static constexpr int64_t n_preamble_min = 1024;

        if (!prompt_cache || n_tokens < n_preamble_min || pos_max != (llama_pos) n_tokens - 1
                || slot.prompt.tokens.has_media() || slot.prompt.n_tokens() < n_tokens) {
            return;
        }

        server_prompt head;
        head.tokens = slot.prompt.tokens.clone();
        head.tokens.keep_first(n_tokens);
        head.lora = slot.prompt.lora;

        if (prompt_cache->has_preamble(head.tokens)) {
            return;
        }

        // only a head some other conversation also starts with: a system message of one conversation's own is
        // that conversation's checkpoint, and an entry per conversation would push the shared ones out
        bool shared = false;
        for (const auto & other : slots) {
            shared = shared || (&other != &slot && (int64_t) other.prompt.tokens.get_common_prefix(head.tokens) >= n_tokens);
        }
        for (const auto & st : prompt_cache->states) {
            shared = shared || (!st.dropped && (int64_t) st.prompt.tokens.get_common_prefix(head.tokens) >= n_tokens);
        }
        if (!shared) {
            return;
        }

        // a draft that has not reached the same depth cannot go into the entry, and an entry without one turns
        // drafting off for every conversation installed from it
        llama_context * dft = slot.spec_off ? nullptr : slot.ctx_dft;
        if (dft != nullptr && llama_memory_seq_pos_max(llama_get_memory(dft), slot.seq_id) != pos_max) {
            SLT_INF(slot, "no preamble entry at n_tokens = %" PRId64 ": the draft is not at the same depth\n", n_tokens);
            return;
        }

        const auto flags = prompt_cache->state_flags();
        const size_t n_tgt = llama_state_seq_get_size_ext(ctx_tgt, slot.seq_id, flags);
        const size_t n_dft = dft ? llama_state_seq_get_size_ext(dft, slot.seq_id, flags) : 0;

        auto * cur = prompt_cache->alloc(head, n_tgt, n_dft, /*refuse_when_full*/ true, /*preamble*/ true);
        if (cur == nullptr) {
            SLT_WRN(slot, "no preamble entry at n_tokens = %" PRId64 ": the prompt cache refused %.3f MiB\n",
                    n_tokens, (n_tgt + n_dft) / (1024.0 * 1024.0));
            return;
        }

        llama_state_seq_get_data_ext(ctx_tgt, cur->data.main.data(), n_tgt, slot.seq_id, flags);
        if (dft) {
            llama_state_seq_get_data_ext(dft, cur->data.drft.data(), n_dft, slot.seq_id, flags);
        }

        SLT_INF(slot, "saved the preamble state as a prompt-cache entry (n_tokens = %" PRId64 ", %.3f MiB)\n",
                n_tokens, (n_tgt + n_dft) / (1024.0 * 1024.0));
    }

    // n_tokens_cur: the number of tokens added to the batch for the current slot
    // snap_row >= 0: the depth is inside the batch about to be decoded; the state is filled from the decode's
    // snapshot of the token at that batch row (fill_snap_checkpoints)
    // n_tokens_end >= 0: the segment end the decision is taken at, when the batch stops short of it
    void create_checkpoint(server_slot & slot, const int64_t n_tokens_cur, llama_pos pos_min, llama_pos pos_max, int32_t snap_row = -1,
            int64_t n_tokens_end = -1) {
        const int id_task = slot.task->id;
        const int64_t n_end = n_tokens_end >= 0 ? n_tokens_end : (int64_t) slot.prompt.n_tokens();

        // thin checkpoints exponentially by distance from the tip rather than spacing them uniformly.
        //
        // uniform spacing costs O(n) checkpoints on a long conversation (~24 on 200k at min-step 8192), each a
        // full state carried inside every prompt-cache entry: measured, roughly half of a prompt cache that
        // OOM-killed the server four times. a rollback lands near the tip in practice, so keep a checkpoint
        // only if it sits at least CHECKPOINT_EXP_FACTOR times further from the tip than the last one kept:
        // 8k, 16k, 32k, 64k, 128k back - O(log n) spanning the whole history and densest where a divergence
        // actually happens. checkpoints of the current task are never thinned.
        //
        // the rule leaves a divergence halfway back with a surviving checkpoint up to half that distance
        // below it (measured on a 33k conversation: a cut at 20k restored from 8,193 and re-prefilled
        // 12,639 tokens). --checkpoint-max-gap keeps a checkpoint the rule would drop whenever the gap to
        // the last kept one would otherwise exceed it, bounding that re-prefill at the cost of one
        // checkpoint per gap of history. 0 leaves the rule alone
        {
            const int64_t tip     = n_end;
            const int64_t step    = std::max<int64_t>(1, params_base.checkpoint_min_step);
            const int64_t max_gap = params_base.checkpoint_max_gap;

            std::list<std::shared_ptr<const common_prompt_checkpoint>> kept;

            int64_t keep_dist = 0; // distance from the tip of the last checkpoint kept
            int     n_thinned = 0; // the states this pass takes, and which: see the line below the loop
            std::string thinned;

            // the deepest state is the only resume point a deep truncation has: the log-spaced rule below can
            // leave it out, and a restored trail sits packed near the tip, so it always kept one shallow state
            // and took every deep one. Held here, put back after the pass
            std::shared_ptr<const common_prompt_checkpoint> deepest = slot.prompt.checkpoints.empty()
                ? nullptr : slot.prompt.checkpoints.front();

            for (auto it = slot.prompt.checkpoints.rbegin(); it != slot.prompt.checkpoints.rend(); ++it) {
                const int64_t dist = tip - (*it)->n_tokens;

                // keep_dist == 0 means nothing has been kept yet: the checkpoint nearest
                // the tip is always retained, however close it is. It is the one a
                // rollback is most likely to land on, and it is created within
                // --checkpoint-min-step of the tip, so a distance test would drop it.
                // keep this one if the NEXT candidate (about one step further back) would open a gap wider
                // than max_gap, so the gap actually left never exceeds it
                const bool gap_floor = max_gap > 0 && keep_dist > 0 && (dist - keep_dist) + step > max_gap;

                const bool pinned = std::find(slot.prompt.pinned_n_tokens.begin(), slot.prompt.pinned_n_tokens.end(), (*it)->n_tokens) != slot.prompt.pinned_n_tokens.end();
                const bool turn_start = std::find(slot.prompt.turn_start_n_tokens.begin(), slot.prompt.turn_start_n_tokens.end(), (*it)->n_tokens) != slot.prompt.turn_start_n_tokens.end();

                // retention is log-spaced from the tip: the span between two kept states doubles, and there is
                // no min-step floor here - that floor governs when a NEW state is taken (is_checkpoint_due), not
                // which of the ones the seat already has survives. With the floor the rule kept the newest and
                // took everything else: a restored trail sits 30..1000 tokens from the tip and all of it went
                if ((*it)->id_task == id_task || pinned || turn_start || keep_dist == 0 || dist >= keep_dist*CHECKPOINT_EXP_FACTOR || gap_floor) {
                    if ((*it)->id_task != id_task) {
                        keep_dist = dist;
                    }
                    kept.push_front(std::move(*it));
                    continue;
                }

                SLT_TRC(slot, "erasing context checkpoint too close to a later one (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", dist = %" PRId64 ", size = %.3f MiB)\n",
                        (*it)->pos_min, (*it)->pos_max, (*it)->n_tokens, dist, (float) (*it)->size() / 1024 / 1024);
                n_thinned++;
                thinned += string_format("%s[n=%" PRId64 ", dist %" PRId64 ", task %d]", thinned.empty() ? "" : " ",
                        (*it)->n_tokens, dist, (*it)->id_task);
            }

            // a restored seat's states carry id_task -1 and sit a span apart, so this rule - which doubles the
            // distance from the first other-task state it keeps - can take most of them in one pass. Which depths
            // is what the four-restored-one-left report needs, and TRC is not printed in production
            if (n_thinned > 0) {
                std::string kept_depths;
                for (const auto & c : kept) {
                    kept_depths += string_format("%s[n=%" PRId64 ", dist %" PRId64 ", task %d]",
                            kept_depths.empty() ? "" : " ", c->n_tokens, tip - c->n_tokens, c->id_task);
                }
                if (deepest != nullptr) {
                    kept_depths += string_format(" +deepest[n=%" PRId64 ", dist %" PRId64 ", task %d]",
                            deepest->n_tokens, tip - deepest->n_tokens, deepest->id_task);
                }
                SLT_INF(slot, "thinned %d context checkpoint(s) as too close, tip %" PRId64 ", kept %d:%s thinned:%s\n",
                        n_thinned, tip, (int) kept.size() + (deepest != nullptr ? 1 : 0), kept_depths.c_str(), thinned.c_str());
            }

            slot.prompt.checkpoints = std::move(kept);

            // the deepest state survives every pass: a divergence deeper than the log-spaced set reaches has
            // nothing else to resume from, and that is the case the rule above was taking away
            if (deepest != nullptr &&
                (slot.prompt.checkpoints.empty() || slot.prompt.checkpoints.front()->n_tokens != deepest->n_tokens)) {
                slot.prompt.checkpoints.push_front(deepest);
            }
        }

        while (slot.prompt.checkpoints.size() >= (size_t) params_base.n_ctx_checkpoints &&
               slot.prompt.checkpoints.size() > 2) {
            // make room for the new checkpoint, if needed. The one nearest the tip goes, not the deepest: the
            // depths are what a truncation resumes from, and the tip has a state of its own next pass anyway
            const auto & cur = *slot.prompt.checkpoints.back();

            SLT_WRN(slot, "erasing old context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                    cur.pos_min, cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024);

            slot.prompt.checkpoints.pop_back();
        }

        // replace an existing checkpoint at the same n_tokens instead of appending a duplicate
        {
            const int64_t n_tokens_new = n_end - n_tokens_cur;
            for (auto it = slot.prompt.checkpoints.begin(); it != slot.prompt.checkpoints.end(); ) {
                if ((*it)->n_tokens == n_tokens_new) {
                    SLT_TRC(slot, "superseding context checkpoint at n_tokens = %" PRId64 "\n", (*it)->n_tokens);
                    it = slot.prompt.checkpoints.erase(it);
                } else {
                    ++it;
                }
            }
        }

        auto ckpt = std::make_shared<common_prompt_checkpoint>();
        auto & cur = *ckpt;

        cur.id_task = id_task;

        // [TAG_CHECKPOINTS_FIX_POS_MIN]
        // TODO: here we incorrectly deterimne that the saved checkpoint data covers the [pos_min, pos_max] range
        //       this is not true for SWA models: https://github.com/ggml-org/llama.cpp/pull/24411#issuecomment-4677983225
        cur.update_pos(n_end - n_tokens_cur, pos_min, pos_max);

        if (snap_row >= 0) {
            slot.snap_pending.push_back({ ckpt, pos_max, snap_row });
        } else {
            try {
                cur.update_tgt(ctx_tgt, slot.seq_id, state_flags(params_base, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                cur.update_dft(ctx_dft, slot.seq_id, state_flags(params_base, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                // stash the draft's speculative state with the checkpoint
                common_speculative_get_state(spec.get(), slot.seq_id, cur.data_spec);
            } catch (const common_state_buf_full &) {
                // [arena] no room for it now: this depth has no checkpoint, a rollback below it re-prefills
                SLT_WRN(slot, "no room in the state arena for a context checkpoint at n_tokens = %" PRId64 ", skipped\n", cur.n_tokens);
                return;
            }
            ckpt_dump(cur);
        }

        slot.prompt.checkpoints.push_back(std::move(ckpt));

        SLT_TRC(slot,
                "created context checkpoint %d of %d (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                (int) slot.prompt.checkpoints.size(), params_base.n_ctx_checkpoints, cur.pos_min,
                cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024);
    }

    // checkpoints are appended to the slot save file, after the llama state payload
    // they cannot be recreated from the final state alone (a recurrent state cannot be rewound)
    static constexpr uint32_t SLOT_CKPT_MAGIC   = 0x504b4353; // "SCKP"
    static constexpr uint32_t SLOT_CKPT_VERSION = 1;

    static bool ckpt_read(std::ifstream & ifs, void * dst, size_t size, size_t & n_read) {
        if (!ifs.read((char *) dst, size)) {
            return false;
        }
        n_read += size;
        return true;
    }

    template <typename Buf>
    static bool ckpt_read_buf(std::ifstream & ifs, Buf & buf, size_t n_avail, size_t & n_read) {
        uint64_t n = 0;
        // check the size against the bytes left in the file before allocating, the size field may be corrupted
        if (!ckpt_read(ifs, &n, sizeof(n), n_read) || n > n_avail - n_read) {
            return false;
        }
        buf.resize(n);
        return n == 0 || ckpt_read(ifs, buf.data(), n, n_read);
    }

    static void ckpt_write(std::ofstream & ofs, const void * src, size_t size, size_t & n_written) {
        ofs.write((const char *) src, size);
        n_written += size;
    }

    template <typename Buf>
    static void ckpt_write_buf(std::ofstream & ofs, const Buf & buf, size_t & n_written) {
        const uint64_t n = buf.size();
        ckpt_write(ofs, &n, sizeof(n), n_written);
        if (n > 0) {
            ckpt_write(ofs, buf.data(), n, n_written);
        }
    }

    // returns false if the appendix could not be written completely
    bool save_slot_checkpoints(const std::string & filepath, const server_slot & slot, size_t & n_written) const {
        n_written = 0;
        if (slot.prompt.checkpoints.empty()) {
            return true;
        }
        std::ofstream ofs(filepath, std::ios::binary | std::ios::app);
        if (!ofs) {
            SLT_WRN(slot, "failed to append context checkpoints to '%s'\n", filepath.c_str());
            return false;
        }
        const uint32_t magic   = SLOT_CKPT_MAGIC;
        const uint32_t version = SLOT_CKPT_VERSION;
        const uint32_t count   = (uint32_t) slot.prompt.checkpoints.size();
        ckpt_write(ofs, &magic,   sizeof(magic),   n_written);
        ckpt_write(ofs, &version, sizeof(version), n_written);
        ckpt_write(ofs, &count,   sizeof(count),   n_written);
        for (const auto & ckpt : slot.prompt.checkpoints) {
            const auto & cur = *ckpt;
            ckpt_write(ofs, &cur.n_tokens, sizeof(cur.n_tokens), n_written);
            ckpt_write(ofs, &cur.pos_min,  sizeof(cur.pos_min),  n_written);
            ckpt_write(ofs, &cur.pos_max,  sizeof(cur.pos_max),  n_written);
            ckpt_write_buf(ofs, cur.data_tgt,  n_written);
            ckpt_write_buf(ofs, cur.data_dft,  n_written);
            ckpt_write_buf(ofs, cur.data_spec, n_written);
        }
        ofs.flush();
        if (!ofs) {
            SLT_WRN(slot, "failed to append context checkpoints to '%s' - the appendix is incomplete\n", filepath.c_str());
            return false;
        }
        SLT_INF(slot, "appended %u context checkpoint(s) (%.3f MiB) to '%s'\n",
                count, (float) n_written / 1024 / 1024, filepath.c_str());
        return true;
    }

    // returns the number of bytes consumed, 0 if there is no usable appendix
    size_t load_slot_checkpoints(const std::string & filepath, size_t offset, server_slot & slot) const {
        std::ifstream ifs(filepath, std::ios::binary | std::ios::ate);
        const size_t file_size = ifs ? (size_t) ifs.tellg() : 0;
        if (!ifs || file_size < offset || !ifs.seekg(offset)) {
            return 0;
        }
        const size_t n_avail = file_size - offset; // bytes after the llama state payload
        size_t n_read = 0;
        uint32_t magic   = 0;
        uint32_t version = 0;
        uint32_t count   = 0;
        if (!ckpt_read(ifs, &magic, sizeof(magic), n_read) || magic != SLOT_CKPT_MAGIC) {
            return 0;
        }
        if (!ckpt_read(ifs, &version, sizeof(version), n_read) || version != SLOT_CKPT_VERSION ||
            !ckpt_read(ifs, &count,   sizeof(count),   n_read)) {
            SLT_WRN(slot, "invalid context checkpoint appendix in '%s' - ignored\n", filepath.c_str());
            return 0;
        }
        std::list<std::shared_ptr<common_prompt_checkpoint>> checkpoints;
        for (uint32_t i = 0; i < count; ++i) {
            auto ckpt = std::make_shared<common_prompt_checkpoint>();
            auto & cur = *ckpt;
            cur.id_task = -1; // not created by a task - marks a checkpoint restored from a slot file
            if (!ckpt_read(ifs, &cur.n_tokens, sizeof(cur.n_tokens), n_read) ||
                !ckpt_read(ifs, &cur.pos_min,  sizeof(cur.pos_min),  n_read) ||
                !ckpt_read(ifs, &cur.pos_max,  sizeof(cur.pos_max),  n_read) ||
                !ckpt_read_buf(ifs, cur.data_tgt,  n_avail, n_read) ||
                !ckpt_read_buf(ifs, cur.data_dft,  n_avail, n_read) ||
                !ckpt_read_buf(ifs, cur.data_spec, n_avail, n_read)) {
                SLT_WRN(slot, "truncated context checkpoint appendix in '%s' - ignored\n", filepath.c_str());
                return 0;
            }
            // a saved checkpoint always holds a target state - an empty blob would roll back without restoring anything
            if (cur.data_tgt.empty()) {
                SLT_WRN(slot, "invalid context checkpoint appendix in '%s' - ignored\n", filepath.c_str());
                return 0;
            }
            checkpoints.push_back(std::move(ckpt));
            if (checkpoints.size() > (size_t) params_base.n_ctx_checkpoints) {
                checkpoints.pop_front();
            }
        }
        // the slot file does not check the draft context - test-load one draft checkpoint, drop the draft data if it does not fit
        if (ctx_dft != nullptr && !checkpoints.empty() && !checkpoints.back()->data_dft.empty()) {
            const bool ok = checkpoints.back()->load_dft(ctx_dft, slot.seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.seq_id, -1, -1);
            if (!ok) {
                SLT_WRN(slot, "draft context checkpoint data in '%s' does not match the draft context - dropped\n", filepath.c_str());
                for (auto & cur : checkpoints) {
                    cur->clear_dft();
                }
            }
        }
        slot.prompt.checkpoints.assign(checkpoints.begin(), checkpoints.end());
        SLT_INF(slot, "restored %zu context checkpoint(s) from '%s'\n", slot.prompt.checkpoints.size(), filepath.c_str());
        return n_read;
    }

    // the live draft state follows the checkpoints: the full draft context and the speculative state
    // the llama state payload holds the target context only
    // the geometry a slot file was written under, beside it: the key this server files a state buffer under. A
    // sidecar rather than a trailer, because a trailer changes the slot file's size and every reader of it - a
    // script, a test, a shipping tool - has its own idea of what that size means. A file whose sidecar is missing
    // (written before this existed, or copied on its own) restores exactly as it always did
    void save_slot_geometry(const std::string & filepath) const {
        std::ofstream ofs(filepath + ".geom", std::ios::binary | std::ios::trunc);

        if (!ofs) {
            return; // no sidecar: the restore falls back to what it always did
        }

        const std::string key = build_prompt_cache_model_key();

        ofs.write(key.data(), (std::streamsize) key.size());
    }

    // the geometry a slot file names, or "" when it has none
    std::string slot_file_geometry(const std::string & filepath) const {
        std::ifstream ifs(filepath + ".geom", std::ios::binary);

        if (!ifs) {
            return std::string();
        }

        std::string key;
        std::getline(ifs, key);

        return key.size() > 4096 ? std::string() : key;
    }

    static constexpr uint32_t SLOT_DRAFT_MAGIC        = 0x54464453; // "SDFT"
    static constexpr uint32_t SLOT_DRAFT_VERSION      = 2; // v2: the half names its cell count
    static constexpr uint32_t SLOT_DRAFT_VERSION_V1   = 1; // v1: no count, so the price comes from the target

    // returns false if the draft state could not be written completely
    bool save_slot_draft(const std::string & filepath, const server_slot & slot, size_t & n_written) const {
        n_written = 0;

        // [draft-price] test hook: darwin's files hold a draft half deeper than the conversation the file names - a
        // turn that ended with the head ahead of the trunk left the draft rows the target never had. No CPU model
        // here has two geometries, so the shape is made inside: add a window of the draft's own rows back into it,
        // the way the L2 draft-row restore does, and the blob then names more cells than the target has tokens
        static const size_t test_dft_deep = []() {
            const char * e = getenv("LLAMA_SERVER_DRAFT_DEEP_TEST");
            return e != nullptr ? (size_t) atoi(e) : 0;
        }();

        if (ctx_dft != nullptr && test_dft_deep > 0) {
            const llama_pos hi = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), slot.seq_id);
            const llama_pos lo = std::max<llama_pos>(0, hi - (llama_pos) test_dft_deep + 1);
            const size_t    sz = llama_state_seq_get_size_span(ctx_dft, slot.seq_id, lo, hi + 1);

            std::vector<uint8_t> buf(sz);

            const bool added = sz > 0
                && llama_state_seq_get_data_span(ctx_dft, buf.data(), sz, slot.seq_id, lo, hi + 1) == sz
                && llama_state_seq_set_data_span(ctx_dft, buf.data(), sz, slot.seq_id) == sz;

            SLT_INF(slot, "test: duplicated the draft's rows [%d, %d) into the draft context: %s\n",
                    lo, hi + 1, added ? "ok" : "refused");
        }

        std::vector<uint8_t> data_dft;
        common_state_buf    data_spec;
        if (ctx_dft != nullptr) {
            data_dft.resize(llama_state_seq_get_size_ext(ctx_dft, slot.seq_id, LLAMA_STATE_SEQ_FLAGS_NONE));
            llama_state_seq_get_data_ext(ctx_dft, data_dft.data(), data_dft.size(), slot.seq_id, LLAMA_STATE_SEQ_FLAGS_NONE);
        }
        common_speculative_get_state(spec.get(), slot.seq_id, data_spec);
        if (data_dft.empty() && data_spec.empty()) {
            return true;
        }
        std::ofstream ofs(filepath, std::ios::binary | std::ios::app);
        if (!ofs) {
            SLT_WRN(slot, "failed to append the draft state to '%s'\n", filepath.c_str());
            return false;
        }
        const uint32_t magic   = SLOT_DRAFT_MAGIC;
        const uint32_t version = SLOT_DRAFT_VERSION;
        // [draft-price] how deep this half is, counted by the memory that holds it: a reader cannot ask a blob it
        // has not read, and the file's target half prices the draft context too shallow whenever the draft is
        // deeper than its own conversation - which is how darwin@1 lost MTP on every restart
        const uint64_t n_cells = ctx_dft != nullptr
            ? (uint64_t) std::max<int64_t>(0, llama_memory_seq_n_cells(llama_get_memory(ctx_dft), slot.seq_id))
            : 0;
        ckpt_write(ofs, &magic,     sizeof(magic),     n_written);
        ckpt_write(ofs, &version,   sizeof(version),   n_written);
        ckpt_write(ofs, &n_cells,   sizeof(n_cells),   n_written);
        ckpt_write_buf(ofs, data_dft,  n_written);
        ckpt_write_buf(ofs, data_spec, n_written);
        ofs.flush();
        if (!ofs) {
            SLT_WRN(slot, "failed to append the draft state to '%s' - the draft state is incomplete\n", filepath.c_str());
            return false;
        }
        SLT_INF(slot, "appended the draft state (%.3f MiB) to '%s'\n", (float) n_written / 1024 / 1024, filepath.c_str());
        return true;
    }

    // returns the number of bytes consumed, 0 if there is no usable draft state
    // the draft starts empty unless the file holds a draft state that fits the draft context
    size_t load_slot_draft(const std::string & filepath, size_t offset, server_slot & slot) const {
        if (ctx_dft != nullptr) {
            llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.seq_id, -1, -1);
        }
        std::ifstream ifs(filepath, std::ios::binary | std::ios::ate);
        const size_t file_size = ifs ? (size_t) ifs.tellg() : 0;
        if (!ifs || file_size < offset || !ifs.seekg(offset)) {
            return 0;
        }
        const size_t n_avail = file_size - offset;
        size_t n_read = 0;
        uint32_t magic   = 0;
        uint32_t version = 0;
        if (!ckpt_read(ifs, &magic, sizeof(magic), n_read) || magic != SLOT_DRAFT_MAGIC) {
            return 0;
        }
        std::vector<uint8_t> data_dft;
        common_state_buf    data_spec;
        uint64_t n_cells = 0;
        if (!ckpt_read(ifs, &version, sizeof(version), n_read) ||
                (version != SLOT_DRAFT_VERSION && version != SLOT_DRAFT_VERSION_V1) ||
                (version == SLOT_DRAFT_VERSION && !ckpt_read(ifs, &n_cells, sizeof(n_cells), n_read)) ||
                !ckpt_read_buf(ifs, data_dft,  n_avail, n_read) ||
                !ckpt_read_buf(ifs, data_spec, n_avail, n_read)) {
            SLT_WRN(slot, "invalid draft state in '%s' - ignored\n", filepath.c_str());
            return 0;
        }
        if (!data_dft.empty()) {
            // [draft-price] grow for the depth the file names before reading the blob: the [draft-restore] grow
            // above is priced from the target's packed tokens, and a draft deeper than its own conversation is
            // then read off the disk only to be refused, which costs the seat its MTP until it re-prefills. A
            // version-1 file names no depth, so it keeps the price the target's tokens gave it
            if (ctx_dft != nullptr && n_cells > 0 && (uint64_t) llama_n_ctx(ctx_dft) < n_cells + 1) {
                const int32_t  n_dft = llama_n_ctx(ctx_dft);
                const uint32_t n_new = pool_pad(n_cells + 1 + slots.size());

                if (llama_set_n_ctx(ctx_dft, n_new)) {
                    SRV_INF("[pool] draft context %d -> %" PRIu32 " cells for '%s' (%" PRIu64 " draft cells)\n",
                            n_dft, n_new, filepath.c_str(), n_cells);
                } else {
                    SLT_WRN(slot, "the draft context is %d cells and '%s' names %" PRIu64 ": its draft state "
                            "will not fit\n", n_dft, filepath.c_str(), n_cells);
                }
            }

            // [draft-price] test hook, as in seq_restore: every CPU model here has one geometry, so a draft half
            // that does not fit its draft context cannot be produced from outside the process any other way
            static const bool test_dft_fail = getenv("LLAMA_SERVER_DRAFT_RESTORE_TEST") != nullptr;
            const size_t n_inst = (ctx_dft == nullptr || test_dft_fail)
                    ? 0 : llama_state_seq_set_data_ext(ctx_dft, data_dft.data(), data_dft.size(), slot.seq_id,
                                                       LLAMA_STATE_SEQ_FLAGS_NONE);
            if (ctx_dft == nullptr || n_inst != data_dft.size()) {
                if (ctx_dft != nullptr) {
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.seq_id, -1, -1);
                }
                SLT_WRN(slot, "draft state in '%s' does not match the draft context - dropped\n", filepath.c_str());
                return n_read;
            }
        }
        if (!data_spec.empty()) {
            common_speculative_set_state(spec.get(), slot.seq_id, data_spec);
        }
        SLT_INF(slot, "restored the draft state (%.3f MiB) from '%s'\n", (float) n_read / 1024 / 1024, filepath.c_str());
        return n_read;
    }

    // [admission] defer the task. The price of serving it is asked when the seat frees up (see
    // admission_rank), not here: a rank is only true at the moment it decides something. The prompt cache's
    // own writes are settled first, so the index a rank is read off is the current one
    void defer_task(server_task && task) {
        if (prompt_cache) {
            prompt_cache->poll_writes();

            // [mover] start this task's read now, not when a seat is next handed over: a deferred task whose
            // record is on disk reads while it waits, and two of them read in parallel instead of one per seat
            // release. load() finds the fetch already there when the task is finally launched
            if (task.type == SERVER_TASK_TYPE_COMPLETION && !task.tokens.empty() && task.fetch_key == 0) {
                const auto * st = prompt_cache->best_for(task.tokens, get_task_lora(task));
                if (st != nullptr && st->spilled() && !st->resident && st->groups.empty()) {
                    prompt_cache->watch_next = task.watch;
                    task.fetch_key = prompt_cache->submit_fetch_key(*st);
                    prompt_cache->watch_next.reset();
                }
            }
        }
        queue_tasks.defer(std::move(task));
    }

    // returns false to decline the task, it is offered again after the decode is done
    bool process_single_task(server_task && task, bool is_yielding) {
        // while yielding, an encode / decode is running and only reading the server state is safe
        if (is_yielding && task.type != SERVER_TASK_TYPE_METRICS && task.type != SERVER_TASK_TYPE_SLOT_GET) {
            SRV_DBG("decoding, decline task, id_task = %d\n", task.id);
            return false;
        }

        struct actx_guard {
            actx_guard(int id, int n) { g_actx_task = id; g_actx_prompt = n; }
            ~actx_guard() { g_actx_task = -1; g_actx_prompt = -1; }
        } actx(task.id, (int) task.tokens.size());

        switch (task.type) {
            case SERVER_TASK_TYPE_COMPLETION:
            case SERVER_TASK_TYPE_INFILL:
            case SERVER_TASK_TYPE_TRANSCRIBE_RT:
            case SERVER_TASK_TYPE_REALTIME:
            case SERVER_TASK_TYPE_EMBEDDING:
            case SERVER_TASK_TYPE_RERANK:
            case SERVER_TASK_TYPE_TTS:
            case SERVER_TASK_TYPE_DECISION:
                {
                    if (task.need_sampling() && !decision.can_generate()) {
                        send_error(task, "This model is a decision model without text generation, use /v1/systemone", ERROR_TYPE_NOT_SUPPORTED);
                        break;
                    }

                    // special case: if input is provided via CLI, tokenize it first
                    // otherwise, no need to tokenize as it's already done inside the HTTP thread
                    if (task.cli) {
                        if (!tokenize_cli_input(task)) {
                            break;
                        }
                    }

                    const int id_task = task.id;

                    // selects the seat and binds a sequence to it. the prompt cache is NOT consulted here:
                    // every check below can still defer this task, and a restore before them installs the
                    // conversation into a seat that is then handed back - see launch_prompt_cache()
                    slot_cache_io cache_io;

                    // [restore-slice] a task whose grouped restore is being filled between decodes owns the seat the
                    // install is writing into: it skips the seat hunt, and the launch below claims the install
                    // rather than starting a new one
                    server_slot * install_slot = resume_install_slot(task);
                    const bool    resuming     = install_slot != nullptr;

                    // [move] a generation moved off its seat that has waited past --slot-resume-after comes before new
                    // work: new prompts would take the cells it is waiting for, and with every seat busy it would
                    // never get them back. New work waits instead, holding only its request
                    if (!resuming && (task.type == SERVER_TASK_TYPE_COMPLETION || task.type == SERVER_TASK_TYPE_INFILL) &&
                            seq_offloaded_aged()) {
                        defer_task(std::move(task));
                        break;
                    }

                    server_slot * slot = install_slot != nullptr ? install_slot : get_available_slot(task, &cache_io);

                    //
                    // slot scheduling logic
                    //

                    if (slot == nullptr) {
                        // if no slot is available, we defer this task for processing later
                        SRV_DBG("no slot is available, defer task, id_task = %d\n", id_task);
                        defer_task(std::move(task));
                        break;
                    }

                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", id_task);
                        defer_task(std::move(task));
                        break;
                    }

                    std::vector<server_slot *> child_slots;
                    if (task.is_parent()) {
                        // try getting free slots for all child tasks
                        size_t n_child_tasks = task.child_tasks.size();
                        child_slots = get_free_slots(n_child_tasks, slot->id);
                        if (child_slots.size() < n_child_tasks) {
                            SRV_DBG("not enough free slots for child tasks, n_free = %zu, n_children = %zu, defer task, id_task = %d\n", child_slots.size(), n_child_tasks, id_task);
                            defer_task(std::move(task));
                            break;
                        }
                    }

                    // the task is not deferred past this point

                    // [respell] before the cache is consulted, so both the restore and the write see the same,
                    // longer prefix: the seat's own conversation or the record it would restore from. A task
                    // resuming its own install was respelled when the install started, and its seat holds no
                    // conversation now to respell against
                    if (!resuming) {
                        respell_prompt(*slot, task);
                    }

                    uint64_t fetch_key = resuming ? task.fetch_key : 0;
                    bool     seat_held = false;

                    if (prompt_cache) {
                        prompt_cache->watch_next = task.watch;
                    }
                    const bool launched = launch_prompt_cache(*slot, task, cache_io, &fetch_key, &seat_held, resuming);
                    if (prompt_cache) {
                        prompt_cache->watch_next.reset();
                    }
                    if (!launched) {
                        // [mover] the record is being read on the mover thread. The seat goes back and the task
                        // waits, carrying the read it waits for: the queue will not hand it a seat until those
                        // bytes are here, and the loop decodes for everyone else in the meantime
                        //
                        // [restore-slice] a grouped install is the other half of that: the seat stays with the task
                        // (its sequence is what is being filled) and the task waits carrying the install's key
                        if (!seat_held && slot->bound()) {
                            slot->seat_release();
                        }
                        task.fetch_key = fetch_key;
                        defer_task(std::move(task));
                        break;
                    }

                    // [hint] the conversation keeps its hint after the seat is given back: the pool's
                    // eviction order reads it (a state that is coming back is worth keeping)
                    if (slot->seq != nullptr) {
                        slot->seq->hint_next_turn_at = task.next_turn_at;
                    }

                    const auto donor = find_donor(*slot, task);

                    if (task.is_parent()) {
                        if (!launch_slots_with_parent_task(*slot, child_slots, std::move(task))) {
                            SRV_ERR("failed to launch slot with parent task, id_task = %d\n", id_task);
                            break; // drop the task
                        }
                    } else if (!launch_slot_with_task(*slot, std::move(task))) {
                        SRV_ERR("failed to launch slot with task, id_task = %d\n", id_task);
                        break; // drop the task
                    }

                    if (donor.id_slot != -1) {
                        const server_slot & slot_donor = *get_slot_by_id(donor.id_slot);

                        SLT_INF(*slot, "waiting for slot %d to process the first %d tokens of the prompt\n", donor.id_slot, donor.n_tokens);
                        SLT_DBG(*slot, "%s", "__TEST_TAG_WAIT_DONOR_SLOT__\n");

                        slot->id_slot_donor  = donor.id_slot;
                        slot->id_task_donor  = slot_donor.task->id;
                        slot->n_tokens_donor = donor.n_tokens;

                        slot->state = SLOT_STATE_WAIT_OTHER;
                    }

                    cache_idle_slots();
                } break;
            case SERVER_TASK_TYPE_CANCEL:
                {
                    // release slot linked with the task id
                    for (auto & slot : slots) {
                        if (slot.task && slot.task->id == task.id_target) {
                            slot.release();
                            break;
                        }
                    }
                    // [seq] or the task is a yielded generation waiting for a seat. Left there it resumes into a
                    // dead connection and holds a seat, and its KV, for the rest of a generation nobody will
                    // read. What it generated so far stays as a finished conversation, like a cancelled seat
                    // keeps its prompt; an offloaded one has nothing to keep.
                    for (auto & s : seqs) {
                        if (s.mid_flight() && s.task->id == task.id_target) {
                            SRV_INF("cancel: dropping suspended task %d (%d tokens in)\n",
                                    task.id_target, s.n_decoded_at_suspend);
                            if (s.offloaded()) {
                                seq_erase(s);
                            } else {
                                s.drop_mid_flight();
                            }
                            break;
                        }
                    }
                } break;
            case SERVER_TASK_TYPE_CONTROL:
                {
                    auto res = std::make_unique<server_task_result_control>();
                    res->id = task.id;

                    server_slot * slot = get_slot_by_cmpl_id(task.params.control_cmpl_id);
                    if (slot == nullptr) {
                        SRV_WRN("control %d on unknown completion id=%s, no live slot\n",
                                (int) task.params.control_action, task.params.control_cmpl_id.c_str());
                        res->success = false;
                        res->message = "no active completion for this id";
                        queue_results.send(std::move(res));
                        break;
                    }

                    if (task.params.control_action == SERVER_CONTROL_ACTION_REASONING_END) {
                        // the budget sampler only exists when reasoning control was armed
                        if (!slot->task->params.sampling.reasoning_control) {
                            res->success = false;
                            res->message = "reasoning control not enabled for this completion";
                            queue_results.send(std::move(res));
                            break;
                        }
                        // act on the live slot mid generation, never defer
                        common_sampler_reasoning_budget_force(slot->smpl.get());
                        res->success = true;
                    } else if (slot->rt) {
                        // a cancel acts now, everything else runs after what is already queued
                        if (task.params.control_action == SERVER_CONTROL_ACTION_RESPONSE_CANCEL) {
                            slot->rt->cancel();
                        } else {
                            slot->rt->push({
                                task.params.control_action,
                                std::move(task.params.control_text),
                                std::move(task.params.control_audio),
                                task.params.control_response,
                            });
                        }
                        slot->audio_wait = false;
                        res->success = true;
                    } else if (task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_APPEND
                            || task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_COMMIT
                            || task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_END) {
                        if (!slot->audio_stream) {
                            res->success = false;
                            res->message = "not a realtime transcription slot";
                        } else {
                            auto * stream = slot->audio_stream.get();
                            if (task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_APPEND) {
                                mtmd_audio_stream_push(stream, task.params.control_audio.data(), task.params.control_audio.size());
                            } else {
                                const int32_t ret = mtmd_audio_stream_flush(stream, task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_END);
                                // a non-final commit completes its item once the rows of its audio are decoded
                                if (ret == 0 && task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_COMMIT) {
                                    slot->audio_commit_rows.push_back(mtmd_audio_stream_get_n_rows_flushed(stream));
                                }
                            }
                            slot->audio_wait = false;
                            res->success = true;
                        }
                    } else {
                        res->success = false;
                        res->message = "unknown control action";
                    }

                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_NEXT_RESPONSE:
                {
                    // do nothing
                } break;
            case SERVER_TASK_TYPE_METRICS:
                {
                    int n_processing_slots = 0;
                    for (server_slot & slot : slots) {
                        if (slot.is_processing()) {
                            n_processing_slots++;
                        }
                    }
                    int64_t prefill_queued[2];
                    prefill_queued_by_class(prefill_queued);
                    SRV_DBG("n_processing_slots = %d\n", n_processing_slots);

                    auto res = std::make_unique<server_task_result_metrics>();
                    res->id                  = task.id;
                    res->n_processing_slots  = n_processing_slots;
                    res->n_tasks_deferred    = queue_tasks.queue_tasks_deferred_size();
                    // [l2-wear] the cache's counters are atomics it owns, so they are copied in where the figures
                    // are read rather than kept up to date in every loop iteration
                    metrics.l2_wear          = prompt_cache ? prompt_cache->wear_snapshot() : server_l2_wear{};
                    rt_refresh(true);
                    res->metrics             = metrics;
                    res->pool_size           = pool_size();
                    res->pool_cells_held     = (uint32_t) pool_cells_held();
                    res->prefill_queued_interactive = prefill_queued[0];
                    res->prefill_queued_batch       = prefill_queued[1];

                    if (prompt_cache && prompt_cache->disk) {
                        res->cache_disk = prompt_cache->disk->get_stats();
                    }

                    if (task.metrics_reset_bucket) {
                        metrics.reset_bucket();
                    }
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_CACHE_PROBE:
                {
                    // [probe] a lookup and nothing else: no cell, no copy, no write (docs/HARNESS-HINTS.md).
                    // Anything that can still go wrong here is answered, not thrown: a probe is the one request
                    // whose failure must never reach the loop's error path
                    try {
                        auto res = std::make_unique<server_task_result_cache_probe>();
                        res->id   = task.id;
                        res->data = cache_probe(task.tokens, task.cache_probe_media);
                        queue_results.send(std::move(res));
                    } catch (const std::exception & e) {
                        auto err = std::make_unique<server_task_result_error>();
                        err->id      = task.id;
                        err->err_msg = std::string("the probe could not be answered: ") + e.what();
                        err->err_type = ERROR_TYPE_SERVER;
                        queue_results.send(std::move(err));
                    }
                } break;
            case SERVER_TASK_TYPE_SLOT_GET:
                {
                    json slots_data = json::array();

                    int n_idle_slots = 0;

                    for (server_slot & slot : slots) {
                        if (!slot.is_processing()) {
                            n_idle_slots++;
                        }

                        slots_data.push_back(slot.to_json(slots_debug == 0));
                    }
                    SRV_DBG("n_idle_slots = %d\n", n_idle_slots);

                    auto res = std::make_unique<server_task_result_slots>();
                    res->id              = task.id;
                    res->slots_data      = std::move(slots_data);
                    res->n_idle_slots    = n_idle_slots;
                    res->pool_size       = pool_size();
                    res->pool_cells_held = (uint32_t) pool_cells_held();

                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_SAVE:
                {
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        defer_task(std::move(task));
                        break;
                    }

                    // [seq] the seat's own sequence is what is saved or restored; a seat without one gets a fresh one
                    if (!seat_ensure_bound(*slot)) {
                        send_error(task, "No sequence id is available for this slot", ERROR_TYPE_SERVER);
                        break;
                    }

                    const int64_t t_start = ggml_time_us();

                    std::string filename = task.slot_action.filename;
                    std::string filepath = task.slot_action.filepath;

                    std::vector<char> packed;
                    try {
                        packed = slot->prompt.tokens.serialize();
                    } catch (const std::exception & err) {
                        send_error(task, err.what(), ERROR_TYPE_NOT_SUPPORTED);
                        break;
                    }

                    GGML_ASSERT(packed.size() % sizeof(llama_token) == 0);
                    const size_t nwrite = llama_state_seq_save_file(
                        ctx_tgt, filepath.c_str(), slot->seq_id,
                        reinterpret_cast<const llama_token *>(packed.data()), packed.size() / sizeof(llama_token));
                    if (nwrite == 0) {
                        send_error(task, "Unable to save slot", ERROR_TYPE_SERVER);
                        break;
                    }

                    size_t nwrite_ckpt = 0;
                    if (!save_slot_checkpoints(filepath, *slot, nwrite_ckpt)) {
                        send_error(task, "Unable to save slot: incomplete context checkpoints", ERROR_TYPE_SERVER);
                        break;
                    }

                    size_t nwrite_dft = 0;
                    if (!save_slot_draft(filepath, *slot, nwrite_dft)) {
                        send_error(task, "Unable to save slot: incomplete draft state", ERROR_TYPE_SERVER);
                        break;
                    }

                    // beside the file: what this file's state layout was, for the next server to compare
                    save_slot_geometry(filepath);

                    const int64_t t_end = ggml_time_us();
                    const double t_save_ms = (t_end - t_start) / 1000.0;

                    auto res = std::make_unique<server_task_result_slot_save_load>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->filename = filename;
                    res->is_save  = true;
                    res->n_tokens = slot->prompt.tokens.size();
                    res->n_bytes  = nwrite + nwrite_ckpt + nwrite_dft;
                    res->t_ms     = t_save_ms;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_RESTORE:
                {
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        defer_task(std::move(task));
                        break;
                    }

                    // [seq] the seat's own sequence is what is saved or restored; a seat without one gets a fresh one
                    if (!seat_ensure_bound(*slot)) {
                        send_error(task, "No sequence id is available for this slot", ERROR_TYPE_SERVER);
                        break;
                    }

                    const int64_t t_start = ggml_time_us();

                    std::string filename = task.slot_action.filename;
                    std::string filepath = task.slot_action.filepath;

                    // a file of another geometry is not a file of this server's: nothing loads, nothing is
                    // removed, and the answer is a skip rather than a failure - "Unable to restore slot" is what a
                    // restore script treats as corruption
                    {
                        const std::string theirs = slot_file_geometry(filepath);
                        const std::string mine   = build_prompt_cache_model_key();

                        if (!theirs.empty() && theirs != mine) {
                            SLT_WRN(*slot, "'%s' was written under another geometry (%s; this server is %s): not "
                                    "restored, and not removed\n", filepath.c_str(), theirs.c_str(), mine.c_str());

                            auto res = std::make_unique<server_task_result_slot_save_load>();
                            res->id       = task.id;
                            res->id_slot  = id_slot;
                            res->filename = filename;
                            res->is_save  = false;
                            res->n_tokens = 0;
                            res->n_bytes  = 0;
                            res->t_ms     = 0.0;
                            queue_results.send(std::move(res));
                            break;
                        }
                    }

                    size_t nread = 0;
                    try {
                        size_t n_packed = 0;
                        llama_tokens packed;
                        nread = llama_state_seq_load_file(ctx_tgt, filepath.c_str(), slot->seq_id, nullptr, 0, &n_packed);
                        if (nread != 0) {
                            // [pool-restore] the probe said how many tokens the file holds; the elastic pool starts at
                            // its floor and state_read_meta finds every cell or fails, so make the room first, the
                            // way a prompt-cache restore does. Measured 2026-09-17: every restart's slot restore
                            // failed with "No available space in KV cache" against a 2048-cell pool.
                            if (!pool_room_for_tokens(*slot, n_packed, "a slot file coming back")) {
                                throw std::runtime_error("No available space in KV cache for the slot file");
                            }
                            // [draft-restore] the draft context has its own cells, and the file's state needs as
                            // many as the conversation it holds. The pool grew for the file above; the draft was
                            // not in lockstep with it (pool_resize grows it only when it sits at exactly the pool's
                            // size, and pool_grow_cost prices it only then), so nothing grew it, and
                            // state_read_meta finds every cell or fails - the slot's checkpoints and its draft state
                            // were then dropped as "does not match the draft context", on every restart of a slot
                            // whose conversation is longer than the draft's context. Grow it for what the file
                            // holds, before either is read
                            if (ctx_dft != nullptr && (size_t) llama_n_ctx(ctx_dft) < n_packed + 1) {
                                const int32_t  n_dft = llama_n_ctx(ctx_dft);
                                const uint32_t n_new = pool_pad(n_packed + 1 + slots.size());

                                if (llama_set_n_ctx(ctx_dft, n_new)) {
                                    SRV_INF("[pool] draft context %d -> %u cells for the slot file '%s'\n",
                                            (int) n_dft, n_new, filepath.c_str());
                                } else {
                                    SLT_WRN(*slot, "the draft context is %d cells and '%s' holds %zu: its draft "
                                            "state will not fit\n", (int) n_dft, filepath.c_str(), n_packed);
                                }
                            }
                            packed.resize(std::max<size_t>(1, n_packed));
                            nread = llama_state_seq_load_file(ctx_tgt, filepath.c_str(), slot->seq_id, packed.data(), packed.size(), &n_packed);
                        }
                        if (nread == 0) {
                            throw std::runtime_error("No available space in KV cache or invalid slot save file");
                        }
                        packed.resize(n_packed);

                        server_tokens restored = server_tokens::deserialize(packed, mctx != nullptr);

                        if (restored.size() > (size_t) slot->n_ctx) {
                            throw std::runtime_error("Restored prompt does not fit in the slot context");
                        }

                        if (!restored.validate(ctx_tgt)) {
                            throw std::runtime_error("Invalid tokens in slot save file");
                        }

                        slot->prompt.clear();
                        slot->prompt.tokens = std::move(restored);
                    } catch (const std::exception & err) {
                        slot->prompt_clear();
                        send_error(task, std::string("Unable to restore slot: ") + err.what(), ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }

                    // nread is the end offset of the llama state payload within the file
                    const size_t nread_ckpt = load_slot_checkpoints(filepath, nread, *slot);
                    const size_t nread_dft  = load_slot_draft(filepath, nread + nread_ckpt, *slot);

                    const int64_t t_end = ggml_time_us();
                    const double t_restore_ms = (t_end - t_start) / 1000.0;

                    auto res = std::make_unique<server_task_result_slot_save_load>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->filename = filename;
                    res->is_save  = false;
                    res->n_tokens = slot->prompt.tokens.size();
                    res->n_bytes  = nread + nread_ckpt + nread_dft;
                    res->t_ms     = t_restore_ms;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_ERASE:
                {
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        defer_task(std::move(task));
                        break;
                    }

                    // Erase token cache
                    const size_t n_erased = slot->prompt.tokens.size();

                    if (slot->bound()) {
                        slot->prompt_clear();
                    }

                    auto res = std::make_unique<server_task_result_slot_erase>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->n_erased = n_erased;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_GET_LORA:
                {
                    // TODO @ngxson : make lora_adapters a dedicated member of server_context
                    auto & loras = params_base.lora_adapters;
                    auto res = std::make_unique<server_task_result_get_lora>();
                    res->id = task.id;
                    for (size_t i = 0; i < loras.size(); ++i) {
                        auto & lora = loras[i];
                        std::string alora_invocation_string = "";
                        const uint64_t n_alora_tokens = llama_adapter_get_alora_n_invocation_tokens(lora.ptr);
                        llama_tokens alora_invocation_tokens;
                        if (n_alora_tokens) {
                            const llama_token * alora_tokens = llama_adapter_get_alora_invocation_tokens(lora.ptr);
                            for (uint64_t j = 0; j < n_alora_tokens; ++j) {
                                alora_invocation_string += common_token_to_piece(vocab, alora_tokens[j]);
                                alora_invocation_tokens.push_back(alora_tokens[j]);
                            }
                        }
                        res->loras.push_back(server_task_result_get_lora::lora{
                            lora,
                            alora_invocation_string,
                            alora_invocation_tokens,
                        });
                    }
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SET_LORA:
                {
                    auto new_loras = construct_lora_list(task.set_lora);
                    // logging
                    for (size_t i = 0; i < new_loras.size(); ++i) {
                        SRV_TRC("set lora adapter idx=%zu scale=%f\n", i, new_loras[i].scale);
                    }
                    // TODO @ngxson : make lora_adapters a dedicated member of server_context
                    params_base.lora_adapters = new_loras;
                    auto res = std::make_unique<server_task_result_apply_lora>();
                    res->id = task.id;
                    queue_results.send(std::move(res));
                } break;
        }

        return true;
    }

    // templates, not std::function: a capturing lambda wider than two pointers would be heap-allocated per call
    template <typename F>
    void iterate(std::deque<server_slot> & slots, F && callback) {
        for (int pass = 0; pass < 2; ++pass) {
            for (auto & slot : slots) {
                const bool is_child = slot.is_processing() && slot.task->is_child();
                if (is_child != (pass == 1)) {
                    continue;
                }
                try {
                    callback(slot);
                } catch (const std::exception & e) {
                    SLT_ERR(slot, "got exception: %s\n", e.what());
                    send_error(slot, std::string("got exception: ") + e.what(), ERROR_TYPE_SERVER);
                    slot.release();
                }
            }
        }
    }

    template <typename F>
    void iterate(std::vector<server_slot *> & slots, F && callback) {
        for (auto & slot : slots) {
            try {
                callback(*slot);
            } catch (const std::exception & e) {
                SLT_ERR(*slot, "got exception: %s\n", e.what());
                send_error(*slot, std::string("got exception: ") + e.what(), ERROR_TYPE_SERVER);
                slot->release();
            }
        }
    }

    void abort_all_slots(const std::string & reason) {
        for (auto & slot : slots) {
            if (slot.is_processing()) {
                send_error(slot, reason, ERROR_TYPE_SERVER);
                slot.release();

                // the failed batch may not have reached the memory, so the cached prompt cannot be trusted
                slot.prompt_clear();
            }
        }
        // [seq] yielded generations were waiting on these same seats; the failure that
        // emptied them is theirs too, and a dropped entry would be a client waiting forever
        for (auto * s : seq_mid_flight(/*resident_only*/ false)) {
            send_error(*s->task, reason, ERROR_TYPE_SERVER);
            if (s->offloaded()) {
                seq_erase(*s);
            } else {
                s->drop_mid_flight();
            }
        }
    }

    // @ngxson : for debugging only
    int64_t t_pre_decode  = 0;
    int64_t t_decode      = 0;
    int64_t t_post_decode = 0;
    int64_t t_sampl       = 0;
    int64_t n_pre_decode  = 0;
    int64_t n_decode      = 0;
    int64_t n_post_decode = 0;
    int64_t n_sampl       = 0;

    // [spec-cost] the measured price of a round, and the draft time of the round in flight: the draft happens
    // before the batch is built, and it joins the verify time where the round is priced
    server_round_cost round_cost;
    float             t_draft_ms = 0.0f;
// #define DEBUG_TIMINGS
#ifdef DEBUG_TIMINGS
    struct scoped_timer {
        int64_t & t;
        int64_t & n;
        int64_t t_start;
        scoped_timer(int64_t & t_, int64_t & n_) : t(t_), n(n_) {
            t_start = ggml_time_us();
        }
        ~scoped_timer() {
            t += ggml_time_us() - t_start;
            n++;
        }
    };
#else
    struct scoped_timer {
        scoped_timer(int64_t &, int64_t &) {}
        ~scoped_timer() {}
    };
#endif

    // fill slot.inp_embd with the next rows of the audio stream
    // returns false if the slot has nothing to decode now
    bool slot_audio_step(server_slot & slot) {
        if (!slot.inp_embd.empty()) {
            return true; // rows from a previous step, not decoded yet
        }

        const int32_t n = mtmd_audio_stream_step(slot.audio_stream.get(), slot.sampled);

        // complete the commits whose rows have their text sampled, before the new rows: their text goes to the next item
        const int64_t n_rows = mtmd_audio_stream_get_n_rows(slot.audio_stream.get());
        while (!slot.audio_commit_rows.empty() && slot.audio_commit_rows.front() <= n_rows) {
            slot.audio_commit_rows.pop_front();
            auto res = std::make_unique<server_task_result_cmpl_partial>();
            res->id                   = slot.task->id;
            res->index                = slot.task->index;
            res->n_decoded            = slot.stats.n_gen;
            res->n_prompt_tokens      = slot.task->n_tokens();
            res->res_type             = slot.task->params.res_type;
            res->oaicompat_model      = slot.task->params.oaicompat_model;
            res->oaicompat_cmpl_id    = slot.task->params.oaicompat_cmpl_id;
            res->audio_commit_drained = true;
            queue_results.send(std::move(res));
        }

        if (n > 0) {
            // new sequence (e.g. live ASR restart): drop the old one, the text goes on in a new line
            if (mtmd_audio_stream_is_seq_start(slot.audio_stream.get())) {
                slot.prompt_clear();
                if (slot.n_sent_text > 0) {
                    completion_token_output sep;
                    sep.tok          = LLAMA_TOKEN_NULL;
                    sep.text_to_send = "\n";
                    slot.generated.append(common_chat_input(sep.text_to_send));
                    slot.n_sent_text += sep.text_to_send.size();
                    send_partial_response(slot, sep, false);
                }
            }
            const float * rows = mtmd_audio_stream_get_output_embd(slot.audio_stream.get());
            slot.inp_embd.assign(rows, rows + (size_t) n * batch.n_embd);
            slot.audio_wait = false;
            return true;
        }
        if (n == 0) {
            slot.audio_wait = true;
            return false;
        }
        if (n == -2) {
            send_error(slot, "audio stream error", ERROR_TYPE_SERVER);
            slot.release();
            return false;
        }

        // end of stream
        slot.stop           = STOP_TYPE_EOS;
        slot.has_next_token = false;
        slot.print_timings();
        send_final_response(slot);
        slot.release();
        return false;
    }

    // hand the KV rows a seat has just finished prefilling to the disk writer while its request runs; the call
    // follows a decoded view, so the rows are whole. The writer is the cache's one thread: a full permit skips
    // the chunk rather than making the request wait for it
    void prompt_write_through_slot(server_slot & slot, bool force, bool at_reply_end = false) {
        if (!prompt_cache || slot.seq_id < 0 || !slot.task ||
            slot.task->type != SERVER_TASK_TYPE_COMPLETION || !slot.task->params.cache_prompt) {
            return;
        }

        // [hold-tip] the end of a turn writes nothing: the state the record would carry is the one the next turn
        // supersedes, and a state that only leaves this seat with the conversation is written when it does (an
        // eviction, the idle clock, an unload, a shutdown). A turn that is not a reply's end - a chunk, a flush -
        // keeps its write, and a conversation with media has no grouped form to hold
        if (at_reply_end && prompt_cache->hold_tip && !slot.prompt.tokens.has_media()) {
            SLT_DBG(slot, "%s", "holding the tip state in RAM (--cache-tier-hold-tip)\n");
            return;
        }

        if (prompt_cache->wt_tokens <= 0 && !(prompt_cache->record_grouped && force)) {
            // --cache-tier-wt-tokens 0 is "never", and `force` means "ignore the boundary", not "ignore the policy":
            // the end of a reply is still a turn. With the grouped record shape that turn's snapshot is the row
            // groups write-through would have written; with the whole shape the edge that drops it writes it
            return;
        }

        // the prefix the state covers: positions run 0..n-1 through a prefill, and the prompt is the shorter
        // of the two when the seat's KV holds rows past what it has been asked to write
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.seq_id);
        const int       n       = wt_tokens_held(slot.prompt.tokens, pos_max);

        // a grouped snapshot describes whole windows, so the seat's cursor is a group boundary: the rows between it
        // and the tip stay in the seat until the next one, and the written point must not claim them. The windows
        // span *positions* while the record's token cut is by index: past a media chunk the cursor counts positions
        // and a record is cut only at the tip. A windowed cache reporting its lowest retained row above 0 is not a gap.
        const bool grouped = prompt_cache->groups_enabled(ctx_tgt);
        const bool media   = slot.prompt.tokens.has_media();
        const int  n_pos   = wt_pos_of(slot.prompt.tokens, n);
        if (!grouped) {
            slot.wt_groups.clear();
            slot.wt_draft_groups.clear();
        }

        // auto (-1) is on only where the boundary can be priced, and pricing it means row groups: the rows are
        // the part a snapshot writes once, and the whole-state form has no such term. A model that cannot be
        // grouped - sliding-window, multimodal, a store that would not open - keeps `--cache-tier-wt-tokens 0` behaviour
        if (prompt_cache->wt_auto && !grouped) {
            return;
        }

        if (prompt_cache->take_wt_chunk_failure(slot.seq_id)) {
            // a chunked snapshot's rows did not reach the store, so the ids the seat holds name nothing: the list
            // starts over rather than writing a record that points at them
            SLT_WRN(slot, "%s", "a chunk did not land, forgetting the group list\n");

            slot.wt_groups.clear();
            slot.wt_draft_groups.clear();
            slot.wt_n_tokens = 0;
        }

        // the two cursors describe one written point, so they have to agree: rows past the last boundary are not
        // a window and are not in the list, so the test is the floor, not equality. A list that drifted off the
        // cursor names another conversation's rows at these positions: drop it, at the cost of a re-extraction
        if (grouped && slot.wt_groups.size() != (size_t) slot.wt_n_tokens / (size_t) prompt_cache->group_tokens) {
            SLT_TRC(slot, "write-through cursor %d tokens does not match %zu group(s), forgetting the group list\n",
                    slot.wt_n_tokens, slot.wt_groups.size());
            slot.wt_groups.clear();
            slot.wt_draft_groups.clear();
        }

        // [wear] --cache-tier-record-at-tip: the forced record of a finished reply covers the conversation's tip, tail
        // rows and all, so the release that follows it a second later has a file to adopt instead of writing the same
        // state again. A boundary crossed mid-prefill keeps the window-aligned shape - a tail written there would be
        // rewritten at the next boundary, which is wear for nothing
        // [tip] --cache-tier-tip-records: the reply's own record reaches the tip when the write budget has room
        const bool tip_now = force && at_reply_end && !prompt_cache->record_at_tip && slot.wt_n_recorded < n &&
                             prompt_cache->tip_allowed();
        const bool takeover = force && at_reply_end && !slot.takeover_owner.empty();
        // a media record is cut only at the tip, so a forced write of one goes there
        const bool at_tip = (prompt_cache->record_at_tip && force) || tip_now || takeover || (media && force);

        if (media && force && !takeover && slot.wt_n_recorded >= n) {
            return;
        }

        const int n_snap = grouped && !at_tip && !media
            ? (n / prompt_cache->group_tokens) * prompt_cache->group_tokens
            : n;
        const int snap_pos = grouped && !at_tip
            ? (n_pos / prompt_cache->group_tokens) * prompt_cache->group_tokens
            : n_pos;

        if (!force && snap_pos - slot.wt_n_tokens < prompt_cache->wt_tokens) {
            return;
        }

        // [wear] --cache-tier-wt-delay: the record waits, and a newer one replaces it and restarts its clock. What is
        // held is a length and a deadline, never staged bytes: the state stays in the seat's KV, so the permit is
        // untouched while it waits and the write that finally runs covers the whole wait at once. A forced write
        // is the one each reply makes at its end, and it waits too: only an eviction or a shutdown flushes at
        // once, and neither comes through here
        if (prompt_cache->wt_delay_ms > 0) {
            const int64_t now = ggml_time_ms();

            if (n_snap > slot.wt_pending_tokens) {
                slot.wt_pending_tokens = n_snap;
                slot.wt_pending_due_ms = now + prompt_cache->wt_delay_ms;
            }

            if (now < slot.wt_pending_due_ms) {
                return;
            }
        }

        slot.wt_pending_tokens = 0;
        slot.wt_pending_due_ms = 0;

        size_t staged     = 0;
        int    chosen_ckpt = 0;
        const int64_t t_wt0 = ggml_time_us();

        if (grouped) {
            // one call never covers more than a chunk of the conversation's windows: a seat whose list is behind
            // its KV (a whole-state restore, a dropped list) has every window in between left to re-hash, and that
            // copy is the size of the conversation. The walk continues at the next pass, or the next request
            const int chunk_windows = prompt_cache->wt_chunk_windows(ctx_tgt, slot.seq_id);

            std::vector<cache_group_id> groups;
            std::vector<cache_group_id> draft_groups;
            server_prompt_cache::wt_record rec;
            rec.n_recorded = slot.wt_n_recorded;

            if (takeover) {
                prompt_cache->next_release = { slot.takeover_owner, slot.takeover_record };
            }

            staged = prompt_cache->write_through_groups(
                slot.prompt, n_snap, slot.wt_groups, ctx_tgt, slot.spec_off ? nullptr : ctx_dft, slot.seq_id, groups,
                /*tail*/ at_tip, chunk_windows, slot.wt_n_whole, slot.wt_draft_groups, &draft_groups, &rec,
                tip_now ? L2_WEAR_TIP : L2_WEAR_PER_TURN, prompt_cache->ckpt_tokens, slot.wt_ckpt_depth, &chosen_ckpt);

            if (staged > 0 && chosen_ckpt > 0) {
                slot.wt_ckpt_depth = chosen_ckpt;   // the interval counts from the state that went in
            }

            prompt_cache->next_release = {};
            if (takeover && staged > 0 && rec.written) {
                slot.takeover_owner.clear();
                slot.takeover_record.clear();
            }

            if (staged > 0) {
                slot.wt_groups       = std::move(groups);
                slot.wt_draft_groups = std::move(draft_groups);
                if (rec.written) {
                    slot.wt_n_recorded = rec.n_recorded;
                    if (takeover) {
                        slot.wt_tip_at = rec.n_recorded;
                    }
                } else if (at_tip && slot.seq != nullptr) {
                    slot.seq->pieces_owed = true;
                }
            }
        } else {
            // [shard] --cache-tier-peer-whole: a takeover's reply ends in a record here whatever the write-through
            // policy, and once it lands the old owner is told to drop its copy, as the grouped branch does
            const bool whole_takeover = takeover && prompt_cache->peer_whole;
            if (whole_takeover) {
                prompt_cache->next_release = { slot.takeover_owner, slot.takeover_record };
            }

            staged = prompt_cache->write_through(slot.prompt, n_snap, ctx_tgt, ctx_dft, slot.seq_id,
                                                 prompt_cache->ckpt_tokens, slot.wt_ckpt_depth, &chosen_ckpt,
                                                 /*from_seat*/ whole_takeover);
            if (staged > 0 && chosen_ckpt > 0) {
                slot.wt_ckpt_depth = chosen_ckpt;
            }

            if (whole_takeover) {
                prompt_cache->next_release = {};
                if (staged > 0) {
                    slot.takeover_owner.clear();
                    slot.takeover_record.clear();
                }
            }
        }

        if (staged == 0) {
            return;
        }

        // a chunk covers fewer windows than the call asked for, so what was written is where the list ended up
        slot.wt_n_tokens = grouped
            ? (int) slot.wt_groups.size() * prompt_cache->group_tokens
            : n_snap;
        if (grouped) {
            // what this pass saw whole is the next pass's backlog; a pass that staged nothing keeps the old line,
            // so its windows still count as the backlog rather than as fresh ones
            slot.wt_n_whole = snap_pos / prompt_cache->group_tokens;
        }

        SLT_INF(slot, "wrote through %d tokens (%.3f MiB) to the disk cache, staged in %.1f ms\n", slot.wt_n_tokens,
                staged / (1024.0 * 1024.0), (ggml_time_us() - t_wt0) / 1000.0);
    }

    void prompt_write_through() {
        if (!prompt_cache) {
            return;
        }

        // one idle conversation's walk advances one chunk per pass, beside the seats' own snapshots: the pass is
        // already paid for and the chunk is bounded. It runs with --cache-tier-wt-tokens 0 too, because it is what
        // finishes a finished conversation's list, and cache_idle_slots leaves that sequence's cells for the walk
        for (auto * s : seq_evictable()) {
            if (seq_walk_pending(*s) && prompt_walk_idle(*s)) {
                break;
            }
        }

        // --cache-tier-wt-tokens 0 is "never": no chunk, no record. Row groups used to keep the writer alive on their
        // own, and a cadence of 0 is a boundary every pass crosses, so the tier wrote a record per pass with
        // write-through nominally off
        if (prompt_cache->wt_tokens <= 0) {
            return;
        }

        for (auto & slot : slots) {
            if (slot.state == SLOT_STATE_PROCESSING_PROMPT) {
                prompt_write_through_slot(slot, /*force*/ false);
            }
        }

        prompt_write_pending();
    }

    // [wear] the held write-through records whose clock has run out. A seat that has finished its prefill is
    // decoding, and no prompt batch runs to carry the write, so this is asked once per pass and not only after a
    // batch: without it --cache-tier-wt-delay would hold a record until the conversation's next turn
    void prompt_write_pending() {
        if (!prompt_cache || prompt_cache->wt_delay_ms <= 0) {
            return;
        }

        const int64_t now = ggml_time_ms();

        for (auto & slot : slots) {
            if (slot.wt_pending_tokens <= 0 || now < slot.wt_pending_due_ms) {
                continue;
            }
            // forced: the decision was taken when the record was held, and the seat's state has only grown since
            prompt_write_through_slot(slot, /*force*/ true);
        }
    }

    // [wear] the safety net behind write-on-evict: a conversation that is only in the RAM tier and has not been
    // touched for long enough is written down. Its home is a cache entry, not a sequence - once a seat is taken
    // from it the conversation lives in `states` - so that is what this walks. An eviction writes a conversation
    // that is pushed out; this covers the one that is never pushed out and never comes back either
public:
    // [tip] whether a pass would write an idle conversation's tip record now (the queue's periodic wake, loop thread)
    bool tip_idle_due() {
        if (!prompt_cache || !prompt_cache->tip_records) {
            return false;
        }
        const int64_t now = ggml_time_us();
        for (auto * s : seq_evictable()) {
            if (s->seq_id < 0 || s->t_last_used <= 0 || now - s->t_last_used < prompt_cache->tip_idle_us) {
                continue;
            }
            const int recorded = s->slot != nullptr ? s->slot->wt_n_recorded : s->wt_n_recorded;
            if (recorded < seq_prompt(*s).n_tokens()) {
                return true;
            }
        }
        return false;
    }

private:
    // [tip] a conversation that sits in its sequence after its reply has its newest record below the tip (the
    // reply-end record stops at a window, or --cache-tier-record-tokens skipped it). Once it has been idle a while it
    // gets a record at the tip, if the budget has room: another box can then continue it without a re-prefill
    void prompt_tip_idle() {
        if (!prompt_cache || !prompt_cache->tip_records || !prompt_cache->groups_enabled(ctx_tgt)) {
            return;
        }

        const int64_t now = ggml_time_us();

        for (auto * s : seq_evictable()) {
            if (s->seq_id < 0 || s->t_last_used <= 0 || now - s->t_last_used < prompt_cache->tip_idle_us) {
                continue;
            }

            const auto & prompt = seq_prompt(*s);
            if (prompt.tokens.empty()) {
                continue;
            }

            const int recorded = s->slot != nullptr ? s->slot->wt_n_recorded : s->wt_n_recorded;
            const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), s->seq_id);
            const int n = wt_tokens_held(prompt.tokens, pos_max);

            if (n <= 0 || recorded >= n || !prompt_cache->tip_allowed()) {
                continue;
            }

            if (seq_write_tip(*s, L2_WEAR_TIP) > 0) {
                break; // one per pass
            }
        }
    }

    // a record at the conversation's tip from an idle sequence, outside any budget check: the caller decided. The
    // cursors move on a write; 0 = nothing staged (the record is there already, or could not be)
    size_t seq_write_tip(server_sequence & seq, int trigger, bool * wrote_record = nullptr, bool whole_ok = false) {
        server_sequence * s = &seq;
        auto & prompt = const_cast<server_prompt &>(seq_prompt(*s));

        int & recorded = s->slot != nullptr ? s->slot->wt_n_recorded : s->wt_n_recorded;
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), s->seq_id);
        const int n = wt_tokens_held(prompt.tokens, pos_max);

        if (n <= 0 || recorded >= n) {
            return 0;
        }

        // [shard] --cache-tier-peer-whole: a model with no row groups writes its tip as one whole-state record
        if ((prompt_cache->peer_whole || whole_ok) && !prompt_cache->groups_enabled(ctx_tgt)) {
            if (prompt.tokens.has_media()) {
                return 0;
            }
            int & depth_w = s->slot != nullptr ? s->slot->wt_ckpt_depth : s->wt_ckpt_depth;
            int   chosen  = 0;
            const size_t staged = prompt_cache->write_through(prompt, n, ctx_tgt, ctx_dft, s->seq_id,
                                                              prompt_cache->ckpt_tokens, depth_w, &chosen,
                                                              /*from_seat*/ true, trigger);
            if (staged == 0) {
                return 0;
            }
            if (chosen > 0) {
                depth_w = chosen;
            }
            recorded = n;
            (s->slot != nullptr ? s->slot->wt_n_tokens : s->wt_n_tokens) = n;
            if (wrote_record) {
                *wrote_record = true;
            }
            return staged;
        }

        const int gt = prompt_cache->group_tokens;
        auto & groups  = s->slot != nullptr ? s->slot->wt_groups : s->wt_groups;
        auto & written = s->slot != nullptr ? s->slot->wt_n_tokens : s->wt_n_tokens;
        auto & dgroups = s->slot != nullptr ? s->slot->wt_draft_groups : s->wt_draft_groups;
        int  & depth   = s->slot != nullptr ? s->slot->wt_ckpt_depth : s->wt_ckpt_depth;

        if (groups.size() != (size_t) written / (size_t) gt) {
            groups.clear();
            dgroups.clear();
        }

        std::vector<cache_group_id> out;
        std::vector<cache_group_id> out_draft;
        server_prompt_cache::wt_record rec;
        rec.n_recorded = recorded;
        int chosen = 0;

        const int n_pos = wt_pos_of(prompt.tokens, n);

        const size_t staged = prompt_cache->write_through_groups(prompt, n, groups, ctx_tgt, ctx_dft, s->seq_id,
                out, /*tail*/ true, 0, n_pos / gt, dgroups, &out_draft, &rec, trigger, prompt_cache->ckpt_tokens,
                depth, &chosen);

        // a refused write is asked again next pass; a written one moves the cursors and the record point
        if (staged == 0) {
            recorded = n; // nothing to write: the record is there, or cannot be
            return 0;
        }
        if (chosen > 0) {
            depth = chosen;
        }
        groups  = std::move(out);
        dgroups = std::move(out_draft);
        written = (int) groups.size() * gt;
        recorded = rec.written ? rec.n_recorded : recorded;
        if (s->slot != nullptr) {
            s->slot->wt_n_whole = n_pos / gt;
        } else {
            s->wt_n_whole = n_pos / gt;
        }
        if (wrote_record != nullptr) {
            *wrote_record = rec.written;
        }
        if (!rec.written) {
            s->pieces_owed = true;
        }

        SRV_INF(" - L2: tip record of an idle conversation, %d tokens (%.3f MiB staged)\n", n, staged / (1024.0 * 1024.0));

        return staged;
    }

    // [shard] --cache-tier-peer-fallback: the owner did not take a forward (down, timed out, refused). This box clears the
    // owner, drops the cursor that named the owner's groups and writes the conversation here at its tip, counted in
    // the wear like any tip. A seat still running keeps going and its next writes land here
    std::map<int, int> fwd_fallback_tries;

    void prompt_fwd_fallback() {
        if (!prompt_cache || !prompt_cache->peer_fallback) {
            return;
        }

        if (!prompt_cache->fwd_fallback_uids.empty()) {
            const auto uids = std::move(prompt_cache->fwd_fallback_uids);
            prompt_cache->fwd_fallback_uids.clear();

            for (const auto uid : uids) {
                for (auto & st : prompt_cache->states) {
                    if (st.uid != uid || st.writing || !st.resident) {
                        continue;
                    }
                    const size_t staged = prompt_cache->spill(st, /*release_ram*/ true, L2_WEAR_EVICT);
                    SRV_INF(" - L2: writing %d tokens here after their owner did not take them (%.1f MiB staged)\n",
                            (int) st.prompt.n_tokens(), staged / (1024.0 * 1024.0));
                }
            }
        }

        auto & pend = prompt_cache->fwd_fallback_seqs;

        for (auto it = pend.begin(); it != pend.end();) {
            server_sequence * s = nullptr;
            for (auto & q : seqs) {
                if (q.seq_id == *it) {
                    s = &q;
                    break;
                }
            }

            if (s == nullptr) {
                it = pend.erase(it);
                continue;
            }

            auto & prompt = const_cast<server_prompt &>(seq_prompt(*s));

            if (!prompt.owner.empty()) {
                const std::string was = prompt.owner;
                prompt_cache->note_owner_now(prompt.tokens, was);
                prompt.owner.clear();

                if (s->slot != nullptr) {
                    s->slot->wt_groups.clear();
                    s->slot->wt_draft_groups.clear();
                    s->slot->wt_n_tokens   = 0;
                    s->slot->wt_n_recorded = 0;
                } else {
                    s->wt_groups.clear();
                    s->wt_draft_groups.clear();
                    s->wt_n_tokens   = 0;
                    s->wt_n_recorded = 0;
                }

                SRV_WRN(" - L2: the owner %s did not take a forward of %d tokens: this box owns the conversation now "
                        "and writes it here (X-Cache-Owner-Now)\n", was.c_str(), prompt.n_tokens());
            }

            if (s->offloaded()) {
                it = pend.erase(it);
                continue;
            }

            if (seq_running(*s) || s->mid_flight() || seq_installing(*s) ||
                (!prompt_cache->groups_enabled(ctx_tgt) && !prompt_cache->peer_whole) || prompt.tokens.has_media()) {
                ++it;
                continue;
            }

            bool rec = false;
            prompt_cache->next_tip_adoptable = true;
            const size_t staged = seq_write_tip(*s, L2_WEAR_TIP, &rec);
            prompt_cache->next_tip_adoptable = false;
            int &        recorded = s->slot != nullptr ? s->slot->wt_n_recorded : s->wt_n_recorded;

            if (staged == 0) {
                // the writer refused it this pass (a full permit): asked again, never left only in RAM unsaid
                recorded = 0;
                if (++fwd_fallback_tries[*it] == 200) {
                    SRV_WRN(" - L2: the fallback record of %d tokens is still refused after 200 passes\n",
                            prompt.n_tokens());
                }
                ++it;
                continue;
            }

            if (!rec) {
                ++it;   // a rows-only piece of a record over the stage cap: the next pass continues it
                continue;
            }
            (s->slot != nullptr ? s->slot->wt_tip_at : s->wt_tip_at) = recorded;
            SRV_INF(" - L2: fallback record of %d tokens here (%.1f MiB staged)\n", prompt.n_tokens(),
                    staged / (1024.0 * 1024.0));
            fwd_fallback_tries.erase(*it);
            it = pend.erase(it);
        }
    }

    void prompt_idle_write() {
        prompt_fwd_fallback();
        prompt_tip_idle();

        if (prompt_cache && prompt_cache->ram_first) {
            prompt_cache->follow_free_memory(ggml_time_ms());
            prompt_ram_first_checkpoint();
            return;
        }

        if (!prompt_cache || prompt_cache->idle_write_ms <= 0) {
            return;
        }

        const int64_t now_ms = ggml_time_ms();

        for (auto & state : prompt_cache->states) {
            // only what the disk does not hold yet, and only what nothing is reading or writing right now
            if (!state.resident || state.writing || state.spilled() || state.from_peer) {
                continue;
            }
            if (state.prompt.tokens.empty()) {
                continue;
            }
            if (state.t_last_used > 0 && now_ms - state.t_last_used / 1000 < prompt_cache->idle_write_ms) {
                continue; // still warm: the next turn may take it from RAM, which is cheaper than either write
            }
            // and not one the disk was already found to cover whole: there is nothing to write, and asking again on
            // every pass costs a covered_by() over the tier and a log line for an answer that cannot have changed
            if (state.disk_covered >= (int) state.prompt.tokens.size()) {
                continue;
            }

            const size_t flushed = prompt_cache->spill(state, /*release_ram*/ true, L2_WEAR_IDLE);

            if (flushed > 0) {
                SRV_INF(" - L2: a conversation of %d tokens was idle with no record: wrote it to the disk tier "
                        "(%.3f MiB)\n", (int) state.prompt.tokens.size(), flushed / (1024.0 * 1024.0));
            }
        }
    }

public:
    // [ram-first] whether a pass would write a checkpoint now: a quiet server has nothing else running the loop
    bool ram_first_due() {
        if (!prompt_cache || !prompt_cache->ram_first || prompt_cache->disk_dir.empty() || ctx_tgt == nullptr) {
            return false;
        }
        const int64_t now = ggml_time_ms();
        // the free-memory check runs once a second: a quiet server must still give memory back
        if (prompt_cache->free_memory_due(now)) {
            return true;
        }
        if (!prompt_cache->periodic_allowed(now)) {
            return false;
        }
        {
            std::lock_guard<std::mutex> lk(prompt_cache->l2_mtx);
            if (prompt_cache->l2_in_flight > 0) {
                return false;
            }
        }
        for (auto * s : seq_evictable()) {
            const auto & prompt = seq_prompt(*s);
            if (s->seq_id < 0 || prompt.tokens.empty() || (prompt.tokens.has_media() && !prompt_cache->groups_enabled(ctx_tgt))) {
                continue;
            }
            const int recorded = s->slot != nullptr ? s->slot->wt_n_recorded : s->wt_n_recorded;
            const int64_t iv   = prompt_cache->disk_interval_for(prompt.batch);
            if (recorded < prompt.n_tokens() && iv > 0 &&
                    (prompt.t_unsaved_ms == 0 || now - prompt.t_unsaved_ms >= iv)) {
                return true;
            }
        }
        return prompt_cache->checkpoint_pick(now) != nullptr;
    }

private:
    // [ram-first] the periodic checkpointer: one write per pass, the conversation unsaved the longest first. A seat's
    // idle sequence is written from its cells and keeps them; a RAM-tier entry is mirrored and keeps its buffers
    void prompt_ram_first_checkpoint() {
        if (prompt_cache->disk_dir.empty()) {
            return;
        }

        const int64_t now = ggml_time_ms();

        server_sequence * best   = nullptr;
        int64_t           best_t = 0;

        for (auto * s : seq_evictable()) {
            auto & prompt = const_cast<server_prompt &>(seq_prompt(*s));
            if (s->seq_id < 0 || prompt.tokens.empty() || (prompt.tokens.has_media() && !prompt_cache->groups_enabled(ctx_tgt))) {
                continue;
            }

            const int recorded = s->slot != nullptr ? s->slot->wt_n_recorded : s->wt_n_recorded;
            const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), s->seq_id);
            const int n = wt_tokens_held(prompt.tokens, pos_max);

            if (n <= 0 || recorded >= n) {
                prompt.t_unsaved_ms = 0;
                continue;
            }
            if (prompt.t_unsaved_ms == 0) {
                prompt.t_unsaved_ms = now;
            }

            const int64_t iv = prompt_cache->disk_interval_for(prompt.batch);
            if (iv <= 0 || now - prompt.t_unsaved_ms < iv) {
                continue;
            }
            if (best == nullptr || prompt.t_unsaved_ms < best_t) {
                best   = s;
                best_t = prompt.t_unsaved_ms;
            }
        }

        bool writer_idle = false;
        {
            std::lock_guard<std::mutex> lk(prompt_cache->l2_mtx);
            writer_idle = prompt_cache->l2_in_flight == 0;
        }

        if (best != nullptr && prompt_cache->periodic_allowed(now) && writer_idle) {
            auto & prompt = const_cast<server_prompt &>(seq_prompt(*best));
            bool wrote = false;
            const size_t staged = seq_write_tip(*best, L2_WEAR_PERIODIC, &wrote, /*whole_ok*/ true);
            if (staged > 0 && !wrote) {
                prompt_cache->periodic_charge(now, staged);   // a rows-only piece: the record comes at a later pass
                return;
            }
            if (staged > 0) {
                prompt_cache->periodic_charge(now, staged);
                SRV_INF(" - L2: checkpoint of %s sequence %d, %d tokens unsaved for %.0f s (%.3f MiB), it keeps "
                        "its cells\n", prompt.batch ? "batch" : "interactive", best->seq_id, prompt.n_tokens(),
                        (now - best_t) / 1000.0, staged / (1024.0 * 1024.0));
                prompt.t_unsaved_ms = 0;
                return;
            }
        }

        prompt_cache->checkpoint_one(now);
    }

    // a finished conversation whose group list is behind its windows: the rest of its walk is still to do, and
    // its record lands once the list reaches the tip. The walk has its own driver now (it does not hang off the
    // write-through cadence), and rel-24's fix for production's dead conversations is that it runs with
    // --cache-tier-wt-tokens 0 - so it is counted whenever a window is left, whatever the other writers are doing.
    // With the reply-end write on, that write has usually finished the list already and there is nothing to walk
    bool seq_walk_pending(const server_sequence & s) const {
        return seq_windows_left(s) > 0;
    }

    int seq_windows_left(const server_sequence & s) const {
        if (!prompt_cache || s.seq_id < 0 || !prompt_cache->groups_enabled(ctx_tgt)) {
            return 0;
        }
        const auto & prompt = seq_prompt(s);
        const int gt = prompt_cache->group_tokens;
        const auto & groups = s.slot != nullptr ? s.slot->wt_groups : s.wt_groups;
        const int  written  = s.slot != nullptr ? s.slot->wt_n_tokens : s.wt_n_tokens;

        // no windows is no walk, and two states have none. A tier configured for whole records writes its record at
        // the conversation's own edges, so a walk would put row groups in it. A restored whole-state conversation
        // names no group list - its written point is a length - and counting its windows walked a 212694-token
        // restore from window 0, re-extracting every row into packs the record already covers
        if (!prompt_cache->record_grouped || (groups.empty() && written > 0)) {
            return 0;
        }

        return std::max(0, wt_pos_of(prompt.tokens, prompt.n_tokens()) / gt - (int) groups.size());
    }

    // [release] whether a sequence's record can be written here at all: with no disk tier, or for a conversation this
    // box does not write, a drain would wait for a record that never comes
    bool seq_drain_possible(const server_sequence & s) const {
        if (!prompt_cache || ctx_tgt == nullptr || s.seq_id < 0 || prompt_cache->disk_dir.empty() ||
                !prompt_cache->record_grouped || !prompt_cache->groups_enabled(ctx_tgt)) {
            return false;
        }
        const auto & prompt = seq_prompt(s);
        if (prompt.tokens.empty() || !prompt_cache->forward_of(prompt).empty()) {
            return false;
        }
        return prompt_cache->released.empty() || !prompt_cache->is_released(prompt);
    }

    // the tokens the sequence's cells hold, which is what a record of it can cover
    int seq_kv_tokens(const server_sequence & s) const {
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), s.seq_id);
        return wt_tokens_held(seq_prompt(s).tokens, pos_max);
    }

    // a landed record covers everything the cells hold: the save that hands them over has at most the tail left
    bool seq_drain_done(const server_sequence & s) const {
        const int n = seq_kv_tokens(s);
        if (n > 0 && seq_windows_left(s) > 0) {
            return false;   // the cheap answer first: covered_by() walks every record
        }
        return n <= 0 || prompt_cache->covered_by(seq_prompt(s)).covered >= n;
    }

    bool seq_record_in_flight(const server_sequence & s) const {
        const auto & tokens = seq_prompt(s).tokens;
        for (const auto & st : prompt_cache->states) {
            if (st.writing && !st.dropped && st.prompt.tokens.size() <= tokens.size() &&
                    st.prompt.tokens.get_common_prefix(tokens) == st.prompt.tokens.size()) {
                return true;
            }
        }
        return false;
    }

    // one piece of a sequence's unwritten state: its windows a stage at a time, then its record. True when something
    // was staged
    bool seq_drain_step(server_sequence & s) {
        int stage_windows = 1 << 20;
        if (prompt_cache->wt_stage_cap > 0) {
            const size_t per = llama_state_seq_get_size_span(ctx_tgt, s.seq_id, 0, (llama_pos) prompt_cache->group_tokens);
            stage_windows = per > 0 ? (int) std::max<size_t>(1, prompt_cache->wt_stage_cap / per) : 1;
        }

        if (seq_windows_left(s) > 0) {
            return prompt_walk_idle(s, stage_windows);
        }
        if (seq_record_in_flight(s)) {
            return false;   // its landing wakes the loop
        }

        auto & prompt  = const_cast<server_prompt &>(seq_prompt(s));
        auto & groups  = s.slot != nullptr ? s.slot->wt_groups       : s.wt_groups;
        auto & dgroups = s.slot != nullptr ? s.slot->wt_draft_groups : s.wt_draft_groups;
        auto & written = s.slot != nullptr ? s.slot->wt_n_tokens     : s.wt_n_tokens;
        int  & recorded = s.slot != nullptr ? s.slot->wt_n_recorded  : s.wt_n_recorded;
        int  & depth    = s.slot != nullptr ? s.slot->wt_ckpt_depth  : s.wt_ckpt_depth;

        const int gt = prompt_cache->group_tokens;
        const int n  = seq_kv_tokens(s);
        if (groups.size() != (size_t) written / (size_t) gt) {
            groups.clear();
            dgroups.clear();
        }

        std::vector<cache_group_id> out;
        std::vector<cache_group_id> out_draft;
        server_prompt_cache::wt_record rec;
        rec.n_recorded = recorded;
        int chosen = 0;

        const size_t staged = prompt_cache->write_through_groups(prompt, n, groups, ctx_tgt, ctx_dft, s.seq_id, out,
                /*tail*/ true, 0, wt_pos_of(prompt.tokens, n) / gt, dgroups, &out_draft, &rec, L2_WEAR_EVICT,
                prompt_cache->ckpt_tokens, depth, &chosen);
        if (staged == 0) {
            return false;
        }
        if (chosen > 0) {
            depth = chosen;
        }
        groups  = std::move(out);
        dgroups = std::move(out_draft);
        written = (int) groups.size() * gt;
        if (rec.written) {
            recorded = rec.n_recorded;
        }
        return true;
    }

    // [release] the sequences owed the rest of a split record: a piece each per pass, until a record covers them. A
    // drain that stages nothing for a minute stops. One a deferred launch waits for wakes the deferred tasks when done
    void prompt_release_drain() {
        if (!prompt_cache) {
            return;
        }

        const int64_t now  = ggml_time_ms();
        bool          wake = false;

        for (auto & s : seqs) {
            if (s.pieces_owed && !s.release_owed) {
                // a split tip record: its seat or an idle pass continues it, and nobody waits for it
                if (seq_running(s) || s.offloaded() || s.mid_flight() || seq_installing(s) || !seq_drain_possible(s) ||
                        seq_drain_done(s)) {
                    s.pieces_owed        = false;
                    s.t_release_moved_ms = 0;
                } else if (seq_drain_step(s) || s.t_release_moved_ms == 0) {
                    s.t_release_moved_ms = now;
                } else if (now - s.t_release_moved_ms > 60000) {
                    SRV_WRN("[release] sequence %d: nothing of its record could be staged for 60 s, its pieces stop\n",
                            s.seq_id);
                    s.pieces_owed        = false;
                    s.t_release_moved_ms = 0;
                }
                continue;
            }
            if (!s.release_owed) {
                continue;
            }

            const char * why       = nullptr;
            bool         abandoned = false;
            if (seq_running(s) || s.offloaded() || s.mid_flight() || seq_installing(s) || !seq_drain_possible(s)) {
                why = "it is no longer waiting to be written";
            } else if (seq_drain_done(s)) {
                why = "a record covers it";
            } else if (seq_drain_step(s)) {
                s.t_release_moved_ms = now;
            } else if (now - s.t_release_moved_ms > 60000) {
                why       = "nothing could be staged for 60 s, the cells are let go";
                abandoned = true;
                n_release_abandoned++;
            }

            if (why != nullptr) {
                SRV_INF("[release] sequence %d (%d tokens): %s, the deferred tasks are asked again\n", s.seq_id,
                        seq_prompt(s).n_tokens(), why);
                s.release_owed = false;
                s.pieces_owed  = false;
                s.release_free = abandoned;
                wake           = true;
            }
        }

        if (wake) {
            for (size_t i = std::max<size_t>(1, queue_tasks.n_deferred()); i > 0; --i) {
                queue_tasks.pop_deferred_task(-1, [this](const server_task & t) { return admission_rank(t); });
            }
        }
    }

public:
    // [release] a drain keeps the loop turning on a quiet server: a refused piece has no landing to wake it
    bool release_drain_due() const {
        for (const auto & s : seqs) {
            if (s.release_owed || s.pieces_owed) {
                return true;
            }
        }
        return false;
    }

private:
    // walk one chunk of an idle conversation's windows, or write its record when the walk is within a chunk of
    // the tip. The seat that drove it is gone, so the walk runs here, a chunk per pass while another request
    // keeps the loop turning; an eviction that finds it mid-walk would pay the whole distance at once
    bool prompt_walk_idle(server_sequence & s, int chunk_windows_min = 0) {
        auto & prompt = const_cast<server_prompt &>(seq_prompt(s));
        const int gt = prompt_cache->group_tokens;

        auto & groups  = s.slot != nullptr ? s.slot->wt_groups : s.wt_groups;
        auto & written = s.slot != nullptr ? s.slot->wt_n_tokens : s.wt_n_tokens;

        if (prompt_cache->take_wt_chunk_failure(s.seq_id)) {
            SRV_WRN("sequence %d: a chunk did not land, forgetting the group list\n", s.seq_id);
            groups.clear();
            written = 0;
        }
        if (groups.size() != (size_t) written / (size_t) gt) {
            groups.clear(); // the two cursors describe one written point; a list that drifted off it names other rows
            (s.slot != nullptr ? s.slot->wt_draft_groups : s.wt_draft_groups).clear();
        }

        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), s.seq_id);
        const int n             = wt_tokens_held(prompt.tokens, pos_max);
        const bool media        = prompt.tokens.has_media();
        // windows count positions; a media record is cut at the tip only, so its walk passes the held tokens
        const int n_whole       = wt_pos_of(prompt.tokens, n) / gt;
        const int n_snap        = media ? n : n_whole * gt;
        const int remaining     = n_whole - (int) groups.size();
        if (remaining <= 0) {
            return false;
        }

        // an idle sequence makes no window whole itself: everything left is backlog, and the last stretch goes
        // out as the record, which names the whole list and carries the rows past the boundary
        const int  chunk_windows = std::max(prompt_cache->wt_chunk_windows(ctx_tgt, s.seq_id), chunk_windows_min);
        const bool tail          = remaining <= chunk_windows;

        std::vector<cache_group_id> out;
        std::vector<cache_group_id> out_draft;
        server_prompt_cache::wt_record rec;
        rec.n_recorded = s.slot != nullptr ? s.slot->wt_n_recorded : s.wt_n_recorded;
        int chosen_ckpt = 0;
        const size_t staged = prompt_cache->write_through_groups(prompt, tail ? n : n_snap, groups, ctx_tgt, ctx_dft,
                                                                s.seq_id, out, tail, chunk_windows, n_whole,
                                                                s.slot != nullptr ? s.slot->wt_draft_groups : s.wt_draft_groups,
                                                                &out_draft, &rec, L2_WEAR_IDLE,
                                                                prompt_cache->ckpt_tokens,
                                                                s.slot != nullptr ? s.slot->wt_ckpt_depth : s.wt_ckpt_depth,
                                                                &chosen_ckpt);
        if (staged > 0 && chosen_ckpt > 0) {
            if (s.slot != nullptr) {
                s.slot->wt_ckpt_depth = chosen_ckpt;
            } else {
                s.wt_ckpt_depth = chosen_ckpt;
            }
        }
        if (staged == 0) {
            return false; // the permit is full: the next pass asks again
        }

        groups  = std::move(out);
        if (s.slot != nullptr) {
            s.slot->wt_draft_groups = std::move(out_draft);
            if (rec.written) {
                s.slot->wt_n_recorded = rec.n_recorded;
            }
        } else {
            s.wt_draft_groups = std::move(out_draft);
            if (rec.written) {
                s.wt_n_recorded = rec.n_recorded;
            }
        }
        written = (int) groups.size() * gt;
        if (s.slot != nullptr) {
            s.slot->wt_n_whole = n_whole;
        } else {
            s.wt_n_whole = n_whole;
        }

        SRV_INF(" - L2: sequence %d wrote through %d tokens (%.3f MiB) to the disk cache while idle%s\n", s.seq_id,
                written, staged / (1024.0 * 1024.0), rec.written ? ", its record" : "");
        return true;
    }

    // [priority] prompt tokens still to prefill, by the class each request asked for: the figure a
    // router prices a turn against. Used by the metrics task and by publish_live, so both agree
    void prefill_queued_by_class(int64_t out[2]) const {
        out[0] = out[1] = 0;
        for (const server_slot & slot : slots) {
            if (slot.task && slot.task->type == SERVER_TASK_TYPE_COMPLETION &&
                    (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_STARTED)) {
                const int64_t left = (int64_t) slot.task->n_tokens() - (int64_t) slot.prompt.n_tokens();
                if (left > 0) {
                    out[slot.task->priority ? 1 : 0] += left;
                }
            }
        }
    }

    // [rt-sched] a slot sits this step out: the plan made the step fast and the slot is in the slow set
    bool rt_skip(const server_slot & slot) const {
        return rt_plan.kind == RT_FAST && rt_plan.is_slow(slot.id);
    }

    // [rt-sched] the plan for the batch about to be built. A rebuild after an empty fast step keeps the sets
    // and runs them all, so the tick is never empty while slow work could run
    std::vector<server_rt_seq> rt_seqs_buf; // rt_seqs()' list, kept for its capacity

    const std::vector<server_rt_seq> & rt_seqs() {
        auto & seqs = rt_seqs_buf;
        seqs.clear();
        for (const auto & slot : slots) {
            if (!slot.is_processing() || !slot.task || slot.pool_waiting ||
                    slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME ||
                    slot.task->type == SERVER_TASK_TYPE_TRANSCRIBE_RT) {
                continue;
            }
            const bool gen = slot.state == SLOT_STATE_GENERATING;
            if (!gen && slot.state != SLOT_STATE_PROCESSING_PROMPT && slot.state != SLOT_STATE_STARTED) {
                continue;
            }
            server_rt_seq q;
            q.id      = slot.id;
            q.task_id = slot.task->id;
            q.cls     = slot.task->priority ? 1 : 0;
            q.prefill = !gen;
            q.depth   = slot.prompt.n_tokens();
            q.n_gen   = gen ? (int64_t) slot.stats.n_gen : 0;
            seqs.push_back(q);
        }
        return seqs;
    }

    void rt_plan_tick() {
        if (rt_force_all) {
            rt_plan.kind = RT_FULL;
            rt_plan.why  = RT_WHY_FORCE;
            return;
        }
        rt_sched.plan_into(ggml_time_us(), rt_seqs(), (int) slots.size(), rt_plan);
        if (rt_trace) {
            rt_trace_begin();
        }
    }

    // [rt-sched] what the built batch held: a full step only if a slow sequence actually got rows in it
    void rt_classify_batch() {
        if (rt_plan.kind == RT_ALL || batch.size() == 0) {
            rt_actual = RT_ALL;
            return;
        }
        std::vector<llama_seq_id> slow_ids;
        for (const auto & slot : slots) {
            if (rt_plan.is_slow(slot.id)) {
                slow_ids.push_back(slot.seq_id);
            }
        }
        rt_actual = RT_FAST;
        for (const auto & t : batch.tokens) {
            if (std::find(slow_ids.begin(), slow_ids.end(), t.seq_id) != slow_ids.end()) {
                rt_actual = RT_FULL;
                break;
            }
        }
    }

    // [rt-sched] percentiles cost a sort, so a busy loop refreshes them four times a second
    void rt_refresh(bool force) {
        const int64_t now = ggml_time_us();
        if (force || now - rt_stats_t_us >= 250 * 1000) {
            rt_sched.summarize(now, metrics.rt);
            rt_stats_t_us = now;
        }
    }

    // [rt-trace] the file header: what the fleet joins on and what the step records are relative to
    void rt_trace_init() {
        char host[256] = {0};
        gethostname(host, sizeof(host) - 1);
        if (const char * e = getenv("LLAMA_DSV4_UB_DEPTH")) {
            rt_tr_ub_depth = std::max(0LL, atoll(e));
        }
        auto base = [](const std::string & p) { return p.substr(p.find_last_of('/') == std::string::npos ? 0 : p.find_last_of('/') + 1); };
        const std::string model = params_base.model_alias.empty() ? std::string() : base(*params_base.model_alias.begin());
        const std::string file  = base(params_base.model.path);
        json h = {
            {"host", host}, {"pid", (int64_t) getpid()}, {"model", model.empty() ? file : model}, {"model_file", file},
            {"build", llama_commit()}, {"build_n", llama_build_number()},
            {"seats", (int) slots.size()}, {"seats_cap", (int) seat_cap()},
            {"ctx_seat", slots.empty() ? 0 : slots[0].n_ctx}, {"n_ctx", (int64_t) llama_n_ctx(ctx_tgt)},
            {"n_batch", (int) llama_n_batch(ctx_tgt)}, {"n_ubatch", (int) llama_n_ubatch(ctx_tgt)},
            {"ub_depth", rt_tr_ub_depth}, {"kv_unified", params_base.kv_unified}, {"spec", spec != nullptr},
            {"prefill_chunk", params_base.prefill_chunk}, {"prefill_short", params_base.prefill_short},
            {"decode_per_prefill", params_base.decode_per_prefill}, {"decode_share_ms", params_base.decode_share_ms},
            {"rt", {{"on", rt_sched.p.on}, {"itl_ms", rt_sched.p.itl_ms}, {"bg_share", rt_sched.p.bg_share},
                    {"split_ratio", rt_sched.p.split_ratio}, {"burst", rt_sched.p.burst},
                    {"deep_min", rt_sched.p.deep_min}, {"bg_chunk", rt_sched.p.bg_chunk}}},
            {"salted", !server_rt_trace::session_key("x").empty()},
        };
        std::string body = h.dump();
        rt_trace = server_rt_trace::from_env(body.substr(1, body.size() - 2));
        if (auto * set_ctx = (void (*)(void (*)(char *, size_t))) dlsym(RTLD_DEFAULT, "llama_alloc_set_ctx")) {
            set_ctx(alloc_ctx_format);
        }
        if (rt_trace) {
            SRV_INF("[rt-trace] on: %s.jsonl%s\n", getenv("LLAMA_RT_TRACE"),
                    server_rt_trace::session_key("x").empty() ? ", LLAMA_RT_TRACE_SALT unset: no session keys" : "");
        }
    }

    server_slot * rt_trace_slot(int id) {
        for (auto & slot : slots) {
            if (slot.id == id) {
                return &slot;
            }
        }
        return nullptr;
    }

    // the ubatch the DSV4 cache runs at this depth: LLAMA_DSV4_UB_DEPTH halves it past the compute budget
    int32_t rt_trace_ub() const {
        const int32_t n_ub = (int32_t) llama_n_ubatch(ctx_tgt);
        if (rt_tr_ub_depth <= 0 || rt_tr.dmax <= rt_tr_ub_depth) {
            return n_ub;
        }
        int64_t n = n_ub;
        while (n > 256 && n * rt_tr.dmax > (int64_t) n_ub * rt_tr_ub_depth) {
            n /= 2;
        }
        return (int32_t) std::max<int64_t>(1, n);
    }

    // after the plan, before the batch: who is live and their counters, so the step's deltas are its own
    void rt_trace_begin() {
        rt_tr_on = rt_trace->sample();
        if (!rt_tr_on) {
            return;
        }
        auto & r = rt_tr;
        r = server_rt_trace_rec{};
        rt_trace->take_buffers(r);
        r.step    = rt_trace->step();
        r.t_ns    = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
        r.wall_ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
        const int64_t now = ggml_time_us();
        for (const auto & slot : slots) {
            if (!slot.is_processing() || !slot.task) {
                continue;
            }
            server_rt_trace_seq q;
            const bool gen = slot.state == SLOT_STATE_GENERATING;
            const bool pre = slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_STARTED;
            q.id    = slot.id;
            q.task  = slot.task->id;
            q.cls   = slot.task->priority ? 1 : 0;
            q.st    = gen ? 'd' : pre ? 'p' : 'w';
            q.depth = slot.prompt.n_tokens();
            q.rem   = pre ? std::max<int64_t>(0, (int64_t) slot.task->n_tokens() - q.depth) : 0;
            snprintf(q.key, sizeof(q.key), "%s", slot.task->trace_key.c_str());
            if (rt_sched.task_of(slot.id) == slot.task->id) {
                q.credit = (float) rt_sched.credit(slot.id);
                const int64_t te = rt_sched.t_emit_us(slot.id);
                q.age_ms = te > 0 ? (float) (now - te) / 1000.0f : -1.0f;
            }
            q.n_gen0 = (int64_t) slot.stats.n_gen;
            q.n_dp0  = (int64_t) slot.stats.n_draft_tokens;
            q.n_da0  = (int64_t) slot.stats.n_draft_accepted;
            r.seqs.push_back(std::move(q));
        }
    }

    // the built batch: rows per sequence, and why a live sequence has none
    std::vector<llama_seq_id> rt_tr_sid; // rt_trace_batch()'s sequence ids, kept for their capacity

    void rt_trace_batch() {
        auto & r = rt_tr;
        r.kind  = (uint8_t) rt_actual;
        r.split = rt_plan.split;
        r.why   = (uint8_t) rt_plan.why;
        r.n     = batch.size();
        r.np    = 0;
        auto & sid = rt_tr_sid;
        sid.clear();
        for (auto & q : r.seqs) {
            const server_slot * slot = rt_trace_slot(q.id);
            sid.push_back(slot ? slot->seq_id : -1);
            q.rows = 0;
        }
        for (const auto & t : batch.tokens) {
            r.np += t.is_prompt ? 1 : 0;
            for (size_t i = 0; i < sid.size(); i++) {
                if (sid[i] >= 0 && sid[i] == t.seq_id) {
                    r.seqs[i].rows++;
                    break;
                }
            }
        }
        const bool full = batch.size() >= (int32_t) llama_n_batch(ctx_tgt);
        r.dmax = 0;
        for (auto & q : r.seqs) {
            if (q.rows > 0) {
                q.so   = RT_SO_NONE;
                r.dmax = std::max(r.dmax, q.depth + q.rows);
                continue;
            }
            const server_slot * slot = rt_trace_slot(q.id);
            if (slot == nullptr || !slot->task) {
                q.so = RT_SO_OTHER;
            } else if (rt_skip(*slot)) {
                q.so = RT_SO_SLOW;
            } else if (slot->pool_waiting) {
                q.so = RT_SO_POOL;
            } else if (q.st == 'p') {
                q.so = !rt_tr_admit ? RT_SO_RATIO
                     : rt_tr_holder >= 0 && rt_tr_holder != slot->id ? RT_SO_HOLD
                     : full ? RT_SO_FULL
                     : RT_SO_WAIT;
            } else if (q.st == 'w') {
                q.so = RT_SO_WAIT;
            } else {
                q.so = full ? RT_SO_FULL : RT_SO_OTHER;
            }
        }
        prefill_queued_by_class(r.q);
        r.pool_size  = pool_size();
        r.pool_held  = (int64_t) pool_cells_held();
        r.pool_free  = (int64_t) pool_cells_free();
        r.slow_share = (float) rt_sched.slow_share();
    }

    // the step's deltas, then the hand-over; a step that decoded nothing is not a step
    void rt_trace_end(int64_t dt_us) {
        rt_tr_on = false;
        auto & r = rt_tr;
        if (r.views.empty()) {
            return;
        }
        r.ms = (float) dt_us / 1000.0f;
        for (auto & q : r.seqs) {
            const server_slot * slot = rt_trace_slot(q.id);
            if (slot == nullptr || !slot->task || slot->task->id != q.task) {
                q.ended = true;   // its last deltas were booked by rt_trace_req at the release
                continue;
            }
            q.emit = (int32_t) std::max<int64_t>(0, (int64_t) slot->stats.n_gen - q.n_gen0);
            q.dp   = (int32_t) std::max<int64_t>(0, (int64_t) slot->stats.n_draft_tokens - q.n_dp0);
            q.da   = (int32_t) std::max<int64_t>(0, (int64_t) slot->stats.n_draft_accepted - q.n_da0);
        }
        rt_trace_alloc_counts(r);
        rt_trace->push(std::move(r));
        r = server_rt_trace_rec{};
    }

    // [alloc-count] the LD_PRELOAD counting shim (tools/server/bench/alloc-count.c) exports llama_alloc_counts;
    // without it the fields stay -1. The zero-allocation gate reads these per step
    void rt_trace_alloc_counts(server_rt_trace_rec & r) {
        using fn_t = void (*)(uint64_t *, uint64_t *);
        static const fn_t fn = (fn_t) dlsym(RTLD_DEFAULT, "llama_alloc_counts");
        if (fn == nullptr) {
            return;
        }
        uint64_t n = 0;
        uint64_t b = 0;
        fn(&n, &b);
        r.n_alloc = (int64_t) (n - rt_alloc_n0);
        r.b_alloc = (int64_t) (b - rt_alloc_b0);
        rt_alloc_n0 = n;
        rt_alloc_b0 = b;
    }
    uint64_t rt_alloc_n0 = 0;
    uint64_t rt_alloc_b0 = 0;

    // request lifecycle: start (prompt cache settled), ft (first token), end (release). Numbers only
    void rt_trace_req(const server_slot & slot, const char * ev) {
        if (!slot.task || slot.task->type != SERVER_TASK_TYPE_COMPLETION) {
            return;
        }
        const auto & st  = slot.stats;
        const auto & tk  = *slot.task;
        const int64_t now = ggml_time_us();
        const int64_t t0  = tk.t_arrive_us > 0 ? tk.t_arrive_us : st.t_start;
        const double  ttft = st.t_prompt_last > 0 && t0 > 0 ? (double) (st.t_prompt_last - t0) / 1000.0 : -1.0;
        const double  wait = st.t_start > 0 && tk.t_arrive_us > 0 ? (double) (st.t_start - tk.t_arrive_us) / 1000.0 : -1.0;
        // an ending sequence's last step deltas, while its counters are still there
        if (rt_tr_on && std::strcmp(ev, "end") == 0) {
            for (auto & q : rt_tr.seqs) {
                if (q.id == slot.id && q.task == tk.id) {
                    q.emit = (int32_t) std::max<int64_t>(0, (int64_t) st.n_gen - q.n_gen0);
                    q.dp   = (int32_t) std::max<int64_t>(0, (int64_t) st.n_draft_tokens - q.n_dp0);
                    q.da   = (int32_t) std::max<int64_t>(0, (int64_t) st.n_draft_accepted - q.n_da0);
                }
            }
        }
        char b[640];
        snprintf(b, sizeof(b),
                 "{\"r\":\"rq\",\"ev\":\"%s\",\"t\":%" PRId64 ",\"w\":%" PRId64 ",\"tk\":%d,\"id\":%d,\"c\":%d,"
                 "\"p\":%d,\"ca\":%" PRIu64 ",\"rs\":%" PRId64 ",\"peer\":%d,\"pp\":%" PRIu64 ",\"g\":%" PRIu64 ","
                 "\"d\":%d,\"wait\":%.3f,\"ttft\":%.3f,\"pms\":%.3f,\"gms\":%.3f,\"tps\":%.3f,\"dp\":%" PRIu64
                 ",\"da\":%" PRIu64 ",\"age\":%.3f",
                 ev,
                 (int64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(),
                 (int64_t) std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count(),
                 tk.id, slot.id, tk.priority ? 1 : 0, tk.n_tokens(), st.n_prompt_cached, slot.tr_restored,
                 slot.tr_peer ? 1 : 0, st.n_prompt_processed, st.n_gen, slot.prompt.n_tokens(), wait, ttft,
                 st.t_prompt_ms(), st.t_gen_ms(), st.n_gen_tps(), st.n_draft_tokens, st.n_draft_accepted,
                 tk.t_arrive_us > 0 ? (double) (now - tk.t_arrive_us) / 1000.0 : -1.0);
        std::string line = b;
        if (!tk.trace_key.empty()) {
            line += ",\"key\":\"" + tk.trace_key + "\"";
        }
        line += "}";
        rt_trace->push_line(std::move(line));
    }

    // [fast-read] what /metrics and /slots answer with when the loop is inside a batch: the two pool figures in
    // atomics, the rest of the payload copied here once per iteration. A scrape that cannot reach the loop in
    // live_read_ms answers from this instead of waiting for the batch to finish
    void publish_live() {
        {
            int n_proc = 0;
            for (const auto & slot : slots) {
                n_proc += slot.is_processing() ? 1 : 0;
            }
            g_actx_processing.store(n_proc);
            g_actx_deferred.store((int) queue_tasks.queue_tasks_deferred_size());
            g_actx_installing.store(prompt_cache && prompt_cache->install_in_flight() ? 1 : 0);
            if (g_progress_ms.load(std::memory_order_relaxed) == 0) {
                progress_mark();   // the loop is up: the age counts from here
            }
        }
        pool_size_pub.store(pool_size());
        pool_cells_held_pub.store((uint32_t) pool_cells_held());
        int64_t prefill_queued[2];
        prefill_queued_by_class(prefill_queued);
        prefill_queued_inter_pub.store(prefill_queued[0]);
        prefill_queued_batch_pub.store(prefill_queued[1]);

        if (!params_base.endpoint_metrics && !params_base.endpoint_slots) {
            return;
        }

        std::lock_guard<std::mutex> lk(live_mtx);

        metrics.l2_wear   = prompt_cache ? prompt_cache->wear_snapshot() : server_l2_wear{};
        rt_refresh(false);
        live_metrics      = metrics;
        live_n_deferred   = (int) queue_tasks.queue_tasks_deferred_size();
        live_n_processing = 0;
        live_n_idle_slots = 0;

        for (server_slot & slot : slots) {
            if (slot.is_processing()) {
                live_n_processing++;
            } else {
                live_n_idle_slots++;
            }
        }

        // the per-slot JSON is ~100 allocations per slot; --slots-live-ms bounds how often a busy loop pays it
        const int64_t t_now = ggml_time_us();
        const bool rebuild = params_base.endpoint_slots && (params_base.slots_live_ms <= 0 ||
            live_slots_n_processing != live_n_processing ||
            t_now - live_slots_t_us >= (int64_t) params_base.slots_live_ms * 1000);
        if (rebuild) {
            if (slots_debug == 0) {
                live_slots_update();
            } else {
                live_slots = json::array();
                for (server_slot & slot : slots) {
                    live_slots.push_back(slot.to_json(false));
                }
            }
            live_slots_t_us         = t_now;
            live_slots_n_processing = live_n_processing;
        }

    }

    // [fixed-alloc] a slot's entry in live_slots is built once per task and its counters are written in place
    // afterwards, so a pass with the same tasks allocates nothing. Fields point into live_slots, under live_mtx
    struct live_slot_fields {
        const server_task * task    = nullptr;
        int                 id_task = -1;
        json * n_ctx           = nullptr;
        json * speculative     = nullptr;
        json * is_processing   = nullptr;
        json * n_prompt        = nullptr;
        json * n_prompt_proc   = nullptr;
        json * n_prompt_cache  = nullptr;
        json * has_next_token  = nullptr;
        json * has_new_line    = nullptr;
        json * n_remain        = nullptr;
        json * n_decoded       = nullptr;
    };
    std::vector<live_slot_fields> live_slot_cache;

    void live_slot_bind(size_t i) {
        const server_slot & slot = slots[i];
        live_slot_fields  & f    = live_slot_cache[i];
        const auto & ptask = slot.task ? slot.task : slot.task_prev;

        live_slots[i] = slot.to_json(true);
        json & o = live_slots[i];
        f = {};
        f.task          = ptask.get();
        f.id_task       = ptask ? ptask->id : -1;
        f.n_ctx         = &o["n_ctx"];
        f.speculative   = &o["speculative"];
        f.is_processing = &o["is_processing"];
        if (ptask) {
            f.n_prompt       = &o["n_prompt_tokens"];
            f.n_prompt_proc  = &o["n_prompt_tokens_processed"];
            f.n_prompt_cache = &o["n_prompt_tokens_cache"];
            json & nt = o["next_token"][(size_t) 0];
            f.has_next_token = &nt["has_next_token"];
            f.has_new_line   = &nt["has_new_line"];
            f.n_remain       = &nt["n_remain"];
            f.n_decoded      = &nt["n_decoded"];
        }
    }

    void live_slots_update() {
        if (live_slot_cache.size() != slots.size() || !live_slots.is_array() || live_slots.size() != slots.size()) {
            live_slots = json::array();
            for (size_t i = 0; i < slots.size(); ++i) {
                live_slots.push_back(json());
            }
            live_slot_cache.assign(slots.size(), {});
            for (size_t i = 0; i < slots.size(); ++i) {
                live_slot_bind(i);
            }
        }
        for (size_t i = 0; i < slots.size(); ++i) {
            const server_slot & slot = slots[i];
            live_slot_fields  & f    = live_slot_cache[i];
            const auto & ptask = slot.task ? slot.task : slot.task_prev;
            if (ptask.get() != f.task || (ptask ? ptask->id : -1) != f.id_task) {
                live_slot_bind(i);
                continue;
            }
            *f.n_ctx         = slot.n_ctx;
            *f.speculative   = slot.can_speculate();
            *f.is_processing = slot.is_processing();
            if (ptask) {
                *f.n_prompt       = (int32_t) slot.prompt.tokens.size();
                *f.n_prompt_proc  = slot.stats.n_prompt_processed;
                *f.n_prompt_cache = slot.stats.n_prompt_cached;
                *f.has_next_token = slot.has_next_token;
                *f.has_new_line   = slot.has_new_line;
                *f.n_remain       = slot.n_remaining();
                *f.n_decoded      = slot.stats.n_gen;
            }
        }
        // LLAMA_SERVER_SLOTS_LIVE_CHECK=1: every pass, each entry must equal a fresh to_json (test hook)
        static const bool check = getenv("LLAMA_SERVER_SLOTS_LIVE_CHECK") != nullptr;
        if (check) {
            for (size_t i = 0; i < slots.size(); ++i) {
                const std::string want = slots[i].to_json(true).dump();
                const std::string have = live_slots[i].dump();
                if (want != have) {
                    GGML_ABORT("live slot %zu differs:\n  have %s\n  want %s", i, have.c_str(), want.c_str());
                }
            }
        }
    }

    void update_slots() {
        // one pass of the loop is one unit of work (the loop waits for tasks outside it), so its wall time is the
        // busy time a rate can be taken against
        struct loop_busy_guard {
            server_metrics &      m;
            server_context_impl * self;
            int64_t               t0;

            loop_busy_guard(server_metrics & m_, server_context_impl * self_, int64_t t0_) : m(m_), self(self_), t0(t0_) {}
            ~loop_busy_guard() {
                m.loop_busy_us += (uint64_t) (ggml_time_us() - t0);
                const int64_t tp = ggml_time_us();
                self->publish_live();
                auto & p = spec_round_prof();
                if (p.on) {
                    p.cur_pub    = ggml_time_us() - tp;
                    p.t_prev_end = ggml_time_us();
                }
            }
        } busy_guard(metrics, this, ggml_time_us());

        // [rt-sched] the tick's wall time is the step's price: draft, forward, sampling and the sends
        struct rt_tick_guard {
            server_context_impl * self;
            int64_t               t0;
            ~rt_tick_guard() {
                if (self->rt_tr_on) {
                    self->rt_trace_end(ggml_time_us() - t0);
                }
                self->rt_sched.observe(self->rt_actual, self->rt_plan.split, ggml_time_us() - t0);
                self->rt_actual = RT_ALL;
            }
        } rt_guard{this, ggml_time_us()};

        // LLAMA_SPEC_ROUND_PROF=1: where a speculative round's wall time goes, printed every 64 rounds
        struct round_prof_guard {
            int64_t t0 = ggml_time_us();
            round_prof_guard() {
                spec_round_laps().t_last = t0;
                spec_round_laps().cur.clear();
                auto & p = spec_round_prof();
                p.cur_gap = p.on && p.t_prev_end > 0 ? t0 - p.t_prev_end : 0;
            }
            ~round_prof_guard() {
                auto & p = spec_round_prof();
                if (p.on && p.cur_draft > 0) {
                    spec_round_lap(__LINE__);
                    for (const auto & [k, v] : spec_round_laps().cur) {
                        spec_round_laps().acc[k] += v;
                    }
                    p.loop += ggml_time_us() - t0;
                    p.draft += p.cur_draft; p.tgt_launch += p.cur_tgt_launch; p.tgt_sync += p.cur_tgt_sync; p.proc += p.cur_proc;
                    p.gap += p.cur_gap; p.pub += p.cur_pub;
                    if (++p.n % 64 == 0) {
                        const double n = (double) p.n * 1e3;
                        fprintf(stderr, "round-prof: rounds %" PRId64 " | loop %.2f ms | draft %.2f | target launch %.2f sync %.2f | draft catch-up %.2f | rest %.2f | gap before %.2f | publish after %.2f\n",
                                p.n, p.loop / n, p.draft / n, p.tgt_launch / n, p.tgt_sync / n, p.proc / n,
                                (p.loop - p.draft - p.tgt_launch - p.tgt_sync - p.proc) / n, p.gap / n, p.pub / n);
                        std::string laps;
                        for (const auto & [k, v] : spec_round_laps().acc) {
                            laps += string_format(" %d:%.2f", k, v / n);
                        }
                        fprintf(stderr, "round-laps: ms/round by section end line:%s\n", laps.c_str());
                        std::string ws;
                        for (int w = 1; w <= 8; ++w) {
                            if (p.w_n[w] > 0) {
                                ws += string_format(" %d:%.2f(%" PRId64 ")", w, p.w_us[w] / (1e3 * p.w_n[w]), p.w_n[w]);
                            }
                        }
                        fprintf(stderr, "round-width: target launch+sync ms by tokens (count):%s\n", ws.c_str());
                    }
                }
                p.cur_draft = p.cur_tgt_launch = p.cur_tgt_sync = p.cur_proc = 0;
            }
        } round_guard;

        // [l2-async] apply the disk writes that landed since the last tick (paths, RAM releases, log lines)
        if (prompt_cache) {
            prompt_cache->poll_writes();

            // [mover] a record read off the loop finished: the task that asked for it is deferred, and one seat
            // handover puts it back in line. The seat it lost is not held for it in the meantime
            prompt_cache->prune_fetches();
            // every read that finished may have its own task waiting: pop that many, and the pop picks the tasks
            // whose bytes are here (a task still waiting for its read is not a candidate)
            // [defer-wake-all] tasks that share one read are all ready when it lands; a task that still finds no
            // seat is deferred again, so the extra pops cost a defer each and nothing else
            size_t n_fetched = prompt_cache->poll_fetches();
            if (n_fetched > 0 && params_base.defer_wake_all) {
                n_fetched = std::max(n_fetched, queue_tasks.n_deferred());
            }
            for (size_t i = n_fetched; i > 0; --i) {
                queue_tasks.pop_deferred_task(-1, [this](const server_task & t) { return admission_rank(t); });
            }

            // [restore-slice] a grouped install is owed the loop between its slices: one pass installs at most the
            // budget, and the seats that are generating decode between two of them instead of waiting out a whole
            // restore. A job whose seat or task went away ends here, and a job that ended wakes the task waiting for
            // it - the queue answers that key as "not before the install is over"
            if (prompt_cache->install_in_flight()) {
                prompt_cache->install_slices(prompt_cache->install_slice_us,
                    [this](llama_seq_id sid) {
                        const server_sequence * sq = seq_by_id(sid);
                        return sq != nullptr && sq->installing && sq->slot != nullptr && sq->slot->seq_id == sid;
                    },
                    [this](llama_seq_id sid) {
                        // the sequence goes back to empty, and its marks with it: the seat's own prompt went when
                        // the install started, so from here the seat holds no conversation and the task prefills
                        server_sequence * sq = seq_by_id(sid);

                        if (sq == nullptr) {
                            return;
                        }

                        sq->installing = false;

                        if (sq->slot != nullptr) {
                            sq->slot->installing_restore = false;
                        }

                        seq_mem.seq_rm(sid, -1, -1);
                    });

                metrics.n_restore_dropped   = prompt_cache->install_dropped_total;
                metrics.n_restore_cancelled = prompt_cache->install_cancelled_total;

                for (size_t i = prompt_cache->poll_installs(); i > 0; --i) {
                    queue_tasks.pop_deferred_task(-1, [this](const server_task & t) { return admission_rank(t); });
                }

                if (prompt_cache->install_in_flight() && prompt_cache->fetch_wake) {
                    // the loop must not idle on a slice it owes: nothing else is guaranteed to wake it, and an idle
                    // seat's periodic wake is a second away
                    prompt_cache->fetch_wake();
                }
            }
        }
        spec_round_lap(__LINE__);

        // [pool-restore-wait] a launch waiting for pool cells must reach its fallback prefill when the bound
        // passes even if no seat freed and no read landed since it last asked: the expiry is the event
        if (queue_tasks.restore_wait_expired(ggml_time_ms())) {
            queue_tasks.pop_deferred_task(-1, [this](const server_task & t) { return admission_rank(t); });
        }

        // [restore-wait] cells freed by any path (an eviction, a park, a sequence dropped) are a reason to ask
        // again; a release asks on its own. Free cells only, so an idle loop does not cycle the waits
        {
            const size_t n_free = params_base.kv_unified ? pool_cells_free() : 0;
            if (n_free > restore_wait_free_seen && queue_tasks.has_restore_waits()) {
                queue_tasks.pop_restore_waits();
            }
            restore_wait_free_seen = n_free;
        }
        spec_round_lap(__LINE__);

#ifdef DEBUG_TIMINGS
        static int64_t t_prev = 0;
        int64_t t_start = ggml_time_us();
        if (t_start - t_prev > 5 * 1000 * 1000) { // every 5 seconds
            t_prev = t_start;
            SRV_INF("n_pre_decode      = %" PRId64 "\n", n_pre_decode);
            SRV_INF("avg t_pre_decode  = %f ms\n", (double) t_pre_decode / n_pre_decode / 1000.0);
            SRV_INF("avg t_decode      = %f ms\n", (double) t_decode / n_decode / 1000.0);
            SRV_INF("avg t_post_decode = %f ms\n", (double) t_post_decode / n_post_decode / 1000.0);
            SRV_INF("avg t_sampl       = %f ms\n", (double) t_sampl / n_sampl / 1000.0);
        }
#endif

        // [wear] a write-through record held by --cache-tier-wt-delay whose clock has run out goes now, on this pass:
        // the loop is the only thread that may touch a seat, and an idle pass is exactly when a held record's
        // deadline is most likely to have passed unseen
        prompt_write_pending();

        // [wear] the safety net: a conversation nobody is using and nobody is waiting for, with no record of its
        // whole length, is written down once it has been idle long enough
        prompt_idle_write();

        // [release] the pieces of a record over the stage cap, on idle passes too
        prompt_release_drain();

        // [l2-mirror] periodic write-through, so a hard kill / OOM / power loss loses at most
        // --cache-tier-spill-seconds of the RAM tier instead of all of it. the entries stay resident - a
        // power-loss safety net, not an eviction, so the RAM tier stays full. runs on the update_slots
        // cadence (idle: ~1 Hz)
        {
            const int64_t interval_ms = (int64_t) params_base.cache_spill_seconds * 1000;
            if (interval_ms > 0 && prompt_cache) {
                const int64_t now = ggml_time_ms();
                if (t_last_cache_spill_ms == 0 || now - t_last_cache_spill_ms >= interval_ms) {
                    t_last_cache_spill_ms = now;
                    prompt_cache->mirror_resident();
                }
            }
        }
        spec_round_lap(__LINE__);

        // [state-buf-pool] hand freed slabs back to the OS, on this pass and not on the save path: an unmap is a
        // syscall over possibly gigabytes, and a save must not pay for it. off unless a flag asks, and then once a
        // second, because --state-buf-pool-idle-seconds is counted in seconds
        if (params_base.state_buf_pool_max_mib > 0 || params_base.state_buf_pool_idle_s > 0) {
            static const int64_t pool_trim_ms = [] {
                if (const char * v = std::getenv("LLAMA_SERVER_POOL_TRIM_MS")) {
                    const int64_t n = std::strtoll(v, nullptr, 10);
                    if (n > 0) {
                        return n;
                    }
                }
                return (int64_t) 1000;
            }();

            const int64_t now = ggml_time_ms();
            if (t_last_pool_trim_ms == 0 || now - t_last_pool_trim_ms >= pool_trim_ms) {
                t_last_pool_trim_ms = now;
                const common_state_buf_trim t = common_state_buf_pool_trim(
                    (size_t) params_base.state_buf_pool_max_mib << 20,
                    (int64_t) params_base.state_buf_pool_idle_s * 1000);
                if (t.bytes_released > 0) {
                    const double M = 1024.0 * 1024.0;
                    SRV_INF("[mem] pool trim: released %.1f MiB in %zu slab(s) | pooled %.1f -> %.1f MiB "
                            "(cap %d MiB, idle %d s)\n",
                            t.bytes_released / M, t.n_slabs_released,
                            t.pooled_before / M, t.pooled_after / M,
                            params_base.state_buf_pool_max_mib, params_base.state_buf_pool_idle_s);
                }
            }
        }
        spec_round_lap(__LINE__);

        // [host-ram] and the process's own ceiling, on this pass: the pool's figures are what it is measured from,
        // and a suspended generation is only reachable while the server is running this loop. Off unless asked
        if (params_base.host_ram_budget_mib > 0) {
            static const int64_t host_budget_ms = [] {
                if (const char * v = std::getenv("LLAMA_SERVER_HOST_BUDGET_MS")) {
                    const int64_t n = std::strtoll(v, nullptr, 10);
                    if (n > 0) {
                        return n;
                    }
                }
                return (int64_t) 1000;
            }();

            const int64_t now = ggml_time_ms();
            if (t_last_host_budget_ms == 0 || now - t_last_host_budget_ms >= host_budget_ms) {
                t_last_host_budget_ms = now;
                host_budget_pass();
            }
        }
        spec_round_lap(__LINE__);

        // [pool-suspend] copies whose client may be gone, once a second
        {
            const int64_t now = ggml_time_ms();
            if (now - t_last_abandon_ms >= 1000) {
                t_last_abandon_ms = now;
                pool_suspend_abandon_pass();
            }
        }
        spec_round_lap(__LINE__);

        // [mem] once a minute: where the process's memory is. Measured 2026-09-19: the server was OOM-killed
        // at 163 GB while the prompt cache reported 36.2 GB used / 36.7 GB mapped - ~100 GB had no owner in any
        // log line. RSS is split into the state-buffer slabs in use (the cache's, the slots' checkpoints, the
        // rest), slabs pooled, sequence copies, and the glibc heap, so growth has a name before it has a kill.
        {
            // a minute in production; LLAMA_SERVER_MEM_LOG_MS lets a test read the line sooner
            static const int64_t mem_log_ms = [] {
                if (const char * v = std::getenv("LLAMA_SERVER_MEM_LOG_MS")) {
                    const int64_t n = std::strtoll(v, nullptr, 10);
                    if (n > 0) {
                        return n;
                    }
                }
                return (int64_t) 60000;
            }();

            const int64_t now = ggml_time_ms();
            if (t_last_mem_log_ms == 0 || now - t_last_mem_log_ms >= mem_log_ms) {
                t_last_mem_log_ms = now;

                size_t rss = 0;
                if (FILE * f = fopen("/proc/self/statm", "r")) {
                    long pages = 0, res = 0;
                    if (fscanf(f, "%ld %ld", &pages, &res) == 2) {
                        rss = (size_t) res * (size_t) sysconf(_SC_PAGESIZE);
                    }
                    fclose(f);
                }
                size_t n_live = 0, live = 0, n_pooled = 0, pooled = 0;
                common_state_buf_live_stats(n_live, live);
                common_state_buf_pool_stats(n_pooled, pooled);
                const size_t cache_mapped = prompt_cache ? prompt_cache->size_mapped() : 0;
                // the tier's own state against the checkpoint states its entries pin, and how many of those
                // entries can still be evicted: a tier over its limit made of un-evictable checkpoints has no
                // owner to blame in the total alone
                size_t cache_data = 0, cache_ckpt = 0, cache_n = 0, cache_n_res = 0;
                if (prompt_cache) {
                    prompt_cache->mapped_breakdown(cache_data, cache_ckpt, cache_n, cache_n_res);
                }
                // [hold-tip] and the part of that state no record covers yet: what a conversation's tip is held as
                // until it leaves RAM. Charged to --cache-ram with everything else the tier maps
                size_t cache_held = 0, n_held = 0;
                if (prompt_cache) {
                    prompt_cache->held_breakdown(cache_held, n_held);
                }
                size_t slot_ckpt = 0, n_slot_ckpt = 0;
                for (const auto & slot : slots) {
                    for (const auto & c : slot.prompt.checkpoints) {
                        slot_ckpt += c->data_tgt.capacity() + c->data_dft.capacity() + c->data_spec.capacity();
                        n_slot_ckpt++;
                    }
                }
                // the registry: conversations off their seat (yielded, waiting, finished and idle) keep their
                // prompt - and its checkpoints - here, under no budget. Measured 2026-09-19: 12.9 GiB of
                // "other" an hour into the day, ~180-330 MB per checkpoint, up to 32 per conversation.
                size_t seq_copies = 0, seq_ckpt = 0, n_seq_ckpt = 0;
                for (const auto & s : seqs) {
                    seq_copies += s.data_tgt.capacity() + s.data_dft.capacity();
                    for (const auto & c : s.prompt.checkpoints) {
                        seq_ckpt += c->data_tgt.capacity() + c->data_dft.capacity() + c->data_spec.capacity();
                        n_seq_ckpt++;
                    }
                }
                const size_t owned = cache_mapped + slot_ckpt + seq_ckpt; // may exceed live: a slot and the cache can share a checkpoint payload
                struct mallinfo2 mi = mallinfo2();
                const double G = 1024.0 * 1024.0 * 1024.0;

                // free arena chunks stay resident until trimmed: every HTTP thread gets an arena, and glibc only
                // trims the top of each. LLAMA_SERVER_MALLOC_TRIM_MIB sets the threshold, 0 = off
                static const size_t trim_at = [] {
                    if (const char * v = std::getenv("LLAMA_SERVER_MALLOC_TRIM_MIB")) {
                        return (size_t) std::strtoull(v, nullptr, 10) << 20;
                    }
                    return (size_t) 512 << 20;
                }();
                double trimmed = 0.0;
                if (trim_at > 0 && mi.fordblks > trim_at) {
                    const size_t before = rss;
                    malloc_trim(0);
                    mi = mallinfo2();
                    if (FILE * f = fopen("/proc/self/statm", "r")) {
                        long pages = 0, res = 0;
                        if (fscanf(f, "%ld %ld", &pages, &res) == 2) {
                            rss = (size_t) res * (size_t) sysconf(_SC_PAGESIZE);
                        }
                        fclose(f);
                    }
                    trimmed = before > rss ? (before - rss) / G : 0.0;
                }

                // RSS the figures above do not own: ROCr/CUDA pinned host memory is shared anonymous (RssShmem),
                // locked pages are the state slabs, swapped pages are not in RSS at all
                size_t st_anon = 0, st_shmem = 0, st_lck = 0, st_swap = 0;
                if (FILE * f = fopen("/proc/self/status", "r")) {
                    char line[256];
                    while (fgets(line, sizeof(line), f)) {
                        size_t kib = 0;
                        if (sscanf(line, "RssAnon: %zu kB", &kib) == 1) { st_anon = kib << 10; }
                        else if (sscanf(line, "RssShmem: %zu kB", &kib) == 1) { st_shmem = kib << 10; }
                        else if (sscanf(line, "VmLck: %zu kB", &kib) == 1) { st_lck = kib << 10; }
                        else if (sscanf(line, "VmSwap: %zu kB", &kib) == 1) { st_swap = kib << 10; }
                    }
                    fclose(f);
                }
                // the MiB tail is the same numbers at the resolution a small tier is read at
                // the mover's staging is host RAM held for reads in flight: counted here so it cannot grow unseen
                const size_t staging = prompt_cache ? prompt_cache->stage_bytes.load() : 0;
                SRV_INF("[mem] rss %.1f GiB | state bufs in use %.1f GiB in %zu (cache %.1f [%zu of %zu entries resident, %.1f state + %.1f checkpoints, %.1f held and on no file in %zu of a %.1f MiB budget], slot checkpoints %.1f in %zu, registry checkpoints %.1f in %zu over %zu sequences, other %.1f), pooled %.1f GiB in %zu | sequence copies %.1f GiB | staging %.1f MiB (peak %.1f) | glibc heap in use %.1f, free %.1f, mmapped %.1f GiB (trimmed %.1f) | anon %.1f, shmem %.1f, locked %.1f, swap %.1f GiB | MiB: rss %zu, live %zu, cache %zu, pooled %zu, staging %zu, cache data %zu, cache ckpt %zu, cache entries %zu, cache resident %zu, cache held %zu, cache held entries %zu, cache budget %zu, sequence copies %zu\n",
                        rss / G, live / G, n_live, cache_mapped / G, cache_n_res, cache_n, cache_data / G, cache_ckpt / G,
                        cache_held / G, n_held, prompt_cache ? prompt_cache->limit_size / (1024.0 * 1024.0) : 0.0,
                        slot_ckpt / G, n_slot_ckpt, seq_ckpt / G, n_seq_ckpt, seqs.size(),
                        (live > owned ? live - owned : 0) / G, pooled / G, n_pooled,
                        seq_copies / G, staging / (1024.0 * 1024.0), prompt_cache ? prompt_cache->stage_bytes_peak.load() / (1024.0 * 1024.0) : 0.0,
                        mi.uordblks / G, mi.fordblks / G, mi.hblkhd / G, trimmed,
                        st_anon / G, st_shmem / G, st_lck / G, st_swap / G,
                        rss >> 20, live >> 20, cache_mapped >> 20, pooled >> 20, staging >> 20,
                        cache_data >> 20, cache_ckpt >> 20, cache_n, cache_n_res,
                        cache_held >> 20, n_held, prompt_cache ? prompt_cache->limit_size >> 20 : 0, seq_copies >> 20);
                SRV_INF("[mem] restores refused for cells: %llu deferred to wait, %llu waits timed out into a prefill, %llu installs lost\n",
                        (unsigned long long) n_restore_waits, (unsigned long long) n_restore_timeouts,
                        (unsigned long long) n_install_lost);
                SRV_INF("[mem] takeovers that waited for a sequence to reach the disk: %llu, drains given up: %llu\n",
                        (unsigned long long) n_release_waits, (unsigned long long) n_release_abandoned);
                {
                    size_t n_fr = 0, b_fr = 0;
                    common_state_buf_fresh_stats(n_fr, b_fr);
                    uint64_t n_al = 0, b_al = 0;
                    using alloc_fn_t = void (*)(uint64_t *, uint64_t *);
                    static const alloc_fn_t alloc_fn = (alloc_fn_t) dlsym(RTLD_DEFAULT, "llama_alloc_counts");
                    if (alloc_fn != nullptr) {
                        alloc_fn(&n_al, &b_al);
                    }
                    SRV_INF("[mem] allocs since start: %zu state slabs mapped (%.1f MiB), %llu heap allocations (%.1f MiB)\n",
                            n_fr, b_fr / (1024.0 * 1024.0), (unsigned long long) n_al, b_al / (1024.0 * 1024.0));
                    size_t ar_size = 0, ar_used = 0, ar_fb = 0;
                    common_state_buf_arena_stats(ar_size, ar_used, ar_fb);
                    if (ar_size > 0) {
                        SRV_INF("[mem] state arena: %zu of %zu MiB in use, %zu request(s) it could not place\n",
                                ar_used >> 20, ar_size >> 20, ar_fb);
                    }
                }
                {
                    int n_in = 0, n_wait = 0;
                    size_t b_in = 0, b_wait = 0;
                    server_http_admit_stats(n_in, b_in, n_wait, b_wait);
                    if (n_in > 0 || n_wait > 0) {
                        SRV_INF("[mem] http: %d admitted (%.1f MiB of bodies), %d waiting (%.1f MiB)\n",
                                n_in, b_in / (1024.0 * 1024.0), n_wait, b_wait / (1024.0 * 1024.0));
                    }
                }
                if (metrics.n_restore_dropped > 0) {
                    SRV_INF("[mem] restores dropped for a gone task: %llu, each released its seat\n",
                            (unsigned long long) metrics.n_restore_dropped);
                }
                // restore read buffers: allocs should stop growing once the first restores have run
                const auto bp = cache_buf_pool::shared().stats();
                if (bp.n_alloc > 0) {
                    SRV_INF("[mem] l2 read bufs: idle %zu MiB in %zu of a %zu MiB cap, in use %zu MiB | allocs %llu, reuses %llu, frees %llu\n",
                            bp.bytes_idle >> 20, bp.n_idle, cache_buf_pool::shared().max_idle_bytes() >> 20,
                            bp.bytes_out >> 20, (unsigned long long) bp.n_alloc, (unsigned long long) bp.n_reuse,
                            (unsigned long long) bp.n_free);
                }
            }
        }
        spec_round_lap(__LINE__);

        // [l2-wear] the disk tier's own write accounting, on the same cadence as [mem] and for the same reason: a
        // figure nobody can read without a profiler is a figure nobody tunes. The counters are cumulative from
        // process start and /metrics carries the same ones, so missing a line loses nothing
        if (prompt_cache) {
            static const int64_t wear_log_ms = [] {
                if (const char * v = std::getenv("LLAMA_SERVER_WEAR_LOG_MS")) {
                    const int64_t n = std::strtoll(v, nullptr, 10);
                    if (n > 0) {
                        return n;
                    }
                }
                return (int64_t) 60000;
            }();

            const int64_t now = ggml_time_ms();
            if (t_last_wear_log_ms == 0 || now - t_last_wear_log_ms >= wear_log_ms) {
                t_last_wear_log_ms = now;
                SRV_INF("%s\n", prompt_cache->wear_line().c_str());
            }
        }
        spec_round_lap(__LINE__);

        // [preempt] P2 / [seats] / [deadline]: put yielded generations back on a seat.
        //
        // One scheduler, two rules (the operator's: "a hardcapped priority queue, second dimension - can we pack it").
        //
        // RULE 2, pack: a resident sequence with pending work is batched. It takes an idle seat, or a NEW one,
        // which is nobody's loss. NEW work still wins a contested idle seat: a suspended task has had a turn, the
        // deferred ones have not, and with room to grow the two never contend anyway.
        //
        // RULE 1, the hard ceiling on time asleep: once a suspended sequence has waited --slot-resume-after it
        // gets compute REGARDLESS. If no seat, id or room can be had any other way, the running generation that
        // has had its seat the longest is suspended in its place (pool_preempt_running) - with a copy when the
        // id or the cells are what is short, zero-copy when only the seat is. Good packing makes this rare: a
        // sequence that fits never waits. The deadline is the guarantee for a pool that genuinely cannot hold
        // everything, where the alternative is a long generation starving behind other long generations with
        // nothing queued to make anyone yield.
        for (;;) {
            bool progressed = false;

            for (auto * sp : seq_mid_flight(/*resident_only*/ false)) {
                server_sequence & s = *sp;

                const bool     nobody_new = queue_tasks.queue_tasks_deferred_size() == 0;
                const int64_t  waited_ms  = ggml_time_ms() - s.t_suspended_ms;
                const bool     aged       = params_base.slot_resume_after_ms >= 0 &&
                                            waited_ms >= params_base.slot_resume_after_ms;
                // the teeth: --slot-deadline-preempt (default off). Without it an aged sequence wins a seat that frees
                // up on its own and nothing is taken from anyone, as before
                const bool     force      = aged && params_base.slot_deadline_preempt;

                // can this one be seated at all? an idle seat (when nobody new is waiting for it, or this one has aged
                // past waiting), a new seat, or - past the deadline, with the teeth on - a running generation's
                const bool can_seat = ((nobody_new || aged) && seat_idle_pick() != nullptr) ||
                                      slots.size() < seat_cap() ||
                                      force;
                if (!can_seat) {
                    // oldest suspension first: if this one cannot be seated, the younger ones cannot either
                    break;
                }

                const int n_gen_at = s.n_decoded_at_suspend;

                // [pool] waiting is not the same as spinning. Every pass a suspended generation cannot seat costs an
                // id acquisition, a pool_grow attempt and the line saying the pool stays where it is. In today's
                // traffic that is about a refusal a second per replica; a stretch of one replica's log holds 560814
                // of those lines, from a build with nothing between the tries, and the requests that could have run
                // compete with the retry for the same passes. The gap doubles per failed attempt, from 200 ms to a
                // 30 s floor, and a restore that succeeds clears it. A sequence past its deadline is never gated -
                // RULE 1 is a guarantee on time asleep, not a suggestion
                if (s.offloaded() && !force && s.t_next_resume_ms > ggml_time_ms()) {
                    continue;
                }

                // the seat a preemption freed for this sequence, if one was needed on the way
                server_slot * taken = nullptr;

                if (s.offloaded()) {
                    // it needs an id back: a free one, one more from the model, or a finished conversation's (saved
                    // first) - never another yielded generation's, that would only move the problem along. Past the
                    // deadline, a running generation's (RULE 1).
                    llama_seq_id id = seq_id_acquire(/*allow_offload*/ false, "resuming a suspended generation", /*urgent*/ force);
                    if (id < 0 && force) {
                        taken = pool_preempt_running(/*offload*/ true, s, "is past its suspension deadline and needs an id");
                        if (taken != nullptr) {
                            id = seq_id_free();
                        }
                    }
                    if (id < 0) {
                        continue;
                    }

                    // [seq] T2.5, the restore side of the ladder: room first. Finished residents are evicted for it
                    // (rung 1); a pool held by RUNNING sequences means waiting, not failing - they finish or are
                    // suspended themselves, and the room appears. Past the deadline the room is MADE (RULE 1). Otherwise
                    // this one is skipped, not the list: a resident generation behind it may be holding exactly the cells
                    // it waits for, and has to run to free them.
                    bool may_wait = false;
                    seq_id_reserved = id;
                    bool restored = seq_restore_with_room(s, id, may_wait);
                    while (!restored && force && may_wait) {
                        server_slot * t = pool_preempt_running(/*offload*/ true, s, "is past its suspension deadline and needs room");
                        if (t == nullptr) {
                            break;
                        }
                        if (taken == nullptr) {
                            taken = t;
                        }
                        restored = seq_restore_with_room(s, id, may_wait);
                    }
                    seq_id_reserved = -1;

                    if (!restored) {
                        if (may_wait) {
                            if (s.n_resume_failures++ == 0) {
                                SRV_WRN("failed to resume a suspended generation (%d tokens in): no room in the KV pool yet, waiting\n", n_gen_at);
                            }
                            s.t_next_resume_ms = ggml_time_ms() + std::min<int64_t>(
                                    200LL << std::min(s.n_resume_failures, 7), 30000);
                            continue;
                        }

                        // nothing runs and nothing can be evicted, so the state does not fit an empty pool. One retry
                        // on a later pass; after that the task is answered, because a dropped entry is a client waiting
                        // forever for a generation nobody is running. (T1.4)
                        if (s.n_resume_failures++ == 0) {
                            SRV_WRN("failed to resume a suspended generation (%d tokens in), will retry once\n", n_gen_at);
                            continue;
                        }
                        SRV_ERR("failed to resume a suspended generation (%d tokens in), giving up\n", n_gen_at);
                        send_error(*s.task, "failed to resume the suspended generation: no room in the KV cache", ERROR_TYPE_SERVER);
                        seq_erase(s);
                        continue;
                    }

                    s.n_resume_failures = 0;
                    s.t_next_resume_ms  = 0;
                }

                // the seat, in rising order of cost: the one a preemption just freed; an idle one; a new one; and past
                // the deadline, a running generation's - zero-copy, its sequence stays resident (RULE 1 for the seat)
                server_slot * slot = taken;
                if (slot == nullptr && (nobody_new || aged)) {
                    slot = seat_idle_pick();
                }
                if (slot == nullptr) {
                    slot = seat_add("resuming a suspended generation");
                }
                if (slot == nullptr && force) {
                    slot = pool_preempt_running(/*offload*/ false, s, "is past its suspension deadline and needs a seat");
                }
                if (slot == nullptr) {
                    // it has its id and its cells; a seat frees up or the deadline takes one on a later pass
                    continue;
                }

                if (slot->bound()) {
                    slot->seat_release(); // its idle sequence stays resident
                }
                slot->seat_acquire(s);
                // [pool-admit] the copy this resume paid for buys a turn: the pool may not take it again first
                slot->n_gen_floor = (int64_t) slot->stats.n_gen + pool_turn_tokens_for(slot->prompt.n_tokens());

                if (aged) {
                    SLT_INF(*slot, "resumed on the deadline after %" PRId64 " ms (bound %d ms), %zu queued\n",
                            waited_ms, params_base.slot_resume_after_ms, queue_tasks.queue_tasks_deferred_size());
                }

                progressed = true;
                break; // the list changed: start over
            }

            if (!progressed) {
                break;
            }
        }
        spec_round_lap(__LINE__);

        // check if all slots are idle
        // a realtime slot waiting for audio has no work, the next audio control task wakes the loop
        {
            bool all_idle = true;

            for (auto & slot : slots) {
                if (slot.is_processing() && !slot.audio_wait) {
                    all_idle = false;
                    break;
                }
            }

            if (all_idle) {
                SRV_TRC("%s", "all slots are idle\n");

                // [seq-max] [seats] the quiet moment: no batch in flight, nothing waiting
                if (queue_tasks.queue_tasks_deferred_size() == 0) {
                    seat_shrink();
                    seq_ceiling_shrink();
                }

                metrics_flush_idle();

                return; // skip further processing

            } else {
                SRV_DBG("%s", "posting NEXT_RESPONSE\n");

                queue_tasks.get_new_id(); // the task it stands for took an id: later ids stay what they were
                queue_tasks.post_next_response();
            }
        }
        spec_round_lap(__LINE__);

        try {
            scoped_timer t(t_pre_decode, n_pre_decode);
            pre_decode();
        } catch (const std::exception & e) {
            SRV_ERR("pre_decode() failed: %s\n", e.what());
            abort_all_slots("pre_decode() failed: " + std::string(e.what()));

            // the batch is half-built and not rendered, skip now to avoid UB
            return;
        }
        spec_round_lap(__LINE__);

        // note: TTS slots bypass the shared batch entirely
        try {
            process_tts_slots();
        } catch (const std::exception & e) {
            SRV_ERR("process_tts_slots() failed: %s\n", e.what());
            abort_all_slots("process_tts_slots() failed: " + std::string(e.what()));
        }
        spec_round_lap(__LINE__);

        // so do the realtime conversations
        try {
            process_realtime_slots();
        } catch (const std::exception & e) {
            SRV_ERR("process_realtime_slots() failed: %s\n", e.what());
            abort_all_slots("process_realtime_slots() failed: " + std::string(e.what()));
        }
        spec_round_lap(__LINE__);

        GGML_ASSERT(batch.slot_batched || batch.size() == 0);

        // [pool] nothing decodes this tick and a slot was refused admission: no decode will finish and free
        // cells, pool_make_room found nothing to move, so the wait would be forever - and the loop would spin
        // (measured 2026-09-18: 49 GB of log). The deepest waiter fails; its KV is spilled, not destroyed.
        // [restore-slice] an install in flight breaks the premise: the loop does have work running - the install
        // is filling its spans - and the wait ends when it claims and the reservation goes. Failing the waiter
        // here would be the fix's own way of killing a seat that was only waiting out a sub-second install
        if (batch.size() == 0 && !(prompt_cache != nullptr && params_base.restore_install_slice_ms > 0 &&
                                   prompt_cache->install_in_flight())) {
            batch.slot_batched = nullptr; // set when the generating slots were collected, before admission refused them

            server_slot * stuck = nullptr;
            for (auto & slot : slots) {
                if (slot.pool_waiting && slot.is_processing() && (!stuck || slot.prompt.n_tokens() > stuck->prompt.n_tokens())) {
                    stuck = &slot;
                }
            }
            if (stuck) {
                SLT_WRN(*stuck, "KV pool full and nothing runs: the wait cannot end (%d tokens held)\n", stuck->prompt.n_tokens());
                fail_slot_under_pressure(*stuck, 0, 0, "Context size has been exceeded.");
            }
        }
        spec_round_lap(__LINE__);

        if (batch.slot_batched) {
            auto & slot_batched      = batch.slot_batched;
            auto & alora_scale       = batch.alora_scale;
            auto & alora_disabled_id = batch.alora_disabled_id;

            // TODO @ngxson : alora handling is too messy, need to refactor it to be more clear and maintainable
            // apply lora, only need to do it once per batch
            common_set_adapter_lora(ctx_tgt, slot_batched->lora);

            // if the lora is temporarily disabled for an alora, re-enable it
            // for next time
            if (alora_scale > 0.0f) {
                SRV_DBG("re-enabling alora with scale %f\n", alora_scale);
                slot_batched->lora[alora_disabled_id].scale = alora_scale;
            }

            llama_set_embeddings(ctx_tgt, slot_batched->need_embd());
        }
        spec_round_lap(__LINE__);

        int32_t off_next = 0;
        int32_t n_batch = llama_n_batch(ctx_tgt);
        for (int32_t off = 0; off < batch.size(); off = off_next) {
            const int32_t n_tokens = batch_cut_off_spec_groups(off, std::min(n_batch, batch.size() - off));
            try {
                scoped_timer t(t_decode, n_decode);
                // TODO @ngxson : maybe handle n_batch == 1 here instead of inside decode()

                batch.render(off, n_tokens);
                const int64_t t_decode_us = ggml_time_us();
                bool ok = decode(n_batch, off);
#ifdef DEBUG_TIMINGS
                llama_synchronize(ctx_tgt);
#endif
                const int64_t dt_us = ggml_time_us() - t_decode_us;
                spec_round_lap(__LINE__);
                if (ok && rt_tr_on) {
                    server_rt_trace_view v;
                    v.n   = n_tokens;
                    v.ub  = rt_trace_ub();
                    v.dec = (float) dt_us / 1000.0f;
                    for (int32_t i = off; i < off + n_tokens; ++i) {
                        v.np += batch.tokens[i].is_prompt ? 1 : 0;
                    }
                    rt_tr.views.push_back(v);
                }

                if (ok) {
                    // the live counters move with the work, not with the request: a prefill under way reads
                    // through /metrics instead of appearing as one jump when it ends
                    {
                        uint64_t n_prompt = 0;
                        uint64_t n_gen    = 0;

                        for (int32_t i = off; i < off + n_tokens; ++i) {
                            if (batch.tokens[i].is_prompt) {
                                n_prompt++;
                            } else {
                                n_gen++;
                            }
                        }

                        metrics.add_decode(n_prompt, n_gen, (uint64_t) dt_us);
                        progress_mark();

                        // [spec-ctrl] the verify's price by rows, a pure-decode view only, without the draft
                        if (n_prompt == 0 && n_gen > 0 && common_speculative_wants_cost(spec.get())) {
                            int n_depth = 0;
                            iterate(slots, [&](server_slot & s) {
                                if (s.state == SLOT_STATE_GENERATING && s.i_batch >= off && s.i_batch < off + n_tokens) {
                                    n_depth = std::max(n_depth, s.prompt.n_tokens());
                                }
                            });
                            common_speculative_observe_verify(spec.get(), (int32_t) n_gen, n_depth, (float) dt_us / 1000.0f);
                        }

                        // [spec-cost] the round's price at the shape it ran at. Only a pure-decode view: a view
                        // carrying prompt tokens is priced by its chunk, not by its rows
                        if (params_base.speculative.draft.cost_depth_max > 0 && n_prompt == 0 && n_gen > 0) {
                            int n_depth = 0;

                            // only the seats inside this view ran a round of this shape
                            iterate(slots, [&](server_slot & s) {
                                if (s.state == SLOT_STATE_GENERATING && s.i_batch >= off && s.i_batch < off + n_tokens) {
                                    n_depth = std::max(n_depth, s.prompt.n_tokens());
                                    s.cost_last_rows = n_gen;
                                }
                            });

                            round_cost.add(n_gen, n_depth,
                                (float) dt_us / 1000.0f + t_draft_ms);
                            t_draft_ms = 0.0f;
                        }

                        // [wall] --decode-share-ms: what the generating slots have been paid since the last batch that
                        // carried a chunk. The same sample the metrics take, so a step is priced as the forward plus
                        // its sync, which is what a decoder actually waits through.
                        if (params_base.decode_share_ms > 0) {
                            if (n_prompt > 0) {
                                decode_ms_since_prefill = 0;
                            } else {
                                decode_ms_since_prefill += dt_us / 1000;
                            }
                        }
                    }

                    // move the head of the batch forward with the number of tokens we just processed
                    off_next = off + n_tokens;

                    // on successful decode, restore the original batch size
                    n_batch = llama_n_batch(ctx_tgt);

                    // the rows this view placed are the ones the writer may copy: nothing here is half-written,
                    // so a snapshot taken now is a state the next turn can restore
                    spec_round_lap(__LINE__);
                    prompt_write_through();
                    spec_round_lap(__LINE__);
                } else {
                    // try again with the updated n_batch
                    continue;
                }
            } catch (const std::exception & e) {
                SRV_ERR("decode() failed: %s\n", e.what());
                abort_all_slots("decode() failed: " + std::string(e.what()));
                break; // stop any further processing
            }

            try {
                scoped_timer t(t_post_decode, n_post_decode);
                const int64_t t_post_us = ggml_time_us();
                post_decode(n_tokens, off);
                if (rt_tr_on && !rt_tr.views.empty()) {
                    rt_tr.views.back().post = (float) (ggml_time_us() - t_post_us) / 1000.0f;
                }
                spec_round_lap(__LINE__);
            } catch (const std::exception & e) {
                SRV_ERR("post_decode() failed: %s\n", e.what());
                abort_all_slots("post_decode() failed: " + std::string(e.what()));
                break; // stop any further processing
            }
        }
    }

    // realtime conversations (SERVER_TASK_TYPE_REALTIME) drive their own decode loop, see server_realtime_slot
    void process_realtime_slots() {
        iterate(slots, [&](server_slot & slot) {
            if (!slot.is_processing() || !slot.rt) {
                return;
            }
            if (!slot.rt->update()) {
                send_error(slot, slot.rt->error, slot.rt->error_type);
                slot.release();
                return;
            }
            slot.audio_wait = slot.rt->is_idle();
        });
    }

    void process_tts_slots() {
        iterate(slots, [&](server_slot & slot) {
            if (!slot.is_processing() || slot.task->type != SERVER_TASK_TYPE_TTS) {
                return;
            }

            llama_set_embeddings(ctx_tgt, true);

            if (slot.state == SLOT_STATE_PROCESSING_PROMPT) {
                const int32_t ret = slot.tts.ctx.step_prompt(llama_n_batch(ctx_tgt));
                if (ret < 0) {
                    send_error(slot, "TTS prompt processing failed", ERROR_TYPE_SERVER);
                    slot.release();
                } else if (ret == 0) {
                    // done prompt, do sample and save h_state_prompt
                    slot.tts.sampled = common_sampler_sample(slot.smpl.get(), ctx_tgt, -1);
                    common_sampler_accept(slot.smpl.get(), slot.tts.sampled, true);
                    const float * h_embd = llama_get_embeddings_ith(ctx_tgt, -1);
                    slot.tts.h_state_prompt.assign(h_embd, h_embd + llama_model_n_embd(model_tgt));
                    slot.tts.h_state = slot.tts.h_state_prompt.data();
                    slot.state = SLOT_STATE_GENERATING;
                }
                return;
            }

            const int32_t n_predict = slot.tts.ctx.max_frames(slot.n_predict_max);
            if (slot.tts.stop || slot.tts.n_decoded >= n_predict) {
                int32_t      sample_rate = 0;
                const char * data        = nullptr;
                size_t       data_len    = 0;
                // generation truly ends here: force out any sub-window remainder still buffered
                if (slot.tts.ctx.flush() != 0 || slot.tts.ctx.get_output(&sample_rate, &data, &data_len) != 0) {
                    send_error(slot, "failed to finalize TTS output", ERROR_TYPE_SERVER);
                } else {
                    send_tts_result(slot, sample_rate, data, data_len, true);
                }
                slot.release();
                return;
            }

            const float * h_state_next = nullptr;
            bool          stop         = false;
            if (slot.tts.ctx.step_gen(slot.tts.sampled, slot.tts.h_state, &h_state_next, &stop) != 0) {
                send_error(slot, "TTS generation failed", ERROR_TYPE_SERVER);
                slot.release();
                return;
            }
            if (h_state_next == nullptr) {
                // end-of-speech without a new frame (e.g. pocket-tts eos head)
                slot.tts.stop = true;
                return;
            }
            slot.tts.h_state = h_state_next;
            slot.tts.n_decoded++;
            slot.tts.stop = stop;

            if (!stop) {
                slot.tts.sampled = common_sampler_sample(slot.smpl.get(), ctx_tgt, -1);
                common_sampler_accept(slot.smpl.get(), slot.tts.sampled, true);
            }

            if (slot.task->params.stream) {
                int32_t      sample_rate = 0;
                const char * data        = nullptr;
                size_t       data_len    = 0;
                if (slot.tts.ctx.get_output(&sample_rate, &data, &data_len) != 0) {
                    send_error(slot, "TTS streaming output failed", ERROR_TYPE_SERVER);
                    slot.release();
                } else if (data_len > 0) {
                    send_tts_result(slot, sample_rate, data, data_len, false);
                }
            }
        });
    }

    // [layer-yield] a prompt with a ubatch of work left beside a generating slot: this tick is the prompt alone
    bool yield_wanted() const {
        // a hold tick that does not pause stalls every generating slot for its whole ubatch
        if (params_base.prefill_yield_layers <= 0 || yield_nested || !llama_layer_yield_ready(ctx_tgt)) {
            return false;
        }
        bool gen = false;
        bool pre = false;
        for (const auto & slot : slots) {
            if (!slot.is_processing() || !slot.task || slot.task->type == SERVER_TASK_TYPE_TTS ||
                    slot.task->type == SERVER_TASK_TYPE_REALTIME) {
                continue;
            }
            if (slot.state == SLOT_STATE_GENERATING) {
                gen = true;
            } else if ((slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_STARTED) && !slot.pool_waiting &&
                    slot.task->n_tokens() - slot.prompt.n_tokens() >= params_base.prefill_yield_min) {
                pre = true;
            }
        }
        return gen && pre;
    }

    static void yield_trampoline(void * user_data) {
        static_cast<server_context_impl *>(user_data)->yield_step();
    }

    // [layer-yield] one step of the generating slots inside a pause of the prefill ubatch. Nothing here may touch
    // the paused sequences or resize memory: no prompt work, no room made by moving others, no context shift
    void yield_step() {
        // LLAMA_YIELD_NOOP=1 (debug): pause but step nothing, to separate the cut from the steps in a bit-identity A/B
        static const bool noop = getenv("LLAMA_YIELD_NOOP") != nullptr && atoi(getenv("LLAMA_YIELD_NOOP")) != 0;
        if (!yield_hold || yield_nested || noop) {
            return;
        }
        // a pause in a decode that runs inside yield_to_queue (an image chunk): the worker may be handling tasks
        // and the step's own draft would nest the yield
        if (queue_tasks.in_yield()) {
            return;
        }
        bool any = false;
        for (const auto & slot : slots) {
            any |= slot.is_processing() && slot.state == SLOT_STATE_GENERATING;
        }
        if (!any) {
            return;
        }

        yield_nested = true;
        std::swap(batch, batch_yield);

        // the prefill's output rows are read after the pause, not by this step's post_decode
        std::vector<std::pair<server_slot *, int32_t>> held;
        for (auto & slot : slots) {
            if (slot.state != SLOT_STATE_GENERATING && slot.i_batch >= 0) {
                held.emplace_back(&slot, slot.i_batch);
                slot.i_batch = -1;
            }
        }
        const server_rt_plan rt_plan_outer   = rt_plan;
        const server_rt_kind rt_actual_outer = rt_actual;
        server_rt_trace_rec  rt_tr_outer     = std::move(rt_tr);
        const bool           rt_tr_on_outer  = rt_tr_on;
        rt_tr    = server_rt_trace_rec{};
        rt_tr_on = false;

        const int64_t t0 = ggml_time_us();
        try {
            pre_decode_once();   // books the emissions so far and begins this step's trace record
            if (rt_tr_on) {
                rt_tr.nested = true;
                rt_trace_batch();
            }
            // a refused step fails one slot and drops its tokens (fail_slot_under_pressure): the rest goes again, as
            // in update_slots. Left undecoded, the others keep their draft rows booked and the next pause asserts
            int32_t n_batch = llama_n_batch(ctx_tgt);
            for (size_t attempt = 0; batch.size() > 0 && attempt <= slots.size(); ++attempt) {
                const int32_t n_tokens = batch.size();
                batch.render(0, n_tokens);
                const int64_t t_dec = ggml_time_us();
                if (decode(n_batch, 0)) {
                    const int64_t dt_us = ggml_time_us() - t_dec;
                    metrics.add_decode(0, (uint64_t) n_tokens, (uint64_t) dt_us);
                    progress_mark();
                    if (rt_tr_on) {
                        server_rt_trace_view v;
                        v.n   = n_tokens;
                        v.ub  = rt_trace_ub();
                        v.dec = (float) dt_us / 1000.0f;
                        rt_tr.views.push_back(v);
                    }
                    post_decode(n_tokens, 0);
                    n_yield_steps++;
                    break;
                }
            }
        } catch (const std::exception & e) {
            SRV_ERR("[layer-yield] step inside a prefill pause failed: %s\n", e.what());
        }
        rt_sched.book(ggml_time_us(), rt_seqs());
        if (rt_tr_on) {
            rt_trace_end(ggml_time_us() - t0);
        }

        rt_plan   = rt_plan_outer;
        rt_actual = rt_actual_outer;
        rt_tr     = std::move(rt_tr_outer);
        rt_tr_on  = rt_tr_on_outer;
        if (rt_tr_on) {
            rt_tr.n_yield++;
        }
        for (auto & [slot, i] : held) {
            slot->i_batch = i;
        }
        std::swap(batch, batch_yield);
        yield_nested = false;
    }

    void pre_decode() {
        start_waiting_slots();
        // the recomputed tokens of a paused request are decoded by now, it goes on where it was
        iterate(slots, [&](server_slot & slot) {
            if (slot.state == SLOT_STATE_PREEMPTED && slot.prompt.n_tokens() == (int32_t) slot.preempt_tokens.size()) {
                SLT_INF(slot, "recomputed %d tokens, resuming the request\n", slot.prompt.n_tokens());
                slot.state = slot.preempt_state;
                slot.preempt_tokens.clear();
                slot.prompt.checkpoints = std::move(slot.preempt_checkpoints);

                if (slot.state == SLOT_STATE_GENERATING && slot.can_speculate()) {
                    common_speculative_begin(spec.get(), slot.seq_id, slot.prompt.tokens.get_text_tokens());
                }

                // to prevent starvation, requests that waited while a request was paused can start again
                queue_tasks.pop_deferred_task(slot.id, [this](const server_task & t) { return admission_rank(t); });
            }
        });

        // the last hold tick did not pause (a recurrent snapshot in its ubatch, a refusal the context check cannot
        // see): the generating slots ride along this tick
        const bool yield_missed = yield_n_pauses_hold >= 0 && llama_layer_yield_count(ctx_tgt) == yield_n_pauses_hold;
        yield_hold = !yield_missed && yield_wanted();
        yield_n_pauses_hold = yield_hold ? llama_layer_yield_count(ctx_tgt) : -1;
        if (yield_missed) {
            SRV_DBG("%s", "[layer-yield] the last hold tick did not pause, not holding this one\n");
        }
        pre_decode_once();
        // [layer-yield] the prompt was not admitted after all: the generating slots step as usual
        if (yield_hold && batch.size() == 0) {
            yield_hold = false;
            yield_n_pauses_hold = -1;
            pre_decode_once();
        }
        // [rt-sched] a fast step whose sequences were all refused or waiting would leave the tick empty and
        // read as a stuck pool; build it again with everything in
        if (rt_plan.kind == RT_FAST && batch.size() == 0) {
            rt_force_all = true;
            pre_decode_once();
            rt_force_all = false;
        }
        rt_classify_batch();
        if (rt_tr_on) {
            rt_trace_batch();
        }
    }

    // pre_decode_once()'s slot lists, kept for their capacity
    std::vector<server_slot *> pre_generating;
    std::vector<server_slot *> pre_drafting;

    void pre_decode_once() {
        // apply context-shift if needed
        // TODO: simplify and improve
        iterate(slots, [&](server_slot & slot) {
            // [layer-yield] a shift waits for a memory update, which a pause defers
            if (yield_nested) {
                return;
            }
            if (slot.task && (slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME)) {
                // TTS and realtime conversation slots drive their own decode loop, never enter the shared batch
                return;
            }
            if (slot.state == SLOT_STATE_GENERATING && slot.prompt.n_tokens() + 1 >= slot.n_ctx) {
                if (!params_base.ctx_shift) {
                    // this check is redundant (for good)
                    // we should never get here, because generation should already stopped in process_token()
                    send_error(slot, "context shift is disabled", ERROR_TYPE_SERVER);
                    slot.release();
                    return;
                }

                if (mctx) {
                    // we should never reach this because params_base.ctx_shift is automatically disabled if mmproj is loaded
                    // we don't support ctx_shift because an image chunk may contains multiple tokens
                    GGML_ABORT("not supported by multimodal");
                }

                if (slot.task->is_parent() || slot.task->is_child()) {
                    send_error(slot, "context shift cannot be used for shared prompt", ERROR_TYPE_SERVER);
                    slot.release();
                    return;
                }

                // Shift context
                int n_keep = slot.task->params.n_keep < 0 ? slot.task->n_tokens() : slot.task->params.n_keep;

                if (add_bos_token) {
                    n_keep += 1;
                }

                n_keep = std::min(slot.n_ctx - 4, n_keep);

                const int n_left    = slot.prompt.n_tokens() - n_keep;
                int       n_discard = slot.task->params.n_discard ? slot.task->params.n_discard : (n_left / 2);

                // ref: https://github.com/ggml-org/llama.cpp/pull/24786
                n_discard = std::clamp(n_discard, 0, std::max(0, n_left - 1));

                SLT_WRN(slot, "slot context shift, n_keep = %d, n_left = %d, n_discard = %d\n", n_keep, n_left, n_discard);

                slot.mem.seq_rm (slot.seq_id, n_keep            , n_keep + n_discard);
                slot.mem.seq_add(slot.seq_id, n_keep + n_discard, slot.prompt.tokens.pos_next(), -n_discard);

                // add generated tokens to cache
                // ref: https://github.com/ggml-org/llama.cpp/pull/16818#discussion_r2473269481
                {
                    GGML_ASSERT(!slot.prompt.tokens.has_mtmd);

                    llama_tokens new_tokens = slot.prompt.tokens.get_tokens(); // copy
                    for (size_t i = n_keep + n_discard; i < new_tokens.size(); i++) {
                        new_tokens[i - n_discard] = new_tokens[i];
                    }

                    new_tokens.resize(slot.prompt.tokens.size() - n_discard);

                    slot.prompt.clear();
                    slot.prompt.tokens.insert(new_tokens);
                }

                // the rows moved: a file written before the shift describes positions that no longer exist, so
                // nothing of this conversation is on disk any more - the cursor and the group list go with it
                slot.wt_cut(0, 0);

                slot.truncated = true;
            }
        });

        // start populating the batch for this iteration
        batch.clear();
        snap_locked = false;
        n_lp_batch  = 0;
        iterate(slots, [&](server_slot & slot) {
            slot.lp_rows.clear();
        });

        rt_plan_tick();

        // track if given slot can be batched with slots already in the batch
        auto & slot_batched = batch.slot_batched;

        auto & generating = pre_generating;
        auto & drafting   = pre_drafting;
        generating.clear();
        drafting.clear();

        // [spec-group-rows] how many sequences will verify this round, so each can be held to its share of the rows
        const int32_t group_rows = spec ? params_base.speculative.draft.group_rows : 0;
        int32_t n_gen_round = 0;
        int32_t i_gen_round = 0;
        if (group_rows > 0) {
            for (const auto & slot : slots) {
                if (slot.state == SLOT_STATE_GENERATING && !rt_skip(slot)) {
                    n_gen_round++;
                }
            }
        }

        // [spec-group-depth] one draft depth for every generating sequence, so the verify ubatch never splits
        const int32_t group_depth = spec && params_base.speculative.draft.group_depth ? group_pick_depth() : -1;

        // [spec-copy] a lone generating sequence may verify a copy past the group's depth: no other sequence's
        // rows share its ubatch, so a longer verify splits nothing
        int32_t n_generating = 0;
        const bool spec_copy = spec && common_speculative_has_copy(spec.get());
        const auto & adapt_cfg = common_spec_adapt_cfg::env();
        if (spec_copy || adapt_cfg.on()) {
            for (const auto & slot : slots) {
                n_generating += slot.state == SLOT_STATE_GENERATING && !rt_skip(slot) ? 1 : 0;
            }
        }

        // determine which slots are generating and drafting
        iterate(slots, [&](server_slot & slot) {
            if (slot.state != SLOT_STATE_GENERATING || slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME) {
                return;
            }

            if (slot.audio_stream && !slot_audio_step(slot)) {
                return; // waiting for audio, or the stream ended
            }

            // [rt-sched] a deep or background sequence sits this step out; its draft waits for the next one
            if (rt_skip(slot)) {
                return;
            }

            // [layer-yield] the generating slots step inside the prefill's pauses; one at the context end waits
            if (yield_hold && (!yield_nested || slot.prompt.n_tokens() + 1 >= slot.n_ctx)) {
                return;
            }

            // check if we can batch this slot with the previous one
            if (!slot_batched) {
                slot_batched = &slot;
            } else if (!slot_batched->can_batch_with(slot)) {
                return;
            }

            generating.push_back(&slot);

            if (spec) {
                common_speculative_get_draft_params(spec.get(), slot.seq_id).drafting = false;

                const bool use_ckpt_tgt = ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
                const bool use_ckpt_dft = ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

                // [draft-state] a seat restored without its draft drafts nothing: every proposal over the hole in
                // its draft KV is rejected, so the call is the only cost speculation still has (see prompt_load)
                int n_draft_max = slot.spec_off ? 0 : slot.get_n_draft_max();
                const int n_draft_copy = spec_copy && n_generating == 1 ?
                    std::min(n_draft_max, params_base.speculative.copy.n_max) : -1;

                // [spec-adapt] a lone sequence whose window accepted too little decodes serially for a while. In a
                // group a serial row would split the verify ubatch, so there the depth policies decide
                if (n_draft_max > 0 && adapt_cfg.on() && n_generating == 1 && !slot.spec_serial.allow_draft()) {
                    n_draft_max = 0;
                }

                // [spec-adaptive] and the cap this sequence's recent acceptance earned (0 = uncapped)
                if (n_draft_max > 0 && slot.spec_adapt_cap > 0) {
                    n_draft_max = std::min(n_draft_max, slot.spec_adapt_cap);
                }

                // [--spec-cost-depth] and the depth this seat can afford at the shape its rounds run at
                if (n_draft_max > 0 && params_base.speculative.draft.cost_depth_max > 0) {
                    n_draft_max = cost_pick_depth(slot, n_draft_max);
                }

                if (n_draft_max > 0 && group_depth >= 0) {
                    n_draft_max = std::min(n_draft_max, group_depth);
                }

                // [spec-group-rows] and its share of the group's verify rows: rows/k each, the remainder to the first
                if (n_draft_max > 0 && group_rows > 0 && n_gen_round > 1) {
                    const int32_t share = group_rows / n_gen_round + (i_gen_round < group_rows % n_gen_round ? 1 : 0);
                    n_draft_max = std::min(n_draft_max, std::max(1, share - 1));
                }
                i_gen_round++;

                // a draft starts from the last accepted token; without one the draft would read a junk id
                if (n_draft_max > 0 && slot.sampled == LLAMA_TOKEN_NULL) {
                    SLT_WRN(slot, "%s", "no sampled token yet, not drafting this step\n");
                } else if (n_draft_max > 0) {
                    GGML_ASSERT(slot.can_speculate());

                    // stale candidates: a replay never reads them, a new draft refills them
                    slot.spec_draft_q.clear();

                    if (!slot.spec_draft.empty()) {
                        // we have a previous (partial) draft to reuse
                        if (use_ckpt_tgt) {
                            GGML_ASSERT(!slot.spec_ckpt.empty());
                        }
                    } else {
                        GGML_ASSERT(slot.spec_i_batch.empty());

                        slot.spec_ckpt.update_pos(
                                slot.prompt.n_tokens(),
                                llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.seq_id),
                                llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.seq_id));

                        if (use_ckpt_dft) {
                            slot.spec_ckpt.update_dft(ctx_dft, slot.seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                        }

                        slot.prompt.tokens.get_text_tokens(slot.spec_prompt);

                        const bool spec_reject = slot.use_spec_rejection();

                        common_speculative_get_draft_params(spec.get(), slot.seq_id) = {
                            /* .drafting = */ true,
                            /* .n_max    = */ n_draft_max,
                            /* .pos0     = */ slot.prompt.tokens.pos_next(),
                            /* .id_last  = */ slot.sampled,
                            /* .prompt   = */ &slot.spec_prompt,
                            /* .result   = */ &slot.spec_draft,
                            /* .result_q = */ spec_reject ? &slot.spec_draft_q : nullptr,
                            /* .temp     = */ slot.task->params.sampling.temp,
                            /* .seed     = */ slot.task->params.sampling.seed,
                        };
                        common_speculative_get_draft_params(spec.get(), slot.seq_id).n_max_copy = n_draft_copy;

                        drafting.push_back(&slot);
                    }
                }
            }
        });

        // [seq-split] rounds whose generating ids are not one consecutive range run as more than one ubatch
        if (generating.size() > 1 && !params_base.kv_unified) {
            llama_seq_id lo = INT32_MAX, hi = -1;
            for (const auto * g : generating) {
                lo = std::min(lo, g->seq_id);
                hi = std::max(hi, g->seq_id);
            }
            if (hi - lo + 1 != (llama_seq_id) generating.size()) {
                static uint64_t n_split = 0;
                if (n_split++ % 256 == 0) {
                    std::string ids;
                    for (const auto * g : generating) {
                        ids += string_format(" %d", g->seq_id);
                    }
                    SRV_INF("[seq-split] %llu round(s) so far with split generating ids, now:%s\n",
                            (unsigned long long) n_split, ids.c_str());
                }
            }
        }

        // generate the actual drafts (if any)
        if (!drafting.empty()) {
            const int64_t t_draft_us = ggml_time_us();

            queue_tasks.yield_to_queue([&]() {
                common_speculative_draft(spec.get());
            });

            // a deeper draft is one more pass like this one, so it belongs in the round's price
            t_draft_ms = (float) (ggml_time_us() - t_draft_us) / 1000.0f;
            spec_round_prof().cur_draft += ggml_time_us() - t_draft_us;
        }

        // make checkpoints if needed
        iterate(drafting, [&](server_slot & slot) {
            auto & draft = slot.spec_draft;
            auto & ckpt  = slot.spec_ckpt;

            slot.stats.n_draft_tokens += draft.size();

            // TODO: avoid restoring the draft context and re-evaluating the drafted tokens when not needed [TAG_SPEC_AVOID_DRAFT_REEVAL]
            const bool use_ckpt_dft = ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

            if (ctx_dft) {
                if (use_ckpt_dft) {
                    GGML_ASSERT(ckpt.load_dft(ctx_dft, slot.seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                }

                if (!llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.seq_id, ckpt.pos_max + 1, -1)) {
                    GGML_ABORT("failed to remove sequence %d\n", slot.seq_id);
                }
            }

            if (!draft.empty()) {
                const bool use_ckpt_tgt =
                    ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                   (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && draft.size() > llama_n_rs_seq(ctx_tgt));

                const bool use_ckpt_dft =
                   (ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && draft.size() > llama_n_rs_seq(ctx_dft));

                if (use_ckpt_tgt) {
                    //const int64_t t_start = ggml_time_us();

                    // [arena] no room for the rollback point: this step verifies no draft
                    try {
                        ckpt.update_tgt(ctx_tgt, slot.seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                    } catch (const common_state_buf_full &) {
                        SLT_WRN(slot, "%s", "no room in the state arena for the speculative checkpoint, drafting off this step\n");
                        draft.clear();
                        return;
                    }

                    //const int64_t t_total = ggml_time_us() - t_start;
                    //printf("checkpoint total: %f ms\n", t_total / 1000.0);

                    SLT_DBG(slot, "created speculative checkpoint (pos_min = %d, pos_max = %d, n_tokens = %d, size = %.3f MiB, draft = %.3f MiB)\n",
                            ckpt.pos_min, ckpt.pos_max, slot.prompt.n_tokens(),
                            (float) ckpt.size() / 1024 / 1024,
                            (float) ckpt.data_dft.size() / 1024 / 1024);
                }

                if (use_ckpt_dft) {
                    try {
                        ckpt.update_dft(ctx_dft, slot.seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                    } catch (const common_state_buf_full &) {
                        SLT_WRN(slot, "%s", "no room in the state arena for the draft checkpoint, drafting off this step\n");
                        draft.clear();
                        return;
                    }
                }
            }
        });

        // update the batch with the sampled/drafted tokens - each admitted against the pool first: its sampled
        // token plus the draft it verifies. A generation that does not fit waits this tick; its draft stays
        // for the next one (the "previous draft to reuse" branch above)
        iterate(generating, [&](server_slot & slot) {
            // an earlier slot's admission may have suspended this one (pool_make_room): its task moved to
            // its sequence record and it is no longer in this batch
            if (!slot.is_processing() || !slot.task || slot.state != SLOT_STATE_GENERATING) {
                return;
            }
            const int32_t n_need = 1 + (int32_t) slot.spec_draft.size();
            if (!pool_admit(slot, n_need, "a generation's next step")) {
                return;
            }
            slot.handle_last_sampled_token(batch);
        });

        // [layer-yield] inside a pause: the generating slots only
        if (yield_nested) {
            return;
        }

        // process in chunks of params.n_batch
        int32_t n_batch  = llama_n_batch(ctx_tgt);
        int32_t n_ubatch = llama_n_ubatch(ctx_tgt);

        auto & alora_scale       = batch.alora_scale;
        auto & alora_disabled_id = batch.alora_disabled_id;

        // [priority] --prefill-priority: the capped pass goes to the lowest (class, key) - interactive before
        // batch, today's key inside a class. The scan sits above the decode-owed check because that check pays
        // the generating slots by the holder's class. A batch prompt passed over --prefill-priority-max-passes
        // capped passes ranks at the head of the interactive class until a chunk lands, then ages again
        server_slot * prefill_holder = nullptr;
        bool          holder_aged    = false;   // the holder is a batch prompt past its bound: it ranks interactive
        const bool    order_srf      = params_base.prefill_order_policy == 1;
        if (params_base.prefill_priority && params_base.prefill_chunk > 0) {
            const int64_t now_ms = ggml_time_ms();
            const int64_t max_pp = params_base.prefill_priority_max_passes;
            int64_t       best_cls = 0;
            int64_t       best_key = 0;
            for (auto & slot : slots) {
                if (!slot.is_processing() || slot.pool_waiting || !slot.task || slot.task->is_child() ||
                        (slot.state != SLOT_STATE_PROCESSING_PROMPT && slot.state != SLOT_STATE_STARTED) ||
                        !slot.can_split() || slot.task->type != SERVER_TASK_TYPE_COMPLETION ||
                        slot.task->n_tokens() - slot.prompt.n_tokens() <= 0) {
                    continue;
                }
                int64_t cls = slot.task->priority ? 1 : 0;
                if (cls == 1 && max_pp > 0) {
                    if (slot.p_prompt_wait_base < 0) {
                        slot.p_prompt_wait_base = n_prefill_passes;
                    }
                    if (n_prefill_passes - slot.p_prompt_wait_base >= max_pp) {
                        cls = -1;   // aged: the head of the interactive class until its next chunk
                    }
                }
                int64_t key = slot.t_last_chunk_ms;
                if (order_srf) {
                    // the aged key the scan below computes, verbatim: priority ranks by class first and must
                    // not silently lose srf's ageing of length-and-wait when the two flags are combined
                    const int64_t remaining  = slot.task->n_tokens() - slot.prompt.n_tokens();
                    const int64_t max_wait   = params_base.prefill_max_wait_ms;
                    const int64_t max_passes = params_base.prefill_max_wait_passes;
                    if (slot.t_prompt_start_ms == 0) {
                        slot.t_prompt_start_ms = now_ms;
                    }
                    if (max_passes >= 0) {
                        if (slot.p_prompt_wait_base < 0) {
                            slot.p_prompt_wait_base = n_prefill_passes;
                        }
                        const int64_t passed = n_prefill_passes - slot.p_prompt_wait_base;
                        key = max_passes == 0 ? remaining
                            : remaining * std::max<int64_t>(0, max_passes - std::min(passed, max_passes)) / max_passes;
                    } else {
                        const int64_t waited = now_ms - (slot.t_last_chunk_ms ? slot.t_last_chunk_ms
                                                                               : slot.t_prompt_start_ms);
                        key = max_wait <= 0 ? remaining
                            : remaining * std::max<int64_t>(0, max_wait - std::min(waited, max_wait)) / max_wait;
                    }
                }
                if (prefill_holder == nullptr || cls < best_cls ||
                        (cls == best_cls && (key < best_key ||
                             (key == best_key && order_srf &&
                              slot.t_prompt_start_ms < prefill_holder->t_prompt_start_ms)))) {
                    prefill_holder = &slot;
                    best_cls = cls;
                    best_key = key;
                }
            }
            if (prefill_holder != nullptr) {
                holder_aged = best_cls < 0;
                SRV_DBG("prefill pass goes to seat %d of class %d (key %" PRId64 ")\n",
                        prefill_holder->id, (int) best_cls, best_key);
            }
        }

        // [ratio] the third resource: positions in the batch loop. A batch that carries a prefill chunk AND the
        // generating slots' tokens gives each generating slot one token per batch, and a prefill batch takes as
        // long as its chunk (3.1 s per 512 tokens on GLM): the generating slot's rate becomes the prefill's batch
        // rate. It is seated, it is resident, and it is starving - measured 0.34 t/s against 43. Shrinking n_ubatch
        // only collapses the prefill. The lever that works is interleaving whole batches: N decode-only batches
        // between two prefill batches, prefill keeping its full chunk. --decode-per-prefill N; 0 keeps the greedy
        // merge. A prefill with nothing generating beside it is never held back.
        if (prefill_holder != nullptr && rt_skip(*prefill_holder)) {
            prefill_holder = nullptr; // [rt-sched] the holder sits this step out, the pass is open
        }
        bool admit_prefill = true;
        // [chunk] the pass's prefill tokens, when the cap applies: a per-pass budget, so two prompts prefilled
        // in one tick cannot put twice the cap in front of the generating slots. Reset here, spent below
        // started at what a capped chunk can actually be - the cap is clamped to n_ubatch, so a budget of the raw
        // --prefill-chunk would be the smaller of the two and undo the clamp
        int32_t prefill_budget = params_base.prefill_chunk > 0
            ? std::max(params_base.prefill_chunk, prefill_chunk_floor())
            : INT32_MAX;
        // [wall] --decode-share-ms pays the generating slots in ms of forward time rather than in batches: the
        // same count is a different share once drafting changes the step time (8 batches are 8 tokens at a 20 ms
        // step and 8 tokens at a 120 ms one). It replaces the count when both are set.
        const bool share_wall = params_base.decode_share_ms > 0;
        // [rt-sched] while split, the rt plan already decided whether slow prompts step: the ratio stays as it was
        if (rt_plan.split) {
            // nothing: n_decode_only and the wall share keep their counts for when the split ends
        } else if ((share_wall || params_base.decode_per_prefill > 0) && !generating.empty()) {
            bool    prefill_pending = false;
            int64_t left_max        = 0;
            for (const auto & slot : slots) {
                if (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_STARTED) {
                    prefill_pending = true;
                    left_max = std::max<int64_t>(left_max, slot.task ? slot.task->n_tokens() - slot.prompt.n_tokens() : INT32_MAX);
                }
            }
            // [prefill-short] a short prompt costs the generating slots one small batch: holding it back for their
            // share would add the whole share to its first token for almost nothing
            if (prefill_pending && params_base.prefill_short > 0 && left_max <= params_base.prefill_short) {
                prefill_pending = false;
            }
            if (prefill_pending) {
                // [priority] pay the generating slots by the class of the holder waiting for them: while a batch
                // prompt holds the pass, interactive decode runs up to d_hi, and when only batch slots decode an
                // interactive prefill cuts in at d_lo. Both bounds stay finite, so neither class starves. A batch
                // holder past its bound ranks interactive, and that includes the pay: its next pass is owed now,
                // and holding back the chunk to pay d_hi on it would dilute the very bound that boosted it.
                int32_t d = params_base.decode_per_prefill;
                if (params_base.prefill_priority && !share_wall && prefill_holder != nullptr) {
                    bool gen_interactive = false;
                    for (const auto * slot_dec : generating) {
                        if (slot_dec->task && !slot_dec->task->priority) {
                            gen_interactive = true;
                            break;
                        }
                    }
                    if (prefill_holder->task->priority && !holder_aged) {
                        d = params_base.decode_per_prefill_interactive >= 0 ? params_base.decode_per_prefill_interactive
                                                                            : 2 * params_base.decode_per_prefill;
                    } else if (!gen_interactive) {
                        d = params_base.decode_per_prefill_batch >= 0 ? params_base.decode_per_prefill_batch
                                                                      : std::max<int32_t>(1, params_base.decode_per_prefill / 4);
                    }
                }
                const bool owed = share_wall
                    ? decode_ms_since_prefill < params_base.decode_share_ms
                    : n_decode_only < d;
                if (owed) {
                    admit_prefill = false;
                    n_decode_only++;
                    if (share_wall) {
                        SRV_DBG("prefill held back: the generating slots have had %" PRId64 " ms of %" PRId32 " ms (%zu generating)\n",
                                decode_ms_since_prefill, params_base.decode_share_ms, generating.size());
                    } else {
                        SRV_DBG("prefill held back: decode-only batch %d of %d (%zu generating)\n",
                                n_decode_only, d, generating.size());
                    }
                } else {
                    n_decode_only = 0;
                }
            } else {
                n_decode_only = 0;
            }
        } else {
            n_decode_only = 0;
        }

        // [prefill-fair] --prefill-fair: the pass's chunk goes to the waiting prompt that has gone longest without
        // one. Without it the first slot in slot order spends the whole budget and the prompts behind it get only the
        // slack it leaves (darwin-1, task 12915: 2696 tokens got 6 of 46 passes beside an 88k prefill, 149 t/s against
        // 1400 alone). A prompt the pool refused admission this tick cannot be the holder - it is waiting for cells.
        // [srf] --prefill-order srf gives a capped pass to the prompt with the fewest tokens left, so a short prompt
        // arriving behind a deep one is answered in its own passes. A prompt's key falls to 0 once it has waited out
        // its bound (--prefill-max-wait-passes, or --prefill-max-wait-ms), so none is starved past it; passes rule.
        // Skipped when --prefill-priority already picked the holder above.
        if (prefill_holder == nullptr && (params_base.prefill_fair || order_srf) &&
                params_base.prefill_chunk > 0 && admit_prefill) {
            const int64_t now_ms     = ggml_time_ms();
            const int64_t max_wait   = params_base.prefill_max_wait_ms;
            const int64_t max_passes = params_base.prefill_max_wait_passes;
            int64_t       best_key   = 0;
            for (auto & slot : slots) {
                if (!slot.is_processing() || slot.pool_waiting || !slot.task || slot.task->is_child() ||
                        (slot.state != SLOT_STATE_PROCESSING_PROMPT && slot.state != SLOT_STATE_STARTED) ||
                        !slot.can_split() || slot.task->type != SERVER_TASK_TYPE_COMPLETION ||
                        slot.task->n_tokens() - slot.prompt.n_tokens() <= 0) {
                    continue;
                }
                const int64_t remaining = slot.task->n_tokens() - slot.prompt.n_tokens();
                int64_t key = slot.t_last_chunk_ms;
                if (order_srf) {
                    // srf replaces the --prefill-fair key, it does not blend with it: with both flags the holder
                    // is the aged shortest-remaining, which is what the init notice above promises
                    if (slot.t_prompt_start_ms == 0) {
                        slot.t_prompt_start_ms = now_ms;
                    }
                    if (max_passes >= 0) {
                        if (slot.p_prompt_wait_base < 0) {
                            slot.p_prompt_wait_base = n_prefill_passes;
                        }
                        const int64_t passed = n_prefill_passes - slot.p_prompt_wait_base;
                        key = max_passes == 0 ? remaining
                            : remaining * std::max<int64_t>(0, max_passes - std::min(passed, max_passes)) / max_passes;
                    } else {
                        const int64_t waited = now_ms - (slot.t_last_chunk_ms ? slot.t_last_chunk_ms
                                                                               : slot.t_prompt_start_ms);
                        key = max_wait <= 0 ? remaining
                            : remaining * std::max<int64_t>(0, max_wait - std::min(waited, max_wait)) / max_wait;
                    }
                }
                if (prefill_holder == nullptr || key < best_key ||
                        (key == best_key && order_srf && slot.t_prompt_start_ms < prefill_holder->t_prompt_start_ms)) {
                    prefill_holder = &slot;
                    best_key       = key;
                }
            }
            if (prefill_holder != nullptr && order_srf) {
                SRV_DBG("prefill pass goes to seat %d with %" PRId64 " tokens left (aged key %" PRId64 ")\n",
                        prefill_holder->id, prefill_holder->task->n_tokens() - prefill_holder->prompt.n_tokens(),
                        best_key);
            }
        }
        rt_tr_admit  = admit_prefill;
        rt_tr_holder = prefill_holder ? prefill_holder->id : -1;
        bool holder_offered = false;   // the loop passed the holder without its chunk, so the budget is open again
        bool holder_served  = false;   // the holder took the pass

        // next, batch any pending prompts without exceeding n_batch
        if (params_base.cont_batching || batch.size() == 0) {
            bool add_ok = true; // false means the batch is full, skip remaining slots

            iterate(slots, [&](server_slot & slot) {
                if (!add_ok || batch.size() >= n_batch) {
                    return; // batch is full, skip remaining slots
                }

                if (!slot.is_processing() || slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME) {
                    return;
                }

                // check if we can batch this slot with the previous one
                if (slot_batched && !slot_batched->can_batch_with(slot)) {
                    return;
                }

                // check if this is a child slot, or a slot that waits for a donor
                if (slot.state == SLOT_STATE_WAIT_OTHER) {
                    if (slot.id_slot_donor == -1) {
                        SLT_DBG(slot, "%s", "waiting for parent slot to complete\n");
                        SLT_DBG(slot, "%s", "__TEST_TAG_WAIT_PARENT_SLOT__\n");
                    }
                    return;
                }

                // no prompt, the rows come from the audio stream
                if (slot.task->type == SERVER_TASK_TYPE_TRANSCRIBE_RT) {
                    return;
                }

                // [ratio] this batch is decode-only
                if (!admit_prefill && (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_STARTED)) {
                    return;
                }

                // [rt-sched] a background prompt sits out a fast step
                if (rt_skip(slot)) {
                    return;
                }

                // paused because the KV cache was full: recompute the tokens it had, then go on where it was
                if (slot.state == SLOT_STATE_PREEMPTED) {
                    if (!slot_sched.can_resume(get_slot_infos(), slot.id, n_slot_release, (int32_t) llama_n_ctx(ctx_tgt))) {
                        return;
                    }

                    // the recomputed tokens are not counted as prompt tokens again, they must not change the prompt timings and metrics
                    while (slot.prompt.n_tokens() < (int32_t) slot.preempt_tokens.size() && batch.size() < n_batch) {
                        const llama_token cur_tok = slot.preempt_tokens[slot.prompt.n_tokens()];
                        add_ok &= batch.add(slot.seq_id, cur_tok, slot.prompt.tokens.pos_next(), slot.need_embd(), /* is_prompt = */ false);
                        slot.prompt.tokens.push_back(cur_tok);
                    }

                    if (!slot_batched) {
                        slot_batched = &slot;
                    }
                    return;
                }

                // this slot still has a prompt to be processed
                if (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_STARTED) {
                    if (snap_locked) {
                        return; // the batch takes in-pass snapshots of another slot's sequence
                    }

                    const auto & input_tokens = slot.task->tokens;

                    // used to determine the number of tokens added to the batch for the current slot
                    const auto n_tokens_prev = batch.size();

                    // TODO: maybe move branch to outside of this loop in the future
                    if (slot.state == SLOT_STATE_STARTED) {
                        // [park] a resumed prefill's clock started before it was parked, unless it was parked
                        // before its first batch ran: then nothing started it (update_prompt_last asserts)
                        if (!slot.prefill_resumed || slot.stats.t_start == 0) {
                            slot.stats.update_prompt_start();
                        }

                        slot.state = SLOT_STATE_PROCESSING_PROMPT;

                        SLT_TRC(slot, "new prompt, n_ctx_slot = %d, n_keep = %d, task.n_tokens = %d\n",
                                slot.n_ctx, slot.task->params.n_keep, slot.task->n_tokens());

                        // print prompt tokens (for debugging)
                        /*if (1) {
                            // first 16 tokens (avoid flooding logs)
                            for (int i = 0; i < std::min<int>(16, input_tokens.size()); i++) {
                                SLT_DBG(slot, "prompt token %3d: %6d '%s'\n", i, input_tokens[i], common_token_to_piece(ctx_tgt, input_tokens[i]).c_str());
                            }
                        } else {
                            // all
                            for (int i = 0; i < (int) input_tokens.size(); i++) {
                                SLT_DBG(slot, "prompt token %3d: %6d '%s'\n", i, input_tokens[i], common_token_to_piece(ctx_tgt, input_tokens[i]).c_str());
                            }
                        }*/

                        // keep track how many tokens we can reuse from the previous state
                        int n_past = 0;

                        // empty prompt passed -> release the slot and send empty response
                        if (input_tokens.empty()) {
                            SLT_WRN(slot, "%s", "empty prompt - releasing slot\n");

                            slot.print_timings();
                            send_final_response(slot);
                            slot.release();

                            return;
                        }

                        // TODO: support memory-less logits computation
                        // a decision reads its logits from the one batch of its prompt
                        if (slot.task->need_logits() && !llama_get_memory(ctx_tgt) && slot.task->type != SERVER_TASK_TYPE_DECISION) {
                            send_error(slot, "the current context does not support logits computation. skipping", ERROR_TYPE_SERVER);
                            slot.release();
                            return;
                        }

                        if (!slot.can_split()) {
                            if (slot.task->n_tokens() > n_ubatch) {
                                send_error(slot,
                                           string_format(
                                               "input (%d tokens) is too large to process. increase the physical batch "
                                               "size (current batch size: %d)",
                                               slot.task->n_tokens(), n_ubatch),
                                           ERROR_TYPE_INVALID_REQUEST);
                                slot.release();
                                return;
                            }

                            if (slot.task->n_tokens() > slot.n_ctx) {
                                send_error(
                                    slot,
                                    string_format(
                                        "input (%d tokens) is larger than the max context size (%d tokens). skipping",
                                        slot.task->n_tokens(), slot.n_ctx),
                                    ERROR_TYPE_EXCEED_CONTEXT_SIZE);
                                slot.release();
                                return;
                            }
                        } else {
                            if (slot.task->n_tokens() >= slot.n_ctx) {
                                send_error(slot,
                                           string_format("request (%d tokens) exceeds the available context size (%d "
                                                         "tokens), try increasing it",
                                                         slot.task->n_tokens(), slot.n_ctx),
                                           ERROR_TYPE_EXCEED_CONTEXT_SIZE);
                                slot.release();
                                return;
                            }

                            // the outputs of a decision are read from one batch
                            const int32_t n_decision_first = slot.task->type == SERVER_TASK_TYPE_DECISION ? slot.task->decision.pos_first() : -1;
                            if (n_decision_first >= 0 && slot.task->n_tokens() - n_decision_first > n_batch) {
                                send_error(slot,
                                           string_format("the question and its options (%d tokens) are too large to process. "
                                                         "increase the batch size (current batch size: %d)",
                                                         slot.task->n_tokens() - n_decision_first, n_batch),
                                           ERROR_TYPE_INVALID_REQUEST);
                                slot.release();
                                return;
                            }

                            // an encoder-decoder model processes the prompt again, so its media chunks go to the encoder again
                            if ((slot.task->params.cache_prompt && !slot.task->is_stateless() && !is_enc_dec) || slot.prefill_resumed) {
                                // reuse any previously computed tokens that are common with the new prompt
                                n_past = slot.prompt.tokens.get_common_prefix(input_tokens);

                                // [divergence] the raw prefix, before the caps below turn a policy decision into
                                // a shorter one, and before the reuse loop rewrites the cached tokens in place
                                slot.log_diverge(input_tokens, n_past);

                                // the children start from the shared prefix, do not go past it
                                if (slot.task->n_tokens_shared > 0) {
                                    n_past = std::min(n_past, slot.task->n_tokens_shared);
                                }

                                // the outputs of a decision are read from the batch, so its first position must be evaluated
                                if (n_decision_first >= 0) {
                                    n_past = std::min(n_past, n_decision_first);
                                }

                                // if there is an alora invoked, don't cache after the invocation start
                                if (slot.alora_invocation_start > 0) {
                                    SLT_DBG(slot, "only caching to alora invocation start (n_past = %d, alora_invocation_start = %d)\n", n_past, slot.alora_invocation_start);
                                    n_past = std::min(n_past, slot.alora_invocation_start - 1);
                                }

                                const auto n_cache_reuse = slot.task->params.n_cache_reuse;

                                // a shared cell cannot be shifted, it would move for the other slot too
                                const bool can_cache_reuse =
                                    llama_memory_can_shift(llama_get_memory(ctx_tgt)) &&
                                    !slot.prompt.tokens.has_media() &&
                                    !slot.shares_cells &&
                                    slot.prompt.tokens.salt() == input_tokens.salt();

                                if (!can_cache_reuse && n_cache_reuse > 0) {
                                    SLT_WRN(slot, "cache reuse is not supported%s - ignoring n_cache_reuse = %d\n",
                                            slot.shares_cells ? " for a prompt shared with another slot" : "", n_cache_reuse);
                                }

                                // the divergence: the old and new prompts agree on content up to here and nowhere
                                // past it. everything the reuse loop below moves came from past this point.
                                const int n_past_div = n_past;

                                // the seat may hold another conversation's state (a restore, a reuse by
                                // similarity): its written point is valid only up to where the two agree
                                slot.wt_cut(n_past_div, prompt_cache ? prompt_cache->group_tokens : 0);

                                // reuse chunks from the cached prompt by shifting their KV cache in the new position
                                if (can_cache_reuse && n_cache_reuse > 0) {
                                    GGML_ASSERT(!slot.prompt.tokens.has_media());

                                    size_t head_c = n_past; // cache
                                    size_t head_p = n_past; // current prompt

                                    SLT_DBG(slot, "trying to reuse chunks with size > %d, n_past = %d\n", n_cache_reuse, n_past);

                                    while (head_c < slot.prompt.tokens.size() &&
                                           head_p < input_tokens.size()) {

                                        size_t n_match = 0;
                                        while (head_c + n_match < slot.prompt.tokens.size() &&
                                               head_p + n_match < input_tokens.size()       &&
                                               slot.prompt.tokens[head_c + n_match] == input_tokens[head_p + n_match]) {
                                            n_match++;
                                        }

                                        if (n_match >= (size_t) n_cache_reuse) {
                                            if (ctx_tgt_has_recurrent_state) {
                                                // the KV for these tokens could be moved, but the recurrent state cannot: it is
                                                // one accumulator over the whole history, so it still contains everything
                                                // between the divergence and here. keeping it (or a checkpoint taken past the
                                                // divergence) had the model answering from tokens the client had deleted
                                                // (measured on glm5next: "4 document parts" for a truth of "three", GLM-TODO
                                                // T3.5). the state has to be rebuilt from the divergence, and rebuilding it
                                                // runs the full stack over the same tokens, which regenerates their KV anyway -
                                                // so a shift here is memory churn with nothing to show for it. leave n_past at
                                                // the divergence; the checkpoint search below rolls back from there.
                                                SLT_INF(slot, "chunk of %zu tokens matches at [%zu, %zu) -> [%zu, %zu) but the recurrent state past the divergence at %d cannot be shifted with it; rebuilding from %d\n",
                                                        n_match, head_c, head_c + n_match, head_p, head_p + n_match, n_past_div, n_past_div);
                                                break;
                                            }

                                            SLT_TRC(slot, "reusing chunk with size %zu, shifting KV cache [%zu, %zu) -> [%zu, %zu)\n", n_match, head_c, head_c + n_match, head_p, head_p + n_match);
                                            //for (size_t i = head_p; i < head_p + n_match; i++) {
                                            //    SLT_DBG(slot, "cache token %3zu: %6d '%s'\n", i, prompt_tokens[i], common_token_to_piece(ctx_tgt, prompt_tokens[i]).c_str());
                                            //}

                                            const int64_t kv_shift = (int64_t) head_p - (int64_t) head_c;

                                            slot.mem.seq_rm (slot.seq_id, head_p, head_c);
                                            slot.mem.seq_add(slot.seq_id, head_c, head_c + n_match, kv_shift);

                                            for (size_t i = 0; i < n_match; i++) {
                                                slot.prompt.tokens.set_token(head_p + i, slot.prompt.tokens[head_c + i]);
                                                n_past++;
                                            }

                                            head_c += n_match;
                                            head_p += n_match;
                                        } else {
                                            head_c += 1;
                                        }
                                    }

                                    SLT_DBG(slot, "after context reuse, new n_past = %d\n", n_past);

                                    // content invalidation. a checkpoint is a snapshot of the memory after the first
                                    // n_tokens of the OLD prompt. the shift above moved tokens from past the divergence
                                    // to new positions, so a checkpoint taken past the divergence describes content the
                                    // new prompt does not have - while its positions may now sit inside [0, pos_next),
                                    // which is all the position-based search and prune further down can see. the
                                    // context-shift path drops every checkpoint after it shifts (slot.prompt.clear());
                                    // this is the same rule, keeping the ones that stay valid. the prune has to run
                                    // before the search, not after it, or the stale snapshot is what gets restored.
                                    if (n_past > n_past_div) {
                                        for (auto it = slot.prompt.checkpoints.begin(); it != slot.prompt.checkpoints.end();) {
                                            const auto & ck = **it;
                                            if (ck.n_tokens > n_past_div) {
                                                SLT_INF(slot, "erased context checkpoint taken past the divergence (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", divergence = %d, size = %.3f MiB)\n",
                                                        ck.pos_min, ck.pos_max, ck.n_tokens, n_past_div, (float) ck.size() / 1024 / 1024);
                                                it = slot.prompt.checkpoints.erase(it);
                                            } else {
                                                ++it;
                                            }
                                        }
                                    }
                                }
                            } else {
                                // if we don't cache the prompt, we have to remove all previous tokens
                                n_past = 0;
                                slot.wt_cut(0, 0);
                            }

                            llama_pos pos_next = slot.prompt.tokens.pos_next(n_past);

                            // number of cached tokens shared with the new prompt, before any checkpoint is restored
                            const int n_prefix = n_past;

                            // ref: https://github.com/ggml-org/llama.cpp/pull/24110
                            const bool has_new_tokens = (n_past < slot.task->n_tokens());

                            if (n_prefix == 0 && slot.task->params.cache_prompt && params_base.cache_pin_preamble
                                    && !input_tokens.has_media()) {
                                // a conversation starting here shares its leading block with the other conversations
                                // of the same client, and a fold of it shares exactly that much and nothing after.
                                // The render cannot name the depth: darwin's template puts the tools block and the
                                // client's own system content in ONE block (chat_template lines 87-101), so the
                                // boundary it offers is the end of this conversation's text, which is BELOW the part
                                // the conversations share. The second fold of a conversation is cheap - the refused
                                // reuse below leaves a checkpoint at the shared prefix - but the first one pays the
                                // whole preamble: darwin-0 task 26572 re-prefilled 25449 tokens with its only pin at
                                // 29070. What the depth is, the conversations already here can say, so ask them and
                                // take the state there now, while this prompt is being prefilled anyway
                                int shared    = 0;
                                int from_seat = -1; // -1: a record in the prompt cache, >= 0: the seat sharing it

                                for (const auto & other : slots) {
                                    if (&other == &slot || other.prompt.tokens.empty()) {
                                        continue;
                                    }
                                    const int lcp = (int) other.prompt.tokens.get_common_prefix(input_tokens);
                                    if (lcp > shared) {
                                        shared    = lcp;
                                        from_seat = other.id;
                                    }
                                }

                                if (prompt_cache) {
                                    for (const auto & st : prompt_cache->states) {
                                        if (st.prompt.tokens.empty()) {
                                            continue;
                                        }
                                        const int lcp = (int) st.prompt.tokens.get_common_prefix(input_tokens);
                                        if (lcp > shared) {
                                            shared    = lcp;
                                            from_seat = -1;
                                        }
                                    }
                                }

                                // half the prompt is the floor for a state being worth the memory it pins, the same
                                // floor the pricing of a restore uses; and a prompt shared to its end is the same
                                // conversation, whose tip is checkpointed regardless
                                slot.reprefill_from = (shared > 0 && shared < (int) input_tokens.size()
                                        && shared >= (int) input_tokens.size() / 2) ? shared : -1;

                                if (slot.reprefill_from > 0) {
                                    SLT_INF(slot, "new conversation shares %d of %d tokens with %s: a state there is what its first fold resumes from\n",
                                            shared, (int) input_tokens.size(),
                                            from_seat >= 0 ? string_format("seat %d", from_seat).c_str()
                                                           : "a cached conversation");
                                }
                            }

                            if (n_past > 0 && n_past <= slot.prompt.n_tokens()) {
                                const auto pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.seq_id);
                                if (pos_min == -1) {
                                    SLT_ERR(slot, "n_past = %d, slot.prompt.tokens.size() = %d, seq_id = %d, pos_min = %d\n", n_past, (int) slot.prompt.tokens.size(), slot.seq_id, pos_min);
                                    GGML_ABORT("pos_min == -1, but n_past > 0 - should not happen: https://github.com/ggml-org/llama.cpp/pull/13833#discussion_r2116181237");
                                }

                                // when the prompt prefix does not match, print the tokens around the mismatch
                                // this is useful for debugging prompt caching
                                if (slots_debug) {
                                    const int np0 = std::max<int>(n_past - slots_n_diff, 0);
                                    const int np1 = std::min<int>(n_past + slots_n_diff + 2, std::min(slot.prompt.tokens.size(), slot.task->tokens.size()));

                                    std::stringstream ss0;
                                    std::stringstream ss1;

                                    std::stringstream st0;
                                    std::stringstream st1;

                                    ss0 << "old: ... ";
                                    ss1 << "new: ... ";

                                    for (int i = np0; i < np1; i++) {
                                        if (i == n_past) {
                                            ss0 << " | ";
                                            ss1 << " | ";
                                        }

                                        {
                                            const auto token = slot.prompt.tokens[i];
                                            const auto piece = token != LLAMA_TOKEN_NULL ? common_token_to_piece(ctx_tgt, token) : "[mtmd]";
                                            ss0 << piece;
                                            st0 << std::setw(8) << token;
                                        }

                                        {
                                            const auto token = slot.task->tokens[i];
                                            const auto piece = token != LLAMA_TOKEN_NULL ? common_token_to_piece(ctx_tgt, token) : "[mtmd]";
                                            ss1 << piece;
                                            st1 << std::setw(8) << token;
                                        }
                                    }

                                    SLT_WRN(slot, "%s\n", ss0.str().c_str());
                                    SLT_WRN(slot, "%s\n", ss1.str().c_str());

                                    SLT_WRN(slot, "%s\n", st0.str().c_str());
                                    SLT_WRN(slot, "%s\n", st1.str().c_str());
                                }

                                auto reuse = slot.prompt.get_reuse(n_past, has_new_tokens, n_swa_reuse, pos_min);

                                // the seat's own resume point when it is a checkpoint below the divergence
                                const int own_depth = reuse.ckpt ? (int) reuse.ckpt->n_tokens : 0;

                                if (((reuse.n_past == 0 && !reuse.ckpt) || (reuse.ckpt && own_depth < n_prefix))
                                        && !input_tokens.has_media()) {
                                    // this seat cannot resume at the divergence, but another seat or a cached
                                    // conversation may hold a deeper state the new prompt shares with ITS prompt.
                                    // checkpoints are shared and immutable, so the borrow is a reference
                                    std::shared_ptr<const common_prompt_checkpoint> donor_ckpt;

                                    int donor_id  = -1;
                                    int donor_lcp = 0;

                                    // the donor's depth is bounded by what the request shares with the DONOR, and by
                                    // what it shares with this seat, so keep_first(n_past) below keeps only tokens the
                                    // request really has
                                    const auto consider = [&](const server_prompt & other, int id) {
                                        if (other.tokens.empty() || other.tokens.has_media() || !are_lora_equal(other.lora, slot.lora)) {
                                            return;
                                        }

                                        const int lcp_donor = other.tokens.get_common_prefix(input_tokens);

                                        for (const auto & ckpt : other.checkpoints) {
                                            if (ckpt->empty() || ckpt->n_tokens <= own_depth
                                                    || ckpt->n_tokens > n_prefix || ckpt->n_tokens > lcp_donor) {
                                                continue;
                                            }
                                            // the state must cover exactly the positions this seat gives the new
                                            // prompt's first n_tokens tokens; a shifted or windowed one does not
                                            if (ckpt->pos_max != (llama_pos) ckpt->n_tokens - 1) {
                                                continue;
                                            }

                                            bool shared_already = false;
                                            for (const auto & own : slot.prompt.checkpoints) {
                                                if (own == ckpt) {
                                                    shared_already = true;
                                                    break;
                                                }
                                            }
                                            if (shared_already) {
                                                continue; // the reuse above already weighed it
                                            }

                                            if (donor_ckpt == nullptr || ckpt->n_tokens > donor_ckpt->n_tokens) {
                                                donor_ckpt = ckpt;
                                                donor_id   = id;
                                                donor_lcp  = lcp_donor;
                                            }
                                        }
                                    };

                                    for (const auto & other : slots) {
                                        if (&other != &slot) {
                                            consider(other.prompt, other.id);
                                        }
                                    }

                                    // a resident entry's checkpoints are in RAM too; a stub's are metadata only
                                    if (prompt_cache) {
                                        for (const auto & st : prompt_cache->states) {
                                            if (!st.dropped && !st.broken && st.resident) {
                                                consider(st.prompt, -1);
                                            }
                                        }
                                    }

                                    if (donor_ckpt != nullptr) {
                                        // put it in the seat's own list and ask the same question again: whether a
                                        // state can resume this request is get_reuse's predicate, not a copy of it
                                        // written here. if it does not answer, take the reference back out
                                        auto at = slot.prompt.checkpoints.begin();
                                        while (at != slot.prompt.checkpoints.end() && (*at)->n_tokens < donor_ckpt->n_tokens) {
                                            ++at;
                                        }
                                        slot.prompt.checkpoints.insert(at, donor_ckpt);

                                        auto reuse_borrow = slot.prompt.get_reuse(n_past, has_new_tokens, n_swa_reuse, pos_min);

                                        if (reuse_borrow.ckpt == donor_ckpt && reuse_borrow.n_past > 0) {
                                            reuse = reuse_borrow;

                                            SLT_INF(slot, "borrowed context checkpoint from %s at n_tokens = %" PRId64 " (shared %d with the donor's prompt, %d with this seat's, own resume point %d)\n",
                                                    donor_id >= 0 ? string_format("seat %d", donor_id).c_str() : "a cached conversation",
                                                    donor_ckpt->n_tokens, donor_lcp, n_prefix, own_depth);
                                        } else {
                                            slot.prompt.checkpoints.remove(donor_ckpt);
                                        }
                                    }
                                }

                                if (reuse.ckpt) {
                                    const auto & cur = *reuse.ckpt;

                                    // restore the context checkpoint
                                    // n_past is the length of the prefix shared with the cached prompt; whatever is restored
                                    // from lies below it and the tokens between are re-prefilled (measured on a day of traffic:
                                    // 220 prompts diverged at the same ~2.5k preamble whose only checkpoint sat 22 tokens
                                    // above the divergence). remember the point: the prompt loop checkpoints there and pins it,
                                    // but only when the restore lands BELOW it - a checkpoint exactly at the shared prefix
                                    // is already what we want
                                    const int64_t n_diverge = n_past;

                                    if (!cur.load_tgt(ctx_tgt, slot.seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) ||
                                        !cur.load_dft(ctx_dft, slot.seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)) {
                                        if (cur.id_task != -1) {
                                            GGML_ABORT("failed to restore context checkpoint\n");
                                        }
                                        // restored from a slot file, not guaranteed to load - fall back to full prompt re-processing
                                        SLT_WRN(slot, "%s", "failed to load context checkpoint restored from a slot file\n");
                                        reuse = {};
                                    } else {
                                        // restore the draft's speculative state
                                        common_speculative_set_state(spec.get(), slot.seq_id, cur.data_spec);

                                        // a restore from a non-tip checkpoint means this conversation rolled back into its own
                                        // history, so its deep checkpoints are not dead weight - they may be used again
                                        slot.prompt.deep_reuse = true;

                                        // [l2-wear] how far below the newest checkpoint this resume sat. The distribution is
                                        // what decides whether keeping more than one is worth its bytes at all
                                        int depth = 0;
                                        int n_newest = 0;
                                        for (const auto & c : slot.prompt.checkpoints) {
                                            if (c->n_tokens > cur.n_tokens) {
                                                depth++;
                                            }
                                            n_newest = std::max<int>(n_newest, (int) c->n_tokens);
                                        }
                                        if (prompt_cache) {
                                            prompt_cache->wear_ckpt_used(depth);
                                        }

                                        // the depth is the whole question behind keeping more than one checkpoint: a
                                        // resume that never leaves the newest one makes every deeper state dead weight
                                        SLT_TRC(slot, "checkpoint resume depth %d below the newest (this one at %" PRId64
                                                ", newest at %d, depth of this one from the tip %d)\n",
                                                depth, cur.n_tokens, n_newest,
                                                (int) slot.prompt.tokens.size() - (int) cur.n_tokens);

                                        SLT_INF(slot, "restored context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", n_past = %d, size = %.3f MiB)\n", cur.pos_min, cur.pos_max, cur.n_tokens, reuse.n_past, (float) cur.size() / 1024 / 1024);
                                    }

                                    if (n_past < n_diverge) {
                                        slot.divergence_n = n_diverge;
                                    }
                                }

                                if (reuse.n_past == 0 && !reuse.ckpt) {
                                    // the prefix this prompt shares with the cached one is what the NEXT variant of it
                                    // will share too (a client that folds its history into the leading block moves
                                    // everything after it): a checkpoint there is the one that stops the next
                                    // re-prefill from 0
                                    slot.reprefill_from = n_prefix > 0 ? n_prefix : -1;
                                    // a re-prefill from token 0 of a conversation that shared a prefix is the costliest outcome: say why
                                    std::string ck_list;
                                    for (const auto & c : slot.prompt.checkpoints) {
                                        ck_list += string_format(" [n=%" PRId64 " pos %d..%d]", c->n_tokens, c->pos_min, c->pos_max);
                                    }
                                    SLT_WRN(slot, "full re-prefill: shared prefix %d, cached %d, pos_min %d, pos_next %d, has_new %d, n_swa %d, %d checkpoint(s):%s\n",
                                            n_prefix, (int) slot.prompt.tokens.size(), pos_min, slot.prompt.tokens.pos_next(n_prefix),
                                            (int) has_new_tokens, n_swa_reuse, (int) slot.prompt.checkpoints.size(), ck_list.c_str());
                                }

                                // [draft-heal] the heal line says how the conversation reached the seat: the restore's
                                // shape, then what the reuse made of it
                                if (reuse.n_past < n_prefix) {
                                    slot.admit += string_format(" then reuse %d of %d", reuse.n_past, n_prefix);
                                }

                                pos_next = reuse.pos_next;
                                n_past   = reuse.n_past;
                            }

                            if (slot.draft_poison_pending && slot.ctx_dft != nullptr) {
                                // [draft-heal] self-test hook, see prompt_load(): punch a range out of the draft's rows
                                // so they no longer track the target, which is what a stale draft KV looks like. The
                                // detector below must notice within one window and drop the rest
                                slot.draft_poison_pending = false;
                                llama_memory_t mem_dft = llama_get_memory(slot.ctx_dft);
                                const llama_pos hi = llama_memory_seq_pos_max(mem_dft, slot.seq_id);
                                if (hi > 16) {
                                    const llama_pos lo = 0;
                                    llama_memory_seq_rm(mem_dft, slot.seq_id, lo, hi - 8);
                                    SLT_WRN(slot, "draft-heal self-test: punched the draft's rows at %d..%d of %d\n",
                                            (int) lo, (int) (hi - 8), (int) hi);
                                }
                            }

                            {
                                // erase any checkpoints with pos_max > pos_next, or that cover tokens not shared with the new prompt
                                std::string dropped;
                                for (auto it = slot.prompt.checkpoints.begin(); it != slot.prompt.checkpoints.end();) {
                                    const auto & cur = **it;
                                    if (cur.pos_max > pos_next || cur.n_tokens > n_prefix) {
                                        SLT_TRC(slot, "erased invalidated context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", n_swa = %d, pos_next = %d, size = %.3f MiB)\n", cur.pos_min, cur.pos_max, cur.n_tokens, n_swa, pos_next, (float) cur.size() / 1024 / 1024);
                                        dropped += string_format("%s[n=%" PRId64 ", pos %d..%d]", dropped.empty() ? "" : " ",
                                                cur.n_tokens, cur.pos_min, cur.pos_max);
                                        it = slot.prompt.checkpoints.erase(it);
                                    } else {
                                        ++it;
                                    }
                                }
                                // a seat that came back with four states and holds one at the next turn lost them
                                // here or in create_checkpoint's thinning, and this is the line that says which
                                if (!dropped.empty()) {
                                    SLT_INF(slot, "dropped %d context checkpoint(s) above the new prefix %d (pos_next %d):%s | kept %d\n",
                                            (int) std::count(dropped.begin(), dropped.end(), '['), n_prefix, pos_next,
                                            dropped.c_str(), (int) slot.prompt.checkpoints.size());
                                }
                            }
                        }

                        // [TAG_PROMPT_LOGITS]
                        if (n_past == slot.task->n_tokens() && n_past > 0) {
                            SLT_WRN(slot, "need to evaluate at least 1 token for each active slot (n_past = %d, task.n_tokens() = %d)\n", n_past, slot.task->n_tokens());
                            n_past--;
                            SLT_WRN(slot, "n_past was set to %d\n", n_past);
                        }

                        slot.stats.n_prompt_cached    = n_past;
                        slot.stats.n_prompt_processed = 0;
                        if (rt_trace) {
                            rt_trace_req(slot, "start");
                        }

                        metrics.add_prompt_cached(n_past);

                        slot.prompt.tokens.keep_first(n_past);

                        // [salt] every reuse path compares through get_common_prefix(), which is 0 across salts
                        if (slot.prompt.tokens.salt() != input_tokens.salt()) {
                            GGML_ASSERT(n_past == 0);
                            slot.prompt.tokens.set_salt(input_tokens.salt());
                        }

                        // [prompt-logprobs] the tokens whose rows this request computes, after the cached prefix; a
                        // resumed prefill keeps the entries it brought back
                        if (slot.task->params.prompt_logprobs >= 0 && slot.lp_from < 0 && slot.task->type == SERVER_TASK_TYPE_COMPLETION) {
                            const int32_t n_prompt = slot.task->n_tokens();
                            slot.lp_from    = std::max<int32_t>(n_past + 1, n_prompt - params_base.prompt_logprobs_rows);
                            slot.lp_entries = json::array();
                            for (int32_t t = slot.lp_from; t < n_prompt; ++t) {
                                slot.lp_entries.push_back(nullptr);
                            }
                        }

                        // this is to signal the client that the request has started processing
                        if (slot.task->params.stream) {
                            if (slot.task->params.return_progress) {
                                // send initial 0% progress update if needed
                                send_partial_response(slot, {}, true);
                            } else {
                                // otherwise, for streaming without progress, signal HTTP to send the headers (i.e. 200 status)
                                send_partial_response(slot, {}, false, true);
                            }
                        }
                    } // end of SLOT_STATE_STARTED

                    if (!slot.can_split()) {
                        // cannot fit the prompt in the current batch - will try next iter
                        // with non-causal attention the whole batch must fit in one ubatch, see llama_decode
                        const int32_t n_batch_max = llama_get_causal_attn(ctx_tgt) ? n_batch : std::min(n_batch, n_ubatch);
                        if (batch.size() + slot.task->n_tokens() > n_batch_max) {
                            return;
                        }
                    }

                    // note: the prompt timing is advanced in post_decode(), so it does not cover
                    //       the tokens added to the batch below
                    slot.print_timings_pp();

                    // truncate any tokens that are beyond n_past for this slot
                    const llama_pos p0 = slot.prompt.tokens.pos_next();

                    SLT_TRC(slot, "cached n_tokens = %d, memory_seq_rm [%d, end)\n", slot.prompt.n_tokens(), p0);

                    slot.mem.seq_rm(slot.seq_id, p0, -1);

                    if (p0 == 0) {
                        slot.shares_cells = false;
                    }

                    // shared prompt prefix: once it is processed, the children continue from it with their own prompt
                    bool wait_shared = false;
                    if (slot.task->n_tokens_shared > 0) {
                        const bool is_shared_done = slot.prompt.n_tokens() == slot.task->n_tokens_shared;
                        for (auto & other : slots) {
                            if (other.state != SLOT_STATE_WAIT_OTHER || other.task->id_parent != slot.task->id) {
                                continue;
                            }
                            if (is_shared_done) {
                                SLT_TRC(slot, " - copying shared prompt (%d tokens) to child %d\n", slot.prompt.n_tokens(), other.id);
                                slot.copy_prompt_to(other);
                                other.state = SLOT_STATE_STARTED;
                            } else {
                                wait_shared = true;
                            }
                        }
                    }

                    // If using an alora, there may be uncached tokens that come
                    // before the invocation sequence. When this happens, the
                    // tokens before the invocation sequence need to be
                    // processed without the adapter in a separate batch, then
                    // the adapter needs to be enabled for the remaining tokens.
                    if (lora_all_alora(slot.lora) && slot.alora_invocation_start - 1 > slot.prompt.n_tokens()) {
                        SLT_DBG(slot, "processing pre-alora tokens without the adapter (n_tokens = %d, alora_invocation_start = %d)\n", slot.prompt.n_tokens(), slot.alora_invocation_start);
                        const auto & enabled_loras = lora_get_enabled_ids(slot.lora);
                        GGML_ASSERT(enabled_loras.size() == 1);
                        alora_scale = slot.lora[enabled_loras[0]].scale;
                        slot.lora[enabled_loras[0]].scale = 0.0f;
                        alora_disabled_id = enabled_loras[0];
                    }

                    bool do_checkpoint = params_base.n_ctx_checkpoints > 0;

                    // make checkpoints only for completion tasks
                    do_checkpoint = do_checkpoint && slot.task->type == SERVER_TASK_TYPE_COMPLETION;

                    // make a checkpoint of the parts of the memory that cannot be rolled back.
                    // checkpoints are created only if:
                    // - the model does not support partial sequence removal
                    // - the model uses SWA (and we are not using `swa_full`)
                    // - the model supports partial sequence removal but only up to a fixed bound
                    do_checkpoint = do_checkpoint && (
                            ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                            ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS ||
                            n_swa > 0);

                    // TODO: do the same for all models, then remove process_mtmd_chunk()
                    if (use_mixed_batch() && !slot.can_split() && input_tokens.has_mtmd) {
                        if (!add_prompt_mixed(slot)) {
                            return;
                        }
                    }

                    bool has_mtmd = false;

                    // check if we should process the mtmd chunk
                    while (true) {
                        auto cur_token_idx = slot.prompt.n_tokens();
                        if (
                            cur_token_idx >= slot.task->n_tokens() ||
                            input_tokens[cur_token_idx] != LLAMA_TOKEN_NULL || // encountered a text token
                            cur_token_idx == slot.n_tokens_split
                        ) {
                            break;
                        }

                        // the pool grows for text chunks in the prefill below; an image chunk needs the same
                        const size_t n_chunk_tokens = mtmd_input_chunk_get_n_tokens(input_tokens.find_chunk(cur_token_idx).get());
                        if (!pool_admit(slot, (int32_t) n_chunk_tokens, "an image chunk")) {
                            return;
                        }

                        // process the mtmd chunk
                        // note: it submits its own decode, potentially be async
                        //       so the timing is queued and flushed on the next sync
                        metrics_pre_decode();

                        // encode on the worker thread, so we can still handle metrics tasks
                        size_t n_tokens_out = 0;
                        int32_t res = 0;
                        queue_tasks.yield_to_queue([&]() {
                            res = process_mtmd_chunk(slot, slot.mbatch, cur_token_idx, n_tokens_out);
                        });

                        if (res != 0) {
                            SLT_ERR(slot, "failed to process mtmd chunk, res = %d\n", res);
                            send_error(slot, "failed to process mtmd chunk", ERROR_TYPE_SERVER);
                            slot.release();
                            return; // the slot is done, skip it entirely
                        }

                        metrics_queue_prompt(n_tokens_out);
                        slot.stats.n_prompt_processed += n_tokens_out;
                        slot.stats.update_prompt_last();

                        // add the mtmd chunk to cache
                        {
                            const auto & chunk = input_tokens.find_chunk(cur_token_idx);
                            // the chunk is already in the KV cache at this point, so we don't need to keep its data around
                            slot.prompt.tokens.push_back_placeholder(chunk.get());
                        }

                        has_mtmd = true;
                    }

                    const auto & spans = slot.task->params.message_spans;
                    const auto last_user_pos = spans.last_user_message_pos();
                    // [preamble] the end of the system/tools prefix: the first user turn's start. A compaction or a
                    // new thread on the same prompt shares exactly this much, so a state here is what makes them
                    // resume instead of re-prefilling the preamble
                    const auto first_user_pos = params_base.cache_pin_preamble ? spans.first_user_message_pos() : -1;
                    // the pin's depth is the end of the leading system/tools block - it does not move as the
                    // conversation grows. The first user turn is the fallback for a request with no system message
                    const auto preamble_pos = !params_base.cache_pin_preamble ? -1
                        : (spans.preamble_end >= 0 ? spans.preamble_end : first_user_pos);

                    // a chat template whose delimiters could not be extracted yields no user spans, and then
                    // nothing can be pinned at all: say so once per prefill instead of leaving it to guesswork
                    if (params_base.cache_pin_preamble && slot.last_spans_task != slot.task->id) {
                        slot.last_spans_task = slot.task->id;
                        SLT_INF(slot, "message spans: %zu, preamble end at %d, first user turn at %d, last at %d (%d tokens)\n",
                                spans.spans.size(), (int) preamble_pos, (int) first_user_pos, (int) last_user_pos,
                                (int) slot.task->n_tokens());
                    }

                    const int32_t n_decision_first = slot.task->type == SERVER_TASK_TYPE_DECISION ? slot.task->decision.pos_first() : -1;

                    // schedule fallback: due when no checkpoint has been created for checkpoint_min_step tokens, counted
                    // from the last checkpoint or the start of the prompt. user-message boundaries stay the preferred
                    // placement; this only fires when none has shown up for that long, which otherwise leaves a prompt
                    // whose user boundaries all sit near its end with checkpoints only there (GLM-TODO T3.5c)
                    const auto is_checkpoint_due = [&](int n_tokens) {
                        if (params_base.checkpoint_min_step <= 0) {
                            return false;
                        }
                        const auto & checkpoints = slot.prompt.checkpoints;
                        const int64_t last = checkpoints.empty() ? 0 : checkpoints.back()->n_tokens;
                        return n_tokens > last + params_base.checkpoint_min_step;
                    };

                    // an absolute grid: the fallback above measures from the last checkpoint, so its positions
                    // drift and nothing read back from disk says where a resume point sits. A request that
                    // diverges at any depth finds a grid point within one span, which bounds its re-prefill
                    const auto is_grid_point = [&](int n_tokens) {
                        return params_base.checkpoint_grid > 0 && n_tokens > 0
                            && n_tokens % params_base.checkpoint_grid == 0;
                    };

                    // [in-pass checkpoint] a checkpoint break inside the prompt ends a segment instead of the batch:
                    // the decode snapshots the recurrent state there and the checkpoint is filled from it. Only a
                    // batch of this slot alone, one ubatch wide, and only while there are snapshot slots left
                    const int64_t   batch_start  = slot.prompt.n_tokens();
                    const llama_pos live_pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.seq_id);
                    const bool snap_mode = do_checkpoint && !has_mtmd && !wait_shared && alora_scale <= 0.0f &&
                        n_tokens_prev == 0 && slot.task->type == SERVER_TASK_TYPE_COMPLETION && snap_max() > 0;
                    int64_t seg_start = batch_start;

                    // the checkpoint decision for a batch starting at seg_start, taken when that batch's tokens are in:
                    // a segment of this batch when the in-pass checkpoints split it (virt), else the batch itself
                    // [balanced ub] the segment may end past the tokens in the batch: its end is then the boundary
                    // the unbalanced flow reaches next, and the decision is the one it takes there
                    const auto decide = [&](int64_t seg_start, int64_t seg_len, bool virt) {
                        const int64_t seg_end = seg_start + seg_len;
                        GGML_ASSERT(seg_start <= slot.prompt.n_tokens() && seg_end >= slot.prompt.n_tokens());
                        // the number of tokens of the segment
                        const auto n_tokens_cur = seg_len;

                        const auto n_tokens_start = seg_start;
                        SLT_DBG(slot, "prompt batch: n_tokens_start = %d, n_tokens_cur = %d\n", (int) n_tokens_start, (int) n_tokens_cur);

                        // [chunk] with chunks below n_ubatch the last n_ubatch tokens span several passes, and each
                        // would take a checkpoint: the floor is the near end then
                        const bool near_prompt_end = slot.task->n_tokens() < seg_end + prefill_chunk_floor();

                        const bool is_user_start = spans.is_user_start(n_tokens_start);
                        // a turn's boundary comes from the template's render (chat.cpp), which tokenizes the prefix on
                        // its own: a BOS either way must not cost the checkpoint, so a couple of tokens of slack
                        const auto near_turn = [](int64_t at, int64_t turn) {
                            return turn >= 0 && std::llabs(at - turn) <= 2;
                        };
                        const bool is_last_user_message = near_turn(n_tokens_start, last_user_pos);
                        const bool is_first_user_message = near_turn(n_tokens_start, first_user_pos);
                        // the preamble's end is not a user start, so nothing else lets a checkpoint be taken there
                        const bool is_preamble_start = near_turn(n_tokens_start, preamble_pos);
                        const bool is_reprefill_start = slot.reprefill_from > 0 && near_turn(n_tokens_start, slot.reprefill_from);
                        // and the end of each message inside the leading block: a fold keeps the prefix before its
                        // first summary, and that boundary is not a user start either
                        bool is_lead_end = false;
                        for (const auto at : spans.lead_ends) {
                            is_lead_end = is_lead_end || near_turn(n_tokens_start, at);
                        }
                        const bool is_sched_start = is_checkpoint_due(n_tokens_start);
                        const bool is_grid_start = is_grid_point(n_tokens_start);
                        const bool is_divergence_start = slot.divergence_n > 0 && n_tokens_start == slot.divergence_n;

                        bool do_ck = do_checkpoint;

                        if (seg_end != slot.task->n_tokens()) {
                            // skip ordinary mid-prompt checkpoints, unless the batch starts a user
                            // message, is due on the checkpoint_min_step schedule, sits on the grid, or we are near the
                            // end of the prompt
                            // [turn-start] or the last user message falls inside this chunk: nothing breaks there unless
                            // checkpointing is on for the chunk that holds it, and --prefill-chunk cuts a long prefill into
                            // chunks that start nowhere in particular
                            const bool reaches_last_user = last_user_pos >= n_tokens_start && last_user_pos < n_tokens_start + n_batch;
                            // [preamble] and the chunk that holds the end of the preamble, so its break can fire
                            const bool reaches_preamble_end = preamble_pos >= n_tokens_start && preamble_pos < n_tokens_start + n_batch;

                            // [fold] and the two boundaries that are not a user start and not the preamble's end: the
                            // break lands the NEXT batch on them, and this gate - which runs before the too-close one
                            // below that does accept them - dropped the checkpoint before it was taken. Production hit
                            // exactly this (darwin-1 on rel-27, task 98: `full re-prefill: shared prefix 26038`, and
                            // the only pin was 54628, the moving end of the leading block): the state at the prefix
                            // the next fold shares was never created, so the next fold re-prefilled it again
                            if (!is_user_start && !near_prompt_end && !is_sched_start && !is_divergence_start && !is_grid_start &&
                                !reaches_last_user && !reaches_preamble_end && !is_reprefill_start && !is_lead_end) {
                                do_ck = false;
                            }
                        }

                        // [in-pass checkpoint] a segment inside the batch: the memory will be where the old batch
                        // break left it, its last token's position, once the decode has passed it
                        const auto pos_min = virt ? live_pos_max + (llama_pos) (n_tokens_start - batch_start)
                                                  : llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.seq_id);
                        const auto pos_max = virt ? pos_min
                                                  : llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.seq_id);

                        // nothing to checkpoint yet
                        // TODO: is this check needed?
                        if (do_ck && pos_min < 0) {
                            do_ck = false;
                        }

                        // do not checkpoint after mtmd chunks
                        do_ck = do_ck && !has_mtmd;

                        // no need to create checkpoints that are too close together, unless it's the last user message.
                        // a grid point is exactly checkpoint_min_step past the previous grid point when the two are set
                        // equal (the default), so it passes on >=: requiring strictly more would drop every other one
                        do_ck = do_ck && (
                                slot.prompt.checkpoints.empty() ||
                                is_last_user_message || is_first_user_message || is_preamble_start || is_reprefill_start ||
                                is_lead_end || near_prompt_end || is_divergence_start ||
                                n_tokens_start > slot.prompt.checkpoints.back()->n_tokens + params_base.checkpoint_min_step ||
                                (is_grid_start && n_tokens_start >= slot.prompt.checkpoints.back()->n_tokens + params_base.checkpoint_min_step));
                        SLT_DBG(slot, "main/do_ck = %s, pos_min = %d, pos_max = %d\n", do_ck ? "yes" : "no", pos_min, pos_max);

                        // note: we create the checkpoint before calling llama_decode(), so the current batch is not
                        //       yet processed and therefore it is not part of the checkpoint.
                        if (do_ck) {
                            create_checkpoint(slot, n_tokens_cur, pos_min, pos_max,
                                    virt ? (int32_t) (n_tokens_prev + n_tokens_start - 1 - batch_start) : -1, seg_end);

                            if (is_divergence_start && !slot.prompt.checkpoints.empty()) {
                                // checkpoints are shared and immutable, so the pin lives on the prompt
                                const auto & cur = slot.prompt.checkpoints.back();
                                slot.prompt.pinned_n_tokens.push_back(cur->n_tokens);
                                SLT_INF(slot, "pinned a context checkpoint at the divergence point (n_tokens = %" PRId64 ")\n", cur->n_tokens);
                            }

                            // [turn-start] the checkpoint at the start of the last user message is where a retry,
                            // an edit or a regeneration of that turn lands. It belongs to this task, which protects
                            // it for the reply; the next task's thinning pass used to be free to drop it. Measured
                            // 2026-09-17: a client that got a 500 recorded nothing and re-sent the conversation
                            // without its previous reply, so its prompt diverged one exchange back, at 103,866; the
                            // nearest checkpoint left was 101,544 and 12.3k tokens were re-prefilled. The last two
                            // turn starts are kept: the current turn's for a retry of it, the previous one's for a
                            // retry that drops the last exchange.
                            // keyed on the depth the checkpoint was actually taken at, not on the batch's start: the
                            // break lands the NEXT batch on the boundary, and a tolerance of a token or two otherwise
                            // misses it for good
                            const int64_t made = slot.prompt.checkpoints.empty() ? -1 : slot.prompt.checkpoints.back()->n_tokens;

                            // every depth worth pinning: the end of the leading block, the end of each leading
                            // message (a fold keeps the prefix before its first summary), and the prefix this prompt
                            // shared with the cached one when the reuse was refused
                            std::vector<int64_t> pin_want;
                            for (const auto at : spans.lead_ends) {
                                pin_want.push_back(at);
                            }
                            if (preamble_pos >= 0) {
                                pin_want.push_back(preamble_pos);
                            }
                            if (slot.reprefill_from > 0) {
                                pin_want.push_back(slot.reprefill_from);
                            }

                            if (!pin_want.empty() && !slot.prompt.checkpoints.empty() &&
                                std::find(pin_want.begin(), pin_want.end(), made) != pin_want.end()) {
                                // the preamble's checkpoint is the deepest state a conversation has, and the one a
                                // compaction resumes from: pin it so neither the thinning nor the cap takes it. ONE of
                                // them, replaced only by a strictly lower depth: a pin per turn is a full state per
                                // turn, and a bound that grows with the conversation is not a bound
                                auto & pinned = slot.prompt.pinned_n_tokens;
                                if (std::find(pinned.begin(), pinned.end(), made) == pinned.end()) {
                                    pinned.push_back(made);
                                    slot.prompt.preamble_pin = made;
                                    // two is what a fold and a retry need; more is a state the thinning may never take
                                    // for every turn of a long session
                                    std::sort(pinned.begin(), pinned.end());
                                    while (pinned.size() > 2) {
                                        pinned.pop_back();
                                    }
                                }
                                SLT_INF(slot, "pinned a context checkpoint at the end of the preamble (n_tokens = %" PRId64 ")\n", made);

                                // the first system message is the head the client's other conversations send too; an
                                // in-pass checkpoint has no state in the context yet
                                if (!virt && !spans.lead_ends.empty() && made == spans.lead_ends.front()) {
                                    save_preamble_entry(slot, made, pos_max);
                                }
                            }

                            if (near_turn(made, last_user_pos) && !slot.prompt.checkpoints.empty()) {
                                // checkpoints are shared and immutable, so the mark lives on the prompt
                                auto & turns = slot.prompt.turn_start_n_tokens;
                                const int64_t turn_at = slot.prompt.checkpoints.back()->n_tokens;
                                turns.push_back(turn_at);
                                SLT_INF(slot, "kept a context checkpoint at the start of the last user turn (n_tokens = %" PRId64 ")\n", turn_at);
                                if (turns.size() > 2) {
                                    turns.erase(turns.begin(), turns.end() - 2);
                                }
                            }
                        }

                        if (is_divergence_start || seg_end > slot.divergence_n) {
                            slot.divergence_n = -1;
                        }
                        if (slot.reprefill_from > 0 && seg_end > slot.reprefill_from) {
                            slot.reprefill_from = -1;
                        }
                    };

                    // [no-sliver] a checkpoint taken at this segment's start is the last one by the time the next
                    // segment starts, so the fallback inside the segment counts from it. Otherwise a grid point is due
                    // again one token later and that token gets a batch (or a segment) of its own
                    const auto is_checkpoint_due_in_batch = [&](int n_tokens) {
                        const bool ckpt_at_seg_start = params_base.checkpoint_no_sliver &&
                            (is_grid_point((int) seg_start) || is_checkpoint_due((int) seg_start));
                        if (!ckpt_at_seg_start) {
                            return is_checkpoint_due(n_tokens);
                        }
                        const auto & checkpoints = slot.prompt.checkpoints;
                        const int64_t last = std::max<int64_t>(checkpoints.empty() ? 0 : checkpoints.back()->n_tokens, seg_start);
                        return params_base.checkpoint_min_step > 0 && n_tokens > last + params_base.checkpoint_min_step;
                    };

                    // add prompt tokens for processing in the current batch
                    // [scheduler] the chunk this prefill may add: what the batch has left, capped by what the
                    // pool can seat - made room for if it can be, else the prefill waits this tick
                    // [chunk] and capped by --prefill-chunk while somebody else is generating. The batch this
                    // chunk lands in is the unit of exclusion for every other conversation: they are batched with
                    // it but sampled only when it returns, so its length IS their worst inter-token gap. A prefill
                    // has no yield point of its own (slot_maybe_yield is generation-only), so the cap is the only
                    // bound there is. Nothing generating beside it: the whole n_batch, as before
                    // [hint] unless every conversation generating beside it said it is background: nobody is
                    // reading those, so there is no gap to protect and the prefill takes the whole batch
                    bool watching = false;
                    for (const auto * g : generating) {
                        if (g->task == nullptr || g->task->lane < 2) {
                            watching = true;
                            break;
                        }
                    }
                    int32_t n_chunk_max = n_batch - batch.size();
                    // the cap is a courtesy to a conversation that is being read, and it may not break the
                    // prompt it is applied to: a prompt that cannot be split (non-causal attention) has to
                    // arrive whole, and a decision or an embedding reads its answer out of one batch. Neither
                    // is ever chunked. Nor may it fall below n_ubatch: the near-end checkpoint offsets are
                    // 4 + n_ubatch tokens from the tip, and a chunk that can never reach them takes a
                    // checkpoint on every pass
                    const bool may_chunk = slot.can_split() && slot.task->type == SERVER_TASK_TYPE_COMPLETION;
                    if (params_base.prefill_chunk > 0 && watching && may_chunk) {
                        n_chunk_max = std::min(n_chunk_max,
                                std::max(params_base.prefill_chunk, prefill_chunk_floor()));
                    }
                    // and the cap is for the pass, not for the slot: two prefills in one tick each paying
                    // the whole cap would put twice as many tokens in front of the generating slots
                    const bool capped = params_base.prefill_chunk > 0 && watching && may_chunk;
                    if (capped && (params_base.prefill_fair || order_srf || params_base.prefill_priority) &&
                            prefill_holder != nullptr) {
                        if (&slot == prefill_holder) {
                            holder_offered = true;
                        } else if (!holder_offered || holder_served) {
                            return;   // the pass is the holder's, and it has not declined it
                        }
                    }
                    // [rt-sched] a background chunk is a stall for every interactive sequence riding with it
                    if (rt_plan.split && rt_plan.is_slow(slot.id) && params_base.rt_bg_chunk > 0 && may_chunk) {
                        n_chunk_max = std::min(n_chunk_max, std::max(params_base.rt_bg_chunk, prefill_chunk_floor()));
                    }
                    // [layer-yield] only the first ubatch of a decode pauses: the hold tick is one ubatch wide
                    if (yield_hold && may_chunk) {
                        n_chunk_max = std::min(n_chunk_max, n_ubatch - batch.size());
                        if (n_chunk_max <= 0) {
                            return;
                        }
                    }
                    if (capped) {
                        if (prefill_budget < prefill_chunk_floor()) {
                            // nothing worth starting: a sliver of a chunk is a batch for a handful of tokens, and
                            // the near-end checkpoint offsets are a ubatch wide
                            return;
                        }
                        n_chunk_max = std::min(n_chunk_max, prefill_budget);
                    }
                    // LLAMA_SERVER_TAIL_ABSORB=N (run with -b/-ub N above the pass size): passes stay N short of
                    // n_batch, and a prompt whose rest fits in n_batch takes it in one, so a remainder of up to N
                    // tokens never costs a pass of its own (Gufo's kPrefillTailTokens, engine.cpp:57). Default off.
                    static const int32_t tail_absorb = [] {
                        const char * e = getenv("LLAMA_SERVER_TAIL_ABSORB");
                        return e != nullptr ? std::max(0, atoi(e)) : 0;
                    }();
                    if (tail_absorb > 0 && !capped && n_chunk_max > 2*tail_absorb &&
                            slot.task->n_tokens() - slot.prompt.n_tokens() > n_chunk_max) {
                        n_chunk_max -= tail_absorb;
                    }
                    int32_t n_chunk = std::min(n_chunk_max, slot.task->n_tokens() - slot.prompt.n_tokens());

                    // every place the unbalanced flow ends a checkpoint segment, for a prompt at n tokens
                    // last_ck >= 0 stands in for the depth of the last checkpoint, for a plan that looks ahead
                    const auto is_break_at = [&](int64_t n, int64_t last_ck = -1) -> bool {
                        if (!do_checkpoint) {
                            return false;
                        }
                        const auto & cks = slot.prompt.checkpoints;
                        const int64_t ck_last = last_ck >= 0 ? last_ck : (cks.empty() ? -1 : cks.back()->n_tokens);
                        // [preamble] break where the system/tools block ends, so the next batch starts on it and
                        // the checkpoint is taken there: the pin's depth is not a user start, so the break below
                        // (keyed on those) never reached it
                        if (preamble_pos > 0 && n == preamble_pos) {
                            return true;
                        }
                        // [fold] and where the next variant of this prompt diverges: the prefix this one shared
                        // with what was cached
                        if (slot.reprefill_from > 0 && n == slot.reprefill_from) {
                            return true;
                        }
                        for (const auto at : spans.lead_ends) {
                            if (n == at) {
                                return true;
                            }
                        }
                        // break at the last user message, or at user messages at least min step past the last checkpoint
                        if (spans.is_user_start(n)) {
                            if (n == last_user_pos || n == first_user_pos || ck_last < 0 ||
                                n > ck_last + params_base.checkpoint_min_step) {
                                return true;
                            }
                        }
                        // break on the schedule fallback so that the next batch starts on a checkpoint
                        if (last_ck >= 0 ? (params_base.checkpoint_min_step > 0 && n > last_ck + params_base.checkpoint_min_step)
                                         : is_checkpoint_due_in_batch((int) n)) {
                            return true;
                        }
                        // break on the grid, for the same reason: the checkpoint is taken at the start of the
                        // next batch, so the batch has to end on the multiple for the checkpoint to land on it
                        if (is_grid_point(n)) {
                            return true;
                        }
                        // [divergence-checkpoint] break where the prompt diverged from the cached one
                        if (slot.divergence_n > 0 && n == slot.divergence_n) {
                            return true;
                        }
                        // process the last few tokens of the prompt separately in order to allow for a checkpoint to be created.
                        // create checkpoints that many tokens before the end of the prompt:
                        //  - 4 + n_ubatch
                        //  - 4
                        //  - 30, with the grid on: the tip checkpoint sits above a request that diverges inside
                        //    the last few tokens, which then cannot use it and falls back to the last grid point
                        // ref: https://github.com/ggml-org/llama.cpp/pull/20288
                        // with the grid on and no in-pass checkpoints, the n_ubatch-deep one is a whole extra
                        // weight-bound pass per prompt for a depth the grid already bounds; LLAMA_SERVER_CKPT_UB_TAIL=1
                        // keeps it
                        // LLAMA_SERVER_CKPT_SHORT_TURN=N: a prompt with fewer than N uncached tokens takes no near-end
                        // checkpoints. Each one is a pass of its own, and on DeepSeek a pass of 100+ rows costs ~300 ms
                        // (the host experts of layers 37-39), so a 10-token turn ran as 4 passes; the checkpoint at the
                        // start of the last user turn still bounds a regenerate to this short turn
                        static const int short_turn = getenv("LLAMA_SERVER_CKPT_SHORT_TURN") ? atoi(getenv("LLAMA_SERVER_CKPT_SHORT_TURN")) : 0;
                        const bool tip_skip = short_turn > 0 && slot.task->n_tokens() - slot.stats.n_prompt_cached < short_turn;
                        if (tip_skip) {
                            return false;
                        }
                        static const bool ub_tail = getenv("LLAMA_SERVER_CKPT_UB_TAIL") != nullptr;
                        int checkpoint_offsets[3] = { 4 + n_ubatch, 4, 0 };
                        int n_offsets = 2;
                        if (params_base.checkpoint_grid > 0) {
                            checkpoint_offsets[n_offsets++] = 30;
                            if (!ub_tail && snap_max() == 0) {
                                checkpoint_offsets[0] = 30;
                                n_offsets--;
                            }
                        }
                        // [tip-ubatch] capped by n_ubatch, so a batch of several ubatches cuts the tip where
                        // -b = -ub does and the ubatch partition stays the same
                        const int n_tip_cap = params_base.checkpoint_tip_ubatch ? std::min<int>(n_batch, n_ubatch) : n_batch;
                        for (int i = 0; i < n_offsets; i++) {
                            const int n_last = std::min(n_tip_cap, checkpoint_offsets[i]);
                            if (slot.task->n_tokens() == n + n_last) {
                                return true;
                            }
                        }
                        return false;
                    };

                    // [balanced ub] LLAMA_SERVER_BALANCED_UB=<granularity>, 1 = 256: a prompt that needs k passes runs
                    // as k passes of near-equal size, not k-1 full ones and a short tail - a tail pass costs the
                    // weight reads of a full one. Checkpoints keep the depths the unbalanced flow takes
                    static const int32_t bal_gran = [] {
                        const char * e = getenv("LLAMA_SERVER_BALANCED_UB");
                        const int v = e ? atoi(e) : 0;
                        return v == 1 ? 256 : std::max(0, v);
                    }();
                    // the k passes a prompt of n_rest needs at a cap of n_cap, near-equal, rounded up to the granularity
                    const auto bal_size = [](int32_t n_rest, int32_t n_cap) -> int32_t {
                        if (n_cap <= 0 || n_rest <= n_cap) {
                            return std::min(n_rest, n_cap);
                        }
                        const int32_t k = (n_rest + n_cap - 1) / n_cap;
                        const int32_t n_even = ((n_rest + k - 1) / k + bal_gran - 1) / bal_gran * bal_gran;
                        return std::min(n_cap, n_even);
                    };
                    // passes are evened out only where a boundary inside one costs nothing: in-pass checkpoints, or
                    // none at all. Otherwise every boundary ends the pass and the unbalanced flow runs as it is, except
                    // that a segment decided early by the last balanced pass is finished first
                    const bool bal_elig = bal_gran > 0 && slot.can_split() && slot.task->type == SERVER_TASK_TYPE_COMPLETION &&
                        !has_mtmd && !wait_shared && alora_scale <= 0.0f;
                    const bool bal_even = bal_elig && (snap_mode || !do_checkpoint);
                    const bool bal_pending = slot.bal.id_task == slot.task->id && slot.bal.at == batch_start && slot.bal.next >= 0;
                    const bool bal_on = bal_elig && (bal_even || bal_pending);

                    // the unbalanced flow is simulated with the snapshots per decode it has (LLAMA_SERVER_BALANCED_FLOW_SNAP,
                    // default 4, the llama default), while a balanced pass straddles more breaks and may use all of
                    // LLAMA_SNAPSHOT_MAX
                    static const int32_t snap_flow_env = [] {
                        const char * e = getenv("LLAMA_SERVER_BALANCED_FLOW_SNAP");
                        return e ? std::max(0, atoi(e)) : 4;
                    }();
                    const int32_t snap_flow = std::min(snap_max(), snap_flow_env);
                    // the first pass of a plan for the rest of the prompt from cur: the fewest passes of at most n_cap,
                    // each with no more boundaries inside than the decode has snapshots for, and of these the plan whose
                    // shortest pass is longest. Pass ends are multiples of the granularity or boundaries. The boundaries
                    // are the unbalanced flow's with the checkpoints as they are now; a checkpoint taken later only
                    // removes breaks, so the real count is at most the planned one
                    static constexpr int32_t BAL_PLAN_PASSES = 3;
                    const auto bal_plan = [&](int64_t cur, int32_t n_cap) -> int32_t {
                        const int64_t n_end = slot.task->n_tokens();
                        const int64_t rest  = n_end - cur;
                        // only the last few passes are planned: earlier ones run full, as unbalanced, and the scan
                        // below stays a few passes long however deep the prompt is
                        if (n_cap > 0 && rest > (int64_t) BAL_PLAN_PASSES * n_cap) {
                            return n_cap;
                        }
                        const int32_t fallback = bal_size((int32_t) rest, n_cap);
                        if (n_cap <= 0 || !do_checkpoint || !snap_mode) {
                            return fallback;
                        }
                        // the simulated batch run forward: where it fills up depends on where it broke before
                        const bool valid = slot.bal.id_task == slot.task->id && slot.bal.at == cur;
                        int64_t gs = valid ? slot.bal.g_start : cur;
                        int64_t gf = valid ? slot.bal.g_fill  : cur + std::min<int64_t>(n_chunk_max, rest);
                        int32_t gv = valid ? slot.bal.g_virt  : 0;
                        int64_t nx = valid ? slot.bal.next    : -1;
                        const bool nx_phys = valid && slot.bal.next_phys;
                        // and as if every segment it ends takes its checkpoint, for the breaks keyed on the last one
                        int64_t seg  = valid ? slot.bal.g_seg : cur;
                        int64_t last = -1;
                        std::vector<int64_t> bnd;
                        for (int64_t q = cur + 1; q < n_end; ++q) {
                            bool b = false, ph = false;
                            if (nx >= 0) {
                                if (q != nx) {
                                    continue;
                                }
                                b  = true;
                                ph = nx_phys;
                                nx = -1;
                            } else if (q == gf) {
                                b  = true;
                                ph = true;
                            } else if (is_break_at(q, last)) {
                                const int64_t room = std::min(gf - q, n_end - q);
                                b  = true;
                                ph = gv >= snap_flow || q - gs + room <= 16 || room <= 0;
                            }
                            if (!b) {
                                continue;
                            }
                            bnd.push_back(q);
                            if (seg > 0) {
                                last = std::max<int64_t>(last, seg);
                            }
                            seg = q;
                            if (ph) {
                                gs = q;
                                gv = 0;
                                gf = q + std::min<int64_t>(n_chunk_max, n_end - q);
                            } else {
                                gv++;
                            }
                        }
                        std::vector<int64_t> cand;
                        for (int64_t q = cur + bal_gran; q < n_end; q += bal_gran) {
                            cand.push_back(q);
                        }
                        cand.insert(cand.end(), bnd.begin(), bnd.end());
                        cand.push_back(n_end);
                        std::sort(cand.begin(), cand.end());
                        cand.erase(std::unique(cand.begin(), cand.end()), cand.end());
                        cand.insert(cand.begin(), cur);
                        const int32_t smax = snap_max();
                        const size_t  np   = cand.size();
                        // boundaries strictly inside (s, e)
                        const auto inside = [&](int64_t s, int64_t e) {
                            return (int64_t) (std::lower_bound(bnd.begin(), bnd.end(), e) - std::upper_bound(bnd.begin(), bnd.end(), s));
                        };
                        const int32_t k_min = (int32_t) ((rest + n_cap - 1) / n_cap);
                        for (int32_t k = k_min; k <= k_min + 2; ++k) {
                            // f[j][i]: the longest shortest pass over j passes from cur to cand[i]; prev for the first pass
                            std::vector<std::vector<int64_t>> f(k + 1, std::vector<int64_t>(np, -1));
                            std::vector<std::vector<int32_t>> from(k + 1, std::vector<int32_t>(np, -1));
                            f[0][0] = INT64_MAX;
                            for (int32_t j = 1; j <= k; ++j) {
                                for (size_t i = 1; i < np; ++i) {
                                    for (size_t h = i; h-- > 0;) {
                                        const int64_t len = cand[i] - cand[h];
                                        if (len > n_cap) {
                                            break;
                                        }
                                        if (f[j - 1][h] < 0 || inside(cand[h], cand[i]) > smax) {
                                            continue;
                                        }
                                        const int64_t v = std::min(f[j - 1][h], len);
                                        if (v > f[j][i]) {
                                            f[j][i] = v;
                                            from[j][i] = (int32_t) h;
                                        }
                                    }
                                }
                            }
                            if (f[k][np - 1] > 0) {
                                size_t i = np - 1;
                                for (int32_t j = k; j > 1; --j) {
                                    i = (size_t) from[j][i];
                                }
                                SLT_TRC(slot, "pass plan from %" PRId64 ": %d pass(es), the first %" PRId64 ", the shortest %" PRId64 ", %zu boundaries\n",
                                        cur, k, cand[i] - cur, f[k][np - 1], bnd.size());
                                return (int32_t) (cand[i] - cur);
                            }
                        }
                        SLT_TRC(slot, "pass plan from %" PRId64 ": none within %d passes, %zu boundaries\n", cur, k_min + 2, bnd.size());
                        return fallback;
                    };
                    if (bal_on) {
                        auto & b = slot.bal;
                        if (b.id_task != slot.task->id || b.at != batch_start) {
                            b = {};
                            b.g_start = batch_start;
                            b.g_fill  = batch_start + std::min<int64_t>(n_chunk_max, slot.task->n_tokens() - batch_start);
                            b.g_seg   = batch_start;
                        }
                        if (bal_even) {
                            n_chunk = bal_plan(batch_start, n_chunk_max);
                        }
                    } else {
                        if (slot.bal.next >= 0 && slot.bal.id_task == slot.task->id) {
                            SLT_WRN(slot, "balanced batches off mid-prompt at %d: the segment to %" PRId64 " was decided early\n",
                                    slot.prompt.n_tokens(), slot.bal.next);
                        }
                        // a later balanced pass starts its own simulated batch here, as the unbalanced flow would
                        slot.bal = {};
                    }
                    // a mixed prompt (add_prompt_mixed) is already whole in the batch: nothing to chunk, but the
                    // slot still has to finish its prompt below and anchor the batch
                    const bool prompt_in_batch = slot.prompt.n_tokens() >= slot.task->n_tokens();
                    if (!prompt_in_batch && (n_chunk <= 0 || !pool_admit(slot, n_chunk, "a prefill chunk"))) {
                        return;
                    }
                    if (capped) {
                        // only a capped chunk spends the pass's budget: an embedding, a decision or a prompt that
                        // cannot be split is not what the budget is protecting the generating slots from
                        prefill_budget -= n_chunk;
                        slot.t_last_chunk_ms = ggml_time_ms();
                        // one pass served: it counts against every other waiting prompt and restarts this one's
                        // ageing, so the pass bound holds whatever the length of a pass
                        ++n_prefill_passes;
                        slot.p_prompt_wait_base = n_prefill_passes;
                        holder_served |= (&slot == prefill_holder);
                        SRV_DBG("seat %d takes a %d-token chunk: pass %" PRId64 " of a base %" PRId64 "\n",
                                slot.id, (int) n_chunk, n_prefill_passes, slot.p_prompt_wait_base);
                    }
                    // true: end the batch here, as before. false: the segment ended and the batch goes on. A batch
                    // short enough to stay pending in the recurrent state takes no snapshot, so it breaks as before
                    int32_t n_virt = 0;
                    const auto seg_break = [&]() -> bool {
                        const int64_t cur  = slot.prompt.n_tokens();
                        const int64_t room = std::min<int64_t>({ (int64_t) n_chunk, (int64_t) slot.task->n_tokens() - cur,
                                (int64_t) n_batch - (int64_t) batch.size() });
                        if (!snap_mode || n_virt >= snap_max() || cur - batch_start + room <= 16 || room <= 0) {
                            return true;
                        }
                        decide(seg_start, cur - seg_start, seg_start != batch_start);
                        seg_start = cur;
                        n_virt++;
                        return false;
                    };

                    // [balanced ub] the unbalanced flow's batch, simulated: would it end at a break at n
                    auto & bs = slot.bal;
                    const int64_t n_prompt = slot.task->n_tokens();
                    const auto g_phys_at = [&](int64_t n) -> bool {
                        const int64_t room = std::min(bs.g_fill - n, n_prompt - n);
                        return !snap_mode || bs.g_virt >= snap_flow || n - bs.g_start + room <= 16 || room <= 0;
                    };
                    // a segment boundary of the unbalanced flow at n: take its decision, advance its batch
                    const auto g_boundary = [&](int64_t n, bool phys, bool decided) {
                        if (!decided) {
                            decide(bs.g_seg, n - bs.g_seg, bs.g_seg != batch_start);
                        }
                        bs.g_seg = n;
                        if (phys) {
                            bs.g_start = n;
                            bs.g_virt  = 0;
                            bs.g_fill  = n + std::min<int64_t>(n_chunk_max, n_prompt - n);
                        } else {
                            bs.g_virt++;
                        }
                    };
                    int32_t n_bal_virt = 0;
                    bool    bal_at_bnd = true;

                    while (n_chunk-- > 0 && slot.prompt.n_tokens() < slot.task->n_tokens() && batch.size() < n_batch) {
                        // get next token to process
                        llama_token cur_tok = input_tokens[slot.prompt.n_tokens()];
                        if (cur_tok == LLAMA_TOKEN_NULL) {
                            break; // end of text chunk
                        }

                        // stop at the end of the shared prefix, the children are started from this state
                        if (wait_shared && slot.prompt.n_tokens() == slot.task->n_tokens_shared) {
                            break;
                        }

                        // a waiting slot copies the state from here in the next iteration
                        if (slot.prompt.n_tokens() == slot.n_tokens_split) {
                            break;
                        }

                        // the outputs of a decision are read from one batch, do not split them
                        if (slot.prompt.n_tokens() == n_decision_first && batch.size() + slot.task->n_tokens() - n_decision_first > n_batch) {
                            break;
                        }

                        // if this is an alora request with pre-invocation
                        // tokens that are not cached, we need to stop filling
                        // this batch at those pre-invocation tokens.
                        if (alora_scale > 0 && slot.prompt.n_tokens() == slot.alora_invocation_start - 1) {
                            SLT_DBG(slot, "stop prompt batch filling at (n_tokens = %d, alora_invocation_start = %d)\n", slot.prompt.n_tokens(), slot.alora_invocation_start);
                            break;
                        }

                        // embedding requires all tokens in the batch to be output;
                        // MTP also wants logits at every prompt position so the
                        // streaming hook can mirror t_h_nextn into ctx_dft.
                        // [prompt-logprobs] a row is scored when the token after it is in the range asked for
                        const int32_t i_row  = slot.prompt.n_tokens();
                        const bool    lp_row = slot.lp_from >= 0 && i_row + 1 >= slot.lp_from &&
                                               i_row + 1 < slot.task->n_tokens() &&
                                               n_lp_batch < params_base.prompt_logprobs_rows;

                        const bool row_ok = batch.add(slot.seq_id,
                            cur_tok,
                            /* pos       = */ slot.prompt.tokens.pos_next(),
                            /* output    = */ slot.need_embd() || lp_row,
                            /* is_prompt = */ true);
                        add_ok &= row_ok;
                        if (lp_row && row_ok) {
                            slot.lp_rows.emplace_back(batch.size() - 1, i_row);
                            n_lp_batch++;
                        }
                        slot.set_batch_span(batch, slot.prompt.n_tokens());
                        slot.prompt.tokens.push_back(cur_tok);

                        const int64_t cur = slot.prompt.n_tokens();

                        if (!bal_on) {
                            if (is_break_at(cur) && seg_break()) {
                                break;
                            }
                            continue;
                        }

                        // [balanced ub] the boundaries are the unbalanced flow's; this batch only decides where
                        // the pass ends. A boundary inside it is a snapshot, or the end of the pass when the
                        // decode has no snapshot left for it
                        bool bnd = false, phys = false, decided = false;
                        if (bs.next >= 0) {
                            if (cur == bs.next) {
                                bnd = true;
                                phys = bs.next_phys;
                                decided = true;
                                bs.next = -1;
                            }
                        } else if (cur == bs.g_fill) {
                            bnd = true;
                            phys = true;
                        } else if (is_break_at(cur)) {
                            bnd = true;
                            phys = g_phys_at(cur);
                        }
                        bal_at_bnd = bnd;
                        if (!bnd) {
                            continue;
                        }
                        g_boundary(cur, phys, decided);
                        if (cur < n_prompt && n_chunk > 0) {
                            if (do_checkpoint && (!snap_mode || n_bal_virt >= snap_max() || cur - batch_start + n_chunk <= 16)) {
                                break;
                            }
                            n_bal_virt++;
                        }
                    }

                    // [balanced ub] the pass ends inside a segment: its decision is taken now, at the boundary the
                    // unbalanced flow reaches next and with the checkpoints it would have then (none is taken in
                    // between), and the next pass runs to that boundary without breaking
                    if (bal_on && !bal_at_bnd && slot.prompt.n_tokens() == n_prompt) {
                        SLT_WRN(slot, "balanced batches: the prompt end %" PRId64 " was not a boundary\n", n_prompt);
                        decide(bs.g_seg, n_prompt - bs.g_seg, bs.g_seg != batch_start);
                    }
                    if (bal_on && !bal_at_bnd && bs.next < 0 && slot.prompt.n_tokens() < n_prompt) {
                        const int64_t cur = slot.prompt.n_tokens();
                        int64_t e = n_prompt;
                        bool e_phys = true;
                        for (int64_t p = cur + 1; p <= n_prompt; ++p) {
                            if (p == bs.g_fill) {
                                e = p;
                                e_phys = true;
                                break;
                            }
                            if (is_break_at(p)) {
                                e = p;
                                e_phys = g_phys_at(p);
                                break;
                            }
                        }
                        decide(bs.g_seg, e - bs.g_seg, bs.g_seg != batch_start);
                        bs.next      = e;
                        bs.next_phys = e_phys;
                    }
                    if (bal_on) {
                        bs.id_task = slot.task->id;
                        bs.at      = slot.prompt.n_tokens();
                    }
                    SLT_TRC(slot, "prompt pass %" PRId64 " -> %d (%" PRId64 " tokens), %zu snapshot(s)%s\n", batch_start,
                            slot.prompt.n_tokens(), (int64_t) slot.prompt.n_tokens() - batch_start, slot.snap_pending.size(),
                            bal_even ? ", balanced" : bal_on ? ", finishing a balanced segment" : "");

                    // the next chunk of this prompt, so a lazily read embedding table can gather its rows while
                    // this batch runs; 16 tokens before it carry the n-gram predecessors. has_mtmd only says a
                    // projector is loaded; a prompt with media keeps the inline gather (positions != indices)
                    if (!input_tokens.has_media() && slot.prompt.n_tokens() < slot.task->n_tokens()) {
                        const int32_t p_next = slot.prompt.n_tokens();
                        const int32_t p_lead = std::max<int32_t>(0, p_next - 16);
                        // [balanced ub] the next pass is shorter than n_batch: announce what it will read
                        const int32_t n_ahead = bal_even ? bal_plan(p_next, n_chunk_max) : n_batch;
                        const int32_t p_end  = std::min<int32_t>(slot.task->n_tokens(), p_next + n_ahead);
                        std::vector<llama_token> ahead;
                        ahead.reserve(p_end - p_lead);
                        for (int32_t p = p_lead; p < p_end && input_tokens[p] != LLAMA_TOKEN_NULL; ++p) {
                            ahead.push_back(input_tokens[p]);
                        }
                        llama_ple_hint(ctx_tgt, slot.seq_id, p_lead, ahead.data(), (int32_t) ahead.size(), p_next - p_lead);
                    }

                    // entire prompt has been processed
                    if (slot.prompt.n_tokens() == slot.task->n_tokens()) {
                        slot.state = SLOT_STATE_DONE_PROMPT;

                        GGML_ASSERT(batch.size() > 0);

                        // extract the logits only for the last token
                        batch.set_output(batch.size() - 1, true);

                        // and at the answer of each packed question
                        for (const int32_t pos : slot.task->decision.label_pos) {
                            batch.set_output(batch.size() - slot.task->n_tokens() + pos, true);
                        }

                        slot.stats.n_gen = 0;
                        slot.next_yield_at = 0;
                        slot.i_batch     = batch.size() - 1;

                        slot.init_sampler();
                    }

                    if (!bal_on) {
                        decide(seg_start, slot.prompt.n_tokens() - seg_start, seg_start != batch_start);
                    }
                    if (!slot.snap_pending.empty()) {
                        snap_locked = true; // the snapshots are of one sequence, so the batch is this slot's alone
                    }
                }

                if (!slot_batched) {
                    slot_batched = &slot;
                }
            });
        }
    }

    // see https://github.com/ggml-org/llama.cpp/pull/29969
    // TODO @ngxson : maybe remove this once we use "mixed" batch everywhere
    bool use_mixed_batch() const {
        return !llama_get_memory(ctx_tgt) || !llama_get_causal_attn(ctx_tgt);
    }

    // add the rest of the prompt to the batch, the mtmd chunks are added as embeddings next to the text tokens
    // the caller makes sure that it fits in the batch
    // returns false on error, the slot is then released
    bool add_prompt_mixed(server_slot & slot) {
        const auto & input_tokens = slot.task->tokens;
        const auto n_tokens_prev = batch.size();

        // the whole rest of the prompt goes in this batch; false without release means wait for the next tick
        if (!pool_admit(slot, (int32_t) (slot.task->n_tokens() - slot.prompt.n_tokens()), "a mixed prompt")) {
            return false;
        }

        while (slot.prompt.n_tokens() < slot.task->n_tokens()) {
            const auto cur_token_idx = slot.prompt.n_tokens();
            const llama_token cur_tok = input_tokens[cur_token_idx];

            if (cur_tok != LLAMA_TOKEN_NULL) {
                const bool add_ok = batch.add(slot.seq_id,
                    cur_tok,
                    /* pos       = */ slot.prompt.tokens.pos_next(),
                    /* output    = */ slot.need_embd(),
                    /* is_prompt = */ true);
                GGML_ASSERT(add_ok);
                slot.set_batch_span(batch, cur_token_idx);
                slot.prompt.tokens.push_back(cur_tok);
                continue;
            }

            const auto & chunk = input_tokens.find_chunk(cur_token_idx);

            int32_t res = 0;
            if (!slot.mbatch.contains(cur_token_idx)) {
                // encode on the worker thread, so we can still handle metrics tasks
                queue_tasks.yield_to_queue([&]() {
                    res = encode_mtmd_chunk(slot, slot.mbatch, cur_token_idx);
                });
            }

            const int32_t n_batch_before = batch.size();
            if (res != 0 || !batch.add_media(slot.seq_id, { slot.mbatch, chunk.get(), slot.prompt.tokens.pos_next(), mtmd_decode_use_mrope(slot.mctx) }, slot.need_embd())) {
                SLT_ERR(slot, "%s", "failed to process mtmd chunk\n");
                // the batch must not keep the entries of a released slot
                batch.truncate(n_tokens_prev);
                send_error(slot, "failed to process mtmd chunk", ERROR_TYPE_SERVER);
                slot.release();
                return false;
            }
            // lfm3-d1: a spoken question is in the attention scope of its question
            if (!slot.task->decision.attn_scope.empty()) {
                for (int32_t i = n_batch_before; i < batch.size(); i++) {
                    batch.set_attn_scope(i, slot.task->decision.attn_scope[cur_token_idx + i - n_batch_before]);
                }
            }

            slot.prompt.tokens.push_back_placeholder(chunk.get());
        }

        return true;
    }

    // [--spec-cost-depth] the depth that pays best for this seat now. One more draft token is one more draft
    // pass plus one more row in the group's verify batch, and that price is not constant: the draft that is
    // nearly free at conc 3 is expensive at conc 1. The gain is the seat's own per-position acceptance, the
    // price is the measured round at the shape this seat's last round ran at. A shape that has never been
    // measured prices nothing, and then the configured depth stands
    int cost_pick_depth(const server_slot & slot, int n_max) const {
        const int d_cap  = std::min(n_max, params_base.speculative.draft.cost_depth_max);
        const int bucket = slot.prompt.n_tokens();
        const int base   = std::max(0, slot.cost_last_rows - slot.cost_last_draft);

        const float m_base = round_cost.at(base, bucket);

        if (m_base <= 0.0f || slot.n_draft_pos_attempt.empty()) {
            return n_max;
        }

        int    best       = d_cap;
        double best_score = -1.0;
        double reach      = 1.0;
        double expect     = 0.0;

        for (int d = 1; d <= d_cap; ++d) {
            const uint64_t att = (size_t) (d - 1) < slot.n_draft_pos_attempt.size()
                ? slot.n_draft_pos_attempt[d - 1] : 0;
            const uint64_t acc = (size_t) (d - 1) < slot.n_accepted_per_pos.size()
                ? slot.n_accepted_per_pos[d - 1] : 0;

            // a position never offered has no measured acceptance, so nothing can be expected of it
            reach *= att > 0 ? std::min(1.0, (double) acc / (double) att) : 0.0;
            expect += reach;

            const float m = round_cost.at(base + d, bucket);

            if (m <= m_base) {
                continue; // unmeasured, or not slower than the base: no price to divide by
            }

            const double score = expect / (double) (m - m_base);

            // strictly greater, so a tie goes to the shallower draft
            if (score > best_score) {
                best_score = score;
                best = d;
            }
        }

        return best;
    }

    // [spec-group-depth] the depth d that maximises the group's expected tokens per round over the round's price
    // c0 + c_row * (rows - 1) + c_draft * k, rows = k * (d + 1), d = 0 skipping the draft pass. A sequence's
    // expectation is 1 + the sum of its per-position survival. A sequence without a measured window drafts at the
    // full depth, and so does every 16th round at depth 0, so acceptance keeps being measured
    int32_t group_pick_depth() {
        int32_t n_max = INT32_MAX;
        std::vector<const server_slot *> gen;
        for (const auto & slot : slots) {
            if (slot.state != SLOT_STATE_GENERATING || slot.spec_off || rt_skip(slot)) {
                continue;
            }
            const int32_t m = slot.get_n_draft_max();
            if (m <= 0) {
                continue;
            }
            // a sequence a few tokens from its end drafts less on its own; it does not set the group's depth, or
            // the dwell below would hold that short depth for the others
            n_max = std::min(n_max, common_speculative_n_max(spec.get()));
            gen.push_back(&slot);
        }
        if (gen.empty()) {
            return -1;
        }

        // a bench knob: LLAMA_SPEC_GROUP_FORCE_FILE names a file holding a depth (-1 = choose), read once a second
        static const char * force_file = getenv("LLAMA_SPEC_GROUP_FORCE_FILE");
        if (force_file != nullptr) {
            const int64_t now = ggml_time_ms();
            if (now - gd_force_t_ms >= 1000) {
                gd_force_t_ms = now;
                gd_force = -1;
                if (FILE * f = fopen(force_file, "r")) {
                    if (fscanf(f, "%d", &gd_force) != 1) {
                        gd_force = -1;
                    }
                    fclose(f);
                }
            }
            if (gd_force >= 0) {
                return std::min(gd_force, n_max);
            }
        }

        // one stream has no ubatch to keep whole, and its depths 2 and 3 are a near tie that flaps the graph shape
        const int32_t k = (int32_t) gen.size();
        if (k == 1) {
            return n_max;
        }
        for (const auto * s : gen) {
            if (s->gd_att.empty() || s->gd_att[0] < 4.0f) {
                return n_max;
            }
        }

        // a chosen depth holds for 32 rounds while the group is the same size: a new verify width rebuilds the graph
        if (k == gd_last_k && gd_last >= 0 && gd_last <= n_max && ++gd_dwell < 32) {
            return gd_last;
        }
        gd_dwell = 0;

        std::vector<double> expect(n_max + 1, 0.0);
        for (const auto * s : gen) {
            double reach = 1.0;
            double ratio = 1.0;
            expect[0] += 1.0;
            double e = 1.0;
            for (int32_t d = 1; d <= n_max; ++d) {
                const size_t i = d - 1;
                // a position offered too rarely to measure keeps the previous position's rate, a little lower
                if (i < s->gd_att.size() && s->gd_att[i] >= 1.0f) {
                    ratio = std::min(1.0, (double) s->gd_acc[i] / s->gd_att[i]);
                } else {
                    ratio *= 0.9;
                }
                reach *= ratio;
                e += reach;
                expect[d] += e;
            }
        }

        // a depth keeps its place unless another pays 3% more, so a near tie does not flip every round
        int32_t best = n_max;
        double  best_score = -1.0;
        for (int32_t d = 0; d <= n_max; ++d) {
            const double score = expect[d] / group_round_ms(k, d) * (d == gd_last && k == gd_last_k ? 1.03 : 1.0);
            if (score > best_score) {
                best_score = score;
                best = d;
            }
        }

        // one round in about 128 at a shallow depth drafts full depth, so the deeper positions keep being measured
        if (best < n_max && ++gd_shallow_rounds % 4 == 0) {
            return n_max;
        }
        if (best != gd_last || k != gd_last_k) {
            SRV_INF("[spec-group-depth] %d generating: depth %d -> %d (expected %.2f tok over %.1f ms)\n", k, gd_last, best,
                    expect[best], group_round_ms(k, best));
            gd_last   = best;
            gd_last_k = k;
        }
        return best;
    }

    // [spec-group-depth] the round's ms for k generating sequences at draft depth d: measured on deepseek41
    // (3 x 256k, DSpark block 5), rows k = 1..3 by d = 0..3. LLAMA_SPEC_GROUP_MS overrides it as
    // "k1d0,k1d1,...;k2d0,...;..." and the last row and column extend linearly
    static double group_round_ms(int32_t k, int32_t d) {
        static const std::vector<std::vector<double>> t = [] {
            std::vector<std::vector<double>> v = { { 14, 20, 23, 26 }, { 17, 26, 32, 37 }, { 21, 34, 47, 53 } };
            if (const char * e = getenv("LLAMA_SPEC_GROUP_MS")) {
                std::vector<std::vector<double>> u;
                for (const auto & row : string_split<std::string>(e, ';')) {
                    std::vector<double> r;
                    for (const auto & x : string_split<std::string>(row, ',')) {
                        r.push_back(std::atof(x.c_str()));
                    }
                    if (r.size() >= 2) {
                        u.push_back(r);
                    }
                }
                if (!u.empty() && (u.size() == 1 || u[0].size() == u.back().size())) {
                    v = u;
                }
            }
            return v;
        }();
        auto at_row = [&](const std::vector<double> & r) {
            const int32_t n = (int32_t) r.size();
            return d < n ? r[d] : r[n - 1] + (d - n + 1) * (r[n - 1] - r[n - 2]);
        };
        const int32_t n = (int32_t) t.size();
        if (k <= n) {
            return at_row(t[std::max(1, k) - 1]);
        }
        const double last = at_row(t[n - 1]);
        const double prev = n >= 2 ? at_row(t[n - 2]) : 0.0;
        return last + (k - n) * (n >= 2 ? last - prev : last);
    }
    int32_t gd_force       = -1;
    int64_t gd_force_t_ms  = 0;
    int32_t gd_shallow_rounds = 0;
    int32_t gd_dwell          = 0;
    int32_t gd_last        = -1;
    int32_t gd_last_k      = 0;

    // returns true = success ; false = retry with smaller batch size
    // throw std::runtime_error on fatal error
    // [lm-head-2stage] a two-stage head leaves all but the screen's best rows at -1e30, which is exact for a sampler
    // that reads at most the top 20 logits first: no grammar, bias, logprobs, penalties or whole-vocab samplers
    static bool lm_head_2stage_slot_ok(const server_slot & slot) {
        if (!slot.task) {
            return true;
        }
        const common_params_sampling & sp = slot.task->params.sampling;
        if (sp.n_probs > 0 || !sp.grammar.empty() || !sp.logit_bias.empty() || sp.mirostat != 0 || sp.top_n_sigma >= 0.0f ||
                sp.xtc_probability > 0.0f || sp.dry_multiplier != 0.0f ||
                (sp.penalty_last_n != 0 && (sp.penalty_repeat != 1.0f || sp.penalty_freq != 0.0f || sp.penalty_present != 0.0f))) {
            return false;
        }
        if (sp.temp <= 0.0f) {
            return true;
        }
        if (sp.top_k < 1 || sp.top_k > 20) {
            return false;
        }
        // top-k must be the first sampler that reads the distribution
        for (const auto t : sp.samplers) {
            if (t == COMMON_SAMPLER_TYPE_TOP_K) {
                return true;
            }
            if (t != COMMON_SAMPLER_TYPE_PENALTIES && t != COMMON_SAMPLER_TYPE_DRY && t != COMMON_SAMPLER_TYPE_TOP_N_SIGMA) {
                return false;
            }
        }
        return false;
    }

    void lm_head_2stage_select() {
        if (ctx_tgt == nullptr) {
            return;
        }
        bool allow = true;
        int  top_k = 1;
        for (const auto & slot : slots) {
            if (slot.is_processing() && !lm_head_2stage_slot_ok(slot)) {
                allow = false;
                break;
            }
            if (slot.is_processing() && slot.task && slot.task->params.sampling.temp > 0.0f) {
                top_k = std::max(top_k, slot.task->params.sampling.top_k);
            }
        }
        llama_set_lm_head_2stage(ctx_tgt, allow);
        llama_set_lm_head_2stage_topk(ctx_tgt, top_k);
    }

    bool decode(int32_t & n_batch, int32_t off) {
        SRV_DBG("n_batch (effective) = %d, off = %d\n", n_batch, off);

        metrics_pre_decode();
        lm_head_2stage_select();

        if (batch.size() == 0) {
            SRV_WRN("%s", "no tokens to decode\n");

            if (++n_empty_consecutive > 3) {
                GGML_ABORT("fatal error - please provide logs and repro in %s\n", "https://github.com/ggml-org/llama.cpp/pull/20277");
            }

            return true; // nothing to decode
        } else {
            n_empty_consecutive = 0;
        }

        // TODO @ngxson : dft model may have different n_embd than the tgt model, so we check & reject if that's the case
        // this case is not currently used by any models, but may need to be supported in the future
        // model_dft is null for draft types built from the target itself (draft-mtp assigns only the context)
        if (spec && batch.has_embd() && model_dft) {
            if (llama_model_n_embd_inp(model_dft) != llama_model_n_embd_inp(model_tgt)) {
                SRV_ERR("%s", "unsupported batch.has_embd + spec case\n");
                throw std::runtime_error("unsupported batch.has_embd + spec case");
            }
        }

        bool has_output = false;
        for (int i = off; i < off + batch.view.size(); ++i) {
            has_output |= batch.tokens[i].output;
        }

        // yield to the queue, so we can still handle metrics tasks while decoding
        // note: the sync is done here too, so that the wait is also covered by the yield
        int ret = 0;
        spec_round_lap(__LINE__);
        request_snap_checkpoints(off, batch.view.size());
        spec_round_lap(__LINE__);
        // [layer-yield] the steps inside a pause change the slots, which the queue worker reads while yielded
        auto run_tgt = [&]() {
            const int64_t t_l0 = ggml_time_us();
            ret = llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.view.get());
            const int64_t t_l1 = ggml_time_us();
            if (ret == 0 && has_output) {
                llama_synchronize(ctx_tgt);
            }
            const int64_t t_l2 = ggml_time_us();
            auto & rp = spec_round_prof();
            rp.cur_tgt_launch += t_l1 - t_l0;
            rp.cur_tgt_sync   += t_l2 - t_l1;
            const size_t w = batch.view.size();
            if (rp.on && has_output && w >= 1 && w <= 8) {
                rp.w_us[w] += t_l2 - t_l0;
                rp.w_n[w]++;
            }
        };
        if (yield_hold) {
            run_tgt();
        } else {
            queue_tasks.yield_to_queue(std::function<void()>(run_tgt));
        }

        if (ret != 0) {
            fill_snap_checkpoints(off, batch.view.size(), false);
            if (ret == 1) {
                // [scheduler] the batch was admitted against the memory's own count of free cells (pool_admit);
                // the KV refusing it anyway is a bug in that accounting, not a signal to repair the batch.
                // It is made loud, and ONE slot is failed so the rest of the batch goes on - never a halving,
                // which is what stranded a speculative group's logits (sampling.cpp:154, 2026-09-18).
                SRV_ERR("KV refused an admitted batch: off = %d, n_tokens = %d, n_batch = %d, %zu free, %d in the batch - failing one slot\n",
                        off, batch.view.size(), n_batch, pool_cells_free(), batch.size());
                if (fail_slot_under_pressure(off, "Context size has been exceeded.")) {
                    return false; // retry the rest of the batch
                }
            }

            {
                std::string err;

                if (n_batch == 1 && ret == 1) {
                    err = "Context size has been exceeded.";
                }

                if (ret == -1) {
                    err = "Invalid input batch.";
                }

                if (ret < -1) {
                    // TODO: update slot state based on llama_memory_seq_pos_min() and llama_memory_seq_pos_max()
                    err = "Compute error.";
                }

                // TODO: handle ret == 2 (abort) when we start aborting

                if (!err.empty()) {
                    SRV_ERR("%s off = %d, n_batch = %d, ret = %d\n", err.c_str(), off, n_batch, ret);

                    for (auto & slot : slots) {
                        if (slot.is_processing()) {
                            send_error(slot, err);
                            slot.release();

                            // note: it's complicated to keep track of how much of the current batch has been
                            //       processed before the error occurred, so we simply clear the entire context
                            slot.prompt_clear();
                        }
                    }

                    // stop, do not retry with smaller batch size
                    throw std::runtime_error(err);
                }
            }

            // [scheduler] nothing to halve: an error ret was thrown above; reaching here is ret == 1 with no
            // slot left pending in this view
            SRV_WRN("KV refused the view and no slot was pending in it, off = %d, n_batch = %d, ret = %d\n", off, n_batch, ret);

            return false; // retry the rest of the batch
        } else {
            // success, apply batch metrics
            metrics_post_decode(off, batch.view.size(), has_output);
        }

        // TODO: avoid restoring the draft context and re-evaluating the drafted tokens when not needed [TAG_SPEC_AVOID_DRAFT_REEVAL]
        //       for now, always re-evaluate for simplicity
        //       ref: https://github.com/ggml-org/llama.cpp/pull/22728#issuecomment-4400925384
        if (spec) {
            bool ok = true;
            queue_tasks.yield_to_queue([&]() {
                const int64_t t_p0 = ggml_time_us();
                ok = common_speculative_process(spec.get(), batch.view);
                if (spec_round_prof().on) {
                    llama_synchronize(ctx_dft);
                }
                spec_round_prof().cur_proc += ggml_time_us() - t_p0;
            });

            if (!ok) {
                // the TARGET decode has already succeeded - this is the success
                // branch, metrics_post_decode() ran just above. everything the
                // client asked for has been computed correctly. all that failed
                // is maintaining the draft's shadow of that state.
                //
                // speculation is an optimization: the target verifies every
                // drafted token before it is emitted, so a stale or empty draft
                // costs acceptance rate and nothing else.
                SRV_WRN("%s", "failed to process speculative batch - continuing without speculation for this batch\n");
            }
        }

        // the draft read its rows of this batch above; the checkpoints inside it read theirs before the next decode
        spec_round_lap(__LINE__);
        fill_snap_checkpoints(off, batch.view.size(), true);
        spec_round_lap(__LINE__);

        // handle `n_cmpl > 1` tasks - when the main prompt is processed, activate all child tasks too
        // [layer-yield] not inside a pause: a parent done with its prompt is the paused prefill
        for (auto & slot : slots) {
            if (yield_nested) {
                break;
            }
            // the end of the main prompt can be in a later sub-batch, its cells do not exist yet
            const bool is_decoded = slot.i_batch >= off && slot.i_batch < off + batch.view.size();

            if (slot.state == SLOT_STATE_DONE_PROMPT && slot.task->is_parent() && is_decoded) {
                std::vector<server_slot *> children;
                for (auto & other : slots) {
                    if (other.state == SLOT_STATE_WAIT_OTHER && slot.task->id == other.task->id_parent) {
                        children.push_back(&other);
                    }
                }

                // all children slots should already launched by launch_slots_with_parent_task()
                // copy state to the child slots
                for (auto & child : children) {
                    SLT_TRC(slot, " - copying state to child %d\n", child->id);

                    GGML_ASSERT(child->state == SLOT_STATE_WAIT_OTHER);
                    // children with their own prompt are started at the end of the shared prefix
                    GGML_ASSERT(slot.task->n_tokens_shared == 0);

                    slot.copy_state_to(*child);
                    child->state = SLOT_STATE_DONE_PROMPT;
                }
            }
        }

        return true;
    }

    void post_decode(int32_t n_batch_tokens, int32_t off) {
        if (expert_tap && ++n_expert_tap_decodes % params_base.expert_tap == 0) {
            expert_tap->log();
        }

        // for checking if a given batch index is inside the current sub-batch
        auto is_inside_view = [&](int32_t idx) {
            return idx >= off && idx < off + n_batch_tokens;
        };

        // TODO @ngxson : it's tricky to make sub-batch compatible with common_sampler_sample_and_accept_n,
        // so for now we will throw an error in this case: https://github.com/ggml-org/llama.cpp/issues/24840
        //
        // [spec] a group entirely outside this view is a LATER sub-batch's: the halving retry under pool
        // pressure cuts between groups (batch_cut_off_spec_groups), decodes [0, 9) and leaves slot 1's
        // [9, 18) for the next round, and this check answered that slot 500 (measured 2026-09-17 on GLM:
        // "speculative batch index 4 is not inside the current sub-batch [0, 4)"). Only a group that is
        // partly inside the view is the error the TODO is about
        iterate(slots, [&](server_slot & slot) {
            if (slot.spec_i_batch.empty()) {
                return;
            }
            bool any_in = is_inside_view(slot.i_batch);
            for (auto & i : slot.spec_i_batch) {
                any_in |= is_inside_view(i);
            }
            if (!any_in) {
                return;
            }
            for (auto & i : slot.spec_i_batch) {
                if (!is_inside_view(i)) {
                    throw std::runtime_error(string_format("speculative batch index %d is not inside the current sub-batch [%d, %d)", i, off, off + n_batch_tokens));
                }
            }
        });

        auto accept_special_token = [&](server_slot & slot, llama_token token) {
            return params_base.special ||
                slot.task->params.sampling.preserved_tokens.find(token) != slot.task->params.sampling.preserved_tokens.end();
        };

        iterate(slots, [&](server_slot & slot) {
            // [prompt-logprobs] the scored rows of this view, before the sampling below reads the last one
            if (!slot.lp_rows.empty() && slot.task && slot.lp_from >= 0) {
                const int32_t n_vocab = llama_vocab_n_tokens(vocab);
                auto it = slot.lp_rows.begin();
                while (it != slot.lp_rows.end()) {
                    const auto [i_b, i_row] = *it;
                    if (!is_inside_view(i_b)) {
                        ++it;
                        continue;
                    }
                    const llama_token next = slot.task->tokens[i_row + 1];
                    const float * logits = llama_get_logits_ith(slot.ctx_tgt, i_b - off);
                    const int32_t i_out  = i_row + 1 - slot.lp_from;
                    if (logits != nullptr && next != LLAMA_TOKEN_NULL && i_out >= 0 && i_out < (int32_t) slot.lp_entries.size()) {
                        slot.lp_entries[i_out] = server_prompt_logprob(slot.ctx_tgt, logits, n_vocab, next, slot.task->params.prompt_logprobs);
                    }
                    it = slot.lp_rows.erase(it);
                }
            }

            // optionally send prompt processing progress
            if (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_DONE_PROMPT) {
                if (slot.task->params.stream && slot.task->params.return_progress) {
                    send_partial_response(slot, {}, true);
                }
            }

            if (!is_inside_view(slot.i_batch)) {
                // the required token not in this sub-batch, skip
                return;
            }

            if (slot.state == SLOT_STATE_DONE_PROMPT) {
                if (slot.task->type == SERVER_TASK_TYPE_EMBEDDING) {
                    // prompt evaluated for embedding
                    send_embedding(slot, batch.view);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }

                if (slot.task->type == SERVER_TASK_TYPE_RERANK) {
                    send_rerank(slot, batch.view);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }

                if (slot.task->type == SERVER_TASK_TYPE_DECISION) {
                    send_decision(slot, batch.view, slot.i_batch - off);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }

                GGML_ASSERT(slot.task->need_sampling());

                // prompt evaluated for next-token prediction
                slot.state = SLOT_STATE_GENERATING;

                // [delta] max_tokens 0 is a prefill-only turn: the prompt is in the cache and nothing is sampled
                if (params_base.delta_turns && slot.n_predict_max == 0) {
                    slot.i_batch = -1;
                    slot.stats.update_prompt_last();
                    slot.print_timings();
                    send_final_response(slot);
                    if (prompt_cache && (prompt_cache->wt_tokens > 0 || prompt_cache->write_at_reply_end)) {
                        prompt_write_through_slot(slot, /*force*/ true, /*at_reply_end*/ true);
                    }
                    slot.release();
                    return;
                }

                if (slot.can_speculate()) {
                    common_speculative_begin(spec.get(), slot.seq_id, slot.prompt.tokens.get_text_tokens());
                    common_speculative_set_prediction(spec.get(), slot.seq_id, slot.task->params.prediction);
                }
            } else if (slot.state != SLOT_STATE_GENERATING) {
                return;
            }

            if (slot.can_speculate() && !slot.spec_draft.empty()) {
                return; // sample using speculative decoding
            }

            // shifted according to the current sub-batch
            const int tok_idx = slot.i_batch - off;

            llama_token id;
            {
                scoped_timer timer(t_sampl, n_sampl);
                id = common_sampler_sample(slot.smpl.get(), slot.ctx_tgt, tok_idx);
            }

            slot.i_batch = -1;

            common_sampler_accept(slot.smpl.get(), id, true);

            // here we have synchronized the llama_context (due to the sampling above), so we can do time measurement
            const int64_t t_now = ggml_time_us();

            slot.stats.n_gen += 1;

            if (slot.stats.n_gen == 1) {
                slot.stats.update_prompt_last();
                slot.t_print_last = t_now;
                slot.n_gen_last = 0;
                if (rt_trace) {
                    rt_trace_req(slot, "ft");
                }
            }

            slot.stats.update_gen_last();

            completion_token_output result;
            result.tok          = id;
            result.text_to_send = common_token_to_piece(slot.ctx_tgt, result.tok, accept_special_token(slot, result.tok));
            result.prob         = 1.0f; // TODO: set it here instead of doing inside populate_token_probs

            if (slot.task->params.sampling.n_probs > 0) {
                populate_token_probs(slot, result, slot.task->params.post_sampling_probs, params_base.special, tok_idx);
            }

            if (!process_token(result, slot)) {
                // release slot because of stop condition
                // the reply is done and the conversation's rows are final: with write-through on they go to disk
                // now, so a later eviction of this entry has nothing left to write. With it off that write is a
                // wear decision of its own (--cache-tier-write-at-reply-end): a turn that is followed by another one
                // would write the conversation twice for nothing
                // the response goes first: the staging reads only the seat's KV and the prompt, which nothing
                // changes before the release, so the client does not wait on a copy it does not need
                slot.print_timings();
                send_final_response(slot);

                if (prompt_cache && (prompt_cache->wt_tokens > 0 || prompt_cache->write_at_reply_end)) {
                    prompt_write_through_slot(slot, /*force*/ true, /*at_reply_end*/ true);
                }

                slot.release();

                return;
            }

            slot.print_timings_tg();

            // [preempt] P1 correctness harness, kept: suspends and IMMEDIATELY
            // resumes the same slot, exercising state capture with no scheduling
            // involved. A run with LLAMA_SERVER_PREEMPT_SELFTEST=N must produce
            // output identical to one without it (temp 0, fixed seed).
            {
                static const int selftest_every = []() {
                    const char * e = std::getenv("LLAMA_SERVER_PREEMPT_SELFTEST");
                    return e ? std::atoi(e) : 0;
                }();
                if (selftest_every > 0 &&
                    slot.state == SLOT_STATE_GENERATING &&
                    slot.stats.n_gen > 0 &&
                    slot.stats.n_gen % (uint64_t) selftest_every == 0) {
                    server_sequence * s = slot.seq;
                    if (slot.seat_release()) {
                        slot.seat_acquire(*s);
                    }
                }
            }

            slot_maybe_yield(slot);
        });

        // speculative decoding - main model sample and accept
        iterate(slots, [&](server_slot & slot) {
            if (slot.state != SLOT_STATE_GENERATING || !slot.can_speculate() ||
                    slot.spec_draft.empty() || slot.spec_i_batch.empty()) {
                return;
            }

            // save the original draft size
            const size_t n_draft = slot.spec_draft.size();

            // the depth this round offered, which is the base the next pick adds its rows to
            slot.cost_last_draft = (int) n_draft;

            GGML_ASSERT(n_draft > 0);

            // the recurrent snapshots are only guaranteed for batches of up to n_rs_seq + 1 tokens, so a longer draft uses its checkpoint
            const bool use_ckpt_tgt =
                ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && n_draft > llama_n_rs_seq(ctx_tgt));

            // batch indices of the draft tokens, used to get the token probabilities below
            slot.spec_i_batch_cur.swap(slot.spec_i_batch);
            slot.spec_i_batch.clear();
            auto & spec_i_batch = slot.spec_i_batch_cur;
            spec_round_lap(__LINE__);

            // verify and try to accept the draft
            {
                common_sampler_save(slot.smpl.get());

                GGML_ASSERT(spec_i_batch.size() == n_draft + 1);
                GGML_ASSERT(slot.spec_draft_q.empty() || (slot.spec_draft_q.size() == slot.spec_draft.size()));
                const auto & synth_probs = common_speculative_get_synth_probs(spec.get());

                // drafters that fill no distribution fall back here
                const bool use_rejection = slot.use_spec_rejection() && !slot.spec_draft_q.empty();

                auto & accepted = slot.spec_accepted;
                accepted.clear();
                if (!synth_probs.empty()) {
                    // synthetic acceptance replaces verification entirely, so it comes first
                    accepted = server_sample_and_accept_synth(
                            slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft,
                            synth_probs, slot.spec_synth_rng, slot.spec_is_replay);
                } else if (slot.spec_is_replay) {
                    accepted = server_accept_replay(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft);
                } else if (use_rejection) {
                    common_sampler_sample_and_accept_n_rejection_into(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft, slot.spec_draft_q, accepted);
                } else {
                    // the device picked every row already, so the verdict is a compare of ints. Rejection and a
                    // replay both need the target's distribution, which only the host path can hand them
                    if (slot.spec_device_round) {
                        enum common_sampler_backend_fallback fb = COMMON_SAMPLER_BACKEND_FALLBACK_NONE;

                        common_sampler_sample_and_accept_n_backend_into(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft, accepted, slot.spec_device_round_lazy, &fb);

                        // counted per round, not per token: the flag being on is not the same as it deciding anything
                        metrics.add_spec_round(!accepted.empty(), (int) fb);
                    }

                    if (accepted.empty()) {
                        common_sampler_sample_and_accept_n_into(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft, accepted);
                    }
                }

                GGML_ASSERT(accepted.size() >= 1);
                spec_round_lap(__LINE__);

                // [spec-ctrl] [spec-copy-wide] the round as drafted; a replay re-verifies an accepted prefix
                if (!slot.spec_is_replay) {
                    common_speculative_observe(spec.get(), slot.seq_id, (int32_t) n_draft, (int32_t) accepted.size() - 1);
                }

                const uint32_t n_rollback = slot.spec_draft.size() + 1 - accepted.size();

                // check for partial draft acceptance
                if (n_rollback > 0) {
                    if (use_ckpt_tgt) {
                        if (trace > 0) {
                            SLT_INF(slot, "accepted %2zu/%2zu draft tokens (restore checkpoint)\n", accepted.size() - 1, slot.spec_draft.size());
                        }

                        // partial acceptance is not supported by the context -> truncate the draft and restore the state
                        slot.spec_is_replay = true;
                        slot.spec_draft.swap(accepted);

                        const auto & ckpt = slot.spec_ckpt;

                        SLT_DBG(slot, "restoring speculative checkpoint (pos_min = %d, pos_max = %d, size = %zu)\n", ckpt.pos_min, ckpt.pos_max, ckpt.size());

                        GGML_ASSERT(ckpt.load_tgt(slot.ctx_tgt, slot.seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));

                        if (slot.ctx_dft) {
                            GGML_ASSERT(ckpt.load_dft(slot.ctx_dft, slot.seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                        }

                        slot.mem.seq_rm(slot.seq_id, ckpt.pos_max + 1, -1);

                        slot.prompt.tokens.keep_first(ckpt.n_tokens);
                        slot.wt_cut((int) ckpt.n_tokens, prompt_cache ? prompt_cache->group_tokens : 0);
                        common_sampler_restore(slot.smpl.get());

                        return;
                    }
                }

                if (trace > 0) {
                    SLT_INF(slot, "accepted %2zu/%2zu draft tokens\n", accepted.size() - 1, n_draft);
                }

                common_speculative_accept(spec.get(), slot.seq_id, accepted.size() - 1);
                spec_round_lap(__LINE__);

                slot.spec_draft.swap(accepted);
            }

            auto & ids = slot.spec_ids;
            ids.swap(slot.spec_draft);
            slot.spec_draft.clear();

            size_t n_accepted = ids.size() - 1;
            if (slot.spec_is_replay && n_accepted > 0) {
                n_accepted--;
            }
            slot.spec_is_replay = false;

            slot.stats.update_gen_last();

            // update how many tokens out of those tested were accepted
            slot.stats.n_draft_accepted += n_accepted;
            slot.stats.n_draft_verif_steps += 1;

            // [draft-heal] a seat whose draft KV no longer tracks the target rejects every batch, and it goes on
            // doing it for every task it takes afterwards. Measure acceptance over a window instead of a task, and
            // drop the draft when the window says the seat cannot speculate: the heal is what a successful
            // restore of a stale seat would have done by accident
            slot.draft_win_n   += (int) n_draft;
            slot.draft_win_acc += (int) n_accepted;

            // [spec-adapt] the same evidence per round, against LLAMA_SPEC_ADAPT's window
            if (common_spec_adapt_cfg::env().on() && slot.spec_serial.on_round(common_spec_adapt_cfg::env(), (int32_t) n_draft, (int32_t) n_accepted)) {
                SLT_INF(slot, "[spec-adapt] window under %.2f accepted, decoding serially for %d tokens (trip %llu)\n",
                        common_spec_adapt_cfg::env().thresh, common_spec_adapt_cfg::env().serial,
                        (unsigned long long) slot.spec_serial.n_trips);
            }

            if (slot.draft_win_n >= 64) {
                const int drafted = slot.draft_win_n;
                const int acc     = slot.draft_win_acc;

                static const bool heal = getenv("LLAMA_SERVER_DRAFT_HEAL") != nullptr;
                const bool low = acc * 20 < drafted;
                slot.draft_low_windows = low ? slot.draft_low_windows + 1 : 0;

                // without the heal a collapsed seat logs on its first low window and then once per 16, so a
                // sticky collapse stays visible across tasks without a line every second
                if (low && slot.ctx_dft != nullptr && slot.draft_after == 0 &&
                    (heal || (slot.draft_low_windows - 1) % 16 == 0)) {
                    llama_memory_t mem_dft = llama_get_memory(slot.ctx_dft);
                    const auto     ckpt    = slot.prompt.checkpoints.empty() ? -1
                        : (int) slot.prompt.checkpoints.back()->pos_max;

                    SLT_WRN(slot, "draft acceptance %.3f over the last %d drafted tokens (%d accepted), low window %d%s "
                            "(admit: %s, n_past %d, target pos %d..%d, draft pos %d..%d, checkpoint at %d)\n",
                            (double) acc / drafted, drafted, acc, slot.draft_low_windows,
                            heal ? " - dropping the seat's draft KV" : "",
                            slot.admit.empty() ? "unknown" : slot.admit.c_str(), slot.prompt.n_tokens(),
                            (int) llama_memory_seq_pos_min(llama_get_memory(slot.ctx_tgt), slot.seq_id),
                            (int) llama_memory_seq_pos_max(llama_get_memory(slot.ctx_tgt), slot.seq_id),
                            (int) llama_memory_seq_pos_min(mem_dft, slot.seq_id),
                            (int) llama_memory_seq_pos_max(mem_dft, slot.seq_id), ckpt);

                    if (heal) {
                        llama_memory_seq_rm(mem_dft, slot.seq_id, -1, -1);
                        slot.draft_after = 1;
                    }
                } else if (slot.draft_after == 1) {
                    // the window that starts where the draft was dropped is the re-warm itself: it says nothing about
                    // whether the heal worked, so the one after it is the report
                    slot.draft_after = 2;
                } else if (slot.draft_after == 2) {
                    SLT_INF(slot, "draft acceptance after the heal: %.3f over %d drafted tokens (%d accepted)\n",
                            (double) acc / drafted, drafted, acc);
                    slot.draft_after = 0;
                }

                // [spec-adaptive] same window, other question: has this sequence earned its full draft length?
                // The rungs stay at or above --spec-draft-n-min, under which a draft is dropped unverified
                if (params_base.speculative.draft.adaptive_n_max && spec) {
                    const int32_t full  = common_speculative_n_max(spec.get());
                    const int32_t floor = std::max<int32_t>(1, params_base.speculative.draft.n_min);
                    const double  rate  = (double) acc / (double) drafted;

                    int level = slot.spec_adapt_level;
                    if (rate < 0.25) {
                        level = std::min(level + 1, 2);
                    } else if (rate >= 0.50) {
                        level = std::max(level - 1, 0);
                    }

                    auto cap_at = [&](int lvl) {
                        const int cap = lvl == 0 ? full : (lvl == 1 ? std::max<int32_t>(2, full / 2) : 1);
                        return std::min<int32_t>(full, std::max(cap, floor));
                    };

                    const int prev = slot.spec_adapt_cap ? slot.spec_adapt_cap : full;
                    const int next = cap_at(level);
                    if (next != prev) {
                        SLT_INF(slot, "draft cap %d -> %d: acceptance %.3f over the last %d drafted tokens\n",
                                prev, next, rate, drafted);
                    }
                    slot.spec_adapt_level = level;
                    slot.spec_adapt_cap   = level == 0 ? 0 : next;
                }

                slot.draft_win_n   = 0;
                slot.draft_win_acc = 0;
            }

            auto & n_accepted_per_pos = slot.n_accepted_per_pos;
            if (n_accepted_per_pos.empty()) {
                n_accepted_per_pos.resize(common_speculative_n_max(spec.get()), 0);
            }
            for (size_t i = 0; i < n_accepted && i < n_accepted_per_pos.size(); ++i) {
                n_accepted_per_pos[i]++;
            }

            if (params_base.speculative.draft.group_depth) {
                const size_t n_pos = n_accepted_per_pos.size();
                slot.gd_att.resize(n_pos, 0.0f);
                slot.gd_acc.resize(n_pos, 0.0f);
                const size_t n_acc = std::min(n_accepted, n_draft);
                for (size_t i = 0; i < n_pos; ++i) {
                    slot.gd_att[i] = slot.gd_att[i] * 0.95f + (i < n_draft ? 1.0f : 0.0f);
                    slot.gd_acc[i] = slot.gd_acc[i] * 0.95f + (i < n_acc ? 1.0f : 0.0f);
                }
            }

            // [spec-depth] LLAMA_SPEC_DEPTH_STATS counts the offers too, for the per-position line at task end
            static const bool depth_stats = [] {
                const char * e = getenv("LLAMA_SPEC_DEPTH_STATS");
                return e != nullptr && atoi(e) != 0;
            }();
            if (params_base.speculative.draft.cost_depth_max > 0 || depth_stats) {
                if (slot.n_draft_pos_attempt.size() < n_accepted_per_pos.size()) {
                    slot.n_draft_pos_attempt.resize(n_accepted_per_pos.size(), 0);
                }
                for (size_t i = 0; i < n_draft && i < slot.n_draft_pos_attempt.size(); ++i) {
                    slot.n_draft_pos_attempt[i]++;
                }
            }

            // add accepted tokens to the prompt
            spec_round_lap(__LINE__);
            slot.prompt.tokens.keep_first(slot.prompt.n_tokens() - n_draft);
            slot.wt_cut(slot.prompt.n_tokens(), prompt_cache ? prompt_cache->group_tokens : 0);
            slot.prompt.tokens.insert(ids.data(), ids.size() - 1);

            slot.sampled = ids.back(); // last accepted token
            SLT_DBG(slot, "add accepted tokens: sampled=%d, ids.size=%zu, n_draft=%zu\n", slot.sampled, ids.size(), n_draft);

            spec_round_lap(__LINE__);

            for (size_t i = 0; i < ids.size(); ++i) {
                completion_token_output result;

                result.tok          = ids[i];
                result.text_to_send = common_token_to_piece(slot.ctx_tgt, result.tok, accept_special_token(slot, result.tok));
                result.prob         = 1.0f; // set later

                // post_sampling_probs is not supported with speculative decoding
                if (slot.task->params.sampling.n_probs > 0 && !slot.task->params.post_sampling_probs) {
                    populate_token_probs(slot, result, false, params_base.special, spec_i_batch[i]);
                }

                slot.stats.n_gen += 1;
                spec_round_lap(__LINE__);

                const bool more = process_token(result, slot);
                spec_round_lap(__LINE__);
                if (!more) {
                    // without a draft the stop token is not cached, so remove it and the accepted tokens after it
                    if (!use_ckpt_tgt && ctx_dft_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_FULL && i + 1 < ids.size()) {
                        slot.prompt.tokens.keep_first(slot.prompt.n_tokens() - (ids.size() - 1 - i));
                        slot.wt_cut(slot.prompt.n_tokens(), prompt_cache ? prompt_cache->group_tokens : 0);
                    }
                    slot.mem.seq_rm(slot.seq_id, slot.prompt.tokens.pos_next(), -1);

                    // the reply is done, the rows are final: through to disk before the seat lets go, on the same
                    // switch as above
                    slot.print_timings();
                    send_final_response(slot);

                    // after the response, as above
                    if (prompt_cache && (prompt_cache->wt_tokens > 0 || prompt_cache->write_at_reply_end)) {
                        prompt_write_through_slot(slot, /*force*/ true, /*at_reply_end*/ true);
                    }

                    slot.release();

                    return;
                }
            }

            slot.mem.seq_rm(slot.seq_id, slot.prompt.tokens.pos_next(), -1);

            slot.print_timings_tg();
            spec_round_lap(__LINE__);

            SLT_DBG(slot, "accepted %d/%d draft tokens, new n_tokens = %d\n", (int) n_accepted, (int) n_draft, slot.prompt.n_tokens());

            // [preempt] same tail as the non-speculative path above. This slot
            // returned early from that lambda (it had a draft), so the trigger
            // there never saw it - measured: 0 yields over a 1500-token
            // generation with draft-simple while a request waited the whole time.
            slot_maybe_yield(slot);
        });
    }

    // [preempt] P3: the real trigger, reached once per decode step by BOTH the
    // plain and the speculative accept paths. Yield ONLY while other work is
    // waiting - with an empty queue this costs nothing, which is the whole
    // point ("when agents count and slots number match we better not yield").
    // Never during prefill: suspend() enforces that.
    //
    // Threshold rather than `n_gen % quantum == 0`: a speculative step advances
    // n_gen by 1 + n_accepted (measured 9 per step with an 8-token draft), so a
    // modulo test only lands when the jump happens to hit a multiple. The
    // threshold is crossed by any jump and re-armed one quantum past wherever
    // n_gen actually is.
    void slot_maybe_yield(server_slot & slot) {
        // [hint] a background generation (a fold, a title, a probe) gives the seat up four times sooner than
        // an interactive one: nobody is reading it stream, and the person waiting behind it is. An unhinted
        // or interactive slot keeps the plain quantum, so a server nobody hints is unchanged
        uint64_t quantum = (uint64_t) params_base.slot_quantum;
        if (quantum > 0 && slot.task != nullptr && slot.task->lane >= 2) {
            quantum = std::max<uint64_t>(8, quantum / 4);
        }

        if (quantum == 0 || slot.state != SLOT_STATE_GENERATING || slot.stats.n_gen == 0) {
            return;
        }

        if (slot.next_yield_at == 0) {
            slot.next_yield_at = quantum;
        }

        if (slot.stats.n_gen < slot.next_yield_at) {
            return;
        }

        // re-arm whether or not we yield: the quantum is a check cadence, and
        // an empty queue at this check means the next look is a quantum away
        slot.next_yield_at = slot.stats.n_gen + quantum;

        // read BEFORE suspend(): it releases the slot, which pops a deferred
        // task into the main queue, so the count reads 0 afterwards.
        // [D15] only work that could take THIS seat counts: an inference task not pinned to another seat. A slot
        // action pinned here waits for the seat to go idle on its own, a parent needs more than one seat, and a
        // request pinned elsewhere gains nothing from this yield - each of those used to make every seat yield.
        const size_t n_waiting = queue_tasks.count_deferred_if([&](const server_task & t) {
            switch (t.type) {
                case SERVER_TASK_TYPE_COMPLETION:
                case SERVER_TASK_TYPE_INFILL:
                case SERVER_TASK_TYPE_EMBEDDING:
                case SERVER_TASK_TYPE_RERANK:
                    break;
                default:
                    return false;
            }
            if (t.is_parent()) {
                return false;
            }
            return t.id_slot == -1 || t.id_slot == slot.id;
        });
        if (n_waiting == 0) {
            return;
        }

        // the sequence stays where it is (resident, mid-flight); only the seat is given up
        server_sequence * s = slot.seq;
        if (slot.seat_release()) {
            SLT_INF(slot, "yielded the slot after %d tokens, %zu waiting\n",
                    s->n_decoded_at_suspend, n_waiting);
        }
    }

    // context size of a single slot, capped by --kv-unified-per-slot and by the training context of the model.
    // [pool] with an elastic pool the pool of the moment is no cap: it grows for the conversation
    int n_ctx_slot() const {
        int res = pool_elastic() ? llama_model_n_ctx_train(model_tgt) : llama_n_ctx_seq(ctx_tgt);

        if (params_base.kv_unified_per_slot > 0) {
            res = std::min(res, params_base.kv_unified_per_slot);
        }

        return std::min(res, llama_model_n_ctx_train(model_tgt));
    }

    server_response_reader get_response_reader() {
        return server_response_reader(queue_tasks, queue_results, HTTP_POLLING_SECONDS);
    }

    //
    // metrics helpers
    //

    // call before submitting a decode, so that the queued prompt stats can be timed
    void metrics_pre_decode() {
        t_decode_start = ggml_time_us();
    }

    // the batch is submitted, but its compute may not be done yet
    void metrics_queue_prompt(uint64_t n_tokens) {
        if (n_tokens == 0) {
            return;
        }
        if (n_prompt_queued == 0) {
            t_prompt_start = t_decode_start;
        }
        n_prompt_queued += n_tokens;
    }

    // call only after the context is synchronized, otherwise the time is meaningless
    void metrics_flush_prompt() {
        if (n_prompt_queued == 0) {
            return;
        }
        metrics.add_prompt(n_prompt_queued, ggml_time_us() - t_prompt_start);
        n_prompt_queued = 0;
    }

    // has_output is computed by the caller, which also already synchronized the context if it is set
    void metrics_post_decode(int32_t off, int32_t n_tokens, bool has_output) {
        metrics.n_decode++;
        for (const auto & slot : slots) {
            if (slot.is_processing()) {
                metrics.n_busy_slots++;
            }
        }
        for (const auto & s : seqs) {
            metrics.n_tokens_max = std::max(metrics.n_tokens_max, (uint64_t) seq_prompt(s).n_tokens());
        }

        // apply enqueued prompt tokens stats
        // note: a slot can be released before we get here, which clears its stats
        //       the tokens were still computed, counted in the global metrics, not in slot
        uint64_t n_prompt_tokens = 0;

        for (int i = off; i < off + n_tokens; ++i) {
            const auto & t = batch.tokens[i];

            if (!t.is_prompt) {
                continue; // generated tokens are handled after sampling
            }

            n_prompt_tokens++;

            auto * slot = get_slot_by_seq_id(t.seq_id);
            if (slot != nullptr && slot->stats.is_set()) {
                slot->stats.n_prompt_processed++;
            }
        }

        metrics_queue_prompt(n_prompt_tokens);

        if (has_output) {
            // the context is already synchronized, so the timings are correct
            metrics_flush_prompt();
        }

        // advance the prompt timing of the slots that had tokens in this batch
        // note: a second pass, it must run after the sync to reflect the compute
        const int64_t t_now = ggml_time_us();
        for (int i = off; i < off + n_tokens; ++i) {
            const auto & t = batch.tokens[i];
            auto * slot = get_slot_by_seq_id(t.seq_id);
            if (t.is_prompt && slot != nullptr && slot->stats.is_set()) {
                slot->stats.set_prompt_last(t_now);
            }
        }
    }

    // flush any queued prompt metrics if all slots are now idle
    void metrics_flush_idle() {
        if (n_prompt_queued == 0) {
            return;
        }

        llama_synchronize(ctx_tgt);
        metrics_flush_prompt();
    }

    // [metrics-live] add one window of an in-progress generation to the rate bucket.
    // print_timings_tg() calls this every ~3s while a slot is generating, so a long
    // reasoning block is reflected in the throughput gauge while it runs instead of
    // only after it finishes and the slot resets. The slot argument is unused; the
    // window (tokens, microseconds) is the whole point.
    void metrics_on_prediction_window(const server_slot & /* slot */, uint64_t n_delta, uint64_t t_delta_us) {
        metrics.predict_bucket.add(n_delta, n_delta, t_delta_us);
    }

    void metrics_on_prediction(const server_slot & slot) {
        const uint64_t t_us    = slot.stats.t_gen_us();
        const uint64_t n       = slot.stats.n_gen;
        const uint64_t n_steps = slot.stats.n_gen_steps();

        // cumulative counters: the whole generation, added once here
        metrics.predict.add(n, n_steps, t_us);

        // [tip] what the tip budget prices its MiB per token against
        if (prompt_cache) {
            prompt_cache->tokens_processed += n + (uint64_t) std::max<int64_t>(0, slot.stats.n_prompt_processed);
        }

        // [metrics-live] the rate bucket already received each periodic window from
        // print_timings_tg()/metrics_on_prediction_window(); add only the tail since
        // the last one so the bucket holds the generation exactly once, not once in
        // windows and again in full at reset
        const uint64_t n_tail = n - (uint64_t) slot.n_gen_last;
        const uint64_t t_tail = slot.stats.t_gen_last > slot.t_print_last
            ? (uint64_t) (slot.stats.t_gen_last - slot.t_print_last)
            : t_us;
        metrics.predict_bucket.add(n_tail, n_tail, t_tail);

        metrics.n_draft_tokens      += slot.stats.n_draft_tokens;
        metrics.n_draft_accepted    += slot.stats.n_draft_accepted;
        metrics.n_draft_verif_steps += slot.stats.n_draft_verif_steps;

        auto & dst = metrics.n_accepted_per_pos;
        const auto & src = slot.n_accepted_per_pos;

        if (dst.size() < src.size()) {
            dst.resize(src.size(), 0);
        }
        for (size_t i = 0; i < src.size(); i++) {
            dst[i] += src[i];
        }
    }
};

//
// server_context (public API)
//

server_context::server_context() : impl(new server_context_impl()) {}
server_context::~server_context() = default;

bool server_context::load_model(common_params & params) {
    return impl->load_model(params);
}

void server_context::start_loop() {
    auto & params = impl->params_base;
    // [sleep-pressure] with --sleep-on-ram-pressure the queue also gets the RAM-pressure test: an idle
    // server then only sleeps when the prompt cache is actually near --cache-ram, so a quiet single
    // conversation stays resident instead of being drained and reprefilled. Without it --sleep-idle-seconds
    // means what it says (the gate was unconditional for four days and no idle server ever slept: the
    // sleep tests were failing on it)
    std::function<bool()> ram_pressure;
    if (params.sleep_on_ram_pressure) {
        ram_pressure = [impl = impl.get()]() { return impl->prompt_cache ? impl->prompt_cache->under_ram_pressure() : false; };
    }
    // [state-buf-pool] a quiet server is exactly when the pool is at its fullest and nobody is asking for its
    // bytes, and the queue's wait does not run update_slots(): with an idle age asked for and something still
    // pooled, the wait's timeout ends the wait instead of only re-checking the sleep condition. No idle flag, or
    // an empty pool, and nothing changes for anyone
    std::function<bool()> pool_wake;
    if (params.state_buf_pool_idle_s > 0) {
        pool_wake = []() {
            size_t n_pooled = 0, pooled = 0;
            common_state_buf_pool_stats(n_pooled, pooled);
            return pooled > 0;
        };
    }
    // [pool-restore-wait] a deferred launch whose wait for pool cells has passed its bound must run its
    // prefill fallback on a quiet server too: the queue's wait does not run update_slots(), so the bound
    // ending has to end the wait
    std::function<bool()> restore_wait_wake = [impl = impl.get()]() {
        return impl->queue_tasks.restore_wait_expired(ggml_time_ms());
    };
    // [pool] a suspended generation whose resume backoff has come due is work nothing is asking the queue for: the
    // deferred attempt needs a wake of its own or the request waiting on it sleeps through it (resume_backoff_due)
    std::function<bool()> resume_backoff_wake = [impl = impl.get()]() {
        return impl->resume_backoff_due();
    };
    // [host-ram] a ceiling on what the pool maps is measured over the pool and not the cache, so the wake cannot
    // be tied to a task either: a quiet server is where the bytes sit and nothing is asking for them
    std::function<bool()> host_budget_wake;
    if (params.host_ram_budget_mib > 0) {
        host_budget_wake = [budget = (size_t) params.host_ram_budget_mib << 20]() {
            size_t n_live = 0, live = 0, n_pooled = 0, pooled = 0;
            common_state_buf_live_stats(n_live, live);
            common_state_buf_pool_stats(n_pooled, pooled);
            return live + pooled > budget;
        };
    }
    std::function<bool()> periodic_wake = [impl = impl.get(), restore_wait_wake, resume_backoff_wake]() {
        return restore_wait_wake() || resume_backoff_wake() || impl->pool_suspend_abandon_due();
    };
    if (pool_wake) {
        periodic_wake = [impl = impl.get(), pool_wake, restore_wait_wake, resume_backoff_wake]() {
            return pool_wake() || restore_wait_wake() || resume_backoff_wake() || impl->pool_suspend_abandon_due();
        };
    }
    if (host_budget_wake) {
        periodic_wake = [host_budget_wake, periodic_wake]() { return host_budget_wake() || periodic_wake(); };
    }
    // [ram-first] the same for the checkpointer
    if (params.cache_ram_first) {
        periodic_wake = [impl = impl.get(), periodic_wake]() { return impl->ram_first_due() || periodic_wake(); };
    }
    // [release] a record owed its pieces: a refused piece has no landing to wake the loop
    periodic_wake = [impl = impl.get(), periodic_wake]() { return impl->release_drain_due() || periodic_wake(); };
    // [tip] an idle seated conversation is due its tip record on a quiet server: nothing else runs the loop
    if (params.cache_tip_records) {
        periodic_wake = [impl = impl.get(), periodic_wake]() { return impl->tip_idle_due() || periodic_wake(); };
    }
    impl->queue_tasks.start_loop(params.sleep_idle_seconds * 1000, ram_pressure, periodic_wake);
}

void server_context::begin_shutdown() {
    impl->queue_tasks.begin_shutdown();
}

void server_context::terminate() {
    impl->queue_tasks.terminate();
    impl->queue_results.terminate();
}

void server_context::flush_prompt_cache() {
    if (!impl) {
        return;
    }

    impl->flush_prompt_cache();
}

llama_context * server_context::get_llama_context() const {
    return impl->ctx_tgt;
}

server_response_reader server_context::get_response_reader() {
    return impl->get_response_reader();
}

server_context_meta server_context::get_meta() const {
    auto bos_id = llama_vocab_bos(impl->vocab);
    auto eos_id = llama_vocab_eos(impl->vocab);
    auto bos_token_str = bos_id != LLAMA_TOKEN_NULL ? common_token_to_piece(impl->ctx_tgt, bos_id, true) : "";
    auto eos_token_str = eos_id != LLAMA_TOKEN_NULL ? common_token_to_piece(impl->ctx_tgt, eos_id, true) : "";

    const char * ftype_name = llama_ftype_name(llama_model_ftype(impl->model_tgt));

    std::vector<std::string> tts_voices;
    if (impl->mctx) {
        for (int32_t i = 0; i < mtmd_gen_audio_get_info(impl->mctx).n_voices; i++) {
            tts_voices.push_back(mtmd_gen_audio_voice_name(impl->mctx, i));
        }
    }

    return server_context_meta {
        /* build_info              */ std::string(llama_build_info()),
        /* model_name              */ impl->model_name,
        /* model_aliases           */ impl->model_aliases,
        /* model_tags              */ impl->model_tags,
        /* model_path              */ impl->params_base.model.path,
        /* model_output_modalities */ server_model_output_modalities(impl->model_tgt, impl->has_cap_chat(), impl->has_cap_tts()),
        /* has_mtmd                */ impl->mctx != nullptr,
        /* has_inp_image           */ impl->chat_params.allow_image,
        /* has_inp_audio           */ impl->chat_params.allow_audio,
        /* has_inp_video           */ impl->chat_params.allow_video,
        /* has_cap_chat            */ impl->has_cap_chat(),
        /* has_cap_tts             */ impl->has_cap_tts(),
        /* has_audio_stream        */ impl->mtmd_cap.audio_stream,
        /* tts_voices              */ std::move(tts_voices),
        /* json_ui_settings        */ impl->json_ui_settings,
        /* slot_n_ctx              */ impl->n_ctx_slot(),
        /* n_ubatch                */ (int) llama_n_ubatch(impl->ctx_tgt),
        /* pooling_type            */ llama_pooling_type(impl->ctx_tgt),

        /* chat_params             */ impl->chat_params,
        /* chat_template_caps      */ common_chat_templates_get_caps(impl->chat_params.tmpls.get()),

        /* bos_token_str           */ bos_token_str,
        /* eos_token_str           */ eos_token_str,
        /* fim_pre_token           */ llama_vocab_fim_pre(impl->vocab),
        /* fim_sub_token           */ llama_vocab_fim_suf(impl->vocab),
        /* fim_mid_token           */ llama_vocab_fim_mid(impl->vocab),
        /* fim_pad_token           */ llama_vocab_fim_pad(impl->vocab),
        /* fim_rep_token           */ llama_vocab_fim_rep(impl->vocab),
        /* fim_sep_token           */ llama_vocab_fim_sep(impl->vocab),

        /* logit_bias_eog          */ impl->params_base.sampling.logit_bias_eog,

        /* model_vocab_type        */ llama_vocab_type(impl->vocab),
        /* model_vocab_n_tokens    */ llama_vocab_n_tokens(impl->vocab),
        /* model_n_ctx_train       */ llama_model_n_ctx_train(impl->model_tgt),
        /* model_n_embd_inp        */ llama_model_n_embd(impl->model_tgt),
        /* model_n_params          */ llama_model_n_params(impl->model_tgt),
        /* model_size              */ llama_model_size(impl->model_tgt),
        /* model_ftype             */ ftype_name,
    };
}

// the queue tells a sliced restore's task by this bit of its key (task_holds_seat in server-queue.cpp)
static_assert(server_prompt_cache::install_key_bit == (1ull << 63), "server_queue reads the install bit as bit 63");

// [queue-pos] LLAMA_SERVER_QUEUE_FEEDBACK=0 turns the early headers and the queue comments off
static bool queue_feedback_on() {
    static const bool v = [] {
        const char * e = std::getenv("LLAMA_SERVER_QUEUE_FEEDBACK");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return v;
}

static int http_gate_waiting() {
    int n_in = 0, n_wait = 0;
    size_t b_in = 0, b_wait = 0;
    server_http_admit_stats(n_in, b_in, n_wait, b_wait);
    return n_wait;
}

// [queue-pos] an SSE comment appended to the stream's reused buffer: no data line, so OpenAI clients skip it
static void sse_comment(std::string & out, const char * fmt, ...) {
    char buf[128];
    va_list ap;
    va_start(ap, fmt);
    const int n = vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    if (n > 0) {
        out.append(buf, std::min<size_t>((size_t) n, sizeof(buf) - 1));
    }
}

// [queue-pos] what a streaming request that waits for a seat has told its client
struct server_queue_feed {
    std::shared_ptr<server_task_watch> watch;
    bool    active    = false;   // headers went out before any result: comments until the seat
    int     pos       = 0;       // the last position and depth sent
    int     depth     = 0;
    int64_t done      = -1;      // the last restore progress sent
    int64_t t_sent_ms = 0;
};

// generator-like API for HTTP response generation
// may have bypass_sleep = true if the task does not use ctx_server
struct server_res_generator : server_res_spipe {
    server_response_reader rd;
    server_queue * queue_awake = nullptr; // set while this response keeps the server awake
    server_queue_feed qf;
    server_res_generator(server_queue & queue_tasks, server_response & queue_results, int sleep_idle_seconds, bool bypass_sleep = false)
            : rd(queue_tasks, queue_results, HTTP_POLLING_SECONDS) {
        // fast path in case sleeping is disabled
        bypass_sleep |= sleep_idle_seconds < 0;
        if (!bypass_sleep) {
            queue_tasks.wait_until_no_sleep();
            queue_awake = &queue_tasks;
        }
    }
    ~server_res_generator() {
        if (queue_awake) {
            queue_awake->release_inflight();
        }
    }
    void ok(const json & response_data) {
        status = 200;
        data = safe_json_to_str(response_data);
    }
    void error(const json & error_data) {
        status = json_value(error_data, "code", 500);
        data = safe_json_to_str({{ "error", error_data }});
    }
};

void server_context::set_state_callback(server_state_callback_t callback) {
    impl->callback_state = std::move(callback);
}

void server_context::set_video_decoder(const mtmd_helper_video_decoder * decoder) {
    impl->init_opt.video_params.decoder = decoder;
}

//
// server_routes
//

std::unique_ptr<server_res_generator> server_routes::handle_completions_impl(
            const server_http_req & req,
            server_task_type type,
            const json & data,
            const std::vector<raw_buffer> & files,
            task_response_type res_type,
            const common_chat_session & chat_session,
            server_tokens * pretokenized,
            const common_chat_msg_spans * spans,
            server_delta_req * delta) {
    GGML_ASSERT(type == SERVER_TASK_TYPE_COMPLETION || type == SERVER_TASK_TYPE_INFILL);

    auto res = create_response();
    auto completion_id = delta != nullptr && !delta->cmpl_id.empty() ? delta->cmpl_id : gen_chatcmplid();
    if (delta != nullptr) {
        for (const auto & [k, v] : delta->headers) {
            res->headers[k] = v;
        }
    }
    // [delta] delta_state goes on the chunk that carries finish_reason, with what the prompt reused
    std::shared_ptr<json> delta_state = delta != nullptr ? delta->state : nullptr;
    auto delta_final = delta != nullptr ? delta->on_final : std::make_shared<std::function<void()>>();
    auto attach_delta_state = [delta_state, delta_final](json & out, const server_task_result * r) {
        const auto * fin = dynamic_cast<const server_task_result_cmpl_final *>(r);
        if (delta_state == nullptr || fin == nullptr) {
            return;
        }
        if (*delta_final) {
            (*delta_final)();
            *delta_final = nullptr;
        }
        json st = *delta_state;
        st["prefilled"] = fin->n_prompt_tokens - fin->n_prompt_tokens_cache;
        st["reused"]    = fin->n_prompt_tokens_cache;
        if (out.is_array()) {
            for (auto & chunk : out) {
                if (!chunk.is_object() || !chunk.contains("choices") || !chunk.at("choices").is_array()) {
                    continue;
                }
                for (const auto & c : chunk.at("choices")) {
                    if (c.contains("finish_reason") && !c.at("finish_reason").is_null()) {
                        chunk["delta_state"] = st;
                        break;
                    }
                }
            }
        } else if (out.is_object()) {
            out["delta_state"] = st;
        }
    };
    auto & rd = res->rd;
    auto & params = this->params;

    res->set_req(&req); // will also set spipe if needed

    if (!ctx_server.has_cap_chat()) {
        res->error(format_error_response("this server does not support chat/completions", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    int32_t sse_ping_interval = params.sse_ping_interval;

    const bool stream = json_value(data, "stream", false);
    if (stream && queue_feedback_on()) {
        res->qf.watch = std::make_shared<server_task_watch>();
    }

    try {
        std::vector<server_task> tasks;

        const auto & prompt = data.at("prompt");
        // TODO: this log can become very long, put it behind a flag or think about a more compact format
        //SRV_DBG("Prompt: %s\n", prompt.is_string() ? prompt.get<std::string>().c_str() : prompt.dump(2).c_str());

        if (!params.path_prompts_log_dir.empty()) {
            const auto file_path = std::filesystem::path(params.path_prompts_log_dir) / string_format("%012" PRId64 ".txt", ggml_time_ms());
            std::ofstream f(file_path);
            if (f) {
                f << (prompt.is_string() ? prompt.get<std::string>().c_str() : prompt.dump(2).c_str());
            } else {
                SRV_ERR("failed to create %s\n", file_path.string().c_str());
            }
        }

        // process prompt
        std::vector<server_tokens> inputs;

        // [respell] a prompt given as token ids says which tokens to run, so it is never respelled: the client chose
        // the spelling, and re-tokenizing the text of it is not what it asked for
        const bool prompt_ids = [](const json & p) {
            std::function<bool(const json &)> has_number = [&](const json & v) {
                if (v.is_number()) {
                    return true;
                }
                if (v.is_array()) {
                    for (const auto & e : v) {
                        if (has_number(e)) {
                            return true;
                        }
                    }
                }
                return false;
            };
            return has_number(p);
        }(prompt);

        if (pretokenized != nullptr) {
            // [ingest] [delta] tokens made from the conversation's previous prompt and the tokenized tail
            inputs.push_back(std::move(*pretokenized));
        } else if (chat_session.has_template()) {
            // OAI compatible chat path, the session holds the rendered prompt split into template and user input parts
            inputs.push_back(tokenize_chat_prompt(ctx_server.vocab, ctx_server.mctx, chat_session, files, params.chat_input_special, ctx_server.init_opt));
        } else if (res_type != TASK_RESPONSE_TYPE_NONE && ctx_server.mctx != nullptr) {
            // OAI compatible path with MTMD and a raw prompt string. TODO It can be moved to the path below.
            inputs.push_back(process_mtmd_prompt(ctx_server.mctx, prompt.get<std::string>(), files, ctx_server.init_opt));
        } else {
            // Everything else, including multimodal completions.
            inputs = tokenize_input_prompts(ctx_server.vocab, ctx_server.mctx, prompt, true, true, ctx_server.init_opt);
        }

        // [shard] --cache-tier-peer-fallback: a conversation this box took over when its owner did not take a forward.
        // The router reads the header and routes the next turn here
        if (!inputs.empty()) {
            std::string was;
            const std::string now = ctx_server.cache_owner_now(inputs[0], was);
            if (!now.empty()) {
                res->headers["X-Cache-Owner-Now"] = now;
                res->headers["X-Cache-Owner-Was"] = was;
            }
        }

        // tasks.reserve(inputs.size()); // TODO: this is inaccurate due to child tasks

        for (size_t i = 0; i < inputs.size(); i++) {
            // the cross attention reads the output of one encode, a long audio gives one media chunk per segment
            // TODO: one task per media chunk, then join the transcripts
            if (ctx_server.is_enc_dec && inputs[i].n_media() > 1) {
                throw std::invalid_argument("this encoder-decoder model takes a single media chunk, the audio may be too long");
            }

            server_task task = server_task(type);

            task.id = rd.get_new_id();

            task.tokens = std::move(inputs[i]);
            task.prompt_ids = prompt_ids;
            task.params = server_schema::eval_llama_cmpl_schema(
                    ctx_server.vocab,
                    params,
                    meta->logit_bias_eog,
                    data);

            task.apply_chat_session(chat_session);
            if (spans != nullptr) {
                task.params.message_spans = *spans;
            }
            task.tokens.set_salt(task.params.cache_salt);

            task.id_slot = json_value(data, "id_slot", -1);
            read_hint(data, task);
            read_priority(req.headers, data, task);
            task.t_arrive_us = ggml_time_us();
            for (const auto & h : req.headers) {
                std::string k = h.first;
                std::transform(k.begin(), k.end(), k.begin(), [](unsigned char c) { return (char) std::tolower(c); });
                if (k == "x-session-id") {
                    task.trace_key = server_rt_trace::session_key(h.second);
                }
                if (k == "x-cache-owner") {
                    task.cache_owner = h.second;
                }
                if (k == "x-cache-takeover" && (h.second == "1" || h.second == "true")) {
                    task.cache_takeover = true;
                }
            }
            sse_ping_interval = task.params.sse_ping_interval;
            task.watch = res->qf.watch;

            // OAI-compat
            task.params.res_type          = res_type;
            task.params.oaicompat_cmpl_id = completion_id;
            task.params.oaicompat_model   = meta->model_name;

            // prepare child tasks
            if (task.params.n_cmpl > 1) {
                int n_children = task.params.n_cmpl - 1;
                for (int j = 0; j < n_children; j++) {
                    task.add_child(task.id, rd.get_new_id());
                }
            }

            tasks.push_back(std::move(task));
        }

        rd.post_tasks(std::move(tasks), chat_session);
        if (delta != nullptr && delta->after_post) {
            try {
                delta->after_post();
            } catch (const std::exception & e) {
                SRV_WRN("[delta] the record for %s failed: %s\n", completion_id.c_str(), e.what());
            }
        }
    } catch (const std::exception & e) {
        res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    if (!stream) {
        // non-stream, wait for the results
        auto all_results = rd.wait_for_all(req.should_stop);
        if (all_results.is_terminated) {
            return res; // connection is closed
        } else if (all_results.error) {
            res->error(all_results.error->to_json());
            return res;
        } else {
            json arr = json::array();
            for (auto & res : all_results.results) {
                GGML_ASSERT(dynamic_cast<server_task_result_cmpl_final*>(res.get()) != nullptr);
                arr.push_back(res->to_json());
                attach_delta_state(arr.back(), res.get());
            }
            GGML_ASSERT(!arr.empty() && "empty results");
            if (arr.size() == 1) {
                // if single request, return single object instead of array
                res->ok(arr[0]);
            } else if (res_type == TASK_RESPONSE_TYPE_OAI_CHAT || res_type == TASK_RESPONSE_TYPE_OAI_CMPL) {
                // if multiple results in OAI format, we need to re-format them
                json & usage   = arr[0]["usage"];
                json & choices = arr[0]["choices"];
                for (size_t i = 1; i < arr.size(); i++) {
                    choices.push_back(std::move(arr[i]["choices"][0]));
                }

                // OAI counts generated tokens across all choices
                int64_t n_completion_tokens = 0;
                for (auto & item : arr) {
                    n_completion_tokens += item["usage"]["completion_tokens"].get<int64_t>();
                }
                usage["completion_tokens"] = n_completion_tokens;
                usage["total_tokens"]      = usage["prompt_tokens"].get<int64_t>() + n_completion_tokens;

                res->ok(arr[0]);
            } else {
                // multi-results, non-OAI compat
                res->ok(arr);
            }
        }
    } else {
        // in streaming mode, the first error must be treated as non-stream response
        // this is to match the OAI API behavior
        // ref: https://github.com/ggml-org/llama.cpp/pull/16486#discussion_r2419657309
        // [queue-pos] unless the request is waiting for a seat: then the headers go out now, with its place in the
        // queue, and an error that comes later is an SSE error event like any error mid-stream
        server_queue_feed & qf = res->qf;
        server_task_result_ptr first_result;
        if (qf.watch) {
            first_result = rd.next([&]() {
                if (req.should_stop()) {
                    return true;
                }
                int pos = 0, depth = 0;
                rd.queue_tasks.queue_position(rd.id_tasks, pos, depth);
                // a sliced restore holds its seat and is not in line (position 0), but its client waits all the same
                if (pos > 0 || qf.watch->phase.load(std::memory_order_acquire) == SERVER_TASK_PHASE_RESTORING) {
                    qf.active = true;
                    qf.pos    = pos;
                    qf.depth  = depth + http_gate_waiting();
                    return true;
                }
                return false;
            }, 100);
        } else {
            first_result = rd.next(req.should_stop);
        }
        if (first_result == nullptr && qf.active && !req.should_stop()) {
            res->status       = 200;
            res->content_type = "text/event-stream";
            res->headers["X-Llama-Queue-Position"] = std::to_string(qf.pos);
            res->headers["X-Llama-Queue-Depth"]    = std::to_string(qf.depth);
            res->data.clear();
            if (qf.pos > 0) {
                sse_comment(res->data, ": queued %d/%d\n\n", qf.pos, qf.depth);
            }
            if (qf.watch->phase.load(std::memory_order_acquire) == SERVER_TASK_PHASE_RESTORING) {
                qf.done = qf.watch->done.load(std::memory_order_relaxed);
                sse_comment(res->data, ": restoring %s %lld/%lld tokens\n\n",
                            server_task_watch::tier_name(qf.watch->tier.load(std::memory_order_relaxed)),
                            (long long) qf.done, (long long) qf.watch->total.load(std::memory_order_relaxed));
            }
            qf.t_sent_ms = ggml_time_ms();
            SRV_DBG("[queue-pos] tasks queued at %d/%d: headers sent before the seat\n", qf.pos, qf.depth);
        } else if (first_result == nullptr) {
            GGML_ASSERT(req.should_stop());
            return res; // connection is closed
        }

        if (first_result != nullptr && first_result->is_error()) {
            res->error(first_result->to_json());
            return res;
        }

        if (first_result != nullptr) {
            GGML_ASSERT(
                dynamic_cast<server_task_result_cmpl_partial*>(first_result.get()) != nullptr ||
                dynamic_cast<server_task_result_cmpl_final*>  (first_result.get()) != nullptr
            );

            // next responses are streamed
            // to be sent immediately
            json first_result_json = first_result->to_json();
            attach_delta_state(first_result_json, first_result.get());
            if (first_result_json == nullptr) {
                res->data = ""; // simply send HTTP headers and status code
            } else if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
                res->data = format_anthropic_sse(first_result_json);
            } else if (res_type == TASK_RESPONSE_TYPE_OAI_RESP) {
                res->data = format_oai_resp_sse(first_result_json);
            } else {
                res->data = format_oai_sse(first_result_json);
            }
            res->status = 200;
            res->content_type = "text/event-stream";
        }
        res->set_next([res_this = res.get(), res_type, sse_ping_interval, attach_delta_state, delta_state](std::string & output) -> bool {
            static auto format_error = [](task_response_type res_type, const json & res_json) {
                if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
                    return format_anthropic_sse({
                        {"event", "error"},
                        {"data", res_json},
                    });
                } else {
                    return format_oai_sse(json {{ "error", res_json }});
                }
            };

            auto effective_should_stop = [&res_this]() {
                return res_this->should_stop();
            };

            try {
                if (effective_should_stop()) {
                    SRV_DBG("%s", "stopping streaming due to should_stop condition\n");
                    return false; // should_stop condition met
                }

                if (!res_this->data.empty()) {
                    // flush the first chunk
                    output = std::move(res_this->data);
                    res_this->data.clear();
                    return true;
                }

                server_response_reader & rd = res_this->rd;

                // [queue-pos] waiting for a seat: one short receive, then whatever changed as a comment
                server_task_result_ptr queued_result;
                server_queue_feed & qf = res_this->qf;
                if (qf.active) {
                    queued_result = rd.next([]() { return true; }, 250);
                    if (queued_result == nullptr) {
                        if (effective_should_stop()) {
                            return false;
                        }
                        const int64_t now   = ggml_time_ms();
                        const bool    due   = now - qf.t_sent_ms >= 5000;
                        const int     phase = qf.watch->phase.load(std::memory_order_acquire);
                        if (phase == SERVER_TASK_PHASE_SEATED) {
                            qf.active = false;
                            output += ": seated\n\n";
                            return true;
                        }
                        int pos = 0, depth = 0;
                        rd.queue_tasks.queue_position(rd.id_tasks, pos, depth);
                        depth += http_gate_waiting();
                        const bool restoring = phase == SERVER_TASK_PHASE_RESTORING;
                        if (pos > 0 && (pos != qf.pos || depth != qf.depth)) {
                            qf.pos   = pos;
                            qf.depth = depth;
                            sse_comment(output, ": queued %d/%d\n\n", pos, depth);
                        }
                        if (restoring) {
                            const int64_t done = qf.watch->done.load(std::memory_order_relaxed);
                            if (done != qf.done || (due && output.empty())) {
                                qf.done = done;
                                sse_comment(output, ": restoring %s %lld/%lld tokens\n\n",
                                            server_task_watch::tier_name(qf.watch->tier.load(std::memory_order_relaxed)),
                                            (long long) done,
                                            (long long) qf.watch->total.load(std::memory_order_relaxed));
                            }
                        }
                        if (due && output.empty() && qf.pos > 0) {
                            sse_comment(output, ": queued %d/%d\n\n", qf.pos, qf.depth);
                        }
                        if (!output.empty()) {
                            qf.t_sent_ms = now;
                        }
                        return true;
                    }
                    qf.active = false;
                    if (!queued_result->is_error()) {
                        output += ": seated\n\n";
                    }
                }

                // check if there is more data
                if (!queued_result && !rd.has_next()) {
                    switch (res_type) {
                        case TASK_RESPONSE_TYPE_NONE:
                        case TASK_RESPONSE_TYPE_OAI_RESP:
                        case TASK_RESPONSE_TYPE_ANTHROPIC:
                            output = "";
                            break;

                        default:
                            output = "data: [DONE]\n\n";
                            break;
                    }
                    SRV_DBG("%s", "all results received, terminating stream\n");
                    return false; // no more data, terminate
                }

                // receive subsequent results
                // one captured pointer, so the std::function next() takes holds the lambda inline instead of on the heap
                struct wait_state {
                    bool    timeout;
                    int64_t start_time;
                    int     ping_s;
                    decltype(effective_should_stop) * should_stop;
                } ws { false, ggml_time_ms(), sse_ping_interval, &effective_should_stop };
                auto result = queued_result ? std::move(queued_result) : rd.next([&ws]() {
                    if ((*ws.should_stop)()) {
                        return true; // should_stop condition met
                    } else if (ws.ping_s > 0 && ggml_time_ms() - ws.start_time > (int64_t)ws.ping_s * 1000) {
                        ws.timeout = true;
                        return true; // timeout
                    }
                    return false;
                });

                if (ws.timeout) {
                    // some clients may time out (e.g. undici) will time out if no data is received for a while, so we need to send a ping to keep the connection alive
                    SRV_DBG("%s", "sending SSE ping\n");
                    output = ":\n\n";
                    return true;
                }

                if (result == nullptr) {
                    SRV_DBG("%s", "stopping streaming due to should_stop condition\n");
                    GGML_ASSERT(effective_should_stop());
                    return false; // should_stop condition met
                }

                // send the results
                if (result->is_error()) {
                    json res_json = result->to_json();
                    output += format_error(res_type, res_json);
                    SRV_DBG("%s", "error received during streaming, terminating stream\n");
                    return false; // terminate on error
                } else {
                    GGML_ASSERT(
                        dynamic_cast<server_task_result_cmpl_partial*>(result.get()) != nullptr
                        || dynamic_cast<server_task_result_cmpl_final*>(result.get()) != nullptr
                    );
                    // [sse] the chat stream is written straight into the stream's buffer, no JSON per token.
                    // A final result that carries delta_state takes the JSON path, which attaches it
                    const bool with_delta_state = delta_state != nullptr &&
                        dynamic_cast<server_task_result_cmpl_final *>(result.get()) != nullptr;
                    if (res_type == TASK_RESPONSE_TYPE_OAI_CHAT && !with_delta_state && output.empty() &&
                        result->write_sse_oaicompat_chat(output)) {
                        return true;
                    }
                    json res_json = result->to_json();
                    attach_delta_state(res_json, result.get());
                    if (res_json == nullptr) {
                        // nothing to send, as for a first result before the headers ([queue-pos]: it came after them)
                        return true;
                    }
                    if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
                        output += format_anthropic_sse(res_json);
                    } else if (res_type == TASK_RESPONSE_TYPE_OAI_RESP) {
                        output += format_oai_resp_sse(res_json);
                    } else {
                        output += format_oai_sse(res_json);
                    }
                }

                // has next data, continue
                return true;

            } catch (const std::exception & e) {
                json error_json = format_error_response(e.what(), ERROR_TYPE_SERVER);
                output += format_error(res_type, error_json);

                // terminate on exception
                return false;
            }
        });
    }

    return res;
}

std::unique_ptr<server_res_generator> server_routes::create_response(bool bypass_sleep) {
    return std::make_unique<server_res_generator>(queue_tasks, queue_results, params.sleep_idle_seconds, bypass_sleep);
}

server_routes::server_routes(const common_params & params, server_context & ctx_server)
        : params(params),
          ctx_server(*ctx_server.impl),
          queue_tasks(ctx_server.impl->queue_tasks),
          queue_results(ctx_server.impl->queue_results) {
    delta_store = std::make_unique<server_delta_store>((size_t) std::max(1, params.delta_turns_mib) << 20);
    init_routes();
    server_http_set_queue_waiting([this]() { return queue_tasks.n_waiting(); });

    // note: this must be registered before load_model()
    //       so that on sleep phase, the callback is called before ctx is destroyed
    queue_tasks.on_sleeping_state([this](bool is_sleeping) {
        update_cached_responses(is_sleeping);
    });
}

static json get_res_model_info(const server_context_meta & meta) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    return {
        {"id",       meta.model_name},
        {"aliases",  meta.model_aliases},
        {"tags",     meta.model_tags},
        {"object",   "model"},
        {"architecture", server_model_architecture_json(
            meta.has_inp_image,
            meta.has_inp_audio,
            meta.has_inp_video,
            meta.model_output_modalities)},
        {"created",  std::time(0)},
        {"owned_by", "llamacpp"},
        {"meta",     {
            {"vocab_type",  meta.model_vocab_type},
            {"n_vocab",     meta.model_vocab_n_tokens},
            {"n_ctx",       meta.slot_n_ctx},
            {"n_ctx_train", meta.model_n_ctx_train},
            {"n_embd",      meta.model_n_embd_inp},
            {"n_params",    meta.model_n_params},
            {"size",        meta.model_size},
            {"ftype",       meta.model_ftype},
        }},
    };
}

static json get_res_models(const server_context_meta & meta) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    return json{
        {"models", json::array({
            {
                {"name",  meta.model_name},
                {"model", meta.model_name},
                {"modified_at", ""},
                {"size", ""},
                {"digest", ""}, // dummy value, llama.cpp does not support managing model file's hash
                {"type", "model"},
                {"description", ""},
                {"tags", json::array({""})},
                {"capabilities", meta.has_mtmd ? json::array({"completion","multimodal"}) : json::array({"completion"})},
                {"parameters", ""},
                {"details", {
                    {"parent_model", ""},
                    {"format", "gguf"},
                    {"family", ""},
                    {"families", json::array({""})},
                    {"parameter_size", ""},
                    {"quantization_level", ""}
                }}
            }
        })},
        {"object", "list"},
        {"data", json::array({
            get_res_model_info(meta),
        })}
    };
}

static json get_res_props(const server_context_meta & meta, const common_params & params, bool is_sleeping) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    task_params tparams;
    tparams.sampling = params.sampling;
    json default_generation_settings_for_props = json {
        { "params", tparams.to_json(true) },
        { "n_ctx",  meta.slot_n_ctx },
    };

    std::string tmpl_default = common_chat_templates_source(meta.chat_params.tmpls.get(), "");
    std::string tmpl_tools   = common_chat_templates_source(meta.chat_params.tmpls.get(), "tool_use");

    json props = {
        { "default_generation_settings", default_generation_settings_for_props },
        { "total_slots",                 params.n_parallel },
        // seats are added on demand up to --parallel-max, so total_slots alone under-reports capacity
        { "parallel_max",                params.n_parallel_max > 0 ? std::max(params.n_parallel_max, params.n_parallel) : params.n_parallel },
        { "model_alias",                 meta.model_name },
        { "model_ftype",                 meta.model_ftype },
        { "model_path",                  meta.model_path },
        { "modalities",                  json {
            {"vision", meta.has_inp_image},
            {"video",  meta.has_inp_video},
            {"audio",  meta.has_inp_audio},
        } },
        { "media_marker",                get_media_marker() },
        { "endpoint_slots",              params.endpoint_slots },
        { "endpoint_props",              params.endpoint_props },
        { "endpoint_metrics",            params.endpoint_metrics },
        { "ui",                          params.ui },
        { "ui_settings",                 meta.json_ui_settings },
        { "chat_template",               tmpl_default },
        { "chat_template_caps",          meta.chat_template_caps },
        { "bos_token",                   meta.bos_token_str },
        { "eos_token",                   meta.eos_token_str },
        { "build_info",                  meta.build_info },
        { "is_sleeping",                 is_sleeping },
        { "cors_proxy_enabled",          params.ui_mcp_proxy },
        { "delta_turns",                 { { "enabled", params.delta_turns } } },
    };

    if (!params.server_connect_code.empty()) {
        props["connect_code"] = params.server_connect_code;
    }
    if (!meta.tts_voices.empty()) {
        props["voices"] = meta.tts_voices;
    }
    if (params.use_jinja) {
        if (!tmpl_tools.empty()) {
            props["chat_template_tool_use"] = tmpl_tools;
        }
    }

    return props;
}

json server_routes::get_model_info() const {
    return get_res_model_info(*meta);
}

// body of /tts and /v1/audio/speech; multipart form fields arrive as strings, the numeric and boolean params get their types back
static json parse_tts_body(const server_http_req & req) {
    json body = json::parse(req.body);
    for (const char * k : { "top_k", "n_predict", "max_tokens", "seed", "flow_steps" }) {
        if (body.contains(k) && body[k].is_string()) {
            body[k] = std::stoll(body[k].get<std::string>());
        }
    }
    for (const char * k : { "top_p", "temperature", "repeat_penalty", "repetition_penalty", "speed", "loudness", "cfg_scale" }) {
        if (body.contains(k) && body[k].is_string()) {
            body[k] = std::stof(body[k].get<std::string>());
        }
    }
    if (body.contains("stream") && body["stream"].is_string()) {
        body["stream"] = body["stream"] == "true";
    }
    return body;
}

// [ingest] the request body, copied out of the ingest ring when it was received there
static std::string chat_request_body(const server_http_req & req) {
    if (req.ingest != nullptr) {
        const std::string_view v = req.ingest->req.body();
        return std::string(v.data(), v.size());
    }
    return req.body;
}

// [ingest] a byte search, so a false hit only sends a full request down the path that parses it whole
static bool chat_body_mentions_previous_response_id(const server_http_req & req) {
    return req.ingest->req.body().find("\"previous_response_id\"") != std::string_view::npos;
}

void server_routes::init_routes() {
    // IMPORTANT: all lambda functions must start with create_response()
    // this is to ensure that the server_res_generator can handle sleeping case correctly

    this->get_health = [this](const server_http_req &) {
        // error and loading states are handled by middleware
        auto res = create_response(true);

        // this endpoint can be accessed during sleeping
        // the next LOC is to avoid someone accidentally use ctx_server
        bool ctx_server; // do NOT delete this line
        GGML_UNUSED(ctx_server);

        // [stall] liveness is not enough: tonight's deadlock answered ok for an hour with 8 requests deferred
        const server_stall st = server_stall_now();
        if (st.stalled) {
            res->error(format_error_response(string_format(
                "stalled: %d requests waiting, no decode or slot launch for %.1f s",
                st.n_waiting, st.age_ms / 1000.0), ERROR_TYPE_UNAVAILABLE));
            return res;
        }

        res->ok({{"status", "ok"}});
        return res;
    };

    this->get_metrics = [this](const server_http_req & req) {
        auto res = create_response(true);
        if (!params.endpoint_metrics) {
            res->error(format_error_response("This server does not support metrics endpoint. Start it with `--metrics`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // render response using cached_metrics (the model is asleep: nothing runs to answer from)
        auto use_cached_metrics = [&]() {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->headers["Process-Start-Time-Unix"] = std::to_string(cached_metrics.t_start);
            server_task_result_metrics tmp;
            tmp.metrics = cached_metrics;
            res->content_type = "text/plain; version=0.0.4";
            res->status = 200;
            res->data = tmp.to_metrics() + server_stall_metrics(queue_tasks);
            // the gauges are averaged over the window between two scrapes
            cached_metrics.reset_bucket();
            should_reset_buckets = true;
        };

        // render what the loop published at its last iteration: a scrape during a long prefill answers in
        // microseconds instead of waiting for the batch, which is measured at 1.5 s
        auto use_published_metrics = [&]() {
            server_task_result_metrics tmp;
            tmp.pool_size       = ctx_server.pool_size_pub.load();
            tmp.pool_cells_held = ctx_server.pool_cells_held_pub.load();
            tmp.prefill_queued_interactive = ctx_server.prefill_queued_inter_pub.load();
            tmp.prefill_queued_batch       = ctx_server.prefill_queued_batch_pub.load();
            {
                std::lock_guard<std::mutex> lock(ctx_server.live_mtx);
                tmp.metrics            = ctx_server.live_metrics;
                tmp.n_processing_slots = ctx_server.live_n_processing;
                tmp.n_tasks_deferred   = ctx_server.live_n_deferred;
            }
            res->headers["Process-Start-Time-Unix"] = std::to_string(tmp.metrics.t_start);
            res->content_type = "text/plain; version=0.0.4";
            res->status = 200;
            res->data = tmp.to_metrics() + server_stall_metrics(queue_tasks);
        };

        if (queue_tasks.is_sleeping()) {
            use_cached_metrics();

        } else {
            // request slots data using task queue
            {
                server_task task(SERVER_TASK_TYPE_METRICS);
                task.id = res->rd.get_new_id();
                // the gauges are averaged over the window between two scrapes
                task.metrics_reset_bucket = true;
                res->rd.post_task(std::move(task), true); // high-priority task
            }

            // a task posted right before sleeping is never processed, do not wait for it. Nor for a loop inside a
            // batch: past the deadline the answer is what the loop published
            const int64_t deadline = ggml_time_ms() + LIVE_READ_MS;
            auto result = res->rd.next([&]{
                return req.should_stop() || queue_tasks.is_sleeping() || ggml_time_ms() >= deadline;
            }, /*poll_ms*/ 5);
            if (!result) {
                if (req.should_stop()) {
                    return res;
                }
                // the task is still queued: cancel it, so its answer does not pile up in the results queue
                res->rd.stop();

                if (queue_tasks.is_sleeping()) {
                    use_cached_metrics();
                } else {
                    use_published_metrics();
                }
                return res;
            }

            if (result->is_error()) {
                res->error(result->to_json());
                return res;
            }

            auto res_task = dynamic_cast<server_task_result_metrics*>(result.get());
            GGML_ASSERT(res_task != nullptr);

            res->headers["Process-Start-Time-Unix"] = std::to_string(res_task->metrics.t_start);
            res->content_type = "text/plain; version=0.0.4";
            res->status = 200;
            res->data = res_task->to_metrics() + server_stall_metrics(queue_tasks);
        }

        return res;
    };

    this->get_slots = [this](const server_http_req & req) {
        auto res = create_response();
        if (!params.endpoint_slots) {
            res->error(format_error_response("This server does not support slots endpoint. Start it with `--slots`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // request slots data using task queue
        {
            server_task task(SERVER_TASK_TYPE_SLOT_GET);
            task.id = res->rd.get_new_id();
            res->rd.post_task(std::move(task), true); // high-priority task
        }

        // get the result, but do not wait for a loop that is inside a batch: past the deadline the answer is what
        // it published at its last iteration
        const int64_t deadline = ggml_time_ms() + LIVE_READ_MS;
        auto result = res->rd.next([&]{
            return req.should_stop() || ggml_time_ms() >= deadline;
        }, /*poll_ms*/ 5);
        if (!result) {
            if (req.should_stop()) {
                return res;
            }

            // the task is still queued: cancel it, so its answer does not pile up in the results queue
            res->rd.stop();

            server_task_result_slots tmp;
            tmp.pool_size       = ctx_server.pool_size_pub.load();
            tmp.pool_cells_held = ctx_server.pool_cells_held_pub.load();
            {
                std::lock_guard<std::mutex> lock(ctx_server.live_mtx);
                tmp.slots_data   = ctx_server.live_slots;
                tmp.n_idle_slots = ctx_server.live_n_idle_slots;
            }

            if (!req.get_param("fail_on_no_slot").empty() && tmp.n_idle_slots == 0) {
                res->error(format_error_response("no slot available", ERROR_TYPE_UNAVAILABLE));
                return res;
            }

            res->ok(tmp.to_json());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        auto * res_task = dynamic_cast<server_task_result_slots*>(result.get());
        GGML_ASSERT(res_task != nullptr);

        // optionally return "fail_on_no_slot" error
        if (!req.get_param("fail_on_no_slot").empty()) {
            if (res_task->n_idle_slots == 0) {
                res->error(format_error_response("no slot available", ERROR_TYPE_UNAVAILABLE));
                return res;
            }
        }

        res->ok(res_task->to_json());
        return res;
    };

    this->post_slots = [this](const server_http_req & req) {
        auto res = create_response();
        if (params.slot_save_path.empty()) {
            res->error(format_error_response("This server does not support slots action. Start it with `--slot-save-path`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        std::string id_slot_str = req.get_param("id_slot");

        int id_slot;
        try {
            id_slot = std::stoi(id_slot_str);
        } catch (const std::exception &) {
            res->error(format_error_response("Invalid slot ID", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        std::string action = req.get_param("action");

        if (action == "save") {
            return handle_slots_save(req, id_slot);
        }
        if (action == "restore") {
            return handle_slots_restore(req, id_slot);
        }
        if (action == "erase") {
            return handle_slots_erase(req, id_slot);
        }

        res->error(format_error_response("Invalid action", ERROR_TYPE_INVALID_REQUEST));
        return res;
    };

    this->get_props = [this](const server_http_req &) {
        auto res = create_response(true);
        // note: do NOT use ctx_server here, this endpoint must be accessible during sleep
        if (queue_tasks.is_sleeping()) {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->ok(cached_props);
        } else {
            res->ok(get_res_props(*meta, params, false));
        }
        return res;
    };

    this->post_props = [this](const server_http_req &) {
        auto res = create_response();
        if (!params.endpoint_props) {
            res->error(format_error_response("This server does not support changing global properties. Start it with `--props`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }
        // update any props here

        res->ok({{ "success", true }});
        return res;
    };

    this->post_infill = [this](const server_http_req & req) {
        auto res = create_response();
        // check model compatibility
        std::string err;
        if (llama_vocab_fim_pre(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "prefix token is missing. ";
        }
        if (llama_vocab_fim_suf(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "suffix token is missing. ";
        }
        if (llama_vocab_fim_mid(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "middle token is missing. ";
        }
        if (!err.empty()) {
            res->error(format_error_response(string_format("Infill is not supported by this model: %s", err.c_str()), ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // validate input
        json data = json::parse(req.body);
        if (data.contains("prompt") && !data.at("prompt").is_string()) {
            // prompt is optional
            res->error(format_error_response("\"prompt\" must be a string", ERROR_TYPE_INVALID_REQUEST));
        }

        if (!data.contains("input_prefix")) {
            res->error(format_error_response("\"input_prefix\" is required", ERROR_TYPE_INVALID_REQUEST));
        }

        if (!data.contains("input_suffix")) {
            res->error(format_error_response("\"input_suffix\" is required", ERROR_TYPE_INVALID_REQUEST));
        }

        if (data.contains("input_extra") && !data.at("input_extra").is_array()) {
            // input_extra is optional
            res->error(format_error_response("\"input_extra\" must be an array of {\"filename\": string, \"text\": string}", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        json input_extra = json_value(data, "input_extra", json::array());
        for (const auto & chunk : input_extra) {
            // { "text": string, "filename": string }
            if (!chunk.contains("text") || !chunk.at("text").is_string()) {
                res->error(format_error_response("extra_context chunk must contain a \"text\" field with a string value", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            // filename is optional
            if (chunk.contains("filename") && !chunk.at("filename").is_string()) {
                res->error(format_error_response("extra_context chunk's \"filename\" field must be a string", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
        }
        data["input_extra"] = input_extra; // default to empty array if it's not exist

        std::string prompt = json_value(data, "prompt", std::string());
        std::vector<server_tokens> tokenized_prompts = tokenize_input_prompts(ctx_server.vocab, ctx_server.mctx, prompt, false, true, ctx_server.init_opt);
        SRV_DBG("creating infill tasks, n_prompts = %d\n", (int) tokenized_prompts.size());
        data["prompt"] = format_prompt_infill(
            ctx_server.vocab,
            data.at("input_prefix"),
            data.at("input_suffix"),
            data.at("input_extra"),
            params.n_batch,
            params.n_predict,
            meta->slot_n_ctx,
            params.spm_infill,
            tokenized_prompts[0].get_tokens() // TODO: this could maybe be multimodal.
        );

        std::vector<raw_buffer> files; // dummy
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_INFILL,
            data,
            files,
            TASK_RESPONSE_TYPE_NONE); // infill is not OAI compatible
    };

    this->post_completions = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy
        const json body = json::parse(req.body);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body,
            files,
            TASK_RESPONSE_TYPE_NONE);
    };

    this->post_completions_oai = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy
        const json body = json::parse(req.body);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body,
            files,
            TASK_RESPONSE_TYPE_OAI_CMPL);
    };

    this->post_chat_completions = [this](const server_http_req & req) {
        if (params.delta_turns) {
            return handle_chat_delta(req);
        }
        if (req.ingest != nullptr && chat_body_mentions_previous_response_id(req)) {
            const json b = json::parse(chat_request_body(req));
            if (b.contains("previous_response_id") && !b.at("previous_response_id").is_null()) {
                auto res = create_response();
                res->status = 409;
                res->data = safe_json_to_str({{ "error", {
                    { "code",    "resend_full" },
                    { "type",    "delta_miss" },
                    { "reason",  "disabled" },
                    { "message", "this server runs with --no-delta-turns: send the whole conversation" },
                }}});
                return res;
            }
        }
        if (req.ingest != nullptr) {
            std::vector<raw_buffer> files;
            common_chat_session session;
            server_tokens tokens;
            common_chat_msg_spans spans;
            bool have_tokens = false;
            json body_parsed = ingest_chat(req, files, session, tokens, spans, have_tokens);
            return handle_completions_impl(
                req,
                SERVER_TASK_TYPE_COMPLETION,
                body_parsed,
                files,
                TASK_RESPONSE_TYPE_OAI_CHAT,
                session,
                have_tokens ? &tokens : nullptr,
                have_tokens ? &spans : nullptr);
        }
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = json::parse(chat_request_body(req));
        if (body.contains("previous_response_id") && !body.at("previous_response_id").is_null()) {
            // [delta] the messages are only a tail: answering them as a whole conversation would be wrong
            res->status = 409;
            res->data = safe_json_to_str({{ "error", {
                { "code",    "resend_full" },
                { "type",    "delta_miss" },
                { "reason",  "disabled" },
                { "message", "this server runs with --no-delta-turns: send the whole conversation" },
            }}});
            return res;
        }
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_CHAT,
            session);
    };

    this->get_delta_state = [this](const server_http_req & req) {
        return handle_delta_state(req);
    };

    this->post_chat_completions_tok = [this](const server_http_req & req) {
        return handle_count_tokens(req, TASK_RESPONSE_TYPE_OAI_CHAT);
    };

    // [probe] read-only warmth check, docs/HARNESS-HINTS.md
    this->post_cache_probe = [this](const server_http_req & req) {
        return handle_cache_probe(req);
    };

    this->post_control = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);

        const std::string cmpl_id = json_value(body, "id", std::string());
        const std::string action  = json_value(body, "action", std::string());
        if (cmpl_id.empty()) {
            res->error(format_error_response("missing completion id", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (action != "reasoning_end") {
            res->error(format_error_response("unknown control action", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_CONTROL);
            task.id              = rd.get_new_id();
            task.params.control_cmpl_id = cmpl_id;
            task.params.control_action  = SERVER_CONTROL_ACTION_REASONING_END;
            rd.post_task(std::move(task));
        }

        auto result = rd.next(req.should_stop);
        if (!result) {
            GGML_ASSERT(req.should_stop());
            return res;
        }
        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }
        res->ok(result->to_json());
        return res;
    };

    this->post_responses_oai = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = server_chat_convert_responses_to_chatcmpl(json::parse(req.body));
        SRV_DBG("%s\n", "Request converted: OpenAI Responses -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_RESP,
            session);
    };

    this->post_responses_tok_oai = [this](const server_http_req & req) {
        return handle_count_tokens(req, TASK_RESPONSE_TYPE_OAI_RESP);
    };

    this->post_transcriptions_oai = [this](const server_http_req & req) {
        auto res = create_response();

        if (!meta->has_mtmd || !meta->chat_params.allow_audio) {
            res->error(format_error_response("The current model does not support audio input.", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        std::vector<raw_buffer> files;
        json body = convert_transcriptions_to_chatcmpl(
            json::parse(req.body),
            meta->chat_params.tmpls.get(),
            req.files,
            files,
            meta->chat_params.force_pure_content);
        SRV_DBG("%s\n", "Request converted: OpenAI Transcriptions -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session,
            /* allow_media_marker_parts */ true);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_ASR,
            session);
    };

    // realtime transcription over websocket, modeled after the OpenAI realtime API
    // audio is PCM16 mono at the model sample rate, sent as base64 in input_audio_buffer.append events
    // input_audio_buffer.commit with "final": true ends the input, closing the socket also ends it
    this->ws_realtime = [this](const server_http_req & req, server_http_context::ws_conn & conn) {
        // make sure sleep state is handled by create_response()
        auto res = create_response();

        auto send_event = [&conn](json ev) {
            ev["event_id"] = "event_" + random_string();
            conn.send(safe_json_to_str(ev));
        };
        auto send_error_event = [&send_event](const std::string & message, const std::string & type) {
            send_event(json {
                {"type", "error"},
                {"error", {
                    {"type",    type},
                    {"code",    nullptr},
                    {"message", message},
                    {"param",   nullptr},
                }},
            });
        };

        // models that answer after the audio hold a conversation, see server-realtime.h
        // live transcription: Voxtral Realtime (no chat), or an "asr" model in a session opened with ?intent=transcription
        const bool live_asr = !ctx_server.asr_prompt.empty() && req.get_param("intent") == "transcription";
        if (ctx_server.mtmd_cap.audio_duplex || (ctx_server.mtmd_cap.audio_stream && ctx_server.mtmd_cap.chat && !live_asr)) {
            server_realtime_conversation({queue_tasks, queue_results, *meta, params, ctx_server.mctx, ctx_server.mtmd_cap, ctx_server.vocab}, conn);
            return;
        }

        if (!meta->has_audio_stream) {
            send_error_event("The current model does not support realtime transcription.", "invalid_request_error");
            conn.close();
            return;
        }

        const std::string session_id = "sess_" + random_string();
        const int model_rate = mtmd_get_audio_sample_rate(ctx_server.mctx);
        json session_config = json {
            {"id",     session_id},
            {"object", "realtime.transcription_session"},
            {"type",   "transcription"},
            {"audio",  {{"input", {
                {"format",          {{"type", "audio/pcm"}, {"rate", model_rate}}},
                {"transcription",   {{"model", meta->model_name}}},
                {"turn_detection",  nullptr},
                {"noise_reduction", nullptr},
            }}}},
        };

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_TRANSCRIBE_RT);
            task.id = rd.get_new_id();
            task.params.sampling          = params.sampling;
            task.params.stream            = true;
            task.params.oaicompat_cmpl_id = session_id;
            task.params.oaicompat_model   = meta->model_name;
            rd.post_task(std::move(task));
        }

        // the slot answers once its audio stream is live, the session starts there
        {
            auto result = rd.next([&conn]() { return !conn.is_open(); });
            if (!result || result->is_error()) {
                if (result) {
                    send_error_event(json_value(result->to_json(), "message", std::string("server error")), "server_error");
                }
                conn.close();
                return;
            }
        }
        send_event(json {{"type", "session.created"}, {"session", session_config}});

        // one item per committed audio buffer, deltas are attributed to the current item
        std::mutex  mutex_item;
        std::string item_id = "item_" + random_string();
        std::string item_prev; // the committed item before item_id, empty for the first one
        std::string item_text;

        // called with mutex_item held
        auto send_completed = [&]() {
            send_event(json {
                {"type",          "conversation.item.input_audio_transcription.completed"},
                {"item_id",       item_id},
                {"content_index", 0},
                {"transcript",    item_text},
            });
            item_text.clear();
        };

        auto post_control = [&](server_control_action action, std::vector<float> && audio) {
            server_response_reader ctl(queue_tasks, queue_results, HTTP_POLLING_SECONDS);
            server_task task(SERVER_TASK_TYPE_CONTROL);
            task.id                     = ctl.get_new_id();
            task.params.control_action  = action;
            task.params.control_cmpl_id = session_id;
            task.params.control_audio   = std::move(audio);
            ctl.post_task(std::move(task));
            auto result = ctl.next([&conn]() { return !conn.is_open(); });
            auto * control = result ? dynamic_cast<server_task_result_control *>(result.get()) : nullptr;
            return control && control->success;
        };

        // client events are read on this thread, the transcript is sent from the thread below
        std::atomic<bool> input_ended{false};
        std::thread reader([&]() {
            int                        input_rate = model_rate;
            mtmd_helper::resampler_ptr resampler; // input_rate -> model_rate
            std::string msg;
            while (conn.read(msg) != 0) {
                json ev;
                try {
                    ev = json::parse(msg);
                } catch (const std::exception &) {
                    send_error_event("invalid JSON", "invalid_request_error");
                    continue;
                }
                const std::string type = json_value(ev, "type", std::string());
                if (type == "session.update" || type == "transcription_session.update") {
                    const json session = json_value(ev, "session", json::object());
                    const json audio   = session.is_object() ? session.value("audio", json::object()) : json::object();
                    const json in      = audio.is_object() ? audio.value("input", json::object()) : json::object();
                    if (in.is_object() && in.contains("format") && in["format"].is_object()) {
                        const int rate = json_value(in["format"], "rate", input_rate);
                        if (rate < 8000 || rate > 192000) {
                            send_error_event("session.update: the input audio rate must be between 8000 and 192000 Hz", "invalid_request_error");
                            continue;
                        }
                        if (rate != input_rate) {
                            input_rate = rate;
                            resampler.reset();
                            session_config["audio"]["input"]["format"]["rate"] = rate;
                        }
                    }
                    send_event(json {{"type", "session.updated"}, {"session", session_config}});
                } else if (type == "input_audio_buffer.append") {
                    std::string pcm;
                    try {
                        pcm = base64::decode(json_value(ev, "audio", std::string()));
                    } catch (const std::exception &) {
                        send_error_event("invalid base64 audio", "invalid_request_error");
                        continue;
                    }
                    std::vector<float> samples(pcm.size() / 2);
                    for (size_t i = 0; i < samples.size(); i++) {
                        int16_t v;
                        memcpy(&v, pcm.data() + 2 * i, sizeof(v));
                        samples[i] = v / 32768.0f;
                    }
                    if (!resampler) {
                        resampler.reset(mtmd_helper_resampler_init(input_rate, model_rate));
                        if (!resampler) {
                            send_error_event("failed to initialize the audio resampler", "server_error");
                            break;
                        }
                    }
                    const float * out = nullptr;
                    const int64_t n   = mtmd_helper_resampler_process(resampler.get(), samples.data(), samples.size(), &out);
                    if (n < 0) {
                        send_error_event("failed to resample the audio", "server_error");
                        break;
                    }
                    if (n == 0) {
                        continue;
                    }
                    if (out != samples.data()) {
                        samples.assign(out, out + n);
                    }
                    if (!post_control(SERVER_CONTROL_ACTION_AUDIO_APPEND, std::move(samples))) {
                        break;
                    }
                } else if (type == "input_audio_buffer.commit") {
                    // "final": true ends the input, the last item is completed when the stream drains
                    if (json_value(ev, "final", false)) {
                        input_ended = true;
                        post_control(SERVER_CONTROL_ACTION_AUDIO_END, {});
                        continue;
                    }
                    if (!post_control(SERVER_CONTROL_ACTION_AUDIO_COMMIT, {})) {
                        break;
                    }
                    // completed is sent once the rows of the committed audio are decoded (audio_commit_drained below)
                    std::lock_guard<std::mutex> lock(mutex_item);
                    send_event(json {
                        {"type",             "input_audio_buffer.committed"},
                        {"previous_item_id", item_prev.empty() ? json(nullptr) : json(item_prev)},
                        {"item_id",          item_id},
                    });
                } else if (type == "input_audio_buffer.clear") {
                    send_event(json {{"type", "input_audio_buffer.cleared"}});
                } else {
                    send_error_event("unknown event type: " + type, "invalid_request_error");
                }
            }
            if (!input_ended.exchange(true)) {
                post_control(SERVER_CONTROL_ACTION_AUDIO_END, {});
            }
            // the result loop waits on the socket, nobody reads it from here on
            conn.close();
        });

        while (true) {
            auto result = rd.next([&conn]() { return !conn.is_open(); });
            if (!result) {
                break; // connection closed
            }
            if (result->is_error()) {
                send_error_event(json_value(result->to_json(), "message", std::string("server error")), "server_error");
                break;
            }
            if (auto * partial = dynamic_cast<server_task_result_cmpl_partial *>(result.get())) {
                if (partial->audio_commit_drained) {
                    // complete the committed item and open the next one
                    std::lock_guard<std::mutex> lock(mutex_item);
                    send_completed();
                    item_prev = item_id;
                    item_id   = "item_" + random_string();
                } else if (!partial->content.text.empty()) {
                    std::lock_guard<std::mutex> lock(mutex_item);
                    item_text += partial->content.text;
                    send_event(json {
                        {"type",          "conversation.item.input_audio_transcription.delta"},
                        {"item_id",       item_id},
                        {"content_index", 0},
                        {"delta",         partial->content.text},
                    });
                }
            } else if (result->is_stop()) {
                std::lock_guard<std::mutex> lock(mutex_item);
                send_completed();
                break;
            }
        }

        input_ended = true;
        conn.close();
        reader.join();
    };

    this->post_anthropic_messages = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = server_chat_convert_anthropic_to_oai(json::parse(req.body));
        SRV_DBG("%s\n", "Request converted: Anthropic -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_ANTHROPIC,
            session);
    };

    this->post_anthropic_count_tokens = [this](const server_http_req & req) {
        return handle_count_tokens(req, TASK_RESPONSE_TYPE_ANTHROPIC);
    };

    // same with handle_chat_completions, but without inference part
    this->post_apply_template = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy, unused
        common_chat_session session;   // dummy, unused
        json body = json::parse(req.body);
        json data = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        res->ok({{ "prompt", std::move(data.at("prompt")) }});
        return res;
    };

    this->get_models = [this](const server_http_req &) {
        auto res = create_response(true);
        // note: do NOT use ctx_server here, this endpoint must be accessible during sleep
        if (queue_tasks.is_sleeping()) {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->ok(cached_models);
        } else {
            res->ok(get_res_models(*meta));
        }
        return res;
    };

    this->post_tokenize = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);
        json tokens_response = json::array();
        if (body.count("content") != 0) {
            const bool add_special = json_value(body, "add_special", false);
            const bool parse_special = json_value(body, "parse_special", true);
            const bool with_pieces = json_value(body, "with_pieces", false);

            llama_tokens tokens = tokenize_mixed(ctx_server.vocab, body.at("content"), add_special, parse_special);

            if (with_pieces) {
                for (const auto& token : tokens) {
                    std::string piece = common_token_to_piece(ctx_server.vocab, token);
                    json piece_json;

                    // Check if the piece is valid UTF-8
                    if (is_valid_utf8(piece)) {
                        piece_json = piece;
                    } else {
                        // If not valid UTF-8, store as array of byte values
                        piece_json = json::array();
                        for (unsigned char c : piece) {
                            piece_json.push_back(static_cast<int>(c));
                        }
                    }

                    tokens_response.push_back({
                        {"id", token},
                        {"piece", piece_json}
                    });
                }
            } else {
                tokens_response = tokens;
            }
        }

        res->ok(json{{"tokens", std::move(tokens_response)}});
        return res;
    };

    this->post_detokenize = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);

        std::string content;
        if (body.count("tokens") != 0) {
            const llama_tokens tokens = body.at("tokens").get<llama_tokens>();
            content = tokens_to_str(ctx_server.vocab, tokens);
        }

        res->ok(json{{"content", std::move(content)}});
        return res;
    };

    this->post_embeddings = [this](const server_http_req & req) {
        return handle_embeddings_impl(req, TASK_RESPONSE_TYPE_NONE);
    };

    this->post_embeddings_oai = [this](const server_http_req & req) {
        return handle_embeddings_impl(req, TASK_RESPONSE_TYPE_OAI_EMBD);
    };

    this->post_rerank = [this](const server_http_req & req) {
        return handle_rerank_impl(req);
    };

    this->post_tts = [this](const server_http_req & req) {
        return handle_tts_impl(req, parse_tts_body(req));
    };

    this->post_speech_oai = [this](const server_http_req & req) {
        json body = convert_speech_to_tts(parse_tts_body(req));
        SRV_DBG("%s\n", "Request converted: OpenAI Speech -> TTS");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        return handle_tts_impl(req, std::move(body));
    };

    this->post_systemone = [this](const server_http_req & req) {
        auto res = create_response();
        const auto & decision = ctx_server.decision;
        if (decision.type == COMMON_DECISION_TYPE_NONE) {
            res->error(format_error_response("This model is not a decision model", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        const json body = json::parse(req.body);
        const auto questions = decision.parse_questions(body, meta->has_inp_audio);
        const auto dparams = decision.parse_params(body);
        auto set_ends = decision.split_sets(questions, dparams);

        std::vector<raw_buffer> files;
        const json state = decision.prepare_state(decision.parse_state(body, files));
        if (!files.empty() && (!decision.can_use_images() || !meta->has_inp_image)) {
            res->error(format_error_response("This server does not support image input for decisions. For a model that supports it, start it with `--mmproj`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // one task per variant of each question, or one task for all the questions, or per packed set
        const bool is_packed = decision.is_joint() || !set_ends.empty();
        auto & rd = res->rd;
        {
            std::vector<server_task> tasks;
            if (decision.is_joint()) {
                server_task task = server_task(SERVER_TASK_TYPE_DECISION);
                task.id = rd.get_new_id();
                decision.fill_task_joint(state, questions, files, ctx_server.mctx, ctx_server.init_opt, task);
                tasks.push_back(std::move(task));
            } else if (!set_ends.empty()) {
                auto fill_sets = [&]() {
                    tasks.clear();
                    for (size_t i = 0; i < set_ends.size(); i++) {
                        const std::vector<server_decision_question> set(questions.begin() + (i == 0 ? 0 : set_ends[i - 1]), questions.begin() + set_ends[i]);
                        server_task task = server_task(SERVER_TASK_TYPE_DECISION);
                        task.id = rd.get_new_id();
                        decision.fill_task_set(state, set, files, ctx_server.mctx, ctx_server.init_opt, task);
                        tasks.push_back(std::move(task));
                    }
                };
                fill_sets();
                // the sizes are only known once tokenized, use smaller sets if one does not fit in a ubatch
                const auto set_ends_fit = decision.split_sets(questions, dparams, server_decision_set_tokens(tasks), meta->n_ubatch);
                if (set_ends_fit != set_ends) {
                    set_ends = set_ends_fit;
                    fill_sets();
                }
            } else {
                for (const auto & question : questions) {
                    for (size_t variant = 0; variant < decision.n_variants(question); variant++) {
                        server_task task = server_task(SERVER_TASK_TYPE_DECISION);
                        task.id = rd.get_new_id();
                        decision.fill_task(state, questions, question, variant, files, ctx_server.mctx, ctx_server.init_opt, task);
                        tasks.push_back(std::move(task));
                    }
                }
            }
            if (decision.can_share_prompt()) {
                tasks = server_decision_group_tasks(std::move(tasks), params.n_parallel);
            }
            rd.post_tasks(std::move(tasks));
        }

        auto all_results = rd.wait_for_all(req.should_stop);

        if (all_results.is_terminated) {
            return res; // connection is closed
        } else if (all_results.error) {
            res->error(all_results.error->to_json());
            return res;
        }

        json answers = json::object();
        int32_t n_tokens = 0;
        size_t i_result = 0;
        size_t i_score  = 0;
        for (const auto & question : questions) {
            std::vector<std::vector<float>> scores;
            if (is_packed) {
                auto * result = dynamic_cast<server_task_result_decision *>(all_results.results[i_result].get());
                const size_t n_scores = decision.n_outputs(question);
                GGML_ASSERT(result != nullptr && i_score + n_scores <= result->scores.size());
                scores.emplace_back(result->scores.begin() + i_score, result->scores.begin() + i_score + n_scores);
                if (i_score == 0) {
                    n_tokens += result->n_tokens;
                }
                i_score += n_scores;
                if (i_score == result->scores.size()) {
                    i_result++;
                    i_score = 0;
                }
            }
            for (size_t variant = 0; !is_packed && variant < decision.n_variants(question); variant++) {
                auto * result = dynamic_cast<server_task_result_decision *>(all_results.results[i_result++].get());
                GGML_ASSERT(result != nullptr);
                scores.push_back(result->scores);
                n_tokens += result->n_tokens;
            }
            answers[question.id] = decision.format_answer(question, scores, !files.empty(), dparams);
        }

        res->ok(json{
            {"model",   meta->model_name},
            {"answers", answers},
            {"usage",   {
                {"input_tokens",  n_tokens},
                {"output_tokens", 0},
            }},
        });
        return res;
    };

    this->get_lora_adapters = [this](const server_http_req & req) {
        auto res = create_response();

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_GET_LORA);
            task.id = rd.get_new_id();
            rd.post_task(std::move(task));
        }

        // get the result
        auto result = rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        GGML_ASSERT(dynamic_cast<server_task_result_get_lora*>(result.get()) != nullptr);
        res->ok(result->to_json());
        return res;
    };

    this->post_lora_adapters = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);
        if (!body.is_array()) {
            res->error(format_error_response("Request body must be an array", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_SET_LORA);
            task.id = rd.get_new_id();
            task.set_lora = parse_lora_request(body);
            rd.post_task(std::move(task));
        }

        // get the result
        auto result = rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        GGML_ASSERT(dynamic_cast<server_task_result_apply_lora*>(result.get()) != nullptr);
        res->ok(result->to_json());
        return res;
    };
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_save(const server_http_req & req, int id_slot) {
    auto res = create_response();
    const json request_data = json::parse(req.body);
    std::string filename = request_data.at("filename");
    if (!fs_validate_filename(filename)) {
        res->error(format_error_response("Invalid filename", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }
    std::string filepath = params.slot_save_path + filename;

    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_SAVE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot  = id_slot;
        task.slot_action.filename = filename;
        task.slot_action.filepath = filepath;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_restore(const server_http_req & req, int id_slot) {
    auto res = create_response();
    const json request_data = json::parse(req.body);
    std::string filename = request_data.at("filename");
    if (!fs_validate_filename(filename)) {
        res->error(format_error_response("Invalid filename", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }
    std::string filepath = params.slot_save_path + filename;

    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_RESTORE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot  = id_slot;
        task.slot_action.filename = filename;
        task.slot_action.filepath = filepath;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    GGML_ASSERT(dynamic_cast<server_task_result_slot_save_load*>(result.get()) != nullptr);
    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_erase(const server_http_req & req, int id_slot) {
    auto res = create_response();
    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_ERASE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot = id_slot;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    GGML_ASSERT(dynamic_cast<server_task_result_slot_erase*>(result.get()) != nullptr);
    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_embeddings_impl(const server_http_req & req, task_response_type res_type) {
    auto res = create_response();
    if (!params.embedding) {
        res->error(format_error_response("This server does not support embeddings. Start it with `--embeddings`", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    if (res_type != TASK_RESPONSE_TYPE_NONE && meta->pooling_type == LLAMA_POOLING_TYPE_NONE) {
        res->error(format_error_response("Pooling type 'none' is not OAI compatible. Please use a different pooling type", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // RANK pooling yields n_cls_out scores per sequence, not an n_embd_out embedding
    if (meta->pooling_type == LLAMA_POOLING_TYPE_RANK) {
        res->error(format_error_response("Pooling type 'rank' does not produce embeddings. Please use the /rerank endpoint instead", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    const json body = json::parse(req.body);

    // for the shape of input/content, see tokenize_input_prompts()
    json prompt;
    if (body.count("input") != 0) {
        prompt = body.at("input");
    } else if (body.contains("content")) {
        res_type = TASK_RESPONSE_TYPE_NONE; // "content" field is not OAI compatible
        prompt = body.at("content");
    } else {
        res->error(format_error_response("\"input\" or \"content\" must be provided", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    bool use_base64 = false;
    if (body.count("encoding_format") != 0) {
        const std::string & format = body.at("encoding_format");
        if (format == "base64") {
            use_base64 = true;
        } else if (format != "float") {
            res->error(format_error_response("The format to return the embeddings in. Can be either float or base64", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    // same shapes as tokenize_input_prompts(), plus OAI content: { "content": [ { "type": "text"|"image_url"|"input_audio"|"input_video", ... } ] }
    auto tokenize_entry = [&](const json & p) {
        if (p.is_object() && p.contains("content")) {
            return tokenize_oai_content_array(ctx_server.vocab, ctx_server.mctx, meta->chat_params, p.at("content"), true, true, ctx_server.init_opt);
        }
        return tokenize_input_subprompt(ctx_server.vocab, ctx_server.mctx, p, true, true, ctx_server.init_opt);
    };

    // dispatch to the appropriate tokenizer based on the shape of the input
    std::vector<server_tokens> tokenized_prompts;
    if (prompt.is_array() && !json_is_array_and_contains_numbers(prompt)) {
        for (const auto & p : prompt) {
            tokenized_prompts.push_back(tokenize_entry(p));
        }
    } else {
        tokenized_prompts.push_back(tokenize_entry(prompt));
    }
    if (tokenized_prompts.empty()) {
        res->error(format_error_response("\"input\" must not be empty", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    for (const auto & tokens : tokenized_prompts) {
        // this check is necessary for models that do not add BOS token to the input
        if (tokens.empty()) {
            res->error(format_error_response("Input content cannot be empty", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    // one output per group of token ranges, pooled with the pooling type of the server
    std::vector<int32_t> pool_span;
    std::vector<std::vector<int32_t>> pool_groups;
    if (body.contains("pool_groups")) {
        if (res_type != TASK_RESPONSE_TYPE_NONE) {
            res->error(format_error_response("\"pool_groups\" is only supported by the /embedding endpoint", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (meta->pooling_type != LLAMA_POOLING_TYPE_MEAN && meta->pooling_type != LLAMA_POOLING_TYPE_CLS && meta->pooling_type != LLAMA_POOLING_TYPE_LAST) {
            res->error(format_error_response("\"pool_groups\" needs the server to be started with --pooling mean, cls or last", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (tokenized_prompts.size() != 1 || tokenized_prompts[0].has_mtmd) {
            res->error(format_error_response("\"pool_groups\" needs exactly one text input", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        const std::string unit = json_value(body, "pool_unit", std::string("token"));
        if (unit != "token" && unit != "byte") {
            res->error(format_error_response("\"pool_unit\" must be \"token\" or \"byte\"", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (unit == "byte" && !prompt.is_string()) {
            res->error(format_error_response("\"pool_unit\": \"byte\" needs the input to be a string", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        try {
            const llama_tokens tokens = tokenized_prompts[0].get_text_tokens();
            std::vector<size_t> byte_offsets;
            if (unit == "byte") {
                byte_offsets = tokens_byte_offsets(ctx_server.vocab, tokens, prompt.get<std::string>());
            }
            parse_pool_groups(body.at("pool_groups"), tokens.size(), unit == "byte" ? &byte_offsets : nullptr, LLAMA_MAX_POOL_SPANS, pool_span, pool_groups);
        } catch (const std::invalid_argument & e) {
            res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    int embd_normalize = params.embd_normalize;
    if (body.count("embd_normalize") != 0) {
        embd_normalize = body.at("embd_normalize").get<int>();
        if (meta->pooling_type == LLAMA_POOLING_TYPE_NONE) {
            SRV_DBG("embd_normalize is not supported by pooling type %d, ignoring it\n", meta->pooling_type);
        }
    }

    // create and queue the task
    json responses = json::array();
    auto & rd = res->rd;
    {
        std::vector<server_task> tasks;
        for (size_t i = 0; i < tokenized_prompts.size(); i++) {
            server_task task = server_task(SERVER_TASK_TYPE_EMBEDDING);

            task.id     = rd.get_new_id();
            task.tokens = std::move(tokenized_prompts[i]);

            // OAI-compat
            task.params.res_type = res_type;
            task.params.embd_normalize = embd_normalize;
            task.pool.span   = pool_span;
            task.pool.groups = pool_groups;

            tasks.push_back(std::move(task));
        }
        rd.post_tasks(std::move(tasks));
    }

    // wait for the results
    auto all_results = rd.wait_for_all(req.should_stop);

    // collect results
    if (all_results.is_terminated) {
        return res; // connection is closed
    } else if (all_results.error) {
        res->error(all_results.error->to_json());
        return res;
    } else {
        for (auto & res : all_results.results) {
            GGML_ASSERT(dynamic_cast<server_task_result_embd*>(res.get()) != nullptr);
            responses.push_back(res->to_json());
        }
    }

    // write JSON response
    json root = res_type == TASK_RESPONSE_TYPE_OAI_EMBD
        ? format_embeddings_response_oaicompat(body, meta->model_name, responses, use_base64)
        : json(responses);
    res->ok(root);
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_rerank_impl(const server_http_req & req) {
    auto res = create_response();
    if (!params.embedding || params.pooling_type != LLAMA_POOLING_TYPE_RANK) {
        res->error(format_error_response("This server does not support reranking. Start it with `--reranking`", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    const json body = json::parse(req.body);

    // if true, use TEI API format, otherwise use Jina API format
    // Jina: https://jina.ai/reranker/
    // TEI: https://huggingface.github.io/text-embeddings-inference/#/Text%20Embeddings%20Inference/rerank
    bool is_tei_format = body.contains("texts");

    // expand one rerank input item: plain string or {"text": str|[str], "image": url|data-uri|raw-base64|[urls]}
    auto parse_item = [&](const json & item, std::string & out_text, std::vector<raw_buffer> & out_files) {
        if (item.is_string()) {
            out_text = item.get<std::string>();
            return;
        }
        if (!item.is_object()) {
            throw std::invalid_argument("rerank input must be a string or an object of the form {\"text\": ..., \"image\": ...}");
        }
        if (item.contains("video") || item.contains("fps") || item.contains("max_frames")) {
            throw std::invalid_argument("video/fps/max_frames are not supported for rerank input");
        }
        json text = item.value("text", json());
        if (text.is_string()) {
            out_text += text.get<std::string>();
        } else if (text.is_array()) {
            for (const auto & t : text) {
                if (!t.is_string()) {
                    throw std::invalid_argument("\"text\" array elements must be strings");
                }
                out_text += t.get<std::string>();
            }
        } else if (!text.is_null()) {
            throw std::invalid_argument("\"text\" must be a string or an array of strings");
        }
        json image = item.value("image", json());
        auto add_image = [&](const std::string & url) {
            // marker is appended by format_prompt_rerank, one per decoded file
            try {
                handle_media(out_files, url, params.media_path, params.media_allow_private_urls);
            } catch (const std::runtime_error & e) {
                throw std::invalid_argument(e.what());
            }
        };
        if (image.is_string()) {
            add_image(image.get<std::string>());
        } else if (image.is_array()) {
            for (const auto & u : image) {
                if (!u.is_string()) {
                    throw std::invalid_argument("\"image\" array elements must be strings");
                }
                add_image(u.get<std::string>());
            }
        } else if (!image.is_null()) {
            throw std::invalid_argument("\"image\" must be a string or an array of strings");
        }
    };

    // Parse query
    std::string query_str;
    std::vector<raw_buffer> query_files;
    if (body.count("query") == 1) {
        try {
            parse_item(body.at("query"), query_str, query_files);
        } catch (const std::invalid_argument & e) {
            res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    } else {
        res->error(format_error_response("\"query\" must be provided", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // Resolve Jina/TEI format ambiguity
    json documents_json = json_value(body, "documents",
        json_value(body, "texts", json::array()));
    if (!documents_json.is_array() || documents_json.empty()) {
        res->error(format_error_response("\"documents\" must be a non-empty array of strings or objects", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // Parse documents
    std::vector<std::string>          documents(documents_json.size());
    std::vector<std::vector<raw_buffer>> document_files(documents_json.size());
    for (size_t i = 0; i < documents_json.size(); i++) {
        try {
            parse_item(documents_json[i], documents[i], document_files[i]);
        } catch (const std::invalid_argument & e) {
            res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    int top_n = json_value(body, "top_n", (int)documents.size());
    if (top_n < 0) {
        res->error(format_error_response("\"top_n\" must be >= 0", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // create and queue the task
    json responses = json::array();
    auto & rd = res->rd;
    {
        std::vector<server_task> tasks;
        tasks.reserve(documents.size());
        for (size_t i = 0; i < documents.size(); i++) {
            auto tmp = format_prompt_rerank(ctx_server.model_tgt, ctx_server.vocab, ctx_server.mctx, query_str, documents[i], query_files, document_files[i], ctx_server.init_opt);
            server_task task = server_task(SERVER_TASK_TYPE_RERANK);
            task.id     = rd.get_new_id();
            task.tokens = std::move(tmp);
            tasks.push_back(std::move(task));
        }
        rd.post_tasks(std::move(tasks));
    }

    // wait for the results
    auto all_results = rd.wait_for_all(req.should_stop);

    // collect results
    if (all_results.is_terminated) {
        return res; // connection is closed
    } else if (all_results.error) {
        res->error(all_results.error->to_json());
        return res;
    } else {
        for (auto & res : all_results.results) {
            GGML_ASSERT(dynamic_cast<server_task_result_rerank*>(res.get()) != nullptr);
            responses.push_back(res->to_json());
        }
    }

    // write JSON response
    json root = format_response_rerank(
        body,
        meta->model_name,
        responses,
        is_tei_format,
        documents,
        top_n);

    res->ok(root);
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_tts_impl(const server_http_req & req, json body) {
    auto res = create_response();
    res->set_req(&req); // will also set spipe if needed

    if (!ctx_server.has_cap_tts()) {
        res->error(format_error_response("this server does not support audio generation", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    const auto info = mtmd_gen_audio_get_info(ctx_server.mctx);

    std::string prompt = json_value(body, "input", json_value(body, "prompt", std::string()));
    if (prompt.empty()) {
        res->error(format_error_response("\"input\" must be a non-empty string", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    const std::string response_format = json_value(body, "response_format", std::string("wav"));
    const bool pcm16 = response_format == "pcm16";

    server_task task(SERVER_TASK_TYPE_TTS);
    server_schema::eval_tts_schema(params, task, body);
    const bool stream = task.params.stream;
    // a model with a "tts" chat template (e.g. LFM3-Audio) speaks the prompt rendered from it
    const std::string lang       = json_value(body, "lang", params.tts_lang);
    // speaker_ref in the request overrides the default voice
    const bool has_speaker_ref   = req.files.count("speaker_ref") > 0 || !json_value(body, "speaker_ref_b64", std::string()).empty();
    const std::string voice      = json_value(body, "voice", has_speaker_ref ? std::string() : params.tts_voice);
    // raw_prompt: the input goes to the model as is (e.g. phonemes), the "tts" chat template is skipped
    const bool raw_prompt        = json_value(body, "raw_prompt", false);
    const auto g2p = [this](const std::string & word) {
        char buf[512];
        return mtmd_gen_audio_g2p(ctx_server.mctx, word.c_str(), buf, sizeof(buf)) > 0 ? std::string(buf) : std::string();
    };
    const std::string tts_prompt = raw_prompt ? std::string() : common_chat_get_tts_prompt(meta->chat_params.tmpls.get(), prompt, lang, voice, g2p);
    // a model with predefined voices only speaks with one of them
    mtmd::bitmap_ptr voice_ref;
    if (!voice.empty() && info.n_voices > 0) {
        voice_ref.reset(mtmd_gen_audio_get_voice(ctx_server.mctx, voice.c_str()));
        if (!voice_ref) {
            res->error(format_error_response("unknown voice \"" + voice + "\", see \"voices\" in GET /props", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }
    task.tts_inp.set_prompt(tts_prompt.empty() ? prompt : tts_prompt);
    task.tts_inp.set_lang(lang);
    task.tts_inp.set_speaker_ref_text(json_value(body, "speaker_ref_text", std::string()));
    task.tts_inp.data.stream    = stream;
    task.tts_inp.data.out_type  = response_format == "pcm" || pcm16
        ? MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM
        : MTMD_HELPER_GEN_AUDIO_OUTTYPE_WAV;
    // note: -1 is clamped to 0 by the sampler, it will disable the penalty
    task.params.sampling.penalty_last_n = task.params.n_predict > 0 ? task.params.n_predict : 512;
    task.params.sampling.seed = task.tts_inp.data.seed; // same seed for the codec/vocoder RNG
    if (task.tts_inp.data.top_k > 0) {
        task.params.sampling.top_k = task.tts_inp.data.top_k;
    }
    if (task.tts_inp.data.top_p > 0) {
        task.params.sampling.top_p = task.tts_inp.data.top_p;
    }
    if (task.tts_inp.data.temp >= 0) {
        task.params.sampling.temp = task.tts_inp.data.temp;
    }

    // speaker reference: either an uploaded form file ("speaker_ref") or a base64 JSON field ("speaker_ref_b64")
    const unsigned char * speaker_ref_data = nullptr;
    size_t speaker_ref_len  = 0;
    std::string speaker_ref_b64_decoded;

    auto speaker_ref_file = req.files.find("speaker_ref");
    if (speaker_ref_file != req.files.end()) {
        speaker_ref_data = speaker_ref_file->second.data.data();
        speaker_ref_len  = speaker_ref_file->second.data.size();
    } else {
        std::string speaker_ref_b64 = json_value(body, "speaker_ref_b64", std::string());
        if (!speaker_ref_b64.empty()) {
            try {
                speaker_ref_b64_decoded = base64::decode(speaker_ref_b64);
            } catch (const std::exception &) {
                res->error(format_error_response("\"speaker_ref_b64\" is not valid base64", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            speaker_ref_data = (const unsigned char *) speaker_ref_b64_decoded.data();
            speaker_ref_len  = speaker_ref_b64_decoded.size();
        }
    }

    if (speaker_ref_len > 0) {
        if (voice_ref) {
            res->error(format_error_response("\"voice\" and \"speaker_ref\" cannot be used together", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (!mtmd_support_audio(ctx_server.mctx)) {
            res->error(format_error_response("this model has no voice encoder, \"speaker_ref\" cannot be used", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        auto wrapper = mtmd_helper_bitmap_init_from_buf(ctx_server.mctx, speaker_ref_data, speaker_ref_len, false, ctx_server.init_opt);
        if (!wrapper.bitmap) {
            res->error(format_error_response("failed to decode \"speaker_ref\"", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        task.tts_inp.set_speaker_ref(mtmd::bitmap_ptr(wrapper.bitmap));
    } else if (voice_ref) {
        task.tts_inp.set_speaker_ref(std::move(voice_ref));
    } else if (info.n_voices > 0) {
        // without a voice prompt the model produces near silence: the first voice is the default
        const char * first = mtmd_gen_audio_voice_name(ctx_server.mctx, 0);
        SRV_WRN("no voice given, speaking with \"%s\"\n", first);
        task.tts_inp.set_speaker_ref(mtmd::bitmap_ptr(mtmd_gen_audio_get_voice(ctx_server.mctx, first)));
    } else {
        SRV_WRN("%s", "no speaker reference provided, the model may behave randomly\n");
    }

    auto & rd = res->rd;
    task.id = rd.get_new_id();
    rd.post_task(std::move(task));

    // raw LE samples, channels interleaved; audio/L16 would imply 16-bit big-endian (RFC 2586)
    const std::string pcm_type = "audio/pcm;rate=" + std::to_string(info.sample_rate) +
        (info.n_channels > 1 ? ";channels=" + std::to_string(info.n_channels) : "");
    const std::string content_type = pcm16 ? pcm_type + ";encoding=signed-int;bits=16"
        : response_format == "pcm" ? pcm_type + ";encoding=float;bits=32"
        : "audio/wav";

    // the pipeline outputs float32 samples
    auto take_audio = [pcm16](server_task_result_tts * tts_res) {
        const std::string & audio = tts_res->audio;
        return pcm16 ? pcm_f32_to_s16((const float *) audio.data(), audio.size() / sizeof(float)) : std::move(tts_res->audio);
    };

    if (!stream) {
        auto result = rd.next(req.should_stop);
        if (!result) {
            GGML_ASSERT(req.should_stop());
            return res; // connection is closed
        }
        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }
        auto * tts_res = dynamic_cast<server_task_result_tts *>(result.get());
        GGML_ASSERT(tts_res != nullptr);
        res->status       = 200;
        res->content_type = content_type;
        res->data         = take_audio(tts_res);
        return res;
    } else {
        auto first_result = rd.next(req.should_stop);
        if (!first_result) {
            GGML_ASSERT(req.should_stop());
            return res; // connection is closed
        }
        if (first_result->is_error()) {
            res->error(first_result->to_json());
            return res;
        }
        auto * first_tts_res = dynamic_cast<server_task_result_tts *>(first_result.get());
        GGML_ASSERT(first_tts_res != nullptr);

        res->status       = 200;
        res->content_type = content_type;
        res->data          = take_audio(first_tts_res);
        bool is_done       = first_tts_res->final;

        res->set_next([res_this = res.get(), is_done, take_audio](std::string & output) mutable -> bool {
            // flush buffered audio before is_done - the first result can already be final
            if (!res_this->data.empty()) {
                output = std::move(res_this->data);
                res_this->data.clear();
                return true;
            }
            if (is_done) {
                return false;
            }
            if (res_this->should_stop()) {
                return false;
            }

            server_response_reader & rd = res_this->rd;
            if (!rd.has_next()) {
                return false;
            }
            auto result = rd.next([&res_this]() { return res_this->should_stop(); });
            if (!result || result->is_error()) {
                return false;
            }
            auto * tts_res = dynamic_cast<server_task_result_tts *>(result.get());
            GGML_ASSERT(tts_res != nullptr);
            output  = take_audio(tts_res);
            is_done = tts_res->final;
            return true;
        });
    }

    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_cache_probe(const server_http_req & req) {
    // a sleeping server has no vocab - the model is unloaded - and create_response() waits for it to wake, so
    // this check has to come before the response object, before any tokenization, and the answer has to be built
    // with a response that does not wait. Waking a 180B model to answer "is this warm?" is the one thing a probe
    // must never do
    if (queue_tasks.is_sleeping()) {
        auto asleep = create_response(/*bypass_sleep*/ true);
        json out;
        out["prompt_tokens"] = 0;   // no vocab while asleep: the prompt cannot be counted
        out["asleep"]        = true;
        out["media"]         = false;  // no body was parsed to know otherwise
        out["best"]          = { { "tier", "disk" }, { "tokens", 0 }, { "est_restore_ms", 0.0 } };
        out["best_lcp_tokens"] = 0;
        out["best_entry_tokens"] = 0;
        out["f_keep"]        = 0.0f;
        out["f_sim"]         = 0.0f;
        out["would_restore"] = false;
        out["reuse_tokens"]  = 0;
        out["per_tier"]      = json::array({
            { { "tier", "vram" }, { "tokens", 0 } },
            { { "tier", "ram" },  { "tokens", 0 } },
            { { "tier", "disk" }, { "tokens", 0 } },
            { { "tier", "peer" }, { "tokens", 0 } },
        });
        asleep->ok(out);
        return asleep;
    }

    auto res = create_response();

    // every way a probe can be malformed ends as a 400: a probe is a question, and a question this server
    // cannot parse is the caller's, never a reason to take the process down
    try {
    json body = json::parse(req.body);

    llama_tokens ids;
    // a body with media tokenizes into its own server_tokens, not into the plain id list: the list cannot
    // carry the media map, and asking it for a chunk throws
    server_tokens probe_tokens;
    bool probe_media = false;
    if (body.contains("tokens")) {
        // a harness that tokenizes its own prompts (letibot sends ids on /completion) sends them here
        if (!body.at("tokens").is_array()) {
            res->error(format_error_response("tokens must be an array of token ids", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        const int32_t n_vocab_tok = llama_vocab_n_tokens(ctx_server.vocab);
        for (const auto & t : body.at("tokens")) {
            if (!t.is_number_integer()) {
                res->error(format_error_response("tokens must be an array of token ids", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            // read it wide and check it before narrowing: get<llama_token>() on a value past int32 wraps, and the
            // range check below would then pass a token that is not in the vocabulary
            const int64_t v = t.get<int64_t>();
            if (v < 0 || v >= n_vocab_tok) {
                res->error(format_error_response(
                        string_format("token id %lld is not a token of this model (vocabulary size %d)",
                                      (long long) v, n_vocab_tok),
                        ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            ids.push_back((llama_token) v);
        }
    } else if (body.contains("prompt")) {
        // the /completion shape, read here rather than through tokenize_input_prompts: that casts the ids to
        // llama_token (int32) before anything can range-check them, and a value past int32 wraps into a token this
        // model may well have
        const json &   prompt_json = body.at("prompt");
        const int32_t  n_vocab_p   = llama_vocab_n_tokens(ctx_server.vocab);
        if (prompt_json.is_string()) {
            ids = tokenize_mixed(ctx_server.vocab, prompt_json, true, true);
        } else if (prompt_json.is_array()) {
            for (const auto & t : prompt_json) {
                if (!t.is_number_integer()) {
                    res->error(format_error_response("prompt must be a string or an array of token ids", ERROR_TYPE_INVALID_REQUEST));
                    return res;
                }
                const int64_t v = t.get<int64_t>();
                if (v < 0 || v >= n_vocab_p) {
                    res->error(format_error_response(
                            string_format("token id %lld is not a token of this model (vocabulary size %d)",
                                          (long long) v, n_vocab_p),
                            ERROR_TYPE_INVALID_REQUEST));
                    return res;
                }
                ids.push_back((llama_token) v);
            }
        } else {
            res->error(format_error_response("prompt must be a string or an array of token ids", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    } else {
        // the same parse and tokenization /v1/chat/completions/input_tokens does, so the probe sees exactly
        // the prompt the request would: tools, response_format and chat_template_kwargs included. This is the
        // shape letibot sends (messages, effort as a chat-template kwarg), so it is the one that has to be exact
        std::vector<raw_buffer> files;
        common_chat_session    session; // the probe has no live conversation to carry
        json parsed = oaicompat_chat_params_parse(ctx_server.vocab, body, meta->chat_params, files, session);
        const json prompt = parsed.at("prompt");

        if (!files.empty()) {
            // a body with media is measured the way the request path measures it. With a projector loaded,
            // mtmd's own tokenizer gives each image its real span - counting only: placeholder bitmaps do
            // not decode pixels and nothing is encoded here, the embeddings are a decode-time cost. Without
            // a projector the request path cannot run this body either; the probe then counts each media
            // part as the single placeholder token tokenize_mixed leaves, and says so with media:true
            probe_media = true;
            if (ctx_server.mctx != nullptr) {
                // the prompt holds the per-request media marker, so it has to go through the session
                // path the request uses, not process_mtmd_prompt's fixed marker
                probe_tokens = tokenize_chat_prompt(ctx_server.vocab, ctx_server.mctx, session, files,
                                                    params.chat_input_special, ctx_server.init_opt, /* is_placeholder */ true);
            } else {
                probe_tokens = server_tokens(tokenize_mixed(ctx_server.vocab, prompt, true, true), false);
            }
        } else {
            // and a body with no media is tokenized as text even when the server has a projector loaded:
            // asking process_mtmd_prompt() for the ids of a prompt with no media aborts the server
            // (server_tokens::get_tokens asserts !has_mtmd). Same tokenizer, same flags, no media map
            ids = tokenize_mixed(ctx_server.vocab, prompt, true, true);
        }
    }

    if (!probe_media && ids.empty()) {
        res->error(format_error_response("the probe needs a non-empty prompt or token list", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // and if it fell asleep while the prompt was being tokenized, the same answer applies
    if (queue_tasks.is_sleeping()) {
        json out;
        out["prompt_tokens"] = probe_media ? (int) probe_tokens.size() : (int) ids.size();
        out["asleep"]        = true;
        out["media"]         = probe_media;
        out["best"]          = { { "tier", "disk" }, { "tokens", 0 }, { "est_restore_ms", 0.0 } };
        out["best_lcp_tokens"] = 0;
        out["best_entry_tokens"] = 0;
        out["f_keep"]        = 0.0f;
        out["f_sim"]         = 0.0f;
        out["would_restore"] = false;
        out["reuse_tokens"]  = 0;
        out["per_tier"]      = json::array({
            { { "tier", "vram" }, { "tokens", 0 } },
            { { "tier", "ram" },  { "tokens", 0 } },
            { { "tier", "disk" }, { "tokens", 0 } },
            { { "tier", "peer" }, { "tokens", 0 } },
        });
        res->ok(out);
        return res;
    }

    // every id has to be a token of this vocabulary: a -1 or an id past the end is the caller's bug, and it has
    // to be a 400 rather than something a lookup downstream trips over. An mtmd token stream is not checked:
    // its image spans are LLAMA_TOKEN_NULL by design, and its text tokens came from this model's tokenizer
    if (!probe_media) {
        const int32_t n_vocab = llama_vocab_n_tokens(ctx_server.vocab);
        for (const auto & id : ids) {
            if (id < 0 || id >= n_vocab) {
                res->error(format_error_response(
                        string_format("token id %d is not a token of this model (vocabulary size %d)", (int) id, n_vocab),
                        ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
        }
    }

    {
        server_task task(SERVER_TASK_TYPE_CACHE_PROBE);
        task.id = res->rd.get_new_id();
        // a media body's tokens carry the media map with the real image spans; a plain list stays plain:
        // a map with no entries throws the first time anything asks it for a chunk
        task.tokens = probe_media ? std::move(probe_tokens) : server_tokens(ids, false);
        task.cache_probe_media = probe_media;
        res->rd.post_task(std::move(task), true); // high priority: a lookup, not work
    }

    auto result = res->rd.next(req.should_stop);
    if (!result) {
        GGML_ASSERT(req.should_stop());
        return res;
    }
    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }
    res->ok(result->to_json());
    return res;
    } catch (const std::exception & e) {
        res->error(format_error_response(string_format("the probe could not be answered: %s", e.what()),
                                         ERROR_TYPE_INVALID_REQUEST));
        return res;
    }
}

json server_routes::ingest_chat(const server_http_req & req, std::vector<raw_buffer> & files,
                                common_chat_session & session, server_tokens & tokens,
                                common_chat_msg_spans & spans, bool & have_tokens) {
    ingest_chat_ctx c;
    c.vocab              = ctx_server.vocab;
    c.mctx               = ctx_server.mctx;
    c.chat_params        = &meta->chat_params;
    c.chat_input_special = params.chat_input_special;
    c.init_opt           = ctx_server.init_opt;
    return ingest_chat_run(c, *req.ingest, files, session, tokens, spans, have_tokens);
}

// [delta] the depth each tier holds of a prompt: the cache probe, run on the loop like a request
json server_routes::delta_probe(const server_http_req & req, const llama_tokens & tokens) {
    auto res = create_response();
    server_task task(SERVER_TASK_TYPE_CACHE_PROBE);
    task.id     = res->rd.get_new_id();
    task.tokens = server_tokens(tokens, false);
    res->rd.post_task(std::move(task), true);
    auto result = res->rd.next(req.should_stop);
    if (!result || result->is_error()) {
        return json();
    }
    return result->to_json();
}

// tier name and depth of the deepest state a probe found; "gone" below `need`
static std::pair<std::string, int> delta_best_tier(const json & probe, int need) {
    std::string tier = "gone";
    int best = 0;
    if (probe.is_object() && probe.contains("per_tier")) {
        for (const auto & t : probe.at("per_tier")) {
            const int depth = t.value("tokens", 0);
            if (depth > best) {
                best = depth;
                tier = t.value("tier", std::string());
            }
        }
    }
    if (tier == "vram") {
        tier = "seat";
    }
    if (best < need || best == 0) {
        tier = "gone";
    }
    return { tier, best };
}

static float delta_min_reuse() {
    static const float v = [] {
        const char * e = getenv("LLAMA_DELTA_MIN_REUSE");
        return e != nullptr ? (float) atof(e) : 0.9f;
    }();
    return v;
}

// the depth a state must reach to be this conversation's: past its first user turn (a shared system prompt and
// tools are any conversation's), and a share of the previous prompt
static int delta_need(const server_delta_record & rec) {
    const int floor_share = (int) ((float) rec.tokens->size() * delta_min_reuse());
    return std::max(floor_share, rec.spans.first_user_message_pos() + 1);
}

static bool delta_verify() {
    static const bool v = [] {
        const char * e = getenv("LLAMA_DELTA_VERIFY");
        return e != nullptr && atoi(e) > 0;
    }();
    return v;
}

std::unique_ptr<server_res_generator> server_routes::handle_chat_delta(const server_http_req & req) {
    const int64_t t_start = ggml_time_us();

    auto miss = [&](const std::string & reason, const std::string & message) {
        auto res = create_response();
        res->status = 409;
        res->headers["x-llama-delta-hit"] = "gone";
        res->data = safe_json_to_str({{ "error", {
            { "code",    "resend_full" },
            { "type",    "delta_miss" },
            { "reason",  reason },
            { "message", message },
        }}});
        SRV_INF("[delta] 409 %s: %s\n", reason.c_str(), message.c_str());
        return res;
    };

    // with LLAMA_SERVER_INGEST the body is in the request's receive ring
    const std::string_view raw = req.ingest != nullptr ? req.ingest->req.body() : std::string_view(req.body);
    const bool maybe_delta = raw.find("\"previous_response_id\"") != std::string_view::npos;
    json body = req.ingest == nullptr || maybe_delta ? json::parse(std::string(raw)) : json();
    std::vector<raw_buffer> files;
    common_chat_session     session;
    json                    llama_params;
    server_tokens           tokens;
    common_chat_msg_spans   spans;
    bool                    have_tokens = false;
    bool                    have_spans  = false;

    server_delta_req dreq;
    dreq.cmpl_id = gen_chatcmplid();
    dreq.state   = std::make_shared<json>(json::object());

    const bool is_delta = maybe_delta && body.contains("previous_response_id") && !body.at("previous_response_id").is_null();
    const auto * vocab  = ctx_server.vocab;
    const bool   text_only_server = ctx_server.mctx == nullptr || token_cache_enabled();

    server_delta_record_ptr next;
    std::string hit = "full";
    std::string next_why;
    bool deferred = false;

    // the record for this response, and what delta_state says about it
    auto finish = [&](server_delta_record_ptr rec, const std::string & why) {
        if (rec) {
            rec->id        = dreq.cmpl_id;
            rec->body_hash = server_delta_body_hash(raw);
            // the id is usable once the prompt is in the cache: a cancelled extension leaves the lineage where it was
            *dreq.on_final = [store = delta_store.get(), rec]() { store->put(rec); };
        } else {
            SRV_DBG("[delta] %s gets no record: %s\n", dreq.cmpl_id.c_str(), why.c_str());
        }
        (*dreq.state)["response_id"] = rec ? json(dreq.cmpl_id) : json(nullptr);
        (*dreq.state)["tier"]        = rec ? "seat" : "gone";
        (*dreq.state)["age_s"]       = 0;
        if (!rec) {
            (*dreq.state)["reason"] = why;
        }
    };
    double t_render_ms = 0.0, t_tokenize_ms = 0.0, t_probe_ms = 0.0;

    if (!is_delta && req.ingest != nullptr) {
        // [ingest] the byte-prefix path makes the tokens; the record takes its window from the body bytes and its
        // seam from the end of the prompt, the only part of a stub render the record reads
        const int64_t t0 = ggml_time_us();
        llama_params = ingest_chat(req, files, session, tokens, spans, have_tokens);
        have_spans = have_tokens;
        const int64_t t1 = ggml_time_us();
        if (!have_tokens && tokenize_chat_text_only(ctx_server.mctx, session, files, params.chat_input_special)) {
            tokens      = server_tokens(tokenize_chat_parts(vocab, server_delta_chat_prompt(session, params.chat_input_special)), ctx_server.mctx != nullptr);
            have_tokens = true;
        }
        if (have_tokens && files.empty()) {
            // the task takes the tokens; the record needs its own copy
            auto toks_copy = std::make_shared<const llama_tokens>(tokens.get_text_tokens());
            dreq.after_post = [&, toks_copy]() {
                std::string why;
                server_delta_window win;
                size_t n_hist = 0;
                server_delta_record_ptr rec;
                if (!server_delta_window_from_body(raw, win, n_hist)) {
                    why = "media";
                } else {
                    rec = server_delta_record_full(vocab, session, server_delta_chat_prompt(session, params.chat_input_special),
                                                   params.chat_input_special, win, n_hist, *toks_copy, nullptr,
                                                   have_spans ? spans : session.message_spans(), why);
                }
                finish(rec, why);
            };
            deferred = true;
        } else {
            next_why = "not_text_only";
        }
        t_render_ms = (t1 - t0) / 1000.0;
    } else if (!is_delta) {
        json messages = body.contains("messages") && body.at("messages").is_array() ? body.at("messages") : json::array();
        const int64_t t0 = ggml_time_us();
        llama_params = oaicompat_chat_params_parse(vocab, body, meta->chat_params, files, session);
        const int64_t t1 = ggml_time_us();
        if (tokenize_chat_text_only(ctx_server.mctx, session, files, params.chat_input_special)) {
            auto ntok   = std::make_shared<std::vector<size_t>>();
            auto prompt = std::make_shared<common_chat_prompt>(server_delta_chat_prompt(session, params.chat_input_special));
            auto toks   = std::make_shared<llama_tokens>(tokenize_chat_parts(vocab, *prompt, ntok.get()));
            const int64_t t2 = ggml_time_us();
            tokens      = server_tokens(*toks, ctx_server.mctx != nullptr);
            have_tokens = true;
            t_tokenize_ms = (t2 - t1) / 1000.0;
            // the record is for the next turn: it is made while the prompt is being processed
            dreq.after_post = [&, ntok, prompt, toks, messages]() {
                std::string why;
                auto rec = server_delta_record_full(vocab, session, *prompt, params.chat_input_special, messages, *toks, *ntok, why);
                if (rec && delta_verify()) {
                    rec->history = messages;
                }
                finish(rec, why);
            };
            deferred = true;
        } else {
            next_why = "not_text_only";
        }
        t_render_ms = (t1 - t0) / 1000.0;
    } else {
        if (!body.at("previous_response_id").is_string()) {
            return miss("unknown_id", "previous_response_id must be a string");
        }
        const std::string prev_id = body.at("previous_response_id").get<std::string>();
        auto prev = delta_store->get(prev_id);
        if (!prev) {
            return miss("unknown_id", "no state for " + prev_id + " on this server");
        }
        const std::string hash = json_value(body, "conversation_hash", std::string());
        if (hash != prev->body_hash) {
            return miss("hash_mismatch", "conversation_hash does not match the request that produced " + prev_id);
        }
        if (!body.contains("messages") || !body.at("messages").is_array() || body.at("messages").empty()) {
            auto res = create_response();
            res->error(format_error_response("a delta request needs the new messages in 'messages'", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        const json tail = body.at("messages");
        if (server_delta_has_media(tail)) {
            return miss("media", "media in a delta tail is not supported");
        }
        if (!text_only_server || prev->single != params.chat_input_special) {
            return miss("template_unsafe", "this server does not tokenize chat prompts as text");
        }

        json body2 = body;
        body2.erase("previous_response_id");
        body2.erase("conversation_hash");
        json msgs = prev->window;
        for (const auto & m : tail) {
            msgs.push_back(m);
        }
        body2["messages"] = std::move(msgs);

        const int64_t t0 = ggml_time_us();
        llama_params = oaicompat_chat_params_parse(vocab, body2, meta->chat_params, files, session, false, /* message_spans */ false);
        if (server_delta_params_key(session.templates_inputs()) != prev->params_key) {
            return miss("params_changed", "tools, template kwargs or reasoning settings differ from the previous request");
        }
        auto comp = server_delta_compose_prompt(vocab, *prev, session, tail);
        if (!comp.refuse.empty()) {
            return miss(comp.refuse, comp.detail);
        }
        const int64_t t1 = ggml_time_us();
        t_render_ms   = (t1 - t0) / 1000.0 - comp.t_tokenize_ms;
        t_tokenize_ms = comp.t_tokenize_ms;

        if (delta_verify() && !prev->history.is_null()) {
            json body3 = body;
            body3.erase("previous_response_id");
            body3.erase("conversation_hash");
            json hist = prev->history;
            for (const auto & m : tail) {
                hist.push_back(m);
            }
            body3["messages"] = hist;
            std::vector<raw_buffer> files3;
            common_chat_session     s3;
            oaicompat_chat_params_parse(vocab, body3, meta->chat_params, files3, s3);
            const llama_tokens full = tokenize_chat_parts(vocab, server_delta_chat_prompt(s3, params.chat_input_special));
            if (full != comp.tokens) {
                size_t i = 0;
                while (i < full.size() && i < comp.tokens.size() && full[i] == comp.tokens[i]) {
                    i++;
                }
                SRV_WRN("[delta] verify: the delta prompt (%zu tokens) differs from the full render (%zu) at %zu\n",
                        comp.tokens.size(), full.size(), i);
                return miss("verify_mismatch", string_format("the delta prompt differs from the full render at token %zu", i));
            }
            if (comp.next) {
                comp.next->history = std::move(hist);
            }
        }

        const int64_t tp0 = ggml_time_us();
        const json probe = delta_probe(req, comp.tokens);
        t_probe_ms = (ggml_time_us() - tp0) / 1000.0;
        const int need = delta_need(*prev);
        const auto [tier, depth] = delta_best_tier(probe, need);
        if (tier == "gone") {
            return miss("gone", string_format("the state of %s is gone from every tier (deepest %d of %d tokens)",
                                              prev_id.c_str(), depth, prev->n_stable));
        }
        hit = tier;
        prev->t_used_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();

        spans       = comp.spans;
        have_spans  = true;
        tokens      = server_tokens(comp.tokens, ctx_server.mctx != nullptr);
        have_tokens = true;
        next = comp.next;
        if (!next) {
            next_why = "no_record";
        }
        SRV_INF("[delta] %s -> %s: hit %s depth %d, prompt %zu tokens (%d from the record, %zu new), render %.1f ms, "
                "tokenize %.1f ms, probe %.1f ms\n", prev_id.c_str(), dreq.cmpl_id.c_str(), hit.c_str(), depth,
                comp.tokens.size(), comp.n_prefix, comp.tokens.size() - comp.n_prefix, t_render_ms, t_tokenize_ms, t_probe_ms);
    }

    const double host_ms = (ggml_time_us() - t_start) / 1000.0;
    (*dreq.state)["hit"]     = hit;
    (*dreq.state)["host_ms"] = host_ms;
    if (!deferred) {
        finish(next, next_why);
    }
    dreq.headers["x-llama-delta-hit"]     = hit;
    dreq.headers["x-llama-delta-host-ms"] = string_format("%.2f", host_ms);

    return handle_completions_impl(
        req,
        SERVER_TASK_TYPE_COMPLETION,
        llama_params,
        files,
        TASK_RESPONSE_TYPE_OAI_CHAT,
        session,
        have_tokens ? &tokens : nullptr,
        have_spans ? &spans : nullptr,
        &dreq);
}

std::unique_ptr<server_res_generator> server_routes::handle_delta_state(const server_http_req & req) {
    auto res = create_response();
    const std::string id = req.get_param("response_id");
    auto rec = params.delta_turns ? delta_store->get(id, false) : nullptr;
    if (!rec) {
        res->status = 404;
        res->data = safe_json_to_str({{ "response_id", id }, { "tier", "gone" }});
        return res;
    }
    const json probe = delta_probe(req, *rec->tokens);
    const auto [tier, depth] = delta_best_tier(probe, delta_need(*rec));
    const int64_t now = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    res->ok({
        { "response_id", id },
        { "tier",        tier },
        { "age_s",       (now - rec->t_used_ms) / 1000 },
        { "n_tokens",    (int) rec->tokens->size() },
        { "depth",       depth },
    });
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_count_tokens(const server_http_req & req, task_response_type res_type) {
    auto res = create_response();
    std::vector<raw_buffer> files;
    if (req.ingest != nullptr && res_type == TASK_RESPONSE_TYPE_OAI_CHAT) {
        // [ingest] the same tokens the chat endpoint would run
        common_chat_session session;
        server_tokens tokens;
        common_chat_msg_spans spans;
        bool have_tokens = false;
        ingest_chat(req, files, session, tokens, spans, have_tokens);
        const size_t n_tokens = have_tokens ? tokens.size()
            : tokenize_chat_prompt(ctx_server.vocab, ctx_server.mctx, session, files, params.chat_input_special, ctx_server.init_opt, /* is_placeholder */ true).size();
        res->ok({{"input_tokens", static_cast<int64_t>(n_tokens)}, {"object", "response.input_tokens"}});
        return res;
    }
    json body = json::parse(req.body);
    bool is_oai = false;

    switch (res_type) {
        case TASK_RESPONSE_TYPE_OAI_CHAT:
            {
                is_oai = true;
            } break;
        case TASK_RESPONSE_TYPE_OAI_RESP:
            {
                is_oai = true;
                body = server_chat_convert_responses_to_chatcmpl(body);
            } break;
        case TASK_RESPONSE_TYPE_ANTHROPIC:
            {
                body = server_chat_convert_anthropic_to_oai(body);
            } break;
        default:
            res->error(format_error_response("invalid res_type", ERROR_TYPE_INVALID_REQUEST));
            return res;
    }

    common_chat_session session;
    oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);

    size_t n_tokens = tokenize_chat_prompt(ctx_server.vocab, ctx_server.mctx, session, files, params.chat_input_special, ctx_server.init_opt, /* is_placeholder */ true).size();

    json response = {{"input_tokens", static_cast<int64_t>(n_tokens)}};
    if (is_oai) {
        response["object"] = "response.input_tokens";
    }
    res->ok(response);
    return res;
}

void server_routes::update_cached_responses(bool is_sleeping) {
    // caller is task_queue, so ctx_server can be accessed without holding locks
    std::unique_lock<std::mutex> lock(mutex_cache);

    if (is_sleeping) {
        cached_models  = get_res_models(*meta);
        cached_props   = get_res_props(*meta, params, true);
        cached_metrics = ctx_server.get_metrics();

        should_reset_buckets = false;

        SRV_DBG("%s\n", "cached responses updated");

    } else if (should_reset_buckets) {
        // a scrape during sleep already reported these buckets
        ctx_server.reset_metrics_bucket();

        should_reset_buckets = false;
    }
}

#pragma once

#include "server-rt-sched.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "chat.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "server-media.h"
#include "subproc.h"

#include "json.h"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cinttypes>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <queue>
#include <stdexcept>
#include <string>
#include <vector>

using json = common_json;

#define SLT_DBG(slot, fmt, ...) LOG_DBG("slot %12.*s: id %2d | task %d | " fmt, 12, __func__, (slot).id, ((slot).task ? (slot).task->id : -1), __VA_ARGS__)
#define SLT_TRC(slot, fmt, ...) LOG_TRC("slot %12.*s: id %2d | task %d | " fmt, 12, __func__, (slot).id, ((slot).task ? (slot).task->id : -1), __VA_ARGS__)
#define SLT_INF(slot, fmt, ...) LOG_INF("slot %12.*s: id %2d | task %d | " fmt, 12, __func__, (slot).id, ((slot).task ? (slot).task->id : -1), __VA_ARGS__)
#define SLT_WRN(slot, fmt, ...) LOG_WRN("slot %12.*s: id %2d | task %d | " fmt, 12, __func__, (slot).id, ((slot).task ? (slot).task->id : -1), __VA_ARGS__)
#define SLT_ERR(slot, fmt, ...) LOG_ERR("slot %12.*s: id %2d | task %d | " fmt, 12, __func__, (slot).id, ((slot).task ? (slot).task->id : -1), __VA_ARGS__)
#define SLT_CNT(slot, fmt, ...) LOG_CNT(""                                 fmt,                                                                __VA_ARGS__)

#define SRV_DBG(fmt, ...) LOG_DBG("srv  %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SRV_TRC(fmt, ...) LOG_TRC("srv  %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SRV_INF(fmt, ...) LOG_INF("srv  %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SRV_WRN(fmt, ...) LOG_WRN("srv  %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SRV_ERR(fmt, ...) LOG_ERR("srv  %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SRV_CNT(fmt, ...) LOG_CNT(""              fmt,               __VA_ARGS__)

using raw_buffer = std::vector<uint8_t>;

template <typename T>
static T json_value(const json & body, const std::string & key, const T & default_value) {
    // Fallback null to default value
    if (body.contains(key) && !body.at(key).is_null()) {
        try {
            return body.at(key).get<T>();
        } catch (const common_json_error & err) {
            LOG_WRN("Wrong type supplied for parameter '%s', using default value: %s\n", key.c_str(), err.what());
            return default_value;
        }
    } else {
        return default_value;
    }
}

// https://community.openai.com/t/openai-chat-list-of-error-codes-and-types/357791/11
enum error_type {
    ERROR_TYPE_INVALID_REQUEST,
    ERROR_TYPE_AUTHENTICATION,
    ERROR_TYPE_SERVER,
    ERROR_TYPE_NOT_FOUND,
    ERROR_TYPE_PERMISSION,
    ERROR_TYPE_UNAVAILABLE, // custom error
    ERROR_TYPE_NOT_SUPPORTED, // custom error
    ERROR_TYPE_EXCEED_CONTEXT_SIZE, // custom error
    ERROR_TYPE_DELTA_RESEND, // custom error: a delta turn the server cannot serve; the client sends it whole
};

// [queue-cap] the task queue is full: the request is refused with 503 instead of being queued
struct server_queue_full : std::runtime_error {
    explicit server_queue_full(const std::string & msg) : std::runtime_error(msg) {}
};

// thin wrapper around common_grammar_trigger with (de)serialization functions
struct server_grammar_trigger {
    common_grammar_trigger value;

    server_grammar_trigger() = default;
    server_grammar_trigger(const common_grammar_trigger & value) : value(value) {}
    server_grammar_trigger(const json & in) {
        value.type = (common_grammar_trigger_type) in.at("type").get<int>();
        value.value = in.at("value").get<std::string>();
        if (value.type == COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN) {
            value.token = (llama_token) in.at("token").get<int>();
        }
    }

    json to_json() const {
        json out {
            {"type", (int) value.type},
            {"value", value.value},
        };
        if (value.type == COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN) {
            out["token"] = (int) value.token;
        }
        return out;
    }
};

json format_error_response(const std::string & message, const enum error_type type);

// path of the running llama-server binary, used to spawn siblings. throws on failure
std::filesystem::path get_server_exec_path();

//
// random string / id
//

std::string random_string();
std::string gen_chatcmplid();
std::string gen_tool_call_id();

// use_global = true: random marker shared by the whole process, it changes each time the server restarts
// use_global = false: new random marker on each call, use it when user text must not be able to fake the marker
std::string get_media_marker(bool use_global = true);

//
// audio utils
//

// float samples to signed 16-bit PCM bytes, clamped to [-1, 1]
std::string pcm_f32_to_s16(const float * samples, size_t n);

//
// model output modalities
//

// output modalities for architecture.output_modalities in GET /models
// has_cap_chat: false for a tts-only model, has_cap_tts: the model can generate audio
std::vector<std::string> server_model_output_modalities(common_decision_type decision_type, bool has_cap_chat, bool has_cap_tts);
// same, with the decision type read from a loaded model
std::vector<std::string> server_model_output_modalities(const llama_model * model, bool has_cap_chat, bool has_cap_tts);

// architecture object of GET /models; shared by the direct server and the router
json server_model_architecture_json(
        bool inp_image,
        bool inp_audio,
        bool inp_video,
        const std::vector<std::string> & output_modalities);

//
// lora utils
//

// check whether the given lora set has only aloras activated (empty => false)
bool lora_all_alora(const std::vector<common_adapter_lora_info> & loras);

// if the two sets of loras are different, they require a cache clear unless the
// change is only from aloras to aloras. equal sets never require a clear.
bool lora_should_clear_cache(
        const std::vector<common_adapter_lora_info> & current,
        const std::vector<common_adapter_lora_info> & next);

std::map<int, float> parse_lora_request(const json & data);

bool are_lora_equal(
        const std::vector<common_adapter_lora_info> & l1,
        const std::vector<common_adapter_lora_info> & l2);

// get the ids of all enabled loras
std::vector<size_t> lora_get_enabled_ids(const std::vector<common_adapter_lora_info> & loras);

// [lora-id] the adapter config a state was computed under: every adapter with a nonzero scale, by the content of its
// file and its scale, sorted. Empty = base. A pointer dies with the process and a scale-0 adapter is base, so neither
// is part of it. It goes into cache entries, record headers and the disk tier's model key
struct server_lora_id {
    std::string key;

    bool base() const { return key.empty(); }
    bool operator==(const server_lora_id & o) const { return key == o.key; }
    bool operator!=(const server_lora_id & o) const { return key != o.key; }

    // for logs: "base" or the key
    const char * c_str() const { return key.empty() ? "base" : key.c_str(); }
};

// the content id of an adapter's file (XXH3-128 of its bytes), computed once per adapter and kept
std::string lora_content_id(const common_adapter_lora_info & la);

server_lora_id lora_identity(const std::vector<common_adapter_lora_info> & loras);

// every adapter in the id is an aLoRA (base => false)
bool lora_all_alora(const server_lora_id & id);

bool are_lora_equal(const server_lora_id & l1, const server_lora_id & l2);

bool lora_should_clear_cache(const server_lora_id & current, const server_lora_id & next);

//
// server_tokens
//

// [respell] what a prompt gains from the cached spelling of the same text: the tokens it becomes, where the two
// diverge, how many cached tokens that takes and what the prompt gained or lost. `tokens` is empty when nothing was
// taken, and the prompt is the one it arrived as. The index fields are what a caller needs to move its own token
// indices (a message span's start) across the rewrite
struct server_respell {
    llama_tokens tokens;
    int lcp          = 0;  // where the two spellings first differ
    int cached_taken = 0;  // cached tokens kept past the divergence
    int old_taken    = 0;  // the prompt's own tokens those cached tokens replace
    int added        = 0;  // tokens the prompt gained (+) or lost (-)
};

// [media-store] the largest image chunk the projector makes, in bytes of preprocessed data; 0 without vision
size_t server_media_probe_max_chunk(mtmd_context * mctx);

// [media-store] media chunks deep-copied by server_tokens since start, and the image/audio bytes they carried
void server_media_copy_stats(uint64_t & n, uint64_t & bytes);

// [media-store] a media chunk of a prompt: what it is, always, and its data while the prompt may still encode it.
// The data lives in the media store and is shared by every prompt that holds the same chunk; nothing is copied
struct server_media_ref {
    mutable server_media_chunk meta;  // the chunk; without data when made from a file header or read from a record
    mutable server_media_chunk full;  // the chunk with its data, from the store; let go once it is in the KV
    mutable server_media_file file;   // the file it is decoded from again, set when it can be
    // [media-pin] the tower rows held for this chunk until the prefill consumes it: the handle keeps eviction from
    // taking the entry
    mutable std::shared_ptr<void> embd_pin;
    server_media_key   key  = {};
    uint32_t           part = 0;      // which chunk of its file (an image split into slices makes several)
    uint64_t           decode_bytes = 0; // what decoding its file holds at once: the pixels and every chunk of it

    const mtmd_input_chunk * get() const { return full ? full.get() : meta.get(); }
    explicit operator bool() const { return get() != nullptr; }
    bool has_data() const { const auto * c = get(); return c != nullptr && !mtmd_input_chunk_is_placeholder(c); }
    // [media-embd] no key: a chunk the media store never named (the store was off when it was made)
    bool key_empty() const { return key == server_media_key{}; }
};

// [media-store] the decoded data of a chunk did not match the chunk its file header made
struct server_media_mismatch : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// [media-store] the client went away while its media waited for room in the store
struct server_media_gone : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// [delta-media] a chunk the prefill has to encode and which nothing can supply: it came from a record, so it has no
// file, and neither the store nor the embd store holds it. An assertion-class error: the data was lost before it
// was pinned, which is a server bug
struct server_media_lost : std::runtime_error {
    using std::runtime_error::runtime_error;
};

/**
 * server_tokens is a helper to manage the input tokens and image for the server.
 * it is made this way to simplify the logic of KV cache management.
 */
struct server_tokens {
    bool has_mtmd = false;

    using prompt_hash = std::array<uint8_t, 32>; // SHA-256

private: // disallow accessing these members directly, risking out-of-sync

    // map a **start** index in tokens to the image chunk
    // note: the order need to be in-sync with tokens
    std::map<size_t, server_media_ref> map_idx_to_media;

    // list of tokens
    //   if the token is LLAMA_TOKEN_NULL, it indicates that this position is occupied by media chunk
    //   otherwise, it is a normal text token
    // note: a non-text chunk can occupy multiple tokens (aka memory cells) in the token list
    // note(2): for M-RoPE, an image can occupy different number of pos; do not assume 1-to-1 mapping tokens <-> pos
    // [token-share] the list can instead live in a shared immutable buffer: a delta record and the task or state it
    // rides with are the same list while both only read it. Any mutation copies into `tokens` first
    std::shared_ptr<const llama_tokens> shared_tokens;
    llama_tokens tokens;

    const llama_tokens & view() const { return shared_tokens ? *shared_tokens : tokens; }
    llama_tokens &       mut();

    // for ex. with input of 5 text tokens and 2 images (each image occupies 3 tokens and 2 pos):
    //      [0] [1] [2] [3] [4] [img0] [img0] [img0] [img1] [img1] [img1]
    // idx  0   1   2   3   4   5      6      7      8      9      10
    // pos  0   1   2   3   4   5      5      5      7      7      7
    // map_idx_to_media will contain: {5, img0}, {8, img1}

public:
    server_tokens() = default;
    ~server_tokens() = default;

    // Prevent copying
    // TODO: server_tokens should be copyable - remove this:
    server_tokens(const server_tokens&) = delete;
    server_tokens& operator=(const server_tokens&) = delete;

    // Allow moving (usually implicitly generated if members are movable)
    server_tokens(server_tokens&&) = default;
    server_tokens& operator=(server_tokens&&) = default;

    // Allow accessing elements using [] operator: a read, so it does not copy out of a shared list
    llama_token operator[](size_t index) { return view()[index]; }
    const llama_token& operator[](size_t index) const { return view()[index]; }

    server_tokens(mtmd::input_chunks & mtmd_chunks, bool has_mtmd);
    server_tokens(const llama_tokens & tokens, bool has_mtmd);
    // [token-share] over an immutable list already held elsewhere: no copy, and a mutation copies into `tokens`
    server_tokens(std::shared_ptr<const llama_tokens> shared, bool has_mtmd);

    // [token-share] the list as one immutable shared list: this object's own list is moved into it, or the one it
    // already shares is returned. A record that rides this state takes the same list instead of a copy
    std::shared_ptr<const llama_tokens> freeze();
    // the shared list when this object has one, else null
    std::shared_ptr<const llama_tokens> shared_list() const { return shared_tokens; }

    // for debugging
    std::string str() const;

    // the next position after n_tokens. if n_tokens < 0, return the next position after all tokens.
    llama_pos pos_next(int64_t n_tokens = -1) const;

    // number of tokens with position < max_pos
    size_t size_up_to_pos(llama_pos max_pos) const;

    // the positions the first n tokens span, n at a chunk boundary. O(media chunks), allocates nothing
    llama_pos n_pos_of(size_t n) const;

    // the tokens whose first position is below p: a media chunk counts whole. O(media chunks), allocates nothing
    size_t n_tokens_below_pos(llama_pos p) const;

    // true if the prompt contains media. note: has_mtmd only tells that a projector is loaded
    // note: do not use find_next_media_chunk(0) here, its upper_bound misses a chunk at index 0
    bool has_media() const;

    const server_media_ref & find_chunk(size_t idx) const;

    // the chunk that starts at idx, or null: a token inside a chunk is LLAMA_TOKEN_NULL too, and find_chunk()
    // throws on it
    const server_media_ref * find_chunk_at(size_t idx) const;

    size_t n_media() const { return map_idx_to_media.size(); }

    // [delta-media] the media chunks in token order: their start index and a copy of their reference
    std::vector<std::pair<size_t, server_media_ref>> media_chunks() const;

    // find next media chunk after idx
    // returns a pair of pointer to the chunk (nullptr if not found) and its start index in tokens
    std::pair<const server_media_ref *, size_t> find_next_media_chunk(size_t idx) const;

    void push_back(llama_token tok);

    // a media chunk of another prompt, shared with it (its data too)
    void push_back(const server_media_ref & ref);

    // same as push_back, but without the data: the chunk is already in the KV cache and is never encoded again
    void push_back_placeholder(const server_media_ref & ref);

    // appends server tokens, updates the media map. shares media chunks.
    void push_back(const server_tokens & tokens);

    // [delta-media] a media chunk read from a record: the record keeps its metadata only, so the part of its file
    // and the key the store files it under are worked out here, as the tokenizer works them out, and the store can
    // then hand back the data of a chunk another prompt still holds
    void push_back_chunk(server_media_chunk meta);

    // [media-pin] hold what the prefill will need for every chunk of this prompt: the tower rows pinned in the embd
    // store (preferred, so the tower does not run again), the bytes held from the media store, or the file the
    // prompt already holds. false names the first chunk with none of the three
    bool pin_media(const server_media_ref ** lost = nullptr) const;

    // [delta-media] the token index a restore of this prompt must reach to have every chunk with no supply in the
    // KV: the end of the deepest such chunk, 0 when every chunk has a supply. A restore below it needs that chunk
    // encoded, which a prompt without its bytes or rows cannot do
    size_t media_restore_floor() const;

    // [media-store] after tokenizing with chunks made from file headers: the files go into the store, the chunks'
    // data is found there or decoded into it, and chunks decoded at tokenization are counted. `wait`: block for room
    // (throws when the client goes away); a prompt whose data needs more than the whole store is sent on without it
    // and decoded at prefill, a chunk at a time. `from_header[i]`: file i was tokenized from its header
    void bind_media(mtmd_context * mctx, const std::vector<raw_buffer> & files, const std::vector<bool> & from_header);

    // [media-store] the data of the chunk at idx, decoded again from its file if it was let go. NOT_NOW: no room
    // now, try again when references drop. Never blocks; decodes one file
    server_media_status ensure_data(mtmd_context * mctx, size_t idx) const;

    // [media-store] let go of the data of the chunks that start below n (they are in the KV cache); a chunk that
    // cannot be decoded again keeps its bytes. `release_pins` also lets go of the tower-row pins: false when the
    // data is given back for room and the prompt still waits for a seat. Returns how many chunk data were let go
    size_t drop_data_below(size_t n, bool release_pins = true) const;

    // [media-store] a finished prompt kept for reference: its chunks keep their metadata only
    void release_media() const;

    // for compatibility with context shift and prompt truncation
    void insert(const llama_tokens & inp_tokens);
    void insert(const llama_token * inp_tokens, size_t n); // no temporary vector for a slice

    // for compatibility with speculative decoding, ctx shift
    const llama_tokens & get_tokens() const;

    llama_tokens get_text_tokens() const;
    // the same into out, reusing its capacity: the per-step caller allocates nothing once out is large enough
    void get_text_tokens(llama_tokens & out) const;

    std::vector<char> serialize() const;
    static server_tokens deserialize(const llama_tokens & packed, bool has_mtmd);

    // for compatibility with speculative decoding
    void set_token(llama_pos pos, llama_token id);

    size_t size() const { return view().size(); }
    size_t capacity() const { return view().capacity(); }

    bool empty() const { return view().empty(); }

    void clear() {
        map_idx_to_media.clear();
        shared_tokens.reset();
        tokens.clear();
    }

    // give the token storage back: a cleared prompt keeps no high-water vector
    void shrink_to_fit() {
        llama_tokens().swap(tokens);
    }

    void keep_first(size_t n);

    std::string detokenize(const llama_context * ctx, bool special) const;

    size_t get_common_prefix(const server_tokens & b) const;

    // hash of the text tokens and the media ids
    prompt_hash get_hash() const;

    // split the tokens into message spans, skipping over media chunks
    common_chat_msg_spans find_message_spans(const common_chat_msg_delimiters & delims) const;

    // check text token IDs and the mapping between media chunks and token ranges
    bool validate(const struct llama_context * ctx) const;

    // the media chunks are shared, not copied; with_data keeps their data, for a prompt that may still encode it
    server_tokens clone(bool with_data = false) const;

    // clone() written into this object's own buffers: no allocation when they are large enough
    void assign(const server_tokens & other);

    // [respell] the same prompt spelled the way a cached sequence already holds it, where the two say the same
    // bytes. `cached` is the sequence a restore or a reuse would take: a seat's prompt, or a record's
    // `control_ok` lets a take cross a control token the prompt spells with the same token, see
    // --cache-tier-respell-control
    server_respell respell(const struct llama_context * ctx, const server_tokens & cached, bool control_ok = false) const;
};


//
// tokenizer and input processing utils
//

bool json_is_array_of_numbers(const json & data);

// is array having BOTH numbers & strings?
bool json_is_array_of_mixed_numbers_strings(const json & data);

// does array have any individual integers/tokens?
bool json_is_array_and_contains_numbers(const json & data);

// get value by path(key1 / key2)
json json_get_nested_values(const std::vector<std::string> & paths, const json & js);

/**
 * this handles 2 cases:
 * - only string, example: "string"
 * - mixed string and tokens, example: [12, 34, "string", 56, 78]
 */
llama_tokens tokenize_mixed(const llama_vocab * vocab, const json & json_prompt, bool add_special, bool parse_special);

// return the last index of character that can form a valid string
// if the last character is potentially cut in half, return the index before the cut
// if validate_utf8(text) == text.size(), then the whole text is valid utf8
size_t validate_utf8(const std::string& text);

// true if the address is publicly routable
bool server_addr_is_public(const std::string & addr);

// resolve host to an address to connect to; throws if not resolvable or not public (unless allow_private)
std::string server_resolve_public_addr(const std::string & host, bool allow_private);

// load a media file from an URL (http, file, data) or from raw base64 data
// http(s) URLs must resolve to public addresses unless allow_private_urls
void handle_media(
        std::vector<raw_buffer> & out_files,
        const std::string & url,
        const std::string & media_path,
        bool allow_private_urls = false);

// process mtmd prompt, return the server_tokens containing both text tokens and media chunks
// if is_placeholder is true, the media chunk will be treated as placeholder for counting tokens; the output tokens are not usable for actual inference (e.g. for submitting a task to server_queue)
server_tokens process_mtmd_prompt(
                                        mtmd_context * mctx,
                                        const std::string & prompt,
                                        const std::vector<raw_buffer> & files,
                                         const mtmd_helper_init_opt & init_opt,
                                          bool is_placeholder = false);

// decode one media url (http/file/data-uri) into out_files; throws on failure
void handle_media(std::vector<raw_buffer> & out_files, const std::string & url, const std::string & media_path, bool allow_private_urls);

// LLAMA_SERVER_TOKEN_CACHE_MIB: tokens of large prompt parts, cached by their text
bool         token_cache_enabled();
llama_tokens tokenize_part_cached(const llama_vocab * vocab, const std::string & text, bool parse_special);

// [delta] the text-only chat tokenization: each part on its own, BOS/EOS around the whole; part_ntok gets each part's count
llama_tokens tokenize_chat_parts(const llama_vocab * vocab, const common_chat_prompt & prompt, std::vector<size_t> * part_ntok = nullptr);

// [delta-media] tokenize one rendered prompt (parts and their marks) with its media files, no BOS/EOS around it:
// the chunks and the text the media tokenizer adds around them, bound to the media store
server_tokens server_media_tokenize_prompt(
        const llama_vocab * vocab, mtmd_context * mctx, const common_chat_prompt & prompt,
        const std::vector<raw_buffer> & files, const std::string & marker, const mtmd_helper_init_opt & init_opt);

// [delta] whether tokenize_chat_prompt() takes the text-only path for this session, the one the delta path reproduces
bool tokenize_chat_text_only(const mtmd_context * mctx, const common_chat_session & session, const std::vector<raw_buffer> & files, bool chat_input_special);

// tokenize a rendered chat prompt, user input parts are tokenized without special tokens unless chat_input_special is set
// only the session's media marker is replaced by files, other markers are normal text
// see process_mtmd_prompt() for is_placeholder
server_tokens tokenize_chat_prompt(
                                        const llama_vocab * vocab,
                                        mtmd_context * mctx,
                                        const common_chat_session & session,
                                        const std::vector<raw_buffer> & files,
                                        bool chat_input_special,
                                        const mtmd_helper_init_opt & init_opt,
                                        bool is_placeholder = false);

/**
 * break the input "prompt" object into multiple prompt if needed, then tokenize them
 * this supports these cases:
 * - "prompt": "string"
 * - "prompt": [12, 34, 56]
 * - "prompt": [12, 34, "string", 56, 78]
 * - "prompt": { "prompt_string": "string", "multimodal_data": [ "base64" ] }
 * and multiple prompts (multi-tasks):
 * - "prompt": ["string1", "string2"]
 * - "prompt": ["string1", [12, 34, 56]]
 * - "prompt": [[12, 34, 56], [78, 90, 12]]
 * - "prompt": [[12, 34, "string", 56, 78], [12, 34, 56], { "prompt_string": "string", "multimodal_data": [ "base64" ]}]
 */
std::vector<server_tokens> tokenize_input_prompts(
                                        const llama_vocab * vocab,
                                        mtmd_context * mctx,
                                        const json & json_prompt,
                                        bool add_special,
                                        bool parse_special,
                                        const mtmd_helper_init_opt & init_opt);

// tokenize a single prompt, see tokenize_input_prompts() for the supported shapes
server_tokens tokenize_input_subprompt(
                                        const llama_vocab * vocab,
                                        mtmd_context * mctx,
                                        const json & json_prompt,
                                        bool add_special,
                                        bool parse_special,
                                        const mtmd_helper_init_opt & init_opt);

//
// OAI utils
//

// global server parameters for chat formatting / parsing
struct server_chat_params {
    bool use_jinja;
    bool prefill_assistant;
    common_reasoning_format reasoning_format;
    std::map<std::string, std::string> chat_template_kwargs; // mapping key --> json value
    common_chat_templates_ptr tmpls;
    bool allow_image;
    bool allow_audio;
    bool allow_video;
    bool enable_thinking = true;
    int  reasoning_budget = -1;
    std::string reasoning_budget_message;
    std::string media_path;
    bool media_allow_private_urls = false;
    bool force_pure_content = false;
    bool tool_grammar_lazy = false;   // hand a tool grammar to the sampler lazily (--tool-grammar-lazy)
    std::string json_schema;
    bool tool_none_strip = false;     // tool_choice=none drops tool-call blocks from the reply (--tool-none-strip)
    bool prompt_hints = false;
};

// used by /completions endpoint
json oaicompat_completion_params_parse(const json & body);

// used by /chat/completions endpoint
json oaicompat_chat_params_parse(
    const llama_vocab * vocab,
    json & body, /* openai api json semantics */
    const server_chat_params & opt,
    std::vector<raw_buffer> & out_files,
    common_chat_session & out_session,
    bool allow_media_marker_parts = false, // only for messages built by the server, never from the request
    int  message_spans = 1);               // 0: the caller finds or sets the session's message spans; 2: deferred,
                                           // see common_chat_session_params::message_spans_deferred

// used by /embeddings endpoint, content has the same format as a chat message content array
server_tokens tokenize_oai_content_array(
    const llama_vocab * vocab,
    mtmd_context * mctx,
    const server_chat_params & opt,
    json content,
    bool add_special,
    bool parse_special,
    const mtmd_helper_init_opt & init_opt);

// byte offset in text of the first byte of each token, plus text.size() at the end
// tokens that are not in the text (BOS, EOS) have zero width
// throws std::invalid_argument if the pieces cannot be matched to the text
std::vector<size_t> tokens_byte_offsets(const llama_vocab * vocab, const llama_tokens & tokens, const std::string & text);

// parse "pool_groups": a list of groups, each a list of [start, end) ranges
// the ranges are cut into non-overlapping spans
// out_span: span id of each token, 0 = none; out_groups: span ids of each group
// byte_offsets: if set, the ranges are in bytes (see tokens_byte_offsets), else in tokens
// throws std::invalid_argument on invalid input
void parse_pool_groups(
        const json & groups,
        size_t n_tokens,
        const std::vector<size_t> * byte_offsets,
        size_t n_spans_max,
        std::vector<int32_t> & out_span,
        std::vector<std::vector<int32_t>> & out_groups);

// TODO: move it to server-task.cpp
json format_embeddings_response_oaicompat(
    const json & request,
    const std::string & model_name,
    const json & embeddings,
    bool use_base64 = false);

// TODO: move it to server-task.cpp
json format_response_rerank(
        const json & request,
        const std::string & model_name,
        const json & ranks,
        bool is_tei_format,
        std::vector<std::string> & texts,
        int top_n);

//
// stats and metrics
//

// shared between server_slot and server_task_result_*
struct server_slot_stats {
    uint64_t n_prompt_cached    = 0;
    uint64_t n_prompt_processed = 0;
    uint64_t n_gen              = 0;

    // speculative decoding stats
    // note: the per-position breakdown lives in server_slot, it is not needed in a task result
    uint64_t n_draft_tokens      = 0;
    uint64_t n_draft_accepted    = 0;
    uint64_t n_draft_verif_steps = 0;

    // these are absolute timestamps (in us)
    // note: must be signed - they are subtracted before the later ones are set
    int64_t t_start       = 0;
    int64_t t_prompt_last = 0;
    int64_t t_gen_last    = 0;

    // [queue-pos] from the request's arrival to its seat, a duration; t_gate_us is the part at the HTTP gate
    int64_t t_queued_us   = 0;
    int64_t t_gate_us     = 0;

    // can only move one direction: start -> prompt -> gen
    void update_prompt_start() {
        GGML_ASSERT(t_start == 0);
        t_start = ggml_time_us();
    }
    void set_prompt_last(int64_t t_us) {
        GGML_ASSERT(t_start > 0);
        t_prompt_last = t_us;
    }
    void update_prompt_last() {
        set_prompt_last(ggml_time_us());
    }
    void update_gen_last() {
        GGML_ASSERT(t_prompt_last > 0);
        t_gen_last = ggml_time_us();
    }

    // these are time durations
    int64_t t_elapsed_us() const {
        return ggml_time_us() - t_start;
    }
    double t_prompt_ms() const {
        if (t_prompt_last == 0) {
            return 0.0; // the prompt is not processed yet
        }
        return (t_prompt_last - t_start) / 1000.0;
    }
    int64_t t_gen_us() const {
        if (t_gen_last == 0) {
            return 0; // the generation is not started yet
        }
        // clamp to 1 us, the first token can land in the same us as t_prompt_last
        return std::max<int64_t>(1, t_gen_last - t_prompt_last);
    }
    double t_gen_ms() const {
        return t_gen_us() / 1000.0;
    }

    // number of decode steps spent on generation
    // the first token is free, it comes from the logits of the last prompt batch
    uint64_t n_gen_steps() const {
        return n_gen > 0 ? n_gen - 1 : 0;
    }

    // other derived metrics
    // note: all of them return 0.0 if the divisor is not known yet
    double t_prompt_per_token_ms() const {
        return n_prompt_processed > 0 ? t_prompt_ms() / n_prompt_processed : 0.0;
    }
    double t_gen_per_token_ms() const {
        return n_gen_steps() > 0 ? t_gen_ms() / n_gen_steps() : 0.0;
    }
    double n_prompt_tps() const {
        const double t_ms = t_prompt_ms();
        return t_ms > 0.0 ? 1e3 / t_ms * n_prompt_processed : 0.0;
    }
    double n_gen_tps() const {
        const double t_ms = t_gen_ms();
        return t_ms > 0.0 ? 1e3 / t_ms * n_gen_steps() : 0.0;
    }

    // false if the slot never started, i.e. the task result carries no stats
    bool is_set() const {
        return t_start > 0;
    }

    json to_json() const;
};

// [l2-wear] what the disk tier has written, by what the bytes are and by what made them be written. The wear a
// conversation costs is not one number: a record's header, its non-row state and its rows land in different files
// with different live spans, and a write an eviction paid for is worth more than one paid per turn. Cumulative
// from process start and always read as one snapshot, so a scrape and a log line cannot report a half-updated total
enum server_l2_wear_kind : int {
    L2_WEAR_HEADER = 0,   // magic, version, header, manifest: the record's own overhead
    L2_WEAR_MAIN,         // the non-row state a record carries (a hybrid's recurrent half, a dense model's framing)
    L2_WEAR_DRAFT,        // the draft context's non-row state, and its tail rows
    L2_WEAR_CHECKPOINTS,  // checkpoint states, inline in the record or appended to the checkpoint store
    L2_WEAR_ROWS,         // row groups appended to a pack by a record's write-through
    L2_WEAR_DRAFT_ROWS,   // the draft context's row groups appended to a pack
    L2_WEAR_CHUNK_ROWS,   // row groups a prefill chunk appended, with no record and no index entry
    L2_WEAR_TAIL,         // the rows past the last whole window, carried by the record itself
    L2_WEAR_KIND_COUNT,
};

enum server_l2_wear_trigger : int {
    L2_WEAR_PER_TURN = 0, // write-through, driven by the request that is running
    L2_WEAR_IDLE,         // write-through, driven by the idle walk of a conversation with no seat
    L2_WEAR_EVICT,        // the sequence left VRAM and its state went down a tier
    L2_WEAR_SHUTDOWN,     // the server is going: every tier flushes
    L2_WEAR_MIRROR,       // a resident entry that already has its record
    L2_WEAR_CHUNK,        // rows a prefill chunk put in the packs, with no record
    L2_WEAR_TIP,          // [tip] a tip record under the --cache-tier-tip-budget-mib budget
    L2_WEAR_INGEST,       // [shard] a record another box forwarded for a conversation this box owns
    L2_WEAR_PERIODIC,     // [ram-first] the checkpointer: power-loss insurance for a conversation RAM still holds
    L2_WEAR_CKPT_TIER,    // [ckpt-tier] an older checkpoint state moved to the checkpoint store to give its arena slab back
    L2_WEAR_TRIGGER_COUNT,
};

// how far below the newest checkpoint a restore resumed from: index 0 is the newest
enum server_l2_wear_ckpt_depth : int {
    L2_WEAR_CKPT_NEWEST = 0,
    L2_WEAR_CKPT_SECOND,
    L2_WEAR_CKPT_THIRD,
    L2_WEAR_CKPT_DEEPER,
    L2_WEAR_CKPT_DEPTH_COUNT,
};

// [spill-cost] why a write the tier was asked for never reached the disk: the entry's retention priority was under
// the offload threshold, re-prefilling it costs no more than the disk round trip, or the hourly budget is spent
enum server_l2_wear_gate : int {
    L2_GATE_RETENTION = 0,
    L2_GATE_WORTH,
    L2_GATE_BUDGET,
    L2_GATE_COUNT,
};

struct server_l2_wear {
    uint64_t kind[L2_WEAR_KIND_COUNT]            = {};
    uint64_t trigger[L2_WEAR_TRIGGER_COUNT]      = {};
    uint64_t ckpt_uses[L2_WEAR_CKPT_DEPTH_COUNT] = {};

    // [spill-cost] the bytes and the count of the writes the gates refused
    uint64_t refused[L2_GATE_COUNT]   = {};
    uint64_t refused_n[L2_GATE_COUNT] = {};

    // records (not chunks) whose bytes reached the disk, and of those the ones unlinked without a restore ever
    // reading them: the bytes that bought nothing
    uint64_t records            = 0;
    uint64_t records_never_read = 0;
    uint64_t bytes_never_read   = 0;

    // [ram-first] bytes written by class, restores by source, RAM entries let go unwritten, and what RAM holds now
    uint64_t class_bytes[2]      = {};
    uint64_t restores_ram        = 0;
    uint64_t restores_disk       = 0;
    uint64_t ram_dropped         = 0;
    uint64_t ram_dropped_bytes   = 0;
    uint64_t periodic_writes     = 0;
    uint64_t ram_evicted_written = 0;
    uint64_t ram_budget          = 0;
    uint64_t ram_budget_cfg      = 0;
    uint64_t ram_entries         = 0;
    uint64_t ram_resident        = 0;
    uint64_t ram_resident_bytes  = 0;
    uint64_t tokens_processed    = 0;

    // [pipeline-memory] gauges of the bounded scheduler structures: what the peer-forward dedup sets hold now,
    // the per-entry session id lists and their log, the inline checkpoint copies in flight, the owner-now list
    uint64_t fwd_sent_bytes          = 0;
    uint64_t fwd_sent_entries        = 0;
    uint64_t fwd_records_bytes       = 0;
    uint64_t fwd_records_entries     = 0;
    uint64_t sessions_bytes          = 0;
    uint64_t sessions_entries        = 0;
    uint64_t sessions_max_entry_bytes = 0;
    uint64_t sessions_log_bytes      = 0;
    uint64_t ckpt_inline_bytes       = 0;
    uint64_t ckpt_inline_peak_bytes  = 0;
    uint64_t owner_now_bytes         = 0;

    uint64_t written() const {
        uint64_t res = 0;
        for (int i = 0; i < L2_WEAR_KIND_COUNT; i++) {
            res += kind[i];
        }
        return res;
    }

    uint64_t ckpt_uses_total() const {
        uint64_t res = 0;
        for (int i = 0; i < L2_WEAR_CKPT_DEPTH_COUNT; i++) {
            res += ckpt_uses[i];
        }
        return res;
    }
};

// for /metrics, the counters restart when the model is loaded again after sleeping
struct server_prompt_cache_disk_stats {
    uint64_t n_saves      = 0; // files written
    uint64_t n_loads      = 0; // files read
    uint64_t n_evictions  = 0; // files removed to stay under the size limit

    uint64_t n_skips_lora       = 0;
    uint64_t n_skips_min_tokens = 0;
    uint64_t n_skips_quota      = 0;
    uint64_t size_saved   = 0; // in bytes
    uint64_t size_loaded  = 0; // in bytes
    uint64_t t_save       = 0; // in microseconds
    uint64_t t_load       = 0; // in microseconds

    // current state of the directory, the files of other models included
    uint64_t n_files = 0;
    uint64_t size    = 0; // in bytes
};

// shared between server_context_impl and server_task_result_*
// unlike server_slot_stats, server_metrics is server-global and cumulative, not tied to a slot
struct server_metrics {
    int64_t t_start = 0;

    server_rt_stats rt; // [rt-sched] per-class token rates and gaps, refreshed by the loop

    server_l2_wear l2_wear; // cumulative since process start, filled from the cache where the figures are read

    struct bucket {
        uint64_t count = 0; // number of tokens
        uint64_t steps = 0; // number of decode steps,
                            // this excludes first generated token (logits from prompt batch)
        uint64_t time  = 0; // in microseconds

        // the rate uses the decode steps, so that "free" tokens do not inflate it
        double n_per_second() const {
            return time > 0 ? (double) steps / (double) time * 1e6 : 0.0;
        }

        void add(uint64_t n, uint64_t n_steps, uint64_t t_us) {
            count += n;
            steps += n_steps;
            time  += t_us;
        }
    };

    // these are reset by reset_bucket(), only the rate is read from them
    bucket prompt_bucket;
    bucket predict_bucket;

    // metrics below are cumulative since the server started
    bucket prompt; // only processed tokens, cached ones are counted separately below
    bucket predict;

    // tokens reused from the cache need no decode, so they only have a count
    uint64_t n_prompt_cached = 0;

    uint64_t n_tokens_max = 0;

    uint64_t n_decode     = 0;
    uint64_t n_busy_slots = 0;

    uint64_t n_kv_preempted        = 0; // Requests paused because the KV cache was full
    uint64_t n_kv_preempted_tokens = 0; // Tokens whose KV cells were freed by it and must be recomputed

    uint64_t n_draft_tokens      = 0; // Total draft tokens generated
    uint64_t n_draft_accepted    = 0; // Draft tokens actually accepted
    uint64_t n_draft_verif_steps = 0; // Total draft token verification steps by the target model
    std::vector<uint64_t> n_accepted_per_pos; // Accepted tokens per draft position

    // Rounds whose verdict the device's own picks decided, and rounds that asked for the device and fell back to
    // the host chain. Only rounds that asked are counted, so a canary can tell a flag that is on from a flag that
    // is doing anything
    uint64_t n_spec_round_device   = 0;
    uint64_t n_spec_round_fallback = 0;

    // the fallback split by why the device declined, so an agent workload can tell a mask that fired mid-reply
    // from a round that never had picks at all (see common_sampler_backend_fallback)
    uint64_t n_spec_round_fb_grammar = 0;
    uint64_t n_spec_round_fb_budget  = 0;
    uint64_t n_spec_round_fb_other   = 0;

    // sliced restores dropped because their task went away, a client's cancel not counted; each one released the
    // seat it was filling
    uint64_t n_restore_dropped = 0;
    uint64_t n_restore_cancelled = 0;   // [queue-pos] sliced restores whose client cancelled while it waited

    // live counters, moved after every successful decode of the main batch: the totals above are only settled
    // when a request finishes, so a long prefill would read as one jump instead of as work in progress
    uint64_t batch_prompt_tokens = 0; // prompt tokens decoded
    uint64_t batch_gen_tokens    = 0; // generated tokens decoded, the ones spec decoding accepted included
    uint64_t batch_decode_us     = 0; // wall time inside llama_decode
    uint64_t loop_busy_us        = 0; // wall time inside the update loop, the waits for work excluded

    void add_decode(uint64_t n_prompt, uint64_t n_gen, uint64_t t_us) {
        batch_prompt_tokens += n_prompt;
        batch_gen_tokens    += n_gen;
        batch_decode_us     += t_us;
    }

    void add_spec_round(bool decided_on_device, int fallback_reason = 0) {
        if (decided_on_device) {
            n_spec_round_device++;
        } else {
            n_spec_round_fallback++;

            // 1 = grammar masks, 2 = budget forcing, 3 (or anything else) = no device rows
            switch (fallback_reason) {
                case 1:  n_spec_round_fb_grammar++; break;
                case 2:  n_spec_round_fb_budget++;  break;
                default: n_spec_round_fb_other++;   break;
            }
        }
    }

    void init() {
        t_start = ggml_time_us();
    }

    void reset_bucket() {
        prompt_bucket  = {};
        predict_bucket = {};
    }

    void add_prompt(uint64_t n_tokens, uint64_t t_us) {
        prompt       .add(n_tokens, n_tokens, t_us);
        prompt_bucket.add(n_tokens, n_tokens, t_us);
    }

    void add_prompt_cached(uint64_t n_tokens) {
        n_prompt_cached += n_tokens;
    }
};

//
// other utils
//

std::vector<llama_token_data> get_token_probabilities(llama_context * ctx, int idx, size_t n_top);

std::string safe_json_to_str(const json & data);

std::string tokens_to_str(llama_context * ctx, const llama_tokens & tokens);
std::string tokens_to_str(const llama_vocab * vocab, const llama_tokens & tokens);

// format incomplete utf-8 multibyte character for output
std::string tokens_to_output_formatted_string(const llama_context * ctx, const llama_token token);

// format server-sent event (SSE), return the formatted string to send
// note: if data is a json array, it will be sent as multiple events, one per item
std::string format_oai_sse(const json & data);

std::string format_oai_resp_sse(const json & data);

// format Anthropic-style SSE with event types
std::string format_anthropic_sse(const json & data);

bool is_valid_utf8(const std::string & str);

//
// formatting output responses
// TODO: move these to server-task.cpp
//

llama_tokens format_prompt_infill(
        const llama_vocab * vocab,
        const json & input_prefix,
        const json & input_suffix,
        const json & input_extra,
        const int n_batch,
        const int n_predict,
        const int n_ctx,
        const bool spm_infill,
        const llama_tokens & tokens_prompt);

std::string format_rerank_template(
        const std::string & tmpl,
        const std::string & query,
        const std::string & doc);

// format rerank task: [BOS]query[EOS][SEP]doc[EOS].
// query_files/doc_files carry decoded media for multimodal (Qwen) inputs; when non-empty the
// prompt is built with get_media_marker() sentinels and spliced via process_mtmd_prompt.
server_tokens format_prompt_rerank(
        const struct llama_model * model,
        const struct llama_vocab * vocab,
        mtmd_context * mctx,
        const std::string & query,
        const std::string & doc,
        const std::vector<raw_buffer> & query_files,
        const std::vector<raw_buffer> & doc_files,
        const mtmd_helper_init_opt & init_opt);

// simple implementation of a pipe
// used for streaming data between threads
template<typename T>
struct server_pipe {
    std::mutex mutex;
    std::condition_variable cv;
    std::queue<T> queue;
    std::atomic<bool> writer_closed{false};
    std::atomic<bool> reader_closed{false};

    // 0 = unbounded (default)
    // > 0, write() drops the oldest item once the queue is full
    size_t max_size = 0;

    void close_write() {
        writer_closed.store(true, std::memory_order_relaxed);
        cv.notify_all();
    }

    void close_read() {
        reader_closed.store(true, std::memory_order_relaxed);
        cv.notify_all();
    }

    // close_on_stop = true: should_stop means the reader is gone for good, so the writer is told the pipe is broken.
    // close_on_stop = false: should_stop is a per-read deadline and further reads still come, so the pipe stays usable.
    bool read(T & output, const std::function<bool()> & should_stop, bool close_on_stop = true) {
        std::unique_lock<std::mutex> lk(mutex);
        constexpr auto poll_interval = std::chrono::milliseconds(500);
        while (true) {
            if (!queue.empty()) {
                output = std::move(queue.front());
                queue.pop();
                return true;
            }
            if (writer_closed.load()) {
                return false; // clean EOF
            }
            if (should_stop && should_stop()) { // a null should_stop means "never stop"
                if (close_on_stop) {
                    close_read(); // signal broken pipe to writer
                }
                return false; // cancelled / deadline reached
            }
            cv.wait_for(lk, poll_interval);
        }
    }

    bool write(T && data) {
        std::lock_guard<std::mutex> lk(mutex);
        if (reader_closed.load()) {
            return false; // broken pipe
        }
        if (max_size > 0) {
            while (queue.size() >= max_size) {
                queue.pop(); // drop oldest to stay bounded
            }
        }
        queue.push(std::move(data));
        cv.notify_one();
        return true;
    }
};

// a child server writes its state commands to stdout and its logs to stderr
enum server_subproc_stream {
    SERVER_SUBPROC_STDOUT,
    SERVER_SUBPROC_STDERR,
    SERVER_SUBPROC_STREAMS,
};

// gives the current stdout to the caller as a stream of its own, and sends everything else written to stdout to stderr
FILE * server_reserve_stdout();

struct server_subproc;

// wait until one of a set of children has output, wake() is called, or a timeout passes
struct server_fd_waiter {
    server_fd_waiter();
    ~server_fd_waiter();

    // thread-safe and async-signal-safe; on Windows this is a no-op, wait() returns within 50 ms anyway
    void wake();

    // timeout_ms < 0 waits until data or wake(); ready[i] is set for each child with data on an open pipe (or a broken pipe)
    void wait(const std::vector<server_subproc *> & procs, std::vector<bool> & ready, int64_t timeout_ms);

private:
#ifndef _WIN32
    intptr_t wake_fd[2] = { -1, -1 }; // POSIX self-pipe
#endif
};

// async-signal-safe helpers, to be used inside a signal handler

// store sig to received, then wake up the waiter
void server_signal_notify(server_fd_waiter & waiter, std::atomic<int> & received, int sig);

// print msg to stderr, then exit without running the exit handlers
[[noreturn]] void server_signal_exit(const char * msg);

// wrapper around common_subproc to manage a child server process
// mainly used by router mode
struct server_subproc {
    common_subproc sproc;
    std::atomic<bool> stopped{false}; // set by the monitor once the process exited and was reaped

    bool is_alive() { return sproc.alive(); }
    void terminate() { sproc.terminate(); }
    int  join() { return sproc.join(); }

    // true if both output pipes of the child are available (call after create())
    bool has_output();

    // true once both output pipes are closed
    bool output_closed() const;

    // non-blocking read from one output pipe
    // returns the number of bytes read, 0 when nothing is available, -1 when the pipe is closed or broken
    int read_output(server_subproc_stream stream, char * buf, size_t len);

    using waiter = server_fd_waiter;

private:
    friend struct server_fd_waiter;

    intptr_t out_handles[SERVER_SUBPROC_STREAMS] = { -1, -1 }; // fd on POSIX, HANDLE on Windows; taken lazily from sproc
    bool     out_closed [SERVER_SUBPROC_STREAMS] = { false, false };
};

//
// router <-> child protocol
//

// what this llama-server process does. a router spawns the other roles as child processes
// and talks to them over their stdin/stdout
enum server_role_type {
    SERVER_ROLE_ROUTER,   // no model: lists the models, spawns instances on demand and proxies requests to them
    SERVER_ROLE_INSTANCE, // serves one model, standalone or as a child of a router
    SERVER_ROLE_DOWNLOAD, // child of a router: download a model, report the progress, exit
    SERVER_ROLE_MEASURE,  // child of a router: report the memory the model needs without loading it, exit
};

static inline const char * server_role_type_to_str(server_role_type role) {
    switch (role) {
        case SERVER_ROLE_ROUTER:   return "router";
        case SERVER_ROLE_INSTANCE: return "instance";
        case SERVER_ROLE_DOWNLOAD: return "download";
        case SERVER_ROLE_MEASURE:  return "measure";
        default: GGML_ASSERT(false && "invalid server_role_type");
    }
}

// the role a router asks of a child; anything it does not name is an instance
static inline server_role_type server_role_type_from_str(const std::string & str) {
    if (str == "download") {
        return SERVER_ROLE_DOWNLOAD;
    }
    if (str == "measure") {
        return SERVER_ROLE_MEASURE;
    }
    return SERVER_ROLE_INSTANCE;
}

// set by the router in the environment of every child
#define SERVER_ENV_ROUTER_PORT "LLAMA_SERVER_ROUTER_PORT" // its presence makes the process a child
#define SERVER_ENV_CHILD_ROLE  "LLAMA_SERVER_CHILD_ROLE"  // server_role_type_to_str(), an instance when unset

// lines on the child's stdin (router -> child) and stdout (child -> router),
// see server_role::setup() and server_role::notify_to_router()
#define CMD_ROUTER_TO_CHILD_EXIT  "cmd_router_to_child:exit"
#define CMD_CHILD_TO_ROUTER_STATE "cmd_child_to_router:state:" // followed by json string

// address a child binds to: the router may listen on 0.0.0.0, but reaches its children locally
// ref: https://github.com/ggml-org/llama.cpp/issues/17862
#define CHILD_ADDR "127.0.0.1"

// the states a child reports to the router
enum server_state {
    SERVER_STATE_DOWNLOADING,
    SERVER_STATE_MEASURING, // sent by a measure child, see server_run_measure
    SERVER_STATE_LOADING,
    SERVER_STATE_READY,
    SERVER_STATE_SLEEPING,
};

static inline std::string server_state_to_str(server_state state) {
    switch (state) {
        case SERVER_STATE_DOWNLOADING: return "downloading";
        case SERVER_STATE_MEASURING:   return "measuring";
        case SERVER_STATE_LOADING:     return "loading";
        case SERVER_STATE_READY:       return "ready";
        case SERVER_STATE_SLEEPING:    return "sleeping";
        default: GGML_ASSERT(false && "invalid server_state");
    }
}

static inline server_state server_state_from_str(const std::string & str) {
    if (str == "downloading") return SERVER_STATE_DOWNLOADING;
    if (str == "measuring")   return SERVER_STATE_MEASURING;
    if (str == "loading")     return SERVER_STATE_LOADING;
    if (str == "ready")       return SERVER_STATE_READY;
    if (str == "sleeping")    return SERVER_STATE_SLEEPING;
    GGML_ASSERT(false && "invalid server_state string");
}

// the model name reported by the server: the first alias, else the model's repo or path
std::string server_get_model_name(const common_params & params);

// the role of this process and, when it is a child of a router, its side of the protocol
struct server_role {
    // serializes the notify_to_router writes
    std::mutex mtx_stdout;

    // in a child, keeps stdout for the commands to the router, so it is created before anything is written;
    // everything else written to stdout goes to stderr with the logs
    server_role();
    ~server_role();

    // true if the current process was spawned by a router
    bool is_managed_by_router();
    server_role_type get_role();

    // register the shutdown_handler to be called by the router
    // return the monitoring thread (to be joined by the caller)
    std::thread setup(const std::function<void(int)> & shutdown_handler);

    // notify router server for status changes (e.g. loading, downloading, sleeping, etc.)
    // message will be handled by server_models::handle_child_state() on the router side
    void notify_to_router(const std::string & state_name, const json & payload);

private:
    FILE * cmd_out = nullptr; // the stdout the router reads the commands from
};

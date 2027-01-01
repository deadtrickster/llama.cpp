#pragma once

// [delta] stateful delta turns, docs/delta-turns.md: a chat request names the previous response and sends only
// the messages after it. The server keeps, per response, the prompt tokens and a short window of the history, renders
// only the new messages against that window, and prefills only them on top of the cached state

#include "server-common.h"
#include "chat.h"

#include <functional>
#include <deque>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

struct server_delta_record {
    std::string id;
    std::string body_hash;   // sha256 hex of the request body through the last element of `messages`
    std::string params_key;  // everything but the messages that changes the render

    std::shared_ptr<const llama_tokens> tokens; // the request's prompt tokens, LLAMA_TOKEN_NULL where media sits

    // the same prompt with its media chunks, when it has any: a delta keeps its prefix and appends the tail as text
    std::shared_ptr<const server_tokens> media;

    // the history's render without the generation prompt ends in the seam part: tokens before it, its text and mark,
    // and its own token count when it is a whole part of the prompt (-1 when the generation prompt cut it)
    int32_t     n_stable  = 0;
    std::string seam;
    uint32_t    seam_mark = 0;
    int32_t     n_seam    = -1;
    bool        single    = false; // --chat-input-special: the prompt is one part, special tokens parsed everywhere
    // single: the seam starts at a special token; cuts are the special-token starts in it (offset into the seam,
    // tokens before), farthest first, so a template that re-renders the history's last message still resumes
    std::vector<std::pair<int32_t, int32_t>> cuts;

    // the history messages a render of new messages needs, as the client sent them: the leading system messages and
    // the last user turn (n_keep), then the recent run. The check render drops n_drop messages after the kept ones
    json   window = json::array();
    size_t n_keep = 0;
    size_t n_drop = 0;
    size_t n_hist = 0;

    common_chat_msg_spans spans;

    json history; // the whole history, kept only with LLAMA_DELTA_VERIFY=1

    int64_t t_made_ms = 0;
    int64_t t_used_ms = 0;

    // [delta-lazy] the record was read from a cache record's header with only what a lookup compares: its seam and
    // its window are not in RAM and are read back from the record when the id is used
    bool window_lazy = false;

    // read back from a cache record: no tokens of its own. They are that record's first n_tokens_rec (text tokens and
    // media ids hashing to hash_rec), then the text tokens in extra; media_rec says the prompt had media
    int32_t                    n_tokens_rec = -1;
    server_tokens::prompt_hash hash_rec     = {};
    bool                       media_rec    = false;
    llama_tokens               extra;

    size_t bytes() const;
};

using server_delta_record_ptr = std::shared_ptr<server_delta_record>;

// [delta] a response's record as the conversation's state carries it: on the seat, in the prompt cache's entries and in
// their disk and peer records, so it lives exactly as long as some tier holds that state. The seat takes it when the
// response finishes; the record is made on the HTTP thread meanwhile
struct server_delta_link {
    void set_record(server_delta_record_ptr rec);
    void set_final();
    // the record this response continued: another continuation of the same id still finds it here
    void set_parent(server_delta_record_ptr rec);

    // the record once the response has finished and the record is made, else nullptr
    server_delta_record_ptr get() const;
    server_delta_record_ptr parent() const;
    bool has_parent() const;
    // the record this response continued, whether or not this response has finished: the state of a turn still
    // running names it, so a record written while that turn is cut carries the id the client resends against
    server_delta_record_ptr prev() const;

  private:
    mutable std::mutex      mtx;
    server_delta_record_ptr rec;
    server_delta_record_ptr par;
    bool                    final = false;
};

using server_delta_link_ptr = std::shared_ptr<server_delta_link>;

// the record as a cache record's header carries it: its prompt as the record's first n tokens (media by the record's
// own chunk ids, no pixels) and the text after them. Empty when the record leaves the conversation's path before the
// shorter of the two ends (a seat that moved on), or when media sits past the record's tokens. A record whose prompt
// shares the state's history prefix up to its own stable part but re-tokenizes the seam after it (the generation
// prompt met a different boundary in the longer prompt) is carried with its own tail as the extra tokens
std::string server_delta_serialize(const server_delta_record & rec, const server_tokens & record_tokens);

// nullptr when the bytes are not a record
server_delta_record_ptr server_delta_deserialize(const char * data, size_t n);
// [delta-lazy] the same without parsing the window: every other field, and the window's bytes are skipped. The
// caller reads the window back from the record with server_delta_deserialize when the record is used
server_delta_record_ptr server_delta_deserialize_lazy(const char * data, size_t n);

// the record with its tokens: as it is, or rebuilt from the tokens of the cache entry that carried it. nullptr when
// those tokens are no longer the ones the record was written with
server_delta_record_ptr server_delta_resolve(const server_delta_record_ptr & rec, const server_tokens & entry_tokens);

// [delta-stub] a response id's record with all its tokens and no KV, written at the turn's end so the id resolves
// after its server dies: the stub file's bytes, and the window and render params it names by hash (stored once,
// beside it). Empty for a record with media
struct server_delta_stub {
    std::string bytes;
    std::string window;
    std::string window_hash;
};
// `session`: the X-Session-Id of the request, so a session release drops its stubs
server_delta_stub       server_delta_stub_encode(const server_delta_record & rec, const std::string & session);
// write the stub of `rec` and its window into `dir`; the store is kept under LLAMA_DELTA_STUB_MIB, oldest first
bool                    server_delta_stub_write(const std::string & dir, const std::string & key,
                                                const server_delta_record & rec, const std::string & session);
bool                    server_delta_stub_id_ok(const std::string & id);
// the window hash a stub names, "" when it is not a stub; the session it was written for
std::string             server_delta_stub_window_hash(const std::string & bytes);
std::string             server_delta_stub_session(const std::string & bytes);
server_delta_record_ptr server_delta_stub_decode(const std::string & bytes, const std::string & window);

// [delta] response ids carry where they were made: 6 chars of this backend (host and port), 6 of this process, 20
// random, after "chatcmpl-". An unknown id is then told apart: another backend's, an earlier process's, or ours
std::string server_delta_new_id(const std::string & backend);

// [media-embd] the stubs in `dir` that name `image_id` go with the rows whose eviction named it: they can no
// longer be continued from the tower output they expected to find. Returns how many files were removed
int server_delta_stub_evict_image(const std::string & dir, const std::string & key, const std::string & image_id);

// the ids of this process's responses that reached their final result (the last 64k), so an unknown id of ours is
// told apart: its state left every tier, or the response never finished
void server_delta_note_final(const std::string & id);

// why no tier holds a record for `id`: evicted (this process finished it and its state left every tier), cancelled
// (this process made it and the response never finished), restarted (an earlier process made it and no record
// survived), other_backend or never_seen
std::string server_delta_unknown_cause(const std::string & id, const std::string & backend);

// one past the last byte of the last element of the top-level array `key` of a JSON object, npos when there is none
size_t server_delta_array_end(std::string_view body, const char * key = "messages");

// sha256 hex of the body through the last element of `messages`, empty when there is none
std::string server_delta_body_hash(std::string_view body);

// the render inputs other than the messages, as one comparable string
// JSON inside it (tool parameters, json_schema, template kwargs) is canonical: key order and 1.0 vs 1 do not count.
// legacy: the key as builds before that computed it, which records already on disk carry
std::string server_delta_params_key(const common_chat_templates_inputs & in, bool legacy = false);

// whether any message carries content other than text
bool server_delta_has_media(const json & messages);

// the messages with every media part replaced by the marker part the server renders for it: a window kept in a
// record renders as text, and its media are the chunks the record's tokens already hold
json server_delta_media_to_markers(const json & messages, const std::string & marker);

// [delta-media] a prompt whose media markers stand for chunks: the marker text and each marker occurrence's token
// count in prompt order (a file that makes several chunks is one marker occurrence)
struct server_delta_media_view {
    std::string         marker;
    std::vector<size_t> marker_ntok;
};

// [delta-media] the marker occurrences a tokenized prompt's chunks stand for, in prompt order: the tokens each
// stands for in the tokenized prompt, the text the media tokenizer adds around the chunks included
std::vector<size_t> server_delta_marker_ntok(const llama_vocab * vocab, const server_tokens & tokens,
                                             const common_chat_prompt & prompt, const std::string & marker);

// [delta-media] each part's token count, a marker occurrence standing for its chunk group's tokens
bool server_delta_part_ntok(const llama_vocab * vocab, const common_chat_prompt & prompt, const std::string & marker,
                            const std::vector<size_t> & marker_ntok, std::vector<size_t> & out);

// [delta-media] tokens of the prompt text over chars [from, to): a marker occurrence stands for its chunk group's
// tokens, the text the media tokenizer adds around the chunks included; `next` is the first group used and advances.
// false when a marker has no group
bool server_delta_media_tokens(const llama_vocab * vocab, const common_chat_prompt & prompt, size_t from, size_t to,
                               const std::string & marker, const std::vector<size_t> & group_ntok, size_t & next,
                               size_t & n_tokens);

struct server_delta_window {
    json   msgs   = json::array();
    size_t n_keep = 0;
    size_t n_drop = 0;
};

// the window of a history: leading system messages, the last user turn before the recent run, the recent run (from
// one message before the last assistant message)
server_delta_window server_delta_select_window(const json & msgs);

// the prompt the chat path tokenizes: the session's parts, or one part with --chat-input-special
common_chat_prompt server_delta_chat_prompt(const common_chat_session & session, bool single);

// a record for a full request, from the window of its history. With part_ntok (tokenize_chat_parts() of prompt) the
// seam is counted from the front; without, from the end, so prompt may hold stubs anywhere before its last messages.
// [token-share] the record holds the caller's token list, not a copy of it: the task and the record ride one list
server_delta_record_ptr server_delta_record_full(
        const llama_vocab *           vocab,
        const common_chat_session &   session,
        const common_chat_prompt &    prompt,
        bool                          single,
        const server_delta_window &   win,
        size_t                        n_hist,
        std::shared_ptr<const llama_tokens> tokens,
        const std::vector<size_t> *   part_ntok,
        const common_chat_msg_spans & spans,
        std::string &                 why,
        const server_delta_media_view * media = nullptr);

// the same from the parsed messages
server_delta_record_ptr server_delta_record_full(
        const llama_vocab *          vocab,
        const common_chat_session &  session,
        const common_chat_prompt &   prompt,
        bool                         single,
        const json &                 messages,
        std::shared_ptr<const llama_tokens> tokens,
        const std::vector<size_t> &  part_ntok,
        std::string &                why);

// the window of a body's history from its bytes: only the window's messages are parsed. false on media or no messages
bool server_delta_window_from_body(std::string_view body, server_delta_window & win, size_t & n_hist);

struct server_delta_compose {
    std::string  refuse;    // empty, or the 409 reason
    std::string  detail;
    // [token-share] the whole prompt as one immutable list: the record of this response and the seat's prompt are
    // the same list, not two copies
    std::shared_ptr<const llama_tokens> tokens;
    // [delta-media] the same prompt with its media chunks when it has any (metadata only, for the record)
    std::shared_ptr<const server_tokens> media;
    // [delta-media] the prompt's media chunks with their data or file, for the task that prefills it
    std::shared_ptr<const server_tokens> prompt_media;
    int32_t      n_prefix = 0; // tokens taken from the previous prompt
    server_delta_record_ptr next; // the record for this request's response (null when it cannot have one)
    common_chat_msg_spans spans;  // user-turn starts of the whole conversation, in prompt tokens
    double       t_render_ms = 0.0;
    double       t_tokenize_ms = 0.0;
};

// the prompt of a delta request. session was rendered from prev.window followed by tail; files are the tail's own
// media files, tokenized against the tail's render with the media tokenizer's own marker text
server_delta_compose server_delta_compose_prompt(
        const llama_vocab *         vocab,
        const server_delta_record & prev,
        const common_chat_session & session,
        const json &                tail,
        mtmd_context *              mctx,
        const std::vector<raw_buffer> & files,
        const mtmd_helper_init_opt & init_opt);

// what a chat request hands handle_completions_impl when the delta path made its prompt
struct server_delta_req {
    std::string   cmpl_id;
    std::shared_ptr<json> state; // delta_state of the final chunk; prefilled/reused are filled in from the result
    std::map<std::string, std::string> headers;
    std::function<void()> after_post; // runs once the prompt is queued
    // runs with the prompt as it was tokenized, before it is queued: a prompt with media is only known here
    std::function<void(const server_tokens &)> on_tokens;
    // the record of this response, which the seat carries from the final result on
    std::shared_ptr<server_delta_link> link = std::make_shared<server_delta_link>();
    // runs with the final result, before it is sent: a cancelled request has none
    std::shared_ptr<std::function<void()>> on_final = std::make_shared<std::function<void()>>();
    // the tier the delta ran from; "partial": the deepest state is below the floor and `gap` tokens are prefilled
    std::string hit;
    int32_t     depth = -1;
    int32_t     gap   = -1;
    uint64_t    pin_id = 0;
    // [delta-media] a chunk of the prompt has no supply (no bytes, no tower rows, no file): the prompt cannot be
    // prefilled, so the record must be restored and a wait for it never switches to a prefill. `restore_floor`: the
    // token index a restore must reach to have every such chunk in the KV
    bool        must_restore = false;
    int32_t     restore_floor = 0;
};

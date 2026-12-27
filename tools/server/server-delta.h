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

    size_t bytes() const;
};

using server_delta_record_ptr = std::shared_ptr<server_delta_record>;

// records by response id, LRU over a byte budget
struct server_delta_store {
    explicit server_delta_store(size_t budget_bytes) : budget(budget_bytes) {}

    void                    put(server_delta_record_ptr rec);
    server_delta_record_ptr get(const std::string & id, bool touch = true);

    size_t size() const;
    size_t bytes_held() const;

    // the id left this store under its byte budget (the last 64k evictions are remembered)
    bool was_evicted(const std::string & id) const;

  private:
    void note_evicted(const std::string & id);
    std::deque<std::string>         evicted_order;
    std::unordered_set<std::string> evicted;

    mutable std::mutex mtx;
    std::list<server_delta_record_ptr> lru;
    std::unordered_map<std::string, std::list<server_delta_record_ptr>::iterator> map;
    size_t bytes  = 0;
    size_t budget = 0;
};

// [delta] response ids carry where they were made: 6 chars of this backend (host and port), 6 of this process, 20
// random, after "chatcmpl-". An unknown id is then told apart: another backend's, an earlier process's, or ours
std::string server_delta_new_id(const std::string & backend);

// why the store holds no record for `id`: evicted, restarted, other_backend or never_seen
std::string server_delta_unknown_cause(const server_delta_store & store, const std::string & id, const std::string & backend);

// one past the last byte of the last element of the top-level array `key` of a JSON object, npos when there is none
size_t server_delta_array_end(std::string_view body, const char * key = "messages");

// sha256 hex of the body through the last element of `messages`, empty when there is none
std::string server_delta_body_hash(std::string_view body);

// the render inputs other than the messages, as one comparable string
std::string server_delta_params_key(const common_chat_templates_inputs & in);

// whether any message carries content other than text (media goes through mtmd, which the delta path does not)
bool server_delta_has_media(const json & messages);

// the messages with every media part replaced by the marker part the server renders for it: a window kept in a
// record renders as text, and its media are the chunks the record's tokens already hold
json server_delta_media_to_markers(const json & messages, const std::string & marker);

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
// seam is counted from the front; without, from the end, so prompt may hold stubs anywhere before its last messages
server_delta_record_ptr server_delta_record_full(
        const llama_vocab *           vocab,
        const common_chat_session &   session,
        const common_chat_prompt &    prompt,
        bool                          single,
        const server_delta_window &   win,
        size_t                        n_hist,
        const llama_tokens &          tokens,
        const std::vector<size_t> *   part_ntok,
        const common_chat_msg_spans & spans,
        std::string &                 why);

// the same from the parsed messages
server_delta_record_ptr server_delta_record_full(
        const llama_vocab *          vocab,
        const common_chat_session &  session,
        const common_chat_prompt &   prompt,
        bool                         single,
        const json &                 messages,
        const llama_tokens &         tokens,
        const std::vector<size_t> &  part_ntok,
        std::string &                why);

// the window of a body's history from its bytes: only the window's messages are parsed. false on media or no messages
bool server_delta_window_from_body(std::string_view body, server_delta_window & win, size_t & n_hist);

struct server_delta_compose {
    std::string  refuse;    // empty, or the 409 reason
    std::string  detail;
    llama_tokens tokens;    // the whole prompt
    int32_t      n_prefix = 0; // tokens taken from the previous prompt
    server_delta_record_ptr next; // the record for this request's response (null when it cannot have one)
    common_chat_msg_spans spans;  // user-turn starts of the whole conversation, in prompt tokens
    double       t_render_ms = 0.0;
    double       t_tokenize_ms = 0.0;
};

// the prompt of a delta request. session was rendered from prev.window followed by tail
server_delta_compose server_delta_compose_prompt(
        const llama_vocab *         vocab,
        const server_delta_record & prev,
        const common_chat_session & session,
        const json &                tail);

// what a chat request hands handle_completions_impl when the delta path made its prompt
struct server_delta_req {
    std::string   cmpl_id;
    std::shared_ptr<json> state; // delta_state of the final chunk; prefilled/reused are filled in from the result
    std::map<std::string, std::string> headers;
    std::function<void()> after_post; // runs once the prompt is queued
    // runs with the prompt as it was tokenized, before it is queued: a prompt with media is only known here
    std::function<void(const server_tokens &)> on_tokens;
    // runs with the final result, before it is sent: a cancelled request has none
    std::shared_ptr<std::function<void()>> on_final = std::make_shared<std::function<void()>>();
};

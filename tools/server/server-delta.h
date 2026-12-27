#pragma once

// [delta] stateful delta turns, docs/delta-turns.md: a chat request names the previous response and sends only
// the messages after it. The server keeps, per response, the prompt tokens and a short window of the history, renders
// only the new messages against that window, and prefills only them on top of the cached state

#include "server-common.h"
#include "chat.h"

#include <functional>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>

struct server_delta_record {
    std::string id;
    std::string body_hash;   // sha256 hex of the request body through the last element of `messages`
    std::string params_key;  // everything but the messages that changes the render

    std::shared_ptr<const llama_tokens> tokens; // the request's prompt tokens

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

    std::string session; // [session-release] X-Session-Id of the request that made it, "" = none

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

    // [session-release] drop the session's records, and refuse the ones its turns in flight put later: a record
    // made before the release is that session's. Returns how many went; `bytes` adds what they held
    size_t erase_session(const std::string & session, size_t & bytes);

  private:
    mutable std::mutex mtx;
    std::map<std::string, int64_t> released; // session -> when, bounded
    std::list<server_delta_record_ptr> lru;
    std::unordered_map<std::string, std::list<server_delta_record_ptr>::iterator> map;
    size_t bytes  = 0;
    size_t budget = 0;
};

// one past the last byte of the last element of the top-level array `key` of a JSON object, npos when there is none
size_t server_delta_array_end(std::string_view body, const char * key = "messages");

// sha256 hex of the body through the last element of `messages`, empty when there is none
std::string server_delta_body_hash(std::string_view body);

// the render inputs other than the messages, as one comparable string
std::string server_delta_params_key(const common_chat_templates_inputs & in);

// whether any message carries content other than text (media goes through mtmd, which the delta path does not)
bool server_delta_has_media(const json & messages);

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
    // runs with the final result, before it is sent: a cancelled request has none
    std::shared_ptr<std::function<void()>> on_final = std::make_shared<std::function<void()>>();
};

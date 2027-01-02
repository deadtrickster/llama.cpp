#pragma once

#include "common.h"
#include "llama.h"

#include <algorithm>
#include <atomic>
#include <memory>
#include <string>
#include <unordered_set>
#include <list>
#include <limits>
#include <map>

// TODO: prevent including the whole server-common.h as we only use server_tokens
#include "server-common.h"
#include "server-delta.h"
#include "mtmd-helper.h"


enum server_task_type {
    SERVER_TASK_TYPE_COMPLETION,
    SERVER_TASK_TYPE_EMBEDDING,
    SERVER_TASK_TYPE_RERANK,
    SERVER_TASK_TYPE_DECISION,
    SERVER_TASK_TYPE_INFILL,
    SERVER_TASK_TYPE_TRANSCRIBE_RT,
    SERVER_TASK_TYPE_REALTIME, // a conversation over /v1/realtime, see server-realtime.cpp
    SERVER_TASK_TYPE_CANCEL,
    SERVER_TASK_TYPE_CONTROL,
    SERVER_TASK_TYPE_NEXT_RESPONSE,
    SERVER_TASK_TYPE_METRICS,
    SERVER_TASK_TYPE_SLOT_GET,
    SERVER_TASK_TYPE_SLOT_SAVE,
    SERVER_TASK_TYPE_SLOT_RESTORE,
    SERVER_TASK_TYPE_SLOT_ERASE,
    SERVER_TASK_TYPE_CACHE_PROBE, // read-only warmth check, see docs/HARNESS-HINTS.md
    SERVER_TASK_TYPE_SESSION_RELEASE, // DELETE /v1/sessions/<id>: drop what one session holds
    SERVER_TASK_TYPE_GET_LORA,
    SERVER_TASK_TYPE_SET_LORA,
    SERVER_TASK_TYPE_TTS,
};

// TODO: change this to more generic "response_format" to replace the "format_response_*" in server-common
enum task_response_type {
    TASK_RESPONSE_TYPE_NONE, // llama.cpp native format
    TASK_RESPONSE_TYPE_OAI_CHAT,
    TASK_RESPONSE_TYPE_OAI_CMPL,
    TASK_RESPONSE_TYPE_OAI_RESP,
    TASK_RESPONSE_TYPE_OAI_ASR, // transcriptions API
    TASK_RESPONSE_TYPE_OAI_EMBD,
    TASK_RESPONSE_TYPE_ANTHROPIC,
};

enum stop_type {
    STOP_TYPE_NONE,
    STOP_TYPE_EOS,
    STOP_TYPE_WORD,
    STOP_TYPE_LIMIT_TOKEN,       // Output token budget exhausted.
    STOP_TYPE_LIMIT_CONTEXT,     // Context is full and context shifting is disabled.
    STOP_TYPE_LIMIT_INDENTATION, // A generated line does not meet the minimum indentation.
    STOP_TYPE_LIMIT_TIME,        // Generation time limit reached at a newline.
};

enum server_control_action {
    SERVER_CONTROL_ACTION_NONE,
    SERVER_CONTROL_ACTION_REASONING_END,
    SERVER_CONTROL_ACTION_AUDIO_APPEND, // push control_audio into the slot's audio stream
    SERVER_CONTROL_ACTION_AUDIO_COMMIT, // flush the audio stream, more audio can follow
    SERVER_CONTROL_ACTION_AUDIO_END,    // flush the audio stream and end it
    // realtime conversations (SERVER_TASK_TYPE_REALTIME), applied in order with the audio actions
    SERVER_CONTROL_ACTION_TEXT_APPEND,     // append control_text to the conversation
    SERVER_CONTROL_ACTION_RESPONSE_CREATE, // generate after control_text, see control_response
    SERVER_CONTROL_ACTION_RESPONSE_CANCEL, // stop the response being generated
    SERVER_CONTROL_ACTION_CLEAR,           // drop the conversation
};

// a response of a realtime conversation
struct server_control_response {
    mtmd_helper_gen_audio_out_mode out_mode  = MTMD_HELPER_GEN_AUDIO_OUT_AUTO;
    common_params_sampling         sampling;       // of the text tokens: tool call grammar and preserved tokens
    int32_t                        n_predict = -1; // text tokens and audio frames, -1: until the context is full
    std::string                    lang;           // empty: model default
    std::string                    voice;          // empty: model default
};

struct task_params {
    bool stream          = false;
    bool include_usage   = false;
    bool cache_prompt    = true; // remember the prompt to avoid reprocessing all prompt
    bool return_tokens   = false;
    bool return_progress = false;

    int32_t sse_ping_interval = 30; // seconds between SSE comment pings while the stream stays silent, -1 disables

    int32_t n_keep    =  0; // number of tokens to keep from initial prompt
    int32_t n_discard =  0; // number of tokens after n_keep that may be discarded when shifting context, 0 defaults to half
    int32_t n_predict = -1; // new tokens to predict
    int32_t n_indent  =  0; // minimum line indentation for the generated text in number of whitespace characters
    int32_t n_cmpl    =  1; // number of completions to generate from this prompt

    int32_t n_cache_reuse = 0; // min chunk size to attempt reusing from the cache via KV shifting (0 = disabled)

    int64_t t_max_prompt_ms  = -1; // TODO: implement
    int64_t t_max_predict_ms = -1; // if positive, limit the generation phase to this time limit

    std::map<int, float> lora; // mapping adapter ID -> scale

    std::vector<std::string> antiprompt;
    std::vector<std::string> response_fields;

    bool timings_per_token   = false;
    bool post_sampling_probs = false;

    struct common_params_sampling sampling;
    struct common_params_speculative speculative;

    // [spec-copy] the OpenAI `prediction` content, tokenized; seeds the copy drafter when --spec-copy is on
    llama_tokens prediction;

    // response formatting
    bool               verbose  = false;
    task_response_type res_type = TASK_RESPONSE_TYPE_NONE;
    std::string        oaicompat_model;
    std::string        oaicompat_cmpl_id;

    // realtime control (SERVER_TASK_TYPE_CONTROL)
    server_control_action control_action = SERVER_CONTROL_ACTION_NONE;
    std::string           control_cmpl_id;
    std::vector<float>    control_audio; // PCM F32 samples for SERVER_CONTROL_ACTION_AUDIO_APPEND
    std::string           control_text;  // raw text, special tokens are parsed
    server_control_response control_response;

    // reported in generation_settings, parsing itself is owned by the chat session
    common_chat_format      chat_format      = COMMON_CHAT_FORMAT_CONTENT_ONLY;
    common_reasoning_format reasoning_format = COMMON_REASONING_FORMAT_NONE;

    // message spans for checkpointing
    common_chat_msg_spans message_spans;

    // Embeddings
    int32_t embd_normalize = 2; // (-1=none, 0=max absolute int16, 1=taxicab, 2=Euclidean/L2, >2=p-norm)

    json format_logit_bias(const std::vector<llama_logit_bias> & logit_bias) const;
    json to_json(bool only_metrics = false) const;
};

// struct for tracking the state of a task (e.g., for streaming)
struct task_result_state {
    // tracking diffs for partial tool calls
    std::vector<common_chat_msg_diff> diffs;
    common_chat_session chat_session; // owns all parsing for this generation
    common_chat_msg chat_msg;
    common_chat_msg chat_msg_prev; // the message before the last update, kept so its buffers are reused
    std::vector<std::string> generated_tool_call_ids;
    std::unordered_set<size_t> sent_tool_call_names;

    // for OpenAI Responses and Anthropic streaming API:
    // track output item / content block state across chunks
    bool thinking_block_started = false;
    bool text_block_started = false;

    // transcriptions API: true if a non-space char was sent
    bool asr_text_started = false;

    // for OpenAI Responses streaming API
    bool oai_resp_created = false;
    const std::string oai_resp_id;
    const std::string oai_resp_reasoning_id;
    const std::string oai_resp_message_id;
    std::string oai_resp_fc_id; // function call ID for current args delta

    task_result_state(common_chat_session session = {});
    task_result_state(task_result_state &&) = default;
    ~task_result_state();

    // parse partial tool calls and update the internal state
    const common_chat_msg & update_chat_msg(
        const common_chat_input & added,
        bool is_partial,
        std::vector<common_chat_msg_diff> & diffs,
        bool filter_tool_calls = false);

  private:
    // [chat-delta] LLAMA_SERVER_CHAT_DELTA: diff the parser's message against chat_msg and append only the change
    bool update_chat_msg_delta(const common_chat_msg & new_msg, bool is_partial, std::vector<common_chat_msg_diff> & diffs);
    std::vector<common_chat_msg_diff> raw_diffs; // before the tool-call filter
};

// [queue-pos] what a streaming request's HTTP thread reads while it waits for a seat. The loop writes it, the HTTP
// thread reads it without a lock; one per request, allocated before the task is posted
enum server_task_phase {
    SERVER_TASK_PHASE_WAITING   = 0,
    SERVER_TASK_PHASE_RESTORING = 1,   // its saved state is being read or installed
    SERVER_TASK_PHASE_SEATED    = 2,
};

struct server_task_watch {
    std::atomic<int>     phase{SERVER_TASK_PHASE_WAITING};
    std::atomic<int>     tier{0};      // 0 none, 1 ram, 2 disk, 3 peer
    std::atomic<int64_t> done{0};      // restore progress, tokens
    std::atomic<int64_t> total{0};

    void restoring(int t, int64_t d, int64_t n) {
        tier.store(t, std::memory_order_relaxed);
        total.store(n, std::memory_order_relaxed);
        done.store(d, std::memory_order_relaxed);
        if (phase.load(std::memory_order_relaxed) != SERVER_TASK_PHASE_SEATED) {
            phase.store(SERVER_TASK_PHASE_RESTORING, std::memory_order_release);
        }
    }

    static const char * tier_name(int t) {
        switch (t) {
            case 1:  return "ram";
            case 2:  return "disk";
            case 3:  return "peer";
            default: return "none";
        }
    }
};

// [queue-since] the arrival key the queue orders arrivals by: the effective arrival time, then the defer sequence
// as a tie-break that survives a re-defer. An undeferred task (seq -1) is the newest arrival of its millisecond
struct server_task_arrival {
    int64_t ms  = 0;
    int     seq = -1;

    int seq_key() const { return seq < 0 ? std::numeric_limits<int>::max() : seq; }

    bool operator<(const server_task_arrival & o) const {
        return ms != o.ms ? ms < o.ms : seq_key() < o.seq_key();
    }
    bool operator<=(const server_task_arrival & o) const { return !(o < *this); }
};

struct server_req_unit;

// [wait-event] what a launch deferred on a wait waits for, and the event counters when it was deferred. It
// is looked at again only when one of these changed or its own bound passed (server_context::wait_changed)
enum : uint8_t {
    WAIT_EV_RELEASE      = 1 << 0,  // a seat was released
    WAIT_EV_CELLS        = 1 << 1,  // pool cells were freed
    WAIT_EV_WRITE        = 1 << 2,  // a write landed
    WAIT_EV_ARENA        = 1 << 3,  // state arena room came back
    WAIT_EV_PEER         = 1 << 4,  // a peer record appeared or went away
    WAIT_EV_FETCH        = 1 << 5,  // the read this task waits for landed
    WAIT_EV_RELEASE_DONE = 1 << 6,  // a release drain finished or gave up
};

struct server_task {
    int id = -1; // to be filled by server_queue

    // TODO @ngxson : remove this field and implement a mapping task_id -> idx in the response_reader
    size_t index = 0; // used when there are multiple prompts (batch request)

    // used by SERVER_TASK_TYPE_CANCEL
    int id_target = -1;
    int id_slot   = -1;

    // used by parallel sampling (multiple completions from same prompt)
    int id_parent  = -1;
    // temporary store of child tasks for scheduling
    // note: accessing to elements is invalid after the task is moved to server_slot
    std::vector<server_task> child_tasks;
    // if set on a parent, the children have their own prompt and only share its first n_tokens_shared tokens
    int32_t n_tokens_shared = 0;

    // used by SERVER_TASK_TYPE_INFERENCE
    task_params   params;
    server_tokens tokens;

    // [respell] the prompt arrived as token ids rather than as text, so it is used exactly as sent: a client that
    // named the tokens itself is not asking for a tokenizer's opinion of them
    bool prompt_ids = false;

    // used by SERVER_TASK_TYPE_CACHE_PROBE: the posted body carried media. The answer's media flag comes from
    // the handler that saw the body, not from the token list: the no-projector fallback counts media parts as
    // placeholders and carries no media map to read it back from
    bool cache_probe_media = false;
    // [lora-id] probe under this adapter config instead of the one params.lora names
    bool           cache_probe_lora_set = false;
    server_lora_id cache_probe_lora;

    // [delta] SERVER_TASK_TYPE_CACHE_PROBE: find the record of this response id in every tier instead of probing
    std::string delta_lookup_id;
    // [delta] SERVER_TASK_TYPE_CACHE_PROBE: pin the checkpoint at this depth of this token list until the delta
    // turn restores it (delta_pin_id names the pin in the server's registry)
    int32_t  delta_pin_depth = 0;
    uint64_t delta_pin_id    = 0;
    // [delta-peer] list the peers before the lookup, past their rate limit
    bool        delta_lookup_refresh = false;
    // [delta-peer] record files a peer named in its flush (its "dir" and "name"): read and indexed before the lookup,
    // so a record this box's own listing of the peers does not carry is still found
    std::vector<std::string> delta_lookup_from;
    // [delta-peer] a peer was sent this id: write the state that carries it, answer where it is
    std::string delta_flush_id;

    // [delta] the record of this task's response: the seat takes it when the response finishes
    std::shared_ptr<server_delta_link> delta_link;

    // only used by CLI, this allow tokenizing CLI inputs on server side
    // we need this because mtmd_context and vocab are not accessible outside of server_context
    bool                    cli = false;
    std::string             cli_prompt;
    std::vector<raw_buffer> cli_files;

    server_task_type type;

    // [queue-cap] bytes this task holds while it waits in a queue, counted against --task-queue-mib
    size_t queue_bytes = 0;

    // used by SERVER_TASK_TYPE_SLOT_SAVE, SERVER_TASK_TYPE_SLOT_RESTORE, SERVER_TASK_TYPE_SLOT_ERASE
    struct slot_action {
        int id_slot;
        std::string filename;
        std::string filepath;
    };
    slot_action slot_action;

    // used by SERVER_TASK_TYPE_METRICS
    bool metrics_reset_bucket = false;

    // [admission] what serving this task costs, from where its conversation's state lives. -1 is unstamped:
    // a server that is not ranking does not price anything (see server_queue::pop_deferred_task)
    int     residency     = -1;
    // [queue-since] the arrival the queue orders by and counts age from: the FIRST defer stamps it (server_queue::defer),
    // and a request resent with X-Queue-Since carries its original enqueue time here instead
    int64_t t_deferred_ms = 0;
    int     defer_seq     = -1;  // arrival order among deferred tasks, kept across a re-defer
    // [mover] the record this task is waiting to have read (0 = none). The queue will not move it to the main
    // queue until that read is done, so the task that was popped is the task whose bytes arrived
    uint64_t fetch_key    = 0;

    // [eta] the time to first token predicted when the loop first saw this task, and what it was priced from
    int64_t eta_t_us      = 0;       // when, 0 not yet
    float   eta_ms        = -1.0f;   // from arrival; < 0 not known
    float   eta_start_ms  = 0.0f;    // seated with its cells
    float   eta_seat_ms   = 0.0f;    // a seat alone
    float   eta_restore_ms = 0.0f;
    float   eta_prefill_ms = 0.0f;
    float   eta_fixed_ms  = 0.0f;
    int32_t eta_ahead     = 0;
    int32_t eta_cached    = 0;       // tokens it restores
    int32_t eta_lookup_us = 0;       // what finding them cost the loop
    // [delta] the tier a delta turn ran from, and for "partial" the depth restored and the gap prefilled
    std::string delta_hit;
    int32_t     delta_depth = -1;
    int32_t     delta_gap   = -1;
    // [delta-media] the prompt holds a media chunk with no supply (no bytes, no tower rows, no file): it cannot be
    // prefilled, so a restore wait for it never times out into one - it waits for room or fails the turn to a resend.
    // `restore_floor`: the token index a restore must reach to have every such chunk in the KV
    bool        must_restore = false;
    int32_t     restore_floor = 0;
    uint8_t eta_src       = 0;       // eta_src

    // [pool-restore-wait] absolute ms until which a launch refused pool cells waits for them (0 = not waiting).
    // The queue retries it when the bound passes: restore if the pool has room by then, prefill if it has not
    // (see --pool-restore-wait-ms)
    int64_t restore_wait_deadline_ms = 0;

    // [pool-restore-wait] when that wait was armed, for the landed and timed-out lines. The budget itself
    // lives on the conversation's cache entry - see restore_wait_spent
    int64_t restore_wait_started_ms = 0;
    // [arena] when the record first found no room in the state arena: the restore wait's bound runs from here
    int64_t arena_wait_started_ms = 0;
    int64_t arena_wait_cap_ms     = 0;   // [restore-priced-exit] its bound, priced when it was armed

    // [backfill] the cells the waiting restore needs free to launch: its reservation
    size_t restore_wait_need = 0;
    // [priced-pause] when the head's priced bound falls due and it asks again whether to pause (0 = not armed)
    int64_t pause_recheck_ms = 0;

    // when a launch waiting for cells asks again on its own: its bound, or the pause recheck before it
    int64_t restore_wake_ms() const {
        if (restore_wait_deadline_ms == 0) {
            return 0;
        }
        return pause_recheck_ms != 0 && pause_recheck_ms < restore_wait_deadline_ms ? pause_recheck_ms
                                                                                     : restore_wait_deadline_ms;
    }

    // [io-wait] LLAMA_SERVER_IO_WAIT_SKIP: what holds this launch is bytes moving - a read on the mover, or a write
    // it owes landing - not pool cells. It is not the head of the line and holds no reservation while it waits
    bool io_wait = false;
    // [restore-priced-exit] the passes of the loop this wait has gone without the shortfall shrinking, and the
    // shortfall it saw last time. The stall detector behind the priced bound: a wait that is not closing is over
    // whatever the clock says, and a wait whose price could not be computed still ends here
    size_t  restore_wait_stall_passes = 0;
    size_t  restore_wait_stall_need   = 0;
    // [wait-event] what this deferred launch waits for and the counters it saw at defer time
    uint8_t  wait_events            = 0;
    bool     wait_armed             = false;  // deferred on a wait: relaunch on an event only
    uint64_t wait_seen_release      = 0;
    size_t   wait_seen_free         = 0;
    uint64_t wait_seen_landed       = 0;
    size_t   wait_seen_arena        = 0;
    uint64_t wait_seen_peer         = 0;
    uint64_t wait_seen_release_done = 0;
    uint64_t restore_wait_stall_pass0 = 0;    // [restore-priced-exit] pass the shortfall last shrank
    uint64_t restore_wait_stall_due   = 0;    // [restore-priced-exit] pass the stall bound falls due, 0 = none
    bool     restore_wait_stall_fired = false; // [restore-priced-exit] popped at its stall bound, not relaunched yet
    bool     restore_wait_priced_out  = false; // [restore-priced-exit] price passed, held: its prefill had no room
    bool     restore_wait_overdue     = false; // [zero-reprefill] its bound passed with the state still saved: it
                                               // keeps waiting, and the priced pause no longer waits on the forecast
    uint64_t wait_seen_rescan       = 0;      // [wait-event] the idle rescan generation at defer time

    // [hint] what the harness knows and the graph cannot: the class of work this request is, whether a
    // person is waiting on its output, and when this conversation's next turn is expected. Private to a
    // harness that opted in (docs/HARNESS-HINTS.md); an absent hint, or one this server does not know,
    // leaves every one of these at its default and the request is served exactly as before.
    bool    has_hint       = false; // a body carried x_hint: the one thing that turns admission ranking on
    int     lane           = 1;     // 0 interactive (a person is waiting on this answer), 1 result (a job's
                                    // result feeding the next turn), 2 background (a fold, a title, a probe)
    bool    human_waiting  = false; // somebody is watching this one stream, not just waiting for its end
    int64_t next_turn_at   = -1;    // absolute ms when this conversation's next turn is expected: 0 not soon,
                                    // > 0 that instant, -1 unknown. An absolute instant expires by itself

    // [priority] the class of prefill work this request asked for: 0 interactive, 1 batch, from the
    // X-Llama-Priority header or the "priority" body field. Absent is interactive, so only an explicit
    // demotion loses anything, and only --prefill-priority reads this at all
    int     priority       = 0;

    // [rt-trace] when the request arrived (before the HTTP admission gate), and the salted hash of its X-Session-Id
    // (empty: none)
    int64_t     t_arrive_us = 0;
    int64_t     t_gate_us   = 0;   // [admit] of the wait from t_arrive_us to the seat, the part spent at the gate
    int64_t     t_restoring_us = 0; // [latency] first restoring mark of this task, 0 when it has none yet

    // [queue-pos] set for a streaming request: the loop marks restore progress and the seat here
    std::shared_ptr<server_task_watch> watch;
    // [req-metrics] this task's unit in the request account, null for tasks not tied to an HTTP request
    std::shared_ptr<server_req_unit> runit;
    std::string trace_key;

    // [shard] X-Cache-Owner: the base URL of the box the router says holds this conversation. A local miss lists
    // that peer at once instead of waiting out --cache-tier-peer-refresh-ms
    std::string cache_owner;
    // [eta-data] X-Llama-Req-Id: the router's id of this request, the dataset's join key with requests.jsonl
    std::string router_req;
    // [shard] X-Cache-Takeover: 1 - become the writer of the conversation restored from that owner
    bool cache_takeover = false;

    // [session-release] X-Session-Id as sent, the conversation this request belongs to. For
    // SERVER_TASK_TYPE_SESSION_RELEASE, the session to drop, and whether its preamble entries stay
    std::string session_id;
    bool        session_keep_preamble = false;

    // used by SERVER_TASK_TYPE_DECISION
    // where to read the model output of each option, exactly one of the two lists is used
    struct decision {
        std::vector<llama_token> labels;       // logits of these tokens, at the last prompt token
        std::vector<int32_t>     label_groups; // if set, number of labels per output, the output is their max
        std::vector<int32_t>     label_pos;    // if set, prompt position of each output, else the last token
        std::vector<int32_t>     markers;      // embeddings[column] at these prompt positions
        int32_t                  column = 0;
        // if set, embeddings is [q | k], and the output is instead the scaled dot product of q[pointer] and k[marker]
        int32_t                  pointer = -1;
        // if set, the prompt must be the only sequence of its batch
        bool                     no_batching = false;

        // if set, the outputs are the pooled embeddings of the sequence, one score per class
        bool                     pooled = false;

        // first prompt position that is read, -1 if none
        int32_t pos_first() const {
            int32_t pos = pointer;
            for (const int32_t marker : markers) {
                pos = pos < 0 ? marker : std::min(pos, marker);
            }
            for (size_t i = 0; i < span.size(); i++) {
                if (span[i] != 0) {
                    return pos < 0 ? (int32_t) i : std::min(pos, (int32_t) i);
                }
            }
            return pos;
        }

        // joint head: span id of each prompt token, see llama_batch_ext_set_pool_span()
        std::vector<int32_t> span;
        // llama_pool_span_type of span k at index k - 1
        std::vector<int32_t> span_types;

        // one value per prompt token, see llama_batch_ext_set_attn_scope()
        std::vector<int32_t> attn_scope;
    };
    decision decision;

    // used by SERVER_TASK_TYPE_EMBEDDING with pool_groups
    struct pool {
        std::vector<int32_t>              span;   // span id of each prompt token, 0 = none, see llama_batch_ext_set_pool_span()
        std::vector<std::vector<int32_t>> groups; // span ids of each output
    };
    pool pool;

    // used by SERVER_TASK_TYPE_SET_LORA
    std::map<int, float> set_lora; // mapping adapter ID -> scale

    // used by SERVER_TASK_TYPE_TTS
    mtmd_helper::gen_audio::inp tts_inp;

    server_task() = default;

    server_task(server_task_type type) : type(type) {}

    int32_t n_tokens() const {
        return tokens.size();
    }

    // [queue-since] the arrival time ordering reads; a task not yet deferred is a fresh arrival
    int64_t arrive_ms() const {
        return t_deferred_ms > 0 ? t_deferred_ms : ggml_time_ms();
    }

    server_task_arrival arrival_key() const {
        return { arrive_ms(), defer_seq };
    }

    bool need_embd() const {
        switch (type) {
            case SERVER_TASK_TYPE_EMBEDDING:
            case SERVER_TASK_TYPE_RERANK:
                return true;
            case SERVER_TASK_TYPE_DECISION:
                return !decision.markers.empty() || !decision.span.empty() || decision.pooled;
            default:
                return false;
        }
    }

    bool need_logits() const {
        switch (type) {
            case SERVER_TASK_TYPE_COMPLETION:
            case SERVER_TASK_TYPE_INFILL:
            case SERVER_TASK_TYPE_TRANSCRIBE_RT:
                return true;
            case SERVER_TASK_TYPE_DECISION:
                return !decision.labels.empty();
            default:
                return false;
        }
    }

    bool need_sampling() const {
        switch (type) {
            case SERVER_TASK_TYPE_COMPLETION:
            case SERVER_TASK_TYPE_INFILL:
            case SERVER_TASK_TYPE_TTS:
            case SERVER_TASK_TYPE_TRANSCRIBE_RT:
                return true;
            default:
                return false;
        }
    }

    // utility function
    static std::unordered_set<int> get_list_id(const std::vector<server_task> & tasks) {
        std::unordered_set<int> ids(tasks.size());
        for (size_t i = 0; i < tasks.size(); i++) {
            ids.insert(tasks[i].id);
            for (auto & child : tasks[i].child_tasks) {
                ids.insert(child.id);
            }
        }
        return ids;
    }

    void apply_chat_session(const common_chat_session & session) {
        if (!session.has_template()) {
            return;
        }

        session.apply_sampling(params.sampling);
        params.chat_format = session.format();
        params.antiprompt.insert(params.antiprompt.end(), session.additional_stops().begin(), session.additional_stops().end());
        // the session's own spans come from the template's render of the user turns and work for every template;
        // the delimiters are only produced by the differential autoparser, so they are the fallback
        params.message_spans = session.message_spans();
        if (params.message_spans.spans.empty()) {
            params.message_spans = tokens.find_message_spans(session.message_delimiters());
        }
    }

    void add_child(int id_parent, int id_child) {
        server_task copy;

        copy.id        = id_child;
        copy.id_parent = id_parent;
        copy.params    = params;
        copy.type      = type;
        copy.tokens    = tokens.clone(/* with_data */ true);
        copy.id_slot   = -1; // child tasks cannot specify slot

        // use different sampling seed for each child
        // note: https://github.com/ggml-org/llama.cpp/pull/18700#discussion_r2675115723
        if (copy.params.sampling.seed != LLAMA_DEFAULT_SEED) {
            copy.params.sampling.seed += (uint32_t)child_tasks.size() + 1;
        }

        child_tasks.push_back(std::move(copy));
    }

    bool is_parent() const {
        return child_tasks.size() > 0;
    }

    bool is_child() const {
        return id_parent != -1;
    }

    // embedding and rerank tasks always process their whole prompt, their state is never reused
    bool is_stateless() const {
        return type == SERVER_TASK_TYPE_EMBEDDING || type == SERVER_TASK_TYPE_RERANK;
    }

    // [drain] a task the model computes for, the kinds process_single_task() seats: everything else only reads or steers
    bool is_work() const {
        switch (type) {
            case SERVER_TASK_TYPE_COMPLETION:
            case SERVER_TASK_TYPE_EMBEDDING:
            case SERVER_TASK_TYPE_RERANK:
            case SERVER_TASK_TYPE_DECISION:
            case SERVER_TASK_TYPE_INFILL:
            case SERVER_TASK_TYPE_TRANSCRIBE_RT:
            case SERVER_TASK_TYPE_REALTIME:
            case SERVER_TASK_TYPE_TTS:
                return true;
            default:
                return false;
        }
    }
};

struct result_prompt_progress {
    int32_t total = 0;
    int32_t cache = 0;
    int32_t processed = 0;
    int64_t time_ms = 0;

    // [queue-pos] the prefill's ETA from its own rate: tokens it computed (not the cached ones) per ms. -1: none yet
    int64_t eta_ms() const {
        const int64_t computed = (int64_t) processed - cache;
        return computed > 0 && time_ms > 0
            ? (int64_t) ((double) std::max<int64_t>(0, (int64_t) total - processed) * (double) time_ms / (double) computed)
            : -1;
    }

    json to_json() const;
};

struct server_task_result {
    int id           = -1;
    int id_slot      = -1;

    // TODO @ngxson : remove this field and implement a mapping task_id -> idx in the response_reader
    size_t index = 0; // to be used for batched tasks

    virtual bool is_error() {
        // only used by server_task_result_error
        return false;
    }
    virtual bool is_stop() {
        // only used by server_task_result_cmpl_*
        return true;
    }
    virtual void update(task_result_state &) {
        // only used by server_task_result_cmpl_*
    }
    virtual json to_json() = 0;

    // [sse] appends the OpenAI chat stream events of this result to out, the bytes format_oai_sse(to_json()) gives,
    // without building JSON. False when the result needs the JSON path (another format, logprobs, verbose)
    virtual bool write_sse_oaicompat_chat(std::string & out) {
        (void) out;
        return false;
    }

    virtual ~server_task_result() = default;
    virtual server_task_result * clone() const {
        GGML_ABORT("not implemented for this task type");
    }

    // [result-cap] bytes this result's buffers hold, for the per-task result queue budget
    size_t queued_bytes = 0;
    virtual size_t bytes_held() const {
        return sizeof(server_task_result);
    }

    // called when the last owner lets go; a type that keeps its objects for reuse takes this one back
    virtual void recycle() {
        delete this;
    }
};

struct server_task_result_deleter {
    server_task_result_deleter() = default;
    // so a unique_ptr from make_unique converts
    template <typename T>
    server_task_result_deleter(const std::default_delete<T> &) noexcept {}

    void operator()(server_task_result * r) const {
        if (r) {
            r->recycle();
        }
    }
};

// using shared_ptr for polymorphism of server_task_result
using server_task_result_ptr = std::unique_ptr<server_task_result, server_task_result_deleter>;

struct completion_token_output {
    llama_token tok;
    float prob;
    std::string text_to_send;
    struct prob_info {
        llama_token tok;
        std::string txt;
        float prob;
    };
    std::vector<prob_info> probs;

    json to_json(bool post_sampling_probs) const;

    static json probs_vector_to_json(const std::vector<completion_token_output> & probs, bool post_sampling_probs);

    static float logarithm(float x);

    static std::vector<unsigned char> str_to_bytes(const std::string & str);

};

struct server_task_result_cmpl_final : server_task_result {
    common_chat_input content;
    llama_tokens tokens;

    // [delta-durable] the turn's state did not reach a disk in time: its id is not handed out
    bool delta_not_durable = false;

    bool stream;
    bool include_usage;
    server_slot_stats stats;
    std::string prompt;

    bool truncated;
    int32_t n_decoded;
    int32_t n_prompt_tokens;
    int32_t n_prompt_tokens_cache;
    int32_t n_tokens_cached;
    bool has_new_line;
    std::string stopping_word;
    stop_type stop = STOP_TYPE_NONE;
    bool drop_cut_calls = false;

    bool post_sampling_probs;
    std::vector<completion_token_output> probs_output;
    std::vector<std::string>  response_fields;

    task_params generation_params;

    // response formatting
    bool               verbose  = false;
    task_response_type res_type = TASK_RESPONSE_TYPE_NONE;
    std::string        oaicompat_model;
    std::string        oaicompat_cmpl_id;
    common_chat_msg    oaicompat_msg; // to be populated by update()

    std::vector<common_chat_msg_diff> oaicompat_msg_diffs; // to be populated by update()
    bool is_updated = false;

    // for OpenAI Responses API
    std::string oai_resp_id;
    std::string oai_resp_reasoning_id;
    std::string oai_resp_message_id;

    virtual bool is_stop() override {
        return true; // in stream mode, final responses are considered stop
    }

    size_t bytes_held() const override;

    virtual json to_json() override;

    virtual void update(task_result_state & state) override {
        is_updated = true;
        oaicompat_msg = state.update_chat_msg(content, false, oaicompat_msg_diffs);
        if (drop_cut_calls && !stream) {
            drop_unparsed_tool_calls();
        }

        oai_resp_id = state.oai_resp_id;
        oai_resp_reasoning_id = state.oai_resp_reasoning_id;
        oai_resp_message_id = state.oai_resp_message_id;
    }

    void drop_unparsed_tool_calls();

    json to_json_non_oaicompat();

    json usage_json_oaicompat();

    json to_json_oaicompat();

    json to_json_oaicompat_chat();

    json to_json_oaicompat_chat_stream();

    json to_json_oaicompat_resp();

    json to_json_oaicompat_resp_stream();

    json to_json_oaicompat_asr();

    json to_json_anthropic();

    json to_json_anthropic_stream();

    bool write_sse_oaicompat_chat(std::string & out) override;
};

struct server_task_result_cmpl_partial : server_task_result {
    common_chat_input content;
    llama_tokens      tokens;

    int32_t n_decoded;
    int32_t n_prompt_tokens;
    int32_t n_prompt_tokens_cache;

    bool post_sampling_probs;
    bool is_progress = false;
    bool is_begin = false; // whether to send 200 status to HTTP client (begin of SSE stream)
                           // ref: https://github.com/ggml-org/llama.cpp/pull/23884
    bool audio_commit_drained = false; // realtime: non-final commit has fully decoded
    completion_token_output prob_output;
    server_slot_stats stats;
    result_prompt_progress progress;

    // response formatting
    bool               verbose  = false;
    task_response_type res_type = TASK_RESPONSE_TYPE_NONE;
    std::string        oaicompat_model;
    std::string        oaicompat_cmpl_id;
    std::vector<common_chat_msg_diff> oaicompat_msg_diffs; // to be populated by update()
    bool is_updated = false;

    // Streaming state copied from task_result_state for this chunk
    bool thinking_block_started = false;
    bool text_block_started     = false;
    bool asr_text_started       = false;

    // for OpenAI Responses API
    bool oai_resp_created = false;
    std::string oai_resp_id;
    std::string oai_resp_reasoning_id;
    std::string oai_resp_message_id;
    std::string oai_resp_fc_id;

    // for Anthropic API: track if any reasoning content has been generated
    bool anthropic_has_reasoning = false;

    virtual bool is_stop() override {
        return false; // in stream mode, partial responses are not considered stop
    }

    size_t bytes_held() const override;

    virtual void update(task_result_state & state) override;

    virtual json to_json() override;

    // [sse] one of these per streamed token and seat: they come from a free list and go back to it with their
    // buffers, so a steady stream does not allocate them. A taken result starts out as a default-built one
    static std::unique_ptr<server_task_result_cmpl_partial, server_task_result_deleter> acquire();
    void recycle() override;

    json to_json_non_oaicompat();

    json to_json_oaicompat();

    json to_json_oaicompat_chat();

    json to_json_oaicompat_resp();

    json to_json_oaicompat_asr();

    json to_json_anthropic();

    bool write_sse_oaicompat_chat(std::string & out) override;
};

struct server_task_result_embd : server_task_result {
    std::vector<std::vector<float>> embedding;

    int32_t n_tokens;

    // response formatting
    task_response_type res_type = TASK_RESPONSE_TYPE_NONE;

    size_t bytes_held() const override;

    virtual json to_json() override;

    json to_json_non_oaicompat();

    json to_json_oaicompat();
};

// one event of a realtime conversation: text and audio of the response being generated, or its end
struct server_task_result_realtime : server_task_result {
    common_chat_input  content;             // the text with its token
    std::vector<float> audio;               // PCM F32 at the sample rate of mtmd_gen_audio_get_info()
    bool               response_done = false;
    bool               cancelled     = false;
    int32_t            n_decoded     = 0;

    size_t bytes_held() const override;

    virtual bool is_stop() override {
        return false; // the session ends when the client leaves, the task is cancelled then
    }

    virtual json to_json() override;
};

struct server_task_result_tts : server_task_result {
    std::string audio; // raw bytes for this chunk (WAV or PCM, per request's out_type)
    int32_t     sample_rate = 0;
    bool        final = false; // true for the last chunk of a request

    size_t bytes_held() const override;

    virtual bool is_stop() override { return final; }

    virtual json to_json() override;
};

struct server_task_result_rerank : server_task_result {
    float score = -1e6;

    int32_t n_tokens;

    virtual json to_json() override;
};

struct server_task_result_decision : server_task_result {
    std::vector<float> scores; // one raw model output per option

    int32_t n_tokens;

    size_t bytes_held() const override;

    virtual json to_json() override;
};

struct server_task_result_error : server_task_result {
    error_type err_type = ERROR_TYPE_SERVER;
    std::string err_msg;

    // for ERROR_TYPE_EXCEED_CONTEXT_SIZE
    int32_t n_prompt_tokens = 0;
    int32_t n_ctx           = 0;

    size_t bytes_held() const override;

    virtual bool is_error() override {
        return true;
    }

    virtual json to_json() override;
};

// used by /metrics API
struct server_task_result_metrics : server_task_result {
    // these are immediate stats, not accumulated (server_metrics is cumulative)
    int n_processing_slots = 0;
    int n_tasks_deferred = 0;

    // the pool's size and the cells its sequences hold, taken from the atomics the loop publishes
    uint32_t pool_size = 0;
    uint32_t pool_cells_held = 0;

    // [priority] prompt tokens not yet prefilled, split by the class the request asked for
    int64_t prefill_queued_interactive = 0;
    int64_t prefill_queued_batch       = 0;

    server_metrics metrics;

    // all zeros when the disk prompt cache is disabled
    server_prompt_cache_disk_stats cache_disk;

    virtual json to_json() override;

    struct metric_item {
        std::string name;
        std::string description;
        double value; // prometheus values are always float64
    };
    std::string to_metrics();
};

// used by /slots API
struct server_task_result_slots : server_task_result {
    int n_idle_slots = 0;

    // the pool's size and the cells its sequences hold, taken from the atomics the loop publishes
    uint32_t pool_size = 0;
    uint32_t pool_cells_held = 0;

    // while we can also use std::vector<server_slot> this requires copying the slot object which can be quite messy
    // therefore, we use json to temporarily store the slot.to_json() result
    json slots_data = json::array();

    size_t bytes_held() const override;

    virtual json to_json() override;
};

// [probe] the answer to POST /v1/cache/probe: what a request would find, per tier
struct server_task_result_cache_probe : server_task_result {
    json data = json::object();

    // [delta] the record a delta_lookup_id asked for, with its tokens; nullptr when no tier holds it
    std::shared_ptr<server_delta_record> delta;
    // [lora-id] the adapter config of the state that carries the record, and the one the asking request runs under
    server_lora_id delta_lora;
    server_lora_id req_lora;

    size_t bytes_held() const override;

    virtual json to_json() override;
};

// [session-release] what DELETE /v1/sessions/<id> dropped on the loop. lineage is filled by the route
struct server_task_result_session_release : server_task_result {
    int    seats        = 0;
    int    ram_entries  = 0;
    int    disk_records = 0;
    int    lineage      = 0;
    size_t cells        = 0;
    size_t bytes_freed  = 0;
    bool   deferred     = false;

    virtual json to_json() override {
        return json {
            { "seats",        seats },
            { "ram_entries",  ram_entries },
            { "disk_records", disk_records },
            { "lineage",      lineage },
            { "bytes_freed",  bytes_freed },
            { "deferred",     deferred },
            { "cells",        cells },
        };
    }
};

struct server_task_result_slot_save_load : server_task_result {
    std::string filename;
    bool is_save; // true = save, false = load

    size_t n_tokens;
    size_t n_bytes;
    double t_ms;

    virtual json to_json() override;
};

struct server_task_result_slot_erase : server_task_result {
    size_t n_erased;

    virtual json to_json() override;
};

struct server_task_result_control : server_task_result {
    bool        success = false;
    std::string message; // optional detail when success is false

    virtual json to_json() override {
        json out = json { { "success", success } };
        if (!message.empty()) {
            out["message"] = message;
        }
        return out;
    }
};

struct server_task_result_get_lora : server_task_result {
    struct lora {
        common_adapter_lora_info info;
        std::string  alora_invocation_string;
        llama_tokens alora_invocation_tokens;
    };
    std::vector<lora> loras;

    virtual json to_json() override;
};

struct server_task_result_apply_lora : server_task_result {
    virtual json to_json() override;
};

// used exclusively by router mode
struct server_task_result_router : server_task_result {
    json data;
    size_t bytes_held() const override;
    virtual json to_json() override { return data; }
    virtual server_task_result * clone() const override {
        return new server_task_result_router(*this);
    }
};

// [result-cap] diagnostics of the process-lifetime result pools (metrics and tests)
void server_result_pool_stats(size_t & partial_entries, size_t & partial_bytes, size_t & partial_cap_bytes,
                              size_t & msg_entries, size_t & msg_bytes, size_t & msg_cap_bytes);

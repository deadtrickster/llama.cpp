#pragma once

// [ingest] request bodies through a fixed receive ring, a resumable structural scanner and a byte-level prefix
// match against the previous body of the same conversation.

#include "common.h"
#include "chat.h"
#include "json.h"

#include <cstddef>
#include <cstdint>
#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

// Magic ring: one memfd mapped twice back to back, so any span up to the capacity is contiguous.
struct ingest_ring {
    char *   base = nullptr;
    size_t   cap  = 0;
    size_t   page = 4096;
    size_t   touched = 0; // bytes written to the ring since the last release_pages()
    uint64_t head = 0; // next write, monotonic
    uint64_t tail = 0; // oldest byte still held

    ingest_ring() = default;
    ingest_ring(const ingest_ring &) = delete;
    ingest_ring & operator=(const ingest_ring &) = delete;
    ~ingest_ring();

    bool init(size_t bytes);

    size_t free_bytes() const { return cap - (size_t) (head - tail); }
    char * at(uint64_t pos) const { return base + (pos % cap); }
    // the caller has checked free_bytes()
    void   write(const char * data, size_t n);
    void   release_to(uint64_t pos) { tail = pos; }
    // give back the pages a body wrote: the ring is scratch, so an idle slot holds no shmem
    void   release_pages();
};

// Resumable JSON structural scanner: carries the container stack, string/escape state and the current atom
// across calls, so input can stop at any byte. Builds no values; reports keys and value spans.
struct ingest_scan {
    struct sink {
        virtual ~sink() = default;
        // depth: containers enclosing the value (top-level value is 0)
        virtual void on_value_begin(int depth, uint64_t pos) = 0;
        virtual void on_value_end(int depth, uint64_t end) = 0;
        // an object key at depth; [start, end) includes the quotes
        virtual void on_key(int depth, uint64_t start, uint64_t end, bool escaped) = 0;
    };

    enum state_t : uint8_t {
        S_VALUE,
        S_VALUE_OR_END,
        S_KEY_OR_END,
        S_KEY,
        S_COLON,
        S_COMMA_OR_END,
        S_DONE,
        S_ERROR,
    };
    enum lex_t : uint8_t { L_NONE, L_STRING, L_NUMBER, L_LITERAL };

    static constexpr int MAX_DEPTH = 64;

    uint8_t  stack[MAX_DEPTH]; // '{' or '['
    int      depth = 0;
    state_t  st    = S_VALUE;
    lex_t    lex   = L_NONE;
    bool     str_key = false;
    bool     str_esc_seen = false;
    uint8_t  esc   = 0; // 0, 1 after '\', 2..5 hex digits left
    uint8_t  num   = 0;
    uint8_t  lit_pos = 0;
    uint8_t  lit_len = 0;
    const char * lit = nullptr;
    uint64_t pos   = 0; // absolute offset of the next byte
    uint64_t tok_start = 0;
    const char * error = nullptr;

    void reset(uint64_t at = 0);
    // resume inside the top-level object's array value (e.g. `messages`) after its element n_done: `,` or `]` next
    void resume_in_array(uint64_t at);

    // returns false on a syntax error (error says what)
    bool feed(const char * data, size_t n, sink & s);
    // the input ended: true when one complete top-level value was scanned
    bool finish(sink & s);

    bool done() const { return st == S_DONE && lex == L_NONE; }

  private:
    bool fail(const char * what) { st = S_ERROR; error = what; return false; }
    bool structural(char c, sink & s);
    bool end_number(sink & s);
    void value_done(sink & s, uint64_t end);
};

// fixed per-request tables filled by the scanner
struct ingest_span {
    uint64_t start = 0;
    uint64_t end   = 0;
};

struct ingest_field {
    ingest_span key; // raw, with quotes
    ingest_span val;
};

struct ingest_part {
    uint32_t mark    = 0;   // 0 template text, else the input part's mark
    uint32_t text_off = 0;  // template text: offset into the conversation's template text
    uint32_t text_len = 0;
    uint64_t hash    = 0;   // input parts: hash of the real text
    uint32_t tok_off = 0;   // tokens of the segment this part is in start here
    uint32_t tok_len = 0;   // on a segment's first part: the segment's token count
    uint8_t  seg     = 0;   // the part starts a segment
};

struct ingest_chunk {
    uint32_t end = 0;
    uint64_t h0  = 0;
    uint64_t h1  = 0;
};

// state kept per conversation for the next turn's match
struct ingest_conv {
    std::mutex   mtx;
    std::string  key;
    uint64_t     last_use = 0;
    bool         valid    = false;
    bool         disabled = false; // a verification failed: full path for this conversation
    bool         verified = false; // the first prefix hit was checked against the full path

    std::vector<ingest_chunk> chunks;   // previous body, every <= 4 KiB and at every message end
    std::vector<uint32_t>     msg_end;  // previous body: byte offset after each message

    common_json               pre_fields;  // parsed fields before `messages`, in order
    std::vector<common_json>  stubs;       // per message
    std::vector<uint8_t>      has_media;   // per message

    std::vector<ingest_part>  parts;       // previous prompt
    std::string               tmpl_text;
    llama_tokens              tokens;      // previous prompt tokens

    // message spans of the previous prompt and the message index each one came from
    int32_t              preamble_end = -1;
    int32_t              preamble_msgs = 0; // messages the preamble covered
    std::vector<int32_t> lead_ends;
    int32_t              first_user_idx = -1;
    int32_t              first_user_pos = -1;
    int32_t              last_user_idx  = -1;
    int32_t              last_user_pos  = -1;

    // [ingest-cap] bytes this conversation keeps for the next turn, under cap: the stub DOM and the pre-fields
    // are walked at commit and counted here (their vector capacities alone would miss the tree); est mirrors the
    // whole estimate for the stats route, which reads it without the conversation's lock
    size_t             est_stubs = 0;
    size_t             est_pre   = 0;
    std::atomic_size_t est       = 0;
};

struct ingest_stats {
    uint64_t requests = 0;
    uint64_t hits     = 0;  // prefix matched and the tail path produced the tokens
    uint64_t full     = 0;  // full path (first turn, no key, mismatch at the first message, doubt)
    uint64_t fallback = 0;  // the tail path gave up after the match (stub after divergence, scan error)
    uint64_t verify_ok   = 0;
    uint64_t verify_fail = 0;
    uint64_t bytes_matched = 0;
    uint64_t bytes_scanned = 0;
    uint64_t span_tokenized = 0;  // bytes tokenized to count message spans (verify runs not counted)
    uint64_t span_direct    = 0;  // span offsets that cut a special token and were counted by their own tokenization
    // the last request: path, host time and heap calls (heap calls need the counting shim preloaded)
    uint64_t last_hit    = 0;
    uint64_t last_us     = 0;
    uint64_t last_allocs = 0;
};

// One admitted request: owns a ring for the body's life in the handler, the scan tables, and (when the
// conversation is known) the conversation's lock.
struct ingest_request : ingest_scan::sink {
    ingest_ring * ring = nullptr;
    uint64_t      base = 0;    // ring position of body byte 0
    uint64_t      size = 0;    // bytes received
    uint64_t      expect = 0;  // Content-Length

    ingest_conv * conv = nullptr;
    std::unique_lock<std::mutex> conv_lock;
    std::string   key;       // x-session-id

    // match against conv->chunks while bytes arrive
    bool     matching   = false;
    size_t   match_chunk = 0;    // next chunk to compare
    size_t   match_msgs  = 0;    // messages whose end is inside the matched bytes
    uint64_t snap        = 0;    // matched bytes end here (a message end), 0 when nothing matched
    bool     scanning    = false;
    uint64_t scanned_to  = 0;

    ingest_scan scan;
    bool        scan_ok = true;
    bool        doubt   = false;  // valid JSON the tail path does not handle: full path

    // scanner output
    std::vector<ingest_field> fields;      // top-level fields seen by the scanner, in order
    int                       messages_field = -1;
    std::vector<ingest_span>  msgs;        // spans of the scanned messages (indices start at match_msgs)
    int                       cur_field = -1;
    bool                      in_messages = false;
    bool                      msgs_closed = false;

    // results
    bool tail_mode = false; // matched prefix + scanned tail

    std::string_view view(uint64_t start, uint64_t end) const { return { ring->at(base + start), (size_t) (end - start) }; }
    std::string_view body() const { return view(0, size); }

    void begin(ingest_ring * r, uint64_t content_length, ingest_conv * c);
    void on_bytes();
    void finish();

    // ingest_scan::sink
    void on_value_begin(int depth, uint64_t pos) override;
    void on_value_end(int depth, uint64_t end) override;
    void on_key(int depth, uint64_t start, uint64_t end, bool escaped) override;

    void release();
    ~ingest_request() override;

  private:
    void start_scan(uint64_t from, bool resume);
    void advance_match();
};

// process-wide pieces
struct ingest_config {
    bool   enabled   = false;
    bool   verify    = false;  // compare every request with the full path
    size_t ring_bytes = 0;
    int    n_rings   = 0;
    int    n_convs   = 0;
    // [ingest-cap] what one conversation may keep for its next turn, in bytes (LLAMA_SERVER_INGEST_CONV_BYTES,
    // default 2 rings): a commit past it keeps nothing, so the table is n_convs caps and never unbounded
    size_t conv_cap_bytes = 0;
};

const ingest_config & ingest_get_config();
void ingest_init(const common_params & params);

// a piece of the rendered prompt: an input part, or template text up to the next special token
struct ingest_piece {
    const char * ptr  = nullptr;
    size_t       len  = 0;
    uint32_t     mark = 0;
    bool         cut  = false; // a token segment starts here
};

struct ingest_tokenized {
    std::vector<ingest_piece> pieces; // of the last prompt tokenized, pointing into it
    llama_tokens tokens;
    std::vector<ingest_part> parts;
    std::string tmpl_text;
    std::string seg_text;   // scratch
    size_t n_reused = 0;    // tokens taken from the previous prompt
    size_t n_tokenized = 0; // bytes tokenized
};

// one admitted request's fixed pieces, allocated at startup and reused
struct ingest_slot {
    ingest_ring      ring;
    ingest_request   req;
    ingest_tokenized tok;
    uint64_t         lease = 0; // counts releases: a stale release of a slot that moved on is ignored
};

// blocks until a slot is free; nullptr when closed() turns true
ingest_slot * ingest_acquire_slot(const std::function<bool()> & closed);
void          ingest_release_slot(ingest_slot * s);
// release only if the slot was not released since `lease` was read
void          ingest_release_slot_if(ingest_slot * s, uint64_t lease);
uint64_t      ingest_slot_lease(ingest_slot * s);

// RAII for an acquired slot: every exit between the acquire and the handler's release gives the slot back,
// and with it the conversation lock the request took (ingest_request::release drops it). The lease counter
// keeps the late release a no-op once the handler released the slot through posted()
struct ingest_slot_guard {
    ingest_slot * slot  = nullptr;
    uint64_t      lease = 0;

    explicit ingest_slot_guard(ingest_slot * s);
    ingest_slot_guard(const ingest_slot_guard &) = delete;
    ingest_slot_guard & operator=(const ingest_slot_guard &) = delete;
    ~ingest_slot_guard();

    ingest_slot * get() const { return slot; }
    explicit operator bool() const { return slot != nullptr; }
    // give it back now: a second release() and the destructor do nothing
    void release();
    // hand the slot to the caller: this guard stops owning it
    ingest_slot * dismiss();
};

// the conversation for a key, found or recycled (LRU), returned locked
ingest_conv * ingest_find_conv(const std::string & key, std::unique_lock<std::mutex> & lock);

// [delta] a full body under this key would take the byte-prefix path: the previous turn's bytes are kept for it
bool ingest_conv_holds(const std::string & key);
// the same for a conversation whose lock the caller holds
bool ingest_conv_ready(const ingest_conv & c);
// [session-release] forget what is kept for the key's next turn; waits for a request reading it. true when held
bool ingest_forget_conv(const std::string & key);

// chunk hashes and message ends of the request's body, kept for the next turn
void ingest_commit_bytes(ingest_request & r);

// [ingest-cap] what a conversation keeps for its next turn, in bytes: vector capacities plus the walked stub
// and pre-fields DOMs (est_stubs, est_pre). A commit past conv_cap_bytes keeps nothing ("not now"), and a
// recycled or forgotten conversation gives its buffers back instead of holding them at the high-water mark
size_t ingest_conv_retained(const ingest_conv & c);
void   ingest_conv_free_state(ingest_conv & c);
// rough heap bytes of a parsed JSON tree, for those estimates
size_t ingest_json_est(const common_json & v);
// the table's kept bytes summed over the conversations; on /ingest/stats only with LLAMA_SERVER_INGEST_CONV_STATS
size_t ingest_conv_bytes();
bool   ingest_conv_stats_on();

ingest_stats ingest_get_stats();
void         ingest_set_last(bool hit, uint64_t us, uint64_t allocs);
void         ingest_count(uint64_t ingest_stats::*field, uint64_t n = 1);

// stub of a parsed message: same keys and structure, long strings cut around a sentinel
common_json ingest_stub_message(const common_json & msg, size_t idx, bool & has_media);
bool        ingest_has_sentinel(const std::string & text);

// hash of a byte range, two independent 64-bit lanes
void ingest_hash(const char * data, size_t n, uint64_t & h0, uint64_t & h1);

// tokens of a rendered prompt as tokenize_chat_prompt() makes them without a projector: per part, or with `whole`
// (--chat-input-special) as one string, which is tokenized here in segments cut before special tokens
void ingest_tokenize_full(const llama_vocab * vocab, const common_chat_prompt & prompt, bool whole,
                          ingest_tokenized & out);

// the tokens of the prompt's first `chars` bytes tokenized as one string with special tokens parsed (how a session
// counts a message span), taken from a whole-prompt ingest_tokenize_full(): the segments before the offset and a
// tokenization of the rest of its segment. -1 when the offset cuts a special token, or the tokens are per part
int32_t ingest_prefix_tokens(const llama_vocab * vocab, const ingest_tokenized & tok, size_t chars, size_t * tokenized = nullptr);

// tokens of a stub-prefix render: template parts equal to the previous prompt's and stub input parts reuse the
// previous tokens; the rest is tokenized. false when a stub appears after the first differing part
bool ingest_tokenize_tail(const llama_vocab * vocab, const ingest_conv & conv, const common_chat_prompt & prompt,
                          bool whole, ingest_tokenized & out);

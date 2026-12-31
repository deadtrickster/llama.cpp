#pragma once

// [eta] time to a request's first token, predicted from what the scheduler holds: the seats and when each frees, the
// pool's free cells, the line ahead, and measured restore and prefill rates. The model is a FIFO list schedule: a
// request starts when a seat is free and its cells fit, restores its saved prefix, prefills the rest. Backfill and
// preemption are not modelled, so the estimate errs late when they help the request and early when they hurt it.

#include <cstddef>
#include <cstdint>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

constexpr int ETA_MAX_WAITERS = 64;    // listed one by one; more are placed as typical requests
constexpr int ETA_MAX_JOBS    = 160;   // seats with work, and everything the line ahead starts
constexpr int ETA_MAX_HELD    = 32;    // conversations held in memory, by session key

enum eta_src : uint8_t {
    ETA_SRC_NONE = 0,   // nothing saved: the whole prompt is prefilled
    ETA_SRC_RAM,
    ETA_SRC_DISK,
    ETA_SRC_PEER,
    ETA_SRC_VRAM,       // still resident: free
    ETA_SRC_COUNT,
};

const char * eta_src_str(eta_src s);
// none, ram, disk (or local), peer, vram; anything else is none
eta_src eta_src_parse(const char * s, size_t n);

// measured rates, 0 when not measured yet
struct eta_rates {
    double prefill_tps = 0.0;                   // prompt tokens per second one request sees
    double prefill_tps_busy[5] = {};            // the same with 0, 1, 2, 3, 4+ other seats decoding beside it
    int    busy        = 0;                     // seats decoding now: which of those prices a prefill
    double restore_tps[ETA_SRC_COUNT] = {};     // saved tokens per second, by source
    double turn_s      = 0.0;                   // a seat's hold from its first token to its release
    double turn_tps    = 0.0;                   // tokens per second a finished turn decoded at: its length in s
    double turn_tokens = 0.0;                   // cells a turn adds
    double fill_s      = 0.0;                   // seat to first token of a request nothing is known about
    double fixed_s     = 0.0;                   // what every request pays beyond its wait, restore and prefill:
                                                // the pass it lands in, its first step
    double typ_tokens  = 0.0;                   // its prompt

    // seconds to restore `cached` tokens from `src`: an unmeasured source is priced as local disk, and with no restore
    // measured at all it is not known
    double restore_s(size_t cached, eta_src src) const;
    double prefill_s(size_t n) const;
};

// [eta] the lengths finished turns ran to, in log2 bins with a slow decay: what a generation that has made n tokens
// still has ahead of it, E[L - n | L > n], instead of one typical turn for every holder.
//
// [eta-order] A seat frees at the j-th smallest of the ends of the jobs holding seats, not at their mean: with a
// heavy-tailed turn length the median of that order statistic sits well under the mean of every draw. Read as
// quantiles the same histogram gives the level: order_p takes it from the rank j of n draws, quantile and
// left_quantile the finished turn's length and the part of it still ahead at that level
struct eta_turns {
    static constexpr int N_BINS = 24;   // [2^i, 2^(i+1)) tokens
    double w[N_BINS] = {};
    double total     = 0.0;

    void add(double tokens);
    // < 0 when nothing finished past n yet; never more than budget_left when that is >= 0
    double expected_left(double n_gen, double budget_left) const;
    double mass() const;                                        // sum of the bins
    double cdf(double tokens) const;                            // share of finished turns at or below `tokens`
    double quantile(double q) const;                            // absolute length of a finished turn at level q
    // level q of what a generation that has made n_gen tokens still has ahead (L - n | L > n), < 0 when none ran past
    double left_quantile(double n_gen, double budget_left, double q) const;
    // the level whose Binomial(n, p) tail is a half: the median of the j-th smallest of n independent draws
    static double order_p(int n, int j);
};

// a seat's holder: frees its seat and `cells` at `end_s`, never when end_s is infinite.
// [eta-order] `end_s` is the mean end. A job whose end is a random time also carries its quantile function, so that
// eta_start can read the end of the rank the schedule actually needs instead of the mean of every job:
//   kind 0  a point end (a prefill, nothing known): `end_s` at every level
//   kind 1  a running generation: `a` tokens made at `b` tokens/s with `c` tokens of budget left (c < 0 endless);
//           its end at level q is now + left_quantile(a, c, q) / b
//   kind 2  a queued seat: starts at `a`, fills until `a + b`, then holds a finished turn;
//           its end at level q is a + b + turn_quantile(q) / turn_tps
struct eta_job {
    double end_s;
    size_t cells;
    double a = 0.0, b = 0.0, c = 0.0;
    uint8_t kind = 0;
};

// where a request would land, all seconds from the snapshot
struct eta_parts {
    bool   known     = false;   // every rate it needs is measured and every wait ends
    double total_s   = 0.0;     // to the first token
    double start_s   = 0.0;     // seated with its cells
    double seat_s    = 0.0;     // a seat alone would be free
    double restore_s = 0.0;
    double prefill_s = 0.0;
    double fixed_s   = 0.0;
    size_t cells     = 0;       // what it holds once seated
    int    ahead     = 0;       // requests placed before it
    bool   backfill  = false;   // starts now ahead of a waiting head, as EASY backfill lets it
};

// the schedule a placement reads and extends; fixed arrays, nothing allocated. Besides the FIFO line it keeps what
// EASY backfill reads: the seats and cells free now, and the head - the first placement that has to wait - whose
// start and cells a later arrival must not delay
struct eta_state {
    int     seats      = 1;
    size_t  pool_cells = 0;
    int64_t cells_free = 0;     // free now, less every job's cells; a job gives its cells back at its end
    double  t_floor    = 0.0;   // FIFO: no start before the previous one
    int     placed     = 0;
    int     seats_now  = 1;     // seats free now, after the placements that start now
    int64_t spare_now  = 0;     // cells free now, less those placements and the head's reservation
    double  head_s     = 0.0;   // the head's start, infinite with no head
    size_t  head_cells = 0;
    bool    head       = false;
    bool    no_backfill = false;  // placing requests the scheduler already holds: they wait in line
    int     n_jobs     = 0;
    eta_job jobs[ETA_MAX_JOBS]; // the ends eta_start sorts at the level it reads
    // [eta-order] the finished turns' distribution, copied with the snapshot so a reader needs no lock on the loop's
    eta_turns turns;
    double    turn_tps  = 0.0;
    int       n_random  = 0;    // jobs whose end is a random time (kind 1 or 2)

    void reset(int seats, size_t pool_cells, size_t cells_free, const eta_turns * hist = nullptr, double turn_tps = 0.0);
    // a running holder; false when the table is full
    bool hold(double end_s, size_t cells);
    // [eta-order] a running generation: its end at a level q is left_quantile(a, c, q) / b, `end_s` its mean
    bool hold_seat(double n_gen, double gen, double budget, double end_s, size_t cells);
    bool insert(const eta_job & j);
    bool insert(double end_s, size_t cells);
};

// place one request: when it starts, restores and prefills. Read-only: eta_commit adds it to the schedule
eta_parts eta_place(const eta_state & st, const eta_rates & r, size_t n_tokens, size_t cached, eta_src src);
// the same for a request whose seat-to-first-token time is known as a whole (a resume, or one nothing is known about)
// turn_s prices a backfill that would finish before the head starts
eta_parts eta_place_fill(const eta_state & st, size_t cells, double fill_s, bool rates_known, double turn_s = 0.0);
// the placed request holds a seat and its cells until `turn_s` past its first token; later placements start no
// earlier. An unknown placement leaves everything after it unknown
void eta_commit(eta_state & st, const eta_parts & p, double turn_s);

// what the loop publishes after a pass: the schedule a new arrival lands in, and each listed waiter's own estimate
struct eta_snapshot {
    int64_t   t_ms    = 0;    // when it was taken; every time in it counts from here
    uint64_t  seq     = 0;
    bool      valid   = false;
    eta_rates rates;
    eta_state tail;           // after the whole line: where a new arrival lands
    int       n_running = 0;
    int       n_waiting = 0;  // every waiter placed, listed or not
    int       n_gate    = 0;  // held at the admission gate, placed as typical requests
    int       n_listed  = 0;
    struct listed_t {
        int32_t task;
        float   eta_s;        // < 0 not known
        float   start_s;
        int32_t pos;          // 1-based place in the line
    } listed[ETA_MAX_WAITERS];

    // conversations whose state is still in this box's memory, by the hash of their session key
    int n_held = 0;
    struct held_t {
        uint64_t key;
        uint32_t depth;
        uint32_t ck;      // its newest checkpoint: where a prompt that does not extend it resumes
        uint8_t  src;     // ETA_SRC_VRAM or ETA_SRC_RAM
    } held[ETA_MAX_HELD];

    // seconds to `task`'s first token from the snapshot, < 0 when it is not listed or not known
    double eta_of(int32_t task, int32_t * pos = nullptr) const;
};

uint64_t eta_key_hash(const char * s, size_t n);

// what a held conversation is worth to a prompt of n tokens: its cells when the prompt extends them (depth <= n),
// else its newest checkpoint when that is inside the prompt, else nothing - the caller's restore path stands
bool eta_held_reuse(const eta_snapshot::held_t & h, size_t n_tokens, size_t & cached);

// what a probe answers beside its parts: the box as the snapshot saw it
struct eta_meta {
    int64_t age_ms     = 0;
    int     seats      = 0;
    int     n_running  = 0;
    int     n_waiting  = 0;
    int     n_gate     = 0;
    int64_t cells_free = 0;
    double  prefill_tps = 0.0;
    double  restore_tps = 0.0;   // of the source asked about, as priced
    double  turn_s      = 0.0;
};

// the one published snapshot: the loop writes it, HTTP threads read it, both under a short lock
class eta_board {
public:
    void publish(const eta_snapshot & s);
    // a new arrival placed behind the published line, its times counted from now_ms. A session key whose
    // conversation this box still holds in memory overrides the caller's depth and source with what it holds
    eta_parts probe(size_t n_tokens, size_t cached, eta_src src, int64_t now_ms, eta_meta * meta,
                    uint64_t key = 0, size_t * cached_out = nullptr, eta_src * src_out = nullptr) const;
    // ms to `task`'s first token as of now_ms, -1 when not known
    int64_t eta_ms(int32_t task, int64_t now_ms) const;
    void    copy(eta_snapshot & out) const;

private:
    mutable std::mutex mtx_;
    eta_snapshot       snap_;
};

eta_board & eta_board_get();

// the endpoint's answer, into buf; returns its length
int eta_format_json(char * buf, size_t n, const eta_parts & p, const eta_meta & m, size_t n_tokens, size_t cached,
                    eta_src src);

// [eta-data] the training set of the estimate: one jsonl record per request when the estimate is made (every input it
// read) and one at its first token (what happened), joined by task id and the router's request id. The loop formats a
// line into a slot of a fixed ring and a writer thread appends it to <dir>/eta-YYYYMMDD.jsonl; a full ring drops the
// line and counts it. Nothing is allocated after start()
//
// [pipeline-memory] the files are bounded: the active file rotates by size into eta-YYYYMMDD-000.jsonl, -001, ...,
// and the oldest are removed past the total cap. LLAMA_SERVER_ETA_DATASET_FILE_MIB (default 16) and
// LLAMA_SERVER_ETA_DATASET_TOTAL_MIB (default 256) set the two bounds
class eta_dataset {
public:
    static constexpr size_t SLOT  = 16384;
    static constexpr size_t SLOTS = 512;

    static eta_dataset & get();
    void start(const std::string & dir);
    bool on() const { return started_; }
    void push(const char * s, size_t n);
    uint64_t dropped() const { return dropped_.load(); }
    ~eta_dataset();

private:
    void run();
    bool rotate(const char * day);
    void trim_total(const std::string & keep);
    std::string             dir_;
    std::vector<char>       buf_;
    size_t                  max_file_bytes_  = 16ull << 20;
    size_t                  max_total_bytes_ = 256ull << 20;
    size_t                  len_[SLOTS] = {};
    size_t                  head_ = 0, tail_ = 0;   // under mtx_
    std::mutex              wmtx_;
    std::condition_variable cv_;
    std::thread             th_;
    bool                    started_ = false, stop_ = false;
    std::atomic<uint64_t>   dropped_{0};
};

// a copy of the published snapshot, for the dataset's record of what an estimate read
bool eta_board_copy(eta_snapshot & out);

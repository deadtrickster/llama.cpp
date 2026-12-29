#pragma once

// [sched] S0 of the adaptive scheduler: EXPLAIN records, the statistics collector (ANALYZE) and the shadow cost
// model. It observes only: no decision reads anything from here. Fixed arrays sized at start, nothing allocated per
// record or per sample, no ggml, so tests and the replay tool use it as is.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

enum sched_decision : uint8_t {
    SD_ADMIT,     // a task launches or is deferred, and by which gate
    SD_CELLS,     // a later arrival against the head waiting for pool cells (EASY verdict)
    SD_VICTIM,    // who gives cells or a seat up
    SD_MOVE,      // how the victim left: disk, host copy, drop, staged, or kept its seat
    SD_RESUME,    // a parked or suspended sequence takes a seat again
    SD_YIELD,     // a generation gives its seat up on its quantum
    SD_CHUNK,     // the prefill chunk of a pass
    SD_RESTORE,   // restore now, wait for cells or arena, or prefill
    SD_PAUSE,     // [priced-pause] a head waiting for cells: wait, or pause a running generation for it
    SD_COUNT,
};

// why a candidate was pruned before any cost: the design's rule ids, plus "not in the set"
enum sched_rule : uint8_t {
    SR_NONE = 0,   // survived
    SR_R1   = 1,   // progress: the protected sequence, or the one being kept
    SR_R2   = 2,   // a refused move is not retried before a change
    SR_R6   = 6,   // never cut a stream: a generation with media, or a generation the policy may not take
    SR_R8   = 8,   // no half-built victim: not parkable (first chunk only in the batch, mid-install, in a pause)
    SR_R9   = 9,   // reserved for a head or the asker itself
    SR_R10  = 10,  // no ping-pong: inside its quantum
    SR_OUT  = 13,  // not a candidate in this state (idle, waiting, a parent or child task)
};

// how the shadow plan was made: cost when every statistic it needs is trusted, else the named heuristic
enum sched_mode : uint8_t {
    SM_OFF = 0,
    SM_HEURISTIC,
    SM_COST,
};

enum sched_trust : uint8_t {
    ST_TRUSTED = 0,
    ST_COLD,       // n below the minimum
    ST_CV,         // too noisy
    ST_STALE,      // not updated within the hour
    ST_RESIDUAL,   // its estimates missed by more than the bound
    ST_NONE,       // the decision needs no statistic
};

enum sched_stat : uint8_t {
    SS_PREFILL_TPS,   // prompt tokens per second of a step: depth bin (32k) x decoding streams
    SS_DECODE_MS,     // ms of a decode-only step: rows bin x streams x depth (< or >= 64k)
    SS_RESTORE_GBPS,  // GB/s of a restore: tier (ram, disk, peer) x size bin
    SS_MOVE_MS,       // ms per 1k cells of a move out: path (disk, host, drop, staged) x size bin
    SS_PARK_MS,       // ms a victim's whole move took: phase (prefill park, generation suspend) x size bin
    SS_RESUME_MS,     // ms a suspended or parked sequence's restore took: phase x size bin
    SS_COUNT,
};

constexpr int SCHED_STAT_BUCKETS = 64;
constexpr int SCHED_EXPLAIN_CANDS = 8;

struct sched_explain_cand {
    int32_t task     = -1;
    int16_t slot     = -1;
    uint8_t rule     = SR_NONE;
    uint8_t flags    = 0;     // SCF_*
    int32_t n_tokens = 0;     // cells it holds
    float   cost_ms  = -1.0f; // shadow cost, -1 when not costed
};

enum : uint8_t {
    SCF_GEN       = 1,
    SCF_PREFILL   = 2,
    SCF_MEDIA     = 4,
    SCF_BACKFILL  = 8,
    SCF_PROTECTED = 16,
    SCF_CHOSEN    = 32,
    SCF_SHADOW    = 64,
};

// one decision, fixed size. est[] and v[] are named per decision type (sched_explain_field_names)
struct sched_explain_rec {
    uint64_t    id      = 0;
    int64_t     t_ms    = 0;
    uint8_t     type    = SD_ADMIT;
    uint8_t     action  = 0;          // per-type action, sched_action_name
    uint8_t     shadow  = 0;          // the shadow plan's action
    uint8_t     mode    = SM_OFF;     // how the shadow plan was made
    uint8_t     trust   = ST_NONE;    // why it fell to a heuristic
    uint8_t     heur    = 0;          // H id the legacy decision follows, 0 none
    uint8_t     n_cand  = 0;
    bool        agree   = true;
    int8_t      cls     = -1;         // lane: 0 interactive, 1 result, 2 background
    int32_t     task    = -1;
    int32_t     slot    = -1;
    int32_t     chosen  = -1;         // slot id, or a value (chunk tokens)
    int32_t     shadow_chosen = -1;
    const char * site   = "";         // a string literal naming the code path
    float       est[4]  = { -1.0f, -1.0f, -1.0f, -1.0f };
    int64_t     v[4]    = { 0, 0, 0, 0 };
    sched_explain_cand cand[SCHED_EXPLAIN_CANDS];
};

const char * sched_decision_name(uint8_t t);
const char * sched_action_name(uint8_t type, uint8_t action);
const char * sched_mode_name(uint8_t m);
const char * sched_trust_name(uint8_t t);
const char * sched_stat_name(uint8_t s);
// names of est[0..3] and v[0..3] for a decision type, "" for unused
void sched_explain_field_names(uint8_t type, const char * const ** est, const char * const ** v);

// per-type actions
enum : uint8_t { SA_LAUNCH = 0, SA_DEFER_AGED, SA_DEFER_CELLS, SA_DEFER_NO_SEAT, SA_DEFER_SEAT_BUSY, SA_DEFER_CHILDREN,
                 SA_DEFER_FETCH };
enum : uint8_t { SA_CELLS_NO = 0, SA_CELLS_SPARE, SA_CELLS_FINISHES, SA_CELLS_MOVABLE };
enum : uint8_t { SA_VICTIM_NONE = 0, SA_VICTIM_RUNNER, SA_VICTIM_PREFILL, SA_VICTIM_SELF, SA_VICTIM_BACKFILL,
                 SA_VICTIM_DROP };
enum : uint8_t { SA_MOVE_DISK = 0, SA_MOVE_HOST, SA_MOVE_DROP, SA_MOVE_STAGED, SA_MOVE_KEPT };
enum : uint8_t { SA_RESUME_IDLE = 0, SA_RESUME_DEADLINE, SA_RESUME_NEW_SEAT, SA_RESUME_PREEMPTED, SA_RESUME_WAIT };
enum : uint8_t { SA_YIELD = 0, SA_YIELD_KEEP };
enum : uint8_t { SA_CHUNK_CAPPED = 0, SA_CHUNK_FULL };
enum : uint8_t { SA_RESTORE_NOW = 0, SA_RESTORE_WAIT_CELLS, SA_RESTORE_WAIT_ARENA, SA_RESTORE_PREFILL,
                 SA_RESTORE_FETCHING };
// the values of pause_verdict (server-backfill.h)
enum : uint8_t { SA_PAUSE_WAIT = 0, SA_PAUSE_NEAR, SA_PAUSE_NO_VICTIM, SA_PAUSE_COLD, SA_PAUSE_TAKE };

// one statistic row: EWMA mean and variance, and a running median of |actual - estimate| / estimate
struct sched_stat_row {
    uint64_t n     = 0;
    double   mean  = 0.0;
    double   var   = 0.0;
    double   resid = 0.0;
    int64_t  t_ms  = 0;
};

struct sched_estimate {
    double      value = -1.0;   // -1 when there is no row
    double      upper = -1.0;   // mean + 1.28 sd, about p90
    sched_trust trust = ST_COLD;
};

struct sched_stats {
    // the design's trust rule: n >= 20, CV <= 0.5, updated within the hour, residual p50 <= 0.3
    uint64_t min_n      = 20;
    double   max_cv     = 0.5;
    int64_t  max_age_ms = 3600 * 1000;
    double   max_resid  = 0.3;
    double   alpha      = 0.05;

    void           add(sched_stat s, int bucket, double x, int64_t now_ms);
    sched_estimate get(sched_stat s, int bucket, int64_t now_ms) const;
    sched_stat_row row(sched_stat s, int bucket) const;
    sched_trust    trust_of(const sched_stat_row & r, int64_t now_ms) const;

    static int prefill_bucket(int64_t depth, int streams);
    static int decode_bucket(int rows, int streams, int64_t depth);
    static int size_bin(int64_t tokens);
    static int tier_bucket(int tier, int64_t tokens);   // restore: 0 ram, 1 disk, 2 peer; move: SA_MOVE_*; park: 0/1
    static void bucket_desc(sched_stat s, int bucket, char * buf, size_t n);

    mutable std::mutex mtx;
    sched_stat_row     rows[SS_COUNT][SCHED_STAT_BUCKETS];
};

// the shadow cost model: what the design's cost layer would estimate, from the statistics only
struct sched_cost {
    const sched_stats & st;
    int64_t now_ms;

    // < 0 when a statistic is missing; *trust gets the worst trust of the rows used
    double prefill_ms(int64_t n_tokens, int64_t depth, int streams, sched_trust * trust) const;
    // a prefill from depth `from` to `to`, priced bin by bin
    double prefill_span_ms(int64_t from, int64_t to, int streams, sched_trust * trust) const;
    double decode_ms(int rows, int streams, int64_t depth, sched_trust * trust) const;
    double restore_ms(int tier, int64_t tokens, double bytes, sched_trust * trust) const;
    double move_ms(int path, int64_t tokens, sched_trust * trust) const;
    double park_ms(int phase, int64_t tokens, sched_trust * trust) const;
    double resume_ms(int phase, int64_t tokens, sched_trust * trust) const;

    // park write + resume read + lost work (a drop re-prefills what it held)
    double victim_ms(bool generating, bool dropped, int64_t tokens, int64_t depth, sched_trust * trust) const;

    // the largest chunk of {512 .. 8192} <= cap whose mixed tick stays under the stall bound beside `streams`
    // decoding streams (the smallest when none does); -1 when the rows it needs are missing
    int32_t cadence_chunk(int32_t cap, int64_t depth, int streams, double stall_ms, sched_trust * trust,
                          double * tick_ms) const;
};

// a fixed ring of decisions; writers and readers take a short lock, a write copies one record and allocates nothing
class sched_explain_ring {
public:
    void     init(size_t cap);
    bool     on() const { return cap_ > 0; }
    uint64_t push(sched_explain_rec & r);   // assigns r.id; returns it
    size_t   capacity() const { return cap_; }
    uint64_t total() const;

    struct filter {
        size_t   n        = 100;
        int      type     = -1;
        int32_t  task     = -1;
        int32_t  slot     = -1;
        bool     disagree = false;
        uint64_t since    = 0;   // records with id > since
    };
    // newest last
    void read(const filter & f, std::vector<sched_explain_rec> & out) const;

private:
    mutable std::mutex             mtx_;
    std::vector<sched_explain_rec> buf_;   // sized once by init()
    size_t                         cap_  = 0;
    uint64_t                       next_ = 1;
};

// one compact line per record, into buf; returns buf
const char * sched_explain_format(const sched_explain_rec & r, char * buf, size_t n);

struct sched_observer {
    bool explain   = false;
    bool log_lines = false;
    bool stats_on  = false;
    bool shadow_on = false;
    double stall_ms = 150.0;   // the cadence floor the shadow chunk is bounded by

    sched_explain_ring ring;
    sched_stats        stats;

    std::atomic<uint64_t> n_type[SD_COUNT]     = {};
    std::atomic<uint64_t> n_disagree[SD_COUNT] = {};

    void init(size_t ring_cap, bool log, bool stats, bool shadow);
    bool on() const { return explain || stats_on; }

    // counts the record and pushes it to the ring when EXPLAIN is on; true when the caller should log it
    bool record(sched_explain_rec & r);

    std::string stats_json(int64_t now_ms) const;
    std::string explain_json(const sched_explain_ring::filter & f) const;
    std::string metrics(int64_t now_ms) const;
    std::string summary(int64_t now_ms) const;   // one line for the once-a-minute [sched] log
};

// the process's observer, or null when every flag is off; set once at start
sched_observer * sched_observer_get();
void             sched_observer_set(sched_observer * o);

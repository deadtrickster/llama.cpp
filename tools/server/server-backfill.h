#pragma once

// [backfill] EASY backfilling for the KV pool. The launch waiting for pool cells is the head: it holds a reservation,
// the time its cells are predicted free. A later arrival runs now only if it never needs the head's cells, finishes
// before the reservation, or can be moved out of the pool cheaply when the head is ready. Rates are measured, not set.

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

constexpr double BACKFILL_NEVER = std::numeric_limits<double>::infinity();

// a moving average of a rate
struct backfill_rate {
    double value = 0.0;
    bool   set   = false;
    double alpha = 0.2;

    void add(double x);
};

// a sequence ahead of the head: when it gives its cells back, and how many
struct backfill_holder {
    double finish_s;   // BACKFILL_NEVER when its budget is unknown
    size_t cells;
};

struct backfill_forecast {
    double reserve_s = 0.0;   // seconds until the head's cells are free, BACKFILL_NEVER if no holder's end is known
    size_t spare     = 0;     // cells free then beyond the head's need: what a backfill may keep for good
};

backfill_forecast backfill_forecast_of(size_t free_now, size_t need, std::vector<backfill_holder> holders);
// the same, sorting the caller's holders in place: nothing allocated
backfill_forecast backfill_forecast_span(size_t free_now, size_t need, backfill_holder * holders, size_t n);

// a later arrival, as predicted at its launch
struct backfill_candidate {
    size_t cells;      // what it holds at its peak: its prompt and its generation budget
    double finish_s;   // BACKFILL_NEVER when a rate is not measured yet
    double move_s;     // moving it out of the pool at the reservation, BACKFILL_NEVER when not measured yet
};

enum backfill_verdict {
    BACKFILL_NO,         // it would delay the head: it waits
    BACKFILL_SPARE,      // it fits in cells the head never needs
    BACKFILL_FINISHES,   // it is predicted done before the reservation
    BACKFILL_MOVABLE,    // it may overrun, and moving it out then costs at most the budget
};

const char * backfill_verdict_str(backfill_verdict v);

// `overrun` is the class's measured share of backfills the head had to move out: it shrinks the window a backfill
// must finish in. An aged head takes only spare-cell backfills
backfill_verdict backfill_decide(const backfill_candidate & c, const backfill_forecast & f, double overrun,
                                 double move_budget_s, bool head_aged);

// per class: how many backfills ran, how many overran, and the overrun share fed back into the window
struct backfill_class {
    uint64_t      n_backfilled = 0;
    uint64_t      n_overrun    = 0;
    backfill_rate overrun      = { 0.0, false, 0.1 };

    void   finished_in_time();
    void   overran();
    double share() const { return overrun.set ? overrun.value : 0.0; }
};

// [priced-pause] a head waiting for cells may pause one running generation for them, as a priced decision taken
// after a bounded wait. Ski rental: the head waits until what it waited equals the bound B, the cheapest pause's
// cost per waiter unblocked, and pauses then only if the reservation is still further away than B plus the
// victim's tail write. Waiting is always the first move.

struct pause_rules {
    int64_t min_gen      = 256;    // never a generation inside its first N tokens
    double  min_seated_s = 30.0;   // never one restored or resumed in the last T seconds
};

// a running generation that could be paused
struct pause_candidate {
    int     id          = -1;               // seat id, for the log
    size_t  cells       = 0;                // what pausing it frees
    size_t  durable     = 0;                // of those, already on disk: only the rest is written
    int64_t n_gen       = 0;                // tokens its task generated so far
    int64_t n_gen_floor = 0;                // a resumed generation's owed turn, 0 for none
    double  seated_s    = 0.0;              // since it was seated, restored or resumed
    double  finish_s    = BACKFILL_NEVER;   // predicted to its own end
    bool    movable     = true;             // it can leave the pool now: a route exists and its last refusal is stale
};

struct pause_ask {
    size_t need        = 0;                // cells the head is short
    double reserve_s   = BACKFILL_NEVER;   // when running work frees `need` on its own
    double waited_s    = 0.0;              // what the head has waited so far
    double head_turn_s = BACKFILL_NEVER;   // the head's predicted turn: the longest the victim waits for it
    double write_cps   = 0.0;              // cells per second a pause writes, <= 0 not measured
    double read_cps    = 0.0;              // cells per second a resume reads back, <= 0 not measured
    int    n_unblocked = 1;                // waiters the pause lets in, the head included
};

enum pause_verdict : uint8_t {
    PAUSE_WAIT      = 0,   // the head has not waited its bound yet
    PAUSE_NEAR      = 1,   // the reservation is closer than the bound: waiting costs less than pausing
    PAUSE_NO_VICTIM = 2,   // no candidate survives the rules and frees enough on its own
    PAUSE_COLD      = 3,   // a rate the price needs is not measured
    PAUSE_TAKE      = 4,
};

enum pause_prune : uint8_t {
    PAUSE_OK = 0,
    PAUSE_FIRST_TOKENS,   // inside its first min_gen tokens
    PAUSE_FRESH,          // seated, restored or resumed within min_seated_s
    PAUSE_TURN_FLOOR,     // a resumed generation that has not run the turn its copy is owed
    PAUSE_TOO_SMALL,      // frees less than the head needs
    PAUSE_UNMOVABLE,      // cannot leave the pool now: choosing it keeps its seat and the head waits anyway
    PAUSE_PRUNE_COUNT,
};

struct pause_decision {
    pause_verdict verdict   = PAUSE_NO_VICTIM;
    int           victim    = -1;               // index of the cheapest candidate, -1 when none survived
    double        bound_s   = BACKFILL_NEVER;   // B: the cheapest pause's cost per waiter unblocked
    double        cost_s    = BACKFILL_NEVER;   // tail + restore + lost
    double        benefit_s = 0.0;              // waiters x (reservation - tail)
    double        tail_s    = 0.0;              // writing what is not durable yet
    double        restore_s = 0.0;              // reading it all back at its resume
    double        lost_s    = 0.0;              // the victim's own wait: the head's turn or the reservation
    int           n_pruned[PAUSE_PRUNE_COUNT] = {};
};

const char * pause_verdict_str(pause_verdict v);
const char * pause_prune_str(pause_prune p);

pause_prune    pause_prune_of(const pause_candidate & c, const pause_ask & a, const pause_rules & r);
pause_decision pause_decide(const pause_ask & a, const pause_candidate * c, size_t n, const pause_rules & r);

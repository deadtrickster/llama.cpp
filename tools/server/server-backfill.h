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

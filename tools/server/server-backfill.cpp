#include "server-backfill.h"

#include <algorithm>
#include <cmath>

void backfill_rate::add(double x) {
    if (!std::isfinite(x) || x <= 0.0) {
        return;
    }
    value = set ? value + alpha * (x - value) : x;
    set   = true;
}

backfill_forecast backfill_forecast_of(size_t free_now, size_t need, std::vector<backfill_holder> holders) {
    backfill_forecast f;
    if (free_now >= need) {
        f.reserve_s = 0.0;
        f.spare     = free_now - need;
        return f;
    }

    std::sort(holders.begin(), holders.end(),
              [](const backfill_holder & a, const backfill_holder & b) { return a.finish_s < b.finish_s; });

    size_t free_then = free_now;
    for (const auto & h : holders) {
        if (!std::isfinite(h.finish_s)) {
            break;
        }
        free_then += h.cells;
        if (free_then >= need) {
            f.reserve_s = std::max(0.0, h.finish_s);
            f.spare     = free_then - need;
            return f;
        }
    }

    f.reserve_s = BACKFILL_NEVER;
    f.spare     = 0;
    return f;
}

const char * backfill_verdict_str(backfill_verdict v) {
    switch (v) {
        case BACKFILL_NO:       return "waits";
        case BACKFILL_SPARE:    return "spare cells";
        case BACKFILL_FINISHES: return "done before the reservation";
        case BACKFILL_MOVABLE:  return "cheap to move out";
    }
    return "?";
}

backfill_verdict backfill_decide(const backfill_candidate & c, const backfill_forecast & f, double overrun,
                                 double move_budget_s, bool head_aged) {
    if (c.cells <= f.spare) {
        return BACKFILL_SPARE;
    }
    if (head_aged) {
        return BACKFILL_NO;
    }
    // no known reservation is no window: a backfill could run past it by any amount
    const double window = f.reserve_s * (1.0 - std::clamp(overrun, 0.0, 0.9));
    if (std::isfinite(window) && std::isfinite(c.finish_s) && c.finish_s <= window) {
        return BACKFILL_FINISHES;
    }
    if (std::isfinite(c.move_s) && c.move_s <= move_budget_s) {
        return BACKFILL_MOVABLE;
    }
    return BACKFILL_NO;
}

void backfill_class::finished_in_time() {
    overrun.value = overrun.set ? overrun.value * (1.0 - overrun.alpha) : 0.0;
    overrun.set   = true;
}

void backfill_class::overran() {
    n_overrun++;
    overrun.value = overrun.set ? overrun.value + overrun.alpha * (1.0 - overrun.value) : overrun.alpha;
    overrun.set   = true;
}

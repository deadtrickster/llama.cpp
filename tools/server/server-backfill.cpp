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
    return backfill_forecast_span(free_now, need, holders.data(), holders.size());
}

backfill_forecast backfill_forecast_span(size_t free_now, size_t need, backfill_holder * holders, size_t n) {
    backfill_forecast f;
    if (free_now >= need) {
        f.reserve_s = 0.0;
        f.spare     = free_now - need;
        return f;
    }

    std::sort(holders, holders + n,
              [](const backfill_holder & a, const backfill_holder & b) { return a.finish_s < b.finish_s; });

    size_t free_then = free_now;
    for (size_t i = 0; i < n; ++i) {
        const backfill_holder & h = holders[i];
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

const char * pause_verdict_str(pause_verdict v) {
    switch (v) {
        case PAUSE_WAIT:      return "wait";
        case PAUSE_NEAR:      return "no pause, reservation near";
        case PAUSE_NO_VICTIM: return "no pause, no victim";
        case PAUSE_COLD:      return "no pause, not priced";
        case PAUSE_TAKE:      return "pause";
    }
    return "?";
}

const char * pause_prune_str(pause_prune p) {
    switch (p) {
        case PAUSE_OK:           return "ok";
        case PAUSE_FIRST_TOKENS: return "first tokens";
        case PAUSE_FRESH:        return "fresh";
        case PAUSE_TURN_FLOOR:   return "turn floor";
        case PAUSE_TOO_SMALL:    return "too small";
        case PAUSE_UNMOVABLE:    return "cannot move";
        case PAUSE_PRUNE_COUNT:  break;
    }
    return "?";
}

pause_prune pause_prune_of(const pause_candidate & c, const pause_ask & a, const pause_rules & r) {
    if (c.n_gen < r.min_gen) {
        return PAUSE_FIRST_TOKENS;
    }
    if (c.seated_s < r.min_seated_s) {
        return PAUSE_FRESH;
    }
    if (c.n_gen_floor > 0 && c.n_gen < c.n_gen_floor) {
        return PAUSE_TURN_FLOOR;
    }
    if (c.cells < a.need) {
        return PAUSE_TOO_SMALL;
    }
    if (!c.movable) {
        return PAUSE_UNMOVABLE;
    }
    return PAUSE_OK;
}

pause_decision pause_decide(const pause_ask & a, const pause_candidate * c, size_t n, const pause_rules & r) {
    pause_decision d;
    const int k = std::max(1, a.n_unblocked);

    // the victim waits for the head's turn, or for the reservation when that comes first
    const double lost   = std::min(a.reserve_s, a.head_turn_s);
    const bool   priced = a.write_cps > 0.0 && a.read_cps > 0.0 && std::isfinite(lost);

    for (size_t i = 0; i < n; ++i) {
        const pause_prune p = pause_prune_of(c[i], a, r);
        if (p != PAUSE_OK) {
            d.n_pruned[p]++;
            continue;
        }
        if (!priced) {
            if (d.victim < 0) {
                d.victim = (int) i;
            }
            continue;
        }
        const double tail    = (double) (c[i].cells - std::min(c[i].durable, c[i].cells)) / a.write_cps;
        const double restore = (double) c[i].cells / a.read_cps;
        const double cost    = tail + restore + lost;
        // cheapest first; on a tie the one furthest from done, then the smaller
        const bool better = d.victim < 0 || cost < d.cost_s ||
                            (cost == d.cost_s && (c[i].finish_s > c[d.victim].finish_s ||
                                                  (c[i].finish_s == c[d.victim].finish_s && c[i].cells < c[d.victim].cells)));
        if (better) {
            d.victim    = (int) i;
            d.cost_s    = cost;
            d.tail_s    = tail;
            d.restore_s = restore;
            d.lost_s    = lost;
        }
    }
    if (d.victim < 0) {
        d.verdict = PAUSE_NO_VICTIM;
        return d;
    }
    if (!priced) {
        d.verdict = PAUSE_COLD;
        return d;
    }

    d.bound_s   = d.cost_s / k;
    d.benefit_s = std::isfinite(a.reserve_s) ? k * (a.reserve_s - d.tail_s) : BACKFILL_NEVER;
    if (d.benefit_s <= d.cost_s) {
        d.verdict = PAUSE_NEAR;
    } else if (a.waited_s < d.bound_s) {
        d.verdict = PAUSE_WAIT;
    } else {
        d.verdict = PAUSE_TAKE;
    }
    return d;
}

// [backfill] the EASY reservation and its measured rates, no model
#include "server-backfill.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); exit(1); } } while (0)

static bool near(double a, double b, double rel) {
    return std::fabs(a - b) <= rel * std::fabs(b);
}

// the rate changes under the predictor: it follows within a bounded number of samples, and one sample does not
static void test_rate_converges_on_a_change() {
    backfill_rate r;
    for (int i = 0; i < 50; i++) {
        r.add(100.0);
    }
    CHECK(near(r.value, 100.0, 1e-9));

    int n = 0;
    while (!near(r.value, 40.0, 0.05)) {
        r.add(40.0);
        n++;
        CHECK(n < 40);
    }
    CHECK(n >= 5);

    r.add(-1.0);   // nothing measured: ignored
    r.add(0.0);
    CHECK(near(r.value, 40.0, 0.05));
}

static void test_forecast() {
    // enough free now: no wait, the rest is spare
    auto f = backfill_forecast_of(1000, 600, {});
    CHECK(f.reserve_s == 0.0 && f.spare == 400);

    // the earliest finishers that make room set the reservation
    f = backfill_forecast_of(100, 600, { { 30.0, 400 }, { 10.0, 200 }, { 20.0, 300 } });
    CHECK(f.reserve_s == 20.0);
    CHECK(f.spare == 100 + 200 + 300 - 600);

    // a holder with no known end cuts the forecast off
    f = backfill_forecast_of(100, 600, { { 10.0, 200 }, { BACKFILL_NEVER, 5000 } });
    CHECK(std::isinf(f.reserve_s) && f.spare == 0);
}

static void test_decide() {
    const backfill_forecast f = { 20.0, 50 };

    CHECK(backfill_decide({ 40, 100.0, BACKFILL_NEVER }, f, 0.0, 0.5, false) == BACKFILL_SPARE);
    CHECK(backfill_decide({ 500, 5.0, BACKFILL_NEVER }, f, 0.0, 0.5, false) == BACKFILL_FINISHES);
    CHECK(backfill_decide({ 500, 50.0, 0.2 }, f, 0.0, 0.5, false) == BACKFILL_MOVABLE);
    CHECK(backfill_decide({ 500, 50.0, 3.0 }, f, 0.0, 0.5, false) == BACKFILL_NO);
    CHECK(backfill_decide({ 500, BACKFILL_NEVER, BACKFILL_NEVER }, f, 0.0, 0.5, false) == BACKFILL_NO);

    // no known reservation: only spare cells or a cheap move
    const backfill_forecast unknown = { BACKFILL_NEVER, 0 };
    CHECK(backfill_decide({ 500, 1.0, BACKFILL_NEVER }, unknown, 0.0, 0.5, false) == BACKFILL_NO);
    CHECK(backfill_decide({ 500, 1.0, 0.1 }, unknown, 0.0, 0.5, false) == BACKFILL_MOVABLE);

    // an aged head takes spare-cell backfills only
    CHECK(backfill_decide({ 40, 1.0, 0.1 }, f, 0.0, 0.5, true) == BACKFILL_SPARE);
    CHECK(backfill_decide({ 500, 1.0, 0.1 }, f, 0.0, 0.5, true) == BACKFILL_NO);

    // overruns shrink the window: what fits at a 0 share does not at 50%
    CHECK(backfill_decide({ 500, 15.0, BACKFILL_NEVER }, f, 0.0, 0.5, false) == BACKFILL_FINISHES);
    CHECK(backfill_decide({ 500, 15.0, BACKFILL_NEVER }, f, 0.5, 0.5, false) == BACKFILL_NO);
}

static void test_overrun_feedback() {
    backfill_class c;
    CHECK(c.share() == 0.0);
    for (int i = 0; i < 20; i++) {
        c.overran();
    }
    CHECK(c.n_overrun == 20 && c.share() > 0.8);
    for (int i = 0; i < 40; i++) {
        c.finished_in_time();
    }
    CHECK(c.share() < 0.05);
}

// the forecast over a caller's array sorts it in place and agrees with the vector form
static void test_forecast_span() {
    backfill_holder h[3] = { { 9.0, 300 }, { 2.0, 100 }, { 5.0, 200 } };
    const auto f = backfill_forecast_span(50, 300, h, 3);
    CHECK(f.reserve_s == 5.0 && f.spare == 50);
    CHECK(h[0].finish_s == 2.0 && h[2].finish_s == 9.0);
}

// [priced-pause] the lu2 shape: two long generations hold the pool, a returning conversation is short of their cells
static pause_ask lu2_ask() {
    pause_ask a;
    a.need        = 60000;
    a.reserve_s   = 300.0;    // the generations end in five minutes
    a.head_turn_s = 20.0;     // the head's own turn
    a.write_cps   = 40000.0;
    a.read_cps    = 20000.0;
    a.n_unblocked = 1;
    return a;
}

static pause_candidate gen(int id, size_t cells, size_t durable, int64_t n_gen, double seated_s, double finish_s) {
    pause_candidate c;
    c.id       = id;
    c.cells    = cells;
    c.durable  = durable;
    c.n_gen    = n_gen;
    c.seated_s = seated_s;
    c.finish_s = finish_s;
    return c;
}

static void test_pause_waits_its_bound_first() {
    const pause_rules r;
    pause_ask a = lu2_ask();
    const pause_candidate c[1] = { gen(0, 190000, 180000, 4000, 600.0, 300.0) };

    // the first look never pauses: the head has waited nothing
    a.waited_s = 0.0;
    auto d = pause_decide(a, c, 1, r);
    CHECK(d.verdict == PAUSE_WAIT && d.victim == 0);
    // cost = tail 10000/40000 + restore 190000/20000 + lost min(300, 20)
    CHECK(near(d.cost_s, 0.25 + 9.5 + 20.0, 1e-9));
    CHECK(near(d.bound_s, d.cost_s, 1e-9));
    CHECK(near(d.benefit_s, 300.0 - 0.25, 1e-9));

    // past the bound, the reservation still far: pause
    a.waited_s = d.bound_s;
    d = pause_decide(a, c, 1, r);
    CHECK(d.verdict == PAUSE_TAKE && d.victim == 0);
}

static void test_pause_not_when_the_reservation_is_near() {
    const pause_rules r;
    pause_ask a = lu2_ask();
    a.waited_s  = 1000.0;
    a.reserve_s = 25.0;   // a generation about to finish: waiting is cheaper
    const pause_candidate c[1] = { gen(0, 190000, 180000, 4000, 600.0, 25.0) };
    const auto d = pause_decide(a, c, 1, r);
    CHECK(d.verdict == PAUSE_NEAR);
    CHECK(d.benefit_s <= d.cost_s);
}

static void test_pause_rules_prune() {
    const pause_rules r;   // 256 tokens, 30 s
    pause_ask a = lu2_ask();
    a.waited_s = 1000.0;
    pause_candidate c[4] = {
        gen(0, 190000, 0, 100, 600.0, 300.0),    // inside its first tokens
        gen(1, 190000, 0, 4000, 5.0, 300.0),     // restored 5 s ago
        gen(2, 1000, 0, 4000, 600.0, 300.0),     // too small alone
        gen(3, 190000, 0, 4000, 600.0, 300.0),
    };
    c[3].n_gen_floor = 5000;   // resumed, owed a turn
    auto d = pause_decide(a, c, 4, r);
    CHECK(d.verdict == PAUSE_NO_VICTIM && d.victim == -1);
    CHECK(d.n_pruned[PAUSE_FIRST_TOKENS] == 1 && d.n_pruned[PAUSE_FRESH] == 1);
    CHECK(d.n_pruned[PAUSE_TOO_SMALL] == 1 && d.n_pruned[PAUSE_TURN_FLOOR] == 1);

    c[3].n_gen_floor = 0;
    d = pause_decide(a, c, 4, r);
    CHECK(d.verdict == PAUSE_TAKE && d.victim == 3);
}

static void test_pause_picks_the_cheapest() {
    const pause_rules r;
    pause_ask a = lu2_ask();
    a.waited_s = 1000.0;
    const pause_candidate c[3] = {
        gen(0, 200000, 0, 4000, 600.0, 300.0),        // nothing durable: the whole tail to write
        gen(1, 200000, 199000, 4000, 600.0, 300.0),   // write-through kept it durable
        gen(2, 120000, 0, 4000, 600.0, 300.0),        // small, but all of it to write
    };
    auto d = pause_decide(a, c, 3, r);
    CHECK(d.verdict == PAUSE_TAKE && d.victim == 2);   // 3 + 6 < 0.025 + 10
    a.write_cps = 4000.0;                              // slow writes: durable state wins
    d = pause_decide(a, c, 3, r);
    CHECK(d.verdict == PAUSE_TAKE && d.victim == 1);
}

static void test_pause_cold_and_unknown() {
    const pause_rules r;
    pause_ask a = lu2_ask();
    a.waited_s = 1000.0;
    const pause_candidate c[1] = { gen(0, 190000, 0, 4000, 600.0, BACKFILL_NEVER) };

    pause_ask b = a;
    b.read_cps = 0.0;
    CHECK(pause_decide(b, c, 1, r).verdict == PAUSE_COLD);

    // no budget known: the reservation is unknown, the victim's wait is the head's turn, and the pause is taken
    b = a;
    b.reserve_s = BACKFILL_NEVER;
    auto d = pause_decide(b, c, 1, r);
    CHECK(d.verdict == PAUSE_TAKE && near(d.lost_s, 20.0, 1e-9));

    // nothing known about either side: not priced
    b.head_turn_s = BACKFILL_NEVER;
    CHECK(pause_decide(b, c, 1, r).verdict == PAUSE_COLD);
}

// more waiters unblocked lower the bound, and with it the wait before the pause
static void test_pause_bound_per_waiter() {
    const pause_rules r;
    pause_ask a = lu2_ask();
    const pause_candidate c[1] = { gen(0, 190000, 0, 4000, 600.0, 300.0) };
    const double b1 = pause_decide(a, c, 1, r).bound_s;
    a.n_unblocked = 3;
    const double b3 = pause_decide(a, c, 1, r).bound_s;
    CHECK(near(b3, b1 / 3.0, 1e-9));
}

// lu2 12-29: the cheapest victim could not leave the pool. It is pruned, so the next one is taken, and with none
// left the verdict is no victim, never a pause that keeps its seat
static void test_pause_skips_an_unmovable_victim() {
    const pause_rules r;
    pause_ask a = lu2_ask();
    a.waited_s = 1000.0;
    pause_candidate c[2] = {
        gen(0, 200000, 199000, 4000, 600.0, 300.0),   // the cheapest, but its move is refused
        gen(1, 200000, 0, 4000, 600.0, 300.0),
    };
    c[0].movable = false;
    auto d = pause_decide(a, c, 2, r);
    CHECK(d.verdict == PAUSE_TAKE && d.victim == 1);
    CHECK(d.n_pruned[PAUSE_UNMOVABLE] == 1);

    c[1].movable = false;
    d = pause_decide(a, c, 2, r);
    CHECK(d.verdict == PAUSE_NO_VICTIM && d.victim == -1);
    CHECK(d.n_pruned[PAUSE_UNMOVABLE] == 2);
}

int main() {
    test_rate_converges_on_a_change();
    test_forecast();
    test_decide();
    test_overrun_feedback();
    test_forecast_span();
    test_pause_waits_its_bound_first();
    test_pause_not_when_the_reservation_is_near();
    test_pause_rules_prune();
    test_pause_picks_the_cheapest();
    test_pause_cold_and_unknown();
    test_pause_bound_per_waiter();
    test_pause_skips_an_unmovable_victim();
    printf("test-server-backfill: ok\n");
    return 0;
}

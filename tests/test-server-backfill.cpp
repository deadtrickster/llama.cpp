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

int main() {
    test_rate_converges_on_a_change();
    test_forecast();
    test_decide();
    test_overrun_feedback();
    printf("test-server-backfill: ok\n");
    return 0;
}

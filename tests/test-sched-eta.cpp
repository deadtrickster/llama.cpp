// [eta] the seat-wait term of the scheduler's time-to-first-token estimate: a seat frees at the j-th smallest
// of the ends of the jobs holding seats, so the estimate reads the finished turns' distribution at a quantile of
// that rank and not at the mean of every draw.

#include "../tools/server/server-sched-eta.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>

static int n_fail = 0;

static void check(bool ok, const char * what, double got, double want, double tol) {
    if (!ok) {
        n_fail++;
        std::printf("FAIL %s: got %.4f want %.4f (tol %.4f)\n", what, got, want, tol);
    } else {
        std::printf("ok   %s: %.4f\n", what, got);
    }
}

// finished turns on a box with a heavy tail: mostly 200-290 tokens, a fifth 600-1550, a few 4000-8000
static eta_turns box_turns() {
    eta_turns h;
    for (int i = 0; i < 100; i++) {
        h.add(200.0 + (i % 10) * 10.0);
    }
    for (int i = 0; i < 20; i++) {
        h.add(600.0 + i * 50.0);
    }
    for (int i = 0; i < 5; i++) {
        h.add(4000.0 + i * 1000.0);
    }
    return h;
}

static eta_rates box_rates() {
    eta_rates r;
    r.prefill_tps = 340.0;
    for (int i = 0; i < 5; i++) {
        r.prefill_tps_busy[i] = 340.0;
    }
    r.turn_s      = 60.0;
    r.turn_tps    = 10.0;
    r.turn_tokens = 600.0;
    r.fixed_s     = 3.0;
    r.fill_s      = 3.0;
    r.typ_tokens  = 1000.0;
    r.restore_tps[ETA_SRC_DISK] = 20000.0;
    r.restore_tps[ETA_SRC_PEER] = 8000.0;
    return r;
}

int main() {
    const eta_turns h = box_turns();

    // the histogram read as quantiles: its median is in the bulk, not at the mean the long turns pull up
    const double mean   = h.expected_left(0.0, -1.0);
    const double median = h.quantile(0.5);
    check(median > 200.0 && median < 400.0, "quantile(0.5) is in the bulk", median, 300.0, 100.0);
    check(mean > 500.0, "the mean sits well above the median", mean, 736.0, 250.0);
    check(h.cdf(300.0) > 0.4 && h.cdf(300.0) < 0.7, "cdf(300)", h.cdf(300.0), 0.5, 0.15);
    check(std::fabs(h.left_quantile(0.0, -1.0, 0.5) - median) < 1e-6, "left_quantile at 0 is quantile",
          h.left_quantile(0.0, -1.0, 0.5), median, 1e-6);
    // a generation that has made 250 tokens has less ahead at the same level
    const double l250 = h.left_quantile(250.0, -1.0, 0.5);
    check(l250 >= 0.0 && l250 < median, "left_quantile(250) < quantile(0.5)", l250, 20.0, 60.0);
    // the budget caps it
    check(h.left_quantile(0.0, 100.0, 0.9) <= 100.0, "left_quantile capped by the budget",
          h.left_quantile(0.0, 100.0, 0.9), 100.0, 1e-6);

    // the median of the j-th smallest of n draws
    check(std::fabs(eta_turns::order_p(1, 1) - 0.5) < 1e-3, "order_p(1,1)", eta_turns::order_p(1, 1), 0.5, 1e-3);
    check(std::fabs(eta_turns::order_p(6, 1) - 0.109) < 0.01, "order_p(6,1)", eta_turns::order_p(6, 1), 0.109, 0.01);
    check(std::fabs(eta_turns::order_p(6, 6) - 0.891) < 0.01, "order_p(6,6)", eta_turns::order_p(6, 6), 0.891, 0.01);
    check(eta_turns::order_p(6, 1) < eta_turns::order_p(6, 3) && eta_turns::order_p(6, 3) < eta_turns::order_p(6, 6),
          "order_p rises with the rank", eta_turns::order_p(6, 3), 0.45, 1.0);

    const eta_rates r = box_rates();

    // six seats, six running generations of the same age: a new arrival waits for the first of them to end,
    // which is the smallest of six remaining times, not the mean of one
    {
        eta_state st;
        st.reset(6, 0, 1 << 20, &h, r.turn_tps);
        for (int i = 0; i < 6; i++) {
            st.hold_seat(5.0 * i, 10.0, -1.0, h.expected_left(5.0 * i, -1.0) / 10.0, 1000);
        }
        const eta_parts p = eta_place(st, r, 1000, 0, ETA_SRC_NONE);
        // the smallest of six draws at its median: order_p(6,1) of the bulk at 10 t/s
        check(p.start_s > 8.0 && p.start_s < 25.0, "six seats: start is the order statistic, not the mean",
              p.start_s, 15.0, 8.0);
        check(p.start_s < 0.5 * (h.expected_left(0.0, -1.0) / 10.0), "and well under the mean of a draw",
              p.start_s, 15.0, 15.0);
    }

    // one seat and one holder: only that job's end matters, so the estimate is its median remaining turn
    {
        eta_state st;
        st.reset(1, 0, 1 << 20, &h, r.turn_tps);
        st.hold_seat(0.0, 10.0, -1.0, h.expected_left(0.0, -1.0) / 10.0, 1000);
        const eta_parts p = eta_place(st, r, 1000, 0, ETA_SRC_NONE);
        check(std::fabs(p.start_s - median / 10.0) < 2.0, "one seat: start is the holder's median",
              p.start_s, median / 10.0, 2.0);
    }

    // a queued seat holds for a finished turn, read at the same level, so the next arrival behind it is priced
    // from that turn's quantile rather than eta_turn_s
    {
        eta_state st;
        st.reset(1, 0, 1 << 20, &h, r.turn_tps);
        const eta_parts a = eta_place(st, r, 1000, 0, ETA_SRC_NONE);
        eta_commit(st, a, r.turn_s);
        const eta_parts b = eta_place(st, r, 1000, 0, ETA_SRC_NONE);
        // b waits for a's turn: a's fill (3 s) plus a turn at the median (24.5 s), not eta_turn_s (60 s)
        check(b.start_s > a.start_s + 15.0 && b.start_s < a.start_s + 45.0, "a queued seat's hold is a quantile turn",
              b.start_s, a.start_s + 25.0, 12.0);
        check(b.start_s < a.start_s + r.turn_s, "and it is not eta_turn_s", b.start_s, a.start_s + 25.0, 35.0);
    }

    // [eta-order] a queued request's saved state is read while it waits for its seat: the two overlap
    {
        eta_state st;
        st.reset(1, 0, 1 << 20, &h, r.turn_tps);
        st.hold_seat(0.0, 10.0, -1.0, 30.0, 1000);
        eta_rates rr = r;
        const eta_parts p = eta_place(st, rr, 100000, 100000, ETA_SRC_DISK);   // 100k tokens restored at 20k t/s
        const double restore = rr.restore_s(100000, ETA_SRC_DISK);
        check(restore > 4.0, "restore priced", restore, 5.0, 1.0);
        check(p.start_s > restore, "seat wait is the longer", p.start_s, 30.0, 25.0);
        check(std::fabs(p.total_s - (p.start_s + rr.fixed_s + p.prefill_s)) < 1e-6, "read overlaps the wait",
              p.total_s, p.start_s + rr.fixed_s + rr.prefill_s(0), 1e-6);
    }

    // without the finished turns' distribution the mean ends still stand
    {
        eta_state st;
        st.reset(1, 0, 1 << 20, nullptr, 0.0);
        st.hold(12.0, 1000);
        const eta_parts p = eta_place(st, r, 1000, 0, ETA_SRC_NONE);
        check(std::fabs(p.start_s - 12.0) < 1e-6, "a point job keeps its end", p.start_s, 12.0, 1e-6);
    }

    if (n_fail != 0) {
        std::printf("%d check(s) failed\n", n_fail);
        return 1;
    }
    std::printf("all checks passed\n");
    return 0;
}

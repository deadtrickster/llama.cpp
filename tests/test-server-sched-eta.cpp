// [eta] the time-to-first-token model: a FIFO schedule over seats and pool cells, no model
#include "server-sched-eta.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); exit(1); } } while (0)

static bool near(double a, double b, double eps = 1e-6) {
    return std::fabs(a - b) <= eps;
}

static eta_rates rates() {
    eta_rates r;
    r.prefill_tps                   = 1000.0;
    r.restore_tps[ETA_SRC_DISK]     = 10000.0;
    r.turn_s                        = 20.0;
    r.turn_tokens                   = 0.0;
    r.fill_s                        = 5.0;
    r.typ_tokens                    = 1000.0;
    return r;
}

// an idle box: the estimate is the restore and the prefill, and it grows with the prompt
static void test_no_waiters() {
    const eta_rates r = rates();
    eta_state st;
    st.reset(2, 100000, 100000);

    eta_parts p = eta_place(st, r, 2000, 0, ETA_SRC_NONE);
    CHECK(p.known);
    CHECK(near(p.start_s, 0.0) && near(p.seat_s, 0.0));
    CHECK(near(p.prefill_s, 2.0) && near(p.restore_s, 0.0) && near(p.total_s, 2.0));
    CHECK(p.ahead == 0);

    double prev = -1.0;
    for (size_t n = 0; n <= 64000; n += 4000) {
        const eta_parts q = eta_place(st, r, n, 0, ETA_SRC_NONE);
        CHECK(q.known && q.total_s >= prev);
        prev = q.total_s;
    }

    // a saved prefix restores faster than it prefills; more of it is never slower
    prev = 1e30;
    for (size_t d = 0; d <= 2000; d += 250) {
        const eta_parts q = eta_place(st, r, 2000, d, ETA_SRC_DISK);
        CHECK(q.total_s <= prev);
        prev = q.total_s;
    }
    p = eta_place(st, r, 2000, 1000, ETA_SRC_DISK);
    CHECK(near(p.restore_s, 0.1) && near(p.prefill_s, 1.0));

    // a resident sequence is free; an unmeasured source is priced as local disk; none ignores the depth
    CHECK(near(eta_place(st, r, 2000, 1000, ETA_SRC_VRAM).restore_s, 0.0));
    CHECK(near(eta_place(st, r, 2000, 1000, ETA_SRC_PEER).restore_s, 0.1));
    CHECK(near(eta_place(st, r, 2000, 1000, ETA_SRC_NONE).total_s, 1.0));   // caller passes d=0 for none

    // the fixed part is paid by every request
    eta_rates fx = r;
    fx.fixed_s = 0.5;
    p = eta_place(st, fx, 2000, 1000, ETA_SRC_DISK);
    CHECK(near(p.total_s, 1.6) && near(p.fixed_s, 0.5));

    // no restore measured: a saved prefix is not known, never priced as something else
    eta_rates cold = r;
    cold.restore_tps[ETA_SRC_DISK] = 0.0;
    CHECK(!eta_place(st, cold, 2000, 1000, ETA_SRC_PEER).known);
    CHECK(!eta_place(st, cold, 2000, 1000, ETA_SRC_DISK).known);
    CHECK(eta_place(st, cold, 2000, 1000, ETA_SRC_VRAM).known);
    CHECK(eta_place(st, cold, 2000, 0, ETA_SRC_NONE).known);
}

// every seat busy: the request starts at the earliest end
static void test_seats_busy() {
    const eta_rates r = rates();
    eta_state st;
    st.reset(2, 0, 1u << 30);
    CHECK(st.hold(30.0, 1000));
    CHECK(st.hold(10.0, 1000));
    const eta_parts p = eta_place(st, r, 1000, 0, ETA_SRC_NONE);
    CHECK(p.known && near(p.start_s, 10.0) && near(p.seat_s, 10.0) && near(p.total_s, 11.0));

    // a holder whose end is not known never frees its seat: a box full of them is not known
    eta_state stuck;
    stuck.reset(1, 0, 1u << 30);
    stuck.hold(INFINITY, 1000);
    CHECK(!eta_place(stuck, r, 1000, 0, ETA_SRC_NONE).known);
}

// N waiters: each one is later than the one before it, and the line drains seat by seat
static void test_n_waiters() {
    const eta_rates r = rates();
    eta_state st;
    st.reset(2, 0, 1u << 30);
    st.hold(10.0, 0);
    st.hold(20.0, 0);
    double prev = 0.0;
    for (int i = 0; i < 8; ++i) {
        const eta_parts p = eta_place(st, r, 1000, 0, ETA_SRC_NONE);
        CHECK(p.known && p.ahead == i && p.total_s >= prev);
        prev = p.total_s;
        eta_commit(st, p, r.turn_s);
    }
    // seats free at 10 and 20; each waiter holds 1 s of prefill + 20 s of turn:
    //   w0 10..11..31, w1 20..21..41, w2 31..32..52, w3 41..42..62
    eta_state chk;
    chk.reset(2, 0, 1u << 30);
    chk.hold(10.0, 0);
    chk.hold(20.0, 0);
    const double want[4] = { 11.0, 21.0, 32.0, 42.0 };
    for (int i = 0; i < 4; ++i) {
        const eta_parts p = eta_place(chk, r, 1000, 0, ETA_SRC_NONE);
        CHECK(near(p.total_s, want[i]));
        eta_commit(chk, p, r.turn_s);
    }

    // FIFO: a short request behind a long one does not start before it
    eta_state fifo;
    fifo.reset(4, 0, 1u << 30);
    fifo.hold(50.0, 0);
    fifo.hold(50.0, 0);
    fifo.hold(50.0, 0);
    const eta_parts a = eta_place(fifo, r, 100000, 0, ETA_SRC_NONE);
    CHECK(near(a.start_s, 0.0));
    eta_commit(fifo, a, r.turn_s);
    const eta_parts b = eta_place(fifo, r, 10, 0, ETA_SRC_NONE);
    CHECK(near(b.start_s, 50.0) && b.ahead == 1);
}

// a free seat but not the cells: the wait is for holders to give cells back, and it is reported as such
static void test_cell_shortfall() {
    eta_rates r = rates();
    r.turn_tokens = 1000.0;
    eta_state st;
    st.reset(4, 100000, 5000);
    st.hold(30.0, 60000);
    st.hold(12.0, 35000);
    // needs 21000 cells: 5000 free now, 40000 after 12 s
    const eta_parts p = eta_place(st, r, 20000, 0, ETA_SRC_NONE);
    CHECK(p.known && near(p.seat_s, 0.0) && near(p.start_s, 12.0) && near(p.total_s, 32.0));
    CHECK(p.cells == 21000);

    // more short means later, never earlier
    const eta_parts q = eta_place(st, r, 50000, 0, ETA_SRC_NONE);
    CHECK(q.start_s >= p.start_s && near(q.start_s, 30.0));

    // a need past the pool is capped at the pool: it still starts once everything is back
    const eta_parts big = eta_place(st, r, 500000, 0, ETA_SRC_NONE);
    CHECK(big.known && near(big.start_s, 30.0) && big.cells == 100000);

    // committing takes the cells: the next request waits for this one's end
    eta_commit(st, p, r.turn_s);
    const eta_parts after = eta_place(st, r, 20000, 0, ETA_SRC_NONE);
    CHECK(after.start_s >= p.start_s);
}

// EASY: behind a head waiting for cells, a small request runs now if it fits the cells the head never needs, or is
// done before the head starts; a big one waits its turn, and a long turn keeps it from borrowing the head's cells
static void test_backfill() {
    eta_rates r = rates();   // 1000 t/s prefill, 20 s turn
    eta_state st;
    st.reset(4, 100000, 30000);
    st.hold(60.0, 70000);
    const eta_parts head = eta_place(st, r, 50000, 0, ETA_SRC_NONE);
    CHECK(near(head.start_s, 60.0) && !head.backfill);
    eta_commit(st, head, r.turn_s);

    const eta_parts small = eta_place(st, r, 1000, 0, ETA_SRC_NONE);
    CHECK(small.known && small.backfill && near(small.start_s, 0.0) && near(small.total_s, 1.0));
    const eta_parts big = eta_place(st, r, 40000, 0, ETA_SRC_NONE);
    CHECK(!big.backfill && big.start_s >= 60.0);

    eta_rates slow = r;
    slow.turn_s = 100.0;
    CHECK(!eta_place(st, slow, 1000, 0, ETA_SRC_NONE).backfill);

    // a backfill takes a seat now; the line does not move for it
    eta_commit(st, small, r.turn_s);
    CHECK(st.seats_now == 2 && near(st.t_floor, 60.0));
    // no seat free now: nothing backfills
    eta_state full;
    full.reset(1, 100000, 90000);
    full.hold(30.0, 1000);
    CHECK(near(eta_place(full, r, 1000, 0, ETA_SRC_NONE).start_s, 30.0));
}

// a held conversation counts only where the launch would reuse it: its cells when the prompt extends them, its
// newest checkpoint when the prompt diverges inside its last turn, else nothing
static void test_held_reuse() {
    size_t c = 0;
    CHECK(eta_held_reuse({ 1, 800, 700, ETA_SRC_VRAM }, 1000, c) && c == 800);
    CHECK(eta_held_reuse({ 1, 1200, 900, ETA_SRC_VRAM }, 1000, c) && c == 900);
    CHECK(!eta_held_reuse({ 1, 1200, 1100, ETA_SRC_VRAM }, 1000, c));
    CHECK(!eta_held_reuse({ 1, 1200, 0, ETA_SRC_VRAM }, 1000, c));
}

// a holder's end from the turns that finished: what is left past n tokens, capped by its budget
static void test_turns() {
    eta_turns t;
    CHECK(t.expected_left(0, -1) < 0.0);
    for (int i = 0; i < 100; ++i) {
        t.add(1000.0);   // bin [512, 1024)
    }
    CHECK(near(t.expected_left(0, -1), 768.0, 1e-6));
    CHECK(near(t.expected_left(800, -1), 112.0, 1e-6));
    CHECK(t.expected_left(2000, -1) < 0.0);
    CHECK(near(t.expected_left(0, 50), 50.0));
    for (int i = 0; i < 100; ++i) {
        t.add(10000.0);  // bin [8192, 16384)
    }
    // past the short turns, only the long ones are left: far more ahead than one typical turn says
    CHECK(t.expected_left(1100, -1) > 10000.0);
}

// the prefill rate is the one measured beside as many decoding seats as there are now
static void test_prefill_busy() {
    eta_rates r = rates();
    r.prefill_tps_busy[3] = 100.0;
    r.busy = 3;
    CHECK(near(r.prefill_s(1000), 10.0));
    r.busy = 0;
    CHECK(near(r.prefill_s(1000), 1.0));
    r.busy = 9;
    CHECK(near(r.prefill_s(1000), 1.0));
}

// rates not measured: nothing is known, and an unknown placement leaves everything behind it unknown
static void test_cold() {
    eta_rates r;
    eta_state st;
    st.reset(1, 0, 1u << 30);
    const eta_parts p = eta_place(st, r, 1000, 0, ETA_SRC_NONE);
    CHECK(!p.known);
    eta_commit(st, p, 0.0);
    const eta_parts q = eta_place(st, rates(), 1000, 0, ETA_SRC_NONE);
    CHECK(!q.known);
}

// the board: a probe counts from now, a listed task's own estimate shrinks with age, an unknown one is -1
static void test_board() {
    eta_snapshot s;
    s.t_ms  = 1000;
    s.rates = rates();
    s.tail.reset(1, 0, 1u << 30);
    s.tail.hold(10.0, 0);
    s.n_listed  = 1;
    s.listed[0] = { 7, 4.0f, 3.0f, 1 };
    eta_board b;
    eta_meta  m;
    CHECK(!b.probe(1000, 0, ETA_SRC_NONE, 1000, &m).known);   // nothing published yet
    b.publish(s);
    eta_parts p = b.probe(1000, 0, ETA_SRC_NONE, 1000, &m);
    CHECK(p.known && near(p.total_s, 11.0));
    p = b.probe(1000, 0, ETA_SRC_NONE, 4000, &m);
    CHECK(near(p.start_s, 7.0) && near(p.total_s, 8.0) && m.age_ms == 3000);
    p = b.probe(1000, 0, ETA_SRC_NONE, 60000, &m);
    CHECK(near(p.start_s, 0.0) && near(p.total_s, 1.0));
    CHECK(b.eta_ms(7, 1000) == 4000 && b.eta_ms(7, 2500) == 2500 && b.eta_ms(7, 9000) == 0);
    CHECK(b.eta_ms(8, 1000) == -1);

    // a conversation this box holds in memory is priced from there, whatever the caller said
    eta_snapshot h = s;
    h.n_held  = 1;
    h.held[0] = { eta_key_hash("conv-1", 6), 800, 0, ETA_SRC_VRAM };
    b.publish(h);
    size_t  d_used = 0;
    eta_src s_used = ETA_SRC_NONE;
    p = b.probe(1000, 0, ETA_SRC_NONE, 1000, &m, eta_key_hash("conv-1", 6), &d_used, &s_used);
    CHECK(d_used == 800 && s_used == ETA_SRC_VRAM && near(p.restore_s, 0.0) && near(p.total_s, 10.2));
    p = b.probe(1000, 0, ETA_SRC_NONE, 1000, &m, eta_key_hash("conv-2", 6), &d_used, &s_used);
    CHECK(d_used == 0 && s_used == ETA_SRC_NONE && near(p.total_s, 11.0));
    b.publish(s);

    char buf[1024];
    const int len = eta_format_json(buf, sizeof(buf), b.probe(1000, 500, ETA_SRC_PEER, 1000, &m), m, 1000, 500, ETA_SRC_PEER);
    CHECK(len > 0 && (size_t) len < sizeof(buf) && buf[0] == '{' && buf[len - 1] == '}');
    CHECK(strstr(buf, "\"eta_ms\":10550") != nullptr);
    CHECK(strstr(buf, "\"src\":\"peer\"") != nullptr);
    CHECK(eta_src_parse("local", 5) == ETA_SRC_DISK && eta_src_parse("peer", 4) == ETA_SRC_PEER &&
          eta_src_parse("x", 1) == ETA_SRC_NONE);
}

// cheap enough to ask per request: a probe behind a full line, and a full rebuild of the line
static void test_cost() {
    const eta_rates r = rates();
    eta_snapshot s;
    s.t_ms  = 0;
    s.rates = r;
    s.tail.reset(4, 500000, 10000);
    for (int i = 0; i < 4; ++i) {
        s.tail.hold(10.0 * (i + 1), 100000);
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (int rep = 0; rep < 1000; ++rep) {
        eta_state st = s.tail;
        for (int i = 0; i < ETA_MAX_WAITERS; ++i) {
            eta_commit(st, eta_place(st, r, 50000, 40000, ETA_SRC_DISK), r.turn_s);
        }
    }
    const double build_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 1000;
    for (int i = 0; i < ETA_MAX_WAITERS; ++i) {
        eta_commit(s.tail, eta_place(s.tail, r, 50000, 40000, ETA_SRC_DISK), r.turn_s);
    }
    eta_board b;
    b.publish(s);
    const auto t1 = std::chrono::steady_clock::now();
    double sink = 0.0;
    for (int rep = 0; rep < 100000; ++rep) {
        sink += b.probe(50000 + rep % 7, 40000, ETA_SRC_PEER, 0, nullptr).total_s;
    }
    const double probe_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t1).count() / 100000;
    printf("eta: rebuild of %d waiters %.2f us, probe %.3f us (%g)\n", ETA_MAX_WAITERS, build_us, probe_us, sink);
    CHECK(build_us < 500.0);
    CHECK(probe_us < 50.0);
}

int main() {
    test_no_waiters();
    test_seats_busy();
    test_n_waiters();
    test_cell_shortfall();
    test_backfill();
    test_held_reuse();
    test_turns();
    test_prefill_busy();
    test_cold();
    test_board();
    test_cost();
    printf("test-server-sched-eta: ok\n");
    return 0;
}

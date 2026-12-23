// [rt-sched] the decode scheduler's policy against a simulated device: step prices by membership, no model
#include "server-rt-sched.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); exit(1); } } while (0)

struct sim_seq {
    server_rt_seq s;
    double        cost_ms;  // what this sequence adds to a step
    int64_t       steps = 0;
};

struct sim_result {
    double tps[8] = {};
    double slow_share = 0;
};

// one token per step per sequence; a step costs base + the sum of its members
static sim_result run(server_rt_params p, std::vector<sim_seq> seqs, double base_ms, double seconds,
                      int spike_from = -1, int spike_n = 0, double spike_ms = 0) {
    server_rt_sched rt(p);
    int64_t now = 1000000;
    const int64_t end = now + (int64_t) (seconds * 1e6);
    int64_t t_slow = 0, t_all = 0;
    for (int step = 0; now < end; step++) {
        std::vector<server_rt_seq> in;
        for (auto & q : seqs) {
            in.push_back(q.s);
        }
        const auto pl = rt.plan(now, in, 8);
        double ms = base_ms;
        bool any_slow = false;
        for (auto & q : seqs) {
            if (pl.kind == RT_FAST && pl.is_slow(q.s.id)) {
                continue;
            }
            ms += q.cost_ms;
            any_slow |= pl.is_slow(q.s.id);
        }
        if (step >= spike_from && step < spike_from + spike_n) {
            ms += spike_ms;   // another process took the cores for this step
        }
        const int64_t dt = (int64_t) (ms * 1000);
        now += dt;
        t_all += dt;
        if (any_slow) {
            t_slow += dt;
        }
        for (auto & q : seqs) {
            if (pl.kind == RT_FAST && pl.is_slow(q.s.id)) {
                continue;
            }
            if (!q.s.prefill) {
                q.s.n_gen++;
                q.s.depth++;
                q.steps++;
            }
        }
        rt.observe(pl.kind == RT_FAST ? RT_FAST : (pl.kind == RT_ALL ? RT_ALL : RT_FULL), pl.split, dt);
    }
    sim_result r;
    for (auto & q : seqs) {
        r.tps[q.s.id] = (double) q.steps / seconds;
    }
    r.slow_share = (double) t_slow / (double) t_all;
    return r;
}

static sim_seq mk(int id, int cls, int64_t depth, double cost, bool prefill = false) {
    sim_seq q;
    q.s.id      = id;
    q.s.task_id = 100 + id;
    q.s.cls     = cls;
    q.s.depth   = depth;
    q.s.prefill = prefill;
    q.s.n_gen   = prefill ? 0 : 1;
    q.cost_ms   = cost;
    return q;
}

int main() {
    // the measured shape: a short chat alone at 9.5 ms, beside a 230k coding session every step is ~66 ms
    const std::vector<sim_seq> chat_and_deep = { mk(0, 0, 2000, 1.5), mk(1, 1, 230000, 56.5) };

    server_rt_params off;
    const auto r_off = run(off, chat_and_deep, 8.0, 20.0);
    printf("off: chat %.1f tok/s, deep %.1f tok/s\n", r_off.tps[0], r_off.tps[1]);
    CHECK(r_off.tps[0] < 16.0 && r_off.tps[1] > 14.0);

    server_rt_params on;
    on.on = true;
    const auto r_on = run(on, chat_and_deep, 8.0, 20.0);
    printf("on : chat %.1f tok/s, deep %.1f tok/s, slow share %.2f\n", r_on.tps[0], r_on.tps[1], r_on.slow_share);
    // the chat holds its 50 tok/s target, the deep session keeps more than the 20% floor
    CHECK(r_on.tps[0] >= 48.0);
    CHECK(r_on.slow_share >= 0.2);
    CHECK(r_on.tps[1] >= 0.2 * r_off.tps[1]);

    // stalls during the first price probes must not talk the scheduler out of splitting
    const auto r_spike = run(on, chat_and_deep, 8.0, 2.0, 1, 3, 80.0);
    printf("spiked probes: chat %.1f tok/s\n", r_spike.tps[0]);
    CHECK(r_spike.tps[0] >= 40.0);

    // a tighter target costs background more, never below its floor
    server_rt_params tight = on;
    tight.itl_ms = 10.0f;
    const auto r_tight = run(tight, chat_and_deep, 8.0, 20.0);
    printf("itl 10: chat %.1f tok/s, deep %.1f tok/s, slow share %.2f\n", r_tight.tps[0], r_tight.tps[1], r_tight.slow_share);
    CHECK(r_tight.tps[0] > r_on.tps[0]);
    CHECK(r_tight.slow_share >= 0.18);

    // nothing to gain: similar costs merge, so the scheduler only costs a probe now and then
    const std::vector<sim_seq> alike = { mk(0, 0, 2000, 1.5), mk(1, 1, 20000, 3.0) };
    const auto r_alike_off = run(off, alike, 8.0, 10.0);
    const auto r_alike_on  = run(on, alike, 8.0, 10.0);
    printf("alike: off %.1f/%.1f on %.1f/%.1f\n", r_alike_off.tps[0], r_alike_off.tps[1], r_alike_on.tps[0], r_alike_on.tps[1]);
    CHECK(r_alike_on.tps[1] >= 0.95 * r_alike_off.tps[1]);

    // two background sessions and no human: nothing is split
    const std::vector<sim_seq> no_human = { mk(0, 1, 2000, 1.5), mk(1, 1, 230000, 56.5) };
    const auto r_nh = run(on, no_human, 8.0, 5.0);
    CHECK(r_nh.tps[0] == r_nh.tps[1]);

    // a deep human conversation beside a short one: even wall-time split, not the background floor
    const std::vector<sim_seq> two_humans = { mk(0, 0, 2000, 1.5), mk(1, 0, 230000, 56.5) };
    const auto r_h = run(on, two_humans, 8.0, 20.0);
    printf("two humans: short %.1f deep %.1f share %.2f\n", r_h.tps[0], r_h.tps[1], r_h.slow_share);
    CHECK(r_h.slow_share >= 0.48);
    CHECK(r_h.tps[1] >= r_off.tps[1] * 0.5);

    // a background cold prefill is slow work at any depth, the chat decodes beside it
    const std::vector<sim_seq> cold = { mk(0, 0, 2000, 1.5), mk(1, 1, 0, 400.0, true) };
    const auto r_cold = run(on, cold, 8.0, 30.0);
    printf("cold prefill: chat %.1f tok/s, share %.2f\n", r_cold.tps[0], r_cold.slow_share);
    CHECK(r_cold.tps[0] > 30.0);
    CHECK(r_cold.slow_share >= 0.2);

    // credit is bounded: a long fast run banks at most burst tokens
    {
        server_rt_sched rt(on);
        server_rt_seq s = mk(0, 0, 100, 1).s;
        int64_t now = 1000;
        for (int i = 0; i < 1000; i++) {
            rt.plan(now, { s }, 2);
            now += 1000;   // 1 ms per token against a 20 ms target
            s.n_gen++;
        }
        CHECK(rt.credit(0) <= on.burst + 1e-9);
    }

    // the stats see both classes with the flag off
    {
        server_rt_sched rt(off);
        server_rt_seq a = mk(0, 0, 100, 1).s;
        server_rt_seq b = mk(1, 1, 100, 1).s;
        int64_t now = 1000000;
        for (int i = 0; i < 100; i++) {
            rt.plan(now, { a, b }, 2);
            now += 10000;
            a.n_gen++;
            b.n_gen += 2;
        }
        server_rt_stats st;
        rt.summarize(now, st);
        printf("stats: itl p50 %.2f/%.2f gap p50 %.2f/%.2f tps %.1f/%.1f\n",
               st.itl_p50[0], st.itl_p50[1], st.gap_p50[0], st.gap_p50[1], st.tps[0], st.tps[1]);
        CHECK(st.tokens[0] == 99 && st.tokens[1] == 198);
        CHECK(st.gap_p50[0] > 9.9 && st.gap_p50[0] < 10.1);
        CHECK(st.itl_p50[1] > 4.9 && st.itl_p50[1] < 5.1);
        CHECK(st.tps[0] > 99 && st.tps[0] < 101);
        CHECK(st.tps[1] > 199 && st.tps[1] < 201);
    }

    printf("OK\n");
    return 0;
}

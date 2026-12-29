// [sched] the EXPLAIN ring, the statistics collector and the shadow cost model, no model
#include "server-sched-observe.h"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); exit(1); } } while (0)

// every allocation in the process, so a hot path can be shown to make none
static std::atomic<uint64_t> g_allocs{0};

void * operator new(size_t n) {
    g_allocs.fetch_add(1, std::memory_order_relaxed);
    void * p = std::malloc(n ? n : 1);
    if (p == nullptr) {
        throw std::bad_alloc();
    }
    return p;
}
void * operator new[](size_t n) {
    return operator new(n);
}
void operator delete(void * p) noexcept {
    std::free(p);
}
void operator delete[](void * p) noexcept {
    std::free(p);
}
void operator delete(void * p, size_t) noexcept {
    std::free(p);
}
void operator delete[](void * p, size_t) noexcept {
    std::free(p);
}

static sched_explain_rec rec(uint8_t type, int task, bool agree = true) {
    sched_explain_rec r;
    r.type  = type;
    r.task  = task;
    r.slot  = task % 4;
    r.agree = agree;
    r.mode  = agree ? SM_OFF : SM_HEURISTIC;
    return r;
}

// the ring keeps the newest records only, and a read returns them oldest first
static void test_ring_is_bounded() {
    sched_explain_ring ring;
    ring.init(16);
    for (int i = 0; i < 100; ++i) {
        auto r = rec(SD_ADMIT, i);
        CHECK(ring.push(r) == (uint64_t) i + 1);
    }
    CHECK(ring.total() == 100);
    std::vector<sched_explain_rec> out;
    sched_explain_ring::filter f;
    f.n = 1000;
    ring.read(f, out);
    CHECK(out.size() == 16);
    CHECK(out.front().id == 85 && out.back().id == 100);
    for (size_t i = 1; i < out.size(); ++i) {
        CHECK(out[i].id == out[i - 1].id + 1);
    }

    f.n = 5;
    ring.read(f, out);
    CHECK(out.size() == 5 && out.front().id == 96 && out.back().id == 100);

    f.n     = 100;
    f.since = 98;
    ring.read(f, out);
    CHECK(out.size() == 2 && out.front().id == 99);
}

static void test_ring_filters() {
    sched_explain_ring ring;
    ring.init(64);
    for (int i = 0; i < 40; ++i) {
        auto r = rec((uint8_t) (i % SD_COUNT), i, i % 5 != 0);
        ring.push(r);
    }
    std::vector<sched_explain_rec> out;
    sched_explain_ring::filter f;
    f.n    = 100;
    f.type = SD_VICTIM;
    ring.read(f, out);
    CHECK(out.size() == 5);
    for (const auto & r : out) {
        CHECK(r.type == SD_VICTIM);
    }
    f      = {};
    f.n    = 100;
    f.task = 17;
    ring.read(f, out);
    CHECK(out.size() == 1 && out[0].task == 17);
    f          = {};
    f.n        = 100;
    f.disagree = true;
    ring.read(f, out);
    CHECK(out.size() == 8);
    for (const auto & r : out) {
        CHECK(!r.agree);
    }
}

// pushing records, sampling statistics, pricing and formatting a log line allocate nothing once the ring exists
static void test_hot_path_allocates_nothing() {
    sched_observer o;
    o.init(4096, /*log*/ true, /*stats*/ true, /*shadow*/ true);
    char line[1024];

    const uint64_t before = g_allocs.load();
    for (int i = 0; i < 20000; ++i) {
        o.stats.add(SS_PREFILL_TPS, sched_stats::prefill_bucket(i * 64, i % 4), 2000.0 + (i % 7), i);
        o.stats.add(SS_DECODE_MS, sched_stats::decode_bucket(1 + i % 8, 1 + i % 4, i * 64), 25.0 + (i % 3), i);
        const sched_cost cost{ o.stats, i };
        sched_trust t = ST_NONE;
        double tick = 0.0;
        (void) cost.cadence_chunk(8192, i * 64, 1 + i % 4, 150.0, &t, &tick);
        (void) cost.prefill_span_ms(0, 100000, 1, &t);
        (void) cost.victim_ms(i % 2 == 0, i % 3 == 0, 4096, 4096, &t);

        sched_explain_rec r = rec((uint8_t) (i % SD_COUNT), i, i % 3 != 0);
        r.n_cand = 4;
        for (int k = 0; k < 4; ++k) {
            r.cand[k].slot     = (int16_t) k;
            r.cand[k].n_tokens = 1000 * k;
            r.cand[k].rule     = k == 1 ? SR_R8 : SR_NONE;
            r.cand[k].cost_ms  = 10.0f * k;
        }
        if (o.record(r)) {
            sched_explain_format(r, line, sizeof(line));
        }
    }
    const uint64_t n = g_allocs.load() - before;
    if (n != 0) {
        fprintf(stderr, "hot path allocated %llu times\n", (unsigned long long) n);
    }
    CHECK(n == 0);
    CHECK(o.ring.total() == 20000);
    CHECK(o.n_type[SD_ADMIT].load() == (20000 + SD_COUNT - 1) / SD_COUNT);
    CHECK(strstr(line, "[explain] #") == line);
}

// a row is trusted only with enough samples, a low spread, a recent update and small residuals
static void test_trust_transitions() {
    sched_stats st;
    const int b = sched_stats::prefill_bucket(0, 0);
    CHECK(st.get(SS_PREFILL_TPS, b, 0).trust == ST_COLD);
    CHECK(st.get(SS_PREFILL_TPS, b, 0).value < 0.0);
    for (int i = 0; i < 19; ++i) {
        st.add(SS_PREFILL_TPS, b, 2800.0 + (i % 2 ? 50.0 : -50.0), 1000);
    }
    CHECK(st.get(SS_PREFILL_TPS, b, 1000).trust == ST_COLD);
    st.add(SS_PREFILL_TPS, b, 2800.0, 1000);
    const auto e = st.get(SS_PREFILL_TPS, b, 1000);
    CHECK(e.trust == ST_TRUSTED);
    CHECK(std::fabs(e.value - 2800.0) < 30.0);
    CHECK(e.upper > e.value);

    // an hour without a sample: stale
    CHECK(st.get(SS_PREFILL_TPS, b, 1000 + 3600 * 1000 + 1).trust == ST_STALE);

    // a noisy row: the coefficient of variation is over the bound
    const int b2 = sched_stats::prefill_bucket(100000, 1);
    for (int i = 0; i < 40; ++i) {
        st.add(SS_PREFILL_TPS, b2, i % 2 ? 100.0 : 3000.0, 0);
    }
    CHECK(st.get(SS_PREFILL_TPS, b2, 0).trust == ST_CV);

    // the rate moves: estimates miss by 2x for a while, the residual rises over the bound, then recovers
    const int b3 = sched_stats::decode_bucket(4, 2, 0);
    for (int i = 0; i < 100; ++i) {
        st.add(SS_DECODE_MS, b3, 30.0, 0);
    }
    CHECK(st.get(SS_DECODE_MS, b3, 0).trust == ST_TRUSTED);
    bool went_residual = false;
    for (int i = 0; i < 60; ++i) {
        st.add(SS_DECODE_MS, b3, i % 2 ? 60.0 : 20.0, 0);
        went_residual = went_residual || st.get(SS_DECODE_MS, b3, 0).trust == ST_RESIDUAL ||
                        st.get(SS_DECODE_MS, b3, 0).trust == ST_CV;
    }
    CHECK(went_residual);
    int n = 0;
    while (st.get(SS_DECODE_MS, b3, 0).trust != ST_TRUSTED) {
        st.add(SS_DECODE_MS, b3, 40.0, 0);
        CHECK(++n < 2000);
    }

    // bad samples are ignored
    const auto r0 = st.row(SS_DECODE_MS, b3);
    st.add(SS_DECODE_MS, b3, -1.0, 0);
    st.add(SS_DECODE_MS, b3, NAN, 0);
    st.add(SS_DECODE_MS, 999, 1.0, 0);
    CHECK(st.row(SS_DECODE_MS, b3).n == r0.n);
}

static void test_buckets() {
    CHECK(sched_stats::prefill_bucket(0, 0) == 0);
    CHECK(sched_stats::prefill_bucket(32768, 1) == 5);
    CHECK(sched_stats::prefill_bucket(10'000'000, 9) == 63);
    CHECK(sched_stats::decode_bucket(1, 1, 0) == 0);
    CHECK(sched_stats::decode_bucket(2, 1, 0) == 8);
    CHECK(sched_stats::decode_bucket(4, 1, 0) == 16);
    CHECK(sched_stats::decode_bucket(5, 1, 0) == 24);
    CHECK(sched_stats::decode_bucket(1000, 9, 100000) == 63);
    CHECK(sched_stats::size_bin(0) == 0 && sched_stats::size_bin(8192) == 1 && sched_stats::size_bin(600000) == 4);
    CHECK(sched_stats::tier_bucket(2, 200000) == 13);
    char d[96];
    sched_stats::bucket_desc(SS_PREFILL_TPS, 5, d, sizeof(d));
    CHECK(strcmp(d, "depth 32k-64k, 1 decoding") == 0);
}

static void test_cost_model() {
    sched_stats st;
    // prefill beside one decoding stream: 4000 tok/s at depth 0, 2000 past 64k; decode 30 ms
    for (int i = 0; i < 30; ++i) {
        st.add(SS_PREFILL_TPS, sched_stats::prefill_bucket(0, 1), 4000.0, 0);
        st.add(SS_PREFILL_TPS, sched_stats::prefill_bucket(70000, 1), 2000.0, 0);
        st.add(SS_PREFILL_TPS, sched_stats::prefill_bucket(0, 0), 5000.0, 0);
        st.add(SS_PREFILL_TPS, sched_stats::prefill_bucket(32768, 0), 5000.0, 0);
        st.add(SS_RESTORE_GBPS, sched_stats::tier_bucket(1, 50000), 2.0, 0);
        st.add(SS_PARK_MS, sched_stats::tier_bucket(0, 50000), 400.0, 0);
        st.add(SS_RESUME_MS, sched_stats::tier_bucket(0, 50000), 300.0, 0);
    }
    const sched_cost cost{ st, 0 };
    sched_trust t = ST_NONE;
    double tick = 0.0;
    // 512 at 4000 tok/s is 128 ms, 1024 is 256 ms: under a 150 ms bound the chunk is 512
    CHECK(cost.cadence_chunk(8192, 0, 1, 150.0, &t, &tick) == 512);
    CHECK(t == ST_TRUSTED);
    CHECK(std::fabs(tick - 128.0) < 1.0);
    // nothing fits: the smallest shape
    t = ST_NONE;
    CHECK(cost.cadence_chunk(8192, 70000, 1, 150.0, &t, &tick) == 512);
    // a generous bound: the largest shape under the cap
    t = ST_NONE;
    CHECK(cost.cadence_chunk(4096, 0, 1, 5000.0, &t, nullptr) == 4096);
    // a missing row: no answer, and the trust says why
    t = ST_NONE;
    CHECK(cost.cadence_chunk(8192, 0, 3, 150.0, &t, nullptr) == -1);
    CHECK(t == ST_COLD);

    // a span is priced bin by bin: 32768 at 5000 + 7232 at 5000
    t = ST_NONE;
    CHECK(std::fabs(cost.prefill_span_ms(0, 40000, 0, &t) - 8000.0) < 1.0);
    CHECK(t == ST_TRUSTED);

    // 1 GB at 2 GB/s
    t = ST_NONE;
    CHECK(std::fabs(cost.restore_ms(1, 50000, 1e9, &t) - 500.0) < 1.0);

    // a parked prefill costs its write and its read; a drop costs its prefill again
    t = ST_NONE;
    CHECK(std::fabs(cost.victim_ms(false, false, 50000, 50000, &t) - 700.0) < 1.0);
    t = ST_NONE;
    CHECK(std::fabs(cost.victim_ms(false, true, 10000, 10000, &t) - 2000.0) < 1.0);
}

static void test_json_and_format() {
    sched_observer o;
    o.init(8, /*log*/ false, /*stats*/ true, /*shadow*/ true);
    sched_explain_rec r = rec(SD_VICTIM, 7, false);
    r.action = SA_VICTIM_PREFILL;
    r.site   = "make_room";
    r.chosen = 2;
    r.shadow_chosen = 1;
    r.shadow = SA_VICTIM_RUNNER;
    r.mode   = SM_COST;
    r.trust  = ST_TRUSTED;
    r.v[0]   = 4096;
    r.est[0] = 12.5f;
    r.n_cand = 2;
    r.cand[0].slot = 1;
    r.cand[0].cost_ms = 3.0f;
    r.cand[1].slot = 2;
    r.cand[1].rule = SR_R8;
    CHECK(!o.record(r));   // not logged: --sched-explain-log is off
    CHECK(o.n_disagree[SD_VICTIM].load() == 1);

    sched_explain_ring::filter f;
    const std::string js = o.explain_json(f);
    CHECK(js.find("\"type\":\"victim\"") != std::string::npos);
    CHECK(js.find("\"action\":\"prefill\"") != std::string::npos);
    CHECK(js.find("\"pruned_by\":\"R8\"") != std::string::npos);
    CHECK(js.find("\"n_more\":4096") != std::string::npos);
    CHECK(js.find("\"agree\":false") != std::string::npos);

    char line[512];
    sched_explain_format(r, line, sizeof(line));
    CHECK(strstr(line, "victim prefill") != nullptr);
    CHECK(strstr(line, "DISAGREE") != nullptr);
    CHECK(strstr(line, " R8") != nullptr);

    o.stats.add(SS_RESTORE_GBPS, sched_stats::tier_bucket(1, 1000), 2.2, 0);
    const std::string sj = o.stats_json(0);
    CHECK(sj.find("\"stat\":\"restore_gbps\"") != std::string::npos);
    CHECK(sj.find("\"trust\":\"cold\"") != std::string::npos);
    const std::string m = o.metrics(0);
    CHECK(m.find("llamacpp:sched_decisions_total{type=\"victim\"} 1") != std::string::npos);
    CHECK(m.find("llamacpp:sched_stat_n{stat=\"restore_gbps\",key=\"disk, <8k\"} 1") != std::string::npos);

    // a tiny buffer truncates, never overruns
    char tiny[16];
    sched_explain_format(r, tiny, sizeof(tiny));
    CHECK(strlen(tiny) < sizeof(tiny));

    // a ring of zero: off, nothing kept
    sched_observer off;
    off.init(0, true, false, false);
    CHECK(!off.explain && !off.on());
    CHECK(!off.record(r));
}

int main() {
    test_ring_is_bounded();
    test_ring_filters();
    test_hot_path_allocates_nothing();
    test_trust_transitions();
    test_buckets();
    test_cost_model();
    test_json_and_format();
    printf("ok\n");
    return 0;
}

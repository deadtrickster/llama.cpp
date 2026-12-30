// [graph-degrade] a failed graph instantiation frees held graphs of other keys and is tried again; new captures then
// wait 64 << (failures - 1) computes, and 8 failures in a row stop new captures.

#include "../ggml/src/ggml-cuda/graph-cache.h"

#include <cstdint>
#include <cstdio>
#include <memory>
#include <unordered_map>
#include <vector>

struct fake_graph {
    int64_t           last_used_time = 0;
    std::vector<int>  instances; // non-empty once captured
    std::vector<char> node_props;
};

using fake_map = std::unordered_map<uint64_t, std::unique_ptr<fake_graph>>;

static int n_fail = 0;

#define CHECK(c)                                                         \
    do {                                                                 \
        if (!(c)) {                                                      \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #c); \
            n_fail++;                                                    \
        }                                                                \
    } while (0)

static void add(fake_map & m, uint64_t key, int64_t t, bool captured) {
    auto g            = std::make_unique<fake_graph>();
    g->last_used_time = t;
    if (captured) {
        g->instances.push_back(1);
    }
    m.emplace(key, std::move(g));
}

// the instantiation fails `fails` times, then succeeds
struct fake_instantiate {
    int fails;
    int calls = 0;
    bool operator()() {
        return ++calls > fails;
    }
};

static void test_frees_lru_captured_other_key() {
    fake_map         m;
    ggml_graph_retry r;
    add(m, 1, 10, true);  // the key being captured: never freed
    add(m, 2, 20, true);
    add(m, 3, 5, false);  // uncaptured: frees no executable, left alone
    add(m, 4, 30, true);
    fake_instantiate inst{ 1 };
    const int n = ggml_graph_cache_instantiate_degrade(m, uint64_t(1), r, (ggml_graph_cache_spares<fake_map> *) nullptr, inst);
    CHECK(n == 1);
    CHECK(inst.calls == 2);
    CHECK(m.count(1) == 1 && m.count(2) == 0 && m.count(3) == 1 && m.count(4) == 1);
    CHECK(r.failures == 1 && !r.off);
    CHECK(r.retry_at == r.tick + ggml_graph_retry::retry_steps);
}

static void test_nothing_left_to_free() {
    fake_map         m;
    ggml_graph_retry r;
    add(m, 1, 10, true);
    add(m, 2, 20, false);
    fake_instantiate inst{ 100 };
    CHECK(ggml_graph_cache_instantiate_degrade(m, uint64_t(1), r, (ggml_graph_cache_spares<fake_map> *) nullptr, inst) == -1);
    CHECK(inst.calls == 1);
    CHECK(m.size() == 2);
}

static void test_clean_instantiation_frees_nothing() {
    fake_map         m;
    ggml_graph_retry r;
    add(m, 1, 10, true);
    add(m, 2, 20, true);
    r.failures = 3;
    fake_instantiate inst{ 0 };
    CHECK(ggml_graph_cache_instantiate_degrade(m, uint64_t(1), r, (ggml_graph_cache_spares<fake_map> *) nullptr, inst) == 0);
    CHECK(m.size() == 2);
    CHECK(r.failures == 0);
}

static void test_pause_doubles_then_off() {
    ggml_graph_retry r;
    CHECK(r.may_capture());
    for (uint32_t k = 0; k + 1 < ggml_graph_retry::give_up; ++k) {
        r.failed();
        const uint64_t pause = ggml_graph_retry::retry_steps << k;
        CHECK(r.retry_at == r.tick + pause);
        for (uint64_t i = 0; i < pause; ++i) {
            CHECK(!r.may_capture());
            r.tick++;
        }
        CHECK(r.may_capture());
    }
    CHECK(!r.off);
    r.failed();
    CHECK(r.off);
    r.tick += uint64_t(1) << 40;
    CHECK(!r.may_capture());
}

static void test_success_between_failures_resets_the_count() {
    ggml_graph_retry r;
    for (int i = 0; i < 20; ++i) {
        r.failed();
        r.tick = r.retry_at;
        r.succeeded();
    }
    CHECK(!r.off && r.failures == 0 && r.may_capture());
}

static void test_with_spares() {
    fake_map                          m;
    ggml_graph_cache_spares<fake_map> sp;
    sp.max_bytes = 1 << 20;
    ggml_graph_retry r;
    add(m, 1, 10, true);
    add(m, 2, 20, true);
    add(m, 3, 30, true);
    m[2]->node_props.resize(64);
    fake_instantiate inst{ 2 };
    CHECK(ggml_graph_cache_instantiate_degrade(m, uint64_t(1), r, &sp, inst) == 2);
    CHECK(m.size() == 1 && m.count(1) == 1);
    CHECK(sp.n_evicted == 2 && sp.nodes.size() == 2);
}

int main() {
    test_frees_lru_captured_other_key();
    test_nothing_left_to_free();
    test_clean_instantiation_frees_nothing();
    test_pause_doubles_then_off();
    test_success_between_failures_resets_the_count();
    test_with_spares();
    if (n_fail != 0) {
        fprintf(stderr, "%d checks failed\n", n_fail);
        return 1;
    }
    printf("graph retry: all checks passed\n");
    return 0;
}

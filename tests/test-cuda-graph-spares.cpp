// [graph-cache] entries that churn through the capped CUDA graph map: past warm-up a new entry must take the map
// node and the node property buffer of an evicted one instead of allocating, and keeping them must not change which
// graphs are captured or evicted.

#include "../ggml/src/ggml-cuda/graph-cache.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <unordered_map>
#include <vector>

// heap allocations of at least 64 KiB: node property buffers, not map nodes or entries
static size_t n_big = 0;
static size_t n_all = 0;

void * operator new(size_t n) {
    n_all++;
    n_big += n >= (64u << 10);
    void * p = std::malloc(n ? n : 1);
    if (!p) {
        throw std::bad_alloc();
    }
    return p;
}
void operator delete(void * p) noexcept { std::free(p); }
void operator delete(void * p, size_t) noexcept { std::free(p); }

struct fake_props {
    char b[1024]; // ~ ggml_cuda_graph::node_properties
};

struct fake_graph {
    int64_t                 last_used_time = 0;
    std::vector<int>        instances; // non-empty once captured
    std::vector<fake_props> node_props;
    int                     calls = 0;
};

using fake_map    = std::unordered_map<uint64_t, std::unique_ptr<fake_graph>>;
using fake_spares = ggml_graph_cache_spares<fake_map>;

struct ctx {
    fake_map graphs;
    int64_t  next_sweep = 0;
    int64_t  last_use   = 0;
    int      captures   = 0;
};

// one graph_compute as ggml_cuda_graph_update_required does it: size the properties, then fill them
static void compute(ctx & c, fake_spares * spares, uint64_t key, size_t n_nodes, int64_t now, const ggml_graph_cache_limits & lim,
        bool stable) {
    fake_graph * g = ggml_graph_cache_get(c.graphs, key, now, c.next_sweep, c.last_use, lim, spares);
    if (g->node_props.size() != n_nodes) {
        if (spares) {
            spares->resize(g->node_props, n_nodes);
        } else {
            g->node_props.resize(n_nodes);
        }
    }
    for (auto & p : g->node_props) {
        p.b[0] = (char) key;
    }
    if (stable && ++g->calls >= 2 && g->instances.empty()) {
        g->instances.push_back(1);
        c.captures++;
    }
}

struct result {
    size_t big_warm = 0, all_warm = 0; // allocations after warm-up
    int    captures = 0;
    size_t entries  = 0;
};

static result replay(bool use_spares) {
    setenv("GGML_CUDA_GRAPH_KEEP_S", "3600", 1); // as on the halos
    const ggml_graph_cache_limits lim = ggml_graph_cache_limits_env();
    ctx c;
    fake_spares spares;
    int64_t now = 1'000'000;
    result r;
    // warm once the second set of widths is captured: three more live entries need three more buffers
    const int n_steps = 3000, n_warm = n_steps / 2 + 100;
    size_t big0 = 0, all0 = 0;
    for (int s = 0; s < n_steps; s++) {
        if (s == n_warm) {
            big0 = n_big;
            all0 = n_all;
        }
        // decode: 3 verify widths, captured after two calls; the widths move on halfway
        for (int w = 0; w < 3; w++) {
            compute(c, use_spares ? &spares : nullptr, 1 + w + (s >= n_steps / 2 ? 3 : 0), 300, now, lim, true);
        }
        // 40 shapes that never capture (properties change every call), more than the 16 uncaptured slots
        for (int k = 0; k < 2; k++) {
            const uint64_t key = 100 + (s * 2 + k) % 40;
            compute(c, use_spares ? &spares : nullptr, key, 200 + (key % 9) * 37, now, lim, false);
        }
        now += 20'000;
    }
    r.big_warm = n_big - big0;
    r.all_warm = n_all - all0;
    r.captures = c.captures;
    r.entries  = c.graphs.size();
    if (use_spares) {
        printf("spares: %zu buffers, %.1f MiB, %zu entries created, %zu evicted, %zu buffers reused, %zu allocated\n",
                spares.bufs.size(), spares.bytes / 1048576.0, spares.n_created, spares.n_evicted, spares.n_reused, spares.n_allocated);
    }
    return r;
}

// captured keys that outnumber the map's cap: every capture after warm-up takes an evicted entry's executable when
// spares keep them, and instantiates one otherwise; which graphs are captured does not change
struct exec_result {
    int    captures = 0, instantiated_warm = 0, taken_warm = 0;
    size_t entries  = 0;
};

static exec_result replay_execs(size_t max_execs) {
    setenv("GGML_CUDA_GRAPH_KEEP_S", "3600", 1);
    setenv("GGML_CUDA_GRAPH_MAX", "4", 1);
    const ggml_graph_cache_limits lim = ggml_graph_cache_limits_env();
    unsetenv("GGML_CUDA_GRAPH_MAX");
    ctx c;
    fake_spares spares;
    spares.max_execs = max_execs;
    int64_t now = 1'000'000;
    exec_result r;
    const int n_steps = 400, n_warm = 40;
    for (int s = 0; s < n_steps; s++) {
        // 6 verify layouts in turn, each called twice in a row so it captures, 4 kept
        const uint64_t key = 1 + (s / 2) % 6;
        fake_graph * g = ggml_graph_cache_get(c.graphs, key, now, c.next_sweep, c.last_use, lim, &spares);
        spares.resize(g->node_props, 300);
        if (++g->calls >= 2 && g->instances.empty()) {
            if (!spares.execs.empty()) {
                g->instances.push_back(spares.execs.back());
                spares.execs.pop_back();
                spares.n_execs_taken++;
                r.taken_warm += s >= n_warm;
            } else {
                g->instances.push_back(1);
                r.instantiated_warm += s >= n_warm;
            }
            r.captures++;
        }
        now += 20'000;
    }
    r.entries = c.graphs.size();
    return r;
}

// spares.resize(v, n) leaves v as v.resize(n) would
static bool resize_matches() {
    fake_spares spares;
    spares.max_bytes = 64u << 20;
    std::vector<fake_props> big(500);
    spares.put(std::move(big));
    std::vector<fake_props> v(10), ref(10);
    for (int i = 0; i < 10; i++) {
        v[i].b[5] = ref[i].b[5] = (char) (i + 1);
    }
    spares.resize(v, 300);
    ref.resize(300);
    return v.size() == ref.size() && memcmp(v.data(), ref.data(), v.size() * sizeof(fake_props)) == 0 && v.capacity() >= 500 &&
           spares.n_reused == 1;
}

int main() {
    bool ok = true;

    if (!resize_matches()) {
        fprintf(stderr, "spares.resize differs from vector::resize\n");
        ok = false;
    }

    const result base = replay(false);
    const result kept = replay(true);
    printf("after warm-up: %zu node property allocations without spares, %zu with (all heap allocations: %zu vs %zu)\n",
            base.big_warm, kept.big_warm, base.all_warm, kept.all_warm);
    printf("captures %d vs %d, entries %zu vs %zu\n", base.captures, kept.captures, base.entries, kept.entries);

    if (base.big_warm == 0 || base.captures == 0) {
        fprintf(stderr, "the replay does not churn the map, the test proves nothing\n");
        ok = false;
    }
    if (kept.big_warm != 0) {
        fprintf(stderr, "%zu node property buffers allocated after warm-up, want 0\n", kept.big_warm);
        ok = false;
    }
    if (base.captures != kept.captures || base.entries != kept.entries) {
        fprintf(stderr, "keeping buffers changed the map: captures %d vs %d, entries %zu vs %zu\n",
                base.captures, kept.captures, base.entries, kept.entries);
        ok = false;
    }

    const exec_result e0 = replay_execs(0);
    const exec_result e4 = replay_execs(4);
    printf("captures past warm-up: %d instantiated without kept executables; %d instantiated, %d updated with 4 kept\n",
            e0.instantiated_warm, e4.instantiated_warm, e4.taken_warm);
    if (e0.instantiated_warm == 0) {
        fprintf(stderr, "the replay does not evict captured entries, the test proves nothing\n");
        ok = false;
    }
    if (e4.instantiated_warm != 0 || e4.taken_warm == 0) {
        fprintf(stderr, "%d captures instantiated after warm-up with kept executables, want 0\n", e4.instantiated_warm);
        ok = false;
    }
    if (e0.captures != e4.captures || e0.entries != e4.entries) {
        fprintf(stderr, "keeping executables changed the map: captures %d vs %d, entries %zu vs %zu\n",
                e0.captures, e4.captures, e0.entries, e4.entries);
        ok = false;
    }

    printf("%s\n", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}

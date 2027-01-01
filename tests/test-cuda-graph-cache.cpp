// [graph-cache] the CUDA graph map under a chat replay: decode keeps a few verify widths, every prefill adds graphs
// of shapes never seen again. The map, and the heap behind it, must stay bounded while the hot widths stay captured.

#include "../ggml/src/ggml-cuda/graph-cache.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <malloc.h>
#include <memory>
#include <random>
#include <unordered_map>
#include <vector>

struct fake_graph {
    int64_t           last_used_time = 0;
    std::vector<int>  instances;  // non-empty once captured
    std::vector<char> node_props; // the host copy of the node properties, ~1 KiB per node
    int               calls = 0;
};

using fake_map = std::unordered_map<uint64_t, std::unique_ptr<fake_graph>>;

struct ctx {
    fake_map graphs;
    int64_t  next_sweep = 0;
    int64_t  last_use   = 0;
    int      captures   = 0;
};

// one graph_compute: first call fills the properties, the second captures (as the warmup does)
static void compute(ctx & c, uint64_t key, int64_t now, size_t props, const ggml_graph_cache_limits & lim, bool stable) {
    fake_graph * g = ggml_graph_cache_get(c.graphs, key, now, c.next_sweep, c.last_use, lim);
    if (g->node_props.empty()) {
        if (!ggml_graph_cache_fit_bytes(c.graphs, key, props, lim)) {
            c.graphs.erase(key);
            return;
        }
        g->node_props.resize(props);
        memset(g->node_props.data(), 1, props);
    }
    if (stable && ++g->calls >= 2 && g->instances.empty()) {
        g->instances.push_back(1);
        c.captures++;
    }
}

static size_t heap_bytes() {
    const struct mallinfo2 mi = mallinfo2();
    return mi.uordblks + mi.hblkhd;
}

int main() {
    setenv("GGML_CUDA_GRAPH_KEEP_S", "3600", 1); // as on the halos
    const ggml_graph_cache_limits lim = ggml_graph_cache_limits_env();

    const size_t props = 1u << 20; // scaled down from ~15 MiB for a full darwin graph
    const int    n_req = 400;      // one request per 20 s: 8000 s, past the keep window
    std::mt19937 rng(42);
    ctx c;
    int64_t now = 1'000'000;

    size_t max_entries = 0;
    size_t heap_warm = 0, heap_max = 0;
    for (int r = 0; r < n_req; r++) {
        // prefill: a first chunk and a tail of request-specific sizes, 2048-token chunks between
        const uint64_t head = 10'000 + rng() % 2048, tail = 10'000 + rng() % 2048;
        compute(c, head, now, props, lim, false);
        for (int k = 0; k < 6; k++) {
            compute(c, 2048, now, props, lim, false);
            now += 300'000;
        }
        compute(c, tail, now, props, lim, false);
        // decode: verify widths 1..5
        for (int s = 0; s < 150; s++) {
            compute(c, 1 + s % 5, now, props, lim, true);
            now += 20'000;
        }
        now += 20'000'000;
        max_entries = std::max(max_entries, c.graphs.size());
        if (r == 20) {
            heap_warm = heap_bytes();
        }
        heap_max = std::max(heap_max, heap_bytes());
    }

    const size_t growth = heap_max > heap_warm ? heap_max - heap_warm : 0;
    printf("test-cuda-graph-cache: %d requests, entries max %zu (now %zu), heap growth after warmup %.1f MiB, "
           "captures %d, limits: keep %lld s, max %zu, uncaptured %zu\n",
           n_req, max_entries, c.graphs.size(), growth / 1048576.0, c.captures, (long long) (lim.keep_us / 1'000'000),
           lim.max_entries, lim.max_uncaptured);

    int fail = 0;
    if (max_entries > 64) {
        fprintf(stderr, "FAIL: the map grew to %zu entries\n", max_entries);
        fail = 1;
    }
    if (growth > 64 * props) {
        fprintf(stderr, "FAIL: the heap grew %.1f MiB after warmup\n", growth / 1048576.0);
        fail = 1;
    }
    // the hot widths are captured once each and never evicted
    for (uint64_t w = 1; w <= 5; w++) {
        auto it = c.graphs.find(w);
        if (it == c.graphs.end() || it->second->instances.empty()) {
            fprintf(stderr, "FAIL: verify width %llu lost its captured graph\n", (unsigned long long) w);
            fail = 1;
        }
    }
    if (c.captures != 5) {
        fprintf(stderr, "FAIL: %d captures, want 5 (a hot width was evicted and captured again)\n", c.captures);
        fail = 1;
    }
    return fail;
}

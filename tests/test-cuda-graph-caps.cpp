// [graph-caps] the CUDA graph map holds at most GGML_CUDA_GRAPH_MAX entries and GGML_CUDA_GRAPH_MAX_MB node
// property bytes at every instant, not only after a call returns: eviction happens before an entry is inserted or
// grows. The peak size of the map is recorded on every insert, so insert-before-evict is red.

#include "../ggml/src/ggml-cuda/graph-cache.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

struct fake_graph {
    int64_t            last_used_time = 0;
    std::vector<int>   instances;  // non-empty once captured
    std::vector<char>  node_props;
};

struct peak_map : std::unordered_map<uint64_t, std::unique_ptr<fake_graph>> {
    using base = std::unordered_map<uint64_t, std::unique_ptr<fake_graph>>;
    size_t peak = 0;

    void note() {
        peak = std::max(peak, size());
    }
    template <typename... A>
    auto emplace(A &&... a) {
        auto r = base::emplace(std::forward<A>(a)...);
        note();
        return r;
    }
    auto insert(node_type && nh) {
        auto r = base::insert(std::move(nh));
        note();
        return r;
    }
};

static size_t props_bytes(const peak_map & m) {
    size_t b = 0;
    for (const auto & [k, g] : m) {
        b += g->node_props.capacity();
    }
    return b;
}

int main() {
    setenv("GGML_CUDA_GRAPH_KEEP_S", "3600", 1);
    int fail = 0;

    // entries: 4 at most, 2 of them uncaptured; many more shapes than the cap
    {
        setenv("GGML_CUDA_GRAPH_MAX", "4", 1);
        setenv("GGML_CUDA_GRAPH_MAX_UNCAPTURED", "2", 1);
        setenv("GGML_CUDA_GRAPH_MAX_MB", "64", 1);
        const ggml_graph_cache_limits lim = ggml_graph_cache_limits_env();
        peak_map graphs;
        int64_t next_sweep = 0, last_use = 0, now = 1'000'000;
        size_t max_unc = 0;
        for (uint64_t i = 0; i < 200; i++) {
            const uint64_t key = 1000 + i;
            fake_graph * g = ggml_graph_cache_get(graphs, key, now, next_sweep, last_use, lim);
            if (!ggml_graph_cache_fit_bytes(graphs, key, 1u << 20, lim)) {
                fprintf(stderr, "FAIL: entry %llu did not fit\n", (unsigned long long) key);
                return 1;
            }
            if (g->node_props.empty()) {
                g->node_props.resize(1u << 20);
            }
            if (i % 3 == 0 && g->instances.empty()) {
                g->instances.push_back(1);
            }
            size_t n_unc = 0;
            for (const auto & [k, e] : graphs) {
                n_unc += e->instances.empty();
            }
            max_unc = std::max(max_unc, n_unc);
            now += 1000;
        }
        printf("test-cuda-graph-caps: entries cap %zu, peak entries %zu, max uncaptured %zu, now %zu\n",
               lim.max_entries, graphs.peak, max_unc, graphs.size());
        if (graphs.peak > lim.max_entries) {
            fprintf(stderr, "FAIL: the map held %zu entries under a cap of %zu\n", graphs.peak, lim.max_entries);
            fail = 1;
        }
        if (max_unc > lim.max_uncaptured) {
            fprintf(stderr, "FAIL: the map held %zu uncaptured entries under a cap of %zu\n", max_unc, lim.max_uncaptured);
            fail = 1;
        }
    }

    // bytes: 8 MiB at most; 40 entries of 1 MiB, then a 16 MiB entry that alone exceeds the cap
    {
        setenv("GGML_CUDA_GRAPH_MAX", "64", 1);
        setenv("GGML_CUDA_GRAPH_MAX_UNCAPTURED", "16", 1);
        setenv("GGML_CUDA_GRAPH_MAX_MB", "8", 1);
        const ggml_graph_cache_limits lim = ggml_graph_cache_limits_env();
        const size_t cap = lim.max_bytes;
        peak_map graphs;
        int64_t next_sweep = 0, last_use = 0, now = 1'000'000;
        size_t max_bytes = 0;
        bool dropped = false;
        for (uint64_t i = 0; i < 40; i++) {
            const uint64_t key = 2000 + i;
            fake_graph * g = ggml_graph_cache_get(graphs, key, now, next_sweep, last_use, lim);
            if (!ggml_graph_cache_fit_bytes(graphs, key, 1u << 20, lim)) {
                fprintf(stderr, "FAIL: entry %llu did not fit\n", (unsigned long long) key);
                return 1;
            }
            g->node_props.resize(1u << 20);
            max_bytes = std::max(max_bytes, props_bytes(graphs));
            now += 1000;
        }
        {
            const uint64_t key = 3000;
            ggml_graph_cache_get(graphs, key, now, next_sweep, last_use, lim);
            if (ggml_graph_cache_fit_bytes(graphs, key, 16u << 20, lim)) {
                fprintf(stderr, "FAIL: a 16 MiB entry fit under an 8 MiB cap\n");
                fail = 1;
            } else {
                dropped = true;
                graphs.erase(key);
            }
        }
        printf("test-cuda-graph-caps: bytes cap %.1f MiB, peak entries %zu, max bytes %.1f MiB, 16 MiB entry dropped %d\n",
               cap / 1048576.0, graphs.peak, max_bytes / 1048576.0, dropped);
        if (graphs.peak > lim.max_entries) {
            fprintf(stderr, "FAIL: the map held %zu entries under a cap of %zu\n", graphs.peak, lim.max_entries);
            fail = 1;
        }
        if (max_bytes > cap) {
            fprintf(stderr, "FAIL: the map held %.1f MiB of node properties under a %.1f MiB cap\n",
                    max_bytes / 1048576.0, cap / 1048576.0);
            fail = 1;
        }
        if (!dropped) {
            fprintf(stderr, "FAIL: the oversized entry was not dropped\n");
            fail = 1;
        }
    }

    return fail;
}

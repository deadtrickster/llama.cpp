// [graph-bytes] the CUDA graph map is capped in entries and in node property bytes: eviction makes room before an
// entry is inserted or grows, and an entry whose properties alone exceed the byte cap is not kept. The map's node
// property bytes stay at or below the cap at every point, with no "cap plus the entry in use" allowance.

#include "../ggml/src/ggml-cuda/graph-cache.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <unordered_map>
#include <vector>

struct fake_graph {
    int64_t            last_used_time = 0;
    std::vector<int>   instances;  // non-empty once captured
    std::vector<char>  node_props; // 16 B per node in the CUDA build, one byte a node here
};

using fake_map = std::unordered_map<uint64_t, std::unique_ptr<fake_graph>>;

static size_t props_bytes(const fake_map & m) {
    size_t b = 0;
    for (const auto & [k, g] : m) {
        b += g->node_props.capacity();
    }
    return b;
}

int main() {
    setenv("GGML_CUDA_GRAPH_KEEP_S", "3600", 1);
    setenv("GGML_CUDA_GRAPH_MAX_MB", "8", 1);
    const size_t cap = 8u << 20;

    const ggml_graph_cache_limits lim = ggml_graph_cache_limits_env();
    fake_map graphs;
    int64_t  next_sweep = 0, last_use = 0, now = 1'000'000;

    const size_t entry_bytes = 1u << 20;
    size_t max_total = 0, max_entries = 0;
    int fail = 0;

    // 40 distinct graph keys, each an entry of entry_bytes: the byte cap evicts before the new entry grows
    for (int i = 0; i < 40; i++) {
        const uint64_t key = 100 + uint64_t(i);
        for (int call = 0; call < 2; call++) {
            fake_graph * g = ggml_graph_cache_get(graphs, key, now, next_sweep, last_use, lim);
            if (!ggml_graph_cache_fit_bytes(graphs, key, entry_bytes, lim)) {
                fprintf(stderr, "FAIL: a %zu B entry under a %zu B cap does not fit\n", entry_bytes, cap);
                return 1;
            }
            if (g->node_props.size() != entry_bytes) {
                g->node_props.resize(entry_bytes);
            }
            if (call == 1 && g->instances.empty()) {
                g->instances.push_back(1);
            }
            now += 1000;
            max_total   = std::max(max_total, props_bytes(graphs));
            max_entries = std::max(max_entries, graphs.size());
        }
    }
    printf("test-cuda-graph-bytes: 40 x 1 MiB entries, map %zu entries, node props max %.1f MiB (cap %.1f MiB)\n",
           max_entries, max_total / 1048576.0, cap / 1048576.0);

    if (max_total > cap) {
        fprintf(stderr, "FAIL: the map held %.1f MiB of node properties for a %.1f MiB cap\n",
                max_total / 1048576.0, cap / 1048576.0);
        fail = 1;
    }
    if (max_entries > 64) {
        fprintf(stderr, "FAIL: the map grew to %zu entries\n", max_entries);
        fail = 1;
    }

    // a hot key whose graph grows (more samplers or nodes): 1 and 4 MiB fit under the cap and evict others; 16 MiB
    // alone exceeds the cap and is not kept
    {
        const uint64_t hot = 1;
        size_t max_total_grow = 0;
        bool dropped_oversize = false;
        for (size_t bytes : { size_t(1) << 20, size_t(4) << 20, size_t(16) << 20 }) {
            for (int other = 0; other < 16; other++) {
                const uint64_t key = 500 + uint64_t(other);
                fake_graph * g = ggml_graph_cache_get(graphs, key, now, next_sweep, last_use, lim);
                if (!ggml_graph_cache_fit_bytes(graphs, key, entry_bytes, lim)) {
                    fprintf(stderr, "FAIL: a %zu B entry under a %zu B cap does not fit\n", entry_bytes, cap);
                    return 1;
                }
                if (g->node_props.size() != entry_bytes) {
                    g->node_props.resize(entry_bytes);
                }
                now += 1000;
                max_total_grow = std::max(max_total_grow, props_bytes(graphs));
            }
            fake_graph * g = ggml_graph_cache_get(graphs, hot, now, next_sweep, last_use, lim);
            const bool fits = ggml_graph_cache_fit_bytes(graphs, hot, bytes, lim);
            if (bytes > cap) {
                if (fits) {
                    fprintf(stderr, "FAIL: a %zu B entry fit under a %zu B cap\n", bytes, cap);
                    fail = 1;
                }
                // not kept: the backend runs that graph without a cached entry
                graphs.erase(hot);
                dropped_oversize = true;
            } else {
                if (!fits) {
                    fprintf(stderr, "FAIL: a %zu B entry does not fit under a %zu B cap\n", bytes, cap);
                    fail = 1;
                }
                g->node_props.resize(bytes);
                if (g->instances.empty()) {
                    g->instances.push_back(1);
                }
                now += 1000;
                max_total_grow = std::max(max_total_grow, props_bytes(graphs));
            }
            if (props_bytes(graphs) > cap) {
                fprintf(stderr, "FAIL: the map held %.1f MiB after a %zu B growth under a %.1f MiB cap\n",
                        props_bytes(graphs) / 1048576.0, bytes, cap / 1048576.0);
                fail = 1;
            }
        }
        printf("test-cuda-graph-bytes: hot entry grows 1, 4, 16 MiB, map node props max %.1f MiB (cap %.1f MiB), "
               "16 MiB dropped %d\n", max_total_grow / 1048576.0, cap / 1048576.0, dropped_oversize);
        if (!dropped_oversize) {
            fprintf(stderr, "FAIL: the oversized entry was not dropped\n");
            fail = 1;
        }
        auto it = graphs.find(hot);
        if (it != graphs.end() && it->second->node_props.capacity() > cap) {
            fprintf(stderr, "FAIL: the hot graph kept %zu B of properties over a %zu B cap\n",
                    it->second->node_props.capacity(), cap);
            fail = 1;
        }
    }

    return fail;
}

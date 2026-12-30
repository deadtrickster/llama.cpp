// [graph-bytes] the CUDA graph map is capped in entries (64) and must be capped in bytes as well: an entry's node
// property buffer grows with its graph's node count (more samplers, a wider graph), so 64 entries can hold more than
// the graph cache's bytes ever intended. A workload of many graph keys whose entries grow must keep the map's node
// property bytes at the cap plus the one entry being served. Red on the old map: entries only, so the bytes grow
// with the entries.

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

    // 40 distinct graph keys, each an entry of entry_bytes: over the 8 MiB cap when the map counts only entries
    for (int i = 0; i < 40; i++) {
        const uint64_t key = 100 + uint64_t(i);
        for (int call = 0; call < 2; call++) {
            fake_graph * g = ggml_graph_cache_get(graphs, key, now, next_sweep, last_use, lim);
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

    int fail = 0;
    if (max_total > cap + entry_bytes + 4096) {
        fprintf(stderr, "FAIL: the map held %.1f MiB of node properties for a %.1f MiB cap and a %.1f MiB entry\n",
                max_total / 1048576.0, cap / 1048576.0, entry_bytes / 1048576.0);
        fail = 1;
    }
    if (max_entries > 64) {
        fprintf(stderr, "FAIL: the map grew to %zu entries\n", max_entries);
        fail = 1;
    }

    // a hot key whose graph grows (more samplers or nodes): its entry grows to 16 MiB and stays; the others must
    // give way so that the map is the cap plus that one entry
    {
        const uint64_t hot = 1;
        size_t hot_cap = 0;
        size_t max_total_grow = 0;
        for (size_t bytes : { size_t(1) << 20, size_t(4) << 20, size_t(16) << 20 }) {
            for (int other = 0; other < 16; other++) {
                const uint64_t key = 500 + uint64_t(other);
                fake_graph * g = ggml_graph_cache_get(graphs, key, now, next_sweep, last_use, lim);
                if (g->node_props.size() != entry_bytes) {
                    g->node_props.resize(entry_bytes);
                }
                now += 1000;
                max_total_grow = std::max(max_total_grow, props_bytes(graphs));
            }
            fake_graph * g = ggml_graph_cache_get(graphs, hot, now, next_sweep, last_use, lim);
            g->node_props.resize(bytes);
            if (g->instances.empty()) {
                g->instances.push_back(1);
            }
            hot_cap = g->node_props.capacity();
            now += 1000;
            // serve the hot key again: this is where the map evicts under the byte cap
            g = ggml_graph_cache_get(graphs, hot, now, next_sweep, last_use, lim);
            now += 1000;
            max_total_grow = std::max(max_total_grow, props_bytes(graphs));
        }
        printf("test-cuda-graph-bytes: hot entry %.1f MiB, map node props max %.1f MiB (cap %.1f MiB)\n",
               hot_cap / 1048576.0, max_total_grow / 1048576.0, cap / 1048576.0);
        if (graphs.find(hot) == graphs.end() || graphs.find(hot)->second->node_props.size() != (size_t(16) << 20)) {
            fprintf(stderr, "FAIL: the hot graph lost its entry or its node properties\n");
            fail = 1;
        }
        if (max_total_grow > cap + hot_cap + 4096) {
            fprintf(stderr, "FAIL: the map held %.1f MiB with a %.1f MiB hot entry under a %.1f MiB cap\n",
                    max_total_grow / 1048576.0, hot_cap / 1048576.0, cap / 1048576.0);
            fail = 1;
        }
    }

    return fail;
}

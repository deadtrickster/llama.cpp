#pragma once

// [graph-cache] the per-context map of CUDA graphs, one entry per graph key. Plain C++ on purpose, so the CPU tests
// can include it.

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>

struct ggml_graph_cache_limits {
    int64_t keep_us;          // an entry unused this long is evicted at the next sweep
    size_t  max_entries;      // 0 = no cap
    size_t  max_uncaptured;   // entries without a captured instance, 0 = no cap
};

inline int64_t ggml_graph_cache_env(const char * name, int64_t def) {
    const char * v = getenv(name);
    return v ? (int64_t) strtoll(v, nullptr, 10) : def;
}

// GGML_CUDA_GRAPH_KEEP_S=<s>: how long an unused graph is kept (default 10). A long prefill runs no decode graph,
// so at 10 s every verify width is captured again after each long prompt
inline ggml_graph_cache_limits ggml_graph_cache_limits_env() {
    return {
        /*.keep_us        =*/ ggml_graph_cache_env("GGML_CUDA_GRAPH_KEEP_S", 10) * 1'000'000,
        /*.max_entries    =*/ 0,
        /*.max_uncaptured =*/ 0,
    };
}

// the entry for key, created if missing. Entries carry last_used_time and instances (empty until captured).
// next_sweep and last_use are the context's eviction clock.
template <typename Map, typename Key>
typename Map::mapped_type::element_type * ggml_graph_cache_get(Map & graphs, const Key & key, int64_t now,
        int64_t & next_sweep, int64_t & last_use, const ggml_graph_cache_limits & lim) {
    using entry_t = typename Map::mapped_type::element_type;

    // after an idle period every entry gets keep_us to be reused before the sweep resumes
    if (!graphs.empty() && now - last_use >= lim.keep_us) {
        next_sweep = now + lim.keep_us;
    }
    last_use = now;

    if (now >= next_sweep) {
        next_sweep = now + 5'000'000;
        for (auto it = graphs.begin(); it != graphs.end(); ) {
            if (it->first != key && now - it->second->last_used_time >= lim.keep_us) {
                it = graphs.erase(it);
            } else {
                ++it;
            }
        }
    }

    auto it = graphs.find(key);
    if (it == graphs.end()) {
        it = graphs.emplace(key, std::make_unique<entry_t>()).first;
    }
    it->second->last_used_time = now;
    return it->second.get();
}

#pragma once

// [graph-cache] the per-context map of CUDA graphs, one entry per graph key. Each entry holds ~1 KiB of node
// properties per node. Every prefill adds keys never seen again (its first and last chunk sizes), so idle time alone
// keeps every shape of the last keep window: the count caps bound it. Plain C++ so the CPU tests can include it.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <new>
#include <utility>
#include <vector>

struct ggml_graph_cache_limits {
    int64_t keep_us;          // an entry unused this long is evicted at the next sweep
    size_t  max_entries;      // 0 = no cap
    size_t  max_uncaptured;   // entries without a captured instance, 0 = no cap
    size_t  spare_bytes;      // node property buffers kept from evicted entries
    size_t  max_bytes;        // node property bytes the map's entries may hold, 0 = no cap
};

inline int64_t ggml_graph_cache_env(const char * name, int64_t def) {
    const char * v = getenv(name);
    return v ? (int64_t) strtoll(v, nullptr, 10) : def;
}

// [graph-exec] how a re-capture refreshes the exec instances a graph entry holds. CUDA's exec update frees what it
// replaces; HIP's keeps the replaced argument buffers until the exec is destroyed, which a hot graph never is.
struct ggml_graph_exec_traits {
    bool update_frees_replaced; // false: a re-capture must make a new exec
};

constexpr ggml_graph_exec_traits ggml_graph_exec_cuda = { /*.update_frees_replaced =*/ true };
constexpr ggml_graph_exec_traits ggml_graph_exec_hip  = { /*.update_frees_replaced =*/ false };

// brings `instance` to the new capture `graph`: `update(instance, graph)` in place, else `make(graph)` for a new
// instance and `drop(instance)` for the old one. The new one is made first, so a failed make leaves the old exec.
template <typename Traits, typename Instance, typename Graph, typename Update, typename Make, typename Drop>
inline void ggml_graph_exec_recapture(const Traits & tr, Instance & instance, Graph graph, Update update, Make make, Drop drop) {
    if (tr.update_frees_replaced) {
        update(instance, graph);
        return;
    }
    Instance fresh = make(graph);
    drop(instance);
    instance = fresh;
}

// what evicted entries leave behind, so entries that come and go allocate nothing once warm: their map nodes (each
// with a default entry) and their node property buffers, handed to the next entry that needs as many. Bounded by
// count, and the buffers by bytes; the smallest buffers are dropped first.
template <typename Map>
struct ggml_graph_cache_spares {
    using entry_t = typename Map::mapped_type::element_type;
    using V       = decltype(entry_t::node_props);

    std::vector<typename Map::node_type> nodes;
    std::vector<V> bufs;
    size_t bytes     = 0;
    size_t max_bytes = 0; // 0 = keep none
    size_t max_count = 64;

    // counters, for GGML_CUDA_GRAPH_MAP_STATS
    size_t n_created = 0, n_evicted = 0, n_reused = 0, n_allocated = 0;

    static size_t size_of(const V & v) { return v.capacity() * sizeof(typename V::value_type); }

    void put(V && v) {
        const size_t b = size_of(v);
        if (b == 0 || b > max_bytes) {
            return;
        }
        while (!bufs.empty() && (bytes + b > max_bytes || bufs.size() >= max_count)) {
            auto smallest = std::min_element(bufs.begin(), bufs.end(),
                    [](const V & x, const V & y) { return x.capacity() < y.capacity(); });
            if (smallest->capacity() >= v.capacity()) {
                return; // v is the smallest: it goes
            }
            bytes -= size_of(*smallest);
            *smallest = std::move(bufs.back());
            bufs.pop_back();
        }
        if (bufs.capacity() == 0) {
            bufs.reserve(max_count);
        }
        v.clear();
        bytes += b;
        bufs.push_back(std::move(v));
    }

    // once: max_count buffers of n_max elements, and the byte cap raised to hold them
    bool prealloced = false;
    void prealloc(size_t n_max) {
        if (prealloced || n_max == 0) {
            return;
        }
        prealloced = true;
        const size_t b = n_max * sizeof(typename V::value_type);
        max_bytes = std::max(max_bytes, b * max_count);
        bufs.reserve(max_count);
        while (bufs.size() < max_count) {
            V v;
            v.reserve(n_max);
            bytes += size_of(v);
            bufs.push_back(std::move(v));
        }
    }

    // the capacity resize(v, n, max_cap) gives v: the existing one, else the smallest kept buffer that holds n
    // and fits max_cap, else n
    size_t capacity_for(const V & v, size_t n, size_t max_cap = SIZE_MAX) const {
        if (n <= v.capacity()) {
            return v.capacity();
        }
        size_t best = 0;
        for (const auto & b : bufs) {
            if (b.capacity() >= n && b.capacity() <= max_cap && (best == 0 || b.capacity() < best)) {
                best = b.capacity();
            }
        }
        return best != 0 ? best : n;
    }

    // the same as v.resize(n), but a v that has to grow takes the smallest kept buffer that holds n and fits
    // max_cap
    void resize(V & v, size_t n, size_t max_cap = SIZE_MAX) {
        if (n <= v.capacity()) {
            v.resize(n);
            return;
        }
        auto best = bufs.end();
        for (auto it = bufs.begin(); it != bufs.end(); ++it) {
            if (it->capacity() >= n && it->capacity() <= max_cap &&
                    (best == bufs.end() || it->capacity() < best->capacity())) {
                best = it;
            }
        }
        if (best == bufs.end()) {
            n_allocated++;
            v.resize(n);
            return;
        }
        n_reused++;
        V s = std::move(*best);
        bytes -= size_of(s);
        *best = std::move(bufs.back());
        bufs.pop_back();
        s.resize(n);
        std::copy(v.begin(), v.end(), s.begin());
        std::swap(v, s);
        put(std::move(s));
    }
};

// GGML_CUDA_GRAPH_KEEP_S=<s>: how long an unused graph is kept (default 10). A long prefill runs no decode graph,
// so at 10 s every verify width is captured again after each long prompt.
// GGML_CUDA_GRAPH_MAX (default 64) and GGML_CUDA_GRAPH_MAX_UNCAPTURED (default 16): entries kept per context, 0 = no cap
// GGML_CUDA_GRAPH_MAX_MB (default 64): node property bytes the entries may hold together, 0 = no cap. Eviction
// makes room before an entry grows past it, and an entry whose properties alone exceed the cap is not kept (its
// graph runs without a cached instance). node_props and the execs scale with the nodes; the execs are ~20x the 16 B
// per node of node_props, so capping the properties caps the map
// GGML_CUDA_GRAPH_SPARE_MB (default 8): node property buffers of evicted entries kept for reuse. The plan
// prices each map's spares at this cap, so it stays small: one entry's properties are a few kB and a capture
// allocates them again when they do not fit
inline ggml_graph_cache_limits ggml_graph_cache_limits_env() {
    return {
        /*.keep_us        =*/ ggml_graph_cache_env("GGML_CUDA_GRAPH_KEEP_S", 10) * 1'000'000,
        /*.max_entries    =*/ (size_t) ggml_graph_cache_env("GGML_CUDA_GRAPH_MAX", 64),
        /*.max_uncaptured =*/ (size_t) ggml_graph_cache_env("GGML_CUDA_GRAPH_MAX_UNCAPTURED", 16),
        /*.spare_bytes    =*/ (size_t) ggml_graph_cache_env("GGML_CUDA_GRAPH_SPARE_MB", 8) << 20,
        /*.max_bytes      =*/ (size_t) ggml_graph_cache_env("GGML_CUDA_GRAPH_MAX_MB", 64) << 20,
    };
}

// erases it; with spares, its node properties and its map node are kept
template <typename Map>
typename Map::iterator ggml_graph_cache_erase(Map & graphs, typename Map::iterator it, ggml_graph_cache_spares<Map> * spares) {
    if (!spares) {
        return graphs.erase(it);
    }
    using entry_t = typename Map::mapped_type::element_type;
    auto next = std::next(it);
    auto nh   = graphs.extract(it);
    entry_t * e = nh.mapped().get();
    spares->n_evicted++;
    spares->put(std::move(e->node_props));
    // destroyed as erase would destroy it (a captured graph is released now), the storage kept for the next key
    e->~entry_t();
    ::new (e) entry_t();
    if (spares->nodes.size() < spares->max_count) {
        if (spares->nodes.capacity() == 0) {
            spares->nodes.reserve(spares->max_count);
        }
        spares->nodes.push_back(std::move(nh));
    }
    return next;
}

// evicts the least recently used entry other than key, an uncaptured one if there is one (only_uncaptured: only
// those); false when there is none
template <typename Map, typename Key>
bool ggml_graph_cache_evict_lru(Map & graphs, const Key & key, bool only_uncaptured, ggml_graph_cache_spares<Map> * spares = nullptr) {
    auto lru     = graphs.end();
    auto lru_unc = graphs.end();
    for (auto it = graphs.begin(); it != graphs.end(); ++it) {
        if (it->first == key) {
            continue;
        }
        if (lru == graphs.end() || it->second->last_used_time < lru->second->last_used_time) {
            lru = it;
        }
        if (it->second->instances.empty() &&
                (lru_unc == graphs.end() || it->second->last_used_time < lru_unc->second->last_used_time)) {
            lru_unc = it;
        }
    }
    auto victim = lru_unc != graphs.end() ? lru_unc : only_uncaptured ? graphs.end() : lru;
    if (victim == graphs.end()) {
        return false;
    }
    ggml_graph_cache_erase(graphs, victim, spares);
    return true;
}

// the node property bytes the map's entries hold (their vector capacity, which is what the heap holds)
template <typename Map>
inline size_t ggml_graph_cache_bytes(const Map & graphs) {
    using V = decltype(std::declval<typename Map::mapped_type::element_type>().node_props);
    size_t bytes = 0;
    for (const auto & kv : graphs) {
        bytes += kv.second->node_props.capacity() * sizeof(typename V::value_type);
    }
    return bytes;
}

// evicts LRU entries other than key until the map's node property bytes with key holding key_bytes fit max_bytes.
// False when key_bytes alone exceeds the cap: the entry must not be kept.
template <typename Map, typename Key>
bool ggml_graph_cache_fit_bytes(Map & graphs, const Key & key, size_t key_bytes,
        const ggml_graph_cache_limits & lim, ggml_graph_cache_spares<Map> * spares = nullptr) {
    if (lim.max_bytes == 0) {
        return true;
    }
    if (key_bytes > lim.max_bytes) {
        return false;
    }
    using V = decltype(std::declval<typename Map::mapped_type::element_type>().node_props);
    for (;;) {
        size_t bytes = 0;
        for (const auto & kv : graphs) {
            if (kv.first != key) {
                bytes += kv.second->node_props.capacity() * sizeof(typename V::value_type);
            }
        }
        if (bytes + key_bytes <= lim.max_bytes) {
            return true;
        }
        if (!ggml_graph_cache_evict_lru(graphs, key, false, spares)) {
            return false;
        }
    }
}

// the entry for key, created if missing. Entries carry last_used_time, instances (empty until captured) and
// node_props. next_sweep and last_use are the context's eviction clock; spares, if given, keeps evicted node_props.
template <typename Map, typename Key>
typename Map::mapped_type::element_type * ggml_graph_cache_get(Map & graphs, const Key & key, int64_t now,
        int64_t & next_sweep, int64_t & last_use, const ggml_graph_cache_limits & lim,
        ggml_graph_cache_spares<Map> * spares = nullptr) {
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
                it = ggml_graph_cache_erase(graphs, it, spares);
            } else {
                ++it;
            }
        }
    }

    auto it = graphs.find(key);
    if (it == graphs.end()) {
        // evict before inserting, so the map never holds more than a cap even for an instant
        if (lim.max_uncaptured > 0) {
            size_t n_unc = 0;
            for (const auto & [k, g] : graphs) {
                n_unc += g->instances.empty();
            }
            while (n_unc + 1 > lim.max_uncaptured && ggml_graph_cache_evict_lru(graphs, key, true, spares)) {
                n_unc--;
            }
        }
        while (lim.max_entries > 0 && graphs.size() >= lim.max_entries &&
                ggml_graph_cache_evict_lru(graphs, key, false, spares)) {}
        if (spares && !spares->nodes.empty()) {
            auto nh = std::move(spares->nodes.back());
            spares->nodes.pop_back();
            nh.key() = key;
            it = graphs.insert(std::move(nh)).position;
        } else {
            it = graphs.emplace(key, std::make_unique<entry_t>()).first;
        }
        if (spares) {
            spares->max_bytes = std::max(spares->max_bytes, lim.spare_bytes);
            spares->n_created++;
        }
        it = graphs.find(key);
    }
    // the map is capped in bytes as well as entries: the caller calls ggml_graph_cache_fit_bytes before an
    // entry's node properties grow, so the entry being served stays within the cap too
    it->second->last_used_time = now;
    return it->second.get();
}

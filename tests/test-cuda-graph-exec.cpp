// [graph-exec] a captured graph that is re-captured (a property changed, then stayed) must not grow the device on a
// runtime whose exec update keeps what it replaces, as HIP's does. The fake runtime keeps them; the replay is a decode
// whose verify widths change shape every 40 steps.

#include "../ggml/src/ggml-cuda/graph-cache.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <unordered_map>
#include <vector>

static const size_t KiB = 1024;
static const size_t exec_bytes = 180 * KiB;    // one exec of a 512-node chunk
static const size_t update_bytes = 160 * KiB;  // what one in-place update keeps on the retaining runtime

struct fake_exec {
    int    id = 0;
    size_t bytes = 0;     // the exec's own allocation
    size_t kept = 0;      // argument buffers replaced by updates, held until the exec is dropped
};

struct fake_runtime {
    bool   update_keeps;  // false: an update frees what it replaces (CUDA), true: it keeps it (HIP)
    size_t live = 0;
    size_t peak = 0;
    int    next_id = 1;
    int    n_make = 0, n_drop = 0, n_update = 0;

    fake_exec make(size_t nodes) {
        fake_exec e;
        e.id = next_id++;
        e.bytes = nodes * exec_bytes / 512;
        live += e.bytes;
        peak = std::max(peak, live);
        n_make++;
        return e;
    }

    void drop(fake_exec & e) {
        if (e.id == 0) {
            return;
        }
        live -= e.bytes + e.kept;
        e = fake_exec();
        n_drop++;
    }

    void update(fake_exec & e, size_t nodes) {
        const size_t b = nodes * update_bytes / 512;
        const size_t nb = nodes * exec_bytes / 512;
        live -= e.bytes;
        live += nb;
        if (update_keeps) {
            e.kept += b;
            live += b;
        }
        e.bytes = nb;
        peak = std::max(peak, live);
        n_update++;
    }
};

struct fake_graph {
    int64_t                last_used_time = 0;
    std::vector<fake_exec> instances;  // non-empty once captured
    std::vector<int>       node_props; // the host copy of the node properties (ggml_graph_cache_spares names it)
    bool                   warmup_complete = false;
};

using fake_map = std::unordered_map<uint64_t, std::unique_ptr<fake_graph>>;

struct ctx {
    fake_map graphs;
    int64_t  next_sweep = 0;
    int64_t  last_use   = 0;
};

// one graph_compute of a 512-node chunk as ggml_backend_cuda_graph_compute_impl runs it: `changed` is a property
// change (the graph was rebuilt with another batch), which costs one eager run and a new warm-up
static void compute(ctx & c, fake_runtime & rt, const ggml_graph_cache_limits & lim, ggml_graph_exec_traits tr,
        uint64_t key, int64_t now, bool changed) {
    fake_graph * g = ggml_graph_cache_get(c.graphs, key, now, c.next_sweep, c.last_use, lim);
    const bool first = g->node_props.empty(); // the first call fills the properties: an eager run, whatever else
    g->node_props.resize(1);
    if (changed || first) {
        g->warmup_complete = false;
        return;
    }
    bool capture;
    if (!g->warmup_complete) {
        g->warmup_complete = true;
        capture = true;
    } else {
        capture = g->instances.empty();
    }
    if (!capture) {
        return; // replay
    }
    const size_t nodes = 400 + (key % 5) * 50; // 400..600 nodes: the chunk sizes of one decode graph
    if (g->instances.empty()) {
        g->instances.push_back(rt.make(nodes));
        return;
    }
    auto & inst = g->instances[0];
    ggml_graph_exec_recapture(tr, inst, nodes,
        [&](fake_exec & e, size_t n) { rt.update(e, n); },
        [&](size_t n) { return rt.make(n); },
        [&](fake_exec & e) { rt.drop(e); });
}

struct result {
    size_t live_warm = 0, peak = 0, growth = 0; // growth: peak after warm-up over the warm-up live bytes
    int    makes = 0, drops = 0, keeping = 0;   // keeping: entries whose exec still holds replaced buffers
};

// a decode of 5 verify widths whose graphs are rebuilt (another placement, so every property changes) every 40 steps,
// and a prefill adding keys never seen again: 5 re-captures per 40 steps
static result replay(bool update_keeps, ggml_graph_exec_traits tr) {
    setenv("GGML_CUDA_GRAPH_KEEP_S", "3600", 1); // as on the halos
    const ggml_graph_cache_limits lim = ggml_graph_cache_limits_env();
    ctx c;
    fake_runtime rt;
    rt.update_keeps = update_keeps;
    int64_t now = 1'000'000;
    result r;
    const int n_steps = 8000, n_warm = 500;
    for (int s = 0; s < n_steps; s++) {
        const bool changed = s % 40 == 39; // one shape change per 40 steps, the next step is stable: a re-capture
        for (uint64_t w = 1; w <= 5; w++) {
            compute(c, rt, lim, tr, w, now, changed);
            now += 20'000;
        }
        if (s % 3 == 0) {
            compute(c, rt, lim, tr, 10'000 + s, now, false); // a prefill chunk seen once
            now += 300'000;
        }
        if (s == n_warm) {
            r.live_warm = rt.live;
            rt.peak = rt.live;
        }
    }
    r.peak = rt.peak;
    r.growth = rt.peak - std::min(rt.peak, r.live_warm);
    r.makes = rt.n_make;
    r.drops = rt.n_drop;
    for (const auto & [k, g] : c.graphs) {
        for (const auto & e : g->instances) {
            r.keeping += e.kept > 0;
        }
    }
    return r;
}

int main() {
    bool ok = true;
    const size_t n_hot = 5; // the verify widths, captured once at warm-up and re-captured ever after

    // an in-place update on a keeping runtime: the growth the traits must route around
    const result inplace = replay(/*update_keeps*/ true, ggml_graph_exec_cuda);
    printf("in-place updates on a keeping runtime: %.1f MiB after warm-up, %d execs made, %d dropped\n",
            inplace.growth / 1048576.0, inplace.makes, inplace.drops);
    if (inplace.growth < 64u << 20) {
        fprintf(stderr, "the replay does not re-capture hot graphs, the test proves nothing\n");
        ok = false;
    }

    // a keeping runtime refreshed by a new exec; the one exec of room is the new one, made before the old one is dropped
    const result fixed = replay(/*update_keeps*/ true, ggml_graph_exec_hip);
    const size_t room = 600 * exec_bytes / 512;
    printf("fresh execs on a keeping runtime: %.2f MiB after warm-up (room for one exec: %.2f), %d execs made, %d dropped, %d entries hold replaced buffers\n",
            fixed.growth / 1048576.0, room / 1048576.0, fixed.makes, fixed.drops, fixed.keeping);
    if (fixed.growth > room) {
        fprintf(stderr, "FAIL: the device grew %.2f MiB after warm-up, want at most one exec\n", fixed.growth / 1048576.0);
        ok = false;
    }
    if (fixed.keeping != 0 || fixed.makes != fixed.drops + (int) n_hot) {
        fprintf(stderr, "FAIL: %d execs made, %d dropped (want makes = drops + the %zu hot ones), %d entries still hold replaced buffers\n",
                fixed.makes, fixed.drops, n_hot, fixed.keeping);
        ok = false;
    }

    // a freeing runtime (CUDA) is still refreshed in place: no new exec for a re-capture
    const result cuda = replay(/*update_keeps*/ false, ggml_graph_exec_cuda);
    printf("in-place updates on a freeing runtime: %d execs made, %d dropped, %.2f MiB after warm-up\n",
            cuda.makes, cuda.drops, cuda.growth / 1048576.0);
    if (cuda.makes != (int) n_hot || cuda.drops != 0 || cuda.growth != 0) {
        fprintf(stderr, "FAIL: in-place updates on a freeing runtime made %d and dropped %d execs, grew %.2f MiB\n",
                cuda.makes, cuda.drops, cuda.growth / 1048576.0);
        ok = false;
    }

    printf("%s\n", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}

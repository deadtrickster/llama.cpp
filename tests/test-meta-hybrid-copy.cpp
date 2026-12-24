// A hybrid split: tensor-parallel layers on a meta backend alternate with layers whose weights sit on a plain
// backend (the docked expert layout). Every meta split then takes its input from the plain backend. The outputs
// with the meta backend's own input copy (GGML_META_CPY_ASYNC=1) must match the scheduler's blocking copy
// bit for bit, and the meta graph cache must hit once it holds every meta split of the graph.
// Needs three RPC servers (--rpc a,b,c: meta over a and b, the plain layers on c): over local CPU devices the
// meta buffers are host memory, which the CPU backend reads in place, so no split ever copies its input.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

ggml_backend_dev_t rpc_devs[3];

constexpr int64_t N_EMBD   = 64;
constexpr int64_t N_HIDDEN = 128;
constexpr int     N_LAYERS = 12; // a meta and a plain split per layer, then the output: 13 meta splits per graph
constexpr int     N_STEPS  = 60;

const int64_t widths[] = { 4, 1 };
constexpr int N_GRAPHS = 2;

ggml_backend_meta_split_state get_split(const ggml_tensor * t, void * ud) {
    (void) ud;
    ggml_backend_meta_split_state st = {};
    st.n_segments = 1;
    st.nr[0]      = 1;
    if (strncmp(t->name, "w_up", 4) == 0) {
        st.axis  = GGML_BACKEND_SPLIT_AXIS_1;
        st.ne[0] = N_HIDDEN / 2;
        st.ne[1] = N_HIDDEN / 2;
    } else if (strncmp(t->name, "w_down", 6) == 0) {
        st.axis  = GGML_BACKEND_SPLIT_AXIS_0;
        st.ne[0] = N_HIDDEN / 2;
        st.ne[1] = N_HIDDEN / 2;
    } else {
        st.axis = GGML_BACKEND_SPLIT_AXIS_MIRRORED;
    }
    return st;
}

struct graph_slot {
    ggml_backend_sched_t sched = nullptr;
    ggml_context *       ctx   = nullptr;
    ggml_cgraph *        gf    = nullptr;
    ggml_tensor *        x     = nullptr;
    ggml_tensor *        out   = nullptr;
};

struct run_result {
    std::vector<std::vector<float>> outs;
    int64_t hits = 0, misses = 0, evicted = 0;
    int     n_splits = 0;
};

void build(graph_slot & g, int64_t n_tokens, ggml_tensor ** w_up, ggml_tensor ** w_down, ggml_tensor ** w_dock) {
    ggml_init_params ip = { 512 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    g.ctx = ggml_init(ip);
    g.x   = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, N_EMBD, n_tokens);
    ggml_set_name(g.x, "x");
    ggml_set_input(g.x);
    ggml_tensor * cur = g.x;
    for (int il = 0; il < N_LAYERS; il++) {
        ggml_tensor * h = ggml_mul_mat(g.ctx, w_up[il], cur);
        h               = ggml_relu(g.ctx, h);
        h               = ggml_mul_mat(g.ctx, w_down[il], h);
        cur             = ggml_add(g.ctx, cur, h);
        ggml_format_name(cur, "tp_out.%d", il);

        // the docked part reads the reduced activation and returns it to the next meta split
        ggml_tensor * d = ggml_mul_mat(g.ctx, w_dock[il], cur);
        ggml_format_name(d, "dock_mm.%d", il);
        d = ggml_scale(g.ctx, d, 0.25f);
        ggml_format_name(d, "dock_scale.%d", il);
        cur = ggml_add(g.ctx, cur, d);
        ggml_format_name(cur, "dock_out.%d", il);
    }
    g.out = ggml_scale(g.ctx, cur, 0.5f);
    ggml_set_name(g.out, "out");
    ggml_set_output(g.out);
    g.gf = ggml_new_graph(g.ctx);
    ggml_build_forward_expand(g.gf, g.out);
}

run_result run(const char * cpy_async, const char * cache) {
    fprintf(stderr, "== run cpy_async %s cache %s\n", cpy_async, cache);
    setenv("GGML_META_CPY_ASYNC", cpy_async, 1);
    setenv("GGML_META_GRAPH_CACHE", cache, 1);

    ggml_backend_dev_t cpu         = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_dev_t meta        = ggml_backend_meta_device(rpc_devs, 2, get_split, nullptr);
    ggml_backend_t     mb          = ggml_backend_dev_init(meta, nullptr);
    ggml_backend_t     dock_be     = ggml_backend_dev_init(rpc_devs[2], nullptr);
    ggml_backend_t     cpu_be      = ggml_backend_dev_init(cpu, nullptr);

    ggml_init_params wp = { 4 * N_LAYERS * ggml_tensor_overhead(), nullptr, true };
    ggml_context * wctx = ggml_init(wp);
    ggml_context * dctx = ggml_init(wp);
    ggml_tensor *  w_up[N_LAYERS], *w_down[N_LAYERS], *w_dock[N_LAYERS];
    for (int il = 0; il < N_LAYERS; il++) {
        w_up[il]   = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, N_EMBD, N_HIDDEN);
        w_down[il] = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, N_HIDDEN, N_EMBD);
        w_dock[il] = ggml_new_tensor_2d(dctx, GGML_TYPE_F32, N_EMBD, N_EMBD);
        ggml_format_name(w_up[il], "w_up.%d", il);
        ggml_format_name(w_down[il], "w_down.%d", il);
        ggml_format_name(w_dock[il], "w_dock.%d", il);
    }
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, ggml_backend_dev_buffer_type(meta));
    ggml_backend_buffer_t dbuf = ggml_backend_alloc_ctx_tensors_from_buft(dctx, ggml_backend_dev_buffer_type(rpc_devs[2]));
    GGML_ASSERT(wbuf && dbuf);
    ggml_backend_buffer_set_usage(dbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    uint64_t rng = 42;
    auto     rnd = [&]() {
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        return (float) ((rng >> 40) & 0xffff) / 65536.0f - 0.5f;
    };
    for (int il = 0; il < N_LAYERS; il++) {
        for (ggml_tensor * w : { w_up[il], w_down[il], w_dock[il] }) {
            std::vector<float> v(ggml_nelements(w));
            for (float & f : v) {
                f = rnd() * 0.2f;
            }
            ggml_backend_tensor_set(w, v.data(), 0, ggml_nbytes(w));
        }
    }

    graph_slot slots[N_GRAPHS];
    for (int k = 0; k < N_GRAPHS; k++) {
        ggml_backend_t backends[3] = { mb, dock_be, cpu_be };
        slots[k].sched = k == 0 ? ggml_backend_sched_new(backends, nullptr, 3, 4096, false, false) :
                                  ggml_backend_sched_new_child(slots[0].sched, backends, nullptr, 3, 4096, false, false);
    }

    run_result res;
    for (int step = 0; step < N_STEPS; step++) {
        const int    k = step % N_GRAPHS;
        graph_slot & g = slots[k];
        if (!ggml_backend_sched_can_reuse(g.sched)) {
            if (g.ctx) {
                ggml_free(g.ctx);
            }
            ggml_backend_sched_reset(g.sched);
            build(g, widths[k], w_up, w_down, w_dock);
            ggml_backend_sched_set_tensor_backend(g.sched, g.x, mb);
            for (int i = 0; i < ggml_graph_n_nodes(g.gf); i++) {
                ggml_tensor * node = ggml_graph_node(g.gf, i);
                ggml_backend_sched_set_tensor_backend(g.sched, node, strncmp(node->name, "dock", 4) == 0 ? dock_be : mb);
            }
            GGML_ASSERT(ggml_backend_sched_alloc_graph(g.sched, g.gf));
            res.n_splits = ggml_backend_sched_get_n_splits(g.sched);
        }
        std::vector<float> x(ggml_nelements(g.x));
        for (size_t i = 0; i < x.size(); i++) {
            x[i] = sinf(0.37f * (float) (i + 1) + 0.11f * (float) step);
        }
        ggml_backend_tensor_set(g.x, x.data(), 0, ggml_nbytes(g.x));
        GGML_ASSERT(ggml_backend_sched_graph_compute(g.sched, g.gf) == GGML_STATUS_SUCCESS);
        std::vector<float> out(ggml_nelements(g.out));
        ggml_backend_tensor_get(g.out, out.data(), 0, ggml_nbytes(g.out));
        res.outs.push_back(std::move(out));
    }
    ggml_backend_meta_graph_cache_stats(mb, &res.hits, &res.misses, &res.evicted);

    for (int k = N_GRAPHS - 1; k >= 0; k--) {
        ggml_backend_sched_free(slots[k].sched);
        ggml_free(slots[k].ctx);
    }
    ggml_backend_buffer_free(wbuf);
    ggml_backend_buffer_free(dbuf);
    ggml_free(wctx);
    ggml_free(dctx);
    ggml_backend_free(mb);
    ggml_backend_free(dock_be);
    ggml_backend_free(cpu_be);
    return res;
}

bool same(const run_result & a, const run_result & b) {
    if (a.outs.size() != b.outs.size()) {
        return false;
    }
    for (size_t i = 0; i < a.outs.size(); i++) {
        if (a.outs[i].size() != b.outs[i].size() ||
            memcmp(a.outs[i].data(), b.outs[i].data(), a.outs[i].size() * sizeof(float)) != 0) {
            fprintf(stderr, "output of step %zu differs\n", i);
            return false;
        }
    }
    return true;
}

bool finite(const run_result & r) {
    for (const auto & o : r.outs) {
        for (float f : o) {
            if (!std::isfinite(f)) {
                return false;
            }
        }
    }
    return true;
}

void print(const char * tag, const run_result & r) {
    printf("%-26s %2d splits, meta graph cache %4lld hits %4lld misses %4lld evicted\n", tag, r.n_splits,
           (long long) r.hits, (long long) r.misses, (long long) r.evicted);
}

}  // namespace

int main(int argc, char ** argv) {
    ggml_backend_load_all();
    int fails = 0;

    if (argc != 3 || strcmp(argv[1], "--rpc") != 0) {
        printf("skipped: needs --rpc host:port,host:port,host:port (three ggml-rpc-server instances)\n");
        return 0;
    }
    ggml_backend_reg_t rpc_reg = ggml_backend_reg_by_name("RPC");
    typedef ggml_backend_reg_t (*add_server_t)(const char * endpoint);
    add_server_t add_server = rpc_reg ? (add_server_t) ggml_backend_reg_get_proc_address(rpc_reg, "ggml_backend_rpc_add_server") : nullptr;
    if (add_server == nullptr) {
        fprintf(stderr, "no RPC backend in this build\n");
        return 1;
    }
    std::string eps = argv[2];
    for (int i = 0; i < 3; i++) {
        const size_t comma = eps.find(',');
        const std::string ep = eps.substr(0, comma);
        eps = comma == std::string::npos ? "" : eps.substr(comma + 1);
        ggml_backend_reg_t reg = ep.empty() ? nullptr : add_server(ep.c_str());
        if (reg == nullptr || ggml_backend_reg_dev_count(reg) == 0) {
            fprintf(stderr, "cannot reach RPC server %d (%s)\n", i, ep.c_str());
            return 1;
        }
        ggml_backend_register(reg);
        rpc_devs[i] = ggml_backend_reg_dev_get(reg, 0);
    }

    const run_result sync8   = run("0", "8");
    const run_result async8  = run("1", "8");
    const run_result async64 = run("1", "64");
    print("blocking copy, cache 8", sync8);
    print("meta copy, cache 8", async8);
    print("meta copy, cache 64", async64);

    if (!finite(sync8)) {
        fprintf(stderr, "reference output is not finite\n");
        fails++;
    }
    if (!same(sync8, async8)) {
        fprintf(stderr, "meta copy vs blocking copy: outputs differ\n");
        fails++;
    }
    if (!same(sync8, async64)) {
        fprintf(stderr, "cache 64 vs cache 8: outputs differ\n");
        fails++;
    }
    // more meta splits per graph than cache entries: LRU order evicts each entry before its next use
    if (async8.hits != 0) {
        fprintf(stderr, "cache 8: expected no hits with %d meta splits per graph\n", N_LAYERS + 1);
        fails++;
    }
    // with room for both graphs, only the first compute of each meta split misses (one per layer and the output)
    if (async64.misses != N_GRAPHS * (N_LAYERS + 1)) {
        fprintf(stderr, "cache 64: expected %d misses (warmup only)\n", N_GRAPHS * (N_LAYERS + 1));
        fails++;
    }
    printf("%s\n", fails ? "FAIL" : "OK");
    return fails ? 1 : 0;
}

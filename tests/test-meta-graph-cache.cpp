// The meta backend keeps the subgraphs of several graphs. Four graphs of different widths alternate through
// schedulers that share one compute buffer pool, three on one meta backend and one on a second instance (the
// way a draft context shares its target's buffers). After warmup every compute must hit the cache, the
// schedulers must keep their graphs allocated, and the outputs must match a run that rebuilds every time.
// --rpc host:port,host:port splits across two RPC servers instead of two local CPU devices.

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

constexpr int64_t N_EMBD   = 64;
constexpr int64_t N_HIDDEN = 128;
constexpr int     N_LAYERS = 3;
constexpr int     N_STEPS  = 600;

// widest first, so the shared buffers grow only during warmup
const int64_t widths[] = { 5, 3, 1, 2 };
constexpr int N_GRAPHS = 4;

ggml_backend_dev_t split_devs[2];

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
    ggml_backend_sched_t sched   = nullptr;
    ggml_context *       ctx     = nullptr;
    ggml_cgraph *        gf      = nullptr;
    ggml_tensor *        x       = nullptr;
    ggml_tensor *        out     = nullptr;
    int64_t              n_built = 0;
};

struct run_result {
    std::vector<std::vector<float>> outs;
    int64_t hits[2] = {}, misses[2] = {}, evicted[2] = {};
    int64_t built_after_warmup = 0;
};

void build(graph_slot & g, int64_t n_tokens, ggml_tensor ** w_up, ggml_tensor ** w_down) {
    if (g.ctx) {
        ggml_free(g.ctx);
    }
    ggml_init_params ip = { 256 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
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
    }
    g.out = ggml_scale(g.ctx, cur, 0.5f);
    ggml_set_name(g.out, "out");
    ggml_set_output(g.out);
    g.gf = ggml_new_graph(g.ctx);
    ggml_build_forward_expand(g.gf, g.out);
}

run_result run(const char * cache, const char * arenas) {
    fprintf(stderr, "== run cache %s arenas %s\n", cache, arenas ? arenas : "default");
    setenv("GGML_META_GRAPH_CACHE", cache, 1);
    if (arenas) {
        setenv("GGML_META_ARENAS", arenas, 1);
    } else {
        unsetenv("GGML_META_ARENAS");
    }

    ggml_backend_dev_t cpu     = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_dev_t meta    = ggml_backend_meta_device(split_devs, 2, get_split, nullptr);
    ggml_backend_t     mb[2]   = { ggml_backend_dev_init(meta, nullptr), ggml_backend_dev_init(meta, nullptr) };
    ggml_backend_t     cpu_be  = ggml_backend_dev_init(cpu, nullptr);

    // weights, deterministic
    ggml_init_params wp = { 4 * N_LAYERS * ggml_tensor_overhead(), nullptr, true };
    ggml_context *   wctx = ggml_init(wp);
    ggml_tensor *    w_up[N_LAYERS], *w_down[N_LAYERS];
    for (int il = 0; il < N_LAYERS; il++) {
        w_up[il]   = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, N_EMBD, N_HIDDEN);
        w_down[il] = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, N_HIDDEN, N_EMBD);
        ggml_format_name(w_up[il], "w_up.%d", il);
        ggml_format_name(w_down[il], "w_down.%d", il);
    }
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, ggml_backend_dev_buffer_type(meta));
    GGML_ASSERT(wbuf);
    uint64_t rng = 42;
    auto     rnd = [&]() {
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        return (float) ((rng >> 40) & 0xffff) / 65536.0f - 0.5f;
    };
    for (int il = 0; il < N_LAYERS; il++) {
        for (ggml_tensor * w : { w_up[il], w_down[il] }) {
            std::vector<float> v(ggml_nelements(w));
            for (float & f : v) {
                f = rnd() * 0.2f;
            }
            ggml_backend_tensor_set(w, v.data(), 0, ggml_nbytes(w));
        }
    }

    // one parent scheduler and children sharing its compute buffers; graph 3 runs on the second meta backend
    graph_slot slots[N_GRAPHS];
    for (int k = 0; k < N_GRAPHS; k++) {
        ggml_backend_t backends[2] = { mb[k == 3], cpu_be };
        slots[k].sched = k == 0 ? ggml_backend_sched_new(backends, nullptr, 2, 2048, false, false) :
                                  ggml_backend_sched_new_child(slots[0].sched, backends, nullptr, 2, 2048, false, false);
    }

    run_result res;
    for (int step = 0; step < N_STEPS; step++) {
        const int    k = step % N_GRAPHS;
        graph_slot & g = slots[k];
        if (!ggml_backend_sched_can_reuse(g.sched)) {
            ggml_backend_sched_reset(g.sched);
            build(g, widths[k], w_up, w_down);
            // the meta buffers are host memory here, so the scheduler would pick the CPU backend by itself
            ggml_backend_sched_set_tensor_backend(g.sched, g.x, mb[k == 3]);
            for (int i = 0; i < ggml_graph_n_nodes(g.gf); i++) {
                ggml_backend_sched_set_tensor_backend(g.sched, ggml_graph_node(g.gf, i), mb[k == 3]);
            }
            GGML_ASSERT(ggml_backend_sched_alloc_graph(g.sched, g.gf));
            g.n_built++;
            if (step >= N_GRAPHS) {
                res.built_after_warmup++;
            }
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
    for (int i = 0; i < 2; i++) {
        ggml_backend_meta_graph_cache_stats(mb[i], &res.hits[i], &res.misses[i], &res.evicted[i]);
    }

    for (int k = N_GRAPHS - 1; k >= 0; k--) {
        ggml_backend_sched_free(slots[k].sched);
        ggml_free(slots[k].ctx);
    }
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    ggml_backend_free(mb[0]);
    ggml_backend_free(mb[1]);
    ggml_backend_free(cpu_be);
    return res;
}

void print(const char * tag, const run_result & r) {
    printf("%-22s backend0 %4lld hits %4lld misses %3lld evicted | backend1 %4lld hits %4lld misses %3lld evicted | graphs rebuilt after warmup %lld\n",
           tag, (long long) r.hits[0], (long long) r.misses[0], (long long) r.evicted[0], (long long) r.hits[1],
           (long long) r.misses[1], (long long) r.evicted[1], (long long) r.built_after_warmup);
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

}  // namespace

int main(int argc, char ** argv) {
    ggml_backend_load_all();
    int fails = 0;

    split_devs[0] = split_devs[1] = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (argc == 3 && strcmp(argv[1], "--rpc") == 0) {
        ggml_backend_reg_t rpc_reg = ggml_backend_reg_by_name("RPC");
        typedef ggml_backend_reg_t (*add_server_t)(const char * endpoint);
        add_server_t add_server = rpc_reg ? (add_server_t) ggml_backend_reg_get_proc_address(rpc_reg, "ggml_backend_rpc_add_server") : nullptr;
        const std::string eps = argv[2];
        const size_t comma = eps.find(',');
        if (add_server == nullptr || comma == std::string::npos) {
            fprintf(stderr, "usage: %s [--rpc host:port,host:port]\n", argv[0]);
            return 1;
        }
        const std::string ep[2] = { eps.substr(0, comma), eps.substr(comma + 1) };
        for (int i = 0; i < 2; i++) {
            ggml_backend_reg_t reg = add_server(ep[i].c_str());
            if (reg == nullptr || ggml_backend_reg_dev_count(reg) == 0) {
                fprintf(stderr, "cannot reach RPC server %s\n", ep[i].c_str());
                return 1;
            }
            ggml_backend_register(reg);
            split_devs[i] = ggml_backend_reg_dev_get(reg, 0);
        }
        printf("split across %s and %s\n", ggml_backend_dev_name(split_devs[0]), ggml_backend_dev_name(split_devs[1]));
    }

    const run_result cached  = run("8", nullptr);
    const run_result rebuild = run("1", nullptr);
    const run_result tight   = run("2", "2");  // evictions and arenas reset under live graphs
    print("cache 8", cached);
    print("cache 1", rebuild);
    print("cache 2, 2 arenas", tight);

    // warmup is one miss per graph: three on backend 0, one on backend 1
    if (cached.misses[0] != 3 || cached.misses[1] != 1 || cached.built_after_warmup != 0) {
        fprintf(stderr, "cache 8: expected 3 + 1 misses and no rebuilds after warmup\n");
        fails++;
    }
    if (cached.hits[0] + cached.hits[1] != N_STEPS - 4) {
        fprintf(stderr, "cache 8: expected %d hits\n", N_STEPS - 4);
        fails++;
    }
    // one slot and three graphs alternating on backend 0: every compute there rebuilds
    if (rebuild.misses[0] != N_STEPS / N_GRAPHS * 3) {
        fprintf(stderr, "cache 1: expected every backend 0 compute to miss\n");
        fails++;
    }
    if (!same(cached, rebuild)) {
        fprintf(stderr, "cache 8 vs cache 1: outputs differ\n");
        fails++;
    }
    if (!same(cached, tight)) {
        fprintf(stderr, "cache 8 vs cache 2 with 2 arenas: outputs differ\n");
        fails++;
    }
    printf("%s\n", fails ? "FAIL" : "OK");
    return fails ? 1 : 0;
}

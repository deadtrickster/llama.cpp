// The tensor-parallel sequence: a kept llama graph (its tensors stay), the meta entry rebuilt on every compute,
// two graphs of different widths alternating in one shared buffer -- the target and its draft context.
//
// The per-device subgraph node addresses and their data pointers are what a per-device CUDA graph key and its
// captured arguments follow. They must not move while the graphs are reused: red on base, where a meta rebuild
// rotates the arenas and resets one that a kept graph still maps.
//
// The graphs are built once (as llama's kept graphs are); forcing the meta backend to rebuild its entry every
// compute is what a llama graph rebuild does to it (cgraph uid 0 takes the uncached path).

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr int64_t N_EMBD   = 64;
constexpr int64_t N_HIDDEN = 128;
constexpr int     N_LAYERS = 3;
constexpr int     N_STEPS  = 32;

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
    ggml_context *     ctx  = nullptr;
    ggml_cgraph *      gf   = nullptr;
    ggml_tensor *      x    = nullptr;
    ggml_tensor *      out  = nullptr;
    int64_t            width = 0;
    std::vector<float> y;
    uint64_t           key  = 0;
};

void build(graph_slot & g, int64_t n_tokens, ggml_tensor ** w_up, ggml_tensor ** w_down) {
    ggml_init_params ip = { 256 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    g.ctx   = ggml_init(ip);
    g.width = n_tokens;
    g.x     = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, N_EMBD, n_tokens);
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

}  // namespace

int main() {
    ggml_backend_load_all();
    split_devs[0] = split_devs[1] = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    GGML_ASSERT(split_devs[0] != nullptr);

    ggml_backend_dev_t meta   = ggml_backend_meta_device(split_devs, 2, get_split, nullptr);
    ggml_backend_t     mb     = ggml_backend_dev_init(meta, nullptr);
    ggml_backend_t     cpu_be = ggml_backend_dev_init(split_devs[0], nullptr);

    ggml_init_params wp   = { 4 * N_LAYERS * ggml_tensor_overhead(), nullptr, true };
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

    // the target (width 3) and its draft (width 1) share one meta backend and one buffer, as in a real context
    graph_slot slots[2];
    build(slots[0], 3, w_up, w_down);
    build(slots[1], 1, w_up, w_down);
    ggml_backend_t backends[2] = { mb, cpu_be };
    ggml_backend_sched_t sched[2] = {
        ggml_backend_sched_new(backends, nullptr, 2, 2048, false, false),
        ggml_backend_sched_new_child(sched[0], backends, nullptr, 2, 2048, false, false),
    };
    for (int k = 0; k < 2; k++) {
        ggml_backend_sched_reset(sched[k]);
        ggml_backend_sched_set_tensor_backend(sched[k], slots[k].x, mb);
        for (int i = 0; i < ggml_graph_n_nodes(slots[k].gf); i++) {
            ggml_backend_sched_set_tensor_backend(sched[k], ggml_graph_node(slots[k].gf, i), mb);
        }
        GGML_ASSERT(ggml_backend_sched_alloc_graph(sched[k], slots[k].gf));
    }

    int fails = 0;
    uint64_t kept_key = 0;
    for (int step = 0; step < N_STEPS; step++) {
        // B: a graph rebuilt from scratch this step (new tensors) in the same buffer, as a draft does; freed again
        // right after its compute. Widths stay within the shared buffer's first allocation: a child scheduler that
        // grows its shared buffer moves the parent's tensors, which is a property of this scaffolding, not of the
        // meta backend
        {
            graph_slot b;
            build(b, 1 + (step % 2), w_up, w_down);
            ggml_backend_sched_reset(sched[1]);
            ggml_backend_sched_set_tensor_backend(sched[1], b.x, mb);
            for (int i = 0; i < ggml_graph_n_nodes(b.gf); i++) {
                ggml_backend_sched_set_tensor_backend(sched[1], ggml_graph_node(b.gf, i), mb);
            }
            GGML_ASSERT(ggml_backend_sched_alloc_graph(sched[1], b.gf));
            std::vector<float> x(ggml_nelements(b.x), 0.25f);
            ggml_backend_tensor_set(b.x, x.data(), 0, ggml_nbytes(b.x));
            GGML_ASSERT(ggml_backend_sched_graph_compute(sched[1], b.gf) == GGML_STATUS_SUCCESS);
            // the scheduler holds the graph's tensors: reset it before the context goes
            ggml_backend_sched_reset(sched[1]);
            ggml_free(b.ctx);
        }
        // A: the kept graph, its tensors unchanged; its key must not have moved
        graph_slot & g = slots[0];
        std::vector<float> x(ggml_nelements(g.x));
        for (size_t i = 0; i < x.size(); i++) {
            x[i] = sinf(0.37f * (float) (i + 1));
        }
        ggml_backend_tensor_set(g.x, x.data(), 0, ggml_nbytes(g.x));
        GGML_ASSERT(ggml_backend_sched_graph_compute(sched[0], g.gf) == GGML_STATUS_SUCCESS);
        std::vector<float> y(ggml_nelements(g.out));
        ggml_backend_tensor_get(g.out, y.data(), 0, ggml_nbytes(g.out));
        g.key = ggml_backend_meta_graph_node_key(mb);
        if (step == 0) {
            g.y       = y;
            kept_key  = g.key;
        } else {
            if (y != g.y) {
                printf("FAIL: kept graph output changed at step %d\n", step);
                fails++;
            }
            if (g.key != kept_key) {
                printf("FAIL: kept graph key moved at step %d: %016llx -> %016llx\n", step,
                       (unsigned long long) kept_key, (unsigned long long) g.key);
                kept_key = g.key;
                fails++;
            }
        }
        printf("step %2d kept key %016llx\n", step, (unsigned long long) g.key);
    }
    int64_t hits = 0, misses = 0, evicted = 0;
    ggml_backend_meta_graph_cache_stats(mb, &hits, &misses, &evicted);
    printf("meta cache: %lld hits %lld misses %lld evicted\n", (long long) hits, (long long) misses, (long long) evicted);
    printf(fails ? "RED %d\n" : "GREEN\n", fails);
    return fails ? 1 : 0;
}

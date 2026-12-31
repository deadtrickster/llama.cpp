// A meta graph rebuilt with the same shapes must hand the per-device subgraphs the same nodes and the same data
// pointers: that pair is what a per-device CUDA graph key and its captured arguments follow, and a tensor-parallel
// decode rebuilds its llama graph often (the draft context, a width change), losing every capture when they move.
// Red on base: the meta buffer maps a rebuilt tensor into a fresh arena and the addresses move.
//
// Two split outputs (a sharded matmul that needs the all-reduce) over the two CPU devices, the graph rebuilt in a
// new ggml context N times.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr int64_t N_EMBD   = 64;
constexpr int64_t N_HIDDEN = 128;
constexpr int     N_LAYERS = 3;
constexpr int     N_REBUILD = 8;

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

struct one_build {
    ggml_context *  ctx   = nullptr;
    ggml_cgraph *   gf    = nullptr;
    ggml_tensor *   x     = nullptr;
    ggml_tensor *   out   = nullptr;
    uint64_t        key   = 0;
    std::vector<float> y;
};

// build in a fresh context, allocate, compute, read back
one_build build_and_run(ggml_backend_sched_t sched, ggml_backend_t mb, ggml_tensor ** w_up, ggml_tensor ** w_down,
                        int64_t n_tokens, int step) {
    one_build b;
    ggml_init_params ip = { 256 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    b.ctx = ggml_init(ip);
    b.x   = ggml_new_tensor_2d(b.ctx, GGML_TYPE_F32, N_EMBD, n_tokens);
    ggml_set_name(b.x, "x");
    ggml_set_input(b.x);
    ggml_tensor * cur = b.x;
    for (int il = 0; il < N_LAYERS; il++) {
        ggml_tensor * h = ggml_mul_mat(b.ctx, w_up[il], cur);
        h               = ggml_relu(b.ctx, h);
        h               = ggml_mul_mat(b.ctx, w_down[il], h);
        cur             = ggml_add(b.ctx, cur, h);
    }
    b.out = ggml_scale(b.ctx, cur, 0.5f);
    ggml_set_name(b.out, "out");
    ggml_set_output(b.out);
    b.gf = ggml_new_graph(b.ctx);
    ggml_build_forward_expand(b.gf, b.out);

    ggml_backend_sched_reset(sched);
    ggml_backend_sched_set_tensor_backend(sched, b.x, mb);
    for (int i = 0; i < ggml_graph_n_nodes(b.gf); i++) {
        ggml_backend_sched_set_tensor_backend(sched, ggml_graph_node(b.gf, i), mb);
    }
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched, b.gf));

    std::vector<float> x(ggml_nelements(b.x));
    for (size_t i = 0; i < x.size(); i++) {
        x[i] = sinf(0.37f * (float) (i + 1) + 0.11f * (float) step);
    }
    ggml_backend_tensor_set(b.x, x.data(), 0, ggml_nbytes(b.x));
    GGML_ASSERT(ggml_backend_sched_graph_compute(sched, b.gf) == GGML_STATUS_SUCCESS);
    b.y.resize(ggml_nelements(b.out));
    ggml_backend_tensor_get(b.out, b.y.data(), 0, ggml_nbytes(b.out));
    b.key = ggml_backend_meta_graph_node_key(mb);
    return b;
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

    ggml_backend_t backends[2] = { mb, cpu_be };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 2048, false, false);

    std::vector<one_build> runs;
    for (int step = 0; step < N_REBUILD; step++) {
        runs.push_back(build_and_run(sched, mb, w_up, w_down, 3, step));
        printf("rebuild %d: key %016llx out[0] %.6f\n", step, (unsigned long long) runs.back().key, runs.back().y[0]);
        if (step > 0) {
            ggml_free(runs[step - 1].ctx);
            runs[step - 1].ctx = nullptr;
        }
    }

    int fails = 0;
    for (int step = 1; step < N_REBUILD; step++) {
        if (runs[step].key != runs[1].key) {
            printf("FAIL: rebuild %d key %016llx differs from rebuild 1 %016llx -- the per-device graph key moved\n",
                   step, (unsigned long long) runs[step].key, (unsigned long long) runs[1].key);
            fails++;
        }
    }
    for (int step = 1; step < N_REBUILD; step++) {
        if (runs[step].y.size() != runs[0].y.size() ||
            memcmp(runs[step].y.data(), runs[0].y.data(), runs[step].y.size() * sizeof(float)) != 0) {
            printf("FAIL: rebuild %d output differs from rebuild 0\n", step);
            fails++;
        }
    }
    int64_t hits = 0, misses = 0, evicted = 0;
    ggml_backend_meta_graph_cache_stats(mb, &hits, &misses, &evicted);
    printf("meta cache: %lld hits %lld misses %lld evicted\n", (long long) hits, (long long) misses, (long long) evicted);
    printf(fails ? "RED %d\n" : "GREEN\n", fails);
    return fails ? 1 : 0;
}

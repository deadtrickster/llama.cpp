// A deep chain on the meta backend, rebuilt in the same context memory so the second build's tensors reuse the
// first build's addresses, changed only near the top. The first stale split_state_cache entry clears the cache
// deep in the chain, and its lookup used to recurse through every node below: a stack overflow on a small stack.
// Runs on two CPU devices, on a thread with a 1 MiB stack.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"

#include <pthread.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr int64_t N_EMBD  = 16;
constexpr int     N_DEPTH = 4000;

ggml_backend_meta_split_state get_split(const ggml_tensor * t, void * ud) {
    (void) t;
    (void) ud;
    ggml_backend_meta_split_state st = {};
    st.axis       = GGML_BACKEND_SPLIT_AXIS_MIRRORED;
    st.n_segments = 1;
    st.nr[0]      = 1;
    return st;
}

struct result {
    int   ok  = 0;
    float out = 0.0f;
};

void * run(void * arg) {
    result * res = (result *) arg;

    ggml_backend_dev_t devs[2] = { ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU),
                                   ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU) };
    ggml_backend_dev_t meta    = ggml_backend_meta_device(devs, 2, get_split, nullptr);
    ggml_backend_t     mb      = ggml_backend_dev_init(meta, nullptr);
    ggml_backend_t     cpu     = ggml_backend_dev_init(devs[0], nullptr);
    ggml_backend_t     bes[2]  = { mb, cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(bes, nullptr, 2, N_DEPTH + 64, false, false);

    // fixed context memory: the second build's tensors land at the first build's addresses
    const size_t      mem = (N_DEPTH + 64) * ggml_tensor_overhead() + ggml_graph_overhead_custom(N_DEPTH + 64, false);
    std::vector<char> buf(mem);

    res->ok = 1;
    for (int pass = 0; pass < 2 && res->ok; pass++) {
        ggml_backend_sched_reset(sched);
        ggml_init_params ip  = { mem, buf.data(), true };
        ggml_context *   ctx = ggml_init(ip);
        ggml_tensor *    x   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N_EMBD);
        ggml_set_name(x, "x");
        ggml_set_input(x);
        ggml_tensor * cur = x;
        for (int i = 0; i < N_DEPTH; i++) {
            // pass 1 differs from pass 0 only at the top of the chain: the first stale entry is deep
            cur = ggml_scale(ctx, cur, pass == 1 && i >= N_DEPTH - 8 ? 1.0f + 1e-7f : 1.0f);
            ggml_format_name(cur, "s%d", i);
        }
        ggml_set_output(cur);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, N_DEPTH + 64, false);
        ggml_build_forward_expand(gf, cur);
        ggml_backend_sched_set_tensor_backend(sched, x, mb);
        for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
            ggml_backend_sched_set_tensor_backend(sched, ggml_graph_node(gf, i), mb);
        }
        if (!ggml_backend_sched_alloc_graph(sched, gf)) {
            res->ok = 0;
            ggml_free(ctx);
            break;
        }
        std::vector<float> xv(N_EMBD, 2.0f);
        ggml_backend_tensor_set(x, xv.data(), 0, ggml_nbytes(x));
        if (ggml_backend_sched_graph_compute(sched, gf) != GGML_STATUS_SUCCESS) {
            res->ok = 0;
        }
        std::vector<float> out(N_EMBD);
        ggml_backend_tensor_get(cur, out.data(), 0, ggml_nbytes(cur));
        res->out = out[0];
        ggml_free(ctx);
    }

    ggml_backend_sched_free(sched);
    ggml_backend_free(mb);
    ggml_backend_free(cpu);
    return nullptr;
}

}  // namespace

int main() {
    ggml_backend_load_all();
    setenv("GGML_META_GRAPH_CACHE", "1", 1);

    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 1 << 20);
    pthread_t th;
    result    res;
    if (pthread_create(&th, &attr, run, &res) != 0) {
        fprintf(stderr, "pthread_create failed\n");
        return 1;
    }
    pthread_join(th, nullptr);
    pthread_attr_destroy(&attr);

    const bool ok = res.ok && std::fabs(res.out - 2.0f) < 1e-2f;
    printf("depth %d, out %f: %s\n", N_DEPTH, res.out, ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}

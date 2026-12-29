// [qsa-bd] ggml_internal_top_k_lead scores one sequence's pools only and places them at a lead in the pool list. Its
// picks must be the picks ggml_top_k makes over the dense row that holds those scores at the lead and -inf elsewhere,
// ties included: the row lists follow the picks, and a different tie breaks bit identity.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static ggml_tensor * top_k_lead(ggml_context * ctx, ggml_tensor * score, ggml_tensor * lead, int64_t n_top, int64_t n_pool) {
    ggml_tensor * args[] = { score, lead };
    ggml_tensor * res = ggml_custom_4d(ctx, GGML_TYPE_I32, n_top, score->ne[1], 1, 1, args, 2, nullptr, GGML_N_TASKS_MAX,
            const_cast<char *>("ggml_internal_top_k_lead"));
    const int32_t p = (int32_t) n_pool;
    memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], &p, sizeof(p));
    return res;
}

int main() {
    ggml_backend_load_all();

    const int64_t n_pool = 1000; // the dense list
    const int64_t n_loc  = 320;  // one sequence's pools, padded
    const int64_t n_top  = 64;
    const int64_t T      = 48;

    ggml_init_params params = { 64u << 20, nullptr, false };
    ggml_context * ctx = ggml_init(params);

    ggml_tensor * dense = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_pool, T);
    ggml_tensor * loc   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_loc, T);
    ggml_tensor * lead  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);

    std::mt19937 rng(42);
    float * dd = (float *) dense->data;
    float * ld = (float *) loc->data;
    int32_t * la = (int32_t *) lead->data;
    for (int64_t t = 0; t < T; ++t) {
        // leads at 0, inside and at the end of the list; few distinct values so most picks are ties, the rectified
        // zero above all; rows with fewer visible pools than n_top pick -inf ones too
        const int64_t a   = t % 3 == 0 ? 0 : t % 3 == 1 ? 1 + rng() % (n_pool - n_loc) : n_pool - n_loc;
        const int64_t vis = t % 4 == 0 ? n_top / 2 : n_loc - 1 - rng() % 40;
        la[t] = (int32_t) a;
        for (int64_t j = 0; j < n_pool; ++j) {
            dd[t*n_pool + j] = -INFINITY;
        }
        for (int64_t w = 0; w < n_loc; ++w) {
            const float v = w < vis ? (float) (rng() % 4) * 0.5f : -INFINITY;
            ld[t*n_loc + w] = v;
            dd[t*n_pool + a + w] = v;
        }
    }

    ggml_tensor * ref = ggml_top_k(ctx, dense, n_top);
    ggml_tensor * got = top_k_lead(ctx, loc, lead, n_top, n_pool);

    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (cpu == nullptr || !ggml_backend_dev_supports_op(cpu, got)) {
        fprintf(stderr, "test-qsa-top-k-lead: FAILED, the CPU backend has no ggml_internal_top_k_lead\n");
        ggml_free(ctx);
        return 1;
    }

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, ref);
    ggml_build_forward_expand(gf, got);
    ggml_graph_compute_with_ctx(ctx, gf, 4);

    int n_fail = 0;
    for (int64_t t = 0; t < T && n_fail < 10; ++t) {
        for (int64_t k = 0; k < n_top; ++k) {
            const int32_t r = ((const int32_t *) ref->data)[t*n_top + k];
            const int32_t want = dd[t*n_pool + r] > -INFINITY ? r : -1;
            const int32_t g = ((const int32_t *) got->data)[t*n_top + k];
            if (g != want) {
                fprintf(stderr, "row %lld pick %lld: %d, the dense top_k gives %d (lead %d)\n", (long long) t,
                        (long long) k, g, want, la[t]);
                ++n_fail;
            }
        }
    }

    ggml_free(ctx);
    if (n_fail) {
        fprintf(stderr, "test-qsa-top-k-lead: FAILED\n");
        return 1;
    }
    printf("test-qsa-top-k-lead: OK\n");
    return 0;
}

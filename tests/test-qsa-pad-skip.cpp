// GGML_HIP_QSA_PAD_SKIP repoints the views between a no-op PAD and the attention at the PAD's source when the CUDA
// backend computes the graph. A reused graph is computed again without a new allocation, so the repoint has to give
// the same pointers on every evaluation.

#include "ggml.h"
#include "../ggml/src/ggml-cuda/qsa-pad-skip.h"

#include <cstdio>
#include <cstring>

int main() {
    ggml_init_params params = {
        /* .mem_size   = */ 1024 * 1024,
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ false,
    };
    ggml_context * ctx = ggml_init(params);

    // q [head_dim, n_head, n_tokens] as qwen4exp pads it, then the view and permute the attention reads
    const int64_t D = 4, H = 2, T = 16;
    ggml_tensor * q    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, H, T);
    ggml_tensor * pad  = ggml_pad(ctx, q, 0, 0, 0, 0);
    ggml_tensor * view = ggml_view_3d(ctx, pad, D, H, T, pad->nb[1], pad->nb[2], 0);
    ggml_tensor * perm = ggml_permute(ctx, view, 0, 2, 1, 3);

    float * qd = (float *) q->data;
    float * pd = (float *) pad->data;
    for (int64_t i = 0; i < ggml_nelements(q); ++i) {
        qd[i] = (float) i;
        pd[i] = -1.0f; // the skipped copy is never written
    }

    int n_fail = 0;
    for (int eval = 0; eval < 3; ++eval) {
        ggml_tensor * chain[2] = { view, perm };
        for (ggml_tensor * t : chain) {
            ggml_cuda_qsa_pad_skip_repoint(t, pad);
        }
        for (ggml_tensor * t : chain) {
            const char * want = (const char *) q->data + t->view_offs;
            if ((const char *) t->data != want) {
                fprintf(stderr, "eval %d: %s data %p, expected %p (q %p, pad %p, offs %zu)\n", eval, ggml_op_desc(t),
                        t->data, (const void *) want, q->data, pad->data, t->view_offs);
                ++n_fail;
                continue;
            }
        }
        if (n_fail) {
            break;
        }
        // the permuted view reads q's rows: perm[d, t, h] = q[d, h, t]
        for (int64_t t = 0; t < T && !n_fail; ++t) {
            for (int64_t h = 0; h < H; ++h) {
                for (int64_t d = 0; d < D; ++d) {
                    const float v = *(const float *) ((const char *) perm->data + d*perm->nb[0] + t*perm->nb[1] + h*perm->nb[2]);
                    if (v != qd[d + h*D + t*D*H]) {
                        fprintf(stderr, "eval %d: perm[%lld, %lld, %lld] = %f\n", eval, (long long) d, (long long) t,
                                (long long) h, v);
                        ++n_fail;
                    }
                }
            }
        }
    }

    ggml_free(ctx);
    if (n_fail) {
        fprintf(stderr, "test-qsa-pad-skip: FAILED\n");
        return 1;
    }
    printf("test-qsa-pad-skip: OK\n");
    return 0;
}

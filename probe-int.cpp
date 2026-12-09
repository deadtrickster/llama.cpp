// Run one MUL_MAT_ID on the ROCm backend and dump dst to a file.
// Run twice - GGML_HIP_STRATA_MOE unset (MMQ reference) then set (the f16 kernel) - and diff.
//
//   g++ -O1 -std=c++17 -I ggml/include probe-int.cpp -L build-hip/lib -lggml -o /tmp/probe-int
//   LD_LIBRARY_PATH=/opt/rocm/core-7.14/lib /tmp/probe-int /tmp/ref.bin
//   GGML_HIP_STRATA_MOE=1 ... /tmp/probe-int /tmp/mine.bin
//
// args: outfile k m n_experts n_tokens n_expert_used type
//   type: 0 = q8_0, 1 = q5_1, 2 = q4_K (default), 3 = q5_K. test-backend-ops only ever dispatches
//   the q4_K and q5_K shapes, so 0 and 1 are how the other two dequant paths get checked.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>

static void xorshift(uint32_t * s, float * out, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        *s ^= *s << 13; *s ^= *s >> 17; *s ^= *s << 5;
        out[i] = ((int32_t) *s % 2000) / 500.0f - 2.0f;
    }
}

int main(int argc, char ** argv) {
    const int64_t k = argc > 2 ? atoll(argv[2]) : 256;
    const int64_t m = argc > 3 ? atoll(argv[3]) : 512;
    const int64_t ne = argc > 4 ? atoll(argv[4]) : 8;
    const int64_t nt = argc > 5 ? atoll(argv[5]) : 5;
    const int64_t nu = argc > 6 ? atoll(argv[6]) : 1;
    const ggml_type atype = argc > 7 && atoi(argv[7]) == 0 ? GGML_TYPE_Q8_0
                        : argc > 7 && atoi(argv[7]) == 1 ? GGML_TYPE_Q5_1
                        : argc > 7 && atoi(argv[7]) == 3 ? GGML_TYPE_Q5_K
                                                          : GGML_TYPE_Q4_K;

    ggml_backend_t dev = ggml_backend_cuda_init(0);
    if (!dev) { fprintf(stderr, "no cuda backend\n"); return 1; }
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(dev);

    ggml_init_params ip{ggml_tensor_overhead()*8 + ggml_graph_overhead(), nullptr, true};
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * a   = ggml_new_tensor_3d(ctx, atype, k, m, ne);
    ggml_tensor * b   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32,  k, 1,  nt);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32,  nu, nt);
    ggml_tensor * dst = ggml_mul_mat_id(ctx, a, b, ids);

    // host-side fill, then upload per tensor
    std::vector<float> wf((size_t) k * m * ne), xf((size_t) k * nt);
    uint32_t s = 12345u;
    xorshift(&s, wf.data(), wf.size());
    xorshift(&s, xf.data(), xf.size());
    std::vector<int32_t> idv((size_t) nu * nt);
    for (int64_t t = 0; t < nt; ++t) {
        for (int64_t u = 0; u < nu; ++u) {
            int32_t e; bool dup;
            do { e = (int32_t) (++s >> 8) % (int32_t) ne; dup = false;
                 for (int64_t v = 0; v < u; ++v) if (idv[t*nu + v] == e) dup = true;
            } while (dup);
            idv[t*nu + u] = e;
        }
    }
    // quantise each expert matrix into a's host buffer
    std::vector<char> hbuf(ggml_nbytes(a) + ggml_nbytes(b) + ggml_nbytes(ids));
    char * abase = hbuf.data();
    std::vector<char> qb(ggml_row_size(atype, k));
    for (int64_t e = 0; e < ne; ++e) {
        ggml_quantize_chunk(atype, &wf[(size_t) e * m * k],
                            abase + (size_t) e * m * qb.size(), 0, m, k, nullptr);
    }
    char * bbase = abase + ggml_nbytes(a);
    memcpy(bbase, xf.data(), ggml_nbytes(b));
    memcpy(bbase + ggml_nbytes(b), idv.data(), ggml_nbytes(ids));

    ggml_backend_buffer_t dbuf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    // per-tensor upload
    char * p = abase;
    ggml_backend_tensor_set(a, p, 0, ggml_nbytes(a)); p += ggml_nbytes(a);
    ggml_backend_tensor_set(b, p, 0, ggml_nbytes(b)); p += ggml_nbytes(b);
    ggml_backend_tensor_set(ids, p, 0, ggml_nbytes(ids));

    ggml_cgraph * gb = ggml_new_graph(ctx);
    ggml_build_forward_expand(gb, dst);
    const ggml_status st = ggml_backend_graph_compute(dev, gb);
    printf("compute status %d, dst ne=[%lld,%lld,%lld,%lld]\n", (int) st,
           (long long) dst->ne[0], (long long) dst->ne[1], (long long) dst->ne[2], (long long) dst->ne[3]);

    std::vector<float> out(ggml_nelements(dst));
    ggml_backend_tensor_get(dst, out.data(), 0, ggml_nbytes(dst));
    FILE * f = fopen(argv[1], "wb");
    fwrite(out.data(), sizeof(float), out.size(), f);
    fclose(f);
    printf("wrote %zu floats to %s\n", out.size(), argv[1]);
    return 0;
}

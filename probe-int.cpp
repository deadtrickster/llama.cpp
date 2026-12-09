// Run one MUL_MAT_ID on the ROCm backend and dump dst to a file.
// Run twice - GGML_HIP_STRATA_MOE unset (MMQ reference) then set (the f16 kernel) - and diff.
//
//   g++ -O1 -std=c++17 -I ggml/include probe-int.cpp -L build-hip/lib -lggml -o /tmp/probe-int
//   LD_LIBRARY_PATH=/opt/rocm/core-7.14/lib /tmp/probe-int /tmp/ref.bin
//   GGML_HIP_STRATA_MOE=1 ... /tmp/probe-int /tmp/mine.bin
//
// args: outfile k m n_experts n_tokens n_expert_used type [cpu]
//   type: 0 = q8_0, 1 = q5_1, 2 = q4_K (default), 3 = q5_K. test-backend-ops only ever dispatches
//   the q4_K and q5_K shapes, so 0 and 1 are how the other two dequant paths get checked.
//   'cpu' as the last arg runs the same graph on the CPU backend. It is NOT an arbiter: ggml's CPU
//   mul_mat_id requantises the activations (q8_K / q8_1) just as MMQ does.
//   'ref' as the last arg computes the exact product on the host and writes that - the arbiter.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>

static void xorshift(uint32_t * s, float * out, size_t n) {
    // Mean ~0. The previous version used a signed %, which for a negative state returns a negative
    // remainder, so every value landed in [-4,-2]: the dot products were mean-dominated (~1e4 with
    // an rms of the same size) and a relative error of 2e-4 looked like a lot of absolute error.
    for (size_t i = 0; i < n; ++i) {
        *s ^= *s << 13; *s ^= *s >> 17; *s ^= *s << 5;
        out[i] = (*s % 2001u) / 1000.0f - 1.0f;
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

    // This fork has no ggml_backend_cpu_init(); the device API is the way in. ref mode needs no
    // backend at all, and taking one would put the run behind whatever the GPU is already doing.
    const bool     ref_mode = argc > 8 && strcmp(argv[8], "ref") == 0;
    ggml_backend_t dev      = NULL;
    ggml_backend_buffer_type_t buft = NULL;
    if (!ref_mode) {
        if (argc > 8 && strcmp(argv[8], "cpu") == 0) {
            ggml_backend_dev_t dcpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            dev = dcpu ? ggml_backend_dev_init(dcpu, nullptr) : NULL;
        } else {
            dev = ggml_backend_cuda_init(0);
        }
        if (!dev) { fprintf(stderr, "no backend\n"); return 1; }
        fprintf(stderr, "backend: %s\n", ggml_backend_name(dev));
        buft = ggml_backend_get_default_buffer_type(dev);
    }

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
    // nu distinct experts per token, so the harness needs at least nu of them. Getting this wrong
    // looks exactly like a hang: the loop below can never satisfy it, and with no output until the
    // end that is what three runs of this looked like (ne=8, nu=10).
    if (nu > ne) { fprintf(stderr, "need n_experts >= n_expert_used (got %lld < %lld)\n", (long long) ne, (long long) nu); return 1; }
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

    // An EXACT reference, on the host, before any GPU work. Neither GPU MMQ nor ggml's CPU
    // mul_mat_id is one: both requantise the activations (q8_1 / q8_K) on the way in, so comparing
    // two of them measures their quantisers rather than their arithmetic - on q5_1 they agreed to
    // 5e-6 because they use the same one. This uses the type traits' own to_float (no requantising)
    // and accumulates in double, so a difference against it is a difference in the kernel. It is
    // host-only so a reference run never queues behind whatever the GPU is doing.
    if (ref_mode) {
        auto clock0 = std::chrono::steady_clock::now();
        auto el = [&clock0]() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - clock0).count(); };
        const ggml_type_traits * tt = ggml_get_type_traits(atype);   // public: ggml.h
        const size_t rstride = ggml_row_size(atype, k);
        std::vector<float> hw((size_t) k * m * ne);
        for (int64_t i = 0; i < m * ne; ++i) {
            tt->to_float(abase + (size_t) i * rstride, &hw[(size_t) i * k], k);
        }
        fprintf(stderr, "ref: dequantised %lld rows at %.1f s\n", (long long) (m*ne), el());
        std::vector<float> ref(ggml_nelements(dst));
        // Expert outer, pairs per expert precomputed, so one expert's rows are the working set and
        // the activation row stays in cache across the m rows. Token outer walks the whole dequantised
        // matrix per (token, slot) pair with a random expert id, which is a DRAM stream per pair.
        std::vector<std::vector<int64_t>> pairs(ne);
        for (int64_t t = 0; t < nt; ++t) {
            for (int64_t u = 0; u < nu; ++u) pairs[idv[t*nu + u]].push_back(t*nu + u);
        }
        for (int64_t e = 0; e < ne; ++e) {
            if (pairs[e].empty()) continue;
            const float * wbase = &hw[(size_t) e * m * k];
            for (int64_t pu : pairs[e]) {
                const float * av = &xf[(size_t) (pu / nu) * k];   // src1 is [k, 1, nt]: one row per token
                for (int64_t i = 0; i < m; ++i) {
                    const float * wv = wbase + (size_t) i * k;
                    double s = 0.0;
                    for (int64_t jj = 0; jj < k; ++jj) s += (double) wv[jj] * (double) av[jj];
                    ref[i + (size_t) m * pu] = (float) s;
                }
            }
            if (e % 16 == 0) fprintf(stderr, "ref: expert %lld of %lld, %zu pairs, %.1f s\n", (long long) e, (long long) ne, pairs[e].size(), el());
        }
        FILE * fr = fopen(argv[1], "wb");
        fwrite(ref.data(), sizeof(float), ref.size(), fr);
        fclose(fr);
        printf("exact ref (host) %zu floats to %s in %.1f s\n", ref.size(), argv[1], el());
        return 0;
    }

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

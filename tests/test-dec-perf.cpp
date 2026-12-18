// Few-row decode shapes with distinct weights per layer, so the weights stream from memory as in the model
// (test-backend-ops perf re-reads one weight set from cache). Usage: test-dec-perf <pattern> <rows> [layers]
// patterns: hcd (qwen4exp hyper-connection read), hcdp (with the HC_POST in front), shexp (q8_0 shared expert
// gate/up/swiglu/down), mm:<N>x<K> (q8_0 matmul), mmf:<N>x<K> (f32 matmul)
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static ggml_tensor * hc_read(ggml_context * ctx, ggml_cgraph * gf, ggml_tensor * res, int64_t n_embd, int64_t nt, bool with_post) {
    const int64_t hc = 4;
    if (with_post) {
        ggml_tensor * x    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, nt);
        ggml_tensor * post = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hc, nt);
        res = ggml_dsv4_hc_post(ctx, x, res, ggml_scale(ctx, ggml_sigmoid(ctx, post), 2.0f), nullptr);
    }
    ggml_tensor * w_norm = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, hc);
    ggml_tensor * w_inj  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd*hc, hc);
    ggml_tensor * w_down = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, n_embd*hc, 320);
    ggml_tensor * w_up   = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 320, n_embd*hc);
    ggml_tensor * xn = ggml_mul(ctx, ggml_rms_norm(ctx, res, 1e-6f), w_norm);
    xn = ggml_reshape_2d(ctx, xn, n_embd*hc, nt);
    ggml_tensor * inj = ggml_scale(ctx, ggml_mul_mat(ctx, w_inj, xn), 0.25f);
    ggml_tensor * lo = ggml_silu(ctx, ggml_scale(ctx, ggml_mul_mat(ctx, w_down, xn), 0.25f));
    ggml_tensor * gate = ggml_mul_mat(ctx, w_up, lo);
    ggml_tensor * mixed = ggml_dsv4_hc_pre_gated(ctx, ggml_reshape_3d(ctx, xn, n_embd, hc, nt),
            ggml_reshape_3d(ctx, gate, n_embd, hc, nt), 0.25f);
    ggml_build_forward_expand(gf, inj);
    return mixed;
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <pattern> <rows> [layers]\n", argv[0]);
        return 1;
    }
    const std::string pat = argv[1];
    const int64_t nt = atoi(argv[2]);
    const int L = argc > 3 ? atoi(argv[3]) : 48;
    const int64_t n_embd = 2560;

    ggml_backend_load_all();
    ggml_backend_t backend = ggml_backend_init_by_name(getenv("DP_DEV") ? getenv("DP_DEV") : "ROCm0", nullptr);
    if (!backend) {
        fprintf(stderr, "no GPU backend\n");
        return 1;
    }

    ggml_init_params ip = { ggml_tensor_overhead()*64*L + ggml_graph_overhead_custom(16384, false), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 16384, false);

    for (int l = 0; l < L; ++l) {
        ggml_tensor * out = nullptr;
        if (pat == "hcd" || pat == "hcdp") {
            ggml_tensor * res = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, 4, nt);
            out = hc_read(ctx, gf, res, n_embd, nt, pat == "hcdp");
        } else if (pat == "shexp") {
            ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, nt);
            ggml_tensor * wg = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, n_embd, 640);
            ggml_tensor * wu = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, n_embd, 640);
            ggml_tensor * wd = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 640, n_embd);
            ggml_tensor * h = ggml_swiglu_split(ctx, ggml_mul_mat(ctx, wg, x), ggml_mul_mat(ctx, wu, x));
            out = ggml_mul_mat(ctx, wd, h);
        } else if (pat.rfind("mm", 0) == 0 && pat.find(':') != std::string::npos) {
            // mm:NxK q8_0, mmf:NxK f32, mmh:NxK f16, mmb:NxK bf16
            const char c = pat[2];
            const ggml_type wt = c == 'f' ? GGML_TYPE_F32 : c == 'h' ? GGML_TYPE_F16 : c == 'b' ? GGML_TYPE_BF16 : GGML_TYPE_Q8_0;
            long n = 0, k = 0;
            sscanf(pat.c_str() + pat.find(':') + 1, "%ldx%ld", &n, &k);
            ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, nt);
            ggml_tensor * w = ggml_new_tensor_2d(ctx, wt, k, n);
            out = ggml_mul_mat(ctx, w, x);
        } else {
            fprintf(stderr, "unknown pattern\n");
            return 1;
        }
        ggml_build_forward_expand(gf, out);
    }

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    // small positive values everywhere: q8_0 blocks get d = half(0x0404) and qs = 4
    {
        std::vector<uint8_t> fill(64 << 20, 0x04);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
            if (t->buffer == nullptr || t->view_src != nullptr) {
                continue;
            }
            const size_t n = ggml_nbytes(t);
            if (t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_BF16) {
                std::vector<uint16_t> v(n/2, t->type == GGML_TYPE_F16 ? 0x2000 : 0x3c00);
                ggml_backend_tensor_set(t, v.data(), 0, n);
            } else if (t->type == GGML_TYPE_F32) {
                std::vector<float> v(n/4);
                for (size_t i = 0; i < v.size(); ++i) {
                    v[i] = 0.01f * (float) ((i*7919) % 13) - 0.06f;
                }
                ggml_backend_tensor_set(t, v.data(), 0, n);
            } else {
                for (size_t o = 0; o < n; o += fill.size()) {
                    ggml_backend_tensor_set(t, fill.data(), o, std::min(fill.size(), n - o));
                }
            }
        }
    }
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    ggml_gallocr_alloc_graph(ga, gf);

    for (int i = 0; i < 3; ++i) {
        ggml_backend_graph_compute(backend, gf);
    }
    const int iters = 20;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        ggml_backend_graph_compute(backend, gf);
    }
    auto t1 = std::chrono::steady_clock::now();
    const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters / L;
    printf("%s rows %lld layers %d: %.1f us per layer\n", pat.c_str(), (long long) nt, L, us);

    ggml_gallocr_free(ga);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);
    return 0;
}

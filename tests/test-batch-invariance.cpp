// Batch invariance: one row of an op must come out bit-identical however the work around it is batched.
//   mm:   column pos of MUL_MAT(W, X) for X of N columns, against N = 1
//   mmid: token N-1 of MUL_MAT_ID routed to fixed experts, against N = 1
//   norm: row pos of RMS_NORM over N rows, against N = 1
//   fa:   one query of FLASH_ATTN_EXT among N queries, and over n_kv cells of which only the first L are visible,
//         against N = 1 and n_kv = L
// GGML_BATCH_INVARIANT=1 selects the invariant kernels. Exit 1 on a mismatch, 77 without the backend.
// --bench prints us per graph at the mm and fa shapes instead; --bench-m M sets the weight rows (default 4096).

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

static ggml_backend_t g_backend = nullptr;

using build_fn = std::function<ggml_tensor *(ggml_context *)>;
using fill_fn  = std::function<void(ggml_context *)>;

// builds one output tensor, fills the inputs, computes, returns the output as floats
static std::vector<float> run(const build_fn & build, const fill_fn & fill) {
    ggml_init_params ip = { 64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_tensor * out = build(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, g_backend);
    fill(ctx);
    if (ggml_backend_graph_compute(g_backend, gf) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "compute failed\n");
        exit(1);
    }
    GGML_ASSERT(out->type == GGML_TYPE_F32);
    std::vector<float> res(ggml_nelements(out));
    ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return res;
}

static std::vector<float> rnd(size_t n, uint32_t seed, float scale) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(-scale, scale);
    std::vector<float> v(n);
    for (float & x : v) {
        x = d(rng);
    }
    return v;
}

// writes floats into t, converting to its type; rows of t->ne[0]
static void set_from_f32(ggml_tensor * t, const std::vector<float> & v) {
    GGML_ASSERT((int64_t) v.size() == ggml_nelements(t));
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
        return;
    }
    std::vector<uint8_t> q(ggml_nbytes(t));
    if (ggml_is_quantized(t->type)) {
        ggml_quantize_chunk(t->type, v.data(), q.data(), 0, ggml_nrows(t), t->ne[0], nullptr);
    } else {
        ggml_get_type_traits(t->type)->from_float_ref(v.data(), q.data(), (int64_t) v.size());
    }
    ggml_backend_tensor_set(t, q.data(), 0, q.size());
}

struct cmp_result {
    int    mismatch = 0;
    double maxdiff  = 0.0;
};

static cmp_result cmp(const float * a, const float * b, int n) {
    cmp_result r;
    for (int i = 0; i < n; ++i) {
        if (memcmp(&a[i], &b[i], sizeof(float)) != 0) {
            r.mismatch++;
            r.maxdiff = std::max(r.maxdiff, (double) std::fabs(a[i] - b[i]));
        }
    }
    return r;
}

static int g_fail = 0;

static void report(const char * name, const std::string & shape, const std::string & arm, const cmp_result & r, int n) {
    printf("%-5s %-28s %-22s %s mismatch %5d/%-5d maxdiff %.3g\n", name, shape.c_str(), arm.c_str(),
           r.mismatch ? "FAIL" : "ok  ", r.mismatch, n, r.maxdiff);
    g_fail += r.mismatch != 0;
}

static bool supported(const build_fn & build) {
    ggml_init_params ip = { 64*ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * out = build(ctx);
    const bool ok = ggml_backend_supports_op(g_backend, out);
    ggml_free(ctx);
    return ok;
}

static const int batch_sizes[] = { 1, 2, 3, 4, 8, 9, 16, 17, 24, 25, 32, 64, 128, 256, 512, 1024, 2048 };

// column N-1 of W*X: the last row of a ubatch, where a decode token or a prefill tail lands
static void test_mm(ggml_type type, int K, int M) {
    const std::vector<float> w = rnd((size_t) K*M, 1, 0.05f);
    const std::vector<float> x = rnd(K, 2, 1.0f);
    std::vector<float> ref;
    const std::string shape = std::string(ggml_type_name(type)) + " K=" + std::to_string(K) + " M=" + std::to_string(M);
    for (int N : batch_sizes) {
        const int pos = N - 1;
        build_fn build = [&](ggml_context * ctx) {
            ggml_tensor * W = ggml_new_tensor_2d(ctx, type, K, M);
            ggml_set_name(W, "w");
            ggml_tensor * X = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
            ggml_set_name(X, "x");
            return ggml_mul_mat(ctx, W, X);
        };
        if (!supported(build)) {
            printf("mm    %-28s unsupported\n", shape.c_str());
            return;
        }
        std::vector<float> out = run(build, [&](ggml_context * ctx) {
            set_from_f32(ggml_get_tensor(ctx, "w"), w);
            std::vector<float> xs = rnd((size_t) K*N, 100 + N, 1.0f);
            memcpy(xs.data() + (size_t) pos*K, x.data(), K*sizeof(float));
            set_from_f32(ggml_get_tensor(ctx, "x"), xs);
        });
        const float * col = out.data() + (size_t) pos*M;
        if (N == 1) {
            ref.assign(col, col + M);
            continue;
        }
        report("mm", shape, "N=" + std::to_string(N), cmp(col, ref.data(), M), M);
    }
}

// MUL_MAT_ID: token N-1 is routed to the same experts every time; the other tokens spread over all experts, so the
// tokens per expert grow with N
static void test_mmid(ggml_type type, int K, int M, int E, int n_used) {
    const std::vector<float> w = rnd((size_t) K*M*E, 6, 0.05f);
    const std::vector<float> x = rnd(K, 7, 1.0f);
    std::vector<float> ref;
    const std::string shape = std::string(ggml_type_name(type)) + " K=" + std::to_string(K) + " M=" + std::to_string(M) +
        " E=" + std::to_string(E) + "/" + std::to_string(n_used);
    for (int N : batch_sizes) {
        const int pos = N - 1;
        build_fn build = [&](ggml_context * ctx) {
            ggml_tensor * W = ggml_new_tensor_3d(ctx, type, K, M, E);
            ggml_set_name(W, "w");
            ggml_tensor * X = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, N);
            ggml_set_name(X, "x");
            ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, N);
            ggml_set_name(ids, "ids");
            return ggml_mul_mat_id(ctx, W, X, ids);
        };
        if (!supported(build)) {
            printf("mmid  %-28s unsupported\n", shape.c_str());
            return;
        }
        std::vector<float> out = run(build, [&](ggml_context * ctx) {
            set_from_f32(ggml_get_tensor(ctx, "w"), w);
            std::vector<float> xs = rnd((size_t) K*N, 500 + N, 1.0f);
            memcpy(xs.data() + (size_t) pos*K, x.data(), K*sizeof(float));
            set_from_f32(ggml_get_tensor(ctx, "x"), xs);
            std::mt19937 rng(600 + N);
            std::vector<int32_t> ids((size_t) n_used*N);
            for (int t = 0; t < N; ++t) {
                // distinct experts per token: a random rotation of a fixed stride
                const int base = t == pos ? 0 : (int) (rng() % E);
                for (int u = 0; u < n_used; ++u) {
                    ids[(size_t) t*n_used + u] = (base + u*(E/n_used) + (t == pos ? u : 0)) % E;
                }
            }
            ggml_backend_tensor_set(ggml_get_tensor(ctx, "ids"), ids.data(), 0, ids.size()*sizeof(int32_t));
        });
        // dst: [M, n_used, N]
        const float * col = out.data() + (size_t) pos*M*n_used;
        if (N == 1) {
            ref.assign(col, col + (size_t) M*n_used);
            continue;
        }
        report("mmid", shape, "N=" + std::to_string(N), cmp(col, ref.data(), M*n_used), M*n_used);
    }
}

static void test_norm(int K) {
    const std::vector<float> x = rnd(K, 3, 1.0f);
    std::vector<float> ref;
    const std::string shape = "K=" + std::to_string(K);
    for (int N : batch_sizes) {
        const int pos = N - 1;
        std::vector<float> out = run([&](ggml_context * ctx) {
            ggml_tensor * X = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
            ggml_set_name(X, "x");
            return ggml_rms_norm(ctx, X, 1e-6f);
        }, [&](ggml_context * ctx) {
            std::vector<float> xs = rnd((size_t) K*N, 200 + N, 1.0f);
            memcpy(xs.data() + (size_t) pos*K, x.data(), K*sizeof(float));
            set_from_f32(ggml_get_tensor(ctx, "x"), xs);
        });
        const float * row = out.data() + (size_t) pos*K;
        if (N == 1) {
            ref.assign(row, row + K);
            continue;
        }
        report("norm", shape, "N=" + std::to_string(N), cmp(row, ref.data(), K), K);
    }
}

// Query N-1 sees KV cells [0, L); the cache holds n_kv >= L cells, the rest masked. The other queries see a causal
// prefix of their own. K/V of the first L cells are the same in every run.
static std::vector<float> run_fa(int D, int H, int Hkv, int N, int n_kv, int L) {
    const std::vector<float> kv_vis = rnd((size_t) D*L*Hkv, 4, 1.0f);
    const std::vector<float> q_tgt  = rnd((size_t) D*H, 5, 1.0f);
    std::vector<float> out = run([&](ggml_context * ctx) {
        ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, N, H);
        ggml_set_name(q, "q");
        ggml_tensor * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, n_kv, Hkv);
        ggml_set_name(k, "k");
        ggml_tensor * v = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, n_kv, Hkv);
        ggml_set_name(v, "v");
        ggml_tensor * m = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv, N);
        ggml_set_name(m, "m");
        ggml_tensor * r = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f/sqrtf((float) D), 0.0f, 0.0f);
        return r;
    }, [&](ggml_context * ctx) {
        // q: [D, N, H]; the target query is column N-1 of every head
        std::vector<float> q = rnd((size_t) D*N*H, 300 + N, 1.0f);
        for (int h = 0; h < H; ++h) {
            memcpy(q.data() + ((size_t) h*N + N - 1)*D, q_tgt.data() + (size_t) h*D, D*sizeof(float));
        }
        set_from_f32(ggml_get_tensor(ctx, "q"), q);
        for (const char * name : { "k", "v" }) {
            std::vector<float> c = rnd((size_t) D*n_kv*Hkv, 400 + n_kv + (name[0] == 'v'), 1.0f);
            for (int h = 0; h < Hkv; ++h) {
                memcpy(c.data() + (size_t) h*n_kv*D, kv_vis.data() + (size_t) h*L*D, (size_t) L*D*sizeof(float));
            }
            if (name[0] == 'v') {
                for (size_t i = 0; i < (size_t) L*D; ++i) {
                    // V differs from K in the visible cells, same for every run
                    for (int h = 0; h < Hkv; ++h) {
                        c[(size_t) h*n_kv*D + i] = -c[(size_t) h*n_kv*D + i]*0.5f;
                    }
                }
            }
            set_from_f32(ggml_get_tensor(ctx, name), c);
        }
        std::vector<ggml_fp16_t> m((size_t) n_kv*N);
        for (int j = 0; j < N; ++j) {
            const int vis = j == N - 1 ? L : std::max(1, L - (N - 1 - j));
            for (int i = 0; i < n_kv; ++i) {
                m[(size_t) j*n_kv + i] = ggml_fp32_to_fp16(i < vis ? 0.0f : -INFINITY);
            }
        }
        ggml_backend_tensor_set(ggml_get_tensor(ctx, "m"), m.data(), 0, m.size()*sizeof(ggml_fp16_t));
    });
    // res: [D, H, N]
    return std::vector<float>(out.begin() + (size_t) (N - 1)*D*H, out.begin() + (size_t) N*D*H);
}

static void test_fa(int D, int H, int Hkv, int L) {
    // the cache view is padded to 256 cells, as llama.cpp does and as the GQA kernels require
    const int n_kv0 = GGML_PAD(L, 256);
    const std::string shape = "D=" + std::to_string(D) + " H=" + std::to_string(H) + "/" + std::to_string(Hkv) +
        " L=" + std::to_string(L);
    {
        build_fn build = [&](ggml_context * ctx) {
            ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, 1, H);
            ggml_tensor * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, n_kv0, Hkv);
            ggml_tensor * v = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, n_kv0, Hkv);
            ggml_tensor * m = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv0, 1);
            return ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f, 0.0f, 0.0f);
        };
        if (!supported(build)) {
            printf("fa    %-28s unsupported\n", shape.c_str());
            return;
        }
    }
    const int n = D*H;
    const std::vector<float> ref = run_fa(D, H, Hkv, 1, n_kv0, L);
    for (int N : { 2, 4, 8, 16, 32, 64, 128, 512 }) {
        const std::vector<float> o = run_fa(D, H, Hkv, N, n_kv0, L);
        report("fa", shape, "N=" + std::to_string(N), cmp(o.data(), ref.data(), n), n);
    }
    for (int N : { 1, 64 }) {
        const std::vector<float> base = N == 1 ? ref : run_fa(D, H, Hkv, N, n_kv0, L);
        for (int extra : { 256, 1024, 4096, 16384 }) {
            const std::vector<float> o = run_fa(D, H, Hkv, N, n_kv0 + extra, L);
            report("fa", shape, "N=" + std::to_string(N) + " n_kv=" + std::to_string(n_kv0 + extra), cmp(o.data(), base.data(), n), n);
        }
    }
}

static void bench_mm(ggml_type type, int K, int M) {
    for (int N : { 1, 8, 32, 128, 512, 2048 }) {
        ggml_init_params ip = { 16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_tensor * W = ggml_new_tensor_2d(ctx, type, K, M);
        ggml_tensor * X = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
        ggml_tensor * out = ggml_mul_mat(ctx, W, X);
        if (!ggml_backend_supports_op(g_backend, out)) {
            ggml_free(ctx);
            return;
        }
        ggml_build_forward_expand(gf, out);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, g_backend);
        set_from_f32(W, rnd((size_t) K*M, 1, 0.05f));
        set_from_f32(X, rnd((size_t) K*N, 2, 1.0f));
        for (int i = 0; i < 5; ++i) {
            ggml_backend_graph_compute(g_backend, gf);
        }
        const int iters = N >= 512 ? 50 : 200;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
            ggml_backend_graph_compute(g_backend, gf);
        }
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
        printf("bench mm %-6s K=%d M=%d N=%-5d %9.1f us  %8.1f tok/s-equiv\n", ggml_type_name(type), K, M, N, us, N*1e6/us);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
}

// FA at decode and prefill shapes: N queries over n_kv cells, all visible
static void bench_fa(int D, int H, int Hkv) {
    for (int n_kv : { 4096, 32768 }) {
        for (int N : { 1, 4, 64, 512 }) {
            ggml_init_params ip = { 16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, N, H);
            ggml_tensor * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, n_kv, Hkv);
            ggml_tensor * v = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, n_kv, Hkv);
            ggml_tensor * m = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv, N);
            ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f/sqrtf((float) D), 0.0f, 0.0f);
            if (!ggml_backend_supports_op(g_backend, out)) {
                ggml_free(ctx);
                return;
            }
            ggml_build_forward_expand(gf, out);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, g_backend);
            set_from_f32(q, rnd((size_t) D*N*H, 1, 1.0f));
            set_from_f32(k, rnd((size_t) D*n_kv*Hkv, 2, 1.0f));
            set_from_f32(v, rnd((size_t) D*n_kv*Hkv, 3, 1.0f));
            std::vector<ggml_fp16_t> mv((size_t) n_kv*N, ggml_fp32_to_fp16(0.0f));
            ggml_backend_tensor_set(m, mv.data(), 0, mv.size()*sizeof(ggml_fp16_t));
            for (int i = 0; i < 3; ++i) {
                ggml_backend_graph_compute(g_backend, gf);
            }
            const int iters = 20;
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) {
                ggml_backend_graph_compute(g_backend, gf);
            }
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
            printf("bench fa D=%d H=%d/%d n_kv=%-6d N=%-4d %10.1f us  %8.1f tok/s-equiv\n", D, H, Hkv, n_kv, N, us, N*1e6/us);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }
    }
}

int main(int argc, char ** argv) {
    std::string dev_name;
    bool bench = false;
    std::string only;
    int bench_m = 4096;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--bench")) {
            bench = true;
        } else if (!strcmp(argv[i], "--bench-m") && i + 1 < argc) {
            bench_m = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--only") && i + 1 < argc) {
            only = argv[++i];
        } else {
            dev_name = argv[i];
        }
    }
    ggml_backend_load_all();
    ggml_backend_dev_t dev = dev_name.empty() ? ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU)
                                              : ggml_backend_dev_by_name(dev_name.c_str());
    if (!dev && dev_name.empty()) {
        dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    }
    if (!dev) {
        fprintf(stderr, "no device %s\n", dev_name.c_str());
        return 77;
    }
    g_backend = ggml_backend_dev_init(dev, nullptr);
    const char * bi = getenv("GGML_BATCH_INVARIANT");
    printf("device %s, GGML_BATCH_INVARIANT=%s\n", ggml_backend_dev_name(dev), bi ? bi : "(unset)");

    // DeepSeek V4.1 Flash: hidden 4096, attention output and shared expert shapes; the expert weights are Q2_K/IQ2/Q8_0
    const ggml_type mm_types[] = { GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q2_K, GGML_TYPE_Q6_K, GGML_TYPE_BF16, GGML_TYPE_F16 };
    if (bench) {
        if (only.empty() || only == "mm") {
            for (ggml_type t : mm_types) {
                bench_mm(t, 4096, bench_m);
            }
        }
        if (only.empty() || only == "fa") {
            bench_fa(128, 8, 2);
            bench_fa(512, 64, 1);
        }
        ggml_backend_free(g_backend);
        return 0;
    }
    if (only.empty() || only == "norm") {
        test_norm(4096);
    }
    if (only.empty() || only == "mm") {
        for (ggml_type t : mm_types) {
            test_mm(t, 4096, 2048);
        }
    }
    if (only.empty() || only == "mmid") {
        for (ggml_type t : { GGML_TYPE_Q2_K, GGML_TYPE_Q8_0 }) {
            test_mmid(t, 4096, 1024, 32, 4);
        }
    }
    if (only.empty() || only == "fa") {
        test_fa(128, 8, 2, 1000);
        test_fa(512, 64, 1, 1000);
        // visible range over several fixed K/V chunks
        test_fa(128, 8, 2, 3000);
        test_fa(512, 64, 1, 3000);
    }
    printf("%s: %d failing checks\n", g_fail ? "FAIL" : "PASS", g_fail);
    ggml_backend_free(g_backend);
    return g_fail ? 1 : 0;
}

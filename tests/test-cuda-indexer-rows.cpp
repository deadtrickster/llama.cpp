// [indexer-rows] GGML_CUDA_INDEXER_ROWS=1 must give the same bytes as the default prompt indexer kernel, at the
// DeepSeek V4.1 shapes (32 heads x 128, 256-row chunks, f16 and q8_0 keys). Prints both kernels' times. Skips without a GPU.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

struct shape {
    int64_t   nh, kv, nb, ns, nm;
    ggml_type type_k;
    bool      ids; // keys picked through a GET_ROWS of a larger table
};

static void fill_f32(std::vector<float> & v, std::mt19937 & rng, float lo, float hi) {
    std::uniform_real_distribution<float> d(lo, hi);
    for (auto & x : v) {
        x = d(rng);
    }
}

static bool run(ggml_backend_t be, const shape & s, int reps) {
    const int64_t d = 128;

    ggml_init_params ip = { 16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);

    const int64_t n_tab = s.ids ? s.kv + 77 : 0;
    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, s.nh, s.nb, s.ns);
    ggml_tensor * k = s.ids ? ggml_new_tensor_2d(ctx, s.type_k, d, n_tab) : ggml_new_tensor_4d(ctx, s.type_k, d, 1, s.kv, s.ns);
    ggml_tensor * w = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, s.nh, s.nb, 1, s.ns);
    ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, s.kv, s.nb, 1, s.nm);
    ggml_tensor * id = s.ids ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32, s.kv) : nullptr;

    ggml_tensor * kk = s.ids ? ggml_reshape_4d(ctx, ggml_get_rows(ctx, k, id), d, 1, s.kv, 1) : k;
    ggml_tensor * out = ggml_lightning_indexer(ctx, q, kk, w, m);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    if (!buf) {
        fprintf(stderr, "alloc failed\n");
        ggml_free(ctx);
        return false;
    }

    std::mt19937 rng(1234 + (int) s.kv + (int) s.nb);
    {
        std::vector<float> v(ggml_nelements(q));
        fill_f32(v, rng, -1.0f, 1.0f);
        ggml_backend_tensor_set(q, v.data(), 0, ggml_nbytes(q));
    }
    {
        std::vector<float> v(ggml_nelements(k));
        fill_f32(v, rng, -1.0f, 1.0f);
        std::vector<uint8_t> raw(ggml_nbytes(k));
        if (k->type == GGML_TYPE_F16) {
            ggml_fp32_to_fp16_row(v.data(), (ggml_fp16_t *) raw.data(), ggml_nelements(k));
        } else {
            ggml_quantize_chunk(k->type, v.data(), raw.data(), 0, ggml_nrows(k), d, nullptr);
        }
        ggml_backend_tensor_set(k, raw.data(), 0, raw.size());
    }
    {
        std::vector<float> v(ggml_nelements(w));
        fill_f32(v, rng, -1.0f, 1.0f);
        ggml_backend_tensor_set(w, v.data(), 0, ggml_nbytes(w));
    }
    {
        // causal-like: row r sees the first kv - nb + r + 1 keys
        std::vector<ggml_fp16_t> v(ggml_nelements(m));
        for (int64_t i3 = 0; i3 < s.nm; ++i3) {
            for (int64_t r = 0; r < s.nb; ++r) {
                for (int64_t c = 0; c < s.kv; ++c) {
                    v[(i3*s.nb + r)*s.kv + c] = ggml_fp32_to_fp16(c <= s.kv - s.nb + r ? 0.0f : -INFINITY);
                }
            }
        }
        ggml_backend_tensor_set(m, v.data(), 0, ggml_nbytes(m));
    }
    if (id) {
        std::vector<int32_t> v(s.kv);
        std::uniform_int_distribution<int32_t> di(0, (int32_t) n_tab - 1);
        for (auto & x : v) {
            x = di(rng);
        }
        ggml_backend_tensor_set(id, v.data(), 0, ggml_nbytes(id));
    }

    // arm 0 the default kernel, arms 1 and 2 the GGML_CUDA_INDEXER_ROWS forms
    std::vector<uint8_t> res[3];
    double ms[3] = {};
    for (int arm = 0; arm < 3; ++arm) {
        if (arm) {
            setenv("GGML_CUDA_INDEXER_ROWS", arm == 1 ? "1" : "2", 1);
        } else {
            unsetenv("GGML_CUDA_INDEXER_ROWS");
        }
        res[arm].resize(ggml_nbytes(out));
        ggml_backend_graph_compute(be, gf); // warmup
        ggml_backend_tensor_get(out, res[arm].data(), 0, ggml_nbytes(out));
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) {
            ggml_backend_graph_compute(be, gf);
        }
        ggml_backend_synchronize(be);
        ms[arm] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
    }
    unsetenv("GGML_CUDA_INDEXER_ROWS");

    size_t n_diff[3] = {};
    for (int arm = 1; arm < 3; ++arm) {
        for (size_t i = 0; i < res[0].size(); i += sizeof(float)) {
            n_diff[arm] += memcmp(&res[0][i], &res[arm][i], sizeof(float)) != 0;
        }
    }
    const double flop = 2.0*d*s.nh*s.kv*s.nb*s.ns;
    printf("nh %2lld kv %6lld rows %4lld str %lld m3 %lld %-4s%s: %s %s | default %8.3f ms %5.1f TFLOPS | rows=1 %8.3f ms x%.2f | rows=2 %8.3f ms x%.2f\n",
        (long long) s.nh, (long long) s.kv, (long long) s.nb, (long long) s.ns, (long long) s.nm, ggml_type_name(s.type_k),
        s.ids ? " ids" : "", n_diff[1] ? "DIFFERENT" : "SAME", n_diff[2] ? "DIFFERENT" : "SAME",
        ms[0], flop/ms[0]*1e-9, ms[1], ms[0]/ms[1], ms[2], ms[0]/ms[2]);
    if (n_diff[1] || n_diff[2]) {
        printf("  differing floats: rows=1 %zu, rows=2 %zu of %zu\n", n_diff[1], n_diff[2], res[0].size()/sizeof(float));
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return n_diff[1] == 0 && n_diff[2] == 0;
}

int main(int argc, char ** argv) {
    setenv("GGML_CUDA_DISABLE_GRAPHS", "1", 1); // a captured graph would replay the first arm's kernel
    setenv("GGML_CUDA_INDEXER_ROWS_MIN", "2", 1); // the tail shapes have few rows

    ggml_backend_dev_t dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU && strstr(ggml_backend_dev_name(d), "CUDA")) {
            dev = d;
            break;
        }
    }
    if (!dev) {
        printf("no CUDA device, skipped\n");
        return 0;
    }
    ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
    const bool perf = argc > 1 && strcmp(argv[1], "perf") == 0;
    const int  reps = perf ? 20 : 1;

    std::vector<shape> shapes = {
        // tails: rows not a multiple of 8, keys not a multiple of 32, streams with one mask
        { 32,    1000,  33, 1, 1, GGML_TYPE_F16,  false },
        { 32,      65,   7, 2, 1, GGML_TYPE_F16,  false },
        { 32,    4097, 129, 2, 2, GGML_TYPE_Q8_0, false },
        { 16,    2049,  64, 1, 1, GGML_TYPE_F16,  false },
        { 32,    3000,  40, 1, 1, GGML_TYPE_F16,  true  },
        { 32,    3000,  40, 1, 1, GGML_TYPE_Q4_0, false },
        // DeepSeek V4.1 prompt chunks (LLAMA_DSV4_ATTN_CHUNK=256) at 8k, 32k, 64k and 128k compressed keys
        { 32,    8192, 256, 1, 1, GGML_TYPE_F16,  false },
        { 32,   32768, 256, 1, 1, GGML_TYPE_F16,  false },
        { 32,   65536, 256, 1, 1, GGML_TYPE_F16,  false },
        { 32,  131072, 256, 1, 1, GGML_TYPE_F16,  false },
        { 32,   65536, 256, 1, 1, GGML_TYPE_Q8_0, false },
        // a whole 2048-row ubatch without chunking
        { 32,   32768, 2048, 1, 1, GGML_TYPE_F16, false },
    };

    bool ok = true;
    for (const auto & s : shapes) {
        ok = run(be, s, reps) && ok;
    }
    ggml_backend_free(be);
    printf("%s\n", ok ? "OK" : "FAILED");
    return ok ? 0 : 1;
}

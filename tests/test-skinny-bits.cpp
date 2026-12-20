// [skinny] bit checks on the first GPU, at darwin's shapes, with fixed-seed random data.
//   route: the router MUL_MAT -> softmax -> top-k -> normalized weights chain of build_moe_ffn; one line per width
//          with a hash of the ids and the weights. GGML_HIP_ROUTE_FUSED=1 must print the same lines as its unfused
//          twin (GGML_HIP_SKINNY_FLOAT=1 GGML_HIP_SKINNY_FLOAT_MIN=1), see scripts/strix-kernels/morning.sh.
//   width: a MUL_MAT at every width against the widest: column j must be bit-equal whatever the width (exit 1 if
//          not), from width argv[2] (default 9) up. Holds for the skinny kernels; the stock paths change with the
//          width and fail it.
// Exits 77 without a GPU.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static uint64_t fnv1a(const void * p, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t * b = (const uint8_t *) p;
    for (size_t i = 0; i < n; ++i) {
        h = (h ^ b[i]) * 1099511628211ull;
    }
    return h;
}

struct runner {
    ggml_backend_t backend = nullptr;

    // builds with f, sets the named inputs from fill, computes, returns the named outputs' bytes
    template <typename B, typename F>
    std::vector<std::vector<uint8_t>> run(B build, F fill, const std::vector<std::string> & outs) {
        ggml_init_params ip = { 64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        build(ctx, gf);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        fill(ctx);
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "compute failed\n");
            exit(1);
        }
        std::vector<std::vector<uint8_t>> res;
        for (const auto & n : outs) {
            ggml_tensor * t = ggml_get_tensor(ctx, n.c_str());
            std::vector<uint8_t> v(ggml_nbytes(t));
            ggml_backend_tensor_get(t, v.data(), 0, v.size());
            res.push_back(std::move(v));
        }
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return res;
    }
};

static void set_f32(ggml_tensor * t, uint32_t seed, float scale) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(-scale, scale);
    std::vector<float> v(ggml_nelements(t));
    for (float & x : v) {
        x = d(rng);
    }
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
        return;
    }
    std::vector<uint8_t> q(ggml_nbytes(t));
    if (ggml_is_quantized(t->type)) {
        ggml_quantize_chunk(t->type, v.data(), q.data(), 0, t->ne[1], t->ne[0], nullptr);
    } else {
        ggml_get_type_traits(t->type)->from_float_ref(v.data(), q.data(), (int64_t) v.size());
    }
    ggml_backend_tensor_set(t, q.data(), 0, q.size());
}

static const int widths[] = { 1, 2, 3, 4, 5, 8, 9, 12, 16, 17, 20, 24, 32 };

static void route(runner & r, ggml_type tw, int64_t n_embd, int64_t n_expert, int64_t k) {
    for (int nt : widths) {
        auto out = r.run([&](ggml_context * ctx, ggml_cgraph * gf) {
            ggml_tensor * w = ggml_new_tensor_2d(ctx, tw, n_embd, n_expert);
            ggml_set_name(w, "w");
            ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, nt);
            ggml_set_name(x, "x");
            ggml_tensor * probs = ggml_soft_max(ctx, ggml_mul_mat(ctx, w, x));
            ggml_tensor * ids = ggml_argsort_top_k(ctx, probs, k);
            ggml_set_name(ids, "ids");
            ggml_tensor * wt = ggml_reshape_2d(ctx, ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, n_expert, nt), ids), k, nt);
            ggml_tensor * sum = ggml_clamp(ctx, ggml_sum_rows(ctx, wt), 6.103515625e-5, INFINITY);
            wt = ggml_div(ctx, wt, sum);
            ggml_set_name(wt, "weights");
            ggml_build_forward_expand(gf, wt);
        }, [&](ggml_context * ctx) {
            set_f32(ggml_get_tensor(ctx, "w"), 1, 0.05f);
            set_f32(ggml_get_tensor(ctx, "x"), 2, 1.0f);
        }, { "ids", "weights" });
        // ids is a view of the argsort rows: hash the k selected of each row
        uint64_t h = 1469598103934665603ull;
        const int32_t * ids = (const int32_t *) out[0].data();
        for (int t = 0; t < nt; ++t) {
            h = fnv1a(ids + (size_t) t*n_expert, k*sizeof(int32_t), h);
        }
        h = fnv1a(out[1].data(), out[1].size(), h);
        printf("route %s n%" PRId64 " k%" PRId64 " cols %d %016llx\n", ggml_type_name(tw), n_expert, k, nt, (unsigned long long) h);
    }
}

static int g_min_width = 9;

static int width(runner & r, ggml_type tw, int64_t K, int64_t N) {
    const int nmax = widths[sizeof(widths)/sizeof(widths[0]) - 1];
    std::vector<std::vector<uint8_t>> res;
    for (int nt : widths) {
        auto out = r.run([&](ggml_context * ctx, ggml_cgraph * gf) {
            ggml_tensor * w = ggml_new_tensor_2d(ctx, tw, K, N);
            ggml_set_name(w, "w");
            ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, nmax);
            ggml_set_name(x, "x");
            ggml_tensor * xv = ggml_view_2d(ctx, x, K, nt, x->nb[1], 0);
            ggml_tensor * y = ggml_mul_mat(ctx, w, ggml_cont(ctx, xv));
            ggml_set_name(y, "y");
            ggml_build_forward_expand(gf, y);
        }, [&](ggml_context * ctx) {
            set_f32(ggml_get_tensor(ctx, "w"), 3, 0.05f);
            set_f32(ggml_get_tensor(ctx, "x"), 4, 1.0f);
        }, { "y" });
        res.push_back(std::move(out[0]));
    }
    const std::vector<uint8_t> & ref = res.back();
    const size_t col = (size_t) N*sizeof(float);
    int bad = 0;
    for (size_t i = 0; i + 1 < res.size(); ++i) {
        if (widths[i] < g_min_width) {
            continue;
        }
        for (int j = 0; j < widths[i]; ++j) {
            if (memcmp(res[i].data() + j*col, ref.data() + j*col, col) != 0) {
                ++bad;
                printf("width %s k%" PRId64 " n%" PRId64 ": column %d differs at %d columns from %d\n", ggml_type_name(tw), K, N, j,
                       widths[i], nmax);
                break;
            }
        }
    }
    printf("width %s k%" PRId64 " n%" PRId64 " %s\n", ggml_type_name(tw), K, N, bad ? "FAIL" : "ok");
    return bad;
}

int main(int argc, char ** argv) {
    const std::string mode = argc > 1 ? argv[1] : "all";
    g_min_width = argc > 2 ? atoi(argv[2]) : 9;
    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (dev == nullptr) {
        fprintf(stderr, "no GPU device\n");
        return 77;
    }
    runner r;
    r.backend = ggml_backend_dev_init(dev, nullptr);
    int bad = 0;
    if (mode == "all" || mode == "route") {
        route(r, GGML_TYPE_F16, 2560, 512, 10);
        route(r, GGML_TYPE_F32, 2560, 512, 10);
        route(r, GGML_TYPE_F16, 2048, 256, 8);
    }
    if (mode == "all" || mode == "width") {
        bad += width(r, GGML_TYPE_Q8_0, 2560, 10240);
        bad += width(r, GGML_TYPE_Q8_0, 6144, 2560);
        bad += width(r, GGML_TYPE_Q8_0, 10240, 320);
        bad += width(r, GGML_TYPE_F32, 2560, 512);
        bad += width(r, GGML_TYPE_F16, 2560, 512);
        bad += width(r, GGML_TYPE_F32, 2560, 96);
    }
    ggml_backend_free(r.backend);
    return bad ? 1 : 0;
}

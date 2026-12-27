// Row-count invariance of the prefill matmuls on one backend: the first R rows of an op computed on R*G rows must
// have the same bytes as the same op computed on R rows alone. This is the exactness condition of grouping G prefill
// pieces into one expert pass (PF_GROUP): the routed experts must pass, the dense ops then tell which need pieces.
//
//   -d NAME        backend device (default: the first GPU, else the CPU)
//   --rows R       rows of one piece (default 2048)
//   --groups G     pieces in a group (default 4)
//   --small        CPU-sized shapes (rows 64, embd 512, ff 256, 32 experts)
//
// Cases: the DeepSeek V4.1 MoE FFN (up and gate experts of one type, SwiGLU, MXFP4 down experts) per expert type,
// a Q8_0 dense projection and the F32 router. Exit 0 when every MoE case is exact, 1 otherwise, 77 without a device.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

struct opts {
    std::string dev;
    int64_t     rows    = 2048;
    int64_t     groups  = 4;
    int64_t     embd    = 5120;
    int64_t     ff      = 2304;
    int64_t     experts = 384;
    int64_t     used    = 6;
    int64_t     dense   = 1280;
};

struct rng {
    uint64_t s;
    uint64_t next_u() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    float next() { return (float) ((next_u() >> 40) & 0xFFFFFF) / (float) 0xFFFFFF * 2.0f - 1.0f; }
};

// a pool of distinct quantized matrices, repeated over the experts: quantizing 384 IQ2 experts takes minutes
void fill(ggml_tensor * t, uint64_t seed, float scale) {
    const int64_t n_per_row = t->ne[0];
    const int64_t rows_mat  = t->ne[1];
    const int64_t n_mat     = ggml_nelements(t) / (n_per_row * rows_mat);
    const int64_t n_pool    = std::min<int64_t>(n_mat, 4);
    const size_t  mat_bytes = ggml_row_size(t->type, n_per_row) * rows_mat;

    std::vector<uint8_t> pool(mat_bytes * n_pool);
    std::vector<float>   f(n_per_row * rows_mat);
    std::vector<float>   imat(n_per_row, 1.0f);
    rng r{ seed * 0x9E3779B97F4A7C15ULL + 1 };
    for (int64_t p = 0; p < n_pool; ++p) {
        for (float & v : f) {
            v = r.next() * scale;
        }
        if (t->type == GGML_TYPE_F32) {
            memcpy(pool.data() + p * mat_bytes, f.data(), mat_bytes);
        } else {
            ggml_quantize_chunk(t->type, f.data(), pool.data() + p * mat_bytes, 0, rows_mat, n_per_row,
                                ggml_quantize_requires_imatrix(t->type) ? imat.data() : nullptr);
        }
    }
    for (int64_t m = 0; m < n_mat; ++m) {
        ggml_backend_tensor_set(t, pool.data() + (m % n_pool) * mat_bytes, m * mat_bytes, mat_bytes);
    }
}

struct result {
    bool    exact   = false;
    int64_t n_diff  = 0;
    double  max_abs = 0.0;
};

// builds the case on n rows and returns the output, rows outermost
using build_fn = ggml_tensor * (*) (ggml_context *, ggml_tensor * const *, ggml_tensor * x, ggml_tensor * ids, const opts &);

ggml_tensor * build_moe(ggml_context * ctx, ggml_tensor * const * w, ggml_tensor * x, ggml_tensor * ids, const opts & o) {
    ggml_tensor * x3   = ggml_reshape_3d(ctx, x, o.embd, 1, x->ne[1]);
    ggml_tensor * up   = ggml_mul_mat_id(ctx, w[0], x3, ids);
    ggml_tensor * gate = ggml_mul_mat_id(ctx, w[1], x3, ids);
    return ggml_mul_mat_id(ctx, w[2], ggml_swiglu_split(ctx, gate, up), ids);
}

ggml_tensor * build_dense(ggml_context * ctx, ggml_tensor * const * w, ggml_tensor * x, ggml_tensor *, const opts &) {
    return ggml_mul_mat(ctx, w[0], x);
}

std::vector<uint8_t> run(ggml_backend_t be, ggml_tensor * const * w, build_fn fn, const opts & o, int64_t n,
                         const std::vector<float> & xin, const std::vector<int32_t> & idsin, bool with_ids) {
    const size_t     graph_size = 256;
    ggml_init_params ip         = { graph_size * ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false), nullptr,
                                    true };
    ggml_context *   ctx        = ggml_init(ip);
    ggml_cgraph *    gf         = ggml_new_graph_custom(ctx, graph_size, false);
    ggml_tensor *    x          = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, o.embd, n);
    ggml_tensor *    ids        = with_ids ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, o.used, n) : nullptr;
    ggml_tensor *    out        = fn(ctx, w, x, ids, o);
    ggml_build_forward_expand(gf, out);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    std::vector<uint8_t>  res;
    if (buf != nullptr) {
        ggml_backend_tensor_set(x, xin.data(), 0, ggml_nbytes(x));
        if (ids) {
            ggml_backend_tensor_set(ids, idsin.data(), 0, ggml_nbytes(ids));
        }
        if (ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS) {
            res.resize(ggml_nbytes(out));
            ggml_backend_tensor_get(out, res.data(), 0, res.size());
        }
        ggml_backend_buffer_free(buf);
    }
    ggml_free(ctx);
    return res;
}

result compare(ggml_backend_t be, ggml_tensor * const * w, build_fn fn, const opts & o, bool with_ids) {
    const int64_t n_all = o.rows * o.groups;
    std::vector<float> xin(o.embd * n_all);
    rng                g{ 0xC0FFEE };
    for (float & v : xin) {
        v = g.next();
    }
    // distinct experts per row
    std::vector<int32_t> idsin(o.used * n_all);
    for (int64_t r = 0; r < n_all; ++r) {
        for (int64_t k = 0; k < o.used; ++k) {
            int32_t e;
            bool    dup;
            do {
                e   = (int32_t) (g.next_u() % (uint64_t) o.experts);
                dup = false;
                for (int64_t j = 0; j < k; ++j) {
                    dup |= idsin[r * o.used + j] == e;
                }
            } while (dup);
            idsin[r * o.used + k] = e;
        }
    }
    const std::vector<uint8_t> all = run(be, w, fn, o, n_all, xin, idsin, with_ids);
    const std::vector<uint8_t> one = run(be, w, fn, o, o.rows, xin, idsin, with_ids);
    result res;
    if (all.empty() || one.empty() || all.size() != one.size() * o.groups) {
        fprintf(stderr, "compute failed\n");
        return res;
    }
    const float * a = (const float *) all.data();
    const float * b = (const float *) one.data();
    for (size_t i = 0; i < one.size() / sizeof(float); ++i) {
        if (memcmp(a + i, b + i, sizeof(float)) != 0) {
            res.n_diff++;
            res.max_abs = std::max(res.max_abs, (double) std::fabs(a[i] - b[i]));
        }
    }
    res.exact = res.n_diff == 0;
    return res;
}

}  // namespace

int main(int argc, char ** argv) {
    opts o;
    for (int i = 1; i < argc; ++i) {
        const std::string a    = argv[i];
        auto              next = [&]() { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
        if (a == "-d") {
            o.dev = next();
        } else if (a == "--rows") {
            o.rows = atoll(next().c_str());
        } else if (a == "--groups") {
            o.groups = atoll(next().c_str());
        } else if (a == "--small") {
            o.rows    = 64;
            o.embd    = 512;
            o.ff      = 256;
            o.experts = 32;
            o.dense   = 256;
        } else {
            fprintf(stderr, "usage: %s [-d NAME] [--rows R] [--groups G] [--small]\n", argv[0]);
            return 2;
        }
    }

    ggml_backend_load_all();
    ggml_backend_dev_t dev = nullptr;
    if (!o.dev.empty()) {
        dev = ggml_backend_dev_by_name(o.dev.c_str());
    } else {
        dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        if (dev == nullptr) {
            dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        }
    }
    if (dev == nullptr) {
        fprintf(stderr, "no device\n");
        return 77;
    }
    ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
    if (be == nullptr) {
        return 77;
    }
    printf("device %s, %" PRId64 " rows x %" PRId64 " pieces, embd %" PRId64 ", ff %" PRId64 ", %" PRId64 " experts\n",
           ggml_backend_dev_name(dev), o.rows, o.groups, o.embd, o.ff, o.experts);

    bool                     moe_ok  = true;
    const enum ggml_type     types[] = { GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S };
    for (enum ggml_type t : types) {
        ggml_init_params ip  = { 8 * ggml_tensor_overhead(), nullptr, true };
        ggml_context *   ctx = ggml_init(ip);
        ggml_tensor *    w[3];
        w[0] = ggml_new_tensor_3d(ctx, t, o.embd, o.ff, o.experts);
        w[1] = ggml_new_tensor_3d(ctx, t, o.embd, o.ff, o.experts);
        w[2] = ggml_new_tensor_3d(ctx, GGML_TYPE_MXFP4, o.ff, o.embd, o.experts);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        if (buf == nullptr) {
            fprintf(stderr, "weight alloc failed\n");
            return 1;
        }
        fill(w[0], 1, 0.05f);
        fill(w[1], 2, 0.05f);
        fill(w[2], 3, 0.05f);
        const result r = compare(be, w, build_moe, o, true);
        printf("moe %-8s + mxfp4 down: %s (%" PRId64 " differing floats, max abs %.3g)\n", ggml_type_name(t),
               r.exact ? "EXACT" : "DIFF", r.n_diff, r.max_abs);
        moe_ok &= r.exact;
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    const struct {
        const char *   name;
        enum ggml_type type;
    } dense[] = {
        { "dense q8_0", GGML_TYPE_Q8_0 },
        { "router f32", GGML_TYPE_F32  },
    };
    for (const auto & d : dense) {
        ggml_init_params ip  = { 2 * ggml_tensor_overhead(), nullptr, true };
        ggml_context *   ctx = ggml_init(ip);
        ggml_tensor *    w[1];
        w[0] = ggml_new_tensor_2d(ctx, d.type, o.embd, d.type == GGML_TYPE_F32 ? o.experts : o.dense);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        if (buf == nullptr) {
            return 1;
        }
        fill(w[0], 4, 0.05f);
        const result r = compare(be, w, build_dense, o, false);
        printf("%-23s: %s (%" PRId64 " differing floats, max abs %.3g)%s\n", d.name, r.exact ? "EXACT" : "DIFF", r.n_diff,
               r.max_abs, r.exact ? "" : " - needs pieces of R rows when grouped");
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    ggml_backend_free(be);
    printf("%s\n", moe_ok ? "routed experts are row-count invariant" : "routed experts are NOT row-count invariant");
    return moe_ok ? 0 : 1;
}

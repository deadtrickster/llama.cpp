// Row-limit attention masks (I32, one or a few ints per row) against the dense 0 / -inf mask they spell out:
// soft_max_ext, flash_attn_ext, flash_attn_ext_rows, lightning_indexer and lim_mask must give byte-identical
// results on the CPU. No model, no server.

#include "ggml.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); return 1; } } while (0)

static int g_checks = 0;

struct run_result {
    std::vector<float> a;
    std::vector<float> b;
};

// builds a graph with outputs named "o1" and "o2", fills the inputs by name, computes on the CPU backend
static bool run_pair(
        const char * name,
        const std::function<void(ggml_context *, ggml_tensor *&, ggml_tensor *&)> & build,
        const std::function<void(ggml_context *)> & init,
        run_result & res) {
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (cpu == nullptr) {
        fprintf(stderr, "FAIL %s: no CPU backend\n", name);
        return false;
    }

    ggml_init_params ip = { ggml_tensor_overhead()*128 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_tensor * o1 = nullptr;
    ggml_tensor * o2 = nullptr;
    build(ctx, o1, o2);
    ggml_build_forward_expand(gf, o1);
    ggml_build_forward_expand(gf, o2);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    if (buf == nullptr) {
        fprintf(stderr, "FAIL %s: alloc\n", name);
        ggml_free(ctx);
        ggml_backend_free(cpu);
        return false;
    }
    init(ctx);
    ggml_backend_graph_compute(cpu, gf);

    res.a.resize(ggml_nelements(o1));
    res.b.resize(ggml_nelements(o2));
    ggml_backend_tensor_get(o1, res.a.data(), 0, res.a.size()*sizeof(float));
    ggml_backend_tensor_get(o2, res.b.data(), 0, res.b.size()*sizeof(float));

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(cpu);
    return true;
}

// row r of a limits mask, clamped and normalised the way the kernels do it
static void fill_rowlim_and_dense(int32_t * lim, std::vector<uint8_t> & vis_dense, int nl, int64_t n_kv, int64_t rows,
        uint32_t seed, bool force_visible) {
    std::mt19937 gen(seed);
    std::uniform_int_distribution<int32_t> dist(-3, (int32_t) n_kv + 3);
    auto cl = [&](int32_t x) -> int32_t { return x < 0 ? 0 : x > (int32_t) n_kv ? (int32_t) n_kv : x; };
    vis_dense.assign((size_t) (rows*n_kv), 0);
    for (int64_t r = 0; r < rows; ++r) {
        int32_t v[4] = { 0, 0, 0, 0 };
        for (int c = 0; c < nl; ++c) {
            v[c] = dist(gen);
        }
        if (force_visible) {
            bool any = false;
            for (int64_t c = 0; c < n_kv; ++c) {
                if (nl == 1) {
                    any = any || c < cl(v[0]);
                } else if (nl == 2) {
                    any = any || (c >= cl(v[0]) && c < cl(v[1]));
                } else {
                    any = any || (c >= cl(v[0]) && c < cl(v[1])) || (c >= cl(v[2]) && c < cl(v[3]));
                }
            }
            if (!any) {
                // an all-masked softmax row is NaN by nature: keep a single visible column
                if (nl == 1) {
                    v[0] = (int32_t) (r % n_kv) + 1;
                } else {
                    v[0] = 0;
                    v[1] = 1;
                }
            }
        }
        for (int c = 0; c < nl; ++c) {
            lim[r*nl + c] = v[c];
        }
        uint8_t * row = vis_dense.data() + r*n_kv;
        for (int64_t c = 0; c < n_kv; ++c) {
            bool vis = false;
            if (nl == 1) {
                vis = c < cl(v[0]);
            } else if (nl == 2) {
                vis = c >= cl(v[0]) && c < cl(v[1]);
            } else {
                vis = (c >= cl(v[0]) && c < cl(v[1])) || (c >= cl(v[2]) && c < cl(v[3]));
            }
            row[c] = vis ? 1 : 0;
        }
    }
}

static void set_i32(ggml_tensor * t, const std::vector<int32_t> & v) {
    ggml_backend_tensor_set(t, v.data(), 0, v.size()*sizeof(int32_t));
}

static void set_f32(ggml_tensor * t, const std::vector<float> & v) {
    ggml_backend_tensor_set(t, v.data(), 0, v.size()*sizeof(float));
}

static void set_f16(ggml_tensor * t, const std::vector<uint8_t> & vis) {
    std::vector<ggml_fp16_t> h(vis.size());
    for (size_t i = 0; i < vis.size(); ++i) {
        h[i] = vis[i] ? ggml_fp32_to_fp16(0.0f) : ggml_fp32_to_fp16(-INFINITY);
    }
    ggml_backend_tensor_set(t, h.data(), 0, h.size()*sizeof(ggml_fp16_t));
}

static int test_soft_max() {
    const int64_t ne0 = 300, nr = 17;
    for (int nl : {1, 2, 4}) {
        run_result res;
        const bool ok = run_pair("soft_max", [&](ggml_context * ctx, ggml_tensor *& o1, ggml_tensor *& o2) {
            ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, nr);
            ggml_set_name(a, "a");
            ggml_tensor * md = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, ne0, nr);
            ggml_set_name(md, "md");
            ggml_tensor * lim = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, nl, nr);
            ggml_set_name(lim, "lim");
            o1 = ggml_soft_max_ext(ctx, a, md, 1.0f, 0.0f);
            o2 = ggml_soft_max_ext(ctx, a, lim, 1.0f, 0.0f);
        }, [&](ggml_context * ctx) {
            std::mt19937 gen(0x510F + nl);
            std::vector<int32_t> lim(nl*nr);
            std::vector<uint8_t> vis;
            fill_rowlim_and_dense(lim.data(), vis, nl, ne0, nr, 0x510F + nl, true);
            std::vector<float> a(ne0*nr);
            std::uniform_real_distribution<float> dis(-2.0f, 2.0f);
            for (auto & v : a) {
                v = dis(gen);
            }
            for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                if (strcmp(t->name, "lim") == 0) {
                    set_i32(t, lim);
                } else if (strcmp(t->name, "md") == 0) {
                    set_f16(t, vis);
                } else if (strcmp(t->name, "a") == 0) {
                    set_f32(t, a);
                }
            }
        }, res);
        CHECK(ok, "soft_max nl=%d did not run", nl);
        CHECK(res.a.size() == res.b.size(), "soft_max nl=%d size", nl);
        CHECK(memcmp(res.a.data(), res.b.data(), res.a.size()*sizeof(float)) == 0,
                "soft_max nl=%d limits != dense mask", nl);
        g_checks++;
    }
    return 0;
}

static int test_flash_attn(bool use_rows) {
    const int64_t hsk = 128, nh = 4, kv = 256, nb = 16;
    for (int nl : {1, 2, 4}) {
        run_result res;
        const bool ok = run_pair(use_rows ? "flash_attn_rows" : "flash_attn", [&](ggml_context * ctx, ggml_tensor *& o1, ggml_tensor *& o2) {
            ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hsk, nb, nh, 1);
            ggml_set_name(q, "q");
            ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, hsk, kv, nh, 1);
            ggml_set_name(k, "k");
            ggml_tensor * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, hsk, kv, nh, 1);
            ggml_set_name(v, "v");
            ggml_tensor * md = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kv, nb, 1, 1);
            ggml_set_name(md, "md");
            ggml_tensor * lim = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, nl, nb, 1, 1);
            ggml_set_name(lim, "lim");
            if (use_rows) {
                ggml_tensor * rows = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, kv, 1);
                ggml_set_name(rows, "rows");
                o1 = ggml_flash_attn_ext_rows(ctx, q, k, v, md, rows, 0.1f, 0.0f, 0.0f);
                o2 = ggml_flash_attn_ext_rows(ctx, q, k, v, lim, rows, 0.1f, 0.0f, 0.0f);
            } else {
                o1 = ggml_flash_attn_ext(ctx, q, k, v, md, 0.1f, 0.0f, 0.0f);
                o2 = ggml_flash_attn_ext(ctx, q, k, v, lim, 0.1f, 0.0f, 0.0f);
            }
        }, [&](ggml_context * ctx) {
            std::mt19937 gen(0x8A17 + nl + (use_rows ? 100 : 0));
            std::vector<int32_t> lim(nl*nb);
            std::vector<uint8_t> vis;
            fill_rowlim_and_dense(lim.data(), vis, nl, kv, nb, 0x8A17 + nl, true);
            std::uniform_real_distribution<float> dis(-1.0f, 1.0f);
            std::vector<float> q(hsk*nb*nh);
            for (auto & v : q) {
                v = dis(gen);
            }
            std::vector<ggml_fp16_t> kvh(hsk*kv*nh);
            for (auto & v : kvh) {
                v = ggml_fp32_to_fp16(dis(gen));
            }
            std::vector<int32_t> rows(kv);
            for (int64_t i = 0; i < kv; ++i) {
                rows[i] = (int32_t) ((i*97 + 13) % kv);
            }
            for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                if (strcmp(t->name, "lim") == 0) {
                    set_i32(t, lim);
                } else if (strcmp(t->name, "md") == 0) {
                    set_f16(t, vis);
                } else if (strcmp(t->name, "rows") == 0) {
                    set_i32(t, rows);
                } else if (strcmp(t->name, "q") == 0) {
                    set_f32(t, q);
                } else if (strcmp(t->name, "k") == 0 || strcmp(t->name, "v") == 0) {
                    ggml_backend_tensor_set(t, kvh.data(), 0, kvh.size()*sizeof(ggml_fp16_t));
                }
            }
        }, res);
        CHECK(ok, "flash_attn rows=%d nl=%d did not run", (int) use_rows, nl);
        if (memcmp(res.a.data(), res.b.data(), res.a.size()*sizeof(float)) != 0) {
            size_t bad = 0;
            for (size_t i = 0; i < res.a.size(); ++i) {
                if (memcmp(&res.a[i], &res.b[i], sizeof(float)) != 0) {
                    if (bad < 8) {
                        fprintf(stderr, "  diff i=%zu dense=%.9g limits=%.9g\n", i, res.a[i], res.b[i]);
                    }
                    ++bad;
                }
            }
            fprintf(stderr, "  %zu of %zu differ\n", bad, res.a.size());
        }
        CHECK(memcmp(res.a.data(), res.b.data(), res.a.size()*sizeof(float)) == 0,
                "flash_attn rows=%d nl=%d limits != dense mask", (int) use_rows, nl);
        g_checks++;
    }
    return 0;
}

static int test_lightning_indexer() {
    const int64_t hsk = 64, nh = 4, kv = 256, nb = 16;
    for (int nl : {1, 2, 4}) {
        run_result res;
        const bool ok = run_pair("lightning_indexer", [&](ggml_context * ctx, ggml_tensor *& o1, ggml_tensor *& o2) {
            ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hsk, nh, nb, 1);
            ggml_set_name(q, "q");
            ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, hsk, 1, kv, 1);
            ggml_set_name(k, "k");
            ggml_tensor * w = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, nh, nb, 1, 1);
            ggml_set_name(w, "w");
            ggml_tensor * md = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kv, nb, 1, 1);
            ggml_set_name(md, "md");
            ggml_tensor * lim = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, nl, nb, 1, 1);
            ggml_set_name(lim, "lim");
            o1 = ggml_lightning_indexer(ctx, q, k, w, md);
            o2 = ggml_lightning_indexer(ctx, q, k, w, lim);
        }, [&](ggml_context * ctx) {
            std::mt19937 gen(0x3D19 + nl);
            std::vector<int32_t> lim(nl*nb);
            std::vector<uint8_t> vis;
            fill_rowlim_and_dense(lim.data(), vis, nl, kv, nb, 0x3D19 + nl, false);
            std::uniform_real_distribution<float> dis(-1.0f, 1.0f);
            std::vector<float> q(hsk*nh*nb), w(nh*nb);
            for (auto & v : q) {
                v = dis(gen);
            }
            for (auto & v : w) {
                v = dis(gen);
            }
            std::vector<ggml_fp16_t> kh(hsk*kv);
            for (auto & v : kh) {
                v = ggml_fp32_to_fp16(dis(gen));
            }
            for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                if (strcmp(t->name, "lim") == 0) {
                    set_i32(t, lim);
                } else if (strcmp(t->name, "md") == 0) {
                    set_f16(t, vis);
                } else if (strcmp(t->name, "q") == 0) {
                    set_f32(t, q);
                } else if (strcmp(t->name, "w") == 0) {
                    set_f32(t, w);
                } else if (strcmp(t->name, "k") == 0) {
                    ggml_backend_tensor_set(t, kh.data(), 0, kh.size()*sizeof(ggml_fp16_t));
                }
            }
        }, res);
        CHECK(ok, "lightning_indexer nl=%d did not run", nl);
        CHECK(memcmp(res.a.data(), res.b.data(), res.a.size()*sizeof(float)) == 0,
                "lightning_indexer nl=%d limits != dense mask", nl);
        g_checks++;
    }
    return 0;
}

static int test_lim_mask() {
    const int64_t n = 1000, nr = 37, ns = 3;
    for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_F32}) {
        for (int nl : {1, 2, 4}) {
            ggml_init_params ip = { ggml_tensor_overhead()*32 + ggml_graph_overhead(), nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_tensor * lim = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, nl, nr, 1, ns);
            ggml_set_name(lim, "lim");
            ggml_tensor * out = ggml_lim_mask(ctx, lim, n, type);
            ggml_set_name(out, "out");
            ggml_build_forward_expand(gf, out);

            ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);

            std::mt19937 gen(0x11A5 + nl);
            std::uniform_int_distribution<int32_t> dist(-3, (int32_t) n + 3);
            std::vector<int32_t> limd(nl*nr*ns);
            for (auto & v : limd) {
                v = dist(gen);
            }
            set_i32(lim, limd);
            ggml_backend_graph_compute(cpu, gf);

            // host expectation: 0 in the clamped ranges, -inf elsewhere
            const size_t ts = ggml_type_size(type);
            std::vector<uint8_t> got(ggml_nbytes(out));
            ggml_backend_tensor_get(out, got.data(), 0, got.size());
            int bad = 0;
            for (int64_t s = 0; s < ns; ++s) {
                for (int64_t r = 0; r < nr; ++r) {
                    const int32_t * v = &limd[(r + s*nr)*nl];
                    for (int64_t c = 0; c < n; ++c) {
                        const bool vis = nl == 1 ? c < v[0] :
                            nl == 2 ? (c >= v[0] && c < v[1]) :
                                      ((c >= v[0] && c < v[1]) || (c >= v[2] && c < v[3]));
                        const size_t off = (size_t) (((s*nr + r)*n + c)*ts);
                        bool got_vis;
                        if (type == GGML_TYPE_F16) {
                            const ggml_fp16_t h = *(const ggml_fp16_t *) &got[off];
                            got_vis = !(h == ggml_fp32_to_fp16(-INFINITY));
                        } else {
                            const float f = *(const float *) &got[off];
                            got_vis = !std::isinf(f);
                        }
                        bad += got_vis != vis;
                    }
                }
            }
            ggml_backend_buffer_free(buf);
            ggml_backend_free(cpu);
            ggml_free(ctx);
            CHECK(bad == 0, "lim_mask type=%s nl=%d: %d cells differ", ggml_type_name(type), nl, bad);
            g_checks++;
        }
    }
    return 0;
}

int main() {
    ggml_backend_load_all();
    if (test_soft_max() || test_flash_attn(false) || test_flash_attn(true) ||
            test_lightning_indexer() || test_lim_mask()) {
        return 1;
    }
    printf("ok: %d row-limit mask checks match the dense 0/-inf mask\n", g_checks);
    return 0;
}

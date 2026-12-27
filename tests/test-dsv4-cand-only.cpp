// LLAMA_DSV4_IDX_CAND_ONLY against the masked full-depth top-k on every backend, with the model's graph: per query
// row each candidate score must be bit-equal to its full score and both sets must equal the lowest-column-tie
// reference. Inputs force ties across candidate boundaries, -inf picks, partial blocks and several streams.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

namespace {

constexpr int64_t D = 128; // indexer head size (the CUDA kernels need 128)

struct shape {
    const char * label;
    int64_t nh;   // indexer heads
    int64_t kv;   // compressed rows
    int64_t nb;   // query rows per stream
    int64_t ns;   // streams
    int64_t bs;   // block size
    int64_t kb;   // candidate blocks
    int64_t k;    // indexer top-k
    int     keys; // distinct key vectors, 0 = all random
    int     few;  // percent of query rows that see fewer keys than top-k
};

struct result {
    std::vector<float>   full;  // [kv, nb, ns] scores
    std::vector<float>   cand;  // [kb*bs, nb, ns] candidate scores
    std::vector<int32_t> blk;   // [kb, nb, ns] candidate blocks, ascending
    std::vector<int32_t> ref;   // [k, nb, ns] masked full-depth top-k
    std::vector<int32_t> out;   // [k, nb, ns] candidate-only top-k, mapped to rows
};

uint64_t g_rng = 1;
float rnd() {
    g_rng = g_rng * 6364136223846793005ull + 1442695040888963407ull;
    return (float) ((g_rng >> 40) & 0xffffff) / 16777216.0f - 0.5f;
}
uint32_t rndu() {
    g_rng = g_rng * 6364136223846793005ull + 1442695040888963407ull;
    return (uint32_t) (g_rng >> 33);
}

void set_f32(ggml_tensor * t, const std::vector<float> & v) {
    if (t->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> h(v.size());
        for (size_t i = 0; i < v.size(); i++) {
            h[i] = ggml_fp32_to_fp16(v[i]);
        }
        ggml_backend_tensor_set(t, h.data(), 0, ggml_nbytes(t));
    } else {
        ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
    }
}

template <typename T> std::vector<T> get(ggml_tensor * t) {
    std::vector<T> v(ggml_nelements(t));
    ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
    return v;
}

result run(ggml_backend_t backend, const shape & sh, uint64_t seed) {
    const int64_t nblk = (sh.kv + sh.bs - 1) / sh.bs;
    const int64_t nsel = sh.kb * sh.bs;
    const int64_t nr   = sh.nb * sh.ns;

    ggml_init_params ip = { 1024 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * q   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, sh.nh, sh.nb, sh.ns);
    ggml_tensor * q2  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, sh.nh, sh.nb, sh.ns);
    ggml_tensor * k   = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, 1, sh.kv, sh.ns);
    ggml_tensor * w   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sh.nh, sh.nb, 1, sh.ns);
    ggml_tensor * w2  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sh.nh, sh.nb, 1, sh.ns);
    ggml_tensor * m   = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, sh.kv, sh.nb, 1, sh.ns);
    ggml_tensor * pin = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, nblk, sh.nb, 1, sh.ns);
    for (ggml_tensor * t : { q, q2, k, w, w2, m, pin }) {
        ggml_set_input(t);
    }

    // source layer: candidate blocks, as deepseek41.cpp's pick_blk
    ggml_tensor * src = ggml_lightning_indexer(ctx, q2, k, w2, m);
    ggml_tensor * s2  = ggml_reshape_2d(ctx, src, sh.kv, nr);
    if (nblk * sh.bs != sh.kv) {
        s2 = ggml_concat(ctx, s2, ggml_fill(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nblk * sh.bs - sh.kv, nr), -INFINITY), 0);
    }
    ggml_tensor * bmax = ggml_pool_1d(ctx, s2, GGML_OP_POOL_MAX, sh.bs, sh.bs, 0);
    bmax = ggml_add(ctx, ggml_reshape_4d(ctx, bmax, nblk, sh.nb, 1, sh.ns), pin);
    ggml_tensor * cand_sel = ggml_top_k(ctx, bmax, sh.kb);

    // consumer, full depth: every row scored, -inf outside the candidate blocks (the use_blk mask)
    ggml_tensor * full = ggml_lightning_indexer(ctx, q, k, w, m);
    ggml_tensor * score = full;
    {
        ggml_tensor * zeros = ggml_fill(ctx, ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, sh.kb, nr, 1), 0.0f);
        ggml_tensor * bm = ggml_fill(ctx, ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, nblk, nr, 1), -INFINITY);
        bm = ggml_set_rows(ctx, bm, zeros, ggml_reshape_3d(ctx, ggml_cont(ctx, cand_sel), sh.kb, nr, 1));
        bm = ggml_reshape_2d(ctx, ggml_repeat_4d(ctx, bm, sh.bs, nblk, nr, 1), sh.bs * nblk, nr);
        bm = ggml_reshape_4d(ctx, ggml_cont(ctx, ggml_view_2d(ctx, bm, sh.kv, nr, bm->nb[1], 0)), sh.kv, sh.nb, 1, sh.ns);
        score = ggml_add(ctx, score, bm);
    }
    ggml_tensor * ref = ggml_top_k(ctx, score, sh.k);

    // consumer, candidates only: as deepseek41.cpp's cand_only
    ggml_tensor * blk = ggml_reshape_2d(ctx, ggml_cont(ctx, cand_sel), sh.kb, nr);
    ggml_tensor * ord = ggml_argsort(ctx, ggml_cast(ctx, blk, GGML_TYPE_F32), GGML_SORT_ORDER_ASC);
    ggml_tensor * cand_blk = ggml_get_rows(ctx, ggml_reshape_3d(ctx, blk, 1, sh.kb, nr), ord);
    cand_blk = ggml_reshape_4d(ctx, cand_blk, sh.kb, sh.nb, 1, sh.ns);
    ggml_tensor * cand = ggml_lightning_indexer_ids(ctx, q, k, w, m, cand_blk, (int) sh.bs);
    ggml_tensor * pos  = ggml_top_k(ctx, cand, sh.k);
    ggml_tensor * out;
    {
        ggml_tensor * pf  = ggml_cast(ctx, pos, GGML_TYPE_F32);
        ggml_tensor * bi  = ggml_floor(ctx, ggml_scale(ctx, pf, 1.0f / (float) sh.bs));
        ggml_tensor * off = ggml_sub(ctx, pf, ggml_scale(ctx, bi, (float) sh.bs));
        ggml_tensor * b   = ggml_get_rows(ctx, ggml_reshape_3d(ctx, cand_blk, 1, sh.kb, nr),
                ggml_reshape_2d(ctx, ggml_cast(ctx, bi, GGML_TYPE_I32), sh.k, nr));
        ggml_tensor * row = ggml_add(ctx, ggml_scale(ctx, ggml_cast(ctx, b, GGML_TYPE_F32), (float) sh.bs),
                ggml_reshape_3d(ctx, off, 1, sh.k, nr));
        out = ggml_reshape_4d(ctx, ggml_cast(ctx, row, GGML_TYPE_I32), sh.k, sh.nb, 1, sh.ns);
    }

    ggml_cgraph * gf = ggml_new_graph(ctx);
    for (ggml_tensor * t : { full, cand, cand_blk, ref, out }) {
        ggml_set_output(t);
        ggml_build_forward_expand(gf, t);
    }

    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    GGML_ASSERT(ggml_gallocr_alloc_graph(ga, gf));

    g_rng = seed;
    const auto uniform = [&](ggml_tensor * t) {
        std::vector<float> v(ggml_nelements(t));
        for (float & x : v) {
            x = rnd();
        }
        set_f32(t, v);
    };
    uniform(q);
    uniform(q2);
    uniform(w);
    uniform(w2);
    {
        std::vector<float> pool(D * std::max(sh.keys, 1));
        for (float & x : pool) {
            x = rnd();
        }
        std::vector<float> v(ggml_nelements(k));
        for (int64_t r = 0; r < sh.kv * sh.ns; r++) {
            const int64_t p = sh.keys ? (int64_t) (rndu() % (uint32_t) sh.keys) : -1;
            for (int64_t i = 0; i < D; i++) {
                v[r * D + i] = p >= 0 ? pool[p * D + i] : rnd();
            }
        }
        set_f32(k, v);
    }
    // a visible prefix per query row; some rows see fewer keys than top-k, some see all
    std::vector<int64_t> vis(nr);
    for (int64_t r = 0; r < nr; r++) {
        const uint32_t c = rndu() % 100;
        vis[r] = (int) c < sh.few ? 1 + rndu() % sh.k : c < 70 ? sh.k + rndu() % (sh.kv - sh.k + 1) : sh.kv;
    }
    {
        std::vector<float> v(ggml_nelements(m));
        std::vector<float> p(ggml_nelements(pin));
        for (int64_t r = 0; r < nr; r++) {
            for (int64_t c = 0; c < sh.kv; c++) {
                v[r * sh.kv + c] = c < vis[r] ? 0.0f : -INFINITY;
            }
            for (int64_t b = 0; b < nblk; b++) {
                p[r * nblk + b] = b == (vis[r] - 1) / sh.bs ? 1e30f : 0.0f;
            }
        }
        set_f32(m, v);
        set_f32(pin, p);
    }

    GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);

    result res;
    res.full = get<float>(full);
    res.cand = get<float>(cand);
    res.blk  = get<int32_t>(cand_blk);
    res.ref  = get<int32_t>(ref);
    res.out  = get<int32_t>(out);
    GGML_ASSERT((int64_t) res.cand.size() == nsel * nr);

    ggml_gallocr_free(ga);
    ggml_free(ctx);
    return res;
}

// the masked full-depth top-k with the lowest column first on a tie
std::vector<int32_t> expected_row(const float * full, const int32_t * blk, const shape & sh) {
    std::vector<float> masked(sh.kv, -INFINITY);
    for (int64_t j = 0; j < sh.kb; j++) {
        for (int64_t i = 0; i < sh.bs; i++) {
            const int64_t c = (int64_t) blk[j] * sh.bs + i;
            if (c < sh.kv) {
                masked[c] = full[c];
            }
        }
    }
    std::vector<int32_t> idx(sh.kv);
    std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(), [&](int32_t a, int32_t b) { return masked[a] > masked[b]; });
    idx.resize(sh.k);
    std::sort(idx.begin(), idx.end());
    return idx;
}

int check(const char * dev, const shape & sh, const result & r) {
    int fails = 0;
    const int64_t nsel = sh.kb * sh.bs;
    int64_t n_ties = 0;
    int64_t n_inf  = 0;
    for (int64_t row = 0; row < sh.nb * sh.ns; row++) {
        const float   * full = r.full.data() + row * sh.kv;
        const float   * cand = r.cand.data() + row * nsel;
        const int32_t * blk  = r.blk.data() + row * sh.kb;
        for (int64_t j = 0; j < nsel; j++) {
            const int64_t c = (int64_t) blk[j / sh.bs] * sh.bs + j % sh.bs;
            const float want = c < sh.kv ? full[c] : -INFINITY;
            if (memcmp(&cand[j], &want, sizeof(float)) != 0) {
                if (fails < 5) {
                    printf("  %s %s row %lld: candidate %lld (row %lld) scores %a, full %a\n", dev, sh.label, (long long) row,
                            (long long) j, (long long) c, cand[j], want);
                }
                fails++;
            }
        }
        const std::vector<int32_t> want = expected_row(full, blk, sh);
        std::vector<int32_t> ref(r.ref.begin() + row * sh.k, r.ref.begin() + (row + 1) * sh.k);
        std::vector<int32_t> out(r.out.begin() + row * sh.k, r.out.begin() + (row + 1) * sh.k);
        std::sort(ref.begin(), ref.end());
        std::sort(out.begin(), out.end());
        if (ref != want || out != want) {
            if (fails < 5) {
                printf("  %s %s row %lld: full-depth set %s, candidate-only set %s the lowest-column reference\n", dev,
                        sh.label, (long long) row, ref == want ? "matches" : "DIFFERS from", out == want ? "matches" : "DIFFERS from");
            }
            fails++;
        }
        // how often the k-th pick is tied with an unpicked candidate, and how often it is -inf
        std::vector<float> picked;
        for (int32_t c : want) {
            picked.push_back(full[c]);
        }
        const float kth = *std::min_element(picked.begin(), picked.end());
        n_inf += std::isinf(kth);
        int64_t n_eq = 0;
        for (int64_t j = 0; j < nsel; j++) {
            n_eq += cand[j] == kth;
        }
        n_ties += !std::isinf(kth) && n_eq > (int64_t) std::count(picked.begin(), picked.end(), kth);
    }
    printf("%-6s %-28s rows %4lld, tie at the k-th %4lld, -inf k-th %4lld: %s\n", dev, sh.label, (long long) (sh.nb * sh.ns),
            (long long) n_ties, (long long) n_inf, fails ? "FAIL" : "OK");
    return fails;
}

} // namespace

int main() {
    const shape shapes[] = {
        // label                          nh   kv    nb ns bs  kb    k    keys few
        { "random, 2 streams",            32, 1000,  6, 2, 8,  16,   32,  0, 20 },
        { "3 keys: ties everywhere",      32, 1000,  6, 2, 8,  16,   32,  3, 20 },
        { "2 keys, block 4",              32,  517,  5, 3, 4,  20,   16,  2, 30 },
        { "1 key: all equal",             32,  300,  4, 1, 8,  10,   24,  1, 25 },
        { "whole blocks",                 64,  640,  3, 2, 8,  12,   40,  3, 10 },
        { "every block a candidate",      32, 1001,  6, 2, 8, 126,   64,  3, 30 },
        { "prompt rows (64)",             32, 1500, 64, 1, 8,  32,   64,  4, 10 },
        { "radix route, 3 keys",          32, 5001,  8, 2, 8, 192,  128,  3,  0 },
        { "prompt rows, radix route",     32, 6000, 64, 1, 8, 160,  256,  0,  0 },
        { "production: 16384 candidates", 32, 20001, 4, 1, 8, 2048, 512,  0,  0 },
        { "production, 5 keys",           32, 20001, 4, 2, 8, 2048, 512,  5, 25 },
    };

    // CUDA keeps the lowest column of a tie on its radix route only: past 1024 columns (4096 for one row). Shapes
    // whose top-k stays shorter are CPU-only; -inf picks also need the block top-k on that route
    const auto gpu_route = [](const shape & sh) {
        const int64_t nblk = (sh.kv + sh.bs - 1) / sh.bs;
        const int64_t min_cols = sh.nb * sh.ns > 1 ? 1024 : 4096;
        return sh.kv > min_cols && sh.kb * sh.bs > min_cols && (sh.few == 0 || nblk > min_cols);
    };

    std::vector<ggml_backend_dev_t> devs;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_CPU || ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            devs.push_back(d);
        }
    }

    int fails = 0;
    for (ggml_backend_dev_t d : devs) {
        ggml_backend_t be = ggml_backend_dev_init(d, nullptr);
        const bool cpu = ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_CPU;
        for (const shape & sh : shapes) {
            if (!cpu && !gpu_route(sh)) {
                printf("%-6s %-28s skipped: top-k shorter than the radix route\n", ggml_backend_dev_name(d), sh.label);
                continue;
            }
            for (uint64_t seed : { 1ull, 2ull, 3ull }) {
                fails += check(ggml_backend_dev_name(d), sh, run(be, sh, seed * 7919 + (uint64_t) sh.kv));
            }
        }
        ggml_backend_free(be);
    }
    printf("%s\n", fails ? "FAIL" : "OK");
    return fails ? 1 : 0;
}

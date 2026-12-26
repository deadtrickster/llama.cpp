// Index search split by query rows across two devices of a meta backend (ggml_meta_shard), the picks joined by
// ggml_meta_gather. The graph has the DeepSeek-V4.1 chunked indexer shape: a layer that picks candidate blocks
// (pad, pool_1d, pinned blocks, top-k) and a layer that scores inside them (set_rows block mask). Runs on two CPU
// devices; the ids must equal the same graph unsharded on one CPU device.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr int64_t D     = 32;  // indexer head dim
constexpr int64_t H     = 4;   // indexer heads
constexpr int64_t NKV   = 60;  // keys; not a multiple of the block size, so the pick layer pads
constexpr int64_t ROWS  = 128; // query rows
constexpr int64_t CHUNK = 32;
constexpr int64_t TOPK  = 16;
constexpr int64_t BS    = 8;
constexpr int64_t NBLK  = (NKV + BS - 1) / BS;
constexpr int64_t TOPB  = 4;
constexpr int64_t NKV2  = NBLK * BS; // the second layer's keys: a whole number of blocks

ggml_backend_meta_split_state get_split(const ggml_tensor *, void *) {
    ggml_backend_meta_split_state st = {};
    st.axis       = GGML_BACKEND_SPLIT_AXIS_MIRRORED;
    st.n_segments = 1;
    st.nr[0]      = 1;
    return st;
}

struct inputs {
    ggml_tensor * q, * k, * k2, * w, * mask, * mask2, * pin;
};

ggml_tensor * view_rows(ggml_context * ctx, ggml_tensor * t, int64_t t0, int64_t nc) {
    return ggml_view_4d(ctx, t, t->ne[0], nc, 1, 1, t->nb[1], t->nb[1] * nc, t->nb[1] * nc, t0 * t->nb[1]);
}

// returns {top_k of layer 1, candidate blocks of layer 1, top_k of layer 2} as F32. reads gets layer 2's views of the
// candidate blocks, per chunk: shard views of a mirrored tensor, as a split on another device copies them out
std::vector<ggml_tensor *> build(ggml_context * ctx, ggml_cgraph * gf, const inputs & in, bool shard,
        std::vector<ggml_tensor *> & reads) {
    const auto sh = [&](ggml_tensor * t, int axis) { return shard ? ggml_meta_shard(ctx, t, axis) : t; };
    const auto filled = [&](int64_t ne0, int64_t ne1, float v) {
        return ggml_fill(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1), v);
    };
    // computed (mirrored) copies of the inputs, as in the model
    ggml_tensor * q     = ggml_scale(ctx, in.q, 1.0f);
    ggml_tensor * w     = ggml_scale(ctx, in.w, 1.0f);
    ggml_tensor * mask  = ggml_cpy(ctx, in.mask, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, NKV, ROWS));
    ggml_tensor * mask2 = ggml_cpy(ctx, in.mask2, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, NKV2, ROWS));

    const auto zeros = [&](int64_t ne0) { return ggml_fill(ctx, ggml_new_tensor_4d(ctx, GGML_TYPE_F32, ne0, ROWS, 1, 1), 0.0f); };
    const auto put = [&](ggml_tensor * z, ggml_tensor * part, int64_t t0, int64_t nc, ggml_tensor *& last) {
        ggml_tensor * dst = ggml_view_4d(ctx, z, z->ne[0], nc, 1, 1, z->nb[1], z->nb[1] * nc, z->nb[1] * nc, t0 * z->nb[1]);
        dst = ggml_meta_shard(ctx, dst, 1);
        dst->src[1] = last;
        last = ggml_cpy(ctx, part, dst);
        ggml_build_forward_expand(gf, last);
    };
    const auto join = [&](std::vector<ggml_tensor *> v) {
        ggml_tensor * r = v[0];
        for (size_t i = 1; i < v.size(); i++) {
            r = ggml_concat(ctx, r, v[i], 1);
        }
        return ggml_cont(ctx, r);
    };

    std::vector<ggml_tensor *> outs;
    ggml_tensor * cand_sel = nullptr;
    for (int layer = 0; layer < 2; layer++) {
        const bool    pick = layer == 0;
        ggml_tensor * k    = pick ? in.k : in.k2;
        ggml_tensor * m    = pick ? mask : mask2;
        const int64_t nkv  = k->ne[2];
        ggml_tensor * z_tk = shard ? zeros(TOPK) : nullptr;
        ggml_tensor * z_sel = shard && pick ? zeros(TOPB) : nullptr;
        ggml_tensor * last_tk = nullptr, * last_sel = nullptr;
        std::vector<ggml_tensor *> parts_tk, parts_sel;
        for (int64_t t0 = 0; t0 < ROWS; t0 += CHUNK) {
            const int64_t nc  = CHUNK;
            ggml_tensor * qc  = ggml_view_4d(ctx, q, D, H, nc, 1, q->nb[1], q->nb[2], q->nb[2] * nc, t0 * q->nb[2]);
            ggml_tensor * score = ggml_lightning_indexer(ctx, sh(qc, 2), k, sh(view_rows(ctx, w, t0, nc), 1), sh(view_rows(ctx, m, t0, nc), 1));
            if (pick) {
                ggml_tensor * s2 = ggml_reshape_2d(ctx, score, nkv, nc);
                s2 = ggml_concat(ctx, s2, sh(filled(NBLK * BS - nkv, nc, -INFINITY), 1), 0);
                ggml_tensor * bmax = ggml_pool_1d(ctx, s2, GGML_OP_POOL_MAX, BS, BS, 0);
                ggml_tensor * pin = shard ? ggml_cont(ctx, view_rows(ctx, in.pin, t0, nc)) : view_rows(ctx, in.pin, t0, nc);
                bmax = ggml_add(ctx, ggml_reshape_4d(ctx, bmax, NBLK, nc, 1, 1), sh(pin, 1));
                parts_sel.push_back(ggml_top_k(ctx, bmax, TOPB));
                if (shard) {
                    put(z_sel, parts_sel.back(), t0, nc, last_sel);
                }
            } else {
                ggml_tensor * bsel = sh(view_rows(ctx, cand_sel, t0, nc), 1);
                ggml_tensor * zr = shard ? sh(filled(TOPB, nc, 0.0f), 1) : filled(1, TOPB * nc, 0.0f);
                ggml_tensor * bm = ggml_cont(ctx, ggml_view_3d(ctx, score, 1, NBLK, nc, BS * ggml_element_size(score), score->nb[1], 0));
                bm = ggml_fill(ctx, bm, -INFINITY);
                reads.push_back(ggml_reshape_3d(ctx, bsel, TOPB, nc, 1));
                bm = ggml_set_rows(ctx, bm, ggml_reshape_3d(ctx, zr, 1, TOPB, nc), reads.back());
                bm = ggml_reshape_4d(ctx, bm, 1, NBLK, nc, 1);
                score = ggml_add(ctx, ggml_reshape_4d(ctx, score, BS, NBLK, nc, 1), bm);
                score = ggml_reshape_4d(ctx, score, nkv, nc, 1, 1);
            }
            parts_tk.push_back(ggml_top_k(ctx, score, TOPK));
            if (shard) {
                put(z_tk, parts_tk.back(), t0, nc, last_tk);
            }
            ggml_build_forward_expand(gf, parts_tk.back());
        }
        ggml_tensor * tk = shard ? ggml_cast(ctx, ggml_meta_gather(ctx, z_tk, last_tk), GGML_TYPE_I32) : join(parts_tk);
        outs.push_back(ggml_cast(ctx, tk, GGML_TYPE_F32));
        if (pick) {
            cand_sel = shard ? ggml_cast(ctx, ggml_meta_gather(ctx, z_sel, last_sel), GGML_TYPE_I32) : join(parts_sel);
            outs.push_back(ggml_cast(ctx, cand_sel, GGML_TYPE_F32));
            ggml_set_output(cand_sel); // read again through the views after the graph
        }
    }
    for (ggml_tensor * o : outs) {
        ggml_set_output(o);
        ggml_build_forward_expand(gf, o);
    }
    return outs;
}

std::vector<std::vector<float>> run(ggml_backend_t backend, bool shard) {
    ggml_init_params ip = { 4096 * ggml_tensor_overhead() + ggml_graph_overhead_custom(4096, false), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    inputs in;
    in.q     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, H, ROWS, 1);
    in.k     = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, 1, NKV, 1);
    in.k2    = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, 1, NKV2, 1);
    in.w     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, ROWS);
    in.mask  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, NKV, ROWS);
    in.mask2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, NKV2, ROWS);
    in.pin   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, NBLK, ROWS);
    for (ggml_tensor * t : { in.q, in.k, in.k2, in.w, in.mask, in.mask2, in.pin }) {
        ggml_set_input(t);
    }
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 4096, false);
    std::vector<ggml_tensor *> reads;
    std::vector<ggml_tensor *> outs = build(ctx, gf, in, shard, reads);

    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    GGML_ASSERT(ggml_gallocr_alloc_graph(ga, gf));

    uint64_t rng = 7;
    auto rnd = [&]() {
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        return (float) ((rng >> 40) & 0xffff) / 65536.0f - 0.5f;
    };
    auto fill = [&](ggml_tensor * t, auto f) {
        const int64_t n = ggml_nelements(t);
        if (t->type == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> v(n);
            for (int64_t i = 0; i < n; i++) {
                v[i] = ggml_fp32_to_fp16(f(i));
            }
            ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
        } else {
            std::vector<float> v(n);
            for (int64_t i = 0; i < n; i++) {
                v[i] = f(i);
            }
            ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
        }
    };
    fill(in.q, [&](int64_t) { return rnd(); });
    fill(in.k, [&](int64_t) { return rnd(); });
    fill(in.k2, [&](int64_t) { return rnd(); });
    fill(in.w, [&](int64_t) { return rnd(); });
    // causal-like: row r sees the first 20 + r/4 keys
    fill(in.mask, [&](int64_t i) { return i % NKV < 20 + (i / NKV) / 4 ? 0.0f : -INFINITY; });
    fill(in.mask2, [&](int64_t i) { return i % NKV2 < 24 + (i / NKV2) / 4 ? 0.0f : -INFINITY; });
    // pin the newest visible block
    fill(in.pin, [&](int64_t i) { return i % NBLK == ((20 + (i / NBLK) / 4) - 1) / BS ? 1e30f : 0.0f; });

    GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);

    std::vector<std::vector<float>> res;
    for (ggml_tensor * o : outs) {
        std::vector<float> v(ggml_nelements(o));
        if (o->type == GGML_TYPE_I32) {
            std::vector<int32_t> iv(v.size());
            ggml_backend_tensor_get(o, iv.data(), 0, ggml_nbytes(o));
            for (size_t i = 0; i < v.size(); i++) {
                v[i] = (float) iv[i];
            }
        } else {
            ggml_backend_tensor_get(o, v.data(), 0, ggml_nbytes(o));
        }
        res.push_back(v);
    }
    // the candidate blocks as layer 2's views read them out of the buffer, sync and async
    for (int async = 0; async < 2; async++) {
        std::vector<float> v;
        for (ggml_tensor * t : reads) {
            std::vector<int32_t> iv(ggml_nelements(t));
            if (async) {
                ggml_backend_tensor_get_async(backend, t, iv.data(), 0, ggml_nbytes(t));
                ggml_backend_synchronize(backend);
            } else {
                ggml_backend_tensor_get(t, iv.data(), 0, ggml_nbytes(t));
            }
            v.insert(v.end(), iv.begin(), iv.end());
        }
        res.push_back(v);
    }
    // a memset through the first view reaches what the view reads back, on every device
    {
        ggml_tensor * t = reads[0];
        ggml_backend_tensor_memset(t, 0, 0, ggml_nbytes(t));
        std::vector<int32_t> iv(ggml_nelements(t), -1);
        ggml_backend_tensor_get(t, iv.data(), 0, ggml_nbytes(t));
        res.push_back({ (float) std::count(iv.begin(), iv.end(), 0) });
    }
    ggml_gallocr_free(ga);
    ggml_free(ctx);
    return res;
}

// a row's picks as a sorted set: top-k order is not fixed
std::vector<float> sorted_rows(const std::vector<float> & v, int64_t k) {
    std::vector<float> r = v;
    for (size_t i = 0; i + k <= r.size(); i += k) {
        std::sort(r.begin() + i, r.begin() + i + k);
    }
    return r;
}

} // namespace

int main() {
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_t cpu_be = ggml_backend_dev_init(cpu, nullptr);
    ggml_backend_dev_t devs[2] = { cpu, cpu };
    ggml_backend_dev_t meta = ggml_backend_meta_device(devs, 2, get_split, nullptr);
    ggml_backend_t meta_be = ggml_backend_dev_init(meta, nullptr);

    const auto ref       = run(cpu_be, false);
    const auto ref_shard = run(cpu_be, true);  // the views alone, one device
    const auto tp_plain  = run(meta_be, false);
    const auto tp_shard  = run(meta_be, true);

    const int64_t ks[] = { TOPK, TOPB, TOPK, TOPB, TOPB };
    const char * names[] = { "l1 top-k", "l1 cand blocks", "l2 top-k", "l2 cand read", "l2 cand read async" };
    // the reads hold the candidate blocks: compare them with the reference's
    const size_t ref_of[] = { 0, 1, 2, 1, 1 };
    int fails = 0;
    for (const auto * r : { &ref, &ref_shard, &tp_plain, &tp_shard }) {
        if (r->back()[0] != (float) (TOPB * CHUNK)) {
            printf("memset through a view: %.0f of %lld zero\n", r->back()[0], (long long) (TOPB * CHUNK));
            fails++;
        }
    }
    for (size_t i = 0; i + 1 < ref.size(); i++) {
        const auto a = sorted_rows(ref[ref_of[i]], ks[i]);
        for (const auto * other : { &ref_shard, &tp_plain, &tp_shard }) {
            const auto b = sorted_rows((*other)[i], ks[i]);
            const bool same = a.size() == b.size() && memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
            const char * which = other == &ref_shard ? "cpu shard" : other == &tp_plain ? "meta plain" : "meta shard";
            printf("%-16s %-11s %s\n", names[i], which, same ? "SAME" : "DIFFERENT");
            fails += !same;
        }
    }
    // the picks must be real ids, not a reduced sum of two devices' writes
    for (float x : ref[0]) {
        if (x < 0 || x >= NKV) {
            printf("reference id out of range: %f\n", x);
            fails++;
            break;
        }
    }
    ggml_backend_free(meta_be);
    ggml_backend_free(cpu_be);
    printf("%s\n", fails ? "FAIL" : "OK");
    return fails ? 1 : 0;
}

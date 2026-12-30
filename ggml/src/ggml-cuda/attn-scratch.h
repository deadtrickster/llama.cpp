#pragma once

// [attn-scratch] the sizes of the device scratch launch_fattn takes from the context pool (the sparse KV_max index
// lists, and dst_tmp / dst_tmp_meta for the attention output of a KV split). Plain C++ so the CPU tests can hold
// the sizes to the same bound as the device build.

#include <algorithm>
#include <cstddef>
#include <cstdint>

struct ggml_cuda_attn_limits {
    int64_t kv_depth;     // KV rows this launch reads: K->ne[1]
    int64_t kv_depth_max; // the most rows the cache tensor can ever show: n_ctx per sequence, its view_src->ne[1]
};

// the KV rows the sparse index lists cover: sized for the deepest KV the cache can hold, not this launch's depth
static inline int64_t ggml_cuda_attn_kv_max_rows(const ggml_cuda_attn_limits & lim, int64_t n_kv_max_query, int ncols1) {
    return std::min(lim.kv_depth_max, int64_t(ncols1) * n_kv_max_query);
}

// rows x lists of indices, then one count list per list group and one chunk count per extra scan chunk
static inline size_t ggml_cuda_attn_kv_max_elems(int64_t n_rows, size_t n_lists, int32_t n_chunks) {
    return size_t(n_rows) * n_lists + n_lists * (1 + (n_chunks - 1));
}

// GGML_CUDA_SPARSE_SCAN_CHUNKS's chunk count for a mask of mask_ne0 columns (ggml_cuda_sparse_scan_chunks)
static inline int32_t ggml_cuda_attn_scan_chunks(int32_t env_chunks, int64_t mask_ne0, int64_t n_queries) {
    const int64_t iter = 256 * 8; // GGML_CUDA_SPARSE_SCAN_ITER
    if (env_chunks < 2 || n_queries < 1) {
        return 1;
    }
    int32_t n = std::min(env_chunks, 64);
    n = (int32_t) std::min<int64_t>(n, (mask_ne0 + iter - 1) / iter);
    return n < 2 ? 1 : n;
}

static inline int32_t ggml_cuda_attn_scan_chunks_for(const ggml_cuda_attn_limits & lim, int32_t env_chunks,
        int64_t mask_ne0, int64_t n_queries) {
    return ggml_cuda_attn_scan_chunks(env_chunks, std::max(mask_ne0, lim.kv_depth_max), n_queries);
}

// the KV split count dst_tmp / dst_tmp_meta are sized for: at least the launch's own parallel_blocks, and the
// most the selection loop below can pick at any depth up to the cache's capacity (it rises with ntiles_KV and
// stops once a wave is >=95% full, which is bounded by the wave's block count, not by the depth). The loop is the
// one in launch_fattn, run at the deepest ntiles_KV the cache can reach.
static inline int ggml_cuda_attn_parallel_blocks_max(const ggml_cuda_attn_limits & lim, int parallel_blocks,
        int ntiles_dst, int blocks_per_wave, int max_blocks_per_sm, int nbatch_fa) {
    if (lim.kv_depth_max <= lim.kv_depth || nbatch_fa <= 0 || blocks_per_wave <= 0) {
        return parallel_blocks; // no deeper KV can come (or no shape to size against): the launch's own choice
    }
    const int64_t ntiles_kv_max64 = (lim.kv_depth_max + nbatch_fa - 1) / nbatch_fa;
    const int ntiles_kv_max = ntiles_kv_max64 > INT32_MAX ? INT32_MAX : int(ntiles_kv_max64);
    const int t = std::max(1, ntiles_dst);

    int chosen = std::min(max_blocks_per_sm, ntiles_kv_max);
    if (chosen < 1) {
        chosen = 1;
    }
    int nwaves_best = 0;
    int efficiency_best = 0;
    for (int p = chosen; p <= ntiles_kv_max; ++p) {
        const int nblocks_total = t * p;
        const int nwaves = (nblocks_total + blocks_per_wave - 1) / blocks_per_wave;
        const int efficiency_percent = 100 * nblocks_total / (nwaves * blocks_per_wave);
        if (efficiency_best >= 95 && nwaves > nwaves_best) {
            break;
        }
        if (efficiency_percent > efficiency_best) {
            nwaves_best = nwaves;
            efficiency_best = efficiency_percent;
            chosen = p;
        }
    }
    return std::max(parallel_blocks, chosen);
}

static inline size_t ggml_cuda_attn_dst_tmp_elems(int blocks, size_t kqv_elems) {
    return size_t(blocks) * kqv_elems;
}

static inline size_t ggml_cuda_attn_dst_tmp_meta_elems(int blocks, size_t kqv_rows) {
    return size_t(blocks) * kqv_rows;
}

// stream-K's per-tile fixup meta: blocks x ncols x (2 + DV/2) float2
static inline size_t ggml_cuda_attn_stream_k_meta_elems(int blocks, int ncols, int dv) {
    return size_t(blocks) * ncols * (2 + dv / 2);
}

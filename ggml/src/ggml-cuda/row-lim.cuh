#pragma once

#include "common.cuh"

// One row of a row-limit mask (ggml_mask_row_lim): 1, 2 or 4 ints give up to two visible column ranges.
// Loaded once per row into registers; kernels test indices against it instead of reading mask values.
struct row_lim {
    int32_t lo0 = 0, hi0 = 0;
    int32_t lo1 = 0, hi1 = 0;

    __device__ __forceinline__ static int32_t cl(int32_t x, int32_t n) {
        return x < 0 ? 0 : x > n ? n : x;
    }

    __device__ __forceinline__ void load(const int32_t * p, int n_lim, int32_t n_kv) {
        lo1 = hi1 = 0;
        if (n_lim == 1) {
            lo0 = 0;
            hi0 = cl(p[0], n_kv);
        } else if (n_lim == 2) {
            lo0 = cl(p[0], n_kv);
            hi0 = cl(p[1], n_kv);
        } else {
            lo0 = cl(p[0], n_kv);
            hi0 = cl(p[1], n_kv);
            lo1 = cl(p[2], n_kv);
            hi1 = cl(p[3], n_kv);
            if (lo1 < lo0 || (lo1 == lo0 && hi1 < hi0)) {
                const int32_t tl = lo0, th = hi0;
                lo0 = lo1; hi0 = hi1;
                lo1 = tl;  hi1 = th;
            }
        }
    }

    __device__ __forceinline__ bool vis(int32_t i) const {
        return (i >= lo0 && i < hi0) || (i >= lo1 && i < hi1);
    }

    // 0: no column of [a, b) is visible, 1: the whole tile is visible, 2: boundary (some columns visible)
    __device__ __forceinline__ int tile(int32_t a, int32_t b) const {
        const bool any = (a < hi0 && b > lo0) || (a < hi1 && b > lo1);
        if (!any) {
            return 0;
        }
        const bool all = (lo0 <= a && b <= hi0) || (lo1 <= a && b <= hi1);
        return all ? 1 : 2;
    }
};

#pragma once

#include <stdint.h>

// Row-limit mask row decode (host): the nl ints at p hold up to two visible column ranges of
// [0, n_kv). Returns the number of normalised ranges written to lo/hi: clamped, sorted, disjoint.
static inline int ggml_row_lim_ranges(const int32_t * p, int nl, int64_t n_kv, int64_t lo[2], int64_t hi[2]) {
    int64_t l[2], h[2];
    int n = 0;
    if (nl == 1) {
        l[0] = 0;
        h[0] = p[0];
        n = 1;
    } else if (nl == 2) {
        l[0] = p[0];
        h[0] = p[1];
        n = 1;
    } else {
        l[0] = p[0];
        h[0] = p[1];
        l[1] = p[2];
        h[1] = p[3];
        n = 2;
    }
    for (int r = 0; r < n; ++r) {
        l[r] = l[r] < 0 ? 0 : l[r] > n_kv ? n_kv : l[r];
        h[r] = h[r] < 0 ? 0 : h[r] > n_kv ? n_kv : h[r];
    }
    if (n == 2 && (l[1] < l[0] || (l[1] == l[0] && h[1] < h[0]))) {
        int64_t tl = l[0], th = h[0];
        l[0] = l[1]; h[0] = h[1];
        l[1] = tl;   h[1] = th;
    }
    int nr = 0;
    if (h[0] > l[0]) {
        lo[nr] = l[0];
        hi[nr] = h[0];
        ++nr;
    }
    if (n == 2 && h[1] > l[1]) {
        if (nr == 1 && l[1] <= hi[0]) {
            if (h[1] > hi[0]) {
                hi[0] = h[1];
            }
        } else {
            lo[nr] = l[1];
            hi[nr] = h[1];
            ++nr;
        }
    }
    return nr;
}

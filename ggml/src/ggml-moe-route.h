#pragma once

// [moe-route] one row of ggml_moe_route, shared by the CPU and CUDA backends so both choose the same experts

#include <stdint.h>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define GGML_MOE_ROUTE_FN static __host__ __device__ __forceinline__
#else
#define GGML_MOE_ROUTE_FN static inline
#endif

// uni: bitmask of the union of every row's first oea_keep candidates, nullptr when OEA is off for this call
GGML_MOE_ROUTE_FN void ggml_moe_route_row(
        const int32_t * cand, int n_cand, const float * probs, int n_expert, const uint32_t * uni,
        int n_used, int oea_keep, float topp, int topp_min, bool norm, int32_t * ids_out, float * w_out) {
    int32_t ids[GGML_MOE_ROUTE_MAX_USED];
    float   w  [GGML_MOE_ROUTE_MAX_USED];
    int     n = 0;

    if (uni != nullptr) {
        for (int k = 0; k < oea_keep; ++k) {
            ids[n++] = cand[k];
        }
        for (int k = oea_keep; k < n_cand && n < n_used; ++k) {
            const int32_t e = cand[k];
            if (e >= 0 && e < n_expert && ((uni[e >> 5] >> (e & 31)) & 1u)) {
                ids[n++] = e;
            }
        }
        for (int k = oea_keep; k < n_cand && n < n_used; ++k) {
            const int32_t e = cand[k];
            bool taken = false;
            for (int j = 0; j < n; ++j) {
                taken = taken || ids[j] == e;
            }
            if (!taken) {
                ids[n++] = e;
            }
        }
    } else {
        for (int k = 0; k < n_used; ++k) {
            ids[n++] = cand[k];
        }
    }

    float sum = 0.0f;
    for (int k = 0; k < n_used; ++k) {
        w[k] = probs[ids[k]];
        sum += w[k];
    }
    if (norm) {
        const float inv = 1.0f / (sum + 1e-20f);
        for (int k = 0; k < n_used; ++k) {
            w[k] *= inv;
        }
        sum *= inv;
    }

    if (topp > 0.0f) {
        int ord[GGML_MOE_ROUTE_MAX_USED];
        for (int k = 0; k < n_used; ++k) {
            int j = k;
            while (j > 0 && w[ord[j - 1]] < w[k]) {
                ord[j] = ord[j - 1];
                --j;
            }
            ord[j] = k;
        }
        float acc  = 0.0f;
        int   keep = n_used;
        for (int r = 0; r < n_used; ++r) {
            acc += w[ord[r]];
            if (r + 1 >= topp_min && acc >= topp * sum) {
                keep = r + 1;
                break;
            }
        }
        if (keep < n_used && acc > 0.0f) {
            const float scale = sum / acc;
            for (int r = 0; r < keep; ++r) {
                w[ord[r]] *= scale;
            }
            for (int r = keep; r < n_used; ++r) {
                ids[ord[r]] = ids[ord[0]];
                w[ord[r]]   = 0.0f;
            }
        }
    }

    for (int k = 0; k < n_used; ++k) {
        if (ids_out != nullptr) {
            ids_out[k] = ids[k];
        }
        if (w_out != nullptr) {
            w_out[k] = w[k];
        }
    }
}

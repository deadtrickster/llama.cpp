#pragma once

#include "common-reduce.cuh"

// Sum of V values per lane over the 32 lanes. Lane l ends with the totals of elements
// l*V/32 .. l*V/32 + V/32 - 1 (V >= 32), or of element l >> (5 - log2 V) (V < 32). Every element is added in the
// same butterfly order whatever V, so a column's bits do not depend on the bucket.
template <int V, int S = 0>
static __device__ __forceinline__ void sk_reduce_scatter(float (&v)[V], const int lane) {
    static_assert(V >= 1 && (V & (V - 1)) == 0, "V");
    if constexpr (S < 5) {
        constexpr int o = 16 >> S;
        constexpr int n = V >> S;
        if constexpr (n >= 2) {
            const bool hi = (lane & o) != 0;
#pragma unroll
            for (int j = 0; j < n/2; ++j) {
                const float send = hi ? v[j] : v[j + n/2];
                const float keep = hi ? v[j + n/2] : v[j];
                v[j] = keep + ggml_cuda_shfl_xor(send, o, 32);
            }
        } else {
            v[0] += ggml_cuda_shfl_xor(v[0], o, 32);
        }
        sk_reduce_scatter<V, S + 1>(v, lane);
    }
}

// element index of value j of lane after sk_reduce_scatter<V>
template <int V>
static __device__ __forceinline__ int sk_reduced_index(const int lane, const int j) {
    if constexpr (V >= 32) {
        return lane*(V/32) + j;
    } else {
        constexpr int shift = V == 1 ? 5 : V == 2 ? 4 : V == 4 ? 3 : V == 8 ? 2 : 1;
        return lane >> shift;
    }
}

// whether lane writes after sk_reduce_scatter<V>: one lane per element
template <int V>
static __device__ __forceinline__ bool sk_reduced_writer(const int lane) {
    if constexpr (V >= 32) {
        return true;
    } else {
        constexpr int mask = 32/V - 1;
        return (lane & mask) == 0;
    }
}

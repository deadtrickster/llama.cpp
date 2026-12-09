// strata-moe.cu - Strata's prompt MoE GEMM for RDNA3.5, ported into ggml's MUL_MAT_ID.
//
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
//
// Ported from Strata 3f72fa282604d2405e00a73c928c5076bc0c0df0 (MIT):
//   engine/src/prefill/moe_fused_iq.cu
//     :2075-2183  the gfx11 WMMA helpers (fragment types, nw_barrier, nw_wmma)
//     :2184       native_w11_kernel - the int8 matrix-core GEMM (this file's strata_moe_w11_kernel,
//                 its GU=false form: 128 weight rows against a 64-row tile, FP32 rows out)
//     :269        quant_act_nat_kernel - the int8 activation record
//     :455-745    load_unit / convert - the per-format decode to int8 codes plus scales
//     :257-266    the grouping tables
//   engine/src/prefill/moe_fused.cu:117-205, 744-760 - count / block_excl_sum / scan / place
//
// The arithmetic, the tile shape, the LDS staging and the activation record are Strata's.  Only
// what a ggml MUL_MAT_ID needs changed: K, M and the strides are run-time instead of the compiled
// expert geometry, one launch covers all experts instead of a range, and the slot record names the
// output column as well as the activation row (ids may be a strided view and src1 broadcast over
// the slots).  Strata's GU instance (gate and up rows interleaved, SwiGLU, H as int8) is not here:
// the graph runs gate, up and down as three separate MUL_MAT_IDs.
//
// This is the route Strata itself took for darwin's experts on gfx1151 Linux with
// STRATA_PF_FUSED=1 STRATA_PF_FUSED_KQ=1 and no STRATA_PF_F16 (STATE.md): Q4_K / Q5_K gate/up and
// Q5_1 down on native_w11_kernel.  The Q8_0 down's F16 kernel (native_f16_kernel, which Strata
// takes through q8d_f16_default) is not ported here, so that type keeps MMQ.

#include "strata-moe.cuh"

#if defined(GGML_USE_HIP)

#include "common-arch.cuh"
#include "common-context.cuh"
#include "ggml-impl.h"
#include "ggml-common.h"

#include <algorithm>

#define STRATA_MOE_MAGIC   0x4B400000     // the bits of 1.5 * 2^23 (moe_fused_iq.cu:112)
#define STRATA_MOE_MAGICF  12582912.0f
#define STRATA_MOE_AB      80             // activation bytes per 64 values: 64 codes, {d0,d1}, {sum0,sum1}
#define STRATA_MOE_WLD     80             // bytes per decoded weight row of a stage: 64 int8 + 16
#define STRATA_MOE_TILE    64             // kTileRows: rows a tile holds
#define STRATA_MOE_ROWS    128            // NW_ROWS: weight rows per work item
#define STRATA_MOE_THREADS 256            // NW_THREADS: 8 waves, 4 weight bands x 2 tile bands

// The device bodies exist for RDNA3.5 only, which is what the host gate admits.  In the host pass
// the macro is on so the declarations and the launches compile (Strata's own pattern, moe_f16_common.cuh:24);
// on another device arch the body is a trap, which the host gate never reaches.
#if defined(__gfx1150__) || defined(__gfx1151__)
#define STRATA_MOE_W11 1
#elif !defined(__HIP_DEVICE_COMPILE__)
#define STRATA_MOE_W11 1
#else
#define STRATA_MOE_W11 0
#endif

// __host__ __device__ so the host checks and the device decode read the same table
// (moe_fused_iq.cu:198-207, for the formats Strata's gfx11 route takes and Q5_0 / IQ4_NL).
static __device__ __host__ constexpr int strata_moe_block_bytes(int t) {
    return t == GGML_TYPE_Q4_K ? 144 : t == GGML_TYPE_Q5_K ? 176 : t == GGML_TYPE_Q5_0 ? 22
         : t == GGML_TYPE_Q5_1 ? 24  : t == GGML_TYPE_Q8_0 ? 34 : t == GGML_TYPE_IQ4_NL ? 18 : 0;
}

static __device__ __host__ constexpr int strata_moe_raw_words(int t) {
    return t == GGML_TYPE_Q4_K ? 10 : t == GGML_TYPE_Q5_K ? 18 : t == GGML_TYPE_Q5_0 ? 6
         : t == GGML_TYPE_Q5_1 ? 6  : t == GGML_TYPE_Q8_0 ? 9 : t == GGML_TYPE_IQ4_NL ? 5 : 0;
}

// the formats whose weights are 256-value super-blocks (w = d*sc*q - dmin*mn) rather than 32
static __device__ __host__ constexpr bool strata_moe_b256(int t) {
    return t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K;
}

// the formats with a minimum term, which read the activation codes' sums (has_min, :204)
static __device__ __host__ constexpr bool strata_moe_has_min(int t) {
    return t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K || t == GGML_TYPE_Q5_1;
}

static __device__ __host__ constexpr bool strata_moe_takes_type(int t) {
    return strata_moe_block_bytes(t) != 0;
}

// ---- the grouping (moe_fused.cu:117-205) ----

struct strata_moe_tables {
    int32_t * cnt, * off, * fill, * ts;   // per expert: rows, first row (E+1), placement cursor, first tile (E+1)
    int2    * tiles;                      // {expert, first row}, in expert order
};

static size_t strata_moe_tiles_at(int n_expert) {
    return ((size_t) (4 * n_expert + 2) * 4 + 15) / 16 * 16;
}

static strata_moe_tables strata_moe_tables_at(void * scratch, int n_expert) {
    int32_t * p = (int32_t *) scratch;
    return { p, p + n_expert, p + 2 * n_expert + 1, p + 3 * n_expert + 1,
             (int2 *) ((uint8_t *) scratch + strata_moe_tiles_at(n_expert)) };
}

// one thread per (slot, token) pair. Strata reads ids as one flat array of n*k entries
// (moe_fused.cu:117); ggml's ids may be a view, so the pair's address carries its row stride.
__global__ void strata_moe_count_kernel(const int32_t * __restrict__ ids, int n_used, int n_tokens, int si1,
                                        int E, int32_t * __restrict__ cnt) {
    extern __shared__ int32_t hist[];
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        hist[e] = 0;
    }
    __syncthreads();
    const int64_t n = (int64_t) n_used * n_tokens;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const int e = ids[(int) (i % n_used) + (int) (i / n_used) * si1];
        if ((unsigned) e < (unsigned) E) {
            atomicAdd(&hist[e], 1);
        }
    }
    __syncthreads();
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        if (hist[e]) {
            atomicAdd(&cnt[e], hist[e]);
        }
    }
}

// exclusive prefix sum over the block (blockDim a multiple of 32); *total = the block's sum
__device__ static int strata_moe_block_excl_sum(int v, int * total, int * sh) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffull, x, o);
        if (lane >= o) {
            x += y;
        }
    }
    if (lane == 31) {
        sh[w] = x;
    }
    __syncthreads();
    if (w == 0) {
        int s = lane < nw ? sh[lane] : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffull, s, o);
            if (lane >= o) {
                s += y;
            }
        }
        sh[lane] = s;
    }
    __syncthreads();
    const int r = x - v + (w > 0 ? sh[w - 1] : 0);
    *total = sh[nw - 1];
    __syncthreads();   // sh is reused by the next call
    return r;
}

// one block, a thread per expert (E <= 1024)
__global__ void strata_moe_scan_kernel(strata_moe_tables tb, int E) {
    __shared__ int sh[32];
    const int e = threadIdx.x;
    const int c = e < E ? tb.cnt[e] : 0, nt = (c + STRATA_MOE_TILE - 1) / STRATA_MOE_TILE;
    int rows = 0, tiles = 0;
    const int o = strata_moe_block_excl_sum(c, &rows, sh), to = strata_moe_block_excl_sum(nt, &tiles, sh);
    if (e < E) {
        tb.off[e] = o;
        tb.fill[e] = o;
        tb.ts[e] = to;
        for (int i = 0; i < nt; ++i) {
            tb.tiles[to + i] = make_int2(e, o + i * STRATA_MOE_TILE);
        }
    }
    if (e == 0) {
        tb.off[E] = rows;
        tb.ts[E] = tiles;
    }
}

// A slot whose expert id is out of range names no matrix (ggml's -1): it is placed nowhere and
// strata_moe_zero_skipped_kernel zeroes its output column.
__global__ void strata_moe_place_kernel(const int32_t * __restrict__ ids, int n_used, int n_tokens, int si1, int E,
                                        strata_moe_tables tb, int32_t * __restrict__ scol, int32_t * __restrict__ sact,
                                        int act_e, int act_t) {
    const int64_t n = (int64_t) n_used * n_tokens;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const int es = (int) (i % n_used);
    const int t  = (int) (i / n_used);
    const int e  = ids[es + t * si1];
    if ((unsigned) e >= (unsigned) E) {
        return;
    }
    const int p = atomicAdd(&tb.fill[e], 1);
    scol[p] = es + t * n_used;             // the MUL_MAT_ID output column of this slot
    sact[p] = es * act_e + t * act_t;      // its activation row (the broadcast src1 has one per token)
}

__global__ void strata_moe_zero_skipped_kernel(const int32_t * __restrict__ ids, int n_used, int n_tokens, int si1,
                                               int E, int64_t m, float * __restrict__ dst) {
    const int64_t n = (int64_t) n_used * n_tokens;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const int es = (int) (i % n_used);
    const int t  = (int) (i / n_used);
    const int e  = ids[es + t * si1];
    if ((unsigned) e < (unsigned) E) {
        return;
    }
    float * d = dst + i * m;   // i is the flat slot index, which is the output column of a contiguous dst
    for (int64_t j = threadIdx.x; j < m; j += blockDim.x) {
        d[j] = 0.0f;
    }
}

// ---- the activation record (moe_fused_iq.cu:269-295): one warp per 64 values ----
__global__ void strata_moe_quant_act_kernel(const float * __restrict__ x, int64_t nblk, int64_t sx,
                                            uint8_t * __restrict__ xa) {
    const int lane = threadIdx.x & 31;
    const int64_t warps_per_blk = (int64_t) (blockDim.x / 32);
    const int64_t stride = (int64_t) gridDim.x * warps_per_blk;
    for (int64_t w = (int64_t) blockIdx.x * warps_per_blk + threadIdx.x / 32; w < nblk; w += stride) {
        const float r0 = x[w * sx + lane], r1 = x[w * sx + 32 + lane];
        const float v0 = isfinite(r0) ? r0 : 0.0f, v1 = isfinite(r1) ? r1 : 0.0f;
        float a0 = fabsf(v0), a1 = fabsf(v1);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            a0 = fmaxf(a0, __shfl_xor_sync(0xffffffffull, a0, o));
            a1 = fmaxf(a1, __shfl_xor_sync(0xffffffffull, a1, o));
        }
        uint8_t * out = xa + w * STRATA_MOE_AB;
        const int c0 = (a0 > 0.0f && isfinite(a0)) ? max(-127, min(127, __float2int_rn(v0 * (127.0f / a0)))) : 0;
        const int c1 = (a1 > 0.0f && isfinite(a1)) ? max(-127, min(127, __float2int_rn(v1 * (127.0f / a1)))) : 0;
        out[lane] = (uint8_t) (int8_t) c0;
        out[32 + lane] = (uint8_t) (int8_t) c1;
        int s0 = c0, s1 = c1;   // the codes' sums per 32 values (the formats with a minimum read them)
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            s0 += __shfl_xor_sync(0xffffffffull, s0, o);
            s1 += __shfl_xor_sync(0xffffffffull, s1, o);
        }
        if (lane == 0) {
            *(float4 *) (out + 64) = make_float4(isfinite(a0) ? a0 / 127.0f : 0.0f,
                                                 isfinite(a1) ? a1 / 127.0f : 0.0f, (float) s0, (float) s1);
        }
    }
}

#if STRATA_MOE_W11

typedef int   strata_moe_i4 __attribute__((ext_vector_type(4)));
typedef int   strata_moe_i8 __attribute__((ext_vector_type(8)));
typedef uint4 strata_moe_frag;
typedef strata_moe_i4 strata_moe_ab;

static __device__ __forceinline__ strata_moe_ab strata_moe_v(uint4 v) {
    return strata_moe_ab{ (int) v.x, (int) v.y, (int) v.z, (int) v.w };
}

// Workgroup barrier with the LDS wait written out (moe_fused_iq.cu:2150, after libstrix's barrier(),
// asf0/libstrix, MIT): in WGP mode the compiler may drop the s_waitcnt before __syncthreads()'s
// s_barrier (llvm/llvm-project#220357), so a read after the barrier can overtake another wave's store.
static __device__ __forceinline__ void strata_moe_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_waitcnt(0x7 | (0x3f << 10));   // gfx11 simm16: lgkmcnt(0) only
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

static __device__ __forceinline__ strata_moe_i8 strata_moe_wmma(strata_moe_ab a, strata_moe_ab b, strata_moe_i8 c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
}

static __device__ __forceinline__ float strata_moe_dotf(int d) {
    return __int_as_float(d) - STRATA_MOE_MAGICF;
}

static __device__ __forceinline__ uint32_t strata_moe_ld16(const uint8_t * p) {
    return *(const uint16_t *) p;
}

static __device__ __forceinline__ uint32_t strata_moe_ld32(const uint8_t * p) {
    return strata_moe_ld16(p) | (strata_moe_ld16(p + 2) << 16);
}

static __device__ __forceinline__ uint32_t strata_moe_ld32a(const uint8_t * p) {
    return ((uintptr_t) p & 3) == 0 ? *(const uint32_t *) p : strata_moe_ld32(p);
}

static __device__ __forceinline__ float strata_moe_half_at(uint32_t w) {
    return __half2float(__ushort_as_half((unsigned short) w));
}

// 8 nibbles of q4 through a 16-entry int8 table (4 words): the low nibbles' values in .x, the
// high ones' in .y (moe_fused_iq.cu:503, the gfx form with the byte permute as the selector)
static __device__ __forceinline__ uint32_t strata_moe_table16_one(uint32_t x, const uint32_t (&t)[4]) {
    const uint32_t p = x & 0x07070707u;
    const uint32_t a = __builtin_amdgcn_perm(t[1], t[0], p), b = __builtin_amdgcn_perm(t[3], t[2], p);
    return __builtin_amdgcn_perm(b, a, ((x >> 1) & 0x04040404u) | 0x03020100u);
}

static __device__ __forceinline__ void strata_moe_table16(uint32_t q4, const uint32_t (&t)[4], uint32_t & lo,
                                                          uint32_t & hi) {
    lo = strata_moe_table16_one(q4, t);
    hi = strata_moe_table16_one(q4 >> 4, t);
}

// Raw bytes of sub-block ib of the block at bp (moe_fused_iq.cu:533, the ported formats)
template <int T, int NW>
static __device__ __forceinline__ void strata_moe_load_unit(const uint8_t * bp, int ib, uint32_t (&w)[NW]) {
    static_assert(NW >= strata_moe_raw_words(T), "raw words");
    if constexpr (T == GGML_TYPE_Q4_K || T == GGML_TYPE_Q5_K) {
        // qs: the 32 bytes of the sub-block pair (ib / 2), the nibble chosen in convert; w[8] = d | dmin << 16;
        // w[9]: the scale/min bytes (get_scale_min_k4's: ib < 4: sc[ib], sc[ib + 4]; else sc[ib + 4], sc[ib - 4],
        // sc[ib]), ib << 24
        constexpr int QS = T == GGML_TYPE_Q4_K ? 16 : 48;
        const uint8_t * q = bp + QS + 32 * (ib >> 1);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            w[k] = strata_moe_ld32a(q + 4 * k);
        }
        w[8] = strata_moe_ld32a(bp);
        const uint8_t * sc = bp + 4;
        w[9] = ib < 4 ? (uint32_t) sc[ib] | ((uint32_t) sc[ib + 4] << 8)
                      : (uint32_t) sc[ib + 4] | ((uint32_t) sc[ib - 4] << 8) | ((uint32_t) sc[ib] << 16);
        w[9] |= (uint32_t) ib << 24;
        if constexpr (T == GGML_TYPE_Q5_K) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                w[10 + k] = strata_moe_ld32a(bp + 16 + 4 * k);   // qh
            }
        }
    } else if constexpr (T == GGML_TYPE_Q5_0) {   // d, qh, qs[16] (22 bytes: 2-byte aligned only)
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            w[k] = strata_moe_ld32(bp + 6 + 4 * k);
        }
        w[4] = strata_moe_ld32(bp + 2);
        w[5] = strata_moe_ld16(bp);
    } else if constexpr (T == GGML_TYPE_Q5_1) {   // d, m, qh, qs[16]
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            w[k] = strata_moe_ld32a(bp + 8 + 4 * k);
        }
        w[4] = strata_moe_ld32a(bp + 4);
        w[5] = strata_moe_ld32a(bp);
    } else if constexpr (T == GGML_TYPE_Q8_0) {   // d, qs[32]
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            w[k] = strata_moe_ld32(bp + 2 + 4 * k);
        }
        w[8] = strata_moe_ld16(bp);
    } else {   // IQ4_NL
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            w[k] = strata_moe_ld32(bp + 2 + 4 * k);
        }
        w[4] = strata_moe_ld16(bp);
    }
}

// The sub-block's codes as int8 (q[8], four bytes each) and its two scales (w = s0*q + s1),
// per 32 values (moe_fused_iq.cu:676).  No format ported here has a scale per 16 values.
template <int T>
static __device__ __forceinline__ void strata_moe_convert(const uint32_t (&w)[strata_moe_raw_words(T)],
                                                          const uint32_t (&kv)[4], uint32_t (&q)[8],
                                                          float & s0, float & s1) {
    if constexpr (T == GGML_TYPE_Q4_K || T == GGML_TYPE_Q5_K) {
        const int ib = (int) (w[9] >> 24), sh = 4 * (ib & 1);
        uint32_t sc, mn;
        if (ib < 4) {
            sc = w[9] & 63; mn = (w[9] >> 8) & 63;
        } else {
            sc = ((w[9] & 0xF) | (((w[9] >> 8) & 0xC0) >> 2));            // sc[ib+4] & 15 | (sc[ib-4] >> 6) << 4
            mn = (((w[9]) >> 4) & 0xF) | (((w[9] >> 16) & 0xC0) >> 2);    // sc[ib+4] >> 4 | (sc[ib] >> 6) << 4
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            q[k] = (w[k] >> sh) & 0x0F0F0F0Fu;
            if constexpr (T == GGML_TYPE_Q5_K) {
                q[k] |= ((w[10 + k] >> ib) & 0x01010101u) << 4;
            }
        }
        s0 = strata_moe_half_at(w[8]) * (float) sc;
        s1 = -(strata_moe_half_at(w[8] >> 16) * (float) mn);
    } else if constexpr (T == GGML_TYPE_Q5_0) {   // w = d (q - 16): the signed codes, no minimum
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t lo = ((w[4] >> (4 * k)) & 0xF) * 0x00204081u, hi = ((w[4] >> (16 + 4 * k)) & 0xF) * 0x00204081u;
            const uint32_t a = (w[k] & 0x0F0F0F0Fu) | ((lo & 0x01010101u) << 4);
            const uint32_t b = ((w[k] >> 4) & 0x0F0F0F0Fu) | ((hi & 0x01010101u) << 4);
            q[k]     = ((a | 0x80808080u) - 0x10101010u) ^ 0x80808080u;   // a byte a in 0..31 -> the int8 a - 16
            q[4 + k] = ((b | 0x80808080u) - 0x10101010u) ^ 0x80808080u;
        }
        s0 = s1 = strata_moe_half_at(w[5]);
    } else if constexpr (T == GGML_TYPE_Q5_1) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t lo = ((w[4] >> (4 * k)) & 0xF) * 0x00204081u, hi = ((w[4] >> (16 + 4 * k)) & 0xF) * 0x00204081u;
            q[k]     = (w[k] & 0x0F0F0F0Fu) | ((lo & 0x01010101u) << 4);
            q[4 + k] = ((w[k] >> 4) & 0x0F0F0F0Fu) | ((hi & 0x01010101u) << 4);
        }
        s0 = strata_moe_half_at(w[5]);
        s1 = strata_moe_half_at(w[5] >> 16);
    } else if constexpr (T == GGML_TYPE_Q8_0) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            q[k] = w[k];
        }
        s0 = s1 = strata_moe_half_at(w[8]);
    } else {   // IQ4_NL: the 16-value code table through the byte permute
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            strata_moe_table16(w[k], kv, q[k], q[4 + k]);
        }
        s0 = s1 = strata_moe_half_at(w[4]);
    }
}

// Strata's native_w11_kernel (moe_fused_iq.cu:2184) in its GU=false form: one work item is 128
// weight rows against one 64-row tile, 8 waves (4 weight bands x 2 tile bands), two WMMA tiles each.
// The weight row's 32-value sub-block is decoded to int8 in LDS per stage; the activations are read
// by each lane straight from the int8 record, and every 32-value dot starts from MAGIC so that
// dotf() converts the int32 to float exactly.
template <int WT>
__global__ void __launch_bounds__(STRATA_MOE_THREADS) __attribute__((amdgpu_waves_per_eu(1)))
strata_moe_w11_kernel(const uint8_t * __restrict__ w, const int64_t w_expert, const int64_t w_row,
                      const uint8_t * __restrict__ act, const int act_ld,
                      const int32_t * __restrict__ scol, const int32_t * __restrict__ sact,
                      float * __restrict__ dst, const int64_t dst_col,
                      const strata_moe_tables tb, const int n_expert, const int nstages, const int nfb) {
#if !STRATA_MOE_W11
    // Built for another arch: the host gate only admits RDNA3.5, where the body below is compiled.
    __builtin_trap();
#else
    constexpr int    BS      = strata_moe_block_bytes(WT);
    constexpr bool   K256    = strata_moe_b256(WT);
    constexpr bool   HAS_MIN = strata_moe_has_min(WT);
    constexpr int    RAW     = strata_moe_raw_words(WT);

    __shared__ __align__(16) uint8_t wtbuf[2 * STRATA_MOE_ROWS * STRATA_MOE_WLD];
    uint8_t (*wt)[STRATA_MOE_ROWS][STRATA_MOE_WLD] = reinterpret_cast<uint8_t(*)[STRATA_MOE_ROWS][STRATA_MOE_WLD]>(wtbuf);
    __shared__ __align__(16) float  ws[2][STRATA_MOE_ROWS][4];      // their scales per 16 values
    __shared__ int sact_l[STRATA_MOE_TILE];
    __shared__ int sdst_l[STRATA_MOE_TILE];

    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wm = wave & 3, wn = wave >> 2, l16 = lane & 15, hi = lane >> 4;

    uint32_t kv[4] = { 0, 0, 0, 0 };
    if constexpr (WT == GGML_TYPE_IQ4_NL) {
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            kv[k >> 2] |= (uint32_t) (uint8_t) kvalues_iq4nl[k] << (8 * (k & 3));
        }
    }

    const int ur = tid >> 1, uj = tid & 1;               // this thread's decode unit: row ur, sub-block uj
    const int t0 = tb.ts[0], nwork = tb.ts[n_expert] * nfb;

    for (int wi = blockIdx.x; wi < nwork; wi += gridDim.x) {
        const int2 tl = tb.tiles[t0 + wi / nfb];
        const int fb = wi % nfb, e = tl.x, row0 = tl.y, nrows = min(STRATA_MOE_TILE, tb.off[e + 1] - row0);
        const uint8_t * wrow = w + (int64_t) e * w_expert + (int64_t) (fb * STRATA_MOE_ROWS + ur) * w_row;
        // a 256-value super-block spans four stages, a 32-value block one sub-block
        auto unit = [&](int s) -> const uint8_t * {
            return K256 ? wrow + (s >> 2) * BS : wrow + (2 * s + uj) * BS;
        };
        auto sub = [&](int s) { return K256 ? 2 * (s & 3) + uj : uj; };
        auto put = [&](const uint32_t (&raw)[RAW], int buf) {
            uint32_t q[8];
            float s0, s1;
            strata_moe_convert<WT>(raw, kv, q, s0, s1);
            uint4 * d = (uint4 *) &wt[buf][ur][32 * uj];
            d[0] = make_uint4(q[0], q[1], q[2], q[3]);
            d[1] = make_uint4(q[4], q[5], q[6], q[7]);
            *(float2 *) &ws[buf][ur][2 * uj] = make_float2(s0, s1);
        };

        __syncthreads();                                          // the previous item is done with the buffers
        if (tid < STRATA_MOE_TILE) {
            const int r = row0 + min(tid, nrows - 1);             // rows past the tile's end repeat its last one
            sact_l[tid] = sact[r];
            sdst_l[tid] = scol[r];
        }
        uint32_t raw[RAW] = {};
        strata_moe_load_unit<WT>(unit(0), sub(0), raw);
        put(raw, 0);
        if (nstages > 1) {
            strata_moe_load_unit<WT>(unit(1), sub(1), raw);
        }
        __syncthreads();                                          // sact_l, sdst_l

        const bool on = 32 * wn < nrows;
        const uint8_t * brow[2];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            brow[nt] = act + (int64_t) sact_l[32 * wn + 16 * nt + l16] * act_ld;
        }
        float acc[2][2][8];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[mt][nt][i] = 0.0f;
                }
            }
        }
        strata_moe_frag bq[2][4];      // B per 16-value k-step: bq[nt][2h + kk] = k 32h + 16kk ..
        float2 bx[2], bsum[2];         // the activation scales, and the codes' sums per 32 values
        auto fetch_b = [&](int s, strata_moe_frag (&q)[2][4], float2 (&x)[2], float2 (&sm)[2]) {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const uint4 * p = reinterpret_cast<const uint4 *>(brow[nt] + s * STRATA_MOE_AB);
                q[nt][0] = p[0]; q[nt][1] = p[1]; q[nt][2] = p[2]; q[nt][3] = p[3];
                x[nt] = *reinterpret_cast<const float2 *>(brow[nt] + s * STRATA_MOE_AB + 64);
                if constexpr (HAS_MIN) {
                    sm[nt] = *reinterpret_cast<const float2 *>(brow[nt] + s * STRATA_MOE_AB + 72);
                } else {
                    sm[nt] = make_float2(0.0f, 0.0f);
                }
            }
        };
        if (on) {
            fetch_b(0, bq, bx, bsum);
        }
        for (int s = 0; s < nstages; ++s) {
            strata_moe_barrier();                                 // stage s's weights are in buffer s & 1
            strata_moe_frag nbq[2][4];
            float2 nbx[2], nbsum[2];
            if (on && s + 1 < nstages) {
                fetch_b(s + 1, nbq, nbx, nbsum);
            }
            if (on) {
                const int bf = s & 1;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        const int rb = 32 * wm + 16 * mt;
                        const uint4 * ap = reinterpret_cast<const uint4 *>(&wt[bf][rb + l16][32 * h]);
                        const strata_moe_ab A0 = strata_moe_v(ap[0]), A1 = strata_moe_v(ap[1]);
                        float w0[8], w1[8];
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float2 sw = *reinterpret_cast<const float2 *>(&ws[bf][rb + 2 * i + hi][2 * h]);
                            w0[i] = sw.x; w1[i] = sw.y;
                        }
#pragma unroll
                        for (int nt = 0; nt < 2; ++nt) {
                            const float dx = h ? bx[nt].y : bx[nt].x;
                            const strata_moe_ab B0 = strata_moe_v(bq[nt][2 * h]), B1 = strata_moe_v(bq[nt][2 * h + 1]);
                            const strata_moe_i8 m = strata_moe_i8{ STRATA_MOE_MAGIC, STRATA_MOE_MAGIC, STRATA_MOE_MAGIC,
                                                                   STRATA_MOE_MAGIC, STRATA_MOE_MAGIC, STRATA_MOE_MAGIC,
                                                                   STRATA_MOE_MAGIC, STRATA_MOE_MAGIC };
                            const strata_moe_i8 d = strata_moe_wmma(A1, B1, strata_moe_wmma(A0, B0, m));
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                acc[mt][nt][i] = fmaf(w0[i] * dx, strata_moe_dotf(d[i]), acc[mt][nt][i]);
                                if constexpr (HAS_MIN) {
                                    acc[mt][nt][i] = fmaf(w1[i] * dx, h ? bsum[nt].y : bsum[nt].x, acc[mt][nt][i]);
                                }
                            }
                        }
                    }
                }
            }
            if (s + 1 < nstages) {
                put(raw, (s + 1) & 1);                            // the other buffer: its readers passed this barrier
                // (the next stage's first barrier orders these writes: strata_moe_barrier waits for them explicitly)
                if (s + 2 < nstages) {
                    strata_moe_load_unit<WT>(unit(s + 2), sub(s + 2), raw);
                }
                if (on) {
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        bx[nt] = nbx[nt];
                        bsum[nt] = nbsum[nt];
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            bq[nt][j] = nbq[nt][j];
                        }
                    }
                }
            }
        }
        // the output rows: Strata's down epilogue (moe_fused_iq.cu:2420), into the MUL_MAT_ID column
        // the slot was placed in instead of a dense row of the FP32 H image.
        if (on) {
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int r = 32 * wn + 16 * nt + l16;
                    if (r < nrows) {
                        float * d = dst + (int64_t) sdst_l[r] * dst_col + fb * STRATA_MOE_ROWS + 32 * wm + 16 * mt + hi;
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            d[2 * i] = acc[mt][nt][i];
                        }
                    }
                }
            }
        }
    }
#endif // !STRATA_MOE_W11
}

#endif // STRATA_MOE_W11

// ---- host ----

static int ggml_cuda_strata_moe_flag() {
    static const int on = []() {
        const char * env = getenv("GGML_HIP_STRATA_MOE");
        return env != nullptr && env[0] == '1';
    }();
    return on;
}

// One line per shape the first time the kernel is launched for it: the dispatch proof a test reads.
static void ggml_cuda_strata_moe_said(const ggml_tensor * dst) {
    static int64_t seen[16];
    static int     n_seen = 0;
    const int64_t  key = (int64_t) dst->src[0]->type * 0x1000000000000ll
                       + dst->src[0]->ne[0] * 0x1000000ll + dst->src[0]->ne[1] * 0x1000ll + dst->src[1]->ne[2];
    for (int i = 0; i < n_seen; ++i) {
        if (seen[i] == key) {
            return;
        }
    }
    if (n_seen < 16) {
        seen[n_seen++] = key;
    }
    GGML_LOG_INFO("strata-moe: MUL_MAT_ID on the ported kernel: type %s, k = %d, m = %d, %d experts, %d of them used,"
                  " %d tokens\n", ggml_type_name(dst->src[0]->type), (int) dst->src[0]->ne[0], (int) dst->src[0]->ne[1],
                  (int) dst->src[0]->ne[2], (int) dst->src[2]->ne[0], (int) dst->src[1]->ne[2]);
}

bool ggml_cuda_strata_moe_ok(const ggml_tensor * dst, int cc) {
    if (!ggml_cuda_strata_moe_flag()) {
        return false;
    }
    if (!GGML_CUDA_CC_IS_RDNA3_5(cc)) {
        return false;   // the device bodies are compiled for RDNA3.5 only
    }

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    if (dst->src[3] != nullptr || dst->src[4] != nullptr) {
        return false;   // a weight or activation scale is not folded into this epilogue
    }
    if (dst->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) {
        return false;
    }
    if (!strata_moe_takes_type(src0->type)) {
        return false;
    }
    if (src0->ne[3] != 1 || src1->ne[3] != 1) {
        return false;
    }

    const int64_t K = src0->ne[0], M = src0->ne[1], E = src0->ne[2];
    const int64_t n_used = ids->ne[0], n_tokens = src1->ne[2];

    // a work item is 128 weight rows and a stage 64 values of K; a 256-value block row needs whole
    // super-blocks, and the grouping is one block with a thread per expert
    if (K % 64 != 0 || M % 128 != 0 || (strata_moe_b256(src0->type) && K % 256 != 0)) {
        return false;
    }
    if (E < 1 || E > 1024 || n_used < 1 || n_tokens < 1) {
        return false;
    }
    if (src1->ne[0] != K || ids->ne[1] != n_tokens) {
        return false;
    }
    // src1 is either the layer input, one row per token (gate and up), or one row per slot (down)
    if (src1->ne[1] != 1 && src1->ne[1] != n_used) {
        return false;
    }
    if (src1->nb[1] != (int64_t) K * 4 || src1->nb[2] != (int64_t) src1->ne[1] * src1->nb[1]) {
        return false;
    }
    if (ids->nb[0] != 4) {
        return false;
    }
    if (dst->nb[0] != 4 || dst->nb[1] != M * 4 || dst->nb[2] != (int64_t) dst->ne[1] * dst->nb[1]) {
        return false;   // the epilogue writes a column as one contiguous run of rows
    }
    // prefill-sized: below this the tile machinery (a 64-row tile per work item) loses to MMVQ / MMQ
    if (n_used * n_tokens < 256 || n_used * n_tokens < 2 * E) {
        return false;
    }
    return ggml_is_contiguous(src0) || (src0->nb[0] == ggml_type_size(src0->type) && src0->nb[1] % 16 == 0);
}

void ggml_cuda_mul_mat_id_strata(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    const int64_t K = src0->ne[0], M = src0->ne[1], E = src0->ne[2];
    const int64_t n_used = ids->ne[0], n_tokens = src1->ne[2];
    const int64_t n_rows = n_used * n_tokens;             // the routed rows, the bound on the tiles
    const int64_t n_act  = src1->ne[1] * n_tokens;        // activation rows: one per token if src1 is broadcast
    const int     nstages = (int) (K / 64);
    const int     nfb     = (int) (M / STRATA_MOE_ROWS);  // work items per tile
    const int     si1     = (int) (ids->nb[1] / 4);

    cudaStream_t stream = ctx.stream();
    const int    sms    = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;

    const size_t tables_bytes = strata_moe_tiles_at((int) E) + ((size_t) ((n_rows + STRATA_MOE_TILE - 1) / STRATA_MOE_TILE) + E) * sizeof(int2);
    const size_t src_bytes    = 2 * (size_t) n_rows * sizeof(int32_t);
    const size_t act_bytes    = (size_t) n_act * nstages * STRATA_MOE_AB;

    ggml_cuda_pool_alloc<uint8_t> buf(ctx.pool(), tables_bytes + src_bytes + act_bytes);
    uint8_t * scratch = buf.ptr;
    int32_t * scol    = (int32_t *) (scratch + tables_bytes);
    int32_t * sact    = scol + n_rows;
    uint8_t * xa      = (uint8_t *) (sact + n_rows);

    const strata_moe_tables tb = strata_moe_tables_at(scratch, (int) E);
    CUDA_CHECK(cudaMemsetAsync(tb.cnt, 0, (size_t) E * sizeof(int32_t), stream));

    {
        const unsigned nb = (unsigned) std::min<int64_t>((n_rows + 1023) / 1024, 4l * std::max(sms, 1));
        strata_moe_count_kernel<<<nb, 1024, (size_t) E * sizeof(int32_t), stream>>>(
            (const int32_t *) ids->data, (int) n_used, (int) n_tokens, si1, (int) E, tb.cnt);
    }
    strata_moe_scan_kernel<<<1, (unsigned) ((E + 31) / 32 * 32), 0, stream>>>(tb, (int) E);
    strata_moe_place_kernel<<<(unsigned) ((n_rows + 255) / 256), 256, 0, stream>>>(
        (const int32_t *) ids->data, (int) n_used, (int) n_tokens, si1, (int) E, tb, scol, sact,
        /*act_e =*/ src1->ne[1] == 1 ? 0 : 1, /*act_t =*/ (int) src1->ne[1]);
    strata_moe_zero_skipped_kernel<<<(unsigned) ((n_rows + 255) / 256), 256, 0, stream>>>(
        (const int32_t *) ids->data, (int) n_used, (int) n_tokens, si1, (int) E, M, (float *) dst->data);

    {
        const int64_t nblk = n_act * (K / 64);
        strata_moe_quant_act_kernel<<<(unsigned) std::min<int64_t>((nblk + 7) / 8, 65535), 256, 0, stream>>>(
            (const float *) src1->data, nblk, /*sx =*/ 64, xa);   // the rows run together: K is a multiple of 64
    }

    const int64_t tiles = (n_rows + STRATA_MOE_TILE - 1) / STRATA_MOE_TILE + E;

#if STRATA_MOE_W11
#define STRATA_MOE_LAUNCH(T) do {                                                                \
        int occ = 0;                                                                             \
        if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&occ, strata_moe_w11_kernel<T>,         \
                                                         STRATA_MOE_THREADS, 0) != hipSuccess) { \
            occ = 0;                                                                             \
        }                                                                                        \
        CUDA_CHECK(cudaGetLastError());                                                          \
        const unsigned grid = (unsigned) std::min<int64_t>(tiles * nfb,                          \
                (int64_t) sms * 2 * std::max(occ, 1));                                           \
        strata_moe_w11_kernel<T><<<grid, STRATA_MOE_THREADS, 0, stream>>>(                       \
                (const uint8_t *) src0->data, src0->nb[2], src0->nb[1], xa, nstages * STRATA_MOE_AB, \
                scol, sact, (float *) dst->data, M, tb, (int) E, nstages, nfb);                  \
    } while (0)
    switch (src0->type) {
        case GGML_TYPE_Q4_K:  STRATA_MOE_LAUNCH(GGML_TYPE_Q4_K);  break;
        case GGML_TYPE_Q5_K:  STRATA_MOE_LAUNCH(GGML_TYPE_Q5_K);  break;
        case GGML_TYPE_Q5_1:  STRATA_MOE_LAUNCH(GGML_TYPE_Q5_1);  break;
        case GGML_TYPE_Q8_0:  STRATA_MOE_LAUNCH(GGML_TYPE_Q8_0);  break;
        case GGML_TYPE_Q5_0:  STRATA_MOE_LAUNCH(GGML_TYPE_Q5_0);  break;
        default:              STRATA_MOE_LAUNCH(GGML_TYPE_IQ4_NL); break;
    }
#undef STRATA_MOE_LAUNCH
#endif // STRATA_MOE_W11

    CUDA_CHECK(cudaGetLastError());
    ggml_cuda_strata_moe_said(dst);
}

#endif // GGML_USE_HIP

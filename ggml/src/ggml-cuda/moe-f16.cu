// Prefill MUL_MAT_ID on the gfx11 f16 WMMA (GGML_HIP_MOE_F16=1, RDNA3 only, off by default).
//
// MMQ's int8 WMMA path rescales every 32-value block into f32, which caps it near 16 TFLOPS on
// gfx1151 at darwin's expert shapes. Here each tile dequantizes its weight slice to f16 in LDS and
// accumulates the whole K in f32 on the f16 WMMA, the dense path's arithmetic (dense-f16.cu).
// Activations are rounded per 32 values exactly like q8_1 before the f16 conversion, so the GEMM
// sees the values MMQ sees (see cvt_f32_to_f16_q8_ld in dense-f16.cu).
//
// A tile is 128 weight rows of one expert against up to 64 of its token rows; token frags past the
// expert's count are skipped, so a 40-token expert costs 3 of 4 WMMA columns.
#include "moe-f16.cuh"

#include "common-arch.cuh"
#include "common-context.cuh"
#include "common.cuh"
#include "det-hash.cuh"

#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <type_traits>

#if defined(GGML_USE_HIP)

#if defined(RDNA3)
#define MOE_F16_GFX11 1
#else
#define MOE_F16_GFX11 0
#endif

#include "moe-gufo.cuh"

#define MOE_F16_BM  128 // weight rows per tile
#define MOE_F16_BN  64  // token rows per tile (GGML_HIP_MOE_F16_WIDE: 128 when experts average a full tile)
#define MOE_F16_BK  64  // K per stage
#define MOE_F16_LDK (MOE_F16_BK + 8)

typedef _Float16 moe_h16 __attribute__((ext_vector_type(16)));
typedef float    moe_f8 __attribute__((ext_vector_type(8)));

static __device__ __forceinline__ moe_h16 moe_frag(const _Float16 * p) {
    const uint4    a = *reinterpret_cast<const uint4 *>(p), b = *reinterpret_cast<const uint4 *>(p + 8);
    const uint32_t w[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
    return __builtin_bit_cast(moe_h16, w);
}

struct moe_f16_tables {
    int  * cnt;   // [E] slots per expert
    int  * off;   // [E + 1] first sorted slot of each expert
    int  * fill;  // [E] placement cursor
    int2 * tiles; // [max_tiles] (expert, first sorted slot)
    int  * ntile; // [1]
};

static __global__ void moe_f16_count(const int32_t * __restrict__ ids, int n_used, int n_tokens, int64_t si1, int E,
                                     int * __restrict__ cnt) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) n_used * n_tokens) {
        return;
    }
    const int e = ids[(i % n_used) + (i / n_used) * si1];
    if ((unsigned) e < (unsigned) E) {
        atomicAdd(&cnt[e], 1);
    }
}

// one block of 1024 threads, a thread per expert
static __global__ void moe_f16_scan(moe_f16_tables tb, int E, int bn) {
    __shared__ int sc[1024];
    __shared__ int st[1024];
    const int e  = threadIdx.x;
    const int c  = e < E ? tb.cnt[e] : 0;
    const int nt = (c + bn - 1) / bn;
    sc[e] = c;
    st[e] = nt;
    __syncthreads();
    for (int o = 1; o < 1024; o <<= 1) {
        const int a = e >= o ? sc[e - o] : 0;
        const int b = e >= o ? st[e - o] : 0;
        __syncthreads();
        sc[e] += a;
        st[e] += b;
        __syncthreads();
    }
    const int o  = sc[e] - c;
    const int to = st[e] - nt;
    if (e < E) {
        tb.off[e]  = o;
        tb.fill[e] = o;
        for (int i = 0; i < nt; ++i) {
            tb.tiles[to + i] = make_int2(e, o + i * bn);
        }
    }
    if (e == E - 1) {
        tb.off[E]   = sc[e];
        tb.ntile[0] = st[e];
    }
}

// Sorted slot p of expert e gets its activation row and its output column. Slots of one expert land in
// atomic order; each output column is written by exactly one slot, so the result does not depend on it.
static __global__ void moe_f16_place(const int32_t * __restrict__ ids, int n_used, int n_tokens, int64_t si1, int E,
                                     moe_f16_tables tb, int act_e, int act_t, int32_t * __restrict__ sact,
                                     int32_t * __restrict__ sdst) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) n_used * n_tokens) {
        return;
    }
    const int es = (int) (i % n_used), t = (int) (i / n_used);
    const int e  = ids[es + t * si1];
    if ((unsigned) e >= (unsigned) E) {
        return;
    }
    const int p = atomicAdd(&tb.fill[e], 1);
    sact[p]     = es * act_e + t * act_t;
    sdst[p]     = es + t * n_used;
}

// a slot without an expert (negative id) reads as zeros, as the other MUL_MAT_ID paths leave it
template <typename T>
static __global__ void moe_f16_zero_skipped(const int32_t * __restrict__ ids, int n_used, int n_tokens, int64_t si1,
                                            int E, int M, T * __restrict__ dst) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) n_used * n_tokens) {
        return;
    }
    const int e = ids[(i % n_used) + (i / n_used) * si1];
    if ((unsigned) e < (unsigned) E) {
        return;
    }
    for (int j = 0; j < M; ++j) {
        dst[i * M + j] = (T) 0.0f;
    }
}

// GGML_HIP_MOE_F16_D16: the router-weighted sum of a token's NE expert rows held in f16, four columns a thread,
// in the products and order of moe_weighted_reduction_vec
// SHX (GGML_HIP_MOE_SHEXP_ADD): then + shx * sig[t], the gated shared expert and the ffn_out ADD, rounded as the
// separate MUL and ADD round them
template <int NE, bool SHX = false>
static __global__ void moe_f16_reduce_h(const _Float16 * __restrict__ h, const float * __restrict__ w,
                                        float * __restrict__ dst, int M4, const float * __restrict__ shx = nullptr,
                                        int64_t shx_s1 = 0, const float * __restrict__ sig = nullptr) {
    const int64_t t = blockIdx.y;
    const int     col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= M4) {
        return;
    }
    typedef _Float16 h4 __attribute__((ext_vector_type(4)));
    h4 v[NE];
#pragma unroll
    for (int e = 0; e < NE; ++e) {
        v[e] = reinterpret_cast<const h4 *>(h + (t * NE + e) * (int64_t) M4 * 4)[col];
    }
    const float w0 = w[t * NE];
    float4 sum = make_float4((float) v[0][0] * w0, (float) v[0][1] * w0, (float) v[0][2] * w0, (float) v[0][3] * w0);
#pragma unroll
    for (int e = 1; e < NE; ++e) {
        const float we = w[t * NE + e];
        sum.x += (float) v[e][0] * we;
        sum.y += (float) v[e][1] * we;
        sum.z += (float) v[e][2] * we;
        sum.w += (float) v[e][3] * we;
    }
    if constexpr (SHX) {
        const float4 s = reinterpret_cast<const float4 *>(shx + t * shx_s1)[col];
        const float  g = sig[t];
        sum.x = __fadd_rn(sum.x, __fmul_rn(s.x, g));
        sum.y = __fadd_rn(sum.y, __fmul_rn(s.y, g));
        sum.z = __fadd_rn(sum.z, __fmul_rn(s.z, g));
        sum.w = __fadd_rn(sum.w, __fmul_rn(s.w, g));
    }
    reinterpret_cast<float4 *>(dst + t * (int64_t) M4 * 4)[col] = sum;
}

// f32 rows -> f16 rows rounded like q8_1 per 32 values; four threads hold one block
// Q8 = false: plain round-to-nearest f16 (GGML_HIP_MOE_GUFO, Gufo's activation narrowing)
template <bool Q8 = true>
static __global__ void moe_f16_cvt_q8(const float * __restrict__ x, int64_t s_row, int K, _Float16 * __restrict__ y,
                                      int64_t n8) {
    const int64_t i  = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const bool    in = i < n8;
    const int     k8 = K / 8;
    const int64_t m  = in ? i / k8 : 0;
    const int     k  = in ? 8 * (int) (i - m * k8) : 0;
    float         v[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    if (in) {
        const float4 a = *reinterpret_cast<const float4 *>(x + m * s_row + k);
        const float4 b = *reinterpret_cast<const float4 *>(x + m * s_row + k + 4);
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
    }
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        amax = fmaxf(amax, fabsf(v[j]));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffull, amax, 1, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffull, amax, 2, 4));
    if (!in) {
        return;
    }
    const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
    _Float16    h[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        h[j] = Q8 ? (_Float16) (d * roundf(v[j] * id)) : (_Float16) v[j];
    }
    *reinterpret_cast<uint4 *>(y + m * K + k) = __builtin_bit_cast(uint4, h);
}

// ---- weight stages: 128 rows x 64 values, thread t owns row t/2, half t%2 ----
// Everything is shifts on 32-bit words: a byte array indexed by a run-time value spills to scratch.

typedef _Float16 moe_h2 __attribute__((ext_vector_type(2)));
typedef uint32_t moe_u4 __attribute__((ext_vector_type(4)));
typedef uint32_t moe_u2 __attribute__((ext_vector_type(2)));

static __device__ __forceinline__ uint32_t moe_pack(float a, float b) {
    const moe_h2 v = { (_Float16) a, (_Float16) b };
    return __builtin_bit_cast(uint32_t, v);
}

static __device__ __forceinline__ uint32_t moe_byte(moe_u4 v, int n) {
    const uint32_t w = n < 4 ? v.x : n < 8 ? v.y : n < 12 ? v.z : v.w;
    return (w >> (8 * (n & 3))) & 0xFF;
}

// scale and min of sub-block j (0..7) from the 12 scale bytes, which sit at bytes 4..15 of the head
template <int j> static __device__ __forceinline__ void moe_sm_k4(moe_u4 head, int & sc, int & mn) {
    if constexpr (j < 4) {
        sc = moe_byte(head, 4 + j) & 63;
        mn = moe_byte(head, 8 + j) & 63;
    } else {
        sc = (moe_byte(head, 8 + j) & 0xF) | ((moe_byte(head, j) >> 6) << 4);
        mn = (moe_byte(head, 8 + j) >> 4) | ((moe_byte(head, 4 + j) >> 6) << 4);
    }
}

static __device__ __forceinline__ void moe_st8(_Float16 * dst, const uint32_t * o) {
    reinterpret_cast<moe_u4 *>(dst)[0] = moe_u4{ o[0], o[1], o[2], o[3] };
    reinterpret_cast<moe_u4 *>(dst)[1] = moe_u4{ o[4], o[5], o[6], o[7] };
}

template <ggml_type type> struct moe_w_raw;

// Q4_K: the 16-byte head (d, dmin, scales) and 16 bytes of qs for 16 values of each of the chunk's two sub-blocks
// A load group is a whole super-block (4 stages): the two threads of a row fetch its 144 bytes at once, so
// every cache line is used by the request that brought it in.
template <> struct moe_w_raw<GGML_TYPE_Q4_K> {
    static constexpr int NS = 4;
    moe_u4 head, q[4];
    static __device__ __forceinline__ void load(moe_w_raw & r, const char * row, int g, int hh) {
        const char * b = row + g * sizeof(block_q4_K);
        r.head = *reinterpret_cast<const moe_u4 *>(b);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            r.q[j] = *reinterpret_cast<const moe_u4 *>(b + 16 + 32 * j + 16 * hh);
        }
    }
    template <int j> static __device__ __forceinline__ void store_j(const moe_w_raw & r, _Float16 * srow, int hh) {
        const moe_h2 dd = __builtin_bit_cast(moe_h2, r.head.x);
        const float  d = (float) dd[0], dm = (float) dd[1];
        int          sc0, m0, sc1, m1;
        moe_sm_k4<2 * j>(r.head, sc0, m0);
        moe_sm_k4<2 * j + 1>(r.head, sc1, m1);
        const float    a0 = d * sc0, b0 = dm * m0, a1 = d * sc1, b1 = dm * m1;
        const uint32_t w[4] = { r.q[j].x, r.q[j].y, r.q[j].z, r.q[j].w };
        uint32_t       lo[8], hi[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t v = w[i];
            lo[2 * i]     = moe_pack(a0 * (float) (v & 0xF) - b0, a0 * (float) ((v >> 8) & 0xF) - b0);
            lo[2 * i + 1] = moe_pack(a0 * (float) ((v >> 16) & 0xF) - b0, a0 * (float) ((v >> 24) & 0xF) - b0);
            hi[2 * i]     = moe_pack(a1 * (float) ((v >> 4) & 0xF) - b1, a1 * (float) ((v >> 12) & 0xF) - b1);
            hi[2 * i + 1] = moe_pack(a1 * (float) ((v >> 20) & 0xF) - b1, a1 * (float) (v >> 28) - b1);
        }
        moe_st8(srow + 16 * hh, lo);
        moe_st8(srow + 32 + 16 * hh, hi);
    }
};

// Q5_K: as Q4_K plus 16 bytes of qh (bits 2j and 2j+1 of qh[l] are the fifth bits)
template <> struct moe_w_raw<GGML_TYPE_Q5_K> {
    static constexpr int NS = 4;
    moe_u4 head, qh, q[4];
    static __device__ __forceinline__ void load(moe_w_raw & r, const char * row, int g, int hh) {
        const char * b = row + g * sizeof(block_q5_K);
        r.head = *reinterpret_cast<const moe_u4 *>(b);
        r.qh   = *reinterpret_cast<const moe_u4 *>(b + 16 + 16 * hh);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            r.q[j] = *reinterpret_cast<const moe_u4 *>(b + 48 + 32 * j + 16 * hh);
        }
    }
    template <int j> static __device__ __forceinline__ void store_j(const moe_w_raw & r, _Float16 * srow, int hh) {
        const moe_h2 dd = __builtin_bit_cast(moe_h2, r.head.x);
        const float  d = (float) dd[0], dm = (float) dd[1];
        int          sc0, m0, sc1, m1;
        moe_sm_k4<2 * j>(r.head, sc0, m0);
        moe_sm_k4<2 * j + 1>(r.head, sc1, m1);
        const float    a0 = d * sc0, b0 = dm * m0, a1 = d * sc1, b1 = dm * m1;
        const uint32_t w[4] = { r.q[j].x, r.q[j].y, r.q[j].z, r.q[j].w };
        const uint32_t h[4] = { r.qh.x, r.qh.y, r.qh.z, r.qh.w };
        uint32_t       lo[8], hi[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t v  = w[i];
            const uint32_t hl = (h[i] >> (2 * j)) & 0x01010101u; // fifth bit of each byte, low nibble
            const uint32_t hh2 = (h[i] >> (2 * j + 1)) & 0x01010101u;
            const uint32_t ql = (v & 0x0F0F0F0Fu) | (hl << 4);
            const uint32_t qu = ((v >> 4) & 0x0F0F0F0Fu) | (hh2 << 4);
            lo[2 * i]     = moe_pack(a0 * (float) (ql & 0xFF) - b0, a0 * (float) ((ql >> 8) & 0xFF) - b0);
            lo[2 * i + 1] = moe_pack(a0 * (float) ((ql >> 16) & 0xFF) - b0, a0 * (float) (ql >> 24) - b0);
            hi[2 * i]     = moe_pack(a1 * (float) (qu & 0xFF) - b1, a1 * (float) ((qu >> 8) & 0xFF) - b1);
            hi[2 * i + 1] = moe_pack(a1 * (float) ((qu >> 16) & 0xFF) - b1, a1 * (float) (qu >> 24) - b1);
        }
        moe_st8(srow + 16 * hh, lo);
        moe_st8(srow + 32 + 16 * hh, hi);
    }
};

// Q5_1: a whole 32-value block per thread (24 bytes, 8-byte aligned)
template <> struct moe_w_raw<GGML_TYPE_Q5_1> {
    static constexpr int NS = 2;
    moe_u2 a[NS], b[NS], c[NS];
    static __device__ __forceinline__ void load(moe_w_raw & r, const char * row, int g, int hh) {
#pragma unroll
        for (int j = 0; j < NS; ++j) {
            const moe_u2 * p = reinterpret_cast<const moe_u2 *>(row + (2 * (NS * g + j) + hh) * sizeof(block_q5_1));
            r.a[j] = p[0];
            r.b[j] = p[1];
            r.c[j] = p[2];
        }
    }
    template <int j> static __device__ __forceinline__ void store_j(const moe_w_raw & r, _Float16 * srow, int hh) {
        const moe_h2   dm = __builtin_bit_cast(moe_h2, r.a[j].x);
        const float    d = (float) dm[0], m = (float) dm[1];
        const uint32_t qh   = r.a[j].y;
        const uint32_t w[4] = { r.b[j].x, r.b[j].y, r.c[j].x, r.c[j].y };
        uint32_t       lo[8], hi[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t v  = w[i];
            // value l = 4i + byte: low nibble + qh bit l, high nibble + qh bit l + 16
            const uint32_t hl = qh >> (4 * i), hu = qh >> (4 * i + 16);
            const uint32_t ql = (v & 0x0F0F0F0Fu) | ((hl & 1) << 4) | ((hl & 2) << 11) | ((hl & 4) << 18) | ((hl & 8) << 25);
            const uint32_t qu = ((v >> 4) & 0x0F0F0F0Fu) | ((hu & 1) << 4) | ((hu & 2) << 11) | ((hu & 4) << 18) | ((hu & 8) << 25);
            lo[2 * i]     = moe_pack(d * (float) (ql & 0xFF) + m, d * (float) ((ql >> 8) & 0xFF) + m);
            lo[2 * i + 1] = moe_pack(d * (float) ((ql >> 16) & 0xFF) + m, d * (float) (ql >> 24) + m);
            hi[2 * i]     = moe_pack(d * (float) (qu & 0xFF) + m, d * (float) ((qu >> 8) & 0xFF) + m);
            hi[2 * i + 1] = moe_pack(d * (float) ((qu >> 16) & 0xFF) + m, d * (float) (qu >> 24) + m);
        }
        moe_st8(srow + 32 * hh, lo);
        moe_st8(srow + 32 * hh + 16, hi);
    }
};

// Q8_0: a whole 32-value block per thread (34 bytes, 2-byte aligned)
template <> struct moe_w_raw<GGML_TYPE_Q8_0> {
    static constexpr int NS = 2;
    uint32_t w[NS][8];
    uint32_t d[NS];
    static __device__ __forceinline__ void load(moe_w_raw & r, const char * row, int g, int hh) {
#pragma unroll
        for (int j = 0; j < NS; ++j) {
            const uint16_t * p = reinterpret_cast<const uint16_t *>(row + (2 * (NS * g + j) + hh) * sizeof(block_q8_0));
            r.d[j]             = p[0];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                r.w[j][i] = (uint32_t) p[1 + 2 * i] | ((uint32_t) p[2 + 2 * i] << 16);
            }
        }
    }
    template <int j> static __device__ __forceinline__ void store_j(const moe_w_raw & r, _Float16 * srow, int hh) {
        const float d = (float) __builtin_bit_cast(moe_h2, r.d[j])[0];
        uint32_t    o[16];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int32_t v = (int32_t) r.w[j][i];
            o[2 * i]     = moe_pack(d * (float) ((v << 24) >> 24), d * (float) ((v << 16) >> 24));
            o[2 * i + 1] = moe_pack(d * (float) ((v << 8) >> 24), d * (float) (v >> 24));
        }
        moe_st8(srow + 32 * hh, o);
        moe_st8(srow + 32 * hh + 16, o + 8);
    }
};


// one tile's K loop with NI token frags: NI is a template argument so the WMMAs carry no condition
// (a run-time guard around them made the compiler shuffle every accumulator through moves)
// GU: rows 0..63 of the tile are gate rows, 64..127 the up rows of the same 64 features, and the
// epilogue writes silu(gate) * up through LDS (waves 0-3 hold the gate, 4-7 the up).
template <ggml_type type, int NI, bool GU, int BN, bool D16>
static __device__ __forceinline__ void moe_f16_tile(_Float16 (*sW)[MOE_F16_LDK], _Float16 (*sX)[MOE_F16_LDK],
                                                    const int * s_dst, const char * wrow, const _Float16 * const * xs,
                                                    float * __restrict__ dst, int K, int M,
                                                    int m0, const float * __restrict__ wts, int n_used) {
    constexpr int XR = BN / 32; // activation rows each thread stages per k step
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int wr = tid >> 1, wh = tid & 1, xr = tid >> 3, xq = tid & 7;

    // weights arrive a load group (NS stages) at a time, issued at the group's start, so a group's loads
    // have NS stages of compute to land in; activations are fetched one stage ahead
    using raw          = moe_w_raw<type>;
    constexpr int   NS = raw::NS;
    raw             rw, rn;
    raw::load(rw, wrow, 0, wh);
    moe_u4 rx[XR];
#pragma unroll
    for (int r = 0; r < XR; ++r) {
        rx[r] = *reinterpret_cast<const moe_u4 *>(xs[r]);
    }

    moe_f8 acc[NI];
#pragma unroll
    for (int i = 0; i < NI; ++i) {
        acc[i] = moe_f8{ 0, 0, 0, 0, 0, 0, 0, 0 };
    }

    const int G = K / (MOE_F16_BK * NS);
    for (int g = 0; g < G; ++g) {
        if (g + 1 < G) {
            raw::load(rn, wrow, g + 1, wh);
        }
        const auto stage = [&](auto jc) {
            constexpr int j  = decltype(jc)::value;
            const int     k0 = (g * NS + j) * MOE_F16_BK;
            raw::template store_j<j>(rw, &sW[wr][0], wh);
#pragma unroll
            for (int r = 0; r < XR; ++r) {
                *reinterpret_cast<moe_u4 *>(&sX[xr + 32 * r][8 * xq]) = rx[r];
            }
            __syncthreads();
            if (k0 + MOE_F16_BK < K) {
#pragma unroll
                for (int r = 0; r < XR; ++r) {
                    rx[r] = *reinterpret_cast<const moe_u4 *>(xs[r] + k0 + MOE_F16_BK);
                }
            }
#pragma unroll 1
            for (int ks = 0; ks < MOE_F16_BK; ks += 16) {
                const moe_h16 b = moe_frag(&sW[16 * wave + l16][ks]);
#pragma unroll
                for (int i = 0; i < NI; ++i) {
                    acc[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(moe_frag(&sX[16 * i + l16][ks]), b, acc[i]);
                }
            }
            __syncthreads();
        };
        stage(std::integral_constant<int, 0>{});
        if constexpr (NS >= 2) {
            stage(std::integral_constant<int, 1>{});
        }
        if constexpr (NS == 4) {
            stage(std::integral_constant<int, 2>{});
            stage(std::integral_constant<int, 3>{});
        }
        rw = rn;
    }

    if constexpr (GU) {
        // the K loop ended on a barrier, so sW is free: the gate waves park their sums there
        float (*sG)[MOE_F16_BM / 2 + 1] = reinterpret_cast<float (*)[MOE_F16_BM / 2 + 1]>(&sW[0][0]);
        // sW and sX are one LDS array, so the gate sums may run past sW into sX
        static_assert(BN * (MOE_F16_BM / 2 + 1) * sizeof(float) <= sizeof(_Float16) * (MOE_F16_BM + BN) * MOE_F16_LDK);
        if (wave < 4) {
#pragma unroll
            for (int i = 0; i < NI; ++i) {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    sG[16 * i + 2 * r + hi][16 * wave + l16] = acc[i][r];
                }
            }
        }
        __syncthreads();
        if (wave >= 4) {
            const int f = 16 * (wave - 4) + l16;
#pragma unroll
            for (int i = 0; i < NI; ++i) {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int t = 16 * i + 2 * r + hi;
                    const int c = s_dst[t];
                    if (c >= 0) {
                        const float g = sG[t][f];
                        dst[(int64_t) c * M + m0 + f] = g / (1.0f + expf(-g)) * acc[i][r];
                    }
                }
            }
        }
    } else if (wts != nullptr) {
        // the router-weighted sum over a token's experts straight into the [M, n_tokens] output
        const int n = m0 + 16 * wave + l16;
#pragma unroll
        for (int i = 0; i < NI; ++i) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int c = s_dst[16 * i + 2 * r + hi];
                if (c >= 0) {
                    atomicAdd(dst + (int64_t) (c / n_used) * M + n, wts[c] * acc[i][r]);
                }
            }
        }
    } else {
        const int n = m0 + 16 * wave + l16;
#pragma unroll
        for (int i = 0; i < NI; ++i) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int c = s_dst[16 * i + 2 * r + hi];
                if (c >= 0) {
                    if constexpr (D16) {
                        reinterpret_cast<_Float16 *>(dst)[(int64_t) c * M + n] = (_Float16) acc[i][r];
                    } else {
                        dst[(int64_t) c * M + n] = acc[i][r];
                    }
                }
            }
        }
    }
}

// GU: w is the gate, w_up the up weight, M the feature count and the tile covers 64 features
template <ggml_type type, bool GU, int BN, bool D16 = false>
static __global__ void __launch_bounds__(256) moe_f16_gemm(const char * __restrict__ w, const char * __restrict__ w_up,
                                                           int64_t w_row, int64_t w_expert,
                                                           const _Float16 * __restrict__ x, const int2 * __restrict__ tiles,
                                                           const int * __restrict__ ntile, const int * __restrict__ off,
                                                           const int32_t * __restrict__ sact,
                                                           const int32_t * __restrict__ sdst, float * __restrict__ dst,
                                                           int K, int M, const float * __restrict__ wts, int n_used) {
#if MOE_F16_GFX11
    const int tile = blockIdx.y;
    if (tile >= ntile[0]) {
        return;
    }
    __shared__ __align__(16) _Float16 lds[MOE_F16_BM + BN][MOE_F16_LDK];
    __shared__ int                    s_act[BN];
    __shared__ int                    s_dst[BN];
    _Float16 (*sW)[MOE_F16_LDK] = lds;
    _Float16 (*sX)[MOE_F16_LDK] = lds + MOE_F16_BM;

    const int2 tl = tiles[tile];
    const int  e = tl.x, p0 = tl.y, nrows = min(BN, off[e + 1] - p0);
    const int  m0  = blockIdx.x * (GU ? MOE_F16_BM / 2 : MOE_F16_BM);
    const int  tid = threadIdx.x;

    if (tid < BN) {
        const int r = min(tid, nrows - 1);
        s_act[tid]  = sact[p0 + r];
        s_dst[tid]  = tid < nrows ? sdst[p0 + r] : -1;
    }
    __syncthreads();

    const int    wr   = tid >> 1;
    const char * wrow = GU ? (wr < MOE_F16_BM / 2 ? w : w_up) + (int64_t) e * w_expert +
                                 (int64_t) (m0 + (wr % (MOE_F16_BM / 2))) * w_row
                           : w + (int64_t) e * w_expert + (int64_t) (m0 + wr) * w_row;
    const int        xr = tid >> 3, xq = tid & 7;
    const _Float16 * xs[BN / 32];
#pragma unroll
    for (int r = 0; r < BN / 32; ++r) {
        xs[r] = x + (int64_t) s_act[xr + 32 * r] * K + 8 * xq;
    }
#define MOE_F16_TILE(ni) moe_f16_tile<type, ni, GU, BN, D16>(sW, sX, s_dst, wrow, xs, dst, K, M, m0, wts, n_used)
    if constexpr (BN == 64) {
        switch ((nrows + 15) / 16) {
            case 1: MOE_F16_TILE(1); break;
            case 2: MOE_F16_TILE(2); break;
            case 3: MOE_F16_TILE(3); break;
            default: MOE_F16_TILE(4); break;
        }
    } else {
        // the narrow counts of a wide tile are an expert's last tile: two token frags per case keep the code size down
        switch ((nrows + 31) / 32) {
            case 1: MOE_F16_TILE(2); break;
            case 2: MOE_F16_TILE(4); break;
            case 3: MOE_F16_TILE(6); break;
            default: MOE_F16_TILE(8); break;
        }
    }
#undef MOE_F16_TILE
#else
    GGML_UNUSED(w); GGML_UNUSED(w_up); GGML_UNUSED(w_row); GGML_UNUSED(w_expert); GGML_UNUSED(x); GGML_UNUSED(tiles);
    GGML_UNUSED(ntile); GGML_UNUSED(off); GGML_UNUSED(sact); GGML_UNUSED(sdst); GGML_UNUSED(dst);
    GGML_UNUSED(K); GGML_UNUSED(M); GGML_UNUSED(wts); GGML_UNUSED(n_used);
    NO_DEVICE_CODE;
#endif
}

// ---- host ----

static bool moe_f16_flag() {
    static const bool on = []() {
        const char * e = getenv("GGML_HIP_MOE_F16");
        return e != nullptr && atoi(e) != 0;
    }();
    return on;
}

// below this many routed rows (n_used * n_tokens) MMQ / MMVQ keep the node: decode and verify widths
static int64_t moe_f16_min_rows() {
    static const int64_t v = []() {
        const char * e = getenv("GGML_HIP_MOE_F16_MIN_ROWS");
        return e != nullptr ? (int64_t) atoll(e) : (int64_t) 2048;
    }();
    return v;
}

// GGML_HIP_MOE_F16_WIDE=1: 128-token tiles when the experts average 64 routed rows or more (ub 4096 and up),
// so an expert's weights are read once per 128 of its rows instead of once per 64
static bool moe_f16_wide() {
    static const bool on = []() {
        const char * e = getenv("GGML_HIP_MOE_F16_WIDE");
        return e != nullptr && atoi(e) != 0;
    }();
    return on;
}

// GGML_HIP_MOE_GUFO=1: Gufo's register-resident 128-token tiles for the paired Q4_K/Q5_K gate/up and the
// Q5_1/Q8_0 down with f16 rows out (the D16 route), activations narrowed to f16 without q8 rounding
static bool moe_gufo_flag() {
    static const bool on = []() {
        const char * e = getenv("GGML_HIP_MOE_GUFO");
        return e != nullptr && atoi(e) != 0;
    }();
    return on;
}

// GGML_HIP_MOE_GUFO_Q8ACT=1: the Gufo kernels read activations rounded like q8_1, as the f16 WMMA route does
static bool moe_gufo_q8act() {
    static const bool on = []() {
        const char * e = getenv("GGML_HIP_MOE_GUFO_Q8ACT");
        return e != nullptr && atoi(e) != 0;
    }();
    return on;
}

// GGML_HIP_MOE_GUFO_H16=1: the paired gate/up writes its SwiGLU rows in f16 to a side buffer that the down reads as
// its activations (Gufo keeps them f16 end to end), so the F32 GLU round trip and the down's conversion are gone.
// Taken only where fusion.cu saw that the GLU's one reader is a down on the gufo D16 route. Default off.
static bool moe_gufo_h16_flag() {
    static const bool on = []() {
        const char * e = getenv("GGML_HIP_MOE_GUFO_H16");
        return e != nullptr && atoi(e) != 0;
    }();
    return on;
}

// the f16 GLU rows of the last gate/up on one stream, keyed by the GLU tensor and its data until its down reads them
struct moe_h16_stash {
    cudaStream_t        stream = nullptr;
    void *              buf    = nullptr;
    size_t              cap    = 0;
    const ggml_tensor * glu    = nullptr;
    const void *        key    = nullptr;
    int64_t             rows   = 0;
    int64_t             m      = 0;
};

static ggml_cuda_moe_sum_pending & moe_sum_pending_for(int device) {
    static ggml_cuda_moe_sum_pending pd[GGML_CUDA_MAX_DEVICES];
    return pd[device];
}

// the deferred sum's f16 expert rows: one buffer per device, grown as needed (stream-ordered reuse)
static _Float16 * moe_sum_buf(ggml_backend_cuda_context & ctx, size_t need) {
    static void * buf[GGML_CUDA_MAX_DEVICES] = {};
    static size_t cap[GGML_CUDA_MAX_DEVICES] = {};
    if (cap[ctx.device] < need) {
        if (buf[ctx.device]) {
            CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
            CUDA_CHECK(cudaFree(buf[ctx.device]));
        }
        CUDA_CHECK(cudaMalloc(&buf[ctx.device], need));
        cap[ctx.device] = need;
    }
    return (_Float16 *) buf[ctx.device];
}

static void * moe_sum_buf_aux(ggml_backend_cuda_context & ctx, size_t need) {
    static void * buf[GGML_CUDA_MAX_DEVICES] = {};
    static size_t cap[GGML_CUDA_MAX_DEVICES] = {};
    if (cap[ctx.device] < need) {
        if (buf[ctx.device]) {
            CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
            CUDA_CHECK(cudaFree(buf[ctx.device]));
        }
        CUDA_CHECK(cudaMalloc(&buf[ctx.device], need));
        cap[ctx.device] = need;
    }
    return buf[ctx.device];
}

// one stash per stream: a second context (an MTP draft, another thread) has its own streams and would otherwise
// overwrite rows a queued down has yet to read
struct moe_h16_registry {
    std::mutex    mtx;
    moe_h16_stash st[64];
    int           n = 0;
};

static moe_h16_registry & moe_h16_reg() {
    static moe_h16_registry r;
    return r;
}

// GGML_HIP_MOE_GUFO_H16_SHARED=1 (diagnostic): every stream shares one stash, the layout that races between
// contexts; test-moe-h16-det --contexts 2 fails with it. Default off.
static bool moe_gufo_h16_shared() {
    static const bool on = []() {
        const char * e = getenv("GGML_HIP_MOE_GUFO_H16_SHARED");
        return e != nullptr && atoi(e) != 0;
    }();
    return on;
}

static moe_h16_stash * moe_h16_find(cudaStream_t stream, bool create) {
    moe_h16_registry &          r = moe_h16_reg();
    if (moe_gufo_h16_shared()) {
        stream = nullptr;
    }
    std::lock_guard<std::mutex> lock(r.mtx);
    for (int i = 0; i < r.n; ++i) {
        if (r.st[i].stream == stream) {
            return &r.st[i];
        }
    }
    if (!create) {
        return nullptr;
    }
    GGML_ASSERT(r.n < 64 && "moe gufo h16: more than 64 streams");
    r.st[r.n].stream = stream;
    return &r.st[r.n++];
}

static bool moe_f16_takes(ggml_type t, int64_t K) {
    switch (t) {
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
            return K % 256 == 0;
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
            return K % (2 * MOE_F16_BK) == 0; // a load group is two stages
        default:
            return false;
    }
}

bool ggml_cuda_moe_f16_ok(const ggml_tensor * dst, int cc) {
    if (!moe_f16_flag() || !GGML_CUDA_CC_IS_RDNA3(cc) || dst->op != GGML_OP_MUL_MAT_ID) {
        return false;
    }
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];
    if (dst->src[3] != nullptr || dst->src[4] != nullptr) {
        return false; // no weight or activation scale in this epilogue
    }
    if (dst->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) {
        return false;
    }
    const int64_t K = src0->ne[0], M = src0->ne[1], E = src0->ne[2];
    const int64_t n_used = ids->ne[0], n_tokens = src1->ne[2];
    if (!moe_f16_takes(src0->type, K) || M % MOE_F16_BM != 0 || E < 1 || E > 1024 || src0->ne[3] != 1 ||
        src1->ne[3] != 1) {
        return false;
    }
    if (src1->ne[0] != K || ids->ne[1] != n_tokens || (src1->ne[1] != 1 && src1->ne[1] != n_used)) {
        return false;
    }
    if (src1->nb[0] != 4 || src1->nb[1] % 16 != 0 || src1->nb[2] != src1->ne[1] * src1->nb[1] || ids->nb[0] != 4) {
        return false;
    }
    if (dst->nb[0] != 4 || dst->nb[1] != M * 4 || dst->nb[2] != dst->ne[1] * dst->nb[1]) {
        return false;
    }
    if (src0->nb[0] != ggml_type_size(src0->type) || src0->nb[1] != ggml_row_size(src0->type, K) ||
        src0->nb[1] % 8 != 0) {
        return false;
    }
    if ((src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K) && (src0->nb[1] % 16 != 0 || (uintptr_t) src0->data % 16 != 0)) {
        return false;
    }
    const ggml_prec psrc1 = ggml_prec_get_src(dst, 1);
    if (psrc1 != GGML_PREC_UNDEFINED && psrc1 != GGML_PREC_F16) {
        return false; // a BF16 or F32 request expects values beyond f16's range
    }
    return n_used * n_tokens >= moe_f16_min_rows();
}

// a fused gate/up/SwiGLU: both MUL_MAT_IDs pass the per-node rules, share src1 and ids, and the GLU is a
// plain SwiGLU of (gate, up) into a contiguous F32 tensor of the MUL_MAT_ID output shape
bool ggml_cuda_moe_f16_gu_ok(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu, int cc) {
    if (!ggml_cuda_moe_f16_ok(up, cc) || !ggml_cuda_moe_f16_ok(gate, cc)) {
        return false;
    }
    if (up->src[1] != gate->src[1] || up->src[2] != gate->src[2] || up->src[0]->type != gate->src[0]->type ||
        !ggml_are_same_shape(up->src[0], gate->src[0]) || !ggml_are_same_stride(up->src[0], gate->src[0])) {
        return false;
    }
    if (glu->op != GGML_OP_GLU || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(glu, 1) != 0 ||
        glu->src[0] != gate || glu->src[1] != up) {
        return false;
    }
    if (glu->type != GGML_TYPE_F32 || !ggml_are_same_shape(glu, up) || !ggml_is_contiguous(glu)) {
        return false;
    }
    return up->src[0]->ne[1] % (MOE_F16_BM / 2) == 0;
}

// wts: the router weights [1, n_used, n_tokens]; with them dst is the weighted sum [M, n_tokens]
static void moe_f16_run(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src0_up,
                        const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
                        const ggml_tensor * wts = nullptr, bool d16 = false, bool glu_h16 = false,
                        const ggml_tensor * shx = nullptr, const ggml_tensor * sig = nullptr, bool defer = false) {
    cudaStream_t stream = ctx.stream();
    const bool   gu     = src0_up != nullptr;

    const int     K = (int) src0->ne[0], M = (int) src0->ne[1], E = (int) src0->ne[2];
    const int     n_used = (int) ids->ne[0], n_tokens = (int) src1->ne[2];
    const int64_t si1    = ids->nb[1] / 4;
    const int64_t n_act  = src1->ne[1] * src1->ne[2];
    const int64_t n_slot = (int64_t) n_used * n_tokens;
    const ggml_type t0  = src0->type;
    const bool    gufo   = moe_gufo_flag() &&
                      (gu ? (t0 == GGML_TYPE_Q4_K || t0 == GGML_TYPE_Q5_K) && M % 64 == 0 && K % 256 == 0 &&
                                src0->nb[1] % 16 == 0
                          : d16 && (t0 == GGML_TYPE_Q5_1 || t0 == GGML_TYPE_Q8_0) && M % 128 == 0 && K % 64 == 0);
    const int     bn     = gufo ? 128 : moe_f16_wide() && n_slot >= (int64_t) MOE_F16_BN * E ? 2 * MOE_F16_BN : MOE_F16_BN;
    const int     max_tiles = (int) ((n_slot + bn - 1) / bn + E);

    static bool said[6] = { false, false, false, false, false, false };
    const int   kind    = (gu ? 1 : wts ? 2 : 0) + (gufo ? 3 : 0);
    if (!said[kind]) {
        said[kind] = true;
        fprintf(stderr, "moe-f16: %s on the %s path (first: %s, K %d, M %d, %d experts, %d tokens)\n",
                      gu ? "gate/up/SwiGLU" : wts ? "MUL_MAT_ID + weighted expert sum" : "MUL_MAT_ID",
                      gufo ? "gufo f16 WMMA" : "f16 WMMA", ggml_type_name(src0->type), K, M, E, n_tokens);
    }

    bool h16_out = false;
    if (gu && gufo && glu_h16 && moe_gufo_h16_flag() && !moe_gufo_q8act()) {
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
        h16_out = status == cudaStreamCaptureStatusNone;
    }
    moe_h16_stash   none;
    moe_h16_stash * stp = moe_h16_find(stream, h16_out);
    moe_h16_stash & st  = stp != nullptr ? *stp : none;
    if (h16_out) {
        if (st.key != nullptr) {
            GGML_ABORT("moe gufo h16: the rows of GLU %s (%p) were never read by their down, now %s (%p)",
                       st.glu->name, st.key, dst->name, dst->data);
        }
        const size_t need = (size_t) n_slot * M * sizeof(__half);
        if (st.cap < need) {
            if (st.buf) {
                CUDA_CHECK(cudaStreamSynchronize(stream));
                CUDA_CHECK(cudaFree(st.buf));
            }
            CUDA_CHECK(cudaMalloc(&st.buf, need));
            st.cap = need;
        }
        st.glu  = dst;
        st.key  = dst->data;
        st.rows = n_slot;
        st.m    = M;
        static bool said_h16 = false;
        if (!said_h16) {
            said_h16 = true;
            fprintf(stderr, "moe-f16: GGML_HIP_MOE_GUFO_H16 route, f16 GLU rows to the down (%d tokens)\n", n_tokens);
        }
    }
    // the down of a GLU written by h16_out reads those rows in place of a conversion of src1; any other down while
    // rows are pending would read an F32 GLU that was never written
    const bool from_h16 = gufo && !gu && st.key != nullptr && st.glu == src1 && st.key == src1->data && st.rows == n_act &&
                          st.m == K;
    if (!gu && st.key != nullptr && !from_h16) {
        GGML_ABORT("moe gufo h16: down %s reads %s (%p), the pending rows are GLU %s (%p, %" PRId64 " x %" PRId64 ")",
                   dst->name, src1->name, src1->data, st.glu->name, st.key, st.rows, st.m);
    }
    if (from_h16) {
        st.glu = nullptr;
        st.key = nullptr;
        ggml_cuda_det_hash_bytes(ctx, st.buf, (size_t) n_act * K * sizeof(__half), -1, "h16-stash-read");
    }

    ggml_cuda_pool_alloc<_Float16> x16(ctx.pool());
    if (!from_h16) {
        x16.alloc(n_act * K);
    }
    ggml_cuda_pool_alloc<int>      ibuf(ctx.pool(), 3 * (size_t) E + 2 + 2 * (size_t) max_tiles + 2 * (size_t) n_slot);
    moe_f16_tables                 tb;
    tb.cnt   = ibuf.get();
    tb.off   = tb.cnt + E;
    tb.fill  = tb.off + E + 1;
    tb.ntile = tb.fill + E;
    tb.tiles = reinterpret_cast<int2 *>(tb.ntile + 1);
    int32_t * sact = reinterpret_cast<int32_t *>(tb.tiles + max_tiles);
    int32_t * sdst = sact + n_slot;

    if (!from_h16) {
        const int64_t n8 = n_act * K / 8;
        if (gufo && !moe_gufo_q8act()) {
            moe_f16_cvt_q8<false><<<(unsigned) ((n8 + 255) / 256), 256, 0, stream>>>(
                (const float *) src1->data, src1->nb[1] / 4, K, x16.get(), n8);
        } else {
            moe_f16_cvt_q8<true><<<(unsigned) ((n8 + 255) / 256), 256, 0, stream>>>(
                (const float *) src1->data, src1->nb[1] / 4, K, x16.get(), n8);
        }
    }
    CUDA_CHECK(cudaMemsetAsync(tb.cnt, 0, E * sizeof(int), stream));
    const unsigned gs = (unsigned) ((n_slot + 255) / 256);
    moe_f16_count<<<gs, 256, 0, stream>>>((const int32_t *) ids->data, n_used, n_tokens, si1, E, tb.cnt);
    moe_f16_scan<<<1, 1024, 0, stream>>>(tb, E, bn);
    const int act_e = src1->ne[1] == 1 ? 0 : 1;
    const int act_t = (int) src1->ne[1];
    moe_f16_place<<<gs, 256, 0, stream>>>((const int32_t *) ids->data, n_used, n_tokens, si1, E, tb, act_e, act_t, sact,
                                          sdst);
    ggml_cuda_pool_alloc<_Float16> h16(ctx.pool());
    _Float16 * h16p = nullptr;
    if (d16 && defer) {
        h16p = moe_sum_buf(ctx, (size_t) n_slot * M * sizeof(_Float16));
        moe_f16_zero_skipped<<<gs, 256, 0, stream>>>((const int32_t *) ids->data, n_used, n_tokens, si1, E, M, h16p);
    } else if (d16) {
        h16.alloc(n_slot * M);
        h16p = h16.get();
        moe_f16_zero_skipped<<<gs, 256, 0, stream>>>((const int32_t *) ids->data, n_used, n_tokens, si1, E, M, h16.get());
    } else if (wts != nullptr) {
        CUDA_CHECK(cudaMemsetAsync(dst->data, 0, ggml_nbytes(dst), stream));
    } else if (h16_out) {
        // the down's tiles hold the routed slots only, so a skipped slot's row is never read
    } else {
        moe_f16_zero_skipped<<<gs, 256, 0, stream>>>((const int32_t *) ids->data, n_used, n_tokens, si1, E, M,
                                                     (float *) dst->data);
    }
    const float * wp = wts != nullptr && !d16 ? (const float *) wts->data : nullptr;
    float * gdst = d16 ? reinterpret_cast<float *>(h16p) : (float *) dst->data;

    const dim3   grid((unsigned) (M / (gu ? MOE_F16_BM / 2 : MOE_F16_BM)), (unsigned) max_tiles, 1);
    const char * w    = (const char *) src0->data;
    const char * w_up = gu ? (const char *) src0_up->data : nullptr;
#define MOE_F16_LAUNCH_BN(T, B)                                                                                      \
    if (gu) {                                                                                                        \
        moe_f16_gemm<T, true, B><<<grid, 256, 0, stream>>>(w, w_up, src0->nb[1], src0->nb[2], x16.get(), tb.tiles,   \
                                                        tb.ntile, tb.off, sact, sdst, gdst, K, M, wp, n_used);   \
    } else if (d16) {                                                                                                \
        moe_f16_gemm<T, false, B, true><<<grid, 256, 0, stream>>>(w, w_up, src0->nb[1], src0->nb[2], x16.get(),      \
                                                         tb.tiles, tb.ntile, tb.off, sact, sdst, gdst, K, M, wp, n_used); \
    } else {                                                                                                         \
        moe_f16_gemm<T, false, B><<<grid, 256, 0, stream>>>(w, w_up, src0->nb[1], src0->nb[2], x16.get(), tb.tiles,  \
                                                         tb.ntile, tb.off, sact, sdst, gdst, K, M, wp, n_used);   \
    }
#define MOE_F16_LAUNCH(T)                                                                                            \
    if (bn == 2 * MOE_F16_BN) {                                                                                      \
        MOE_F16_LAUNCH_BN(T, 2 * MOE_F16_BN)                                                                         \
    } else {                                                                                                         \
        MOE_F16_LAUNCH_BN(T, MOE_F16_BN)                                                                             \
    }
    if (gufo) {
        const __half * xh = from_h16 ? static_cast<const __half *>(st.buf) : reinterpret_cast<const __half *>(x16.get());
        if (gu && h16_out) {
            const dim3 g((unsigned) (M / 64), (unsigned) max_tiles, 1);
            if (t0 == GGML_TYPE_Q5_K) {
                moe_gufo::pair_kernel<true, true><<<g, 256, 0, stream>>>(w, w_up, src0->nb[1], src0->nb[2], xh, tb.tiles,
                                                                         tb.ntile, tb.off, sact, sdst, st.buf, M, K);
            } else {
                moe_gufo::pair_kernel<false, true><<<g, 256, 0, stream>>>(w, w_up, src0->nb[1], src0->nb[2], xh, tb.tiles,
                                                                          tb.ntile, tb.off, sact, sdst, st.buf, M, K);
            }
            ggml_cuda_det_hash_bytes(ctx, st.buf, (size_t) n_slot * M * sizeof(__half), -1, "h16-stash-written");
        } else if (gu) {
            const dim3 g((unsigned) (M / 64), (unsigned) max_tiles, 1);
            if (t0 == GGML_TYPE_Q5_K) {
                moe_gufo::pair_kernel<true><<<g, 256, 0, stream>>>(w, w_up, src0->nb[1], src0->nb[2], xh, tb.tiles,
                                                                   tb.ntile, tb.off, sact, sdst, gdst, M, K);
            } else {
                moe_gufo::pair_kernel<false><<<g, 256, 0, stream>>>(w, w_up, src0->nb[1], src0->nb[2], xh, tb.tiles,
                                                                    tb.ntile, tb.off, sact, sdst, gdst, M, K);
            }
        } else {
            const dim3 g((unsigned) (M / 128), (unsigned) max_tiles, 1);
            __half *   oh = reinterpret_cast<__half *>(h16p);
            if (t0 == GGML_TYPE_Q5_1) {
                moe_gufo::down_kernel<true><<<g, 256, 0, stream>>>(w, src0->nb[1], src0->nb[2], xh, tb.tiles, tb.ntile,
                                                                   tb.off, sact, sdst, oh, M, K);
            } else {
                moe_gufo::down_kernel<false><<<g, 256, 0, stream>>>(w, src0->nb[1], src0->nb[2], xh, tb.tiles,
                                                                    tb.ntile, tb.off, sact, sdst, oh, M, K);
            }
        }
    } else switch (src0->type) {
        case GGML_TYPE_Q4_K: MOE_F16_LAUNCH(GGML_TYPE_Q4_K) break;
        case GGML_TYPE_Q5_K: MOE_F16_LAUNCH(GGML_TYPE_Q5_K) break;
        case GGML_TYPE_Q5_1: MOE_F16_LAUNCH(GGML_TYPE_Q5_1) break;
        case GGML_TYPE_Q8_0: MOE_F16_LAUNCH(GGML_TYPE_Q8_0) break;
        default: GGML_ABORT("moe-f16: type %s", ggml_type_name(src0->type));
    }
#undef MOE_F16_LAUNCH
#undef MOE_F16_LAUNCH_BN
    if (d16 && defer) {
        GGML_ASSERT(shx != nullptr && n_used == 10);
        ggml_cuda_moe_sum_pending & pd = moe_sum_pending_for(ctx.device);
        GGML_ASSERT(pd.key == nullptr && "moe sum in post: the previous sum was never read");
        pd.key    = dst->data;
        pd.h      = h16p;
        pd.w      = (const float *) wts->data;
        pd.shx    = (const float *) shx->data;
        pd.shx_s1 = shx->nb[1] / 4;
        pd.sig    = (const float *) sig->data;
        // GGML_HIP_MOE_SUM_IN_POST=2 (diagnostic): the sum's inputs are copied aside, so the post cannot see them
        // overwritten by nodes between the down and the post
        // =1: the router weights and the gate (n_tokens x 11 floats) are copied aside; held by alloc deps alone they
        // were overwritten before the post (KL 0.528). shx is not copied (42 MB) and is held by its alloc dep only.
        static const int copy_in = [] {
            const char * e = getenv("GGML_HIP_MOE_SUM_IN_POST");
            return e != nullptr ? atoi(e) : 0;
        }();
        if (copy_in == 1 || copy_in == 3) {
            const size_t nw = (size_t) n_tokens * 10, ns = (size_t) n_tokens;
            float * c = (float *) moe_sum_buf_aux(ctx, (nw + ns) * sizeof(float));
            CUDA_CHECK(cudaMemcpyAsync(c, pd.w, nw * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(c + nw, pd.sig, ns * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            pd.w   = c;
            pd.sig = c + nw;
        } else if (copy_in == 2) {
            const size_t nw = (size_t) n_tokens * 10, ns = (size_t) n_tokens, nx = (size_t) n_tokens * pd.shx_s1;
            float * c = (float *) moe_sum_buf_aux(ctx, (nw + ns + nx) * sizeof(float));
            CUDA_CHECK(cudaMemcpyAsync(c, pd.w, nw * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(c + nw, pd.sig, ns * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(c + nw + ns, pd.shx, nx * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            pd.w   = c;
            pd.sig = c + nw;
            pd.shx = c + nw + ns;
        }
        pd.M      = M;
        pd.nt     = n_tokens;
    } else if (d16) {
        const int  M4 = M / 4;
        const dim3 rg((unsigned) ((M4 + 127) / 128), (unsigned) n_tokens, 1);
        if (shx != nullptr) {
            const float * pw = (const float *) wts->data;
            const float * ps = (const float *) sig->data;
            const float * px = (const float *) shx->data;
            // GGML_HIP_MOE_SHEXP_ADD=2 (diagnostic): the sum's small inputs and shx are copied aside first, so an
            // output allocated over one of them cannot change what the sum reads
            static const int sa_copy = [] {
                const char * e = getenv("GGML_HIP_MOE_SHEXP_ADD");
                return e != nullptr ? atoi(e) : 0;
            }();
            if (sa_copy == 2) {
                const size_t nw = (size_t) n_tokens * 10, ns = (size_t) n_tokens, nx = (size_t) n_tokens * (shx->nb[1] / 4);
                float * c = (float *) moe_sum_buf_aux(ctx, (nw + ns + nx) * sizeof(float));
                CUDA_CHECK(cudaMemcpyAsync(c, pw, nw * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(c + nw, ps, ns * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(c + nw + ns, px, nx * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                pw = c;
                ps = c + nw;
                px = c + nw + ns;
            }
            moe_f16_reduce_h<10, true><<<rg, 128, 0, stream>>>(h16p, pw, (float *) dst->data, M4, px, shx->nb[1] / 4, ps);
        } else {
            moe_f16_reduce_h<10><<<rg, 128, 0, stream>>>(h16p, (const float *) wts->data, (float *) dst->data, M4);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_mul_mat_id_moe_f16(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    moe_f16_run(ctx, dst->src[0], nullptr, dst->src[1], dst->src[2], dst);
}

void ggml_cuda_moe_f16_gu(ggml_backend_cuda_context & ctx, const ggml_tensor * up, const ggml_tensor * gate,
                          ggml_tensor * glu, bool h16) {
    moe_f16_run(ctx, gate->src[0], up->src[0], up->src[1], up->src[2], glu, nullptr, false, h16);
}

// GGML_HIP_MOE_F16_D16=1: the down MUL_MAT_ID writes its expert rows in f16 to a scratch and the router-weighted sum
// reads them from there (half the bytes of the f32 rows both ways), in the fixed order of the unfused sum.
static bool moe_f16_d16() {
    static const bool on = []() {
        const char * e = getenv("GGML_HIP_MOE_F16_D16");
        return e != nullptr && atoi(e) != 0;
    }();
    return on;
}

// GGML_HIP_MOE_F16_REDUCE=1: the down MUL_MAT_ID and the router-weighted expert sum after it as one pass,
// accumulated with float atomics (the summation order of a token's experts varies run to run)
bool ggml_cuda_moe_f16_reduce_ok(const ggml_tensor * down, const ggml_tensor * weights, const ggml_tensor * out, int cc) {
    static const bool on = []() {
        const char * e = getenv("GGML_HIP_MOE_F16_REDUCE");
        return e != nullptr && atoi(e) != 0;
    }();
    if ((!on && !moe_f16_d16()) || !ggml_cuda_moe_f16_ok(down, cc) || down->src[1]->ne[1] == 1) {
        return false;
    }
    const int64_t n_used = down->src[2]->ne[0], n_tokens = down->src[1]->ne[2];
    if (!on && (n_used != 10 || n_tokens > 65535 || down->ne[0] % 4 != 0)) {
        return false;
    }
    return weights->type == GGML_TYPE_F32 && ggml_is_contiguous(weights) && ggml_nelements(weights) == n_used * n_tokens &&
           out->type == GGML_TYPE_F32 && ggml_is_contiguous(out) && out->ne[0] == down->ne[0] && out->ne[1] == n_tokens &&
           ggml_nelements(out) == down->ne[0] * n_tokens;
}

void ggml_cuda_moe_f16_reduce(ggml_backend_cuda_context & ctx, const ggml_tensor * down, const ggml_tensor * weights,
                              ggml_tensor * out) {
    moe_f16_run(ctx, down->src[0], nullptr, down->src[1], down->src[2], out, weights, moe_f16_d16());
}

// GGML_HIP_MOE_SHEXP_ADD=1 (with the D16 sum): ffn_out = sum + shx * sig written by the sum itself. shx is the shared
// expert [M, n_tokens] (f32, rows 16-byte aligned), sig its sigmoided gate [1, n_tokens]; out takes the sum's shape.
bool ggml_cuda_moe_f16_shexp_add_ok(const ggml_tensor * down, const ggml_tensor * shx, const ggml_tensor * sig,
                                    const ggml_tensor * out) {
    static const bool on = []() {
        const char * e = getenv("GGML_HIP_MOE_SHEXP_ADD");
        return e != nullptr && atoi(e) != 0;
    }();
    if (!on || !moe_f16_d16()) {
        return false;
    }
    const int64_t M = down->ne[0], n_tokens = down->src[1]->ne[2];
    return shx->type == GGML_TYPE_F32 && sig->type == GGML_TYPE_F32 && out->type == GGML_TYPE_F32 &&
           shx->ne[0] == M && shx->ne[1] == n_tokens && shx->ne[2] == 1 && shx->ne[3] == 1 &&
           shx->nb[0] == 4 && shx->nb[1] % 16 == 0 && ((uintptr_t) shx->data) % 16 == 0 &&
           sig->ne[0] == 1 && sig->ne[1] == n_tokens && ggml_is_contiguous(sig) &&
           ggml_is_contiguous(out) && out->ne[0] == M && out->ne[1] == n_tokens && ggml_nelements(out) == M * n_tokens;
}

void ggml_cuda_moe_f16_reduce_shexp(ggml_backend_cuda_context & ctx, const ggml_tensor * down, const ggml_tensor * weights,
                                    const ggml_tensor * shx, const ggml_tensor * sig, ggml_tensor * out) {
    static bool said = false;
    if (!said) {
        said = true;
        fprintf(stderr, "moe-f16: GGML_HIP_MOE_SHEXP_ADD route, shared expert and ffn_out in the weighted sum (%lld tokens)\n",
                (long long) out->ne[1]);
    }
    moe_f16_run(ctx, down->src[0], nullptr, down->src[1], down->src[2], out, weights, true, false, shx, sig);
}

bool ggml_cuda_moe_sum_in_post_on() {
    static const bool on = [] {
        const char * e = getenv("GGML_HIP_MOE_SUM_IN_POST");
        return e != nullptr && atoi(e) != 0;
    }();
    return on;
}

void ggml_cuda_moe_f16_reduce_shexp_defer(ggml_backend_cuda_context & ctx, const ggml_tensor * down, const ggml_tensor * weights,
                                          const ggml_tensor * shx, const ggml_tensor * sig, ggml_tensor * out) {
    static bool said = false;
    if (!said) {
        said = true;
        fprintf(stderr, "moe-f16: GGML_HIP_MOE_SUM_IN_POST route, the weighted sum moves into the HC post (%lld tokens)\n",
                (long long) out->ne[1]);
    }
    moe_f16_run(ctx, down->src[0], nullptr, down->src[1], down->src[2], out, weights, true, false, shx, sig, true);
}

const ggml_cuda_moe_sum_pending * ggml_cuda_moe_sum_pending_get(int device) {
    const ggml_cuda_moe_sum_pending & pd = moe_sum_pending_for(device);
    return pd.key != nullptr ? &pd : nullptr;
}

void ggml_cuda_moe_sum_pending_clear(int device) {
    moe_sum_pending_for(device) = {};
}

void ggml_cuda_moe_sum_materialize(ggml_backend_cuda_context & ctx) {
    ggml_cuda_moe_sum_pending & pd = moe_sum_pending_for(ctx.device);
    if (pd.key == nullptr) {
        return;
    }
    static bool said = false;
    if (!said) {
        said = true;
        fprintf(stderr, "moe-f16: GGML_HIP_MOE_SUM_IN_POST, a reader other than the HC post took the sum\n");
    }
    const int  M4 = (int) (pd.M / 4);
    const dim3 rg((unsigned) ((M4 + 127) / 128), (unsigned) pd.nt, 1);
    moe_f16_reduce_h<10, true><<<rg, 128, 0, ctx.stream()>>>((const _Float16 *) pd.h, pd.w, (float *) pd.key, M4, pd.shx,
                                                            pd.shx_s1, pd.sig);
    CUDA_CHECK(cudaGetLastError());
    pd = {};
}

void ggml_cuda_moe_gufo_h16_graph_end(ggml_backend_cuda_context & ctx) {
    if (!moe_gufo_h16_flag()) {
        return;
    }
    const moe_h16_stash * st = moe_h16_find(ctx.stream(), false);
    if (st != nullptr && st->key != nullptr) {
        GGML_ABORT("moe gufo h16: the graph ended with the rows of GLU %s (%p) unread", st->glu->name, st->key);
    }
}

// the down's own route conditions in moe_f16_run: gufo D16 with a Q5_1 / Q8_0 weight
bool ggml_cuda_moe_gufo_h16_down_ok(const ggml_tensor * down) {
    if (!moe_gufo_h16_flag() || !moe_gufo_flag() || moe_gufo_q8act() || !moe_f16_d16()) {
        return false;
    }
    const ggml_tensor * w = down->src[0];
    return (w->type == GGML_TYPE_Q5_1 || w->type == GGML_TYPE_Q8_0) && w->ne[1] % 128 == 0 && w->ne[0] % 64 == 0;
}

#else // GGML_USE_HIP

bool ggml_cuda_moe_f16_reduce_ok(const ggml_tensor * down, const ggml_tensor * weights, const ggml_tensor * out, int cc) {
    GGML_UNUSED(down);
    GGML_UNUSED(weights);
    GGML_UNUSED(out);
    GGML_UNUSED(cc);
    return false;
}

void ggml_cuda_moe_f16_reduce(ggml_backend_cuda_context & ctx, const ggml_tensor * down, const ggml_tensor * weights,
                              ggml_tensor * out) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(down);
    GGML_UNUSED(weights);
    GGML_UNUSED(out);
    GGML_ABORT("moe-f16 is HIP only");
}

bool ggml_cuda_moe_f16_ok(const ggml_tensor * dst, int cc) {
    GGML_UNUSED(dst);
    GGML_UNUSED(cc);
    return false;
}

void ggml_cuda_mul_mat_id_moe_f16(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(dst);
    GGML_ABORT("moe-f16 is HIP only");
}

bool ggml_cuda_moe_f16_gu_ok(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu, int cc) {
    GGML_UNUSED(up);
    GGML_UNUSED(gate);
    GGML_UNUSED(glu);
    GGML_UNUSED(cc);
    return false;
}

void ggml_cuda_moe_f16_gu(ggml_backend_cuda_context & ctx, const ggml_tensor * up, const ggml_tensor * gate,
                          ggml_tensor * glu, bool h16) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(up);
    GGML_UNUSED(gate);
    GGML_UNUSED(glu);
    GGML_UNUSED(h16);
    GGML_ABORT("moe-f16 is HIP only");
}

void ggml_cuda_moe_gufo_h16_graph_end(ggml_backend_cuda_context & ctx) {
    GGML_UNUSED(ctx);
}

bool ggml_cuda_moe_gufo_h16_down_ok(const ggml_tensor * down) {
    GGML_UNUSED(down);
    return false;
}

bool ggml_cuda_moe_f16_shexp_add_ok(const ggml_tensor * down, const ggml_tensor * shx, const ggml_tensor * sig,
                                    const ggml_tensor * out) {
    GGML_UNUSED(down);
    GGML_UNUSED(shx);
    GGML_UNUSED(sig);
    GGML_UNUSED(out);
    return false;
}

void ggml_cuda_moe_f16_reduce_shexp(ggml_backend_cuda_context & ctx, const ggml_tensor * down, const ggml_tensor * weights,
                                    const ggml_tensor * shx, const ggml_tensor * sig, ggml_tensor * out) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(down);
    GGML_UNUSED(weights);
    GGML_UNUSED(shx);
    GGML_UNUSED(sig);
    GGML_UNUSED(out);
    GGML_ABORT("moe-f16 is HIP only");
}

bool ggml_cuda_moe_sum_in_post_on() {
    return false;
}

void ggml_cuda_moe_f16_reduce_shexp_defer(ggml_backend_cuda_context & ctx, const ggml_tensor * down, const ggml_tensor * weights,
                                          const ggml_tensor * shx, const ggml_tensor * sig, ggml_tensor * out) {
    GGML_UNUSED(ctx); GGML_UNUSED(down); GGML_UNUSED(weights); GGML_UNUSED(shx); GGML_UNUSED(sig); GGML_UNUSED(out);
    GGML_ABORT("moe-f16 is HIP only");
}

const ggml_cuda_moe_sum_pending * ggml_cuda_moe_sum_pending_get(int device) {
    GGML_UNUSED(device);
    return nullptr;
}

void ggml_cuda_moe_sum_pending_clear(int device) {
    GGML_UNUSED(device);
}

void ggml_cuda_moe_sum_materialize(ggml_backend_cuda_context & ctx) {
    GGML_UNUSED(ctx);
}

#endif // GGML_USE_HIP

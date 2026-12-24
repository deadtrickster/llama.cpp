// Dense MUL_MAT with a Q8_0 weight as dequantize-to-F16 plus a gfx11 f16 WMMA GEMM, after Strata's
// STRATA_PF_GEMM kernel (engine 0.1.77, prefill/wmma_gemm.cu kernel_bk64 + kernel, ported
// verbatim: 128 x 256 x 64 tile, grouped tile order GM=8, LDS stride BK+8).
//
// Why a second path when MMQ exists: on gfx1151 the int8 WMMA and the f16 WMMA issue at the same
// rate (measured, wmma-rate probe), but the MMQ kernel reaches only ~23 TFLOPS on the darwin
// dense shapes while this kernel reaches ~40 (78% of the 51 TFLOPS issue peak). The F16 operands
// cost twice the bytes, so the path only takes shapes where the GEMM is compute-bound: measured
// at M=2048, qkv N10240 K2560 1.44x, attn_q N12288 K2560 1.48x, attn_gate N6144 K2560 1.36x,
// hc_up N10240 K320 2.08x, shexp_down N2560 K640 1.33x over MMQ; ssm_out N2560 K6144 0.70x and
// the N<=512 shapes lose and stay on MMQ. The routing rule below encodes that boundary.
//
// Numerics: the activations are rounded to F16 (10-bit mantissa) instead of Q8_1 (8-bit, block
// scale). Both are approximations of the F32 input and neither is a subset of the other, so
// outputs differ from both the MMQ and the F32 reference at ~1e-3 relative; FP16 saturates at
// 65504, so an activation beyond that becomes inf. Strata's prefill runs the same precision.
#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-reduce.cuh"
#include "common.cuh"
#include "dense-f16.cuh"
#include "ssm-conv.cuh"
#if defined(GGML_USE_HIP)
#include "w8a8-gufo.cuh"
#endif

#include <algorithm>
#include <cstdio>
#include <cstdlib>

// the kernels' bodies build only for gfx11 device passes; the arch macros are absent in host and
// CUDA passes, so the launcher compiles everywhere and gates on the runtime cc instead.
#if defined(GGML_USE_HIP) && defined(RDNA3)
#define DENSE_F16_GFX11 1
#else
#define DENSE_F16_GFX11 0
#endif

// the launcher is host code: the gfx arch macros are only defined in the device pass, so it
// compiles on every HIP build and takes the runtime cc (and the kernels' presence is guaranteed
// by DENSE_F16_GFX11 in the device pass of the same build).
#if defined(GGML_USE_HIP)
#define DENSE_F16_GFX11_HOST 1
#else
#define DENSE_F16_GFX11_HOST 0
#endif

// The kernels below use the HIP _Float16 vector types and are reached only from the HIP launchers;
// nvcc rejects _Float16 in device code, so leave the whole block out of CUDA builds.
#if DENSE_F16_GFX11_HOST

typedef _Float16 h16 __attribute__((ext_vector_type(16)));
typedef float f8 __attribute__((ext_vector_type(8)));

static __device__ __forceinline__ h16 d16_frag(const _Float16 * p) {
    const uint4 a = *reinterpret_cast<const uint4 *>(p), b = *reinterpret_cast<const uint4 *>(p + 8);
    const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(h16, w);
}

namespace pfg {
constexpr int BM = 128, BK = 32, LDK = BK + 8, GM = 8;

// The BK 32 double-buffered kernel: 128 x BN tile, 2 barriers per 32 k.
template <int BN, int WN>
__global__ void __launch_bounds__(256) kernel(const _Float16 * __restrict__ X, const _Float16 * __restrict__ W,
                                              float * __restrict__ Y, int M, int N, int K, int ldy, int accumulate,
                                              int ldx, int ldw) {
#if DENSE_F16_GFX11
    constexpr int TN = WN / 16, NB = BN / 64;
    __shared__ __align__(16) _Float16 sA[2][BM][LDK];
    __shared__ __align__(16) _Float16 sB[2][BN][LDK];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int wm = wave & 1, wn = wave >> 1;
    const int num_m = (M + BM - 1) / BM, num_n = (N + BN - 1) / BN, b = blockIdx.x;
    const int group = b / (GM * num_n), first_m = group * GM, gsize = min(GM, num_m - first_m);
    const int m0 = (first_m + (b % (GM * num_n)) % gsize) * BM, n0 = ((b % (GM * num_n)) / gsize) * BN;
    const int sr = tid >> 2, sq = tid & 3;
    auto ldA = [&](int k0, int r) -> uint4 {
        return *reinterpret_cast<const uint4 *>(X + (size_t) min(m0 + r, M - 1) * ldx + k0 + 8 * sq);
    };
    auto ldB = [&](int k0, int r) -> uint4 {
        return *reinterpret_cast<const uint4 *>(W + (size_t) min(n0 + r, N - 1) * ldw + k0 + 8 * sq);
    };
    f8 acc[4][TN];
    for (int i = 0; i < 4; ++i) for (int j = 0; j < TN; ++j) acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    uint4 ra0 = ldA(0, sr), ra1 = ldA(0, sr + 64), rb0 = ldB(0, sr), rb1 = ldB(0, sr + 64), rb2 = rb0, rb3 = rb0;
    if constexpr (NB > 2) { rb2 = ldB(0, sr + 128); rb3 = ldB(0, sr + 192); }
    int buf = 0;
    *reinterpret_cast<uint4 *>(&sA[0][sr][8 * sq]) = ra0; *reinterpret_cast<uint4 *>(&sA[0][sr + 64][8 * sq]) = ra1;
    *reinterpret_cast<uint4 *>(&sB[0][sr][8 * sq]) = rb0; *reinterpret_cast<uint4 *>(&sB[0][sr + 64][8 * sq]) = rb1;
    if constexpr (NB > 2) { *reinterpret_cast<uint4 *>(&sB[0][sr + 128][8 * sq]) = rb2; *reinterpret_cast<uint4 *>(&sB[0][sr + 192][8 * sq]) = rb3; }
    __syncthreads();
    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = k0 + BK < K;
        if (more) {
            ra0 = ldA(k0 + BK, sr); ra1 = ldA(k0 + BK, sr + 64); rb0 = ldB(k0 + BK, sr); rb1 = ldB(k0 + BK, sr + 64);
            if constexpr (NB > 2) { rb2 = ldB(k0 + BK, sr + 128); rb3 = ldB(k0 + BK, sr + 192); }
        }
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            h16 a[4], bb[TN];
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = d16_frag(&sA[buf][64 * wm + 16 * i + l16][ks]);
#pragma unroll
            for (int j = 0; j < TN; ++j) bb[j] = d16_frag(&sB[buf][WN * wn + 16 * j + l16][ks]);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a[i], bb[j], acc[i][j]);
        }
        if (more) {
            const int nb = buf ^ 1;
            *reinterpret_cast<uint4 *>(&sA[nb][sr][8 * sq]) = ra0; *reinterpret_cast<uint4 *>(&sA[nb][sr + 64][8 * sq]) = ra1;
            *reinterpret_cast<uint4 *>(&sB[nb][sr][8 * sq]) = rb0; *reinterpret_cast<uint4 *>(&sB[nb][sr + 64][8 * sq]) = rb1;
            if constexpr (NB > 2) { *reinterpret_cast<uint4 *>(&sB[nb][sr + 128][8 * sq]) = rb2; *reinterpret_cast<uint4 *>(&sB[nb][sr + 192][8 * sq]) = rb3; }
            __syncthreads();
            buf = nb;
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int n = n0 + WN * wn + 16 * j + l16;
            if (n >= N) continue;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + 64 * wm + 16 * i + 2 * e + hi;
                if (m < M) {
                    float * y = Y + (size_t) m * ldy + n;
                    *y = accumulate ? *y + acc[i][j][e] : acc[i][j][e];
                }
            }
        }
#else
    GGML_UNUSED(X); GGML_UNUSED(W); GGML_UNUSED(Y); GGML_UNUSED(M); GGML_UNUSED(N); GGML_UNUSED(K);
    GGML_UNUSED(ldy); GGML_UNUSED(accumulate); GGML_UNUSED(ldx); GGML_UNUSED(ldw);
    NO_DEVICE_CODE;
#endif
}

// The BK 64 single-buffered kernel: 128 x 256 tile, the next tile held in 12 staging registers,
// 2 barriers per 64 k. Measured the faster of the two on every wide shape (see the file comment).
__global__ void __launch_bounds__(256) kernel_bk64(const _Float16 * __restrict__ X, const _Float16 * __restrict__ W,
                                                   float * __restrict__ Y, int M, int N, int K, int ldy, int accumulate,
                                                   int ldx, int ldw) {
#if DENSE_F16_GFX11
    constexpr int BN = 256, WN = 64, BK64 = 64, LDK64 = BK64 + 8;
    __shared__ __align__(16) _Float16 sA[BM][LDK64];
    __shared__ __align__(16) _Float16 sB[BN][LDK64];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int wm = wave & 1, wn = wave >> 1;
    const int num_m = (M + BM - 1) / BM, num_n = (N + BN - 1) / BN, b = blockIdx.x;
    const int group = b / (GM * num_n), first_m = group * GM, gsize = min(GM, num_m - first_m);
    const int m0 = (first_m + (b % (GM * num_n)) % gsize) * BM, n0 = ((b % (GM * num_n)) / gsize) * BN;
    const int sr = tid >> 3, sq = tid & 7;
    auto ldA = [&](int k0, int r) -> uint4 {
        return *reinterpret_cast<const uint4 *>(X + (size_t) min(m0 + r, M - 1) * ldx + k0 + 8 * sq);
    };
    auto ldB = [&](int k0, int r) -> uint4 {
        return *reinterpret_cast<const uint4 *>(W + (size_t) min(n0 + r, N - 1) * ldw + k0 + 8 * sq);
    };
    uint4 ra0, ra1, ra2, ra3, rb0, rb1, rb2, rb3, rb4, rb5, rb6, rb7;
    auto load = [&](int k0) {
        ra0 = ldA(k0, sr); ra1 = ldA(k0, sr + 32); ra2 = ldA(k0, sr + 64); ra3 = ldA(k0, sr + 96);
        rb0 = ldB(k0, sr); rb1 = ldB(k0, sr + 32); rb2 = ldB(k0, sr + 64); rb3 = ldB(k0, sr + 96);
        rb4 = ldB(k0, sr + 128); rb5 = ldB(k0, sr + 160); rb6 = ldB(k0, sr + 192); rb7 = ldB(k0, sr + 224);
    };
    auto store = [&]() {
        *reinterpret_cast<uint4 *>(&sA[sr][8 * sq]) = ra0; *reinterpret_cast<uint4 *>(&sA[sr + 32][8 * sq]) = ra1;
        *reinterpret_cast<uint4 *>(&sA[sr + 64][8 * sq]) = ra2; *reinterpret_cast<uint4 *>(&sA[sr + 96][8 * sq]) = ra3;
        *reinterpret_cast<uint4 *>(&sB[sr][8 * sq]) = rb0; *reinterpret_cast<uint4 *>(&sB[sr + 32][8 * sq]) = rb1;
        *reinterpret_cast<uint4 *>(&sB[sr + 64][8 * sq]) = rb2; *reinterpret_cast<uint4 *>(&sB[sr + 96][8 * sq]) = rb3;
        *reinterpret_cast<uint4 *>(&sB[sr + 128][8 * sq]) = rb4; *reinterpret_cast<uint4 *>(&sB[sr + 160][8 * sq]) = rb5;
        *reinterpret_cast<uint4 *>(&sB[sr + 192][8 * sq]) = rb6; *reinterpret_cast<uint4 *>(&sB[sr + 224][8 * sq]) = rb7;
    };
    f8 acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    load(0);
    store();
    __syncthreads();
    const int ar = 64 * wm + l16, br = WN * wn + l16;
    for (int k0 = 0; k0 < K; k0 += BK64) {
        const bool more = k0 + BK64 < K;
        if (more) load(k0 + BK64);
#pragma unroll
        for (int ks = 0; ks < BK64; ks += 16) {
            const h16 a0 = d16_frag(&sA[ar][ks]), a1 = d16_frag(&sA[ar + 16][ks]), a2 = d16_frag(&sA[ar + 32][ks]),
                      a3 = d16_frag(&sA[ar + 48][ks]);
            const h16 b0 = d16_frag(&sB[br][ks]), b1 = d16_frag(&sB[br + 16][ks]), b2 = d16_frag(&sB[br + 32][ks]),
                      b3 = d16_frag(&sB[br + 48][ks]);
#define PFG_ROW(i, a) \
    acc[i][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b0, acc[i][0]); \
    acc[i][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b1, acc[i][1]); \
    acc[i][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b2, acc[i][2]); \
    acc[i][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b3, acc[i][3]);
            PFG_ROW(0, a0) PFG_ROW(1, a1) PFG_ROW(2, a2) PFG_ROW(3, a3)
#undef PFG_ROW
        }
        if (more) {
            __syncthreads();
            store();
            __syncthreads();
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + WN * wn + 16 * j + l16;
            if (n >= N) continue;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + 64 * wm + 16 * i + 2 * e + hi;
                if (m < M) {
                    float * y = Y + (size_t) m * ldy + n;
                    *y = accumulate ? *y + acc[i][j][e] : acc[i][j][e];
                }
            }
        }
#else
    GGML_UNUSED(X); GGML_UNUSED(W); GGML_UNUSED(Y); GGML_UNUSED(M); GGML_UNUSED(N); GGML_UNUSED(K);
    GGML_UNUSED(ldy); GGML_UNUSED(accumulate); GGML_UNUSED(ldx); GGML_UNUSED(ldw);
    NO_DEVICE_CODE;
#endif
}
// GGML_HIP_DENSE_Q8W: kernel_bk64 reading the Q8_0 weight itself. A thread holds one weight row's two blocks of
// a stage (68 bytes, 4-byte aligned when K % 64 == 0) and writes them to LDS as f16 d * q, the values
// dequant_q8_0_to_f16_ld would have stored, so the GEMM is bit-identical without the f16 weight copy.
// [gdn-inproj-conv] the conv taps and the silu output of the conv epilogue (unused when conv is false)
struct conv_epi {
    const float * w   = nullptr; // {4, N}, channel n at n*ws
    int           ws  = 0;
    float *       out = nullptr; // silu(conv) rows of N at stride ldo
    int           ldo = 0;
};

template <bool conv>
__global__ void __launch_bounds__(256) kernel_bk64_q8w(const _Float16 * __restrict__ X, const block_q8_0 * __restrict__ W,
                                                       float * __restrict__ Y, int M, int N, int K, int ldy, int ldx,
                                                       const conv_epi epi) {
#if DENSE_F16_GFX11
    constexpr int BN = 256, WN = 64, BK64 = 64, LDK64 = BK64 + 8;
    __shared__ __align__(16) _Float16 sA[BM][LDK64];
    __shared__ __align__(16) _Float16 sB[BN][LDK64];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int wm = wave & 1, wn = wave >> 1;
    const int num_m = (M + BM - 1) / BM, num_n = (N + BN - 1) / BN, b = blockIdx.x;
    const int group = b / (GM * num_n), first_m = group * GM, gsize = min(GM, num_m - first_m);
    const int m0 = (first_m + (b % (GM * num_n)) % gsize) * BM, n0 = ((b % (GM * num_n)) / gsize) * BN;
    const int sr = tid >> 3, sq = tid & 7;
    auto ldA = [&](int k0, int r) -> uint4 {
        return *reinterpret_cast<const uint4 *>(X + (size_t) min(m0 + r, M - 1) * ldx + k0 + 8 * sq);
    };
    // this thread's weight row: 17 words per stage, word 0 = d0 | q[0..1] << 16, word 8 = q[30..31] | d1 ...
    const uint32_t * wrow = reinterpret_cast<const uint32_t *>(W + (size_t) min(n0 + tid, N - 1) * (K / 32));
    uint4 ra0, ra1, ra2, ra3;
    uint32_t rw[17];
    auto load = [&](int k0) {
        ra0 = ldA(k0, sr); ra1 = ldA(k0, sr + 32); ra2 = ldA(k0, sr + 64); ra3 = ldA(k0, sr + 96);
        const uint32_t * p = wrow + (k0 / 64) * 17;
#pragma unroll
        for (int i = 0; i < 17; ++i) rw[i] = p[i];
    };
    auto store = [&]() {
        *reinterpret_cast<uint4 *>(&sA[sr][8 * sq]) = ra0; *reinterpret_cast<uint4 *>(&sA[sr + 32][8 * sq]) = ra1;
        *reinterpret_cast<uint4 *>(&sA[sr + 64][8 * sq]) = ra2; *reinterpret_cast<uint4 *>(&sA[sr + 96][8 * sq]) = ra3;
        // bytes of the 68-byte pair: block 0 = [0, 34), block 1 = [34, 68); byte i sits in rw[i / 4]
        auto byte_at = [&](int i) -> int32_t { return (int32_t) (int8_t) ((rw[i >> 2] >> (8 * (i & 3))) & 0xFF); };
        const float d0 = (float) __builtin_bit_cast(_Float16, (uint16_t) (rw[0] & 0xFFFF));
        const float d1 = (float) __builtin_bit_cast(_Float16, (uint16_t) (rw[8] >> 16));
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int    blk = q >> 2;
            const float  d   = blk ? d1 : d0;
            const int    b0  = blk ? 36 + 8 * (q & 3) : 2 + 8 * q;
            _Float16     h[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) h[j] = (_Float16) (d * byte_at(b0 + j));
            *reinterpret_cast<uint4 *>(&sB[tid][8 * q]) = __builtin_bit_cast(uint4, h);
        }
    };
    f8 acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    load(0);
    store();
    __syncthreads();
    const int ar = 64 * wm + l16, br = WN * wn + l16;
    for (int k0 = 0; k0 < K; k0 += BK64) {
        const bool more = k0 + BK64 < K;
        if (more) load(k0 + BK64);
#pragma unroll
        for (int ks = 0; ks < BK64; ks += 16) {
            const h16 a0 = d16_frag(&sA[ar][ks]), a1 = d16_frag(&sA[ar + 16][ks]), a2 = d16_frag(&sA[ar + 32][ks]),
                      a3 = d16_frag(&sA[ar + 48][ks]);
            const h16 b0 = d16_frag(&sB[br][ks]), b1 = d16_frag(&sB[br + 16][ks]), b2 = d16_frag(&sB[br + 32][ks]),
                      b3 = d16_frag(&sB[br + 48][ks]);
#define PFG_ROW(i, a) \
    acc[i][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b0, acc[i][0]); \
    acc[i][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b1, acc[i][1]); \
    acc[i][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b2, acc[i][2]); \
    acc[i][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b3, acc[i][3]);
            PFG_ROW(0, a0) PFG_ROW(1, a1) PFG_ROW(2, a2) PFG_ROW(3, a3)
#undef PFG_ROW
        }
        if (more) {
            __syncthreads();
            store();
            __syncthreads();
        }
    }
    if constexpr (!conv) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int n = n0 + WN * wn + 16 * j + l16;
                if (n >= N) continue;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int m = m0 + 64 * wm + 16 * i + 2 * e + hi;
                    if (m < M) Y[(size_t) m * ldy + n] = acc[i][j][e];
                }
            }
    } else {
        // A wave holds tokens span0 .. span0 + 63 of 64 channels: lane l16 and lane l16 + 16 share a channel and hold the
        // even and the odd tokens. Each lane takes its partner's tokens, convolves its own parity from the window in
        // registers, and keeps raw only the rows ggml_cuda_conv_edges_run reads. N % 256 == 0, so no lane leaves early.
        const int span0 = m0 + 64 * wm;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int     n  = n0 + WN * wn + 16 * j + l16;
            const float * wc = epi.w + (size_t) n * epi.ws;
            const float   w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
            // tokens 16 i - 3, - 2, - 1 of the previous 16-token block
            float cm3 = 0.0f, cm2 = 0.0f, cm1 = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float ev[8], od[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float own = acc[i][j][e];
                    const float oth = __shfl_xor(own, 16, 32);
                    ev[e] = hi ? oth : own;
                    od[e] = hi ? own : oth;
                    const int tl = 16 * i + 2 * e + hi, m = span0 + tl;
                    if (m < M && (tl < 3 || tl >= GGML_CUDA_CONV_EDGE_SPAN - 3 || m >= M - 3)) {
                        Y[(size_t) m * ldy + n] = own;
                    }
                }
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int tl = 16 * i + 2 * e + hi, m = span0 + tl;
                    // token 16 i + 2 e - k for k = 1, 2, 3, from this block or the previous one
                    const float em1 = e >= 1 ? ev[e >= 1 ? e - 1 : 0] : cm2;
                    const float om1 = e >= 1 ? od[e >= 1 ? e - 1 : 0] : cm1;
                    const float om2 = e >= 2 ? od[e >= 2 ? e - 2 : 0] : e == 1 ? cm1 : cm3;
                    const float x0 = hi ? em1 : om2, x1 = hi ? om1 : em1, x2 = hi ? ev[e] : om1, x3 = hi ? od[e] : ev[e];
                    if (tl >= 3 && m < M) {
                        epi.out[(size_t) m * epi.ldo + n] = ggml_cuda_conv4_silu(x0, x1, x2, x3, w0, w1, w2, w3);
                    }
                }
                cm3 = od[6];
                cm2 = ev[7];
                cm1 = od[7];
            }
        }
    }
#else
    GGML_UNUSED(X); GGML_UNUSED(W); GGML_UNUSED(Y); GGML_UNUSED(M); GGML_UNUSED(N); GGML_UNUSED(K);
    GGML_UNUSED(ldy); GGML_UNUSED(ldx); GGML_UNUSED(epi);
    NO_DEVICE_CODE;
#endif
}

// GGML_HIP_DENSE_GU: the shared expert's gate and up Q8_0 GEMMs and their SwiGLU as kernel_bk64_q8w over both weights
__global__ void __launch_bounds__(256) kernel_bk64_q8w_gu(const _Float16 * __restrict__ X, const block_q8_0 * __restrict__ W,
        const block_q8_0 * __restrict__ W2, float * __restrict__ Y, int M, int N, int K, int ldy, int ldx) {
#if DENSE_F16_GFX11
    constexpr int BN = 256, WN = 64, BK64 = 64, LDK64 = BK64 + 8;
    __shared__ __align__(16) _Float16 sA[BM][LDK64];
    __shared__ __align__(16) _Float16 sB[BN][LDK64];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int wm = wave & 1, wn = wave >> 1;
    const int num_m = (M + BM - 1) / BM, num_n = N / 128, b = blockIdx.x;
    const int group = b / (GM * num_n), first_m = group * GM, gsize = min(GM, num_m - first_m);
    const int m0 = (first_m + (b % (GM * num_n)) % gsize) * BM, n0 = ((b % (GM * num_n)) / gsize) * 128;
    const int sr = tid >> 3, sq = tid & 7;
    auto ldA = [&](int k0, int r) -> uint4 {
        return *reinterpret_cast<const uint4 *>(X + (size_t) min(m0 + r, M - 1) * ldx + k0 + 8 * sq);
    };
    // this thread's weight row: 17 words per stage, word 0 = d0 | q[0..1] << 16, word 8 = q[30..31] | d1 ...
    const uint32_t * wrow = reinterpret_cast<const uint32_t *>((tid < 128 ? W : W2) + (size_t) (n0 + (tid & 127)) * (K / 32));
    uint4 ra0, ra1, ra2, ra3;
    uint32_t rw[17];
    auto load = [&](int k0) {
        ra0 = ldA(k0, sr); ra1 = ldA(k0, sr + 32); ra2 = ldA(k0, sr + 64); ra3 = ldA(k0, sr + 96);
        const uint32_t * p = wrow + (k0 / 64) * 17;
#pragma unroll
        for (int i = 0; i < 17; ++i) rw[i] = p[i];
    };
    auto store = [&]() {
        *reinterpret_cast<uint4 *>(&sA[sr][8 * sq]) = ra0; *reinterpret_cast<uint4 *>(&sA[sr + 32][8 * sq]) = ra1;
        *reinterpret_cast<uint4 *>(&sA[sr + 64][8 * sq]) = ra2; *reinterpret_cast<uint4 *>(&sA[sr + 96][8 * sq]) = ra3;
        // bytes of the 68-byte pair: block 0 = [0, 34), block 1 = [34, 68); byte i sits in rw[i / 4]
        auto byte_at = [&](int i) -> int32_t { return (int32_t) (int8_t) ((rw[i >> 2] >> (8 * (i & 3))) & 0xFF); };
        const float d0 = (float) __builtin_bit_cast(_Float16, (uint16_t) (rw[0] & 0xFFFF));
        const float d1 = (float) __builtin_bit_cast(_Float16, (uint16_t) (rw[8] >> 16));
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int    blk = q >> 2;
            const float  d   = blk ? d1 : d0;
            const int    b0  = blk ? 36 + 8 * (q & 3) : 2 + 8 * q;
            _Float16     h[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) h[j] = (_Float16) (d * byte_at(b0 + j));
            *reinterpret_cast<uint4 *>(&sB[tid][8 * q]) = __builtin_bit_cast(uint4, h);
        }
    };
    f8 acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    load(0);
    store();
    __syncthreads();
    const int ar = 64 * wm + l16, br = WN * wn + l16;
    for (int k0 = 0; k0 < K; k0 += BK64) {
        const bool more = k0 + BK64 < K;
        if (more) load(k0 + BK64);
#pragma unroll
        for (int ks = 0; ks < BK64; ks += 16) {
            const h16 a0 = d16_frag(&sA[ar][ks]), a1 = d16_frag(&sA[ar + 16][ks]), a2 = d16_frag(&sA[ar + 32][ks]),
                      a3 = d16_frag(&sA[ar + 48][ks]);
            const h16 b0 = d16_frag(&sB[br][ks]), b1 = d16_frag(&sB[br + 16][ks]), b2 = d16_frag(&sB[br + 32][ks]),
                      b3 = d16_frag(&sB[br + 48][ks]);
#define PFG_ROW(i, a) \
    acc[i][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b0, acc[i][0]); \
    acc[i][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b1, acc[i][1]); \
    acc[i][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b2, acc[i][2]); \
    acc[i][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b3, acc[i][3]);
            PFG_ROW(0, a0) PFG_ROW(1, a1) PFG_ROW(2, a2) PFG_ROW(3, a3)
#undef PFG_ROW
        }
        if (more) {
            __syncthreads();
            store();
            __syncthreads();
        }
    }
    // rows 0..127 of the tile are gate features, 128..255 the up rows of the same features (waves wn 2, 3):
    // each 64-row half parks its gate sums in LDS, then the up waves write silu(g) * u
    float (*sG)[129] = reinterpret_cast<float (*)[129]>(&sB[0][0]);
    static_assert(sizeof(float) * 64 * 129 <= sizeof(sB), "gate sums fit sB");
    GGML_UNUSED(ldy);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        __syncthreads();
        if (wm == h && wn < 2) {
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
#pragma unroll
                    for (int e = 0; e < 8; ++e) sG[16 * i + 2 * e + hi][WN * wn + 16 * j + l16] = acc[i][j][e];
        }
        __syncthreads();
        if (wm == h && wn >= 2) {
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int f = WN * (wn - 2) + 16 * j + l16;
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int ml = 16 * i + 2 * e + hi, m = m0 + 64 * h + ml;
                        if (m < M) {
                            const float g = sG[ml][f];
                            Y[(size_t) m * N + n0 + f] = g / (1.0f + expf(-g)) * acc[i][j][e];
                        }
                    }
                }
        }
    }
#else
    GGML_UNUSED(X); GGML_UNUSED(W); GGML_UNUSED(W2); GGML_UNUSED(Y); GGML_UNUSED(M); GGML_UNUSED(N); GGML_UNUSED(K);
    GGML_UNUSED(ldy); GGML_UNUSED(ldx);
    NO_DEVICE_CODE;
#endif
}
// kernel_bk64 with the qwen4exp HC_PRE (gated mean over the hc streams) as its epilogue: the gate
// [M, N = hc*n_embd] is never written (GGML_HIP_HC_PRE_GEMM).
__global__ void __launch_bounds__(256) kernel_bk64_hcpre(const _Float16 * __restrict__ X, const _Float16 * __restrict__ W,
                                                   float * __restrict__ Y, int M, int N, int K, int ldy, int accumulate,
                                                   int ldx, int ldw, const float * __restrict__ XN, int ldxn, int n_embd, float scale) {
#if DENSE_F16_GFX11
    constexpr int BN = 256, WN = 64, BK64 = 64, LDK64 = BK64 + 8;
    __shared__ __align__(16) _Float16 sA[BM][LDK64];
    __shared__ __align__(16) _Float16 sB[BN][LDK64];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int wm = wave & 1, wn = wave >> 1;
    const int num_m = (M + BM - 1) / BM, num_n = (N + BN - 1) / BN, b = blockIdx.x;
    const int group = b / (GM * num_n), first_m = group * GM, gsize = min(GM, num_m - first_m);
    const int m0 = (first_m + (b % (GM * num_n)) % gsize) * BM, n0 = ((b % (GM * num_n)) / gsize) * BN;
    const int sr = tid >> 3, sq = tid & 7;
    auto ldA = [&](int k0, int r) -> uint4 {
        return *reinterpret_cast<const uint4 *>(X + (size_t) min(m0 + r, M - 1) * ldx + k0 + 8 * sq);
    };
    auto ldB = [&](int k0, int r) -> uint4 {
        return *reinterpret_cast<const uint4 *>(W + (size_t) min(n0 + r, N - 1) * ldw + k0 + 8 * sq);
    };
    uint4 ra0, ra1, ra2, ra3, rb0, rb1, rb2, rb3, rb4, rb5, rb6, rb7;
    auto load = [&](int k0) {
        ra0 = ldA(k0, sr); ra1 = ldA(k0, sr + 32); ra2 = ldA(k0, sr + 64); ra3 = ldA(k0, sr + 96);
        rb0 = ldB(k0, sr); rb1 = ldB(k0, sr + 32); rb2 = ldB(k0, sr + 64); rb3 = ldB(k0, sr + 96);
        rb4 = ldB(k0, sr + 128); rb5 = ldB(k0, sr + 160); rb6 = ldB(k0, sr + 192); rb7 = ldB(k0, sr + 224);
    };
    auto store = [&]() {
        *reinterpret_cast<uint4 *>(&sA[sr][8 * sq]) = ra0; *reinterpret_cast<uint4 *>(&sA[sr + 32][8 * sq]) = ra1;
        *reinterpret_cast<uint4 *>(&sA[sr + 64][8 * sq]) = ra2; *reinterpret_cast<uint4 *>(&sA[sr + 96][8 * sq]) = ra3;
        *reinterpret_cast<uint4 *>(&sB[sr][8 * sq]) = rb0; *reinterpret_cast<uint4 *>(&sB[sr + 32][8 * sq]) = rb1;
        *reinterpret_cast<uint4 *>(&sB[sr + 64][8 * sq]) = rb2; *reinterpret_cast<uint4 *>(&sB[sr + 96][8 * sq]) = rb3;
        *reinterpret_cast<uint4 *>(&sB[sr + 128][8 * sq]) = rb4; *reinterpret_cast<uint4 *>(&sB[sr + 160][8 * sq]) = rb5;
        *reinterpret_cast<uint4 *>(&sB[sr + 192][8 * sq]) = rb6; *reinterpret_cast<uint4 *>(&sB[sr + 224][8 * sq]) = rb7;
    };
    f8 acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    load(0);
    store();
    __syncthreads();
    const int ar = 64 * wm + l16, br = WN * wn + l16;
    for (int k0 = 0; k0 < K; k0 += BK64) {
        const bool more = k0 + BK64 < K;
        if (more) load(k0 + BK64);
#pragma unroll
        for (int ks = 0; ks < BK64; ks += 16) {
            const h16 a0 = d16_frag(&sA[ar][ks]), a1 = d16_frag(&sA[ar + 16][ks]), a2 = d16_frag(&sA[ar + 32][ks]),
                      a3 = d16_frag(&sA[ar + 48][ks]);
            const h16 b0 = d16_frag(&sB[br][ks]), b1 = d16_frag(&sB[br + 16][ks]), b2 = d16_frag(&sB[br + 32][ks]),
                      b3 = d16_frag(&sB[br + 48][ks]);
#define PFG_ROW(i, a) \
    acc[i][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b0, acc[i][0]); \
    acc[i][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b1, acc[i][1]); \
    acc[i][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b2, acc[i][2]); \
    acc[i][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b3, acc[i][3]);
            PFG_ROW(0, a0) PFG_ROW(1, a1) PFG_ROW(2, a2) PFG_ROW(3, a3)
#undef PFG_ROW
        }
        if (more) {
            __syncthreads();
            store();
            __syncthreads();
        }
    }
    // HC_PRE epilogue: W rows are permuted so that a 256-column tile holds 64 embedding columns of all 4
    // streams, wave wn = stream s. Per 32-row quarter the sigmoids go to LDS (over sB), then every thread
    // reads xn coalesced and sums the streams in order, as dsv4_hc_pre does: Y[m, e] = scale * sum_s x*w.
    GGML_UNUSED(accumulate);
    __syncthreads();
    float * sw = reinterpret_cast<float *>(&sB[0][0]); // [4][32][64]
    const int e0 = n0 / 4;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        if (wm == q / 2) {
#pragma unroll
            for (int ii = 0; ii < 2; ++ii) {
                const int i = 2 * (q % 2) + ii;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int ml = 16 * ii + 2 * e + hi;
                        sw[(wn * 32 + ml) * 64 + 16 * j + l16] = 1.0f / (1.0f + expf(-acc[i][j][e]));
                    }
                }
            }
        }
        __syncthreads();
        const int ec = tid & 63;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int ml = (tid >> 6) + 4 * k;
            const int m  = m0 + 32 * q + ml;
            if (m < M && e0 + ec < n_embd) {
                const float * xr = XN + (size_t) m * ldxn + e0 + ec;
                float sum = 0.0f;
#pragma unroll
                for (int sidx = 0; sidx < 4; ++sidx) {
                    const float xv = xr[(size_t) sidx * n_embd];
                    const float wv = sw[(sidx * 32 + ml) * 64 + ec];
                    sum += xv * wv;
                }
                Y[(size_t) m * ldy + e0 + ec] = scale * sum;
            }
        }
        __syncthreads();
    }
#else
    GGML_UNUSED(X); GGML_UNUSED(W); GGML_UNUSED(Y); GGML_UNUSED(M); GGML_UNUSED(N); GGML_UNUSED(K);
    GGML_UNUSED(ldy); GGML_UNUSED(accumulate); GGML_UNUSED(ldx); GGML_UNUSED(ldw);
    GGML_UNUSED(XN); GGML_UNUSED(ldxn); GGML_UNUSED(n_embd); GGML_UNUSED(scale);
    NO_DEVICE_CODE;
#endif
}
}  // namespace pfg

// Q8_0 weight rows -> F16 rows, one 32-value block per thread.
static __global__ void dequant_q8_0_to_f16(const block_q8_0 * __restrict__ wq, _Float16 * __restrict__ wf, int64_t nblk) {
    const int64_t j = blockIdx.x * (int64_t) blockDim.x + threadIdx.x;
    if (j >= nblk) return;
    const block_q8_0 * blk = wq + j;
    const float d = blk->d;
#pragma unroll
    for (int i = 0; i < 32; i += 2) {
        wf[j * 32 + i]     = (_Float16) (d * blk->qs[i]);
        wf[j * 32 + i + 1] = (_Float16) (d * blk->qs[i + 1]);
    }
}

// F32 activations [M, ldx] -> F16 [M, K], one thread per value.
static __global__ void cvt_f32_to_f16(const float * __restrict__ xf, int64_t ldx, _Float16 * __restrict__ wf, int K,
                                      int64_t n) {
    const int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int m = i / K, k = i - m * K;
    wf[i] = (_Float16) xf[m * ldx + k];
}

// GGML_HIP_STRATA_DENSE: the same conversions with a padded row stride. A row stride that is a
// multiple of 4 KiB (K 6144 in F16 is 12 KiB) puts every row of a tile on the same memory channels;
// Strata's STRATA_PF_PAD (prefill/gemm.cu:1493) pads by 64 halves for that. One thread per block,
// 16-byte stores.
static __global__ void dequant_q8_0_to_f16_ld(const block_q8_0 * __restrict__ wq, _Float16 * __restrict__ wf,
                                              int64_t nblk, int bpr, int64_t ldw) {
    const int64_t j = blockIdx.x * (int64_t) blockDim.x + threadIdx.x;
    if (j >= nblk) return;
    const int64_t row = j / bpr;
    const int     cb  = (int) (j - row * bpr);
    const block_q8_0 blk = wq[j];
    const float d = blk.d;
    uint4 * out = reinterpret_cast<uint4 *>(wf + row * ldw + 32 * cb);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        _Float16 h[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) h[i] = (_Float16) (d * blk.qs[8 * q + i]);
        out[q] = __builtin_bit_cast(uint4, h);
    }
}

// dequant_q8_0_to_f16_ld with the rows reordered from s*n_embd + e to (e/64)*256 + s*64 + e%64 (HC_PRE_GEMM, hc = 4)
static __global__ void dequant_q8_0_to_f16_ld_hcperm(const block_q8_0 * __restrict__ wq, _Float16 * __restrict__ wf,
                                                     int64_t nblk, int bpr, int64_t ldw, int n_embd) {
    const int64_t j = blockIdx.x * (int64_t) blockDim.x + threadIdx.x;
    if (j >= nblk) return;
    const int64_t row = j / bpr;
    const int     cb  = (int) (j - row * bpr);
    const int64_t e = row % n_embd, sidx = row / n_embd;
    const int64_t prow = (e / 64) * 256 + sidx * 64 + (e % 64);
    const block_q8_0 blk = wq[j];
    const float d = blk.d;
    uint4 * out = reinterpret_cast<uint4 *>(wf + prow * ldw + 32 * cb);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        _Float16 h[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) h[i] = (_Float16) (d * blk.qs[8 * q + i]);
        out[q] = __builtin_bit_cast(uint4, h);
    }
}

// F32 activations [M, ldx] -> F16 [M, ldo], eight values per thread (K % 8 == 0).
static __global__ void cvt_f32_to_f16_ld(const float * __restrict__ xf, int64_t ldx, _Float16 * __restrict__ wf,
                                         int K, int64_t ldo, int64_t n8) {
    const int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x;
    if (i >= n8) return;
    const int k8 = K / 8;
    const int64_t m = i / k8;
    const int     k = 8 * (int) (i - m * k8);
    const float4 a = *reinterpret_cast<const float4 *>(xf + m * ldx + k);
    const float4 b = *reinterpret_cast<const float4 *>(xf + m * ldx + k + 4);
    const _Float16 h[8] = {(_Float16) a.x, (_Float16) a.y, (_Float16) a.z, (_Float16) a.w,
                           (_Float16) b.x, (_Float16) b.y, (_Float16) b.z, (_Float16) b.w};
    *reinterpret_cast<uint4 *>(wf + m * ldo + k) = __builtin_bit_cast(uint4, h);
}

// The same conversion with MMQ's activation rounding: each 32-value block is quantized like q8_1
// (d = amax / 127, q = round(x / d)) and stored as f16(d * q), so the GEMM sees the values MMQ sees.
// Four consecutive threads hold one block (K % 32 == 0), so the block max is a 4-lane reduction.
static __global__ void cvt_f32_to_f16_q8_ld(const float * __restrict__ xf, int64_t ldx, _Float16 * __restrict__ wf,
                                            int K, int64_t ldo, int64_t n8) {
    const int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x;
    const bool in = i < n8;
    const int k8 = K / 8;
    const int64_t m = in ? i / k8 : 0;
    const int     k = in ? 8 * (int) (i - m * k8) : 0;
    float v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (in) {
        const float4 a = *reinterpret_cast<const float4 *>(xf + m * ldx + k);
        const float4 b = *reinterpret_cast<const float4 *>(xf + m * ldx + k + 4);
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
    }
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(v[j]));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffull, amax, 1, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffull, amax, 2, 4));
    if (!in) return;
    const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
    _Float16 h[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) h[j] = (_Float16) (d * roundf(v[j] * id));
    *reinterpret_cast<uint4 *>(wf + m * ldo + k) = __builtin_bit_cast(uint4, h);
}

// A tiny-N F32 MUL_MAT (the HC inject: N 4, K 10240) is a GEMV, and rocBLAS runs it as a GEMM
// whose four columns each re-read the whole activation row: 69 GB/s, 1.21 ms at M 2048. Here the N
// weight rows are staged in LDS once per K chunk, so the activation stream is read exactly once.
template <int N, int MT>
__global__ void __launch_bounds__(256) kernel_dotn(const float * __restrict__ W, const float * __restrict__ X,
        float * __restrict__ Y, int M, int K, int ldx, int ldw, int ldy) {
    constexpr int KC = 1024;  // 16 KiB of LDS at N 4, so every block of a prefill batch is resident
    __shared__ float sw[N * KC];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int m0 = blockIdx.x * MT;
    float acc[MT / 8][N];
#pragma unroll
    for (int r = 0; r < MT / 8; ++r)
#pragma unroll
        for (int j = 0; j < N; ++j) acc[r][j] = 0.0f;
    for (int k0 = 0; k0 < K; k0 += KC) {
        const int kc = K - k0 < KC ? K - k0 : KC;
        for (int i = tid; i < N * kc; i += blockDim.x) {
            const int j = i / kc, k = i - j * kc;
            sw[j * KC + k] = W[(size_t) j * ldw + k0 + k];
        }
        __syncthreads();
        const float * x = X + (size_t) (m0 + warp * (MT / 8)) * ldx + k0;
#pragma unroll
        for (int r = 0; r < MT / 8; ++r) {
            if (m0 + warp * (MT / 8) + r >= M) break;
            float a[N];
#pragma unroll
            for (int j = 0; j < N; ++j) a[j] = 0.0f;
            for (int k = lane; k < kc; k += 32) {
                const float xv = x[(size_t) r * ldx + k];
#pragma unroll
                for (int j = 0; j < N; ++j) a[j] += xv * sw[j * KC + k];
            }
#pragma unroll
            for (int j = 0; j < N; ++j) acc[r][j] += a[j];
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < MT / 8; ++r) {
        const int m = m0 + warp * (MT / 8) + r;
        if (m >= M) break;
#pragma unroll
        for (int j = 0; j < N; ++j) {
            const float v = warp_reduce_sum<32>(acc[r][j]);
            if (lane == 0) Y[(size_t) m * ldy + j] = v;
        }
    }
}


// GGML_HIP_HC_UPMIX: hc_up with the gated HC_PRE as epilogue (Strata's gr_upmix), so the [M, hc*n_embd] gate is
// never written. A lane ends with all 4 streams of its (token, column); same f16 operands and k order as bk64.
constexpr int UM_T = 256, UM_D = 16, UM_HC = 4;

// TPB (GGML_HIP_HC_UPMIX_TPB): a block keeps its weight tile for TPB consecutive 256-token tiles
// XNM (GGML_HIP_HC_UPMIX_XN): 1 = xn from f16 rows XH [M][4*n_embd], 2 = from the tiled Q8 copy XQ
template <int K, bool SKIP, bool PF = false, int TPB = 1, int DIAG = 0, int XNM = 0>
__global__ void __launch_bounds__(512) kernel_hc_upmix(const _Float16 * __restrict__ X, int ldx,
        const block_q8_0 * __restrict__ W, int n_embd, const float * __restrict__ XN, int64_t sxn1, int64_t sxn2,
        float * __restrict__ Y, int64_t ldy, int M, float scale, const float * __restrict__ rs,
        const float * __restrict__ wn, const _Float16 * __restrict__ XH = nullptr,
        const int8_t * __restrict__ XQ = nullptr) {
#if DENSE_F16_GFX11
    constexpr int LD = K + 8, BPR = K / 32;
    __shared__ __align__(16) _Float16 sB[UM_HC * UM_D][LD];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int d0 = blockIdx.x * UM_D;
    // PF (GGML_HIP_HC_UPMIX_PREFETCH): the epilogue's XN values are loaded before the weight fill; measured slower
    float xp[PF ? 8 : 1][PF ? UM_HC : 1];
    if constexpr (PF) {
        const int tp0 = blockIdx.y * UM_T + 16 * wave;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int t = min(tp0 + 2 * e + hi, M - 1);
#pragma unroll
            for (int c = 0; c < UM_HC; ++c) xp[e][c] = XN[(int64_t) t * sxn2 + c * sxn1 + d0 + l16];
        }
    }
    for (int i = tid; i < UM_HC * UM_D * BPR; i += 512) {
        const int r = i / BPR, cb = i - r * BPR;
        const int c = r / UM_D, dd = r - c * UM_D;
        const block_q8_0 blk = W[(int64_t) (c * n_embd + d0 + dd) * BPR + cb];
        const float d = blk.d;
        uint4 * out = reinterpret_cast<uint4 *>(&sB[r][32 * cb]);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            _Float16 h[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) h[j] = (_Float16) (d * blk.qs[8 * q + j]);
            out[q] = __builtin_bit_cast(uint4, h);
        }
    }
    __syncthreads();
#pragma unroll 1
    for (int it = 0; it < TPB; ++it) {
    const int t0 = (blockIdx.y * TPB + it) * UM_T + 16 * wave;
    if (t0 >= M) return;
    const int ta = min(t0 + l16, M - 1);
    const _Float16 * arow = X + (int64_t) ta * ldx;
    f8 acc[UM_HC];
#pragma unroll
    for (int c = 0; c < UM_HC; ++c) acc[c] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    if constexpr (DIAG != 2) {
#pragma unroll
    for (int ks = 0; ks < K; ks += 16) {
        const h16 a = d16_frag(arow + ks);
#pragma unroll
        for (int c = 0; c < UM_HC; ++c) acc[c] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, d16_frag(&sB[c * UM_D + l16][ks]), acc[c]);
    }
    }
    const int d = d0 + l16;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int t = t0 + 2 * e + hi;
        if (t >= M) continue;
        const float * xr = XN + (int64_t) t * sxn2 + d;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < UM_HC; ++c) {
            // SKIP: XN is the residual R, and xn = (rs * R) * w_norm as the fused norm computes it
            float xv;
            if constexpr (XNM == 1) {
                xv = (float) XH[(int64_t) t * (UM_HC * n_embd) + c * n_embd + d];
            } else if constexpr (XNM == 2) {
                // tile (t/16, e/32) of 576 bytes: two 256-byte halves of 16 tokens x 16 codes, then 16 F32 scales
                const int     ei = c * n_embd + d, pos = ei & 31;
                const int8_t * tq = XQ + ((int64_t) (t >> 4) * (UM_HC * n_embd / 32) + (ei >> 5)) * 576;
                xv = *(const float *) (tq + 512 + (t & 15) * 4) * (float) tq[(pos >> 4) * 256 + (t & 15) * 16 + (pos & 15)];
            } else {
                const float xs = DIAG == 1 ? 1.0f : PF ? xp[e][c] : xr[c * sxn1];
                xv = SKIP ? (rs[(int64_t) t * UM_HC + c] * xs) * wn[(int64_t) c * n_embd + d] : xs;
            }
            sum += xv * (1.0f / (1.0f + expf(-acc[c][e])));
        }
        Y[(int64_t) t * ldy + d] = scale * sum;
    }
    }
#else
    GGML_UNUSED(X); GGML_UNUSED(ldx); GGML_UNUSED(W); GGML_UNUSED(n_embd); GGML_UNUSED(XN); GGML_UNUSED(sxn1);
    GGML_UNUSED(sxn2); GGML_UNUSED(Y); GGML_UNUSED(ldy); GGML_UNUSED(M); GGML_UNUSED(scale);
    GGML_UNUSED(rs); GGML_UNUSED(wn);
    NO_DEVICE_CODE;
#endif
}

#endif // DENSE_F16_GFX11_HOST

// a flag that reads its env once and treats "0" and the empty string as off
static bool env_flag_on(const char * name) {
    const char * env = getenv(name);
    return env != nullptr && env[0] != '\0' && env[0] != '0';
}

static bool dense_f16_enabled() {
    static const bool on = env_flag_on("GGML_HIP_DENSE_F16");
    return on;
}

static bool strata_dense_enabled() {
    static const bool on = env_flag_on("GGML_HIP_STRATA_DENSE");
    return on;
}

// GGML_HIP_STRATA_DENSE_Q8ACT=1: activations rounded like MMQ's q8_1 before the f16 GEMM, and F32
// weights (the MoE router) left on their own path, so the outputs track MMQ's numerics
static bool strata_dense_q8act() {
    static const bool on = env_flag_on("GGML_HIP_STRATA_DENSE_Q8ACT");
    return on;
}

// GGML_HIP_DENSE_W8A8=1 (with STRATA_DENSE + Q8ACT): narrow or short-K Q8_0 prompt GEMMs (hc_down, the shared
// expert) on Gufo's int8 WMMA GEMM over activations quantized like q8_1 (w8a8-gufo.cuh)
static bool dense_w8a8_enabled() {
    static const bool on = env_flag_on("GGML_HIP_DENSE_W8A8") && env_flag_on("GGML_HIP_STRATA_DENSE") &&
                           env_flag_on("GGML_HIP_STRATA_DENSE_Q8ACT");
    return on;
}


// GGML_HIP_HC_NORM_XF16: a producer that already holds the activations (the fused HC norm) writes the
// q8-rounded f16 copy the STRATA_DENSE GEMM would convert, and leaves it here for the next matmul over
// the same src1. One slot per device; the matmul consumes it or a newer producer replaces it.
#if DENSE_F16_GFX11_HOST
struct dense_x_slot {
    const void * src = nullptr;
    int64_t      M   = 0;
    int64_t      K   = 0;
    _Float16 *   buf = nullptr;
    size_t       cap = 0;
    bool         tiled = false; // GGML_HIP_DENSE_W8A8: buf holds Gufo's tiled Q8 activations, not f16 rows
};

static dense_x_slot & dense_x_slot_for(int device) {
    static dense_x_slot slots[GGML_CUDA_MAX_DEVICES];
    return slots[device];
}
#endif  // DENSE_F16_GFX11_HOST

void * ggml_cuda_dense_x_prepare(ggml_backend_cuda_context & ctx, const void * src, int64_t M, int64_t K, int64_t * ld) {
#if !DENSE_F16_GFX11_HOST
    GGML_UNUSED(ctx); GGML_UNUSED(src); GGML_UNUSED(M); GGML_UNUSED(K); GGML_UNUSED(ld);
    return nullptr;
#else
    static const bool on = env_flag_on("GGML_HIP_HC_NORM_XF16");
    if (!on || !strata_dense_enabled() || !strata_dense_q8act() || M < 64 || K % 32 != 0) {
        return nullptr;
    }
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &status));
    if (status != cudaStreamCaptureStatusNone) {
        return nullptr;
    }
    dense_x_slot & sl = dense_x_slot_for(ctx.device);
    sl.tiled = dense_w8a8_enabled() && M >= 128;
    *ld = sl.tiled ? 0 : K + 64;
    const size_t need = sl.tiled ? (size_t) w8a8_gufo::tiled_bytes(M, K) : (size_t) M * (size_t) *ld * sizeof(_Float16);
    if (sl.cap < need) {
        if (sl.buf) {
            CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
            CUDA_CHECK(cudaFree(sl.buf));
        }
        CUDA_CHECK(cudaMalloc((void **) &sl.buf, need));
        sl.cap = need;
    }
    sl.src = src;
    sl.M   = M;
    sl.K   = K;
    return sl.buf;
#endif
}

void ggml_cuda_dense_x_release(int device) {
#if !DENSE_F16_GFX11_HOST
    GGML_UNUSED(device);
#else
    dense_x_slot_for(device).src = nullptr;
#endif
}

bool ggml_cuda_dense_x_tiled(int device) {
#if !DENSE_F16_GFX11_HOST
    GGML_UNUSED(device);
    return false;
#else
    return dense_x_slot_for(device).tiled;
#endif
}

bool ggml_cuda_hc_xn_skip_on() {
    static const bool on = env_flag_on("GGML_HIP_HC_XN_SKIP") && env_flag_on("GGML_HIP_HC_UPMIX") &&
                           env_flag_on("GGML_HIP_HC_NORM_XF16") && strata_dense_enabled() && strata_dense_q8act();
    return on;
}

int ggml_cuda_hc_upmix_xn_mode() {
    static const int m = [] {
        const char * e = getenv("GGML_HIP_HC_UPMIX_XN");
        const int v = e ? atoi(e) : 0;
        return v == 1 || v == 2 ? v : 0;
    }();
    return m;
}

void * ggml_cuda_hc_xn_f16(ggml_backend_cuda_context & ctx, int64_t nt, int64_t k) {
    static void * buf[GGML_CUDA_MAX_DEVICES] = {};
    static size_t cap[GGML_CUDA_MAX_DEVICES] = {};
    const size_t need = (size_t) nt * (size_t) k * 2;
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

static ggml_cuda_hc_xn_skip & hc_xn_slot(int device) {
    static ggml_cuda_hc_xn_skip slots[GGML_CUDA_MAX_DEVICES];
    return slots[device];
}

float * ggml_cuda_hc_xn_rs(ggml_backend_cuda_context & ctx, int64_t nt) {
    static float * buf[GGML_CUDA_MAX_DEVICES] = {};
    static size_t  cap[GGML_CUDA_MAX_DEVICES] = {};
    const size_t need = (size_t) nt * 4 * sizeof(float);
    if (cap[ctx.device] < need) {
        if (buf[ctx.device]) {
            CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
            CUDA_CHECK(cudaFree(buf[ctx.device]));
        }
        CUDA_CHECK(cudaMalloc((void **) &buf[ctx.device], need));
        cap[ctx.device] = need;
    }
    return buf[ctx.device];
}

void ggml_cuda_hc_xn_set(int device, const ggml_cuda_hc_xn_skip & s) {
    hc_xn_slot(device) = s;
}

const ggml_cuda_hc_xn_skip * ggml_cuda_hc_xn_find(int device, const void * xn) {
    const ggml_cuda_hc_xn_skip & s = hc_xn_slot(device);
    return s.xn != nullptr && s.xn == xn ? &s : nullptr;
}

// GGML_HIP_DENSE_F16_DEBUG=1: log every dispatch instead of once per shape.
static bool dense_f16_debug() {
    static const bool on = env_flag_on("GGML_HIP_DENSE_F16_DEBUG");
    return on;
}

// log a dispatch, deduplicated to one line per kernel and (N, K) shape unless the debug env is set
static void dense_log(const char * kind, int64_t N, int64_t K, int64_t M, const char * which, unsigned grid) {
    static const char * seen_kind[32];
    static int64_t seen_n[32];
    static int64_t seen_k[32];
    static int seen = 0;
    if (!dense_f16_debug()) {
        for (int i = 0; i < seen; ++i) {
            if (seen_kind[i] == kind && seen_n[i] == N && seen_k[i] == K) return;
        }
        if (seen < 32) {
            seen_kind[seen] = kind;
            seen_n[seen] = N;
            seen_k[seen] = K;
            seen++;
        }
    }
    fprintf(stderr, "%s %s: N=%lld K=%lld M=%lld grid=%u\n", kind, which, (long long) N, (long long) K, (long long) M, grid);
}

#if DENSE_F16_GFX11_HOST
// sums the split-K partials [S][M][N] into dst rows of stride ldy
static __global__ void strata_dense_reduce(const float * __restrict__ part, float * __restrict__ y, int S, int64_t M,
                                           int64_t N, int64_t ldy) {
    const int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x;
    if (i >= M * N) return;
    float acc = 0.0f;
    for (int s = 0; s < S; ++s) acc += part[s * M * N + i];
    const int64_t m = i / N;
    y[m * ldy + (i - m * N)] = acc;
}

// The Q8_0 weight shapes GGML_HIP_STRATA_DENSE takes. GGML_HIP_STRATA_DENSE_ALL=1 takes every
// shape the kernels can run, on either path, for measuring the boundary.
static bool strata_dense_all() {
    static const bool all = env_flag_on("GGML_HIP_STRATA_DENSE_ALL");
    return all;
}

static bool strata_dense_route(int64_t N, int64_t K) {
    if (strata_dense_all()) {
        return true;
    }
    // measured at M 2048 (NOTES.md): the wide shapes 1.3-1.5x over MMQ, K 6144 1.47x only with the
    // padded stride; N 512-640 at K 2560 tie MMQ and stay there; N 320 K 10240 takes the split-K form
    return N >= 2048 || (N >= 1024 && K >= 2048) || (N >= 128 && N < 1024 && K >= 8192);
}

// split-K slices for a narrow, long-K product (hc_down: N 320, K 10240): its 128x128 tiles number
// only (M/128)*(N/128), too few blocks for the WGPs, and every block walks all of K
static int strata_dense_split(int64_t N, int64_t K) {
    if (N >= 1024 || K < 8192) {
        return 1;
    }
    // GGML_HIP_DENSE_SPLIT=<s>: the largest split tried (a power of two, default 8); 2 measured best for hc_down at M 2048
    static const int s_max = getenv("GGML_HIP_DENSE_SPLIT") ? atoi(getenv("GGML_HIP_DENSE_SPLIT")) : 8;
    for (int s = s_max; s > 1; s /= 2) {
        if (K % (32 * s) == 0) {
            return s;
        }
    }
    return 1;
}
#endif // DENSE_F16_GFX11_HOST

#if DENSE_F16_GFX11_HOST
// the Q8_0 shapes GGML_HIP_DENSE_W8A8 takes: narrow long-K (hc_down N 320 K 10240). The shared expert down (K 640)
// measured slower than the f16 GEMM (664 vs 602 us at M 4096). GGML_HIP_DENSE_W8A8_ALL=1 takes every Q8_0 shape.
static bool dense_w8a8_route(int64_t N, int64_t K) {
    static const bool all = env_flag_on("GGML_HIP_DENSE_W8A8_ALL");
    return all || (N <= 512 && K >= 8192);
}

// a Q8_0 x F32 MUL_MAT on the W8A8 GEMM; activations from the producer's tiled slot or quantized here
static bool dense_w8a8_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int64_t K = src0->ne[0], N = src0->ne[1], M = src1->ne[1];
    const int64_t ldx = src1->nb[1] / sizeof(float);
    const int64_t ldy = dst->nb[1] / sizeof(float);
    dense_x_slot & sl = dense_x_slot_for(ctx.device);
    const bool from_slot = sl.tiled && sl.src == src1->data && sl.M == M && sl.K == K && ldx == K;
    if (!from_slot && (!dense_w8a8_enabled() || M < 128 || !dense_w8a8_route(N, K))) {
        return false;
    }
    if (K % 32 != 0 || src0->nb[1] != ggml_row_size(GGML_TYPE_Q8_0, K) || src1->nb[0] != sizeof(float) ||
            ldx % 4 != 0 || dst->nb[0] != sizeof(float) || ldy % 4 != 0 || ((uintptr_t) dst->data) % 16 != 0) {
        GGML_ASSERT(!from_slot && "DENSE_W8A8: the tiled slot's consumer cannot run W8A8");
        return false;
    }
    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<char> xq(ctx.pool());
    const void * x_tiled = sl.buf;
    if (from_slot) {
        sl.src = nullptr;
    } else {
        GGML_ASSERT(ggml_cuda_hc_xn_find(ctx.device, src1->data) == nullptr && "HC_XN_SKIP: the GEMM over xn has no tiled copy");
        xq.alloc(w8a8_gufo::tiled_bytes(M, K));
        w8a8_gufo::quantize((const float *) src1->data, ldx, xq.get(), M, K, stream);
        x_tiled = xq.get();
    }
    dense_log("strata-dense", N, K, M, from_slot ? "w8a8-slot" : "w8a8", (unsigned) ((M + 127) / 128));
    w8a8_gufo::launch(src0->data, nullptr, x_tiled, (float *) dst->data, M, N, K, ldy, stream);
    CUDA_CHECK(cudaGetLastError());
    return true;
}
#endif // DENSE_F16_GFX11_HOST

#if DENSE_F16_GFX11_HOST
// the f16 activations at row stride ld for the strata GEMM: the producer's copy from the slot, else converted into x_f16
static const _Float16 * strata_dense_x(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, int64_t M, int64_t K,
                                       int64_t ldx, int64_t ld, _Float16 * x_f16) {
    cudaStream_t  stream = ctx.stream();
    const int64_t n8     = M * K / 8;
    dense_x_slot & sl = dense_x_slot_for(ctx.device);
    if (strata_dense_q8act() && sl.src == src1->data && sl.M == M && sl.K == K && ldx == K) {
        sl.src = nullptr;
        return sl.buf;
    }
    if (ggml_cuda_hc_xn_find(ctx.device, src1->data) != nullptr) {
        GGML_ABORT("HC_XN_SKIP: the GEMM over xn did not get the f16 copy");
    }
    if (strata_dense_q8act()) {
        cvt_f32_to_f16_q8_ld<<<(unsigned) ((n8 + 255) / 256), 256, 0, stream>>>(
                (const float *) src1->data, ldx, x_f16, (int) K, ld, n8);
    } else {
        cvt_f32_to_f16_ld<<<(unsigned) ((n8 + 255) / 256), 256, 0, stream>>>(
                (const float *) src1->data, ldx, x_f16, (int) K, ld, n8);
    }
    return x_f16;
}
#endif // DENSE_F16_GFX11_HOST

bool ggml_cuda_mul_mat_dense_f16(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
#if !DENSE_F16_GFX11_HOST
    GGML_UNUSED(ctx);
    GGML_UNUSED(src0);
    GGML_UNUSED(src1);
    GGML_UNUSED(dst);
    return false;
#else
    const bool strata = strata_dense_enabled();
    if (!dense_f16_enabled() && !strata) {
        return false;
    }
    if (!GGML_CUDA_CC_IS_RDNA3(ggml_cuda_info().devices[ctx.device].cc)) {
        return false;
    }

    // F32 weights (the MoE router, K 2560 N 512) are converted per call; the conversion is the
    // weight's own bytes once, against a BLAS GEMM that measured 2.5 TFLOPS on that shape.
    const bool w_f32 = src0->type == GGML_TYPE_F32;
    if (w_f32 && strata && strata_dense_q8act()) {
        return false;
    }
    if ((src0->type != GGML_TYPE_Q8_0 && !w_f32) || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }

    const int64_t K = src0->ne[0];
    const int64_t N = src0->ne[1];
    const int64_t M = src1->ne[1];

    // the shape boundary measured on gfx1151 (file comment): compute-bound shapes only. Every F32
    // weight that clears N 512 is worth the conversion; the Q8_0 shapes also have to be wide.
    if (M < 64 || K % 32 != 0 || N < (strata && !w_f32 ? 128 : 512)) {
        return false;
    }
    // F16 operands only where the graph allows them: a plain MUL_MAT whose src1 precision is
    // unset or F16 (a BF16 or F32 request means values beyond F16's range are expected)
    // GGML_HIP_STRATA_DENSE_ONLY_N=<N>: route only weights with that many rows, to attribute a divergence to a shape
    static const int64_t only_n = getenv("GGML_HIP_STRATA_DENSE_ONLY_N") ? atoll(getenv("GGML_HIP_STRATA_DENSE_ONLY_N")) : 0;
    if (only_n > 0 && N != only_n) {
        return false;
    }
    const ggml_prec psrc1 = ggml_prec_get_src(dst, 1);
    if (dst->op != GGML_OP_MUL_MAT || (psrc1 != GGML_PREC_UNDEFINED && psrc1 != GGML_PREC_F16)) {
        return false;
    }
    if (!w_f32 && strata && strata_dense_q8act() && dense_w8a8_mul_mat(ctx, src0, src1, dst)) {
        return true;
    }
    if (!w_f32 && !strata && !strata_dense_all() && !(N >= 6144 || (N >= 2048 && K <= 1024))) {
        return false;
    }
    if (!w_f32 && strata && !strata_dense_route(N, K)) {
        return false;
    }

    // contiguity the kernels rely on: full weight rows, 4-byte dst rows, a 16B-aligned src1 row stride
    if (src0->nb[1] != (w_f32 ? (size_t) K * sizeof(float) : ggml_row_size(GGML_TYPE_Q8_0, K))) {
        return false;
    }
    if (dst->nb[0] != sizeof(float)) {
        return false;
    }
    const int64_t ldx = src1->nb[1] / sizeof(float);
    if (src1->nb[0] != sizeof(float) || src1->nb[1] % sizeof(float) != 0 || ldx < K || ldx % 8 != 0) {
        return false;
    }
    const int64_t ldy = dst->nb[1] / sizeof(float);
    if (dst->nb[1] % sizeof(float) != 0 || ldy < N) {
        return false;
    }

    cudaStream_t stream = ctx.stream();

    const int64_t nblk = N * K / 32;
    // the padded stride (strata path only, and only when the weight is Q8_0: an F32 weight keeps
    // the DENSE_F16 conversion and stride)
    const int64_t ld = strata && !w_f32 ? K + 64 : K;
    // GGML_HIP_DENSE_Q8W: the bk64 shapes read the Q8_0 weight in the GEMM, no f16 weight copy
    static const bool q8w_on = env_flag_on("GGML_HIP_DENSE_Q8W");
    const bool q8w = q8w_on && strata && !w_f32 && N >= 1024 && K % 64 == 0 && strata_dense_split(N, K) == 1;
    ggml_cuda_pool_alloc<char> w_f16(ctx.pool());
    if (!q8w) {
        w_f16.alloc(N * ld * (int64_t) sizeof(_Float16));
    }
    ggml_cuda_pool_alloc<char> x_f16(ctx.pool(), M * ld * (int64_t) sizeof(_Float16));

    const _Float16 * x_use = (const _Float16 *) x_f16.get();
    if (ld != K) {
        if (!q8w) {
            dequant_q8_0_to_f16_ld<<<(unsigned) ((nblk + 255) / 256), 256, 0, stream>>>(
                    (const block_q8_0 *) src0->data, (_Float16 *) w_f16.get(), nblk, (int) (K / 32), ld);
        }
        x_use = strata_dense_x(ctx, src1, M, K, ldx, ld, (_Float16 *) x_f16.get());
    } else if (w_f32) {
        cvt_f32_to_f16<<<(unsigned) ((N * K + 255) / 256), 256, 0, stream>>>(
                (const float *) src0->data, K, (_Float16 *) w_f16.get(), (int) K, N * K);
    } else {
        dequant_q8_0_to_f16<<<(unsigned) ((nblk + 127) / 128), 128, 0, stream>>>(
                (const block_q8_0 *) src0->data, (_Float16 *) w_f16.get(), nblk);
    }
    if (ld == K) {
        cvt_f32_to_f16<<<(unsigned) ((M * K + 255) / 256), 256, 0, stream>>>(
                (const float *) src1->data, ldx, (_Float16 *) x_f16.get(), (int) K, M * K);
    }

    const int64_t mt = (M + 127) / 128;
    const int split = strata && !w_f32 ? strata_dense_split(N, K) : 1;
    if (split > 1) {
        const int64_t ks = K / split;
        ggml_cuda_pool_alloc<float> part(ctx.pool(), split * M * N);
        const unsigned grid = (unsigned) (mt * ((N + 127) / 128));
        dense_log("strata-dense", N, K, M, "bk32n-splitk", grid * split);
        for (int sk = 0; sk < split; ++sk) {
            pfg::kernel<128, 32><<<grid, 256, 0, stream>>>(
                    x_use + sk * ks, (const _Float16 *) w_f16.get() + sk * ks,
                    part.get() + sk * M * N, (int) M, (int) N, (int) ks, (int) N, 0, (int) ld, (int) ld);
        }
        strata_dense_reduce<<<(unsigned) ((M * N + 255) / 256), 256, 0, stream>>>(
                part.get(), (float *) dst->data, split, M, N, ldy);
    } else if (q8w) {
        const unsigned grid = (unsigned) (mt * ((N + 255) / 256));
        dense_log("strata-dense", N, K, M, "bk64-q8w", grid);
        pfg::kernel_bk64_q8w<false><<<grid, 256, 0, stream>>>(
                x_use, (const block_q8_0 *) src0->data, (float *) dst->data, (int) M, (int) N, (int) K, (int) ldy, (int) ld,
                pfg::conv_epi{});
    } else if (N >= 1024 && K % 64 == 0) {
        const unsigned grid = (unsigned) (mt * ((N + 255) / 256));
        dense_log(strata ? "strata-dense" : "dense-f16", N, K, M, "bk64", grid);
        pfg::kernel_bk64<<<grid, 256, 0, stream>>>(
                x_use, (const _Float16 *) w_f16.get(), (float *) dst->data,
                (int) M, (int) N, (int) K, (int) ldy, 0, (int) ld, (int) ld);
    } else if (N >= 1024) {
        const unsigned grid = (unsigned) (mt * ((N + 255) / 256));
        dense_log(strata ? "strata-dense" : "dense-f16", N, K, M, "bk32w", grid);
        pfg::kernel<256, 64><<<grid, 256, 0, stream>>>(
                x_use, (const _Float16 *) w_f16.get(), (float *) dst->data,
                (int) M, (int) N, (int) K, (int) ldy, 0, (int) ld, (int) ld);
    } else {
        const unsigned grid = (unsigned) (mt * ((N + 127) / 128));
        dense_log(strata ? "strata-dense" : "dense-f16", N, K, M, "bk32n", grid);
        pfg::kernel<128, 32><<<grid, 256, 0, stream>>>(
                x_use, (const _Float16 *) w_f16.get(), (float *) dst->data,
                (int) M, (int) N, (int) K, (int) ldy, 0, (int) ld, (int) ld);
    }

    CUDA_CHECK(cudaGetLastError());
    return true;
#endif  // !DENSE_F16_GFX11_HOST
}

// GGML_HIP_GDN_INPROJ_CONV: 1 runs the qwen4exp GDN qkv GEMM with its state-form conv and silu in the epilogue,
// 2 also runs the unfused kernels into scratch first and logs bit mismatches to stderr (default 0)
int ggml_cuda_gdn_inproj_conv_mode() {
    static const int mode = [] {
        const char * e = getenv("GGML_HIP_GDN_INPROJ_CONV");
        const int    v = e ? atoi(e) : 0;
        return v == 1 || v == 2 ? v : 0;
    }();
    return mode;
}

// one line per reason, so a set flag that never fuses says why
void ggml_cuda_gdn_inproj_conv_decline(const char * why) {
    static const char * seen[16];
    static int n_seen = 0;
    for (int i = 0; i < n_seen; ++i) {
        if (seen[i] == why) {
            return;
        }
    }
    if (n_seen < 16) {
        seen[n_seen++] = why;
    }
    GGML_LOG_INFO("[gdn-inproj-conv] declined: %s\n", why);
}

#if DENSE_F16_GFX11_HOST
// counts[0..1]: out values that differ / bit patterns that differ, counts[2..3] the same for the cells
static __global__ void gdn_inproj_conv_cmp(const float * a, const float * b, int64_t n, const ggml_cuda_conv_edges e,
                                           const float * cell_ref, unsigned long long * counts) {
    const int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x;
    if (i < n) {
        if (a[i] != b[i]) atomicAdd(&counts[0], 1ull);
        if (__float_as_uint(a[i]) != __float_as_uint(b[i])) atomicAdd(&counts[1], 1ull);
    }
    if (i < e.C * e.n_d) {
        const int64_t c = i % e.C, j = i / e.C;
        const int64_t off = e.idx ? c * e.cell_s0 + j * e.cell_s1 : j * e.cell_s0 + c * e.cell_s1;
        if (e.cell[off] != cell_ref[off]) atomicAdd(&counts[2], 1ull);
        if (__float_as_uint(e.cell[off]) != __float_as_uint(cell_ref[off])) atomicAdd(&counts[3], 1ull);
    }
}
#endif // DENSE_F16_GFX11_HOST

bool ggml_cuda_mul_mat_dense_conv(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, const ggml_tensor * conv, ggml_tensor * silu) {
#if !DENSE_F16_GFX11_HOST
    GGML_UNUSED(ctx); GGML_UNUSED(mm); GGML_UNUSED(conv); GGML_UNUSED(silu);
    return false;
#else
    const int mode = ggml_cuda_gdn_inproj_conv_mode();
    if (mode == 0) {
        return false;
    }
    static const bool q8w_on = env_flag_on("GGML_HIP_DENSE_Q8W");
    if (!strata_dense_enabled() || !strata_dense_q8act() || !q8w_on) {
        ggml_cuda_gdn_inproj_conv_decline("needs GGML_HIP_STRATA_DENSE, STRATA_DENSE_Q8ACT and DENSE_Q8W");
        return false;
    }
    if (!GGML_CUDA_CC_IS_RDNA3(ggml_cuda_info().devices[ctx.device].cc)) {
        ggml_cuda_gdn_inproj_conv_decline("not RDNA3");
        return false;
    }
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    if (src0->type != GGML_TYPE_Q8_0 || src1->type != GGML_TYPE_F32 || mm->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32 ||
            !ggml_is_matrix(src0) || !ggml_is_matrix(src1) || !ggml_is_matrix(mm)) {
        ggml_cuda_gdn_inproj_conv_decline("types or shapes of the matmul");
        return false;
    }
    const int64_t K = src0->ne[0], N = src0->ne[1], M = src1->ne[1];
    const int64_t ldx = src1->nb[1] / sizeof(float);
    const int64_t ldy = mm->nb[1] / sizeof(float);
    const ggml_prec psrc1 = ggml_prec_get_src(mm, 1);
    // the shapes the unfused matmul sends to kernel_bk64_q8w, so the accumulators are the same
    if (K % 64 != 0 || N % 256 != 0 || N < 1024 || !strata_dense_route(N, K) || strata_dense_split(N, K) != 1 ||
            (psrc1 != GGML_PREC_UNDEFINED && psrc1 != GGML_PREC_F16)) {
        ggml_cuda_gdn_inproj_conv_decline("the matmul does not take kernel_bk64_q8w");
        return false;
    }
    dense_x_slot & sl = dense_x_slot_for(ctx.device);
    static const bool w8a8_all = env_flag_on("GGML_HIP_DENSE_W8A8_ALL");
    if ((sl.tiled && sl.src == src1->data) || (dense_w8a8_enabled() && w8a8_all)) {
        ggml_cuda_gdn_inproj_conv_decline("the matmul takes the W8A8 GEMM");
        return false;
    }
    if (src0->nb[1] != ggml_row_size(GGML_TYPE_Q8_0, K) || src1->nb[0] != sizeof(float) || src1->nb[1] % sizeof(float) != 0 ||
            ldx < K || ldx % 8 != 0 || mm->nb[0] != sizeof(float) || ldy != N) {
        ggml_cuda_gdn_inproj_conv_decline("matmul strides");
        return false;
    }
    ggml_cuda_conv_edges e;
    if (const char * why = ggml_cuda_conv_edges_from(conv, e)) {
        ggml_cuda_gdn_inproj_conv_decline(why);
        return false;
    }
    const ggml_tensor * x = conv->src[0];
    if (x->data != mm->data || x->nb[1] != mm->nb[1] || e.C != N || e.n_t != M || !ggml_is_contiguous(silu) ||
            silu->ne[0] != N || silu->ne[1] != M) {
        ggml_cuda_gdn_inproj_conv_decline("the conv does not read the whole matmul");
        return false;
    }
    cudaStream_t stream = ctx.stream();
    const int64_t ld = K + 64;
    ggml_cuda_pool_alloc<char> x_f16(ctx.pool(), M * ld * (int64_t) sizeof(_Float16));
    const _Float16 * x_use = strata_dense_x(ctx, src1, M, K, ldx, ld, (_Float16 *) x_f16.get());
    const unsigned grid = (unsigned) (((M + 127) / 128) * ((N + 255) / 256));

    // mode 2: the unfused GEMM, conv and cells into scratch, before the fused path writes the cells past may alias
    bool cmp = mode == 2;
    if (cmp) {
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
        cmp = status == cudaStreamCaptureStatusNone;
    }
    const int64_t cell_n = e.idx ? (e.C - 1) * e.cell_s0 + (e.n_d - 1) * e.cell_s1 + 1 : (e.n_d - 1) * e.cell_s0 + (e.C - 1) * e.cell_s1 + 1;
    ggml_cuda_pool_alloc<float> raw_ref(ctx.pool()), out_ref(ctx.pool()), cell_ref(ctx.pool());
    if (cmp) {
        raw_ref.alloc(M * N);
        out_ref.alloc(M * N);
        cell_ref.alloc(cell_n);
        pfg::kernel_bk64_q8w<false><<<grid, 256, 0, stream>>>(
                x_use, (const block_q8_0 *) src0->data, raw_ref.get(), (int) M, (int) N, (int) K, (int) N, (int) ld, pfg::conv_epi{});
        ggml_cuda_conv_edges_ref(e, raw_ref.get(), N, out_ref.get(), cell_ref.get(), stream);
    }

    dense_log("strata-dense", N, K, M, "bk64-q8w-conv", grid);
    pfg::conv_epi epi;
    epi.w   = e.w;
    epi.ws  = (int) e.ws;
    epi.out = (float *) silu->data;
    epi.ldo = (int) N;
    pfg::kernel_bk64_q8w<true><<<grid, 256, 0, stream>>>(
            x_use, (const block_q8_0 *) src0->data, (float *) mm->data, (int) M, (int) N, (int) K, (int) ldy, (int) ld, epi);
    ggml_cuda_conv_edges_run(e, (const float *) mm->data, ldy, (float *) silu->data, stream);
    CUDA_CHECK(cudaGetLastError());

    if (cmp) {
        static int64_t calls = 0, bad_calls = 0;
        ggml_cuda_pool_alloc<unsigned long long> counts(ctx.pool(), 4);
        CUDA_CHECK(cudaMemsetAsync(counts.get(), 0, 4 * sizeof(unsigned long long), stream));
        const int64_t n = std::max<int64_t>(M * N, e.C * e.n_d);
        gdn_inproj_conv_cmp<<<(unsigned) ((n + 255) / 256), 256, 0, stream>>>(
                (const float *) silu->data, out_ref.get(), M * N, e, cell_ref.get(), counts.get());
        unsigned long long h[4];
        CUDA_CHECK(cudaMemcpyAsync(h, counts.get(), sizeof(h), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        calls++;
        const bool bad = h[0] + h[1] + h[2] + h[3] != 0;
        bad_calls += bad ? 1 : 0;
        if ((bad && bad_calls <= 8) || calls <= 8 || calls % 256 == 0) {
            fprintf(stderr, "[gdn-inproj-conv] compare call %lld (n_t %lld, %s past): out %llu values / %llu bits differ of %lld, "
                    "cells %llu / %llu of %lld; calls with a difference %lld\n",
                    (long long) calls, (long long) M, e.idx ? "history" : "time-major", h[0], h[1], (long long) (M * N),
                    h[2], h[3], (long long) (e.C * e.n_d), (long long) bad_calls);
        }
    }
    return true;
#endif // !DENSE_F16_GFX11_HOST
}

// GGML_HIP_F32_SPLIT (off by default): an F32 x F32 MUL_MAT (the MoE router N 512, the GDN beta/alpha
// N 48) as one f16 WMMA GEMM over K' = 3K: x = xh + xl and w = wh + wl split into f16 pairs, and
// [xh | xh | xl] . [wh | wl | wh] = xh.wh + xh.wl + xl.wh, accumulated in F32. The dropped xl.wl term
// is ~2^-22 relative, so the result stays near F32 where a plain f16 GEMM would round to 2^-11.
#if DENSE_F16_GFX11_HOST
static __global__ void split_f32_to_f16x3(const float * __restrict__ src, int64_t lds, _Float16 * __restrict__ dst,
                                          int K, int64_t ldd, int64_t n4, int w_order) {
    const int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const int k4 = K / 4;
    const int64_t r = i / k4;
    const int     k = 4 * (int) (i - r * k4);
    const float4 v = *reinterpret_cast<const float4 *>(src + r * lds + k);
    const float f[4] = {v.x, v.y, v.z, v.w};
    _Float16 hi[4], lo[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        hi[j] = (_Float16) f[j];
        lo[j] = (_Float16) (f[j] - (float) hi[j]);
    }
    _Float16 * d = dst + r * ldd + k;
    const uint2 h = __builtin_bit_cast(uint2, hi), l = __builtin_bit_cast(uint2, lo);
    // activations [hi | hi | lo], weights [hi | lo | hi]
    *reinterpret_cast<uint2 *>(d)         = h;
    *reinterpret_cast<uint2 *>(d + K)     = w_order ? l : h;
    *reinterpret_cast<uint2 *>(d + 2 * K) = w_order ? h : l;
}
#endif  // DENSE_F16_GFX11_HOST

bool ggml_cuda_mul_mat_f32_split(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
#if !DENSE_F16_GFX11_HOST
    GGML_UNUSED(ctx);
    GGML_UNUSED(src0);
    GGML_UNUSED(src1);
    GGML_UNUSED(dst);
    return false;
#else
    static const bool on = env_flag_on("GGML_HIP_F32_SPLIT");
    if (!on || !GGML_CUDA_CC_IS_RDNA3(ggml_cuda_info().devices[ctx.device].cc)) {
        return false;
    }
    if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || dst->op != GGML_OP_MUL_MAT) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }
    const int64_t K = src0->ne[0];
    const int64_t N = src0->ne[1];
    const int64_t M = src1->ne[1];
    static const int64_t min_n = getenv("GGML_HIP_F32_SPLIT_MIN_N") ? atoll(getenv("GGML_HIP_F32_SPLIT_MIN_N")) : 128;
    if (M < 64 || N < min_n || K % 32 != 0 || K > (1 << 20)) {
        return false;
    }
    if (src0->nb[0] != sizeof(float) || src0->nb[1] % 16 != 0 || ((uintptr_t) src0->data) % 16 != 0) {
        return false;
    }
    if (src1->nb[0] != sizeof(float) || src1->nb[1] % 16 != 0 || ((uintptr_t) src1->data) % 16 != 0) {
        return false;
    }
    if (dst->nb[0] != sizeof(float) || dst->nb[1] % sizeof(float) != 0 || (int64_t) (dst->nb[1] / sizeof(float)) < N) {
        return false;
    }
    const int64_t K3  = 3 * K;
    const int64_t ld  = K3 + 64;
    const int64_t ldw = src0->nb[1] / sizeof(float);
    const int64_t ldx = src1->nb[1] / sizeof(float);
    const int64_t ldy = dst->nb[1] / sizeof(float);

    cudaStream_t stream = ctx.stream();
    // persistent scratch, not the pool: pool churn from these 40 MB requests moved the other GEMMs'
    // buffers onto freshly mapped memory (measured +8% on the dense Q8_0 GEMMs)
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
    static _Float16 * scratch[GGML_CUDA_MAX_DEVICES] = {};
    static size_t     scratch_cap[GGML_CUDA_MAX_DEVICES] = {};
    const size_t need = (size_t) (N + M) * (size_t) ld * sizeof(_Float16);
    if (scratch_cap[ctx.device] < need) {
        if (status != cudaStreamCaptureStatusNone) {
            return false;
        }
        // the old scratch is never freed: graphs captured before this growth still name it, and a
        // replay after a free wrote into unmapped memory (illegal access in split_f32_to_f16x3)
        CUDA_CHECK(cudaMalloc((void **) &scratch[ctx.device], need));
        scratch_cap[ctx.device] = need;
    }
    _Float16 * w16 = scratch[ctx.device];
    _Float16 * x16 = w16 + N * ld;
    const int64_t nw4 = N * K / 4, nx4 = M * K / 4;
    split_f32_to_f16x3<<<(unsigned) ((nw4 + 255) / 256), 256, 0, stream>>>((const float *) src0->data, ldw, w16, (int) K, ld, nw4, 1);
    split_f32_to_f16x3<<<(unsigned) ((nx4 + 255) / 256), 256, 0, stream>>>((const float *) src1->data, ldx, x16, (int) K, ld, nx4, 0);

    const int64_t mt = (M + 127) / 128;
    if (N >= 1024) {
        const unsigned grid = (unsigned) (mt * ((N + 255) / 256));
        dense_log("f32-split", N, K, M, "bk32w", grid);
        pfg::kernel<256, 64><<<grid, 256, 0, stream>>>(x16, w16, (float *) dst->data,
                (int) M, (int) N, (int) K3, (int) ldy, 0, (int) ld, (int) ld);
    } else {
        const unsigned grid = (unsigned) (mt * ((N + 127) / 128));
        dense_log("f32-split", N, K, M, "bk32n", grid);
        pfg::kernel<128, 32><<<grid, 256, 0, stream>>>(x16, w16, (float *) dst->data,
                (int) M, (int) N, (int) K3, (int) ldy, 0, (int) ld, (int) ld);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
#endif  // !DENSE_F16_GFX11_HOST
}

#if DENSE_F16_GFX11_HOST
static bool ggml_cuda_mul_mat_hc_upmix(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, const ggml_tensor * pre);
#endif

bool ggml_cuda_mul_mat_hc_pre_gemm(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, const ggml_tensor * pre) {
#if !DENSE_F16_GFX11_HOST
    GGML_UNUSED(ctx); GGML_UNUSED(mm); GGML_UNUSED(pre);
    return false;
#else
    static const bool on = env_flag_on("GGML_HIP_HC_PRE_GEMM");
    static const bool upmix = env_flag_on("GGML_HIP_HC_UPMIX");
    if ((!on && !upmix) || !strata_dense_enabled() || !strata_dense_q8act() || !GGML_CUDA_CC_IS_RDNA3(ggml_cuda_info().devices[ctx.device].cc)) {
        return false;
    }
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    const ggml_tensor * xn   = pre->src[0];
    if (src0->type != GGML_TYPE_Q8_0 || src1->type != GGML_TYPE_F32 || mm->type != GGML_TYPE_F32 || pre->type != GGML_TYPE_F32 ||
            xn->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t K = src0->ne[0], N = src0->ne[1], M = src1->ne[1];
    const int64_t n_embd = xn->ne[0], hc = xn->ne[1];
    if (hc != 4 || N != hc * n_embd || n_embd % 64 != 0 || K % 64 != 0 || M < 64 || xn->ne[2] != M || pre->ne[0] != n_embd ||
            pre->ne[1] != M || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    if (src0->nb[1] != ggml_row_size(GGML_TYPE_Q8_0, K) || src1->nb[0] != sizeof(float) || src1->nb[1] % 16 != 0 ||
            xn->nb[0] != sizeof(float) || xn->nb[1] != n_embd * sizeof(float) || pre->nb[0] != sizeof(float)) {
        return false;
    }
    if (upmix && ggml_cuda_mul_mat_hc_upmix(ctx, mm, pre)) {
        return true;
    }
    if (!on) {
        return false;
    }
    const int64_t ldx  = src1->nb[1] / sizeof(float);
    const int64_t ldxn = xn->nb[2] / sizeof(float);
    const int64_t ldy  = pre->nb[1] / sizeof(float);
    const int64_t ld   = K + 64;

    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<char> w_f16(ctx.pool(), N * ld * (int64_t) sizeof(_Float16));
    ggml_cuda_pool_alloc<char> x_f16(ctx.pool(), M * ld * (int64_t) sizeof(_Float16));
    const int64_t nblk = N * K / 32;
    dequant_q8_0_to_f16_ld_hcperm<<<(unsigned) ((nblk + 255) / 256), 256, 0, stream>>>(
            (const block_q8_0 *) src0->data, (_Float16 *) w_f16.get(), nblk, (int) (K / 32), ld, (int) n_embd);
    const int64_t n8 = M * K / 8;
    cvt_f32_to_f16_q8_ld<<<(unsigned) ((n8 + 255) / 256), 256, 0, stream>>>(
            (const float *) src1->data, ldx, (_Float16 *) x_f16.get(), (int) K, ld, n8);
    const int64_t mt = (M + 127) / 128;
    const unsigned grid = (unsigned) (mt * (N / 256));
    dense_log("strata-dense-hcpre", N, K, M, "bk64", grid);
    pfg::kernel_bk64_hcpre<<<grid, 256, 0, stream>>>(
            (const _Float16 *) x_f16.get(), (const _Float16 *) w_f16.get(), (float *) pre->data,
            (int) M, (int) N, (int) K, (int) ldy, 0, (int) ld, (int) ld, (const float *) xn->data, (int) ldxn, (int) n_embd,
            ggml_get_op_params_f32(pre, 0));
    CUDA_CHECK(cudaGetLastError());
    return true;
#endif
}

#if DENSE_F16_GFX11_HOST
// GGML_HIP_HC_UPMIX: kernel_hc_upmix for the darwin shape (hc 4, K 320); everything else keeps its path
static bool hc_upmix_shape_ok(const ggml_tensor * mm, const ggml_tensor * pre) {
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    const ggml_tensor * xn   = pre->src[0];
    const int64_t K = src0->ne[0], N = src0->ne[1], M = src1->ne[1];
    const int64_t n_embd = xn->ne[0], hc = xn->ne[1];
    if (src0->type != GGML_TYPE_Q8_0 || src1->type != GGML_TYPE_F32 || mm->type != GGML_TYPE_F32 || pre->type != GGML_TYPE_F32 ||
            xn->type != GGML_TYPE_F32) {
        return false;
    }
    if (K != 320 || hc != UM_HC || N != hc * n_embd || n_embd % 64 != 0 || M < 64 || M > 65535 * UM_T || xn->ne[2] != M ||
            pre->ne[0] != n_embd || pre->ne[1] != M || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    return src0->nb[1] == ggml_row_size(GGML_TYPE_Q8_0, K) && src1->nb[0] == sizeof(float) && src1->nb[1] % 16 == 0 &&
           xn->nb[0] == sizeof(float) && xn->nb[1] == n_embd * sizeof(float) && pre->nb[0] == sizeof(float);
}

static bool ggml_cuda_mul_mat_hc_upmix(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, const ggml_tensor * pre) {
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    const ggml_tensor * xn   = pre->src[0];
    const int64_t K = src0->ne[0], N = src0->ne[1], M = src1->ne[1];
    const int64_t n_embd = xn->ne[0], hc = xn->ne[1];
    if (K != 320 || hc != UM_HC || N != hc * n_embd || n_embd % UM_D != 0 || M < 1 || M > 65535 * UM_T || xn->ne[2] != M ||
            pre->ne[0] != n_embd || pre->ne[1] != M || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    if (src0->nb[1] != ggml_row_size(GGML_TYPE_Q8_0, K) || src1->nb[0] != sizeof(float) || src1->nb[1] % 16 != 0 ||
            xn->nb[0] != sizeof(float) || pre->nb[0] != sizeof(float)) {
        return false;
    }
    const int64_t ldx = src1->nb[1] / sizeof(float);
    const int64_t ld  = K + 64;
    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<char> x_f16(ctx.pool(), M * ld * (int64_t) sizeof(_Float16));
    const int64_t n8 = M * K / 8;
    cvt_f32_to_f16_q8_ld<<<(unsigned) ((n8 + 255) / 256), 256, 0, stream>>>(
            (const float *) src1->data, ldx, (_Float16 *) x_f16.get(), (int) K, ld, n8);
    // GGML_HIP_HC_UPMIX_TPB=2|4|8 (default 1): fewer blocks, each over that many token tiles with one weight fill
    static const int tpb = [] {
        const char * e = getenv("GGML_HIP_HC_UPMIX_TPB");
        const int v = e ? atoi(e) : 1;
        return v == 2 || v == 4 || v == 8 ? v : 1;
    }();
    const int64_t n_tt = (M + UM_T - 1) / UM_T;
    const dim3 grid((unsigned) (n_embd / UM_D), (unsigned) ((n_tt + tpb - 1) / tpb));
    const ggml_cuda_hc_xn_skip * sk = ggml_cuda_hc_xn_find(ctx.device, xn->data);
    dense_log("strata-dense-upmix", N, K, M, sk ? "upmix-rs" : "upmix", grid.x * grid.y);
    if (sk) {
        GGML_ASSERT(sk->nt == M && sk->n_embd == n_embd);
        static const bool pf = env_flag_on("GGML_HIP_HC_UPMIX_PREFETCH");
        static const int diag = getenv("GGML_HIP_HC_UPMIX_DIAG") ? atoi(getenv("GGML_HIP_HC_UPMIX_DIAG")) : 0;
        const int xnm = sk->x16 != nullptr ? 1 : sk->q8t != nullptr ? 2 : 0;
        auto k = xnm == 1 ? kernel_hc_upmix<320, true, false, 1, 0, 1> : xnm == 2 ? kernel_hc_upmix<320, true, false, 1, 0, 2>
               : diag == 1 ? kernel_hc_upmix<320, true, false, 1, 1> : diag == 2 ? kernel_hc_upmix<320, true, false, 1, 2>
               : pf ? kernel_hc_upmix<320, true, true> : tpb == 2 ? kernel_hc_upmix<320, true, false, 2>
               : tpb == 4 ? kernel_hc_upmix<320, true, false, 4> : tpb == 8 ? kernel_hc_upmix<320, true, false, 8>
               : kernel_hc_upmix<320, true, false>;
        if (xnm != 0) {
            static bool said = false;
            if (!said) {
                said = true;
                GGML_LOG_INFO("%s: GGML_HIP_HC_UPMIX_XN=%d, the upmix reads xn as %s\n", __func__, xnm,
                              xnm == 1 ? "f16 rows" : "the tiled Q8 copy");
            }
        }
        k<<<grid, 512, 0, stream>>>(
                (const _Float16 *) x_f16.get(), (int) ld, (const block_q8_0 *) src0->data, (int) n_embd,
                sk->R, sk->sr1, sk->sr2, (float *) pre->data, pre->nb[1] / sizeof(float), (int) M,
                ggml_get_op_params_f32(pre, 0), sk->rs, sk->w, (const _Float16 *) sk->x16, (const int8_t *) sk->q8t);
        ggml_cuda_hc_xn_set(ctx.device, {});
    } else {
        static const bool pf = env_flag_on("GGML_HIP_HC_UPMIX_PREFETCH");
        // GGML_HIP_HC_UPMIX_DIAG=1|2 (timing only, wrong results): no XN reads | no WMMA
        static const int diag = getenv("GGML_HIP_HC_UPMIX_DIAG") ? atoi(getenv("GGML_HIP_HC_UPMIX_DIAG")) : 0;
        auto k = diag == 1 ? kernel_hc_upmix<320, false, false, 1, 1> : diag == 2 ? kernel_hc_upmix<320, false, false, 1, 2>
               : pf ? kernel_hc_upmix<320, false, true> : tpb == 2 ? kernel_hc_upmix<320, false, false, 2>
               : tpb == 4 ? kernel_hc_upmix<320, false, false, 4> : tpb == 8 ? kernel_hc_upmix<320, false, false, 8>
               : kernel_hc_upmix<320, false, false>;
        k<<<grid, 512, 0, stream>>>(
                (const _Float16 *) x_f16.get(), (int) ld, (const block_q8_0 *) src0->data, (int) n_embd,
                (const float *) xn->data, xn->nb[1] / sizeof(float), xn->nb[2] / sizeof(float),
                (float *) pre->data, pre->nb[1] / sizeof(float), (int) M, ggml_get_op_params_f32(pre, 0), nullptr, nullptr, nullptr, nullptr);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}
#endif // DENSE_F16_GFX11_HOST

bool ggml_cuda_hc_upmix_takes(const ggml_tensor * mm, const ggml_tensor * pre, int cc) {
#if !DENSE_F16_GFX11_HOST
    GGML_UNUSED(mm); GGML_UNUSED(pre); GGML_UNUSED(cc);
    return false;
#else
    return env_flag_on("GGML_HIP_HC_UPMIX") && strata_dense_enabled() && strata_dense_q8act() && GGML_CUDA_CC_IS_RDNA3(cc) &&
           ggml_get_op_params_i32(pre, 1) != 0 && hc_upmix_shape_ok(mm, pre);
#endif
}

bool ggml_cuda_mul_mat_dense_gu(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up, ggml_tensor * glu) {
#if !DENSE_F16_GFX11_HOST
    GGML_UNUSED(ctx); GGML_UNUSED(gate); GGML_UNUSED(up); GGML_UNUSED(glu);
    return false;
#else
    static const bool on = env_flag_on("GGML_HIP_DENSE_GU");
    if (!on || !strata_dense_enabled() || !strata_dense_q8act() || !GGML_CUDA_CC_IS_RDNA3(ggml_cuda_info().devices[ctx.device].cc)) {
        return false;
    }
    const ggml_tensor * wg = gate->src[0], * wu = up->src[0], * x = gate->src[1];
    if (gate->op != GGML_OP_MUL_MAT || up->op != GGML_OP_MUL_MAT || up->src[1] != x || wg->type != GGML_TYPE_Q8_0 ||
            wu->type != GGML_TYPE_Q8_0 || !ggml_are_same_shape(wg, wu) || x->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32) {
        return false;
    }
    if (glu->op != GGML_OP_GLU || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(glu, 1) != 0 ||
            glu->src[0] != gate || glu->src[1] != up) {
        return false;
    }
    const int64_t K = wg->ne[0], N = wg->ne[1], M = x->ne[1];
    if (M < 64 || N % 128 != 0 || K % 64 != 0 || wg->ne[2] != 1 || x->ne[2] != 1 || x->ne[3] != 1 ||
            wg->nb[1] != ggml_row_size(GGML_TYPE_Q8_0, K) || wu->nb[1] != wg->nb[1] || x->nb[0] != sizeof(float) ||
            x->nb[1] % 16 != 0 || !ggml_is_contiguous(glu) || glu->ne[0] != N || glu->ne[1] != M) {
        return false;
    }
    const int64_t ldx = x->nb[1] / sizeof(float);
    const int64_t ld  = K + 64;
    cudaStream_t stream = ctx.stream();
    // GGML_HIP_DENSE_W8A8_GU=1 (with DENSE_W8A8): gate and up on the W8A8 GEMM, paired rows, SwiGLU in the epilogue
    static const bool w8a8_gu = env_flag_on("GGML_HIP_DENSE_W8A8_GU");
    if (w8a8_gu && dense_w8a8_enabled() && M >= 128 && K % 32 == 0 && ldx % 4 == 0) {
        ggml_cuda_pool_alloc<char> xq(ctx.pool(), w8a8_gufo::tiled_bytes(M, K));
        w8a8_gufo::quantize((const float *) x->data, ldx, xq.get(), M, K, stream);
        dense_log("strata-dense-gu", N, K, M, "w8a8-gu", (unsigned) ((M + 127) / 128));
        w8a8_gufo::launch(wg->data, wu->data, xq.get(), (float *) glu->data, M, N, K, N, stream);
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    ggml_cuda_pool_alloc<char> x_f16(ctx.pool(), M * ld * (int64_t) sizeof(_Float16));
    const int64_t n8 = M * K / 8;
    cvt_f32_to_f16_q8_ld<<<(unsigned) ((n8 + 255) / 256), 256, 0, stream>>>(
            (const float *) x->data, ldx, (_Float16 *) x_f16.get(), (int) K, ld, n8);
    const unsigned grid = (unsigned) (((M + 127) / 128) * (N / 128));
    dense_log("strata-dense-gu", N, K, M, "bk64-gu", grid);
    pfg::kernel_bk64_q8w_gu<<<grid, 256, 0, stream>>>((const _Float16 *) x_f16.get(), (const block_q8_0 *) wg->data,
            (const block_q8_0 *) wu->data, (float *) glu->data, (int) M, (int) N, (int) K, (int) N, (int) ld);
    CUDA_CHECK(cudaGetLastError());
    return true;
#endif
}

// GGML_HIP_F32_SKINNY (off by default): an F32 x F32 MUL_MAT with 8 < N <= 96 (the GDN beta and alpha, N 48 or 96
// stacked), which the BLAS GEMM runs at ~1.5 TFLOPS. A block takes 64 tokens x all N rows; 32-wide K slices of both
// operands pass through LDS one slice ahead, each thread keeps 2 x N/8 sums in F32 and adds in K order.
template <int NR>
static __global__ void __launch_bounds__(256) f32_skinny(const float * __restrict__ W, int64_t ldw, const float * __restrict__ X,
                                                         int64_t ldx, float * __restrict__ Y, int64_t ldy, int N, int K, int64_t M) {
    // 64 tokens x 8*NR rows per block; lane t takes tokens t and t + 32, wave g rows g, g + 8, ...
    constexpr int TM = 64, TK = 32;
    constexpr int XV = TM * TK / 4 / 256;                     // x float4 per thread
    constexpr int WV = (8 * NR * TK / 4 + 255) / 256;         // w float4 per thread
    __shared__ float xs[TM][TK + 1];
    __shared__ float ws[8 * NR][TK + 1];
    const int tid  = threadIdx.x;
    const int lane = tid % 32;
    const int rg   = tid / 32;
    const int64_t m0 = (int64_t) blockIdx.x * TM;
    float4 xr[XV], wr[WV];
    const auto fetch = [&](int k0) {
#pragma unroll
        for (int i = 0; i < XV; ++i) {
            const int e = tid + 256 * i, r = e / (TK / 4), c = 4 * (e % (TK / 4));
            xr[i] = m0 + r < M && k0 + c < K ? *reinterpret_cast<const float4 *>(X + (m0 + r) * ldx + k0 + c) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
#pragma unroll
        for (int i = 0; i < WV; ++i) {
            const int e = tid + 256 * i, r = e / (TK / 4), c = 4 * (e % (TK / 4));
            wr[i] = r < N && k0 + c < K ? *reinterpret_cast<const float4 *>(W + (int64_t) r * ldw + k0 + c) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    };
    float acc[2][NR];
#pragma unroll
    for (int j = 0; j < NR; ++j) acc[0][j] = acc[1][j] = 0.0f;
    fetch(0);
    for (int k0 = 0; k0 < K; k0 += TK) {
#pragma unroll
        for (int i = 0; i < XV; ++i) {
            const int e = tid + 256 * i, r = e / (TK / 4), c = 4 * (e % (TK / 4));
            xs[r][c] = xr[i].x; xs[r][c + 1] = xr[i].y; xs[r][c + 2] = xr[i].z; xs[r][c + 3] = xr[i].w;
        }
#pragma unroll
        for (int i = 0; i < WV; ++i) {
            const int e = tid + 256 * i, r = e / (TK / 4), c = 4 * (e % (TK / 4));
            if (r < 8 * NR) {
                ws[r][c] = wr[i].x; ws[r][c + 1] = wr[i].y; ws[r][c + 2] = wr[i].z; ws[r][c + 3] = wr[i].w;
            }
        }
        __syncthreads();
        if (k0 + TK < K) {
            fetch(k0 + TK);
        }
#pragma unroll
        for (int k = 0; k < TK; ++k) {
            const float x0 = xs[lane][k], x1 = xs[lane + 32][k];
#pragma unroll
            for (int j = 0; j < NR; ++j) {
                const float w = ws[rg + 8 * j][k];
                acc[0][j] = fmaf(x0, w, acc[0][j]);
                acc[1][j] = fmaf(x1, w, acc[1][j]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int64_t m = m0 + lane + 32 * h;
        if (m < M) {
#pragma unroll
            for (int j = 0; j < NR; ++j) {
                const int r = rg + 8 * j;
                if (r < N) Y[m * ldy + r] = acc[h][j];
            }
        }
    }
}

bool ggml_cuda_mul_mat_f32_skinny(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
#if !DENSE_F16_GFX11_HOST
    GGML_UNUSED(ctx); GGML_UNUSED(src0); GGML_UNUSED(src1); GGML_UNUSED(dst);
    return false;
#else
    static const bool on = env_flag_on("GGML_HIP_F32_SKINNY");
    if (!on || src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || dst->op != GGML_OP_MUL_MAT) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }
    const int64_t K = src0->ne[0], N = src0->ne[1], M = src1->ne[1];
    if (N <= 8 || N > 96 || M < 64 || K % 4 != 0 || K > (1 << 24)) {
        return false;
    }
    if (src0->nb[0] != sizeof(float) || src0->nb[1] % 16 != 0 || ((uintptr_t) src0->data) % 16 != 0 ||
            src1->nb[0] != sizeof(float) || src1->nb[1] % 16 != 0 || ((uintptr_t) src1->data) % 16 != 0 ||
            dst->nb[0] != sizeof(float) || dst->nb[1] % sizeof(float) != 0 || (int64_t) (dst->nb[1] / sizeof(float)) < N) {
        return false;
    }
    const int64_t ldw = src0->nb[1] / sizeof(float), ldx = src1->nb[1] / sizeof(float), ldy = dst->nb[1] / sizeof(float);
    const unsigned grid = (unsigned) ((M + 63) / 64);
    dense_log("f32-skinny", N, K, M, "skinny", grid);
    cudaStream_t stream = ctx.stream();
    const float * w = (const float *) src0->data;
    const float * x = (const float *) src1->data;
    float * y = (float *) dst->data;
    switch ((N + 7) / 8) {
        case 2: f32_skinny<2><<<grid, 256, 0, stream>>>(w, ldw, x, ldx, y, ldy, (int) N, (int) K, M); break;
        case 3: f32_skinny<3><<<grid, 256, 0, stream>>>(w, ldw, x, ldx, y, ldy, (int) N, (int) K, M); break;
        case 4: f32_skinny<4><<<grid, 256, 0, stream>>>(w, ldw, x, ldx, y, ldy, (int) N, (int) K, M); break;
        case 5: f32_skinny<5><<<grid, 256, 0, stream>>>(w, ldw, x, ldx, y, ldy, (int) N, (int) K, M); break;
        case 6: f32_skinny<6><<<grid, 256, 0, stream>>>(w, ldw, x, ldx, y, ldy, (int) N, (int) K, M); break;
        case 7: f32_skinny<7><<<grid, 256, 0, stream>>>(w, ldw, x, ldx, y, ldy, (int) N, (int) K, M); break;
        case 8: f32_skinny<8><<<grid, 256, 0, stream>>>(w, ldw, x, ldx, y, ldy, (int) N, (int) K, M); break;
        default: f32_skinny<12><<<grid, 256, 0, stream>>>(w, ldw, x, ldx, y, ldy, (int) N, (int) K, M); break;
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
#endif
}

// GGML_HIP_DENSE_DOT (off by default): a tiny-N F32 MUL_MAT goes to the dot kernel above. The
// kernel is plain FMA with no matrix instruction, so any HIP device takes it.
bool ggml_cuda_mul_mat_dense_dot(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
#if !DENSE_F16_GFX11_HOST
    GGML_UNUSED(ctx);
    GGML_UNUSED(src0);
    GGML_UNUSED(src1);
    GGML_UNUSED(dst);
    return false;
#else
    static const bool on = env_flag_on("GGML_HIP_DENSE_DOT");
    if (!on) {
        return false;
    }
    if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }

    const int64_t K = src0->ne[0];
    const int64_t N = src0->ne[1];
    const int64_t M = src1->ne[1];
    if (N < 1 || N > 8 || M < 32 || M > (1 << 20) || K < 256 || K > (1 << 20)) {
        return false;
    }

    // contiguity the kernel relies on: full weight rows, 4-byte dst rows
    if (src0->nb[1] != (size_t) K * sizeof(float)) {
        return false;
    }
    const int64_t ldx = src1->nb[1] / sizeof(float);
    if (src1->nb[0] != sizeof(float) || src1->nb[1] % sizeof(float) != 0 || ldx < K) {
        return false;
    }
    const int64_t ldy = dst->nb[1] / sizeof(float);
    if (dst->nb[0] != sizeof(float) || dst->nb[1] % sizeof(float) != 0 || ldy < N) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    const unsigned grid = (unsigned) ((M + 31) / 32);
    const float * w = (const float *) src0->data;
    const float * x = (const float *) src1->data;
    float * y = (float *) dst->data;

#define DENSE_DOT_CASE(n)                                                                          \
    case n:                                                                                        \
        kernel_dotn<n, 32><<<grid, 256, 0, stream>>>(w, x, y, (int) M, (int) K, (int) ldx, (int) K, \
                (int) ldy);                                                                        \
        break;
    switch (N) {
        DENSE_DOT_CASE(1)
        DENSE_DOT_CASE(2)
        DENSE_DOT_CASE(3)
        DENSE_DOT_CASE(4)
        DENSE_DOT_CASE(5)
        DENSE_DOT_CASE(6)
        DENSE_DOT_CASE(7)
        DENSE_DOT_CASE(8)
        default:
            return false;
    }
#undef DENSE_DOT_CASE

    dense_log("dense-dot", N, K, M, "n", grid);
    CUDA_CHECK(cudaGetLastError());
    return true;
#endif  // !DENSE_F16_GFX11_HOST
}

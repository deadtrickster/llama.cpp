// moe-gufo.cuh - Gufo's prefill routed-expert GEMMs for gfx11, ported into moe-f16.cu's MUL_MAT_ID route
// (GGML_HIP_MOE_GUFO=1, off by default).
//
// Copyright (c) 2026 gufo contributors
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
// Ported from gufo-org/gufo 8cfa8604d756e9534deb9d75520ab0e606d0fd34 (MIT):
//   src/families/qwen/qwen4exp_engine/rocm/kernels_gemm.hip.cpp
//     :930   RoutedDownF16Kernel (Q5_1 / Q8_0 rows; the Q5_K / Q6_K branches are left out)
//     :1256  RoutedPairF16Kernel (Q4_K / Q5_K gate and up with SwiGLU)
//     :402   GatherBit, :409 SpreadHighBits
//   src/families/qwen/qwen4exp_engine/rocm/kernels_common.hip.hpp
//     :716   SwapHalves, :726 CodesToHalves, :566 Wmma
//
// The tile arithmetic, wave layout and LDS staging are Gufo's. Changed for ggml: the tile map is moe-f16's
// (expert, first sorted slot) list built on the device with a launch-wide count instead of Gufo's host-built
// map, expert and row strides come from the tensor, the generic lambdas are C++17, and the pair epilogue
// writes F32 rows (the F16-rounded SwiGLU values) because the graph's GLU tensor is F32.
#pragma once

#include <hip/hip_fp16.h>
#include <cstdint>
#include <type_traits>

namespace moe_gufo {

typedef _Float16 v16h __attribute__((ext_vector_type(16)));
typedef float    v8f __attribute__((ext_vector_type(8)));
typedef uint32_t v8u __attribute__((ext_vector_type(8)));

static constexpr int kThreads    = 256;
static constexpr int kQ4KBytes   = 144;
static constexpr int kQ5KBytes   = 176;
static constexpr uint32_t kHalfMagic = 0x64646464U; // 1024.0 high bytes

static __device__ __forceinline__ v8f wmma(v16h a, v16h b, v8f c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

static __device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

// lane i receives lane i ^ 16's value
static __device__ __forceinline__ uint32_t swap_halves(uint32_t v) {
    uint32_t old;
    asm("" : "=v"(old));
    return (uint32_t) __builtin_amdgcn_permlanex16((int) old, (int) v, 0x76543210, 0xfedcba98, false, false);
}

// four halves from four code bytes: 1024 + q as F16, plus magic (-1024, or -1152 for q + 128), then the affine
static __device__ __forceinline__ void codes_to_halves(uint32_t codes, __half2 magic, __half2 scale2, __half2 bias2,
                                                       __half2 & lo, __half2 & hi) {
    const uint32_t p0 = __builtin_amdgcn_perm(codes, kHalfMagic, 0x01050004U);
    const uint32_t p1 = __builtin_amdgcn_perm(codes, kHalfMagic, 0x03070206U);
    lo = __hfma2(__hadd2(__builtin_bit_cast(__half2, p0), magic), scale2, bias2);
    hi = __hfma2(__hadd2(__builtin_bit_cast(__half2, p1), magic), scale2, bias2);
}

// bit s of each of the four bytes of w, packed into bits 0-3
static __device__ __forceinline__ uint32_t gather_bit(uint32_t w, int s) {
    return (((w >> s) & 0x01010101U) * 0x01020408U) >> 24U;
}

// bits 0-3 spread to bit 4 of each byte
static __device__ __forceinline__ uint32_t spread_high_bits(uint32_t bits) {
    return (__umul24(bits, 0x00204081U) & 0x01010101U) << 4U;
}

template <int N> using ic = std::integral_constant<int, N>;

// Down projection over 128-token tiles, Q5_1 (Q5) or Q8_0 rows, F16 rows in and out. Each wave owns 16 weight
// rows with their codes in registers; activations are the only LDS stage. A gfx11 WMMA reads row r's A operand
// from one lane only (r for even rows, r + 16 for odd), so each lane decodes one K16 half of its row's K32 block
// and one v_permlanex16 per dword hands the reading lane the other half.
// grid (m / 128, max tiles); tile y is (expert, first sorted slot) while y < ntile.
template <bool kQ5>
static __global__ void __launch_bounds__(256)
    down_kernel(const char * __restrict__ w, int64_t w_row_bytes, int64_t w_expert_bytes, const __half * __restrict__ x,
                const int2 * __restrict__ tiles, const int * __restrict__ ntile, const int * __restrict__ off,
                const int32_t * __restrict__ rows_in, const int32_t * __restrict__ rows_out, __half * __restrict__ out,
                int m, int k) {
#if MOE_F16_GFX11
    if ((int) blockIdx.y >= ntile[0]) {
        return;
    }
    constexpr int BN         = 128;
    constexpr int BK         = 2; // K32 blocks per stage
    constexpr int kTokTiles  = BN / 16;
    constexpr int kBlockBytes = kQ5 ? 24 : 34;
    constexpr int kActStride = BN + 1;
    constexpr int kActBytes  = BK * 4 * kActStride * 16;
    constexpr int kOutStride = 128 + 8;
    constexpr int kEpiTokens = 64;
    constexpr int kEpiBytes  = kEpiTokens * kOutStride * 2;
    constexpr int kLdsBytes  = kActBytes > kEpiBytes ? kActBytes : kEpiBytes;
    __shared__ __attribute__((aligned(16))) uint8_t lds[kLdsBytes];
    uint4 * s_act = reinterpret_cast<uint4 *>(lds);

    const int2 tl           = tiles[blockIdx.y];
    const int  expert       = tl.x;
    const int  bucket_begin = off[expert];
    const int  bucket_rows  = off[expert + 1] - bucket_begin;
    const int  t_local      = tl.y - bucket_begin;
    const int  live_tok_tiles = min(kTokTiles, (bucket_rows - t_local + 15) / 16);
    const int  num_kb       = k / 32;

    const int tid      = threadIdx.x;
    const int wave_id  = tid >> 5;
    const int lane_id  = tid & 31;
    const int sub_lane = lane_id & 15;
    const int half_id  = lane_id >> 4;
    const int r_block  = blockIdx.x * 128;
    const int f_c      = half_id ^ (sub_lane & 1);
    const int row      = r_block + wave_id * 16 + sub_lane;
    const bool row_live = row < m;
    const uint8_t * w_row = reinterpret_cast<const uint8_t *>(w) + (int64_t) expert * w_expert_bytes +
                            (int64_t) (row_live ? row : m - 1) * w_row_bytes;

    constexpr int kActFetch = BN * BK * 4 / 256;
    const __half * a_src[kActFetch];
    int            a_slot[kActFetch];
#pragma unroll
    for (int i = 0; i < kActFetch; ++i) {
        const int     chunk = tid + i * 256;
        const int     t     = chunk / (BK * 4);
        const int     sub   = chunk % (BK * 4);
        const int     c_row = t_local + t;
        const int32_t src   = c_row < bucket_rows ? rows_in[bucket_begin + c_row] : -1;
        a_src[i]  = src >= 0 ? x + (int64_t) src * k + sub * 8 : nullptr;
        a_slot[i] = sub * kActStride + t;
    }

    uint4    w_codes[2][BK];
    uint32_t w_head[2][BK];
    uint32_t w_high[2][BK];
    uint4    a_data[kActFetch];
#pragma unroll
    for (int i = 0; i < kActFetch; ++i) {
        a_data[i] = make_uint4(0u, 0u, 0u, 0u);
    }
    auto fetch_stage = [&](auto sc, int kb0) {
        constexpr int S = decltype(sc)::value;
#pragma unroll
        for (int b = 0; b < BK; ++b) {
            const uint8_t * blk = w_row + (kb0 + b) * kBlockBytes;
            if constexpr (kQ5) {
                const uint2 head = *reinterpret_cast<const uint2 *>(blk);
                w_head[S][b]  = head.x;
                w_high[S][b]  = head.y;
                w_codes[S][b] = *reinterpret_cast<const uint4 *>(blk + 8);
            } else {
                w_head[S][b] = *reinterpret_cast<const uint16_t *>(blk);
                __builtin_memcpy(&w_codes[S][b], blk + 2 + 16 * f_c, 16);
            }
        }
#pragma unroll
        for (int i = 0; i < kActFetch; ++i) {
            if (a_src[i] != nullptr) {
                a_data[i] = *reinterpret_cast<const uint4 *>(a_src[i] + kb0 * 32);
            }
        }
    };

    v8f acc[kTokTiles];
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
        acc[j] = v8f{ 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    }

    constexpr float kMagic = kQ5 ? -1024.0f : -1152.0f;
    const __half2   magic  = __floats2half2_rn(kMagic, kMagic);
    auto compute_stage = [&](auto sc) {
        constexpr int S = decltype(sc)::value;
#pragma unroll
        for (int kb = 0; kb < BK; ++kb) {
            const uint32_t scale_bias = kQ5 ? w_head[S][kb] : (row_live ? w_head[S][kb] : 0U);
            const uint4    c          = w_codes[S][kb];
            const __half2  sb         = __builtin_bit_cast(__half2, scale_bias);
            const __half2  scale2     = __low2half2(sb);
            const __half2  bias2      = __high2half2(sb);
            const uint32_t words[4]   = { c.x, c.y, c.z, c.w };
            __half2        h[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t nib;
                if constexpr (kQ5) {
                    nib = ((words[i] >> (4U * f_c)) & 0x0F0F0F0FU) |
                          spread_high_bits((w_high[S][kb] >> (16 * f_c + 4 * i)) & 0xFU);
                } else {
                    nib = words[i] ^ 0x80808080U;
                }
                codes_to_halves(nib, magic, scale2, bias2, h[2 * i], h[2 * i + 1]);
            }
            v8u own;
            __builtin_memcpy(&own, &h[0], 32);
            v8u peer;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                peer[i] = swap_halves(own[i]);
            }
            const v16h a_lo = __builtin_bit_cast(v16h, own);
            const v16h a_hi = __builtin_bit_cast(v16h, peer);
#pragma unroll
            for (int j = 0; j < kTokTiles; ++j) {
                // one token tile's LDS fragments live at a time: hoisting all eight spills registers
                asm volatile("" ::: "memory");
                if (j >= live_tok_tiles) {
                    continue;
                }
                const uint4 * frag = s_act + (kb * 4) * kActStride + j * 16 + sub_lane;
                uint4         b[4];
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    b[q] = frag[q * kActStride];
                }
                v16h b_lo, b_hi;
                __builtin_memcpy(&b_lo, &b[0], 32);
                __builtin_memcpy(&b_hi, &b[2], 32);
                acc[j] = wmma(a_lo, b_lo, acc[j]);
                acc[j] = wmma(a_hi, b_hi, acc[j]);
            }
        }
    };

    auto run_stage = [&](auto sc, int kb0) {
        constexpr int S = decltype(sc)::value;
#pragma unroll
        for (int i = 0; i < kActFetch; ++i) {
            s_act[a_slot[i]] = a_data[i];
        }
        __syncthreads();
        if (kb0 + BK < num_kb) {
            fetch_stage(ic<1 - S>{}, kb0 + BK);
        }
        __builtin_amdgcn_sched_barrier(0);
        compute_stage(ic<S>{});
        __syncthreads();
    };
    fetch_stage(ic<0>{}, 0);
    for (int kb0 = 0; kb0 < num_kb; kb0 += 2 * BK) {
        run_stage(ic<0>{}, kb0);
        if (kb0 + BK < num_kb) {
            run_stage(ic<1>{}, kb0 + BK);
        }
    }

    // lane (token n, rows 2i + half) holds acc[j][i]: stage F16 values per half tile, then store 16-byte chunks
    __half * scratch = reinterpret_cast<__half *>(lds);
#pragma unroll
    for (int part = 0; part < BN / kEpiTokens; ++part) {
        if (part * (kEpiTokens / 16) >= live_tok_tiles) {
            break;
        }
        if (part > 0) {
            __syncthreads();
        }
#pragma unroll
        for (int jj = 0; jj < kEpiTokens / 16; ++jj) {
            const int j = part * (kEpiTokens / 16) + jj;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                scratch[(jj * 16 + sub_lane) * kOutStride + wave_id * 16 + 2 * i + half_id] = __float2half(acc[j][i]);
            }
        }
        __syncthreads();
#pragma unroll
        for (int unit = 0; unit < kEpiTokens * 16 / 256; ++unit) {
            const int flat  = unit * 256 + tid;
            const int tr    = flat / 16;
            const int chunk = flat % 16;
            const int t     = t_local + part * kEpiTokens + tr;
            const int r     = r_block + chunk * 8;
            if (t >= bucket_rows || r >= m) {
                continue;
            }
            const int32_t dst = rows_out[bucket_begin + t];
            if (dst < 0) {
                continue;
            }
            *reinterpret_cast<uint4 *>(out + (int64_t) dst * m + r) =
                *reinterpret_cast<const uint4 *>(scratch + tr * kOutStride + chunk * 8);
        }
    }
#else
    GGML_UNUSED_VARS(w, w_row_bytes, w_expert_bytes, x, tiles, ntile, off, rows_in, rows_out, out, m, k);
    NO_DEVICE_CODE;
#endif
}

// Paired K-quant gate/up projection with SwiGLU over 128-token tiles (Q4_K, or Q5_K with kQ5K). Each wave owns
// eight gate rows and their matching up rows as one 16-row WMMA tile, codes in registers; a stage is one 32-byte
// nibble group (K32 blocks 2g and 2g + 1). A superblock's codes and header load raw one stage ahead and are
// decoded when their stage is committed. Output: F32 rows [rows_out][m] of the F16-rounded SwiGLU.
// grid (m / 64, max tiles).
// kOutH (GGML_HIP_MOE_GUFO_H16): F16 rows straight out, as Gufo's kernel writes them, for the down to read.
template <bool kQ5K, bool kOutH = false>
static __global__ void __launch_bounds__(256)
    pair_kernel(const char * __restrict__ w_gate, const char * __restrict__ w_up, int64_t w_row_bytes,
                int64_t w_expert_bytes, const __half * __restrict__ x, const int2 * __restrict__ tiles,
                const int * __restrict__ ntile, const int * __restrict__ off, const int32_t * __restrict__ rows_in,
                const int32_t * __restrict__ rows_out, void * __restrict__ out, int m, int k) {
#if MOE_F16_GFX11
    if ((int) blockIdx.y >= ntile[0]) {
        return;
    }
    constexpr int BN          = 128;
    constexpr int BK          = 2;
    constexpr int kTokTiles   = BN / 16;
    constexpr int kRows       = 64;
    constexpr int kBlockBytes = kQ5K ? kQ5KBytes : kQ4KBytes;
    constexpr int kActStride  = BN + 1;
    constexpr int kActBytes   = BK * 4 * kActStride * 16;
    constexpr int kPairStride = kRows + 2;
    constexpr int kEpiBytes   = BN * kPairStride * 2;
    constexpr int kLdsBytes   = kActBytes > kEpiBytes ? kActBytes : kEpiBytes;
    __shared__ __attribute__((aligned(16))) uint8_t lds[kLdsBytes];
    uint4 * s_act = reinterpret_cast<uint4 *>(lds);

    const int2 tl             = tiles[blockIdx.y];
    const int  expert         = tl.x;
    const int  bucket_begin   = off[expert];
    const int  bucket_rows    = off[expert + 1] - bucket_begin;
    const int  t_local        = tl.y - bucket_begin;
    const int  live_tok_tiles = min(kTokTiles, (bucket_rows - t_local + 15) / 16);
    const int  num_sb         = k / 256;

    const int  tid      = threadIdx.x;
    const int  wave_id  = tid >> 5;
    const int  lane_id  = tid & 31;
    const int  sub_lane = lane_id & 15;
    const int  half_id  = lane_id >> 4;
    const int  r_block  = blockIdx.x * kRows;
    // tile rows 0-7 are gate rows, 8-15 the matching up rows
    const int  row      = r_block + wave_id * 8 + (sub_lane % 8);
    const bool row_live = row < m;
    const int  f_c      = half_id ^ (sub_lane & 1);
    const uint8_t * w_row = reinterpret_cast<const uint8_t *>(sub_lane < 8 ? w_gate : w_up) +
                            (int64_t) expert * w_expert_bytes + (int64_t) (row_live ? row : m - 1) * w_row_bytes;

    constexpr int  kActFetch = BN * BK * 4 / 256;
    const __half * a_src[kActFetch];
    int            a_slot[kActFetch];
#pragma unroll
    for (int i = 0; i < kActFetch; ++i) {
        const int     chunk = tid + i * 256;
        const int     t     = chunk / (BK * 4);
        const int     sub   = chunk % (BK * 4);
        const int     c_row = t_local + t;
        const int32_t src   = c_row < bucket_rows ? rows_in[bucket_begin + c_row] : -1;
        a_src[i]  = src >= 0 ? x + (int64_t) src * k + sub * 8 : nullptr;
        a_slot[i] = sub * kActStride + t;
    }

    uint4 raw_header;
    uint4 raw_codes[4];
    uint4 raw_qh[2];
    uint4 header = make_uint4(0u, 0u, 0u, 0u);
    uint4 codes[4];
    uint4 qh[2];
    uint4 a_data[kActFetch];
#pragma unroll
    for (int i = 0; i < kActFetch; ++i) {
        a_data[i] = make_uint4(0u, 0u, 0u, 0u);
    }

    auto fetch_stage = [&](auto gc, int sb) {
        constexpr int G = decltype(gc)::value;
        if constexpr (G == 0) {
            const uint8_t * blk        = w_row + sb * kBlockBytes;
            const uint4 *   chunks     = reinterpret_cast<const uint4 *>(blk);
            constexpr int   kCodeChunk = kQ5K ? 3 : 1;
            raw_header = chunks[0];
            if constexpr (kQ5K) {
                raw_qh[0] = chunks[1];
                raw_qh[1] = chunks[2];
            }
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                raw_codes[g] = chunks[kCodeChunk + g * 2 + f_c];
            }
        }
        const int kb0 = sb * 8 + G * 2;
#pragma unroll
        for (int i = 0; i < kActFetch; ++i) {
            if (a_src[i] != nullptr) {
                a_data[i] = *reinterpret_cast<const uint4 *>(a_src[i] + kb0 * 32);
            }
        }
    };

    uint32_t own_scale = 0; // block 2G + f_c
    uint32_t own_high  = 0; // Q5_K: block 2G + f_c
    auto commit_stage = [&](auto gc) {
        constexpr int G = decltype(gc)::value;
        if constexpr (G == 0) {
            header = raw_header;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                codes[g] = raw_codes[g];
            }
            if constexpr (kQ5K) {
                qh[0] = raw_qh[0];
                qh[1] = raw_qh[1];
            }
        }
        const int      sb32       = 2 * G + f_c;
        const unsigned shift      = 8U * ((unsigned) sb32 & 3U);
        const uint32_t scale_byte = header.y >> shift;
        const uint32_t min_byte   = header.z >> shift;
        uint32_t       sc, mn;
        if (sb32 < 4) {
            sc = scale_byte & 0x3FU;
            mn = min_byte & 0x3FU;
        } else {
            const uint32_t packed = header.w >> shift;
            sc = (packed & 0x0FU) | ((scale_byte & 0xC0U) >> 2U);
            mn = ((packed >> 4U) & 0x0FU) | ((min_byte & 0xC0U) >> 2U);
        }
        const __half2 dm     = __builtin_bit_cast(__half2, header.x);
        const float   scale  = row_live ? __low2float(dm) * (float) sc : 0.0f;
        const float   offset = row_live ? __high2float(dm) * (float) mn : 0.0f;
        own_scale = __builtin_bit_cast(uint32_t, __floats2half2_rn(scale, -offset));
        if constexpr (kQ5K) {
            const uint32_t q[8] = { qh[0].x, qh[0].y, qh[0].z, qh[0].w, qh[1].x, qh[1].y, qh[1].z, qh[1].w };
            uint32_t       high = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                high |= gather_bit(q[i], sb32) << (4 * i);
            }
            own_high = high;
        }
#pragma unroll
        for (int i = 0; i < kActFetch; ++i) {
            s_act[a_slot[i]] = a_data[i];
        }
    };

    v8f acc[kTokTiles];
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
        acc[j] = v8f{ 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    }

    const __half2 magic = __floats2half2_rn(-1024.0f, -1024.0f);
    auto compute_stage = [&](auto gc) {
        constexpr int  G          = decltype(gc)::value;
        const uint4    c          = codes[G];
        const uint32_t words[4]   = { c.x, c.y, c.z, c.w };
        const uint32_t peer_scale = swap_halves(own_scale);
        const uint32_t peer_high  = kQ5K ? swap_halves(own_high) : 0U;
#pragma unroll
        for (int kb = 0; kb < BK; ++kb) {
            const __half2  sb     = __builtin_bit_cast(__half2, f_c == kb ? own_scale : peer_scale);
            const __half2  scale2 = __low2half2(sb);
            const __half2  bias2  = __high2half2(sb);
            const uint32_t high   = kQ5K ? ((f_c == kb ? own_high : peer_high) >> (16U * f_c)) : 0U;
            __half2        h[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t nib = (words[i] >> (4U * kb)) & 0x0F0F0F0FU;
                if constexpr (kQ5K) {
                    nib |= spread_high_bits((high >> (4 * i)) & 0xFU);
                }
                codes_to_halves(nib, magic, scale2, bias2, h[2 * i], h[2 * i + 1]);
            }
            v8u own;
            __builtin_memcpy(&own, &h[0], 32);
            v8u peer;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                peer[i] = swap_halves(own[i]);
            }
            const v16h a_lo = __builtin_bit_cast(v16h, own);
            const v16h a_hi = __builtin_bit_cast(v16h, peer);
#pragma unroll
            for (int j = 0; j < kTokTiles; ++j) {
                asm volatile("" ::: "memory");
                if (j >= live_tok_tiles) {
                    continue;
                }
                const uint4 * frag = s_act + (kb * 4) * kActStride + j * 16 + sub_lane;
                uint4         b[4];
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    b[q] = frag[q * kActStride];
                }
                v16h b_lo, b_hi;
                __builtin_memcpy(&b_lo, &b[0], 32);
                __builtin_memcpy(&b_hi, &b[2], 32);
                acc[j] = wmma(a_lo, b_lo, acc[j]);
                acc[j] = wmma(a_hi, b_hi, acc[j]);
            }
        }
    };

    auto run_stage = [&](auto gc, int sb) {
        constexpr int G = decltype(gc)::value;
        commit_stage(gc);
        __syncthreads();
        if constexpr (G < 3) {
            fetch_stage(ic<G + 1>{}, sb);
        } else {
            if (sb + 1 < num_sb) {
                fetch_stage(ic<0>{}, sb + 1);
            }
        }
        compute_stage(gc);
        __syncthreads();
    };
    fetch_stage(ic<0>{}, 0);
    for (int sb = 0; sb < num_sb; ++sb) {
        run_stage(ic<0>{}, sb);
        run_stage(ic<1>{}, sb);
        run_stage(ic<2>{}, sb);
        run_stage(ic<3>{}, sb);
    }

    // lane (token n, rows 2l + half): gate rows in acc[j][l], the matching up rows in acc[j][l + 4]
    __half * scratch = reinterpret_cast<__half *>(lds);
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
        if (j >= live_tok_tiles) {
            continue;
        }
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            float product = acc[j][l + 4] * acc[j][l];
            asm volatile("" : "+v"(product));
            float value = product * sigmoid_f(acc[j][l]);
            asm volatile("" : "+v"(value));
            scratch[(j * 16 + sub_lane) * kPairStride + wave_id * 8 + 2 * l + half_id] = __float2half(value);
        }
    }
    __syncthreads();
#pragma unroll
    for (int unit = 0; unit < BN * kRows / (2 * 256); ++unit) {
        const int flat = (unit * 256 + tid) * 2;
        const int t    = t_local + flat / kRows;
        const int r    = r_block + flat % kRows;
        if (t < bucket_rows && r < m) {
            const int32_t dst = rows_out[bucket_begin + t];
            if (dst >= 0) {
                const __half2 v = *reinterpret_cast<const __half2 *>(scratch + (flat / kRows) * kPairStride + flat % kRows);
                if constexpr (kOutH) {
                    *reinterpret_cast<__half2 *>(static_cast<__half *>(out) + (int64_t) dst * m + r) = v;
                } else {
                    *reinterpret_cast<float2 *>(static_cast<float *>(out) + (int64_t) dst * m + r) = __half22float2(v);
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(w_gate, w_up, w_row_bytes, w_expert_bytes, x, tiles, ntile, off, rows_in, rows_out, out, m, k);
    NO_DEVICE_CODE;
#endif
}

} // namespace moe_gufo

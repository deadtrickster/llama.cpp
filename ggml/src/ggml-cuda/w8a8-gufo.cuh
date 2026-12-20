// w8a8-gufo.cuh - Gufo's int8 WMMA GEMM over Q8_0 weights for gfx11, behind GGML_HIP_DENSE_W8A8=1 (off by default).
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
//     :44    WmmaI8
//     :58-105 RasterTile, RasterGroupTokens, GroupedRasterTile
//     :107-385 W8A8BlockedWmmaGEMMKernel
//     :1635-1700 HcDownF16Gemm / W8A8Gemm tile choices
//   src/families/qwen/qwen4exp_engine/rocm/kernels.hip.cpp
//     :1223-1262 QuantizeQ8TiledVec4Kernel, :2015 Q8TiledBytes
//   src/families/qwen/qwen4exp_engine/rocm/kernels_common.hip.hpp
//     :264-277 the tiled Q8 activation layout, :584-606 the block_q8_0 layout
//
// The tile arithmetic, LDS staging, prefetch, raster order and transposed epilogue are Gufo's. Changed for
// ggml: the output row stride is the tensor's, the activation quantizer takes a row stride, and a GU mode
// pairs gate and up rows in one block with SwiGLU in the epilogue (F32 out, the graph's GLU tensor). The
// HC down's scaled SiLU / F16 epilogue and the tail kernel are left out: a partial token tile is guarded.
#pragma once

#include <cstdint>
#include <hip/hip_fp16.h>

namespace w8a8_gufo {

typedef int int32x4_t __attribute__((__vector_size__(4 * sizeof(int))));
typedef int int32x8_t __attribute__((__vector_size__(8 * sizeof(int))));

static constexpr int     kThreads        = 256;
static constexpr int64_t kTileTokens     = 16;
static constexpr int64_t kTileBytes      = 576;
static constexpr int64_t kTileScaleOff   = 512;
static constexpr int64_t kMacroTokens    = 128;

// bytes of the tiled activations of [batch, k], padded to whole 128-token macro tiles
static inline int64_t tiled_bytes(int64_t batch, int64_t k) {
    const int64_t padded = (batch + kMacroTokens - 1) / kMacroTokens * kMacroTokens;
    return padded / kTileTokens * (k / 32) * kTileBytes;
}

struct q8_0_blk {
    __half d;
    int8_t qs[32];
};
static_assert(sizeof(q8_0_blk) == 34, "block_q8_0 is 34 bytes");

static __device__ __forceinline__ int8_t * act_tile(void * base, int64_t num_blocks, int64_t tt, int64_t kb) {
    return static_cast<int8_t *>(base) + ((tt * num_blocks) + kb) * kTileBytes;
}

static __device__ __forceinline__ int32x8_t wmma_i8(int32x4_t a, int32x4_t b, int32x8_t c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, true);
}

// Four elements per lane, eight lanes per 32-wide K block: per-block absmax scale (d = amax/127, the q8_1
// rounding), codes stored straight in the fragment order the GEMM stages from.
static __global__ void quantize_tiled(const float * __restrict__ x, int64_t ldx, void * __restrict__ y, int64_t batch,
                                      int64_t k) {
    const int64_t num_blocks = k / 32;
    const int64_t b_idx = (blockIdx.x * (int64_t) blockDim.x + threadIdx.x) >> 3;
    const uint32_t lane8 = threadIdx.x & 7u;
    const bool live = b_idx < batch * num_blocks;
    const int64_t tok = live ? b_idx / num_blocks : 0;
    const int64_t blk = live ? b_idx % num_blocks : 0;
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (live) {
        v = *reinterpret_cast<const float4 *>(x + tok * ldx + blk * 32 + lane8 * 4);
    }
    float max_abs = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        max_abs = fmaxf(max_abs, __shfl_xor(max_abs, off, 32));
    }
    if (!live) {
        return;
    }
    const float d  = max_abs / 127.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    const uint32_t q0 = (uint8_t) (int8_t) roundf(v.x * id);
    const uint32_t q1 = (uint8_t) (int8_t) roundf(v.y * id);
    const uint32_t q2 = (uint8_t) (int8_t) roundf(v.z * id);
    const uint32_t q3 = (uint8_t) (int8_t) roundf(v.w * id);
    const int64_t tt = tok / kTileTokens;
    const int64_t tl = tok % kTileTokens;
    int8_t * tile = act_tile(y, num_blocks, tt, blk);
    const uint32_t pos = lane8 * 4;
    *reinterpret_cast<uint32_t *>(tile + (pos >> 4) * 256 + tl * 16 + (pos & 15)) = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    if (lane8 == 0) {
        *reinterpret_cast<float *>(tile + kTileScaleOff + tl * 4) = d;
    }
}

struct raster_tile {
    unsigned token_tile;
    unsigned row_tile;
};

// token tiles go in groups that sweep every row tile before the next group, so a group's activations stay
// cached while the weights stream; the group follows the weight bytes (Gufo's gfx1151 measurements)
static __device__ __forceinline__ unsigned raster_group_tokens(int64_t batch, int64_t m, int64_t k) {
    if (m * (k / 32) * 34 <= (int64_t{8} << 20)) {
        return 256u;
    }
    return batch >= 4096 ? 1024u : 4096u;
}

template <int BN>
static __device__ __forceinline__ raster_tile grouped_raster_tile(unsigned group_tokens) {
    const unsigned group_tiles = max(1u, group_tokens / BN);
    const unsigned per_group = group_tiles * gridDim.y;
    const unsigned linear = blockIdx.y * gridDim.x + blockIdx.x;
    const unsigned group = linear / per_group;
    const unsigned first = group * group_tiles;
    const unsigned width = min(group_tiles, gridDim.x - first);
    const unsigned rem = linear - group * per_group;
    return {first + rem % width, rem / width};
}

static __device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

// Block = BM rows x BN tokens, BK 32-wide K blocks per LDS stage, waves = WM row groups x WN token groups.
// Out-of-range rows and K blocks are clamped and their scale zeroed. y is [batch][ldy].
// GU: the block's BM virtual rows are BM/2 output rows; row tile 2i is gate rows, 2i + 1 the same up rows,
// and the epilogue writes silu(gate) * up.
template <int BM, int BN, int BK, int WM, int WN, bool GU>
__launch_bounds__(256) static __global__ void gemm(const void * __restrict__ w, const void * __restrict__ w_up,
                                                   const void * __restrict__ x_blocks, float * __restrict__ y,
                                                   int64_t batch, int64_t m, int64_t k, int64_t ldy) {
#if defined(RDNA3)
    static_assert(WM * WN == 8, "256 threads is 8 waves");
    static_assert(BM % (16 * WM) == 0 && BN % (16 * WN) == 0, "tile split");
    static_assert(BN / 16 <= 8, "the activation stage assigns one wave per token subtile");
    constexpr int kRowTiles     = BM / 16;
    constexpr int kTokTiles     = BN / 16;
    constexpr int kWaveRowTiles = kRowTiles / WM;
    constexpr int kWaveTokTiles = kTokTiles / WN;
    static_assert(!GU || kWaveRowTiles == 2, "GU pairs a wave's two row tiles");

    constexpr int kABytes   = BK * kRowTiles * 32 * 16;
    constexpr int kDwBytes  = BK * kRowTiles * 16 * 4;
    constexpr int kBBytes   = BK * kTokTiles * 32 * 16;
    constexpr int kDxBytes  = BK * kTokTiles * 16 * 4;
    constexpr int kLdsBytes = kABytes + kDwBytes + kBBytes + kDxBytes;
    static_assert(kLdsBytes >= 8 * 512 * 4, "epilogue transposes 16 KB");
    static_assert(kWaveRowTiles % 2 == 0, "the epilogue pairs row tiles");
    __shared__ __attribute__((aligned(16))) uint8_t lds[kLdsBytes];
    auto * s_a  = reinterpret_cast<int32x4_t(*)[kRowTiles][32]>(lds);
    auto * s_dw = reinterpret_cast<float(*)[kRowTiles][16]>(lds + kABytes);
    auto * s_b  = reinterpret_cast<int32x4_t(*)[kTokTiles][32]>(lds + kABytes + kDwBytes);
    auto * s_dx = reinterpret_cast<float(*)[kTokTiles][16]>(lds + kABytes + kDwBytes + kBBytes);

    const q8_0_blk * w_blocks  = static_cast<const q8_0_blk *>(w);
    const q8_0_blk * wu_blocks = static_cast<const q8_0_blk *>(w_up);
    const int64_t num_blocks = k / 32;

    const int tid      = (int) threadIdx.x;
    const int wave_id  = tid >> 5;
    const int lane_id  = tid & 31;
    const int sub_lane = lane_id & 15;
    const int half_id  = lane_id >> 4;
    const int wave_row = wave_id / WN;
    const int wave_tok = wave_id % WN;

    const raster_tile tile = grouped_raster_tile<BN>(raster_group_tokens(batch, GU ? 2 * m : m, k));
    // GU: output rows of this block start at row_tile * BM/2
    const int64_t r_block = (int64_t) tile.row_tile * (GU ? BM / 2 : BM);
    const int64_t t_block = (int64_t) tile.token_tile * BN;
    const int64_t tt_block = t_block / kTileTokens;

    float acc[kWaveRowTiles][kWaveTokTiles][8];
#pragma unroll
    for (int i = 0; i < kWaveRowTiles; ++i) {
#pragma unroll
        for (int j = 0; j < kWaveTokTiles; ++j) {
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                acc[i][j][l] = 0.0f;
            }
        }
    }

    // staging registers for the next K stage, fetched one stage ahead so the 34-byte block reads overlap the WMMAs
    constexpr int kPrefetch = (BM * BK) / 256;
    int32x4_t r_q0[kPrefetch];
    int32x4_t r_q1[kPrefetch];
    float     r_dw[kPrefetch];
    int32x4_t r_b[BK];
    float     r_dx[BK];
    const int b_tile = wave_id;

    const int num_kb = (int) num_blocks;
    const int m_i = (int) m;
    const q8_0_blk * w_row[kPrefetch];
    float row_live[kPrefetch];
#pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
        const int vr = (p * 256 + tid) / BK;
        int r;
        const q8_0_blk * base = w_blocks;
        if constexpr (GU) {
            const int rs = vr / 16;
            r = (int) r_block + (rs / 2) * 16 + vr % 16;
            base = (rs % 2) ? wu_blocks : w_blocks;
        } else {
            r = (int) r_block + vr;
        }
        const int r_clamped = r < m_i ? r : m_i - 1;
        w_row[p] = base + (int64_t) r_clamped * num_blocks;
        row_live[p] = r < m_i ? 1.0f : 0.0f;
    }
    const int8_t * b_base = static_cast<const int8_t *>(x_blocks) + (tt_block + b_tile) * num_blocks * kTileBytes;
    const bool b_live = b_tile < kTokTiles;

    const auto fetch_stage = [&](int kb0) {
#pragma unroll
        for (int p = 0; p < kPrefetch; ++p) {
            const int kb = kb0 + (p * 256 + tid) % BK;
            const int kb_clamped = kb < num_kb ? kb : num_kb - 1;
            const q8_0_blk & blk = w_row[p][kb_clamped];
            __builtin_memcpy(&r_q0[p], blk.qs + 0, 16);
            __builtin_memcpy(&r_q1[p], blk.qs + 16, 16);
            r_dw[p] = __half2float(blk.d) * (kb < num_kb ? row_live[p] : 0.0f);
        }
        if (b_live) {
#pragma unroll
            for (int i = 0; i < BK; ++i) {
                const int kb = kb0 + i;
                const int kb_clamped = kb < num_kb ? kb : num_kb - 1;
                const int8_t * t = b_base + (int64_t) kb_clamped * kTileBytes;
                r_b[i]  = reinterpret_cast<const int32x4_t *>(t)[lane_id];
                r_dx[i] = (kb < num_kb ? 1.0f : 0.0f) * reinterpret_cast<const float *>(t + kTileScaleOff)[lane_id & 15];
            }
        }
    };

    const auto commit_stage = [&]() {
#pragma unroll
        for (int p = 0; p < kPrefetch; ++p) {
            const int idx = p * 256 + tid;
            const int rr = idx / BK;
            const int kk = idx % BK;
            const int rs = rr / 16;
            const int rl = rr % 16;
            s_a[kk][rs][rl]      = r_q0[p];
            s_a[kk][rs][16 + rl] = r_q1[p];
            s_dw[kk][rs][rl % 2 == 0 ? rl / 2 : 8 + rl / 2] = r_dw[p];
        }
        if (b_live) {
#pragma unroll
            for (int i = 0; i < BK; ++i) {
                s_b[i][b_tile][lane_id] = r_b[i];
                if (lane_id < 16) {
                    s_dx[i][b_tile][lane_id] = r_dx[i];
                }
            }
        }
    };

    fetch_stage(0);
    for (int kb0 = 0; kb0 < num_kb; kb0 += BK) {
        commit_stage();
        __syncthreads();
        if (kb0 + BK < num_kb) {
            fetch_stage(kb0 + BK);
        }
#pragma unroll
        for (int kb = 0; kb < BK; ++kb) {
            int32x4_t a0[kWaveRowTiles];
            int32x4_t a1[kWaveRowTiles];
            float dw[kWaveRowTiles][8];
#pragma unroll
            for (int i = 0; i < kWaveRowTiles; ++i) {
                const int rs = wave_row * kWaveRowTiles + i;
                a0[i] = s_a[kb][rs][sub_lane];
                a1[i] = s_a[kb][rs][16 + sub_lane];
                const float4 lo = *reinterpret_cast<const float4 *>(&s_dw[kb][rs][half_id * 8]);
                const float4 up = *reinterpret_cast<const float4 *>(&s_dw[kb][rs][half_id * 8 + 4]);
                dw[i][0] = lo.x; dw[i][1] = lo.y; dw[i][2] = lo.z; dw[i][3] = lo.w;
                dw[i][4] = up.x; dw[i][5] = up.y; dw[i][6] = up.z; dw[i][7] = up.w;
            }
#pragma unroll
            for (int j = 0; j < kWaveTokTiles; ++j) {
                const int ts = wave_tok * kWaveTokTiles + j;
                const int32x4_t b0 = s_b[kb][ts][sub_lane];
                const int32x4_t b1 = s_b[kb][ts][16 + sub_lane];
                const float dx = s_dx[kb][ts][sub_lane];
#pragma unroll
                for (int i = 0; i < kWaveRowTiles; ++i) {
                    int32x8_t c = {0, 0, 0, 0, 0, 0, 0, 0};
                    c = wmma_i8(a0[i], b0, c);
                    c = wmma_i8(a1[i], b1, c);
#pragma unroll
                    for (int l = 0; l < 8; ++l) {
                        acc[i][j][l] = __fmaf_rn(__fmul_rn(dx, (float) c[l]), dw[i][l], acc[i][j][l]);
                    }
                }
            }
#if __clang_major__ >= 23
            // LLVM 23 hoists the next K block's operands above this one's WMMAs and spills (Gufo's note)
            __builtin_amdgcn_sched_barrier(0);
#endif
        }
        __syncthreads();
    }

    // transpose through LDS so every store covers consecutive rows of one token
    __syncthreads();
    constexpr unsigned kOutputStride = 36;
    static_assert(8 * 16 * kOutputStride * sizeof(float) <= sizeof(lds), "scratch fits");
    float * tile_scratch = reinterpret_cast<float *>(lds) + wave_id * 16 * kOutputStride;
    if constexpr (GU) {
        // one 16-row output tile per wave: gate in acc[0], up in acc[1]
#pragma unroll
        for (int j = 0; j < kWaveTokTiles; ++j) {
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                tile_scratch[sub_lane * kOutputStride + 2 * l + half_id] = silu_f(acc[0][j][l]) * acc[1][j][l];
            }
            __builtin_amdgcn_wave_barrier();
            const int64_t r0 = r_block + (int64_t) wave_row * 16;
            const int64_t t0 = t_block + (int64_t) (wave_tok * kWaveTokTiles + j) * 16;
            const int tok_l = lane_id >> 1;
            const int row_l = (lane_id & 1) * 8;
            const int64_t tok = t0 + tok_l;
            if (tok < batch) {
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const int64_t r = r0 + row_l + q;
                    if (r < m) {
                        y[tok * ldy + r] = tile_scratch[tok_l * kOutputStride + row_l + q];
                    }
                }
            }
            __builtin_amdgcn_wave_barrier();
        }
    } else {
#pragma unroll
        for (int i = 0; i < kWaveRowTiles; i += 2) {
#pragma unroll
            for (int j = 0; j < kWaveTokTiles; ++j) {
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    tile_scratch[sub_lane * kOutputStride + 2 * l + half_id]      = acc[i][j][l];
                    tile_scratch[sub_lane * kOutputStride + 16 + 2 * l + half_id] = acc[i + 1][j][l];
                }
                __builtin_amdgcn_wave_barrier();
                const int64_t r0 = r_block + (int64_t) (wave_row * kWaveRowTiles + i) * 16;
                const int64_t t0 = t_block + (int64_t) (wave_tok * kWaveTokTiles + j) * 16;
                // lane pair (2p, 2p + 1) stores token p's 32 rows
                const int tok_l = lane_id >> 1;
                const int row_l = (lane_id & 1) * 16;
                const int64_t tok = t0 + tok_l;
                const float * src = tile_scratch + tok_l * kOutputStride + row_l;
                if (tok < batch && r0 + 32 <= m) {
                    float4 * dst = reinterpret_cast<float4 *>(y + tok * ldy + r0 + row_l);
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        dst[q] = make_float4(src[4 * q], src[4 * q + 1], src[4 * q + 2], src[4 * q + 3]);
                    }
                } else if (tok < batch) {
#pragma unroll
                    for (int q = 0; q < 16; ++q) {
                        const int64_t r = r0 + row_l + q;
                        if (r < m) {
                            y[tok * ldy + r] = src[q];
                        }
                    }
                }
                __builtin_amdgcn_wave_barrier();
            }
        }
    }
#else
    GGML_UNUSED(w); GGML_UNUSED(w_up); GGML_UNUSED(x_blocks); GGML_UNUSED(y);
    GGML_UNUSED(batch); GGML_UNUSED(m); GGML_UNUSED(k); GGML_UNUSED(ldy);
#endif
}

// Gufo's tile choices (W8A8Gemm, HcDownF16Gemm): narrow outputs (<= 512 rows) on 64-row tiles so they still fill
// the device, wide ones on 128 x 128. batch >= 96 here (prefill). GU takes 64 virtual rows = 32 output rows.
static inline void launch(const void * w, const void * w_up, const void * x_tiled, float * y, int64_t batch, int64_t m,
                          int64_t k, int64_t ldy, cudaStream_t stream) {
    const unsigned tok_tiles = (unsigned) ((batch + 127) / 128);
    if (w_up != nullptr) {
        gemm<64, 128, 4, 2, 4, true><<<dim3(tok_tiles, (unsigned) ((m + 31) / 32)), kThreads, 0, stream>>>(
                w, w_up, x_tiled, y, batch, m, k, ldy);
    } else if (m <= 512) {
        gemm<64, 128, 4, 2, 4, false><<<dim3(tok_tiles, (unsigned) ((m + 63) / 64)), kThreads, 0, stream>>>(
                w, nullptr, x_tiled, y, batch, m, k, ldy);
    } else {
        gemm<128, 128, 2, 4, 2, false><<<dim3(tok_tiles, (unsigned) ((m + 127) / 128)), kThreads, 0, stream>>>(
                w, nullptr, x_tiled, y, batch, m, k, ldy);
    }
}

static inline void quantize(const float * x, int64_t ldx, void * y, int64_t batch, int64_t k, cudaStream_t stream) {
    const int64_t threads = batch * (k / 32) * 8;
    quantize_tiled<<<(unsigned) ((threads + kThreads - 1) / kThreads), kThreads, 0, stream>>>(x, ldx, y, batch, k);
}

} // namespace w8a8_gufo

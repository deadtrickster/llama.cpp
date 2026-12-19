// fattn-qsa-union.cuh - Gufo's packed sparse prefill attention for gfx11, ported onto ggml_flash_attn_ext_rows
// (GGML_HIP_QSA_UNION=1, off by default).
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
//   src/families/qwen/qwen4exp_engine/rocm/kernels_attention.hip.cpp
//     :1625-2382  WmmaCausalAttentionKernel<4, 16, true, 24> (the sparse window: 4 queries x 12 heads)
//     :345        LoadFrag
//   src/families/qwen/qwen4exp_engine/rocm/kernels_common.hip.hpp
//     :566 Wmma, :578 SyncLds, :115 XorLane
//
// The row packing, wave layout, LDS staging, V transpose, softmax and software pipeline are Gufo's.
// Changed for ggml: keys come from a compact per-slice list of cache cells with each query's mask value
// (qsa_union_pack below), not from block bitmasks over absolute positions, so a tile's cells and masks
// pass through a 4-slot LDS ring one pipeline stage ahead of the K/V loads. The mask is additive, the
// scale is the op's, and the sigmoid output gate stays a separate graph op.

#pragma once

#include "common.cuh"
#include "common-reduce.cuh"

#if defined(GGML_USE_HIP) && defined(RDNA3)
#define GGML_HIP_QSA_UNION_DEVICE
#endif

namespace qsa_union {

constexpr int kHeadDim   = 256;
constexpr int kGqa       = 12;
constexpr int kQueries   = 4;
constexpr int kKeys      = 16;
constexpr int kThreads   = 256;
constexpr int kRing      = 4;

// one block per slice: keep the live entries of the slice's list in order, each with its 4 queries' mask values
static __global__ void __launch_bounds__(kThreads) pack(
        const int32_t * __restrict__ rows, const half * __restrict__ mask,
        int32_t * __restrict__ ent_cell, uint2 * __restrict__ ent_mask, int32_t * __restrict__ ent_count,
        const int64_t n_res, const int64_t s_r1, const int64_t s_m1, const int64_t s_m3, const int ne33) {
#ifdef GGML_HIP_QSA_UNION_DEVICE
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int n_warps   = kThreads / warp_size;
    __shared__ int warp_count[n_warps];

    const int64_t s    = blockIdx.x;
    const int     lane = threadIdx.x % warp_size;
    const int     warp = threadIdx.x / warp_size;

    const int32_t * r = rows + s*s_r1;
    const half    * m = mask + (s % ne33)*s_m3;
    int32_t * oc = ent_cell + s*n_res;
    uint2   * om = ent_mask + s*n_res;

    int64_t n_listed = 0;
    for (int64_t e0 = 0; e0 < n_res; e0 += kThreads) {
        const int64_t e = e0 + threadIdx.x;
        int32_t  cell = -1;
        uint32_t h[kQueries] = {0xFC00u, 0xFC00u, 0xFC00u, 0xFC00u};
        bool live = false;
        if (e < n_res) {
            cell = r[e];
#pragma unroll
            for (int q = 0; q < kQueries; ++q) {
                const half v = m[q*s_m1 + e];
                h[q] = __half_as_ushort(v);
                live |= __half2float(v) > -INFINITY;
            }
            live &= cell >= 0;
        }
        const ggml_cuda_thread_mask_t ballot = ggml_cuda_ballot(live);
        if (lane == 0) {
            warp_count[warp] = ggml_cuda_popc(ballot);
        }
        __syncthreads();
        int before = 0;
        int total  = 0;
        for (int w = 0; w < n_warps; ++w) {
            before += w < warp ? warp_count[w] : 0;
            total  += warp_count[w];
        }
        __syncthreads();
        if (live) {
            const int64_t o = n_listed + before + ggml_cuda_popc(ballot & (((ggml_cuda_thread_mask_t) 1 << lane) - 1));
            oc[o] = cell;
            om[o] = make_uint2(h[0] | (h[1] << 16), h[2] | (h[3] << 16));
        }
        n_listed += total;
    }
    if (threadIdx.x == 0) {
        ent_count[s] = int32_t(n_listed);
    }
#else
    GGML_UNUSED_VARS(rows, mask, ent_cell, ent_mask, ent_count, n_res, s_r1, s_m1, s_m3, ne33);
    NO_DEVICE_CODE;
#endif // GGML_HIP_QSA_UNION_DEVICE
}

#ifdef GGML_HIP_QSA_UNION_DEVICE
using v16h = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using v8f  = __attribute__((__vector_size__(8 * sizeof(float)))) float;

static __device__ __forceinline__ v8f wmma(v16h a, v16h b, v8f c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

static __device__ __forceinline__ v16h load_frag(const half * p) {
    union {
        v16h  f;
        uint4 u[2];
    } cvt;
    cvt.u[0] = *reinterpret_cast<const uint4 *>(p);
    cvt.u[1] = *reinterpret_cast<const uint4 *>(p + 8);
    return cvt.f;
}

// the waves exchange data through LDS only: the global prefetches stay in flight across the barrier
static __device__ __forceinline__ __attribute__((convergent)) void sync_lds() {
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_s_barrier();
    asm volatile("" ::: "memory");
}

static __device__ __forceinline__ float xor_lane(float v, int offset) {
    int x = __builtin_bit_cast(int, v);
    switch (offset) {
        case 1: x = __builtin_amdgcn_update_dpp(0, x, 0x161, 0xF, 0xF, false); break;
        case 2: x = __builtin_amdgcn_update_dpp(0, x, 0x162, 0xF, 0xF, false); break;
        default: x = __shfl_xor(x, offset, 32); break;
    }
    return __builtin_bit_cast(float, x);
}
#endif // GGML_HIP_QSA_UNION_DEVICE

// grid: slices x K/V heads, the two heads of a slice adjacent; one block packs 4 queries x 12 Q heads = 48 rows
static __global__ void __launch_bounds__(kThreads, 2) attn(
        const float * __restrict__ Q, const half * __restrict__ K, const half * __restrict__ V,
        const int32_t * __restrict__ ent_cell, const uint2 * __restrict__ ent_mask, const int32_t * __restrict__ ent_count,
        float * __restrict__ dst, const float scale, const int64_t n_res, const int n_kv_heads,
        const int64_t q_s1, const int64_t q_s2, const int64_t q_s3,
        const int64_t k_s1, const int64_t k_s2, const int64_t v_s1, const int64_t v_s2) {
#ifdef GGML_HIP_QSA_UNION_DEVICE
    constexpr int kRowBlocks     = (kQueries*kGqa + 15) / 16;
    constexpr int kSTiles        = kRowBlocks;
    constexpr int kKSteps        = kHeadDim / 16;
    constexpr int kKStepsPerWave = kKSteps / 2;
    constexpr int kRows          = kRowBlocks * 16;
    constexpr int kSoftmaxLanes  = 4;
    constexpr int kPerLane       = kKeys / kSoftmaxLanes;
    constexpr int kKStride       = kHeadDim + 8;
    constexpr int kVtStride      = kKeys + 8;
    constexpr int kScoreStride   = 17;
    constexpr int kVRegs         = (kKeys * kHeadDim) / (kThreads * 8);
    constexpr int kKRegs         = (kKeys * (kHeadDim / 8)) / kThreads;
    static_assert(kQueries*kGqa == kRows, "4 queries x 12 heads fill three 16-row tiles");
    static_assert(2*kSTiles <= 8, "two waves per S tile");
    static_assert(kKRegs*kThreads == kKeys*(kHeadDim/8), "K stages evenly");

    const int tid     = threadIdx.x;
    const int lane    = tid & 31;
    const int wave    = tid >> 5;
    const int sub     = lane & 15;
    const int half_id = lane >> 4;

    const int64_t slice   = blockIdx.x / n_kv_heads;
    const int     kv_head = blockIdx.x % n_kv_heads;
    const int     n_head  = n_kv_heads * kGqa;

    const auto row_query = [&](int rb, int r) { return (rb*16 + r) / kGqa; };
    const auto row_head  = [&](int rb, int r) { return kv_head*kGqa + (rb*16 + r) % kGqa; };

    __shared__ half k_lds[kKeys * kKStride];
    __shared__ __attribute__((aligned(16))) half v_lds[kHeadDim * kVtStride];
    __shared__ __attribute__((aligned(16))) float s_lds[2][kSTiles][16][kScoreStride];
    __shared__ __attribute__((aligned(16))) half p_lds[kRows][kKeys + 8];
    __shared__ float row_sum[kRows];
    __shared__ float row_scale[kRows];
    // tile t's cells and per-query mask values, slot t % kRing
    __shared__ int ring_cell[kRing][kKeys];
    __shared__ __attribute__((aligned(16))) half ring_mask[kRing][kQueries][kKeys];

    const int32_t * cells  = ent_cell + slice*n_res;
    const uint2   * masks  = ent_mask + slice*n_res;
    const int       count  = ent_count[slice];
    const int       n_tile = (count + kKeys - 1) / kKeys;

    const int s_tile = wave % kSTiles;
    const int s_kh   = wave / kSTiles;
    const int s_rb   = s_tile;

    v16h q_frag[kKStepsPerWave];
    if (wave < 2*kSTiles) {
        const float * q_row = Q + slice*q_s3 + row_query(s_rb, sub)*q_s1 + row_head(s_rb, sub)*q_s2;
#pragma unroll
        for (int ks = 0; ks < kKStepsPerWave; ++ks) {
            const int d0 = (s_kh*kKStepsPerWave + ks) * 16;
            const float4 * qp = reinterpret_cast<const float4 *>(q_row + d0);
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                const float4 f = qp[v];
                q_frag[ks][v*4 + 0] = static_cast<_Float16>(f.x * scale);
                q_frag[ks][v*4 + 1] = static_cast<_Float16>(f.y * scale);
                q_frag[ks][v*4 + 2] = static_cast<_Float16>(f.z * scale);
                q_frag[ks][v*4 + 3] = static_cast<_Float16>(f.w * scale);
            }
        }
    }

    // this wave owns dim tiles `wave` and `wave + 8` of every row block
    v8f o_acc[kRowBlocks][2] = {};
    float running_max = -INFINITY;
    float running_sum = 0.0f;

    // list entries of tile t: lanes 0-15 a cell, lanes 16-31 the 4 mask values of an entry
    int32_t e_cell = -1;
    uint2   e_mask = make_uint2(0xFC00FC00u, 0xFC00FC00u);
    const auto e_load = [&](int t) {
        const int i = t*kKeys + (tid & 15);
        e_cell = -1;
        e_mask = make_uint2(0xFC00FC00u, 0xFC00FC00u);
        if (tid < 16 && i < count) {
            e_cell = cells[i];
        } else if (tid >= 16 && tid < 32 && i < count) {
            e_mask = masks[i];
        }
    };
    const auto stage_e = [&](int t) {
        const int slot = t % kRing;
        if (tid < 16) {
            ring_cell[slot][tid] = e_cell;
        } else if (tid < 32) {
            const int r = tid - 16;
            ring_mask[slot][0][r] = __ushort_as_half((unsigned short) (e_mask.x & 0xFFFFu));
            ring_mask[slot][1][r] = __ushort_as_half((unsigned short) (e_mask.x >> 16));
            ring_mask[slot][2][r] = __ushort_as_half((unsigned short) (e_mask.y & 0xFFFFu));
            ring_mask[slot][3][r] = __ushort_as_half((unsigned short) (e_mask.y >> 16));
        }
    };

    // one key per lane for V, a 16-dim slice per thread: a strided global read for conflict-free transposes
    const int v_key   = lane % kKeys;
    const int v_slice = (tid / kKeys) * (kVRegs * 8);
    const half * v_base = V + int64_t(kv_head)*v_s2 + v_slice;
    const half * k_base = K + int64_t(kv_head)*k_s2;

    const auto load_v = [&](int t, uint4 * regs) {
        const int cell = ring_cell[t % kRing][v_key];
        const half * src = v_base + int64_t(cell >= 0 ? cell : 0)*v_s1;
#pragma unroll
        for (int j = 0; j < kVRegs; ++j) {
            regs[j] = cell >= 0 ? *reinterpret_cast<const uint4 *>(src + j*8) : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    // coalesced: a wave reads one key row's 512 contiguous bytes
    const auto load_k = [&](int t, uint4 * regs) {
#pragma unroll
        for (int n = 0; n < kKRegs; ++n) {
            const int idx  = tid + n*kThreads;
            const int cell = ring_cell[t % kRing][idx / (kHeadDim/8)];
            const int d8   = (idx % (kHeadDim/8)) * 8;
            regs[n] = cell >= 0 ? *reinterpret_cast<const uint4 *>(k_base + int64_t(cell)*k_s1 + d8) : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    const auto stage_k = [&](const uint4 * regs) {
#pragma unroll
        for (int n = 0; n < kKRegs; ++n) {
            const int idx     = tid + n*kThreads;
            const int key_row = idx / (kHeadDim/8);
            const int d8      = (idx % (kHeadDim/8)) * 8;
            *reinterpret_cast<uint4 *>(&k_lds[key_row*kKStride + d8]) = regs[n];
        }
    };
    // neighbouring lanes hold neighbouring keys of the same dims: swapping one half with the partner lets each
    // lane store a key pair of one dim as a word, the even lane the even dim, the odd lane the odd dim
    const auto stage_v = [&](const uint4 * regs) {
        const bool odd = (v_key & 1) != 0;
#pragma unroll
        for (int j = 0; j < kVRegs; ++j) {
            const uint32_t words[4] = {regs[j].x, regs[j].y, regs[j].z, regs[j].w};
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t own     = words[w];
                const uint32_t partner = (uint32_t) __builtin_amdgcn_mov_dpp((int) own, 0xB1, 0xF, 0xF, false);
                const uint32_t pair    = odd ? __builtin_amdgcn_perm(partner, own, 0x03020706u)
                                             : __builtin_amdgcn_perm(partner, own, 0x05040100u);
                const int dim = v_slice + j*8 + 2*w + (odd ? 1 : 0);
                *reinterpret_cast<uint32_t *>(&v_lds[dim*kVtStride + (v_key & ~1)]) = pair;
            }
        }
    };

    // S = Q K^T of the tile in k_lds; each half of the head dim writes its own slot, the reader sums them
    const auto scores = [&] {
        if (wave < 2*kSTiles) {
            v8f s_acc = {};
#pragma unroll
            for (int ks = 0; ks < kKStepsPerWave; ++ks) {
                const int d0 = (s_kh*kKStepsPerWave + ks) * 16;
                const v16h k_frag = load_frag(&k_lds[sub*kKStride + d0]);
                s_acc = wmma(q_frag[ks], k_frag, s_acc);
                // bound the live K fragments without changing the dot-product sequence
                if ((ks + 1) % 2 == 0) {
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                s_lds[s_kh][s_tile][2*i + half_id][sub] = s_acc[i];
            }
        }
    };

    // online softmax of the scores in s_lds, 4 threads per row; a lane's 4 keys share one read of their masks
    const auto softmax = [&](int t) {
        const int rg = tid / kSoftmaxLanes;
        if (rg < kRows) {
            const int seg = tid % kSoftmaxLanes;
            const int rb  = rg / 16;
            const int row = rg % 16;
            const int q   = row_query(rb, row);
            const uint2 mw = *reinterpret_cast<const uint2 *>(&ring_mask[t % kRing][q][seg*kPerLane]);
            const uint32_t mh[kPerLane] = {mw.x & 0xFFFFu, mw.x >> 16, mw.y & 0xFFFFu, mw.y >> 16};
            float mv[kPerLane];
            bool any = false;
#pragma unroll
            for (int m = 0; m < kPerLane; ++m) {
                mv[m] = __half2float(__ushort_as_half((unsigned short) mh[m]));
                any |= mv[m] > -INFINITY;
            }
            float s0v[kPerLane];
            float s1v[kPerLane];
#pragma unroll
            for (int m = 0; m < kPerLane; ++m) {
                s0v[m] = s1v[m] = 0.0f;
            }
            if (any) {
#pragma unroll
                for (int m = 0; m < kPerLane; ++m) {
                    s0v[m] = s_lds[0][rb][row][seg*kPerLane + m];
                    s1v[m] = s_lds[1][rb][row][seg*kPerLane + m];
                }
            }
            float part_max = -INFINITY;
            float vals[kPerLane];
#pragma unroll
            for (int m = 0; m < kPerLane; ++m) {
                vals[m]  = mv[m] > -INFINITY ? s0v[m] + s1v[m] + mv[m] : -INFINITY;
                part_max = fmaxf(part_max, vals[m]);
            }
#pragma unroll
            for (int off = 1; off < kSoftmaxLanes; off <<= 1) {
                part_max = fmaxf(part_max, xor_lane(part_max, off));
            }
            const float prev_max    = running_max;
            const float next_max    = fmaxf(prev_max, part_max);
            const float prior_scale = isfinite(prev_max) ? __expf(prev_max - next_max) : 0.0f;
            float part_sum = 0.0f;
#pragma unroll
            for (int m = 0; m < kPerLane; ++m) {
                const float w = isfinite(vals[m]) ? __expf(vals[m] - next_max) : 0.0f;
                part_sum += w;
                p_lds[rg][seg*kPerLane + m] = __float2half(w);
            }
#pragma unroll
            for (int off = 1; off < kSoftmaxLanes; off <<= 1) {
                part_sum += xor_lane(part_sum, off);
            }
            running_max = next_max;
            running_sum = __fmaf_rn(prior_scale, running_sum, part_sum);
            if (seg == 0) {
                row_scale[rg] = prior_scale;
            }
        }
    };

    // rescale the running O by the tile's new maximum, then O += P V
    const auto accumulate = [&] {
#pragma unroll
        for (int rb = 0; rb < kRowBlocks; ++rb) {
            float sc[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                sc[i] = row_scale[rb*16 + 2*i + half_id];
            }
#pragma unroll
            for (int t = 0; t < 2; ++t) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    o_acc[rb][t][i] *= sc[i];
                }
            }
        }
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int dim_tile = wave + t*8;
            const v16h v_frag = load_frag(&v_lds[(dim_tile*16 + sub)*kVtStride]);
#pragma unroll
            for (int rb = 0; rb < kRowBlocks; ++rb) {
                const v16h p_frag = load_frag(&p_lds[rb*16 + sub][0]);
                o_acc[rb][t] = wmma(p_frag, v_frag, o_acc[rb][t]);
            }
        }
    };

    // software-pipelined key sweep (Gufo's): phase A accumulates tile j's PV while the score waves compute tile
    // j + 1's S; phase B runs tile j + 1's softmax while staging V(j + 1) and K(j + 2). The ring holds the entries
    // of tiles j .. j + 3, e_load has those of j + 4 in flight.
    uint4 k_regs[kKRegs] = {};
    uint4 v_regs[kVRegs] = {};
#pragma unroll 1
    for (int t = 0; t < kRing; ++t) {
        e_load(t);
        stage_e(t);
    }
    e_load(kRing);
    sync_lds();

    int cur = 0;
    if (cur < n_tile) {
        load_k(cur, k_regs);
        load_v(cur, v_regs);
    }
    stage_k(k_regs);
    stage_v(v_regs);
    if (cur + 1 < n_tile) {
        load_k(cur + 1, k_regs);
        load_v(cur + 1, v_regs);
    }
    sync_lds();
    if (cur < n_tile) {
        scores();
    }
    sync_lds();
    if (cur < n_tile) {
        softmax(cur);
    }
    stage_k(k_regs);
    if (cur + 2 < n_tile) {
        load_k(cur + 2, k_regs);
    }
    sync_lds();

#pragma unroll 1
    while (cur < n_tile) {
        const int next = cur + 1;
        // phase A: k_lds = K(next), v_lds = V(cur), p_lds = P(cur)
        if (next < n_tile) {
            scores();
        }
        accumulate();
        // finish PV before the barrier, or the compiler sinks these WMMAs behind the softmax
#pragma unroll
        for (int rb = 0; rb < kRowBlocks; ++rb) {
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                asm volatile("" : "+v"(o_acc[rb][t]));
            }
        }
        sync_lds();
        // phase B
        if (next < n_tile) {
            softmax(next);
        }
        stage_v(v_regs);
        stage_k(k_regs);
        stage_e(cur + kRing);
        cur = next;
        if (cur + 2 < n_tile) {
            load_k(cur + 2, k_regs);
        }
        if (cur + 1 < n_tile) {
            load_v(cur + 1, v_regs);
        }
        e_load(cur + kRing);
        sync_lds();
    }
    if (tid < kRows*kSoftmaxLanes && tid % kSoftmaxLanes == 0) {
        row_sum[tid / kSoftmaxLanes] = running_sum;
    }
    sync_lds();

#pragma unroll
    for (int rb = 0; rb < kRowBlocks; ++rb) {
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int dim_tile = wave + t*8;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int   row = 2*i + half_id;
                const float den = row_sum[rb*16 + row];
                const int64_t o = ((slice*kQueries + row_query(rb, row))*n_head + row_head(rb, row))*kHeadDim + dim_tile*16 + sub;
                dst[o] = den > 0.0f ? o_acc[rb][t][i] / den : 0.0f;
            }
        }
    }
#else
    GGML_UNUSED_VARS(Q, K, V, ent_cell, ent_mask, ent_count, dst, scale, n_res, n_kv_heads,
        q_s1, q_s2, q_s3, k_s1, k_s2, v_s1, v_s2);
    NO_DEVICE_CODE;
#endif // GGML_HIP_QSA_UNION_DEVICE
}

} // namespace qsa_union

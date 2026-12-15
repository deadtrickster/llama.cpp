// Grouped persistent decode MoE for NVFP4 routed experts, behind GGML_CUDA_MOE_GROUPED.
//
// The work-item grid, the in-block token-mask plan and the shared-memory staging follow the decode MoE
// of Basalt (MIT, Copyright (c) 2026 Jesus Gulfo, pinned at fc721dec25adfb0ea7fb1dcbc2bd05c6508599af,
// src/models/qwen4exp/kernels/dec_moe.cuh). The arithmetic is llama.cpp's MMVQ dot, bit for bit.
#include "moe_grouped.cuh"
#include "vecdotq.cuh"
#include "unary.cuh"

#include <algorithm>
#include <cstdlib>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

namespace {

constexpr int kWarps = 8;
constexpr int kThreads = kWarps * 32;
constexpr int kStageBlocks = 16;
constexpr int kBlockBytes = 36;    // sizeof(block_nvfp4)
constexpr int kStageRowBytes = ((kStageBlocks * kBlockBytes + 8 + 15) / 16) * 16;
constexpr int kMaxExperts = 1024;
constexpr int kMaxEntries = 256;
constexpr int kMaxGroups = kMaxEntries + 1;
constexpr int kFastNC = 2;         // scalar-accumulator entries; larger groups use shared sums
constexpr int kUsedWords = kMaxExperts / 32;
constexpr int kRowsPerItem = kWarps;

struct W4 {
    int2 v0[2];
    int2 v1[2];
    float sf[2];
};

struct Q8 {
    int w[8];
    float ds;
};

__device__ __forceinline__ void cp_async_w(void * dst, const void * src, int width) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned s = (unsigned) __cvta_generic_to_shared(dst);
    if (width == 16) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(src));
    } else if (width == 8) {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(s), "l"(src));
    } else {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(s), "l"(src));
    }
#else
    if (width == 16) {
        *(uint4 *) dst = *(const uint4 *) src;
    } else if (width == 8) {
        *(uint2 *) dst = *(const uint2 *) src;
    } else {
        *(uint32_t *) dst = *(const uint32_t *) src;
    }
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
#endif
}

__device__ __forceinline__ void load_w4(const block_nvfp4 * bq4, int kqs, W4 & w) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int iqs0 = kqs + 2 * i;
        const int iqs1 = iqs0 + 1;
        const int is = iqs0 >> 1;
        w.v0[i] = get_int_from_table_16(get_int_b4(bq4->qs, iqs0), kvalues_mxfp4);
        w.v1[i] = get_int_from_table_16(get_int_b4(bq4->qs, iqs1), kvalues_mxfp4);
        w.sf[i] = ggml_cuda_ue4m3_to_fp32(bq4->d[is]);
    }
}

// vec_dot_nvfp4_q8_1 with the weight decode hoisted out of the entry loop.
__device__ __forceinline__ float dot_w4(const W4 & w, int kqs, const block_q8_1 * yrow, int b) {
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int iqs0 = kqs + 2 * i;
        const int is = iqs0 >> 1;
        const block_q8_1 * bq8 = yrow + (size_t) (b * 2 + (is >> 1));
        const int i8 = (is & 1) << 2;
        int sumi = ggml_cuda_dp4a(w.v0[i].x, get_int_b4(bq8->qs, i8 + 0), 0);
        sumi = ggml_cuda_dp4a(w.v0[i].y, get_int_b4(bq8->qs, i8 + 2), sumi);
        sumi = ggml_cuda_dp4a(w.v1[i].x, get_int_b4(bq8->qs, i8 + 1), sumi);
        sumi = ggml_cuda_dp4a(w.v1[i].y, get_int_b4(bq8->qs, i8 + 3), sumi);
        const float d = w.sf[i] * __low2float(bq8->ds);
        sum += d * float(sumi);
    }
    return sum;
}

// The same dot with the q8 words loaded once for several weight rows.
__device__ __forceinline__ Q8 load_q8(const block_q8_1 * bq8) {
    Q8 q;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        q.w[k] = get_int_b4(bq8->qs, k);
    }
    q.ds = __low2float(bq8->ds);
    return q;
}

__device__ __forceinline__ float dot_w4_q(const W4 & w, const Q8 & q) {
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int * qw = q.w + 4 * i;
        int sumi = ggml_cuda_dp4a(w.v0[i].x, qw[0], 0);
        sumi = ggml_cuda_dp4a(w.v0[i].y, qw[2], sumi);
        sumi = ggml_cuda_dp4a(w.v1[i].x, qw[1], sumi);
        sumi = ggml_cuda_dp4a(w.v1[i].y, qw[3], sumi);
        const float d = w.sf[i] * q.ds;
        sum += d * float(sumi);
    }
    return sum;
}

__device__ __forceinline__ int block_excl_scan(int val, int * s_warp, int * s_total, int tid) {
    int inc = val;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, inc, d);
        if ((tid & 31) >= d) {
            inc += v;
        }
    }
    if ((tid & 31) == 31) {
        s_warp[tid >> 5] = inc;
    }
    __syncthreads();
    if (tid < 32) {
        const int wv = tid < kWarps ? s_warp[tid] : 0;
        int wi = wv;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, wi, d);
            if (tid >= d) {
                wi += v;
            }
        }
        if (tid < kWarps) {
            s_warp[tid] = wi - wv;
        }
        if (tid == kWarps - 1) {
            *s_total = wi;
        }
    }
    __syncthreads();
    return s_warp[tid >> 5] + inc - val;
}

template <bool HAS_GATE, int STAGES, int RPU>
__global__ void __launch_bounds__(kThreads, HAS_GATE ? 2 : 4)
moe_grouped_nvfp4_kernel(const ggml_cuda_moe_grouped_args a) {
    __shared__ uint32_t s_used[kUsedWords];
    __shared__ uint16_t s_wpref[kUsedWords + 1];
    __shared__ int16_t  s_gexp[kMaxGroups];
    __shared__ int16_t  s_goff[kMaxGroups + 1];
    __shared__ int      s_gcnt[kMaxGroups];
    __shared__ int      s_gcur[kMaxGroups];
    __shared__ uint8_t  s_ent_tok[kMaxEntries];
    __shared__ uint8_t  s_ent_slot[kMaxEntries];
    __shared__ uint8_t  s_ent_srcrow[kMaxEntries];
    __shared__ int      s_wsum[kThreads];
    __shared__ int      s_any_invalid;
    __shared__ int      s_scan_total;
    __shared__ float    s_gacc[HAS_GATE ? kWarps : 1][HAS_GATE ? 2 : 1][HAS_GATE ? kMaxEntries : 1];
    __shared__ __align__(16) uint8_t s_stage[kWarps][STAGES][HAS_GATE ? 2 : 1][RPU * kStageRowBytes];

    ggml_cuda_pdl_sync();
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_tokens = (int) a.n_tokens;
    const int n_used = (int) a.n_used;
    const int n_entries = n_tokens * n_used;
    const int shared = a.fusion.shared_up != nullptr ? 1 : 0;

    for (int i = tid; i < kUsedWords; i += kThreads) {
        s_used[i] = 0u;
    }
    if (tid == 0) {
        s_any_invalid = 0;
    }
    __syncthreads();

    for (int i = tid; i < n_entries; i += kThreads) {
        const int tok = i / n_used;
        const int slot = i - tok * n_used;
        const int e = a.ids[slot + tok * (int) a.ids_stride];
        if (e >= 0 && e < (int) a.n_experts) {
            atomicOr(&s_used[e >> 5], 1u << (e & 31));
        } else {
            atomicExch(&s_any_invalid, 1);
        }
    }
    __syncthreads();

    if (warp == 0) {
        const int v = __popc(s_used[lane]);
        int x = v;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int t = __shfl_up_sync(0xffffffffu, x, off);
            if (lane >= off) {
                x += t;
            }
        }
        s_wpref[lane] = (uint16_t) (x - v);
        if (lane == 31) {
            s_wpref[32] = (uint16_t) x;
        }
    }

    const int per = ((int) a.n_experts + kThreads - 1) / kThreads;
    const int e0c = tid * per;
    const int e1c = min(e0c + per, (int) a.n_experts);
    int cnt = 0;
    for (int e = e0c; e < e1c; ++e) {
        cnt += (s_used[e >> 5] >> (e & 31)) & 1u;
    }
    int g = block_excl_scan(cnt, s_wsum, &s_scan_total, tid);
    const int ng_routed = s_scan_total;
    for (int e = e0c; e < e1c; ++e) {
        if ((s_used[e >> 5] >> (e & 31)) & 1u) {
            s_gexp[g] = (int16_t) e;
            ++g;
        }
    }
    const int ng = ng_routed + shared;
    if (shared && tid == 0) {
        s_gexp[ng_routed] = -1;
    }
    __syncthreads();

    for (int i = tid; i < ng; i += kThreads) {
        s_gcnt[i] = 0;
    }
    __syncthreads();
    for (int i = tid; i < n_entries; i += kThreads) {
        const int tok = i / n_used;
        const int slot = i - tok * n_used;
        const int e = a.ids[slot + tok * (int) a.ids_stride];
        if (e >= 0 && e < (int) a.n_experts) {
            const int ew = e >> 5;
            const int grp = (int) s_wpref[ew] + __popc(s_used[ew] & ((1u << (e & 31)) - 1u));
            atomicAdd(&s_gcnt[grp], 1);
        }
    }
    if (shared && tid == 0) {
        s_gcnt[ng_routed] = n_tokens;
    }
    __syncthreads();
    const int goff = block_excl_scan(tid < ng ? s_gcnt[tid] : 0, s_wsum, &s_scan_total, tid);
    if (tid < ng) {
        s_goff[tid] = goff;
        s_gcur[tid] = goff;
    }
    if (tid == 0) {
        s_goff[ng] = s_scan_total;
    }
    __syncthreads();
    for (int i = tid; i < n_entries; i += kThreads) {
        const int tok = i / n_used;
        const int slot = i - tok * n_used;
        const int e = a.ids[slot + tok * (int) a.ids_stride];
        if (e >= 0 && e < (int) a.n_experts) {
            const int ew = e >> 5;
            const int grp = (int) s_wpref[ew] + __popc(s_used[ew] & ((1u << (e & 31)) - 1u));
            const int pos = atomicAdd(&s_gcur[grp], 1);
            s_ent_tok[pos] = tok;
            s_ent_slot[pos] = slot;
            s_ent_srcrow[pos] = (slot % (int) a.n11) + tok * (int) a.n11;
        }
    }
    if (shared) {
        for (int t = tid; t < n_tokens; t += kThreads) {
            const int pos = atomicAdd(&s_gcur[ng_routed], 1);
            s_ent_tok[pos] = t;
            s_ent_slot[pos] = 0;
            s_ent_srcrow[pos] = t;
        }
    }
    __syncthreads();

    if (s_any_invalid) {
        const int total = n_entries * (int) a.n_rows;
        for (int idx = (int) blockIdx.x * kThreads + tid; idx < total; idx += (int) gridDim.x * kThreads) {
            const int i = idx / (int) a.n_rows;
            const int row = idx - i * (int) a.n_rows;
            const int tok = i / n_used;
            const int slot = i - tok * n_used;
            const int e = a.ids[slot + tok * (int) a.ids_stride];
            if (e < 0 || e >= (int) a.n_experts) {
                a.dst[(size_t) slot * a.stride_channel_dst + (size_t) tok * a.stride_col_dst + row] = 0.0f;
            }
        }
    }

    const int n_row_blocks = ((int) a.n_rows + kRowsPerItem - 1) / kRowsPerItem;
    const int items = n_row_blocks * ng;
    const int nchunks = ((int) a.n_blocks + kStageBlocks - 1) / kStageBlocks;
    const int rg_per_item = (kRowsPerItem + RPU - 1) / RPU;
    const int total_units = items * rg_per_item;
    const int width = a.copy_width;
    const int kqs = 4 * (lane & 1);
    const float * x_scale = (const float *) a.fusion.x_scale;
    const float * x_bias = (const float *) a.fusion.x_bias;
    const float * gate_scale = (const float *) a.fusion.gate_scale;
    const float * gate_bias = (const float *) a.fusion.gate_bias;
    const size_t row_stride_b = (size_t) a.s01 * kBlockBytes;

    auto epilogue = [&](int idx, int row, bool is_shared, int e, float result, float gate_value) {
        const int tok = s_ent_tok[idx];
        const int slot = s_ent_slot[idx];
        if (!is_shared) {
            if (x_scale != nullptr) {
                result *= x_scale[e];
            }
            if (x_bias != nullptr) {
                result += x_bias[(size_t) e * a.stride_channel_dst + row];
            }
            if constexpr (HAS_GATE) {
                if (gate_scale != nullptr) {
                    gate_value *= gate_scale[e];
                }
                if (gate_bias != nullptr) {
                    gate_value += gate_bias[(size_t) e * a.stride_channel_dst + row];
                }
                result = ggml_cuda_op_glu_single(a.fusion.glu_op, gate_value, result, a.fusion.glu_limit);
            }
            a.dst[(size_t) slot * a.stride_channel_dst + (size_t) tok * a.stride_col_dst + row] = result;
        } else {
            if constexpr (HAS_GATE) {
                result = ggml_cuda_op_glu_single(a.fusion.glu_op, gate_value, result, a.fusion.glu_limit);
            }
            a.fusion.shared_dst[(size_t) tok * a.fusion.shared_stride_col_dst + row] = result;
        }
    };

    auto out_ptr = [&](int idx, int row, bool is_shared) -> float * {
        const int tok = s_ent_tok[idx];
        const int slot = s_ent_slot[idx];
        if (is_shared) {
            return &a.fusion.shared_dst[(size_t) tok * a.fusion.shared_stride_col_dst + row];
        }
        return &a.dst[(size_t) slot * a.stride_channel_dst + (size_t) tok * a.stride_col_dst + row];
    };

    const int wid = (int) blockIdx.x * kWarps + warp;
    const int total_warps = (int) gridDim.x * kWarps;

    // One chunk of one row of one item into this warp's stage buffer.
    auto copy_chunk = [&](uint8_t * dst, const uint8_t * src, int bytes) {
        const uintptr_t sa = (uintptr_t) src;
        if (width == 16) {
            const int pad = (sa & 15) == 8 ? 8 : 0;
            int x = 0;
            if (pad == 8) {
                if (lane == 0) {
                    cp_async_w(dst + 8, src, 8);
                }
                x = 8;
            }
            const int n16 = (bytes - x) / 16;
            for (int u = lane; u < n16; u += 32) {
                cp_async_w(dst + pad + x + (size_t) u * 16, src + x + (size_t) u * 16, 16);
            }
            x += n16 * 16;
            if (bytes - x >= 8) {
                if (lane == 0) {
                    cp_async_w(dst + pad + x, src + x, 8);
                }
                x += 8;
            }
            if (bytes - x >= 4) {
                if (lane == 0) {
                    cp_async_w(dst + pad + x, src + x, 4);
                }
            }
        } else {
            const int units = bytes / width;
            for (int u = lane; u < units; u += 32) {
                cp_async_w(dst + (size_t) u * width, src + (size_t) u * width, width);
            }
            const int x = units * width;
            if (bytes - x >= 4) {
                if (lane == 0) {
                    cp_async_w(dst + x, src + x, 4);
                }
            }
        }
    };

    int pf_unit = wid;
    int pf_it = 0;
    int pf_grp = 0;
    int pf_rb = 0;
    int pf_rows = 0;
    int pf_rg = 0;
    int pf_c = 0;
    const uint8_t * pf_up = nullptr;
    const uint8_t * pf_g = nullptr;
    bool pf_active = false;
    auto pf_load_unit = [&]() {
        pf_active = pf_unit < total_units;
        if (!pf_active) {
            return;
        }
        pf_it = pf_unit / rg_per_item;
        pf_rg = pf_unit - pf_it * rg_per_item;
        pf_grp = pf_it / n_row_blocks;
        pf_rb = pf_it - pf_grp * n_row_blocks;
        pf_rows = min(kRowsPerItem, (int) a.n_rows - pf_rb * kRowsPerItem);
        const bool sh = s_gexp[pf_grp] < 0;
        const int e2 = s_gexp[pf_grp];
        pf_up = sh ? (const uint8_t *) a.fusion.shared_up
                   : (const uint8_t *) a.src0 + (size_t) e2 * a.s02 * kBlockBytes;
        if constexpr (HAS_GATE) {
            pf_g = sh ? (const uint8_t *) a.fusion.shared_gate
                      : (const uint8_t *) a.fusion.gate + (size_t) e2 * a.s02 * kBlockBytes;
        }
    };
    auto advance_pf = [&]() {
        ++pf_c;
        if (pf_c >= nchunks) {
            pf_c = 0;
            pf_unit += total_warps;
            pf_load_unit();
        }
    };
    auto prefetch_unit = [&](int st2) {
        const int rowbase = pf_rb * kRowsPerItem + pf_rg * RPU;
        const int rows_in = max(0, min(RPU, pf_rows - pf_rg * RPU));
        const int b0 = pf_c * kStageBlocks;
        const int bytes_row = min(kStageBlocks, (int) a.n_blocks - b0) * kBlockBytes;
#pragma unroll
        for (int r2 = 0; r2 < RPU; ++r2) {
            if (r2 < rows_in) {
                const size_t off = (size_t) (rowbase + r2) * row_stride_b + (size_t) b0 * kBlockBytes;
                copy_chunk(s_stage[warp][st2][0] + r2 * kStageRowBytes, pf_up + off, bytes_row);
                if constexpr (HAS_GATE) {
                    copy_chunk(s_stage[warp][st2][1] + r2 * kStageRowBytes, pf_g + off, bytes_row);
                }
            }
        }
        cp_async_commit();
    };

    pf_load_unit();
    if (wid < total_units) {
        for (int i = 0; i < STAGES - 1; ++i) {
            if (pf_active) {
                prefetch_unit(i);
                advance_pf();
            } else {
                cp_async_commit();
            }
        }
    }
    int st = 0;
    int pf_st = STAGES - 1;

    for (int unit = wid; unit < total_units; unit += total_warps) {
        const int it = unit / rg_per_item;
        const int rg = unit - it * rg_per_item;
        const int grp = it / n_row_blocks;
        const int rb = it - grp * n_row_blocks;
        const int e0 = s_goff[grp];
        const int e1 = s_goff[grp + 1];
        const int n_grp = e1 - e0;
        const bool is_shared = s_gexp[grp] < 0;
        const int e = s_gexp[grp];
        const int rows_valid = min(kRowsPerItem, (int) a.n_rows - rb * kRowsPerItem);
        const bool fast = n_grp <= kFastNC;

        const block_q8_1 * y0 = nullptr;
        const block_q8_1 * y1 = nullptr;
        if (fast) {
            y0 = a.xq + (size_t) s_ent_srcrow[e0] * a.y_row_blocks;
            if (n_grp > 1) {
                y1 = a.xq + (size_t) s_ent_srcrow[e0 + 1] * a.y_row_blocks;
            }
        }

        const uint8_t * base_up_grp = is_shared ? (const uint8_t *) a.fusion.shared_up
                                                : (const uint8_t *) a.src0 + (size_t) e * a.s02 * kBlockBytes;
        {
            const int rowbase = rb * kRowsPerItem + rg * RPU;
            const int rows_in = max(0, min(RPU, rows_valid - rg * RPU));
            int pad_r[RPU];
#pragma unroll
            for (int r2 = 0; r2 < RPU; ++r2) {
                pad_r[r2] = (r2 < rows_in && width == 16 &&
                        ((((uintptr_t) (base_up_grp + (size_t) (rowbase + r2) * row_stride_b)) & 15) == 8)) ? 8 : 0;
            }
            float acc[RPU][kFastNC];
            float accg[RPU][kFastNC];
#pragma unroll
            for (int r2 = 0; r2 < RPU; ++r2) {
#pragma unroll
                for (int c2 = 0; c2 < kFastNC; ++c2) {
                    acc[r2][c2] = 0.0f;
                    if constexpr (HAS_GATE) {
                        accg[r2][c2] = 0.0f;
                    }
                }
            }
            if (!fast) {
                if constexpr (HAS_GATE) {
                    for (int c = lane; c < n_grp; c += 32) {
                        s_gacc[warp][0][c] = 0.0f;
                        s_gacc[warp][1][c] = 0.0f;
                    }
                }
            }

            for (int c = 0; c < nchunks; ++c) {
                if (pf_active) {
                    prefetch_unit(pf_st);
                    advance_pf();
                    if (++pf_st == STAGES) {
                        pf_st = 0;
                    }
                } else {
                    cp_async_commit();
                }
                cp_async_wait<STAGES - 1>();
                __syncwarp();

                const int b0 = c * kStageBlocks;
                const int b = b0 + (lane >> 1);
                const bool active = b < (int) a.n_blocks;
                if (fast) {
                    if (active) {
#pragma unroll
                        for (int c2 = 0; c2 < kFastNC; ++c2) {
                            if (c2 < n_grp) {
                                const block_q8_1 * yr = c2 == 0 ? y0 : y1;
                                const Q8 q = load_q8(yr + (size_t) b * 2 + (lane & 1));
#pragma unroll
                                for (int r2 = 0; r2 < RPU; ++r2) {
                                    if (r2 < rows_in) {
                                        const uint8_t * sp = s_stage[warp][st][0] + r2 * kStageRowBytes + pad_r[r2] +
                                                            (size_t) (b - b0) * kBlockBytes;
                                        W4 wu;
                                        load_w4((const block_nvfp4 *) sp, kqs, wu);
                                        acc[r2][c2] += dot_w4_q(wu, q);
                                        if constexpr (HAS_GATE) {
                                            const uint8_t * spg = s_stage[warp][st][1] + r2 * kStageRowBytes + pad_r[r2] +
                                                                  (size_t) (b - b0) * kBlockBytes;
                                            W4 wg;
                                            load_w4((const block_nvfp4 *) spg, kqs, wg);
                                            accg[r2][c2] += dot_w4_q(wg, q);
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else if constexpr (HAS_GATE) {
                    W4 wu;
                    W4 wg;
                    if (active) {
                        const uint8_t * sp = s_stage[warp][st][0] + pad_r[0] + (size_t) (b - b0) * kBlockBytes;
                        load_w4((const block_nvfp4 *) sp, kqs, wu);
                        const uint8_t * spg = s_stage[warp][st][1] + pad_r[0] + (size_t) (b - b0) * kBlockBytes;
                        load_w4((const block_nvfp4 *) spg, kqs, wg);
                    }
                    for (int c2 = 0; c2 < n_grp; ++c2) {
                        const block_q8_1 * yr = a.xq + (size_t) s_ent_srcrow[e0 + c2] * a.y_row_blocks;
                        float vu = active ? dot_w4(wu, kqs, yr, b) : 0.0f;
                        vu = warp_reduce_sum<32, true>(vu);
                        if (lane == 0) {
                            s_gacc[warp][0][c2] += vu;
                        }
                        float vg = active ? dot_w4(wg, kqs, yr, b) : 0.0f;
                        vg = warp_reduce_sum<32, true>(vg);
                        if (lane == 0) {
                            s_gacc[warp][1][c2] += vg;
                        }
                    }
                } else {
#pragma unroll
                    for (int r2 = 0; r2 < RPU; ++r2) {
                        if (r2 < rows_in) {
                            W4 wu;
                            if (active) {
                                const uint8_t * sp = s_stage[warp][st][0] + r2 * kStageRowBytes + pad_r[r2] +
                                                    (size_t) (b - b0) * kBlockBytes;
                                load_w4((const block_nvfp4 *) sp, kqs, wu);
                            }
                            for (int c2 = 0; c2 < n_grp; ++c2) {
                                const block_q8_1 * yr = a.xq + (size_t) s_ent_srcrow[e0 + c2] * a.y_row_blocks;
                                float vu = active ? dot_w4(wu, kqs, yr, b) : 0.0f;
                                vu = warp_reduce_sum<32, true>(vu);
                                if (lane == 0) {
                                    float * p = out_ptr(e0 + c2, rowbase + r2, is_shared);
                                    if (c == 0) {
                                        *p = vu;
                                    } else {
                                        *p += vu;
                                    }
                                }
                            }
                        }
                    }
                }
                __syncwarp();
                if (++st == STAGES) {
                    st = 0;
                }
            }

            if (fast) {
#pragma unroll
                for (int r2 = 0; r2 < RPU; ++r2) {
                    if (r2 < rows_in) {
#pragma unroll
                        for (int c2 = 0; c2 < kFastNC; ++c2) {
                            if (c2 < n_grp) {
                                acc[r2][c2] = warp_reduce_sum<32, true>(acc[r2][c2]);
                                if constexpr (HAS_GATE) {
                                    accg[r2][c2] = warp_reduce_sum<32, true>(accg[r2][c2]);
                                }
                            }
                        }
                    }
                }
                const int r2 = lane & (RPU - 1);
                const int c2 = lane / RPU;
                if (r2 < rows_in && c2 < n_grp) {
                    float rv;
                    float gv = 0.0f;
                    if constexpr (RPU == 1) {
                        rv = c2 == 0 ? acc[0][0] : acc[0][1];
                        if constexpr (HAS_GATE) {
                            gv = c2 == 0 ? accg[0][0] : accg[0][1];
                        }
                    } else {
                        rv = c2 == 0 ? (r2 == 0 ? acc[0][0] : acc[1][0]) : (r2 == 0 ? acc[0][1] : acc[1][1]);
                        if constexpr (HAS_GATE) {
                            gv = c2 == 0 ? (r2 == 0 ? accg[0][0] : accg[1][0]) : (r2 == 0 ? accg[0][1] : accg[1][1]);
                        }
                    }
                    epilogue(e0 + c2, rowbase + r2, is_shared, e, rv, gv);
                }
            } else {
#pragma unroll
                for (int r2 = 0; r2 < RPU; ++r2) {
                    if (r2 < rows_in) {
                        const int row = rowbase + r2;
                        if constexpr (HAS_GATE) {
                            for (int c = lane; c < n_grp; c += 32) {
                                epilogue(e0 + c, row, is_shared, e, s_gacc[warp][0][c], s_gacc[warp][1][c]);
                            }
                        } else if (lane == 0) {
                            for (int c2 = 0; c2 < n_grp; ++c2) {
                                float * p = out_ptr(e0 + c2, row, is_shared);
                                float res = *p;
                                if (!is_shared) {
                                    if (x_scale != nullptr) {
                                        res *= x_scale[e];
                                    }
                                    if (x_bias != nullptr) {
                                        res += x_bias[(size_t) e * a.stride_channel_dst + row];
                                    }
                                }
                                *p = res;
                            }
                        }
                    }
                }
            }
        }
    }
}

}  // namespace

bool ggml_cuda_moe_grouped_enabled() {
    static const bool on = []() {
        const char * env = getenv("GGML_CUDA_MOE_GROUPED");
        return env != nullptr && atoi(env) != 0;
    }();
    return on;
}

bool ggml_cuda_moe_grouped_eligible(const ggml_tensor * src0, const ggml_tensor * src1,
                                    const ggml_tensor * ids, const ggml_tensor * dst,
                                    const ggml_cuda_mm_fusion_args_host * fusion) {
    if (!ggml_cuda_moe_grouped_enabled() || src0 == nullptr || src1 == nullptr || ids == nullptr || dst == nullptr) {
        return false;
    }
    const bool dst_glu = dst->op == GGML_OP_GLU && fusion != nullptr && fusion->gate != nullptr;
    const bool dst_add = dst->op == GGML_OP_ADD_ID && fusion != nullptr && fusion->x_bias != nullptr && fusion->gate == nullptr;
    if ((dst->op != GGML_OP_MUL_MAT_ID && !dst_glu && !dst_add) || src0->type != GGML_TYPE_NVFP4 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) {
        return false;
    }
    if (ids->type != GGML_TYPE_I32 || ids->ne[2] != 1 || ids->ne[3] != 1) {
        return false;
    }
    const int64_t n_tokens = dst->ne[2];
    const int64_t n_used = dst->ne[1];
    const int64_t n_experts = src0->ne[2];
    if (n_tokens < 2 || n_tokens > 24 || ids->ne[1] != n_tokens || ids->ne[0] != n_used) {
        return false;
    }
    if (n_used <= 0 || n_experts <= 0 || n_experts > kMaxExperts) {
        return false;
    }
    if (n_tokens * n_used > kMaxEntries) {
        return false;
    }
    if (src0->ne[3] != 1 || src0->ne[0] <= 0 || src0->ne[0] % QK_NVFP4 != 0 || dst->ne[3] != 1) {
        return false;
    }
    if (src0->ne[1] != dst->ne[0] || src0->nb[0] != (size_t) kBlockBytes) {
        return false;
    }
    if (src0->nb[1] % kBlockBytes != 0 || src0->nb[2] % kBlockBytes != 0) {
        return false;
    }
    if (dst->nb[0] != sizeof(float) || dst->nb[1] % sizeof(float) != 0 || dst->nb[2] % sizeof(float) != 0) {
        return false;
    }
    if (ids->nb[0] != sizeof(int32_t)) {
        return false;
    }
    const int64_t n11 = src1->ne[1];
    if (src1->ne[0] != src0->ne[0] || src1->ne[2] != n_tokens || src1->ne[3] != 1 || n11 <= 0 || n_used % n11 != 0) {
        return false;
    }
    if (fusion != nullptr) {
        if (fusion->gate != nullptr) {
            const ggml_tensor * gt = fusion->gate;
            if (gt->type != GGML_TYPE_NVFP4 || gt->ne[0] != src0->ne[0] || gt->ne[1] != src0->ne[1] ||
                    gt->ne[2] != n_experts || gt->nb[0] != (size_t) kBlockBytes ||
                    gt->nb[1] != src0->nb[1] || gt->nb[2] != src0->nb[2]) {
                return false;
            }
        }
        if (fusion->x_bias != nullptr) {
            if (!ggml_is_contiguous(fusion->x_bias) || fusion->x_bias->ne[0] != dst->ne[0] ||
                    fusion->x_bias->ne[1] != n_experts) {
                return false;
            }
        }
        if (fusion->gate_bias != nullptr) {
            if (fusion->gate == nullptr || !ggml_is_contiguous(fusion->gate_bias) ||
                    fusion->gate_bias->ne[0] != dst->ne[0] || fusion->gate_bias->ne[1] != n_experts) {
                return false;
            }
        }
        if (fusion->x_scale != nullptr) {
            if (!ggml_is_contiguous(fusion->x_scale) || ggml_nelements(fusion->x_scale) != n_experts) {
                return false;
            }
        }
        if (fusion->gate_scale != nullptr && fusion->gate != nullptr) {
            if (!ggml_is_contiguous(fusion->gate_scale) || ggml_nelements(fusion->gate_scale) != n_experts) {
                return false;
            }
        }
        if (fusion->shared_up != nullptr || fusion->shared_gate != nullptr || fusion->shared_dst != nullptr) {
            if (fusion->shared_up == nullptr || fusion->shared_gate == nullptr || fusion->shared_dst == nullptr) {
                return false;
            }
            if (fusion->x_bias || fusion->gate_bias || fusion->x_scale || fusion->gate_scale || n11 != 1) {
                return false;
            }
            if (n_tokens * (n_used + 1) > kMaxEntries) {
                return false;
            }
            const ggml_tensor * up = fusion->shared_up;
            const ggml_tensor * ga = fusion->shared_gate;
            const ggml_tensor * sd = fusion->shared_dst;
            if (up->type != GGML_TYPE_NVFP4 || ga->type != GGML_TYPE_NVFP4 ||
                    up->ne[0] != src0->ne[0] || up->ne[1] != src0->ne[1] ||
                    ga->ne[0] != src0->ne[0] || ga->ne[1] != src0->ne[1]) {
                return false;
            }
            if (!ggml_is_contiguous(up) || !ggml_is_contiguous(ga) || up->nb[1] != src0->nb[1] ||
                    ga->nb[1] != src0->nb[1]) {
                return false;
            }
            if (sd->type != GGML_TYPE_F32 || sd->ne[0] != dst->ne[0] || sd->ne[1] != n_tokens ||
                    sd->nb[1] % sizeof(float) != 0) {
                return false;
            }
        }
    }
    return true;
}

bool ggml_cuda_moe_grouped_launch(const ggml_cuda_moe_grouped_args & in, cudaStream_t stream) {
    ggml_cuda_moe_grouped_args a = in;
    const uintptr_t base  = (uintptr_t) a.src0;
    const uintptr_t gbase = a.fusion.gate != nullptr ? (uintptr_t) a.fusion.gate : base;
    const uintptr_t sbase = a.fusion.shared_up != nullptr ? (uintptr_t) a.fusion.shared_up : base;
    const uintptr_t sgbase = a.fusion.shared_gate != nullptr ? (uintptr_t) a.fusion.shared_gate : base;
    const size_t row_b = (size_t) a.s01 * kBlockBytes;
    const size_t exp_b = (size_t) a.s02 * kBlockBytes;
    auto aligned = [&](int w) {
        if (w == 16) {
            return base % 16 == 0 && gbase % 16 == 0 && sbase % 16 == 0 && sgbase % 16 == 0 &&
                   row_b % 8 == 0 && exp_b % 16 == 0;
        }
        return base % w == 0 && gbase % w == 0 && sbase % w == 0 && sgbase % w == 0 &&
               row_b % w == 0 && exp_b % w == 0 && (size_t) a.n_blocks * kBlockBytes % w == 0;
    };
    a.copy_width = aligned(16) ? 16 : aligned(8) ? 8 : 4;

    const int device = ggml_cuda_get_device();
    const int nsm = ggml_cuda_info().devices[device].nsm;
    const int gate = a.fusion.gate != nullptr ? 1 : 0;
    static int occ_cache[64][2] = {};
    int occ = (device >= 0 && device < 64) ? occ_cache[device][gate] : 0;
    if (occ == 0) {
        int blocks = 0;
        const cudaError_t err = gate ? cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, moe_grouped_nvfp4_kernel<true, 2, 1>, kThreads, 0)
                                     : cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, moe_grouped_nvfp4_kernel<false, 2, 2>, kThreads, 0);
        if (err != cudaSuccess) {
            (void) cudaGetLastError();
            blocks = 2;
        }
        occ = std::max(1, std::min(blocks, 4));
        if (device >= 0 && device < 64) {
            occ_cache[device][gate] = occ;
        }
    }
    const int n_row_blocks = ((int) a.n_rows + kRowsPerItem - 1) / kRowsPerItem;
    const int n_entries = (int) a.n_tokens * (int) a.n_used;
    const int n_groups_max = std::min<int>((int) a.n_experts, n_entries) + (a.fusion.shared_up != nullptr ? 1 : 0);
    const int rg_per_item = gate ? kRowsPerItem : (kRowsPerItem + 1) / 2;
    const int units_max = n_row_blocks * n_groups_max * rg_per_item;
    const int grid = std::max(1, std::min(units_max, nsm * occ));

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(dim3(grid), dim3(kThreads), 0, stream);
    if (gate) {
        ggml_cuda_kernel_launch(moe_grouped_nvfp4_kernel<true, 2, 1>, launch_params, a);
    } else {
        ggml_cuda_kernel_launch(moe_grouped_nvfp4_kernel<false, 2, 2>, launch_params, a);
    }
    return true;
}

#else

bool ggml_cuda_moe_grouped_enabled() {
    return false;
}

bool ggml_cuda_moe_grouped_eligible(const ggml_tensor *, const ggml_tensor *, const ggml_tensor *,
                                    const ggml_tensor *, const ggml_cuda_mm_fusion_args_host *) {
    return false;
}

bool ggml_cuda_moe_grouped_launch(const ggml_cuda_moe_grouped_args &, cudaStream_t) {
    return false;
}

#endif

// gdn-gufo.cuh - Gufo's sequential F32 prefill Gated DeltaNet for gfx11, behind GGML_HIP_GDN_GUFO=1 (off by default).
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
//   src/families/qwen/qwen4exp_engine/rocm/kernels_gdn.hip.cpp
//     :684-1026 GdnPrefillKernel (the kRaw output, kSplit 1)
//     :145-157  GdnXorAddDpp, GdnRowReduce
//     :159-165  kGdnWindow, kGdnWindowsAhead, kGdnRows
//   src/families/qwen/qwen4exp_engine/rocm/kernels_common.hip.hpp
//     :104 Materialize
//
// The wave layout, window staging through LDS, three-windows-ahead loads, per-row FMA order and DPP reductions
// are Gufo's. Changed for ggml: q, k, v, alpha and beta come from the GATED_DELTA_NET op's tensors with their
// strides, either the op's own inputs (normed q/k, log gate, beta) or the prologue fusion's raw rows and logits
// with the graph's norms and gates (rms_norm + scale, softplus(alpha + dt) * a, sigmoid); the output is the op's
// unnormalized rows (the gated RMS norm stays a graph op), sequences go on grid.y, pending tokens are replayed
// by the op's sequential kernel first, and in-pass checkpoints are left out.
#pragma once

#include <cstdint>

namespace gdn_gufo {

static constexpr int kWaves        = 8;
static constexpr int kDim          = 128;
static constexpr int kWindow       = 4;
static constexpr int kWindowsAhead = 3;
static constexpr int kRows         = 2; // state rows per lane

struct args {
    const float * q;      // raw rows, head stride sq1, token sq2, seq sq3
    const float * k;
    const float * v;      // head stride sv1, token sv2, seq sv3
    const float * alpha;  // gate logits, strides sb1, sb2, sb3
    const float * beta;   // beta logits, same strides
    const float * dt;     // [H]
    const float * a;      // [H]
    const float * state_in;  // [S, S, H, n_seqs], row = value index, contiguous over keys
    float *       state_out; // (seq * H + h) * S * S
    float *       out;       // [S, H, n_tokens, n_seqs]
    int64_t sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3;
    int     n_tokens, H, k_heads, rq3;
    float   eps, qk_scale, scale;
};

static __device__ __forceinline__ float materialize(float v) {
    asm volatile("" : "+v"(v));
    return v;
}

template <int kMask>
static __device__ __forceinline__ float xor_add_dpp(float x) {
    const int y = __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, x), 0x160 | kMask, 0xF, 0xF, false);
    return x + __builtin_bit_cast(float, y);
}

// one value head of one sequence per block: four lanes own the 32-key slices of a state row, eight row groups
// share a wave and each lane carries kRows rows; windows of four tokens pass through LDS, loads run three
// windows ahead. Waves 0-3 load a token's q and k and reduce their norms and q.k at commit; waves 4-7 its v row
// and gate logits. The finished rows wait in LDS for the store, which waves 0-3 run after even windows and 4-7
// after odd ones.
// PRENORM: q and k are already normed and scaled, alpha is the log gate and beta the sigmoid (the plain op's inputs)
template <bool PRENORM>
__launch_bounds__(kWaves * 32) static __global__ void prefill(const args p) {
#if defined(RDNA3)
    constexpr int d             = kDim;
    constexpr int kKeysPerLane  = 32;
    constexpr int kVec          = kKeysPerLane / 4;
    constexpr int kLanesPerRow  = d / kKeysPerLane;
    constexpr int kRowsPerWave  = (32 / kLanesPerRow) * kRows;
    constexpr int kW            = kWindow;
    constexpr int kAhead        = kWindowsAhead;
    constexpr int kPerLane      = d / 32;
    static_assert(kRowsPerWave * kWaves == d, "the waves cover the head's rows");
    static_assert(2 * kW == kWaves, "one load wave per token for q/k and v");

    const int h        = blockIdx.x;
    const int seq      = blockIdx.y;
    const int tid      = threadIdx.x;
    const int lane     = tid & 31;
    const int wave     = tid >> 5;
    const int segment  = lane % kLanesPerRow;
    const int row_group = lane / kLanesPerRow;
    const int kh       = h % p.k_heads;
    const int vec0     = segment * kVec;
    const int n_tokens = p.n_tokens;
    const int last     = n_tokens - 1;
    const int n_windows = (n_tokens + kW - 1) / kW;

    const auto row_local = [&](int rr) { return wave * kRowsPerWave + rr * (32 / kLanesPerRow) + row_group; };

    __shared__ float4 s_qk[2][2][kW][d / 4];
    __shared__ float4 s_v[2][kW][d / 4];
    __shared__ float  s_misc[2][kW][5];
    __shared__ float  s_o[2][kW][d];

    const float * state_in = p.state_in + ((int64_t) seq * p.H + h) * d * d;
    float4 s[kRows][kVec];
#pragma unroll
    for (int rr = 0; rr < kRows; ++rr) {
        const float4 * state4 = reinterpret_cast<const float4 *>(state_in + (int64_t) row_local(rr) * d);
#pragma unroll
        for (int i = 0; i < kVec; ++i) {
            s[rr][i] = state4[vec0 + i];
        }
    }

    const bool qk_wave    = wave < kW;
    const int  load_token = wave % kW;
    const int  iq3        = seq / p.rq3;
    const float * src0 = qk_wave ? p.q + iq3 * p.sq3 + kh * p.sq1 + lane * 4 : p.v + seq * p.sv3 + h * p.sv1 + lane * 4;
    const float * src1 = p.k + iq3 * p.sq3 + kh * p.sq1 + lane * 4;
    const int64_t stride0 = qk_wave ? p.sq2 : p.sv2;
    // lane 1 of a v wave loads beta, the others alpha
    const float * gate_src = (lane == 1 ? p.beta : p.alpha) + seq * p.sb3 + h * p.sb1;
    const float a_h  = PRENORM ? 0.0f : p.a[h];
    const float dt_h = PRENORM ? 0.0f : p.dt[h];
    // a token's 32 q/k float4 are stored [i][segment] so the four segments of a row read adjacent chunks
    const int qk_slot = (lane % kVec) * kLanesPerRow + lane / kVec;

    struct window_regs {
        float4 x0;
        float4 x1;
        float  gate;
    };
    window_regs r0, r1, r2;
    // past the last token the rows are clamped to it and never used
    const auto load_window = [&](int w, window_regs & r) {
        const int64_t t = min(w * kW + load_token, last);
        r.x0 = *reinterpret_cast<const float4 *>(src0 + t * stride0);
        if (qk_wave) {
            r.x1 = *reinterpret_cast<const float4 *>(src1 + t * p.sq2);
        } else {
            r.gate = gate_src[t * p.sb2];
        }
    };
    const auto commit_window = [&](const window_regs & r, int lds) {
        if (qk_wave) {
            const float4 q4 = r.x0;
            const float4 k4 = r.x1;
            s_qk[lds][0][load_token][qk_slot] = q4;
            s_qk[lds][1][load_token][qk_slot] = k4;
            float qs = q4.x*q4.x + q4.y*q4.y + q4.z*q4.z + q4.w*q4.w;
            float ks = k4.x*k4.x + k4.y*k4.y + k4.z*k4.z + k4.w*k4.w;
            float kq = materialize(__builtin_fmaf(k4.w, q4.w, __builtin_fmaf(k4.z, q4.z, __builtin_fmaf(k4.y, q4.y, k4.x * q4.x))));
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                qs += __shfl_xor(qs, offset, 32);
                ks += __shfl_xor(ks, offset, 32);
                kq = materialize(kq + __shfl_xor(kq, offset, 32));
            }
            if (lane == 0) {
                // the graph's rms_norm (mean over the 128 values) and the scale after it
                s_misc[lds][load_token][0] = PRENORM ? 1.0f : rsqrtf(ks / d + p.eps) * p.qk_scale;
                s_misc[lds][load_token][1] = PRENORM ? p.scale : rsqrtf(qs / d + p.eps) * p.qk_scale * p.scale;
                s_misc[lds][load_token][2] = kq;
            }
        } else {
            s_v[lds][load_token][lane] = r.x0;
            if (lane == 0) {
                if constexpr (PRENORM) {
                    s_misc[lds][load_token][3] = expf(r.gate);
                } else {
                    const float x  = r.gate + dt_h;
                    const float sp = x > 20.0f ? x : log1pf(expf(x));
                    s_misc[lds][load_token][3] = expf(sp * a_h);
                }
            } else if (lane == 1) {
                s_misc[lds][load_token][4] = PRENORM ? r.gate : 1.0f / (1.0f + expf(-r.gate));
            }
        }
    };

    const int epilogue_group = wave / kW;
    float * out_seq = p.out + ((int64_t) seq * n_tokens * p.H + h) * d;
    const auto epilogue = [&](int w) {
        const int t = w * kW + load_token;
        if (t >= n_tokens) {
            return;
        }
        float * dst = out_seq + (int64_t) t * p.H * d + lane;
#pragma unroll
        for (int r = 0; r < kPerLane; ++r) {
            dst[r * 32] = s_o[w & 1][load_token][r * 32 + lane];
        }
    };
    // only LDS needs ordering at the window barriers; __syncthreads would also drain the loads in flight
    const auto lds_barrier = [] {
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_s_barrier();
        asm volatile("" ::: "memory");
    };

    load_window(0, r0);
    load_window(1, r1);
    load_window(2, r2);
    commit_window(r0, 0);
    lds_barrier();
    // window w = 3m + k: `cur` held it (committed already) and takes window w + 3; `next` holds window w + 1
    const auto window = [&](int w, window_regs & cur, const window_regs & next) {
        if (w >= n_windows) {
            return;
        }
        const int lds = w & 1;
        load_window(w + kAhead, cur);
        const int t_end = min(kW, n_tokens - w * kW);
        for (int tl = 0; tl < t_end; ++tl) {
            const float4 * q4 = s_qk[lds][0][tl];
            const float4 * k4 = s_qk[lds][1][tl];
            const float decay = __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, s_misc[lds][tl][3])));
            float u[kRows];
            float pq[kRows];
            float4 kc[kVec];
            // each row's u and p are one sequential FMA chain over its 32 keys in natural order
#pragma unroll
            for (int i = 0; i < kVec; ++i) {
                const float4 qv = q4[i * kLanesPerRow + segment];
                kc[i] = k4[i * kLanesPerRow + segment];
#pragma unroll
                for (int rr = 0; rr < kRows; ++rr) {
                    s[rr][i].x *= decay;
                    s[rr][i].y *= decay;
                    s[rr][i].z *= decay;
                    s[rr][i].w *= decay;
                    if (i == 0) {
                        u[rr]  = s[rr][i].x * kc[i].x;
                        pq[rr] = s[rr][i].x * qv.x;
                    } else {
                        u[rr]  = __builtin_fmaf(s[rr][i].x, kc[i].x, u[rr]);
                        pq[rr] = __builtin_fmaf(s[rr][i].x, qv.x, pq[rr]);
                    }
                    u[rr]  = __builtin_fmaf(s[rr][i].y, kc[i].y, u[rr]);
                    pq[rr] = __builtin_fmaf(s[rr][i].y, qv.y, pq[rr]);
                    u[rr]  = __builtin_fmaf(s[rr][i].z, kc[i].z, u[rr]);
                    pq[rr] = __builtin_fmaf(s[rr][i].z, qv.z, pq[rr]);
                    u[rr]  = __builtin_fmaf(s[rr][i].w, kc[i].w, u[rr]);
                    pq[rr] = __builtin_fmaf(s[rr][i].w, qv.w, pq[rr]);
                }
            }
            const float inv_k   = s_misc[lds][tl][0];
            const float q_scale = s_misc[lds][tl][1];
            const float kq      = s_misc[lds][tl][2];
            const float beta    = s_misc[lds][tl][4];
#pragma unroll
            for (int rr = 0; rr < kRows; ++rr) {
                u[rr]  = xor_add_dpp<1>(u[rr]);
                pq[rr] = xor_add_dpp<1>(pq[rr]);
                u[rr]  = xor_add_dpp<2>(u[rr]);
                pq[rr] = xor_add_dpp<2>(pq[rr]);
                const int row = row_local(rr);
                const float v = reinterpret_cast<const float *>(s_v[lds][tl])[row];
                float delta = __builtin_fmaf(-u[rr], inv_k, v) * beta;
                asm volatile("" : "+v"(delta));
                const float update = delta * inv_k;
                // the row's four lanes hold the same value and store it together
                s_o[lds][tl][row] = __builtin_fmaf(kq, update, pq[rr]) * q_scale;
#pragma unroll
                for (int i = 0; i < kVec; ++i) {
                    s[rr][i].x = __builtin_fmaf(update, kc[i].x, s[rr][i].x);
                    s[rr][i].y = __builtin_fmaf(update, kc[i].y, s[rr][i].y);
                    s[rr][i].z = __builtin_fmaf(update, kc[i].z, s[rr][i].z);
                    s[rr][i].w = __builtin_fmaf(update, kc[i].w, s[rr][i].w);
                }
            }
        }
        // the other slot was last read one window ago (before the previous barrier)
        if (w + 1 < n_windows) {
            commit_window(next, lds ^ 1);
        }
        lds_barrier();
        if (epilogue_group == lds) {
            epilogue(w);
        }
    };
    for (int w = 0; w < n_windows; w += kAhead) {
        window(w, r0, r1);
        window(w + 1, r1, r2);
        window(w + 2, r2, r0);
    }
    float * state_out = p.state_out + ((int64_t) seq * p.H + h) * d * d;
#pragma unroll
    for (int rr = 0; rr < kRows; ++rr) {
        float4 * state4 = reinterpret_cast<float4 *>(state_out + (int64_t) row_local(rr) * d);
#pragma unroll
        for (int i = 0; i < kVec; ++i) {
            state4[vec0 + i] = s[rr][i];
        }
    }
#else
    GGML_UNUSED(p);
#endif
}

static inline void launch(const args & p, int n_seqs, bool prenorm, cudaStream_t stream) {
    if (prenorm) {
        prefill<true><<<dim3((unsigned) p.H, (unsigned) n_seqs), kWaves * 32, 0, stream>>>(p);
    } else {
        prefill<false><<<dim3((unsigned) p.H, (unsigned) n_seqs), kWaves * 32, 0, stream>>>(p);
    }
}

} // namespace gdn_gufo

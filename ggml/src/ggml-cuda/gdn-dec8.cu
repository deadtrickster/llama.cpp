#include "gdn-dec8.cuh"
#include "ggml-cuda/common-launch.cuh"
#include "ggml-cuda/common-reduce.cuh"

#include <cstdlib>
#include <mutex>

// GGML_HIP_GDN_DEC8=1 turns it on (default off, HIP only)
bool ggml_cuda_gdn_dec8_enabled() {
#if defined(GGML_USE_HIP)
    static const bool on = [] {
        const char * e = getenv("GGML_HIP_GDN_DEC8");
        return e != nullptr && atoi(e) != 0;
    }();
    return on;
#else
    return false;
#endif
}

namespace {

constexpr int S   = 128;
constexpr int CPW = 4;              // state columns per warp
constexpr int LPC = 32 / CPW;       // lanes per column
constexpr int RPL = S / LPC;        // state rows per lane
constexpr int NW  = 4;              // warps per CTA
constexpr int NZ  = S / (CPW * NW); // CTAs per head

// arrival counters, one section per stream: the last CTA of a group resets its counter, so every launch leaves
// them zero. Device memory of the module, so nothing is allocated while a graph is captured
constexpr int CNT_HEADS = 4096; // n_seqs*H of one section
constexpr int CNT_SLOTS = 8;
constexpr int CNT_NORM  = 0;           // per seq and v head: the rows of the head are written
constexpr int CNT_G     = CNT_HEADS;   // per seq and v head: its pending gates and betas are read
constexpr int CNT_K     = 2*CNT_HEADS; // per seq and k head: its pending k rows are read
constexpr int CNT_SLOT  = 3*CNT_HEADS;

__device__ unsigned int gdn_dec8_cnt[CNT_SLOTS][CNT_SLOT];

unsigned int * gdn_dec8_counters(int device, cudaStream_t stream) {
    static std::mutex     mtx;
    static cudaStream_t   owner[GGML_CUDA_MAX_DEVICES][CNT_SLOTS] = {};
    static bool           used[GGML_CUDA_MAX_DEVICES][CNT_SLOTS]  = {};
    static unsigned int * base[GGML_CUDA_MAX_DEVICES]             = {};

    std::lock_guard<std::mutex> lock(mtx);
    if (base[device] == nullptr) {
        void * p = nullptr;
#if defined(GGML_USE_HIP)
        const cudaError_t err = hipGetSymbolAddress(&p, HIP_SYMBOL(gdn_dec8_cnt));
#else
        const cudaError_t err = cudaGetSymbolAddress(&p, gdn_dec8_cnt);
#endif
        if (err != cudaSuccess) {
            (void) cudaGetLastError();
            return nullptr;
        }
        base[device] = (unsigned int *) p;
    }
    for (int s = 0; s < CNT_SLOTS; ++s) {
        if (!used[device][s]) {
            used[device][s]  = true;
            owner[device][s] = stream;
        }
        if (owner[device][s] == stream) {
            return base[device] + s*CNT_SLOT;
        }
    }
    return nullptr;
}

// the scale of rms_norm_f32<float, 32, 1, true> for a row of 128 values, with the same order of the sums
__device__ __forceinline__ float dec8_rms_scale(const float4 x, const float eps) {
    float tmp = 0.0f;
    tmp += x.x*x.x + x.y*x.y + x.z*x.z + x.w*x.w;
    tmp = warp_reduce_sum<32>(tmp);
    return rsqrtf(tmp / 128 + eps);
}

// true in every thread of the CTA that arrives last of `arrivals` at *cnt. Every thread fences on both sides: a
// fence orders only the accesses of its own wave, and the arrival speaks for all of them
__device__ __forceinline__ bool dec8_arrive_last(unsigned int * cnt, const unsigned int arrivals, int * s_flag) {
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        const bool last = atomicAdd(cnt, 1u) == arrivals - 1;
        if (last) {
            atomicExch(cnt, 0u);
        }
        *s_flag = last;
    }
    __syncthreads();
    const bool last = *s_flag != 0;
    if (last) {
        __threadfence();
    }
    return last;
}

// The recurrence is gated_delta_net_cuda<float, 128, false, false, true, 4, true> (gated_delta_net.cu) statement for
// statement, so the state and the attention output keep their bits. A column is owned by LPC lanes of one warp.
// in_place: the pending rows are the rows the new inputs are stored into, so the stores of a row wait until every
// CTA that replays from it has read it: the last reader stores. A v column is read and stored by the same lanes.
template <bool in_place>
__global__ void __launch_bounds__(32*NW, 2) gdn_dec8_kernel(const ggml_cuda_gdn_dec8_args p, unsigned int * cnt) {
    const int h    = blockIdx.x;
    const int seq  = blockIdx.y;
    const int lane = threadIdx.x;

    const int col_in_warp = lane / LPC;
    const int lane_in_col = lane - col_in_warp*LPC;
    const int col         = (blockIdx.z*NW + threadIdx.y)*CPW + col_in_warp;
    const int kh          = h % p.H_k;

    __shared__ int s_flag;

    const float * s_in  = p.state_in  + ((int64_t) seq*p.H + h)*S*S + col*S;
    float *       s_out = p.state_out + ((int64_t) seq*p.H + h)*S*S + col*S;

    ggml_cuda_pdl_sync();

    float s_shard[RPL];
#pragma unroll
    for (int r = 0; r < RPL; r++) {
        s_shard[r] = s_in[r*LPC + lane_in_col];
    }

    {
        const int     n_r = p.n_rep[seq];
        const float * pk  = p.pk + seq*p.pk3 + kh*p.pk1;
        const float * pv  = p.pv + seq*p.pv3 + h*p.pv1;
        const float * pg  = p.pg + seq*p.pg3 + h*p.pg1;
        const float * pb  = p.pb + seq*p.pg3 + h*p.pg1;

        for (int t = 0; t < n_r; t++) {
            const float * k_t      = pk + t*p.pk2;
            const float   v_col    = pv[t*p.pv2 + col];
            const float   beta_val = pb[t*p.pg2];

            float k_reg[RPL];
#pragma unroll
            for (int r = 0; r < RPL; r++) {
                k_reg[r] = k_t[r*LPC + lane_in_col];
            }
            const float g_val = expf(pg[t*p.pg2]);

            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < RPL; r++) {
                kv_shard += s_shard[r] * k_reg[r];
            }
            const float kv_col    = warp_reduce_sum<LPC>(kv_shard);
            const float delta_col = (v_col - g_val * kv_col) * beta_val;

#pragma unroll
            for (int r = 0; r < RPL; r++) {
                s_shard[r] = g_val * s_shard[r] + k_reg[r] * delta_col;
            }
        }

        if (p.keep) {
#pragma unroll
            for (int r = 0; r < RPL; r++) {
                s_out[r*LPC + lane_in_col] = s_shard[r];
            }
        }
    }

    bool store_k;
    bool store_g;
    if constexpr (in_place) {
        const bool last_k = dec8_arrive_last(cnt + CNT_K + seq*p.H_k + kh, gridDim.z*(p.H/p.H_k), &s_flag);
        const bool last_g = dec8_arrive_last(cnt + CNT_G + seq*p.H + h, gridDim.z, &s_flag);
        store_k = last_k && threadIdx.y == 0 && col_in_warp == 0;
        store_g = last_g && threadIdx.y == 0 && col_in_warp == 0 && lane_in_col == 0;
    } else {
        const bool first = blockIdx.z == 0 && threadIdx.y == 0 && col_in_warp == 0;
        store_k = first && h < p.H_k;
        store_g = first && lane_in_col == 0;
    }

    for (int t = 0; t < p.n_tokens; t++) {
        const float * q_t = p.q + seq*p.sq3 + t*p.sq2 + kh*p.sq1;
        const float * k_t = p.k + seq*p.sq3 + t*p.sq2 + kh*p.sq1;
        const float * v_t = p.v + seq*p.sv3 + t*p.sv2 + h*p.sv1;

        const int64_t gb = seq*p.sb3 + t*p.sb2 + h*p.sb1;

        float beta_val = p.beta[gb];
        float g_log    = p.alpha[gb];

        float k_reg[RPL];
        float q_reg[RPL];
#pragma unroll
        for (int r = 0; r < RPL; r++) {
            const int i = r*LPC + lane_in_col;
            k_reg[r] = k_t[i];
            q_reg[r] = q_t[i];
        }

        // each step rounds as the op it stands for
        const float scale_k = dec8_rms_scale(((const float4 *) k_t)[lane], p.eps);
        const float scale_q = dec8_rms_scale(((const float4 *) q_t)[lane], p.eps);
#pragma unroll
        for (int r = 0; r < RPL; r++) {
            k_reg[r]  = scale_k * k_reg[r];
            k_reg[r] *= p.qk_scale;
            q_reg[r]  = scale_q * q_reg[r];
            q_reg[r] *= p.qk_scale;
        }

        beta_val = 1.0f / (1.0f + expf(-beta_val));

        const float alpha = g_log + p.dt[h];
        g_log = ((alpha > 20.0f) ? alpha : log1pf(expf(alpha))) * p.a[h];

        // keep the inputs of this token pending, from the registers
        if (store_k) {
            float * dk = p.st[0] + seq*p.st3[0] + t*p.st2[0] + kh*S;
#pragma unroll
            for (int r = 0; r < RPL; r++) {
                dk[r*LPC + lane_in_col] = k_reg[r];
            }
        }
        if (lane_in_col == 0) {
            p.st[1][seq*p.st3[1] + t*p.st2[1] + h*S + col] = v_t[col];
        }
        if (store_g) {
            p.st[2][seq*p.st3[2] + t*p.st2[2] + h] = g_log;
            p.st[3][seq*p.st3[3] + t*p.st2[3] + h] = beta_val;
        }

        const float g_val = expf(g_log);

        float kv_shard = 0.0f;
#pragma unroll
        for (int r = 0; r < RPL; r++) {
            kv_shard += s_shard[r] * k_reg[r];
        }
        const float kv_col = warp_reduce_sum<LPC>(kv_shard);

        const float delta_col = (v_t[col] - g_val * kv_col) * beta_val;

        float attn_partial = 0.0f;
#pragma unroll
        for (int r = 0; r < RPL; r++) {
            s_shard[r]    = g_val * s_shard[r] + k_reg[r] * delta_col;
            attn_partial += s_shard[r] * q_reg[r];
        }
        const float attn_col = warp_reduce_sum<LPC, true>(attn_partial);

        if (lane_in_col == 0) {
            p.attn[(((int64_t) seq*p.n_tokens + t)*p.H + h)*S + col] = attn_col * p.scale;
        }
    }

    if (!p.keep) {
#pragma unroll
        for (int r = 0; r < RPL; r++) {
            s_out[r*LPC + lane_in_col] = s_shard[r];
        }
    }

    // the gated norm needs the whole row of a head: the last of its NZ CTAs reads what the others wrote
    if (!dec8_arrive_last(cnt + CNT_NORM + seq*p.H + h, NZ, &s_flag)) {
        return;
    }

    const float4 w4 = ((const float4 *) p.w)[lane];
    for (int t = threadIdx.y; t < p.n_tokens; t += NW) {
        const int64_t row = ((int64_t) seq*p.n_tokens + t)*p.H + h;

        const float4 x  = ((const float4 *) (p.attn + row*S))[lane];
        const float  sc = dec8_rms_scale(x, p.eps_norm);

        float4 r = make_float4(sc*x.x, sc*x.y, sc*x.z, sc*x.w);
        r.x *= w4.x;
        r.y *= w4.y;
        r.z *= w4.z;
        r.w *= w4.w;

        // sigmoid(z) * r, as the unary op and the multiply after it
        const float * z = p.z + seq*p.sz3 + t*p.sz2 + h*p.sz1 + 4*lane;
        float4 o;
        o.x = (1.0f / (1.0f + expf(-z[0]))) * r.x;
        o.y = (1.0f / (1.0f + expf(-z[1]))) * r.y;
        o.z = (1.0f / (1.0f + expf(-z[2]))) * r.z;
        o.w = (1.0f / (1.0f + expf(-z[3]))) * r.w;
        ((float4 *) (p.out + row*S))[lane] = o;
    }
}

} // namespace

bool ggml_cuda_gdn_dec8_launch(ggml_backend_cuda_context & ctx, const ggml_cuda_gdn_dec8_args & args, const int n_seqs, const bool in_place) {
    if (ggml_cuda_info().devices[ctx.device].warp_size != 32 || args.n_tokens < 1 ||
            args.n_tokens > GGML_CUDA_GDN_DEC8_MAX_TOKENS || (int64_t) n_seqs*args.H > CNT_HEADS) {
        return false;
    }
    unsigned int * cnt = gdn_dec8_counters(ctx.device, ctx.stream());
    if (cnt == nullptr) {
        return false;
    }

    const dim3 grid(args.H, n_seqs, NZ);
    const dim3 block(32, NW, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid, block, 0, ctx.stream());
    if (in_place) {
        ggml_cuda_kernel_launch(gdn_dec8_kernel<true>, launch_params, args, cnt);
    } else {
        ggml_cuda_kernel_launch(gdn_dec8_kernel<false>, launch_params, args, cnt);
    }
    return true;
}

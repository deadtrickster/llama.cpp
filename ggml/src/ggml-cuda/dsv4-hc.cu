#include "common-context.cuh"
#include "common-launch.cuh"
#include "moe-f16.cuh"
#include "convert.cuh"
#include "dsv4-hc.cuh"
#include "ctx-state.cuh"
#include "common-reduce.cuh"
#include "common-math.cuh"
#include "hip-aql-chain.cuh"
#include "dense-f16.cuh"
#include "fusion.cuh"
#include "mmvq.cuh"
#include "hc-wide.cuh"
#include "skinny.cuh"


static constexpr int DSV4_HC = 4;


static __device__ void dsv4_hc_comb_norm_cols(float * comb, float eps) {
    for (int idst = 0; idst < DSV4_HC; ++idst) {
        float sum = eps;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __device__ void dsv4_hc_comb_norm_rows(float * comb, float eps) {
    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float sum = eps;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __global__ void dsv4_hc_comb_f32(
        const float * mixes,
        const float * scale,
        const float * base,
        float * dst,
        int64_t n_tokens,
        int64_t sm0,
        int64_t sm1,
        int64_t ss0,
        int64_t sb0,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float eps,
        int32_t n_iter) {
    constexpr int comb_offset = 2*DSV4_HC;

    ggml_cuda_pdl_lc();
    const int64_t it = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (it >= n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const float scale_comb = scale[2*ss0];
    float comb[DSV4_HC*DSV4_HC];

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float max = -INFINITY;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = mixes[(comb_offset + idx)*sm0 + it*sm1] * scale_comb + base[(comb_offset + idx)*sb0];
            comb[idx] = v;
            max = fmaxf(max, v);
        }

        float sum = 0.0f;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = expf(comb[idx] - max);
            comb[idx] = v;
            sum += v;
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            comb[idx] = comb[idx] * inv_sum + eps;
        }
    }

    dsv4_hc_comb_norm_cols(comb, eps);
    for (int32_t i = 1; i < n_iter; ++i) {
        dsv4_hc_comb_norm_rows(comb, eps);
        dsv4_hc_comb_norm_cols(comb, eps);
    }

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            dst[idst*sd0 + isrc*sd1 + it*sd2] = comb[idx];
        }
    }
}

// affine: weights = w_scale_out*sigmoid(weights*w_scale_in + w_base) + w_bias_out, the fused MUL -> ADD -> SIGMOID -> SCALE chain
// exact: the sum rounds each product and each add, as the unfused MUL/ADD chain does (no FMA contraction)
template <bool gated, bool affine, typename T, bool exact = false>
static __device__ __forceinline__ void dsv4_hc_pre_body(
        const T * x,
        const T * weights,
        T * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sx2,
        int64_t sw0,
        int64_t sw1,
        int64_t sw2,
        int64_t sd0,
        int64_t sd1,
        float   scale,
        const float * w_scale_in,
        const float * w_base,
        float w_scale_out,
        float w_bias_out,
        block_q8_1 * y) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0 = ir % n_embd;
    const int64_t it = ir / n_embd;

    float sum = 0.0f;
    for (int64_t ih = 0; ih < hc; ++ih) {
        const float xv = ggml_cuda_cast<float>(x[i0*sx0 + ih*sx1 + it*sx2]);
        float wv;
        if constexpr (gated) {
            wv = 1.0f / (1.0f + expf(-ggml_cuda_cast<float>(weights[i0*sw0 + ih*sw1 + it*sw2])));
        } else if constexpr (affine) {
            const float v = ggml_cuda_cast<float>(weights[ih*sw0 + it*sw1]) * w_scale_in[0] + w_base[ih];
            wv = w_scale_out / (1.0f + expf(-v)) + w_bias_out;
        } else {
            wv = ggml_cuda_cast<float>(weights[ih*sw0 + it*sw1]);
        }
        if constexpr (exact) {
            sum = __fadd_rn(sum, __fmul_rn(xv, wv));
        } else {
            sum += xv * wv;
        }
    }

    const float v = scale * sum;
    dst[i0*sd0 + it*sd1] = ggml_cuda_cast<T>(v);

    // [TAG_Q8_1_HC] the activation quantised for the mat-vecs that read this row, as quantize_q8_1 does it: one
    // warp per 32-element block (QK8_1), which this layout already holds - a warp writes 32 consecutive i0 of one
    // token. amax is a max, so the reduction order does not matter and the rows are bit-identical to the standalone
    // quantise kernel; the caller checks sd0 == 1 && sd1 == n_embd and n_embd % QK8_1 == 0 before passing y.
    if constexpr (std::is_same_v<T, float>) {
        if (y != nullptr) {
            const float xi = v;
            const float amax = warp_reduce_max<QK8_1>(fabsf(xi));
            const float  d    = amax / 127.0f;
            const int8_t q    = amax == 0.0f ? 0 : roundf(xi / d);
            const int    isum = warp_reduce_sum<QK8_1, true>((int) q);
            const int64_t ib  = (it*GGML_PAD(n_embd, MATRIX_ROW_PADDING) + i0) / QK8_1;
            const int64_t iq  = i0 % QK8_1;
            y[ib].qs[iq] = q;
            if (iq == 0) {
                y[ib].ds = make_half2(d, d*(float) isum);
            }
        }
    }
}

template <bool gated, bool affine, typename T, bool exact = false>
static __global__ void dsv4_hc_pre(
        const T * x,
        const T * weights,
        T * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sx2,
        int64_t sw0,
        int64_t sw1,
        int64_t sw2,
        int64_t sd0,
        int64_t sd1,
        float   scale,
        const float * w_scale_in,
        const float * w_base,
        float w_scale_out,
        float w_bias_out,
        block_q8_1 * y,
        const ggml_aql_chain_rec aql_rec = ggml_aql_chain_rec{}) {
    ggml_aql_chain_wait(aql_rec);
    dsv4_hc_pre_body<gated, affine, T, exact>(x, weights, dst, n_embd, hc, n_tokens, sx0, sx1, sx2, sw0, sw1, sw2,
                                              sd0, sd1, scale, w_scale_in, w_base, w_scale_out, w_bias_out, y);
    ggml_aql_chain_done(aql_rec);
}

// gated: post = gate_scale_out*sigmoid(gate_scale_in*post), the fused SCALE -> SIGMOID -> SCALE chain of qwen4exp
template <bool has_comb, bool gated, typename T>
static __device__ __forceinline__ void dsv4_hc_post_body(
        const T * x,
        const T * residual,
        const T * post,
        const T * comb,
        T * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sr0,
        int64_t sr1,
        int64_t sr2,
        int64_t sp0,
        int64_t sp1,
        int64_t sc0,
        int64_t sc1,
        int64_t sc2,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float gate_scale_in,
        float gate_scale_out) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * hc * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0   = ir % n_embd;
    const int64_t idst = (ir / n_embd) % hc;
    const int64_t it   = ir / (n_embd * hc);

    float p = ggml_cuda_cast<float>(post[idst*sp0 + it*sp1]);
    if constexpr (gated) {
        p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
    }

    float sum = ggml_cuda_cast<float>(x[i0*sx0 + it*sx1]) * p;
    if constexpr (has_comb) {
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            sum += ggml_cuda_cast<float>(residual[i0*sr0 + isrc*sr1 + it*sr2]) * ggml_cuda_cast<float>(comb[idst*sc0 + isrc*sc1 + it*sc2]);
        }
    } else {
        sum += ggml_cuda_cast<float>(residual[i0*sr0 + idst*sr1 + it*sr2]);
    }

    dst[i0*sd0 + idst*sd1 + it*sd2] = ggml_cuda_cast<T>(sum);
}

template <bool has_comb, bool gated, typename T>
static __global__ void dsv4_hc_post(
        const T * x,
        const T * residual,
        const T * post,
        const T * comb,
        T * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sr0,
        int64_t sr1,
        int64_t sr2,
        int64_t sp0,
        int64_t sp1,
        int64_t sc0,
        int64_t sc1,
        int64_t sc2,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float gate_scale_in,
        float gate_scale_out,
        const ggml_aql_chain_rec aql_rec = ggml_aql_chain_rec{}) {
    ggml_aql_chain_wait(aql_rec);
    dsv4_hc_post_body<has_comb, gated, T>(x, residual, post, comb, dst, n_embd, hc, n_tokens, sx0, sx1, sr0, sr1, sr2,
                                          sp0, sp1, sc0, sc1, sc2, sd0, sd1, sd2, gate_scale_in, gate_scale_out);
    ggml_aql_chain_done(aql_rec);
}

// GGML_HIP_HC_VEC (default off): float4 paths for contiguous F32 HC_PRE (gated) and HC_POST (no comb),
// a 2D grid instead of 64-bit div/mod per element. Same per-element math and summation order.
static bool dsv4_hc_vec_on() {
    static const bool on = [] {
        const char * e = getenv("GGML_HIP_HC_VEC");
        return e != nullptr && atoi(e) != 0;
    }();
    return on;
}

// one thread per 4 embedding columns of one token, all hc streams
static __global__ void dsv4_hc_pre_gated_vec(
        const float * __restrict__ x, const float * __restrict__ weights, float * __restrict__ dst,
        int n_embd4, int hc, int64_t sx1, int64_t sx2, int64_t sw1, int64_t sw2, int64_t sd1, float scale) {
    const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t it = blockIdx.y;
    if (i4 >= n_embd4) {
        return;
    }
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int ih = 0; ih < hc; ++ih) {
        const float4 xv = ((const float4 *) (x + ih*sx1 + it*sx2))[i4];
        const float4 g  = ((const float4 *) (weights + ih*sw1 + it*sw2))[i4];
        sum.x += xv.x * (1.0f / (1.0f + expf(-g.x)));
        sum.y += xv.y * (1.0f / (1.0f + expf(-g.y)));
        sum.z += xv.z * (1.0f / (1.0f + expf(-g.z)));
        sum.w += xv.w * (1.0f / (1.0f + expf(-g.w)));
    }
    ((float4 *) (dst + it*sd1))[i4] = make_float4(scale*sum.x, scale*sum.y, scale*sum.z, scale*sum.w);
}

template <bool gated>
static __global__ void dsv4_hc_post_vec(
        const float * __restrict__ x, const float * __restrict__ residual, const float * __restrict__ post,
        float * __restrict__ dst, int n_embd4, int hc, int64_t sx1, int64_t sr1, int64_t sr2,
        int64_t sp0, int64_t sp1, int64_t sd1, int64_t sd2, float gate_scale_in, float gate_scale_out) {
    const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t it = blockIdx.y;
    if (i4 >= n_embd4) {
        return;
    }
    const float4 xv = ((const float4 *) (x + it*sx1))[i4];
    for (int idst = 0; idst < hc; ++idst) {
        float p = post[idst*sp0 + it*sp1];
        if constexpr (gated) {
            p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
        }
        const float4 r = ((const float4 *) (residual + idst*sr1 + it*sr2))[i4];
        float4 o;
        o.x = xv.x * p + r.x;
        o.y = xv.y * p + r.y;
        o.z = xv.z * p + r.z;
        o.w = xv.w * p + r.w;
        ((float4 *) (dst + idst*sd1 + it*sd2))[i4] = o;
    }
}

static bool dsv4_hc_aligned16(const void * p, std::initializer_list<int64_t> strides_f32) {
    if (((uintptr_t) p) % 16 != 0) {
        return false;
    }
    for (int64_t s : strides_f32) {
        if (s % 4 != 0) {
            return false;
        }
    }
    return true;
}

// fused dst = scale_out*sigmoid(x*scale_in + base) + bias_out
static __global__ void dsv4_hc_weights_f32(
        const float * x,
        const float * scale_in,
        const float * base,
        float * dst,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx1,
        int64_t sd1,
        float scale_out,
        float bias_out) {
    ggml_cuda_pdl_lc();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= hc * n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t ih = i % hc;
    const int64_t it = i / hc;

    const float v = x[ih + it*sx1] * scale_in[0] + base[ih];
    dst[ih + it*sd1] = scale_out / (1.0f + expf(-v)) + bias_out;
}

void ggml_cuda_op_dsv4_hc_weights(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * scale_in,
        const ggml_tensor * base, ggml_tensor * dst) {
    const int64_t hc       = x->ne[0];
    const int64_t n_tokens = x->ne[1];

    const int block_size = 256;
    const int64_t nr = hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_weights_f32, launch_params,
            (const float *) x->data, (const float *) scale_in->data, (const float *) base->data, (float *) dst->data,
            hc, n_tokens,
            (int64_t) (x->nb[1] / sizeof(float)), (int64_t) (dst->nb[1] / sizeof(float)),
            ggml_get_op_params_f32(dst, 0), ggml_get_op_params_f32(dst, 1));
}

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mixes = dst->src[0];
    const ggml_tensor * scale = dst->src[1];
    const ggml_tensor * base  = dst->src[2];

    GGML_ASSERT(mixes->type == GGML_TYPE_F32);
    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(base->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    constexpr int64_t hc_mix_dim = (2 + DSV4_HC)*DSV4_HC;

    GGML_ASSERT(mixes->ne[0] == hc_mix_dim);
    GGML_ASSERT(dst->ne[0] == DSV4_HC);
    GGML_ASSERT(dst->ne[1] == DSV4_HC);
    GGML_ASSERT(dst->ne[2] == mixes->ne[1]);
    GGML_ASSERT(scale->ne[0] >= 3);
    GGML_ASSERT(base->ne[0] == hc_mix_dim);

    GGML_TENSOR_LOCALS(size_t, nbm, mixes, nb);
    GGML_TENSOR_LOCALS(size_t, nbs, scale, nb);
    GGML_TENSOR_LOCALS(size_t, nbb, base,  nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,   nb);

    const int64_t n_tokens = mixes->ne[1];
    const float eps = ggml_get_op_params_f32(dst, 0);
    const int32_t n_iter = ggml_get_op_params_i32(dst, 1);

    const int block_size = 256;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((n_tokens + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_comb_f32, launch_params,
            (const float *) mixes->data, (const float *) scale->data, (const float *) base->data, (float *) dst->data,
            n_tokens,
            nbm0 / sizeof(float), nbm1 / sizeof(float),
            nbs0 / sizeof(float),
            nbb0 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            eps, n_iter);
}

template <typename T>
static void dsv4_hc_pre_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * weights_scale) {
    const ggml_tensor * x = dst->src[0];

    // when fused, read the raw weights from before the MUL -> ADD -> SIGMOID -> SCALE chain
    const bool          affine  = weights_scale != nullptr;
    const ggml_tensor * add     = affine ? weights_scale->src[0]->src[0] : nullptr;
    const ggml_tensor * mul     = affine ? add->src[0] : nullptr;
    const ggml_tensor * weights = affine ? mul->src[0] : dst->src[1];

    GGML_ASSERT(x->type == dst->type);
    GGML_ASSERT(weights->type == dst->type);

    GGML_TENSOR_LOCALS(size_t, nbx, x,       nb);
    GGML_TENSOR_LOCALS(size_t, nbw, weights, nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,     nb);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool  gated = ggml_get_op_params_i32(dst, 1) != 0;

    const int block_size = 256;
    const int64_t nr = n_embd * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    GGML_ASSERT(!(gated && affine));

    if constexpr (std::is_same_v<T, float>) {
        if (dsv4_hc_vec_on() && gated && nbx0 == sizeof(float) && nbw0 == sizeof(float) && nbd0 == sizeof(float) &&
                n_embd % 4 == 0 && n_tokens <= 65535 &&
                dsv4_hc_aligned16(x->data, { (int64_t) (nbx1/4), (int64_t) (nbx2/4) }) &&
                dsv4_hc_aligned16(weights->data, { (int64_t) (nbw1/4), (int64_t) (nbw2/4) }) &&
                dsv4_hc_aligned16(dst->data, { (int64_t) (nbd1/4) })) {
            const int n_embd4 = (int) (n_embd / 4);
            const dim3 grid((n_embd4 + 127) / 128, (unsigned) n_tokens, 1);
            dsv4_hc_pre_gated_vec<<<grid, 128, 0, ctx.stream()>>>(
                    (const float *) x->data, (const float *) weights->data, (float *) dst->data,
                    n_embd4, (int) hc, nbx1/4, nbx2/4, nbw1/4, nbw2/4, nbd1/4, scale);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }

    // [TAG_Q8_1_HC] GGML_CUDA_FUSE_Q8_1_HC=0 turns this off; ON by default. The kernel also emits the q8_1 rows of
    // its output into an owned buffer (ctx.q8_1_owned, one per producing tensor, the address stable so a captured
    // graph replays it), and the mat-vecs that read this row skip quantize_q8_1. Exact: the blocks are byte-identical
    // to quantize_q8_1 (GGML_CUDA_FUSE_Q8_1_HC_CHECK diffs them), greedy identical, KL 0 at 2k and 32k. Removes 126
    // quantize_q8_1 kernels a step at 1 stream.
    static const bool fuse_q8_1 = [] {
        const char * e = getenv("GGML_CUDA_FUSE_Q8_1_HC");
        return e == nullptr || atoi(e) != 0;
    }();
    block_q8_1 * y = nullptr;
    if constexpr (std::is_same_v<T, float>) {
        // nbd0/nbd1 are dst->nb[0]/nb[1] in bytes: contiguous rows are sizeof(T) and n_embd*sizeof(T)
        if (fuse_q8_1 && nbd0 == sizeof(T) && nbd1 == (size_t) n_embd*sizeof(T) && n_embd % QK8_1 == 0 && n_tokens > 0) {
            const size_t nbytes = (size_t) n_tokens * (size_t) (GGML_PAD(n_embd, MATRIX_ROW_PADDING) / QK8_1) * sizeof(block_q8_1);
            ctx.q8_1_owned_put(dst, dst->data, n_embd, n_tokens, ctx.curr_stream_no, nbytes);
            y = (block_q8_1 *) ctx.q8_1_owned_get(dst, dst->data, n_embd, n_tokens, ctx.curr_stream_no);
        }
    }

    // GGML_CUDA_HC_PRE_EXACT=1: the ungated sum rounds as the unfused MUL/ADD chain, so fusing changes no bit
    static const bool exact = getenv("GGML_CUDA_HC_PRE_EXACT") != nullptr && atoi(getenv("GGML_CUDA_HC_PRE_EXACT")) != 0;
    auto kernel = gated ? dsv4_hc_pre<true, false, T> :
        (affine ? (exact ? dsv4_hc_pre<false, true, T, true> : dsv4_hc_pre<false, true, T>) :
                  (exact ? dsv4_hc_pre<false, false, T, true> : dsv4_hc_pre<false, false, T>));
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const T *) x->data, (const T *) weights->data, (T *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(T), nbx1 / sizeof(T), nbx2 / sizeof(T),
            nbw0 / sizeof(T), nbw1 / sizeof(T), nbw2 / sizeof(T),
            nbd0 / sizeof(T), nbd1 / sizeof(T),
            scale,
            affine ? (const float *) mul->src[1]->data : nullptr, affine ? (const float *) add->src[1]->data : nullptr,
            affine ? ggml_get_op_params_f32(weights_scale, 0) : 1.0f, affine ? ggml_get_op_params_f32(weights_scale, 1) : 0.0f,
            y);
}

void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * weights_scale) {
    if (ggml_cuda_hc_xn_find(ctx, dst->src[0]->data) != nullptr) {
        GGML_ABORT("HC_XN_SKIP: HC_PRE reads an xn the fused norm did not write (the upmix declined)");
    }
    // the fused weights chain is F32 only
    GGML_ASSERT(weights_scale == nullptr || dst->type == GGML_TYPE_F32);
    switch (dst->type) {
        case GGML_TYPE_F32:
            dsv4_hc_pre_cuda<float>(ctx, dst, weights_scale);
            break;
        case GGML_TYPE_BF16:
            dsv4_hc_pre_cuda<nv_bfloat16>(ctx, dst, nullptr);
            break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(dst->type));
    }
}

template <typename T>
static void dsv4_hc_post_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * comb     = dst->src[3];

    // when fused, read the raw post weights from before the [SCALE ->] SIGMOID -> SCALE chain
    const bool          gated = gate_scale_out != nullptr;
    const ggml_tensor * post  = gated
        ? (gate_scale_in != nullptr ? gate_scale_in->src[0] : gate_scale_out->src[0]->src[0])
        : dst->src[2];

    const float gate_in  = (gated && gate_scale_in != nullptr) ? ggml_get_op_params_f32(gate_scale_in,  0) : 1.0f;
    const float gate_out = gated ? ggml_get_op_params_f32(gate_scale_out, 0) : 1.0f;

    GGML_ASSERT(x->type == dst->type);
    GGML_ASSERT(residual->type == dst->type);
    GGML_ASSERT(post->type == dst->type);
    GGML_ASSERT(comb == nullptr || comb->type == dst->type);

    GGML_TENSOR_LOCALS(size_t, nbx, x,        nb);
    GGML_TENSOR_LOCALS(size_t, nbr, residual, nb);
    GGML_TENSOR_LOCALS(size_t, nbp, post,     nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,      nb);

    const size_t nbc0 = comb ? comb->nb[0] : 0;
    const size_t nbc1 = comb ? comb->nb[1] : 0;
    const size_t nbc2 = comb ? comb->nb[2] : 0;

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    const int block_size = 256;
    const int64_t nr = n_embd * hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    if constexpr (std::is_same_v<T, float>) {
        if (dsv4_hc_vec_on() && comb == nullptr && nbx0 == sizeof(float) && nbr0 == sizeof(float) &&
                nbd0 == sizeof(float) && n_embd % 4 == 0 && n_tokens <= 65535 &&
                dsv4_hc_aligned16(x->data, { (int64_t) (nbx1/4) }) &&
                dsv4_hc_aligned16(residual->data, { (int64_t) (nbr1/4), (int64_t) (nbr2/4) }) &&
                dsv4_hc_aligned16(dst->data, { (int64_t) (nbd1/4), (int64_t) (nbd2/4) })) {
            const int n_embd4 = (int) (n_embd / 4);
            const dim3 grid((n_embd4 + 127) / 128, (unsigned) n_tokens, 1);
            auto k = gated ? dsv4_hc_post_vec<true> : dsv4_hc_post_vec<false>;
            k<<<grid, 128, 0, ctx.stream()>>>(
                    (const float *) x->data, (const float *) residual->data, (const float *) post->data,
                    (float *) dst->data, n_embd4, (int) hc, nbx1/4, nbr1/4, nbr2/4, nbp0/4, nbp1/4, nbd1/4, nbd2/4,
                    gate_in, gate_out);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }

    auto kernel = comb ? (gated ? dsv4_hc_post<true,  true, T> : dsv4_hc_post<true,  false, T>)
                       : (gated ? dsv4_hc_post<false, true, T> : dsv4_hc_post<false, false, T>);
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const T *) x->data, (const T *) residual->data,
            (const T *) post->data, comb ? (const T *) comb->data : nullptr, (T *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(T), nbx1 / sizeof(T),
            nbr0 / sizeof(T), nbr1 / sizeof(T), nbr2 / sizeof(T),
            nbp0 / sizeof(T), nbp1 / sizeof(T),
            nbc0 / sizeof(T), nbc1 / sizeof(T), nbc2 / sizeof(T),
            nbd0 / sizeof(T), nbd1 / sizeof(T), nbd2 / sizeof(T),
            gate_in, gate_out);
}

void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    if (dst->src[1]->data != nullptr && dst->src[1]->data == ggml_cuda_hc_res16_get(ctx)) {
        GGML_ABORT("[hc-res] %s reads %s at %p, a BF16 residual, as F32", dst->name, dst->src[1]->name, dst->src[1]->data);
    }
    switch (dst->type) {
        case GGML_TYPE_F32:
            dsv4_hc_post_cuda<float>(ctx, dst, gate_scale_in, gate_scale_out);
            break;
        case GGML_TYPE_BF16:
            dsv4_hc_post_cuda<nv_bfloat16>(ctx, dst, gate_scale_in, gate_scale_out);
            break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(dst->type));
    }
}

// GGML_HIP_HC_NORM_INJECT: [HC_POST ->] grouped RMS_NORM -> MUL -> inject MUL_MAT -> SCALE for one token
// per block. The norm reduces exactly like rms_norm_f32<1024, vpt 1>, so the residual and xn are
// bit-identical; only the inject dot sums in another order.
// MOE (GGML_HIP_MOE_SUM_IN_POST): the block output x is not read; it is the router-weighted sum of the token's 10 f16
// expert rows mh plus shx * sig, in the products and order of moe_f16_reduce_h<10, true>
// PF (GGML_HIP_HC_NI_PREFETCH): the four streams' residual rows and post weights are loaded before the first
// reduction, so a block has them all in flight; the values and every sum are the same as without
// RES ([hc-res], GGML_HIP_HC_RES_DEFER / _BF16): HC_RES_DEFER first applies the attention-side combine the residual
// stands for (block output ra.xa, post weights ra.pa), in the same products as the kernel that would have written it;
// HC_RES_IN16 / HC_RES_OUT16 read / write the residual as BF16 at the F32 element offsets. res_out null: not written.
enum { HC_RES_DEFER = 1, HC_RES_IN16 = 2, HC_RES_OUT16 = 4 };
struct hc_res_args {
    const float * xa     = nullptr;
    int64_t       sxa1   = 0;
    const float * pa     = nullptr;
    int64_t       spa0   = 0;
    int64_t       spa1   = 0;
    float         gout_a = 1.0f;
};

// BF16 bits of x, rounded to nearest even (Gufo's Bf16Bits, MIT)
static __device__ __forceinline__ uint32_t hc_res_bf16_bits(float x) {
    const uint32_t u = __float_as_uint(x);
    return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
}

template <bool bf16>
static __device__ __forceinline__ float4 hc_res_load4(const float * base, int64_t off) {
    if constexpr (bf16) {
        const uint2 u = *(const uint2 *) ((const uint16_t *) base + off);
        return make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xFFFF0000u),
                           __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xFFFF0000u));
    } else {
        return *(const float4 *) (base + off);
    }
}

template <bool bf16>
static __device__ __forceinline__ void hc_res_store4(float * base, int64_t off, float4 v) {
    if constexpr (bf16) {
        *(uint2 *) ((uint16_t *) base + off) = make_uint2(hc_res_bf16_bits(v.x) | (hc_res_bf16_bits(v.y) << 16),
                                                          hc_res_bf16_bits(v.z) | (hc_res_bf16_bits(v.w) << 16));
    } else {
        *(float4 *) (base + off) = v;
    }
}

template <bool with_post, bool tiled, bool MOE = false, bool PF = false, int RES = 0>
static __global__ void __launch_bounds__(1024) dsv4_hc_norm_inject(
        const float * __restrict__ x, const float * __restrict__ residual, const float * __restrict__ post,
        float * res_out, const float * __restrict__ w_norm, const float * __restrict__ w_inj,
        float * __restrict__ xn, float * __restrict__ inj, half * __restrict__ xh, int64_t ldh, float * __restrict__ rs,
        half * __restrict__ x16, const half * __restrict__ mh, const float * __restrict__ mw,
        const float * __restrict__ mshx, int64_t mshx_s1, const float * __restrict__ msig,
        int n_embd, int64_t sx1, int64_t sr1, int64_t sr2, int64_t sp0, int64_t sp1, int64_t so1, int64_t so2,
        int64_t sn1, int64_t sn2, int64_t si1, float eps, float gate_in, float gate_out, float inj_scale,
        hc_res_args ra) {
    static_assert(RES == 0 || (with_post && !MOE && !PF), "hc-res: the deferred and BF16 residual forms take a plain post");
    constexpr bool DEFER = (RES & HC_RES_DEFER) != 0;
    constexpr bool IN16  = (RES & HC_RES_IN16) != 0;
    constexpr bool OUT16 = (RES & HC_RES_OUT16) != 0;
    constexpr int HC = DSV4_HC;
    __shared__ float s_sum[32];
    const int     tid    = threadIdx.x;
    const int64_t it     = blockIdx.x;
    const int     n4     = n_embd / 4;
    const bool    active = tid < n4;

    float4 xv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if constexpr (MOE) {
        if (active) {
            // four f16 of expert row e for this thread, widened to f32
            auto ld4 = [&](int e) {
                const half2 * p = reinterpret_cast<const half2 *>(mh + (it * 10 + e) * (int64_t) n_embd) + 2 * tid;
                const float2 a = __half22float2(p[0]);
                const float2 b = __half22float2(p[1]);
                return make_float4(a.x, a.y, b.x, b.y);
            };
            const float w0 = mw[it * 10];
            float4 v = ld4(0);
            xv = make_float4(v.x * w0, v.y * w0, v.z * w0, v.w * w0);
#pragma unroll
            for (int e = 1; e < 10; ++e) {
                const float we = mw[it * 10 + e];
                v = ld4(e);
                xv.x += v.x * we;
                xv.y += v.y * we;
                xv.z += v.z * we;
                xv.w += v.w * we;
            }
            const float4 sh = reinterpret_cast<const float4 *>(mshx + it * mshx_s1)[tid];
            const float  g  = msig[it];
            xv.x = __fadd_rn(xv.x, __fmul_rn(sh.x, g));
            xv.y = __fadd_rn(xv.y, __fmul_rn(sh.y, g));
            xv.z = __fadd_rn(xv.z, __fmul_rn(sh.z, g));
            xv.w = __fadd_rn(xv.w, __fmul_rn(sh.w, g));
        }
    } else if (with_post && active) {
        xv = ((const float4 *) (x + it*sx1))[tid];
    }
    [[maybe_unused]] float4 xa = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if constexpr (DEFER) {
        if (active) {
            xa = ((const float4 *) (ra.xa + it*ra.sxa1))[tid];
        }
    }

    [[maybe_unused]] float4 rpf[HC];
    [[maybe_unused]] float  ppf[HC];
    if constexpr (PF) {
        if (active) {
#pragma unroll
            for (int s = 0; s < HC; ++s) {
                rpf[s] = ((const float4 *) (residual + s*sr1 + it*sr2))[tid];
                if constexpr (with_post) {
                    ppf[s] = post[s*sp0 + it*sp1];
                }
            }
        }
    }

    float acc[HC] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
    for (int s = 0; s < HC; ++s) {
        float4 r = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (active) {
            if constexpr (PF) {
                r = rpf[s];
            } else {
                r = hc_res_load4<IN16>(residual, s*sr1 + it*sr2 + 4*tid);
            }
            if constexpr (DEFER) {
                // the attention-side combine, as the kernel that wrote its residual computes it
                float pa = ra.pa[s*ra.spa0 + it*ra.spa1];
                pa = ra.gout_a * (1.0f / (1.0f + expf(-(gate_in * pa))));
                r.x = xa.x * pa + r.x;
                r.y = xa.y * pa + r.y;
                r.z = xa.z * pa + r.z;
                r.w = xa.w * pa + r.w;
            }
            if constexpr (with_post) {
                float p;
                if constexpr (PF) {
                    p = ppf[s];
                } else {
                    p = post[s*sp0 + it*sp1];
                }
                p = gate_out * (1.0f / (1.0f + expf(-(gate_in * p))));
                r.x = xv.x * p + r.x;
                r.y = xv.y * p + r.y;
                r.z = xv.z * p + r.z;
                r.w = xv.w * p + r.w;
                if (res_out != nullptr) {
                    hc_res_store4<OUT16>(res_out, s*so1 + it*so2 + 4*tid, r);
                }
            }
        }
        float tmp = 0.0f;
        if (active) {
            tmp += r.x*r.x + r.y*r.y + r.z*r.z + r.w*r.w;
        }
        tmp = block_reduce<block_reduce_method::SUM, 1024>(tmp, s_sum);
        __syncthreads();
        const float scale = rsqrtf(tmp / n_embd + eps);
        if (rs != nullptr && tid == 0) {
            rs[it*HC + s] = scale;
        }
        if (active) {
            const float4 m = ((const float4 *) (w_norm + s*n_embd))[tid];
            float4 o = make_float4(scale*r.x, scale*r.y, scale*r.z, scale*r.w);
            o.x *= m.x;
            o.y *= m.y;
            o.z *= m.z;
            o.w *= m.w;
            if (rs == nullptr) {
                ((float4 *) (xn + s*sn1 + it*sn2))[tid] = o;
            }
            if (x16 != nullptr) {
                // GGML_HIP_HC_UPMIX_XN=1: xn as plain f16 rows for the upmix
                half2 * d16 = (half2 *) (x16 + it*(int64_t) (HC*n_embd) + (int64_t) s*n_embd + 4*tid);
                d16[0] = __halves2half2(__float2half(o.x), __float2half(o.y));
                d16[1] = __halves2half2(__float2half(o.z), __float2half(o.w));
            }
            if (xh != nullptr) {
                // the STRATA_DENSE_Q8ACT conversion of xn: per 32 values (8 lanes) d = amax/127, f16(d*round(x/d))
                float amax = fmaxf(fmaxf(fabsf(o.x), fabsf(o.y)), fmaxf(fabsf(o.z), fabsf(o.w)));
                amax = warp_reduce_max<8>(amax);
                const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
                if constexpr (tiled) {
                    // GGML_HIP_DENSE_W8A8: the same codes in Gufo's tiled Q8 layout (w8a8-gufo.cuh): tile (token/16,
                    // K block), two 256-byte halves of 16 tokens x 16 codes, then 16 F32 scales
                    const int64_t e    = (int64_t) s*n_embd + 4*tid;
                    const int64_t nblk = (int64_t) HC*n_embd/32;
                    int8_t * t = (int8_t *) xh + ((it/16)*nblk + e/32)*576;
                    const int pos = (int) (e % 32);
                    const uint32_t q = (uint32_t) (uint8_t) (int8_t) roundf(o.x * id) |
                                       ((uint32_t) (uint8_t) (int8_t) roundf(o.y * id) << 8) |
                                       ((uint32_t) (uint8_t) (int8_t) roundf(o.z * id) << 16) |
                                       ((uint32_t) (uint8_t) (int8_t) roundf(o.w * id) << 24);
                    *(uint32_t *) (t + (pos >> 4)*256 + (it % 16)*16 + (pos & 15)) = q;
                    if (pos == 0) {
                        *(float *) (t + 512 + (it % 16)*4) = d;
                    }
                } else {
                    half2 h01 = __halves2half2(__float2half(d * roundf(o.x * id)), __float2half(d * roundf(o.y * id)));
                    half2 h23 = __halves2half2(__float2half(d * roundf(o.z * id)), __float2half(d * roundf(o.w * id)));
                    half2 * dsth = (half2 *) (xh + it*ldh + (int64_t) s*n_embd + 4*tid);
                    dsth[0] = h01;
                    dsth[1] = h23;
                }
            }
#pragma unroll
            for (int j = 0; j < HC; ++j) {
                const float4 w = ((const float4 *) (w_inj + (int64_t) j*HC*n_embd + s*n_embd))[tid];
                acc[j] += o.x*w.x + o.y*w.y + o.z*w.z + o.w*w.w;
            }
        }
    }
#pragma unroll
    for (int j = 0; j < HC; ++j) {
        const float v = block_reduce<block_reduce_method::SUM, 1024>(acc[j], s_sum);
        __syncthreads();
        if (tid == 0) {
            inj[j + it*si1] = v * inj_scale;
        }
    }
}

static bool hc_ni_reject(int why) {
    static const bool dbg = getenv("GGML_HIP_HC_NORM_INJECT_DEBUG") != nullptr;
    static int counts[32] = {};
    if (dbg && why < 32 && counts[why]++ < 3) {
        GGML_LOG_INFO("hc_norm_inject: kernel rejects, reason %d\n", why);
    }
    return false;
}

namespace {
const char hc_res16_tag = 0;
struct hc_res16_state {
    const void * data;
};
const void * & hc_res16_slot(const ggml_backend_cuda_context & ctx) {
    return ggml_cuda_ctx_state<hc_res16_state>(ctx, &hc_res16_tag).data;
}
} // namespace

bool ggml_cuda_hc_res_defer_on() {
    static const bool on = [] {
        const char * e = getenv("GGML_HIP_HC_RES_DEFER");
        return e != nullptr && atoi(e) != 0;
    }();
    return on;
}

bool ggml_cuda_hc_res_bf16_on() {
    static const bool on = [] {
        const char * e = getenv("GGML_HIP_HC_RES_BF16");
        return ggml_cuda_hc_res_defer_on() && e != nullptr && atoi(e) != 0;
    }();
    return on;
}

const void * ggml_cuda_hc_res16_get(const ggml_backend_cuda_context & ctx) {
    return hc_res16_slot(ctx);
}

void ggml_cuda_hc_res16_reset(const ggml_backend_cuda_context & ctx) {
    hc_res16_slot(ctx) = nullptr;
}

// 0 when ggml_cuda_op_dsv4_hc_norm_inject can take the group, else the reject reason
static int hc_ni_check(const ggml_tensor * post_node, const ggml_tensor * gate_scale_out, const ggml_tensor * rms,
        const ggml_tensor * mul, const ggml_tensor * mm, const ggml_tensor * scale_node, const ggml_tensor * def_post,
        const ggml_tensor * def_gso) {
    const ggml_tensor * res    = def_post ? def_post->src[1] : post_node ? post_node->src[1] : rms->src[0];
    const ggml_tensor * x      = post_node ? post_node->src[0] : nullptr;
    const ggml_tensor * post   = post_node ? gate_scale_out->src[0]->src[0] : nullptr;
    const ggml_tensor * w_norm = mul->src[1];
    const ggml_tensor * w_inj  = mm->src[0];

    const int64_t n_embd = res->ne[0];
    const int64_t hc     = res->ne[1];
    const int64_t nt     = res->ne[2];
    if (hc != DSV4_HC || n_embd % 4 != 0 || n_embd / 4 <= 512 || n_embd / 4 > 1024 || res->ne[3] != 1) {
        return 1;
    }
    if (w_norm->ne[0] != n_embd || w_norm->ne[1] != hc || !ggml_is_contiguous(w_norm) ||
            w_inj->ne[0] != n_embd*hc || w_inj->ne[1] != hc || !ggml_is_contiguous(w_inj) ||
            mm->ne[0] != hc || mm->ne[1] != nt || scale_node->nb[0] != sizeof(float)) {
        return 2;
    }
    if (ggml_get_op_params_f32(scale_node, 1) != 0.0f) {
        return 3;
    }
    for (const ggml_tensor * t : { res, mul, (const ggml_tensor *) w_norm, w_inj, scale_node }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float) || ((uintptr_t) t->data) % 16 != 0) {
            return 4;
        }
    }
    if (res->nb[1] % 16 != 0 || res->nb[2] % 16 != 0 || mul->nb[1] % 16 != 0 || mul->nb[2] % 16 != 0 ||
            !ggml_are_same_shape(res, mul)) {
        return 5;
    }
    if (post_node) {
        if (post_node->src[3] != nullptr || x->type != GGML_TYPE_F32 || post->type != GGML_TYPE_F32 ||
                post_node->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) || x->nb[1] % 16 != 0 ||
                ((uintptr_t) x->data) % 16 != 0 || post_node->nb[1] % 16 != 0 || post_node->nb[2] % 16 != 0 ||
                ((uintptr_t) post_node->data) % 16 != 0 || !ggml_are_same_shape(post_node, res)) {
            return 6;
        }
    }
    if (def_post) {
        const ggml_tensor * xa = def_post->src[0];
        const ggml_tensor * pa = def_gso->src[0]->src[0];
        if (!post_node || post_node->src[1] != def_post || def_post->src[3] != nullptr || xa->type != GGML_TYPE_F32 ||
                pa->type != GGML_TYPE_F32 || xa->nb[0] != sizeof(float) || xa->nb[1] % 16 != 0 ||
                ((uintptr_t) xa->data) % 16 != 0 || !ggml_are_same_shape(xa, x) || !ggml_are_same_shape(pa, post) ||
                !ggml_are_same_shape(def_post, res)) {
            return 8;
        }
    }
    return 0;
}

bool ggml_cuda_dsv4_hc_norm_inject_ok(const ggml_tensor * post_node, const ggml_tensor * gate_scale_out,
        const ggml_tensor * rms, const ggml_tensor * mul, const ggml_tensor * mm, const ggml_tensor * scale_node,
        const ggml_tensor * def_post, const ggml_tensor * def_gate_scale_out) {
    return hc_ni_check(post_node, gate_scale_out, rms, mul, mm, scale_node, def_post, def_gate_scale_out) == 0;
}

template <int RES>
static auto hc_ni_res_kernel(bool tiled) {
    return tiled ? dsv4_hc_norm_inject<true, true, false, false, RES> : dsv4_hc_norm_inject<true, false, false, false, RES>;
}

bool ggml_cuda_op_dsv4_hc_norm_inject(ggml_backend_cuda_context & ctx, const ggml_tensor * post_node,
        const ggml_tensor * gate_scale_out, const ggml_tensor * rms, const ggml_tensor * mul, const ggml_tensor * mm,
        const ggml_tensor * scale_node, bool skip_xn, bool xn_alias, const ggml_cuda_hc_res_opts & ro) {
    const ggml_tensor * def_post = post_node ? ro.def_post : nullptr;
    if (const int why = hc_ni_check(post_node, gate_scale_out, rms, mul, mm, scale_node, def_post, ro.def_gate_scale_out)) {
        return hc_ni_reject(why);
    }
    // the residual the kernel reads: the deferred combine's when there is one
    const ggml_tensor * res    = def_post ? def_post->src[1] : post_node ? post_node->src[1] : rms->src[0];
    const ggml_tensor * x      = post_node ? post_node->src[0] : nullptr;
    const ggml_tensor * post   = post_node ? gate_scale_out->src[0]->src[0] : nullptr;
    const ggml_tensor * w_norm = mul->src[1];
    const ggml_tensor * w_inj  = mm->src[0];

    const int64_t n_embd = res->ne[0];
    const int64_t hc     = res->ne[1];
    const int64_t nt     = res->ne[2];

    // [hc-res] a residual a fused combine left as BF16 is read as BF16; only a post reads it
    const bool in16 = res->data == ggml_cuda_hc_res16_get(ctx);
    if (in16 && !post_node) {
        GGML_ABORT("[hc-res] the norm without a post reads %s at %p, a BF16 residual", res->name, res->data);
    }

    float gate_in = 1.0f, gate_out = 1.0f;
    if (post_node) {
        gate_out = ggml_get_op_params_f32(gate_scale_out, 0);
    }

    const float eps       = ggml_get_op_params_f32(rms, 0);
    const float inj_scale = ggml_get_op_params_f32(scale_node, 0);

    // the hc_down GEMM's f16 copy of xn, when STRATA_DENSE_Q8ACT will take that matmul
    int64_t ldh = 0;
    void * xh = ggml_cuda_dense_x_prepare(ctx, mul->data, nt, n_embd*hc, &ldh);
    if (xh != nullptr && (mul->nb[2] != (size_t) (n_embd*hc*sizeof(float)) || (n_embd % 32) != 0)) {
        xh = nullptr;
    }

    // xn_alias: xn shares memory with an input of the post, so the kernel may run only where xn stays unwritten
    if (xn_alias && !(skip_xn && xh != nullptr)) {
        if (xh != nullptr) {
            ggml_cuda_dense_x_release(ctx);
        }
        return hc_ni_reject(7);
    }

    // GGML_HIP_HC_XN_SKIP: xn stays unwritten, its readers recompute it from the residual and the rsqrt scales
    float * rs = nullptr;
    half *  x16 = nullptr;
    bool upmix_reads_r = false;
    if (skip_xn && xh != nullptr) {
        rs = ggml_cuda_hc_xn_rs(ctx, nt);
        ggml_cuda_hc_xn_skip sk;
        sk.xn     = mul->data;
        sk.R      = post_node ? (const float *) post_node->data : (const float *) res->data;
        sk.sr1    = post_node ? (int64_t) (post_node->nb[1]/4) : (int64_t) (res->nb[1]/4);
        sk.sr2    = post_node ? (int64_t) (post_node->nb[2]/4) : (int64_t) (res->nb[2]/4);
        sk.rs     = rs;
        sk.w      = (const float *) w_norm->data;
        sk.n_embd = n_embd;
        sk.nt     = nt;
        const int xnm = ggml_cuda_hc_upmix_xn_mode();
        if (xnm == 1) {
            x16    = (half *) ggml_cuda_hc_xn_f16(ctx, nt, n_embd*hc);
            sk.x16 = x16;
        } else if (xnm == 2 && ggml_cuda_dense_x_tiled(ctx)) {
            sk.q8t = xh;
        }
        // the plain upmix recomputes xn from the F32 residual this kernel writes
        upmix_reads_r = sk.x16 == nullptr && sk.q8t == nullptr;
        ggml_cuda_hc_xn_set(ctx, sk);
    } else {
        ggml_cuda_hc_xn_set(ctx, {});
    }

    // [hc-res] what is written of the residual: nothing when no node reads it, BF16 when only fused combines do
    const bool write_res = post_node && (!ro.res_unread || upmix_reads_r);
    const bool out16     = write_res && ro.res16 && !upmix_reads_r;
    const int  res_mode  = (def_post ? HC_RES_DEFER : 0) | (in16 ? HC_RES_IN16 : 0) | (out16 ? HC_RES_OUT16 : 0);

    const dim3 grid((unsigned) nt, 1, 1);
    const bool tiled = xh != nullptr && ggml_cuda_dense_x_tiled(ctx);
    // GGML_HIP_MOE_SUM_IN_POST: the block output is the deferred MoE sum
    const ggml_cuda_moe_sum_pending * pd = ggml_cuda_moe_sum_pending_get(ctx);
    const bool moe = res_mode == 0 && post_node && pd != nullptr && pd->key == x->data && pd->nt == nt &&
                     pd->M == n_embd && x->nb[1] == (size_t) n_embd * sizeof(float);
    ggml_cuda_moe_sum_pending mp;
    if (moe) {
        mp = *pd;
        ggml_cuda_moe_sum_pending_clear(ctx);
    } else if (pd != nullptr && post_node && pd->key == x->data) {
        ggml_cuda_moe_sum_materialize(ctx);
    }
    static const bool pf = [] {
        const char * e = getenv("GGML_HIP_HC_NI_PREFETCH");
        return e != nullptr && atoi(e) != 0;
    }();
    auto k = moe ? (tiled ? dsv4_hc_norm_inject<true, true, true> : dsv4_hc_norm_inject<true, false, true>)
           : pf ? (post_node ? (tiled ? dsv4_hc_norm_inject<true, true, false, true> : dsv4_hc_norm_inject<true, false, false, true>)
                             : (tiled ? dsv4_hc_norm_inject<false, true, false, true> : dsv4_hc_norm_inject<false, false, false, true>))
           : post_node ? (tiled ? dsv4_hc_norm_inject<true, true> : dsv4_hc_norm_inject<true, false>)
                       : (tiled ? dsv4_hc_norm_inject<false, true> : dsv4_hc_norm_inject<false, false>);
    switch (res_mode) {
        case 0: break;
        case HC_RES_IN16:                                 k = hc_ni_res_kernel<HC_RES_IN16>(tiled); break;
        case HC_RES_DEFER:                                k = hc_ni_res_kernel<HC_RES_DEFER>(tiled); break;
        case HC_RES_DEFER | HC_RES_IN16:                  k = hc_ni_res_kernel<HC_RES_DEFER | HC_RES_IN16>(tiled); break;
        case HC_RES_DEFER | HC_RES_OUT16:                 k = hc_ni_res_kernel<HC_RES_DEFER | HC_RES_OUT16>(tiled); break;
        case HC_RES_DEFER | HC_RES_IN16 | HC_RES_OUT16:   k = hc_ni_res_kernel<HC_RES_DEFER | HC_RES_IN16 | HC_RES_OUT16>(tiled); break;
        default: GGML_ABORT("[hc-res] residual mode %d has no kernel", res_mode);
    }
    hc_res_args ra;
    if (def_post) {
        const ggml_tensor * xa  = def_post->src[0];
        const ggml_tensor * pa  = ro.def_gate_scale_out->src[0]->src[0];
        ra.xa     = (const float *) xa->data;
        ra.sxa1   = (int64_t) (xa->nb[1]/4);
        ra.pa     = (const float *) pa->data;
        ra.spa0   = (int64_t) (pa->nb[0]/4);
        ra.spa1   = (int64_t) (pa->nb[1]/4);
        ra.gout_a = ggml_get_op_params_f32(ro.def_gate_scale_out, 0);
    }
    k<<<grid, 1024, 0, ctx.stream()>>>(
            x ? (const float *) x->data : nullptr, (const float *) res->data, post ? (const float *) post->data : nullptr,
            write_res ? (float *) post_node->data : nullptr, (const float *) w_norm->data, (const float *) w_inj->data,
            (float *) mul->data, (float *) scale_node->data, (half *) xh, ldh, rs, x16,
            (const half *) mp.h, mp.w, mp.shx, mp.shx_s1, mp.sig, (int) n_embd,
            x ? (int64_t) (x->nb[1]/4) : 0, (int64_t) (res->nb[1]/4), (int64_t) (res->nb[2]/4),
            post ? (int64_t) (post->nb[0]/4) : 0, post ? (int64_t) (post->nb[1]/4) : 0,
            post_node ? (int64_t) (post_node->nb[1]/4) : 0, post_node ? (int64_t) (post_node->nb[2]/4) : 0,
            (int64_t) (mul->nb[1]/4), (int64_t) (mul->nb[2]/4), (int64_t) (scale_node->nb[1]/4),
            eps, gate_in, gate_out, inj_scale, ra);
    CUDA_CHECK(cudaGetLastError());

    // the deferred combine was the last reader of its residual; this kernel's residual is BF16 from here on or not
    if (def_post) {
        hc_res16_slot(ctx) = out16 ? post_node->data : nullptr;
    }
    if (def_post || !write_res || in16) {
        static bool said[8] = {};
        const int key = (def_post ? 1 : 0) | (in16 ? 2 : 0) | (out16 ? 4 : 0);
        if (!said[key]) {
            said[key] = true;
            GGML_LOG_INFO("[hc-res] fused HC combine: %s%s%s, %d tokens\n",
                          def_post ? "the deferred attention-side residual in registers" :
                          write_res ? "attention side" : "attention-side residual not written",
                          in16 ? ", BF16 in" : "", out16 ? ", BF16 out" : "", (int) nt);
        }
    }
    return true;
}

// GGML_HIP_HC_DEC: the hyper-connection read of a few-row graph as five kernels (pre: post, norm, inject partials,
// q8_1 rows of xn; MMVQ down; mid: silu, q8_1 of lo; MMVQ up; the gated mean). The q8_1 rounding is
// quantize_q8_1's, so the matmuls see what the unfused graph gives them.
struct hcd_params {
    const float * R;       // residual [n_embd, hc, T]
    int64_t       sr1, sr2;
    const float * X;       // post: block output [n_embd, T], null without the post
    int64_t       sx1;
    const float * P;       // post: pre-sigmoid scatter weights [hc, T]
    int64_t       sp0, sp1;
    float         gout;    // post weight = gout*sigmoid(P)
    float       * Rout;    // post: the new residual
    int64_t       so1, so2;
    const float * w_norm;  // [n_embd, hc]
    const float * w_inj;   // f32 [n_embd*hc, hc]
    int64_t       s_inj;
    float       * xn;      // the MUL node: [n_embd, hc, T] contiguous
    block_q8_1  * qx;      // [T][n_embd*hc padded] q8_1 rows of xn
    int64_t       sqx;     // q8_1 blocks per row
    float       * ipart;   // [T][hc streams][hc] inject partials
    int           n_embd;
    float         eps;
};

// one block per (stream, token), 4 values per thread
static __global__ void __launch_bounds__(1024) dsv4_hc_dec_pre(const hcd_params a) {
    constexpr int HC = DSV4_HC;
    __shared__ float s_sum[32];
    const int s   = blockIdx.x;
    const int t   = blockIdx.y;
    const int tid = threadIdx.x;
    const int c   = 4*tid;
    const bool active = c < a.n_embd;

    float4 r = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (active) {
        r = *(const float4 *) (a.R + s*a.sr1 + t*a.sr2 + c);
        if (a.X != nullptr) {
            const float w  = a.gout * (1.0f / (1.0f + expf(-a.P[s*a.sp0 + t*a.sp1])));
            const float4 x = *(const float4 *) (a.X + t*a.sx1 + c);
            r.x = x.x * w + r.x;
            r.y = x.y * w + r.y;
            r.z = x.z * w + r.z;
            r.w = x.w * w + r.w;
            *(float4 *) (a.Rout + s*a.so1 + t*a.so2 + c) = r;
        }
    }
    float ss = r.x*r.x + r.y*r.y + r.z*r.z + r.w*r.w;
    ss = block_reduce<block_reduce_method::SUM, 1024>(ss, s_sum);
    __syncthreads();
    const float rs = rsqrtf(ss / a.n_embd + a.eps);

    float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (active) {
        const float4 m = *(const float4 *) (a.w_norm + s*a.n_embd + c);
        o = make_float4((rs*r.x)*m.x, (rs*r.y)*m.y, (rs*r.z)*m.z, (rs*r.w)*m.w);
        *(float4 *) (a.xn + ((int64_t) t*HC + s)*a.n_embd + c) = o;

        // q8_1 of 32 values (8 lanes), as quantize_q8_1
        float amax = fmaxf(fmaxf(fabsf(o.x), fabsf(o.y)), fmaxf(fabsf(o.z), fabsf(o.w)));
        amax = warp_reduce_max<8>(amax);
        const float d = amax / 127.0f;
        int q0 = 0, q1 = 0, q2 = 0, q3 = 0;
        if (amax != 0.0f) {
            q0 = (int) roundf(o.x / d);
            q1 = (int) roundf(o.y / d);
            q2 = (int) roundf(o.z / d);
            q3 = (int) roundf(o.w / d);
        }
        const int sum = warp_reduce_sum<8>(q0 + q1 + q2 + q3);
        const int64_t k = (int64_t) s*a.n_embd + c;         // index in the hc*n_embd row
        block_q8_1 * blk = a.qx + t*a.sqx + k/QK8_1;
        char4 q4 = make_char4((signed char) q0, (signed char) q1, (signed char) q2, (signed char) q3);
        *(char4 *) (blk->qs + k % QK8_1) = q4;
        if (k % QK8_1 == 0) {
            blk->ds = make_half2(d, d * sum);
        }
    }

    float acc[HC];
#pragma unroll
    for (int j = 0; j < HC; ++j) {
        acc[j] = 0.0f;
        if (active) {
            const float4 w = *(const float4 *) (a.w_inj + j*a.s_inj + (int64_t) s*a.n_embd + c);
            acc[j] = o.x*w.x + o.y*w.y + o.z*w.z + o.w*w.w;
        }
    }
#pragma unroll
    for (int j = 0; j < HC; ++j) {
        const float v = block_reduce<block_reduce_method::SUM, 1024>(acc[j], s_sum);
        __syncthreads();
        if (tid == 0) {
            a.ipart[(t*HC + s)*HC + j] = v;
        }
    }
}

// one block per token: lo = silu(scale*down) as q8_1 rows, and the inject from its stream partials
static __global__ void __launch_bounds__(512) dsv4_hc_dec_mid(const float * __restrict__ down, int64_t sdown,
        int nsplit, int64_t sslab, float down_scale, int n_lo, block_q8_1 * __restrict__ ql, int64_t sql,
        const float * __restrict__ ipart, float * __restrict__ inj, int64_t si1, float inj_scale) {
    constexpr int HC = DSV4_HC;
    const int t = blockIdx.x;
    const int r = threadIdx.x;
    if (r < HC) {
        float v = 0.0f;
        for (int s = 0; s < HC; ++s) {
            v += ipart[(t*HC + s)*HC + r];
        }
        inj[t*si1 + r] = v * inj_scale;
    }
    // whole warps only: n_lo is a multiple of 32
    if (r < n_lo) {
        float v = 0.0f;
        for (int z = 0; z < nsplit; ++z) {
            v += down[z*sslab + t*sdown + r];
        }
        v *= down_scale;
        v = v / (1.0f + expf(-v));
        const float amax = warp_reduce_max<32>(fabsf(v));
        const float d    = amax / 127.0f;
        const int   q    = amax == 0.0f ? 0 : (int) roundf(v / d);
        const int   sum  = warp_reduce_sum<32>(q);
        block_q8_1 * blk = ql + t*sql + r/QK8_1;
        blk->qs[r % QK8_1] = (int8_t) q;
        if (r % QK8_1 == 0) {
            blk->ds = make_half2(d, d * sum);
        }
    }
}

// hc_up rows q8_0 [n_lo] with the gated stream mean as epilogue: a block takes 8 channels of all 4 streams
// (32 rows, 4 per warp, their loads issued together); mixed = pre_scale * sum_s xn * sigmoid(gate)
static constexpr int HCD_UCB = 8;
template <int T>
static __global__ void __launch_bounds__(256) dsv4_hc_dec_up(const char * __restrict__ w_up, int64_t nb_up,
        const block_q8_1 * __restrict__ ql, int64_t sql, int n_lo, const float * __restrict__ xn, int n_embd,
        float * __restrict__ mixed, int64_t sd1, float pre_scale) {
    constexpr int HC = DSV4_HC;
    constexpr int RW = HC*HCD_UCB/8;   // rows per warp
    constexpr int MW = 512/QK8_0*8/32; // max words per lane and row (n_lo <= 512)
    __shared__ int   qlo[T][512/4];
    __shared__ float dlo[T][512/QK8_0];
    __shared__ float g[T][HC][HCD_UCB];

    const int warp  = threadIdx.x / 32;
    const int lane  = threadIdx.x % 32;
    const int nb_lo = n_lo / QK8_0;
    const int nw    = nb_lo*8;
    const int c0    = blockIdx.x*HCD_UCB;

    int   qw[RW][MW];
    float dw[RW][MW];
#pragma unroll
    for (int i = 0; i < RW; ++i) {
        const int q = warp*RW + i;
        const block_q8_0 * wr = (const block_q8_0 *) (w_up + ((int64_t) (q / HCD_UCB)*n_embd + c0 + q % HCD_UCB)*nb_up);
#pragma unroll
        for (int j = 0; j < MW; ++j) {
            const int w = lane + 32*j;
            if (w < nw) {
                const uint16_t * p = (const uint16_t *) (wr[w / 8].qs + 4*(w % 8));
                qw[i][j] = (int) (p[0] | ((uint32_t) p[1] << 16));
                dw[i][j] = __half2float(wr[w / 8].d);
            }
        }
    }
    for (int e = threadIdx.x; e < T*nb_lo*8; e += blockDim.x) {
        const int t = e / (nb_lo*8);
        const int w = e - t*nb_lo*8;
        qlo[t][w] = ((const int *) ql[t*sql + w / 8].qs)[w % 8];
        if (w % 8 == 0) {
            dlo[t][w / 8] = __low2float(ql[t*sql + w / 8].ds);
        }
    }
    __syncthreads();

#pragma unroll
    for (int i = 0; i < RW; ++i) {
        const int q = warp*RW + i;
        float acc[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            acc[t] = 0.0f;
        }
#pragma unroll
        for (int j = 0; j < MW; ++j) {
            const int w = lane + 32*j;
            if (w < nw) {
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    acc[t] += dw[i][j]*dlo[t][w / 8] * (float) ggml_cuda_dp4a(qw[i][j], qlo[t][w], 0);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float v = warp_reduce_sum<32>(acc[t]);
            if (lane == 0) {
                g[t][q / HCD_UCB][q % HCD_UCB] = v;
            }
        }
    }
    __syncthreads();

    if (threadIdx.x < T*HCD_UCB) {
        const int t = threadIdx.x / HCD_UCB;
        const int c = threadIdx.x % HCD_UCB;
        float sum = 0.0f;
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            sum += xn[((int64_t) t*HC + s)*n_embd + c0 + c] * (1.0f / (1.0f + expf(-g[t][s][c])));
        }
        mixed[t*sd1 + c0 + c] = pre_scale * sum;
    }
}

static bool hc_dec_reject(int why) {
    static const bool dbg = getenv("GGML_HIP_HC_DEC_DEBUG") != nullptr;
    static int counts[32] = {};
    if (dbg && why < 32 && counts[why]++ < 3) {
        fprintf(stderr, "hc_dec: kernel rejects, reason %d\n", why);
    }
    return false;
}

// same data, same strides: a thread reads the element and then stores it, which is safe
static bool hcd_same_view(const ggml_tensor * a, const ggml_tensor * b) {
    return a->data == b->data && ggml_are_same_shape(a, b) && a->nb[1] == b->nb[1] && a->nb[2] == b->nb[2];
}

bool ggml_cuda_op_dsv4_hc_dec(ggml_backend_cuda_context & ctx, const ggml_tensor * post, const ggml_tensor * post_scale,
        const ggml_tensor * rms, const ggml_tensor * mul,
        const ggml_tensor * inj_mm, const ggml_tensor * inj_sc, const ggml_tensor * down_mm, const ggml_tensor * down_sc,
        const ggml_tensor * up_mm, ggml_tensor * pre) {
    const ggml_tensor * R      = post ? post->src[1] : rms->src[0];
    const ggml_tensor * X      = post ? post->src[0] : nullptr;
    const ggml_tensor * P      = post ? post_scale->src[0]->src[0] : nullptr;
    const ggml_tensor * w_norm = mul->src[1];
    const ggml_tensor * w_inj  = inj_mm->src[0];
    const ggml_tensor * w_down = down_mm->src[0];
    const ggml_tensor * w_up   = up_mm->src[0];

    const int64_t n_embd = R->ne[0];
    const int64_t hc     = R->ne[1];
    const int64_t nt     = R->ne[2];
    const int64_t n_lo   = w_down->ne[1];
    if (hc != DSV4_HC || nt < 1 || nt > ggml_cuda_hc_dec_max_rows() || R->ne[3] != 1 || n_embd % 128 != 0 || n_embd > 4096) {
        return hc_dec_reject(1);
    }
    for (const ggml_tensor * t : { R, w_norm, mul, down_mm, up_mm, inj_sc, (const ggml_tensor *) pre }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return hc_dec_reject(2);
        }
    }
    if (!ggml_is_contiguous(w_norm) || w_norm->ne[0] != n_embd || w_norm->ne[1] != hc || !ggml_is_contiguous(mul) ||
            !ggml_are_same_shape(mul, R) || R->nb[1] % 16 != 0 || R->nb[2] % 16 != 0 || ((uintptr_t) R->data) % 16 != 0 ||
            ((uintptr_t) mul->data) % 16 != 0) {
        return hc_dec_reject(3);
    }
    if (w_down->type != GGML_TYPE_Q8_0 || w_down->ne[0] != n_embd*hc || n_lo % QK8_0 != 0 || n_lo > 512 ||
            w_up->type != GGML_TYPE_Q8_0 || w_up->ne[0] != n_lo || w_up->ne[1] != n_embd*hc ||
            down_mm->ne[0] != n_lo || up_mm->ne[0] != n_embd*hc) {
        return hc_dec_reject(4);
    }
    if (w_inj->type != GGML_TYPE_F32 || w_inj->ne[0] != n_embd*hc || w_inj->ne[1] != hc || w_inj->nb[0] != sizeof(float) ||
            w_inj->nb[1] % 16 != 0 || ((uintptr_t) w_inj->data) % 16 != 0) {
        return hc_dec_reject(5);
    }
    if (ggml_get_op_params_f32(inj_sc, 1) != 0.0f || ggml_get_op_params_f32(down_sc, 1) != 0.0f ||
            ggml_get_op_params_i32(pre, 1) == 0 || pre->ne[0] != n_embd || pre->ne[1] != nt) {
        return hc_dec_reject(6);
    }
    if (post != nullptr) {
        if (post->src[3] != nullptr || X->type != GGML_TYPE_F32 || P->type != GGML_TYPE_F32 || post->type != GGML_TYPE_F32 ||
                X->nb[0] != sizeof(float) || X->ne[0] != n_embd || X->ne[1] != nt || P->ne[0] != hc || P->ne[1] != nt ||
                post->nb[0] != sizeof(float) || !ggml_are_same_shape(post, R) || post->nb[1] % 16 != 0 || post->nb[2] % 16 != 0 ||
                X->nb[1] % 16 != 0 || ((uintptr_t) X->data) % 16 != 0 || ((uintptr_t) post->data) % 16 != 0 ||
                ggml_get_op_params_f32(post_scale, 1) != 0.0f) {
            return hc_dec_reject(7);
        }
        // the new residual may replace R in place; nothing else the pre kernel writes may alias its inputs
        if ((!hcd_same_view(post, R) && ggml_cuda_tensors_overlap(post, R)) || ggml_cuda_tensors_overlap(post, X) ||
                ggml_cuda_tensors_overlap(post, P) || ggml_cuda_tensors_overlap(mul, X) || ggml_cuda_tensors_overlap(mul, P) ||
                ggml_cuda_tensors_overlap(mul, post)) {
            return hc_dec_reject(8);
        }
    }
    if (ggml_cuda_tensors_overlap(mul, R)) {
        return hc_dec_reject(9);
    }
    // the wide path reads hc_up rows packed and its own 8-channel blocks
    if (nt > 8 && (w_up->nb[1] != (size_t) (n_lo/QK8_0)*sizeof(block_q8_0) || n_embd % 8 != 0 || w_down->nb[1] % 2 != 0)) {
        return hc_dec_reject(10);
    }

    const int64_t k_pad = GGML_PAD(n_embd*hc, MATRIX_ROW_PADDING);
    const int64_t l_pad = GGML_PAD(n_lo, MATRIX_ROW_PADDING);
    ggml_cuda_pool_alloc<block_q8_1> qx(ctx.pool(), (size_t) nt*k_pad/QK8_1);
    ggml_cuda_pool_alloc<block_q8_1> ql(ctx.pool(), (size_t) nt*l_pad/QK8_1);
    ggml_cuda_pool_alloc<float>      ipart(ctx.pool(), (size_t) nt*hc*hc);

    hcd_params a;
    a.R = (const float *) R->data; a.sr1 = R->nb[1]/4; a.sr2 = R->nb[2]/4;
    a.X = X ? (const float *) X->data : nullptr; a.sx1 = X ? X->nb[1]/4 : 0;
    a.P = P ? (const float *) P->data : nullptr; a.sp0 = P ? P->nb[0]/4 : 0; a.sp1 = P ? P->nb[1]/4 : 0;
    a.gout = post ? ggml_get_op_params_f32(post_scale, 0) : 1.0f;
    a.Rout = post ? (float *) post->data : nullptr; a.so1 = post ? post->nb[1]/4 : 0; a.so2 = post ? post->nb[2]/4 : 0;
    a.w_norm = (const float *) w_norm->data;
    a.w_inj = (const float *) w_inj->data; a.s_inj = w_inj->nb[1]/4;
    a.xn = (float *) mul->data;
    a.qx = qx.get(); a.sqx = k_pad/QK8_1;
    a.ipart = ipart.get();
    a.n_embd = (int) n_embd;
    a.eps = ggml_get_op_params_f32(rms, 0);

    cudaStream_t stream = ctx.stream();
    dsv4_hc_dec_pre<<<dim3((unsigned) hc, (unsigned) nt, 1), 1024, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
    // GGML_HIP_HC_DEC_SPLIT: K slices of the down projection (n_lo rows are too few blocks to fill the GPU)
    static const int nsplit_env = [] {
        const char * e = getenv("GGML_HIP_HC_DEC_SPLIT");
        return e != nullptr ? atoi(e) : 4;
    }();
    int nsplit = std::max(1, std::min(nsplit_env, 16));
    ggml_cuda_pool_alloc<float> dpart(ctx.pool());
    const float * down = (const float *) down_mm->data;
    int64_t sdown = down_mm->nb[1]/4, sslab = 0;
    if (nt > 8) {
        // GGML_HIP_HC_DEC_WIDE: the skinny kernel reads hc_down once for up to 32 rows; its K split is its own
        nsplit = ggml_cuda_skinny_q8_0_nsplit(n_lo, n_embd*hc/QK8_0);
        if (nsplit > 1) {
            dpart.alloc((size_t) nsplit*nt*n_lo);
            ggml_cuda_skinny_q8_0(stream, w_down, qx.get(), k_pad/QK8_1, nt, dpart.get(), 0, nsplit);
            down = dpart.get(); sdown = n_lo; sslab = nt*n_lo;
        } else {
            ggml_cuda_skinny_q8_0(stream, w_down, qx.get(), k_pad/QK8_1, nt, (float *) down_mm->data, down_mm->nb[1]/4, 1);
        }
    } else if (nsplit > 1) {
        dpart.alloc((size_t) nsplit*nt*n_lo);
        nsplit = ggml_cuda_mul_mat_vec_q8_0_preq_splitk(ctx, w_down, qx.get(), nt, k_pad/QK8_1, dpart.get(), nsplit);
        down = dpart.get(); sdown = n_lo; sslab = nt*n_lo;
    } else {
        ggml_cuda_mul_mat_vec_q_preq(ctx, w_down, qx.get(), nt, k_pad/QK8_1, (float *) down_mm->data, down_mm->nb[1]/4);
    }
    dsv4_hc_dec_mid<<<(unsigned) nt, 512, 0, stream>>>(down, sdown, nsplit, sslab,
            ggml_get_op_params_f32(down_sc, 0), (int) n_lo, ql.get(), l_pad/QK8_1, ipart.get(),
            (float *) inj_sc->data, inj_sc->nb[1]/4, ggml_get_op_params_f32(inj_sc, 0));
    CUDA_CHECK(cudaGetLastError());
    // GGML_HIP_HC_DEC_UP=1: the fused up kernel in place of MMVQ for hc_up and the HC_PRE kernel (as fast, kept to measure)
    static const bool own_up = [] {
        const char * e = getenv("GGML_HIP_HC_DEC_UP");
        return e != nullptr && atoi(e) != 0;
    }();
    if (nt > 8) {
        ggml_cuda_hc_dec_wide_up(stream, (const char *) w_up->data, w_up->nb[1], ql.get(), l_pad/QK8_1, (int) n_lo,
                (const float *) mul->data, (int) n_embd, (float *) pre->data, pre->nb[1]/4, ggml_get_op_params_f32(pre, 0), (int) nt);
        return true;
    }
    if (own_up && n_embd % HCD_UCB == 0 && w_up->nb[1] == (size_t) (n_lo/QK8_0)*sizeof(block_q8_0)) {
        const dim3 gu((unsigned) (n_embd / HCD_UCB), 1, 1);
#define HCD_UP(N) case N: dsv4_hc_dec_up<N><<<gu, 256, 0, stream>>>((const char *) w_up->data, w_up->nb[1], ql.get(), \
        l_pad/QK8_1, (int) n_lo, (const float *) mul->data, (int) n_embd, (float *) pre->data, pre->nb[1]/4, \
        ggml_get_op_params_f32(pre, 0)); break;
        switch (nt) {
            HCD_UP(1) HCD_UP(2) HCD_UP(3) HCD_UP(4) HCD_UP(5) HCD_UP(6) HCD_UP(7) HCD_UP(8)
            default: GGML_ABORT("rows");
        }
#undef HCD_UP
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    ggml_cuda_mul_mat_vec_q_preq(ctx, w_up, ql.get(), nt, l_pad/QK8_1, (float *) up_mm->data, up_mm->nb[1]/4);
    ggml_cuda_op_dsv4_hc_pre(ctx, pre);
    return true;
}

// GGML_HIP_SHEXP_TAIL: out = moe + shexp*sigmoid(w_g . x); each block recomputes its token's gate dot from L2
static __global__ void __launch_bounds__(256) shexp_tail_f32(
        const float * __restrict__ wg, const float * __restrict__ x, int64_t sx1,
        const float * __restrict__ sh, int64_t ss1, const float * __restrict__ moe, int64_t sm1,
        float * __restrict__ dst, int64_t sd1, int n_in, int n_out,
        const ggml_aql_chain_rec aql_rec = ggml_aql_chain_rec{}) {
    ggml_aql_chain_wait(aql_rec);
    __shared__ float s_sum[32];
    const int t = blockIdx.y;
    float acc = 0.0f;
    for (int k = threadIdx.x; k < n_in; k += blockDim.x) {
        acc += wg[k] * x[t*sx1 + k];
    }
    acc = block_reduce<block_reduce_method::SUM, 256>(acc, s_sum);
    const float g = 1.0f / (1.0f + expf(-acc));
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c < n_out) {
        dst[t*sd1 + c] = moe[t*sm1 + c] + sh[t*ss1 + c] * g;
    }
    ggml_aql_chain_done(aql_rec);
}

bool ggml_cuda_op_shexp_tail(ggml_backend_cuda_context & ctx, const ggml_tensor * gate_mm, const ggml_tensor * mul,
        const ggml_tensor * add) {
    const ggml_tensor * wg  = gate_mm->src[0];
    const ggml_tensor * x   = gate_mm->src[1];
    const ggml_tensor * sh  = mul->src[0]->op == GGML_OP_UNARY ? mul->src[1] : mul->src[0];
    const ggml_tensor * moe = add->src[0] == mul ? add->src[1] : add->src[0];
    const int64_t n_in  = wg->ne[0];
    const int64_t n_out = add->ne[0];
    const int64_t nt    = add->ne[1];
    for (const ggml_tensor * t : { wg, x, sh, moe, add }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float) || t->ne[2] != 1 || t->ne[3] != 1) {
            return false;
        }
    }
    if (wg->ne[1] != 1 || x->ne[0] != n_in || x->ne[1] != nt || !ggml_are_same_shape(sh, add) ||
            !ggml_are_same_shape(moe, add) || gate_mm->ne[1] != nt || nt > 65535) {
        return false;
    }
    // dst may replace moe or sh in place: each thread reads its element before writing it
    if ((add->data != moe->data && ggml_cuda_tensors_overlap(add, moe)) || (add->data != sh->data && ggml_cuda_tensors_overlap(add, sh)) ||
            ggml_cuda_tensors_overlap(add, x) || (add->data == moe->data && add->nb[1] != moe->nb[1]) ||
            (add->data == sh->data && add->nb[1] != sh->nb[1])) {
        return false;
    }
    const dim3 grid((unsigned) ((n_out + 255)/256), (unsigned) nt, 1);
    shexp_tail_f32<<<grid, 256, 0, ctx.stream()>>>((const float *) wg->data, (const float *) x->data, x->nb[1]/4,
            (const float *) sh->data, sh->nb[1]/4, (const float *) moe->data, moe->nb[1]/4,
            (float *) add->data, add->nb[1]/4, (int) n_in, (int) n_out, ggml_aql_chain_rec{});
    CUDA_CHECK(cudaGetLastError());
    return true;
}

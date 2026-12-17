#include "common-context.cuh"
#include "common-launch.cuh"
#include "convert.cuh"
#include "dsv4-hc.cuh"
#include "common-reduce.cuh"
#include "dense-f16.cuh"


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
template <bool gated, bool affine, typename T>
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
        float w_bias_out) {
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
        sum += xv * wv;
    }

    dst[i0*sd0 + it*sd1] = ggml_cuda_cast<T>(scale * sum);
}

// gated: post = gate_scale_out*sigmoid(gate_scale_in*post), the fused SCALE -> SIGMOID -> SCALE chain of qwen4exp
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

    auto kernel = gated ? dsv4_hc_pre<true, false, T> : (affine ? dsv4_hc_pre<false, true, T> : dsv4_hc_pre<false, false, T>);
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const T *) x->data, (const T *) weights->data, (T *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(T), nbx1 / sizeof(T), nbx2 / sizeof(T),
            nbw0 / sizeof(T), nbw1 / sizeof(T), nbw2 / sizeof(T),
            nbd0 / sizeof(T), nbd1 / sizeof(T),
            scale,
            affine ? (const float *) mul->src[1]->data : nullptr, affine ? (const float *) add->src[1]->data : nullptr,
            affine ? ggml_get_op_params_f32(weights_scale, 0) : 1.0f, affine ? ggml_get_op_params_f32(weights_scale, 1) : 0.0f);
}

void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * weights_scale) {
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
template <bool with_post>
static __global__ void __launch_bounds__(1024) dsv4_hc_norm_inject(
        const float * __restrict__ x, const float * __restrict__ residual, const float * __restrict__ post,
        float * res_out, const float * __restrict__ w_norm, const float * __restrict__ w_inj,
        float * __restrict__ xn, float * __restrict__ inj, half * __restrict__ xh, int64_t ldh,
        int n_embd, int64_t sx1, int64_t sr1, int64_t sr2, int64_t sp0, int64_t sp1, int64_t so1, int64_t so2,
        int64_t sn1, int64_t sn2, int64_t si1, float eps, float gate_in, float gate_out, float inj_scale) {
    constexpr int HC = DSV4_HC;
    __shared__ float s_sum[32];
    const int     tid    = threadIdx.x;
    const int64_t it     = blockIdx.x;
    const int     n4     = n_embd / 4;
    const bool    active = tid < n4;

    float4 xv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (with_post && active) {
        xv = ((const float4 *) (x + it*sx1))[tid];
    }

    float acc[HC] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
    for (int s = 0; s < HC; ++s) {
        float4 r = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (active) {
            r = ((const float4 *) (residual + s*sr1 + it*sr2))[tid];
            if constexpr (with_post) {
                float p = post[s*sp0 + it*sp1];
                p = gate_out * (1.0f / (1.0f + expf(-(gate_in * p))));
                r.x = xv.x * p + r.x;
                r.y = xv.y * p + r.y;
                r.z = xv.z * p + r.z;
                r.w = xv.w * p + r.w;
                ((float4 *) (res_out + s*so1 + it*so2))[tid] = r;
            }
        }
        float tmp = 0.0f;
        if (active) {
            tmp += r.x*r.x + r.y*r.y + r.z*r.z + r.w*r.w;
        }
        tmp = block_reduce<block_reduce_method::SUM, 1024>(tmp, s_sum);
        __syncthreads();
        const float scale = rsqrtf(tmp / n_embd + eps);
        if (active) {
            const float4 m = ((const float4 *) (w_norm + s*n_embd))[tid];
            float4 o = make_float4(scale*r.x, scale*r.y, scale*r.z, scale*r.w);
            o.x *= m.x;
            o.y *= m.y;
            o.z *= m.z;
            o.w *= m.w;
            ((float4 *) (xn + s*sn1 + it*sn2))[tid] = o;
            if (xh != nullptr) {
                // the STRATA_DENSE_Q8ACT conversion of xn: per 32 values (8 lanes) d = amax/127, f16(d*round(x/d))
                float amax = fmaxf(fmaxf(fabsf(o.x), fabsf(o.y)), fmaxf(fabsf(o.z), fabsf(o.w)));
                amax = warp_reduce_max<8>(amax);
                const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
                half2 h01 = __halves2half2(__float2half(d * roundf(o.x * id)), __float2half(d * roundf(o.y * id)));
                half2 h23 = __halves2half2(__float2half(d * roundf(o.z * id)), __float2half(d * roundf(o.w * id)));
                half2 * dsth = (half2 *) (xh + it*ldh + (int64_t) s*n_embd + 4*tid);
                dsth[0] = h01;
                dsth[1] = h23;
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

bool ggml_cuda_op_dsv4_hc_norm_inject(ggml_backend_cuda_context & ctx, const ggml_tensor * post_node,
        const ggml_tensor * gate_scale_out, const ggml_tensor * rms, const ggml_tensor * mul, const ggml_tensor * mm,
        const ggml_tensor * scale_node) {
    const ggml_tensor * res    = post_node ? post_node->src[1] : rms->src[0];
    const ggml_tensor * x      = post_node ? post_node->src[0] : nullptr;
    const ggml_tensor * post   = post_node ? gate_scale_out->src[0]->src[0] : nullptr;
    const ggml_tensor * w_norm = mul->src[1];
    const ggml_tensor * w_inj  = mm->src[0];

    const int64_t n_embd = res->ne[0];
    const int64_t hc     = res->ne[1];
    const int64_t nt     = res->ne[2];
    if (hc != DSV4_HC || n_embd % 4 != 0 || n_embd / 4 <= 512 || n_embd / 4 > 1024 || res->ne[3] != 1) {
        return hc_ni_reject(1);
    }
    if (w_norm->ne[0] != n_embd || w_norm->ne[1] != hc || !ggml_is_contiguous(w_norm) ||
            w_inj->ne[0] != n_embd*hc || w_inj->ne[1] != hc || !ggml_is_contiguous(w_inj) ||
            mm->ne[0] != hc || mm->ne[1] != nt || scale_node->nb[0] != sizeof(float)) {
        return hc_ni_reject(2);
    }
    if (ggml_get_op_params_f32(scale_node, 1) != 0.0f) {
        return hc_ni_reject(3);
    }
    for (const ggml_tensor * t : { res, mul, (const ggml_tensor *) w_norm, w_inj, scale_node }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float) || ((uintptr_t) t->data) % 16 != 0) {
            return hc_ni_reject(4);
        }
    }
    if (res->nb[1] % 16 != 0 || res->nb[2] % 16 != 0 || mul->nb[1] % 16 != 0 || mul->nb[2] % 16 != 0 ||
            !ggml_are_same_shape(res, mul)) {
        return hc_ni_reject(5);
    }
    float gate_in = 1.0f, gate_out = 1.0f;
    if (post_node) {
        if (post_node->src[3] != nullptr || x->type != GGML_TYPE_F32 || post->type != GGML_TYPE_F32 ||
                post_node->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) || x->nb[1] % 16 != 0 ||
                ((uintptr_t) x->data) % 16 != 0 || post_node->nb[1] % 16 != 0 || post_node->nb[2] % 16 != 0 ||
                ((uintptr_t) post_node->data) % 16 != 0 || !ggml_are_same_shape(post_node, res)) {
            return hc_ni_reject(6);
        }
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

    const dim3 grid((unsigned) nt, 1, 1);
    auto k = post_node ? dsv4_hc_norm_inject<true> : dsv4_hc_norm_inject<false>;
    k<<<grid, 1024, 0, ctx.stream()>>>(
            x ? (const float *) x->data : nullptr, (const float *) res->data, post ? (const float *) post->data : nullptr,
            post_node ? (float *) post_node->data : nullptr, (const float *) w_norm->data, (const float *) w_inj->data,
            (float *) mul->data, (float *) scale_node->data, (half *) xh, ldh, (int) n_embd,
            x ? (int64_t) (x->nb[1]/4) : 0, (int64_t) (res->nb[1]/4), (int64_t) (res->nb[2]/4),
            post ? (int64_t) (post->nb[0]/4) : 0, post ? (int64_t) (post->nb[1]/4) : 0,
            post_node ? (int64_t) (post_node->nb[1]/4) : 0, post_node ? (int64_t) (post_node->nb[2]/4) : 0,
            (int64_t) (mul->nb[1]/4), (int64_t) (mul->nb[2]/4), (int64_t) (scale_node->nb[1]/4),
            eps, gate_in, gate_out, inj_scale);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

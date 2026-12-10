#include "convert.cuh"
#include "ggml-cuda/common.cuh"
#include "ggml.h"
#include "qsa-work-tail.cuh"

// fused QSA key-side work tail, see ggml_qsa_work_tail in ggml.h
//
// one block per new pooled slot, 32 threads. the per-stage arithmetic mirrors the unfused CUDA chain:
//  - f32: the chain is gathered, summed slice by slice, scaled and then handled by the fused
//    rms_norm+mul+rope+set_rows kernel (rms_norm_mul_rope_f32 in rope.cu): scalar-loop reduce over
//    the block's 32 lanes, scale = rsqrtf(tmp/ncols + eps), norm, mul and rope applied in one f32
//    expression with no intermediate rounding.
//  - bf16: the rms_norm+mul+rope fusion needs f32, so today's chain is separate kernels, each one
//    storing through bf16: the mean rounds after every add and after the scale, rms_norm rounds its
//    output (its vec dispatch reduces 4 columns per lane), the mul rounds, and rope stores bf16.
// the padded entries carry the n_cells sentinel in their first member cell and are skipped before
// any memory access: their pooled slot is never read, see llama_memory_hybrid_idx::set_input_kpool.

struct rope_corr_dims {
    float v[2];
};

struct mrope_sections {
    int v[4];
};

static __device__ float rope_yarn_ramp(const float low, const float high, const int i0) {
    const float y = (i0 / 2 - low) / max(0.001f, high - low);
    return 1.0f - min(1.0f, max(0.0f, y));
}

// copied from rope.cu, keep in sync
template<bool forward>
static __device__ void rope_yarn(
        const float theta_extrap, const float freq_scale, const rope_corr_dims corr_dims, const int64_t i0, const float ext_factor,
        float mscale, float & cos_theta, float & sin_theta) {
    // Get n-d rotational scaling corrected for extrapolation
    float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    if (ext_factor != 0.0f) {
        float ramp_mix = rope_yarn_ramp(corr_dims.v[0], corr_dims.v[1], i0) * ext_factor;
        theta = theta_interp * (1 - ramp_mix) + theta_extrap * ramp_mix;

        // Get n-d magnitude scaling corrected for interpolation
        mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }
    cos_theta = cosf(theta) * mscale;
    sin_theta = sinf(theta) * mscale;
    if (!forward) {
        sin_theta *= -1.0f;
    }
}

// copied from rope.cu, keep in sync
static __device__ __forceinline__ int rope_mrope_pos_idx(
        const int iw, const int channel, const int nchannels,
        const mrope_sections sections, const bool is_imrope) {
    const int sect_dims = sections.v[0] + sections.v[1] + sections.v[2] + sections.v[3];
    const int sec_w     = sections.v[1] + sections.v[0];
    const int sector    = (iw / 2) % sect_dims;

    if (is_imrope) {
        if (sector % 3 == 1 && sector < 3 * sections.v[1]) {
            return channel + nchannels * 1;
        } else if (sector % 3 == 2 && sector < 3 * sections.v[2]) {
            return channel + nchannels * 2;
        } else if (sector % 3 == 0 && sector < 3 * sections.v[0]) {
            return channel;
        } else {
            return channel + nchannels * 3;
        }
    } else {
        if (sector < sections.v[0]) {
            return channel;
        } else if (sector < sec_w) {
            return channel + nchannels * 1;
        } else if (sector < sec_w + sections.v[2]) {
            return channel + nchannels * 2;
        } else {
            return channel + nchannels * 3;
        }
    }
}

template <typename T>
static __device__ __forceinline__ float qsa_stage_round(float x) {
    if constexpr (sizeof(T) == 2) {
        return ggml_cuda_cast<float>(ggml_cuda_cast<T>(x));
    } else {
        return x;
    }
}

template <typename T, bool has_ff, bool vec_reduce>
static __global__ void qsa_work_tail(
        // no GGML_CUDA_RESTRICT here: nvcc's stub generator drops __restrict__ when the kernel
        // also takes structs by value, which breaks the multi-arch host pass
        const T *          key_gate,
        const int32_t *    idxs,
        const int64_t *    reps,
        T *                dst,
        const int32_t *    pos,
        const T *          weight,
        const float *      freq_factors,
        const int          dim,
        const int          kpool,
        const int          n_new,
        const int          n_cells,
        const int64_t      stride,      // cache row stride in elements of T
        const int          n_dims,
        const float        freq_scale,
        const float        ext_factor,
        const float        attn_factor,
        const rope_corr_dims corr_dims,
        const float        theta_scale,
        const mrope_sections sections,
        const float        scale,
        const float        eps,
        const bool         is_imrope) {
    ggml_cuda_pdl_lc();
    const int p   = blockIdx.x;
    const int tid = threadIdx.x;

    extern __shared__ float s[];

    ggml_cuda_pdl_sync();

    const int32_t * idrow = idxs + (int64_t)p*kpool;

    const int32_t idx0 = idrow[0];
    if (idx0 >= n_cells) {
        // padded entry: nothing to pool and the destination slot is never read
        return;
    }

    // gather + mean: slice 0 + slice 1 + ... in order, then the scale, rounding per stage for bf16
    // like the unfused add and scale kernels do
    for (int c = tid; c < dim; c += 32) {
        float acc = ggml_cuda_cast<float>(key_gate[(int64_t)idx0*stride + c]);
        for (int k = 1; k < kpool; ++k) {
            const int32_t idx = idrow[k];
            acc += ggml_cuda_cast<float>(key_gate[(int64_t)idx*stride + c]);
            acc  = qsa_stage_round<T>(acc);
        }
        s[c] = qsa_stage_round<T>(acc * scale);
    }
    __syncwarp();

    float tmp = 0.0f;
    if constexpr (vec_reduce) {
        // rms_norm's vec dispatch: 4 columns per lane, like the vec4 loads of rms_norm_f32
        const int n4 = dim / 4;
        if (tid < n4) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float v = s[tid*4 + k];
                tmp += v * v;
            }
        }
    } else {
        // rms_norm_mul_rope_f32: col = tid; col < ncols; col += block_size
        for (int c = tid; c < dim; c += 32) {
            tmp += s[c] * s[c];
        }
    }
    tmp = warp_reduce_sum(tmp);

    const float rms = rsqrtf(tmp/dim + eps);

    T * dstc = dst + (int64_t)reps[p]*stride;

    for (int t = tid; t < n_dims/2; t += 32) {
        const int ix0 = t;
        const int ix1 = t + n_dims/2;

        float x0;
        float x1;
        if constexpr (sizeof(T) == 2) {
            const float n0 = qsa_stage_round<T>(rms * s[ix0]);
            const float n1 = qsa_stage_round<T>(rms * s[ix1]);
            x0 = qsa_stage_round<T>(n0 * ggml_cuda_cast<float>(weight[ix0]));
            x1 = qsa_stage_round<T>(n1 * ggml_cuda_cast<float>(weight[ix1]));
        } else {
            x0 = rms * s[ix0] * ggml_cuda_cast<float>(weight[ix0]);
            x1 = rms * s[ix1] * ggml_cuda_cast<float>(weight[ix1]);
        }

        const int   iw        = 2*t;
        const int   pos_idx   = rope_mrope_pos_idx(iw, p, n_new, sections, is_imrope);
        const float theta_base = pos[pos_idx]*powf(theta_scale, iw/2.0f);
        const float freq_factor = has_ff ? freq_factors[iw/2] : 1.0f;

        float cos_theta;
        float sin_theta;
        rope_yarn<true>(theta_base/freq_factor, freq_scale, corr_dims, iw, ext_factor, attn_factor, cos_theta, sin_theta);

        dstc[ix0] = ggml_cuda_cast<T>(x0*cos_theta - x1*sin_theta);
        dstc[ix1] = ggml_cuda_cast<T>(x0*sin_theta + x1*cos_theta);
    }

    // columns outside the rotated range keep norm and mul, unrotated
    for (int c = n_dims + tid; c < dim; c += 32) {
        float v;
        if constexpr (sizeof(T) == 2) {
            v = qsa_stage_round<T>(qsa_stage_round<T>(rms * s[c]) * ggml_cuda_cast<float>(weight[c]));
        } else {
            v = rms * s[c] * ggml_cuda_cast<float>(weight[c]);
        }
        dstc[c] = ggml_cuda_cast<T>(v);
    }
}

template <typename T, bool has_ff>
static void qsa_work_tail_launch(
        ggml_backend_cuda_context & ctx, const ggml_tensor * dst,
        const T * key_gate, const int32_t * idxs, const int64_t * reps, T * dst_d,
        const int32_t * pos, const T * weight, const float * freq_factors,
        const int dim, const int kpool, const int n_new, const int n_cells, const int64_t stride,
        const int n_dims, const float freq_scale, const float ext_factor, const float attn_factor,
        const rope_corr_dims corr_dims, const float theta_scale, const mrope_sections sections,
        const float scale, const float eps, const bool is_imrope) {
    const dim3 blocks_num(n_new, 1, 1);
    const dim3 block_dims(32, 1, 1);
    const size_t shmem = dim * sizeof(float);

    const ggml_cuda_kernel_launch_params launch_params(blocks_num, block_dims, shmem, ctx.stream());

    // f32 rides the fused rms_norm+mul+rope path today (scalar reduce), bf16 the separate rms_norm
    // kernel today (vec reduce). keep in sync with the dispatch in norm.cu and rope.cu.
    if (dst->type == GGML_TYPE_BF16) {
        ggml_cuda_kernel_launch(qsa_work_tail<T, has_ff, true>, launch_params,
            key_gate, idxs, reps, dst_d, pos, weight, freq_factors,
            dim, kpool, n_new, n_cells, stride, n_dims, freq_scale, ext_factor, attn_factor,
            corr_dims, theta_scale, sections, scale, eps, is_imrope);
    } else {
        ggml_cuda_kernel_launch(qsa_work_tail<T, has_ff, false>, launch_params,
            key_gate, idxs, reps, dst_d, pos, weight, freq_factors,
            dim, kpool, n_new, n_cells, stride, n_dims, freq_scale, ext_factor, attn_factor,
            corr_dims, theta_scale, sections, scale, eps, is_imrope);
    }
}

void ggml_cuda_op_qsa_work_tail(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * key_gate = dst->src[0];
    const ggml_tensor * idxs     = dst->src[1];
    const ggml_tensor * reps     = dst->src[2];
    const ggml_tensor * dst_t    = dst->src[3];
    const ggml_tensor * pos      = dst->src[4];
    const ggml_tensor * weight   = dst->src[5];
    const ggml_tensor * ff       = dst->src[6];

    const int   n_dims     = ggml_get_op_params_i32(dst, 0);
    const int   mode       = ggml_get_op_params_i32(dst, 1);
    const bool  truncate   = ggml_get_op_params_i32(dst, 2) == 0;
    const int   n_ctx_orig = ggml_get_op_params_i32(dst, 3);

    mrope_sections sections;
    memcpy(sections.v, (const int32_t *) dst->op_params + 4, sizeof(int) * 4);

    float freq_base;
    float freq_scale;
    float ext_factor;
    float attn_factor;
    float beta_fast;
    float beta_slow;
    float scale;
    float eps;

    memcpy(&freq_base,    (const int32_t *) dst->op_params +  8, sizeof(float));
    memcpy(&freq_scale,   (const int32_t *) dst->op_params +  9, sizeof(float));
    memcpy(&ext_factor,   (const int32_t *) dst->op_params + 10, sizeof(float));
    memcpy(&attn_factor,  (const int32_t *) dst->op_params + 11, sizeof(float));
    memcpy(&beta_fast,    (const int32_t *) dst->op_params + 12, sizeof(float));
    memcpy(&beta_slow,    (const int32_t *) dst->op_params + 13, sizeof(float));
    memcpy(&scale,        (const int32_t *) dst->op_params + 14, sizeof(float));
    memcpy(&eps,          (const int32_t *) dst->op_params + 15, sizeof(float));

    const bool is_mrope  = (mode & GGML_ROPE_TYPE_MROPE) != 0;
    const bool is_imrope = mode == GGML_ROPE_TYPE_IMROPE;
    GGML_ASSERT(is_mrope);

    const int64_t dim      = key_gate->ne[0];
    const int     kpool    = (int) idxs->ne[0];
    const int     n_new    = (int) idxs->ne[1];
    const int     n_cells  = (int) key_gate->ne[1];
    const int64_t stride_e = key_gate->nb[1] / ggml_type_size(key_gate->type);

    GGML_ASSERT(dim <= 128); // the 32-thread block layout of the fused rms_norm_mul_rope kernel
    GGML_ASSERT(n_dims % 2 == 0 && n_dims <= dim);

    rope_corr_dims corr_dims;
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, truncate, corr_dims.v);

    const float theta_scale = powf(freq_base, -2.0f/n_dims);

    if (n_new == 0) {
        return;
    }

    if (key_gate->type == GGML_TYPE_F32) {
        if (ff == nullptr) {
            qsa_work_tail_launch<float, false>(ctx, dst,
                (const float *) key_gate->data, (const int32_t *) idxs->data, (const int64_t *) reps->data,
                (float *) dst_t->data, (const int32_t *) pos->data, (const float *) weight->data, nullptr,
                (int) dim, kpool, n_new, n_cells, stride_e, n_dims, freq_scale, ext_factor, attn_factor,
                corr_dims, theta_scale, sections, scale, eps, is_imrope);
        } else {
            qsa_work_tail_launch<float, true>(ctx, dst,
                (const float *) key_gate->data, (const int32_t *) idxs->data, (const int64_t *) reps->data,
                (float *) dst_t->data, (const int32_t *) pos->data, (const float *) weight->data, (const float *) ff->data,
                (int) dim, kpool, n_new, n_cells, stride_e, n_dims, freq_scale, ext_factor, attn_factor,
                corr_dims, theta_scale, sections, scale, eps, is_imrope);
        }
    } else if (key_gate->type == GGML_TYPE_BF16) {
        if (ff == nullptr) {
            qsa_work_tail_launch<nv_bfloat16, false>(ctx, dst,
                (const nv_bfloat16 *) key_gate->data, (const int32_t *) idxs->data, (const int64_t *) reps->data,
                (nv_bfloat16 *) dst_t->data, (const int32_t *) pos->data, (const nv_bfloat16 *) weight->data, nullptr,
                (int) dim, kpool, n_new, n_cells, stride_e, n_dims, freq_scale, ext_factor, attn_factor,
                corr_dims, theta_scale, sections, scale, eps, is_imrope);
        } else {
            qsa_work_tail_launch<nv_bfloat16, true>(ctx, dst,
                (const nv_bfloat16 *) key_gate->data, (const int32_t *) idxs->data, (const int64_t *) reps->data,
                (nv_bfloat16 *) dst_t->data, (const int32_t *) pos->data, (const nv_bfloat16 *) weight->data, (const float *) ff->data,
                (int) dim, kpool, n_new, n_cells, stride_e, n_dims, freq_scale, ext_factor, attn_factor,
                corr_dims, theta_scale, sections, scale, eps, is_imrope);
        }
    } else {
        GGML_ABORT("fatal error");
    }
}

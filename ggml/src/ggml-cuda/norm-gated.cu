#include "norm-gated.cuh"
#include "common-reduce.cuh"

// one block per row; the reduction is rms_norm_f32's vec path with one float4 per thread (vpt 1) at the block size
// its dispatcher picks for the row, so the sums, the scale and the products are the same as the unfused kernels'
template <int block_size>
static __global__ void rms_norm_gate_f32(
        const float * __restrict__ x, const float * __restrict__ w, const float * __restrict__ z, float * __restrict__ dst,
        const int ncols, const int nchannels, const int nsamples,
        const int64_t sx1, const int64_t sx2, const int64_t sx3, const int64_t sz1, const int64_t sz2, const int64_t sz3,
        const float eps) {
    __shared__ float s_sum[32];

    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;
    const int n4    = ncols / 4;

    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const float4 * xc = (const float4 *) (x + sample*sx3 + channel*sx2 + row*sx1);
            const float4 * zc = (const float4 *) (z + sample*sz3 + channel*sz2 + row*sz1);
            float4       * dc = (float4 *) (dst + ((int64_t) (sample*nchannels + channel)*nrows + row)*ncols);

            float4 xs  = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float  tmp = 0.0f;
            if (tid < n4) {
                xs   = xc[tid];
                tmp += xs.x*xs.x + xs.y*xs.y + xs.z*xs.z + xs.w*xs.w;
            }
            tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
            const float scale = rsqrtf(tmp / ncols + eps);

            if (tid < n4) {
                float4 r = make_float4(scale*xs.x, scale*xs.y, scale*xs.z, scale*xs.w);
                const float4 m = ((const float4 *) w)[tid];
                r.x *= m.x;
                r.y *= m.y;
                r.z *= m.z;
                r.w *= m.w;
                const float4 g = zc[tid];
                r.x = r.x * (1.0f / (1.0f + expf(-g.x)));
                r.y = r.y * (1.0f / (1.0f + expf(-g.y)));
                r.z = r.z * (1.0f / (1.0f + expf(-g.z)));
                r.w = r.w * (1.0f / (1.0f + expf(-g.w)));
                dc[tid] = r;
            }
            // s_sum is reused by the next channel's reduction
            __syncthreads();
        }
    }
}

bool ggml_cuda_op_rms_norm_gate(ggml_backend_cuda_context & ctx, const ggml_tensor * rms, const ggml_tensor * mul_w,
        const ggml_tensor * sig, ggml_tensor * out) {
    const ggml_tensor * x = rms->src[0];
    const ggml_tensor * w = mul_w->src[0] == rms ? mul_w->src[1] : mul_w->src[0];
    const ggml_tensor * z = sig->src[0];

    const int64_t ncols = x->ne[0];
    const int64_t n4    = ncols / 4;
    if (x->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || z->type != GGML_TYPE_F32 || out->type != GGML_TYPE_F32 ||
            rms->type != GGML_TYPE_F32 || mul_w->type != GGML_TYPE_F32 || sig->type != GGML_TYPE_F32 ||
            ncols % 4 != 0 || n4 == 0 || n4 > 1024 ||
            w->ne[0] != ncols || ggml_nelements(w) != ncols || !ggml_is_contiguous(w) ||
            !ggml_are_same_shape(x, out) || !ggml_are_same_shape(z, out) || !ggml_is_contiguous(out) ||
            x->nb[0] != sizeof(float) || z->nb[0] != sizeof(float) ||
            x->nb[1] % 16 != 0 || x->nb[2] % 16 != 0 || x->nb[3] % 16 != 0 ||
            z->nb[1] % 16 != 0 || z->nb[2] % 16 != 0 || z->nb[3] % 16 != 0 ||
            ((uintptr_t) x->data) % 16 != 0 || ((uintptr_t) z->data) % 16 != 0 || ((uintptr_t) w->data) % 16 != 0 ||
            ((uintptr_t) out->data) % 16 != 0) {
        return false;
    }
    float eps = 0.0f;
    memcpy(&eps, rms->op_params, sizeof(float));

    const dim3 grid((unsigned) x->ne[1], (unsigned) std::min<int64_t>(x->ne[2], UINT16_MAX),
            (unsigned) std::min<int64_t>(x->ne[3], UINT16_MAX));
    const int64_t f = sizeof(float);
    auto launch = [&](auto bs) {
        constexpr int block_size = decltype(bs)::value;
        rms_norm_gate_f32<block_size><<<grid, block_size, 0, ctx.stream()>>>(
                (const float *) x->data, (const float *) w->data, (const float *) z->data, (float *) out->data,
                (int) ncols, (int) x->ne[2], (int) x->ne[3],
                x->nb[1]/f, x->nb[2]/f, x->nb[3]/f, z->nb[1]/f, z->nb[2]/f, z->nb[3]/f, eps);
    };
    // the block sizes of rms_norm_f32_dispatch's vec path for vpt 1
    if (n4 <= 32) {
        launch(std::integral_constant<int, 32>{});
    } else if (n4 <= 128) {
        launch(std::integral_constant<int, 128>{});
    } else if (n4 <= 256) {
        launch(std::integral_constant<int, 256>{});
    } else if (n4 <= 512) {
        launch(std::integral_constant<int, 512>{});
    } else {
        launch(std::integral_constant<int, 1024>{});
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

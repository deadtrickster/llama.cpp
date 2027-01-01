#include "common-context.cuh"
#include "moe-weighted-reduction.cuh"
#include "convert.cuh"
#include "hip-aql-chain.cuh"

// T: type of the experts and of dst (float or nv_bfloat16), the sum is F32
template <typename T>
static __device__ __forceinline__ void moe_weighted_reduction_body(const T *     __restrict__ experts,
                                              const float * __restrict__ expert_scale,
                                              const float * __restrict__ weights,
                                              T *           __restrict__ dst,
                                              const int64_t n_embd,
                                              const int     n_expert_used) {
    const int64_t token = blockIdx.x;
    const int64_t col   = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= n_embd) {
        return;
    }

    const uint64_t first_row   = (uint64_t) token * n_expert_used;
    const float    first_scale = expert_scale != nullptr ? expert_scale[first_row] : 1.0f;
    float          sum         = (ggml_cuda_cast<float>(experts[first_row * n_embd + col]) * first_scale) * weights[first_row];

    for (int expert = 1; expert < n_expert_used; ++expert) {
        const uint64_t row   = first_row + expert;
        const float   scale = expert_scale != nullptr ? expert_scale[row] : 1.0f;
        sum += (ggml_cuda_cast<float>(experts[row * n_embd + col]) * scale) * weights[row];
    }
    dst[token * n_embd + col] = ggml_cuda_cast<T>(sum);
}

template <typename T>
static __global__ void moe_weighted_reduction(const T *     __restrict__ experts,
                                              const float * __restrict__ expert_scale,
                                              const float * __restrict__ weights,
                                              T *           __restrict__ dst,
                                              const int64_t n_embd,
                                              const int     n_expert_used,
                                              const ggml_aql_chain_rec aql_rec = ggml_aql_chain_rec{}) {
    ggml_aql_chain_wait(aql_rec);
    moe_weighted_reduction_body<T>(experts, expert_scale, weights, dst, n_embd, n_expert_used);
    ggml_aql_chain_done(aql_rec);
}

// GGML_HIP_MOE_REDUCE_VEC (default off): F32 float4 form, all expert loads of a thread issued together.
// Same products and summation order as the scalar kernel, and the same rounding: the scalar loop compiles to a
// mul then an fma per expert, so the explicit __fmul_rn/__fmaf_rn below keep the two bit-identical. Plain
// operators left the float4 form one ulp off the reference (standalone check: 831 of 6144 values differ, 1.2e-7
// max), which is enough to move qwen4's logits by KL 0.009 at 2k and 32k depth.
template <int NE>
static __global__ void moe_weighted_reduction_vec(const float4 * __restrict__ experts,
                                                  const float *  __restrict__ expert_scale,
                                                  const float *  __restrict__ weights,
                                                  float4 *       __restrict__ dst,
                                                  const int      n_embd4) {
    const int64_t token = blockIdx.y;
    const int     col   = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= n_embd4) {
        return;
    }
    const uint64_t first_row = (uint64_t) token * NE;
    float4 v[NE];
#pragma unroll
    for (int e = 0; e < NE; ++e) {
        v[e] = experts[(first_row + e) * n_embd4 + col];
    }
    float4 sum;
    {
        const float sc = expert_scale != nullptr ? expert_scale[first_row] : 1.0f;
        const float w  = weights[first_row];
        sum = make_float4(__fmul_rn(__fmul_rn(v[0].x, sc), w), __fmul_rn(__fmul_rn(v[0].y, sc), w),
                          __fmul_rn(__fmul_rn(v[0].z, sc), w), __fmul_rn(__fmul_rn(v[0].w, sc), w));
    }
#pragma unroll
    for (int e = 1; e < NE; ++e) {
        const float sc = expert_scale != nullptr ? expert_scale[first_row + e] : 1.0f;
        const float w  = weights[first_row + e];
        sum.x = __fmaf_rn(__fmul_rn(v[e].x, sc), w, sum.x);
        sum.y = __fmaf_rn(__fmul_rn(v[e].y, sc), w, sum.y);
        sum.z = __fmaf_rn(__fmul_rn(v[e].z, sc), w, sum.z);
        sum.w = __fmaf_rn(__fmul_rn(v[e].w, sc), w, sum.w);
    }
    dst[token * n_embd4 + col] = sum;
}

static bool moe_reduce_vec_on() {
    static const bool on = [] {
        const char * e = getenv("GGML_HIP_MOE_REDUCE_VEC");
        return e != nullptr && atoi(e) != 0;
    }();
    return on;
}

static bool launch_moe_weighted_reduction_vec(const float * experts, const float * expert_scale, const float * weights,
                                              float * dst, int64_t n_embd, int64_t n_tokens, int n_expert_used,
                                              cudaStream_t stream) {
    if (!moe_reduce_vec_on() || n_embd % 4 != 0 || n_tokens > 65535 || ((uintptr_t) experts) % 16 != 0 ||
            ((uintptr_t) dst) % 16 != 0) {
        return false;
    }
    const int n4 = (int) (n_embd / 4);
    const dim3 blocks((n4 + 127) / 128, (unsigned) n_tokens, 1);
    switch (n_expert_used) {
        case 8:
            moe_weighted_reduction_vec<8><<<blocks, 128, 0, stream>>>((const float4 *) experts, expert_scale, weights, (float4 *) dst, n4);
            return true;
        case 10:
            moe_weighted_reduction_vec<10><<<blocks, 128, 0, stream>>>((const float4 *) experts, expert_scale, weights, (float4 *) dst, n4);
            return true;
        default:
            return false;
    }
}

template <typename T>
static void launch_moe_weighted_reduction(const T *     experts,
                                          const float * expert_scale,
                                          const float * weights,
                                          T *           dst,
                                          int64_t       n_embd,
                                          int64_t       n_tokens,
                                          int           n_expert_used,
                                          cudaStream_t  stream) {
    constexpr int threads = 256;
    const dim3 blocks(n_tokens, (n_embd + threads - 1) / threads, 1);
    moe_weighted_reduction<T>
        <<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, dst, n_embd, n_expert_used, ggml_aql_chain_rec{});
}

void ggml_cuda_op_moe_weighted_reduction(ggml_backend_cuda_context & ctx,
                                         const ggml_tensor *         experts,
                                         const ggml_tensor *         expert_scale,
                                         const ggml_tensor *         weights,
                                         ggml_tensor *               dst) {
    GGML_ASSERT(experts->type == GGML_TYPE_F32 || experts->type == GGML_TYPE_BF16);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(expert_scale == nullptr || expert_scale->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == experts->type);
    GGML_ASSERT(ggml_is_contiguous(experts));
    GGML_ASSERT(ggml_is_contiguous(weights));
    GGML_ASSERT(expert_scale == nullptr || ggml_is_contiguous(expert_scale));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int64_t n_embd        = experts->ne[0];
    const int64_t n_expert_used = experts->ne[1];
    const int64_t n_tokens      = experts->ne[2] * experts->ne[3];
    cudaStream_t  stream        = ctx.stream();

    const float * expert_scale_d = expert_scale ? (const float *) expert_scale->data : nullptr;
    if (experts->type == GGML_TYPE_BF16) {
        launch_moe_weighted_reduction((const nv_bfloat16 *) experts->data, expert_scale_d, (const float *) weights->data,
                                      (nv_bfloat16 *) dst->data, n_embd, n_tokens, (int) n_expert_used, stream);
    } else if (!launch_moe_weighted_reduction_vec((const float *) experts->data, expert_scale_d, (const float *) weights->data,
                                                  (float *) dst->data, n_embd, n_tokens, (int) n_expert_used, stream)) {
        launch_moe_weighted_reduction((const float *) experts->data, expert_scale_d, (const float *) weights->data,
                                      (float *) dst->data, n_embd, n_tokens, (int) n_expert_used, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

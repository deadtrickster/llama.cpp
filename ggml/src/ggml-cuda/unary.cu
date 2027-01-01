#include "common-context.cuh"
#include "ctx-state.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "hip-aql-chain.cuh"
#include "unary.cuh"
#include "convert.cuh"
#include "binbcast.cuh"   // the debug comparator reruns the incumbent add

static __device__ __forceinline__ float op_abs(float x) {
    return fabsf(x);
}

static __device__ __forceinline__ float op_sgn(float x) {
    return (x > 0.f ? 1.f : ((x < 0.f ? -1.f : 0.f)));
}

static __device__ __forceinline__ float op_neg(float x) {
    return -x;
}

static __device__ __forceinline__ float op_step(float x) {
    return x > 0.0f;
}

static __device__ __forceinline__ float op_gelu(float x) {
    return ggml_cuda_op_gelu_single(x);
}

static __device__ __forceinline__ float op_gelu_erf(float x) {
    const float SQRT_2_INV = 0.70710678118654752440084436210484f;

    if (x < -5.5f) {
        return 0.5f*x*erfcf(-x*SQRT_2_INV);
    }
    return 0.5f*x*(1.0f + erff(x*SQRT_2_INV));
}

static __device__ __forceinline__ float op_gelu_quick(float x) {
    const float GELU_QUICK_COEF = -1.702f;

    return x * (1.0f / (1.0f + expf(GELU_QUICK_COEF * x)));
}

static __device__ __forceinline__ float op_silu(float x) {
    return ggml_cuda_op_silu_single(x);
}

static __device__ __forceinline__ float op_tanh(float x) {
    return tanhf(x);
}

static __device__ __forceinline__ float op_relu(float x) {
    return fmaxf(x, 0);
}

static __device__ __forceinline__ float op_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static __device__ __forceinline__ float op_hardsigmoid(float x) {
    return fminf(1.0f, fmaxf(0.0f, (x + 3.0f) / 6.0f));
}

static __device__ __forceinline__ float op_hardswish(float x) {
    return x * fminf(1.0f, fmaxf(0.0f, (x + 3.0f) / 6.0f));
}

static __device__ __forceinline__ float op_exp(float x) {
    return expf(x);
}

static __device__ __forceinline__ float op_sqr(float x) {
    return x * x;
}

static __device__ __forceinline__ float op_relu_sqr(float x) {
    const float r = fmaxf(x, 0.0f);
    return r * r;
}

static __device__ __forceinline__ float op_sqrt(float x) {
    return sqrtf(x);
}

static __device__ __forceinline__ float op_sin(float x) {
    return sinf(x);
}

static __device__ __forceinline__ float op_cos(float x) {
    return cosf(x);
}

static __device__ __forceinline__ float op_log(float x) {
    return logf(x);
}

static __device__ __forceinline__ float op_expm1(float x) {
    return expm1f(x);
}

static __device__ __forceinline__ float op_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

static __device__ __forceinline__ float op_elu(float x) {
    return (x > 0.f) ? x : expm1f(x);
}

static __device__ __forceinline__ float op_floor(float x) {
    return floorf(x);
}

static __device__ __forceinline__ float op_ceil(float x) {
    return ceilf(x);
}

static __device__ __forceinline__ float op_round(float x) {
    return roundf(x);
}

static __device__ __forceinline__ float op_trunc(float x) {
    return trunc(x);
}

template <float (*op)(float), typename T>
static __device__ __forceinline__ void unary_op_kernel_body(const T * x, T * dst, const int k) {
    ggml_cuda_pdl_lc();
    const int i = blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    ggml_cuda_pdl_sync();
    dst[i] = ggml_cuda_cast<T>(op(ggml_cuda_cast<float>(x[i])));
}

template <float (*op)(float), typename T>
static __global__ void unary_op_kernel(const T * x, T * dst, const int k,
                                       const ggml_aql_chain_rec aql_rec = ggml_aql_chain_rec{}) {
    ggml_aql_chain_wait(aql_rec);
    unary_op_kernel_body<op, T>(x, dst, k);
    ggml_aql_chain_done(aql_rec);
}

template <float (*op)(float), typename T>
static void unary_cuda(const T * x, T * dst, const int k, cudaStream_t stream) {
    const int num_blocks = (k + CUDA_NEG_BLOCK_SIZE - 1) / CUDA_NEG_BLOCK_SIZE;
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params((dim3)num_blocks, CUDA_NEG_BLOCK_SIZE, 0, stream);
    ggml_cuda_kernel_launch(unary_op_kernel<op, T>, launch_params, x, dst, k);
}

// dst = op(x*s0 + b0) [* s1 + b1]: a GGML_OP_SCALE feeding a unary, optionally feeding another scale.
// scale.cu computes `scale * x + bias` and nvcc contracts it to an fma; the same expression here
// contracts the same way, so the fused result is bit-identical to the separate launches.
template <float (*op)(float), bool has_scale_out>
static __global__ void scale_unary_kernel(const float * x, float * dst, const float s0, const float b0, const float s1, const float b1, const int k) {
    ggml_cuda_pdl_lc();
    const int i = blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    ggml_cuda_pdl_sync();
    const float y = op(s0 * x[i] + b0);
    dst[i] = has_scale_out ? s1 * y + b1 : y;
}

template <float (*op)(float)>
static void ggml_cuda_op_scale_unary_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * scale_in, const ggml_tensor * scale_out, ggml_tensor * dst) {
    const ggml_tensor * src0 = scale_in->src[0];

    GGML_ASSERT(src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(src0) && ggml_is_contiguous(dst));

    float s0, b0, s1 = 1.0f, b1 = 0.0f;
    memcpy(&s0, (const float *) scale_in->op_params + 0, sizeof(float));
    memcpy(&b0, (const float *) scale_in->op_params + 1, sizeof(float));
    if (scale_out) {
        memcpy(&s1, (const float *) scale_out->op_params + 0, sizeof(float));
        memcpy(&b1, (const float *) scale_out->op_params + 1, sizeof(float));
    }

    const int k = ggml_nelements(src0);
    const int num_blocks = (k + CUDA_NEG_BLOCK_SIZE - 1) / CUDA_NEG_BLOCK_SIZE;
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params((dim3)num_blocks, CUDA_NEG_BLOCK_SIZE, 0, ctx.stream());
    if (scale_out) {
        ggml_cuda_kernel_launch(scale_unary_kernel<op, true>,  launch_params, (const float *) src0->data, (float *) dst->data, s0, b0, s1, b1, k);
    } else {
        ggml_cuda_kernel_launch(scale_unary_kernel<op, false>, launch_params, (const float *) src0->data, (float *) dst->data, s0, b0, s1, b1, k);
    }
}

void ggml_cuda_op_scale_unary(ggml_backend_cuda_context & ctx, ggml_tensor * scale_in, ggml_tensor * unary, ggml_tensor * scale_out) {
    ggml_tensor * dst = scale_out ? scale_out : unary;
    switch (ggml_get_unary_op(unary)) {
        case GGML_UNARY_OP_SILU:    ggml_cuda_op_scale_unary_impl<op_silu>   (ctx, scale_in, scale_out, dst); break;
        case GGML_UNARY_OP_SIGMOID: ggml_cuda_op_scale_unary_impl<op_sigmoid>(ctx, scale_in, scale_out, dst); break;
        default: GGML_ABORT("unsupported unary op for scale fusion");
    }
}

template <float (*op)(float), typename T>
static __device__ __forceinline__ void unary_op_kernel_strided_body(
        const T * x, T * dst, const int k,
        const int64_t ne00, const int64_t ne01, const int64_t ne02,
        const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
        const size_t nb0,  const size_t nb1,  const size_t nb2,  const size_t nb3) {
    ggml_cuda_pdl_lc();
    const int i = blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    int64_t rem = i;
    const int64_t i0 = rem % ne00; rem /= ne00;
    const int64_t i1 = rem % ne01; rem /= ne01;
    const int64_t i2 = rem % ne02;
    const int64_t i3 = rem / ne02;
    const size_t src_byte_offset = i0 * nb00 + i1 * nb01 + i2 * nb02 + i3 * nb03;
    const size_t dst_byte_offset = i0 * nb0  + i1 * nb1  + i2 * nb2  + i3 * nb3;
    const T * src_ptr = (const T *)((const char *)x   + src_byte_offset);
          T * dst_ptr = (      T *)((      char *)dst + dst_byte_offset);

    ggml_cuda_pdl_sync();
    *dst_ptr = ggml_cuda_cast<T>(op(ggml_cuda_cast<float>(*src_ptr)));
}

template <float (*op)(float), typename T>
static __global__ void unary_op_kernel_strided(
        const T * x, T * dst, const int k,
        const int64_t ne00, const int64_t ne01, const int64_t ne02,
        const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
        const size_t nb0,  const size_t nb1,  const size_t nb2,  const size_t nb3,
        const ggml_aql_chain_rec aql_rec = ggml_aql_chain_rec{}) {
    ggml_aql_chain_wait(aql_rec);
    unary_op_kernel_strided_body<op, T>(x, dst, k, ne00, ne01, ne02, nb00, nb01, nb02, nb03, nb0, nb1, nb2, nb3);
    ggml_aql_chain_done(aql_rec);
}

template <float (*op)(float), typename T>
static void unary_cuda_strided(
        const T * x, T * dst, const int k,
        const int64_t ne00, const int64_t ne01, const int64_t ne02,
        const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
        const size_t nb0,  const size_t nb1,  const size_t nb2,  const size_t nb3,
        cudaStream_t stream) {
    const int num_blocks = (k + CUDA_NEG_BLOCK_SIZE - 1) / CUDA_NEG_BLOCK_SIZE;
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params((dim3)num_blocks, CUDA_NEG_BLOCK_SIZE, 0, stream);
    ggml_cuda_kernel_launch(unary_op_kernel_strided<op, T>, launch_params,
        x, dst, k, ne00, ne01, ne02, nb00, nb01, nb02, nb03, nb0, nb1, nb2, nb3);
}

template <float (*op)(float)>
void ggml_cuda_op_unary(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const void * src0_d = src0->data;
    void * dst_d = dst->data;

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16);
    GGML_ASSERT(src0->type == dst->type);
    GGML_ASSERT(ggml_are_same_shape(src0, dst));

    if (ggml_is_contiguous(src0) && ggml_is_contiguous(dst)) {
        if (src0->type == GGML_TYPE_F16) {
            unary_cuda<op>((const half *)src0_d, (half *)dst_d, ggml_nelements(src0), stream);
        } else if (src0->type == GGML_TYPE_BF16) {
            unary_cuda<op>((const nv_bfloat16 *)src0_d, (nv_bfloat16 *)dst_d, ggml_nelements(src0), stream);
        } else {
            unary_cuda<op>((const float *)src0_d, (float *)dst_d, ggml_nelements(src0), stream);
        }
    } else {
        if (src0->type == GGML_TYPE_F16) {
            unary_cuda_strided<op>((const half *)src0_d, (half *)dst_d, ggml_nelements(src0),
                src0->ne[0], src0->ne[1], src0->ne[2],
                src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
                dst->nb[0],  dst->nb[1],  dst->nb[2],  dst->nb[3], stream);
        } else if (src0->type == GGML_TYPE_BF16) {
            unary_cuda_strided<op>((const nv_bfloat16 *)src0_d, (nv_bfloat16 *)dst_d, ggml_nelements(src0),
                src0->ne[0], src0->ne[1], src0->ne[2],
                src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
                dst->nb[0],  dst->nb[1],  dst->nb[2],  dst->nb[3], stream);
        } else {
            unary_cuda_strided<op>((const float *)src0_d, (float *)dst_d, ggml_nelements(src0),
                src0->ne[0], src0->ne[1], src0->ne[2],
                src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
                dst->nb[0],  dst->nb[1],  dst->nb[2],  dst->nb[3], stream);
        }
    }
}

void ggml_cuda_op_abs(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_abs>(ctx, dst);
}

void ggml_cuda_op_sgn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_sgn>(ctx, dst);
}

void ggml_cuda_op_neg(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_neg>(ctx, dst);
}

void ggml_cuda_op_step(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_step>(ctx, dst);
}

void ggml_cuda_op_gelu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_gelu>(ctx, dst);
}

void ggml_cuda_op_gelu_erf(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_gelu_erf>(ctx, dst);
}

void ggml_cuda_op_gelu_quick(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_gelu_quick>(ctx, dst);
}

void ggml_cuda_op_silu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_silu>(ctx, dst);
}

void ggml_cuda_op_tanh(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_tanh>(ctx, dst);
}

void ggml_cuda_op_relu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_relu>(ctx, dst);
}

void ggml_cuda_op_sigmoid(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_sigmoid>(ctx, dst);
}

void ggml_cuda_op_hardsigmoid(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_hardsigmoid>(ctx, dst);
}

void ggml_cuda_op_hardswish(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_hardswish>(ctx, dst);
}

void ggml_cuda_op_exp(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_exp>(ctx, dst);
}

void ggml_cuda_op_sqr(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_sqr>(ctx, dst);
}

void ggml_cuda_op_sqrt(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_sqrt>(ctx, dst);
}

void ggml_cuda_op_sin(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_sin>(ctx, dst);
}

void ggml_cuda_op_cos(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_cos>(ctx, dst);
}

void ggml_cuda_op_log(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_log>(ctx, dst);
}

void ggml_cuda_op_elu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_elu>(ctx, dst);
}

void ggml_cuda_op_floor(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_floor>(ctx, dst);
}

void ggml_cuda_op_ceil(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_ceil>(ctx, dst);
}

void ggml_cuda_op_round(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_round>(ctx, dst);
}

void ggml_cuda_op_trunc(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_trunc>(ctx, dst);
}

void ggml_cuda_op_expm1(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_expm1>(ctx, dst);
}

void ggml_cuda_op_softplus(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_softplus>(ctx, dst);
}
/* gated ops */

template <float (*op)(float), typename T>
static __device__ __forceinline__ void unary_gated_op_kernel_body(const T * x, const T * g, T * dst, const int64_t k, const int64_t n, const int64_t o0, const int64_t o1) {
    ggml_cuda_pdl_lc();
    const int64_t i = int64_t(blockDim.x)*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    // perform base op and multiply with gate (either offset in same tensor or a separate one)
    const int64_t j0 = (i / n) * o0 + (i % n);
    const int64_t j1 = o0 == o1 ? j0 : (i / n) * o1 + (i % n);

    ggml_cuda_pdl_sync();
    dst[i] = ggml_cuda_cast<T>(op(ggml_cuda_cast<float>(x[j0])) * ggml_cuda_cast<float>(g[j1]));
}

template <float (*op)(float), typename T>
static __global__ void unary_gated_op_kernel(const T * x, const T * g, T * dst, const int64_t k, const int64_t n, const int64_t o0, const int64_t o1,
                                             const ggml_aql_chain_rec aql_rec = ggml_aql_chain_rec{}) {
    ggml_aql_chain_wait(aql_rec);
    unary_gated_op_kernel_body<op, T>(x, g, dst, k, n, o0, o1);
    ggml_aql_chain_done(aql_rec);
}

template <float (*op)(float), typename T>
static void unary_gated_cuda(const T * x, const T * g, T * dst, const int64_t k, const int64_t n, const int64_t o0, const int64_t o1, cudaStream_t stream) {
    const int64_t num_blocks = (k + CUDA_GLU_BLOCK_SIZE - 1) / CUDA_GLU_BLOCK_SIZE;
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params((dim3)num_blocks, CUDA_GLU_BLOCK_SIZE, 0, stream);
    ggml_cuda_kernel_launch(unary_gated_op_kernel<op, T>, launch_params, x, g, dst, k, n, o0, o1);
}

template <float (*op)(float)>
void ggml_cuda_op_unary_gated(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    void * src0_d = src0->data;
    void * src1_d = src1 ? src1->data : src0->data;
    const int64_t src0_o = src0->nb[1];
    const int64_t src1_o = src1 ? src1->nb[1] : src0->nb[1];
    void * dst_d = dst->data;
    const int64_t nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(src0->nb[0] == ggml_element_size(src0));
    GGML_ASSERT(ggml_is_contiguous(dst));

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16);
    GGML_ASSERT(src0->type == dst->type);
    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == ggml_nrows(src0));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src1->nb[0] == ggml_element_size(src1));
        GGML_ASSERT(src1->ne[0] == nc);
        GGML_ASSERT(src0->type == src1->type);
    }

    const int32_t swapped = ((const int32_t *) dst->op_params)[1];

    if (src0->type == GGML_TYPE_F16) {
        half * src0_p = (half *) src0_d;
        half * src1_p = (half *) src1_d;

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        unary_gated_cuda<op>(src0_p, src1_p, (half *)dst_d, ggml_nelements(dst), nc, src0_o / sizeof(half), src1_o / sizeof(half), stream);
    } else if (src0->type == GGML_TYPE_BF16) {
        nv_bfloat16 * src0_p = (nv_bfloat16 *) src0_d;
        nv_bfloat16 * src1_p = (nv_bfloat16 *) src1_d;

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        unary_gated_cuda<op>(src0_p, src1_p, (nv_bfloat16 *)dst_d, ggml_nelements(dst), nc, src0_o / sizeof(nv_bfloat16), src1_o / sizeof(nv_bfloat16), stream);
    } else {
        float * src0_p = (float *) src0_d;
        float * src1_p = (float *) src1_d;

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        unary_gated_cuda<op>(src0_p, src1_p, (float *)dst_d, ggml_nelements(dst), nc, src0_o / sizeof(float), src1_o / sizeof(float), stream);
    }
}

void ggml_cuda_op_reglu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary_gated<op_relu>(ctx, dst);
}

void ggml_cuda_op_geglu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary_gated<op_gelu>(ctx, dst);
}

// GGML_HIP_SWIGLU_Q8_1: the shared expert's swiglu output read by its down mat-vec: one block a row writes
// the output and its q8_1 rows (rows padded to MATRIX_ROW_PADDING) into the context's owned buffer
static __global__ void swiglu_q8_1_f32(const float * x, const float * g, float * dst, block_q8_1 * y,
        int nc, int y_row_blocks, int64_t o0, int64_t o1) {
    const int   row = blockIdx.x;
    const int   tid = threadIdx.x;
    const float v   = ggml_cuda_op_silu_single(x[(int64_t) row * o0 + tid]) * g[(int64_t) row * o1 + tid];
    dst[(int64_t) row * nc + tid] = v;
    if (y == nullptr) {
        return;
    }
    const float   amax = warp_reduce_max<32>(fabsf(v));
    const float   d    = amax / 127.0f;
    const int     q    = amax == 0.0f ? 0 : (int) roundf(v / d);
    const int     isum = warp_reduce_sum<32>(q);
    const int64_t ib   = (int64_t) row * y_row_blocks + tid / QK8_1;
    y[ib].qs[tid % QK8_1] = (int8_t) q;
    if ((tid & (QK8_1 - 1)) == 0) {
        y[ib].ds = make_half2(d, d * (float) isum);
    }
}

void ggml_cuda_op_swiglu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    static const bool off = [] {
        const char * e = getenv("GGML_HIP_SWIGLU_Q8_1");
        return e != nullptr && atoi(e) == 0;
    }();
    if (!off && src1 != nullptr && dst->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 &&
            src1->type == GGML_TYPE_F32 && ggml_is_contiguous(dst) && src0->nb[0] == sizeof(float) &&
            src1->nb[0] == sizeof(float) && src0->nb[1] % sizeof(float) == 0 && src1->nb[1] % sizeof(float) == 0) {
        const int64_t nc    = dst->ne[0];
        const int64_t nrows = ggml_nrows(dst);
        if (nc > 0 && nc <= 1024 && nc % QK8_1 == 0 && nrows > 0 && nrows <= 65535) {
            const int    yrb    = (int) (GGML_PAD(nc, MATRIX_ROW_PADDING) / QK8_1);
            const size_t nbytes = (size_t) nrows * (size_t) yrb * sizeof(block_q8_1);
            ctx.q8_1_owned_put(dst, dst->data, nc, nrows, ctx.curr_stream_no, nbytes);
            block_q8_1 * y = (block_q8_1 *) ctx.q8_1_owned_get(dst, dst->data, nc, nrows, ctx.curr_stream_no);
            swiglu_q8_1_f32<<<(unsigned) nrows, (unsigned) nc, 0, ctx.stream()>>>(
                    (const float *) src0->data, (const float *) src1->data, (float *) dst->data, y,
                    (int) nc, yrb, src0->nb[1] / sizeof(float), src1->nb[1] / sizeof(float));
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    ggml_cuda_op_unary_gated<op_silu>(ctx, dst);
}

void ggml_cuda_op_geglu_erf(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary_gated<op_gelu_erf>(ctx, dst);
}

void ggml_cuda_op_geglu_quick(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary_gated<op_gelu_quick>(ctx, dst);
}

// swiglu_oai

template <typename T>
static __global__ void swiglu_oai_kernel(const T * x, const T * g, T * dst, const int64_t k, const int64_t n, const int64_t o0, const int64_t o1, float alpha, float limit) {
    const int64_t i = int64_t(blockDim.x)*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    // perform base op and multiply with gate (either offset in same tensor or a separate one)
    const int64_t j0 = (i / n) * o0 + (i % n);
    const int64_t j1 = o0 == o1 ? j0 : (i / n) * o1 + (i % n);

    float xi = x[j0];
    float gi = g[j1];

    dst[i] = ggml_cuda_op_swiglu_oai_single(xi, gi, alpha, limit);
}

template <typename T>
static void swiglu_oai_cuda(const T * x, const T * g, T * dst, const int64_t k, const int64_t n, const int64_t o0, const int64_t o1, const float alpha, const float limit, cudaStream_t stream) {
    const int64_t num_blocks = (k + CUDA_GLU_BLOCK_SIZE - 1) / CUDA_GLU_BLOCK_SIZE;
    swiglu_oai_kernel<<<num_blocks, CUDA_GLU_BLOCK_SIZE, 0, stream>>>(x, g, dst, k, n, o0, o1, alpha, limit);
}

void ggml_cuda_op_swiglu_oai(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    void * src0_d = src0->data;
    void * src1_d = src1 ? src1->data : src0->data;
    const int64_t src0_o = src0->nb[1];
    const int64_t src1_o = src1 ? src1->nb[1] : src0->nb[1];
    void * dst_d = dst->data;
    const int64_t nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(src0->nb[0] == ggml_element_size(src0));
    GGML_ASSERT(ggml_is_contiguous(dst));

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);
    GGML_ASSERT(src0->type == dst->type);
    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == ggml_nrows(src0));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src1->nb[0] == ggml_element_size(src1));
        GGML_ASSERT(src1->ne[0] == nc);
        GGML_ASSERT(src0->type == src1->type);
    }

    //const int32_t swapped = ((const int32_t *) dst->op_params)[1];
    const int32_t swapped = ggml_get_op_params_i32(dst, 1);
    const float alpha = ggml_get_op_params_f32(dst, 2);
    const float limit = ggml_get_op_params_f32(dst, 3);

    float * src0_p = (float *) src0_d;
    float * src1_p = (float *) src1_d;

    if (!src1) {
        src0_p += swapped ? nc : 0;
        src1_p += swapped ? 0 : nc;
    }

    swiglu_oai_cuda(src0_p, src1_p, (float *)dst_d, ggml_nelements(dst), nc, src0_o / sizeof(float), src1_o / sizeof(float), alpha, limit, stream);
}

// swiglu_clamp

template <typename T>
static __global__ void swiglu_clamp_kernel(const T * gate, const T * up, T * dst, const int64_t k, const int64_t n, const int64_t o0, const int64_t o1, float limit) {
    const int64_t i = int64_t(blockDim.x)*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    const int64_t j0 = (i / n) * o0 + (i % n);
    const int64_t j1 = o0 == o1 ? j0 : (i / n) * o1 + (i % n);

    dst[i] = (T) ggml_cuda_op_swiglu_clamp_single((float) gate[j0], (float) up[j1], limit);
}

template <typename T>
static void swiglu_clamp_cuda(const T * gate, const T * up, T * dst, const int64_t k, const int64_t n, const int64_t o0, const int64_t o1, const float limit, cudaStream_t stream) {
    const int64_t num_blocks = (k + CUDA_GLU_BLOCK_SIZE - 1) / CUDA_GLU_BLOCK_SIZE;
    swiglu_clamp_kernel<<<num_blocks, CUDA_GLU_BLOCK_SIZE, 0, stream>>>(gate, up, dst, k, n, o0, o1, limit);
}

void ggml_cuda_op_swiglu_clamp(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    void * src0_d = src0->data;
    void * src1_d = src1 ? src1->data : src0->data;
    const int64_t src0_o = src0->nb[1];
    const int64_t src1_o = src1 ? src1->nb[1] : src0->nb[1];
    void * dst_d = dst->data;
    const int64_t nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(src0->nb[0] == ggml_element_size(src0));
    GGML_ASSERT(ggml_is_contiguous(dst));

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16);
    GGML_ASSERT(src0->type == dst->type);
    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == ggml_nrows(src0));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src1->nb[0] == ggml_element_size(src1));
        GGML_ASSERT(src1->ne[0] == nc);
        GGML_ASSERT(src0->type == src1->type);
    }

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);
    const float limit = ggml_get_op_params_f32(dst, 3);

    if (src0->type == GGML_TYPE_F16) {
        half * src0_p = (half *) src0_d;
        half * src1_p = (half *) src1_d;

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        swiglu_clamp_cuda(src0_p, src1_p, (half *) dst_d, ggml_nelements(dst), nc, src0_o / sizeof(half), src1_o / sizeof(half), limit, stream);
    } else {
        float * src0_p = (float *) src0_d;
        float * src1_p = (float *) src1_d;

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        swiglu_clamp_cuda(src0_p, src1_p, (float *) dst_d, ggml_nelements(dst), nc, src0_o / sizeof(float), src1_o / sizeof(float), limit, stream);
    }
}

/* CUDA kernel + launcher for xIELU */

template <typename T>
static __global__ void xielu_kernel(const T * x, T * dst, const int k, float alpha_n, float alpha_p, float beta, float eps) {
    const int i = blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    const float xi = ggml_cuda_cast<float>(x[i]);

    const float gate_pos = (xi > 0.0f);
    const float y_pos = alpha_p * xi * xi + beta * xi;
    const float min_v_eps = fminf(xi, eps);
    const float y_neg = (expm1f(min_v_eps) - xi) * alpha_n + beta * xi;
    const float out = gate_pos * y_pos + (1.0f - gate_pos) * y_neg;

    dst[i] = ggml_cuda_cast<T>(out);
}

template <typename T>
static void xielu_cuda(const T * x, T * dst, const int k, float alpha_n, float alpha_p, float beta, float eps, cudaStream_t stream) {
    const int num_blocks = (k + CUDA_XIELU_BLOCK_SIZE) / CUDA_XIELU_BLOCK_SIZE;
    xielu_kernel<<<num_blocks, CUDA_XIELU_BLOCK_SIZE, 0, stream>>>(x, dst, k, alpha_n, alpha_p, beta, eps);
}

void ggml_cuda_op_xielu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const void * src0_d = src0->data;
    void * dst_d = dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous(src0));

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16);
    GGML_ASSERT( dst->type == GGML_TYPE_F32 ||  dst->type == GGML_TYPE_F16 ||  dst->type == GGML_TYPE_BF16);
    GGML_ASSERT(src0->type == dst->type);

    const float alpha_n = ggml_get_op_params_f32(dst, 1);
    const float alpha_p = ggml_get_op_params_f32(dst, 2);
    const float beta    = ggml_get_op_params_f32(dst, 3);
    const float eps     = ggml_get_op_params_f32(dst, 4);

    if (src0->type == GGML_TYPE_F16) {
        xielu_cuda((const half *)src0_d, (half *)dst_d, ggml_nelements(src0), alpha_n, alpha_p, beta, eps, stream);
    } else if (src0->type == GGML_TYPE_BF16) {
        xielu_cuda((const nv_bfloat16 *)src0_d, (nv_bfloat16 *)dst_d, ggml_nelements(src0), alpha_n, alpha_p, beta, eps, stream);
    } else {
        xielu_cuda((const float *)src0_d, (float *)dst_d, ggml_nelements(src0), alpha_n, alpha_p, beta, eps, stream);
    }
}



/* silu_back */

static __device__ __forceinline__ float op_silu_back(float grad, float x) {
    const float s = 1.0f / (1.0f + expf(-x));
    return grad * s * (1.0f + x * (1.0f - s));
}

template <class T>
static __global__ void silu_back_kernel(const T * grad, const T * xf, T * dst, const int k) {
    const int i = blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    dst[i] = (T)op_silu_back((float)grad[i], (float)xf[i]);
}

template <class T>
static void silu_back_cuda(const T * grad, const T * x, T * dst, const int k, cudaStream_t stream) {
    const int num_blocks = (k + CUDA_SILU_BACK_BLOCK_SIZE - 1) / CUDA_SILU_BLOCK_SIZE;
    silu_back_kernel<<<num_blocks, CUDA_SILU_BACK_BLOCK_SIZE, 0, stream>>>(grad, x, dst, k);
}

void ggml_cuda_op_silu_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0]; // input from forward pass
    const ggml_tensor * src1 = dst->src[1]; // grads of forward pass output

    const float * src0_d = (const float *) src0->data;
    const float * src1_d = (const float *) src1->data;
    float       * dst_d  = (float       *) dst->data;

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous(src0));

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16);
    GGML_ASSERT( dst->type == GGML_TYPE_F32 ||  dst->type == GGML_TYPE_F16);
    GGML_ASSERT(src0->type == dst->type);

    if (src0->type == GGML_TYPE_F16) {
        silu_back_cuda((const half *)src0_d, (const half *)src1_d, (half *)dst_d, ggml_nelements(src0), stream);
    } else {
        silu_back_cuda((const float*)src0_d, (const float*)src1_d, (float *)dst_d, ggml_nelements(src0), stream);
    }
}

/* leaky relu */

static __device__ __forceinline__ float op_leaky_relu(float x, const float negative_slope) {
    return fmaxf(x, 0) + fminf(x, 0.0f) * negative_slope;
}

template <class T>
static __global__ void leaky_relu_kernel(const T * x, T * dst, const int k, const float negative_slope) {
    const int i  = blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    dst[i] = (T)op_leaky_relu((float)x[i], negative_slope);
}

template <class T>
static void leaky_relu_cuda(const T * x, T * dst, const int k, const float negative_slope, cudaStream_t stream) {
    const int num_blocks = (k + CUDA_RELU_BLOCK_SIZE - 1) / CUDA_RELU_BLOCK_SIZE;
    leaky_relu_kernel<<<num_blocks, CUDA_RELU_BLOCK_SIZE, 0, stream>>>(x, dst, k, negative_slope);
}

void ggml_cuda_op_leaky_relu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const void * src0_d = src0->data;
    void * dst_d = dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous(src0));

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16);
    GGML_ASSERT( dst->type == GGML_TYPE_F32 ||  dst->type == GGML_TYPE_F16);
    GGML_ASSERT(src0->type == dst->type);

    float negative_slope;
    memcpy(&negative_slope, dst->op_params, sizeof(float));

    if (src0->type == GGML_TYPE_F16) {
        leaky_relu_cuda((const half *)src0_d, (half *)dst_d, ggml_nelements(src0), negative_slope, stream);
    } else {
        leaky_relu_cuda((const float *)src0_d, (float *)dst_d, ggml_nelements(src0), negative_slope, stream);
    }
}

/* fused unary + mul */

template <float (*op)(float)>
static void ggml_cuda_op_unary_mul_impl(ggml_backend_cuda_context & ctx, ggml_tensor * unary_node, ggml_tensor * mul_node) {
    // unary_node: UNARY op applied to unary_node->src[0]
    // mul_node:   MUL(a, b) where one of a/b is unary_node
    // Output goes to mul_node->data

    const ggml_tensor * unary_src = unary_node->src[0];  // input to the unary op
    const ggml_tensor * other_src = (mul_node->src[0] == unary_node) ? mul_node->src[1] : mul_node->src[0];

    GGML_ASSERT(ggml_is_contiguous_1(unary_src));
    GGML_ASSERT(unary_src->nb[0] == ggml_element_size(unary_src));
    GGML_ASSERT(ggml_is_contiguous_1(other_src));
    GGML_ASSERT(other_src->nb[0] == ggml_element_size(other_src));
    GGML_ASSERT(ggml_are_same_shape(unary_src, other_src));

    GGML_ASSERT(unary_src->type == GGML_TYPE_F32 || unary_src->type == GGML_TYPE_F16 || unary_src->type == GGML_TYPE_BF16);
    GGML_ASSERT(unary_src->type == other_src->type);
    GGML_ASSERT(unary_src->type == mul_node->type);

    cudaStream_t stream = ctx.stream();

    const int64_t k  = ggml_nelements(mul_node);
    const int64_t nc = unary_src->ne[0];
    const int64_t unary_stride = unary_src->nb[1];
    const int64_t other_stride = other_src->nb[1];

    if (unary_src->type == GGML_TYPE_F16) {
        unary_gated_cuda<op>((const half *) unary_src->data, (const half *) other_src->data,
                             (half *) mul_node->data, k, nc,
                             unary_stride / sizeof(half), other_stride / sizeof(half), stream);
    } else if (unary_src->type == GGML_TYPE_BF16) {
        unary_gated_cuda<op>((const nv_bfloat16 *) unary_src->data, (const nv_bfloat16 *) other_src->data,
                             (nv_bfloat16 *) mul_node->data, k, nc,
                             unary_stride / sizeof(nv_bfloat16), other_stride / sizeof(nv_bfloat16), stream);
    } else {
        unary_gated_cuda<op>((const float *) unary_src->data, (const float *) other_src->data,
                             (float *) mul_node->data, k, nc,
                             unary_stride / sizeof(float), other_stride / sizeof(float), stream);
    }
}

/* the GDN gate at a speculative verify step: [ADD ->] UNARY -> MUL where the second operand of the
   add and of the mul is a single row broadcast over the token axis, which the same-shape kernel
   above cannot express. The arithmetic and its order are the incumbents' (`k_bin_bcast` add, the
   unary op, then the multiply), so the fused result is bit-identical to the unfused graph. */

template <float (*op)(float)>
static __global__ void unary_add_mul_kernel(const float * x, const float * b, const float * g, float * dst,
        const int64_t k, const int64_t n, const int64_t sx, const int64_t sb, const int64_t sg) {
    ggml_cuda_pdl_lc();
    const int64_t i = int64_t(blockDim.x)*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    // n is the head axis, so a row over the token axis has stride 0 in b and g
    const int64_t r  = i / n;
    const int64_t i0 = i - r*n;

    float v = x[r*sx + i0];
    if (b != nullptr) {
        v = v + b[r*sb + i0];
    }

    ggml_cuda_pdl_sync();
    dst[i] = op(v) * g[r*sg + i0];
}

// the reference of GGML_CUDA_GDN_FUSE_DEBUG: unary_node holds the incumbent op's own output, so only
// the multiply is recomputed here and the two results are compared bit for bit
static __global__ void unary_add_mul_compare_kernel(const float * unary, const float * g, const float * fused,
        const int64_t k, const int64_t n, const int64_t sg, int * bad) {
    const int64_t i = int64_t(blockDim.x)*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    const int64_t r  = i / n;
    const int64_t i0 = i - r*n;

    if (unary[i] * g[r*sg + i0] != fused[i]) {
        atomicAdd(&bad[0], 1);
        atomicMin(&bad[1], (int) i);
    }
}

static bool ggml_cuda_gdn_fuse_debug() {
    static const bool on = getenv("GGML_CUDA_GDN_FUSE_DEBUG") != nullptr;
    return on;
}

template <float (*op)(float)>
static void ggml_cuda_op_unary_add_mul_impl(ggml_backend_cuda_context & ctx, ggml_tensor * add_node,
        ggml_tensor * unary_node, ggml_tensor * mul_node, const char * name) {
    // add_node may be null: then the chain is UNARY -> MUL only
    const bool has_add = add_node != nullptr;

    const ggml_tensor * x_src = has_add ? add_node->src[0] : unary_node->src[0];
    const ggml_tensor * b_src = has_add ? add_node->src[1] : nullptr;
    if (has_add && ggml_are_same_shape(add_node->src[1], add_node)) {
        // either side of the add may be the data operand, the other one is the row
        x_src = add_node->src[1];
        b_src = add_node->src[0];
    }
    const ggml_tensor * g_src = (mul_node->src[0] == unary_node) ? mul_node->src[1] : mul_node->src[0];

    GGML_ASSERT(x_src != nullptr && g_src != nullptr);
    GGML_ASSERT(x_src->type == GGML_TYPE_F32 && g_src->type == GGML_TYPE_F32 && mul_node->type == GGML_TYPE_F32);
    GGML_ASSERT(b_src == nullptr || b_src->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous_1(x_src) && x_src->nb[0] == ggml_type_size(x_src->type));
    GGML_ASSERT(b_src == nullptr || (ggml_is_contiguous_1(b_src) && b_src->nb[0] == ggml_type_size(b_src->type)));
    GGML_ASSERT(ggml_is_contiguous_1(g_src) && g_src->nb[0] == ggml_type_size(g_src->type));
    GGML_ASSERT(ggml_is_contiguous(mul_node));
    GGML_ASSERT(ggml_are_same_shape(unary_node, mul_node));

    cudaStream_t stream = ctx.stream();

    const int64_t k  = ggml_nelements(mul_node);
    const int64_t nc = mul_node->ne[0];
    const int64_t sx = x_src->nb[1] / sizeof(float);
    // a row over the token axis has ne[1] == 1, and its stride must not index the row twice
    const int64_t sb = (b_src != nullptr && b_src->ne[1] != 1) ? (int64_t) (b_src->nb[1] / sizeof(float)) : 0;
    const int64_t sg = g_src->ne[1] != 1 ? (int64_t) (g_src->nb[1] / sizeof(float)) : 0;

    const int64_t num_blocks = (k + CUDA_GLU_BLOCK_SIZE - 1) / CUDA_GLU_BLOCK_SIZE;
    const ggml_cuda_kernel_launch_params launch_params =
        ggml_cuda_kernel_launch_params((dim3) num_blocks, CUDA_GLU_BLOCK_SIZE, 0, stream);
    ggml_cuda_kernel_launch(unary_add_mul_kernel<op>, launch_params,
            (const float *) x_src->data, b_src ? (const float *) b_src->data : nullptr,
            (const float *) g_src->data, (float *) mul_node->data, k, nc, sx, sb, sg);

    if (ggml_cuda_gdn_fuse_debug()) {
        // run the incumbents into their own nodes, then compare: the buffers of a skipped node are
        // still allocated, so the reference can be built and dropped without touching the result
        if (has_add) {
            ggml_cuda_op_add(ctx, add_node);
        }
        ggml_cuda_op_unary<op>(ctx, unary_node);

        static const char dbg_tag = 0;
        int * dbg = (int *) ggml_cuda_ctx_scratch(ctx, "unary add-mul compare", &dbg_tag, 2*sizeof(int));
        cudaMemsetAsync(dbg, 0, sizeof(int), stream);          // bad[0] = count
        cudaMemsetAsync(dbg + 1, 0x7f, sizeof(int), stream);   // bad[1] = first index, a large int

        ggml_cuda_kernel_launch(unary_add_mul_compare_kernel, launch_params,
                (const float *) unary_node->data, (const float *) g_src->data, (const float *) mul_node->data,
                k, nc, sg, dbg);

        int h[2] = {0, 0};
        cudaMemcpyAsync(h, dbg, sizeof(h), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);

        static int n_calls = 0;
        n_calls++;
        if (h[0] != 0 || n_calls <= 8 || n_calls % 256 == 0) {
            GGML_LOG_INFO("gdn-fuse: %s%s %s k=%lld nc=%lld sg=%lld :: %s\n",
                    has_add ? "add+" : "", "unary+mul", name, (long long) k, (long long) nc, (long long) sg,
                    h[0] == 0 ? "IDENTICAL" : "DIFFERENT");
            if (h[0] != 0) {
                GGML_LOG_ERROR("gdn-fuse: %s the fused path differs from the incumbents at %d element(s), first %d\n",
                        name, h[0], h[1]);
            }
        }
    }
}

void ggml_cuda_op_unary_mul_bcast(ggml_backend_cuda_context & ctx, ggml_tensor * unary_node, ggml_tensor * mul_node) {
    switch (ggml_get_unary_op(unary_node)) {
        case GGML_UNARY_OP_SILU:
            ggml_cuda_op_unary_add_mul_impl<op_silu>(ctx, nullptr, unary_node, mul_node, "silu");
            break;
        case GGML_UNARY_OP_SIGMOID:
            ggml_cuda_op_unary_add_mul_impl<op_sigmoid>(ctx, nullptr, unary_node, mul_node, "sigmoid");
            break;
        case GGML_UNARY_OP_SOFTPLUS:
            ggml_cuda_op_unary_add_mul_impl<op_softplus>(ctx, nullptr, unary_node, mul_node, "softplus");
            break;
        default:
            GGML_ABORT("unsupported unary op for the fused unary+mul broadcast");
    }
}

void ggml_cuda_op_add_unary_mul(ggml_backend_cuda_context & ctx, ggml_tensor * add_node,
        ggml_tensor * unary_node, ggml_tensor * mul_node) {
    switch (ggml_get_unary_op(unary_node)) {
        case GGML_UNARY_OP_SILU:
            ggml_cuda_op_unary_add_mul_impl<op_silu>(ctx, add_node, unary_node, mul_node, "silu");
            break;
        case GGML_UNARY_OP_SIGMOID:
            ggml_cuda_op_unary_add_mul_impl<op_sigmoid>(ctx, add_node, unary_node, mul_node, "sigmoid");
            break;
        case GGML_UNARY_OP_SOFTPLUS:
            ggml_cuda_op_unary_add_mul_impl<op_softplus>(ctx, add_node, unary_node, mul_node, "softplus");
            break;
        default:
            GGML_ABORT("unsupported unary op for the fused add+unary+mul");
    }
}

void ggml_cuda_op_unary_mul(ggml_backend_cuda_context & ctx, ggml_tensor * unary_node, ggml_tensor * mul_node) {
    // a row over the token axis is the speculative-decode gate at n_t > 1
    const ggml_tensor * other = (mul_node->src[0] == unary_node) ? mul_node->src[1] : mul_node->src[0];
    if (!ggml_are_same_shape(other, unary_node)) {
        ggml_cuda_op_unary_mul_bcast(ctx, unary_node, mul_node);
        return;
    }
    switch (ggml_get_unary_op(unary_node)) {
        case GGML_UNARY_OP_SILU:
            ggml_cuda_op_unary_mul_impl<op_silu>(ctx, unary_node, mul_node);
            break;
        case GGML_UNARY_OP_SIGMOID:
            ggml_cuda_op_unary_mul_impl<op_sigmoid>(ctx, unary_node, mul_node);
            break;
        case GGML_UNARY_OP_SOFTPLUS:
            ggml_cuda_op_unary_mul_impl<op_softplus>(ctx, unary_node, mul_node);
            break;
        default:
            GGML_ABORT("Unsupported unary op for fused unary+mul");
    }
}

/* fused relu + sqr */

void ggml_cuda_op_relu_sqr(ggml_backend_cuda_context & ctx, ggml_tensor * relu_node, ggml_tensor * sqr_node) {
    const ggml_tensor * src = relu_node->src[0];
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous(src));
    GGML_ASSERT(src->type == GGML_TYPE_F32 || src->type == GGML_TYPE_F16);
    GGML_ASSERT(src->type == sqr_node->type);

    const int k = ggml_nelements(src);
    if (src->type == GGML_TYPE_F16) {
        unary_cuda<op_relu_sqr>((const half *)src->data, (half *)sqr_node->data, k, stream);
    } else {
        unary_cuda<op_relu_sqr>((const float *)src->data, (float *)sqr_node->data, k, stream);
    }
}

// GGML_HIP_SCALE_SILU: the hc_mix chain SCALE (1/hc) -> VIEW (the n_lo rows) -> SILU in one kernel. The
// scaled rows the view drops go to the SCALE output (the inject view reads them), and the q8_1 rows of
// the SILU output go to the context's owned buffer for the hc_up mat-vec (rows padded to MATRIX_ROW_PADDING).
// x and dst_silu may be the same buffer (see the __syncthreads below), so neither is __restrict__
static __global__ void scale_view_silu_f32(
        const float * x, float * dst_silu, float * dst_scale,
        block_q8_1 * __restrict__ y, int n_all, int n_lo, int y_row_blocks, float s) {
    const int     row    = blockIdx.x;
    const int     tid    = threadIdx.x;
    const float * xr     = x + (int64_t) row * n_all;
    const int     n_tail = n_all - n_lo;
    const float   vt     = tid < n_tail ? xr[n_lo + tid] * s : 0.0f;
    const float   v      = tid < n_lo   ? xr[tid] * s       : 0.0f;
    // the SILU output may sit in the buffer of x (dead after the SCALE), so every read is done before any write
    __syncthreads();

    if (tid < n_tail) {
        dst_scale[(int64_t) row * n_all + n_lo + tid] = vt;
    }
    if (tid >= n_lo) {
        return;
    }
    const float o = v / (1.0f + expf(-v));
    dst_silu[(int64_t) row * n_lo + tid] = o;
    if (y == nullptr) {
        return;
    }
    const float   amax = warp_reduce_max<32>(fabsf(o));
    const float   d    = amax / 127.0f;
    const int     q    = amax == 0.0f ? 0 : (int) roundf(o / d);
    const int     isum = warp_reduce_sum<32>(q);
    const int64_t ib   = (int64_t) row * y_row_blocks + tid / QK8_1;
    y[ib].qs[tid % QK8_1] = (int8_t) q;
    if ((tid & (QK8_1 - 1)) == 0) {
        y[ib].ds = make_half2(d, d * (float) isum);
    }
}

bool ggml_cuda_op_scale_view_silu(ggml_backend_cuda_context & ctx, ggml_tensor * scale, ggml_tensor * view, ggml_tensor * unary) {
    const ggml_tensor * x = scale->src[0];
    if (x->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32 || unary->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(x) || !ggml_is_contiguous(unary) || x->ne[2] != 1 || x->ne[3] != 1 ||
            ggml_get_op_params_f32(scale, 1) != 0.0f || view->view_src != scale || view->view_offs != 0 ||
            view->nb[1] != x->nb[1] || unary->ne[0] != view->ne[0] || unary->ne[1] != x->ne[1]) {
        return false;
    }
    const int64_t n_all = x->ne[0];
    const int64_t n_lo  = unary->ne[0];
    const int64_t n_tok = x->ne[1];
    if (n_lo <= 0 || n_lo > 1024 || n_lo % QK8_1 != 0 || n_all < n_lo || n_all - n_lo > n_lo || n_tok <= 0 || n_tok > 65535) {
        return false;
    }
    // the SILU output may sit in the dead SCALE input's buffer: the kernel reads a row before writing it, but
    // only one block per token is safe, so a multi-token graph takes the unfused path
    const char * xb = (const char *) x->data;
    const char * ub = (const char *) unary->data;
    if (n_tok > 1 && xb < ub + ggml_nbytes(unary) && ub < xb + ggml_nbytes(x)) {
        return false;
    }
    const int    yrb    = (int) (GGML_PAD(n_lo, MATRIX_ROW_PADDING) / QK8_1);
    const size_t nbytes = (size_t) n_tok * (size_t) yrb * sizeof(block_q8_1);
    static const bool q81_off = [] {
        const char * e = getenv("GGML_HIP_SCALE_SILU_Q81");
        return e != nullptr && atoi(e) == 0;
    }();
    block_q8_1 * y = nullptr;
    if (!q81_off) {
        ctx.q8_1_owned_put(unary, unary->data, n_lo, n_tok, ctx.curr_stream_no, nbytes);
        y = (block_q8_1 *) ctx.q8_1_owned_get(unary, unary->data, n_lo, n_tok, ctx.curr_stream_no);
    }

    const dim3  grid_dims((unsigned) n_tok, 1, 1);
    const dim3  block_dims((unsigned) n_lo, 1, 1);
    const float s = ggml_get_op_params_f32(scale, 0);
    scale_view_silu_f32<<<grid_dims, block_dims, 0, ctx.stream()>>>(
            (const float *) x->data, (float *) unary->data, (float *) scale->data, y,
            (int) n_all, (int) n_lo, yrb, s);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

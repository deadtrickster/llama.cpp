#include "common-context.cuh"
#include "lim-mask.cuh"

#define CUDA_LIM_MASK_BLOCK_SIZE 256

// one block row per grid.y step, columns over grid.x: res[j, row] = j < lim[row] ? 0 : -inf
template <typename T>
static __global__ void lim_mask_kernel(const char * __restrict__ lim, T * __restrict__ dst, const int64_t n,
        const int64_t ne1, const int64_t ne2, const int64_t nrows,
        const size_t nb1, const size_t nb2, const size_t nb3,
        const size_t nbd1, const size_t nbd2, const size_t nbd3, const T zero, const T ninf) {
    for (int64_t ir = blockIdx.y; ir < nrows; ir += gridDim.y) {
        const int64_t i1 = ir % ne1;
        const int64_t i2 = (ir / ne1) % ne2;
        const int64_t i3 = ir / (ne1*ne2);

        const int64_t l  = *(const int32_t *) (lim + i1*nb1 + i2*nb2 + i3*nb3);
        const int64_t nv = l < 0 ? 0 : (l > n ? n : l);

        T * row = (T *) ((char *) dst + i1*nbd1 + i2*nbd2 + i3*nbd3);
        for (int64_t j = (int64_t) blockIdx.x*blockDim.x + threadIdx.x; j < n; j += (int64_t) blockDim.x*gridDim.x) {
            row[j] = j < nv ? zero : ninf;
        }
    }
}

void ggml_cuda_op_lim_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * lim = dst->src[0];
    GGML_ASSERT(lim->type == GGML_TYPE_I32);
    GGML_ASSERT(dst->nb[0] == ggml_type_size(dst->type));

    cudaStream_t stream = ctx.stream();

    const int64_t n     = dst->ne[0];
    const int64_t nrows = ggml_nrows(dst);

    const int64_t bx = std::min<int64_t>((n + CUDA_LIM_MASK_BLOCK_SIZE - 1)/CUDA_LIM_MASK_BLOCK_SIZE, 64);
    const dim3 grid((unsigned int) bx, (unsigned int) std::min<int64_t>(nrows, 65535));

    switch (dst->type) {
        case GGML_TYPE_F32:
            lim_mask_kernel<<<grid, CUDA_LIM_MASK_BLOCK_SIZE, 0, stream>>>((const char *) lim->data, (float *) dst->data, n,
                dst->ne[1], dst->ne[2], nrows, lim->nb[1], lim->nb[2], lim->nb[3], dst->nb[1], dst->nb[2], dst->nb[3],
                0.0f, -INFINITY);
            break;
        case GGML_TYPE_F16:
            lim_mask_kernel<<<grid, CUDA_LIM_MASK_BLOCK_SIZE, 0, stream>>>((const char *) lim->data, (half *) dst->data, n,
                dst->ne[1], dst->ne[2], nrows, lim->nb[1], lim->nb[2], lim->nb[3], dst->nb[1], dst->nb[2], dst->nb[3],
                __float2half(0.0f), __float2half(-INFINITY));
            break;
        default:
            GGML_ABORT("unsupported type");
    }
}

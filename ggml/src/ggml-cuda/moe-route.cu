#include "moe-route.cuh"
#include "../ggml-moe-route.h"

// [moe-route] one block: the OEA union of all rows in shared memory, then one row per thread
static constexpr int MOE_ROUTE_NT = 256;

static __global__ void __launch_bounds__(MOE_ROUTE_NT) moe_route_kernel(
        const int32_t * __restrict__ cand, const float * __restrict__ probs, void * __restrict__ dst,
        const int n_cand, const int n_rows, const int n_expert, const size_t cand_row, const size_t probs_row,
        const int n_used, const int out, const int oea_keep, const bool oea, const float topp, const int topp_min,
        const bool norm) {
    extern __shared__ uint32_t uni[];
    const int nw = (n_expert + 31) / 32;
    if (oea) {
        for (int i = threadIdx.x; i < nw; i += blockDim.x) {
            uni[i] = 0u;
        }
        __syncthreads();
        for (int i = threadIdx.x; i < n_rows * oea_keep; i += blockDim.x) {
            const int32_t e = cand[(size_t) (i / oea_keep) * cand_row + i % oea_keep];
            if (e >= 0 && e < n_expert) {
                atomicOr(&uni[e >> 5], 1u << (e & 31));
            }
        }
        __syncthreads();
    }
    for (int r = threadIdx.x; r < n_rows; r += blockDim.x) {
        int32_t * ids_out = out == 0 ? (int32_t *) dst + (size_t) r * n_used : nullptr;
        float   * w_out   = out == 1 ? (float   *) dst + (size_t) r * n_used : nullptr;
        ggml_moe_route_row(cand + (size_t) r * cand_row, n_cand, probs + (size_t) r * probs_row, n_expert,
                oea ? uni : nullptr, n_used, oea_keep, topp, topp_min, norm, ids_out, w_out);
    }
}

void ggml_cuda_op_moe_route(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * cand  = dst->src[0];
    const ggml_tensor * probs = dst->src[1];
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int  n_used       = ggml_get_op_params_i32(dst, 0);
    const int  out          = ggml_get_op_params_i32(dst, 1);
    const int  oea_keep     = ggml_get_op_params_i32(dst, 2);
    const int  oea_min_rows = ggml_get_op_params_i32(dst, 3);
    const int  topp_min     = ggml_get_op_params_i32(dst, 4);
    const bool norm         = ggml_get_op_params_i32(dst, 5) != 0;
    const float topp        = ggml_get_op_params_f32(dst, 6);

    const int n_cand   = (int) cand->ne[0];
    const int n_rows   = (int) cand->ne[1];
    const int n_expert = (int) probs->ne[0];
    const bool oea     = oea_keep > 0 && n_rows >= oea_min_rows;
    const size_t smem  = oea ? (size_t) ((n_expert + 31) / 32) * sizeof(uint32_t) : 0;

    moe_route_kernel<<<1, MOE_ROUTE_NT, smem, ctx.stream()>>>((const int32_t *) cand->data, (const float *) probs->data,
        dst->data, n_cand, n_rows, n_expert, cand->nb[1] / sizeof(int32_t), probs->nb[1] / sizeof(float), n_used, out,
        oea_keep, oea, topp, topp_min, norm);
    CUDA_CHECK(cudaGetLastError());
}

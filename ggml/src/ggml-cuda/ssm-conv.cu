#include "common-context.cuh"
#include "common-launch.cuh"
#include "convert.cuh"
#include "ssm-conv.cuh"
#include "hip-aql-chain.cuh"
#include "unary.cuh"

#include <algorithm>

// wv[k] with a run-time k, unrolled so the window stays in registers
template <int N>
static __device__ __forceinline__ float wv_at(const float (&wv)[N], const int k) {
    float v = 0.0f;
#pragma unroll
    for (int m = 0; m < N; ++m) {
        v = m == k ? wv[m] : v;
    }
    return v;
}

// State form of the conv (see ggml_ssm_conv_state): one thread owns one channel of one token chunk.
// Register x[M-1] holds the input column ts+n_p, the K taps and the sliding window stay in registers,
// and the sums keep the tap order of ssm_conv_f32. The window is columns 0..n_p-1 of [past; x]: past
// read through idx when idx is given (channel-major history), or straight from past (time-major state).
// The cells a state store would copy out of the concat are written here, from the same registers.
template <bool apply_silu>
static __global__ void ssm_conv_state_f32(
        const float * src0, const int src0_s1, const int src0_s2,             // x, {C, n_t, n_s}
        const float * src1, const int src1_s1,                                  // w, {K, C}
        const float * src2, const int src2_s0, const int src2_s1, const int src2_s2, // past
        const int   * src3, const int src3_s1,                                  // idx, {n_p, n_s}, or null
        float * dst,                                                            // {C, n_t, n_s}
        float * cell, const int cell_s0, const int cell_s1, const int cell_s2,   // the layout of past
        const int C, const int K, const int n_p, const int n_t, const int n_d, const int n_rows,
        const bool hist) { // channel-major past and cell
    ggml_cuda_pdl_lc();
    constexpr int M = 8;   // widest conv the kernel handles
    constexpr int chunk = 256;

    const int c = blockIdx.x*blockDim.x + threadIdx.x;

    ggml_cuda_pdl_sync();
    if (c >= C) {
        return;
    }

    float w[M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        w[m] = m >= M - K ? src1[c*src1_s1 + m - (M - K)] : 0.0f;
    }

    const int n_chunks = (n_t + chunk - 1)/chunk;
    for (int r = blockIdx.y; r < n_rows; r += gridDim.y) {
        // r indexes the (sequence, chunk) pairs
        const int s  = r / n_chunks;
        const int z  = r - s*n_chunks;
        const int t0 = z*chunk;
        const int t1 = min(t0 + chunk, n_t);

        const float * xc = src0 + c + s*src0_s2;
        float *       yc = dst + (int64_t) s*n_t*C + c;

        // the window columns of [past; x], before anything is written: the cells of a short ubatch
        // keep them, and the cell may be the row past was read from
        // only the first chunk reads it
        float wv[M] = {0.0f};
#pragma unroll
        for (int m = 0; m < M - 1; ++m) {
            if (z == 0 && m < n_p) {
                wv[m] = hist
                    ? src2[c*src2_s0 + (int64_t) src3[m + s*src3_s1]*src2_s1 + s*src2_s2]
                    : src2[m*src2_s0 + c*src2_s1 + s*src2_s2];
            }
        }

        // every cell is written by the thread that read the window: the cell may alias past, and the
        // chunks of one sequence run in different blocks, so a later chunk writing its token cells would
        // race the first chunk's window read. Cell j is column n_p + n_t - n_d + j of [past; x].
        if (z == 0) {
            for (int j = 0; j < n_d; ++j) {
                const int k = n_p + n_t - n_d + j;
                const float v = k < n_p ? wv_at(wv, k) : xc[(int64_t) (k - n_p)*src0_s1];
                const int64_t off = hist ? c*cell_s0 + (int64_t) j*cell_s1 : (int64_t) j*cell_s0 + c*cell_s1;
                cell[off + s*cell_s2] = v;
            }
        }

        float x[M];
#pragma unroll
        for (int m = 0; m < M - 1; ++m) {
            const int j = t0 + m - (M - K);
            x[m] = j < 0 ? 0.0f : j < n_p ? wv[j] : xc[(int64_t) (j - n_p)*src0_s1];
        }

        for (int ts = t0; ts < t1; ++ts) {
            const float xts = xc[(int64_t) ts*src0_s1];
            x[M - 1] = xts;

            float sumf = 0.0f;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                sumf += x[m]*w[m];
            }

            yc[(int64_t) ts*C] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;

#pragma unroll
            for (int m = 0; m < M - 1; ++m) {
                x[m] = x[m + 1];
            }
        }
    }
}

template <bool apply_silu>
static void ssm_conv_state_f32_cuda(
        const float * src0, const int src0_s1, const int src0_s2,
        const float * src1, const int src1_s1,
        const float * src2, const int src2_s0, const int src2_s1, const int src2_s2,
        const int * src3, const int src3_s1,
        float * dst, float * cell, const int cell_s0, const int cell_s1, const int cell_s2,
        const int C, const int K, const int n_p, const int n_t, const int n_d, const int n_s,
        const bool hist, cudaStream_t stream) {
    const int     threads  = 256;
    const int     n_chunks = (n_t + 255) / 256;
    const int64_t n_rows   = (int64_t) n_s*n_chunks;
    const dim3    blocks((C + threads - 1) / threads, (uint32_t) std::min<int64_t>(n_rows, 65535), 1);

    ssm_conv_state_f32<apply_silu><<<blocks, threads, 0, stream>>>(
            src0, src0_s1, src0_s2, src1, src1_s1, src2, src2_s0, src2_s1, src2_s2, src3, src3_s1,
            dst, cell, cell_s0, cell_s1, cell_s2, C, K, n_p, n_t, n_d, (int) n_rows, hist);
}

// T: the type of the input and the result, the weights and the bias are F32
template <typename T, bool apply_silu, size_t split_d_inner, size_t d_conv>
static __global__ void ssm_conv(const T * src0_ptr, const float * src1_ptr,
                                const float * bias_ptr,
                                const int src0_nb0, const int src0_nb1, const int src0_nb2, const int src1_nb1,
                                T * dst_ptr, const int dst_nb0, const int dst_nb1, const int dst_nb2,
                                const int64_t n_t) {
    ggml_cuda_pdl_lc();
    const T     * GGML_CUDA_RESTRICT src0 = src0_ptr;
    const float * GGML_CUDA_RESTRICT src1 = src1_ptr;
    const float * GGML_CUDA_RESTRICT bias = bias_ptr;
    T           * GGML_CUDA_RESTRICT dst  = dst_ptr;
    GGML_UNUSED(src0_nb0);
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;

    const T *     x_block = (const T *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    T *           y_block = (T *) ((char *) dst + bidx * dst_nb2 + bidy * split_d_inner * dst_nb0);

    const int stride_x = src0_nb1 / sizeof(T);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(T);

    float x[d_conv] = { 0.0f };
    float w[d_conv] = { 0.0f };

    ggml_cuda_pdl_sync();
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    for (int64_t i = 0; i < n_t; i++) {
        float sumf = 0.0f;

        if (i == 0) {
            for (size_t j = 0; j < d_conv; j++) {
                x[j] = ggml_cuda_cast<float>(x_block[tid * stride_x + j]);
            }
        } else {
            x[(i - 1) % d_conv] = ggml_cuda_cast<float>(x_block[tid * stride_x + i + d_conv - 1]);
        }

#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += x[(i + j) % d_conv] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = ggml_cuda_cast<T>(apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf);
    }
}

template <typename T, bool apply_silu, size_t split_d_inner, size_t d_conv, int64_t split_n_t>
static __global__ void ssm_conv_long_token(const T * __restrict__ src0, const float * __restrict__ src1,
                                           const float * __restrict__ bias,
                                           const int src0_nb0, const int src0_nb1, const int src0_nb2,
                                           const int src1_nb1, T * __restrict__ dst, const int dst_nb0,
                                           const int dst_nb1, const int dst_nb2, const int64_t n_t) {
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;
    const int bidz = blockIdx.z;

    const T *     x_block = (const T *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1 +
                                         bidz * split_n_t * src0_nb0);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    T *           y_block =
        (T *) ((char *) dst + bidx * dst_nb2 + bidz * split_n_t * dst_nb1 + bidy * split_d_inner * dst_nb0);

    const int stride_x = src0_nb1 / sizeof(T);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(T);

    const int64_t local_n_t = min(split_n_t, n_t - bidz * split_n_t);
    const int     n_cols    = d_conv - 1 + split_n_t;

    extern __shared__ float smem[];

    constexpr int load_cols   = d_conv - 1 + split_n_t;
    constexpr int total_elems = split_d_inner * load_cols;
    int row = tid / load_cols;
    int col = tid % load_cols;
#pragma unroll
    for (int idx = 0; idx < total_elems; idx += split_d_inner) {
        if (row < (int)split_d_inner) {
            smem[row * n_cols + col] = ggml_cuda_cast<float>(x_block[row * stride_x + col]);
        }

        col += split_d_inner;
        row += col / load_cols;
        col  = col % load_cols;
        if ((size_t) idx >= total_elems - tid - split_d_inner) {
            break;
        }
    }
    __syncthreads();

    // Load weights into registers (done once, small)
    float w[d_conv] = { 0.0f };
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    // Compute from shared memory
    for (int64_t i = 0; i < local_n_t; i++) {
        float sumf = 0.0f;
#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += smem[tid * n_cols + i + j] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = ggml_cuda_cast<T>(apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf);
    }
}

// the arithmetic of ssm_conv<T, true, ...>, column k of [window | x] is read from where it is stored
// the window is rounded to T as the copy of the state to T does
static constexpr int64_t conv_state_seg = 64;

template <typename T, size_t split_d_inner, size_t d_conv>
static __device__ __forceinline__ void ssm_conv_state_body(const ggml_cuda_ssm_conv_state<T> args, const float * w_ptr, const int src1_nb1,
                                      T * dst, const int dst_nb1, const int dst_nb2, const int64_t n_t) {
    ggml_cuda_pdl_lc();
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;

    const int64_t t_begin = (int64_t) blockIdx.z * conv_state_seg;
    const int64_t t_end   = min(n_t, t_begin + conv_state_seg);
    if (t_begin >= n_t) {
        return;
    }

    const int64_t c = (int64_t) bidy * split_d_inner + tid;

    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(T);

    const float * w_block = w_ptr + bidy * split_d_inner * stride_w;
    T *           y_block = (T *) ((char *) dst + bidx * dst_nb2) + bidy * split_d_inner;
    const float * s_seq   = args.state + bidx * args.state_ss + c * args.state_sc;
    const T *     x_seq   = args.x + bidx * args.x_ss + c;

    float x[d_conv] = { 0.0f };
    float w[d_conv] = { 0.0f };

    ggml_cuda_pdl_sync();
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    // only tile 0 reads window columns, and reads them before writing the state store
    float win[d_conv - 1];
    if (t_begin == 0) {
#pragma unroll
        for (size_t j = 0; j < d_conv - 1; j++) {
            const int64_t jc = args.cols ? args.cols[bidx * args.cols_ss + j] : j;
            win[j] = ggml_cuda_cast<float>(ggml_cuda_cast<T>(s_seq[jc * args.state_sj]));
        }
    }

    const auto col = [&](const int64_t k) -> float {
        return k < (int64_t) d_conv - 1 ? win[k] : ggml_cuda_cast<float>(x_seq[(k - ((int64_t) d_conv - 1)) * args.x_st]);
    };

    const float b = 0.0f;

    for (int64_t i = t_begin; i < t_end; i++) {
        float sumf = 0.0f;

        if (i == t_begin) {
            for (size_t j = 0; j < d_conv; j++) {
                x[(i + j) % d_conv] = col(i + j);
            }
        } else {
            x[(i - 1) % d_conv] = col(i + d_conv - 1);
        }

#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += x[(i + j) % d_conv] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = ggml_cuda_cast<T>(ggml_cuda_op_silu_single(sumf));
    }

    if (t_begin > 0) {
        return;
    }
    float *       store = args.store + bidx * args.store_ss + c * args.store_sc;
    const int64_t first = (int64_t) d_conv - 1 + n_t - args.n_dst;
    for (int64_t k = 0; k < args.n_dst; k++) {
        store[k * args.store_sj] = col(first + k);
    }
}

template <typename T, size_t split_d_inner, size_t d_conv>
static __global__ void ssm_conv_state(const ggml_cuda_ssm_conv_state<T> args, const float * w_ptr, const int src1_nb1,
                                      T * dst, const int dst_nb1, const int dst_nb2, const int64_t n_t,
                                      const ggml_aql_chain_rec aql_rec = ggml_aql_chain_rec{}) {
    ggml_aql_chain_wait(aql_rec);
    ssm_conv_state_body<T, split_d_inner, d_conv>(args, w_ptr, src1_nb1, dst, dst_nb1, dst_nb2, n_t);
    ggml_aql_chain_done(aql_rec);
}

template <typename T>
void ggml_cuda_op_ssm_conv_state(ggml_backend_cuda_context & ctx, const ggml_cuda_ssm_conv_state<T> & args, const ggml_tensor * conv_w, ggml_tensor * silu_dst) {
    const int64_t nc  = conv_w->ne[0];
    const int64_t nr  = silu_dst->ne[0];
    const int64_t n_t = silu_dst->ne[1];
    const int64_t n_s = silu_dst->ne[2];

    const int threads = 128;

    GGML_ASSERT(nc == 4 && nr % threads == 0);
    GGML_ASSERT(args.n_dst >= 1 && args.n_dst <= nc - 1 + n_t);
    GGML_ASSERT(n_t <= conv_state_seg || args.n_dst <= n_t);
    GGML_ASSERT(conv_w->type == GGML_TYPE_F32 && conv_w->nb[0] == sizeof(float));
    GGML_ASSERT(silu_dst->nb[0] == sizeof(T));

    const dim3 blocks(n_s, nr / threads, (n_t + conv_state_seg - 1) / conv_state_seg);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks, threads, 0, ctx.stream());
    ggml_cuda_kernel_launch(ssm_conv_state<T, threads, 4>, launch_params, args, (const float *) conv_w->data, (int) conv_w->nb[1],
                            (T *) silu_dst->data, (int) silu_dst->nb[1], (int) silu_dst->nb[2], n_t);
}

template void ggml_cuda_op_ssm_conv_state<float>(ggml_backend_cuda_context &, const ggml_cuda_ssm_conv_state<float> &, const ggml_tensor *, ggml_tensor *);
template void ggml_cuda_op_ssm_conv_state<nv_bfloat16>(ggml_backend_cuda_context &, const ggml_cuda_ssm_conv_state<nv_bfloat16> &, const ggml_tensor *, ggml_tensor *);

template <typename T, bool apply_silu>
static void ssm_conv_cuda(const T * src0, const float * src1, const float * bias, const int src0_nb0, const int src0_nb1,
                          const int src0_nb2, const int src1_nb1, T * dst, const int dst_nb0, const int dst_nb1,
                          const int dst_nb2, const int64_t nc, const int64_t nr, const int64_t n_t,
                          const int64_t n_s, cudaStream_t stream) {
    const int threads = 128;
    GGML_ASSERT(nr % threads == 0);

    auto launch_kernel = [&](auto NC) {
        constexpr int kNC = decltype(NC)::value;
        if (n_t <= 32) {
            const dim3 blocks(n_s, (nr + threads - 1) / threads, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks, threads, 0, stream);
            ggml_cuda_kernel_launch(ssm_conv<T, apply_silu, threads, kNC>, launch_params, src0, src1, bias, src0_nb0, src0_nb1,
                                                                        src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t);
        } else {
            const int64_t split_n_t = 32;
            dim3          blocks(n_s, (nr + threads - 1) / threads, (n_t + split_n_t - 1) / split_n_t);
            const size_t  smem_size = threads * (kNC - 1 + split_n_t) * sizeof(float);
            ssm_conv_long_token<T, apply_silu, threads, kNC, split_n_t><<<blocks, threads, smem_size, stream>>>(
                src0, src1, bias, src0_nb0, src0_nb1, src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t);
        }
    };

    switch (nc) {
        case 2:  launch_kernel(std::integral_constant<int, 2 >{}); break;
        case 3:  launch_kernel(std::integral_constant<int, 3 >{}); break;
        case 4:  launch_kernel(std::integral_constant<int, 4 >{}); break;
        case 5:  launch_kernel(std::integral_constant<int, 5 >{}); break;
        case 7:  launch_kernel(std::integral_constant<int, 7 >{}); break;
        case 9:  launch_kernel(std::integral_constant<int, 9 >{}); break;
        case 15: launch_kernel(std::integral_constant<int, 15>{}); break;
        default: GGML_ABORT("Only support kernel sizes 2, 3, 4, 5, 7, 9, 15 right now.");
    }
}

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node, ggml_tensor * silu_dst) {
    if (dst->src[2] != nullptr) {
        // state form: x, past and the state cells are read and written in place (ggml_ssm_conv_state)
        GGML_ASSERT(bias_add_node == nullptr);   // the form has no fused channel-wise bias

        const struct ggml_tensor * src0 = dst->src[0];  // x, {d_inner, n_t, n_s}
        const struct ggml_tensor * src1 = dst->src[1];  // conv1d.weight, {d_conv, d_inner}
        const struct ggml_tensor * src2 = dst->src[2];  // past, time-major or channel-major with idx
        const struct ggml_tensor * src3 = dst->src[3];  // idx, the window columns per sequence, or null
        struct ggml_tensor *       src4 = dst->src[4];  // cell, the state store, {d_inner, n_d, n_s}

        const bool fuse_silu = silu_dst != nullptr;
        const struct ggml_tensor * out = fuse_silu ? silu_dst : dst;

        const int64_t C   = src1->ne[1];
        const int64_t K   = src1->ne[0];
        const int64_t n_t = out->ne[1];
        const int64_t n_s = out->ne[2];
        const int64_t n_p = ggml_get_op_params_i32(dst, 0);
        const bool    hist = src3 != nullptr;
        const int64_t n_d = hist ? src4->ne[1] : src4->ne[0];

        GGML_ASSERT(src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                    src2->type == GGML_TYPE_F32 && src4->type == GGML_TYPE_F32);
        GGML_ASSERT(src3 == nullptr || src3->type == GGML_TYPE_I32);
        GGML_ASSERT(out->type == GGML_TYPE_F32);
        GGML_ASSERT(out->ne[0] == C && dst->ne[1] == n_t && dst->ne[2] == n_s);
        GGML_ASSERT(src0->nb[0] == sizeof(float) && src1->nb[0] == sizeof(float) &&
                    src2->nb[0] == sizeof(float) && src4->nb[0] == sizeof(float));
        GGML_ASSERT(K >= 2 && K <= 8 && n_p == K - 1);
        GGML_ASSERT(n_d >= 1 && n_d <= n_p + n_t);
        GGML_ASSERT(ggml_is_contiguous(out));

        // one line per variant, so a log proves the fused conv+silu path ran and not a fallback
        static bool logged[2] = {false, false};
        if (!logged[fuse_silu ? 1 : 0]) {
            logged[fuse_silu ? 1 : 0] = true;
            GGML_LOG_INFO("ssm_conv: direct state kernel (%s past, n_p = %d, n_d = %d, silu %s)\n",
                    hist ? "channel-major history+idx" : "time-major", (int) n_p, (int) n_d,
                    fuse_silu ? "fused" : "not fused");
        }

        const float * src0_d = (const float *) src0->data;
        const float * src1_d = (const float *) src1->data;
        const float * src2_d = (const float *) src2->data;
        const int   * src3_d = hist ? (const int *) src3->data : nullptr;
        float *       dst_d  = (float *) out->data;
        float *       cell_d = (float *) src4->data;
        cudaStream_t  stream = ctx.stream();

        const int src0_s1  = src0->nb[1]/sizeof(float);
        const int src0_s2  = src0->nb[2]/sizeof(float);
        const int src1_s1  = src1->nb[1]/sizeof(float);
        const int src2_s0  = src2->nb[0]/sizeof(float);
        const int src2_s1  = src2->nb[1]/sizeof(float);
        const int src2_s2  = src2->nb[2]/sizeof(float);
        const int src3_s1  = hist ? src3->nb[1]/sizeof(int32_t) : 0;
        const int cell_s0  = src4->nb[0]/sizeof(float);
        const int cell_s1  = src4->nb[1]/sizeof(float);
        const int cell_s2  = src4->nb[2]/sizeof(float);

        if (fuse_silu) {
            ssm_conv_state_f32_cuda<true>(src0_d, src0_s1, src0_s2, src1_d, src1_s1,
                    src2_d, src2_s0, src2_s1, src2_s2, src3_d, src3_s1,
                    dst_d, cell_d, cell_s0, cell_s1, cell_s2, C, K, n_p, n_t, n_d, n_s, hist, stream);
        } else {
            ssm_conv_state_f32_cuda<false>(src0_d, src0_s1, src0_s2, src1_d, src1_s1,
                    src2_d, src2_s0, src2_s1, src2_s2, src3_d, src3_s1,
                    dst_d, cell_d, cell_s0, cell_s1, cell_s2, C, K, n_p, n_t, n_d, n_s, hist, stream);
        }
        return;
    }

    const struct ggml_tensor * src0 = dst->src[0];  // conv_x
    const struct ggml_tensor * src1 = dst->src[1];  // conv1d.weight
    const bool fuse_bias = bias_add_node != nullptr;
    const bool fuse_silu = silu_dst != nullptr;

    // bias always comes with silu.
    GGML_ASSERT(!fuse_bias || fuse_silu);

    // The bias (when fused) is the non-conv operand of the ADD node.
    const struct ggml_tensor * bias = fuse_bias ? (bias_add_node->src[0] == dst ? bias_add_node->src[1] : bias_add_node->src[0]) : nullptr;

    // When fusing, write to silu_dst (the node downstream references).
    const struct ggml_tensor * out = fuse_silu ? silu_dst : dst;

    const int64_t nc  = src1->ne[0];                // d_conv
    const int64_t nr  = src0->ne[1];                // d_inner
    const int64_t n_t = out->ne[1];                 // tokens per sequence
    const int64_t n_s = out->ne[2];                 // number of sequences in the batch

    GGML_ASSERT(out->ne[0] == nr);
    GGML_ASSERT(src0->nb[0] == ggml_element_size(src0));
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    GGML_ASSERT(src0->nb[1] == src0->ne[0] * ggml_element_size(src0));

    const float * src1_d = (const float *) src1->data;
    const float * bias_d = fuse_bias ? (const float *) bias->data : nullptr;
    cudaStream_t  stream = ctx.stream();

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(out->type == src0->type);
    if (fuse_bias) {
        GGML_ASSERT(bias->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_is_contiguous(bias));
        GGML_ASSERT(ggml_nelements(bias) == nr);
    }

    auto launch = [&](auto type_tag) {
        using T = decltype(type_tag);
        const T * src0_d = (const T *) src0->data;
        T *       dst_d  = (T *) out->data;
        if (fuse_silu) {
            ssm_conv_cuda<T, true>(src0_d, src1_d, bias_d, src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], dst_d, out->nb[0], out->nb[1],
                                   out->nb[2], nc, nr, n_t, n_s, stream);
        } else {
            ssm_conv_cuda<T, false>(src0_d, src1_d, bias_d, src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], dst_d, out->nb[0], out->nb[1],
                                    out->nb[2], nc, nr, n_t, n_s, stream);
        }
    };

    switch (src0->type) {
        case GGML_TYPE_F32:  launch(float{});       break;
        case GGML_TYPE_BF16: launch(nv_bfloat16{}); break;
        default: GGML_ABORT("unsupported type %s", ggml_type_name(src0->type));
    }
}

// [gdn-inproj-conv] one thread per channel per span: rows t0..t0+2 from the window before them, and in the first span
// the cells, written after the window is read because a cell may be the row past is read from
static __global__ void ssm_conv_edges_f32(const ggml_cuda_conv_edges e, const float * raw, const int64_t ldr, float * out) {
    const int64_t c  = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    const int64_t t0 = (int64_t) blockIdx.y*GGML_CUDA_CONV_EDGE_SPAN;
    if (c >= e.C) {
        return;
    }
    const float * w = e.w + c*e.ws;

    // columns t0 - 3 .. t0 + 2 of [past; x]
    float v[6];
#pragma unroll
    for (int m = 0; m < 3; ++m) {
        if (t0 == 0) {
            v[m] = e.idx ? e.past[c*e.past_s0 + (int64_t) e.idx[m]*e.past_s1] : e.past[m*e.past_s0 + c*e.past_s1];
        } else {
            v[m] = raw[(t0 - 3 + m)*ldr + c];
        }
        v[3 + m] = t0 + m < e.n_t ? raw[(t0 + m)*ldr + c] : 0.0f;
    }
#pragma unroll
    for (int z = 0; z < 3; ++z) {
        if (t0 + z < e.n_t) {
            out[(t0 + z)*e.C + c] = ggml_cuda_conv4_silu(v[z], v[z + 1], v[z + 2], v[z + 3], w[0], w[1], w[2], w[3]);
        }
    }

    if (t0 == 0) {
        for (int64_t j = 0; j < e.n_d; ++j) {
            const int64_t k   = 3 + e.n_t - e.n_d + j;
            const float   val = k < 3 ? v[k] : raw[(k - 3)*ldr + c];
            e.cell[e.idx ? c*e.cell_s0 + j*e.cell_s1 : j*e.cell_s0 + c*e.cell_s1] = val;
        }
    }
}

const char * ggml_cuda_conv_edges_from(const ggml_tensor * conv, ggml_cuda_conv_edges & e) {
    if (conv->op != GGML_OP_SSM_CONV || conv->src[2] == nullptr) {
        return "not the state form";
    }
    const ggml_tensor * x    = conv->src[0];
    const ggml_tensor * w    = conv->src[1];
    const ggml_tensor * past = conv->src[2];
    const ggml_tensor * idx  = conv->src[3];
    const ggml_tensor * cell = conv->src[4];
    const bool hist = idx != nullptr;
    if (w->ne[0] != 4 || ggml_get_op_params_i32(conv, 0) != 3) {
        return "not 4 taps";
    }
    if (x->ne[2] != 1) {
        return "more than one sequence";
    }
    if (x->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || past->type != GGML_TYPE_F32 || cell->type != GGML_TYPE_F32 ||
            (hist && idx->type != GGML_TYPE_I32)) {
        return "types";
    }
    if (w->nb[0] != sizeof(float) || past->nb[0] != sizeof(float) || cell->nb[0] != sizeof(float)) {
        return "strides";
    }
    e.w       = (const float *) w->data;
    e.ws      = w->nb[1]/sizeof(float);
    e.past    = (const float *) past->data;
    e.past_s0 = past->nb[0]/sizeof(float);
    e.past_s1 = past->nb[1]/sizeof(float);
    e.idx     = hist ? (const int32_t *) idx->data : nullptr;
    e.cell    = (float *) cell->data;
    e.cell_s0 = cell->nb[0]/sizeof(float);
    e.cell_s1 = cell->nb[1]/sizeof(float);
    e.C       = w->ne[1];
    e.n_t     = x->ne[1];
    e.n_d     = hist ? cell->ne[1] : cell->ne[0];
    if (e.n_d < 1 || e.n_d > 3 || e.n_t < GGML_CUDA_CONV_EDGE_SPAN) {
        return "cells beyond the last 3 rows, or a short ubatch";
    }
    return nullptr;
}

void ggml_cuda_conv_edges_run(const ggml_cuda_conv_edges & e, const float * raw, int64_t ldr, float * out, cudaStream_t stream) {
    const int threads = 128;
    const dim3 blocks((unsigned) ((e.C + threads - 1)/threads), (unsigned) ((e.n_t + GGML_CUDA_CONV_EDGE_SPAN - 1)/GGML_CUDA_CONV_EDGE_SPAN), 1);
    ssm_conv_edges_f32<<<blocks, threads, 0, stream>>>(e, raw, ldr, out);
}

void ggml_cuda_conv_edges_ref(const ggml_cuda_conv_edges & e, const float * x, int64_t ldx, float * out, float * cell, cudaStream_t stream) {
    const bool hist = e.idx != nullptr;
    // ssm_conv_state_f32 takes past as (channel, column) strides in its own argument order
    const int p_s0 = (int) e.past_s0, p_s1 = (int) e.past_s1;
    ssm_conv_state_f32_cuda<true>(x, (int) ldx, (int) (ldx*e.n_t), e.w, (int) e.ws,
            e.past, p_s0, p_s1, 0, e.idx, 0,
            out, cell, (int) e.cell_s0, (int) e.cell_s1, 0,
            (int) e.C, 4, 3, (int) e.n_t, (int) e.n_d, 1, hist, stream);
}

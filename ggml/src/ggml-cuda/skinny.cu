#include "skinny.cuh"
#include "skinny-reduce.cuh"

#include "common-math.cuh"
#include "common-reduce.cuh"
#include "fusion.cuh"
#include "quantize.cuh"
#include "topk-moe.cuh"
#include "topk-moe-row.cuh"

#include <algorithm>
#include <cinttypes>
#include <cstdlib>
#include <string>

// one warp per SK_R weight rows, SK_WARPS warps: a block takes SK_ROWS rows of a K slice and MT src1 columns
static constexpr int SK_WARPS = 8;
static constexpr int SK_R     = 2;
static constexpr int SK_ROWS  = SK_WARPS*SK_R;
static constexpr int SK_KCQ   = 32;  // q8_0 blocks per K chunk, one per lane
static constexpr int SK_KCF   = 256; // float K values per chunk, 8 per lane

// GGML_HIP_<name> on HIP builds, GGML_CUDA_<name> on CUDA builds
static int sk_env(const char * name, int def) {
#if defined(GGML_USE_HIP)
    const std::string key = std::string("GGML_HIP_") + name;
#else
    const std::string key = std::string("GGML_CUDA_") + name;
#endif
    const char * e = getenv(key.c_str());
    return e != nullptr ? atoi(e) : def;
}

// GGML_HIP_SKINNY_BLOCKS (default 32): blocks a product aims for before it splits K; it sets the K split, so a
// change moves the result bits, never per call
static int sk_target_blocks() {
    static const int v = std::max(1, sk_env("SKINNY_BLOCKS", 32));
    return v;
}

static int sk_nsplit(int64_t nrows, int64_t nchunks) {
    const int64_t row_blocks = (nrows + SK_ROWS - 1) / SK_ROWS;
    int64_t nsplit = std::max<int64_t>(1, (sk_target_blocks() + row_blocks - 1) / row_blocks);
    nsplit = std::min(std::min(nsplit, nchunks), (int64_t) 16);
    const int64_t per = (nchunks + nsplit - 1) / nsplit;
    return (int) ((nchunks + per - 1) / per);
}

int ggml_cuda_skinny_q8_0_nsplit(int64_t nrows, int64_t nblocks_k) {
    return sk_nsplit(nrows, (nblocks_k + SK_KCQ - 1) / SK_KCQ);
}

// the block's [MT][SK_ROWS] results, written column by column so that a column's rows are contiguous
template <int MT>
static __device__ __forceinline__ void sk_store(const float (&res)[MT][SK_ROWS], float * __restrict__ out, const int64_t sd,
        const int r_base, const int nrows, const int c0, const int ncols, const int z, const int nsplit) {
    for (int e = threadIdx.x; e < MT*SK_ROWS; e += blockDim.x) {
        const int t = e / SK_ROWS;
        const int r = r_base + e % SK_ROWS;
        if (r < nrows && c0 + t < ncols) {
            if (nsplit == 1) {
                out[(int64_t) (c0 + t)*sd + r] = res[t][e % SK_ROWS];
            } else {
                out[((int64_t) z*ncols + c0 + t)*nrows + r] = res[t][e % SK_ROWS];
            }
        }
    }
}

// columns 8G .. 8G + 7 of a chunk, then the next 8: a scheduling barrier between the groups keeps the compiler from
// hoisting all MT columns' LDS reads at once (MT 32 spilled)
template <int MT, int G>
static __device__ __forceinline__ void sk_q8_cols(const int (&qy)[MT][8][SK_KCQ], const float (&dy)[MT][SK_KCQ],
        const int (&qw)[SK_R][8], const float (&dw)[SK_R], float (&acc)[SK_R*MT], const int lane) {
    if constexpr (G*8 < MT) {
#pragma unroll
        for (int tt = 0; tt < 8; ++tt) {
            const int t = G*8 + tt;
            int y[8];
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                y[w] = qy[t][w][lane];
            }
            const float d = dy[t][lane];
#pragma unroll
            for (int i = 0; i < SK_R; ++i) {
                int s = 0;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    s = ggml_cuda_dp4a(qw[i][w], y[w], s);
                }
                acc[i*MT + t] += (dw[i]*d) * (float) s;
            }
        }
#if defined(GGML_USE_HIP)
        __builtin_amdgcn_sched_barrier(0);
#endif
        sk_q8_cols<MT, G + 1>(qy, dy, qw, dw, acc, lane);
    }
}

// q8_0 x q8_1. grid (row blocks, K slices, column tiles of MT). A K chunk is 32 q8_0 blocks: lane l takes block l
// of its SK_R rows, the q8_1 rows of the chunk are staged in LDS word-major so that the lanes read 32 adjacent words.
template <int MT>
static __global__ void __launch_bounds__(SK_WARPS*32) skinny_q8_0_kernel(
        const char * __restrict__ W, const int64_t nbw, const int nrows, const int nbk,
        const block_q8_1 * __restrict__ Y, const int64_t sy, const int ncols,
        float * __restrict__ out, const int64_t sd, const int chunks_per_split, const int nsplit) {
    __shared__ int   qy[MT][8][SK_KCQ];
    __shared__ float dy[MT][SK_KCQ];
    __shared__ float res[MT][SK_ROWS];

    const int warp  = threadIdx.x / 32;
    const int lane  = threadIdx.x % 32;
    const int r_blk = blockIdx.x*SK_ROWS;
    const int r0    = r_blk + warp*SK_R;
    const int z     = blockIdx.y;
    const int c0    = blockIdx.z*MT;
    const int nchk  = (nbk + SK_KCQ - 1) / SK_KCQ;
    const int kc0   = z*chunks_per_split;
    const int kc1   = min(kc0 + chunks_per_split, nchk);

    float acc[SK_R*MT];
#pragma unroll
    for (int i = 0; i < SK_R*MT; ++i) {
        acc[i] = 0.0f;
    }

    for (int kc = kc0; kc < kc1; ++kc) {
        const int kb0 = kc*SK_KCQ;

        // the weights first, so that their loads are in flight while the block stages src1
        int   qw[SK_R][8];
        float dw[SK_R];
        const int kb = kb0 + lane;
#pragma unroll
        for (int i = 0; i < SK_R; ++i) {
            const int r = r0 + i;
            if (r < nrows && kb < nbk) {
                const block_q8_0 * b = (const block_q8_0 *) (W + (int64_t) r*nbw) + kb;
                const uint16_t   * p = (const uint16_t *) b->qs;
                dw[i] = __half2float(b->d);
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    qw[i][w] = (int) (p[2*w] | ((uint32_t) p[2*w + 1] << 16));
                }
            } else {
                dw[i] = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    qw[i][w] = 0;
                }
            }
        }

        // MT words per thread, 8 loads in flight at a time
#pragma unroll 8
        for (int it = 0; it < MT*8*SK_KCQ/(SK_WARPS*32); ++it) {
            const int e   = it*SK_WARPS*32 + threadIdx.x;
            const int kbl = e % SK_KCQ;
            const int w   = (e / SK_KCQ) % 8;
            const int t   = e / (8*SK_KCQ);
            const bool ok = c0 + t < ncols && kb0 + kbl < nbk;
            const block_q8_1 * b = Y + (int64_t) (c0 + t)*sy + kb0 + kbl;
            qy[t][w][kbl] = ok ? ((const int *) b->qs)[w] : 0;
            if (w == 0) {
                dy[t][kbl] = ok ? __low2float(b->ds) : 0.0f;
            }
        }
        __syncthreads();

        sk_q8_cols<MT, 0>(qy, dy, qw, dw, acc, lane);
        __syncthreads();
    }

    sk_reduce_scatter<SK_R*MT>(acc, lane);
    if (sk_reduced_writer<SK_R*MT>(lane)) {
#pragma unroll
        for (int j = 0; j < (SK_R*MT >= 32 ? SK_R*MT/32 : 1); ++j) {
            const int idx = sk_reduced_index<SK_R*MT>(lane, j);
            res[idx % MT][warp*SK_R + idx / MT] = acc[j];
        }
    }
    __syncthreads();
    sk_store<MT>(res, out, sd, r_blk, nrows, c0, ncols, z, nsplit);
}

static int sk_mt(int64_t ncols) {
    return ncols <= 8 ? 8 : ncols <= 16 ? 16 : 32;
}

void ggml_cuda_skinny_q8_0(cudaStream_t stream, const ggml_tensor * w, const void * y, int64_t sy, int64_t ncols,
        float * out, int64_t sd, int nsplit) {
    GGML_ASSERT(w->type == GGML_TYPE_Q8_0 && ncols >= 1);
    const int64_t nrows = w->ne[1];
    const int64_t nbk   = w->ne[0] / QK8_0;
    const int64_t nchk  = (nbk + SK_KCQ - 1) / SK_KCQ;
    const int     per   = (int) ((nchk + nsplit - 1) / nsplit);
    const int     mt    = sk_mt(ncols);
    const dim3 grid((unsigned) ((nrows + SK_ROWS - 1) / SK_ROWS), (unsigned) nsplit, (unsigned) ((ncols + mt - 1) / mt));
#define SKQ(MT) skinny_q8_0_kernel<MT><<<grid, SK_WARPS*32, 0, stream>>>((const char *) w->data, (int64_t) w->nb[1], \
        (int) nrows, (int) nbk, (const block_q8_1 *) y, sy, (int) ncols, out, sd, per, nsplit)
    switch (mt) {
        case 8:  SKQ(8);  break;
        case 16: SKQ(16); break;
        default: SKQ(32); break;
    }
#undef SKQ
    CUDA_CHECK(cudaGetLastError());
}

// dst[t][r] = sum over z in order of partial[z][t][r]
static __global__ void skinny_reduce(const float * __restrict__ p, const int nsplit, const int nrows, const int ncols,
        float * __restrict__ dst, const int64_t sd) {
    const int64_t e = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (e >= (int64_t) nrows*ncols) {
        return;
    }
    const int64_t t = e / nrows;
    const int64_t r = e % nrows;
    float v = p[e];
    for (int z = 1; z < nsplit; ++z) {
        v += p[(int64_t) z*nrows*ncols + e];
    }
    dst[t*sd + r] = v;
}

static void sk_reduce(cudaStream_t stream, const float * p, int nsplit, int64_t nrows, int64_t ncols, float * dst, int64_t sd) {
    const int64_t n = nrows*ncols;
    skinny_reduce<<<(unsigned) ((n + 255)/256), 256, 0, stream>>>(p, nsplit, (int) nrows, (int) ncols, dst, sd);
    CUDA_CHECK(cudaGetLastError());
}

static void sk_log_once(const char * what, const ggml_tensor * src0, int64_t ncols, int nsplit) {
    static const bool dbg = sk_env("SKINNY_DEBUG", 0) != 0;
    static int n = 0;
    if (dbg && n < 16) {
        ++n;
        fprintf(stderr, "[skinny] %s %s n%" PRId64 " k%" PRId64 " cols %" PRId64 " split %d\n", what, ggml_type_name(src0->type),
                src0->ne[1], src0->ne[0], ncols, nsplit);
    }
}

static bool sk_plain_2d(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    return src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 && dst->ne[2] == 1 && dst->ne[3] == 1 &&
           src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && src1->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float) &&
           dst->op == GGML_OP_MUL_MAT && ggml_get_src_scale(dst, 0) == nullptr &&
           ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size == 32;
}

int ggml_cuda_skinny_q8_max_cols() {
    // GGML_HIP_SKINNY_M32=1: 9 .. GGML_HIP_SKINNY_M32_MAX (default 32, at most 128) src1 columns
    static const int v = sk_env("SKINNY_M32", 0) != 0 ? std::min(128, std::max(9, sk_env("SKINNY_M32_MAX", 32))) : 0;
    return v;
}

int ggml_cuda_fn_fuse_mask() {
    static const int v = sk_env("FN_FUSE", 0);
    return v;
}

bool ggml_cuda_mul_mat_skinny_q8(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int64_t max_cols = ggml_cuda_skinny_q8_max_cols();
    const int64_t ncols = src1->ne[1];
    if (max_cols == 0 || src0->type != GGML_TYPE_Q8_0 || ncols < 9 || ncols > max_cols || !sk_plain_2d(src0, src1, dst)) {
        return false;
    }
    if (src0->ne[0] % QK8_0 != 0 || src0->nb[1] % 2 != 0 || src0->ne[1] > INT32_MAX || !ggml_is_contiguous(src1) ||
            ggml_cuda_tensors_overlap(dst, src1)) {
        return false;
    }
    cudaStream_t stream = ctx.stream();
    const int64_t k_pad = GGML_PAD(src0->ne[0], MATRIX_ROW_PADDING);
    // [TAG_CONVERT_SCRATCH] the producer may have written the q8_1 rows already
    const void * yq = ggml_cuda_convert_lookup(ctx, src1, GGML_TYPE_Q8_1);
    ggml_cuda_pool_alloc<char> q(ctx.pool());
    if (yq == nullptr) {
        q.alloc((size_t) ncols*k_pad/QK8_1*sizeof(block_q8_1));
        quantize_row_q8_1_cuda(src1->data, src1->type, q.get(), src0->ne[0], src1->nb[1]/sizeof(float), src1->nb[2]/sizeof(float),
                src1->nb[3]/sizeof(float), k_pad, ncols, 1, 1, stream);
        yq = q.get();
    }
    const int nsplit = ggml_cuda_skinny_q8_0_nsplit(src0->ne[1], src0->ne[0]/QK8_0);
    sk_log_once("q8", src0, ncols, nsplit);
    float * d = (float *) dst->data;
    const int64_t sd = dst->nb[1]/sizeof(float);
    if (nsplit == 1) {
        ggml_cuda_skinny_q8_0(stream, src0, yq, k_pad/QK8_1, ncols, d, sd, 1);
        return true;
    }
    ggml_cuda_pool_alloc<float> part(ctx.pool(), (size_t) nsplit*ncols*src0->ne[1]);
    ggml_cuda_skinny_q8_0(stream, src0, yq, k_pad/QK8_1, ncols, part.get(), 0, nsplit);
    sk_reduce(stream, part.get(), nsplit, src0->ne[1], ncols, d, sd);
    return true;
}

// 8 consecutive weights of a row as float: f32 from two 16 byte loads, f16/bf16 from one
template <ggml_type type>
static __device__ __forceinline__ void sk_load8(const char * __restrict__ row, const int k, float (&w)[8]) {
    if constexpr (type == GGML_TYPE_F32) {
        const float4 a = *(const float4 *) ((const float *) row + k);
        const float4 b = *(const float4 *) ((const float *) row + k + 4);
        w[0] = a.x; w[1] = a.y; w[2] = a.z; w[3] = a.w;
        w[4] = b.x; w[5] = b.y; w[6] = b.z; w[7] = b.w;
    } else {
        const uint4 u = *(const uint4 *) ((const uint16_t *) row + k);
        const uint32_t p[4] = { u.x, u.y, u.z, u.w };
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if constexpr (type == GGML_TYPE_F16) {
                w[2*i]     = __half2float(__ushort_as_half((unsigned short) (p[i] & 0xffff)));
                w[2*i + 1] = __half2float(__ushort_as_half((unsigned short) (p[i] >> 16)));
            } else {
                w[2*i]     = __uint_as_float(p[i] << 16);
                w[2*i + 1] = __uint_as_float(p[i] & 0xffff0000u);
            }
        }
    }
}

// the fused router's tail, see ggml_cuda_skinny_route
struct sk_route {
    float         * weights;    // [n_expert_used] per row
    int32_t       * ids;        // n_expert apart
    const float   * bias;
    int             n_expert_used;
    float           clamp_val;
    float           scale_val;
    topk_moe_config config;
    unsigned int  * ticket;
};

// float weights x f32 src1. grid (row blocks, K slices, column tiles of MT). A K chunk is 256 values: lane l takes
// values 8l .. 8l + 7 of its SK_R rows. NE > 0: the router form, whose last block to finish sums the slices into dst
// and runs the top-k of every column (NE experts, the dst rows).
template <ggml_type type, int MT, int NE, bool has_bias>
static __global__ void __launch_bounds__(SK_WARPS*32) skinny_f_kernel(
        const char * __restrict__ W, const int64_t nbw, const int nrows, const int K,
        const float * __restrict__ X, const int64_t sx, const int ncols,
        float * __restrict__ out, const int64_t sd, const int chunks_per_split, const int nsplit,
        float * __restrict__ part, const sk_route route) {
    __shared__ float xs[MT][SK_KCF];
    __shared__ float res[MT][SK_ROWS];

    const int warp  = threadIdx.x / 32;
    const int lane  = threadIdx.x % 32;
    const int r_blk = blockIdx.x*SK_ROWS;
    const int r0    = r_blk + warp*SK_R;
    const int z     = blockIdx.y;
    const int c0    = blockIdx.z*MT;
    const int nchk  = K / SK_KCF;
    const int kc0   = z*chunks_per_split;
    const int kc1   = min(kc0 + chunks_per_split, nchk);

    float acc[SK_R*MT];
#pragma unroll
    for (int i = 0; i < SK_R*MT; ++i) {
        acc[i] = 0.0f;
    }

    for (int kc = kc0; kc < kc1; ++kc) {
        const int k0 = kc*SK_KCF;
        float w[SK_R][8];
#pragma unroll
        for (int i = 0; i < SK_R; ++i) {
            const int r = r0 + i;
            if (r < nrows) {
                sk_load8<type>(W + (int64_t) r*nbw, k0 + 8*lane, w[i]);
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    w[i][e] = 0.0f;
                }
            }
        }
#pragma unroll
        for (int it = 0; it < MT*SK_KCF/4/(SK_WARPS*32); ++it) {
            const int e  = it*SK_WARPS*32 + threadIdx.x;
            const int t  = e / (SK_KCF/4);
            const int k4 = 4*(e % (SK_KCF/4));
            *(float4 *) &xs[t][k4] = c0 + t < ncols ? *(const float4 *) (X + (int64_t) (c0 + t)*sx + k0 + k4)
                                                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        __syncthreads();
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            const float4 a = *(const float4 *) &xs[t][8*lane];
            const float4 b = *(const float4 *) &xs[t][8*lane + 4];
            const float x[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
#pragma unroll
            for (int i = 0; i < SK_R; ++i) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    acc[i*MT + t] = fmaf(w[i][e], x[e], acc[i*MT + t]);
                }
            }
        }
        __syncthreads();
    }

    sk_reduce_scatter<SK_R*MT>(acc, lane);
    if (sk_reduced_writer<SK_R*MT>(lane)) {
#pragma unroll
        for (int j = 0; j < (SK_R*MT >= 32 ? SK_R*MT/32 : 1); ++j) {
            const int idx = sk_reduced_index<SK_R*MT>(lane, j);
            res[idx % MT][warp*SK_R + idx / MT] = acc[j];
        }
    }
    __syncthreads();
    sk_store<MT>(res, nsplit == 1 ? out : part, sd, r_blk, nrows, c0, ncols, z, nsplit);

    if constexpr (NE > 0) {
        // the last block to finish sees every block's writes after its fence
        __shared__ bool last;
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) {
            const unsigned int total = gridDim.x*gridDim.y*gridDim.z;
            last = atomicAdd(route.ticket, 1u) == total - 1;
        }
        __syncthreads();
        if (!last) {
            return;
        }
        __threadfence();
        if (nsplit > 1) {
            // as skinny_reduce: slice 0, then the others in order
            for (int e = threadIdx.x; e < nrows*ncols; e += blockDim.x) {
                const int t = e / nrows;
                const int r = e % nrows;
                float v = part[e];
                for (int s = 1; s < nsplit; ++s) {
                    v += part[(int64_t) s*nrows*ncols + e];
                }
                out[(int64_t) t*sd + r] = v;
            }
            __threadfence_block();
            __syncthreads();
        }
        constexpr int ept = calc_experts_per_thread(NE, 32);
        for (int t = warp; t < ncols; t += SK_WARPS) {
            float wt[ept];
#pragma unroll
            for (int i = 0; i < ept; ++i) {
                const int expert = lane + 32*i;
                wt[i] = (NE % 32 == 0 || expert < NE) ? out[(int64_t) t*sd + expert] : -INFINITY;
            }
            topk_moe_row_compute<NE, has_bias>(wt, route.weights + (int64_t) t*route.n_expert_used, route.ids + (int64_t) t*NE,
                    route.bias, route.n_expert_used, route.clamp_val, route.scale_val, route.config, lane);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            *route.ticket = 0;
        }
    }
}

// whether a float product fits the kernel: K in whole chunks, 16 byte aligned rows
static bool sk_f_fits(const ggml_tensor * src0, const ggml_tensor * src1) {
    return (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) &&
           src0->ne[0] % SK_KCF == 0 && src0->nb[0] == ggml_type_size(src0->type) && src0->nb[1] % 16 == 0 &&
           ((uintptr_t) src0->data) % 16 == 0 && src1->nb[1] % 16 == 0 && ((uintptr_t) src1->data) % 16 == 0 &&
           src1->ne[0] == src0->ne[0] && src0->ne[1] <= INT32_MAX && src0->ne[0] <= INT32_MAX;
}

template <int NE, bool has_bias>
static void sk_launch_f(cudaStream_t stream, const ggml_tensor * src0, const float * x, int64_t sx, int64_t ncols, float * out,
        int64_t sd, int nsplit, float * part, const sk_route & route) {
    const int64_t nrows = src0->ne[1];
    const int64_t nchk  = src0->ne[0] / SK_KCF;
    const int     per   = (int) ((nchk + nsplit - 1) / nsplit);
    const int     mt    = sk_mt(ncols);
    const dim3 grid((unsigned) ((nrows + SK_ROWS - 1) / SK_ROWS), (unsigned) nsplit, (unsigned) ((ncols + mt - 1) / mt));
#define SKF(T, MT) skinny_f_kernel<T, MT, NE, has_bias><<<grid, SK_WARPS*32, 0, stream>>>((const char *) src0->data, \
        (int64_t) src0->nb[1], (int) nrows, (int) src0->ne[0], x, sx, (int) ncols, out, sd, per, nsplit, part, route)
#define SKF_T(T) switch (mt) { case 8: SKF(T, 8); break; case 16: SKF(T, 16); break; default: SKF(T, 32); break; }
    switch (src0->type) {
        case GGML_TYPE_F32: SKF_T(GGML_TYPE_F32); break;
        case GGML_TYPE_F16: SKF_T(GGML_TYPE_F16); break;
        default:            SKF_T(GGML_TYPE_BF16); break;
    }
#undef SKF_T
#undef SKF
    CUDA_CHECK(cudaGetLastError());
}

static int sk_f_nsplit(const ggml_tensor * src0) {
    return sk_nsplit(src0->ne[1], src0->ne[0] / SK_KCF);
}

bool ggml_cuda_mul_mat_skinny_f(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    // GGML_HIP_SKINNY_FLOAT=1: GGML_HIP_SKINNY_FLOAT_MIN (default 9) .. GGML_HIP_SKINNY_FLOAT_MAX (default 32, at most
    // 128) src1 columns. MIN 1 also takes the vector widths, the unfused twin of GGML_HIP_ROUTE_FUSED.
    static const bool    on       = sk_env("SKINNY_FLOAT", 0) != 0;
    static const int64_t min_cols = std::max(1, sk_env("SKINNY_FLOAT_MIN", 9));
    static const int64_t max_cols = std::min(128, std::max(1, sk_env("SKINNY_FLOAT_MAX", 32)));
    const int64_t ncols = src1->ne[1];
    if (!on || ncols < min_cols || ncols > max_cols || !sk_plain_2d(src0, src1, dst) || !sk_f_fits(src0, src1) ||
            ggml_cuda_tensors_overlap(dst, src1)) {
        return false;
    }
    cudaStream_t stream = ctx.stream();
    const int nsplit = sk_f_nsplit(src0);
    sk_log_once("f", src0, ncols, nsplit);
    ggml_cuda_pool_alloc<float> part(ctx.pool());
    if (nsplit > 1) {
        part.alloc((size_t) nsplit*ncols*src0->ne[1]);
    }
    const sk_route none = {};
    float * d = (float *) dst->data;
    const int64_t sd = dst->nb[1]/sizeof(float);
    sk_launch_f<0, false>(stream, src0, (const float *) src1->data, src1->nb[1]/sizeof(float), ncols, d, sd, nsplit, part.get(), none);
    if (nsplit > 1) {
        sk_reduce(stream, part.get(), nsplit, src0->ne[1], ncols, d, sd);
    }
    return true;
}

bool ggml_cuda_route_fused_on() {
    static const bool on = sk_env("ROUTE_FUSED", 0) != 0;
    return on;
}

// self-resetting arrival counters, one per stream: the last block of a launch puts its counter back to 0
static __device__ unsigned int sk_route_ticket[GGML_CUDA_MAX_STREAMS];

bool ggml_cuda_skinny_route(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, ggml_tensor * weights, ggml_tensor * ids,
        const ggml_tensor * denom, const ggml_tensor * scale, const ggml_cuda_topk_moe_args & args) {
    // GGML_HIP_ROUTE_FUSED_MAX (default 32, at most 128): widest graph the fused router takes; the last block runs
    // every column's top-k, so wide graphs keep the parallel top-k kernel
    static const int64_t max_cols = std::min(128, std::max(1, sk_env("ROUTE_FUSED_MAX", 32)));
    const ggml_tensor * w = mm->src[0];
    const ggml_tensor * x = mm->src[1];
    const int64_t ncols = x->ne[1];
    const int64_t ne    = w->ne[1];
    if (ncols < 1 || ncols > max_cols || !sk_plain_2d(w, x, mm) || !sk_f_fits(w, x) || args.delayed_softmax ||
            args.prob_bias || args.n_groups > 0 || (ne != 128 && ne != 256 && ne != 512)) {
        return false;
    }
    if (!ggml_is_contiguous(mm) || !ggml_is_contiguous(weights) || weights->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 ||
            ids->nb[1] / ggml_type_size(ids->type) != (size_t) ne || ggml_nrows(mm) != ncols ||
            ggml_cuda_tensors_overlap(mm, weights) || ggml_cuda_tensors_overlap(mm, ids) || ggml_cuda_tensors_overlap(mm, x)) {
        return false;
    }

    sk_route route = {};
    route.weights       = (float *) weights->data;
    route.ids           = (int32_t *) ids->data;
    route.bias          = nullptr;
    route.n_expert_used = (int) weights->ne[1];
    route.clamp_val     = -INFINITY;
    route.scale_val     = scale ? ggml_get_op_params_f32(scale, 0) : 1.0f;
    float norm_bias     = 0.0f;
    if (denom && denom->op == GGML_OP_SCALE) {
        norm_bias = ggml_get_op_params_f32(denom, 1);
    } else if (denom) {
        route.clamp_val = ggml_get_op_params_f32(denom, 0);
    }
    route.config.use_sigmoid       = args.sigmoid;
    route.config.use_sqrt_softplus = args.sqrt_softplus;
    route.config.with_norm         = denom != nullptr;
    route.config.delayed_softmax   = false;
    route.config.n_groups          = 0;
    route.config.n_group_used      = 0;
    route.config.norm_bias         = norm_bias;
    if (route.n_expert_used > ne) {
        return false;
    }
    static unsigned int * tickets[GGML_CUDA_MAX_DEVICES] = {};
    if (tickets[ctx.device] == nullptr) {
#if defined(GGML_USE_HIP)
        CUDA_CHECK(hipGetSymbolAddress((void **) &tickets[ctx.device], HIP_SYMBOL(sk_route_ticket)));
#else
        CUDA_CHECK(cudaGetSymbolAddress((void **) &tickets[ctx.device], sk_route_ticket));
#endif
    }
    route.ticket = tickets[ctx.device] + ctx.curr_stream_no;

    cudaStream_t stream = ctx.stream();
    const int nsplit = sk_f_nsplit(w);
    ggml_cuda_pool_alloc<float> part(ctx.pool());
    if (nsplit > 1) {
        part.alloc((size_t) nsplit*ncols*ne);
    }
    {
        static const bool dbg = sk_env("SKINNY_DEBUG", 0) != 0;
        static int n = 0;
        if (dbg && n < 4) {
            ++n;
            fprintf(stderr, "[skinny] route %s n%" PRId64 " k%" PRId64 " cols %" PRId64 " split %d top %d\n", ggml_type_name(w->type),
                    ne, w->ne[0], ncols, nsplit, route.n_expert_used);
        }
    }
    const float * xd = (const float *) x->data;
    const int64_t sx = x->nb[1]/sizeof(float);
    float * d = (float *) mm->data;
    const int64_t sd = mm->nb[1]/sizeof(float);
    switch (ne) {
        case 128: sk_launch_f<128, false>(stream, w, xd, sx, ncols, d, sd, nsplit, part.get(), route); break;
        case 256: sk_launch_f<256, false>(stream, w, xd, sx, ncols, d, sd, nsplit, part.get(), route); break;
        default:  sk_launch_f<512, false>(stream, w, xd, sx, ncols, d, sd, nsplit, part.get(), route); break;
    }
    return true;
}

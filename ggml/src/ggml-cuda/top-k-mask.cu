#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "top-k-mask.cuh"
#include "convert.cuh"

#include <algorithm>
#include <vector>

#define CUDA_TOP_K_MASK_BLOCK_SIZE 512

// one block per row: fill the row with -inf, then copy the mask cells of the live picks and the extra cells
template <typename T>
static __global__ void top_k_mask_kernel(
        const T * mask, const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra, T * dst,
        const T * pre, const int64_t n_pre, const int64_t sp1, const int64_t sp2, const int64_t sp3,
        const int64_t n_kv, const int64_t ne1, const int64_t ne2,
        const int64_t m1, const int64_t m2, const int64_t m3,
        const int64_t n_top, const int64_t n_pick, const int64_t n_blk, const int64_t n_extra,
        const int64_t sm1, const int64_t sm2, const int64_t sm3,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3,
        const bool vec) {
    ggml_cuda_pdl_lc();

    const int64_t ir = blockIdx.x;
    const int64_t i1 = ir % ne1;
    const int64_t i2 = (ir / ne1) % ne2;
    const int64_t i3 = ir / (ne1*ne2);

    const T       * mask_row  = mask  + (i1 % m1)*sm1 + (i2 % m2)*sm2 + (i3 % m3)*sm3;
    T             * dst_row   = dst   + i1*sd1 + i2*sd2 + i3*sd3;
    const int32_t * top_k_row = top_k + i1*sk1 + i2*sk2 + i3*sk3;

    ggml_cuda_pdl_sync();

    if (pre) {
        const T * pre_row = pre + i1*sp1 + i2*sp2 + i3*sp3;
        for (int64_t i = threadIdx.x; i < n_pre; i += blockDim.x) {
            dst_row[i] = pre_row[i];
        }
        dst_row += n_pre;
    }

    const T ninf = ggml_cuda_cast<T>(-INFINITY);
    if (vec) {
        constexpr int nv = sizeof(int4)/sizeof(T);
        T fill[nv];
#pragma unroll
        for (int j = 0; j < nv; ++j) {
            fill[j] = ninf;
        }
        const int4 fill4 = *(const int4 *) fill;
        for (int64_t i = threadIdx.x; i < n_kv/nv; i += blockDim.x) {
            ((int4 *) dst_row)[i] = fill4;
        }
    } else {
        for (int64_t i = threadIdx.x; i < n_kv; i += blockDim.x) {
            dst_row[i] = ninf;
        }
    }

    __syncthreads();

    // one thread per pick or extra cell; cells kept twice get the same value
    for (int64_t i = threadIdx.x; i < n_top + n_extra; i += blockDim.x) {
        if (i >= n_top) {
            const int32_t c = extra[(i - n_top)*se0 + i1*se1 + i2*se2 + i3*se3];
            if (c >= 0 && c < n_kv) {
                dst_row[c] = mask_row[c];
            }
            continue;
        }

        const int32_t p = top_k_row[i*sk0];
        if (p < 0 || p >= n_pick) {
            continue;
        }
        if (score && !(score[p*ss0 + i1*ss1 + i2*ss2 + i3*ss3] > -INFINITY)) {
            continue;
        }
        if (!blocks) {
            if (p < n_kv) {
                dst_row[p] = mask_row[p];
            }
            continue;
        }
        for (int64_t k = 0; k < n_blk; ++k) {
            const int32_t c = blocks[k*sb0 + p*sb1];
            if (c >= 0 && c < n_kv) {
                dst_row[c] = mask_row[c];
            }
        }
    }
}

template <typename T>
static void top_k_mask_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mask   = dst->src[0];
    const ggml_tensor * top_k  = dst->src[1];
    const ggml_tensor * score  = dst->src[2];
    const ggml_tensor * blocks = dst->src[3];
    const ggml_tensor * extra  = dst->src[4];
    const ggml_tensor * pre    = dst->src[5];

    const int64_t n_kv  = mask->ne[0];
    const int64_t n_pre = pre ? pre->ne[0] : 0;

    GGML_ASSERT(dst->nb[0] == sizeof(T) && mask->nb[0] == sizeof(T));
    GGML_ASSERT(!pre || (pre->nb[0] == sizeof(T) && pre->nb[1] % sizeof(T) == 0 && pre->nb[2] % sizeof(T) == 0 && pre->nb[3] % sizeof(T) == 0));
    GGML_ASSERT(dst->nb[1] % sizeof(T) == 0 && mask->nb[1] % sizeof(T) == 0);

    // 16-byte stores need every dst row aligned
    const bool vec = (n_kv*sizeof(T)) % sizeof(int4) == 0 && (n_pre*sizeof(T)) % sizeof(int4) == 0 &&
        dst->nb[1] % sizeof(int4) == 0 && dst->nb[2] % sizeof(int4) == 0 && dst->nb[3] % sizeof(int4) == 0 &&
        (uintptr_t) dst->data % sizeof(int4) == 0;

    const int64_t n_pick = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    const dim3 block_dims(CUDA_TOP_K_MASK_BLOCK_SIZE, 1, 1);
    const dim3 grid_dims(ggml_nrows(dst), 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(top_k_mask_kernel<T>, launch_params,
            (const T *) mask->data, (const int32_t *) top_k->data,
            score  ? (const float   *) score->data  : nullptr,
            blocks ? (const int32_t *) blocks->data : nullptr,
            extra  ? (const int32_t *) extra->data  : nullptr,
            (T *) dst->data,
            pre ? (const T *) pre->data : nullptr, n_pre,
            pre ? pre->nb[1]/sizeof(T) : 0, pre ? pre->nb[2]/sizeof(T) : 0, pre ? pre->nb[3]/sizeof(T) : 0,
            n_kv, dst->ne[1], dst->ne[2],
            mask->ne[1], mask->ne[2], mask->ne[3],
            top_k->ne[0], n_pick, blocks ? blocks->ne[0] : 1, extra ? extra->ne[0] : 0,
            mask->nb[1]/sizeof(T), mask->nb[2]/sizeof(T), mask->nb[3]/sizeof(T),
            dst->nb[1]/sizeof(T),  dst->nb[2]/sizeof(T),  dst->nb[3]/sizeof(T),
            top_k->nb[0]/si, top_k->nb[1]/si, top_k->nb[2]/si, top_k->nb[3]/si,
            score  ? score->nb[0]/sf  : 0, score ? score->nb[1]/sf : 0, score ? score->nb[2]/sf : 0, score ? score->nb[3]/sf : 0,
            blocks ? blocks->nb[0]/si : 0, blocks ? blocks->nb[1]/si : 0,
            extra  ? extra->nb[0]/si  : 0, extra ? extra->nb[1]/si : 0, extra ? extra->nb[2]/si : 0, extra ? extra->nb[3]/si : 0,
            vec);
}

// bit-packed mask output: one word per 32 cells of a row, bit set = visible
template <typename T>
static __global__ void top_k_mask_bits_kernel(
        const uint32_t * mask, const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra, uint32_t * dst,
        const uint32_t * pre, const int64_t n_pre, const int64_t sp1, const int64_t sp2, const int64_t sp3,
        const int64_t n_kv, const int64_t n_words, const int64_t ne1, const int64_t ne2,
        const int64_t m1, const int64_t m2, const int64_t m3,
        const int64_t n_top, const int64_t n_pick, const int64_t n_blk, const int64_t n_extra,
        const int64_t sm1, const int64_t sm2, const int64_t sm3,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3) {
    ggml_cuda_pdl_lc();

    const int64_t ir = blockIdx.x;
    const int64_t i1 = ir % ne1;
    const int64_t i2 = (ir / ne1) % ne2;
    const int64_t i3 = ir / (ne1*ne2);

    const uint32_t * mask_row = mask + (i1 % m1)*sm1 + (i2 % m2)*sm2 + (i3 % m3)*sm3;
    uint32_t       * dst_row  = dst  + i1*sd1 + i2*sd2 + i3*sd3;
    const int32_t  * top_k_row = top_k + i1*sk1 + i2*sk2 + i3*sk3;

    ggml_cuda_pdl_sync();

    for (int64_t i = threadIdx.x; i < n_words; i += blockDim.x) {
        dst_row[i] = 0u;
    }
    __syncthreads();

    if (pre) {
        const uint32_t * pre_row = pre + i1*sp1 + i2*sp2 + i3*sp3;
        for (int64_t c = threadIdx.x; c < n_pre; c += blockDim.x) {
            if ((pre_row[c >> 5] >> (c & 31)) & 1u) {
                atomicOr(&dst_row[c >> 5], 1u << (c & 31));
            }
        }
        __syncthreads();
    }

    auto keep = [&](int32_t c) {
        if (c < 0 || c >= n_kv) {
            return;
        }
        if ((mask_row[c >> 5] >> (c & 31)) & 1u) {
            const int64_t pos = n_pre + c;
            atomicOr(&dst_row[pos >> 5], 1u << (pos & 31));
        }
    };

    for (int64_t i = threadIdx.x; i < n_top + n_extra; i += blockDim.x) {
        if (i >= n_top) {
            keep(extra[(i - n_top)*se0 + i1*se1 + i2*se2 + i3*se3]);
            continue;
        }
        const int32_t p = top_k_row[i*sk0];
        if (p < 0 || p >= n_pick) {
            continue;
        }
        if (score && !(score[p*ss0 + i1*ss1 + i2*ss2 + i3*ss3] > -INFINITY)) {
            continue;
        }
        if (!blocks) {
            keep(p);
            continue;
        }
        for (int64_t k = 0; k < n_blk; ++k) {
            keep(blocks[k*sb0 + p*sb1]);
        }
    }
}

static void top_k_mask_bits_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mask   = dst->src[0];
    const ggml_tensor * top_k  = dst->src[1];
    const ggml_tensor * score  = dst->src[2];
    const ggml_tensor * blocks = dst->src[3];
    const ggml_tensor * extra  = dst->src[4];
    const ggml_tensor * pre    = dst->src[5];

    const int64_t n_kv  = ggml_mask_n_kv(mask);
    const int64_t n_pre = pre ? ggml_mask_n_kv(pre) : 0;
    const int64_t n_words = dst->ne[0]/32;
    const int64_t n_pick = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;

    GGML_ASSERT(dst->type == GGML_TYPE_MASK_BIT && mask->type == GGML_TYPE_MASK_BIT);
    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    const dim3 block_dims(CUDA_TOP_K_MASK_BLOCK_SIZE, 1, 1);
    const dim3 grid_dims(ggml_nrows(dst), 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(top_k_mask_bits_kernel<uint32_t>, launch_params,
            (const uint32_t *) mask->data, (const int32_t *) top_k->data,
            score  ? (const float   *) score->data  : nullptr,
            blocks ? (const int32_t *) blocks->data : nullptr,
            extra  ? (const int32_t *) extra->data  : nullptr,
            (uint32_t *) dst->data,
            pre ? (const uint32_t *) pre->data : nullptr, n_pre,
            pre ? pre->nb[1]/sizeof(uint32_t) : 0, pre ? pre->nb[2]/sizeof(uint32_t) : 0, pre ? pre->nb[3]/sizeof(uint32_t) : 0,
            n_kv, n_words, dst->ne[1], dst->ne[2],
            mask->ne[1], mask->ne[2], mask->ne[3],
            top_k->ne[0], n_pick, blocks ? blocks->ne[0] : 1, extra ? extra->ne[0] : 0,
            mask->nb[1]/sizeof(uint32_t), mask->nb[2]/sizeof(uint32_t), mask->nb[3]/sizeof(uint32_t),
            dst->nb[1]/sizeof(uint32_t),  dst->nb[2]/sizeof(uint32_t),  dst->nb[3]/sizeof(uint32_t),
            top_k->nb[0]/si, top_k->nb[1]/si, top_k->nb[2]/si, top_k->nb[3]/si,
            score  ? score->nb[0]/sf  : 0, score ? score->nb[1]/sf : 0, score ? score->nb[2]/sf : 0, score ? score->nb[3]/sf : 0,
            blocks ? blocks->nb[0]/si : 0, blocks ? blocks->nb[1]/si : 0,
            extra  ? extra->nb[0]/si  : 0, extra ? extra->nb[1]/si : 0, extra ? extra->nb[2]/si : 0, extra ? extra->nb[3]/si : 0);
}

void ggml_cuda_op_top_k_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_F16:
            top_k_mask_cuda<half>(ctx, dst);
            break;
        case GGML_TYPE_F32:
            top_k_mask_cuda<float>(ctx, dst);
            break;
        case GGML_TYPE_MASK_BIT:
            top_k_mask_bits_cuda(ctx, dst);
            break;
        default:
            GGML_ABORT("unsupported type");
    }
}

// one thread per list entry, blockIdx.x is the row: the cell of a live pick or an extra cell, else -1
// the picks are listed in pick order, as in the grouped kernel: the order of top_k is unspecified and the list order
// is the order of the attention sums
template <typename T>
static __global__ void top_k_rows_kernel(
        const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra, T * dst,
        const int64_t n_res, const int64_t n_words, const int64_t ne1, const int64_t ne2, const int32_t n_kv,
        const int64_t n_top, const int64_t n_pick, const int64_t n_blk, const int64_t n_extra,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3, const bool sort_ranks) {
    ggml_cuda_pdl_lc();

    const int64_t ir = blockIdx.x;
    const int64_t i1 = ir % ne1;
    const int64_t i2 = (ir / ne1) % ne2;
    const int64_t i3 = ir / (ne1*ne2);

    T             * dst_row   = dst   + i1*sd1 + i2*sd2 + i3*sd3;
    const int32_t * top_k_row = top_k + i1*sk1 + i2*sk2 + i3*sk3;

    ggml_cuda_pdl_sync();

    if constexpr (std::is_same_v<T, uint32_t>) {
        for (int64_t i = threadIdx.x; i < n_words; i += blockDim.x) {
            dst_row[i] = 0u;
        }
        __syncthreads();
    }

    // the picks of the row, to rank each pick among them
    extern __shared__ int32_t picks[];
    for (int64_t j = threadIdx.x; j < n_top; j += blockDim.x) {
        picks[j] = top_k_row[j*sk0];
    }

    // sort_ranks: (pick, index) pairs sorted in LDS, so a pick's rank is a lookup instead of a count over all picks.
    // The order is (pick, then index), the rank the count below gives. n_top is a power of two
    int64_t * pairs = (int64_t *) (picks + GGML_PAD(n_top, 2));
    int32_t * ranks = (int32_t *) (pairs + n_top);
    if (sort_ranks) {
        for (int64_t j = threadIdx.x; j < n_top; j += blockDim.x) {
            pairs[j] = ((int64_t) picks[j] << 32) | (uint32_t) j;
        }
        __syncthreads();
        for (int64_t size = 2; size <= n_top; size <<= 1) {
            for (int64_t stride = size/2; stride > 0; stride >>= 1) {
                for (int64_t j = threadIdx.x; j < n_top; j += blockDim.x) {
                    const int64_t l = j ^ stride;
                    if (l > j) {
                        const bool    up = (j & size) == 0;
                        const int64_t a  = pairs[j];
                        const int64_t b  = pairs[l];
                        if ((a > b) == up) {
                            pairs[j] = b;
                            pairs[l] = a;
                        }
                    }
                }
                __syncthreads();
            }
        }
        for (int64_t j = threadIdx.x; j < n_top; j += blockDim.x) {
            ranks[(uint32_t) pairs[j]] = (int32_t) j;
        }
    }
    __syncthreads();

    const int64_t e = int64_t(blockIdx.y)*blockDim.x + threadIdx.x;
    if (e < n_res) {
        int32_t c = -1;
        int64_t d = e;
        if (e < n_top*n_blk) {
            const int64_t k = e / n_blk;
            const int32_t p = picks[k];
            int64_t r = 0;
            if (sort_ranks) {
                r = ranks[k];
            } else {
                for (int64_t j = 0; j < n_top; ++j) {
                    r += picks[j] < p || (picks[j] == p && j < k);
                }
            }
            d = r*n_blk + e % n_blk;
            bool live = p >= 0 && p < n_pick;
            if (live && score) {
                live = score[p*ss0 + i1*ss1 + i2*ss2 + i3*ss3] > -INFINITY;
            }
            if (live) {
                c = blocks ? blocks[(e % n_blk)*sb0 + p*sb1] : p;
            }
        } else if (e < n_top*n_blk + n_extra) {
            c = extra[(e - n_top*n_blk)*se0 + i1*se1 + i2*se2 + i3*se3];
        }
        if (c < 0 || c >= n_kv) {
            c = -1;
        }

        if constexpr (std::is_same_v<T, int32_t>) {
            dst_row[d] = c;
        } else if constexpr (std::is_same_v<T, uint32_t>) {
            if (c >= 0) {
                atomicOr(&dst_row[d >> 5], 1u << (d & 31));
            }
        } else {
            dst_row[d] = ggml_cuda_cast<T>(c >= 0 ? 0.0f : -INFINITY);
        }
    }
}

// one block per group of n_group rows: mark the rows in which each pick is live, then list the marked picks in pick order
// the rows past ne1 that complete the last group have no picks and no extra cells
// the picks are marked n_chunk at a time: a group marks its own range only, so the scratch is one chunk a group and
// not the whole pick list (the pool list is up to a per-slot cap of pools, n_groups of those did not fit a device)
template <typename T, int block_size>
static __global__ void top_k_rows_grouped_kernel(
        const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra, T * dst, uint32_t * rows_of_all,
        const int64_t n_res, const int64_t n_words, const int64_t ne1, const int64_t n_grp1, const int64_t ne2, const int32_t n_kv, const int n_group,
        const int64_t n_top, const int64_t n_pick, const int64_t n_chunk, const int64_t n_blk, const int64_t n_extra,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3) {
    ggml_cuda_pdl_lc();

    const int64_t ig = blockIdx.x;
    const int64_t g  = ig % n_grp1;
    const int64_t i2 = (ig / n_grp1) % ne2;
    const int64_t i3 = ig / (n_grp1*ne2);

    uint32_t * rows_of = rows_of_all + ig*n_chunk;

    // the list stores the cell once, the mask stores each row's visibility of it
    auto emit = [&](const int64_t e, int32_t c, const uint32_t rows) {
        c = c >= 0 && c < n_kv ? c : -1;
        if constexpr (std::is_same_v<T, int32_t>) {
            dst[g*sd1 + i2*sd2 + i3*sd3 + e] = c;
        } else if constexpr (std::is_same_v<T, uint32_t>) {
            for (int j = 0; j < n_group; ++j) {
                if (c >= 0 && ((rows >> j) & 1u)) {
                    atomicOr(&dst[(g*n_group + j)*sd1 + i2*sd2 + i3*sd3 + (e >> 5)], 1u << (e & 31));
                }
            }
        } else {
            for (int j = 0; j < n_group; ++j) {
                dst[(g*n_group + j)*sd1 + i2*sd2 + i3*sd3 + e] = ggml_cuda_cast<T>(c >= 0 && ((rows >> j) & 1) ? 0.0f : -INFINITY);
            }
        }
    };

    ggml_cuda_pdl_sync();

    if constexpr (std::is_same_v<T, uint32_t>) {
        for (int j = 0; j < n_group; ++j) {
            uint32_t * row = dst + (g*n_group + j)*sd1 + i2*sd2 + i3*sd3;
            for (int64_t i = threadIdx.x; i < n_words; i += block_size) {
                row[i] = 0u;
            }
        }
        __syncthreads();
    }

    // compact the marked picks: block-wide exclusive count per chunk of block_size picks
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int n_warps   = block_size / warp_size;
    __shared__ int warp_count[n_warps];
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;

    int64_t n_listed = 0;
    for (int64_t p0 = 0; p0 < n_pick; p0 += n_chunk) {
        const int64_t nc = p0 + n_chunk < n_pick ? n_chunk : n_pick - p0;

        for (int64_t q = threadIdx.x; q < nc; q += block_size) {
            rows_of[q] = 0;
        }
        __syncthreads();

        for (int64_t k = threadIdx.x; k < n_group*n_top; k += block_size) {
            const int     j  = k / n_top;
            const int64_t i1 = g*n_group + j;
            if (i1 >= ne1) {
                break;
            }
            const int32_t p  = top_k[(k % n_top)*sk0 + i1*sk1 + i2*sk2 + i3*sk3];
            if (p < p0 || p >= p0 + nc) {
                continue;
            }
            if (score && !(score[p*ss0 + i1*ss1 + i2*ss2 + i3*ss3] > -INFINITY)) {
                continue;
            }
            atomicOr(rows_of + (p - p0), 1u << j);
        }
        __syncthreads();

        for (int64_t q0 = 0; q0 < nc; q0 += block_size) {
            const int64_t  q    = q0 + threadIdx.x;
            const uint32_t rows = q < nc ? rows_of[q] : 0;

            const ggml_cuda_thread_mask_t ballot = ggml_cuda_ballot(rows != 0);
            if (lane == 0) {
                warp_count[warp] = ggml_cuda_popc(ballot);
            }
            __syncthreads();
            int before = 0;
            int total  = 0;
            for (int w = 0; w < n_warps; ++w) {
                before += w < warp ? warp_count[w] : 0;
                total  += warp_count[w];
            }
            __syncthreads();

            if (rows != 0) {
                const int64_t e0 = (n_listed + before + ggml_cuda_popc(ballot & (((ggml_cuda_thread_mask_t) 1 << lane) - 1)))*n_blk;
                for (int64_t i = 0; i < n_blk; ++i) {
                    emit(e0 + i, blocks ? blocks[i*sb0 + (p0 + q)*sb1] : (int32_t) (p0 + q), rows);
                }
            }
            n_listed += total;
        }
        __syncthreads();
    }

    // each row's own extra cells, then the padding
    const int64_t e_extra = n_listed*n_blk;
    for (int64_t k = threadIdx.x; k < n_group*n_extra; k += block_size) {
        const int     j  = k / n_extra;
        const int64_t i1 = g*n_group + j;
        emit(e_extra + k, i1 < ne1 ? extra[(k % n_extra)*se0 + i1*se1 + i2*se2 + i3*se3] : -1, 1u << j);
    }
    for (int64_t e = e_extra + n_group*n_extra + threadIdx.x; e < n_res; e += block_size) {
        emit(e, -1, 0);
    }
}

template <typename T>
static void top_k_rows_grouped_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * top_k  = dst->src[0];
    const ggml_tensor * score  = dst->src[1];
    const ggml_tensor * blocks = dst->src[2];
    const ggml_tensor * extra  = dst->src[3];

    const int32_t n_kv    = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 0);
    const int     n_group = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 1);
    const int64_t n_res   = dst->type == GGML_TYPE_MASK_BIT ? ggml_mask_n_kv(dst) : dst->ne[0];
    const int64_t n_words = dst->ne[0]/32;
    const int64_t n_pick  = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;
    const int64_t n_grp1  = (top_k->ne[1] + n_group - 1)/n_group;
    const int64_t n_groups = n_grp1*top_k->ne[2]*top_k->ne[3];

    GGML_ASSERT(dst->nb[0] == sizeof(T));
    GGML_ASSERT(n_groups <= INT_MAX);

    // the picks are marked in chunks of this many a group: the scratch is bounded by the token count and the chunk,
    // not by the pool list (a prompt of 2048 tokens at groups of 4 over 393280 pools asked for 807 MiB)
    constexpr int64_t TOP_K_ROWS_CHUNK = 8192;
    const int64_t n_chunk = std::min<int64_t>(n_pick, TOP_K_ROWS_CHUNK);
    ggml_cuda_pool_alloc<uint32_t> rows_of(ctx.pool(), n_groups*n_chunk);

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    const dim3 block_dims(CUDA_TOP_K_MASK_BLOCK_SIZE, 1, 1);
    const dim3 grid_dims(n_groups, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(top_k_rows_grouped_kernel<T, CUDA_TOP_K_MASK_BLOCK_SIZE>, launch_params,
            (const int32_t *) top_k->data,
            score  ? (const float   *) score->data  : nullptr,
            blocks ? (const int32_t *) blocks->data : nullptr,
            extra  ? (const int32_t *) extra->data  : nullptr,
            (T *) dst->data, rows_of.get(),
            n_res, n_words, top_k->ne[1], n_grp1, top_k->ne[2], n_kv, n_group,
            top_k->ne[0], n_pick, n_chunk, blocks ? blocks->ne[0] : 1, extra ? extra->ne[0] : 0,
            dst->nb[1]/sizeof(T), dst->nb[2]/sizeof(T), dst->nb[3]/sizeof(T),
            top_k->nb[0]/si, top_k->nb[1]/si, top_k->nb[2]/si, top_k->nb[3]/si,
            score  ? score->nb[0]/sf  : 0, score ? score->nb[1]/sf : 0, score ? score->nb[2]/sf : 0, score ? score->nb[3]/sf : 0,
            blocks ? blocks->nb[0]/si : 0, blocks ? blocks->nb[1]/si : 0,
            extra  ? extra->nb[0]/si  : 0, extra ? extra->nb[1]/si : 0, extra ? extra->nb[2]/si : 0, extra ? extra->nb[3]/si : 0);
}

// GGML_QSA_LIST_STATS=1: per call, the live entries of each group's cell list, how many follow the previous entry in
// ascending cell order, and how many continue a run of consecutive cells. Diagnostic only: it syncs the stream.
static void top_k_rows_list_stats(ggml_backend_cuda_context & ctx, const ggml_tensor * dst, int32_t n_kv, int n_group) {
    static const bool on = [] {
        const char * e = getenv("GGML_QSA_LIST_STATS");
        return e != nullptr && atoi(e) != 0;
    }();
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    if (!on || dst->type != GGML_TYPE_I32 || cudaStreamIsCapturing(ctx.stream(), &capture) != cudaSuccess ||
            capture != cudaStreamCaptureStatusNone) {
        return;
    }
    std::vector<int32_t> h(ggml_nelements(dst));
    CUDA_CHECK(cudaMemcpyAsync(h.data(), dst->data, h.size()*sizeof(int32_t), cudaMemcpyDeviceToHost, ctx.stream()));
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    const int64_t n_res = dst->ne[0];
    const int64_t n_lists = ggml_nrows(dst);
    int64_t live = 0, asc = 0, run = 0, lmin = INT64_MAX, lmax = 0, last = 0;
    for (int64_t l = 0; l < n_lists; ++l) {
        const int32_t * r = h.data() + l*n_res;
        int64_t n = 0;
        int32_t prev = -1;
        for (int64_t i = 0; i < n_res; ++i) {
            if (r[i] < 0) {
                continue;
            }
            n++;
            last = std::max<int64_t>(last, i + 1);
            asc += prev >= 0 && r[i] > prev;
            run += prev >= 0 && r[i] == prev + 1;
            prev = r[i];
        }
        live += n;
        lmin = std::min(lmin, n);
        lmax = std::max(lmax, n);
    }
    GGML_LOG_INFO("qsa_list_stats %s n_kv %d group %d lists %lld n_res %lld live mean %.1f min %lld max %lld last %lld asc %.4f run %.4f\n",
            dst->name, n_kv, n_group, (long long) n_lists, (long long) n_res, double(live)/n_lists, (long long) lmin,
            (long long) lmax, (long long) last, live > n_lists ? double(asc)/(live - n_lists) : 0.0,
            live > n_lists ? double(run)/(live - n_lists) : 0.0);
}

// GGML_HIP_TOPK_LDS_FEW also lets the list kernel rank the picks by a sort in LDS instead of counting them
static bool top_k_rows_sort_ranks() {
    static const bool on = [] {
        const char * e = getenv("GGML_HIP_TOPK_LDS_FEW");
        return e != nullptr && atoi(e) != 0;
    }();
    return on;
}

template <typename T>
static void top_k_rows_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * top_k  = dst->src[0];
    const ggml_tensor * score  = dst->src[1];
    const ggml_tensor * blocks = dst->src[2];
    const ggml_tensor * extra  = dst->src[3];

    if (ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 1) > 1) {
        top_k_rows_grouped_cuda<T>(ctx, dst);
        top_k_rows_list_stats(ctx, dst, ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 0),
                ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 1));
        return;
    }

    const int32_t n_kv  = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 0);
    const int64_t n_res = dst->type == GGML_TYPE_MASK_BIT ? ggml_mask_n_kv(dst) : dst->ne[0];
    const int64_t n_words = dst->ne[0]/32;

    GGML_ASSERT(dst->nb[0] == sizeof(T));

    const int64_t n_pick = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    const int block_size = 256;

    GGML_ASSERT((n_res + block_size - 1)/block_size <= 65535);
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims(ggml_nrows(dst), (n_res + block_size - 1)/block_size, 1);
    const int64_t n_top = top_k->ne[0];
    const bool sort_ranks = top_k_rows_sort_ranks() && n_top >= 2 && n_top <= 4096 && (n_top & (n_top - 1)) == 0;
    const size_t smem = sort_ranks ? GGML_PAD(n_top, 2)*sizeof(int32_t) + n_top*(sizeof(int64_t) + sizeof(int32_t)) :
                                     n_top*sizeof(int32_t);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, smem, ctx.stream());

    ggml_cuda_kernel_launch(top_k_rows_kernel<T>, launch_params,
            (const int32_t *) top_k->data,
            score  ? (const float   *) score->data  : nullptr,
            blocks ? (const int32_t *) blocks->data : nullptr,
            extra  ? (const int32_t *) extra->data  : nullptr,
            (T *) dst->data,
            n_res, n_words, dst->ne[1], dst->ne[2], n_kv,
            top_k->ne[0], n_pick, blocks ? blocks->ne[0] : 1, extra ? extra->ne[0] : 0,
            dst->nb[1]/sizeof(T), dst->nb[2]/sizeof(T), dst->nb[3]/sizeof(T),
            top_k->nb[0]/si, top_k->nb[1]/si, top_k->nb[2]/si, top_k->nb[3]/si,
            score  ? score->nb[0]/sf  : 0, score ? score->nb[1]/sf : 0, score ? score->nb[2]/sf : 0, score ? score->nb[3]/sf : 0,
            blocks ? blocks->nb[0]/si : 0, blocks ? blocks->nb[1]/si : 0,
            extra  ? extra->nb[0]/si  : 0, extra ? extra->nb[1]/si : 0, extra ? extra->nb[2]/si : 0, extra ? extra->nb[3]/si : 0,
            sort_ranks);
}

void ggml_cuda_op_top_k_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_I32:
            top_k_rows_cuda<int32_t>(ctx, dst);
            break;
        case GGML_TYPE_F16:
            top_k_rows_cuda<half>(ctx, dst);
            break;
        case GGML_TYPE_F32:
            top_k_rows_cuda<float>(ctx, dst);
            break;
        case GGML_TYPE_MASK_BIT:
            top_k_rows_cuda<uint32_t>(ctx, dst);
            break;
        default:
            GGML_ABORT("unsupported type");
    }
}

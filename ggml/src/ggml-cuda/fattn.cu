#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "fattn-common.cuh"
#include "fattn-mma-f16.cuh"
#include "fattn-qsa-union.cuh"
#include "fattn-tile.cuh"
#include "fattn-vec.cuh"
#include "fattn.cuh"
#include "top-k-mask.cuh"

#include <algorithm>
#include <cmath>
#include <vector>

template <int ncols1>
__launch_bounds__(FATTN_KQ_STRIDE/2, 1)
static __global__ void flash_attn_mask_to_KV_max(
        const half2 * mask_ptr, int * KV_max_ptr, const int ne30, const int64_t s31, const uint3 ne33, const int64_t s33) {
    const half2 * GGML_CUDA_RESTRICT mask   = mask_ptr;
    int         * GGML_CUDA_RESTRICT KV_max = KV_max_ptr;

    const int ne31     = gridDim.x;
    const int tid      = threadIdx.x;
    const int sequence = blockIdx.y;
    const int jt       = blockIdx.x;

    mask += fastmodulo(sequence, ne33)*s33 + jt*ncols1*s31;

    __shared__ int buf_iw[WARP_SIZE];
    if (tid < WARP_SIZE) {
        buf_iw[tid] = 1;
    }
    ggml_cuda_pdl_sync();
    __syncthreads();

    int KV_max_sj = (ne30 - 1) * FATTN_KQ_STRIDE;
    for (; KV_max_sj >= 0; KV_max_sj -= FATTN_KQ_STRIDE) {
        int all_inf = 1;

#pragma unroll
        for (int j = 0; j < ncols1; ++j) {
            const float2 tmp = __half22float2(mask[j*s31 + KV_max_sj/2 + tid]);
            all_inf = all_inf && int(isinf(tmp.x)) && int(isinf(tmp.y));
        }

        all_inf = warp_reduce_all(all_inf);
        if (tid % WARP_SIZE == 0) {
            buf_iw[tid / WARP_SIZE] = all_inf;
        }
        __syncthreads();
        all_inf = buf_iw[tid % WARP_SIZE];
        __syncthreads();
        all_inf = warp_reduce_all(all_inf);

        if (!all_inf) {
            break;
        }
    }

    // If the break in the loop was not triggered, KV_max_sj is now -FATTN_KQ_STRIDE.
    // If the break was triggered it's the lower edge of the tile with the first non-masked values.
    // In either case, walk back the decrementation by FATTN_KQ_STRIDE.
    KV_max_sj += FATTN_KQ_STRIDE;

    if (threadIdx.x != 0) {
        return;
    }

    KV_max[sequence*ne31 + jt] = KV_max_sj;
}

template <int ncols1>
void launch_fattn_mask_to_KV_max(const ggml_cuda_kernel_launch_params & params, const half2 * mask, int * KV_max, int iter_k, int64_t s31, uint3 ne33, int64_t s33) {
    ggml_cuda_kernel_launch(flash_attn_mask_to_KV_max<ncols1>, params, mask, KV_max, iter_k, s31, ne33, s33);
}

#define DECL_FATTN_MASK(ncols1) \
    template void launch_fattn_mask_to_KV_max<ncols1>(const ggml_cuda_kernel_launch_params &, const half2 *, int *, int, int64_t, uint3, int64_t)

DECL_FATTN_MASK(1);
DECL_FATTN_MASK(2);
DECL_FATTN_MASK(4);
DECL_FATTN_MASK(8);
DECL_FATTN_MASK(16);
DECL_FATTN_MASK(32);
DECL_FATTN_MASK(64);

#undef DECL_FATTN_MASK

template<int D> // D == head size
__launch_bounds__(D, 1)
static __global__ void flash_attn_combine_results(
        const float  * VKQ_parts_ptr,
        const float2 * VKQ_meta_ptr,
        float * dst_ptr,
        const int parallel_blocks) {
    ggml_cuda_pdl_lc();
    const float  * GGML_CUDA_RESTRICT VKQ_parts = VKQ_parts_ptr;
    const float2 * GGML_CUDA_RESTRICT VKQ_meta  = VKQ_meta_ptr;
    float        * GGML_CUDA_RESTRICT dst       = dst_ptr;
    // Dimension 0: threadIdx.x
    // Dimension 1: blockIdx.x
    // Dimension 2: blockIdx.y
    // Dimension 3: blockIdx.z
    // Memory layout is permuted with [0, 2, 1, 3]

    const int ne01 = gridDim.x;
    const int ne02 = gridDim.y;

    const int col      = blockIdx.x;
    const int head     = blockIdx.y;
    const int sequence = blockIdx.z;

    const int j_dst_unrolled = (sequence*ne01 + col)*ne02 + head;

    VKQ_parts += j_dst_unrolled * parallel_blocks*D;
    VKQ_meta  += j_dst_unrolled * parallel_blocks;
    dst       += j_dst_unrolled *                 D;

    const int tid = threadIdx.x;
    __builtin_assume(tid < D);

    extern __shared__ float2 meta[];
    ggml_cuda_pdl_sync();
    for (int i = tid; i < 2*parallel_blocks; i += D) {
        ((float *) meta)[i] = ((const float *)VKQ_meta) [i];
    }

    __syncthreads();

    float kqmax = meta[0].x;
    for (int l = 1; l < parallel_blocks; ++l) {
        kqmax = max(kqmax, meta[l].x);
    }

    float VKQ_numerator   = 0.0f;
    float VKQ_denominator = 0.0f;
#if defined(GCN) || defined(CDNA)
    // compute the scales once in shared memory, the unrolled loop then needs few registers and keeps the occupancy
    __syncthreads();
    for (int l = tid; l < parallel_blocks; l += D) {
        meta[l].x = expf(meta[l].x - kqmax);
    }
    __syncthreads();
#pragma unroll 4
    for (int l = 0; l < parallel_blocks; ++l) {
        VKQ_denominator += meta[l].x * meta[l].y;
    }
#pragma unroll 8
    for (int l = 0; l < parallel_blocks; ++l) {
        VKQ_numerator += meta[l].x * VKQ_parts[(int64_t) l*D + tid];
    }
#else
#ifdef GGML_USE_HIP
#pragma unroll 8
#endif // GGML_USE_HIP
    for (int l = 0; l < parallel_blocks; ++l) {
        const float KQ_max_scale = expf(meta[l].x - kqmax);

        VKQ_numerator   += KQ_max_scale * VKQ_parts[l*D + tid];
        VKQ_denominator += KQ_max_scale * meta[l].y;
    }
#endif // defined(GCN) || defined(CDNA)

    dst[tid] = fattn_normalize(VKQ_numerator, VKQ_denominator);
}

template <int DV>
void launch_fattn_combine_results(const ggml_cuda_kernel_launch_params & params, const float * parts, const float2 * meta, float * dst, int parallel_blocks) {
    ggml_cuda_kernel_launch(flash_attn_combine_results<DV>, params, parts, meta, dst, parallel_blocks);
}

#define DECL_FATTN_COMBINE(DV) \
    template void launch_fattn_combine_results<DV>(const ggml_cuda_kernel_launch_params &, const float *, const float2 *, float *, int)

DECL_FATTN_COMBINE(40);
DECL_FATTN_COMBINE(64);
DECL_FATTN_COMBINE(72);
DECL_FATTN_COMBINE(80);
DECL_FATTN_COMBINE(96);
DECL_FATTN_COMBINE(112);
DECL_FATTN_COMBINE(128);
DECL_FATTN_COMBINE(256);
DECL_FATTN_COMBINE(512);

#undef DECL_FATTN_COMBINE

#if !defined(GGML_USE_MUSA)

// columns per thread and pass of flash_attn_mask_to_sparse_indices, fewer for 8 queries to limit the registers for the loads
static constexpr __host__ __device__ int flash_attn_mask_to_sparse_indices_cpt(const int ncols1) {
    return ncols1 == 1 ? 64 : 16;
}

// one list per group of ncols1 queries: a column is selected if any query of the group can see it
// coalesced loads of 8 columns, a thread then compacts cpt contiguous columns
// aligned: ne30, s31, s33 are multiples of 8 and the mask is 16 byte aligned, else the 8 columns are loaded one by one
template <int ncols1, bool oob, bool aligned, int nthreads>
__launch_bounds__(nthreads, 1)
static __global__ void flash_attn_mask_to_sparse_indices(
        const half * mask_ptr, int32_t * indices_ptr, int32_t * counts_ptr, const int ne30, const int n_queries,
        const int n_kv_max, const int64_t s31, const int64_t s33) {
    ggml_cuda_pdl_sync();

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = nthreads/warp_size;
    constexpr int cpt       = flash_attn_mask_to_sparse_indices_cpt(ncols1);
    constexpr int nload     = cpt/8;
    using sel_t = std::conditional_t<nload == 8, uint64_t, std::conditional_t<nload == 4, uint32_t, uint16_t>>;
    static_assert(nload == 8 || nload == 4 || nload == 2, "bad nload");

    const int tid      = threadIdx.x;
    const int warp     = tid / warp_size;
    const int lane     = tid % warp_size;
    const int sequence = blockIdx.y;
    const int group    = blockIdx.x;

    const int q0 = group*ncols1;
    const int q1 = min(q0 + ncols1, n_queries);

    const half * mask = mask_ptr + sequence*s33 + q0*s31;
    int32_t * indices = indices_ptr + (int64_t(sequence)*gridDim.x + group)*n_kv_max;

    __shared__ int warp_counts[nwarps];
    // one byte per 8 columns: bit e is set if column 8*c + e is selected
    __shared__ __align__(8) uint8_t sel_lds[nthreads*nload];

    int row_count = 0;
    for (int i0 = 0; i0 < ne30; i0 += nthreads*cpt) {
        // -inf has all exponent bits set, as does any other non-finite value
        int4 tmp[ncols1][nload];
#pragma unroll
        for (int q = 0; q < ncols1; ++q) {
#pragma unroll
            for (int l = 0; l < nload; ++l) {
                const int i = i0 + 8*(l*nthreads + tid);
                tmp[q][l] = make_int4(0x7c007c00, 0x7c007c00, 0x7c007c00, 0x7c007c00);
                if (oob && q >= q1 - q0) {
                    continue;
                }
                if constexpr (aligned) {
                    if (i < ne30) {
                        ggml_cuda_memcpy_1<16>(&tmp[q][l], mask + q*s31 + i);
                    }
                } else {
                    __align__(16) half h[8];
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        h[e] = i + e < ne30 ? mask[q*s31 + i + e] : __ushort_as_half(0x7c00);
                    }
                    ggml_cuda_memcpy_1<16>(&tmp[q][l], h);
                }
            }
        }
#pragma unroll
        for (int l = 0; l < nload; ++l) {
            uint32_t sel_l = 0;
#pragma unroll
            for (int q = 0; q < ncols1; ++q) {
                const int w[4] = {tmp[q][l].x, tmp[q][l].y, tmp[q][l].z, tmp[q][l].w};
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    sel_l |= uint32_t((w[k] & 0x00007c00) != 0x00007c00) << (2*k + 0);
                    sel_l |= uint32_t((w[k] & 0x7c000000) != 0x7c000000) << (2*k + 1);
                }
            }
            sel_lds[l*nthreads + tid] = sel_l;
        }
        __syncthreads();

        const int i_t = i0 + tid*cpt;
        sel_t sel_bits;
        memcpy(&sel_bits, sel_lds + tid*nload, sizeof(sel_bits));
        uint64_t sel = sel_bits;

        const int cnt  = __popcll(sel);
        const int incl = warp_prefix_inclusive_sum<int, warp_size>(cnt);
        if (lane == warp_size - 1) {
            warp_counts[warp] = incl;
        }
        __syncthreads();

        int dst   = row_count + incl - cnt;
        int total = 0;
#pragma unroll
        for (int w = 0; w < nwarps; ++w) {
            const int c = warp_counts[w];
            dst   += w < warp ? c : 0;
            total += c;
        }
        while (sel != 0 && dst < n_kv_max) {
            indices[dst++] = i_t + __ffsll((unsigned long long) sel) - 1;
            sel &= sel - 1;
        }
        row_count += total;
        __syncthreads();
    }

    const int count = min(row_count, n_kv_max);
    for (int i = count + tid; i < n_kv_max; i += nthreads) {
        indices[i] = -1;
    }
    if (tid == 0) {
        counts_ptr[int64_t(sequence)*gridDim.x + group] = count;
    }
    __syncthreads();

    // the dependent grid reads indices, signal once the row is complete
    ggml_cuda_pdl_lc();
}

template <bool aligned, int nthreads>
static void launch_mask_to_sparse_indices(
        const ggml_tensor * mask, int32_t * indices, int32_t * counts, const int32_t n_queries, const int32_t ncols1, const int32_t n_kv_max,
        const int64_t s31, const int64_t s33, const dim3 blocks_num, cudaStream_t stream) {
    const ggml_cuda_kernel_launch_params launch_params(blocks_num, dim3(nthreads, 1, 1), 0, stream);
    const auto kernel = ncols1 == 1       ? flash_attn_mask_to_sparse_indices<1, false, aligned, nthreads> :
                        n_queries % 8 != 0 ? flash_attn_mask_to_sparse_indices<8, true,  aligned, nthreads> :
                                             flash_attn_mask_to_sparse_indices<8, false, aligned, nthreads>;
    ggml_cuda_kernel_launch(kernel, launch_params,
        (const half *) mask->data, indices, counts, int(mask->ne[0]), n_queries, n_kv_max, s31, s33);
    CUDA_CHECK(cudaGetLastError());
}

template <bool aligned>
static void launch_mask_to_sparse_indices(
        const ggml_tensor * mask, int32_t * indices, int32_t * counts, const int32_t n_queries, const int32_t ncols1, const int32_t n_kv_max,
        const int64_t s31, const int64_t s33, const dim3 blocks_num, cudaStream_t stream) {
    // the smallest block that scans the row in one pass
    const int64_t cpt = flash_attn_mask_to_sparse_indices_cpt(ncols1);
    if (mask->ne[0] <= 256*cpt) {
        launch_mask_to_sparse_indices<aligned, 256>(mask, indices, counts, n_queries, ncols1, n_kv_max, s31, s33, blocks_num, stream);
    } else if (mask->ne[0] <= 512*cpt) {
        launch_mask_to_sparse_indices<aligned, 512>(mask, indices, counts, n_queries, ncols1, n_kv_max, s31, s33, blocks_num, stream);
    } else {
        launch_mask_to_sparse_indices<aligned, 1024>(mask, indices, counts, n_queries, ncols1, n_kv_max, s31, s33, blocks_num, stream);
    }
}
#endif // !defined(GGML_USE_MUSA)

#if !defined(GGML_USE_MUSA)

// GGML_CUDA_QSA_SPARSE_IDS: the selection that built a mask row already names every column a scan of
// it would find, so a one-query tile can gather from those ids and never touch the mask at all.
// One bit per mask column of shared memory: setting the bits of the selection's cells and reading
// them out in order sorts and drops the repeats, so the list is the scan's by construction.
#define GGML_CUDA_QSA_IDS_BLOCK 256
#define GGML_CUDA_QSA_IDS_MAX_SHMEM (64*1024)

// The mask kernel writes the cells of every live pick and the extra cells into a dense row; this
// sets the same cells in a bitmap and emits them ascending, which is exactly what the scan of that
// row produces (each selected column once). At n_kv 122368 the bitmap is 15 KB and the emit is one
// pass over it, where the scan walks the same columns as half values on one block.
template <int block_size>
__launch_bounds__(block_size, 1)
static __global__ void flash_attn_top_k_to_sparse_indices(
        const int32_t * __restrict__ top_k, const float * __restrict__ score,
        const int32_t * __restrict__ blocks, const int32_t * __restrict__ extra,
        int32_t * __restrict__ indices_ptr, int32_t * __restrict__ counts_ptr,
        const int n_top, const int n_pick, const int n_blk, const int n_extra,
        const int n_kv, const int n_kv_max, const int ne1, const int ne2,
        const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3) {
    ggml_cuda_pdl_sync();

    extern __shared__ int32_t shmem[];
    const int n_words = (n_kv + 31)/32;
    uint32_t * bits = (uint32_t *) shmem;
    int      * sums = shmem + n_words;   // one per thread, for the block-wide prefix

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    __shared__ int warp_sums[block_size/warp_size];
    __shared__ int total;

    const int tid  = threadIdx.x;
    const int warp = tid / warp_size;
    const int lane = tid % warp_size;

    // the mask rows are the selection's own rows, flattened in the same order
    const int64_t row = int64_t(blockIdx.y)*gridDim.x + blockIdx.x;
    const int64_t i1  = row % ne1;
    const int64_t i2  = (row/ne1) % ne2;
    const int64_t i3  = row/(int64_t(ne1)*ne2);

    const int32_t * top_k_row = top_k + i1*sk1 + i2*sk2 + i3*sk3;
    const float   * score_row = score ? score + i1*ss1 + i2*ss2 + i3*ss3 : nullptr;
    const int32_t * extra_row = extra ? extra + i1*se1 + i2*se2 + i3*se3 : nullptr;

    for (int i = tid; i < n_words; i += block_size) {
        bits[i] = 0;
    }
    __syncthreads();

    // the mask kernel's predicate, cell for cell: a pick is live when its score clears -inf, and a
    // cell outside the row is skipped
    for (int j = tid; j < n_top; j += block_size) {
        const int32_t p = top_k_row[j*sk0];
        if (p < 0 || p >= n_pick) {
            continue;
        }
        if (score_row && !(score_row[p*ss0] > -INFINITY)) {
            continue;
        }
        if (n_blk <= 0) {
            if (p < n_kv) {
                atomicOr(&bits[p >> 5], 1u << (p & 31));
            }
            continue;
        }
        for (int k = 0; k < n_blk; ++k) {
            const int32_t c = blocks[k*sb0 + int64_t(p)*sb1];
            if (c >= 0 && c < n_kv) {
                atomicOr(&bits[c >> 5], 1u << (c & 31));
            }
        }
    }
    for (int j = tid; j < n_extra; j += block_size) {
        const int32_t c = extra_row[j*se0];
        if (c >= 0 && c < n_kv) {
            atomicOr(&bits[c >> 5], 1u << (c & 31));
        }
    }
    __syncthreads();

    // each thread owns a run of whole words, so its entries come out in ascending order and its
    // neighbours' runs are disjoint: no atomics on the write side either
    const int words_per_thread = (n_words + block_size - 1)/block_size;    const int w0 = tid*words_per_thread;
    const int w1 = min(n_words, w0 + words_per_thread);

    int mine = 0;
    for (int w = w0; w < w1; ++w) {
        mine += ggml_cuda_popc((ggml_cuda_thread_mask_t) bits[w]);
    }
    sums[tid] = mine;
    __syncthreads();

    // the threads of a warp are consecutive, so the warp's exclusive prefix is a shfl scan over the
    // per-thread counts: each thread's run comes out at the sum of the runs before it
    for (int off = 1; off < warp_size; off <<= 1) {
        const int v = ggml_cuda_shfl_up(mine, off, warp_size);
        if (lane >= off) {
            mine += v;
        }
    }
    if (lane == warp_size - 1) {
        warp_sums[warp] = mine;
    }
    __syncthreads();

    int base = 0;
    for (int w = 0; w < warp; ++w) {
        base += warp_sums[w];
    }
    if (tid == 0) {
        int t = 0;
        for (int w = 0; w < block_size/warp_size; ++w) {
            t += warp_sums[w];
        }
        total = min(t, n_kv_max);
        counts_ptr[row] = total;
    }

    int32_t * indices = indices_ptr + row*n_kv_max;
    int dst = base + (mine - sums[tid]);   // exclusive prefix of this thread's run
    for (int w = w0; w < w1; ++w) {
        uint32_t x = bits[w];
        while (x != 0) {
            const int b = __ffs(x) - 1;
            if (dst < n_kv_max) {
                indices[dst] = w*32 + b;
            }
            ++dst;
            x &= x - 1;
        }
    }
    __syncthreads();

    for (int i = total + tid; i < n_kv_max; i += block_size) {
        indices[i] = -1;
    }
    __syncthreads();

    // the dependent grid reads indices, signal once the row is complete
    ggml_cuda_pdl_lc();
}
#endif // !defined(GGML_USE_MUSA)

// read per call, not once: the equivalence test runs both arms in one process
bool ggml_cuda_qsa_sparse_ids_flag() {
    const char * env = getenv("GGML_CUDA_QSA_SPARSE_IDS");
    return env != nullptr && atoi(env) != 0;
}

bool ggml_cuda_qsa_sparse_ids_debug_flag() {
    const char * env = getenv("GGML_CUDA_QSA_SPARSE_IDS_DEBUG");
    return env != nullptr && atoi(env) != 0;
}

// the selection node behind a mask, or null: only a reshape chain leaves the rows as the selection
// wrote them
static const ggml_tensor * ggml_cuda_qsa_selection(const ggml_tensor * mask) {
    const ggml_tensor * t = mask;
    for (int hop = 0; t != nullptr && hop < 4; ++hop) {
        if (t->op == GGML_OP_TOP_K_MASK) {
            // a prefixed selection's columns are shifted: the scan reads it
            return t->src[5] == nullptr ? t : nullptr;
        }
        if (t->op != GGML_OP_RESHAPE && t->op != GGML_OP_VIEW) {
            return nullptr;
        }
        if (t->src[0] == nullptr || t->src[0]->ne[0] != t->ne[0]) {
            return nullptr;
        }
        t = t->src[0];
    }
    return nullptr;
}

// A zero base row is what lets the ids stand in for the mask: a cell the base row hides is not in the
// scan's list even when the selection picks it, so anything but a zero fill needs the scan.
static bool ggml_cuda_qsa_selection_zero_base(const ggml_tensor * sel) {
    const ggml_tensor * base = sel->src[0];
    return base != nullptr && base->op == GGML_OP_FILL && ggml_get_op_params_f32(base, 0) == 0.0f;
}

// the selection whose ids stand in for this mask, or null when they cannot: this is the one place that
// decides it, so a marked mask is written back whenever the answer is null
static const ggml_tensor * ggml_cuda_qsa_ids_selection(const ggml_tensor * mask, const int64_t n_queries) {
    if (mask == nullptr || mask->ne[2] != 1 || n_queries < 1) {
        return nullptr;
    }
    const ggml_tensor * sel = ggml_cuda_qsa_selection(mask);
    if (sel == nullptr || !ggml_cuda_qsa_selection_zero_base(sel)) {
        return nullptr;
    }
    const ggml_tensor * top_k = sel->src[1];
    if (top_k == nullptr || top_k->type != GGML_TYPE_I32) {
        return nullptr;
    }
    // one list per query: the mask's rows have to be the selection's rows, flattened
    if (n_queries*mask->ne[3] != ggml_nrows(top_k)) {
        return nullptr;
    }
    const int n_top   = int(top_k->ne[0]);
    const int n_blk   = sel->src[3] ? int(sel->src[3]->ne[0]) : 0;
    const int n_extra = sel->src[4] ? int(sel->src[4]->ne[0])  : 0;
    const int n_cand  = (n_blk > 0 ? n_blk : 1)*n_top + n_extra;

    // the bitmap of the mask's columns plus one count per thread has to fit in shared memory
    const size_t shmem = size_t((int(mask->ne[0]) + 31)/32 + GGML_CUDA_QSA_IDS_BLOCK)*sizeof(int32_t);
    return n_cand >= 1 && shmem <= GGML_CUDA_QSA_IDS_MAX_SHMEM ? sel : nullptr;
}

// builds the sparse list of a one-query tile from the selection's ids; false leaves the caller on the
// scan, so a shape this does not cover costs nothing but the check
bool ggml_cuda_flash_attn_ext_qsa_sparse_ids(
        const ggml_tensor * mask, int32_t * indices, int32_t * counts, const int32_t ncols1,
        const int32_t n_queries, const int32_t n_kv_max, cudaStream_t stream) {
#ifdef GGML_USE_MUSA
    GGML_UNUSED_VARS(mask, indices, counts, ncols1, n_queries, n_kv_max, stream);
    return false;
#else
    if (!ggml_cuda_qsa_sparse_ids_flag() || ncols1 != 1 || n_kv_max < 1) {
        return false;
    }
    const ggml_tensor * sel = ggml_cuda_qsa_ids_selection(mask, n_queries);
    if (sel == nullptr) {
        return false;
    }

    const ggml_tensor * top_k  = sel->src[1];
    const ggml_tensor * score  = sel->src[2];
    const ggml_tensor * blocks = sel->src[3];
    const ggml_tensor * extra  = sel->src[4];

    const int n_top   = int(top_k->ne[0]);
    const int n_blk   = blocks ? int(blocks->ne[0]) : 0;
    const int n_extra = extra  ? int(extra->ne[0])  : 0;

    // the bitmap of the mask's columns plus one count per thread: past the default dynamic limit the
    // kernel needs the opt-in, which is once per process per device
    const int    n_words = (int(mask->ne[0]) + 31)/32;
    const size_t shmem   = size_t(n_words + GGML_CUDA_QSA_IDS_BLOCK)*sizeof(int32_t);
    if (shmem > GGML_CUDA_QSA_IDS_MAX_SHMEM) {
        return false;
    }
    if (shmem > 48*1024) {
        static const bool opted_in = [] {
            return cudaFuncSetAttribute((const void *) flash_attn_top_k_to_sparse_indices<GGML_CUDA_QSA_IDS_BLOCK>,
                       cudaFuncAttributeMaxDynamicSharedMemorySize, GGML_CUDA_QSA_IDS_MAX_SHMEM) == cudaSuccess;
        }();
        if (!opted_in) {
            return false;
        }
    }

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    const dim3 blocks_num((unsigned) n_queries, (unsigned) mask->ne[3], 1);
    const dim3 block_dim(GGML_CUDA_QSA_IDS_BLOCK, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params(blocks_num, block_dim, shmem, stream);

    ggml_cuda_kernel_launch(flash_attn_top_k_to_sparse_indices<GGML_CUDA_QSA_IDS_BLOCK>, launch_params,
            (const int32_t *) top_k->data,
            score  ? (const float   *) score->data  : nullptr,
            blocks ? (const int32_t *) blocks->data : nullptr,
            extra  ? (const int32_t *) extra->data  : nullptr,
            indices, counts,
            n_top, blocks ? int(blocks->ne[1]) : score ? int(score->ne[0]) : int(mask->ne[0]),
            n_blk, n_extra,
            int(mask->ne[0]), n_kv_max, int(top_k->ne[1]), int(top_k->ne[2]),
            top_k->nb[0]/si, top_k->nb[1]/si, top_k->nb[2]/si, top_k->nb[3]/si,
            score  ? score->nb[0]/sf  : 0, score ? score->nb[1]/sf : 0, score ? score->nb[2]/sf : 0, score ? score->nb[3]/sf : 0,
            blocks ? blocks->nb[0]/si : 0, blocks ? blocks->nb[1]/si : 0,
            extra  ? extra->nb[0]/si  : 0, extra ? extra->nb[1]/si : 0, extra ? extra->nb[2]/si : 0, extra ? extra->nb[3]/si : 0);
    CUDA_CHECK(cudaGetLastError());

    // GGML_CUDA_QSA_SPARSE_IDS_DEBUG=1: run the scan of the mask into a second buffer and compare the
    // two lists element by element. The claim is exact identity, so this is how it is checked. The
    // compare syncs and allocates on the host, which a capturing stream forbids.
    if (ggml_cuda_qsa_sparse_ids_debug_flag()) {
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
        if (capture != cudaStreamCaptureStatusNone) {
            static bool warned = false;
            if (!warned) {
                warned = true;
                GGML_LOG_WARN("%s: ids list not compared while the stream is capturing, run with GGML_CUDA_DISABLE_GRAPHS=1\n", __func__);
            }
            return true;
        }
        const size_t n_lists = size_t(n_queries)*mask->ne[3];
        const size_t n_ints  = size_t(n_kv_max)*n_lists;
        int32_t *    ref     = (int32_t *) malloc((n_ints + n_lists)*sizeof(int32_t));
        int32_t *    mine    = (int32_t *) malloc((n_ints + n_lists)*sizeof(int32_t));

        int32_t * ref_dev = nullptr;
        CUDA_CHECK(cudaMalloc(&ref_dev, (n_ints + n_lists)*sizeof(int32_t)));
        ggml_cuda_flash_attn_ext_compact_mask(mask, ref_dev, ref_dev + n_ints, n_queries, ncols1, n_kv_max, stream);
        CUDA_CHECK(cudaMemcpyAsync(ref,  ref_dev,  (n_ints + n_lists)*sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(mine, indices,  (n_ints + n_lists)*sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        int bad = 0;
        for (size_t i = 0; i < n_ints + n_lists && bad < 8; ++i) {
            if (ref[i] != mine[i]) {
                GGML_LOG_ERROR("qsa ids: mismatch at %zu: scan %d ids %d\n", i, ref[i], mine[i]);
                ++bad;
            }
        }
        GGML_LOG_ERROR("qsa ids: ne30 %lld n_queries %d n_kv_max %d n_top %d n_blk %d -> %s\n",
            (long long) mask->ne[0], n_queries, n_kv_max, n_top, n_blk, bad == 0 ? "IDENTICAL" : "DIFFERENT");
        CUDA_CHECK(cudaFree(ref_dev));
        free(ref);
        free(mine);
    }

    return true;
#endif // GGML_USE_MUSA
}

#if !defined(GGML_USE_MUSA)

// The scan above walks every column of a row from a single block, so at 115k columns it runs 57
// iterations of 2048 columns on one block per index list and reaches ~2 GB/s on a card that can
// stream an order of magnitude more. Splitting the columns across blocks changes only where the
// write offset comes from: it is the exclusive prefix of the per-chunk counts, which is exactly the
// value row_count held at that point in the original loop. The predicate, the per-chunk ascending
// emit and both caps are the original's, so the two lists are identical element for element.
template <int ncols1, bool oob>
__launch_bounds__(256, 1)
static __global__ void flash_attn_mask_count_chunks(
        const half * mask_ptr, int32_t * chunk_counts, const int ne30, const int n_queries,
        const int64_t s31, const int64_t s33, const int n_chunks, const int chunk_len, const int n_groups) {
    ggml_cuda_pdl_sync();

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int values_per_lane = 8;
    const int tid      = threadIdx.x;
    const int warp     = tid / warp_size;
    const int lane     = tid % warp_size;
    const int sequence = blockIdx.y;
    const int group    = blockIdx.x / n_chunks;
    const int chunk    = blockIdx.x % n_chunks;

    const int q0 = group*ncols1;
    const int q1 = min(q0 + ncols1, n_queries);

    const int i_begin = chunk*chunk_len;
    const int i_end   = min(i_begin + chunk_len, ne30);

    const half * mask = mask_ptr + sequence*s33 + q0*s31;

    __shared__ int warp_offsets[256/warp_size];

    int total = 0;
    for (int i0 = i_begin; i0 < i_end; i0 += blockDim.x*values_per_lane) {
        int warp_count = 0;
#pragma unroll
        for (int item = 0; item < values_per_lane; ++item) {
            const int i = i0 + (warp*values_per_lane + item)*warp_size + lane;
            bool selected = false;
            if (i < i_end) {
#pragma unroll
                for (int q = 0; q < ncols1; ++q) {
                    selected |= (!oob || q < q1 - q0) && isfinite(__half2float(mask[q*s31 + i]));
                }
            }
            warp_count += ggml_cuda_popc(ggml_cuda_ballot((int) selected));
        }

        if (lane == 0) {
            warp_offsets[warp] = warp_count;
        }
        __syncthreads();

        if (tid == 0) {
#pragma unroll
            for (int iw = 0; iw < 256/warp_size; ++iw) {
                total += warp_offsets[iw];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        chunk_counts[(int64_t(sequence)*n_groups + group)*n_chunks + chunk] = total;
    }
}

template <int ncols1, bool oob>
__launch_bounds__(256, 1)
static __global__ void flash_attn_mask_emit_chunks(
        const half * mask_ptr, int32_t * indices_ptr, int32_t * counts_ptr, const int32_t * chunk_counts,
        const int ne30, const int n_queries, const int n_kv_max,
        const int64_t s31, const int64_t s33, const int n_chunks, const int chunk_len, const int n_groups) {
    ggml_cuda_pdl_sync();

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int values_per_lane = 8;
    const int tid      = threadIdx.x;
    const int warp     = tid / warp_size;
    const int lane     = tid % warp_size;
    const int sequence = blockIdx.y;
    const int group    = blockIdx.x / n_chunks;
    const int chunk    = blockIdx.x % n_chunks;

    const int q0 = group*ncols1;
    const int q1 = min(q0 + ncols1, n_queries);

    const int i_begin = chunk*chunk_len;
    const int i_end   = min(i_begin + chunk_len, ne30);

    const half * mask = mask_ptr + sequence*s33 + q0*s31;
    int32_t *    indices = indices_ptr + (int64_t(sequence)*n_groups + group)*n_kv_max;

    __shared__ int warp_offsets[256/warp_size];
    __shared__ int chunk_count;
    __shared__ int local_count;
    __shared__ int row_base;
    __shared__ int row_total;

    if (tid == 0) {
        const int32_t * counts = chunk_counts + (int64_t(sequence)*n_groups + group)*n_chunks;

        int offset = 0;
        int base   = 0;
        for (int c = 0; c < n_chunks; ++c) {
            if (c == chunk) {
                base = offset;
            }
            offset += counts[c];
        }
        row_base  = base;
        row_total = offset;
        local_count = 0;
    }
    __syncthreads();

    for (int i0 = i_begin; i0 < i_end; i0 += blockDim.x*values_per_lane) {
        ggml_cuda_thread_mask_t selected_warp[values_per_lane];
        int warp_count = 0;
#pragma unroll
        for (int item = 0; item < values_per_lane; ++item) {
            const int i = i0 + (warp*values_per_lane + item)*warp_size + lane;
            bool selected = false;
            if (i < i_end) {
#pragma unroll
                for (int q = 0; q < ncols1; ++q) {
                    selected |= (!oob || q < q1 - q0) && isfinite(__half2float(mask[q*s31 + i]));
                }
            }
            selected_warp[item] = ggml_cuda_ballot((int) selected);
            warp_count += ggml_cuda_popc(selected_warp[item]);
        }

        if (lane == 0) {
            warp_offsets[warp] = warp_count;
        }
        __syncthreads();

        if (tid == 0) {
            int offset = 0;
#pragma unroll
            for (int iw = 0; iw < 256/warp_size; ++iw) {
                const int count = warp_offsets[iw];
                warp_offsets[iw]  = offset;
                offset += count;
            }
            chunk_count = offset;
        }
        __syncthreads();

        const ggml_cuda_thread_mask_t lane_mask = lane == 0 ? 0 : ((ggml_cuda_thread_mask_t)1 << lane) - 1;
        int warp_item_offset = 0;
#pragma unroll
        for (int item = 0; item < values_per_lane; ++item) {
            const int i = i0 + (warp*values_per_lane + item)*warp_size + lane;
            const int dst = row_base + local_count + warp_offsets[warp] + warp_item_offset +
                            ggml_cuda_popc(selected_warp[item] & lane_mask);
            if ((selected_warp[item] & ((ggml_cuda_thread_mask_t)1 << lane)) && dst < n_kv_max) {
                indices[dst] = i;
            }
            warp_item_offset += ggml_cuda_popc(selected_warp[item]);
        }
        __syncthreads();

        if (tid == 0) {
            local_count += chunk_count;
        }
        __syncthreads();
    }

    // the tail and the count are written by one block per list. The fill range starts at the total of
    // all chunks, and every chunk writes inside its own part of that total, so nothing written here
    // can overlap what another block of this launch is writing.
    if (chunk == 0) {
        const int count = min(row_total, n_kv_max);
        for (int i = count + tid; i < n_kv_max; i += blockDim.x) {
            indices[i] = -1;
        }
        if (tid == 0) {
            counts_ptr[int64_t(sequence)*n_groups + group] = count;
        }
    }
    __syncthreads();

    // the dependent grid reads indices, signal once the row is complete
    ggml_cuda_pdl_lc();
}
#endif // !defined(GGML_USE_MUSA)

void ggml_cuda_flash_attn_ext_compact_mask(
        const ggml_tensor * mask, int32_t * indices, int32_t * counts, int32_t n_queries, int32_t ncols1, int32_t n_kv_max, cudaStream_t stream) {
#ifdef GGML_USE_MUSA
    GGML_UNUSED_VARS(mask, indices, counts, n_queries, ncols1, n_kv_max, stream);
    GGML_ABORT("sparse flash attention is not supported on MUSA");
#else
    const int64_t s31 = mask->nb[1] / sizeof(half);
    const int64_t s33 = mask->nb[3] / sizeof(half);
    const dim3 blocks_num((n_queries + ncols1 - 1)/ncols1, mask->ne[3], 1);
    // the last group of queries is partial only if ncols1 does not divide n_queries
    GGML_ASSERT(ncols1 == 1 || ncols1 == 8);

    if (mask->ne[0] % 8 == 0 && s31 % 8 == 0 && s33 % 8 == 0 && (uintptr_t) mask->data % 16 == 0) {
        launch_mask_to_sparse_indices<true>(mask, indices, counts, n_queries, ncols1, n_kv_max, s31, s33, blocks_num, stream);
    } else {
        launch_mask_to_sparse_indices<false>(mask, indices, counts, n_queries, ncols1, n_kv_max, s31, s33, blocks_num, stream);
    }
#endif // !defined(GGML_USE_MUSA)
}

// One column chunk of the split scan is a whole number of iterations of the original loop, so a chunk
// boundary never falls inside an iteration and the per-chunk emit stays the original's.
#define GGML_CUDA_SPARSE_SCAN_ITER (256*8)

int ggml_cuda_sparse_scan_chunks(const ggml_tensor * mask, const int32_t ncols1, const int32_t n_queries) {
#ifdef GGML_USE_MUSA
    GGML_UNUSED_VARS(mask, ncols1, n_queries);
    return 1;
#else
    GGML_UNUSED(ncols1);

    // read per call, not once: the equivalence test runs both arms in one process
    const char * env = getenv("GGML_CUDA_SPARSE_SCAN_CHUNKS");
    int          n_chunks = env != nullptr ? atoi(env) : 1;

    if (n_chunks < 2 || n_queries < 1) {
        return 1;
    }
    n_chunks = std::min(n_chunks, 64);
    n_chunks = std::min<int64_t>(n_chunks, (mask->ne[0] + GGML_CUDA_SPARSE_SCAN_ITER - 1)/GGML_CUDA_SPARSE_SCAN_ITER);

    return n_chunks < 2 ? 1 : n_chunks;
#endif // GGML_USE_MUSA
}

void ggml_cuda_flash_attn_ext_compact_mask_chunked(
        const ggml_tensor * mask, int32_t * indices, int32_t * counts, int32_t * chunk_counts,
        int32_t n_queries, int32_t ncols1, int32_t n_kv_max, int32_t n_chunks, cudaStream_t stream) {
#ifdef GGML_USE_MUSA
    GGML_UNUSED_VARS(mask, indices, counts, chunk_counts, n_queries, ncols1, n_kv_max, n_chunks, stream);
    GGML_ABORT("sparse flash attention is not supported on MUSA");
#else
    const int64_t s31 = mask->nb[1] / sizeof(half);
    const int64_t s33 = mask->nb[3] / sizeof(half);

    const int n_groups = (n_queries + ncols1 - 1)/ncols1;
    // round the chunk up to a whole iteration, then recount so that no chunk comes out empty
    int chunk_len = (int) ((((mask->ne[0] + n_chunks - 1)/n_chunks) + GGML_CUDA_SPARSE_SCAN_ITER - 1)/
                            GGML_CUDA_SPARSE_SCAN_ITER)*GGML_CUDA_SPARSE_SCAN_ITER;
    n_chunks = int((mask->ne[0] + chunk_len - 1)/chunk_len);

    const dim3 blocks_num(n_chunks*n_groups, mask->ne[3], 1);
    const dim3 block_dim(256, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params(blocks_num, block_dim, 0, stream);

    // the last group of queries is partial only if ncols1 does not divide n_queries
    GGML_ASSERT(ncols1 == 1 || ncols1 == 8);
    const auto count_kernel = ncols1 == 1        ? flash_attn_mask_count_chunks<1, false> :
                              n_queries % 8 != 0 ? flash_attn_mask_count_chunks<8, true>  :
                                                   flash_attn_mask_count_chunks<8, false>;
    const auto emit_kernel  = ncols1 == 1        ? flash_attn_mask_emit_chunks<1, false> :
                              n_queries % 8 != 0 ? flash_attn_mask_emit_chunks<8, true>  :
                                                   flash_attn_mask_emit_chunks<8, false>;

    ggml_cuda_kernel_launch(count_kernel, launch_params,
        (const half *) mask->data, chunk_counts, int(mask->ne[0]), n_queries, s31, s33, n_chunks, chunk_len, n_groups);
    ggml_cuda_kernel_launch(emit_kernel, launch_params,
        (const half *) mask->data, indices, counts, chunk_counts,
        int(mask->ne[0]), n_queries, n_kv_max, s31, s33, n_chunks, chunk_len, n_groups);
    CUDA_CHECK(cudaGetLastError());

    // GGML_CUDA_SPARSE_SCAN_DEBUG=1: run the single-block scan into a second buffer and compare the
    // two lists element by element. The claim of the split scan is exact identity, so this is how it
    // is checked; the sweep of shapes to run it over is in tests/test-backend-ops.cpp.
    if (getenv("GGML_CUDA_SPARSE_SCAN_DEBUG") != nullptr) {
        const size_t n_lists = size_t(n_groups)*mask->ne[3];
        const size_t n_ints  = size_t(n_kv_max)*n_lists;
        int32_t *    ref     = (int32_t *) malloc(2*(n_ints + n_lists)*sizeof(int32_t));
        int32_t *    mine    = ref + n_ints + n_lists;

        int32_t * ref_dev = nullptr;
        CUDA_CHECK(cudaMalloc(&ref_dev, (n_ints + n_lists)*sizeof(int32_t)));
        ggml_cuda_flash_attn_ext_compact_mask(mask, ref_dev, ref_dev + n_ints, n_queries, ncols1, n_kv_max, stream);
        CUDA_CHECK(cudaMemcpyAsync(ref,  ref_dev,  (n_ints + n_lists)*sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(mine, indices,  (n_ints + n_lists)*sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        int bad = 0;
        // only the ids and the counts are meaningful: 2*(n_ints + n_lists) would run the second half
        // of the host buffer against itself shifted by one list
        for (size_t i = 0; i < n_ints + n_lists && bad < 8; ++i) {
            if (ref[i] != mine[i]) {
                GGML_LOG_ERROR("sparse scan: mismatch at %zu: single %d split %d\n", i, ref[i], mine[i]);
                ++bad;
            }
        }
        GGML_LOG_ERROR("sparse scan: ne30 %lld n_queries %d ncols1 %d n_kv_max %d n_chunks %d chunk_len %d -> %s\n",
            (long long) mask->ne[0], n_queries, ncols1, n_kv_max, n_chunks, chunk_len,
            bad == 0 ? "IDENTICAL" : "DIFFERENT");
        CUDA_CHECK(cudaFree(ref_dev));
        free(ref);
    }
#endif // GGML_USE_MUSA
}

#ifdef GGML_USE_HIP
bool ggml_cuda_flash_attn_ext_tile_shall_use_sparse(const int cc, const ggml_tensor * dst, const int DKQ, const int DV) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * mask = dst->src[3];

    const int n_kv_max = ggml_get_op_params_i32(dst, 4);
    const int64_t n_kv = K->ne[1];

    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    // the sparse tile variants are compiled without logit softcap, see ggml_cuda_flash_attn_ext_tile_may_use_sparse
    if (!mask || mask->ne[0] != n_kv || mask->ne[1] < Q->ne[1] ||
        mask->ne[2] != 1 || dst->src[5] || n_kv_max <= 0 || max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }

    // CDNA and RDNA: the cost of the sparse kernel grows with the number of gathered rows nq*n_kv_max,
    // the break even depends on the fraction of selected positions n_kv_max/n_kv. Tuned on gfx908, gfx1100 and gfx1201.
    const int64_t n_gather = Q->ne[1]*int64_t(n_kv_max);
    if (GGML_CUDA_CC_IS_CDNA(cc)) {
        if (4*int64_t(n_kv_max) > n_kv) {
            return 2*n_gather <= n_kv;
        }
        return n_gather <= (8*int64_t(n_kv_max) > n_kv ? 4 : 8)*n_kv;
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc) || GGML_CUDA_CC_IS_RDNA3(cc)) {
        if (2*int64_t(n_kv_max) > n_kv) {
            return false;
        }
        return 4*int64_t(n_kv_max) > n_kv ? n_gather <= 4*n_kv : true;
    }
    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
        if (2*int64_t(n_kv_max) > n_kv) {
            return false;
        }
        if (4*int64_t(n_kv_max) > n_kv) {
            return n_gather <= n_kv;
        }
        return 8*int64_t(n_kv_max) > n_kv ? n_gather <= 2*n_kv : true;
    }

    if (GGML_CUDA_CC_IS_GCN(cc)) {
        // Sparse compaction is not beneficial when the selected positions exceed 25% of the KV cache.
        if (n_kv_max > n_kv/4) {
            return false;
        }

        const int gqa_ratio = Q->ne[2] / K->ne[2];

        if (DKQ == 72 && DV == 72) {
            return n_kv >= 8192;
        }
        if (DKQ == 80 && DV == 80) {
            return n_kv >= 16384;
        }
        if (DKQ == 96 && DV == 96) {
            return n_kv >= 16384;
        }
        if (DKQ == 112 && DV == 112) {
            return n_kv >= 16384;
        }
        if (DKQ == 128 && DV == 128) {
            return n_kv >= 8192;
        }
        if (DKQ == 192 && DV == 128) {
            return n_kv >= 16384;
        }
        if (DKQ == 256 && DV == 256) {
            if (gqa_ratio == 2) {
                return (n_kv_max <= DKQ && n_kv >= 16384) ||
                       (n_kv >= 32768 && (Q->ne[1] == 1 || n_kv_max <= 2*DKQ));
            }
            return n_kv >= 4096 && (Q->ne[1] == 1 || n_kv_max < n_kv/8);
        }
        if (DKQ == 320 && DV == 256) {
            return n_kv >= 65536 && gqa_ratio >= 64;
        }
        if (DKQ == 512 && DV == 512) {
            return n_kv >= 16384 && gqa_ratio >= 16;
        }
        if (DKQ == 576 && DV == 512) {
            return n_kv >= 32768 && gqa_ratio >= 32;
        }
    }

    return false;
}
#endif // GGML_USE_HIP

#ifdef GGML_USE_HIP
// GGML_HIP_SPARSE_FA=1 lets RDNA gather the selected K/V rows in the sparse MMA kernel instead of
// attending the full f16 mask; 2 forces the gather at any depth the kernel accepts, to time both arms.
static int ggml_cuda_hip_sparse_fa_mode() {
    static const int mode = [] {
        const char * env = getenv("GGML_HIP_SPARSE_FA");
        return env != nullptr ? atoi(env) : 0;
    }();
    return mode;
}

// GGML_HIP_FA_KV_ROWS=1: flash attention over K/V row lists (ggml_flash_attn_ext_rows) on RDNA WMMA, so a QSA
// prefill attends each group's selected cells instead of the whole cache under a mask
static bool ggml_cuda_hip_fa_kv_rows(const int cc) {
    static const bool on = [] {
        const char * env = getenv("GGML_HIP_FA_KV_ROWS");
        return env != nullptr && atoi(env) != 0;
    }();
    return on && amd_wmma_available(cc) &&
        (GGML_CUDA_CC_IS_RDNA3_5(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc) || GGML_CUDA_CC_IS_RDNA4(cc));
}

// GGML_HIP_QSA_UNION=1: prompt lists of 4 queries at head dim 256 and 12 Q heads per K/V head take Gufo's packed
// kernel (fattn-qsa-union.cuh) on gfx11: 48 rows without padding, keys in 16-cell tiles of the list
static bool ggml_cuda_hip_qsa_union(const int cc, const ggml_tensor * dst) {
    static const bool on = [] {
        const char * env = getenv("GGML_HIP_QSA_UNION");
        return env != nullptr && atoi(env) != 0;
    }();
    if (!on || !GGML_CUDA_CC_IS_RDNA3(cc)) {
        return false;
    }
    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * kv_rows = dst->src[5];

    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    return kv_rows && mask && dst->src[4] == nullptr && !ggml_flash_attn_ext_has_bias(dst) &&
        max_bias == 0.0f && logit_softcap == 0.0f &&
        Q->type == GGML_TYPE_F32 && K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16 &&
        mask->type == GGML_TYPE_F16 && kv_rows->type == GGML_TYPE_I32 && dst->type == GGML_TYPE_F32 &&
        Q->ne[0] == 256 && K->ne[0] == 256 && V->ne[0] == 256 && Q->ne[1] == 4 &&
        K->ne[2] == V->ne[2] && Q->ne[2] == 12*K->ne[2] && K->ne[3] == 1 && V->ne[3] == 1 &&
        mask->ne[0] == kv_rows->ne[0] && kv_rows->ne[0] <= INT32_MAX && mask->ne[1] >= 4 && mask->ne[2] == 1 && Q->ne[3] % mask->ne[3] == 0 &&
        kv_rows->ne[1] == Q->ne[3] && kv_rows->nb[0] == sizeof(int32_t) && mask->nb[0] == sizeof(half) &&
        Q->nb[0] == sizeof(float) && Q->nb[1] % 16 == 0 && Q->nb[2] % 16 == 0 && Q->nb[3] % 16 == 0 &&
        K->nb[0] == sizeof(half) && K->nb[1] % 16 == 0 && K->nb[2] % 16 == 0 &&
        V->nb[0] == sizeof(half) && V->nb[1] % 16 == 0 && V->nb[2] % 16 == 0 &&
        ggml_is_contiguous(dst);
}

static void ggml_cuda_flash_attn_ext_mma_f16(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// out: max |a - b|, sum (a - b)^2, NaN count, sum b^2, index of the max
static __global__ void qsa_union_diff(const float * a, const float * b, int64_t n, float * out, unsigned long long * worst) {
    float mx = 0.0f, d2 = 0.0f, r2 = 0.0f;
    int nan = 0;
    int64_t imx = 0;
    for (int64_t i = blockIdx.x*(int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x*blockDim.x) {
        const float d = fabsf(a[i] - b[i]);
        if (!(d == d)) {
            nan++;
            continue;
        }
        if (d > mx) {
            mx  = d;
            imx = i;
        }
        d2 += d*d;
        r2 += b[i]*b[i];
    }
    atomicMax((int *) &out[0], __float_as_int(mx));
    atomicAdd(&out[1], d2);
    atomicAdd((int *) &out[2], nan);
    atomicAdd(&out[3], r2);
    atomicMax(worst, ((unsigned long long) __float_as_uint(mx) << 32) | (unsigned long long) imx);
}

// gate, out: GGML_HIP_QSA_UNION_GATE, the store multiplies by sigmoid(gate) and writes the n_out real tokens of out
static void ggml_cuda_flash_attn_ext_qsa_union(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate = nullptr, ggml_tensor * out = nullptr) {
    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * kv_rows = dst->src[5];

    float scale = 1.0f;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));

    const int64_t n_res    = kv_rows->ne[0];
    const int64_t n_slices = Q->ne[3];
    cudaStream_t  stream   = ctx.stream();

    static bool logged = false;
    if (!logged) {
        logged = true;
        GGML_LOG_INFO("%s: GGML_HIP_QSA_UNION route, %lld lists of %lld cells\n", __func__, (long long) n_slices, (long long) n_res);
    }

    qsa_union::attn<<<n_slices*K->ne[2], qsa_union::kThreads, 0, stream>>>(
        (const float *) Q->data, (const half *) K->data, (const half *) V->data,
        (const int32_t *) kv_rows->data, (const half *) mask->data, (float *) (out ? out->data : dst->data), scale,
        int(n_res), int(K->ne[2]),
        Q->nb[1]/sizeof(float), Q->nb[2]/sizeof(float), Q->nb[3]/sizeof(float),
        K->nb[1]/sizeof(half), K->nb[2]/sizeof(half), V->nb[1]/sizeof(half), V->nb[2]/sizeof(half),
        kv_rows->nb[1]/sizeof(int32_t), mask->nb[1]/sizeof(half), mask->nb[3]/sizeof(half), int(mask->ne[3]),
        gate ? (const float *) gate->data : nullptr, gate ? gate->nb[1]/sizeof(float) : 0, gate ? gate->nb[2]/sizeof(float) : 0,
        gate ? int(gate->ne[2]) : 0);
    CUDA_CHECK(cudaGetLastError());
    if (gate != nullptr) {
        return;
    }

    // GGML_HIP_QSA_UNION_CHECK=1 (diagnostic, syncs): also run the kv_rows MMA kernel and log the difference
    static const bool check = [] {
        const char * e = getenv("GGML_HIP_QSA_UNION_CHECK");
        return e != nullptr && atoi(e) != 0;
    }();
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    if (check && cudaStreamIsCapturing(stream, &capture) == cudaSuccess && capture == cudaStreamCaptureStatusNone) {
        const int64_t n = ggml_nelements(dst);
        ggml_cuda_pool_alloc<float> mine(ctx.pool(), n);
        ggml_cuda_pool_alloc<float> stats(ctx.pool(), 6);
        CUDA_CHECK(cudaMemcpyAsync(mine.get(), dst->data, n*sizeof(float), cudaMemcpyDeviceToDevice, stream));
        ggml_cuda_flash_attn_ext_mma_f16(ctx, dst);
        CUDA_CHECK(cudaMemsetAsync(stats.get(), 0, 6*sizeof(float), stream));
        qsa_union_diff<<<256, 256, 0, stream>>>(mine.get(), (const float *) dst->data, n, stats.get(),
            (unsigned long long *) (stats.get() + 4));
        float h[6];
        CUDA_CHECK(cudaMemcpyAsync(h, stats.get(), sizeof(h), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        int nan;
        memcpy(&nan, &h[2], sizeof(int));
        unsigned long long w;
        memcpy(&w, &h[4], sizeof(w));
        const int64_t iw = (int64_t) (w & 0xFFFFFFFFull);
        // dst [256, n_head, 4, lists]
        const int64_t nh = Q->ne[2];
        const int64_t wl = iw/(256*nh*4), wq = iw/(256*nh) % 4, wh = iw/256 % nh;

        // the worst row recomputed on the host in double: which kernel is off
        std::vector<int32_t> rows(n_res);
        std::vector<half>    mrow(n_res);
        std::vector<float>   qrow(256), o_mine(256), o_old(256);
        CUDA_CHECK(cudaMemcpy(rows.data(), (const char *) kv_rows->data + wl*kv_rows->nb[1], n_res*sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(mrow.data(), (const char *) mask->data + (wl % mask->ne[3])*mask->nb[3] + wq*mask->nb[1], n_res*sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(qrow.data(), (const char *) Q->data + wl*Q->nb[3] + wq*Q->nb[1] + wh*Q->nb[2], 256*sizeof(float), cudaMemcpyDeviceToHost));
        const int64_t o_off = ((wl*4 + wq)*nh + wh)*256;
        CUDA_CHECK(cudaMemcpy(o_mine.data(), mine.get() + o_off, 256*sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(o_old.data(), (const float *) dst->data + o_off, 256*sizeof(float), cudaMemcpyDeviceToHost));
        const int64_t kvh = wh / (nh / K->ne[2]);
        std::vector<double> acc(256, 0.0);
        std::vector<half> kr(256), vr(256);
        double mx = -INFINITY, sum = 0.0;
        std::vector<std::pair<double, int64_t>> sc;
        for (int64_t i = 0; i < n_res; ++i) {
            const float m = __half2float(mrow[i]);
            if (rows[i] < 0 || !(m > -INFINITY)) {
                continue;
            }
            CUDA_CHECK(cudaMemcpy(kr.data(), (const char *) K->data + rows[i]*K->nb[1] + kvh*K->nb[2], 256*sizeof(half), cudaMemcpyDeviceToHost));
            double d = 0.0;
            for (int j = 0; j < 256; ++j) {
                d += (double) qrow[j]*__half2float(kr[j]);
            }
            sc.emplace_back(d*scale + m, i);
            mx = std::max(mx, d*scale + m);
        }
        for (auto & [v, i] : sc) {
            CUDA_CHECK(cudaMemcpy(vr.data(), (const char *) V->data + rows[i]*V->nb[1] + kvh*V->nb[2], 256*sizeof(half), cudaMemcpyDeviceToHost));
            const double w = exp(v - mx);
            sum += w;
            for (int j = 0; j < 256; ++j) {
                acc[j] += w*__half2float(vr[j]);
            }
        }
        double e_mine = 0.0, e_old = 0.0, n_ref = 0.0;
        for (int j = 0; j < 256; ++j) {
            const double r = sum > 0 ? acc[j]/sum : 0.0;
            e_mine = std::max(e_mine, fabs(o_mine[j] - r));
            e_old  = std::max(e_old,  fabs(o_old[j]  - r));
            n_ref  = std::max(n_ref, fabs(r));
        }
        GGML_LOG_INFO("qsa_union_check %s lists %lld n_res %lld K cells %lld: max |d| %.3e nmse %.3e nan %d at list %lld query %lld head %lld"
            " keys %zu: exact max |ref| %.3e, union err %.3e, mma err %.3e\n",
            dst->name, (long long) n_slices, (long long) n_res, (long long) K->ne[1], h[0], h[3] > 0 ? h[1]/h[3] : 0.0, nan,
            (long long) wl, (long long) wq, (long long) wh, sc.size(), n_ref, e_mine, e_old);
    }
}

static bool ggml_cuda_hip_sparse_fa(const int cc) {
    return ggml_cuda_hip_sparse_fa_mode() != 0 && amd_wmma_available(cc) &&
        (GGML_CUDA_CC_IS_RDNA3_5(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc) || GGML_CUDA_CC_IS_RDNA4(cc));
}
#endif // GGML_USE_HIP

bool ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(const int cc, const ggml_tensor * dst, const int ncols1, const int ncols2) {
#ifdef GGML_USE_MUSA
    GGML_UNUSED_VARS(cc, dst, ncols1, ncols2);
    return false;
#else
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    // On CDNA only the DKQ=576 kernel variant with ncols2=16 is compiled with sparse support.
    if (amd_mfma_available(cc) && !ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(int(Q->ne[0]), int(V->ne[0]), 1, 16)) {
        return false;
    }

    const int32_t n_kv_max = ggml_get_op_params_i32(dst, 4);

    // the dense kernel handles up to 64/ncols2 queries per K/V pass, the single-query gather has to beat that
    const int64_t n_gather = (ncols1 == 1 ? std::min<int64_t>(Q->ne[1], 64/ncols2) : ncols1) * (int64_t) n_kv_max;

    int64_t depth_min = std::max<int64_t>(4096, GGML_CUDA_CC_IS_NVIDIA(cc) ? 2*n_gather : 2LL*n_kv_max);
#ifdef GGML_USE_HIP
    // WMMA compiles the gather only as the wide (8, 8) tile at head dim 256, the kernel drops narrower tiles
    const bool hip_sparse = ggml_cuda_hip_sparse_fa(cc) && ncols1 == 8 && ncols2 == 8 &&
        Q->ne[0] == 256 && V->ne[0] == 256;
    if (hip_sparse && ggml_cuda_hip_sparse_fa_mode() != 2) {
        // the (8, 8) list can hold ncols1*n_kv_max rows, the same bound the NVIDIA wide gather uses
        depth_min = std::max(depth_min, 2*n_gather);
    }
#else
    const bool hip_sparse = false;
#endif // GGML_USE_HIP

    return ((GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc)) || amd_mfma_available(cc) || hip_sparse) &&
        dst->src[5] == nullptr && mask != nullptr && n_kv_max > 0 && max_bias == 0.0f && logit_softcap == 0.0f &&
        mask->ne[0] == K->ne[1] && mask->ne[1] >= Q->ne[1] && mask->ne[2] == 1 &&
        K->ne[1] >= depth_min;
#endif // !defined(GGML_USE_MUSA)
}

template <int DKQ, int DV, int ncols2, ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * Q = dst->src[0];

#if !defined(GGML_USE_MUSA)
    if constexpr (ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(DKQ, DV, 1, ncols2)) {
        // a sparse variant at the full tile width gathers the union of its queries once, prefer it for large batches
        constexpr bool has_wide_sparse = ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(DKQ, DV, 64/ncols2, ncols2);
        if (!(has_wide_sparse && Q->ne[1] > 32/ncols2) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, ncols2)) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 1, ncols2, type_K, type_V>(ctx, dst);
            return;
        }
    }
#ifdef GGML_USE_HIP
    if constexpr (ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(DKQ, DV, 64/ncols2, ncols2)) {
        // the NVIDIA dispatch above never launches the wide sparse variant; on RDNA it is the only sparse kernel the
        // WMMA device code compiles, so GGML_HIP_SPARSE_FA has to launch it here
        if (Q->ne[1] > 32/ncols2 && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 64/ncols2, ncols2)) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 64/ncols2, ncols2, type_K, type_V>(ctx, dst);
            return;
        }
    }
#endif // GGML_USE_HIP
#endif // !defined(GGML_USE_MUSA)

    if constexpr (ncols2 <= 8) {
        if (turing_mma_available(cc) && Q->ne[1] <= 8/ncols2) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 8/ncols2, ncols2, type_K, type_V>(ctx, dst);
            return;
        }
    }

    if constexpr (ncols2 <= 16) {
        if (Q->ne[1] <= 16/ncols2) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 16/ncols2, ncols2, type_K, type_V>(ctx, dst);
            return;
        }
    }

    if (Q->ne[1] <= 32/ncols2 || (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_TURING) ||
            (GGML_CUDA_CC_IS_AMD(cc) && DKQ > 256)) {
        ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 32/ncols2, ncols2, type_K, type_V>(ctx, dst);
        return;
    }

    ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 64/ncols2, ncols2, type_K, type_V>(ctx, dst);
}

static constexpr int ggml_cuda_flash_attn_ext_mma_f16_ncols2_max(const int dkq) {
    switch (dkq) {
        case  40: return  1;
        case  72: return  1;
        case  96: return  2;
        case 112: return  1;
        case 192: return 16;
        case 320: return 32;
        case 576: return 16;
        default:  return  8;
    }
}

static int ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(const int cc, const ggml_tensor * dst) {
    const ggml_tensor * KQV     = dst;
    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * sinks   = dst->src[4];
    const ggml_tensor * kv_rows = dst->src[5];

    // with kv_rows the kernel iterates over the mask columns
    const int64_t n_kv = kv_rows ? kv_rows->ne[0] : K->ne[1];

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    // Edge cases like no mask, ALiBi, unpadded K/V, or misaligned addresses for large data transfers
    //     are put into the template specialization without GQA optimizations.
    // a mask with a head dimension is not shared by the Q heads of a K/V head, an indexed bias is read per Q head (grouping it is slower on RDNA3)
    bool use_gqa_opt = mask && mask->ne[2] == 1 && max_bias == 0.0f && n_kv % FATTN_KQ_STRIDE == 0 &&
        !(ggml_flash_attn_ext_bias_is_indexed(dst) && GGML_CUDA_CC_IS_RDNA3(cc));
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                use_gqa_opt = false;
                break;
            }
        }
    }
    // on Ampere and newer the bias bins of grouped Q heads are staged in shared memory with 16 byte copies
    if (ggml_flash_attn_ext_bias_is_indexed(dst) && cp_async_available(cc) && ((uintptr_t) dst->src[7]->data) % 16 != 0) {
        use_gqa_opt = false;
    }

    if (!use_gqa_opt) {
        return 1;
    }

    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
    const int gqa_ratio = Q->ne[2] / K->ne[2];

#ifdef GGML_USE_HIP
    // GGML_HIP_FA_KV_ROWS: the gathered rows are read once per tile from memory, so a tile takes as many Q heads
    // of its K/V head as fit: all of them (padded to 16) for lists of up to 4 queries, 8 per tile for 8
    if (kv_rows && ggml_cuda_hip_fa_kv_rows(cc) && Q->ne[0] == 256 && gqa_ratio > 8 && gqa_ratio <= 16) {
        return Q->ne[1] <= 4 ? 16 : 8;
    }
    // GGML_HIP_SPARSE_FA: the sparse gather is only compiled as the (8, 8) tile at DK=256, override the
    // waste-minimizing pick below (which lands on ncols2=4 for gqa 12) when the gather will be used.
    if (ggml_cuda_hip_sparse_fa(cc) && Q->ne[0] == 256 && gqa_ratio > 8 &&
            ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 8, 8)) {
        return 8;
    }
#endif // GGML_USE_HIP

    const int ncols2_max = ggml_cuda_flash_attn_ext_mma_f16_ncols2_max(int(Q->ne[0]));

    // RDNA3.5, small batches with long K/V: pad GQA 6 to 8 columns so that K/V are read once per K/V head.
    // With fewer than 8 K/V heads or 32768 K/V cells the kernels without padding are faster.
    // Not with sinks: the kernel would read sinks past the last Q head for the padded columns.
    if (GGML_CUDA_CC_IS_RDNA3_5(cc) && gqa_ratio == 6 && Q->ne[1] <= 8 && K->ne[2] >= 8 && n_kv >= 32768 && !sinks) {
        return 8;
    }

    // On Volta and RDNA it is preferable to minimize wasted compute vs. duplicate I/O for the mask:
    int ncols2 = 1;
    if (cc == GGML_CUDA_CC_VOLTA || (amd_wmma_available(cc) && gqa_ratio % 2 == 0)) {
        while (gqa_ratio % (2*ncols2) == 0 && ncols2 < ncols2_max) {
            ncols2 *= 2;
        }
    } else {
        while (gqa_ratio > ncols2 && ncols2 < ncols2_max) {
            ncols2 *= 2;
        }
    }
    if (Q->ne[0] == 80 && ncols2 == 2) { // Gap in the compiled ncols2 values.
        return 1;
    }
    return ncols2;
}

template <int DKQ, int DV, ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;

    const int ncols2 = ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(cc, dst);

    switch (ncols2) {
        case 16:
            if constexpr (DKQ == 256 && DV == 256) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 16, type_K, type_V>(ctx, dst);
                break;
            } else {
                GGML_ABORT("fatal error");
            }
        case 8:
            if constexpr (DKQ == 64 || DKQ == 80 || DKQ == 128 || DKQ == 256 || DKQ == 512) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 8, type_K, type_V>(ctx, dst);
                break;
            } else {
                GGML_ABORT("fatal error");
            }
        case 4:
            if constexpr (DKQ == 64 || DKQ == 80 || DKQ == 128 || DKQ == 256 || DKQ == 512) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 4, type_K, type_V>(ctx, dst);
                break;
            } else {
                GGML_ABORT("fatal error");
            }
        case 2:
            if constexpr (DKQ == 64 || DKQ == 96 || DKQ == 128 || DKQ == 256 || DKQ == 512) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 2, type_K, type_V>(ctx, dst);
                break;
            } else {
                GGML_ABORT("fatal error");
            }
        case 1:
            if constexpr (DKQ <= 256) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 1, type_K, type_V>(ctx, dst);
                break;
            } else {
                GGML_ABORT("fatal error");
            }
        default:
            GGML_ABORT("fatal error");
    }
}

template <ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_head_size(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * KQV  = dst;
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    switch (Q->ne[0]) {
        case 40:
            GGML_ASSERT(V->ne[0] == 40);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 40,  40, type_K, type_V>(ctx, dst);
            break;
        case 64:
            GGML_ASSERT(V->ne[0] == 64);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 64,  64, type_K, type_V>(ctx, dst);
            break;
        case 72:
            GGML_ASSERT(V->ne[0] == 72);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 72,  72, type_K, type_V>(ctx, dst);
            break;
        case 80:
            GGML_ASSERT(V->ne[0] == 80);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 80,  80, type_K, type_V>(ctx, dst);
            break;
        case 96:
            GGML_ASSERT(V->ne[0] == 96);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 96,  96, type_K, type_V>(ctx, dst);
            break;
        case 112:
            GGML_ASSERT(V->ne[0] == 112);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<112, 112, type_K, type_V>(ctx, dst);
            break;
        case 128:
            GGML_ASSERT(V->ne[0] == 128);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<128, 128, type_K, type_V>(ctx, dst);
            break;
        case 192: {
            // MiMo-V2.5 / V2.5-Pro / V2-Flash: gqa_ratio is 8 (SWA) or 16 (full attn)
            GGML_ASSERT(V->ne[0] == 128);
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));
            const bool use_gqa_opt = mask && max_bias == 0.0f;
            GGML_ASSERT(use_gqa_opt);
            GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
            const int gqa_ratio = Q->ne[2] / K->ne[2];
            if (gqa_ratio % 16 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<192, 128, 16, type_K, type_V>(ctx, dst);
            } else {
                GGML_ASSERT(gqa_ratio % 8 == 0);
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<192, 128,  8, type_K, type_V>(ctx, dst);
            }
        } break;
        case 256:
            GGML_ASSERT(V->ne[0] == 256);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<256, 256, type_K, type_V>(ctx, dst);
            break;
        case 320:
            // For Mistral Small 4, go straight to the ncols1 switch (ncols2=32-only build).
            GGML_ASSERT(V->ne[0] == 256);
            {
                float max_bias = 0.0f;
                memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

                const bool use_gqa_opt = mask && max_bias == 0.0f;
                GGML_ASSERT(use_gqa_opt);
                GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
                const int gqa_ratio = Q->ne[2] / K->ne[2];
                GGML_ASSERT(gqa_ratio % 32 == 0);

                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<320, 256, 32, type_K, type_V>(ctx, dst);
            }
            break;
        case 512: {
            GGML_ASSERT(V->ne[0] == 512);
            // GGML_CUDA_FA_D512_NCOLS2=16: 16 Q heads share a K/V tile (DeepSeek V4: 64 heads, one K=V head), half the K/V reads of 8
            static const int d512_ncols2 = getenv("GGML_CUDA_FA_D512_NCOLS2") ? atoi(getenv("GGML_CUDA_FA_D512_NCOLS2")) : 0;
            if (d512_ncols2 == 16 && ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(cc, dst) == 8 && (Q->ne[2] / K->ne[2]) % 16 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<512, 512, 16, type_K, type_V>(ctx, dst);
                break;
            }
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<512, 512, type_K, type_V>(ctx, dst);
        } break;
        case 576: {
            // For Deepseek, go straight to the ncols1 switch to avoid compiling unnecessary kernels.
            GGML_ASSERT(V->ne[0] == 512);
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

            const bool use_gqa_opt = mask && max_bias == 0.0f;
            GGML_ASSERT(use_gqa_opt);

            GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
            const int gqa_ratio = Q->ne[2] / K->ne[2];
            if (amd_mfma_available(cc) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 16)) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
            } else if (gqa_ratio == 20 && GGML_CUDA_CC_IS_NVIDIA(cc)) { // GLM 4.7 Flash
                if (cc >= GGML_CUDA_CC_GB10) {
                    if (Q->ne[1] <= 8) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_BLACKWELL) {
                    if (Q->ne[1] <= 4 && K->ne[1] >= 65536) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    if (Q->ne[1] <= 4) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_TURING) {
                    if (Q->ne[1] <= 4) {
                        if (K->ne[1] <= 16384) {
                            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                            break;
                        }
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 32, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                // Volta:
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
            } else if (gqa_ratio % 16 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
            } else {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512,  4, type_K, type_V>(ctx, dst);
            }
        } break;
        default:
            GGML_ABORT("fatal error");
    }
}

static void ggml_cuda_flash_attn_ext_mma_f16(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    if constexpr (GGML_CUDA_FA_F16_F16) {
        if (K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16) {
            ggml_cuda_flash_attn_ext_mma_f16_switch_head_size<GGML_TYPE_F16, GGML_TYPE_F16>(ctx, dst);
            return;
        }
    }

    // Fallback: convert K and V to F16.
    ggml_cuda_flash_attn_ext_mma_f16_switch_head_size<GGML_TYPE_F16, GGML_TYPE_F16>(ctx, dst);
}

#define FATTN_VEC_CASE(D, type_K_case, type_V_case)                                                                                \
    if constexpr (GGML_CUDA_FA_##type_K_case##_##type_V_case) {                                                                    \
        if (head_size == (D) && type_K == GGML_TYPE_##type_K_case && type_V == GGML_TYPE_##type_V_case) {                          \
            return ggml_cuda_flash_attn_ext_vec_case<D, GGML_TYPE_##type_K_case, GGML_TYPE_##type_V_case>;                         \
        }                                                                                                                          \
    }                                                                                                                              \

#define FATTN_VEC_CASES_ALL_D(type_K_case, type_V_case) \
    FATTN_VEC_CASE( 64, type_K_case, type_V_case)       \
    FATTN_VEC_CASE(128, type_K_case, type_V_case)       \
    FATTN_VEC_CASE(256, type_K_case, type_V_case)       \

typedef void (* fattn_vec_case_t)(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Vector kernel for the given head size and K/V types, nullptr if its template instance was not compiled:
static fattn_vec_case_t ggml_cuda_get_fattn_vec_case(const int64_t head_size, const ggml_type type_K_in, const ggml_type type_V_in) {
    const ggml_type type_K = type_K_in == GGML_TYPE_F32 ? GGML_TYPE_F16 : type_K_in;
    const ggml_type type_V = type_V_in == GGML_TYPE_F32 ? GGML_TYPE_F16 : type_V_in;
    FATTN_VEC_CASES_ALL_D(F16,  F16)
    FATTN_VEC_CASES_ALL_D(Q4_0, F16)
    FATTN_VEC_CASES_ALL_D(Q4_1, F16)
    FATTN_VEC_CASES_ALL_D(Q5_0, F16)
    FATTN_VEC_CASES_ALL_D(Q5_1, F16)
    FATTN_VEC_CASES_ALL_D(Q8_0, F16)
    FATTN_VEC_CASES_ALL_D(BF16, F16)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, F16)

    FATTN_VEC_CASES_ALL_D(F16,  Q4_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q4_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q4_0)

    FATTN_VEC_CASES_ALL_D(F16,  Q4_1)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(BF16, Q4_1)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q4_1)

    FATTN_VEC_CASES_ALL_D(F16,  Q5_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q5_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q5_0)

    FATTN_VEC_CASES_ALL_D(F16,  Q5_1)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(BF16, Q5_1)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q5_1)

    FATTN_VEC_CASES_ALL_D(F16,  Q8_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q8_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q8_0)

    FATTN_VEC_CASES_ALL_D(F16,  BF16)
    FATTN_VEC_CASES_ALL_D(Q4_0, BF16)
    FATTN_VEC_CASES_ALL_D(Q4_1, BF16)
    FATTN_VEC_CASES_ALL_D(Q5_0, BF16)
    FATTN_VEC_CASES_ALL_D(Q5_1, BF16)
    FATTN_VEC_CASES_ALL_D(Q8_0, BF16)
    FATTN_VEC_CASES_ALL_D(BF16, BF16)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, BF16)

    FATTN_VEC_CASES_ALL_D(F16, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q4_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q4_1, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q5_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q5_1, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q8_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(BF16, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, F8_E4M3)

    return nullptr;
}

static void ggml_cuda_flash_attn_ext_vec(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    fattn_vec_case_t vec_case = ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type);
    if (vec_case == nullptr) {
        static bool warned = false;
        if (!warned) {
            GGML_LOG_WARN("%s: no FlashAttention vector kernel compiled for K/V types %s-%s, converting K and V to f16 instead (slow). "
                "Add \"%s-%s\" to GGML_CUDA_FA_QUANTS to compile it.\n",
                __func__, ggml_type_name(K->type), ggml_type_name(V->type), ggml_type_name(K->type), ggml_type_name(V->type));
            warned = true;
        }
        vec_case = ggml_cuda_get_fattn_vec_case(Q->ne[0], GGML_TYPE_F16, GGML_TYPE_F16);
    }
    GGML_ASSERT(vec_case != nullptr);
    vec_case(ctx, dst);
}

// Best FlashAttention kernel for a specific GPU:
enum best_fattn_kernel {
    BEST_FATTN_KERNEL_NONE    =   0,
    BEST_FATTN_KERNEL_TILE    = 200,
    BEST_FATTN_KERNEL_VEC     = 100,
    BEST_FATTN_KERNEL_MMA_F16 = 400,
};

// K/V types for which there is a vector kernel template instance, other kernels convert these to f16:
static bool ggml_cuda_fattn_kv_type_supported(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_F8_E4M3:
            return true;
        default:
            return false;
    }
}

static best_fattn_kernel ggml_cuda_get_best_fattn_kernel(const int device, const ggml_tensor * dst) {
#ifndef FLASH_ATTN_AVAILABLE
    GGML_UNUSED(device); GGML_UNUSED(dst);
    return BEST_FATTN_KERNEL_NONE;
#endif// FLASH_ATTN_AVAILABLE

    const ggml_tensor * KQV   = dst;
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * kv_rows = dst->src[5];

    const bool V_is_K_view = V->view_src && (V->view_src == K || (V->view_src == K->view_src && V->view_offs == K->view_offs));

    if (ggml_flash_attn_ext_has_bias(dst) && !ggml_flash_attn_ext_bias_is_indexed(dst)) {
        return BEST_FATTN_KERNEL_NONE;
    }

    // with kv_rows the kernel iterates over the mask columns
    const int64_t n_kv = kv_rows ? kv_rows->ne[0] : K->ne[1];

    const int gqa_ratio = Q->ne[2] / K->ne[2];
    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    // The effective batch size for the kernel can be increased by gqa_ratio.
    // The kernel versions without this optimization are also used for ALiBi, if there is no mask, if the mask has a head dimension,
    //     or if the KV cache is not padded,
    bool gqa_opt_applies = gqa_ratio >= 2 && mask && mask->ne[2] == 1 && max_bias == 0.0f && n_kv % FATTN_KQ_STRIDE == 0;
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                gqa_opt_applies = false;
                break;
            }
        }
    }

    const int cc = ggml_cuda_info().devices[device].cc;

    switch (K->ne[0]) {
        case  40:
        case  64:
        case  72:
        case  80:
        case  96:
        case 128:
        case 112:
        case 256:
            if (V->ne[0] != K->ne[0]) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 192:
            if (V->ne[0] != 128 || !gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (gqa_ratio % 8 != 0) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 320:
            if (V->ne[0] != 256 || !gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (gqa_ratio % 32 != 0) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 512:
            if (V->ne[0] != K->ne[0]) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (!gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 576:
            if (V->ne[0] != 512) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (!gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        default:
            return BEST_FATTN_KERNEL_NONE;
    }

    if (!ggml_cuda_fattn_kv_type_supported(K->type) || !ggml_cuda_fattn_kv_type_supported(V->type)) {
        return BEST_FATTN_KERNEL_NONE;
    }

    const bool bias_indexed = ggml_flash_attn_ext_bias_is_indexed(dst);
    if (bias_indexed) {
        float logit_softcap;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));
        if (Q->ne[0] != 128 && !(Q->ne[0] == 64 && logit_softcap == 0.0f)) {
            return BEST_FATTN_KERNEL_NONE;
        }
        if (logit_softcap == 0.0f && Q->ne[1] == 1 && n_kv % FATTN_KQ_STRIDE == 0 &&
                ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type)) {
            return BEST_FATTN_KERNEL_VEC;
        }
        // before Turing and on AMD the mma kernel does not read K/V through kv_rows
        if (kv_rows && !turing_mma_available(cc)) {
            return BEST_FATTN_KERNEL_TILE;
        }
        // tensor cores are only faster for sufficiently large matrices, from 64 columns, grouped Q heads count as columns
        if (volta_mma_available(cc) || turing_mma_available(cc)) {
            return Q->ne[1]*ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(cc, dst) >= 64 ? BEST_FATTN_KERNEL_MMA_F16 : BEST_FATTN_KERNEL_TILE;
        }
    }

    if (mask && mask->ne[2] != 1) {
        // the kv_rows mask is compacted per sequence, it has no head dimension
        if (kv_rows) {
            return BEST_FATTN_KERNEL_NONE;
        }
        // the logit softcap kernels are compiled for these head sizes only
        float logit_softcap;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));
        if (logit_softcap != 0.0f && Q->ne[0] != 128 && Q->ne[0] != 256) {
            return BEST_FATTN_KERNEL_NONE;
        }
    }

    // the MMA kernel for DKQ=576 (MLA) reads V from the K data, a separate V needs the tile kernel,
    // which has only the ncols2 = 4 and 16 variants for DKQ=576 and does not read K/V through kv_rows
    if (K->ne[0] == 576 && !V_is_K_view) {
        return kv_rows || gqa_ratio % 4 != 0 ? BEST_FATTN_KERNEL_NONE : BEST_FATTN_KERNEL_TILE;
    }

    // without a bias only the MMA and vec kernels read K/V through kv_rows
    if (kv_rows) {
#ifdef GGML_USE_HIP
        // dispatched before the switch in ggml_cuda_flash_attn_ext, MMA_F16 only names it
        if (ggml_cuda_hip_qsa_union(cc, dst)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        // RDNA: the WMMA kernel reads K/V through the rows at head dim 256, f16 K/V only
        if (ggml_cuda_hip_fa_kv_rows(cc)) {
            return mask && Q->ne[0] == 256 && V->ne[0] == 256 && K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16 ?
                BEST_FATTN_KERNEL_MMA_F16 : BEST_FATTN_KERNEL_NONE;
        }
#endif // GGML_USE_HIP
        if (!(GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc) && mask)) {
            return BEST_FATTN_KERNEL_NONE;
        }
        float logit_softcap = 0.0f;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));

        // the vec kernel reads quantized/bf16/f8 K/V in place, the MMA kernel would convert the whole cache to f16
        // only for K/V pairs with a compiled vec kernel, the f16 fallback of the vec kernel also converts the whole cache
        const bool vec_rows = n_kv % FATTN_KQ_STRIDE == 0 &&
            (K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16) && K->type != GGML_TYPE_F32 && V->type != GGML_TYPE_F32 &&
            Q->ne[1] == 1 && logit_softcap == 0.0f && ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type) != nullptr;
        if (vec_rows) {
            return BEST_FATTN_KERNEL_VEC;
        }
        return Q->ne[0] != 40 && Q->ne[0] != 72 ? BEST_FATTN_KERNEL_MMA_F16 : BEST_FATTN_KERNEL_NONE;
    }

    // On RDNA4 and RDNA3 the tile kernel is used for q4_0 and q8_0 K/V with GQA and few Q columns, its configs were tuned on RDNA4.
    if ((GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_RDNA3(cc)) && ggml_cuda_flash_attn_ext_tile_shall_use_quant(cc, dst)) {
        return BEST_FATTN_KERNEL_TILE;
    }

    // For small batch sizes the vector kernel may be preferable over the kernels optimized for large batch sizes:
    // 192 satisfies % 64 == 0 but has no vec instance (DKQ != DV); force it onto the MMA path.
    // the vec kernel cases with an indexed bias are selected above
    const bool can_use_vector_kernel = !bias_indexed && Q->ne[0] <= 256 && Q->ne[0] % 64 == 0 && Q->ne[0] != 192 && K->ne[1] % FATTN_KQ_STRIDE == 0;

    // If Turing tensor cores are available, use them:
    if (turing_mma_available(cc)) {
        if (can_use_vector_kernel) {
            const bool quantized = ggml_is_quantized(K->type) || ggml_is_quantized(V->type);

            // the sparse gather exists only in the MMA kernel: (DKQ, DV, 1, 8) with GQA > 4, a quantized K/V needs a row converter
            const bool sparse_decode = gqa_opt_applies && gqa_ratio > 4 &&
                (!quantized || (ggml_get_to_fp16_rows_cuda(K->type) && ggml_get_to_fp16_rows_cuda(V->type))) &&
                ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(K->ne[0], V->ne[0], 1, 8) &&
                ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 8);
            if (!quantized) {
                if (!sparse_decode && cc >= GGML_CUDA_CC_ADA_LOVELACE && Q->ne[1] == 1 && Q->ne[3] == 1 &&
                        !(gqa_ratio > 4 && (Q->ne[0] >= 256 || K->ne[1] >= 8192))) {
                    return BEST_FATTN_KERNEL_VEC;
                }
            } else if (!sparse_decode) {
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    if (Q->ne[1] <= 2) {
                        return BEST_FATTN_KERNEL_VEC;
                    }
                } else {
                    if (Q->ne[1] == 1) {
                        return BEST_FATTN_KERNEL_VEC;
                    }
                }
            }
            if (!gqa_opt_applies && Q->ne[1] == 1) {
                return BEST_FATTN_KERNEL_VEC;
            }
        }
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    const int ncols2 = ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(cc, dst);

    // the tile kernel for DKQ=576 only has the ncols2 = 4 and 16 variants
    const best_fattn_kernel tile_kernel = Q->ne[0] == 576 && gqa_ratio % 4 != 0 ? BEST_FATTN_KERNEL_NONE : BEST_FATTN_KERNEL_TILE;

    if (volta_mma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72) {
        if (can_use_vector_kernel && Q->ne[1] * ncols2 <= 2) {
            return BEST_FATTN_KERNEL_VEC;
        }
        if (Q->ne[1] * ncols2 <= 16) {
            return tile_kernel; // On Volta tensor cores are only faster for sufficiently large matrices.
        }
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // On CDNA, the sparse MMA kernel is used for DKQ=576 regardless of the head size heuristics.
    if (amd_mfma_available(cc) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 16)) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

#ifdef GGML_USE_HIP
    // the sparse tile kernel needs ncols2 > 1, it also handles quantized K/V by converting them to f16
    // the conversion of all of K/V is slower than the vector kernel at small batch sizes unless the GQA ratio is large,
    // K/V are contiguous (fast conversion) and, on RDNA, the context is long
    const bool quantized_kv = ggml_is_quantized(K->type) || ggml_is_quantized(V->type);
    const bool fast_convert = ggml_is_contiguously_allocated(K) && ggml_is_contiguously_allocated(V) &&
        (!GGML_CUDA_CC_IS_RDNA(cc) || n_kv >= 8192);
    if (tile_kernel != BEST_FATTN_KERNEL_NONE &&
            gqa_opt_applies && gqa_ratio % 2 == 0 && (!quantized_kv || Q->ne[1] > 2 || (gqa_ratio >= 12 && fast_convert)) &&
            ggml_cuda_flash_attn_ext_tile_shall_use_sparse(cc, dst, Q->ne[0], V->ne[0])) {
        return BEST_FATTN_KERNEL_TILE;
    }
#endif // GGML_USE_HIP

    // AMD MFMA needs a certain minimum batch size to outscale the tile kernel for large head sizes.
    if (amd_mfma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72) {
        if ((Q->ne[0] <= 64 && Q->ne[1] * ncols2 > 8)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if ((Q->ne[0] <= 128 && Q->ne[1] * ncols2 > 16)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if ((Q->ne[0] <= 256 && Q->ne[1] * ncols2 > 64)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if (Q->ne[0] > 256 && gqa_opt_applies && Q->ne[1] * ncols2 > 128) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
    }

    // AMD WMMA is faster than the tile kernel if the wide tiles with high arithmetic intensity can be utilized.
    if ((amd_wmma_available(cc) && gqa_opt_applies && Q->ne[0] <= 256) && Q->ne[0] != 40 && Q->ne[0] != 72 &&
            Q->ne[1] * ncols2 > (Q->ne[0] <= 128 ? 8 : 16)) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // Mask-less attention with many queries (e.g. vision encoders) cannot use the GQA tiles above.
    // The WMMA kernel is still much faster than the tile kernel for this case:
    if (amd_wmma_available(cc) && !mask && Q->ne[0] <= 256 && Q->ne[1] >= 128) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // If there are no tensor cores available, use the generic tile kernel:
    if (can_use_vector_kernel) {
        if (!ggml_is_quantized(K->type) && !ggml_is_quantized(V->type)) {
            if (Q->ne[1] == 1) {
                if (!gqa_opt_applies) {
                    return BEST_FATTN_KERNEL_VEC;
                }
            }
        } else {
            if (Q->ne[1] <= 2) {
                return BEST_FATTN_KERNEL_VEC;
            }
        }
    }
    return tile_kernel;
}

size_t ggml_cuda_flash_attn_ext_get_alloc_size(int device, const ggml_tensor * dst) {
    GGML_ASSERT(dst->op == GGML_OP_FLASH_ATTN_EXT);

    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    GGML_ASSERT(K != nullptr);
    GGML_ASSERT(V != nullptr);

    const best_fattn_kernel kernel = ggml_cuda_get_best_fattn_kernel(device, dst);

    bool need_f16_K = false;
    bool need_f16_V = false;

    switch (kernel) {
        case BEST_FATTN_KERNEL_TILE:
            need_f16_K = !ggml_cuda_flash_attn_ext_tile_can_use_quant(ggml_cuda_info().devices[device].cc, dst);
            need_f16_V = need_f16_K;
            break;
        case BEST_FATTN_KERNEL_MMA_F16:
            need_f16_K = true;
            need_f16_V = true;
            break;
        case BEST_FATTN_KERNEL_VEC: {
            const bool f16_fallback = ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type) == nullptr;
            need_f16_K = K->type == GGML_TYPE_F32 || f16_fallback;
            need_f16_V = V->type == GGML_TYPE_F32 || f16_fallback;
        } break;
        case BEST_FATTN_KERNEL_NONE:
            break;
    }

    const ggml_cuda_flash_attn_ext_f16_extra_data f16_extra =
        ggml_cuda_flash_attn_ext_get_f16_extra_data(dst, need_f16_K, need_f16_V);

    return f16_extra.end - (uintptr_t) dst->data;
}

// true when a mask carries the ids marker: its rows were never written, so only a dispatch that builds
// its list from the selection's ids may go without them
bool ggml_cuda_qsa_mask_pending(const ggml_tensor * mask) {
    const ggml_tensor * sel = mask ? ggml_cuda_qsa_selection(mask) : nullptr;
    return sel != nullptr && (sel->flags & GGML_TENSOR_FLAG_IDS_ONLY);
}

// The dispatches that build the list from the ids are the sparse MMA gathers of one query per tile.
// Everything else reads the rows, so a marked mask has to be written back first - the question is put
// to the same functions the dispatch itself puts it to.
static bool ggml_cuda_qsa_ids_will_run(const int device, const ggml_tensor * dst) {
    if (!ggml_cuda_qsa_sparse_ids_flag() ||
        ggml_cuda_get_best_fattn_kernel(device, dst) != BEST_FATTN_KERNEL_MMA_F16) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[device].cc;

    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * V = dst->src[2];

    if (ggml_cuda_qsa_ids_selection(dst->src[3], Q->ne[1]) == nullptr) {
        return false;
    }

    const int ncols2 = ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(cc, dst);
    const bool wide  = ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(Q->ne[0], V->ne[0], 64/ncols2, ncols2);

    // ncols1 == 1 is what gives every query its own list, and the wide sparse gather takes the others
    return !(wide && Q->ne[1] > 32/ncols2) &&
        ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(Q->ne[0], V->ne[0], 1, ncols2) &&
        ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, ncols2);
}

void ggml_cuda_qsa_mask_materialize(ggml_backend_cuda_context & ctx, const ggml_tensor * mask) {
    const ggml_tensor * sel = mask ? ggml_cuda_qsa_selection(mask) : nullptr;
    if (sel == nullptr || !(sel->flags & GGML_TENSOR_FLAG_IDS_ONLY)) {
        return;
    }
    GGML_LOG_DEBUG("%s: the dispatch does not build its list from the ids, writing the selection's rows back\n", __func__);
    ggml_cuda_op_top_k_mask(ctx, const_cast<ggml_tensor *>(sel));
}

bool ggml_cuda_flash_attn_ext_qsa_union_gated(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * gate,
        ggml_tensor * out) {
#ifdef GGML_USE_HIP
    ggml_cuda_set_device(ctx.device);
    if (!ggml_cuda_hip_qsa_union(ggml_cuda_info().devices[ggml_cuda_get_device()].cc, dst)) {
        return false;
    }
    const ggml_tensor * Q = dst->src[0];
    const int64_t n_head = Q->ne[2];
    const int64_t n_rows = Q->ne[1]*Q->ne[3];
    if (gate->type != GGML_TYPE_F32 || gate->nb[0] != sizeof(float) || gate->ne[0] != Q->ne[0] || gate->ne[1] != n_head ||
            gate->ne[2] > n_rows || gate->ne[3] != 1 || gate->nb[1] % sizeof(float) != 0 || gate->nb[2] % sizeof(float) != 0 ||
            out->type != GGML_TYPE_F32 || !ggml_is_contiguous(out) || out->ne[0] != Q->ne[0] || out->ne[1] != n_head ||
            out->ne[2] != gate->ne[2] || out->ne[3] != 1) {
        return false;
    }
    const ggml_tensor * mask = dst->src[3];
    if (ggml_cuda_qsa_mask_pending(mask) && !ggml_cuda_qsa_ids_will_run(ggml_cuda_get_device(), dst)) {
        ggml_cuda_qsa_mask_materialize(ctx, mask);
    }
    static bool logged = false;
    if (!logged) {
        logged = true;
        GGML_LOG_INFO("%s: GGML_HIP_QSA_UNION_GATE route, %lld tokens\n", __func__, (long long) out->ne[2]);
    }
    ggml_cuda_flash_attn_ext_qsa_union(ctx, dst, gate, out);
    return true;
#else
    GGML_UNUSED_VARS(ctx, dst, gate, out);
    return false;
#endif // GGML_USE_HIP
}

void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_set_device(ctx.device);

    // [TAG_FA_SHAPE_DUMP] GGML_FA_SHAPE_DUMP=1 prints the attention inputs' shapes and the chosen path
    if (getenv("GGML_FA_SHAPE_DUMP") != nullptr && dst->src[0] != nullptr && dst->src[0]->name != nullptr &&
            (strstr(dst->src[0]->name, "q_qsa") != nullptr ||
             (dst->src[3] != nullptr && dst->src[3]->name != nullptr && strstr(dst->src[3]->name, "kq_mask_qsa") != nullptr))) {
        const ggml_tensor * Q = dst->src[0], * K = dst->src[1], * V = dst->src[2], * mk = dst->src[3], * kr = dst->src[5];
        const best_fattn_kernel best = ggml_cuda_get_best_fattn_kernel(ggml_cuda_get_device(), dst);
        // [TAG_FA_DATA_DUMP] GGML_FA_DATA_DUMP=<prefix>: dump the layer-39 prefill attention's q/K/V/mask/dst raw bytes
        const char * dd = getenv("GGML_FA_DATA_DUMP");
        if (dd != nullptr && best == BEST_FATTN_KERNEL_MMA_F16 && dst->src[3] != nullptr && dst->src[3]->name != nullptr &&
                strstr(dst->src[3]->name, "kq_mask_qsa-39") != nullptr) {
            static int n_dd = 0;
            if (n_dd++ < 2) {
                cudaStream_t s = ctx.stream();
                CUDA_CHECK(cudaStreamSynchronize(s));
                const ggml_tensor * ts[4] = { Q, K, V, mk };
                const char * tn[4] = { "q", "k", "v", "mask" };
                for (int i = 0; i < 4; i++) {
                    if (ts[i] == nullptr || ts[i]->data == nullptr) continue;
                    const size_t nb = ggml_nbytes(ts[i]);
                    std::vector<char> buf(nb);
                    if (cudaMemcpy(buf.data(), ts[i]->data, nb, cudaMemcpyDeviceToHost) == cudaSuccess) {
                        char fn[1024];
                        snprintf(fn, sizeof fn, "%s.dev%d.%s.bin", dd, ggml_cuda_get_device(), tn[i]);
                        FILE * o = fopen(fn, "wb");
                        if (o) { fwrite(buf.data(), 1, nb, o); fclose(o); }
                        GGML_LOG_WARN("fa-data: dev %d %s %zu bytes -> %s\n", ggml_cuda_get_device(), tn[i], nb, fn);
                    }
                }
            }
        }
        fprintf(stderr, "fa-shape: dst %s q %s mask %s dev %d best %d ids_only %d | Q ne %lld,%lld,%lld,%lld nb %lld,%lld,%lld,%lld | K ne %lld,%lld,%lld,%lld nb %lld,%lld,%lld,%lld | V ne %lld,%lld,%lld,%lld nb %lld,%lld,%lld,%lld | mask ne %lld,%lld,%lld,%lld nb %lld,%lld,%lld,%lld type %d flags %d | kv_rows ne %lld,%lld nb %lld,%lld | dst ne %lld,%lld,%lld,%lld\n",
                dst->name ? dst->name : "-", dst->src[0]->name, (mk != nullptr && mk->name != nullptr) ? mk->name : "-", ggml_cuda_get_device(), (int) best,
                mk != nullptr && (mk->flags & GGML_TENSOR_FLAG_IDS_ONLY) != 0,
                (long long) Q->ne[0], (long long) Q->ne[1], (long long) Q->ne[2], (long long) Q->ne[3],
                (long long) Q->nb[0], (long long) Q->nb[1], (long long) Q->nb[2], (long long) Q->nb[3],
                (long long) K->ne[0], (long long) K->ne[1], (long long) K->ne[2], (long long) K->ne[3],
                (long long) K->nb[0], (long long) K->nb[1], (long long) K->nb[2], (long long) K->nb[3],
                (long long) V->ne[0], (long long) V->ne[1], (long long) V->ne[2], (long long) V->ne[3],
                (long long) V->nb[0], (long long) V->nb[1], (long long) V->nb[2], (long long) V->nb[3],
                mk ? (long long) mk->ne[0] : -1, mk ? (long long) mk->ne[1] : -1, mk ? (long long) mk->ne[2] : -1, mk ? (long long) mk->ne[3] : -1,
                mk ? (long long) mk->nb[0] : -1, mk ? (long long) mk->nb[1] : -1, mk ? (long long) mk->nb[2] : -1, mk ? (long long) mk->nb[3] : -1,
                mk ? (int) mk->type : -1, mk ? (int) mk->flags : -1,
                kr ? (long long) kr->ne[0] : -1, kr ? (long long) kr->ne[1] : -1, kr ? (long long) kr->nb[0] : -1, kr ? (long long) kr->nb[1] : -1,
                (long long) dst->ne[0], (long long) dst->ne[1], (long long) dst->ne[2], (long long) dst->ne[3]);
    }

    // a marked selection mask was never written: whatever reads its rows needs them first
    const ggml_tensor * mask = dst->src[3];
    if (ggml_cuda_qsa_mask_pending(mask) && !ggml_cuda_qsa_ids_will_run(ggml_cuda_get_device(), dst)) {
        ggml_cuda_qsa_mask_materialize(ctx, mask);
    }

#ifdef GGML_USE_HIP
    if (ggml_cuda_hip_qsa_union(ggml_cuda_info().devices[ggml_cuda_get_device()].cc, dst)) {
        ggml_cuda_flash_attn_ext_qsa_union(ctx, dst);
        return;
    }
#endif // GGML_USE_HIP

    switch (ggml_cuda_get_best_fattn_kernel(ggml_cuda_get_device(), dst)) {
        case BEST_FATTN_KERNEL_NONE:
            GGML_ABORT("fatal error");
        case BEST_FATTN_KERNEL_TILE:
            ggml_cuda_flash_attn_ext_tile(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_VEC:
            ggml_cuda_flash_attn_ext_vec(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_MMA_F16:
            ggml_cuda_flash_attn_ext_mma_f16(ctx, dst);
            break;
    }

    // [TAG_FA_DATA_DUMP] the layer-39 prefill attention's output, after the kernel
    if (getenv("GGML_FA_DATA_DUMP") != nullptr && dst->src[3] != nullptr && dst->src[3]->name != nullptr &&
            strstr(dst->src[3]->name, "kq_mask_qsa-39") != nullptr && dst->src[0] != nullptr &&
            dst->src[0]->name != nullptr && strstr(dst->src[0]->name, "Qcur-39") != nullptr && dst->ne[2] == 256) {
        static int n_dd2 = 0;
        if (n_dd2++ < 2) {
            const char * dd = getenv("GGML_FA_DATA_DUMP");
            cudaStream_t s = ctx.stream();
            CUDA_CHECK(cudaStreamSynchronize(s));
            const size_t nb = ggml_nbytes(dst);
            std::vector<char> buf(nb);
            if (cudaMemcpy(buf.data(), dst->data, nb, cudaMemcpyDeviceToHost) == cudaSuccess) {
                char fn[1024];
                snprintf(fn, sizeof fn, "%s.dev%d.dst.bin", dd, ggml_cuda_get_device());
                FILE * o = fopen(fn, "wb");
                if (o) { fwrite(buf.data(), 1, nb, o); fclose(o); }
                GGML_LOG_WARN("fa-data: dev %d dst %zu bytes -> %s\n", ggml_cuda_get_device(), nb, fn);
            }
        }
    }
}

bool ggml_cuda_flash_attn_ext_supported(int device, const ggml_tensor * dst) {
    return ggml_cuda_get_best_fattn_kernel(device, dst) != BEST_FATTN_KERNEL_NONE;
}

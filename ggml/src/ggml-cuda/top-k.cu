#include "common-context.cuh"
#include "common-reduce.cuh"
#include "argsort.cuh"
#include "top-k.cuh"

// Adjusted implementation thresholds from #28547, can be overridden at build time
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
// not measured on HIP/MUSA, keep the old split
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 1024
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 512
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC

#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT
#    define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT 4096
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT

// bitonic up to this width while nrows fits in one wave of SMs, 0 disables
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 0
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 1024
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS

#ifdef GGML_CUDA_USE_CUB
#    include <cub/cub.cuh>
// DeviceTopK has a race condition before CCCL 3.4.3.
// https://github.com/NVIDIA/cccl/pull/10627
#    if (CCCL_MAJOR_VERSION > 3 || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION > 4) || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION == 4 && CCCL_PATCH_VERSION >= 3))
// CUB_TOP_K_AVAILABLE stays undefined: DeviceTopK returns its picks unordered and not deterministically, and the
// flash attention over row lists sums rows in list order. One and two rows take the radix/argsort paths instead
#        include <cuda/iterator>
using namespace cub;
#    endif  // CCCL >= 3.4.3
#endif      // GGML_CUDA_USE_CUB

// max rows for the per-row DeviceTopK / CUB argsort path before switching to radix / bitonic
#ifndef GGML_CUDA_TOP_K_NROWS_THRESHOLD
#    ifdef CUB_TOP_K_AVAILABLE
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 2
#    else
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 1
#    endif
#endif // GGML_CUDA_TOP_K_NROWS_THRESHOLD

#ifdef CUB_TOP_K_AVAILABLE

static void top_k_cub(ggml_cuda_pool & pool,
                      const float *    src,
                      int *            dst,
                      const int        ncols,
                      const int        k,
                      cudaStream_t     stream) {
    auto requirements = cuda::execution::require(cuda::execution::determinism::not_guaranteed,
                                                 cuda::execution::output_ordering::unsorted);
    auto stream_env   = cuda::stream_ref{ stream };
    auto env          = cuda::std::execution::env{ stream_env, requirements };

    auto indexes_in = cuda::make_counting_iterator(0);

    size_t temp_storage_bytes = 0;
    CUDA_CHECK(DeviceTopK::MaxPairs(nullptr, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst, ncols, k,
                         env));

    ggml_cuda_pool_alloc<uint8_t> temp_storage_alloc(pool, temp_storage_bytes);
    void *                        d_temp_storage = temp_storage_alloc.get();

    CUDA_CHECK(DeviceTopK::MaxPairs(d_temp_storage, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst,
                         ncols, k, env));
}

#endif                            // CUB_TOP_K_AVAILABLE

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

static __device__ __forceinline__ uint32_t top_k_float_to_ordered(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U;
    return bits ^ mask;
}

// one state per cache line, so the gather atomics of different rows do not compete
struct alignas(128) top_k_radix_state {
    uint32_t prefix;
    uint32_t prefix_mask;
    int rank;
    int greater_count;
};

static __global__ void top_k_radix_init(top_k_radix_state * states, int nrows, int k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < nrows) {
        states[row] = {0, 0, k, 0};
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_histogram(
        const float * __restrict__ src,
        const top_k_radix_state * __restrict__ states,
        int * __restrict__ block_histograms,
        int ncols,
        int block_cols,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    const int64_t col_begin = (int64_t) row_block * block_cols;
    const int64_t col_end   = min(col_begin + block_cols, (int64_t) ncols);
    __shared__ int histogram[NBINS];

    histogram[tid] = 0;
    __syncthreads();

    const top_k_radix_state state = states[row];
    for (int64_t col = col_begin + tid; col < col_end; col += BLOCK_SIZE) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if ((key & state.prefix_mask) == state.prefix) {
            atomicAdd(&histogram[(key >> shift) & (NBINS - 1)], 1);
        }
    }
    __syncthreads();

    const size_t histogram_offset =
        ((size_t) row * blocks_per_row + row_block) * NBINS;
    block_histograms[histogram_offset + tid] = histogram[tid];
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_select(
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ int histogram[NBINS];

    int count = 0;
    for (int row_block = 0; row_block < blocks_per_row; ++row_block) {
        const size_t offset = ((size_t) row * blocks_per_row + row_block) * NBINS;
        count += block_histograms[offset + tid];
    }
    histogram[tid] = count;
    __syncthreads();

    if (tid == 0) {
        top_k_radix_state state = states[row];
        int bin = NBINS - 1;
        while (bin > 0 && histogram[bin] < state.rank) {
            state.rank -= histogram[bin--];
        }
        state.prefix |= (uint32_t) bin << shift;
        state.prefix_mask |= (uint32_t) (NBINS - 1) << shift;
        states[row] = state;
    }
}

// the keys above the threshold in each block of a row, so the gather can place them in column order
template<int BLOCK_SIZE>
static __global__ void top_k_radix_count_greater(
        const float * __restrict__ src,
        const top_k_radix_state * __restrict__ states,
        int * __restrict__ block_greater,
        int ncols,
        int block_cols,
        int blocks_per_row) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    __shared__ int warp_counts[nwarps];

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    const int64_t col_begin = (int64_t) row_block * block_cols;
    const int64_t col_end   = min(col_begin + block_cols, (int64_t) ncols);
    const uint32_t threshold = states[row].prefix;

    int n = 0;
    for (int64_t col = col_begin + tid; col < col_end; col += BLOCK_SIZE) {
        n += top_k_float_to_ordered(row_src[col]) > threshold;
    }
    n = warp_reduce_sum<warp_size>(n);
    if (tid % warp_size == 0) {
        warp_counts[tid / warp_size] = n;
    }
    __syncthreads();
    if (tid == 0) {
        int total = 0;
        for (int w = 0; w < nwarps; ++w) {
            total += warp_counts[w];
        }
        block_greater[(size_t) row * blocks_per_row + row_block] = total;
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_gather(
        const float * __restrict__ src,
        int * __restrict__ dst,
        const int * __restrict__ block_histograms,
        const int * __restrict__ block_greater,
        top_k_radix_state * __restrict__ states,
        int ncols,
        int block_cols,
        int k,
        int blocks_per_row) {
    constexpr int NBINS     = 1 << RADIX_BITS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    __shared__ int warp_ties[nwarps];
    __shared__ int warp_greater[nwarps];

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const float * row_src = src + (size_t) row * ncols;
    int * row_dst = dst + (size_t) row * k;
    top_k_radix_state * state = &states[row];
    const uint32_t threshold = state->prefix;
    const int rank = state->rank;

    // each warp reads a contiguous part of the contiguous range of the block
    const int     warp_cols  = block_cols / nwarps;
    const int64_t warp_begin = (int64_t) row_block * block_cols + warp * warp_cols;
    const int64_t warp_end   = min(warp_begin + warp_cols, (int64_t) ncols);

    // the keys above the threshold go first, in column order: the blocks before this one, then the warps before this
    // one, then the lanes before this one. An order that depends on which thread ran first changes what reads the
    // list in list order (the flash attention over row lists sums its rows in this order)
    int gpos = 0;
    for (int b = lane; b < row_block; b += warp_size) {
        gpos += block_greater[(size_t) row * blocks_per_row + b];
    }
    gpos = warp_reduce_sum<warp_size>(gpos);

    int nties   = 0;
    int ngreater = 0;
    for (int64_t col = warp_begin + lane; col < warp_end; col += warp_size) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        ngreater += key > threshold;
        nties    += key == threshold;
    }
    ngreater = warp_reduce_sum<warp_size>(ngreater);
    if (lane == 0) {
        warp_greater[warp] = ngreater;
    }
    __syncthreads();
    for (int w = 0; w < warp; ++w) {
        gpos += warp_greater[w];
    }
    for (int64_t tile = warp_begin; tile < warp_end; tile += warp_size) {
        const int64_t col = tile + lane;
        const bool    is_gt = col < warp_end && top_k_float_to_ordered(row_src[col]) > threshold;

        const ggml_cuda_thread_mask_t gt = ggml_cuda_ballot(is_gt);
        if (is_gt) {
            row_dst[gpos + ggml_cuda_popc(gt & (((ggml_cuda_thread_mask_t) 1 << lane) - 1))] = col;
        }
        gpos += ggml_cuda_popc(gt);
    }

    // the ties fill the last rank slots in column order, the lowest columns win.
    // the histograms of the last pass count the ties of each block in the bin of the threshold.
    const int * block_ties = block_histograms + (size_t) row * blocks_per_row * NBINS + (threshold & (NBINS - 1));
    int pos = 0;
    for (int b = lane; b < row_block; b += warp_size) {
        pos += block_ties[b * NBINS];
    }
    pos = warp_reduce_sum<warp_size>(pos);
    if (pos >= rank || block_ties[row_block * NBINS] == 0) {
        return; // the same result in all threads of the block
    }

    nties = warp_reduce_sum<warp_size>(nties);
    if (lane == 0) {
        warp_ties[warp] = nties;
    }
    __syncthreads();
    for (int w = 0; w < warp; ++w) {
        pos += warp_ties[w];
    }

    // pos is the same in all lanes of the warp, so the lanes leave the loop together
    const int pos_end = min(pos + nties, rank);
    for (int64_t tile = warp_begin; tile < warp_end && pos < pos_end; tile += warp_size) {
        const int64_t col    = tile + lane;
        const bool    is_tie = col < warp_end && top_k_float_to_ordered(row_src[col]) == threshold;

        const ggml_cuda_thread_mask_t ties = ggml_cuda_ballot(is_tie);
        const int tie_pos = pos + ggml_cuda_popc(ties & (((ggml_cuda_thread_mask_t) 1 << lane) - 1));
        if (is_tie && tie_pos < pos_end) {
            row_dst[k - rank + tie_pos] = col;
        }
        pos += ggml_cuda_popc(ties);
    }
}

static void top_k_radix_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int RADIX_BITS = 8;
    constexpr int NBINS = 1 << RADIX_BITS;
    const int blocks_per_row = (int) std::min<int64_t>(((int64_t) ncols + 1023) / 1024, 64);
    // each block of a row reads a contiguous range of whole tiles
    const int block_cols = (int) (((int64_t) ncols + blocks_per_row * BLOCK_SIZE - 1) / (blocks_per_row * BLOCK_SIZE) * BLOCK_SIZE);

    // chunk the rows to bound the histogram memory to 64 MB
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) blocks_per_row * NBINS * sizeof(int), nrows);

    ggml_cuda_pool_alloc<top_k_radix_state> states_alloc(pool, chunk_nrows);
    ggml_cuda_pool_alloc<int> histograms_alloc(pool, (size_t) chunk_nrows * blocks_per_row * NBINS);
    ggml_cuda_pool_alloc<int> greater_alloc(pool, (size_t) chunk_nrows * blocks_per_row);
    top_k_radix_state * states = states_alloc.get();
    int * histograms = histograms_alloc.get();
    int * block_greater = greater_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        top_k_radix_init<<<(iter_nrows + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(states, iter_nrows, k);

        const dim3 row_grid(blocks_per_row * iter_nrows);
        for (int shift = 32 - RADIX_BITS; shift >= 0; shift -= RADIX_BITS) {
            top_k_radix_histogram<BLOCK_SIZE, RADIX_BITS>
                <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                    src, states, histograms, ncols, block_cols, blocks_per_row, shift);
            top_k_radix_select<BLOCK_SIZE, RADIX_BITS>
                <<<iter_nrows, BLOCK_SIZE, 0, stream>>>(histograms, states, blocks_per_row, shift);
        }

        top_k_radix_count_greater<BLOCK_SIZE>
            <<<row_grid, BLOCK_SIZE, 0, stream>>>(src, states, block_greater, ncols, block_cols, blocks_per_row);
        top_k_radix_gather<BLOCK_SIZE, RADIX_BITS>
            <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                src, dst, histograms, block_greater, states, ncols, block_cols, k, blocks_per_row);

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

// GGML_HIP_TOPK_LDS=1: one block per row holds the row's ordered keys in LDS and runs the four 8-bit radix passes
// there, so the scores are read from memory once instead of five times. Same result as top_k_radix_cuda: every key
// above the k-th, then its ties from the lowest column. Output in column order.
static bool top_k_lds_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_HIP_TOPK_LDS");
        return e != nullptr && atoi(e) != 0;
    }();
    return on;
}

static constexpr int TOP_K_LDS_BLOCK   = 256;
static constexpr int TOP_K_LDS_MAXCOLS = 12288;

template <int BLOCK_SIZE>
static __global__ void __launch_bounds__(BLOCK_SIZE) top_k_lds_kernel(const float * __restrict__ src, int * __restrict__ dst,
        const int ncols, const int k) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    constexpr int NBINS     = 256;

    extern __shared__ uint32_t keys[];
    __shared__ int hist[nwarps][NBINS];
    __shared__ int scan[BLOCK_SIZE];
    __shared__ uint32_t sel_prefix;
    __shared__ int      sel_rank;

    const int tid  = threadIdx.x;
    const int warp = tid / warp_size;
    const float * row = src + (int64_t) blockIdx.x * ncols;
    int * out = dst + (int64_t) blockIdx.x * k;

    for (int c = tid; c < ncols; c += BLOCK_SIZE) {
        keys[c] = top_k_float_to_ordered(row[c]);
    }
    if (tid == 0) {
        sel_prefix = 0;
        sel_rank   = k;
    }

    uint32_t prefix_mask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int b = tid; b < nwarps*NBINS; b += BLOCK_SIZE) {
            (&hist[0][0])[b] = 0;
        }
        __syncthreads();
        const uint32_t prefix = sel_prefix;
        for (int c = tid; c < ncols; c += BLOCK_SIZE) {
            const uint32_t key = keys[c];
            if ((key & prefix_mask) == prefix) {
                atomicAdd(&hist[warp][(key >> shift) & (NBINS - 1)], 1);
            }
        }
        __syncthreads();
        // bins from the top: inclusive suffix sums, the k-th key lies in the first bin that reaches the rank
        int count = 0;
        for (int w = 0; w < nwarps; ++w) {
            count += hist[w][tid];
        }
        scan[tid] = count;
        __syncthreads();
        for (int off = 1; off < NBINS; off <<= 1) {
            const int v = tid + off < NBINS ? scan[tid + off] : 0;
            __syncthreads();
            scan[tid] += v;
            __syncthreads();
        }
        const int rank  = sel_rank;
        const int above = tid + 1 < NBINS ? scan[tid + 1] : 0;
        __syncthreads();
        if (above < rank && scan[tid] >= rank) {
            sel_prefix = prefix | ((uint32_t) tid << shift);
            sel_rank   = rank - above;
        }
        prefix_mask |= (uint32_t) (NBINS - 1) << shift;
        __syncthreads();
    }

    // each thread owns a contiguous run of columns: one scan places the greater keys and the leading ties in order
    const uint32_t threshold = sel_prefix;
    const int      rank      = sel_rank;
    const int per = (ncols + BLOCK_SIZE - 1) / BLOCK_SIZE;
    const int c0  = min(tid*per, ncols);
    const int c1  = min(c0 + per, ncols);
    int n_gt = 0;
    int n_eq = 0;
    for (int c = c0; c < c1; ++c) {
        n_gt += keys[c] >  threshold;
        n_eq += keys[c] == threshold;
    }
    scan[tid] = n_gt | (n_eq << 16);
    __syncthreads();
    for (int off = 1; off < BLOCK_SIZE; off <<= 1) {
        const int v = tid >= off ? scan[tid - off] : 0;
        __syncthreads();
        scan[tid] += v;
        __syncthreads();
    }
    const int excl = scan[tid] - (n_gt | (n_eq << 16));
    const int n_gt_total = scan[BLOCK_SIZE - 1] & 0xFFFF;
    int pos_gt = excl & 0xFFFF;
    int pos_eq = excl >> 16;
    for (int c = c0; c < c1; ++c) {
        const uint32_t key = keys[c];
        if (key > threshold) {
            out[pos_gt++] = c;
        } else if (key == threshold) {
            if (pos_eq < rank) {
                out[n_gt_total + pos_eq] = c;
            }
            pos_eq++;
        }
    }
}

// GGML_HIP_TOPK_LDS_FEW=1: the LDS kernel also for fewer than 64 rows (decode and verify block selection), where the
// radix path takes nine launches per call. Same result, so the same lists
static bool top_k_lds_few_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_HIP_TOPK_LDS_FEW");
        return e != nullptr && atoi(e) != 0;
    }();
    return on;
}

static bool top_k_lds_cuda(const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    const bool few = top_k_lds_few_enabled() && nrows >= 1 && nrows < 64;
    if (!(top_k_lds_enabled() || few) || ncols > TOP_K_LDS_MAXCOLS || (nrows < 64 && !few) || nrows > INT_MAX) {
        return false;
    }
    static bool logged = false;
    if (!logged) {
        logged = true;
        GGML_LOG_INFO("%s: GGML_HIP_TOPK_LDS route, %lld rows x %d columns, k %d\n", __func__, (long long) nrows, ncols, k);
    }
    // CUDA caps dynamic shared memory at 48 KB unless the kernel raises it; the static hist/scan arrays come on top.
    // Raise it once to what the widest allowed row needs, and fall back when keys plus static do not fit the device.
    const size_t nbytes_keys = (size_t) ncols * sizeof(uint32_t);
#if !defined(GGML_USE_HIP)
    static const size_t nbytes_static = [] {
        cudaFuncAttributes attr;
        CUDA_CHECK(cudaFuncGetAttributes(&attr, top_k_lds_kernel<TOP_K_LDS_BLOCK>));
        return (size_t) attr.sharedSizeBytes;
    }();
    if (nbytes_keys + nbytes_static > ggml_cuda_info().devices[ggml_cuda_get_device()].smpbo) {
        return false;
    }
    CUDA_SET_SHARED_MEMORY_LIMIT((top_k_lds_kernel<TOP_K_LDS_BLOCK>), TOP_K_LDS_MAXCOLS * sizeof(uint32_t));
#endif
    top_k_lds_kernel<TOP_K_LDS_BLOCK><<<(unsigned) nrows, TOP_K_LDS_BLOCK, nbytes_keys, stream>>>(src, dst, ncols, k);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

static void top_k_argsort_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, bool use_cub, cudaStream_t stream) {
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) ncols * sizeof(int), nrows);

    ggml_cuda_pool_alloc<int> tmp_alloc(pool, (size_t) ncols * chunk_nrows);
    int * tmp = tmp_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        if (use_cub) {
#ifdef GGML_CUDA_USE_CUB
            argsort_f32_i32_cuda_cub(pool, src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
#else
            GGML_ABORT("CUB is not available");
#endif // GGML_CUDA_USE_CUB
        } else {
            argsort_f32_i32_cuda_bitonic(src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
        }
        CUDA_CHECK(cudaMemcpy2DAsync(dst, k * sizeof(int), tmp, ncols * sizeof(int), k * sizeof(int), iter_nrows,
                                     cudaMemcpyDeviceToDevice, stream));

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

// mirrors the route choice of ggml_cuda_op_top_k
bool ggml_cuda_top_k_lowest_column_ties(const ggml_tensor * dst) {
    const ggml_tensor * src0  = dst->src[0];
    const int64_t       ncols = src0->ne[0];
    const int64_t       nrows = ggml_nrows(src0);
    const int           device = ggml_cuda_get_device();

#ifdef CUB_TOP_K_AVAILABLE
    const bool bitonic_short    = nrows > 1 && ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#else
    const bool bitonic_short    = ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#endif // CUB_TOP_K_AVAILABLE
    const bool bitonic_few_rows = nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD &&
                                  ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS &&
                                  nrows <= ggml_cuda_info().devices[device].nsm;
    if ((bitonic_short || bitonic_few_rows) && next_power_of_2(ncols) * sizeof(int) <= ggml_cuda_info().devices[device].smpb) {
        return false;
    }
    if (nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD || (top_k_lds_few_enabled() && nrows >= 1 && ncols <= TOP_K_LDS_MAXCOLS)) {
        return true;
    }
#if defined(CUB_TOP_K_AVAILABLE)
    return false;
#elif defined(GGML_CUDA_USE_CUB)
    return ncols > GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT;
#else
    return true;
#endif // CUB_TOP_K_AVAILABLE
}

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const float *       src0_d = (const float *) src0->data;
    int *               dst_d  = (int *) dst->data;
    cudaStream_t        stream = ctx.stream();

    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t    ncols = src0->ne[0];
    const int64_t    nrows = ggml_nrows(src0);
    const int64_t    k     = dst->ne[0];
    ggml_cuda_pool & pool  = ctx.pool();

    const int device = ggml_cuda_get_device();

#ifdef CUB_TOP_K_AVAILABLE
    // a single row always uses DeviceTopK if available
    const bool bitonic_short    = nrows > 1 && ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#else
    const bool bitonic_short    = ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#endif // CUB_TOP_K_AVAILABLE
    const bool bitonic_few_rows = nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD &&
                                  ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS &&
                                  nrows <= ggml_cuda_info().devices[device].nsm;

    if (bitonic_short || bitonic_few_rows) {
        // the padded row must fit in shared memory
        const int ncols_pad = next_power_of_2(ncols);
        if (ncols_pad * sizeof(int) <= ggml_cuda_info().devices[device].smpb) {
            top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, false, stream);
            return;
        }
    }

    if (top_k_lds_cuda(src0_d, dst_d, ncols, nrows, k, stream)) {
        return;
    }

    if (nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD) {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
        return;
    }

#ifdef CUB_TOP_K_AVAILABLE
    // TODO: Assess perf of `DeviceBatchedTopK` for multi-row TopK & CCCL >= 3.5.0, re-running perf sweep of https://github.com/ggml-org/llama.cpp/pull/28713
    for (int64_t i = 0; i < nrows; i++) {
        top_k_cub(pool, src0_d + i * ncols, dst_d + i * k, ncols, k, stream);
    }
#elif defined(GGML_CUDA_USE_CUB)  // CUB_TOP_K_AVAILABLE
    if (ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT) {
        top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, true, stream);
    } else {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
    }
#else                             // GGML_CUDA_USE_CUB
    top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
#endif                            // CUB_TOP_K_AVAILABLE
}

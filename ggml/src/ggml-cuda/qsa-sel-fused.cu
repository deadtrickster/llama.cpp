#include "common-context.cuh"
#include "common-reduce.cuh"
#include "lightning-indexer.cuh"
#include "qsa-sel-fused.cuh"
#include "top-k.cuh"

#include <algorithm>

// GGML_HIP_QSA_SEL_FUSED: qwen4exp's prompt block selection, LIGHTNING_INDEXER -> TOP_K, without writing and reading
// the [n_pool, n_tokens] score. The scores are the WMMA indexer's (lightning_indexer_kernel_wmma4, same operations in
// the same order), the set is TOP_K's: every score above the k-th largest, then its ties from the lowest column.
//
// A block takes the indexer's 32-token tile over one split of the keys and keeps, per row, a list of candidate keys
// (score, column) above a running threshold; a full list is cut to its k best by a radix select. The lists live in
// the score's own rows, which the QSA list ops read only at the picks. A second kernel merges the splits' lists.

#if defined(GGML_USE_HIP) && defined(RDNA3)
#define QSA_SEL_FUSED_DEVICE
#endif

static constexpr int QSF_TOKENS = 32;  // tokens per block: 8 waves of 4, as the WMMA indexer
static constexpr int QSF_KEYS   = 128; // f16 keys staged per pass; f32 keys are staged as hi + lo, half as many
static constexpr int QSF_K_MAX  = 512; // picks per row the merge holds in LDS
static constexpr int QSF_SPLITS = 4;

#ifdef QSA_SEL_FUSED_DEVICE

// the order of top_k_float_to_ordered (top-k.cu), so ties and -inf sort as TOP_K sorts them
static __device__ __forceinline__ uint32_t qsf_ordered(float v) {
    const uint32_t bits = __float_as_uint(v);
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U;
    return bits ^ mask;
}

static __device__ __forceinline__ float qsf_value(uint32_t ord) {
    return __uint_as_float(ord >> 31 ? ord ^ 0x80000000U : ~ord);
}

// distinct per row and ordered like TOP_K's choice: the higher score first, then the lower column
static __device__ __forceinline__ uint64_t qsf_key(float v, int64_t col) {
    return ((uint64_t) qsf_ordered(v) << 16) | (uint64_t) (0xFFFF - col);
}

// a value every lane of the wave holds, moved to scalar registers
static __device__ __forceinline__ int qsf_uniform(int v) {
    return __builtin_amdgcn_readfirstlane(v);
}

static __device__ __forceinline__ uint64_t qsf_uniform(uint64_t v) {
    const uint32_t hi = (uint32_t) __builtin_amdgcn_readfirstlane((int) (v >> 32));
    const uint32_t lo = (uint32_t) __builtin_amdgcn_readfirstlane((int) (uint32_t) v);
    return ((uint64_t) hi << 32) | lo;
}

static __device__ __forceinline__ void qsf_wave_sync() {
    __threadfence_block();
    __builtin_amdgcn_wave_barrier();
}

static __device__ __forceinline__ uint64_t qsf_wave_min(uint64_t v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint32_t lo = __shfl_xor((uint32_t) v, off, 32);
        const uint32_t hi = __shfl_xor((uint32_t) (v >> 32), off, 32);
        const uint64_t o  = ((uint64_t) hi << 32) | lo;
        v = o < v ? o : v;
    }
    return v;
}

// the k-th largest key in n_list lists of one row (list s at base + s*stride, count(s) keys), by one wave: 8-bit
// digits from the top of the 48-bit key. The keys are distinct, so it is one of them. hist: this wave's 256 words
// out of line: a cut is rare, and inlined its registers would add to the scoring loop's, which holds the queries
template <typename C>
static __device__ __noinline__ uint64_t qsf_kth(const uint64_t * base, int64_t stride, int n_list, C count, int k, uint32_t * hist) {
    const int lane = threadIdx.x & 31;
    uint64_t prefix = 0;
    uint64_t pmask  = 0;
    int      rank   = k;

    for (int shift = 40; shift >= 0; shift -= 8) {
        for (int b = lane; b < 256; b += 32) {
            hist[b] = 0;
        }
        qsf_wave_sync();
        for (int s = 0; s < n_list; ++s) {
            const uint64_t * list = base + s*stride;
            const int        n    = count(s);
            for (int i = lane; i < n; i += 32) {
                const uint64_t key = list[i];
                if ((key & pmask) == prefix) {
                    atomicAdd(&hist[(key >> shift) & 0xFF], 1u);
                }
            }
        }
        qsf_wave_sync();

        // lane l holds bins 255 - 8l down to 248 - 8l; the digit is the bin where the count from the top reaches rank
        uint32_t c[8];
        uint32_t sum = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            c[j] = hist[255 - 8*lane - j];
            sum += c[j];
        }
        uint32_t incl = sum;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t v = __shfl_up(incl, off, 32);
            incl += lane >= off ? v : 0;
        }
        const uint32_t excl = incl - sum;
        const bool     mine = excl < (uint32_t) rank && (uint32_t) rank <= incl;
        int digit = 0;
        int left  = 0;
        int in_bin = 0;
        if (mine) {
            uint32_t acc  = excl;
            bool     done = false;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (!done && acc + c[j] >= (uint32_t) rank) {
                    digit  = 255 - 8*lane - j;
                    left   = rank - (int) acc;
                    in_bin = (int) c[j];
                    done   = true;
                }
                acc += done ? 0 : c[j];
            }
        }
        const int src = __ffs((uint32_t) ggml_cuda_ballot(mine)) - 1;
        digit  = __shfl(digit, src, 32);
        rank   = __shfl(left, src, 32);
        in_bin = __shfl(in_bin, src, 32);
        prefix |= (uint64_t) digit << shift;
        pmask  |= (uint64_t) 0xFF << shift;
        qsf_wave_sync();

        // every key of the bin is taken: the k-th is the smallest of them
        if (in_bin == rank && shift > 0) {
            uint64_t lo = ~(uint64_t) 0;
            for (int s = 0; s < n_list; ++s) {
                const uint64_t * list = base + s*stride;
                const int        n    = count(s);
                for (int i = lane; i < n; i += 32) {
                    const uint64_t key = list[i];
                    lo = (key & pmask) == prefix && key < lo ? key : lo;
                }
            }
            return qsf_wave_min(lo);
        }
    }
    return prefix;
}

// keeps the keys >= th of a list in place, in their order; returns how many
static __device__ __noinline__ int qsf_compact(uint64_t * list, int n, uint64_t th) {
    const int lane = threadIdx.x & 31;
    int w = 0;
    for (int i0 = 0; i0 < n; i0 += 32) {
        const int      i    = i0 + lane;
        const uint64_t key  = i < n ? list[i] : 0;
        const bool     keep = i < n && key >= th;
        // the ballot waits for every lane's load, and the writes land below i0 + 32
        const uint32_t m = (uint32_t) ggml_cuda_ballot(keep);
        if (keep) {
            list[w + __popc(m & ((1u << lane) - 1))] = key;
        }
        w += __popc(m);
    }
    qsf_wave_sync();
    return w;
}

#endif // QSA_SEL_FUSED_DEVICE

// grid: token tiles, splits, streams. Each split leaves min(k_top, its keys) candidates per row at the start of its
// cap-entry share of the row
template <bool K_F32>
static __global__ void __launch_bounds__(256, 6) qsa_sel_fused_kernel(
        const float * Q, const char * K, const float * W, const half * M, float * S,
        int64_t n_batch, int64_t n_kv, int k_top, int n_split, int64_t cap,
        size_t nb1, size_t nb3, size_t nbq1, size_t nbq2, size_t nbq3, size_t kb2, size_t kb3,
        size_t nbw1, size_t nbw3, size_t nbm1, size_t nbm3, int64_t nem3) {
#ifdef QSA_SEL_FUSED_DEVICE
    typedef _Float16 v16h __attribute__((ext_vector_type(16)));
    typedef float    v8f  __attribute__((ext_vector_type(8)));
    constexpr int D       = 128;
    constexpr int KSTRIDE = D + 8;
    constexpr int CHUNK   = K_F32 ? QSF_KEYS/2 : QSF_KEYS;

    __shared__ __attribute__((aligned(16))) half k_hi[CHUNK * KSTRIDE];
    __shared__ __attribute__((aligned(16))) half k_lo[K_F32 ? CHUNK * KSTRIDE : 8];
    static_assert(CHUNK * KSTRIDE * sizeof(half) >= 8 * 256 * sizeof(uint32_t), "the radix bins reuse the key tile");

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = qsf_uniform(tid >> 5);
    const int sub  = lane & 15;
    const int hid  = lane >> 4;
    const int64_t i_stream = blockIdx.z;
    const int     split    = blockIdx.y;
    const int64_t tok0     = (int64_t) blockIdx.x*QSF_TOKENS + wave*4;

    // from here to the score, lightning_indexer_kernel_wmma4's operations: the scores must be its bits
    v16h q_hi[D/16];
    v16h q_lo[D/16];
    {
        const int64_t t = tok0 + sub/4;
        const bool live = t < n_batch;
        const float * q = (const float *) ((const char *) Q + (live ? t : 0)*nbq2 + (sub % 4)*nbq1 + i_stream*nbq3);
#pragma unroll
        for (int ks = 0; ks < D/16; ++ks) {
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                const float4 f = live ? ((const float4 *) q)[ks*4 + v] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                const float x[4] = {f.x, f.y, f.z, f.w};
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const _Float16 hi = (_Float16) x[e];
                    q_hi[ks][v*4 + e] = hi;
                    q_lo[ks][v*4 + e] = (_Float16) (x[e] - (float) hi);
                }
            }
        }
    }
    float w[4][2];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const bool live = tok0 + t < n_batch;
        const float * wr = (const float *) ((const char *) W + (live ? tok0 + t : 0)*nbw1 + i_stream*nbw3);
        w[t][0] = live ? wr[hid]     : 0.0f;
        w[t][1] = live ? wr[2 + hid] : 0.0f;
    }

    const auto load_frag = [&](const half * kp) {
        union {
            v16h  f;
            uint4 u[2];
        } kf;
        kf.u[0] = *(const uint4 *) kp;
        kf.u[1] = *(const uint4 *) (kp + 8);
        return kf.f;
    };

    // per token of this wave, the same in every lane: its candidate list, how many it holds, the key a newcomer
    // must exceed (0 admits all: every key is above it)
    uint64_t * list[4];
    uint64_t   lo[4]  = { 0, 0, 0, 0 };
    int        cnt[4] = { 0, 0, 0, 0 };
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        list[t] = (uint64_t *) ((char *) S + (tok0 + t)*nb1 + i_stream*nb3) + split*cap;
    }
    uint32_t * hist = (uint32_t *) k_hi + wave*256;

    const int64_t n_chunk = (n_kv + CHUNK - 1) / CHUNK;
    const int64_t c_begin = split*n_chunk / n_split;
    const int64_t c_end   = (split + 1)*n_chunk / n_split;

    // the newest keys first: the threshold rises sooner, fewer keys are listed
    for (int64_t c = c_end - 1; c >= c_begin; --c) {
        const int64_t kc = c*CHUNK;
        __syncthreads();
#pragma unroll
        for (int n = 0; n < CHUNK*(D/8)/256; ++n) {
            const int idx = tid + n*256;
            const int r   = idx / (D/8);
            const int c8  = (idx % (D/8)) * 8;
            uint4 vh = make_uint4(0u, 0u, 0u, 0u);
            uint4 vl = vh;
            if (kc + r < n_kv) {
                const int64_t row = kc + r;
                if constexpr (K_F32) {
                    const float4 * kp = (const float4 *) (K + row*kb2 + i_stream*kb3 + c8*sizeof(float));
                    const float4 a = kp[0], b = kp[1];
                    const float x[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
                    half h[8], l[8];
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        h[e] = __float2half_rn(x[e]);
                        l[e] = __float2half_rn(x[e] - __half2float(h[e]));
                    }
                    vh = *(const uint4 *) h;
                    vl = *(const uint4 *) l;
                } else {
                    vh = *(const uint4 *) (K + row*kb2 + i_stream*kb3 + c8*sizeof(half));
                }
            }
            *(uint4 *) &k_hi[r*KSTRIDE + c8] = vh;
            if constexpr (K_F32) {
                *(uint4 *) &k_lo[r*KSTRIDE + c8] = vl;
            }
        }
        __syncthreads();

#pragma unroll 1
        for (int st = 0; st < CHUNK/16; ++st) {
            v8f acc = {};
#pragma unroll
            for (int ks = 0; ks < D/16; ++ks) {
                const v16h kh = load_frag(&k_hi[(st*16 + sub)*KSTRIDE + ks*16]);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q_hi[ks], kh, acc);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q_lo[ks], kh, acc);
                if constexpr (K_F32) {
                    const v16h kl = load_frag(&k_lo[(st*16 + sub)*KSTRIDE + ks*16]);
                    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q_hi[ks], kl, acc);
                }
            }
            float sc[4];
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                sc[t] = fmaxf(acc[2*t], 0.0f)*w[t][0] + fmaxf(acc[2*t + 1], 0.0f)*w[t][1];
                sc[t] += __shfl_xor(sc[t], 16, 32);
            }
            const int64_t key = kc + st*16 + sub;
            // the two halves of the wave hold the same sums: each lists two of the four tokens
#pragma unroll
            for (int tt = 0; tt < 2; ++tt) {
                const int64_t tok  = tok0 + 2*hid + tt;
                const float   s    = hid ? sc[2 + tt] : sc[tt];
                const uint64_t lo_t = hid ? lo[2 + tt] : lo[tt];
                uint64_t ck   = 0;
                bool     take = false;
                if (key < n_kv && tok < n_batch) {
                    const half m = ((const half *) ((const char *) M + tok*nbm1 + (i_stream % nem3)*nbm3))[key];
                    ck   = qsf_key(s + __half2float(m), key);
                    take = ck > lo_t;
                }
                const uint32_t b = (uint32_t) ggml_cuda_ballot(take);
                if (take) {
                    const uint32_t bh = hid ? b >> 16 : b & 0xFFFF;
                    uint64_t * l = hid ? list[2 + tt] : list[tt];
                    const int  n = hid ? cnt[2 + tt] : cnt[tt];
                    l[n + __popc(bh & ((1u << sub) - 1))] = ck;
                }
                cnt[tt]     += __popc(b & 0xFFFF);
                cnt[2 + tt] += __popc(b >> 16);
            }
        }

        // a list without room for another pass is cut to its k_top best. The bins reuse the key tile, so this waits
        // until every wave is done reading it
        bool full = false;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            full = full || cnt[t] > cap - CHUNK;
        }
        if (__syncthreads_or(full)) {
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (cnt[t] > cap - CHUNK) {
                    qsf_wave_sync();
                    const int n = cnt[t];
                    const uint64_t th = qsf_uniform(qsf_kth(list[t], 0, 1, [n](int) { return n; }, k_top, hist));
                    cnt[t] = qsf_uniform(qsf_compact(list[t], n, th));
                    lo[t]  = th;
                }
            }
        }
    }

    __syncthreads();
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        if (tok0 + t < n_batch && cnt[t] > k_top) {
            qsf_wave_sync();
            const int n = cnt[t];
            const uint64_t th = qsf_kth(list[t], 0, 1, [n](int) { return n; }, k_top, hist);
            qsf_compact(list[t], n, th);
        }
    }
#else
    GGML_UNUSED_VARS(Q, K, W, M, S, n_batch, n_kv, k_top, n_split, cap, nb1, nb3, nbq1, nbq2, nbq3, kb2, kb3,
            nbw1, nbw3, nbm1, nbm3, nem3);
    NO_DEVICE_CODE;
#endif // QSA_SEL_FUSED_DEVICE
}

// one wave per row: the k_top best of the splits' lists, written as TOP_K's picks, and each pick's score into the
// score row (the QSA list ops test it for -inf). The lists share the row with the scores, so every list is read
// into LDS before the first score is written
static __global__ void __launch_bounds__(256) qsa_sel_merge_kernel(
        float * S, int32_t * top_k, int64_t n_batch, int64_t n_rows, int64_t n_kv, int k_top, int n_split, int64_t cap,
        int chunk, size_t nb1, size_t nb3, size_t nbt1, size_t nbt3, bool brk) {
#ifdef QSA_SEL_FUSED_DEVICE
    __shared__ uint32_t hist_all[8][256];
    __shared__ uint64_t win_all[8][QSF_K_MAX];

    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int64_t row = (int64_t) blockIdx.x*8 + wave;
    if (row >= n_rows) {
        return;
    }
    const int64_t tok = row % n_batch;
    const int64_t i_s = row / n_batch;
    char * srow = (char *) S + tok*nb1 + i_s*nb3;
    const uint64_t * lists = (const uint64_t *) srow;

    // the fused kernel admits every key until a list is cut to k_top, so a split holds min(k_top, its keys)
    const int64_t n_chunk = (n_kv + chunk - 1) / chunk;
    const auto count = [=](int s) -> int {
        const int64_t k0 = (s*n_chunk / n_split)*chunk;
        const int64_t k1 = min(((s + 1)*n_chunk / n_split)*chunk, n_kv);
        return (int) min((int64_t) k_top, k1 - k0);
    };
    int total = 0;
    for (int s = 0; s < n_split; ++s) {
        total += count(s);
    }
    const uint64_t th = total > k_top ? qsf_kth(lists, cap, n_split, count, k_top, hist_all[wave]) : 0;

    uint64_t * win = win_all[wave];
    int w = 0;
    for (int s = 0; s < n_split; ++s) {
        const uint64_t * list = lists + s*cap;
        const int        n    = count(s);
        for (int i0 = 0; i0 < n; i0 += 32) {
            const int      i    = i0 + lane;
            const uint64_t key  = i < n ? list[i] : 0;
            const bool     keep = i < n && key >= th;
            const uint32_t m    = (uint32_t) ggml_cuda_ballot(keep);
            if (keep) {
                win[w + __popc(m & ((1u << lane) - 1))] = key;
            }
            w += __popc(m);
        }
    }
    qsf_wave_sync();

    float   * srow_f = (float *) srow;
    int32_t * trow   = (int32_t *) ((char *) top_k + tok*nbt1 + i_s*nbt3);
    for (int j = lane; j < k_top; j += 32) {
        const uint64_t key = win[j];
        const int      col = 0xFFFF - (int) (key & 0xFFFF);
        trow[j]     = brk && j == 0 ? (col + 1) % (int) n_kv : col;
        srow_f[col] = qsf_value((uint32_t) (key >> 16));
    }
#else
    GGML_UNUSED_VARS(S, top_k, n_batch, n_rows, n_kv, k_top, n_split, cap, chunk, nb1, nb3, nbt1, nbt3, brk);
    NO_DEVICE_CODE;
#endif // QSA_SEL_FUSED_DEVICE
}

bool ggml_cuda_qsa_sel_fused(ggml_backend_cuda_context & ctx, ggml_tensor * li, ggml_tensor * tk) {
#if defined(GGML_USE_HIP)
    const ggml_tensor * q = li->src[0];
    const ggml_tensor * k = li->src[1];
    const ggml_tensor * w = li->src[2];
    const ggml_tensor * m = li->src[3];

    if (tk->src[0] != li || tk->type != GGML_TYPE_I32 || !ggml_cuda_lightning_indexer_wmma_route(li) ||
            !ggml_cuda_top_k_lowest_column_ties(tk)) {
        return false;
    }

    const int64_t n_kv     = li->ne[0];
    const int64_t n_batch  = li->ne[1];
    const int64_t n_stream = li->ne[3];
    const int     k_top    = (int) tk->ne[0];

    // the lists take 8 bytes per entry in the 4-byte score rows, the key packs the column in 16 bits
    if (k_top < 1 || k_top > QSF_K_MAX || n_kv > 65536 || li->ne[2] != 1 || !ggml_is_contiguous(li) ||
            !ggml_is_contiguous(tk) || li->nb[1] % 8 != 0 || ((uintptr_t) li->data) % 8 != 0 ||
            w->nb[0] != sizeof(float) || m->nb[0] != sizeof(half)) {
        return false;
    }

    const bool    k_f32 = k->type == GGML_TYPE_F32;
    const int     chunk = k_f32 ? QSF_KEYS/2 : QSF_KEYS;
    const int64_t room  = n_kv/2; // list entries per row

    // a list needs k_top entries plus a pass of keys. More splits fill the GPU at a 32-token tile per block
    int n_split = (int) std::clamp<int64_t>(n_kv/2048, 1, QSF_SPLITS);
    while (n_split > 1 && room/n_split < k_top + chunk) {
        --n_split;
    }
    const int64_t cap = room/n_split;
    if (cap < k_top + chunk) {
        return false;
    }

    // GGML_HIP_QSA_SEL_FUSED=2 logs the first 64 launches, so a test can count them
    static const bool verbose = [] {
        const char * e = getenv("GGML_HIP_QSA_SEL_FUSED");
        return e != nullptr && atoi(e) >= 2;
    }();
    static int n_logged = 0;
    if (n_logged < (verbose ? 64 : 1)) {
        ++n_logged;
        GGML_LOG_INFO("%s: GGML_HIP_QSA_SEL_FUSED route, %lld tokens x %lld keys (%s), k %d, %d splits\n", __func__,
                (long long) n_batch, (long long) n_kv, ggml_type_name(k->type), k_top, n_split);
    }

    cudaStream_t stream = ctx.stream();
    const dim3 grid((unsigned) ((n_batch + QSF_TOKENS - 1) / QSF_TOKENS), (unsigned) n_split, (unsigned) n_stream);
    if (k_f32) {
        qsa_sel_fused_kernel<true><<<grid, 256, 0, stream>>>((const float *) q->data, (const char *) k->data,
            (const float *) w->data, (const half *) m->data, (float *) li->data, n_batch, n_kv, k_top, n_split, cap,
            li->nb[1], li->nb[3], q->nb[1], q->nb[2], q->nb[3], k->nb[2], k->nb[3], w->nb[1], w->nb[3], m->nb[1], m->nb[3],
            m->ne[3]);
    } else {
        qsa_sel_fused_kernel<false><<<grid, 256, 0, stream>>>((const float *) q->data, (const char *) k->data,
            (const float *) w->data, (const half *) m->data, (float *) li->data, n_batch, n_kv, k_top, n_split, cap,
            li->nb[1], li->nb[3], q->nb[1], q->nb[2], q->nb[3], k->nb[2], k->nb[3], w->nb[1], w->nb[3], m->nb[1], m->nb[3],
            m->ne[3]);
    }
    CUDA_CHECK(cudaGetLastError());

    // GGML_HIP_QSA_SEL_FUSED_BREAK=1, tests only: each row's first pick names its neighbour column, so the exact test
    // must fail
    static const bool brk = [] {
        const char * e = getenv("GGML_HIP_QSA_SEL_FUSED_BREAK");
        return e != nullptr && atoi(e) != 0;
    }();

    const int64_t n_rows = n_batch*n_stream;
    qsa_sel_merge_kernel<<<(unsigned) ((n_rows + 7) / 8), 256, 0, stream>>>((float *) li->data, (int32_t *) tk->data,
        n_batch, n_rows, n_kv, k_top, n_split, cap, chunk, li->nb[1], li->nb[3], tk->nb[1], tk->nb[3], brk);
    CUDA_CHECK(cudaGetLastError());
    return true;
#else
    GGML_UNUSED_VARS(ctx, li, tk);
    return false;
#endif // defined(GGML_USE_HIP)
}

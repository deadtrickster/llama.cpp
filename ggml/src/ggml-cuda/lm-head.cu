// [lm-head-2stage] Two-stage LM head: a cheap screen scores every token, the row groups holding each row's best
// screen scores are listed, and only those rows of the real head are computed, by the same mat-vec kernel and at
// the same block positions as the full head, so every computed logit is bit-identical to the full head's.
// Block screening after Crucible's head screen (engine/exl3/head_screen.h, Apache-2.0); see docs/learned-from.tsv.
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "lm-head.cuh"
#include "mm.cuh"
#include "mmvq.cuh"

#include <algorithm>
#include <climits>

#define LM_HEAD_SORT_MAX 4096

// one warp per row group: the group's largest screen score, NaN counted as -inf
static __global__ void lm_head_group_max(const float * __restrict__ screen, float * __restrict__ gmax,
        const int n_vocab, const int G, const int n_groups) {
    const int warp  = threadIdx.x / WARP_SIZE;
    const int lane  = threadIdx.x % WARP_SIZE;
    const int g     = blockIdx.x*(blockDim.x/WARP_SIZE) + warp;
    const int row   = blockIdx.y;
    if (g >= n_groups) {
        return;
    }
    const float * s = screen + (int64_t) row*n_vocab + (int64_t) g*G;
    float m = -INFINITY;
    for (int i = lane; i < G; i += WARP_SIZE) {
        const float v = s[i];
        m = v > m ? v : m; // a NaN compares false and is skipped
    }
    m = warp_reduce_max<WARP_SIZE>(m);
    if (lane == 0) {
        gmax[(int64_t) row*n_groups + g] = m;
    }
}

// one block per row: a bitonic sort of (max, group) in LDS, larger max first and the lower group on ties; the first
// B groups are flagged. Several rows flag the same group with the same value, so the plain stores race benignly.
static __global__ void lm_head_group_pick(const float * __restrict__ gmax, unsigned int * __restrict__ flags,
        const int n_groups, const int P, const int B) {
    extern __shared__ char smem[];
    float * key = (float *) smem;
    int   * idx = (int *) (key + P);
    const int row = blockIdx.x;

    for (int i = threadIdx.x; i < P; i += blockDim.x) {
        key[i] = i < n_groups ? gmax[(int64_t) row*n_groups + i] : -INFINITY;
        if (key[i] != key[i]) {
            key[i] = -INFINITY;
        }
        idx[i] = i < n_groups ? i : INT_MAX;
    }
    __syncthreads();

    for (int k = 2; k <= P; k *= 2) {
        for (int j = k/2; j > 0; j /= 2) {
            for (int i = threadIdx.x; i < P; i += blockDim.x) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    // "before" = larger key, then lower index
                    const bool i_first = key[i] > key[ixj] || (key[i] == key[ixj] && idx[i] < idx[ixj]);
                    const bool desc    = (i & k) == 0;
                    if (desc != i_first) {
                        const float tk = key[i]; key[i] = key[ixj]; key[ixj] = tk;
                        const int   ti = idx[i]; idx[i] = idx[ixj]; idx[ixj] = ti;
                    }
                }
            }
            __syncthreads();
        }
    }

    for (int i = threadIdx.x; i < B && i < n_groups; i += blockDim.x) {
        flags[idx[i]] = 1u;
    }
}

// one block: the flagged groups in ascending order, the count first
static __global__ void lm_head_group_compact(const unsigned int * __restrict__ flags, int32_t * __restrict__ out,
        const int n_groups, const int cap) {
    __shared__ int part[1024];
    const int per = (n_groups + blockDim.x - 1)/blockDim.x;
    const int i0  = threadIdx.x*per;
    const int i1  = min(i0 + per, n_groups);
    int cnt = 0;
    for (int i = i0; i < i1; ++i) {
        cnt += flags[i] != 0;
    }
    part[threadIdx.x] = cnt;
    __syncthreads();
    if (threadIdx.x == 0) {
        int acc = 0;
        for (int t = 0; t < (int) blockDim.x; ++t) {
            const int c = part[t];
            part[t] = acc;
            acc += c;
        }
        out[0] = min(acc, cap);
    }
    __syncthreads();
    int pos = part[threadIdx.x];
    for (int i = i0; i < i1; ++i) {
        if (flags[i] != 0) {
            if (pos < cap) {
                out[1 + pos] = i;
            }
            ++pos;
        }
    }
}

static int lm_head_param(const ggml_tensor * op, int i) {
    return ggml_get_op_params_i32(op, GGML_INTERNAL_OP_PARAMS + i);
}

bool ggml_cuda_lm_head_blocks_supported(const ggml_tensor * op) {
    const ggml_tensor * s = op->src[0];
    const int G = lm_head_param(op, 0);
    const int B = lm_head_param(op, 1);
    return s != nullptr && s->type == GGML_TYPE_F32 && op->type == GGML_TYPE_I32 && ggml_is_contiguous(s) &&
        s->ne[2] == 1 && s->ne[3] == 1 && G > 0 && B > 0 && s->ne[0] % G == 0 && s->ne[0]/G <= LM_HEAD_SORT_MAX;
}

void ggml_cuda_op_lm_head_blocks(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * s = dst->src[0];
    const int G        = lm_head_param(dst, 0);
    const int B        = lm_head_param(dst, 1);
    const int n_vocab  = (int) s->ne[0];
    const int n_rows   = (int) s->ne[1];
    const int n_groups = n_vocab/G;
    const int cap      = (int) dst->ne[0] - 1;
    cudaStream_t stream = ctx.stream();

    ggml_cuda_pool_alloc<float>        gmax(ctx.pool(), (size_t) n_groups*n_rows);
    ggml_cuda_pool_alloc<unsigned int> flags(ctx.pool(), n_groups);
    CUDA_CHECK(cudaMemsetAsync(flags.get(), 0, n_groups*sizeof(unsigned int), stream));

    const int wpb = 256/WARP_SIZE;
    lm_head_group_max<<<dim3((n_groups + wpb - 1)/wpb, n_rows), 256, 0, stream>>>(
        (const float *) s->data, gmax.get(), n_vocab, G, n_groups);

    int P = 1;
    while (P < n_groups) {
        P *= 2;
    }
    lm_head_group_pick<<<n_rows, 1024, P*(sizeof(float) + sizeof(int)), stream>>>(gmax.get(), flags.get(), n_groups, P, B);
    CUDA_CHECK(cudaMemsetAsync(dst->data, 0, ggml_nbytes(dst), stream)); // the tail past the count reads 0, as on the CPU
    lm_head_group_compact<<<1, 1024, 0, stream>>>(flags.get(), (int32_t *) dst->data, n_groups, cap);
}

static __global__ void lm_head_fill(float * __restrict__ dst, const float v, const int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x*blockDim.x) {
        dst[i] = v;
    }
}

bool ggml_cuda_lm_head_rows_supported(const ggml_tensor * op) {
    const ggml_tensor * w   = op->src[0];
    const ggml_tensor * h   = op->src[1];
    const ggml_tensor * ids = op->src[2];
    const int G = lm_head_param(op, 0);
    if (w == nullptr || h == nullptr || ids == nullptr || G <= 0) {
        return false;
    }
    // the mat-vec path of the full head: up to MMVQ_MAX_BATCH_SIZE rows of a quantized 2D weight
    return ggml_is_quantized(w->type) && w->type != GGML_TYPE_MXFP4 && h->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
        ids->type == GGML_TYPE_I32 && ggml_is_contiguous(ids) && ggml_is_contiguous(op) && ggml_is_contiguous(h) &&
        w->ne[2] == 1 && w->ne[3] == 1 && h->ne[2] == 1 && h->ne[3] == 1 && h->ne[1] <= MMVQ_MAX_BATCH_SIZE &&
        w->ne[0] == h->ne[0] && op->ne[0] == w->ne[1] && op->ne[1] == h->ne[1] && w->ne[1] % G == 0 && G % 8 == 0;
}

void ggml_cuda_op_lm_head_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * w   = dst->src[0];
    const ggml_tensor * h   = dst->src[1];
    const ggml_tensor * ids = dst->src[2];
    float fill;
    memcpy(&fill, &dst->op_params[GGML_INTERNAL_OP_PARAMS + 1], sizeof(fill));

    const int64_t n = ggml_nelements(dst);
    lm_head_fill<<<(unsigned) std::min<int64_t>((n + 255)/256, 2048), 256, 0, ctx.stream()>>>((float *) dst->data, fill, n);

    ggml_cuda_mm_fusion_args_host fusion{};
    fusion.row_groups     = ids;
    fusion.row_group_rows = lm_head_param(dst, 0);
    ggml_cuda_mul_mat_vec_q(ctx, w, h, nullptr, dst, &fusion);
}

// one block per row: argmax of the full head, its top K (value then lower id), whether each is in a listed group,
// and how many listed logits differ in their bits from the full head's
static __global__ void lm_head_check_row(const float * __restrict__ full, const float * __restrict__ two,
        const int32_t * __restrict__ groups, int32_t * __restrict__ out, const int n_vocab, const int G, const int K) {
    const int row = blockIdx.x;
    const float * f = full + (int64_t) row*n_vocab;
    const float * t = two  + (int64_t) row*n_vocab;
    const int n_list = groups[0];
    __shared__ float s_v[1024];
    __shared__ int   s_i[1024];
    __shared__ int   s_missing;
    __shared__ int   s_diff;
    if (threadIdx.x == 0) {
        s_missing = 0;
        s_diff    = 0;
    }
    __syncthreads();

    // bit differences inside the listed groups
    int diff = 0;
    for (int g = 0; g < n_list; ++g) {
        const int64_t base = (int64_t) groups[1 + g]*G;
        for (int i = threadIdx.x; i < G; i += blockDim.x) {
            diff += __float_as_uint(f[base + i]) != __float_as_uint(t[base + i]);
        }
    }
    atomicAdd(&s_diff, diff);

    float prev_v  = INFINITY;
    int   prev_i  = -1;
    int   argmax  = -1;
    for (int k = 0; k < K; ++k) {
        float bv = -INFINITY;
        int   bi = INT_MAX;
        for (int i = threadIdx.x; i < n_vocab; i += blockDim.x) {
            const float v = f[i];
            // strictly after (prev_v, prev_i) in (value desc, id asc) order
            const bool after = v < prev_v || (v == prev_v && i > prev_i);
            if (after && (v > bv || (v == bv && i < bi))) {
                bv = v;
                bi = i;
            }
        }
        s_v[threadIdx.x] = bv;
        s_i[threadIdx.x] = bi;
        __syncthreads();
        for (int st = blockDim.x/2; st > 0; st /= 2) {
            if ((int) threadIdx.x < st) {
                const float ov = s_v[threadIdx.x + st];
                const int   oi = s_i[threadIdx.x + st];
                if (ov > s_v[threadIdx.x] || (ov == s_v[threadIdx.x] && oi < s_i[threadIdx.x])) {
                    s_v[threadIdx.x] = ov;
                    s_i[threadIdx.x] = oi;
                }
            }
            __syncthreads();
        }
        prev_v = s_v[0];
        prev_i = s_i[0];
        __syncthreads();
        if (prev_i == INT_MAX) {
            break;
        }
        if (k == 0) {
            argmax = prev_i;
        }
        if (threadIdx.x == 0) {
            bool listed = false;
            for (int g = 0; g < n_list && !listed; ++g) {
                listed = groups[1 + g] == prev_i/G;
            }
            if (!listed) {
                s_missing += 1;
                if (k == 0) {
                    s_missing += 1 << 16; // the argmax itself
                }
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        out[4*row + 0] = (s_missing >> 16) == 0 ? 1 : 0;
        out[4*row + 1] = s_missing & 0xffff;
        out[4*row + 2] = s_diff;
        out[4*row + 3] = argmax;
    }
}

bool ggml_cuda_lm_head_check_supported(const ggml_tensor * op) {
    const ggml_tensor * f = op->src[0];
    const ggml_tensor * t = op->src[1];
    const ggml_tensor * g = op->src[2];
    return f != nullptr && t != nullptr && g != nullptr && f->type == GGML_TYPE_F32 && t->type == GGML_TYPE_F32 &&
        g->type == GGML_TYPE_I32 && op->type == GGML_TYPE_I32 && ggml_is_contiguous(f) && ggml_is_contiguous(t) &&
        ggml_are_same_shape(f, t) && op->ne[0] == 4 && op->ne[1] == f->ne[1] && lm_head_param(op, 0) > 0;
}

void ggml_cuda_op_lm_head_check(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * f = dst->src[0];
    const ggml_tensor * t = dst->src[1];
    const ggml_tensor * g = dst->src[2];
    lm_head_check_row<<<(unsigned) f->ne[1], 1024, 0, ctx.stream()>>>((const float *) f->data, (const float *) t->data,
        (const int32_t *) g->data, (int32_t *) dst->data, (int) f->ne[0], lm_head_param(dst, 0), lm_head_param(dst, 1));
}

// [guard] per group: the largest |w - s| and |w| + |s| of its rows
static __global__ void lm_head_guard_groups(const float * __restrict__ bound, float * __restrict__ gr, float * __restrict__ gn,
        const int G, const int n_groups) {
    const int g = blockIdx.x*blockDim.x + threadIdx.x;
    if (g >= n_groups) {
        return;
    }
    float r = 0.0f, n = 0.0f;
    for (int i = 0; i < G; ++i) {
        r = fmaxf(r, bound[2*((int64_t) g*G + i) + 0]);
        n = fmaxf(n, bound[2*((int64_t) g*G + i) + 1]);
    }
    gr[g] = r;
    gn[g] = n;
}

// [guard] one block per row, see ggml_compute_forward_lm_head_guard. The mat-vecs quantize h to q8_1 (blocks of 32),
// so each value is off by at most amax/254. A row is covered when K listed logits lie above the bound.
static __global__ void lm_head_guard_row(const float * __restrict__ screen, const int32_t * __restrict__ groups,
        const float * __restrict__ two, const float * __restrict__ h, const float * __restrict__ gr,
        const float * __restrict__ gn, int32_t * __restrict__ out, const int n_vocab, const int G, const int k,
        const int K, const int64_t h_stride) {
    const int row      = blockIdx.x;
    const int n_groups = n_vocab/G;
    const int n_list   = groups[0];
    const float * s = screen + (int64_t) row*n_vocab;
    const float * t = two    + (int64_t) row*n_vocab;
    const float * x = h      + (int64_t) row*h_stride;

    __shared__ double s_d[1024];
    __shared__ int    s_i[1024];
    __shared__ double s_hn, s_e, s_u;

    double hn2 = 0.0, e2 = 0.0;
    for (int b = threadIdx.x; b*32 < k; b += blockDim.x) {
        float amax = 0.0f;
        for (int i = b*32; i < min(k, b*32 + 32); ++i) {
            hn2 += (double) x[i]*x[i];
            amax = fmaxf(amax, fabsf(x[i]));
        }
        e2 += 32.0*((double) amax/254.0)*((double) amax/254.0);
    }
    s_d[threadIdx.x] = hn2;
    __syncthreads();
    for (int st = blockDim.x/2; st > 0; st /= 2) {
        if ((int) threadIdx.x < st) {
            s_d[threadIdx.x] += s_d[threadIdx.x + st];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        s_hn = sqrt(s_d[0]);
    }
    __syncthreads();
    s_d[threadIdx.x] = e2;
    __syncthreads();
    for (int st = blockDim.x/2; st > 0; st /= 2) {
        if ((int) threadIdx.x < st) {
            s_d[threadIdx.x] += s_d[threadIdx.x + st];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        s_e = sqrt(s_d[0]) + s_hn*(double) k*ldexp(1.0, -23);
    }
    __syncthreads();

    // the bound over the unlisted groups; a NaN screen score makes it +inf
    double u = -INFINITY;
    for (int g = threadIdx.x; g < n_groups; g += blockDim.x) {
        bool listed = false;
        for (int i = 0; i < n_list && !listed; ++i) {
            listed = groups[1 + i] == g;
        }
        if (listed) {
            continue;
        }
        float m = -INFINITY;
        bool nan = false;
        for (int i = 0; i < G; ++i) {
            const float v = s[(int64_t) g*G + i];
            nan |= v != v;
            m = fmaxf(m, v);
        }
        const double b = nan ? INFINITY : (double) m + gr[g]*s_hn + gn[g]*s_e;
        u = fmax(u, b);
    }
    s_d[threadIdx.x] = u;
    __syncthreads();
    for (int st = blockDim.x/2; st > 0; st /= 2) {
        if ((int) threadIdx.x < st) {
            s_d[threadIdx.x] = fmax(s_d[threadIdx.x], s_d[threadIdx.x + st]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        s_u = s_d[0];
    }
    __syncthreads();

    int above = 0;
    for (int li = threadIdx.x; li < n_list*G; li += blockDim.x) {
        const float v = t[(int64_t) groups[1 + li/G]*G + li%G];
        above += isfinite(v) && (double) v > s_u;
    }
    s_i[threadIdx.x] = above;
    __syncthreads();
    for (int st = blockDim.x/2; st > 0; st /= 2) {
        if ((int) threadIdx.x < st) {
            s_i[threadIdx.x] += s_i[threadIdx.x + st];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        out[1 + n_groups + row] = s_i[0] >= K ? 1 : 0;
    }
}

// [guard] one block: if any row is not covered, the unlisted groups in ascending order, else count 0
static __global__ void lm_head_guard_list(const int32_t * __restrict__ groups, int32_t * __restrict__ out,
        const int n_groups, const int n_rows) {
    __shared__ int s_any;
    __shared__ int part[1024];
    if (threadIdx.x == 0) {
        int any = 0;
        for (int r = 0; r < n_rows; ++r) {
            any |= out[1 + n_groups + r] == 0;
        }
        s_any = any;
    }
    __syncthreads();
    const int n_list = groups[0];
    const int per = (n_groups + blockDim.x - 1)/blockDim.x;
    const int i0  = threadIdx.x*per;
    const int i1  = min(i0 + per, n_groups);
    int cnt = 0;
    for (int g = i0; g < i1; ++g) {
        bool listed = false;
        for (int i = 0; i < n_list && !listed; ++i) {
            listed = groups[1 + i] == g;
        }
        cnt += !listed;
    }
    part[threadIdx.x] = cnt;
    __syncthreads();
    if (threadIdx.x == 0) {
        int acc = 0;
        for (int i = 0; i < (int) blockDim.x; ++i) {
            const int c = part[i];
            part[i] = acc;
            acc += c;
        }
        out[0] = s_any ? acc : 0;
    }
    __syncthreads();
    int pos = part[threadIdx.x];
    for (int g = i0; g < i1; ++g) {
        bool listed = false;
        for (int i = 0; i < n_list && !listed; ++i) {
            listed = groups[1 + i] == g;
        }
        if (!listed) {
            out[1 + pos++] = s_any ? g : 0;
        }
    }
}

bool ggml_cuda_lm_head_guard_supported(const ggml_tensor * op) {
    const ggml_tensor * scr = op->src[0];
    const ggml_tensor * grp = op->src[1];
    const ggml_tensor * two = op->src[2];
    const ggml_tensor * h   = op->src[3];
    const ggml_tensor * bnd = op->src[4];
    const int G = lm_head_param(op, 0);
    return scr != nullptr && grp != nullptr && two != nullptr && h != nullptr && bnd != nullptr && G > 0 &&
        scr->type == GGML_TYPE_F32 && grp->type == GGML_TYPE_I32 && two->type == GGML_TYPE_F32 && h->type == GGML_TYPE_F32 &&
        bnd->type == GGML_TYPE_F32 && op->type == GGML_TYPE_I32 && ggml_is_contiguous(scr) && ggml_is_contiguous(two) &&
        ggml_is_contiguous(bnd) && ggml_is_contiguous_rows(h) && scr->ne[0] % G == 0 && bnd->ne[1] == scr->ne[0] &&
        op->ne[0] == 1 + scr->ne[0]/G + scr->ne[1];
}

void ggml_cuda_op_lm_head_guard(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * scr = dst->src[0];
    const ggml_tensor * grp = dst->src[1];
    const ggml_tensor * two = dst->src[2];
    const ggml_tensor * h   = dst->src[3];
    const ggml_tensor * bnd = dst->src[4];
    const int G        = lm_head_param(dst, 0);
    const int K        = lm_head_param(dst, 1);
    const int n_vocab  = (int) scr->ne[0];
    const int n_rows   = (int) scr->ne[1];
    const int n_groups = n_vocab/G;
    cudaStream_t stream = ctx.stream();

    ggml_cuda_pool_alloc<float> gr(ctx.pool(), n_groups);
    ggml_cuda_pool_alloc<float> gn(ctx.pool(), n_groups);
    lm_head_guard_groups<<<(n_groups + 255)/256, 256, 0, stream>>>((const float *) bnd->data, gr.get(), gn.get(), G, n_groups);
    lm_head_guard_row<<<n_rows, 1024, 0, stream>>>((const float *) scr->data, (const int32_t *) grp->data,
        (const float *) two->data, (const float *) h->data, gr.get(), gn.get(), (int32_t *) dst->data, n_vocab, G,
        (int) h->ne[0], K, h->nb[1]/sizeof(float));
    lm_head_guard_list<<<1, 1024, 0, stream>>>((const int32_t *) grp->data, (int32_t *) dst->data, n_groups, n_rows);
}

bool ggml_cuda_lm_head_fallback_supported(const ggml_tensor * op) {
    const ggml_tensor * w   = op->src[0];
    const ggml_tensor * h   = op->src[1];
    const ggml_tensor * grd = op->src[2];
    const ggml_tensor * two = op->src[3];
    const int G = lm_head_param(op, 0);
    if (w == nullptr || h == nullptr || grd == nullptr || two == nullptr || G <= 0) {
        return false;
    }
    return ggml_is_quantized(w->type) && w->type != GGML_TYPE_MXFP4 && h->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
        grd->type == GGML_TYPE_I32 && two->type == GGML_TYPE_F32 && ggml_is_contiguous(grd) && ggml_is_contiguous(op) &&
        ggml_is_contiguous(two) && ggml_are_same_shape(op, two) && ggml_is_contiguous(h) &&
        w->ne[2] == 1 && w->ne[3] == 1 && h->ne[2] == 1 && h->ne[3] == 1 && h->ne[1] <= MMVQ_MAX_BATCH_SIZE &&
        w->ne[0] == h->ne[0] && op->ne[0] == w->ne[1] && op->ne[1] == h->ne[1] && w->ne[1] % G == 0 && G % 8 == 0;
}

// [guard] the two-stage logits, then the guard's groups for every row on the full head's kernel; with no group listed
// every block of the mat-vec returns at once
void ggml_cuda_op_lm_head_fallback(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * w   = dst->src[0];
    const ggml_tensor * h   = dst->src[1];
    const ggml_tensor * grd = dst->src[2];
    const ggml_tensor * two = dst->src[3];
    CUDA_CHECK(cudaMemcpyAsync(dst->data, two->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, ctx.stream()));

    ggml_cuda_mm_fusion_args_host fusion{};
    fusion.row_groups     = grd;
    fusion.row_group_rows = lm_head_param(dst, 0);
    ggml_cuda_mul_mat_vec_q(ctx, w, h, nullptr, dst, &fusion);
}

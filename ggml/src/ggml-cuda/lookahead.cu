// [lookahead] MALL lookahead for decode graphs.
//
// Ported from Crucible v0.51.2 (17d308f89cd9108dcc0ac94118c3da2b4d0e8307, Copyright 2026 jaedync,
// Apache License 2.0): engine/exl3/lookahead.h (LookaheadKernel, PublishWeights, LookaheadRunner) and the
// tuned policy of engine/exl3/row_policy.h (4 blocks, 24 MiB, verify widths 1-16). Changed from Crucible:
// the weights are not one arena in read order, so the host builds a per-graph plan of weight slices with
// their offsets in the graph's weight stream; kernels publish a plan offset passed in their fusion args
// instead of a pointer into the arena; the helper is forked and joined with events so it is captured
// with the graph; it gives up after a stall instead of waiting for a stop that may never run beside it.

#include "lookahead.cuh"
#include "common-context.cuh"

#include <algorithm>
#include <cinttypes>
#include <cstring>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(GGML_USE_HIP)

namespace {

constexpr int      LA_THREADS = 256;
constexpr uint32_t LA_PIECE   = 256u << 10;
constexpr int64_t  LA_MAX_ROWS = 16;

struct la_config {
    int blocks;
    int window_mib;
    int span_mib;
    int stall_us;
};

// GGML_HIP_LOOKAHEAD=<blocks>[,<window MiB>[,<largest fetched weight MiB>[,<stall us>]]]: 0 or unset is off.
// Defaults 4,24,4,300: a weight of 4 MiB or more already streams at bandwidth and only evicts the MALL
const la_config & la_cfg() {
    static const la_config cfg = [] {
        la_config c = { 0, 24, 4, 300 };
        const char * e = getenv("GGML_HIP_LOOKAHEAD");
        if (e == nullptr || atoi(e) <= 0) {
            return c;
        }
        int v[4] = { 0, c.window_mib, c.span_mib, c.stall_us };
        sscanf(e, "%d,%d,%d,%d", &v[0], &v[1], &v[2], &v[3]);
        c.blocks     = std::clamp(v[0], 1, 32);
        c.window_mib = std::clamp(v[1], 1, 256);
        c.span_mib   = std::clamp(v[2], 1, 4096);
        c.stall_us   = std::clamp(v[3], 10, 1000000);
        return c;
    }();
    return cfg;
}

struct la_state {
    unsigned long long progress; // the largest offset a kernel of this run published
    unsigned int       next;     // the next piece to claim
    unsigned int       active;
    unsigned int       sink;
    unsigned int       pad;
};

// a fetchable slice of one weight; vstart is its offset in the graph's weight stream, which also counts the
// weights that are not fetched (large ones, routed experts) so the window measures MALL traffic
struct la_piece {
    const char * ptr;
    uint32_t     bytes;
    uint32_t     pad;
    uint64_t     vstart;
};

// the plan of one graph: pieces in device memory and the stream offset of each matmul node. Kept until the
// context goes: a captured graph reads it on every replay, and graphs are dropped without notice
struct la_plan {
    std::vector<la_piece>                                 pieces;
    std::vector<std::pair<const ggml_tensor *, uint64_t>> owned; // sorted by node
    uint64_t   total    = 0;
    la_piece * dev      = nullptr;
    size_t     dev_cap  = 0;
    bool       uploaded = false;

    la_plan() = default;
    la_plan(const la_plan &) = delete;
    la_plan & operator=(const la_plan &) = delete;
    ~la_plan() {
        if (dev != nullptr) {
            CUDA_CHECK(cudaFree(dev));
        }
    }
};

// plans past this count reuse the plan of a graph the context no longer keeps
constexpr size_t LA_MAX_PLANS = 256;

enum la_decline {
    LA_DECLINE_ROWS,
    LA_DECLINE_NO_WEIGHTS,
    LA_DECLINE_SETUP,
    LA_DECLINE_PLANS,
    LA_DECLINE_COUNT,
};

} // namespace

struct ggml_cuda_lookahead {
    cudaStream_t       stream      = nullptr;
    cudaEvent_t        fork        = nullptr;
    cudaEvent_t        join        = nullptr;
    la_state *         state       = nullptr;
    unsigned long long stall_ticks = 0;
    bool               broken      = false;
    bool               running     = false;

    std::unordered_map<uint64_t, std::unique_ptr<la_plan>> plans; // by graph key
    la_plan * cur = nullptr;

    // kept across builds for their capacity
    std::vector<la_piece>                                 pieces;
    std::vector<std::pair<const ggml_tensor *, uint64_t>> owned;

    ~ggml_cuda_lookahead() {
        if (state != nullptr) {
            CUDA_CHECK(cudaFree(state));
        }
        if (fork != nullptr) {
            CUDA_CHECK(cudaEventDestroy(fork));
        }
        if (join != nullptr) {
            CUDA_CHECK(cudaEventDestroy(join));
        }
        if (stream != nullptr) {
            CUDA_CHECK(cudaStreamDestroy(stream));
        }
    }
};

void ggml_cuda_lookahead_free(ggml_cuda_lookahead * la) {
    delete la;
}

static void la_log_decline(la_decline why, int64_t rows) {
    static bool logged[LA_DECLINE_COUNT] = {};
    if (logged[why]) {
        return;
    }
    logged[why] = true;
    switch (why) {
        case LA_DECLINE_ROWS:
            GGML_LOG_INFO("[lookahead] declined a graph: widest matmul has %" PRId64 " rows, only 1..%" PRId64 " (decode, verify) qualify\n",
                    rows, LA_MAX_ROWS);
            break;
        case LA_DECLINE_PLANS:
            GGML_LOG_WARN("[lookahead] declined a graph: %zu plans are kept and every one belongs to a live graph\n", LA_MAX_PLANS);
            break;
        case LA_DECLINE_NO_WEIGHTS:
            GGML_LOG_INFO("[lookahead] declined a graph: no matmul reads a weight of at most %d MiB\n", la_cfg().span_mib);
            break;
        default:
            GGML_LOG_WARN("[lookahead] off for this device: could not set up the side stream or its state\n");
            break;
    }
}

static ggml_cuda_lookahead * la_get(ggml_backend_cuda_context & ctx) {
    if (ctx.lookahead == nullptr) {
        ggml_cuda_lookahead * la = new ggml_cuda_lookahead;
        ctx.lookahead = la;
        int khz = 0;
        bool ok = cudaStreamCreateWithFlags(&la->stream, cudaStreamNonBlocking) == cudaSuccess &&
                  cudaEventCreateWithFlags(&la->fork, cudaEventDisableTiming) == cudaSuccess &&
                  cudaEventCreateWithFlags(&la->join, cudaEventDisableTiming) == cudaSuccess &&
                  cudaMalloc((void **) &la->state, sizeof(la_state)) == cudaSuccess &&
                  // a legacy-stream memset is not ordered before the non-blocking streams that use the state
                  cudaMemsetAsync(la->state, 0, sizeof(la_state), la->stream) == cudaSuccess &&
                  cudaStreamSynchronize(la->stream) == cudaSuccess;
        if (ok && (hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, ctx.device) != hipSuccess || khz <= 0)) {
            khz = 100000;
        }
        (void) cudaGetLastError();
        la->stall_ticks = (unsigned long long) la_cfg().stall_us * (unsigned long long) khz / 1000ull;
        la->broken      = !ok;
        if (!ok) {
            la_log_decline(LA_DECLINE_SETUP, 0);
        }
    }
    return ctx.lookahead->broken ? nullptr : ctx.lookahead;
}

static bool la_is_weight(const ggml_tensor * w) {
    return w != nullptr && w->buffer != nullptr && w->data != nullptr && w->extra == nullptr &&
           ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
}

static int64_t la_rows(const ggml_cgraph * cgraph) {
    int64_t rows = 0;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * n = cgraph->nodes[i];
        if (n->op == GGML_OP_MUL_MAT && n->src[1] != nullptr) {
            rows = std::max(rows, n->src[1]->ne[1]);
        } else if (n->op == GGML_OP_MUL_MAT_ID && n->src[1] != nullptr) {
            rows = std::max(rows, n->src[1]->ne[2]);
        }
    }
    return rows;
}

// the stream offset of every matmul that reads a weight, and the pieces of the weights small enough to fetch
static uint64_t la_build(const ggml_cgraph * cgraph, std::vector<la_piece> & pieces,
        std::vector<std::pair<const ggml_tensor *, uint64_t>> & owned) {
    const uint64_t span = (uint64_t) la_cfg().span_mib << 20;
    pieces.clear();
    owned.clear();
    uint64_t v = 0;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        const ggml_tensor * w = node->src[0];
        if (node->op == GGML_OP_MUL_MAT && la_is_weight(w)) {
            const uint64_t bytes = ggml_nbytes(w);
            owned.emplace_back(node, v);
            if (bytes <= span) {
                const uintptr_t b0 = (uintptr_t) w->data;
                const uintptr_t p0 = (b0 + 15) & ~(uintptr_t) 15;
                const uintptr_t p1 = (b0 + bytes) & ~(uintptr_t) 15;
                for (uintptr_t p = p0; p < p1; p += LA_PIECE) {
                    la_piece piece = {};
                    piece.ptr    = (const char *) p;
                    piece.bytes  = (uint32_t) std::min<uintptr_t>(LA_PIECE, p1 - p);
                    piece.vstart = v + (p - b0);
                    pieces.push_back(piece);
                }
            }
            v += bytes;
        } else if (node->op == GGML_OP_MUL_MAT_ID && la_is_weight(w) && node->src[2] != nullptr) {
            // the experts are known only after the router: counted at what they read, never fetched
            const ggml_tensor * ids  = node->src[2];
            const int64_t       used = std::min(w->ne[2], ids->ne[0]*ids->ne[1]);
            owned.emplace_back(node, v);
            v += (uint64_t) used * w->nb[2];
        }
    }
    std::sort(owned.begin(), owned.end());
    return v;
}

// the offset the kernels of node i publish: the first matmul at or after it within `limit` nodes,
// which covers a fused group dispatched at its first node
static bool la_value_at(const la_plan & plan, const ggml_cgraph * cgraph, int i, int limit, uint64_t & value) {
    const int end = std::min(cgraph->n_nodes, i + limit);
    for (int k = i; k < end; ++k) {
        const ggml_tensor * n = cgraph->nodes[k];
        if (n->op != GGML_OP_MUL_MAT && n->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }
        const auto it = std::lower_bound(plan.owned.begin(), plan.owned.end(), std::make_pair(n, (uint64_t) 0));
        if (it != plan.owned.end() && it->first == n) {
            value = it->second;
            return true;
        }
    }
    return false;
}

static bool la_upload(ggml_backend_cuda_context & ctx, la_plan & plan, cudaStream_t stream) {
    const size_t bytes = plan.pieces.size() * sizeof(la_piece);
    if (plan.dev_cap < bytes) {
        const size_t old_cap = plan.dev_cap;
        if (plan.dev != nullptr) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaFree(plan.dev));
            plan.dev     = nullptr;
            plan.dev_cap = 0;
        }
        const size_t cap = std::max<size_t>(bytes, 64 << 10);
        if (cudaMalloc((void **) &plan.dev, cap) != cudaSuccess) {
            (void) cudaGetLastError();
            plan.dev = nullptr;
            return false;
        }
        ggml_cuda_runtime_alloc_log("lookahead plan", ctx.device, cap, old_cap, &ctx);
        plan.dev_cap = cap;
    }
    // a replay of this plan may still be reading the old contents: the copy is ordered after it on the stream,
    // and the sync keeps the host vector alive until the copy has read it
    CUDA_CHECK(cudaMemcpyAsync(plan.dev, plan.pieces.data(), bytes, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return true;
}

// the plan kept for `key`: a new one, or past the cap the plan of a key whose graph is gone
static la_plan * la_plan_for(ggml_backend_cuda_context & ctx, ggml_cuda_lookahead & la, uint64_t key) {
    auto it = la.plans.find(key);
    if (it != la.plans.end()) {
        return it->second.get();
    }
    if (la.plans.size() < LA_MAX_PLANS) {
        return la.plans.emplace(key, std::make_unique<la_plan>()).first->second.get();
    }
#ifdef USE_CUDA_GRAPH
    for (auto jt = la.plans.begin(); jt != la.plans.end(); ++jt) {
        if (ctx.cuda_graphs.find(jt->first) == ctx.cuda_graphs.end()) {
            std::unique_ptr<la_plan> plan = std::move(jt->second);
            la.plans.erase(jt);
            plan->uploaded = false;
            return la.plans.emplace(key, std::move(plan)).first->second.get();
        }
    }
#else
    GGML_UNUSED(ctx);
#endif
    return nullptr;
}

void ggml_cuda_lookahead_prepare(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, uint64_t key, bool will_run) {
    if (la_cfg().blocks == 0) {
        return;
    }
    ggml_cuda_lookahead * la = la_get(ctx);
    if (la == nullptr) {
        return;
    }
    la->cur = nullptr;
    if (!will_run) {
        return;
    }
    const int64_t rows = la_rows(cgraph);
    if (rows < 1 || rows > LA_MAX_ROWS) {
        la_log_decline(LA_DECLINE_ROWS, rows);
        return;
    }
    const uint64_t total = la_build(cgraph, la->pieces, la->owned);
    if (la->pieces.empty() || la->pieces.size() > UINT32_MAX) {
        la_log_decline(LA_DECLINE_NO_WEIGHTS, rows);
        return;
    }

    la_plan * slot = la_plan_for(ctx, *la, key);
    if (slot == nullptr) {
        la_log_decline(LA_DECLINE_PLANS, rows);
        return;
    }
    la_plan & plan = *slot;
    const bool same = plan.uploaded && plan.pieces.size() == la->pieces.size() &&
                      memcmp(plan.pieces.data(), la->pieces.data(), la->pieces.size() * sizeof(la_piece)) == 0;
    if (!same) {
        plan.pieces.swap(la->pieces);
        plan.uploaded = la_upload(ctx, plan, ctx.stream(ctx.device, 0));
        if (!plan.uploaded) {
            return;
        }
    }
    plan.owned.swap(la->owned);
    plan.total = total;
    la->cur    = &plan;

    static bool logged = false;
    if (!logged) {
        logged = true;
        uint64_t fetch = 0;
        for (const la_piece & p : plan.pieces) {
            fetch += p.bytes;
        }
        GGML_LOG_INFO("[lookahead] engaged: %d blocks, window %d MiB, weights up to %d MiB fetched (%.1f of %.1f MiB "
                "this graph reads, %zu pieces), widest matmul %" PRId64 " rows\n",
                la_cfg().blocks, la_cfg().window_mib, la_cfg().span_mib, fetch / 1048576.0, plan.total / 1048576.0,
                plan.pieces.size(), rows);
    }
}

static __global__ void la_reset(la_state * s, unsigned long long progress, unsigned int next) {
    s->progress = progress;
    s->next     = next;
    __hip_atomic_store(&s->active, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}

static __global__ void la_stop(la_state * s) {
    __hip_atomic_store(&s->active, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}

// the first piece that ends past stream offset p
static __device__ unsigned int la_piece_at(const la_piece * plan, unsigned int n, unsigned long long p) {
    unsigned int lo = 0, hi = n;
    while (lo < hi) {
        const unsigned int mid = (lo + hi) / 2;
        if (plan[mid].vstart + plan[mid].bytes <= p) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

// each block claims the next piece, waits until it is within `window` of the published offset, and reads it.
// A stall with no new offset ends the helper: the graph may run its branches one after the other
static __global__ void __launch_bounds__(LA_THREADS) la_helper(la_state * s, const la_piece * plan, unsigned int n,
        unsigned long long window, unsigned long long stall) {
    __shared__ unsigned int piece;
    __shared__ bool         stop;
    __shared__ bool         skip;
    uint32_t acc = 0;
    for (;;) {
        if (threadIdx.x == 0) {
            unsigned long long p = __hip_atomic_load(&s->progress, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            atomicMax(&s->next, la_piece_at(plan, n, p));
            piece = atomicAdd(&s->next, 1u);
            stop  = piece >= n;
            skip  = true;
            if (!stop) {
                const unsigned long long v0   = plan[piece].vstart;
                unsigned long long       seen = p;
                unsigned long long       t0   = wall_clock64();
                for (;;) {
                    if (__hip_atomic_load(&s->active, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) == 0) {
                        stop = true;
                        break;
                    }
                    p = __hip_atomic_load(&s->progress, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    if (v0 < p + window) {
                        break;
                    }
                    const unsigned long long now = wall_clock64();
                    if (p != seen) {
                        seen = p;
                        t0   = now;
                    } else if (now - t0 > stall) {
                        stop = true;
                        break;
                    }
                    __builtin_amdgcn_s_sleep(2);
                }
                skip = v0 + plan[piece].bytes <= p;
            }
        }
        __syncthreads();
        if (stop) {
            break;
        }
        if (!skip) {
            const uint4 *  q   = (const uint4 *) plan[piece].ptr;
            const uint32_t cnt = plan[piece].bytes / 16;
#pragma unroll 8
            for (uint32_t k = threadIdx.x; k < cnt; k += LA_THREADS) {
                const uint4 v = q[k];
                acc ^= v.x ^ v.y ^ v.z ^ v.w;
            }
        }
        __syncthreads();
    }
    // keeps the loads: the compiler cannot prove the condition false
    if (acc == 0x9e3779b9u) {
        atomicExch(&s->sink, acc);
    }
}

void ggml_cuda_lookahead_begin(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    ggml_cuda_lookahead * la = ctx.lookahead;
    if (la == nullptr || la->cur == nullptr || la->running) {
        return;
    }
    const la_plan & plan = *la->cur;
    uint64_t v = 0;
    if (!la_value_at(plan, cgraph, i, cgraph->n_nodes, v)) {
        return;
    }
    const auto first = std::partition_point(plan.pieces.begin(), plan.pieces.end(),
            [v](const la_piece & p) { return p.vstart + p.bytes <= v; });
    if (first == plan.pieces.end()) {
        return;
    }
    const unsigned int piece0 = (unsigned int) (first - plan.pieces.begin());

    cudaStream_t main_stream = ctx.stream(ctx.device, 0);
    la_reset<<<1, 1, 0, main_stream>>>(la->state, v, piece0);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(la->fork, main_stream));
    CUDA_CHECK(cudaStreamWaitEvent(la->stream, la->fork, 0));
    la_helper<<<la_cfg().blocks, LA_THREADS, 0, la->stream>>>(la->state, plan.dev, (unsigned int) plan.pieces.size(),
            (unsigned long long) la_cfg().window_mib << 20, la->stall_ticks);
    CUDA_CHECK(cudaGetLastError());
    la->running = true;
}

void ggml_cuda_lookahead_node(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    ggml_cuda_lookahead * la = ctx.lookahead;
    ctx.la_pub = {};
    if (la == nullptr || !la->running) {
        return;
    }
    uint64_t v = 0;
    if (la_value_at(*la->cur, cgraph, i, 16, v)) {
        ctx.la_pub.progress = &la->state->progress;
        ctx.la_pub.value    = v;
    }
}

void ggml_cuda_lookahead_end(ggml_backend_cuda_context & ctx) {
    ggml_cuda_lookahead * la = ctx.lookahead;
    ctx.la_pub = {};
    if (la == nullptr || !la->running) {
        return;
    }
    cudaStream_t main_stream = ctx.stream(ctx.device, 0);
    la_stop<<<1, 1, 0, main_stream>>>(la->state);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(la->join, la->stream));
    CUDA_CHECK(cudaStreamWaitEvent(main_stream, la->join, 0));
    la->running = false;
}

#endif // defined(GGML_USE_HIP)

// [l2-warm] after Strata 55d5a623f, 89cc90fde, 52e8c1d3b (k_l2_prefetch, MIT): the read kernel, 0.22 blocks per SM
// as the default and the trigger after the previous large matmul. Strata names its layers' matrices; here the plan
// is the graph's own order of large dense weights.

#include "l2-warm.cuh"
#include "common-context.cuh"

#include <algorithm>
#include <cstdlib>
#include <vector>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

namespace {

constexpr int     L2W_THREADS  = 256;
constexpr int64_t L2W_MAX_ROWS = 16;

struct l2w_config {
    int    blocks  = 0;  // 0 = off, -1 = 0.22 per SM
    size_t min_b   = 4ull << 20;
    bool   any_arch = false;
};

// GGML_CUDA_L2_WARM=<blocks>[,<smallest weight MiB>]; GGML_CUDA_L2_WARM_ANY=1 also runs off sm_120
const l2w_config & l2w_cfg() {
    static const l2w_config cfg = [] {
        l2w_config c;
        const char * e = getenv("GGML_CUDA_L2_WARM");
        if (e == nullptr || atoi(e) <= 0) {
            return c;
        }
        int blocks = 0, min_mib = 4;
        sscanf(e, "%d,%d", &blocks, &min_mib);
        c.blocks   = blocks == 1 ? -1 : std::clamp(blocks, 2, 1024);
        c.min_b    = (size_t) std::clamp(min_mib, 1, 4096) << 20;
        const char * a = getenv("GGML_CUDA_L2_WARM_ANY");
        c.any_arch = a != nullptr && atoi(a) != 0;
        return c;
    }();
    return cfg;
}

struct l2w_trigger {
    int          at;    // fire before this node
    const void * ptr;
    size_t       bytes;
};

} // namespace

struct ggml_cuda_l2warm {
    cudaStream_t stream = nullptr;
    cudaEvent_t  fork   = nullptr;
    cudaEvent_t  join   = nullptr;
    unsigned *   sink   = nullptr;
    int          blocks = 0;
    size_t       max_b  = 0;     // three quarters of L2
    bool         broken = false;
    bool         forked = false; // reads were started since the last join

    const ggml_cgraph *      graph = nullptr;
    std::vector<l2w_trigger> plan;
    size_t                   next = 0;

    ~ggml_cuda_l2warm() {
        if (sink != nullptr) {
            CUDA_CHECK(cudaFree(sink));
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

void ggml_cuda_l2warm_free(ggml_cuda_l2warm * w) {
    delete w;
}

static ggml_cuda_l2warm * l2w_get(ggml_backend_cuda_context & ctx) {
    if (l2w_cfg().blocks == 0) {
        return nullptr;
    }
    if (ctx.l2warm == nullptr) {
        auto * w = new ggml_cuda_l2warm;
        ctx.l2warm = w;
        const auto & dev = ggml_cuda_info().devices[ctx.device];
        const bool arch_ok = GGML_CUDA_CC_IS_NVIDIA(dev.cc) && dev.cc >= GGML_CUDA_CC_BLACKWELL && dev.cc < GGML_CUDA_CC_RUBIN;
        int l2 = 0;
        ggml_cuda_set_device(ctx.device);
        const bool ok = (arch_ok || l2w_cfg().any_arch) &&
                cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, ctx.device) == cudaSuccess && l2 > 0 &&
                cudaStreamCreateWithFlags(&w->stream, cudaStreamNonBlocking) == cudaSuccess &&
                cudaEventCreateWithFlags(&w->fork, cudaEventDisableTiming) == cudaSuccess &&
                cudaEventCreateWithFlags(&w->join, cudaEventDisableTiming) == cudaSuccess &&
                cudaMalloc((void **) &w->sink, sizeof(unsigned)) == cudaSuccess;
        (void) cudaGetLastError();
        w->broken = !ok;
        w->max_b  = (size_t) l2 / 4 * 3;
        w->blocks = l2w_cfg().blocks > 0 ? l2w_cfg().blocks : std::max(8, dev.nsm * 11 / 50);
        if (ok) {
            GGML_LOG_INFO("[l2-warm] device %d: %d blocks, weights of %zu to %zu MiB warmed into %d MiB of L2\n", ctx.device,
                    w->blocks, l2w_cfg().min_b >> 20, w->max_b >> 20, l2 >> 20);
        } else {
            GGML_LOG_INFO("[l2-warm] device %d: off (cc %d is not sm_120, or the side stream could not be set up)\n",
                    ctx.device, dev.cc);
        }
    }
    return ctx.l2warm->broken ? nullptr : ctx.l2warm;
}

// a dense weight of this device read by a matmul, large enough to start cold and small enough to stay in L2
static bool l2w_weight(const ggml_backend_cuda_context & ctx, const ggml_tensor * w, size_t min_b, size_t max_b) {
    if (w == nullptr || w->buffer == nullptr || w->data == nullptr || w->extra != nullptr ||
            ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
            !ggml_cuda_tensor_on_device(w, ctx.device)) {
        return false;
    }
    const size_t b = ggml_nbytes(w);
    return b >= min_b && b <= max_b;
}

static void l2w_build(ggml_backend_cuda_context & ctx, ggml_cuda_l2warm & w, const ggml_cgraph * cgraph) {
    w.plan.clear();
    w.next  = 0;
    w.graph = cgraph;

    // decode and verify only: a prompt's matmuls are compute bound and the reads would take their bandwidth
    int64_t rows = 0;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * n = cgraph->nodes[i];
        if (n->op == GGML_OP_MUL_MAT && n->src[1] != nullptr) {
            rows = std::max(rows, n->src[1]->ne[1]);
        } else if (n->op == GGML_OP_MUL_MAT_ID && n->src[1] != nullptr) {
            rows = std::max(rows, n->src[1]->ne[2]);
        }
    }
    if (rows < 1 || rows > L2W_MAX_ROWS) {
        return;
    }
    // each weight is read right after the large matmul before it is dispatched, the first at the start
    int prev = 0;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * n = cgraph->nodes[i];
        if ((n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || n->op != GGML_OP_MUL_MAT ||
                !l2w_weight(ctx, n->src[0], l2w_cfg().min_b, w.max_b)) {
            continue;
        }
        w.plan.push_back({ prev, n->src[0]->data, ggml_nbytes(n->src[0]) });
        prev = i + 1;
    }
}

static __global__ void __launch_bounds__(L2W_THREADS) l2w_read(const uint4 * __restrict__ p, size_t n16, unsigned * __restrict__ sink) {
    uint32_t acc = 0;
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    for (; i + 3 * stride < n16; i += 4 * stride) {
        const uint4 a = p[i], b = p[i + stride], c = p[i + 2 * stride], d = p[i + 3 * stride];
        acc ^= a.x ^ a.y ^ a.z ^ a.w ^ b.x ^ b.y ^ b.z ^ b.w ^ c.x ^ c.y ^ c.z ^ c.w ^ d.x ^ d.y ^ d.z ^ d.w;
    }
    for (; i < n16; i += stride) {
        const uint4 a = p[i];
        acc ^= a.x ^ a.y ^ a.z ^ a.w;
    }
    // keeps the loads: the compiler cannot prove the condition false
    if (acc == 0x9e3779b9u) {
        *sink = acc;
    }
}

void ggml_cuda_l2warm_begin(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    ggml_cuda_l2warm * w = l2w_get(ctx);
    if (w == nullptr) {
        return;
    }
    if (i == 0 || w->graph != cgraph) {
        l2w_build(ctx, *w, cgraph);
    }
}

void ggml_cuda_l2warm_node(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    ggml_cuda_l2warm * w = ctx.l2warm;
    if (w == nullptr || w->broken || w->graph != cgraph || w->next >= w->plan.size() || w->plan[w->next].at > i ||
            ctx.curr_stream_no != 0) {
        return;
    }
    cudaStream_t main_stream = ctx.stream(ctx.device, 0);
    CUDA_CHECK(cudaEventRecord(w->fork, main_stream));
    CUDA_CHECK(cudaStreamWaitEvent(w->stream, w->fork, 0));
    // the reads queue on the side stream, so a later one never overtakes an earlier one
    for (; w->next < w->plan.size() && w->plan[w->next].at <= i; ++w->next) {
        const l2w_trigger & t = w->plan[w->next];
        const uintptr_t p0 = ((uintptr_t) t.ptr + 15) & ~(uintptr_t) 15;
        const uintptr_t p1 = ((uintptr_t) t.ptr + t.bytes) & ~(uintptr_t) 15;
        if (p1 > p0) {
            l2w_read<<<w->blocks, L2W_THREADS, 0, w->stream>>>((const uint4 *) p0, (p1 - p0) / 16, w->sink);
            CUDA_CHECK(cudaGetLastError());
        }
    }
    w->forked = true;
}

void ggml_cuda_l2warm_end(ggml_backend_cuda_context & ctx) {
    ggml_cuda_l2warm * w = ctx.l2warm;
    if (w == nullptr || !w->forked) {
        return;
    }
    cudaStream_t main_stream = ctx.stream(ctx.device, 0);
    CUDA_CHECK(cudaEventRecord(w->join, w->stream));
    CUDA_CHECK(cudaStreamWaitEvent(main_stream, w->join, 0));
    w->forked = false;
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

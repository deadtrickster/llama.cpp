#include "ctx-state.cuh"

#include <atomic>
#include <cstdio>
#include <map>
#include <mutex>
#include <utility>
#include <vector>

namespace {

using key_t = std::pair<const void *, const void *>;

struct scratch_entry {
    void *              buf = nullptr;
    size_t              cap = 0;
    std::vector<void *> old; // kept mapped for captured graphs, freed with the context
};

std::mutex & state_mutex() {
    static std::mutex m;
    return m;
}

// never destroyed: backends free their contexts at exit in no particular order
std::map<key_t, void *> & states() {
    static auto * m = new std::map<key_t, void *>();
    return *m;
}

std::map<key_t, scratch_entry> & scratches() {
    static auto * m = new std::map<key_t, scratch_entry>();
    return *m;
}

// the device bytes the runtime-alloc sites hold, net of what they freed
std::atomic<int64_t> g_runtime_bytes { 0 };

} // namespace

// read by the server's [mem] line: the device bytes the runtime-alloc sites hold right now
extern "C" int64_t ggml_cuda_runtime_bytes() {
    return g_runtime_bytes.load(std::memory_order_relaxed);
}

void ggml_cuda_runtime_alloc_log(const char * site, int device, size_t bytes, size_t freed, const ggml_backend_cuda_context * ctx) {
    const int64_t total = g_runtime_bytes.fetch_add(int64_t(bytes) - int64_t(freed), std::memory_order_relaxed) + int64_t(bytes) - int64_t(freed);
    char what[192] = "";
    if (ctx != nullptr && ctx->op_node != nullptr) {
        const ggml_tensor * n = ctx->op_node;
        snprintf(what, sizeof what, " for %s %s [%lld,%lld,%lld]", ggml_op_name(n->op), n->name,
                 (long long) n->ne[0], (long long) n->ne[1], (long long) n->ne[2]);
    }
    GGML_LOG_WARN(GGML_CUDA_NAME " runtime[%d]: %s new %.2f MiB, freed %.2f MiB, total %.1f MiB%s\n", device, site,
                  bytes / 1024.0 / 1024.0, freed / 1024.0 / 1024.0, total / 1024.0 / 1024.0, what);
}

void * ggml_cuda_ctx_state_raw(const ggml_backend_cuda_context & ctx, const void * tag, size_t size) {
    std::lock_guard<std::mutex> lock(state_mutex());
    void *& p = states()[{ &ctx, tag }];
    if (p == nullptr) {
        p = ::operator new(size);
        memset(p, 0, size);
    }
    return p;
}

void * ggml_cuda_ctx_scratch(ggml_backend_cuda_context & ctx, const char * name, const void * tag, size_t need, bool keep_old, bool zero) {
    std::lock_guard<std::mutex> lock(state_mutex());
    scratch_entry & e = scratches()[{ &ctx, tag }];
    if (e.cap < need) {
        size_t freed = 0;
        if (e.buf != nullptr) {
            if (keep_old) {
                e.old.push_back(e.buf);
            } else {
                CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
                CUDA_CHECK(cudaFree(e.buf));
                freed = e.cap;
            }
        }
        ggml_cuda_set_device(ctx.device);
        CUDA_CHECK(cudaMalloc(&e.buf, need));
        if (zero) {
            CUDA_CHECK(cudaMemset(e.buf, 0, need));
        }
        char site[96];
        snprintf(site, sizeof site, "scratch %s%s", name, keep_old ? " (old kept)" : "");
        ggml_cuda_runtime_alloc_log(site, ctx.device, need, freed, &ctx);
        e.cap = need;
    }
    return e.buf;
}

void ggml_cuda_ctx_state_drop(const ggml_backend_cuda_context & ctx) {
    std::lock_guard<std::mutex> lock(state_mutex());
    const void * owner = &ctx;
    auto & st = states();
    for (auto it = st.lower_bound({ owner, nullptr }); it != st.end() && it->first.first == owner;) {
        ::operator delete(it->second);
        it = st.erase(it);
    }
    auto & sc = scratches();
    for (auto it = sc.lower_bound({ owner, nullptr }); it != sc.end() && it->first.first == owner;) {
        CUDA_CHECK(cudaFree(it->second.buf));
        for (void * p : it->second.old) {
            CUDA_CHECK(cudaFree(p));
        }
        it = sc.erase(it);
    }
}

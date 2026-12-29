#include "ctx-state.cuh"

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

} // namespace

void * ggml_cuda_ctx_state_raw(const ggml_backend_cuda_context & ctx, const void * tag, size_t size) {
    std::lock_guard<std::mutex> lock(state_mutex());
    void *& p = states()[{ &ctx, tag }];
    if (p == nullptr) {
        p = ::operator new(size);
        memset(p, 0, size);
    }
    return p;
}

void * ggml_cuda_ctx_scratch(ggml_backend_cuda_context & ctx, const void * tag, size_t need, bool keep_old, bool zero) {
    std::lock_guard<std::mutex> lock(state_mutex());
    scratch_entry & e = scratches()[{ &ctx, tag }];
    if (e.cap < need) {
        if (e.buf != nullptr) {
            if (keep_old) {
                e.old.push_back(e.buf);
            } else {
                CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
                CUDA_CHECK(cudaFree(e.buf));
            }
        }
        ggml_cuda_set_device(ctx.device);
        CUDA_CHECK(cudaMalloc(&e.buf, need));
        if (zero) {
            CUDA_CHECK(cudaMemset(e.buf, 0, need));
        }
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

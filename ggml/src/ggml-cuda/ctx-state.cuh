#pragma once
#include "common-context.cuh"
#include <cstddef>
#include <new>
#include <type_traits>

// What a fused op leaves for a later op of the same graph, and the scratch it writes, kept per backend context.
// A per-device static is shared by the target and an MTP draft context, whose graphs run on their own streams of
// one device at the same time.
void * ggml_cuda_ctx_state_raw(const ggml_backend_cuda_context & ctx, const void * tag, size_t size);
template <typename T>
T & ggml_cuda_ctx_state(const ggml_backend_cuda_context & ctx, const void * tag) {
    static_assert(std::is_trivially_destructible<T>::value, "freed without running a destructor");
    void * p = ggml_cuda_ctx_state_raw(ctx, tag, sizeof(T));
    return *static_cast<T *>(p);
}
// Growing syncs ctx's stream before the old buffer is freed. keep_old leaves it mapped for captured graphs.
// zero clears new memory. name is what the runtime-alloc line calls it.
void * ggml_cuda_ctx_scratch(ggml_backend_cuda_context & ctx, const char * name, const void * tag, size_t need, bool keep_old = false,
                             bool zero = false);
// Frees everything ctx owns here. Called by the context destructor.
void ggml_cuda_ctx_state_drop(const ggml_backend_cuda_context & ctx);

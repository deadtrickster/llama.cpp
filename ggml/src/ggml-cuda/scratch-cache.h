#pragma once

// [scratch] One device scratch buffer per (backend context, tag), sized to the largest need seen and freed with
// the context. A captured graph embeds the scratch pointer its kernels ran with (graph-cache.h [graph-exec]), so
// growing drops the context's captured graphs and frees the replaced buffer instead of keeping every old buffer
// mapped until the context is destroyed. Plain C++ so the CPU tests can include it; ctx-state.cu supplies the
// device calls.

#include <cstddef>

struct ggml_scratch_slot {
    void * buf = nullptr;
    size_t cap = 0;
};

// Runtime: sync_stream(), drop_graphs(), free_buf(void *), alloc_buf(size_t) -> void *, zero_buf(void *, size_t),
// grew(bytes, freed). The replaced buffer is synced, its graphs dropped and the buffer freed before the new one
// is allocated, so the peak is the one new buffer and no exec is left naming a freed pointer.
template <typename Runtime>
void * ggml_scratch_ensure(ggml_scratch_slot & s, size_t need, bool zero, Runtime & rt) {
    if (s.cap >= need) {
        return s.buf;
    }
    size_t freed = 0;
    if (s.buf != nullptr) {
        rt.sync_stream();
        rt.drop_graphs();
        rt.free_buf(s.buf);
        freed = s.cap;
    }
    s.buf = rt.alloc_buf(need);
    if (zero) {
        rt.zero_buf(s.buf, need);
    }
    s.cap = need;
    rt.grew(need, freed);
    return s.buf;
}

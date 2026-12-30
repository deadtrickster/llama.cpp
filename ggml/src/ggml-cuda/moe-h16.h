#pragma once

// [moe-h16] The f16 GLU rows of the last gate/up on one stream, kept until that stream's down reads them. One
// registry per backend context: a second context (an MTP draft, another thread) has its own streams and must not
// overwrite rows a queued down has yet to read, and the buffers go when the context is destroyed. Plain C++ so the
// CPU tests can include it; moe-f16.cu supplies the device calls.

#include <cstddef>
#include <cstdint>

struct ggml_tensor;

struct ggml_moe_h16_stash {
    const void *        stream = nullptr; // the stream the rows were written on
    void *              buf    = nullptr; // device buffer of cap bytes, owned by the registry
    size_t              cap    = 0;
    const ggml_tensor * glu    = nullptr;
    const void *        key    = nullptr;
    int64_t             rows   = 0;
    int64_t             m      = 0;
};

struct ggml_moe_h16_registry {
    static constexpr int MAX_SLOTS = 64; // a context has at most GGML_CUDA_MAX_STREAMS streams
    int                  n = 0;
    ggml_moe_h16_stash   st[MAX_SLOTS];
};

// the slot of stream, created if missing; -1 when full or not found
inline int ggml_moe_h16_find(ggml_moe_h16_registry & r, const void * stream, bool create) {
    for (int i = 0; i < r.n; ++i) {
        if (r.st[i].stream == stream) {
            return i;
        }
    }
    if (!create || r.n >= ggml_moe_h16_registry::MAX_SLOTS) {
        return -1;
    }
    r.st[r.n].stream = stream;
    return r.n++;
}

// grows the stash to need bytes. The old buffer is synced on its stream and freed before the new one is allocated:
// the route runs outside graph capture (moe-f16.cu), so no captured graph names the old pointer.
// Runtime: sync_stream(), free_buf(void *), alloc_buf(size_t) -> void *, grew(bytes, freed).
template <typename Runtime>
void * ggml_moe_h16_ensure(ggml_moe_h16_stash & st, size_t need, Runtime & rt) {
    if (st.cap >= need) {
        return st.buf;
    }
    size_t freed = 0;
    if (st.buf != nullptr) {
        rt.sync_stream();
        rt.free_buf(st.buf);
        freed = st.cap;
    }
    st.buf = rt.alloc_buf(need);
    st.cap = need;
    rt.grew(need, freed);
    return st.buf;
}

// frees every buffer of a context's registry, run by the context destructor. Runtime: free_buf(void *).
template <typename Runtime>
void ggml_moe_h16_release(ggml_moe_h16_registry & r, Runtime & rt) {
    for (int i = 0; i < r.n; ++i) {
        if (r.st[i].buf != nullptr) {
            rt.free_buf(r.st[i].buf);
        }
        r.st[i] = ggml_moe_h16_stash();
    }
    r.n = 0;
}

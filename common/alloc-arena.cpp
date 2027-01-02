#include "alloc-arena.h"

#include <atomic>
#include <cstdlib>

namespace common_arena {

namespace {

// LLAMA_RENDER_ARENA_MIB: the render arena's bytes per thread (default 16, 0 = no arena)
size_t arena_cap_bytes() {
    static const size_t cap = [] {
        const char * e = std::getenv("LLAMA_RENDER_ARENA_MIB");
        const long mib = e != nullptr ? std::atol(e) : 16;
        return (size_t) (mib > 0 ? mib : 0) << 20;
    }();
    return cap;
}

struct arena_tls {
    char * base = nullptr;
    size_t cap  = 0;
    size_t off  = 0;
    bool   active = false;

    ~arena_tls() {
        std::free(base);
        base = nullptr;
        cap  = 0;
        off  = 0;
    }
};

thread_local arena_tls g_arena;

std::atomic<uint64_t> g_overflow_allocs{ 0 };
std::atomic<uint64_t> g_overflow_bytes{ 0 };
std::atomic<uint64_t> g_renders{ 0 };
std::atomic<size_t>   g_cap_max{ 0 };
std::atomic<size_t>   g_used_peak{ 0 };

bool alloc_buffer(arena_tls & a) {
    const size_t cap = arena_cap_bytes();
    if (cap == 0) {
        return false;
    }
    if (a.base != nullptr && a.cap >= cap) {
        return true;
    }
    void * p = nullptr;
    if (posix_memalign(&p, 64, cap) != 0) {
        return false;
    }
    std::free(a.base);
    a.base = (char *) p;
    a.cap  = cap;
    size_t cur = g_cap_max.load(std::memory_order_relaxed);
    while (cur < cap && !g_cap_max.compare_exchange_weak(cur, cap, std::memory_order_relaxed)) {
    }
    return true;
}

} // namespace

bool active() {
    return g_arena.active;
}

void set_active(bool on) {
    g_arena.active = on;
}

bool enter() {
    if (g_arena.active) {
        return false; // nested: the outer render owns the scope and its reset
    }
    if (!alloc_buffer(g_arena)) {
        return false; // disabled or out of memory: plain heap
    }
    g_arena.off    = 0;
    g_arena.active = true;
    g_renders.fetch_add(1, std::memory_order_relaxed);
    return true;
}

void leave() {
    const size_t off = g_arena.off;
    g_arena.active = false;
    g_arena.off    = 0;
    if (off > g_used_peak.load(std::memory_order_relaxed)) {
        g_used_peak.store(off, std::memory_order_relaxed);
    }
}

void * try_alloc(size_t n, size_t align) {
    if (!g_arena.active) {
        return nullptr;
    }
    const size_t need = n ? n : 1;
    const size_t a    = align > 0 ? align : 1;
    const uintptr_t base = (uintptr_t) g_arena.base;
    const uintptr_t at   = (base + g_arena.off + a - 1) / a * a;
    const size_t off = (size_t) (at - base);
    if (off > g_arena.cap || need > g_arena.cap - off) {
        g_overflow_allocs.fetch_add(1, std::memory_order_relaxed);
        g_overflow_bytes.fetch_add(need, std::memory_order_relaxed);
        return nullptr;
    }
    g_arena.off = off + need;
    return (void *) at;
}

bool owns(const void * p) {
    if (p == nullptr || g_arena.base == nullptr) {
        return false;
    }
    const uintptr_t a = (uintptr_t) p;
    const uintptr_t b = (uintptr_t) g_arena.base;
    return a >= b && a < b + g_arena.cap;
}

uint64_t overflow_allocs() {
    return g_overflow_allocs.load(std::memory_order_relaxed);
}

uint64_t overflow_bytes() {
    return g_overflow_bytes.load(std::memory_order_relaxed);
}

uint64_t renders() {
    return g_renders.load(std::memory_order_relaxed);
}

size_t capacity() {
    return g_cap_max.load(std::memory_order_relaxed);
}

size_t used() {
    return g_used_peak.load(std::memory_order_relaxed);
}

} // namespace common_arena

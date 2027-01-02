// The render arena's operator new. It lives in the server library because the first definition of operator
// new in the global scope wins, and that has to be a library loaded before libstdc++ (the server executable
// needs libllama-server-impl first). While a render holds its arena, an allocation bumps through the
// thread's buffer and its delete is a no-op; the arena is reset after the render.
#include "alloc-arena.h"

#include <cstdlib>
#include <new>

namespace {

void * heap_alloc(size_t n) {
    for (;;) {
        void * p = std::malloc(n ? n : 1);
        if (p != nullptr) {
            return p;
        }
        const std::new_handler h = std::get_new_handler();
        if (h == nullptr) {
            throw std::bad_alloc();
        }
        h();
    }
}

void * aligned_heap_alloc(size_t n, size_t align) {
    const size_t a = align < sizeof(void *) ? sizeof(void *) : align;
    for (;;) {
        void * p = nullptr;
        if (posix_memalign(&p, a, n ? n : 1) == 0) {
            return p;
        }
        const std::new_handler h = std::get_new_handler();
        if (h == nullptr) {
            throw std::bad_alloc();
        }
        h();
    }
}

} // namespace

void * operator new(std::size_t n) {
    if (void * p = common_arena::try_alloc(n, alignof(std::max_align_t))) {
        return p;
    }
    return heap_alloc(n);
}

void * operator new[](std::size_t n) {
    return ::operator new(n);
}

void * operator new(std::size_t n, const std::nothrow_t &) noexcept {
    if (void * p = common_arena::try_alloc(n, alignof(std::max_align_t))) {
        return p;
    }
    return std::malloc(n ? n : 1);
}

void * operator new[](std::size_t n, const std::nothrow_t & t) noexcept {
    return ::operator new(n, t);
}

void * operator new(std::size_t n, std::align_val_t al) {
    if (void * p = common_arena::try_alloc(n, (size_t) al)) {
        return p;
    }
    return aligned_heap_alloc(n, (size_t) al);
}

void * operator new[](std::size_t n, std::align_val_t al) {
    return ::operator new(n, al);
}

void * operator new(std::size_t n, std::align_val_t al, const std::nothrow_t &) noexcept {
    if (void * p = common_arena::try_alloc(n, (size_t) al)) {
        return p;
    }
    const size_t a = (size_t) al < sizeof(void *) ? sizeof(void *) : (size_t) al;
    void * p = nullptr;
    return posix_memalign(&p, a, n ? n : 1) == 0 ? p : nullptr;
}

void * operator new[](std::size_t n, std::align_val_t al, const std::nothrow_t & t) noexcept {
    return ::operator new(n, al, t);
}

void operator delete(void * p) noexcept {
    if (!common_arena::owns(p)) {
        std::free(p);
    }
}

void operator delete[](void * p) noexcept {
    ::operator delete(p);
}

void operator delete(void * p, std::size_t) noexcept {
    ::operator delete(p);
}

void operator delete[](void * p, std::size_t) noexcept {
    ::operator delete(p);
}

void operator delete(void * p, std::align_val_t) noexcept {
    ::operator delete(p);
}

void operator delete[](void * p, std::align_val_t) noexcept {
    ::operator delete(p);
}

void operator delete(void * p, std::size_t, std::align_val_t) noexcept {
    ::operator delete(p);
}

void operator delete[](void * p, std::size_t, std::align_val_t) noexcept {
    ::operator delete(p);
}

#include "llama-recycle.h"

#include <mutex>
#include <new>

namespace {

constexpr size_t k_align   = 16;
constexpr size_t k_max     = 4096;
constexpr size_t k_classes = k_max / k_align;

struct node {
    node * next;
};

struct pool {
    std::mutex mtx;
    node *     head[k_classes] = {};
};

pool & get_pool() {
    // leaked on purpose: contexts can be freed after static destruction began
    static pool * p = new pool();
    return *p;
}

size_t class_of(size_t size) {
    return (size + k_align - 1) / k_align - 1;
}

} // namespace

void * llama_recycle_alloc(size_t size) {
    if (size == 0 || size > k_max) {
        return ::operator new(size);
    }
    const size_t c = class_of(size);
    pool & p = get_pool();
    {
        std::lock_guard<std::mutex> lk(p.mtx);
        if (node * n = p.head[c]) {
            p.head[c] = n->next;
            return n;
        }
    }
    return ::operator new((c + 1) * k_align);
}

void llama_recycle_free(void * ptr, size_t size) {
    if (ptr == nullptr) {
        return;
    }
    if (size == 0 || size > k_max) {
        ::operator delete(ptr);
        return;
    }
    const size_t c = class_of(size);
    pool & p = get_pool();
    std::lock_guard<std::mutex> lk(p.mtx);
    node * n  = static_cast<node *>(ptr);
    n->next   = p.head[c];
    p.head[c] = n;
}

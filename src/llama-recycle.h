#pragma once

#include <cstddef>

// size-class free lists for small objects made and dropped on every decode (memory contexts): a freed block goes
// back to its class and the next request of that class takes it, so once warm these reach the heap no more.
// Blocks are never returned; the total is bounded by the most blocks of a class alive at once
void * llama_recycle_alloc(size_t size);
void   llama_recycle_free(void * ptr, size_t size);

// an STL allocator on the same free lists, for the small vectors a decode builds and drops (slot infos, ubatch
// lists); arrays over the largest class go to the heap as usual
template <typename T>
struct llama_recycle_allocator {
    using value_type = T;

    llama_recycle_allocator() noexcept = default;
    template <typename U> llama_recycle_allocator(const llama_recycle_allocator<U> &) noexcept {}

    T * allocate(size_t n) { return static_cast<T *>(llama_recycle_alloc(n * sizeof(T))); }
    void deallocate(T * p, size_t n) noexcept { llama_recycle_free(p, n * sizeof(T)); }

    template <typename U> bool operator==(const llama_recycle_allocator<U> &) const noexcept { return true; }
    template <typename U> bool operator!=(const llama_recycle_allocator<U> &) const noexcept { return false; }
};

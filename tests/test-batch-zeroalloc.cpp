// steady-state batch building must not allocate: llama_batch_ext entries carry their sequences in a fixed set

#if defined(NDEBUG)
#    undef NDEBUG
#endif

#include "llama.h"

#include "../src/llama-batch.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <vector>

static long g_n_alloc  = 0;
static bool g_counting = false;

static void * counted_alloc(size_t n) {
    if (g_counting) {
        ++g_n_alloc;
    }
    void * p = std::malloc(n ? n : 1);
    if (!p) {
        throw std::bad_alloc();
    }
    return p;
}

void * operator new(size_t n) { return counted_alloc(n); }
void * operator new[](size_t n) { return counted_alloc(n); }
void * operator new(size_t n, const std::nothrow_t &) noexcept { try { return counted_alloc(n); } catch (...) { return nullptr; } }
void * operator new[](size_t n, const std::nothrow_t &) noexcept { try { return counted_alloc(n); } catch (...) { return nullptr; } }
void operator delete(void * p) noexcept { std::free(p); }
void operator delete[](void * p) noexcept { std::free(p); }
void operator delete(void * p, size_t) noexcept { std::free(p); }
void operator delete[](void * p, size_t) noexcept { std::free(p); }

static void test_seq_id_set() {
    llama_seq_id_set a;
    a.insert(5);
    a.insert(1);
    a.insert(5);
    a.insert(255);
    assert(a.size() == 3);
    std::vector<llama_seq_id> got;
    for (const llama_seq_id s : a) {
        got.push_back(s);
    }
    assert((got == std::vector<llama_seq_id>{ 1, 5, 255 }));

    llama_seq_id_set bad = { 3, -1 };
    assert(bad.size() == 2 && bad.count(-1) == 1 && bad.count(3) == 1 && bad.count(4) == 0);
    got.clear();
    for (const llama_seq_id s : bad) {
        got.push_back(s);
    }
    assert((got == std::vector<llama_seq_id>{ 3, -1 }));
    assert(bad != a);
    assert((llama_seq_id_set{ 1, 5, 255 }) == a);
    printf("seq id set: ok\n");
}

// filling a batch entry by entry, as common_batch::get_sub_batch does every step
static void test_build_steady_state() {
    llama_batch_ext b(/*n_tokens_max*/ 2048, /*n_embd*/ 8, 8, /*n_seq_max*/ 8, nullptr, /*n_vocab*/ 100, /*n_pos_per_embd*/ 1);

    const auto fill = [&](int it) {
        b.clear();
        for (int i = 0; i < 2048; ++i) {
            const llama_seq_id s   = i % 4;
            const llama_pos    p   = it + i / 4;
            const int32_t      idx = b.add_token(s);
            assert(idx == i);
            assert(b.set_token_id(idx, i % 100));
            assert(b.set_token_pos(idx, &p));
            if (i % 64 == 0) {
                assert(b.add_seq(idx, 4 + s));
            }
        }
    };

    fill(0);
    g_n_alloc  = 0;
    g_counting = true;
    for (int it = 1; it <= 200; ++it) {
        fill(it);
    }
    g_counting = false;

    printf("%-28s allocations over 200 batches of 2048: %ld\n", "batch build steady state", g_n_alloc);
    assert(g_n_alloc == 0);
}

int main() {
    test_seq_id_set();
    test_build_steady_state();
    return 0;
}

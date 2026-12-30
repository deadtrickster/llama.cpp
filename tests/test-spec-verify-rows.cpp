// The target's hidden rows a draft speculator keeps for accept(): one per row of the last target batch, which for a
// 2048-row prefill is 2048 x n_embd floats a sequence, mapped for the life of the server, though accept() reads
// row min(n_accepted, n_rows - 1) and n_accepted never passes n_max. common_spec_verify_rows holds n_max + 1 rows
// sized at init (common/spec-verify-rows.h).
//
// usage: test-spec-verify-rows

#if defined(NDEBUG)
#    undef NDEBUG
#endif

#include "spec-verify-rows.h"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <vector>

static long g_n_alloc = 0;

static void * counted_alloc(size_t n) {
    ++g_n_alloc;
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

static void test_fixed_rows() {
    const int32_t n_max  = 4;    // --spec-draft-n-max
    const int32_t n_embd = 5120; // a nextn head of the production width

    common_spec_verify_rows v;
    v.init(n_max, n_embd);

    // the bytes the store holds, against what one row per batch row costs after a 2048-row prefill
    const size_t store_bytes = v.data.size() * sizeof(float);
    std::vector<float> base_pattern;
    base_pattern.resize((size_t) 2048 * n_embd); // what the resize-to-the-batch path kept
    const size_t base_bytes = base_pattern.size() * sizeof(float);
    printf("verify rows: %d a sequence (%.0f KiB), the batch-sized vector: %d (%.0f KiB)\n",
            v.cap, store_bytes / 1024.0, (int) base_pattern.size() / n_embd, base_bytes / 1024.0);
    assert(v.cap == n_max + 1);
    assert((int) v.data.size() == (n_max + 1) * n_embd);
    assert(store_bytes * 100 <= base_bytes);

    // a 2048-row prefill: five rows are stashed, accept() still finds the row for any n_accepted it can pass
    g_n_alloc = 0;
    v.batch(2048);
    assert(g_n_alloc == 0); // no allocation since init
    assert(v.keep() == n_max + 1);
    for (int32_t i = 0; i < v.keep(); ++i) {
        for (int32_t k = 0; k < n_embd; ++k) {
            v.row(i)[k] = (float) (i * n_embd + k);
        }
    }
    for (int32_t n_accepted = 0; n_accepted <= n_max; ++n_accepted) {
        const int32_t i_h = std::min(n_accepted, v.n_rows - 1);
        const int32_t i_row = v.index(i_h);
        assert(i_row == n_accepted);
        assert(v.row(i_row)[0] == (float) (i_row * n_embd));
        assert(v.row(i_row)[n_embd - 1] == (float) (i_row * n_embd + n_embd - 1));
    }

    // a batch past the cap: the read stays inside the store, and the store did not grow
    const size_t bytes_after_prefill = v.data.size() * sizeof(float);
    v.batch(4096);
    assert(v.keep() == n_max + 1);
    assert(v.index(n_max + 7) == n_max);
    assert(v.data.size() * sizeof(float) == bytes_after_prefill);

    // a verify batch: the rows of that batch, and no more
    v.batch(3);
    assert(v.keep() == 3);
    assert(v.index(2) == 2);
    assert(v.index(9) == n_max);
    assert(g_n_alloc == 0);

    // the wide store one prefill used to leave behind is released with the object
    base_pattern.clear();
    base_pattern.shrink_to_fit();
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    test_fixed_rows();
    printf("spec verify rows bounded\n");
    return 0;
}

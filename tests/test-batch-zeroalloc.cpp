// steady-state batch building and splitting must not allocate: llama_batch_ext entries carry their sequences in a
// fixed set, and llama_batch_allocr reuses its bookkeeping and the ubatch data across batches.
// Also a differential check of the sequence position validation against the std::set rule it replaced.

#if defined(NDEBUG)
#    undef NDEBUG
#endif

#include "llama.h"

#include "../src/llama-batch.h"
#include "../src/llama-memory.h"
#include "../src/llama-vocab.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <new>
#include <random>
#include <set>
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

// per-sequence position ranges, the only thing the allocator asks the memory for
struct range_memory : public llama_memory_i {
    llama_pos lo[LLAMA_MAX_SEQ];
    llama_pos hi[LLAMA_MAX_SEQ];

    range_memory() {
        for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
            lo[s] = hi[s] = -1;
        }
    }

    llama_memory_context_ptr init_batch(llama_batch_allocr &, uint32_t, bool) override { GGML_ABORT("not implemented"); }
    llama_memory_context_ptr init_full() override { GGML_ABORT("not implemented"); }
    llama_memory_context_ptr init_update(llama_context *, bool) override { GGML_ABORT("not implemented"); }
    bool get_can_shift() const override { GGML_ABORT("not implemented"); }
    void clear(bool) override { GGML_ABORT("not implemented"); }
    bool seq_rm  (llama_seq_id, llama_pos, llama_pos) override { GGML_ABORT("not implemented"); }
    void seq_cp  (llama_seq_id, llama_seq_id, llama_pos, llama_pos) override { GGML_ABORT("not implemented"); }
    void seq_keep(llama_seq_id) override { GGML_ABORT("not implemented"); }
    void seq_add (llama_seq_id, llama_pos, llama_pos, llama_pos) override { GGML_ABORT("not implemented"); }
    void seq_div (llama_seq_id, llama_pos, llama_pos, int) override { GGML_ABORT("not implemented"); }

    llama_pos seq_pos_min(llama_seq_id s) const override { return lo[s]; }
    llama_pos seq_pos_max(llama_seq_id s) const override { return hi[s]; }

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override { return {}; }

    void state_write(llama_io_write_i &, llama_seq_id, llama_state_seq_flags) const override { GGML_ABORT("not implemented"); }
    void state_read (llama_io_read_i &,  llama_seq_id, llama_state_seq_flags) override { GGML_ABORT("not implemented"); }
};

// a decode step of n_seq sequences with n_rows rows each (1 sampled token + drafts), split like llama_context does
static void step(llama_batch_ext & b, llama_batch_allocr & ba, const llama_vocab & vocab, range_memory & mem,
        std::vector<llama_ubatch> & live, std::vector<llama_ubatch> & cached, int n_seq, int n_rows, bool equal, int it) {
    b.clear();
    for (int s = 0; s < n_seq; ++s) {
        for (int j = 0; j < n_rows; ++j) {
            const int32_t   idx = b.add_token(s);
            const llama_pos p   = mem.hi[s] + 1 + j;
            assert(idx >= 0);
            assert(b.set_token_id(idx, (it*7 + s*3 + j) % 100));
            assert(b.set_token_pos(idx, &p));
            assert(b.set_output(idx, true));
        }
    }
    const bool ok = ba.init(b, vocab, false);
    assert(ok);

    // the memory context keeps this step's ubatches until the next step
    live.clear();
    ba.split_reset();
    while (true) {
        llama_ubatch ub = equal ? ba.split_equal(512, false, 0) : ba.split_simple(512);
        if (ub.n_tokens == 0) {
            break;
        }
        live.push_back(ub);
    }
    assert(!live.empty());

    // a graph cache keeps a copy of some ubatch for a few steps
    cached[it % cached.size()] = live.back();

    for (int s = 0; s < n_seq; ++s) {
        if (mem.lo[s] < 0) {
            mem.lo[s] = 0;
        }
        mem.hi[s] += n_rows;
    }
}

static void test_steady_state(const char * name, bool equal) {
    llama_vocab vocab;
    range_memory mem;
    llama_batch_ext b(/*n_tokens_max*/ 2048, /*n_embd*/ 8, 8, /*n_seq_max*/ 8, &mem, /*n_vocab*/ 100, /*n_pos_per_embd*/ 1);
    llama_batch_allocr ba(1);

    std::vector<llama_ubatch> live;
    std::vector<llama_ubatch> cached(4);
    live.reserve(64);

    // warm-up: the widest step first, then the mix
    int it = 0;
    for (; it < 32; ++it) {
        step(b, ba, vocab, mem, live, cached, 4 - it % 4, 1 + it % 4, equal, it);
    }

    g_n_alloc  = 0;
    g_counting = true;
    for (; it < 32 + 4000; ++it) {
        step(b, ba, vocab, mem, live, cached, 4 - it % 4, 1 + it % 4, equal, it);
    }
    g_counting = false;

    printf("%-28s allocations over 4000 steps: %ld\n", name, g_n_alloc);
    assert(g_n_alloc == 0);
}

// the rule the std::set positions implemented: decreasing positions are rejected, and the positions of a sequence
// must cover [min, max] without a gap (repeats allowed)
static bool ref_ok(const std::vector<std::pair<int, llama_pos>> & rows) {
    std::map<int, std::set<llama_pos>> pos;
    std::map<int, llama_pos> last;
    for (const auto & [s, p] : rows) {
        auto it = last.find(s);
        if (it != last.end() && p < it->second) {
            return false;
        }
        last[s] = p;
        pos[s].insert(p);
    }
    for (const auto & [s, set] : pos) {
        if (*set.rbegin() - *set.begin() + 1 > (llama_pos) set.size()) {
            return false;
        }
    }
    return true;
}

static void test_positions_differential() {
    llama_vocab vocab;
    std::mt19937 rng(42);
    int n_ok = 0;
    int n_rej = 0;
    for (int iter = 0; iter < 20000; ++iter) {
        llama_batch_ext b(64, 8, 8, 4, nullptr, 100, 1);
        llama_batch_allocr ba(1);

        std::vector<std::pair<int, llama_pos>> rows;
        const int n = 1 + rng() % 12;
        llama_pos cur[4] = { 0, 5, 100, 1000 };
        for (int i = 0; i < n; ++i) {
            const int s = rng() % 4;
            switch (rng() % 6) {
                case 0: break;                       // repeat
                case 1: cur[s] += 2; break;          // gap
                case 2: cur[s] -= 1; break;          // decrease
                default: cur[s] += 1; break;         // next
            }
            rows.push_back({ s, cur[s] });
            const int32_t idx = b.add_token(s);
            assert(b.set_token_id(idx, 1));
            assert(b.set_token_pos(idx, &cur[s]));
            assert(b.set_output(idx, i == n - 1));
        }
        const bool want = ref_ok(rows);
        const bool got  = ba.init(b, vocab, false);
        if (want != got) {
            fprintf(stderr, "iteration %d: reference %d, init %d\n", iter, want, got);
            abort();
        }
        (want ? n_ok : n_rej)++;
    }
    printf("positions differential: %d accepted, %d rejected, all match\n", n_ok, n_rej);
    assert(n_ok > 1000 && n_rej > 1000);
}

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

// llama_context::decode builds an allocator every step and state_read_meta one per restore span: building one
// must not allocate
static void test_allocr_construction() {
    g_n_alloc  = 0;
    g_counting = true;
    for (int i = 0; i < 100; ++i) {
        llama_batch_allocr ba(1);
        (void) ba;
    }
    g_counting = false;

    printf("%-28s allocations over 100 constructions: %ld\n", "allocr construction", g_n_alloc);
    assert(g_n_alloc == 0);
}

int main() {
    // the differential test makes init() log every rejection
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);

    test_seq_id_set();
    test_allocr_construction();
    test_build_steady_state();
    test_positions_differential();
    test_steady_state("split_equal steady state", true);
    test_steady_state("split_simple steady state", false);
    return 0;
}

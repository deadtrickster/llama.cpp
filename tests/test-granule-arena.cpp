// [mem-static] The exact state arena: runs of 2 MiB granules, best fit, coalescing on release, growth in place, and
// a strict refusal when full. Checked against a reference occupancy map under random traffic, with an allocation
// count around the hot calls, and on the darwin checkpoint mix that power-of-two blocks round up.
//
// No model, no server.

#include "common.h"
#include "granule-arena.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <random>
#include <vector>

static std::atomic<uint64_t> g_news{0};

void * operator new(size_t n) {
    g_news++;
    if (void * p = std::malloc(n ? n : 1)) {
        return p;
    }
    throw std::bad_alloc();
}
void operator delete(void * p) noexcept { std::free(p); }
void operator delete(void * p, size_t) noexcept { std::free(p); }

#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); return 1; } } while (0)

static int test_reference() {
    const uint32_t n = 1024;
    granule_arena a;
    a.init(n);
    std::vector<int> owner(n, -1);
    struct blk { uint32_t i, k; };
    std::vector<blk> live;
    live.reserve(n);
    std::mt19937 rng(1229);

    const uint64_t news0 = g_news;
    for (int step = 0; step < 200000; ++step) {
        if (live.empty() || (rng() % 3) != 0) {
            const uint32_t k = 1 + rng() % 96;
            // the reference: is there any free run of k?
            uint32_t run = 0, best = UINT32_MAX;
            for (uint32_t i = 0, s = 0; i <= n; ++i) {
                if (i < n && owner[i] < 0) {
                    if (run == 0) { s = i; }
                    run++;
                } else {
                    if (run >= k && run < best) { best = run; }
                    run = 0;
                    (void) s;
                }
            }
            const int64_t at = a.take(k);
            CHECK((at >= 0) == (best != UINT32_MAX), "step %d: take(%u) = %lld, reference best run %u", step, k, (long long) at, best);
            if (at >= 0) {
                for (uint32_t j = (uint32_t) at; j < (uint32_t) at + k; ++j) {
                    CHECK(owner[j] < 0, "step %d: granule %u handed out twice", step, j);
                    owner[j] = step;
                }
                if (live.size() < live.capacity()) {
                    live.push_back({ (uint32_t) at, k });
                }
            }
        } else {
            const size_t x = rng() % live.size();
            const blk b = live[x];
            if ((rng() % 4) == 0) {
                const uint32_t k2 = b.k + 1 + rng() % 8;
                bool ref_ok = b.i + k2 <= n;
                for (uint32_t j = b.i + b.k; ref_ok && j < b.i + k2; ++j) {
                    ref_ok = owner[j] < 0;
                }
                const bool ok = a.grow(b.i, k2);
                CHECK(ok == ref_ok, "step %d: grow %u -> %u in place = %d, reference %d", step, b.k, k2, ok, ref_ok);
                if (ok) {
                    for (uint32_t j = b.i + b.k; j < b.i + k2; ++j) {
                        owner[j] = owner[b.i];
                    }
                    live[x].k = k2;
                }
                continue;
            }
            CHECK(a.give(b.i) == b.k, "step %d: give returned another length", step);
            for (uint32_t j = b.i; j < b.i + b.k; ++j) {
                owner[j] = -1;
            }
            live[x] = live.back();
            live.pop_back();
        }
        uint32_t used = 0;
        for (int o : owner) {
            used += o >= 0;
        }
        CHECK(a.used() == used, "step %d: used %u, reference %u", step, a.used(), used);
    }
    const uint64_t news = g_news - news0;
    CHECK(news == 0, "take/give/grow allocated %llu times", (unsigned long long) news);

    for (const blk & b : live) {
        a.give(b.i);
    }
    CHECK(a.used() == 0 && a.free_runs() == 1 && a.largest_free() == n,
          "all released: used %u, %u free runs, largest %u", a.used(), a.free_runs(), a.largest_free());
    printf("ok: 200000 random steps against the reference, 0 allocations, released into one run\n");
    return 0;
}

// the lu3 peak's shapes: recurrent checkpoint states of 125.5 MiB and slot checkpoints with attention rows
static int test_darwin_mix() {
    constexpr size_t MiB = 1u << 20;
    std::vector<size_t> ask;
    for (int i = 0; i < 19; ++i) { ask.push_back(125 * MiB + MiB / 2); }
    ask.push_back(520 * MiB);
    size_t sum = 0, sum_p2 = 0;
    for (size_t b : ask) {
        sum += b;
        size_t g = (b + 2 * MiB - 1) / (2 * MiB), p = 1;
        while (p < g) { p <<= 1; }
        sum_p2 += p * 2 * MiB;
    }
    granule_arena a;
    const uint32_t n = 3072 / 2;   // 3 GiB of 2 MiB granules
    a.init(n);
    for (size_t b : ask) {
        CHECK(a.take((uint32_t) ((b + 2 * MiB - 1) / (2 * MiB))) >= 0, "the mix did not fit 3 GiB exact");
    }
    CHECK(sum_p2 > (size_t) n * 2 * MiB, "the power-of-two blocks fit 3 GiB too (%zu MiB), the mix proves nothing", sum_p2 / MiB);
    printf("ok: darwin mix of %zu MiB asked: %u MiB exact in 3 GiB, %zu MiB as power-of-two blocks\n",
           sum / MiB, a.used() * 2, sum_p2 / MiB);
    return 0;
}

static int test_state_buf() {
    constexpr size_t MiB = 1u << 20;
    CHECK(common_state_buf_arena_init(64 * MiB, /*exact*/ true, /*strict*/ true), "the arena was not made");
    CHECK(!common_state_buf_arena_init(64 * MiB, true, true), "a second init made another arena");

    size_t size = 0, used = 0, fb = 0, largest = 0;
    bool exact = false;
    {
        common_state_buf a;
        a.resize(3 * MiB);
        common_state_buf b;
        b.resize(5 * MiB);
        common_state_buf_arena_stats(size, used, fb);
        CHECK(size == 64 * MiB && used == 10 * MiB, "blocks %zu MiB of %zu, expected 4 + 6 = 10", used / MiB, size / MiB);

        // b sits after a, and the run after b is free: b grows in place
        const uint8_t * pb = b.data();
        b.resize(9 * MiB);
        common_state_buf_arena_stats(size, used, fb);
        CHECK(b.data() == pb && used == 14 * MiB, "b did not grow in place: moved %d, blocks %zu MiB", b.data() != pb, used / MiB);

        // a cannot grow in place (b is after it): it moves, and its old run is released
        a.resize(5 * MiB);
        common_state_buf_arena_stats(size, used, fb);
        CHECK(used == 16 * MiB, "a moved: blocks %zu MiB, expected 6 + 10", used / MiB);

        // strict: what does not fit is refused, nothing mapped
        bool refused = false;
        common_state_buf c;
        try {
            c.resize(60 * MiB);
        } catch (const common_state_buf_full &) {
            refused = true;
        }
        size_t n_fresh = 0, b_fresh = 0;
        common_state_buf_fresh_stats(n_fresh, b_fresh);
        CHECK(refused && n_fresh == 1, "60 MiB with 48 free: refused %d, mappings %zu", refused, n_fresh);
    }
    common_state_buf_arena_stats(size, used, fb);
    common_state_buf_arena_frag(largest, exact);
    CHECK(exact && used == 0 && largest == 64 * MiB, "released: blocks %zu, largest free %zu MiB", used, largest / MiB);
    printf("ok: exact blocks, growth in place, strict refusal, one mapping\n");
    return 0;
}

int main() {
    if (int r = test_reference()) { return r; }
    if (int r = test_darwin_mix()) { return r; }
    return test_state_buf();
}

// [arena] The state arena is prefaulted and locked at load, so the serving path never takes memory from the OS:
// the whole mapping is resident and locked at init, a taken block adds nothing, a grow extends the block inside it,
// and giving the block back keeps the pages (no munlock, no MADV_DONTNEED). An arena it cannot place is refused
// (common_state_buf_full, the caller's "not now"), never mapped on its own. Its size is the measured peak plus a
// margin, capped by the configured size (measured on lu3: 3,392 MiB peak + 512 MiB margin = 3,904 MiB of 5,120).
//
// No model, no server.

#include "common.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); return 1; } } while (0)

static size_t status_kib(const char * key) {
    FILE * f = fopen("/proc/self/status", "r");
    if (f == nullptr) {
        return 0;
    }
    char line[256];
    const size_t klen = strlen(key);
    size_t kib = 0;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, key, klen) == 0) {
            sscanf(line + klen, "%zu", &kib);
            break;
        }
    }
    fclose(f);
    return kib;
}

static size_t status_bytes(const char * key) {
    return status_kib(key) << 10;
}

int main() {
    constexpr size_t MiB = 1u << 20;

    // the arena's size from the measured peak, a margin, and the configured cap
    CHECK(common_state_buf_arena_bytes_for_peak(3392 * MiB, 512 * MiB, 5120 * MiB) == 3904 * MiB,
          "3392 + 512 capped at 5120 gave %zu MiB", common_state_buf_arena_bytes_for_peak(3392 * MiB, 512 * MiB, 5120 * MiB) >> 20);
    CHECK(common_state_buf_arena_bytes_for_peak(3392 * MiB, 512 * MiB, 3000 * MiB) == 3000 * MiB,
          "a cap below the peak plus margin is the cap");
    CHECK(common_state_buf_arena_bytes_for_peak(0, 512 * MiB, 5120 * MiB) == 5120 * MiB,
          "an unmeasured peak keeps the configured cap");
    CHECK(common_state_buf_arena_bytes_for_peak(10 * MiB + 1, 2 * MiB, 64 * MiB) == 14 * MiB,
          "the size is rounded up to 2 MiB granules");

    const size_t rss0 = status_bytes("VmRSS:");
    const size_t lck0 = status_bytes("VmLck:");
    CHECK(common_state_buf_arena_init(64 * MiB, /*exact*/ true, /*strict*/ true), "the arena was not made");

    // the whole mapping is prefaulted and locked at init: the serving path will not take memory from the OS
    const size_t rss_init = status_bytes("VmRSS:");
    const size_t lck_init = status_bytes("VmLck:");
    CHECK(rss_init >= rss0 + 60 * MiB, "the arena made only %zu MiB resident at init", (rss_init - rss0) >> 20);
    CHECK(lck_init >= lck0 + 60 * MiB, "the arena locked only %zu MiB at init", (lck_init - lck0) >> 20);

    size_t size = 0, used = 0, fb = 0;
    common_state_buf_arena_stats(size, used, fb);
    CHECK(size == 64 * MiB && used == 0, "arena %zu MiB, used %zu MiB", size >> 20, used >> 20);

    {
        common_state_buf a;
        a.resize(8 * MiB);
        CHECK(a.data() != nullptr && common_state_buf_in_arena(a.data()), "the buffer came from the arena");
        memset(a.data(), 0x5a, 8 * MiB);

        common_state_buf_arena_stats(size, used, fb);
        CHECK(used == 8 * MiB, "used %zu MiB after an 8 MiB take", used >> 20);
        const size_t rss_8 = status_bytes("VmRSS:");
        const size_t lck_8 = status_bytes("VmLck:");
        CHECK(rss_8 <= rss_init + 2 * MiB, "a take added %zu MiB resident, it must come from the arena", (rss_8 - rss_init) >> 20);
        CHECK(lck_8 <= lck_init + 4096, "a take added %zu KiB locked", (lck_8 - lck_init) >> 10);

        // a grow in place extends the same block inside the prefaulted arena: no new resident or locked bytes
        a.resize(12 * MiB);
        CHECK(a.data() != nullptr && common_state_buf_in_arena(a.data()), "the grow kept the block");
        memset(a.data() + 8 * MiB, 0x5a, 4 * MiB);
        common_state_buf_arena_stats(size, used, fb);
        CHECK(used == 12 * MiB, "used %zu MiB after the grow", used >> 20);
        const size_t rss_12 = status_bytes("VmRSS:");
        const size_t lck_12 = status_bytes("VmLck:");
        CHECK(rss_12 <= rss_init + 2 * MiB, "the grow added %zu MiB resident", (rss_12 - rss_init) >> 20);
        CHECK(lck_12 <= lck_init + 4096, "the grow added %zu KiB locked", (lck_12 - lck_init) >> 10);

        // given back: the block returns to the arena, its pages stay resident and locked there for the next take
        a.clear();
        a.shrink_to_fit();
        common_state_buf_arena_stats(size, used, fb);
        CHECK(used == 0, "used %zu MiB after the release", used >> 20);
        const size_t rss_free = status_bytes("VmRSS:");
        const size_t lck_free = status_bytes("VmLck:");
        CHECK(rss_free >= rss_init - 2 * MiB, "the release handed %zu MiB back to the OS", (rss_init - rss_free) >> 20);
        CHECK(lck_free >= lck_init - 4096, "the release unlocked %zu KiB", (lck_init - lck_free) >> 10);
    }

    // a block taken after the release is usable, resident and locked without touching the OS
    {
        common_state_buf b;
        b.resize(4 * MiB);
        CHECK(b.data() != nullptr && common_state_buf_in_arena(b.data()), "a second buffer came from the arena");
        memset(b.data(), 0x33, 4 * MiB);
        common_state_buf_arena_stats(size, used, fb);
        CHECK(used == 4 * MiB, "used %zu MiB after the second take", used >> 20);
        const size_t rss_4 = status_bytes("VmRSS:");
        CHECK(rss_4 <= rss_init + 2 * MiB, "the second take added %zu MiB resident", (rss_4 - rss_init) >> 20);
    }

    // an arena it cannot place is "not now": the strict refusal, and no memory taken from the OS on the way
    {
        common_state_buf full;
        full.resize(64 * MiB);
        CHECK(full.data() != nullptr && common_state_buf_in_arena(full.data()), "the 64 MiB buffer came from the arena");
        const size_t rss_before = status_bytes("VmRSS:");
        bool refused = false;
        try {
            common_state_buf more;
            more.resize(4 * MiB);
        } catch (const common_state_buf_full &) {
            refused = true;
        }
        CHECK(refused, "a request the full arena cannot place was mapped instead of refused");
        const size_t rss_after = status_bytes("VmRSS:");
        CHECK(rss_after <= rss_before + 2 * MiB, "a refused request added %zu MiB resident", (rss_after - rss_before) >> 20);
    }

    printf("ok: %zu MiB arena resident and locked at init, take/grow/release added nothing, refusal is not now\n",
           (rss_init - rss0) >> 20);
    return 0;
}

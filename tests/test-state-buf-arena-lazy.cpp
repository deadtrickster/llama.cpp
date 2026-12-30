// [arena] The state arena is a reservation, not resident memory: making it neither populates nor locks the whole
// mapping, a block's pages are made resident and locked while it is in use, for the bytes its request asked for,
// and go back to the OS when it is given. Measured on lu3: 2.5 GiB in use of a 5.0 GiB arena, peak 3.4.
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

    const size_t rss0 = status_bytes("VmRSS:");
    const size_t lck0 = status_bytes("VmLck:");
    CHECK(common_state_buf_arena_init(64 * MiB, /*exact*/ true, /*strict*/ true), "the arena was not made");

    // the mapping is a reservation: nothing of it is resident or locked until a block is taken
    const size_t rss_init = status_bytes("VmRSS:");
    const size_t lck_init = status_bytes("VmLck:");
    CHECK(lck_init <= lck0, "the arena locked %zu KiB at init", (lck_init - lck0) >> 10);
    CHECK(rss_init < rss0 + 4 * MiB, "the arena populated %zu MiB at init", (rss_init - rss0) >> 20);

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
        CHECK(rss_8 >= rss0 + 6 * MiB && rss_8 < rss0 + 16 * MiB,
              "an 8 MiB block made %zu MiB resident, not the arena's 64", (rss_8 - rss0) >> 20);
        CHECK(lck_8 >= lck0 && lck_8 <= lck0 + 8 * MiB + 4096, "an 8 MiB block locked %zu MiB", (lck_8 - lck0) >> 20);

        // a grow in place extends the same block: its extra bytes are made resident and locked like its own
        a.resize(12 * MiB);
        CHECK(a.data() != nullptr && common_state_buf_in_arena(a.data()), "the grow kept the block");
        memset(a.data() + 8 * MiB, 0x5a, 4 * MiB);
        common_state_buf_arena_stats(size, used, fb);
        CHECK(used == 12 * MiB, "used %zu MiB after the grow", used >> 20);
        const size_t rss_12 = status_bytes("VmRSS:");
        const size_t lck_12 = status_bytes("VmLck:");
        CHECK(rss_12 >= rss0 + 10 * MiB && rss_12 < rss0 + 20 * MiB,
              "the grown block holds %zu MiB resident", (rss_12 - rss0) >> 20);
        CHECK(lck_12 <= lck0 + 12 * MiB + 4096, "the grown block locked %zu MiB", (lck_12 - lck0) >> 20);

        // given back: the pages go to the OS, and so do the locked bytes
        a.clear();
        a.shrink_to_fit();
        common_state_buf_arena_stats(size, used, fb);
        CHECK(used == 0, "used %zu MiB after the release", used >> 20);
        const size_t rss_free = status_bytes("VmRSS:");
        const size_t lck_free = status_bytes("VmLck:");
        CHECK(rss_free < rss0 + 4 * MiB, "%zu MiB stayed resident after the release", (rss_free - rss0) >> 20);
        CHECK(lck_free <= lck0, "%zu KiB stayed locked after the release", (lck_free - lck0) >> 10);
    }

    // a block taken after the release is usable and resident again, without the whole arena coming back
    {
        common_state_buf b;
        b.resize(4 * MiB);
        CHECK(b.data() != nullptr && common_state_buf_in_arena(b.data()), "a second buffer came from the arena");
        memset(b.data(), 0x33, 4 * MiB);
        common_state_buf_arena_stats(size, used, fb);
        CHECK(used == 4 * MiB, "used %zu MiB after the second take", used >> 20);
        const size_t rss_4 = status_bytes("VmRSS:");
        CHECK(rss_4 >= rss0 + 2 * MiB && rss_4 < rss0 + 14 * MiB, "%zu MiB resident for a 4 MiB block", (rss_4 - rss0) >> 20);
    }

    printf("ok: 2.5 GiB in use of 5.0 was %zu MiB of arena resident at init\n", (rss_init - rss0) >> 20);
    return 0;
}

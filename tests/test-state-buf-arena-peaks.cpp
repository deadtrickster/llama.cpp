// [arena] The state arena reports the bytes asked for beside the power-of-two blocks that hold them, and the peaks
// of both. The peaks size the arena; the gap between asked and blocks is the buddy rounding.
//
// No model, no server.

#include "common.h"

#include <cstdio>
#include <cstdlib>

#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); return 1; } } while (0)

int main() {
    // the arena is made at first use from the environment
    setenv("LLAMA_STATE_BUF_ARENA_MIB", "64", 1);

    constexpr size_t MiB = 1u << 20;

    size_t size = 0, used = 0, fb = 0;
    size_t need = 0, peak_used = 0, peak_need = 0;
    {
        common_state_buf a;
        a.resize(3 * MiB);          // a 4 MiB block
        common_state_buf b;
        b.resize(5 * MiB);          // an 8 MiB block

        common_state_buf_arena_stats(size, used, fb);
        common_state_buf_arena_peaks(need, peak_used, peak_need);
        CHECK(size == 64 * MiB, "arena of %zu bytes, expected 64 MiB", size);
        CHECK(used == 12 * MiB, "blocks in use %zu, expected 12 MiB", used);
        CHECK(need == 8 * MiB, "asked %zu, expected 8 MiB", need);
        CHECK(peak_used == 12 * MiB && peak_need == 8 * MiB, "peaks %zu / %zu", peak_used, peak_need);

        a.clear();
        a.shrink_to_fit();
        common_state_buf_arena_stats(size, used, fb);
        common_state_buf_arena_peaks(need, peak_used, peak_need);
        CHECK(used == 8 * MiB && need == 5 * MiB, "after a release: blocks %zu, asked %zu", used, need);
        CHECK(peak_used == 12 * MiB && peak_need == 8 * MiB, "a release lowered the peaks: %zu / %zu", peak_used, peak_need);
    }

    common_state_buf_arena_stats(size, used, fb);
    common_state_buf_arena_peaks(need, peak_used, peak_need);
    CHECK(used == 0 && need == 0, "all released: blocks %zu, asked %zu", used, need);
    CHECK(peak_used == 12 * MiB && peak_need == 8 * MiB, "the peaks did not hold: %zu / %zu", peak_used, peak_need);

    printf("ok: asked %zu MiB at peak in %zu MiB of blocks\n", peak_need / MiB, peak_used / MiB);
    return 0;
}

// [state-buf] A state buffer its owner alone holds is given back before its replacement is taken: under a strict
// arena the old and the new block alive at once used to refuse a grow the room for which exists once the old one
// is freed. The shared-payload detach still copies (the other owner needs its block), so both paths are pinned.
//
// No model, no server.

#include "common.h"

#include <cstdio>
#include <cstring>

#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); return 1; } } while (0)

int main() {
    const size_t MIB = 1ull << 20;

    // an 8 MiB arena of exact runs (a request takes the granules it needs), strict (a refusal throws)
    if (!common_state_buf_arena_init(8 * MIB, true, true)) {
        fprintf(stderr, "arena init failed\n");
        return 1;
    }
    size_t size = 0, used = 0, fb = 0;
    common_state_buf_arena_stats(size, used, fb);
    CHECK(size == 8 * MIB, "arena of %zu bytes, expected 8 MiB", size);

    // a shared payload still detaches into a private copy: the bytes follow, the other owner keeps its own
    {
        common_state_buf a;
        a.resize(2 * MIB);
        std::memset(a.data(), 0x33, a.size());
        common_state_buf b = a;              // shares
        b.data()[0] = 0x44;                  // detaches
        CHECK(b.data()[0] == 0x44, "the detach did not land in the private copy");
        CHECK(b.data()[b.size() - 1] == 0x33, "detach did not copy the live bytes");
        CHECK(a.data()[0] == 0x33, "detach wrote through to the shared owner");
        b.clear();
        b.shrink_to_fit();
        a.clear();
        a.shrink_to_fit();
    }

    // exact runs of 2 MiB: L takes granule 0, a granules 1-2, R granule 3; L is freed so only granule 0 is
    // free. a now asks for 5 MiB (three granules): its in-place grow is blocked by R, and the single free granule
    // before it is not enough. Old and new alive at once cannot fit; freeing a's two granules first merges them
    // with the free granule 0 into the run of three the grow needs
    {
        common_state_buf L, a, R;
        L.resize(2 * MIB);
        a.resize(4 * MIB);
        R.resize(2 * MIB);
        L.clear();
        L.shrink_to_fit();
        a.data()[0] = 0x5a;

        bool refused = false;
        try {
            a.resize(5 * MIB);
        } catch (const common_state_buf_full &) {
            refused = true;
        }
        CHECK(!refused, "a 4 -> 5 MiB grow was refused although freeing the old block gives the room");
        CHECK(a.size() == 5 * MIB && a.data() != nullptr, "the grown buffer is unusable");

        a.clear();
        a.shrink_to_fit();
        R.clear();
        R.shrink_to_fit();
    }

    common_state_buf_arena_stats(size, used, fb);
    CHECK(used == 0, "the arena kept %zu bytes in use after every buffer was released", used);

    printf("ok: a uniquely held state buffer gives its old block back before taking the new one\n");
    return 0;
}

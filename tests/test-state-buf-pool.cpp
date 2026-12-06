// [state-buf] The slab pool behind the prompt cache's state buffers: mmap + MAP_POPULATE + mlock, recycled
// through a free list, and UNMAPPED when the pool is over its cap. The field crashes of 2026-12-06 on
// lab1x3 both happen on a device copy whose host side is one of these slabs, minutes after a full RAM tier
// ran make_room - so what this pins is the contract the copies depend on:
//
//   a slab that give() unmapped is gone from the pool and is never handed out again; a take() is always a
//   mapped, writable region; a slab that is pooled is recycled as the same mapping.
//
// A violation is invisible from the copies themselves: the CPU would SIGSEGV, the GPU reports an illegal
// access at whatever call touches the page next. test-state-buf-pool
//
// No model, no server.

#include "common.h"

#include <cstdio>
#include <cstring>

#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); return 1; } } while (0)

int main() {
    const size_t sz = 4u << 20;

    size_t n0 = 0, b0 = 0;
    common_state_buf_pool_stats(n0, b0);

    // 1. under a generous cap a released slab is pooled, and the next buffer at that size is the same mapping
    common_state_buf_pool_set_cap(64u << 20);
    {
        common_state_buf a;
        a.resize(sz);
        CHECK(a.data() != nullptr, "a slab was not allocated");
        std::memset(a.data(), 0xa5, a.size());   // and 0x5a later: the recycled/unmapped check reads these bytes
        const uint8_t * pa = a.data();
        a.clear();
        a.shrink_to_fit();

        size_t n1 = 0, b1 = 0;
        common_state_buf_pool_stats(n1, b1);
        CHECK(b1 >= b0 + sz, "a released slab was not pooled under a generous cap (%zu -> %zu)", b0, b1);

        common_state_buf b;
        b.resize(sz);
        CHECK(b.data() == pa, "the pooled slab was not handed back to the next buffer");
        std::memset(b.data(), 0x5a, b.size());   // mapped: a write here must not fault
        printf("pooled: %zu slab(s), %.1f MiB\n", n1, b1 / 1048576.0);

        // 2. with the cap at 0 the pool unmaps what it holds, and says so
        common_state_buf_pool_set_cap(0);
        size_t n2 = 0, b2 = 1;
        common_state_buf_pool_stats(n2, b2);
        CHECK(b2 == 0, "a cap of 0 left %zu bytes pooled", b2);

        // 3. and a release at that cap is unmapped, not held
        b.clear();
        b.shrink_to_fit();
        size_t n3 = 0, b3 = 1;
        common_state_buf_pool_stats(n3, b3);
        CHECK(b3 == 0, "a release under a cap of 0 pooled %zu bytes", b3);

        // 4. the next allocation is a fresh mapping. the kernel may hand back the same address (a 4 MiB
        //    munmap followed by a 4 MiB mmap usually does), so the address says nothing: what says it is
        //    the contents. a recycled slab still holds 0x5a, an anonymous mapping is zero-filled
        common_state_buf c;
        c.resize(sz);
        CHECK(c.data() != nullptr, "a fresh slab was not allocated");
        bool zeros = true;
        for (size_t i = 0; i < c.size() && zeros; ++i) {
            zeros = c.data()[i] == 0;
        }
        CHECK(zeros, "the buffer that was unmapped came back with its old bytes (%p): it was pooled, not unmapped", (void *) c.data());
        std::memset(c.data(), 0x11, c.size());
        for (size_t i = 0; i < c.size(); ++i) {
            CHECK(c.data()[i] == 0x11, "the fresh slab is not writable at %zu", i);
        }
    }

    // leave the process as we found it
    common_state_buf_pool_set_cap(64u << 20);

    printf("ok: pooled slabs recycle, unmapped ones are gone\n");
    return 0;
}

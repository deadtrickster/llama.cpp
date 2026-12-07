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
#include "log.h"

#include <sys/resource.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>

#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); return 1; } } while (0)

static const size_t MIB = 1u << 20;

// a pin can only be observed where the process is allowed to pin: under a small RLIMIT_MEMLOCK an
// unlocked slab says something about the box and nothing about the pool, so those cases are skipped
static bool may_lock(size_t bytes) {
    struct rlimit r;
    if (getrlimit(RLIMIT_MEMLOCK, &r) != 0) {
        return false;
    }
    return r.rlim_cur == RLIM_INFINITY || r.rlim_cur >= bytes;
}

// common_log prints from its own worker thread, so a capture flushes the log before fd 2 goes back -
// a warning still queued at the swap would land on the console and read as silence
struct log_capture {
    std::FILE * tmp   = nullptr;
    int         saved = -1;

    log_capture() {
        tmp = tmpfile();
        fflush(stderr);
        saved = dup(fileno(stderr));
        if (tmp && saved >= 0) {
            dup2(fileno(tmp), fileno(stderr));
        }
    }

    ~log_capture() {
        if (saved >= 0) {
            dup2(saved, fileno(stderr));
            close(saved);
        }
        if (tmp) {
            fclose(tmp);
        }
    }

    std::string text() {
        common_log_flush(common_log_main());
        fflush(stderr);
        if (saved >= 0) {
            dup2(saved, fileno(stderr));
            close(saved);
            saved = -1;
        }
        std::string out;
        if (tmp) {
            char chunk[4096];
            size_t n = 0;
            rewind(tmp);
            while ((n = fread(chunk, 1, sizeof(chunk), tmp)) > 0) {
                out.append(chunk, n);
            }
            fclose(tmp);
            tmp = nullptr;
        }
        return out;
    }
};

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

    // 5. the lock cap is spent by live AND idle slabs - the server's VmLck is exactly live + pooled - so a
    // save has to be able to take the cap back from slabs nobody is holding. The crashed run of 2026-12-07
    // was at live 8710 + pooled 12306 MiB of a 24576 MiB cap when a 5.2 GiB destination could not be pinned.
    if (may_lock(128 * MIB)) {
        common_state_buf_pool_set_locked_cap(64 * MIB);
        common_state_buf_pool_set_cap(32 * MIB);
        {
            common_state_buf warm;
            warm.resize(32 * MIB);
            warm.data()[0] = 0xa5;
        } // 32 MiB idle in the free list, and pinned: it spends half of the lock cap

        size_t n_idle = 0, b_idle = 0;
        common_state_buf_pool_stats(n_idle, b_idle);
        CHECK(b_idle >= 32 * MIB, "the released 32 MiB slab was not pooled (%zu MiB)", b_idle / MIB);

        {
            common_state_buf save;
            save.resize(48 * MIB);              // 32 idle + 48 = 80 MiB, over the 64 MiB lock cap
            CHECK(save.data() != nullptr, "a 48 MiB destination was not mapped at all");
            CHECK(save.locked(), "a live destination went unpinned because idle slabs were holding the lock cap");
            save.data()[0] = 0x5a;              // pinned or not, the slab has to be writable

            common_state_buf_pool_stats(n_idle, b_idle);
            CHECK(b_idle == 0, "the idle slab that blocked the pin is still pooled (%zu MiB)", b_idle / MIB);
        }

        // 6. the other edge: with no idle slab to take back, a need larger than the whole lock cap is still
        // a usable buffer - unlocked and warned, never an error, because the fallback is what the tree runs on
        common_state_buf_pool_set_cap(0);       // the free list gives up everything it holds
        {
            log_capture said;
            common_state_buf big;
            big.resize(96 * MIB);               // more than the entire 64 MiB lock cap
            const bool pinned = big.locked();
            big.data()[0] = 0x11;
            const std::string text = said.text();

            CHECK(big.data() != nullptr, "a need over the lock cap was refused instead of falling back");
            CHECK(!pinned, "a 96 MiB slab claimed the pin under a 64 MiB lock cap");
            CHECK(text.find("is not locked") != std::string::npos,
                  "the cap refusal was swallowed: stderr held %zu bytes: %s", text.size(), text.c_str());
            CHECK(text.find("over the locked cap") != std::string::npos,
                  "the warning did not name the cap as the reason: %s", text.c_str());
        }
        common_state_buf_pool_set_cap(0);
    } else {
        printf("skip: RLIMIT_MEMLOCK is below %zu MiB, the pin cannot be observed here\n", (size_t) 128);
    }

    // the caps the pool starts with: a 64 MiB lock cap would starve every test that runs after this one
    common_state_buf_pool_set_locked_cap(24ull << 30);

    // 7. the trace. With LLAMA_STATE_BUF_TRACE=1 the pool says which large slab it took back and how long ago
    // that address was last free, which is the one thing the field crashes could not establish: the save's
    // destination and the entry evicted moments earlier are the same mapping. Asserted here because a debug
    // path that prints nothing reads as a clean run.
    {
        common_state_buf_pool_set_cap(512 * MIB);
        setenv("LLAMA_STATE_BUF_TRACE", "1", 1);

        std::string text;
        bool        mapped   = false;
        bool        recycled = false;
        uint8_t *   first    = nullptr;
        uint8_t *   second   = nullptr;
        {
            // a CHECK inside the capture writes its message into the tmpfile and is lost, so the window only
            // records and the assertions below run once fd 2 is back
            log_capture said;
            {
                common_state_buf save;
                save.resize(256 * MIB);              // fresh: mapped and pinned
                first = save.data();
            }                                        // released into the free list: the handoff under test
            {
                common_state_buf again;
                again.resize(256 * MIB);             // best fit takes the very same slab back
                second = again.data();
            }
            mapped   = first != nullptr;
            recycled = second == first;
            text     = said.text();
        }

        unsetenv("LLAMA_STATE_BUF_TRACE");

        CHECK(mapped, "a 256 MiB destination was not mapped");
        CHECK(recycled, "the 256 MiB slab was not recycled (released %p, took %p)",
              (void *) first, (void *) second);
        CHECK(text.find("released by a buffer") != std::string::npos,
              "the trace did not say a slab was released: %s", text.c_str());
        CHECK(text.find("left the pool") != std::string::npos,
              "the trace did not time the reuse of a slab: %s", text.c_str());
    }

    // 8. an unlocked slab is a defect the pool fixes by itself once the cap has room. take() handed a slab
    // back with whatever lock state it was pooled with, so one mapped over the cap stayed an unlocked
    // destination for the rest of its life - even after the cap was free again. give() pins what it keeps,
    // off the save's critical path; take() re-pins what the free list could not, and that is the last moment
    // before a device writes into it.
    if (may_lock(128 * MIB)) {
        // 8a. the free list pins it: the room arrives after the buffer was mapped and before it is released
        common_state_buf_pool_set_cap(0);            // an empty free list, so the slab under test is the only one
        common_state_buf_pool_set_cap(64 * MIB);
        {
            common_state_buf_pool_set_locked_cap(0); // nothing can be pinned, so this slab is mapped unlocked
            common_state_buf a;
            a.resize(8 * MIB);
            CHECK(a.data() != nullptr, "an 8 MiB slab was not mapped");
            CHECK(!a.locked(), "an 8 MiB slab claimed a pin under a lock cap of 0");
            common_state_buf_pool_set_locked_cap(64 * MIB);
        }                                            // released here: give() is what can pin it now
        {
            common_state_buf_pool_set_locked_cap(0); // take() cannot pin, so only give() can have
            common_state_buf b;
            b.resize(8 * MIB);
            CHECK(b.locked(), "a slab the free list kept came back out of take() unlocked");
        }

        // 8b. and a slab the free list could not pin - the cap had no room when it was released - is pinned
        // by take() when the room is there, which is the last moment before the destination is handed out
        common_state_buf_pool_set_cap(0);
        common_state_buf_pool_set_cap(64 * MIB);
        {
            common_state_buf_pool_set_locked_cap(0);
            common_state_buf c;
            c.resize(8 * MIB);
            CHECK(!c.locked(), "an 8 MiB slab claimed a pin under a lock cap of 0");
            c.data()[0] = 0x33;                      // pooled unlocked: the cap had no room at the release
        }
        {
            common_state_buf_pool_set_locked_cap(64 * MIB);
            common_state_buf d;
            d.resize(8 * MIB);
            CHECK(d.locked(), "take() handed out an unlocked destination while the lock cap had room");
            CHECK(d.data()[0] == 0x33, "the recycled slab lost its bytes");
        }
        common_state_buf_pool_set_cap(0);
    } else {
        printf("skip: RLIMIT_MEMLOCK is below %zu MiB, the pin cannot be observed here\n", (size_t) 128);
    }

    common_state_buf_pool_set_locked_cap(24ull << 30);

    // leave the process as we found it
    common_state_buf_pool_set_cap(64u << 20);

    printf("ok: pooled slabs recycle, unmapped ones are gone\n");
    return 0;
}

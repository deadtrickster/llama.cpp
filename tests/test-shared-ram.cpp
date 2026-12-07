//
// the shared RAM tier, with no model dependency: a region is bytes and a key, so the budget, the leases,
// what a killed writer leaves and whether a slab really crosses between two processes are all answerable
// against one file in /dev/shm. The two-process cases fork and exec this same binary with a role in the
// environment, because a thread sharing the parent's mapping would prove nothing about a peer that maps it
// at another address.
//

#include "shared-ram.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/wait.h>
#include <unistd.h>

static int n_failed = 0;
static int n_checks = 0;

#define CHECK(cond, ...)                                        \
    do {                                                        \
        n_checks++;                                             \
        if (!(cond)) {                                          \
            n_failed++;                                         \
            printf("  FAIL %s:%d: ", __func__, __LINE__);       \
            printf(__VA_ARGS__);                                \
            printf("\n");                                       \
        }                                                       \
    } while (0)

#define SECTION(name) printf("%-58s", name)

static const size_t REGION_MIB = 64;

static std::string region_path() {
    static std::string p = "/dev/shm/llama-test-shared-ram-" + std::to_string((long) getpid());
    return p;
}

// the host budget's own region, and a bigger one than everything else here: the question is whether pages
// actually go back to a machine, and a few megabytes of pages is below the noise in /proc/meminfo
static std::string host_region_path() {
    return "/dev/shm/llama-test-shared-ram-host-" + std::to_string((long) getpid());
}

// the shed's own region: which entries go, and whether the pages come back, are both questions about a region
// whose contents are known exactly when the shed starts
static std::string shed_region_path() {
    return "/dev/shm/llama-test-shared-ram-shed-" + std::to_string((long) getpid());
}

static size_t region_blocks(const std::string & path) {
    struct stat st;
    if (stat(path.c_str(), &st) != 0) {
        return 0;
    }
    return (size_t) st.st_blocks * 512ull;
}

// what the filesystem the region lives on has free: the scoped figure, so another tenant's anonymous memory does
// not move it while a shed is being measured
static size_t fs_free_bytes(const std::string & path) {
    struct statvfs vfs;
    if (statvfs(path.c_str(), &vfs) != 0) {
        return 0;
    }
    return (size_t) vfs.f_bavail * (size_t) vfs.f_frsize;
}

static void fill(std::vector<uint8_t> & v, int seed) {
    for (size_t i = 0; i < v.size(); ++i) {
        v[i] = (uint8_t) (seed + i * 31 + (i >> 12));
    }
}

static void fill_n_from(uint8_t * p, size_t n, int seed) {
    for (size_t i = 0; i < n; ++i) {
        p[i] = (uint8_t) (seed + i * 31 + (i >> 12));
    }
}

static bool match(const uint8_t * p, size_t n, int seed) {
    for (size_t i = 0; i < n; ++i) {
        if (p[i] != (uint8_t) (seed + i * 31 + (i >> 12))) {
            return false;
        }
    }
    return true;
}

static void key_of(const char * name, uint64_t & hi, uint64_t & lo) {
    common_shared_ram::hash(name, strlen(name), hi, lo);
}

//
// the peer: a separate process, a separate mapping of the same file, its own attach slot
//

static int child_body() {
    const char * role = getenv("SHM_TEST_ROLE");
    const char * path = getenv("SHM_TEST_PATH");

    if (!role || !path) {
        return 90;
    }

    std::string err;

    // these roles name their own region: attaching the shared one first would make their own open() a no-op and
    // every figure below would be read off the wrong file
    const bool own_region = !strcmp(role, "host") || !strcmp(role, "shed");

    if (!own_region && !common_shared_ram::open(path, 1ull << 30, err)) {
        fprintf(stderr, "child: cannot attach %s: %s\n", path, err.c_str());
        return 91;
    }

    common_shared_ram * r = common_shared_ram::get();

    if (!strcmp(role, "read")) {
        // the parent published seed 7 under this key: the bytes have to be the same ones, at a different
        // address, in a process that never wrote them
        uint64_t hi, lo;
        key_of("peer-record", hi, lo);

        common_shm_lease ls;
        if (!r->hold(hi, lo, COMMON_SHM_MAIN, ls)) {
            fprintf(stderr, "child: the entry is not there\n");
            return 2;
        }
        if (ls.size != 3ull << 20) {
            fprintf(stderr, "child: %zu bytes, expected 3 MiB\n", ls.size);
            return 3;
        }
        if (!match(ls.ptr, ls.size, 7)) {
            fprintf(stderr, "child: the payload is not what the peer wrote\n");
            return 4;
        }

        // a peer cannot replace what another process wrote and then read its own version back
        std::vector<uint8_t> other(3ull << 20);
        fill(other, 11);
        if (!r->publish(hi, lo, COMMON_SHM_MAIN, other.data(), other.size())) {
            fprintf(stderr, "child: the peer could not replace the entry\n");
            return 5;
        }

        common_shm_lease again;
        if (!r->hold(hi, lo, COMMON_SHM_MAIN, again) || !match(again.ptr, again.size, 11)) {
            fprintf(stderr, "child: the replacement did not land\n");
            return 6;
        }
        r->drop(again);
        r->drop(ls);

        return 0;
    }

    if (!strcmp(role, "slab")) {
        // a slab the parent gave back: the run is the parent's, the pages are the same pages
        size_t cap = 0;
        uint8_t * p = r->slab_take(4ull << 20, cap);
        if (!p) {
            fprintf(stderr, "child: no slab to take\n");
            return 2;
        }
        if (cap < 4ull << 20) {
            fprintf(stderr, "child: slab cap %zu is under the ask\n", cap);
            return 3;
        }
        if (!match(p, 4ull << 20, 21)) {
            fprintf(stderr, "child: the slab does not hold what the peer wrote into it\n");
            return 4;
        }

        fill_n_from(p, 4ull << 20, 22);

        r->slab_return(p, cap);

        common_shared_ram::stats s;
        r->snapshot(s);

        return s.slab_from_peer >= 1 ? 0 : 5;
    }

    if (!strcmp(role, "hold")) {
        uint64_t hi, lo;
        key_of("leased-record", hi, lo);

        common_shm_lease ls;
        if (!r->hold(hi, lo, COMMON_SHM_MAIN, ls)) {
            fprintf(stderr, "child: nothing to lease\n");
            return 2;
        }

        // and out without dropping it: the reap is what has to put that lease back
        return 0;
    }

    if (!strcmp(role, "fault")) {
        uint64_t hi, lo;
        key_of(getenv("SHM_TEST_FAULT_KEY") != nullptr ? getenv("SHM_TEST_FAULT_KEY") : "killed-writer", hi, lo);

        // the size is the parent's when it names one: a run big enough to be the only room the next publish needs
        const char * mib = getenv("SHM_TEST_FAULT_MIB");
        const size_t n   = (size_t) (mib != nullptr ? strtoull(mib, nullptr, 10) : 2) << 20;

        std::vector<uint8_t> blob(n);
        fill(blob, 33);

        // LLAMA_SERVER_SHM_FAULT=publish is set in the environment: this call dies after the copy
        r->publish(hi, lo, COMMON_SHM_MAIN, blob.data(), blob.size());

        fprintf(stderr, "child: the fault did not fire\n");
        return 7;
    }

    // the host budget, in a process of its own with a region of its own: the keeper thread is what is being
    // tested, and it has to run against a machine whose MemAvailable is not moving under it for other reasons.
    // 2 GiB of region under a 600 MiB budget with no MemAvailable floor, so the budget is the only thing that
    // can make this process shed - a shed is then proof the budget was read, not proof the box was busy
    if (!strcmp(role, "host")) {
        const char * path2 = getenv("SHM_TEST_HOST_PATH");
        if (!path2) {
            return 80;
        }

        std::string e2;
        if (!common_shared_ram::open(path2, 2ull << 30, e2, 600ull << 20, 0)) {
            fprintf(stderr, "child: cannot open the host region: %s\n", e2.c_str());
            return 81;
        }

        common_shared_ram * h = common_shared_ram::get();

        // the keeper pins the region before it starts watching; wait for that or every figure below is a race
        bool pinned = false;
        for (int i = 0; i < 200 && !pinned; ++i) {
            common_shared_ram::stats s;
            h->snapshot(s);
            pinned = s.locked + (128ull << 20) >= s.budget;
            if (!pinned) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
        }
        if (!pinned) {
            fprintf(stderr, "child: the region was never fully pinned\n");
            unlink(path2);
            return 82;
        }

        // one record held by a lease, published first so it is the oldest thing on the list: the keeper may
        // empty the region, this one is somebody reading it right now
        uint64_t khi, klo;
        key_of("host-leased", khi, klo);

        std::vector<uint8_t> keep(256ull << 20);
        fill(keep, 5);
        if (!h->publish(khi, klo, COMMON_SHM_MAIN, keep.data(), keep.size())) {
            fprintf(stderr, "child: the leased record did not publish\n");
            unlink(path2);
            return 83;
        }

        common_shm_lease kl;
        if (!h->hold(khi, klo, COMMON_SHM_MAIN, kl) || !match(kl.ptr, kl.size, 5)) {
            fprintf(stderr, "child: the leased record is not what it was\n");
            unlink(path2);
            return 84;
        }

        std::vector<uint8_t> blob(256ull << 20);
        fill(blob, 6);

        for (int i = 0; i < 6; ++i) {
            uint64_t hi, lo;
            const std::string name = "host-record-" + std::to_string(i);
            key_of(name.c_str(), hi, lo);
            if (!h->publish(hi, lo, COMMON_SHM_MAIN, blob.data(), blob.size())) {
                fprintf(stderr, "child: publish %d failed\n", i);
                unlink(path2);
                return 85;
            }
        }

        common_shared_ram::stats over;
        h->snapshot(over);
        if (over.host_used <= over.host_budget) {
            fprintf(stderr, "child: the tier is %.1f GiB, already under its %.1f GiB budget - nothing to shed\n",
                    over.host_used / (1024.0 * 1024 * 1024), over.host_budget / (1024.0 * 1024 * 1024));
            unlink(path2);
            return 86;
        }

        const size_t avail_before = common_shared_ram::host_available();
        const size_t free_before  = fs_free_bytes(path2);
        const size_t used_before  = over.host_used;

        // the keeper looks once a second; a hundred passes is ten
        bool under = false;
        for (int i = 0; i < 100 && !under; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));

            common_shared_ram::stats s;
            h->snapshot(s);
            under = s.host_used <= s.host_budget;
        }

        common_shared_ram::stats after;
        h->snapshot(after);

        const size_t avail_after = common_shared_ram::host_available();
        const size_t free_after  = fs_free_bytes(path2);
        const size_t gave        = used_before > after.host_used ? used_before - after.host_used : 0;

        // the lease still holds the bytes it was given
        common_shm_lease kl2;
        const bool held = h->hold(khi, klo, COMMON_SHM_MAIN, kl2);
        const bool same = held && kl2.size == keep.size() && match(kl2.ptr, kl2.size, 5);
        if (held) {
            h->drop(kl2);
        }

        h->drop(kl);

        unlink(path2);

        if (!under) {
            fprintf(stderr, "child: the keeper left the tier at %.1f GiB against a %.1f GiB budget\n",
                    after.host_used / (1024.0 * 1024 * 1024), after.host_budget / (1024.0 * 1024 * 1024));
            return 87;
        }
        if (after.shed_events == 0 || after.shed_bytes < gave) {
            fprintf(stderr, "child: shed_events %llu, shed_bytes %.1f GiB, the tier fell %.1f GiB\n",
                    (unsigned long long) after.shed_events, after.shed_bytes / (1024.0 * 1024 * 1024),
                    gave / (1024.0 * 1024 * 1024));
            return 88;
        }
        if (!same) {
            fprintf(stderr, "child: the shed took a record somebody was reading\n");
            return 89;
        }
        // the point of the punch: the machine got the pages, not just the index. The tmpfs the region is on is the
        // scoped measurement. MemAvailable is the host's global figure and the production replicas on this box move
        // gigabytes in the seconds a shed takes, so it is in the message and not in the check
        if (gave > (256ull << 20) && free_after + gave / 2 < free_before + gave) {
            fprintf(stderr,
                    "child: shed %.1f GiB of blocks and %s gave back %.1f GiB (MemAvailable moved by %.1f GiB)\n",
                    gave / (1024.0 * 1024 * 1024), path2,
                    (free_after > free_before ? free_after - free_before : 0) / (1024.0 * 1024 * 1024),
                    (avail_after > avail_before ? avail_after - avail_before : 0) / (1024.0 * 1024 * 1024));
            return 93;
        }

        return 0;
    }

    // a shed in a region of its own. The parent's region has been through ten other cases, so "what is left after
    // a shed" would be a fact about those cases; here it is a fact about the four things put in
    if (!strcmp(role, "shed")) {
        const char * path2 = getenv("SHM_TEST_SHED_PATH");
        if (!path2) {
            return 100;
        }

        std::string e2;
        // no budget and no floor: nothing sheds on its own here, so every byte that goes is this test asking
        if (!common_shared_ram::open(path2, 64ull << 20, e2, 0, 0)) {
            fprintf(stderr, "child: cannot open the shed region: %s\n", e2.c_str());
            return 101;
        }

        common_shared_ram * h = common_shared_ram::get();

        bool pinned = false;
        for (int i = 0; i < 200 && !pinned; ++i) {
            common_shared_ram::stats s;
            h->snapshot(s);
            pinned = s.locked + (8ull << 20) >= s.budget;
            if (!pinned) {
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
        }
        if (!pinned) {
            fprintf(stderr, "child: the region was never fully pinned\n");
            unlink(path2);
            return 102;
        }

        std::vector<uint8_t> blob(8ull << 20);
        fill(blob, 41);

        for (int i = 0; i < 3; ++i) {
            uint64_t hi, lo;
            const std::string name = "shed-record-" + std::to_string(i);
            key_of(name.c_str(), hi, lo);
            if (!h->publish(hi, lo, COMMON_SHM_MAIN, blob.data(), blob.size())) {
                fprintf(stderr, "child: record %d did not publish\n", i);
                unlink(path2);
                return 103;
            }
        }

        size_t cap_a = 0, cap_b = 0;
        uint8_t * slab_a = h->slab_alloc(8ull << 20, cap_a);
        uint8_t * slab_b = h->slab_alloc(8ull << 20, cap_b);
        if (!slab_a || !slab_b) {
            fprintf(stderr, "child: the two slabs did not allocate in a region holding 24 MiB of 64\n");
            unlink(path2);
            return 104;
        }

        // a slab a process is holding is leased, and a shed steps over it like over any other lease; what a shed
        // takes first is the slab that came back empty. Both halves are checked here: these two go, the leased
        // record below does not
        fill_n_from(slab_a, cap_a, 42);
        fill_n_from(slab_b, cap_b, 43);

        h->slab_return(slab_a, cap_a);
        h->slab_return(slab_b, cap_b);

        common_shared_ram::stats filled;
        h->snapshot(filled);
        if (filled.n_slabs != 2 || filled.n_entries != 5) {
            fprintf(stderr, "child: %zu slabs and %zu entries before the shed, expected 2 and 5\n",
                    filled.n_slabs, filled.n_entries);
            unlink(path2);
            return 112;
        }

        // published last so it is the newest thing on the list, and leased: a shed walks from the oldest end, and
        // this one is somebody reading it right now
        uint64_t khi, klo;
        key_of("shed-held", khi, klo);
        if (!h->publish(khi, klo, COMMON_SHM_MAIN, blob.data(), blob.size())) {
            fprintf(stderr, "child: the held record did not publish\n");
            unlink(path2);
            return 105;
        }

        common_shm_lease held;
        if (!h->hold(khi, klo, COMMON_SHM_MAIN, held)) {
            fprintf(stderr, "child: the held record is not there\n");
            unlink(path2);
            return 106;
        }

        common_shared_ram::stats before;
        h->snapshot(before);

        const size_t blocks_before = region_blocks(path2);

        // more than the region holds: the shed takes everything it is allowed to and stops by itself
        size_t runs = 0;
        const size_t freed = h->shed(48ull << 20, &runs);

        common_shared_ram::stats after;
        h->snapshot(after);

        const size_t blocks_after = region_blocks(path2);

        if (freed < (24ull << 20) || runs < 3) {
            fprintf(stderr, "child: shed %zu bytes in %zu runs\n", freed, runs);
            unlink(path2);
            return 107;
        }
        // every empty slab went, and the only entry left is the one under a lease
        if (after.n_slabs != 0 || after.n_entries != 1 || after.leased != 1) {
            fprintf(stderr, "child: %zu slabs and %zu entries left (%zu leased), expected 0 and 1 (1)\n",
                    after.n_slabs, after.n_entries, after.leased);
            unlink(path2);
            return 108;
        }
        // the pages, not just the index: munlock then punch is the only way to return a tmpfs page, and a shed
        // that left the blocks in place is a shed the host never sees
        if (blocks_after + (16ull << 20) > blocks_before || after.locked + (16ull << 20) > before.locked) {
            fprintf(stderr, "child: %.1f of %.1f MiB of blocks, %.1f of %.1f MiB locked, after giving back "
                    "%.1f MiB\n",
                    blocks_after / (1024.0 * 1024), blocks_before / (1024.0 * 1024),
                    after.locked / (1024.0 * 1024), before.locked / (1024.0 * 1024), freed / (1024.0 * 1024));
            unlink(path2);
            return 109;
        }

        // the lease held through all of it, with its bytes
        common_shm_lease again;
        const bool held_still = h->hold(khi, klo, COMMON_SHM_MAIN, again);
        const bool same = held_still && again.size == blob.size() && match(again.ptr, again.size, 41);
        if (held_still) {
            h->drop(again);
        }
        h->drop(held);

        if (!same) {
            fprintf(stderr, "child: a record under a lease was shed, or its bytes changed\n");
            unlink(path2);
            return 110;
        }

        // the host has room (this region has no budget and no floor), so the keeper pins what the shed let go. An
        // unpinned region is correct and 4x slower, and it should not stay that way once the pressure has passed
        bool repinned = false;
        for (int i = 0; i < 100 && !repinned; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));

            common_shared_ram::stats s;
            h->snapshot(s);
            repinned = s.locked + (8ull << 20) >= before.locked;
        }

        common_shared_ram::stats final;
        h->snapshot(final);

        unlink(path2);

        if (!repinned) {
            fprintf(stderr, "child: the keeper did not re-pin: %.1f MiB locked, was %.1f before the shed\n",
                    final.locked / (1024.0 * 1024), before.locked / (1024.0 * 1024));
            return 111;
        }

        return 0;
    }

    fprintf(stderr, "child: unknown role %s\n", role);
    return 92;
}

static int run_child(const char * role) {
    pid_t pid = fork();

    if (pid == 0) {
        setenv("SHM_TEST_ROLE", role, 1);
        setenv("SHM_TEST_PATH", region_path().c_str(), 1);

        if (!strcmp(role, "fault")) {
            setenv("LLAMA_SERVER_SHM_FAULT", "publish", 1);
            // the parent may name the size it wants the writer to die at; the default is the 2 MiB blob below
            if (getenv("LLAMA_SERVER_SHM_FAULT_MIB") == nullptr) {
                setenv("LLAMA_SERVER_SHM_FAULT_MIB", "1", 1);
            }
        }

        setenv("SHM_TEST_HOST_PATH", host_region_path().c_str(), 1);
        setenv("SHM_TEST_SHED_PATH", shed_region_path().c_str(), 1);

        char self[4096];
        const ssize_t n = readlink("/proc/self/exe", self, sizeof(self) - 1);
        if (n <= 0) {
            _exit(90);
        }
        self[n] = 0;

        execl(self, self, (char *) nullptr);
        _exit(91);
    }

    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {
        ;
    }

    if (WIFEXITED(status)) {
        return WEXITSTATUS(status);
    }
    return -1;
}

//
// the cases
//

static common_shared_ram * region = nullptr;

static void test_attach_and_budget() {
    SECTION("attach reports the budget it got");

    common_shared_ram::stats s;
    region->snapshot(s);

    CHECK(s.budget == REGION_MIB * 1024 * 1024, "budget %zu, expected %zu MiB", s.budget, REGION_MIB);
    CHECK(s.n_entries == 0, "%zu entries at attach", s.n_entries);
    CHECK(region->was_created(), "the test should have created the file");
    printf("ok\n");
}

static void test_publish_read() {
    SECTION("publish, lease, read back, drop");

    uint64_t hi, lo;
    key_of("main-record", hi, lo);

    std::vector<uint8_t> blob(3ull << 20);
    fill(blob, 7);

    CHECK(region->publish(hi, lo, COMMON_SHM_MAIN, blob.data(), blob.size()), "publish failed");

    common_shm_lease ls;
    CHECK(region->hold(hi, lo, COMMON_SHM_MAIN, ls), "the entry is not there after a publish");
    CHECK(ls.size == blob.size(), "read back %zu of %zu bytes", ls.size, blob.size());
    CHECK(match(ls.ptr, ls.size, 7), "the payload came back different");

    // a miss on a kind that was never published is a miss, not a crash
    common_shm_lease other;
    CHECK(!region->hold(hi, lo, COMMON_SHM_CKPT, other), "an unpublished kind answered");

    region->drop(ls);

    common_shared_ram::stats s;
    region->snapshot(s);
    CHECK(s.published == 1, "%llu publishes", (unsigned long long) s.published);
    CHECK(s.n_entries == 1, "%zu entries", s.n_entries);
    CHECK(s.leased == 0, "%zu entries still leased after the drop", s.leased);
    printf("ok\n");
}

// the batched lookup a grouped restore plans with: one record's whole group list, one lock, no lease taken. The
// properties the restore leans on are that the answer is per key, that another kind is a miss (a row group and a
// checkpoint state are the same shape and must never answer for each other), and that asking is not reading - a
// lookup that counted a hit would make the [shm] line claim a restore that went to the disk
static void test_holds_a_whole_list() {
    SECTION("holds() answers a list, by kind, and leases nothing");

    uint64_t h[4], l[4];

    for (int i = 0; i < 4; ++i) {
        const std::string name = std::string("rows-") + (char) ('a' + i);
        key_of(name.c_str(), h[i], l[i]);
    }

    std::vector<uint8_t> blob(4096);
    fill(blob, 3);

    common_shared_ram::stats start;
    region->snapshot(start);

    // three of the four keys parked and the fourth left out, which is the shape of a record whose groups are part
    // in the region and part on the disk
    for (int i = 0; i < 3; ++i) {
        CHECK(region->publish(h[i], l[i], COMMON_SHM_ROWS, blob.data(), blob.size()), "publish %d failed", i);
    }

    // the same bytes under the draft's kind, so the next two checks say something about kinds and not about keys
    CHECK(region->publish(h[3], l[3], COMMON_SHM_ROWS_DFT, blob.data(), blob.size()), "draft publish failed");

    common_shared_ram::stats before;
    region->snapshot(before);

    std::vector<uint8_t> have(4, 9);

    const size_t got = region->holds(h, l, 4, COMMON_SHM_ROWS, have.data());

    CHECK(got == 3, "holds() answered %zu of the 4 keys, 3 were parked", got);
    CHECK(have[0] == 1 && have[1] == 1 && have[2] == 1 && have[3] == 0,
          "the mask says %d %d %d %d: the three parked keys and the one that is not",
          (int) have[0], (int) have[1], (int) have[2], (int) have[3]);

    const size_t got_dft = region->holds(h, l, 4, COMMON_SHM_ROWS_DFT, have.data());

    CHECK(got_dft == 1, "the draft kind answered %zu entries, one was published under it", got_dft);
    CHECK(have[3] == 1 && have[0] == 0, "the draft mask says %d %d, one published and none under this kind",
          (int) have[3], (int) have[0]);

    common_shared_ram::stats after;
    region->snapshot(after);

    CHECK(after.hits == before.hits && after.misses == before.misses,
          "a lookup counted as a read: hits %llu -> %llu, misses %llu -> %llu",
          (unsigned long long) before.hits, (unsigned long long) after.hits,
          (unsigned long long) before.misses, (unsigned long long) after.misses);
    CHECK(after.leased == before.leased, "%zu entries leased after the lookups, %zu before: a lookup holds nothing",
          after.leased, before.leased);

    // an empty list and a null one are nothing rather than a crash: a record whose every window held no rows plans
    // nothing, and a probe asks about one before it knows that
    CHECK(region->holds(h, l, 0, COMMON_SHM_ROWS, have.data()) == 0, "an empty list answered with entries");
    CHECK(region->holds(nullptr, nullptr, 1, COMMON_SHM_ROWS, have.data()) == 0, "a null list answered");

    // take them back: the cases after this one assert on the region's byte and entry totals, and four 4 KiB
    // publishes left here read as a budget bug in someone else's section
    for (int i = 0; i < 4; ++i) {
        region->remove(h[i], l[i], i < 3 ? COMMON_SHM_ROWS : COMMON_SHM_ROWS_DFT);
    }

    common_shared_ram::stats clean;
    region->snapshot(clean);

    CHECK(clean.used == start.used && clean.n_entries == start.n_entries,
          "%zu bytes and %zu entries after the cleanup, %zu and %zu before the case",
          clean.used, clean.n_entries, start.used, start.n_entries);

    printf("ok\n");
}

static void test_replace_and_remove() {
    SECTION("a replacement replaces, a removal removes");

    uint64_t hi, lo;
    key_of("replaced", hi, lo);

    std::vector<uint8_t> a(1024), b(4096);
    fill(a, 1);
    fill(b, 2);

    CHECK(region->publish(hi, lo, COMMON_SHM_MAIN, a.data(), a.size()), "first publish failed");
    CHECK(region->publish(hi, lo, COMMON_SHM_MAIN, b.data(), b.size()), "replacement failed");

    common_shm_lease ls;
    CHECK(region->hold(hi, lo, COMMON_SHM_MAIN, ls), "nothing after the replacement");
    CHECK(ls.size == b.size(), "%zu bytes, expected the replacement's %zu", ls.size, b.size());
    CHECK(match(ls.ptr, ls.size, 2), "the old payload is still what a reader gets");
    region->drop(ls);

    region->remove(hi, lo, COMMON_SHM_MAIN);

    common_shm_lease gone;
    CHECK(!region->hold(hi, lo, COMMON_SHM_MAIN, gone), "the entry survived a remove");

    common_shared_ram::stats s;
    region->snapshot(s);
    // the only entry left is the 3 MiB one from the last section, and its run is 2 MiB-rounded: rounding is
    // part of the budget, so 3 MiB of payload holds 4 MiB of the region
    CHECK(s.used == 4ull << 20, "%zu bytes held, expected the 3 MiB record rounded up to 4 MiB", s.used);
    CHECK(s.n_entries == 1, "%zu entries, expected the one record the remove left", s.n_entries);
    printf("ok\n");
}

static void test_budget_and_lru() {
    SECTION("the budget holds and the oldest record gives way");

    const size_t blob_n = 4ull << 20;

    std::vector<uint8_t> blob(blob_n);
    fill(blob, 5);   // a pattern, so "the leased bytes did not change" is a real check and not a byte compare

    // 20 x 4 MiB into 64 MiB: the region cannot hold them all, and it must not hold more than 64 either
    for (int i = 0; i < 20; ++i) {
        uint64_t hi, lo;
        const std::string name = "fill-" + std::to_string(i);
        key_of(name.c_str(), hi, lo);

        CHECK(region->publish(hi, lo, COMMON_SHM_MAIN, blob.data(), blob.size()), "publish %d failed", i);

        common_shared_ram::stats s;
        region->snapshot(s);
        CHECK(s.used <= s.budget, "used %zu over budget %zu after publish %d", s.used, s.budget, i);
    }

    common_shared_ram::stats s;
    region->snapshot(s);

    CHECK(s.evicted > 0, "nothing was evicted to fit 80 MiB into 64 MiB");

    // the newest is still readable; the oldest is the one that went
    uint64_t hi_new, lo_new, hi_old, lo_old;
    key_of("fill-19", hi_new, lo_new);
    key_of("fill-0",  hi_old, lo_old);

    common_shm_lease newest;
    CHECK(region->hold(hi_new, lo_new, COMMON_SHM_MAIN, newest), "the newest record is not there");
    region->drop(newest);

    common_shm_lease oldest;
    CHECK(!region->hold(hi_old, lo_old, COMMON_SHM_MAIN, oldest), "the oldest record should have been evicted");

    // a read keeps an entry alive: evicting around a lease is the difference between a miss and a torn read
    common_shm_lease held;
    key_of("fill-19", hi_new, lo_new);
    CHECK(region->hold(hi_new, lo_new, COMMON_SHM_MAIN, held), "cannot lease the newest record");

    // 24 MiB, not 40: the leased entry sits between the freed runs, and the biggest single run left after
    // everything else has been evicted is over half of 58 MiB - an ask bigger than that is a fragmentation
    // question, not an eviction one. What matters here is that the lease survives and the budget holds
    std::vector<uint8_t> big(24ull << 20, 0x33);
    uint64_t hi_big, lo_big;
    key_of("filler-big", hi_big, lo_big);
    CHECK(region->publish(hi_big, lo_big, COMMON_SHM_MAIN, big.data(), big.size()), "the 24 MiB publish failed");

    common_shared_ram::stats after;
    region->snapshot(after);
    CHECK(after.used <= after.budget, "used %zu over budget %zu after a 24 MiB publish", after.used, after.budget);

    common_shm_lease again;
    CHECK(region->hold(hi_new, lo_new, COMMON_SHM_MAIN, again), "an entry under a lease was evicted");
    CHECK(match(again.ptr, again.size, 5) && again.size == blob_n, "the leased entry's bytes changed under it");

    region->drop(again);
    region->drop(held);
    printf("ok\n");
}

static void test_nothing_fits() {
    SECTION("a blob bigger than the region is refused, not fatal");

    uint64_t hi, lo;
    key_of("too-big", hi, lo);

    std::vector<uint8_t> blob(128ull << 20, 0x11);

    CHECK(!region->publish(hi, lo, COMMON_SHM_MAIN, blob.data(), blob.size()), "a 128 MiB entry fit in 64 MiB");

    common_shared_ram::stats s;
    region->snapshot(s);
    CHECK(s.refused >= 1, "the refusal was not counted");
    printf("ok\n");
}

static void test_peer_reads() {
    SECTION("a second process reads and replaces the same entry");

    uint64_t hi, lo;
    key_of("peer-record", hi, lo);

    std::vector<uint8_t> blob(3ull << 20);
    fill(blob, 7);
    CHECK(region->publish(hi, lo, COMMON_SHM_MAIN, blob.data(), blob.size()), "seed publish failed");

    const int rc = run_child("read");
    CHECK(rc == 0, "the peer exited %d", rc);

    // and the parent sees the peer's replacement, from its own mapping
    common_shm_lease ls;
    CHECK(region->hold(hi, lo, COMMON_SHM_MAIN, ls), "the peer's entry is not visible here");
    CHECK(ls.size == 3ull << 20 && match(ls.ptr, ls.size, 11), "the parent still reads its own version");
    region->drop(ls);
    printf("ok\n");
}

static void test_killed_writer() {
    SECTION("a writer killed mid-publish leaves nothing readable");

    uint64_t hi, lo;
    key_of("killed-writer", hi, lo);

    common_shared_ram::stats before;
    region->snapshot(before);

    const int rc = run_child("fault");
    CHECK(rc == 70, "the faulted writer exited %d, expected 70 (_exit from the fault hook)", rc);

    common_shm_lease ls;
    CHECK(!region->hold(hi, lo, COMMON_SHM_MAIN, ls), "half a payload is readable after the writer died");

    // the reap is what notices: an attach's own recover() and the next lock owner both do it
    region->recover();

    common_shared_ram::stats after;
    region->snapshot(after);
    CHECK(after.torn >= 1, "the torn entry was not counted (torn %llu)", (unsigned long long) after.torn);
    CHECK(after.used == before.used, "%zu bytes held after the reap, was %zu before", after.used, before.used);

    // the name is free again: a later writer is not blocked by a dead one's half-written entry
    std::vector<uint8_t> blob(2ull << 20, 0x44);
    CHECK(region->publish(hi, lo, COMMON_SHM_MAIN, blob.data(), blob.size()), "the key stayed taken by the dead writer");
    region->remove(hi, lo, COMMON_SHM_MAIN);
    printf("ok\n");
}

static void test_a_dead_writers_run_comes_back() {
    SECTION("the room a killed writer left half-copied is room the next publish gets");

    // 48 MiB under a lease: eviction may not touch it, so the room left in a 64 MiB region is only what the torn
    // run holds. That is the shape of a region that a crash has filled - it looks full and holds nothing readable
    std::vector<uint8_t> keep(48ull << 20);
    fill(keep, 0x21);
    uint64_t hi_k, lo_k;
    key_of("crash-floor", hi_k, lo_k);
    CHECK(region->publish(hi_k, lo_k, COMMON_SHM_MAIN, keep.data(), keep.size()), "the 48 MiB publish failed");

    common_shm_lease lease;
    CHECK(region->hold(hi_k, lo_k, COMMON_SHM_MAIN, lease), "cannot lease the entry that fills the region");

    // a child dies 7 MiB into an 8 MiB publish: its run is allocated and half written, it is in no LRU because it
    // never went visible, and the eviction walks the LRU - so nothing in the region can take those bytes back
    setenv("SHM_TEST_FAULT_KEY", "crash-torn", 1);
    setenv("SHM_TEST_FAULT_MIB", "8", 1);
    setenv("LLAMA_SERVER_SHM_FAULT_MIB", "7", 1);

    const int rc = run_child("fault");

    unsetenv("SHM_TEST_FAULT_KEY");
    unsetenv("SHM_TEST_FAULT_MIB");
    unsetenv("LLAMA_SERVER_SHM_FAULT_MIB");

    CHECK(rc == 70, "the faulted writer exited %d, expected 70", rc);

    uint64_t hi_t, lo_t;
    key_of("crash-torn", hi_t, lo_t);

    common_shm_lease torn;
    CHECK(!region->hold(hi_t, lo_t, COMMON_SHM_MAIN, torn), "half a payload is readable after the writer died");

    // the next publish of the size the dead one was making: the reap is the only thing that can have made the room
    std::vector<uint8_t> blob(8ull << 20);
    fill(blob, 0x55);
    uint64_t hi, lo;
    key_of("crash-after", hi, lo);
    CHECK(region->publish(hi, lo, COMMON_SHM_MAIN, blob.data(), blob.size()),
            "the region stayed full of a crash: the dead writer's run was never reclaimed");

    common_shm_lease got;
    CHECK(region->hold(hi, lo, COMMON_SHM_MAIN, got), "the publish that landed is not readable");
    CHECK(got.size == blob.size() && match(got.ptr, got.size, 0x55), "the entry that landed is not the one written");
    region->drop(got);

    region->remove(hi, lo, COMMON_SHM_MAIN);
    region->drop(lease);
    region->remove(hi_k, lo_k, COMMON_SHM_MAIN);
    printf("ok\n");
}

static void test_dead_reader() {
    SECTION("a lease out of a process that died is dropped by the reap");

    uint64_t hi, lo;
    key_of("leased-record", hi, lo);

    std::vector<uint8_t> blob(1024, 0x77);
    CHECK(region->publish(hi, lo, COMMON_SHM_MAIN, blob.data(), blob.size()), "publish failed");

    common_shared_ram::stats before;
    region->snapshot(before);

    const int rc = run_child("hold");
    CHECK(rc == 0, "the reader exited %d", rc);

    region->recover();

    common_shared_ram::stats after;
    region->snapshot(after);
    CHECK(after.reaped >= 1, "the dead attach was not reaped (reaped %llu)", (unsigned long long) after.reaped);

    // the bytes stay (the file below still has them) and the region can take the entry back
    common_shm_lease ls;
    CHECK(region->hold(hi, lo, COMMON_SHM_MAIN, ls), "a dead reader's entry was dropped with its lease");
    region->drop(ls);

    region->remove(hi, lo, COMMON_SHM_MAIN);
    printf("ok\n");
}

static void test_slabs_cross() {
    SECTION("a slab given back is taken by the peer, same pages");

    size_t cap = 0;
    uint8_t * p = region->slab_alloc(4ull << 20, cap);
    CHECK(p != nullptr, "no slab from a 64 MiB region");
    CHECK(cap >= 4ull << 20, "slab cap %zu under the 4 MiB ask", cap);
    CHECK(region->contains(p), "a region slab is not inside the region");

    fill_n_from(p, 4ull << 20, 21);

    region->slab_return(p, cap);

    common_shared_ram::stats mid;
    region->snapshot(mid);
    CHECK(mid.n_slabs == 1, "%zu slabs published", mid.n_slabs);

    const int rc = run_child("slab");
    CHECK(rc == 0, "the peer exited %d (2=no slab, 3=cap, 4=wrong bytes, 5=no peer-slab counter)", rc);

    // and back again: the same run, now holding what the peer wrote into it
    size_t cap2 = 0;
    uint8_t * q = region->slab_take(4ull << 20, cap2);
    CHECK(q == p, "the slab came back at a different address (%p vs %p)", (void *) q, (void *) p);
    CHECK(q && match(q, 4ull << 20, 22), "the slab lost what the peer wrote into it");

    if (q) {
        region->slab_return(q, cap2);
    }
    printf("ok\n");
}

static void test_slabs_are_the_first_to_go() {
    SECTION("an empty slab gives way before a record does");

    // fill the region with records, then take and return slabs until the region is nearly full, then ask for
    // a slab bigger than what is left: it must come out of the slabs, not out of the records
    std::vector<uint8_t> blob(4ull << 20, 0x22);
    for (int i = 0; i < 8; ++i) {
        uint64_t hi, lo;
        const std::string name = "keep-" + std::to_string(i);
        key_of(name.c_str(), hi, lo);
        region->publish(hi, lo, COMMON_SHM_MAIN, blob.data(), blob.size());
    }

    std::vector<uint8_t *> slabs;
    for (int i = 0; i < 6; ++i) {
        size_t cap = 0;
        uint8_t * s = region->slab_alloc(4ull << 20, cap);
        if (s) {
            slabs.push_back(s);
        }
    }

    for (auto * s : slabs) {
        region->slab_return(s, 4ull << 20);
    }

    common_shared_ram::stats before;
    region->snapshot(before);

    size_t cap = 0;
    uint8_t * big = region->slab_alloc(12ull << 20, cap);
    CHECK(big != nullptr, "no slab, and the records were not touched either");

    common_shared_ram::stats after;
    region->snapshot(after);

    int kept = 0;
    for (int i = 0; i < 8; ++i) {
        uint64_t hi, lo;
        const std::string name = "keep-" + std::to_string(i);
        key_of(name.c_str(), hi, lo);

        common_shm_lease ls;
        if (region->hold(hi, lo, COMMON_SHM_MAIN, ls)) {
            kept++;
            region->drop(ls);
        }
    }

    // the slab ask is 12 MiB and the region is 64: the records are 32 MiB and the slabs 24, so the slab has
    // to be served out of the slabs with every record still readable
    CHECK(kept == 8, "%d of 8 records survived a slab allocation that had 24 MiB of slabs to eat", kept);
    CHECK(after.evicted >= before.evicted, "the eviction counter went backwards");

    if (big) {
        region->slab_return(big, cap);
    }
    printf("ok\n");
}

//
// the host budget
//

static void test_private_bytes_count() {
    SECTION("a process's private bytes count against the host budget");

    common_shared_ram::stats before;
    region->snapshot(before);

    // the two figures the tier is responsible for and the region cannot see on its own: the slabs the state-buffer
    // pool had to map for itself, and the server's sequence copies. On the box this was designed for, the day
    // MemAvailable hit 11 GiB, those two were 30 GiB and 20 GiB in one replica
    region->set_private(common_shared_ram::COMMON_SHM_PRIVATE_POOL, 1ull << 30);
    region->set_private(common_shared_ram::COMMON_SHM_PRIVATE_COPIES, 512ull << 20);

    common_shared_ram::stats with;
    region->snapshot(with);

    CHECK(with.private_pool == 1ull << 30, "the pool figure came back %zu", with.private_pool);
    CHECK(with.private_copies == 512ull << 20, "the copies figure came back %zu", with.private_copies);
    CHECK(with.host_used == before.host_used + (1ull << 30) + (512ull << 20),
            "host_used went from %.1f to %.1f GiB, expected %.1f",
            before.host_used / (1024.0 * 1024 * 1024), with.host_used / (1024.0 * 1024 * 1024),
            (before.host_used + (1ull << 30) + (512ull << 20)) / (1024.0 * 1024 * 1024));

    // and back to nothing. A process that stops holding them must stop being charged for them, or the keeper
    // sheds against a footprint that is not there
    region->set_private(common_shared_ram::COMMON_SHM_PRIVATE_POOL, 0);
    region->set_private(common_shared_ram::COMMON_SHM_PRIVATE_COPIES, 0);

    common_shared_ram::stats after;
    region->snapshot(after);
    CHECK(after.host_used == before.host_used, "host_used stayed at %.1f GiB after both reports went to zero",
            after.host_used / (1024.0 * 1024 * 1024));

    printf("ok\n");
}

static void test_shed_gives_pages_back() {
    SECTION("a shed takes the slabs, skips a lease, returns the pages");

    // in a child with a region of its own: the parent's region has been through ten other cases, and what a shed
    // leaves behind is a fact about what was in it
    const int rc = run_child("shed");

    CHECK(rc == 0, "the shed child exited %d", rc);

    unlink(shed_region_path().c_str());

    printf("%s\n", rc == 0 ? "ok" : "FAILED");
}

static void test_host_budget_keeper() {
    SECTION("the keeper sheds to the host budget in another process");

    // a process of its own with a region of its own: the keeper is a thread, and the figures it reads
    // (MemAvailable, the file's blocks) are the machine's, so this runs where nothing else is moving them
    const int rc = run_child("host");

    CHECK(rc == 0, "the host-budget child exited %d", rc);

    unlink(host_region_path().c_str());

    printf("%s\n", rc == 0 ? "ok" : "FAILED");
}

int main(int argc, char ** argv) {
    (void) argc;
    (void) argv;

    if (getenv("SHM_TEST_ROLE")) {
        return child_body();
    }

    unlink(region_path().c_str());

    std::string err;
    // no host budget and no floor for the region these other cases run against: the keeper would otherwise shed
    // whatever the box's MemAvailable happened to be doing while the rest of the test was reading it
    if (!common_shared_ram::open(region_path(), REGION_MIB * 1024 * 1024, err, 0, 0)) {
        printf("cannot open the test region: %s\n", err.c_str());
        return 1;
    }

    region = common_shared_ram::get();

    test_attach_and_budget();
    test_publish_read();
    test_holds_a_whole_list();
    test_replace_and_remove();
    test_budget_and_lru();
    test_nothing_fits();
    test_peer_reads();
    test_killed_writer();
    test_a_dead_writers_run_comes_back();
    test_dead_reader();
    test_slabs_cross();
    test_slabs_are_the_first_to_go();
    test_private_bytes_count();
    test_shed_gives_pages_back();
    test_host_budget_keeper();

    printf("%s: %d checks, %d failed\n", n_failed ? "FAILED" : "passed", n_checks, n_failed);

    unlink(region_path().c_str());
    unlink(host_region_path().c_str());
    unlink(shed_region_path().c_str());

    return n_failed ? 1 : 0;
}

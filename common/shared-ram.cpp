// [shared-ram] the region behind --cache-ram-shared: a tmpfs file mapped MAP_SHARED by every replica on the
// host, with its own index in the first megabyte. See shared-ram.h for the measurements that picked it.
//
// The rules the whole file follows:
//
//   - nothing here is the only copy of anything. A record publishes its sections after its file has landed,
//     so losing an entry costs a disk read. A slab holds no data at all and is the first thing evicted.
//   - a published entry is immutable. A writer copies the payload, then publishes; a reader takes a lease and
//     copies out with no lock. Replacement drops the old entry instead of rewriting it.
//   - the entry table is the truth and everything that indexes it is derived from it: the free-run list, the
//     LRU chain, the hash chains and the byte counters are rebuilt from the table after a process died
//     holding the lock, so a crash in the middle of an update costs a rebuild and not the region.

#include "shared-ram.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cstdarg>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <chrono>
#include <vector>

#include <fcntl.h>
#include <pthread.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef __linux__
#include <linux/falloc.h>   // FALLOC_FL_PUNCH_HOLE: the only way to hand a tmpfs page back to the host
#endif

namespace {

const uint32_t SHM_MAGIC        = 0x4C534852;   // "LSHR"
const uint32_t SHM_VERSION      = 1;

const size_t   SHM_PAGE         = 4096;
const size_t   SHM_HUGE         = 2ull << 20;   // the payload starts here, so a big run can get a huge page
const size_t   SHM_PAYLOAD_OFF  = SHM_HUGE;

const uint32_t SHM_BUCKETS      = 1024;
const uint32_t SHM_ENTRY_SLOTS  = 4096;
const uint32_t SHM_RUN_SLOTS    = 4096;
const uint32_t SHM_ATTACH_SLOTS = 8;            // one host, a handful of replicas

const uint32_t SHM_F_USED       = 1u << 0;
const uint32_t SHM_F_DROPPED    = 1u << 1;      // renamed away: the bytes go with the last lease
const uint32_t SHM_F_LRU        = 1u << 2;      // on the LRU list, so an unlink knows whether it has work
const size_t SHM_LOCK_CHUNK     = 128ull << 20; // mlock measured 428-501 ms per GiB: this is a thread's work
const size_t SHM_REG_CHUNK      = 1ull << 30;   // the driver took 47-404 ms for 1 GiB

// the host watch. The host's numbers move on a scale of seconds, so a second is enough resolution to catch a
// conversation filling the machine, and cheap enough to run forever
const size_t SHM_KEEP_INTERVAL_MS = 1000;
// bytes reclaimed per hold of the shared lock: the punch happens under it (a run must not be handed to a peer
// between the free and the punch) and two replicas should not wait a second on one shed
const size_t SHM_SHED_CHUNK       = 1ull << 30;
// re-pin only once the host has this much room above the floor, or the keeper sheds the same bytes and takes
// them back on the next pass
const size_t SHM_RELOCK_MARGIN    = 4ull << 30;
// a shortfall that cannot be met is said once in a while, not once a second: a tier that is short because every
// entry it holds is leased has nothing to do about it, and a log line a second is how a real one gets missed
const size_t SHM_PRESS_LOG_INTERVAL_MS = 30000;
// the default MemAvailable floor. 25 GiB is the number from the box this tier was designed on; on a small host a
// quarter of its memory is the cap, so a 32 GiB machine sheds at 8 GiB instead of shedding from the first publish
const size_t SHM_HOST_FLOOR_MAX   = 25ull << 30;

} // namespace

//
// the region's layout. Named in shared-ram.h so the class can hold pointers into it; nothing outside this
// file reads these fields.
//

struct shm_attach {
    uint32_t pid;
    uint32_t _pad0;
    uint64_t start_time;      // field 22 of /proc/<pid>/stat: a pid on its own comes back around
    uint64_t attached_ms;

    // what this process holds outside the region that the host budget still counts: the state-buffer slabs it had
    // to map privately, and the server's sequence copies. Only the owner writes them, and a reap zeroes them with
    // the slot - which is what stops a crashed replica's 30 GiB from being charged to the host forever
    uint64_t private_pool;
    uint64_t private_copies;
};

struct shm_header {
    uint32_t magic;
    uint32_t version;
    uint32_t entry_slots;
    uint32_t run_slots;
    uint32_t buckets;
    uint32_t attach_slots;

    uint64_t budget;          // the file's bytes: the one number every process agrees on
    uint64_t payload_off;
    uint64_t generation;      // who created it, for the log
    uint64_t created_ms;

    uint64_t used_bytes;      // run bytes held by entries, published or in flight
    uint64_t n_entries;

    uint32_t lru_head;        // 1-based index into the entry table, 0 = nil; head is the newest
    uint32_t lru_tail;
    uint32_t runs_head;       // 1-based index into the run table
    uint32_t n_free_runs;

    uint64_t recoveries;
    uint32_t reaped;
    uint32_t torn;
    uint32_t _pad1;

    // [host budget] the region's size bounds the region; these bound the machine. One number for every process,
    // laid down by the first process that names it and logged by any that names a different one
    uint64_t host_budget;     // region runs plus every process's private buffers; 0 = the region's size alone
    uint64_t host_floor;      // MemAvailable below this and the tier sheds to disk
    uint64_t shed_events;     // pressure checks that took something
    uint64_t shed_bytes;      // bytes handed back to the host
    uint32_t host_limits_set; // bit 0: a budget has been named, bit 1: a floor has. Zero in either means off, so
                              // the region needs to know which question was already answered
    uint32_t _pad2;

    pthread_mutex_t lock;     // PROCESS_SHARED | ROBUST: held for the index, never for a payload copy

    shm_attach attach[SHM_ATTACH_SLOTS];
};

struct shm_entry {
    uint64_t key_hi;
    uint64_t key_lo;

    uint32_t kind;
    uint32_t flags;

    uint64_t size;            // payload bytes
    uint64_t cap;             // run bytes, 2 MiB-rounded for a big one so it can sit on a huge page
    uint64_t off;             // in region bytes, never a pointer: a peer maps this file at another address

    uint64_t seq;             // odd = the payload is not the entry's yet, so no reader may look at it

    int64_t  refs;            // leases out: no free and no rewrite while one is held
    uint64_t t_used;          // ms, the LRU's clock

    uint32_t owner_pid;
    uint32_t owner_slot;      // the attach slot, so a reap cannot be fooled by a recycled pid
    uint32_t hash_next;
    uint32_t lru_prev;
    uint32_t lru_next;

    uint32_t rsvd[9];
};

struct shm_run {
    uint64_t off;
    uint64_t len;
    uint32_t next;            // 1-based run index, 0 = nil; the list is kept sorted by off
    uint32_t _pad[2];
};

static_assert(sizeof(shm_entry) == 128, "entry slots are 128 bytes");
static_assert(sizeof(shm_run)   == 32,  "run slots are 32 bytes");
static_assert(sizeof(shm_header) <= SHM_PAGE, "the header fits in its page");

namespace {

// buckets, then entries, then runs: all of it inside the first 2 MiB, so the payload starts aligned
const size_t SHM_BUCKETS_OFF = SHM_PAGE;
const size_t SHM_ENTRIES_OFF = SHM_BUCKETS_OFF + (size_t) SHM_BUCKETS * 4;
const size_t SHM_RUNS_OFF    = SHM_ENTRIES_OFF + (size_t) SHM_ENTRY_SLOTS * sizeof(shm_entry);

static_assert(SHM_RUNS_OFF + (size_t) SHM_RUN_SLOTS * sizeof(shm_run) <= SHM_PAYLOAD_OFF,
              "the index fits below the payload");

uint64_t now_ms() {
    return (uint64_t) ggml_time_ms();
}

size_t align_up(size_t n, size_t a) {
    return (n + a - 1) / a * a;
}

// MemTotal and MemAvailable from /proc/meminfo, in bytes; 0 for either when the file cannot be read. One pass for
// both, because the keeper wants them together and the file is small
void meminfo(size_t & total_out, size_t & available_out) {
    total_out = available_out = 0;

    FILE * f = fopen("/proc/meminfo", "r");
    if (!f) {
        return;
    }

    char line[256];
    while (fgets(line, sizeof(line), f)) {
        unsigned long long kb = 0;

        if (sscanf(line, "MemTotal: %llu kB", &kb) == 1) {
            total_out = (size_t) kb * 1024ull;
        } else if (sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
            available_out = (size_t) kb * 1024ull;
        }

        if (total_out && available_out) {
            break;
        }
    }

    fclose(f);
}

// a run of a megabyte-scale blob is 2 MiB-aligned and 2 MiB-rounded so it can sit on a huge page (this box
// runs THP=madvise, so only an aligned, madvised range gets one); a small blob takes 64 bytes
size_t run_align(size_t n) {
    return n >= SHM_HUGE ? SHM_HUGE : 64;
}

// the process's start time, so a reap can tell our pid from the pid somebody else had last week
uint64_t proc_start_time(pid_t pid) {
    char path[64];
    snprintf(path, sizeof(path), "/proc/%d/stat", (int) pid);

    FILE * f = fopen(path, "r");
    if (!f) {
        return 0;
    }

    char buf[4096];
    const size_t n = fread(buf, 1, sizeof(buf) - 1, f);
    fclose(f);
    buf[n] = 0;

    // the comm field is in parentheses and can hold anything, spaces included: count from the last one
    char * close_paren = strrchr(buf, ')');
    if (!close_paren) {
        return 0;
    }

    // field 3 is the byte after the closing paren, and the start time is field 22: nineteen separators on.
    // Twenty lands on field 23 (the virtual size), which changes while a process lives and would let a reap
    // call a running peer dead and drop the leases it is reading by
    const char * p = close_paren + 2;
    for (int i = 0; i < 19 && *p; ++i) {
        p = strchr(p, ' ');
        if (!p) {
            return 0;
        }
        ++p;
    }

    return (uint64_t) strtoull(p, nullptr, 10);
}

void log_line(const char * fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "[shm] ");
    vfprintf(stderr, fmt, ap);
    fprintf(stderr, "\n");
    va_end(ap);
}

// test hook: LLAMA_SERVER_SHM_FAULT=publish kills the process between the copy into the region and the
// publish, so "what does a killed writer leave" is a tested case and not an unlucky one. The MiB threshold
// picks which publish dies, so the small ones can still land.
void fault_after_copy(size_t n) {
    static const char * fault = std::getenv("LLAMA_SERVER_SHM_FAULT");

    static const size_t after = (size_t) (std::getenv("LLAMA_SERVER_SHM_FAULT_MIB")
            ? std::strtoull(std::getenv("LLAMA_SERVER_SHM_FAULT_MIB"), nullptr, 10) : 0) << 20;

    if (fault && strstr(fault, "publish") != nullptr && n >= after) {
        fprintf(stderr, "[shm] fault: dying after a %zu byte copy, before publishing it\n", n);
        fflush(stderr);
        _exit(70);
    }
}

} // namespace

//
// the singleton
//
// Leaked on purpose: a payload that outlives main hands its slab back through the pool, and a region that
// had already unmapped would be the thing it wrote to.
common_shared_ram * common_shared_ram::inst = nullptr;

common_shared_ram * common_shared_ram::get() {
    return inst;
}

common_shared_ram::~common_shared_ram() {
    // the keeper touches the mapping, so it goes before the mapping does
    keep_running = false;
    if (keeper.joinable()) {
        keeper.join();
    }

    if (base) {
        munlock(base, size);
        munmap(base, size);
        base = nullptr;
    }
    if (fd >= 0) {
        close(fd);
        fd = -1;
    }
}

void common_shared_ram::hash(const void * data, size_t n, uint64_t & key_hi, uint64_t & key_lo) {
    // two FNV-1a passes over the same bytes with different initial values. Nothing here is defended against
    // an attacker; the point is that two processes hashing the same string agree, in one pass and cheaply
    uint64_t a = 1469598103934665603ull;
    uint64_t b = 0x9e3779b97f4a7c15ull;

    const uint8_t * p = (const uint8_t *) data;
    for (size_t i = 0; i < n; ++i) {
        a = (a ^ p[i]) * 1099511628211ull;

        b = (b + p[i]) * 0x100000001b3ull;
        b = (b << 13) | (b >> 51);
    }

    key_hi = a ^ (uint64_t) n * 0x9ddfea08eb382d69ull;
    key_lo = b + 0xcbf29ce484222325ull;
}

//
// attach
//

bool common_shared_ram::open(const std::string & spec, size_t budget, std::string & err,
                             size_t host_budget, long long host_floor) {
    if (inst && inst->base) {
        return true;    // already attached: this is the same server asking twice
    }

    if (spec.empty()) {
        err = "no region given";
        return false;
    }

    std::string path = spec[0] == '/' ? spec : "/dev/shm/llama-" + spec;

    const int fd = ::open(path.c_str(), O_RDWR | O_CREAT, 0600);
    if (fd < 0) {
        err = "cannot open " + path + ": " + strerror(errno);
        return false;
    }

    // size, layout check and header write under a file lock: two replicas starting at once must not both
    // decide the region is empty and both lay it out
    if (flock(fd, LOCK_EX) != 0) {
        err = "cannot lock " + path + ": " + strerror(errno);
        close(fd);
        return false;
    }

    struct stat st;
    if (fstat(fd, &st) != 0) {
        err = "cannot stat " + path + ": " + strerror(errno);
        close(fd);
        return false;
    }

    bool created = false;
    if (st.st_size == 0) {
        if (budget < SHM_PAYLOAD_OFF + SHM_HUGE) {
            // a file nobody has sized and a process that asked for nothing. Two of those would each lay the region
            // out at their own size, and the second one's offsets would be read as the first one's payload
            err = path + " is a new region and no size was given: set --cache-ram-shared-mib";
            close(fd);
            return false;
        }

        if (ftruncate(fd, (off_t) budget) != 0) {
            err = "cannot size " + path + " to " + std::to_string(budget) + " bytes: " + strerror(errno);
            close(fd);
            return false;
        }
        st.st_size = (off_t) budget;
        created    = true;
    }

    if ((size_t) st.st_size < SHM_PAYLOAD_OFF + SHM_HUGE) {
        err = path + " is " + std::to_string((size_t) st.st_size) + " bytes, too small to hold a region index";
        close(fd);
        return false;
    }

    void * base = mmap(nullptr, st.st_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (base == MAP_FAILED) {
        err = "cannot map " + path + ": " + strerror(errno);
        close(fd);
        return false;
    }

    auto * hdr = (shm_header *) base;

    common_shared_ram * r = new common_shared_ram();
    r->base    = base;
    r->fd      = fd;
    r->size    = (size_t) st.st_size;
    r->created = created;
    r->path    = path;

    bool ok = true;

    if (created) {
        r->init_header((size_t) st.st_size);
    } else if (hdr->magic != SHM_MAGIC) {
        err = hdr->magic == 0
            ? path + " is a zero-filled file this process did not create - refusing to guess its size"
            : path + " is not a shared RAM region";
        ok = false;
    } else if (hdr->version != SHM_VERSION) {
        err = path + " is a version " + std::to_string(hdr->version) + " region, this build writes version "
            + std::to_string(SHM_VERSION);
        ok = false;
    } else if (hdr->entry_slots != SHM_ENTRY_SLOTS || hdr->run_slots != SHM_RUN_SLOTS
            || hdr->buckets != SHM_BUCKETS || hdr->payload_off != SHM_PAYLOAD_OFF) {
        // a peer that laid it out differently would write offsets this build reads wrong, and a wrong offset
        // in a shared region is another process's payload
        err = path + " was laid out differently by the process that created it";
        ok = false;
    }

    flock(fd, LOCK_UN);

    if (!ok) {
        munmap(base, st.st_size);
        close(fd);
        delete r;
        return false;
    }

    // the payload is the part worth a huge page, and madvise is per-mapping: every process asks for itself
    if (madvise((uint8_t *) base + SHM_PAYLOAD_OFF, (size_t) st.st_size - SHM_PAYLOAD_OFF, MADV_HUGEPAGE) != 0) {
        log_line("MADV_HUGEPAGE on %s failed: %s (continuing without huge pages)", path.c_str(), strerror(errno));
    }

    std::string slot_err;
    if (!r->attach_slot(slot_err)) {
        // a server that cannot take a lease must not start believing it has a RAM tier: it would go on
        // dropping its own copies on the assumption that the region is holding them
        err = slot_err;
        munmap(base, st.st_size);
        close(fd);
        delete r;
        return false;
    }

    inst = r;

    // the budget is one number for every process and the file is the only thing they can all see, so the file wins
    // and the difference is said out loud rather than quietly honoured: a replica that sized the tier for 64 GiB
    // and got 32 will evict twice as often as it expects, and that is worth a line at every start
    if (!created && budget > 0 && budget != r->size) {
        log_line("%s asked for %.1f GiB, the file is %.1f GiB - the file's size is the budget", path.c_str(),
                budget / (1024.0 * 1024 * 1024), r->size / (1024.0 * 1024 * 1024));
    }

    // the host limits live in the header, not in each process: the point of a host budget is that two replicas
    // cannot hold two different ideas of what the machine can spare. A region laid out for the first time gets the
    // default floor unless the operator named one; a region that already exists has an answer for both questions,
    // and this process's job is to say so if it disagrees
    if (created && host_floor < 0) {
        size_t total = 0, avail = 0;
        meminfo(total, avail);

        host_floor = (long long) (total ? std::min(SHM_HOST_FLOOR_MAX, total / 4) : SHM_HOST_FLOOR_MAX);
    }

    r->set_host_limits(host_budget, host_floor);

    r->recover();
    r->start_keeper_thread();

    log_line("%s %s of %.1f GiB (%s)", path.c_str(), created ? "created" : "attached",
            r->size / (1024.0 * 1024 * 1024), created ? "this process laid it out" : "an existing region");

    return true;
}

void common_shared_ram::init_header(size_t bytes) {
    auto * hdr = (shm_header *) base;

    pthread_mutexattr_t attr;
    pthread_mutexattr_init(&attr);
    pthread_mutexattr_setpshared(&attr, PTHREAD_PROCESS_SHARED);
    // robust, not because crashes are expected, but because the alternative to a robust mutex is a server
    // that waits forever on a lock a killed neighbour left held
    pthread_mutexattr_setrobust(&attr, PTHREAD_MUTEX_ROBUST);
    pthread_mutex_init(&hdr->lock, &attr);
    pthread_mutexattr_destroy(&attr);

    hdr->lru_head    = 0;
    hdr->lru_tail    = 0;
    hdr->runs_head   = 0;
    hdr->n_free_runs = 0;
    hdr->used_bytes  = 0;
    hdr->n_entries   = 0;
    hdr->recoveries  = 0;
    hdr->reaped      = 0;
    hdr->torn        = 0;

    hdr->host_budget = 0;
    hdr->host_floor  = 0;
    hdr->shed_events = 0;
    hdr->shed_bytes  = 0;
    hdr->host_limits_set = 0;

    std::memset(buckets(), 0, (size_t) SHM_BUCKETS * 4);
    std::memset(entries(), 0, (size_t) SHM_ENTRY_SLOTS * sizeof(shm_entry));
    std::memset(runs(),    0, (size_t) SHM_RUN_SLOTS    * sizeof(shm_run));

    // the whole payload span as one free run
    run_insert_locked(SHM_PAYLOAD_OFF, bytes - SHM_PAYLOAD_OFF);

    // magic last: a peer that starts while this is going sees either nothing of a region or all of one
    hdr->magic        = SHM_MAGIC;
    hdr->version      = SHM_VERSION;
    hdr->entry_slots  = SHM_ENTRY_SLOTS;
    hdr->run_slots    = SHM_RUN_SLOTS;
    hdr->buckets      = SHM_BUCKETS;
    hdr->attach_slots = SHM_ATTACH_SLOTS;
    hdr->budget       = bytes;
    hdr->payload_off  = SHM_PAYLOAD_OFF;
    hdr->generation   = now_ms() ^ ((uint64_t) getpid() << 32);
    hdr->created_ms   = now_ms();
}

bool common_shared_ram::attach_slot(std::string & err) {
    auto * hdr = (shm_header *) base;

    lock();

    reap_dead_locked();

    for (uint32_t i = 0; i < SHM_ATTACH_SLOTS; ++i) {
        if (hdr->attach[i].pid != 0) {
            continue;
        }

        hdr->attach[i].pid         = (uint32_t) getpid();
        hdr->attach[i].start_time  = proc_start_time(getpid());
        hdr->attach[i].attached_ms = now_ms();

        my_slot = i + 1;

        unlock();
        return true;
    }

    unlock();

    err = path + " has " + std::to_string(SHM_ATTACH_SLOTS) + " live processes attached and none of them died";
    return false;
}

//
// the shared lock
//

void common_shared_ram::lock() const {
    const int rc = pthread_mutex_lock(&((shm_header *) base)->lock);

    if (rc == EOWNERDEAD) {
        // a process died holding it, mid-update. The index is rebuilt from the entry table before this
        // returns: handing a caller a half-updated index is how one bad crash turns into reading another
        // process's payload as your own
        recover_locked();
        pthread_mutex_consistent(&((shm_header *) base)->lock);
    }
}

void common_shared_ram::unlock() const {
    pthread_mutex_unlock(&((shm_header *) base)->lock);
}

//
// tables
//

uint32_t * common_shared_ram::buckets() const {
    return (uint32_t *) ((uint8_t *) base + SHM_BUCKETS_OFF);
}

shm_entry * common_shared_ram::entries() const {
    return (shm_entry *) ((uint8_t *) base + SHM_ENTRIES_OFF);
}

shm_run * common_shared_ram::runs() const {
    return (shm_run *) ((uint8_t *) base + SHM_RUNS_OFF);
}

uint32_t common_shared_ram::bucket_of(uint64_t key_hi, uint64_t key_lo) const {
    return (uint32_t) ((key_hi ^ (key_lo >> 17) ^ (key_lo * 0x9e3779b97f4a7c15ull)) % SHM_BUCKETS);
}

uint32_t common_shared_ram::find_locked(uint64_t key_hi, uint64_t key_lo, uint32_t kind, bool include_dropped) const {
    for (uint32_t idx = buckets()[bucket_of(key_hi, key_lo)]; idx != 0; ) {
        shm_entry & e = entries()[idx - 1];

        const uint32_t next = e.hash_next;

        if ((e.flags & SHM_F_USED) && (!(e.flags & SHM_F_DROPPED) || include_dropped)
                && e.key_hi == key_hi && e.key_lo == key_lo && e.kind == kind) {
            return idx;
        }

        idx = next;
    }

    return 0;
}

void common_shared_ram::link_hash_locked(uint32_t idx) const {
    const uint32_t b = bucket_of(entries()[idx - 1].key_hi, entries()[idx - 1].key_lo);

    entries()[idx - 1].hash_next = buckets()[b];
    buckets()[b] = idx;
}

void common_shared_ram::unlink_hash_locked(uint32_t idx) const {
    shm_entry & e = entries()[idx - 1];

    uint32_t * at = &buckets()[bucket_of(e.key_hi, e.key_lo)];
    while (*at != 0) {
        if (*at == idx) {
            *at = entries()[*at - 1].hash_next;
            e.hash_next = 0;
            return;
        }
        at = &entries()[*at - 1].hash_next;
    }
}

// newest first: the head is the most recently used, the tail is what goes
void common_shared_ram::lru_push_front_locked(uint32_t idx) const {
    auto * hdr = (shm_header *) base;

    entries()[idx - 1].lru_prev = 0;
    entries()[idx - 1].lru_next = hdr->lru_head;

    if (hdr->lru_head) {
        entries()[hdr->lru_head - 1].lru_prev = idx;
    }

    hdr->lru_head = idx;
    if (!hdr->lru_tail) {
        hdr->lru_tail = idx;
    }
    entries()[idx - 1].flags |= SHM_F_LRU;
}

void common_shared_ram::lru_unlink_locked(uint32_t idx) const {
    auto * hdr = (shm_header *) base;
    shm_entry & e = entries()[idx - 1];

    // an entry that was allocated but never published is not on the list. Unlinking it would set the head and
    // the tail to zero and leave every other entry of the region unreachable
    if (!(e.flags & SHM_F_LRU)) {
        return;
    }

    if (e.lru_prev) {
        entries()[e.lru_prev - 1].lru_next = e.lru_next;
    } else {
        hdr->lru_head = e.lru_next;
    }

    if (e.lru_next) {
        entries()[e.lru_next - 1].lru_prev = e.lru_prev;
    } else {
        hdr->lru_tail = e.lru_prev;
    }

    e.lru_prev = e.lru_next = 0;
    e.flags &= ~SHM_F_LRU;
}

//
// runs. The free list is kept sorted by offset, so a release can join up with both neighbours in one walk
//

bool common_shared_ram::run_fits_locked(size_t align, size_t cap) const {
    auto * hdr = (shm_header *) base;

    for (uint32_t idx = hdr->runs_head; idx != 0; idx = runs()[idx - 1].next) {
        const shm_run & r = runs()[idx - 1];

        const uint64_t a = align_up(r.off, align);
        if (a + cap <= r.off + r.len) {
            return true;
        }
    }

    return false;
}

bool common_shared_ram::run_alloc_locked(size_t cap, uint64_t & off_out) {
    auto * hdr = (shm_header *) base;

    const size_t align = run_align(cap);

    for (uint32_t idx = hdr->runs_head; idx != 0; ) {
        shm_run & r = runs()[idx - 1];

        const uint64_t a   = align_up(r.off, align);
        const uint64_t end = a + cap;
        const uint32_t next = r.next;

        if (end <= r.off + r.len) {
            const uint64_t run_end = r.off + r.len;
            const bool     head    = a > r.off;
            const bool     tail    = end < run_end;

            if (head && tail) {
                // this slot becomes the head fragment and the tail gets one of its own
                r.len = a - r.off;
                run_insert_locked(end, run_end - end);
            } else if (head) {
                r.len = a - r.off;
            } else if (tail) {
                r.off = end;
                r.len = run_end - end;
            } else {
                run_remove_locked(idx);
            }

            off_out = a;
            return true;
        }

        idx = next;
    }

    return false;
}

void common_shared_ram::run_insert_locked(uint64_t off, size_t len) const {
    auto * hdr = (shm_header *) base;

    if (len == 0) {
        return;
    }

    uint32_t free_idx = 0;
    for (uint32_t i = 0; i < SHM_RUN_SLOTS; ++i) {
        if (runs()[i].len == 0) {
            free_idx = i + 1;
            break;
        }
    }

    if (!free_idx) {
        // no slot for the fragment. The bytes are still there and still counted as used, and the rebuild
        // after a crash gets them back - a region with 4096 run slots is not short of them in practice
        log_line("no free run slot for a %zu byte run at %llu - the bytes stay allocated",
                len, (unsigned long long) off);
        return;
    }

    uint32_t * at = &hdr->runs_head;
    while (*at != 0 && runs()[*at - 1].off < off) {
        at = &runs()[*at - 1].next;
    }

    shm_run & r = runs()[free_idx - 1];
    r.off  = off;
    r.len  = len;
    r.next = *at;
    *at    = free_idx;

    hdr->n_free_runs++;
}

void common_shared_ram::run_remove_locked(uint32_t idx) const {
    auto * hdr = (shm_header *) base;

    uint32_t * at = &hdr->runs_head;
    while (*at != 0) {
        if (*at == idx) {
            *at = runs()[idx - 1].next;
            hdr->n_free_runs--;
            runs()[idx - 1].off  = 0;
            runs()[idx - 1].len  = 0;
            runs()[idx - 1].next = 0;
            return;
        }
        at = &runs()[*at - 1].next;
    }
}

void common_shared_ram::run_free_locked(uint64_t off, size_t len) const {
    if (len == 0) {
        return;
    }

    auto * hdr = (shm_header *) base;

    // join the run that ends where this one starts, then the run that starts where the joined one ends.
    // Without this the list shreds into 64-byte fragments as small entries come and go, and then a
    // megabyte-scale publish fails in a region that is half empty
    uint32_t here = 0;

    for (uint32_t idx = hdr->runs_head; idx != 0; idx = runs()[idx - 1].next) {
        shm_run & r = runs()[idx - 1];

        if (r.off + r.len == off) {
            r.len += len;
            off    = r.off;
            here   = idx;
            break;
        }
    }

    if (!here) {
        run_insert_locked(off, len);

        // the new run's own index: find it by offset, it is the only one that starts there
        for (uint32_t idx = hdr->runs_head; idx != 0; idx = runs()[idx - 1].next) {
            if (runs()[idx - 1].off == off) {
                here = idx;
                break;
            }
        }

        if (!here) {
            return;
        }
    }

    shm_run & me = runs()[here - 1];

    for (uint32_t idx = hdr->runs_head; idx != 0; idx = runs()[idx - 1].next) {
        if (idx == here) {
            continue;
        }
        if (runs()[idx - 1].off == me.off + me.len) {
            me.len += runs()[idx - 1].len;
            run_remove_locked(idx);
            break;
        }
    }
}

size_t common_shared_ram::free_bytes_locked() const {
    auto * hdr = (shm_header *) base;

    size_t bytes = 0;
    for (uint32_t idx = hdr->runs_head; idx != 0; idx = runs()[idx - 1].next) {
        bytes += runs()[idx - 1].len;
    }

    return bytes;
}

//
// entries
//

uint32_t common_shared_ram::new_entry_locked() const {
    for (uint32_t i = 0; i < SHM_ENTRY_SLOTS; ++i) {
        if (!(entries()[i].flags & SHM_F_USED)) {
            return i + 1;
        }
    }

    return 0;
}

void common_shared_ram::free_entry_locked(uint32_t idx) const {
    auto * hdr = (shm_header *) base;

    if (!idx || !(entries()[idx - 1].flags & SHM_F_USED)) {
        return;
    }

    shm_entry & e = entries()[idx - 1];

    unlink_hash_locked(idx);
    lru_unlink_locked(idx);
    run_free_locked(e.off, e.cap);

    if (hdr->used_bytes >= e.cap) {
        hdr->used_bytes -= e.cap;
    } else {
        hdr->used_bytes = 0;
    }
    if (hdr->n_entries > 0) {
        hdr->n_entries--;
    }

    std::memset(&e, 0, sizeof(e));
}

// room for `cap`: first the runs that hold no data at all, then - when the caller is a record and not a slab -
// the LRU, oldest first
bool common_shared_ram::evict_locked(size_t cap, bool allow_data) const {
    auto * hdr = (shm_header *) base;

    const size_t align = run_align(cap);

    for (int pass = 0; pass < (allow_data ? 2 : 1); ++pass) {
        if (run_fits_locked(align, cap)) {
            return true;
        }

        // from the tail, which is the oldest, walking towards the head
        for (uint32_t idx = hdr->lru_tail; idx != 0; ) {
            shm_entry & e = entries()[idx - 1];

            const uint32_t next_newer = e.lru_prev;

            const bool unpublished = (e.seq & 1) != 0;                 // a writer is copying into it
            const bool leased      = __atomic_load_n(&e.refs, __ATOMIC_ACQUIRE) > 0;
            const bool want        = pass == 0 ? (e.kind == COMMON_SHM_SLAB) : (e.kind != COMMON_SHM_SLAB);

            if (want && !unpublished && !leased) {
                // a foreign entry is dropped, not spilled: its writer wrote the file before it published, so
                // the tier below already holds these bytes (the rule CACHE-PEERS.md sets for a peer's packs)
                counters.evicted++;
                counters.evict_bytes += e.cap;

                free_entry_locked(idx);

                if (run_fits_locked(align, cap)) {
                    return true;
                }
            }

            idx = next_newer;
        }
    }

    return run_fits_locked(align, cap);
}

//
// publish and read
//

bool common_shared_ram::publish(uint64_t key_hi, uint64_t key_lo, uint32_t kind, const void * src, size_t n) {
    if (!base || !src || n == 0) {
        return false;
    }

    uint32_t idx = 0;
    uint64_t off = 0;
    size_t   cap = 0;

    {
        lock();

        cap = align_up(n, run_align(n));

        // the run is allocated before the old entry goes, so a publish that cannot get room leaves the entry
        // this one replaces exactly where it was: the file on disk is then the only copy of this payload, and
        // the entry that was already here is still a good cache of the file it was written from
        if (!run_alloc_locked(cap, off)) {
            if (evict_locked(cap, true)) {
                run_alloc_locked(cap, off);
            }
        }

        if (!off) {
            // a writer that died mid-publish left a run that nothing can read and nothing can evict: a torn entry
            // is in no LRU and an unpublished one is not a cache of anything, so the region can be full of a crash
            // rather than of state. Reap what the dead left, and only then call it full
            if (reap_dead_locked()) {
                rebuild_index_locked();

                if (!run_alloc_locked(cap, off)) {
                    if (evict_locked(cap, true)) {
                        run_alloc_locked(cap, off);
                    }
                }
            }
        }

        if (!off) {
            const size_t free_now = free_bytes_locked();
            counters.refused++;
            unlock();

            log_line("no room for a %zu byte entry (%zu bytes free in %u runs) - the disk tier takes it",
                    n, free_now, ((shm_header *) base)->n_free_runs);
            return false;
        }

        // replace, never rewrite: an entry under this key goes, so a reader can never be handed a payload
        // from the last time the same name was written. A lease out waits for the lease, and an in-flight
        // entry of another thread's waits too - its run is being written into right now, and handing it to
        // this publish would corrupt whatever the other writer is about to publish
        for (uint32_t old = find_locked(key_hi, key_lo, kind, true); old != 0; ) {
            const uint32_t next = entries()[old - 1].hash_next;

            const bool leased      = __atomic_load_n(&entries()[old - 1].refs, __ATOMIC_ACQUIRE) > 0;
            const bool inflight    = (entries()[old - 1].seq & 1) != 0;

            if (leased || inflight) {
                entries()[old - 1].flags |= SHM_F_DROPPED;
                unlink_hash_locked(old);
            } else {
                free_entry_locked(old);
            }

            old = next;
        }

        idx = new_entry_locked();
        if (!idx) {
            run_free_locked(off, cap);
            counters.refused++;
            unlock();

            log_line("the index is full (%u entries) - the disk tier takes it", SHM_ENTRY_SLOTS);
            return false;
        }

        auto * hdr = (shm_header *) base;

        shm_entry & e = entries()[idx - 1];

        std::memset(&e, 0, sizeof(e));

        e.key_hi     = key_hi;
        e.key_lo     = key_lo;
        e.kind       = kind;
        e.flags      = SHM_F_USED;
        e.size       = n;
        e.cap        = cap;
        e.off        = off;
        e.owner_pid  = (uint32_t) getpid();
        e.owner_slot = my_slot;
        e.t_used     = now_ms();

        hdr->used_bytes += cap;
        hdr->n_entries++;

        // odd from here: these bytes are not the entry's until the copy below is done and this goes even
        __atomic_store_n(&e.seq, (uint64_t) 1, __ATOMIC_RELEASE);

        link_hash_locked(idx);

        unlock();
    }

    // outside the lock, and invisible: a reader that finds this entry sees an odd seq and calls it a miss
    memcpy((uint8_t *) base + off, src, n);

    fault_after_copy(n);

    bool ok = false;

    {
        lock();

        shm_entry & e = entries()[idx - 1];

        // still ours to publish: our own lock recovery could have reaped the slot while the copy was going
        // (a peer could not have touched it, it was invisible)
        if ((e.flags & SHM_F_USED) && (e.seq & 1) != 0 && e.off == off) {
            if (e.flags & SHM_F_DROPPED) {
                // something replaced or removed it while this copy was in flight. These bytes never become
                // visible, which is the whole point of publishing after copying: a reader gets the old entry
                // or the new one, never a mix
                free_entry_locked(idx);
                unlock();
                return false;
            }

            e.t_used = now_ms();

            lru_unlink_locked(idx);
            lru_push_front_locked(idx);

            __atomic_store_n(&e.seq, (uint64_t) 2, __ATOMIC_RELEASE);

            counters.published++;
            counters.pub_bytes += n;
            ok = true;
        }

        unlock();
    }

    return ok;
}

bool common_shared_ram::hold(uint64_t key_hi, uint64_t key_lo, uint32_t kind, common_shm_lease & out) {
    out = common_shm_lease();

    if (!base) {
        return false;
    }

    lock();

    const uint32_t idx = find_locked(key_hi, key_lo, kind, false);

    if (idx) {
        shm_entry & e = entries()[idx - 1];

        // a half-written entry is a miss, and the caller reads the file
        if ((e.seq & 1) == 0) {
            __atomic_add_fetch(&e.refs, 1, __ATOMIC_ACQ_REL);
            e.t_used = now_ms();

            out.ptr  = (uint8_t *) base + e.off;
            out.size = e.size;
            out.idx  = idx;

            counters.hits++;
        }
    }

    if (!out.ptr) {
        counters.misses++;
    }

    unlock();

    return out.ptr != nullptr;
}

size_t common_shared_ram::holds(const uint64_t * key_his, const uint64_t * key_los, size_t n, uint32_t kind,
        uint8_t * have) {
    if (!base || !key_his || !key_los || !have || n == 0) {
        return 0;
    }

    size_t got = 0;

    lock();

    for (size_t i = 0; i < n; ++i) {
        have[i] = 0;

        const uint32_t idx = find_locked(key_his[i], key_los[i], kind, false);
        if (!idx) {
            continue;
        }

        // a half-written entry is a miss here exactly as in hold(): the bytes behind it are still arriving, and a
        // caller that planned on it reads them from the disk tier instead
        if ((entries()[idx - 1].seq & 1) == 0) {
            have[i] = 1;
            got++;
        }
    }

    unlock();

    return got;
}

void common_shared_ram::drop(common_shm_lease & lease) {
    if (!base || !lease.idx) {
        return;
    }

    lock();

    shm_entry & e = entries()[lease.idx - 1];

    if (e.flags & SHM_F_USED) {
        const int64_t left = __atomic_sub_fetch(&e.refs, 1, __ATOMIC_ACQ_REL);

        if (left < 0) {
            __atomic_store_n(&e.refs, 0, __ATOMIC_RELEASE);
            log_line("entry %u went below zero leases - the counter is wrong, not the data", lease.idx);
        }

        if (left <= 0 && (e.flags & SHM_F_DROPPED)) {
            free_entry_locked(lease.idx);
        }
    }

    unlock();

    lease = common_shm_lease();
}

void common_shared_ram::remove(uint64_t key_hi, uint64_t key_lo, uint32_t kind) {
    if (!base) {
        return;
    }

    lock();

    for (uint32_t idx = find_locked(key_hi, key_lo, kind, false); idx != 0; ) {
        const uint32_t next = entries()[idx - 1].hash_next;

        // a lease out, or another thread still copying into it: mark it and let the last holder free it
        if (__atomic_load_n(&entries()[idx - 1].refs, __ATOMIC_ACQUIRE) > 0
                || (entries()[idx - 1].seq & 1) != 0) {
            entries()[idx - 1].flags |= SHM_F_DROPPED;
            unlink_hash_locked(idx);
        } else {
            free_entry_locked(idx);
        }

        idx = next;
    }

    unlock();
}

//
// slabs: state buffers drawn from the region instead of a private mapping
//

uint8_t * common_shared_ram::slab_take(size_t need, size_t & cap_out) {
    cap_out = 0;

    if (!base || need == 0) {
        return nullptr;
    }

    auto * hdr = (shm_header *) base;

    lock();

    // the same slack the private pool allows: a small blob dropped into a big slab sits resident behind a
    // small size() for the whole life of the slab
    const size_t floor_slab = need >= (256ull << 20) ? (256ull << 20) : (2ull << 20);
    const size_t waste      = need + std::max<size_t>(need / 8, floor_slab);

    uint32_t best = 0;

    for (uint32_t idx = hdr->lru_head; idx != 0; idx = entries()[idx - 1].lru_next) {
        shm_entry & e = entries()[idx - 1];

        if (e.kind != COMMON_SHM_SLAB || (e.seq & 1) != 0) {
            continue;
        }
        if (__atomic_load_n(&e.refs, __ATOMIC_ACQUIRE) > 0) {
            continue;
        }
        if (e.cap < need || e.cap > waste) {
            continue;
        }
        if (!best || e.cap < entries()[best - 1].cap) {
            best = idx;
        }
    }

    if (!best) {
        unlock();
        return nullptr;
    }

    shm_entry & e = entries()[best - 1];

    const bool peer = e.owner_pid != (uint32_t) getpid();

    e.owner_pid  = (uint32_t) getpid();
    e.owner_slot = my_slot;
    e.size       = 0;
    e.t_used     = now_ms();
    __atomic_store_n(&e.refs, 1, __ATOMIC_RELEASE);

    uint8_t * p = (uint8_t *) base + e.off;
    cap_out     = e.cap;

    counters.slab_takes++;
    if (peer) {
        counters.slab_from_peer++;
    }

    unlock();

    return p;
}

uint8_t * common_shared_ram::slab_alloc(size_t need, size_t & cap_out) {
    cap_out = 0;

    if (!base || need == 0) {
        return nullptr;
    }

    const size_t want = align_up(need, run_align(need));

    lock();

    uint64_t off = 0;

    if (!run_alloc_locked(want, off)) {
        // only the runs holding no data are evictable for a slab. Taking a record's bytes to hold an empty
        // buffer would trade cached state for nothing, and the private mapping is a perfectly good fallback
        if (evict_locked(want, false)) {
            run_alloc_locked(want, off);
        }
    }

    if (!off) {
        counters.refused++;
        unlock();
        return nullptr;
    }

    const uint32_t idx = new_entry_locked();
    if (!idx) {
        run_free_locked(off, want);
        unlock();
        return nullptr;
    }

    auto * hdr = (shm_header *) base;

    shm_entry & e = entries()[idx - 1];

    std::memset(&e, 0, sizeof(e));

    e.kind       = COMMON_SHM_SLAB;
    e.flags      = SHM_F_USED;
    e.size       = 0;
    e.cap        = want;
    e.off        = off;
    e.owner_pid  = (uint32_t) getpid();
    e.owner_slot = my_slot;
    e.t_used     = now_ms();

    // a leased entry: it is on the LRU so the walk can see the run is taken, and slab_take skips it for the
    // same reason eviction does
    e.refs = 1;
    __atomic_store_n(&e.seq, (uint64_t) 2, __ATOMIC_RELEASE);

    hdr->used_bytes += want;
    hdr->n_entries++;

    lru_push_front_locked(idx);

    counters.slab_takes++;

    cap_out = want;

    unlock();

    return (uint8_t *) base + off;
}

void common_shared_ram::slab_return(uint8_t * ptr, size_t cap) {
    if (!base || !ptr || (uint8_t *) ptr < (uint8_t *) base) {
        return;
    }

    const uint64_t off = (uint8_t *) ptr - (uint8_t *) base;

    auto * hdr = (shm_header *) base;

    lock();

    uint32_t found = 0;
    for (uint32_t i = 0; i < SHM_ENTRY_SLOTS && !found; ++i) {
        const shm_entry & e = entries()[i];

        if ((e.flags & SHM_F_USED) && e.kind == COMMON_SHM_SLAB && e.off == off) {
            found = i + 1;
        }
    }

    if (found) {
        shm_entry & e = entries()[found - 1];

        e.owner_pid  = (uint32_t) getpid();
        e.owner_slot = my_slot;
        e.size       = 0;
        e.cap        = cap;
        e.t_used     = now_ms();

        __atomic_store_n(&e.refs, 0, __ATOMIC_RELEASE);

        lru_unlink_locked(found);
        lru_push_front_locked(found);

        unlock();
        return;
    }

    // no entry for it: the run is in this mapping but its slot is gone (a rebuild took it while the buffer
    // was alive). Hand the run back to the allocator rather than leaking it
    if (off >= SHM_PAYLOAD_OFF && off + cap <= size) {
        run_free_locked(off, cap);
        if (hdr->used_bytes >= cap) {
            hdr->used_bytes -= cap;
        }
        log_line("a %zu byte slab came back with no entry; the run went to the free list", cap);
    } else {
        log_line("a slab at %llu is outside the region - left alone", (unsigned long long) off);
    }

    unlock();
}

bool common_shared_ram::contains(const void * p) const {
    if (!base) {
        return false;
    }

    const uint8_t * q = static_cast<const uint8_t *>(p);
    const uint8_t * b = static_cast<const uint8_t *>(base);

    return q >= b && q < b + size;
}

//
// crash safety
//

bool common_shared_ram::slot_alive_locked(uint32_t i) const {
    auto * hdr = (shm_header *) base;

    const shm_attach & a = hdr->attach[i];

    if (a.pid == 0) {
        return false;
    }
    if (a.pid == (uint32_t) getpid()) {
        return true;    // ours, whatever /proc has managed to say about it
    }

    char path[64];
    snprintf(path, sizeof(path), "/proc/%u", a.pid);

    struct stat st;
    if (stat(path, &st) != 0) {
        return false;   // no such process
    }

    const uint64_t start = proc_start_time((pid_t) a.pid);
    if (start == 0) {
        return true;    // there is a process there whose stat line would not parse: keep its leases
    }

    return start == a.start_time;
}

size_t common_shared_ram::reap_dead_locked() const {
    auto * hdr = (shm_header *) base;

    size_t reaped = 0;

    for (uint32_t i = 0; i < SHM_ATTACH_SLOTS; ++i) {
        if (hdr->attach[i].pid == 0 || slot_alive_locked(i)) {
            continue;
        }

        const uint32_t slot = i + 1;

        for (uint32_t k = 0; k < SHM_ENTRY_SLOTS; ++k) {
            shm_entry & e = entries()[k];

            if (!(e.flags & SHM_F_USED) || e.owner_slot != slot) {
                continue;
            }

            if ((e.seq & 1) != 0) {
                // it never published: the payload is whatever a dead process had half copied. The entry goes
                // and the run with it, which is the whole reason a killed writer cannot leave a corrupt one
                free_entry_locked(k + 1);
                hdr->torn++;
                counters.torn++;
                continue;
            }

            // published bytes stay: they are a cache of a file that is on disk, and dropping them would
            // cost the survivors a read each
            if (__atomic_load_n(&e.refs, __ATOMIC_ACQUIRE) > 0) {
                __atomic_store_n(&e.refs, 0, __ATOMIC_RELEASE);
            }
            if (e.flags & SHM_F_DROPPED) {
                free_entry_locked(k + 1);
            }
        }

        hdr->attach[i].pid           = 0;
        hdr->attach[i].start_time    = 0;
        hdr->attach[i].attached_ms   = 0;
        // its private bytes go with its slot: a replica that died holding 30 GiB of pooled slabs must not have
        // them charged against the host budget forever, or the keeper sheds for a footprint that is not there
        hdr->attach[i].private_pool  = 0;
        hdr->attach[i].private_copies = 0;

        reaped++;
        hdr->reaped++;
        counters.reaped++;
    }

    return reaped;
}

// the entry table is the truth and everything that indexes it is derived, so a crash in the middle of an
// update costs a rebuild of the index rather than the region
void common_shared_ram::rebuild_index_locked() const {
    auto * hdr = (shm_header *) base;

    std::memset(buckets(), 0, (size_t) SHM_BUCKETS * 4);
    std::memset(runs(),    0, (size_t) SHM_RUN_SLOTS    * sizeof(shm_run));

    hdr->lru_head    = 0;
    hdr->lru_tail    = 0;
    hdr->runs_head   = 0;
    hdr->n_free_runs = 0;
    hdr->used_bytes  = 0;
    hdr->n_entries   = 0;

    std::vector<uint32_t>        order;    // every live entry: the LRU's list
    std::vector<uint32_t>        visible;  // the ones a reader may find: the hash chains' list
    std::vector<std::pair<uint64_t, uint64_t>> held;

    for (uint32_t i = 0; i < SHM_ENTRY_SLOTS; ++i) {
        shm_entry & e = entries()[i];

        if (!(e.flags & SHM_F_USED)) {
            continue;
        }

        if (e.cap == 0 || e.off < SHM_PAYLOAD_OFF || e.off + e.cap > size) {
            // an entry pointing outside the region is not a thing that can be read safely. It goes, and the
            // file it was a cache of is the one that answers
            std::memset(&e, 0, sizeof(e));
            continue;
        }

        hdr->used_bytes += e.cap;
        hdr->n_entries++;

        if (e.flags & SHM_F_DROPPED) {
            // a rename that is still waiting on a lease. If the lease is alive it is ours (a peer's lease
            // died with it), and putting the entry back in the index would let a reader find the old payload
            // beside the new one that replaced it. If nothing holds it, it goes now
            if (__atomic_load_n(&e.refs, __ATOMIC_ACQUIRE) > 0) {
                e.hash_next  = 0;
                e.lru_prev   = e.lru_next = 0;
                order.push_back(i + 1);          // still on the LRU: it is a run that cannot be handed out
                held.push_back(std::make_pair(e.off, e.cap));
                continue;
            }
            std::memset(&e, 0, sizeof(e));
            continue;
        }

        e.hash_next = 0;
        e.lru_prev = e.lru_next = 0;

        order.push_back(i + 1);
        visible.push_back(i + 1);
        held.push_back(std::make_pair(e.off, e.cap));
    }

    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        return entries()[a - 1].t_used > entries()[b - 1].t_used;
    });
    for (const uint32_t idx : visible) {
        link_hash_locked(idx);
    }

    // the LRU in age order, newest first, from the timestamps the entries carry themselves
    for (uint32_t i = order.size(); i-- > 0; ) {
        lru_push_front_locked(order[i]);
    }

    // and the free runs are the complement of what the entries hold
    std::sort(held.begin(), held.end());

    uint64_t at = SHM_PAYLOAD_OFF;
    for (const auto & h : held) {
        if (h.first > at) {
            run_insert_locked(at, h.first - at);
        }
        at = std::max(at, h.first + h.second);
    }
    if (at < size) {
        run_insert_locked(at, size - at);
    }

    hdr->recoveries++;
}

void common_shared_ram::recover() {
    if (!base) {
        return;
    }

    lock();   // an EOWNERDEAD here rebuilds on the way in

    if (reap_dead_locked()) {
        rebuild_index_locked();
    }

    unlock();
}

//
// locking the pages, and handing them to the driver
//

void common_shared_ram::start_keeper_thread() {
    // the index is small and has to be there before anything else runs; the payload can follow
    if (mlock(base, SHM_PAYLOAD_OFF) == 0) {
        locked_bytes = SHM_PAYLOAD_OFF;
    }

    keeper = std::thread([this] {
        for (size_t off = SHM_PAYLOAD_OFF; off < size && keep_running; off += SHM_LOCK_CHUNK) {
            const size_t n = std::min(SHM_LOCK_CHUNK, size - off);

            if (mlock((uint8_t *) base + off, n) != 0) {
                // running out of RLIMIT_MEMLOCK is not a reason to die: the pages are still there, they
                // just copy in at 3 GiB/s instead of 13, and the line below says which of those it is
                log_line("mlock stopped at %.1f of %.1f GiB: %s - unpinned pages copy in 4x slower",
                        locked_bytes / (1024.0 * 1024 * 1024), size / (1024.0 * 1024 * 1024), strerror(errno));
                break;
            }

            locked_bytes = off + n;
        }

        register_device_ranges();

        log_line("%s has %.1f of %.1f GiB locked", path.c_str(),
                locked_bytes / (1024.0 * 1024 * 1024), size / (1024.0 * 1024 * 1024));

        // the [mem] line can print before the keeper's first pass, and a zero here reads as "no memory left"
        host_avail_bytes = host_available();

        // the host watch. MemAvailable fell to 11 GiB on this box with 97 GiB mlocked and nobody was to blame
        // until an operator restarted a replica by hand: the region's own budget bounds the region, and the
        // pooled slabs and sequence copies that filled the machine were outside it. So: once a second, ask what
        // the host has and what the tier costs it, and hand back what the tier can spare before the machine runs
        // out rather than after
        while (keep_running) {
            for (int i = 0; i < (int) SHM_KEEP_INTERVAL_MS / 100 && keep_running; ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }

            if (!keep_running || !base) {
                break;
            }

            auto * hdr         = (shm_header *) base;
            const double G     = 1024.0 * 1024 * 1024;

            const size_t avail      = host_available();
            const size_t floor_b    = hdr->host_floor;
            const size_t budget     = hdr->host_budget;
            const size_t pages      = region_pages();

            size_t priv = 0;
            for (uint32_t i = 0; i < SHM_ATTACH_SLOTS; ++i) {
                if (hdr->attach[i].pid) {
                    priv += hdr->attach[i].private_pool + hdr->attach[i].private_copies;
                }
            }

            const size_t used = pages + priv;

            host_avail_bytes = avail;

            size_t short_by = 0;

            if (floor_b > 0 && avail > 0 && avail < floor_b) {
                short_by = floor_b - avail;
            }
            if (budget > 0 && used > budget) {
                short_by = std::max(short_by, used - budget);
            }

            if (short_by > 0) {
                // shed a little past the deficit: the host is moving and this reading is a second old
                size_t runs  = 0;
                const size_t freed = shed(short_by + short_by / 8, &runs);

                pressure_bytes = freed >= short_by ? 0 : short_by - freed;

                // something taken is worth saying now; a shortfall that nothing can fix is said once every half
                // minute, so the line that matters is not buried under the ones that cannot be acted on
                const uint64_t t = now_ms();

                if (freed > 0 || t - last_press_ms > SHM_PRESS_LOG_INTERVAL_MS) {
                    last_press_ms = t;

                    log_line("%s pressure: MemAvailable %.1f GiB, floor %.1f GiB | tier %.1f GiB (%.1f region "
                            "pages + %.1f private), budget %.1f GiB | short by %.1f GiB, gave back %.1f GiB in "
                            "%zu runs%s",
                            path.c_str(), avail / G, floor_b / G, used / G, pages / G, priv / G, budget / G,
                            short_by / G, freed / G, runs,
                            pressure_bytes ? " - the rest is a resident entry or a suspended generation, which only "
                                           "the server can shed"
                                           : "");
                }

                continue;
            }

            // the host has room again, with margin on both numbers. Re-pin what the pressure let go: an unpinned
            // region copies 4x slower, and leaving it that way forever would be a silent penalty for an incident
            // that has passed. The margin is what stops this from taking back the bytes the shed just handed over
            // - a shed that lands on the budget leaves no room, and without it the keeper would shed and re-fault
            // a gigabyte a second, forever
            bool has_punched = false;
            {
                std::lock_guard<std::mutex> lk(punched_mtx);
                has_punched = !punched.empty();
            }

            const bool room = (floor_b == 0 || avail >= floor_b + SHM_RELOCK_MARGIN)
                && (budget == 0 || used + SHM_RELOCK_MARGIN <= budget);

            if (has_punched && avail > 0 && room) {
                const size_t repinned = repin_punched();

                if (repinned) {
                    log_line("%s the host has room again: %.1f GiB available, re-pinned %.1f GiB the pressure let go",
                            path.c_str(), avail / G, repinned / G);
                }
            }
        }
    });
}

void common_shared_ram::register_device_ranges() const {
    // every backend that can take a host buffer. On CUDA this is the difference between a shared mapping
    // that copies at pageable speed and one that matches a private pinned buffer: 3.06 GiB/s H2D against
    // 3.06 GiB/s for a cudaMallocHost buffer on the same card, and two processes registering the same range
    // both got 3.06 (tmp/spill/bench_pinned.cu)
    for (size_t i = 0; i < ggml_backend_reg_count(); ++i) {
        ggml_backend_reg_t reg = ggml_backend_reg_get(i);
        if (!reg) {
            continue;
        }

        auto proc = (bool (*)(void *, size_t))
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_register_host_buffer");
        if (!proc) {
            continue;
        }

        const char * name = ggml_backend_reg_name(reg);

        size_t done = 0;
        for (size_t off = 0; off < size; off += SHM_REG_CHUNK) {
            const size_t n = std::min(SHM_REG_CHUNK, size - off);

            if (!proc((uint8_t *) base + off, n)) {
                if (done == 0) {
                    // not this mapping's fault: the CUDA backend gates the call on GGML_CUDA_REGISTER_HOST=1 and
                    // asks for a read-only registration, which a driver can refuse outright (measured on an RTX
                    // 4080 SUPER: "operation not supported", where Default and Portable both register at 3.06 GiB/s)
                    log_line("%s: %s took no host buffer here (CUDA wants GGML_CUDA_REGISTER_HOST=1 and a "
                            "read-only registration) - copies from the region run at pageable speed",
                            path.c_str(), name ? name : "backend");
                } else {
                    log_line("%s: %s host buffer registration stopped at %.1f of %.1f GiB - past that, copies "
                            "from the region run at pageable speed", path.c_str(), name ? name : "backend",
                            done / (1024.0 * 1024 * 1024), size / (1024.0 * 1024 * 1024));
                }
                break;
            }

            done += n;
        }

        if (done) {
            log_line("%s: %.1f GiB registered with %s as a host buffer", path.c_str(),
                    done / (1024.0 * 1024 * 1024), name ? name : "backend");
        }
    }
}

//
// the host budget: what the tier costs the machine, and what the machine is willing to give it
//

void common_shared_ram::set_host_limits(size_t budget_in, long long floor_in) {
    if (!base) {
        return;
    }

    auto * hdr = (shm_header *) base;

    lock();

    if (budget_in > 0) {
        if (!(hdr->host_limits_set & 1)) {
            hdr->host_budget     = budget_in;
            hdr->host_limits_set |= 1;

            // the region's pages are pinned for its whole size at startup, so a budget under the region's own
            // size is a tier that can never fit in it: the shed would take every record and still be short
            if (budget_in < size) {
                log_line("%s is a %.1f GiB region under a %.1f GiB host budget - the region's own pages are the "
                        "budget's to fit in, so raise the budget or shrink the region", path.c_str(),
                        size / (1024.0 * 1024 * 1024), budget_in / (1024.0 * 1024 * 1024));
            }
        } else if (budget_in != hdr->host_budget) {
            log_line("%s asked for a %.1f GiB host budget, the region says %.1f GiB - the region's number is the "
                    "budget", path.c_str(), budget_in / (1024.0 * 1024 * 1024),
                    hdr->host_budget / (1024.0 * 1024 * 1024));
        }
    }

    if (floor_in >= 0) {
        const uint64_t f = (uint64_t) floor_in;

        if (!(hdr->host_limits_set & 2)) {
            hdr->host_floor      = f;
            hdr->host_limits_set |= 2;
        } else if (f != hdr->host_floor) {
            log_line("%s asked for a %.1f GiB MemAvailable floor, the region says %.1f GiB - the region's number "
                    "is the floor", path.c_str(), f / (1024.0 * 1024 * 1024),
                    hdr->host_floor / (1024.0 * 1024 * 1024));
        }
    }

    unlock();
}

void common_shared_ram::set_private(int which, size_t bytes) {
    if (!base || !my_slot) {
        return;
    }

    auto * hdr           = (shm_header *) base;
    shm_attach & a       = hdr->attach[my_slot - 1];

    // one writer per slot - its owner - so the store needs no lock. host_used() reads whatever is there, and a
    // figure one store behind is a slightly stale number, not a wrong decision
    if (which == COMMON_SHM_PRIVATE_COPIES) {
        a.private_copies = bytes;
    } else {
        a.private_pool = bytes;
    }
}

size_t common_shared_ram::region_pages() const {
    if (!base) {
        return 0;
    }

    // The region's cost is the pages it has, not the entries it holds. The keeper pins the whole region at
    // startup, so an empty region is still its full size of RAM, and a shed run is only gone once the punch took
    // it: the file's block count is the one figure that says both, and it is one fstat. It is also not doubled up
    // when two replicas map the same pages, which summing their locked bytes would do
    struct stat st;
    if (fd >= 0 && fstat(fd, &st) == 0 && st.st_blocks > 0) {
        return (size_t) st.st_blocks * 512ull;
    }

    return ((shm_header *) base)->used_bytes;   // no file to ask: the allocated runs are the best figure there is
}

size_t common_shared_ram::host_used() const {
    if (!base) {
        return 0;
    }

    auto * hdr = (shm_header *) base;

    size_t n = region_pages();

    for (uint32_t i = 0; i < SHM_ATTACH_SLOTS; ++i) {
        if (hdr->attach[i].pid == 0) {
            continue;   // free, or reaped: a dead process's share is zeroed with its slot
        }

        n += hdr->attach[i].private_pool + hdr->attach[i].private_copies;
    }

    return n;
}

size_t common_shared_ram::host_available() {
    size_t total = 0, available = 0;
    meminfo(total, available);

    return available;
}

void common_shared_ram::punch_run(uint64_t off, size_t len) {
    if (!base || fd < 0 || len == 0) {
        return;
    }

    if (off % SHM_PAGE != 0 || len % SHM_PAGE != 0) {
        // a run that is not page-aligned shares its first and last page with its neighbours, and a punch works in
        // whole pages: it would take their bytes with it. The entry is gone either way and the few KiB stay; the
        // floor is about the GiB-scale runs, which run_align makes 2 MiB-aligned
        return;
    }

    // munlock first: a pinned page is one the kernel will not hand back, and the punch would quietly free nothing
    munlock((uint8_t *) base + off, len);

#ifdef FALLOC_FL_PUNCH_HOLE
    if (fallocate(fd, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, (off_t) off, (off_t) len) != 0) {
        log_line("%s: punching %llu bytes at %llu failed: %s - the bytes stay allocated", path.c_str(),
                (unsigned long long) len, (unsigned long long) off, strerror(errno));
        return;
    }
#else
    return;   // no way to punch here: the shed still drops the entries, the pages just stay where they are
#endif

    locked_bytes = locked_bytes > len ? locked_bytes - len : 0;

    // remembered so the keeper can pin it again once the host has room: the region says what is allocated, this
    // says what is still pinned in this process
    std::lock_guard<std::mutex> lk(punched_mtx);
    punched.push_back(std::make_pair(off, len));
}

size_t common_shared_ram::repin_punched() {
    std::vector<std::pair<uint64_t, size_t>> list;

    {
        std::lock_guard<std::mutex> lk(punched_mtx);
        list.swap(punched);
    }

    size_t repinned  = 0;
    size_t first_bad = list.size();

    for (size_t i = 0; i < list.size(); ++i) {
        size_t at = 0;

        // in chunks, checking the flag between them: pinning 30 GiB takes ~13 s of this thread, and a process
        // that is trying to exit should not wait for all of it
        while (at < list[i].second && base && keep_running) {
            const size_t n = std::min(SHM_LOCK_CHUNK, list[i].second - at);

            if (mlock((uint8_t *) base + list[i].first + at, n) != 0) {
                break;   // the host has not really got the room, or the limit is reached: leave the rest
            }

            locked_bytes += n;
            repinned     += n;
            at           += n;
        }

        if (at < list[i].second) {
            first_bad = i;
            break;
        }
    }

    if (first_bad < list.size()) {
        // put this range and everything after it back on the list: they are still unpinned, and dropping them
        // would leave them running at pageable speed with nobody left to pin them. Re-pinning an already-pinned
        // prefix is a no-op, so the whole range goes back
        std::lock_guard<std::mutex> lk(punched_mtx);

        for (size_t i = first_bad; i < list.size(); ++i) {
            punched.push_back(list[i]);
        }
    }

    return repinned;
}

size_t common_shared_ram::shed(size_t want, size_t * n_runs) {
    if (n_runs) {
        *n_runs = 0;
    }

    if (!base || want == 0) {
        return 0;
    }

    size_t freed = 0;

    while (freed < want) {
        const size_t per_hold = std::min(want - freed, SHM_SHED_CHUNK);

        size_t got  = 0;
        size_t runs = 0;

        lock();

        auto * hdr = (shm_header *) base;

        // the order the region's own eviction uses: a slab somebody gave back holds no data, so it goes before any
        // record does. Then the LRU's oldest - the entry a restore would rather have kept, and it is on disk, so
        // what it costs is a read and not a conversation
        for (int pass = 0; pass < 2 && got < per_hold; ++pass) {
            for (uint32_t idx = hdr->lru_tail; idx != 0 && got < per_hold; ) {
                shm_entry & e = entries()[idx - 1];

                const uint32_t next_newer = e.lru_prev;
                const uint64_t off        = e.off;
                const size_t   cap        = e.cap;    // free_entry_locked zeroes the entry: read it first

                const bool unpublished = (e.seq & 1) != 0;                 // a writer is copying into it
                const bool leased      = __atomic_load_n(&e.refs, __ATOMIC_ACQUIRE) > 0;
                const bool want_kind   = pass == 0 ? (e.kind == COMMON_SHM_SLAB) : (e.kind != COMMON_SHM_SLAB);

                if (want_kind && !unpublished && !leased) {
                    free_entry_locked(idx);

                    // punched under the same lock hold: the run is on the free list now, and a peer must not be
                    // able to take it between the free and the punch
                    punch_run(off, cap);

                    got  += cap;
                    runs += 1;
                }

                idx = next_newer;
            }
        }

        if (got) {
            hdr->shed_events++;
            hdr->shed_bytes += got;
        }

        unlock();

        counters.evicted     += runs;
        counters.evict_bytes += got;

        if (n_runs) {
            *n_runs += runs;
        }

        if (got == 0) {
            break;   // nothing left that this tier is allowed to take
        }

        freed += got;
    }

    return freed;
}

//
// what the log reads
//

void common_shared_ram::snapshot(stats & out) const {
    out = stats();

    if (!base) {
        return;
    }

    auto * hdr = (shm_header *) base;

    out.budget = size;

    lock();

    out.used       = hdr->used_bytes;
    out.n_entries  = hdr->n_entries;
    out.free_bytes = free_bytes_locked();
    out.locked     = locked_bytes;

    out.host_budget = hdr->host_budget;
    out.host_floor  = hdr->host_floor;
    out.host_avail  = host_avail_bytes;
    out.short_by    = pressure_bytes;
    out.shed_events = hdr->shed_events;
    out.shed_bytes  = hdr->shed_bytes;

    for (uint32_t i = 0; i < SHM_ATTACH_SLOTS; ++i) {
        if (hdr->attach[i].pid == 0) {
            continue;
        }

        out.private_pool   += hdr->attach[i].private_pool;
        out.private_copies += hdr->attach[i].private_copies;
    }

    for (uint32_t i = 0; i < SHM_ENTRY_SLOTS; ++i) {
        const shm_entry & e = entries()[i];

        if (!(e.flags & SHM_F_USED)) {
            continue;
        }

        if (__atomic_load_n(&e.refs, __ATOMIC_ACQUIRE) > 0) {
            out.leased++;
        }
        if (e.kind == COMMON_SHM_SLAB) {
            out.n_slabs++;
            out.slab_bytes += e.cap;
        }
    }

    unlock();

    // after the private figures above: the same total the keeper sheds against, so the log line and the shed are
    // reading one number
    out.region_pages = region_pages();
    out.host_used    = out.region_pages + out.private_pool + out.private_copies;

    out.published      = counters.published;
    out.pub_bytes      = counters.pub_bytes;
    out.hits           = counters.hits;
    out.misses         = counters.misses;
    out.evicted        = counters.evicted;
    out.evict_bytes    = counters.evict_bytes;
    out.refused        = counters.refused;
    out.slab_takes     = counters.slab_takes;
    out.slab_from_peer = counters.slab_from_peer;
    out.reaped         = counters.reaped;
    out.torn           = counters.torn;
}

std::string common_shared_ram::line() const {
    if (!base) {
        return "";
    }

    stats s;
    snapshot(s);

    const double G = 1024.0 * 1024 * 1024;

    char buf[896];
    snprintf(buf, sizeof(buf),
            "[shm] %s %.1f GiB | used %.1f GiB in %zu entries (%zu leased) | free %.1f GiB | "
            "slabs %.1f GiB in %zu | locked %.1f/%.1f GiB | parked here %llu (%.1f GiB) | "
            "hits %llu misses %llu | evicted %llu (%.1f GiB) refused %llu | "
            "slabs from region %llu (peer %llu) | reaped %llu torn %llu | "
            "host %.1f GiB (%.1f region pages + %.1f pool + %.1f copies) of %.1f budget, "
            "%.1f available, floor %.1f | shed %.1f GiB in %llu",
            path.c_str(), s.budget / G, s.used / G, s.n_entries, s.leased, s.free_bytes / G,
            s.slab_bytes / G, s.n_slabs, s.locked / G, s.budget / G,
            (unsigned long long) s.published, s.pub_bytes / G,
            (unsigned long long) s.hits, (unsigned long long) s.misses,
            (unsigned long long) s.evicted, s.evict_bytes / G, (unsigned long long) s.refused,
            (unsigned long long) s.slab_takes, (unsigned long long) s.slab_from_peer,
            (unsigned long long) s.reaped, (unsigned long long) s.torn,
            s.host_used / G, s.region_pages / G, s.private_pool / G, s.private_copies / G,
            s.host_budget / G, s.host_avail / G, s.host_floor / G,
            s.shed_bytes / G, (unsigned long long) s.shed_events);

    return buf;
}

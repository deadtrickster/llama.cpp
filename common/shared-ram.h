#pragma once
// [shared-ram] one RAM budget for several server processes on one host.
//
// Two replicas of one model on one machine each keep their own parked state: darwin@1's [mem] line read
// "pooled 30.3 GiB in 12 | sequence copies 27.3 GiB" while darwin@0 sat at "pooled 0.7 GiB in 7 | sequence
// copies 0.0 GiB". This is a tmpfs file mapped MAP_SHARED by every process that asks for it, with its own
// index in the first megabyte: state one process parks is readable by the other without going through a
// file, and the bytes stay one tier above the disk instead of leaving the machine the way a spilled record
// does when its writer drops it from the page cache.
//
// Disk stays the tier below and nothing here is the only copy of anything. A record publishes its sections
// after its file has landed, so an entry the region loses - eviction, a restart, a killed writer - costs a
// disk read and not a conversation.
//
// Measured on this box, 2 GiB per kind, tmp/spill/bench_backing.c: a private anonymous mapping costs 266 ms
// to set up plus 87 ms to mlock and copies in at 15.46 GiB/s; a shared tmpfs mapping pays that once, at
// attach, and copies in at 13.29 GiB/s. The same shared pages WITHOUT mlock copy in at 3.00 GiB/s, so
// pinning is the 4x - which is why the region locks itself once at startup, in a background thread (mlock
// measured 428-501 ms per GiB, and 60 GiB of it would otherwise be startup). Handing the range to the CUDA
// driver as a host buffer measured 3.06 GiB/s H2D against 3.06 GiB/s for a private cudaMallocHost buffer on
// the same card, and two processes registering the same range at once both got 3.06 (tmp/spill/bench_pinned.cu).

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

// the region's own layout - header, entry table, run table. Defined in shared-ram.cpp and named here only
// because the class holds pointers into them.
struct shm_header;
struct shm_entry;
struct shm_run;

// what a published blob is. The record sections carry the same ids the disk record's manifest uses, so a
// reader asks the region for the same part it would otherwise read from the file
enum common_shm_kind {
    COMMON_SHM_MAIN      = 1,   // the state a span does not carry
    COMMON_SHM_DRFT      = 2,   // the draft model's half of the same
    COMMON_SHM_CKPT      = 3,   // the carried checkpoint states, concatenated
    COMMON_SHM_TAIL      = 4,   // the rows past the last whole window
    COMMON_SHM_DRFT_TAIL = 5,   // the draft's rows past its last whole window
    COMMON_SHM_SLAB      = 6,   // a state buffer given back: no data in it, first to be evicted

    // a grouped record's rows and checkpoint states, keyed by the content hash the pack store already gives them
    // rather than by a record name. Above the manifest's ids on purpose: a group is named by what it holds and a
    // section by which record it belongs to, and the two key spaces must never answer for each other
    COMMON_SHM_ROWS       = 7,   // one window of the target model's rows
    COMMON_SHM_ROWS_DFT   = 8,   // one window of the draft model's rows
    COMMON_SHM_CKPT_STATE = 9,   // one checkpoint's state, as the checkpoint store holds it

    // a suspended generation's whole state, parked under a lease for the life of the suspension. Unlike the two
    // above there is no file anywhere with these bytes: this entry IS the state, which is why it is never taken
    // by the keeper and only this process lets go of it
    COMMON_SHM_SEQ_TGT    = 10,  // the conversation, in the target model's KV
    COMMON_SHM_SEQ_DFT    = 11,  // its draft rows, in the draft context
};

// a read's hold on a published entry. A published entry is never rewritten and never freed under a live
// lease, so copying out of the mapping needs no lock and no second look
struct common_shm_lease {
    uint8_t * ptr  = nullptr;
    size_t    size = 0;

    uint32_t  idx  = 0;         // the entry slot, for drop()
    uint32_t  _pad = 0;
};

class common_shared_ram {
public:
    // the region this process attached, or nullptr when --cache-ram-shared was not given
    static common_shared_ram * get();

    // attach, creating the file when it is not there. `spec` is an absolute path or a bare name, which lands
    // at /dev/shm/llama-<name>. `budget` is what this process asked for: a file that already exists keeps its
    // own size and the caller logs the difference, because the budget has to be one number for every process
    // and the file is the only thing two of them can both see.
    static bool open(const std::string & spec, size_t budget, std::string & err,
                     size_t host_budget = 0, long long host_floor = -1);

    ~common_shared_ram();

    bool enabled() const { return base != nullptr; }

    size_t budget()            const { return size; }
    bool   was_created()       const { return created; }
    uint32_t attach_slot_id()  const { return my_slot; }

    // copy `n` bytes in and make them visible under (key, kind). An entry under the same key is replaced,
    // never rewritten. False means the region had no room it was allowed to take: the caller keeps its own
    // copy or falls back to the disk tier, which always works.
    bool publish(uint64_t key_hi, uint64_t key_lo, uint32_t kind, const void * src, size_t n);

    // take a lease on a published entry: no copy, and the bytes cannot move or go away while it is held
    bool hold(uint64_t key_hi, uint64_t key_lo, uint32_t kind, common_shm_lease & out);

    // which of these keys the region holds, in one pass under the lock and with no lease taken. A restore and a
    // probe both ask it about every group of one record, and asking key by key would take the lock once per group,
    // count a hit for a lookup that has copied nothing, and let another writer change the answer in the middle of
    // the list. `have` gets one byte per key (1 = parked here) and the return is how many are held. Nothing is
    // leased, so an entry can still be reclaimed before the caller copies it - which the caller handles by reading
    // that one group off the disk tier, as it would any miss
    size_t holds(const uint64_t * key_his, const uint64_t * key_los, size_t n, uint32_t kind, uint8_t * have);

    void drop(common_shm_lease & lease);

    // drop the index entry now; its bytes go when the last lease does
    void remove(uint64_t key_hi, uint64_t key_lo, uint32_t kind);

    // state buffers. With the region on, common_state_buf's pool draws its slabs from here and hands them
    // back here, so the locked-page hoard is one budget for every process instead of one per process. Best
    // fit within the same slack the private pool allows; nullptr means take a private mapping.
    uint8_t * slab_take(size_t need, size_t & cap_out);    // a slab somebody gave back, if there is one
    uint8_t * slab_alloc(size_t need, size_t & cap_out);   // a fresh run of the region's own free space
    void      slab_return(uint8_t * ptr, size_t cap);

    // is this pointer one of the region's runs (a slab has to be given back, not munmapped)
    bool contains(const void * p) const;

    //
    // [host budget] The region's size bounds the region; the host needs a bound of its own, because the tier is
    // not only the region. Measured on this box, which is why this exists: MemAvailable fell to 11 GiB with 97 GiB
    // mlocked, and one replica held 62 of it - about 30 GiB pooled slabs and 20 GiB of sequence copies - until an
    // operator restarted it by hand. `host_budget` is one number for every process covering everything the tier
    // costs the machine (the region's runs plus each process's private buffers), and `host_floor` is the
    // MemAvailable level the tier sheds to before the machine runs out. Both live in the region's header, so two
    // replicas cannot hold two different ideas about what the host can spare.
    //

    // what a process holds outside the region that the host budget still counts. A process writes only its own
    // attach slot, and a reap drops a dead process's share along with its slot.
    enum common_shm_private {
        COMMON_SHM_PRIVATE_POOL   = 0,   // state-buffer slabs mapped privately because the region had no room
        COMMON_SHM_PRIVATE_COPIES = 1,   // the server's sequence copies: state held in a plain vector
    };

    void set_private(int which, size_t bytes);

    // what the tier costs the host right now: the pages the region has plus every live process's private bytes
    size_t host_used() const;

    // MemAvailable from /proc/meminfo, or 0 when it cannot be read - which is never a reason to shed anything
    static size_t host_available();

    // give up to `want` bytes back to the host: empty slabs first, then the LRU's unleased entries. Nothing is
    // written, because every one of them is already on disk. A reclaimed run that is page-aligned is munlocked
    // and punched so its pages actually leave, and stays unpinned until the keeper re-pins it after the host
    // recovers. Returns the bytes reclaimed.
    size_t shed(size_t want, size_t * n_runs = nullptr);

    // what the last pressure check could not cover. The region cannot spill a resident cache entry or drop a
    // suspended generation - only the server can reach those - so it reports how far short it fell
    size_t pressure_deficit() const { return pressure_bytes; }

    // the host-wide budget and the MemAvailable floor this process was asked for: 0 and -1 mean "no opinion" and
    // leave whatever the region already decided. The first process to name one lays it down; any other that names
    // a different figure logs it, for the same reason the file's size wins
    void set_host_limits(size_t host_budget, long long host_floor);

    struct stats {
        size_t budget      = 0;
        size_t used        = 0;      // run bytes held by entries, published or in flight
        size_t n_entries   = 0;
        size_t leased      = 0;      // entries with a lease out right now
        size_t slab_bytes  = 0;      // published slabs: no data, first to go
        size_t n_slabs     = 0;
        size_t locked      = 0;      // bytes this process has mlocked so far
        size_t free_bytes  = 0;      // unallocated runs

        // the host side: what the tier costs the machine, and how much room the machine said it has
        size_t host_used      = 0;   // the region's pages plus every live process's private bytes
        size_t region_pages   = 0;   // the bytes the region's file actually has behind it
        size_t private_pool   = 0;   // every live process's privately mapped state-buffer slabs
        size_t private_copies = 0;   // every live process's sequence copies
        size_t host_budget    = 0;   // 0 = the region's own size is the only bound
        size_t host_floor     = 0;   // the MemAvailable level the tier sheds to
        size_t host_avail     = 0;   // what /proc said at the last check
        size_t short_by       = 0;   // still short of the floor after the last shed

        uint64_t shed_events  = 0;
        uint64_t shed_bytes   = 0;

        uint64_t published      = 0;
        uint64_t pub_bytes      = 0;
        uint64_t hits           = 0;
        uint64_t misses         = 0;
        uint64_t evicted        = 0;
        uint64_t evict_bytes    = 0;
        uint64_t refused        = 0; // publishes the budget would not fit
        uint64_t slab_takes     = 0;
        uint64_t slab_from_peer = 0; // slabs taken that a different process had been holding
        uint64_t reaped         = 0; // attach slots of processes that died
        uint64_t torn           = 0; // entries a dead process left unpublished
    };

    void snapshot(stats & out) const;

    // one line for the log, in the shape the [mem] line is in
    std::string line() const;

    // reap the attach slots of processes that are gone: their leases are dropped, their half-written entries
    // are reclaimed, and everything that indexes the entry table is rebuilt from it. Called at attach, when
    // the shared lock comes back from a dead owner, and by whoever wants a clean slate.
    void recover();

    // the two words a caller hashes its own identity into. Everything the region is keyed on goes through
    // here, so both replicas land on the same number for the same thing
    static void hash(const void * data, size_t n, uint64_t & key_hi, uint64_t & key_lo);

private:
    common_shared_ram() = default;

    static common_shared_ram * inst;

    void   init_header(size_t bytes);
    bool   attach_slot(std::string & err);

    void   lock()   const;    // takes the EOWNERDEAD path, which repairs the index before returning
    void   unlock() const;

    uint32_t * buckets() const;
    shm_entry * entries() const;
    shm_run *   runs() const;

    uint32_t bucket_of(uint64_t key_hi, uint64_t key_lo) const;
    uint32_t find_locked(uint64_t key_hi, uint64_t key_lo, uint32_t kind, bool include_dropped) const;
    void     link_hash_locked(uint32_t idx) const;
    void     unlink_hash_locked(uint32_t idx) const;

    void     lru_push_front_locked(uint32_t idx) const;
    void     lru_unlink_locked(uint32_t idx) const;

    bool     run_fits_locked(size_t align, size_t cap) const;
    bool     run_alloc_locked(size_t cap, uint64_t & off_out);
    void     run_insert_locked(uint64_t off, size_t len) const;
    void     run_remove_locked(uint32_t idx) const;
    void     run_free_locked(uint64_t off, size_t len) const;
    size_t   free_bytes_locked() const;

    uint32_t new_entry_locked() const;
    void     free_entry_locked(uint32_t idx) const;
    bool     evict_locked(size_t cap, bool allow_data) const;

    bool     slot_alive_locked(uint32_t i) const;
    size_t   reap_dead_locked() const;
    void     rebuild_index_locked() const;
    void     recover_locked() const { rebuild_index_locked(); }

    void     start_keeper_thread();
    void     register_device_ranges() const;

    // the runs this process punched to hand their pages back, so the keeper can pin them again once the host has
    // room. Per-process by nature: the region says what is allocated, this says what is still pinned here
    void     punch_run(uint64_t off, size_t len);
    size_t   repin_punched();

    // the bytes the region's file has behind it: what it costs the host, whether or not entries hold them
    size_t   region_pages() const;

    void * base       = nullptr;
    int    fd         = -1;
    size_t size       = 0;
    bool   created    = false;
    uint32_t my_slot  = 0;      // this process's attach slot, stamped into every entry it writes

    std::string path;

    // written by the thread that locks the pages, read by the log
    volatile uint64_t locked_bytes = 0;

    // the keeper's last reading of the host, for the log line
    volatile uint64_t host_avail_bytes = 0;

    // the keeper: pins the payload at startup, then watches the host budget and the MemAvailable floor for the
    // life of the process. Joinable, because it touches the mapping and the mapping goes away in the destructor
    std::thread         keeper;
    volatile bool       keep_running = true;
    volatile uint64_t   pressure_bytes = 0;
    volatile uint64_t   last_press_ms  = 0;   // when the last pressure line was said, for the throttle

    std::mutex                            punched_mtx;
    std::vector<std::pair<uint64_t, size_t>> punched;

    // this process's own view of what it did with the region: diagnostics, and mutable so a read can count
    mutable stats counters;
};

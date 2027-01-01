#pragma once

#include "granule-arena.h"

#include "llama.h" // llama_pos

#include <cstddef>
#include <cstdint>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <map>
#include <set>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

//
// content-addressed KV row groups in append-only packs. A group is the rows one sequence holds for one window of
// absolute positions - the bytes llama_state_seq_get_data_span() writes - so a conversation is a list of
// (window, hash) pairs and two that share a prefix share its groups, one copy on disk. The caller owns the
// refcounts, and a restart that has read no records must not punch what it has not read.
//

// which window of which model a group covers. the window length is part of the identity on purpose: a store run
// with another window would otherwise read a short group as the first half of a longer one
struct cache_group_key {
    std::string model_key;  // the same fingerprint the spill files carry, so one directory can hold several models
    llama_pos   pos_lo   = 0;
    int32_t     n_window = 0;

    bool operator==(const cache_group_key & other) const {
        return pos_lo   == other.pos_lo
            && n_window == other.n_window
            && model_key == other.model_key;
    }

    bool operator<(const cache_group_key & other) const {
        if (pos_lo != other.pos_lo) {
            return pos_lo < other.pos_lo;
        }

        if (n_window != other.n_window) {
            return n_window < other.n_window;
        }

        return model_key < other.model_key;
    }

    std::string to_string() const;
};

// a group's identity: the window, and the bytes that were written into it. a record reuses a group only when the
// key and the hash both match - the key alone would let a rewritten window be read as the old one, and the hash
// alone would let a group from another window be read at this one's positions
struct cache_group_id {
    cache_group_key key;
    uint64_t        hash_hi = 0;
    uint64_t        hash_lo = 0;

    bool operator==(const cache_group_id & other) const {
        return key == other.key && hash_hi == other.hash_hi && hash_lo == other.hash_lo;
    }

    bool operator<(const cache_group_id & other) const {
        if (!(key == other.key)) {
            return key < other.key;
        }

        if (hash_hi != other.hash_hi) {
            return hash_hi < other.hash_hi;
        }

        return hash_lo < other.hash_lo;
    }
};

// the result of an append: the identity the group landed under, and whether any bytes moved
struct cache_group_append {
    cache_group_id id;
    size_t bytes_written = 0; // 0 when the group was already there
    bool   deduped         = false;
};

struct cache_pack_stats {
    size_t n_packs     = 0;
    size_t n_groups    = 0; // indexed groups, referenced or not
    size_t n_referenced = 0;

    size_t bytes_payload   = 0; // payload bytes of the indexed groups
    size_t bytes_cursor    = 0; // what the packs hold, per the index's write cursors
    size_t bytes_file      = 0; // what the pack files claim, apparent size
    size_t bytes_reclaimable = 0; // unreferenced groups plus the dead tail a crash left before its journal record

    size_t n_torn_records = 0; // journal records that were ignored: a torn tail, or a record past the pack's end
    bool   punch_supported = true;
};

// aligned buffers for group reads, kept between restores: every group of a model has one of a few sizes, so a
// restore storm reuses what the last one freed instead of churning the heap. Reuse is best fit and only up to
// 1/8 over the request, so a small read never pins a big buffer; the idle bytes are capped, not the count
class cache_buf_pool {
public:
    // `max_idle_bytes` 0: nothing is kept, every buffer goes back to the heap
    explicit cache_buf_pool(size_t max_idle_bytes);
    // [l2-reserve] a fixed pool: `n` buffers of `cap` bytes made now, nothing allocated later, any idle buffer at least
    // as large as an ask serves it. What the two restore paths that cannot yield read through
    cache_buf_pool(size_t n, size_t cap);
    // [mem-static] one region of `bytes` mapped now, prefaulted and locked; an ask takes the exact run of 4 KiB
    // pages it needs out of it and a full region is "not now". Nothing is allocated after construction
    struct region_t {};
    cache_buf_pool(region_t, size_t bytes);
    ~cache_buf_pool();

    cache_buf_pool(const cache_buf_pool &) = delete;
    cache_buf_pool & operator=(const cache_buf_pool &) = delete;

    // the process's pool, capped by LLAMA_SERVER_L2_BUF_POOL_MIB. Never destroyed: a store may free into it at exit
    static cache_buf_pool & shared();
    // [mem-static] make the shared pool a region of `bytes` before its first use; false when it already exists or the
    // mapping failed
    static bool make_shared_static(size_t bytes);
    // the region's bytes, 0 for a pool that allocates its buffers
    size_t region_bytes() const { return region_bytes_; }

    // [l2-ring] the bytes one restore ring may hold in flight (LLAMA_SERVER_L2_RING_MIB, default 64). The readers'
    // cap is a whole number of these (LLAMA_SERVER_L2_RINGS, default 8) unless LLAMA_SERVER_L2_BUF_OUT_MIB names it
    static size_t ring_bytes();
    // the readers' cap a shared pool gets: LLAMA_SERVER_L2_RINGS x ring_bytes(), or LLAMA_SERVER_L2_BUF_OUT_MIB/BYTES
    static size_t readers_cap();

    // at least `cap` bytes, ALIGN aligned; `got` is the real capacity. nullptr when the allocation failed, or "not
    // now" (`*not_now` set) when a fresh allocation would take the bytes readers hold past the readers' cap: the
    // caller waits, yields or skips, nothing is allocated past the cap. An idle buffer is reused either way, so what
    // the pool holds is at most the readers' cap plus the idle cap. A
    // request larger than the whole cap is a failure, not "not now": no give_back could ever make room for it
    uint8_t * acquire(size_t cap, size_t & got, bool * not_now = nullptr);
    // wait up to `ms` for a give_back; false when none came
    bool      wait_give_back(int64_t ms);
    void      give_back(uint8_t * p, size_t cap);

    // [mem-static] a region is host memory whether or not anyone holds it. With nothing out of it for idle_ms the
    // whole mapping goes back to the OS, and the next ask maps and locks it again before it serves anyone;
    // returns the bytes released from the mapping, 0 for a heap pool or one still in use
    size_t    release_idle(int64_t idle_ms);

    // what a fresh allocation is rounded to: 16 steps per power of two, so a class is within 1/16 of any request
    // in it and the reuse rule always finds it
    static size_t size_class(size_t n);

    struct counters {
        uint64_t n_alloc    = 0; // fresh allocations
        uint64_t n_reuse    = 0; // requests served from idle buffers
        uint64_t n_free     = 0; // buffers handed back to the heap
        size_t   n_idle     = 0;
        size_t   bytes_idle = 0;
        size_t   bytes_out  = 0; // held by readers now
        size_t   peak_out   = 0; // the most ever held by readers at once
        uint64_t n_not_now  = 0; // fresh allocations refused at the out cap
    };

    counters stats() const;
    // [pool-gauges] the pool's figures read without its mutex, published where it accounts
    size_t   bytes_out_now() const { return pub_bytes_out_.load(std::memory_order_relaxed); }
    size_t   peak_out_now()  const { return pub_peak_out_.load(std::memory_order_relaxed); }
    size_t   bytes_idle_now() const { return pub_bytes_idle_.load(std::memory_order_relaxed); }
    // [mem-pool-idle] what an ask may still take: the idle bytes, and the whole region when it was released idle
    size_t   bytes_free_now() const { return pub_bytes_free_.load(std::memory_order_relaxed); }
    size_t   max_idle_bytes() const { return max_idle_; }
    size_t   max_out_bytes() const { return max_out_; }
    bool     fixed() const { return fixed_; }
    // [read-size] the largest single ask this pool can serve: one buffer of a fixed pool or a region, a fresh
    // allocation's cap for the heap, SIZE_MAX when nothing caps it
    size_t   max_buf_bytes() const {
        if (fixed_) {
            return region_bytes_ > 0 ? region_bytes_ : buf_cap_;
        }
        return max_out_ > 0 ? max_out_ : SIZE_MAX;
    }
    // the readers' cap in bytes, 0 = none: for tests, which cannot set it per pool through the environment
    void     set_max_out_bytes(size_t n) { std::lock_guard<std::mutex> lk(mtx_); max_out_ = n; }

    // [l2-ring] the readers' cap split among the streams reading now: a stream's ring is at most this, so
    // concurrent restores do not hold more than the cap between them and wait on one another's rings
    void   add_reader()    { n_readers_.fetch_add(1, std::memory_order_relaxed); }
    void   remove_reader() { n_readers_.fetch_sub(1, std::memory_order_relaxed); }
    size_t fair_bytes() const;

private:
    struct item {
        uint8_t * p;
        size_t    cap;
    };

    mutable std::mutex      mtx_;
    std::condition_variable cv_out_; // a give_back, for a reader told "not now"
    std::vector<item>       idle_; // oldest first: an over-cap give_back frees from the front
    size_t                  max_idle_;
    size_t                  buf_cap_ = 0; // a fixed pool's one buffer's size
    bool                    region_pool_     = false; // [mem-static] one mapping, not heap buffers
    uint8_t *               region_base_     = nullptr;
    size_t                  region_bytes_    = 0;     // kept across a release: the size the next map gets
    int64_t                 region_free_us_  = 0;     // when the region last had nothing out of it
    granule_arena           region_;
    // [mem-static] map and lock the region after a release; false when the mapping failed. Caller holds mtx_
    bool map_region_locked();
    size_t                  max_out_ = 0; // 0 = no cap
    bool                    fixed_   = false; // [l2-reserve] the buffers made at construction are all there is
    counters                c_;
    std::atomic<size_t>     pub_bytes_out_{0};
    std::atomic<size_t>     pub_peak_out_{0};
    std::atomic<size_t>     pub_bytes_idle_{0};
    std::atomic<size_t>     pub_bytes_free_{0};
    std::atomic<size_t>     n_readers_{0};
    void publish_counters() {
        pub_bytes_out_.store(c_.bytes_out, std::memory_order_relaxed);
        pub_peak_out_.store(c_.peak_out, std::memory_order_relaxed);
        pub_bytes_idle_.store(c_.bytes_idle, std::memory_order_relaxed);
        // a released region is not resident, but the next ask gets all of it back
        pub_bytes_free_.store(c_.bytes_idle + (region_pool_ && region_base_ == nullptr ? region_bytes_ : 0),
                              std::memory_order_relaxed);
    }
};

// [direct] CACHE_DIRECT_BUF_CAP bytes, cache_pack_store::ALIGN aligned, shared by every direct writer: one is made
// per writer that runs at the same time, then they are reused. nullptr when the first allocation failed
constexpr size_t CACHE_DIRECT_BUF_CAP = 8u << 20;
uint8_t * cache_direct_buf_take();
// [mem-static] make `n` buffers now; from then on a take waits up to 2 s for one and never allocates
bool      cache_direct_buf_make_static(size_t n);
void      cache_direct_buf_give(uint8_t * b);

// the bytes of one group on their way out of a pack, aligned to ALIGN so a direct read can land in them: the
// restore's own memory is then the only copy, and nothing memcpy's a pack out of the page cache. `size()` is what
// the group holds, `capacity()` what the read asked the disk for - a direct read is rounded up to ALIGN
class cache_group_bytes {
public:
    cache_group_bytes() = default;
    ~cache_group_bytes() { release(); }

    cache_group_bytes(const cache_group_bytes &) = delete;
    cache_group_bytes & operator=(const cache_group_bytes &) = delete;

    cache_group_bytes(cache_group_bytes && other) noexcept
        : ptr_(other.ptr_), n_(other.n_), cap_(other.cap_), pool_(other.pool_) {
        other.pool_ = nullptr;
        other.ptr_ = nullptr;
        other.n_   = 0;
        other.cap_ = 0;
    }

    cache_group_bytes & operator=(cache_group_bytes && other) noexcept {
        if (this != &other) {
            release();
            ptr_ = other.ptr_;
            n_   = other.n_;
            cap_ = other.cap_;
            pool_ = other.pool_;
            other.pool_ = nullptr;
            other.ptr_ = nullptr;
            other.n_   = 0;
            other.cap_ = 0;
        }
        return *this;
    }

    // room for a read of `cap` bytes, ALIGN aligned. false when the allocation failed. With a pool the buffer
    // comes from it and release() gives it back there
    bool reserve(size_t cap, cache_buf_pool * pool = nullptr, bool * not_now = nullptr);
    // the group really holds `n` bytes: what a hash and an install are given
    void commit(size_t n) { n_ = n <= cap_ ? n : cap_; }

    uint8_t *       data()       { return ptr_; }
    const uint8_t * data() const { return ptr_; }
    size_t          size() const { return n_; }
    size_t          capacity() const { return cap_; }
    bool            empty() const { return ptr_ == nullptr || n_ == 0; }

    void release();

private:
    uint8_t * ptr_ = nullptr;
    size_t    n_   = 0;
    size_t    cap_ = 0;
    cache_buf_pool * pool_ = nullptr;
};

// a group the stream lent out: valid until the next next() or cancel() on that stream
struct cache_group_view {
    const uint8_t * ptr = nullptr;
    size_t          n   = 0;

    const uint8_t * data() const { return ptr; }
    size_t          size() const { return n; }
    bool            empty() const { return ptr == nullptr || n == 0; }
};

// where a group's bytes go when the caller owns the memory: a checkpoint state's buffer, which the resume reads
// from directly, so copying the read into it afterwards is a second trip over the same bytes. `n` is the length
// the caller expects, `cap` how many bytes it made room for - a direct read rounds the payload up to ALIGN and
// needs the room, and a destination without it comes in through a bounce
struct cache_group_dst {
    uint8_t * ptr = nullptr; // null: this id's bytes are not wanted, and the store does not read them
    size_t    n   = 0;
    size_t    cap = 0;
};

class cache_pack_store {
public:
    // `dir` is the cache directory - the same one the spill files live in, the file prefixes differ.
    // `n_window` is stamped into every key this store writes. `pack_max_bytes` rotates the pack files: it
    // bounds how much one file has to hold after a hole is punched, not how big a group can be. `prefix` names
    // the store's files, so two stores over one directory never read each other's packs
    cache_pack_store(std::string dir, std::string model_key, int32_t n_window, size_t pack_max_bytes = 1ull << 30,
                     std::string prefix = "pkp-", bool read_only = false);

    // the pool form: one store over several directories, one per device, each holding whole packs. A group lives
    // in exactly one of them - nothing is mirrored - and a new pack goes to the directory with the least bytes
    // written to it so far this run, which with one writer is what spreads the devices
    cache_pack_store(std::vector<std::string> dirs, std::string model_key, int32_t n_window,
                     size_t pack_max_bytes = 1ull << 30, std::string prefix = "pkp-", bool read_only = false);

    // rebuild the index from the journals. a directory that does not exist is created, unless this store is
    // read-only - a peer's directory is not ours to create. a pack whose journal cannot be read is skipped and
    // logged, never deleted: files of another version are not ours to interpret
    bool open(std::string & err);

    // [shard] other keys this model's packs were named by (the path key under --cache-tier-model-key content): read and
    // punched like the store's own, never appended to. Set before open()
    void set_aliases(std::vector<std::string> keys) { aliases_ = std::move(keys); }

    // index what the directory gained since open(): the packs that appeared, and the journal bytes appended to the
    // ones this store already held. For a read-only store over a directory another process keeps writing, where a
    // full open() would replay every journal again for one new group. Returns how many groups were added
    size_t refresh(std::string & err);

    // the hash the store keys on. exposed so a caller that has the bytes can name the group it means to write -
    // a record header lists (window, hash) pairs, and the seat computes them as it writes the groups
    static void hash128(const void * data, size_t n, uint64_t & hash_hi, uint64_t & hash_lo);

    // write a group. a group whose key and hash are already indexed is not written again: the bytes the caller
    // handed over are dropped and deduped is set, which is the whole point of the store. false only on an I/O
    // error, which the caller treats as "this snapshot did not land" - the conversation in RAM is unaffected
    bool append(const cache_group_key & key, const void * data, size_t n, cache_group_append & out, std::string & err);

    // append a group whose hash the caller already computed, so the payload write and its journal record can
    // happen later on a writer thread. The store does not re-hash what it is handed - a hash the caller got wrong
    // is caught by read()'s verify - because re-hashing would be the cost this call exists to avoid
    bool append_id(const cache_group_id & id, const void * data, size_t n, bool & deduped, std::string & err);

    // one group on its way in: the identity the caller computed with hash128, and the bytes it stands for. The
    // bytes are read once, so the caller keeps them until the call returns
    struct group_write {
        cache_group_id id;
        const void *   data;
        size_t         n;
    };

    // write a batch of groups with one writer thread per device of the pool, and return how many devices took
    // bytes. `deduped[i]` says the group was already held and nothing was written for it; `written[i]` says the
    // group is in the index - and so readable - when this returns. A device that refuses its share is taken out
    // of placement for a while and its unwritten groups go to the devices that are left, one at a time. Nothing is
    // indexed before its journal record is on disk, so no reader can find a half-written group
    size_t append_groups(const std::vector<group_write> & groups, std::vector<char> & deduped,
                         std::vector<char> & written, std::string & err);

    // [stream] a group whose `n` bytes are produced in pieces straight into one direct-write buffer: `fill` writes into
    // `buf` (`cap` bytes) and hands each piece to `put`, every one `cap` bytes but the last. The file holds what
    // append_groups writes for the same bytes. `valid`, when set, is asked once the bytes are written and before the
    // group is indexed: false leaves them dead space. False with `busy` set: no direct-write buffer was free
    using stream_put  = std::function<bool(const uint8_t * p, size_t n)>;
    using stream_fill = std::function<bool(uint8_t * buf, size_t cap, const stream_put & put)>;
    bool append_stream(const cache_group_id & id, size_t n, const stream_fill & fill, bool & deduped, bool & busy,
                       std::string & err, const std::function<bool()> & valid = nullptr);

    bool exists(const cache_group_id & id) const;

    // the same question for a caller that is about to write or name this group: a group a write has promised and not
    // landed yet counts as here. Asking exists() instead wrote a checkpoint state a second time when the first write
    // was still on its way, and left a state the same pass could have named out of its record. The same rule
    // n_missing() and pin_missing() already answer by
    bool exists_or_pinned(const cache_group_id & id) const;

    // [ckpt-tier] a group that exists on its own: a tier copy no record has named yet. Once no pin and no record
    // holds it, it is dead and reclaim() may give its bytes back
    void mark_lived(const std::vector<cache_group_id> & ids);

    // does this directory of the pool take writes now? a device that refused the bytes is out until its wait runs
    // out, and everything that places bytes - a pack, a record - asks before it writes there
    bool dir_takes_writes(size_t d) const;

    // [dir-caps] the room each directory has left under its own cap, as the caller counts it; ROOM_READ_ONLY takes a
    // directory out of placement for good. Once set, a new group goes to the device with the most room, less what
    // this store placed since, ties to the least written-to this run. Never set = placement by bytes written alone
    static constexpr int64_t ROOM_READ_ONLY = INT64_MIN;
    void set_dir_room(const std::vector<int64_t> & room);
    // add to out[d] the payload this store holds in directory d, plus what it has placed there and not indexed yet
    void add_bytes_by_dir(std::vector<uint64_t> & out) const;
    // whether any of these ids sits in a pack of directory d
    bool any_in_dir(const std::vector<cache_group_id> & ids, size_t d) const;

    // read a group's payload. `verify` recomputes the hash and fails on a mismatch: a torn page then costs one
    // pass over bytes that were read from disk anyway, and the caller treats it as a lost group (the restore
    // fails and the seat prefills) instead of restoring rows that are not the conversation's
    bool read(const cache_group_id & id, std::vector<uint8_t> & out, bool verify, std::string & err);

    // read many groups at once and verify each: the groups are looked up under the lock, then each pack file is
    // read by several threads at once, so a conversation whose rows sit on two devices reads both at their own
    // speed instead of one read at a time. The buffers come back in the order the ids were given - an id naming no
    // rows comes back empty, and the caller installs in window order - and the return says how many of the store's
    // directories the read spanned. It is 0 when there was nothing to read; a failure is in `err`, and no buffer is
    // left half-filled
    size_t read_many(const std::vector<cache_group_id> & ids, std::vector<cache_group_bytes> & out, std::string & err);

    // the same parallel direct read, into memory the caller owns: nothing is allocated here, and nothing is
    // copied out of an allocation afterwards. `dsts` is one entry per id - a null `ptr` says the caller does not
    // want that id's bytes, and an id whose hash is zero names nothing and is skipped either way. A destination
    // that cannot hold the group it was given is an error, and so is a group that cannot be read: the destinations
    // then hold bytes that are not the record's, and the caller throws them away. The return is the number of
    // directories the read spanned, as in read_many()
    size_t read_many_into(const std::vector<cache_group_id> & ids, std::vector<cache_group_dst> & dsts,
                          std::string & err);

    // where each of these ids lives, resolved under the lock and read without it. An id whose hash is zero names
    // nothing and is left out; an id the index does not hold is an error. `i` is the index the id was given under,
    // so a reader that installs in order can map a group back to the id that named it
    struct located_group {
        size_t         i      = 0;
        int            dir    = 0;
        std::string    path;
        uint64_t       offset = 0;
        size_t         size   = 0;
        cache_group_id id;

        // [copies] the same bytes in other packs (another peer's): read in order when this one fails
        struct copy_at {
            int         dir    = 0;
            std::string path;
            uint64_t    offset = 0;
            size_t      size   = 0;
        };
        std::vector<copy_at> alts;
    };

    // `owner`: the directory of the record being read (a peer's base URL and dir). Its copy of a group is read
    // first, the others after it
    bool locate(const std::vector<cache_group_id> & ids, std::vector<located_group> & out, std::string & err,
                const std::string & owner = std::string()) const;

    // [copies] the copy of `id` at `path`/`offset` failed its read (punched, gone, short, bad hash): it leaves the
    // index, and the next copy takes its place. False when it was the last one: the group is gone from this store
    bool drop_copy(const cache_group_id & id, const std::string & path, uint64_t offset);

    // [copies] the copy of `id` at `path`/`offset` in this (local, writable) store read back as other bytes: it
    // leaves the index. Never punches: whatever made it zeros already gave the space back
    void drop_local(const cache_group_id & id, const std::string & path, uint64_t offset);

    // [copies] how many copies of `id` the index knows, for tests and logs
    size_t n_copies(const cache_group_id & id) const;

    // [copies] a punch is recorded next to its pack in pkp-<key>-<seq>.holes, a file of journal-shaped records:
    // a reader of the pack over the network cannot see a hole, and a new record type in the journal would make an
    // older reader drop every record after it
    static std::string holes_path(const std::string & pack_path);
    bool locate_one(const cache_group_id & id, located_group & out) const;

    // [read-rate] the device directory a located dir index names: a peer store's preferred local copy is named
    // by this box's directory, not the peer's. Empty when no directory of the store has that index
    std::string dir_path(int dir) const;

    // [read-rate] the bytes these ids hold per device directory, resolved from the index alone (no read): what
    // a restore of them would pull off each device
    bool bytes_by_device(const std::vector<cache_group_id> & ids, std::map<std::string, size_t> & out,
                         const std::string & owner = std::string()) const;

    // [read-size] what the group reads asked the device for since the last reset: the calls, their bytes, the
    // largest request, and how many stream reads the queue let run at once over its depth
    struct read_stats {
        uint64_t calls          = 0;
        uint64_t bytes          = 0;
        uint64_t max_bytes      = 0;
        uint64_t in_flight      = 0;
        uint64_t peak_in_flight = 0;
        uint64_t queue_depth    = 0;
    };
    static read_stats read_stats_get();
    static void       read_stats_reset();

    // [l2-reserve] one group read in pieces through memory the caller owns, for a group larger than the caller's
    // buffer: the bytes come out in order, and the caller hashes them as they come if it needs the verify the
    // stream makes before handing a whole group over. Resolved the way locate() does, including a local copy a
    // peer's store prefers
    struct piece_reader {
        piece_reader() = default;
        ~piece_reader() { close(); }

        piece_reader(const piece_reader &) = delete;
        piece_reader & operator=(const piece_reader &) = delete;

        bool open(const cache_pack_store & store, const cache_group_id & id, std::string & err);
        // the next bytes of the group into `dst`, which holds `cap` bytes: at most `n` of them. 0 at the end, or
        // on failure with `err` set
        size_t read(uint8_t * dst, size_t cap, size_t n, std::string & err);

        size_t size() const { return size_; }
        int    dir()  const { return dir_; }
        void   close();

    private:
        int         fd_     = -1;
        bool        direct_ = false;
        bool        remote_ = false;
        std::string path_;
        int         dir_    = -1;
        uint64_t    offset_ = 0;
        size_t      size_   = 0;
        size_t      done_   = 0;
    };

    // [shard] a store this one's reads try first: a peer's store over the network prefers this box's own packs,
    // so the part of a conversation this box already holds (a shared preamble) is not fetched. Set before use
    void set_prefer(cache_pack_store * other) { prefer_ = other; }
    // [ladder] whether a read of this id finds bytes: the preferred store or this one's index
    bool readable(const cache_group_id & id) const;
    size_t n_preferred() const { return n_preferred_.load(); }

    // where read_many() and stream take their buffers: the process's pool unless a caller gives another, which
    // must outlive the store and every buffer it handed out
    void set_buf_pool(cache_buf_pool * pool) { buf_pool_ = pool != nullptr ? pool : &cache_buf_pool::shared(); }
    cache_buf_pool * buf_pool() const { return buf_pool_; }

    // a group read in flight, a ring of slots deep: the caller installs one group while the ones after it are still
    // being read, so a restore of hundreds of groups holds `ring` of them at a time instead of all of them. The
    // groups come back in the order the ids were given, and a group that cannot be read or does not verify stops
    // the stream with `err` set - nothing after it is handed out, so no caller can install past a hole
    class stream {
    public:
        stream() = default;
        ~stream();

        stream(const stream &) = delete;
        stream & operator=(const stream &) = delete;

        // start reading `ids` out of `store`: at most `ring` groups and `ring_bytes` of buffers in flight (0: the
        // pool's ring_bytes()), and always the group the caller waits for, however large. False when there is
        // nothing to read: no ids, or every one of them names no rows. The store must outlive the stream
        // `pool`: where the ring takes its buffers instead of the store's. `no_wait`: a slot told not-now fails the
        // stream instead of waiting for a buffer to come back (a caller that holds the loop cannot wait on others)
        // Buffers are taken in group order, so a stream waiting for its first group's buffer holds none: a stream
        // takes memory only once its first group fits, and cannot wait on its own later groups
        // `owner`: the record's directory, whose copy of each group is read first (see locate())
        bool begin(cache_pack_store & store, const std::vector<cache_group_id> & ids, size_t ring,
                   cache_buf_pool * pool = nullptr, bool no_wait = false, size_t ring_bytes = 0,
                   const std::string & owner = std::string());

        // the next group in the order the ids were given: `i` is its index among them. False when the stream is
        // finished or failed, and then `err` says which. The bytes stay the stream's: `buf` is valid until the next
        // next() or cancel(), which is what lets a ring slot keep its buffer from one group to the next
        bool next(size_t & i, cache_group_view & buf, std::string & err);

        // stop early: the workers give their slots back and the stream is finished. Called by the destructor
        void cancel();

        // [shard] whether next() would return without waiting: the group is read, the read failed, or it is over.
        // A sliced install over the network asks this so the loop never waits on the wire. Asking gives back the
        // group the caller holds, as next() would: a group past the ring is admitted only once that one is back
        bool ready();
        // the same, waiting up to `us` for it: a loop with nothing else to do sleeps here instead of spinning
        bool wait_ready(int64_t us);

        // [read-workers] N > 0: the groups are read by N threads that take the next turn whatever its pack, instead
        // of one thread per pack file. A record spread over many packs otherwise reads about one group at a time
        static void set_workers(int n);
        static int  workers();

        // [read-rate] the bytes this stream read from each device directory: what a restore's rate was, per device
        std::vector<std::pair<std::string, size_t>> device_bytes();

        size_t n_devices() const { return n_dev_; }
        bool   started()   const { return started_; }
        // [row-prefetch] the groups not read yet come from `pool` from now on. An install that claims a read-ahead
        // must not wait for arena buffers that restores still waiting for cells hold: what was read ahead stays
        // in the arena until it is installed, the rest is read through the shared pool like any restore
        void use_pool(cache_buf_pool * pool);

        // [row-prefetch] the bytes of pool buffers this stream holds now, read ahead and not installed yet
        size_t held_bytes() { std::lock_guard<std::mutex> lk(mtx_); return held_bytes_; }
        // [row-prefetch] the read stopped on an error: a stream kept for later is not handed to an install then
        bool   failed_now() { std::lock_guard<std::mutex> lk(mtx_); return failed_; }
        // the largest group this stream reads, in bytes as read (ALIGN rounded)
        size_t max_group_bytes() const { return max_group_; }
        // begin() refused: the pool is fixed and a group is larger than its buffers. Nothing was read or asked for
        bool   too_big() const { return too_big_; }

    private:
        struct slot {
            cache_group_bytes buf;
            size_t            bytes = 0; // buf.capacity(), kept under mtx_ for the ring's byte count
            int               state = 0; // 0 free, 1 being read, 2 ready
        };

        // [read-size] a run of groups contiguous in one pack: one aligned read (up to the coalescing cap) serves
        // every group of the run, instead of a read of its own per group
        struct group_run {
            size_t       first = 0; // index into want_ of its first group
            size_t       n     = 0; // groups in it
            size_t       bytes = 0; // sum of their ALIGN-rounded sizes, what one read asks for
            int          dir   = 0;
            std::string  path;
            std::string  dir_name;
        };

        struct job {
            std::string         path;
            int                 dir = 0;
            std::vector<size_t> at; // indices into runs_, in the order they were appended
        };

        void finish();
        // the groups the caller holds are done with: their slot may take the run `ring` places ahead
        void release_held();
        // every slot's buffer back to the pool, once no worker can touch them
        void drop_bufs();
        // whether a buffer of `cap` serves a group of `need` without a size-class change
        bool buf_fits(size_t cap, size_t need) const;
        // under mtx_: the buffers free slots kept for later runs go back to the pool. A slot told not-now
        // calls this first, so a stream never waits on bytes it holds itself
        size_t drop_kept_locked(size_t except);
        // one admitted run: its buffer, the read and the verify of every group in it. False when the worker
        // should stop
        bool read_run(size_t run, int fd, bool direct);
        // under mtx_: whether `run` may take a buffer now (the ring's order, slots and bytes)
        bool admit_ok_locked(size_t run) const;

        std::atomic<cache_buf_pool *> pool_ {nullptr};   // [row-prefetch] swapped once when an install claims a read-ahead
        cache_pack_store *         store_ = nullptr; // [copies] told which copy failed, so the next read skips it
        bool                       registered_ = false; // counted on the pool's reader list
        bool                       no_wait_ = false;
        bool                       held_      = false;
        size_t                     held_slot_ = 0;
        size_t                     held_run_  = 0;
        std::vector<located_group> want_;
        std::vector<size_t>        need_; // per group: the bytes its read asks for (ALIGN rounded)
        std::vector<group_run>     runs_;
        std::vector<size_t>        run_of_;
        std::vector<size_t>        need_run_; // per run: the bytes its one read asks for (ALIGN rounded)
        std::vector<job>           jobs_;
        std::vector<slot>          slots_;
        std::vector<std::thread>   threads_;
        std::vector<std::pair<std::string, size_t>> read_bytes_; // per device directory, under mtx_
        std::mutex                 mtx_;
        std::condition_variable    cv_;
        std::string                err_;
        size_t                     turn_      = 0; // the next group the caller takes
        size_t                     delivered_runs_ = 0; // how many runs the caller has released: what frees a slot
        size_t                     admitted_  = 0; // the next run allowed to take a buffer: they go in order
        size_t                     ring_bytes_ = 0;
        size_t                     held_bytes_ = 0; // what the slots' buffers hold, under mtx_
        size_t                     max_group_ = 0;
        bool                       too_big_   = false;
        size_t                     n_dev_     = 0;
        size_t                     n_jobs_    = 0;
        size_t                     claim_     = 0; // [read-workers] the next run a worker takes, under mtx_
        bool                       started_   = false;
        std::atomic<bool>          stop_ {false};
        bool                       failed_    = false;
        size_t                     fail_turn_ = SIZE_MAX; // the earliest group index that failed

        // what the read cost, for the restore's phase line: the disk time and the verify time summed over the
        // reader threads, and when the read began. Read by the caller once the drain is done
        std::atomic<int64_t> disk_us_ {0};
        std::atomic<int64_t> verify_us_ {0};
        int64_t              began_us_ = 0;
        int64_t              done_us_  = 0; // when the last group went out, so the wall stops there

    public:
        int64_t disk_us()   const { return disk_us_.load(); }
        int64_t verify_us() const { return verify_us_.load(); }
        // how long the read has been running, from begin() to now
        int64_t wall_us()   const;
    };

    // a record took / dropped this group. nothing is reclaimable while a record holds it; the store never refs
    // or unrefs anything on its own
    bool ref(const cache_group_id & id);
    bool unref(const cache_group_id & id);

    // whether the store holds an id, and holding it for the caller if it does. One lock, one answer: a check that
    // was answered under one lock and acted on under another let a punch on the writer's thread take the group in
    // between, and the record that followed named rows which were gone
    bool exists_and_pin(const cache_group_id & id);

    // the ids of a job that failed after its rows reached the packs: no record will name them, so they are dead -
    // but they were written by this run, which is what mark_seeded() would have said at the next open
    void orphan(const std::vector<cache_group_id> & ids);

    // hold these ids against a punch for as long as a write is on its way to naming them. The references a record
    // gives are taken when the record LANDS, which is after its bytes were written; between those two moments an id
    // that an older record had already named sits at zero references, and a punch in that window takes back rows the
    // record about to land is naming - a conversation whose record points at bytes that are gone. A pin is that ref,
    // promised at the submit and handed over to the entry when it lands
    void pin(const std::vector<cache_group_id> & ids);
    void unpin(const std::vector<cache_group_id> & ids);

    // bumps whenever groups leave the index, so a caller that priced a list against the store can tell that a
    // later pin_missing() could answer differently without asking it
    uint64_t drop_epoch() const { return drops_.load(std::memory_order_relaxed); }

    // how many of these ids the store cannot read back - neither indexed, nor on its way in under a pin. A caller
    // holding a list of ids (a seat's write-through cursor) asks this before it writes a record that names them
    size_t n_missing(const std::vector<cache_group_id> & ids) const;

    // the same question for a caller that is about to name them: how many the store cannot produce, and a hold on
    // the ones it can. One lock, one answer - asking and then pinning left a window in which a punch took exactly
    // the groups the answer was about. The ids it holds are appended to `pinned`, for the caller to let go of
    size_t pin_missing(const std::vector<cache_group_id> & ids, std::vector<cache_group_id> & pinned);

    // the caller has finished naming the groups it holds. until this is said, reclaim() does nothing: at startup
    // every group looks unreferenced, and a store that punched before the records had been indexed would delete
    // every conversation in the cache directory. one call, after indexing the records, before the first reclaim
    void mark_seeded();

    bool seeded() const;

    // punch the unreferenced groups out of their packs and drop them from the index. returns the bytes punched.
    // called by the server when it has a moment - not from open(), and not from unref(), so the cost of a
    // reclaim never lands in the middle of a generation. a no-op until mark_seeded(). While a batch of groups is
    // being written it returns 0 at once instead of waiting for the batch, and says so through
    // reclaim_deferred(): the groups are still there for the next pass
    size_t reclaim(std::string & err);

    // did the last reclaim() leave its punch for the next pass because a batch was being written? asking clears it
    bool reclaim_deferred();

    // is a punch waiting for the writer to be between batches? set when reclaim() found one in flight, cleared
    // when a reclaim runs. The writer thread reads it after every job and runs the punch itself there
    bool punch_pending() const { return punch_pending_.load(); }

    // bytes that would be returned by reclaim() if it ran now
    size_t bytes_reclaimable() const;

    // what the pack files actually hold on disk (st_blocks), as opposed to the size they claim. after a punch the
    // two differ and the difference is the space that came back. 0 where the platform reports neither
    uint64_t bytes_allocated() const;

    // the payload stats() charges, by the pack file that holds it. A caller that measures a file's blocks charges
    // only what this leaves out, so a byte is counted once whichever accounting sees it first
    void payload_by_path(std::map<std::string, uint64_t> & out) const;

    size_t n_groups() const;

    size_t n_packs() const;

    cache_pack_stats stats() const;

    // one line: packs, groups, payload, and what is waiting to be punched
    std::string summary() const;

    const std::string & dir()  const { return dir_; }
    const std::string & model_key() const { return model_key_; }

    // the punch granularity. a group's range is padded to this in the pack, so punching it can never clip a
    // neighbour - the filesystem's hole granularity is the page, and 4 KiB is the page everywhere this runs
    static constexpr uint32_t ALIGN = 4096;

    // [l2-arena] group reads that went through a heap bounce (a destination that cannot take the padded read)
    static void bounce_stats(uint64_t & n_reads, uint64_t & bytes);

    static uint64_t align_up(uint64_t n) {
        return (n + ALIGN - 1) & ~(uint64_t) (ALIGN - 1);
    }

private:
    // the store is one model's: a key's model_key is its own, whatever a caller put there. A record's group list
    // carries the window and the hash and not the model - the file it comes from is already this model's - so a
    // lookup comparing a caller's empty string against the journal's fingerprint would never find a group on disk
    cache_group_id own(const cache_group_id & id) const;

    struct entry {
        cache_group_id id;

        int      pack   = -1;   // index into packs_
        uint64_t offset = 0;    // 4 KiB aligned
        uint64_t size   = 0;    // payload bytes, not padded

        int refs = 0;

        // [shard] found in a pack named by an alias key: readable, not counted as held by a writable store
        bool alias = false;

        // a group that a record has named at least once. refs alone cannot tell a dead group from one that is
        // mid-write - both sit at zero - and punching the second one deletes a conversation that is being
        // written right now. mark_seeded() says which zero-reference entries are dead, ref() marks the rest
        bool lived = false;

        // written by this run's writer rather than found on disk at open. The placement figure counts the bytes
        // this run wrote to each device, so only those bytes may be credited back when a punch gives them up: an
        // id replayed from a journal was never in the figure, and subtracting it pins that device near zero
        bool ours = false;

        // [copies] a read-only store's other copies of the same bytes, in other packs: up to three
        struct copy {
            int      pack   = -1;
            uint64_t offset = 0;
            uint64_t size   = 0;
        };
        std::vector<copy> more;
    };

    struct pack {
        std::string key;        // [shard] the key the pack is named by: model_key_, or an alias read but not appended to
        std::string path;       // pkp-<model_key>-<seq>.pack
        std::string journal;    // pkp-<model_key>-<seq>.log
        uint64_t    seq   = 0;
        uint64_t    cursor = 0; // next aligned write offset, per the index
        uint64_t    file   = 0; // apparent size
        int         dir   = 0;  // which of the store's directories holds it

        // journal bytes already read into the index: what refresh() continues from, so a record is replayed once
        uint64_t    journal_pos = 0;
        // [copies] .holes bytes already applied to the index
        uint64_t    holes_pos   = 0;

        // the file is gone - its first write failed and the pack it was created for holds nothing. The slot stays
        // (an index entry may name it) but it is never chosen again, and it is not a sequence number: the next
        // attempt opens the same name instead of minting one pack per failed attempt
        bool removed = false;
    };

    // a pack whose first write failed: its file is gone, so the slot goes with it - out of the sequence numbers,
    // out of the current-pack choice, and its share of this run's placement figure given back. Under mtx_
    void drop_pack(pack & p);

    // one journal record. fixed size, self-describing, and carrying a checksum of itself: the only way to tell
    // a torn tail from a record that was written, without a lock or a second file
    struct record {
        uint32_t magic;     // REC_MAGIC
        uint32_t type;      // TYPE_APPEND
        llama_pos pos_lo;
        int32_t  n_window;
        uint64_t model_hash; // of model_key_, so a pack written for another model is not read as this one's
        uint64_t hash_hi;
        uint64_t hash_lo;
        uint64_t offset;
        uint64_t size;
        uint64_t crc;       // over every field above
    };

    static constexpr uint32_t REC_MAGIC   = 0x4C4A5043; // "CJPL"
    static constexpr uint32_t TYPE_APPEND = 1;
    static constexpr uint32_t TYPE_HOLE   = 2;   // only ever in a .holes file

    // [copies] the copies of the entry at `it` without the one at pack `pi`, `offset`: the next copy is promoted.
    // False when no copy is left (the caller erases the entry). Under mtx_
    bool drop_copy_locked(std::map<cache_group_id, entry>::iterator it, int pi, uint64_t offset);
    // [copies] a newly replayed copy of an id the index has: kept as another copy (read-only stores), up to four
    void add_copy_locked(entry & have, const entry & e);
    // [copies] apply a pack's .holes past holes_pos. Under mtx_
    size_t apply_holes(pack & p, int pack_index);
    // [dead-locs] drop the marks of one pack path, or every mark no live pack file covers. Under mtx_
    size_t forget_dead_locs(const std::string & path);
    size_t prune_dead_locs();
    // [dead-packs] every copy of a group that lives in pack `pack_index` leaves the index. Under mtx_
    size_t drop_pack_entries(int pack_index);
    // [retire] the dropped packs at the end of packs_ leave the list: no entry's pack slot moves. Under mtx_
    size_t retire_removed_packs();
    // [copies] append the punched ids of one pack to its .holes. Under mtx_
    void note_holes(const pack & p, const std::vector<std::pair<cache_group_id, std::pair<uint64_t, uint64_t>>> & punched);

    uint64_t model_hash() const;

    // the pack to append to, rotating to a new file when the current one passed pack_max_bytes_. choosing a path
    // cannot fail; writing to it can, and the caller that writes reports that
    pack & current_pack();

    bool journal_append(pack & p, const record & rec, std::string & err);

    // write one group's payload at an offset already reserved in a pack, then the journal record that names it.
    // The caller owns the pack's cursor: this writes at the offset it is given and says nothing about what comes
    // after it, which is what lets several devices be written at once while one thread does the placing
    bool write_at(const pack & p, const cache_group_id & id, const void * data, size_t n, uint64_t offset,
                  uint64_t padded, std::string & why);
    bool write_stream_at(const pack & p, const cache_group_id & id, size_t n, uint64_t offset, uint64_t padded,
                         const stream_fill & fill, uint8_t * buf, const std::function<bool()> & valid, std::string & why);
    bool journal_group(const pack & p, const cache_group_id & id, uint64_t offset, size_t n, std::string & why);
    // walk a journal into the index, from byte `from`, giving entries the pack slot `pack_index`. `quiet` is a tail
    // another process is still writing: a short record there is expected and is read again by the next refresh
    size_t replay(pack & p, uint64_t from, int pack_index, bool quiet);

    bool held_(const cache_group_id & key) const;
    void index_put(entry e);
    bool parse_pack_name_any(const std::string & name, uint64_t & seq, std::string & key) const;
    std::vector<std::string> aliases_;
    cache_pack_store *       prefer_ = nullptr;
    cache_buf_pool *         buf_pool_ = &cache_buf_pool::shared();
    mutable std::atomic<size_t> n_preferred_ {0};

    static std::string pack_path(const std::string & dir, const std::string & model_key, uint64_t seq, const std::string & prefix);
    static bool parse_pack_name(const std::string & name, const std::string & model_key, uint64_t & seq, const std::string & prefix);

    std::string dir_;                 // the first directory: what the logs name, and what a single-directory store is
    std::vector<std::string> dirs_;   // one per device; a group lives in exactly one of them
    std::vector<size_t>      appended_; // bytes this run put in each directory: what placement reads
    std::string model_key_;
    std::string prefix_;    // "pkp-" for row groups, "pkc-" for checkpoint states
    bool        read_only_ = false; // a peer's store: indexed and read, never written, punched or seeded
    int32_t     n_window_;
    size_t      pack_max_bytes_;

    // keyed by group identity: the same window can hold several groups (a conversation rewritten at that
    // window), and a record names the one it wants by hash
    std::map<cache_group_id, entry> index_;

    // ids a write has promised to name and has not handed to an entry yet: reclaim() leaves them alone, and
    // n_missing() does not report them as gone. Counted, because two write-through passes of one conversation can
    // name the same shared window while the first is still on its way
    std::map<cache_group_id, int> pinned_;

    std::vector<pack> packs_;
    // [copies] locations a read found gone (410, zeros, another hash): kept across open() and refresh(), which
    // replay journals that still name them, so a copy that failed once is never located again. By location, not by
    // id: another box's copy of the same bytes stays readable. Pruned with the pack lifecycle: a mark of a pack this
    // store no longer has, or one past its file's bytes, is unreachable - open() and refresh() drop those
    std::set<std::pair<std::string, uint64_t>> dead_locs_;
    std::vector<int> current_;   // the pack being appended to, per directory
    std::vector<char> dead_;     // 1 while a device is out of placement: it refused the bytes and its wait has not run out
    std::vector<int64_t> dead_until_; // when a refused device is tried again
    std::vector<int>   refusals_;     // how many times in a row: the second refusal waits longer than the first
    std::vector<int64_t>  room_;       // [dir-caps] per directory, from set_dir_room(); empty = no caps
    std::vector<uint64_t> since_room_; // bytes placed per directory since room_ was set
    std::vector<uint64_t> inflight_;   // bytes placed per directory whose groups are not indexed yet

    // which directory a new pack goes to: the least written-to so far among the devices that are not waiting out a
    // refusal, ties to the lower index. A device whose wait ran out is back in placement here. dirs_.size() when
    // every device is waiting: the write fails and the next one retries
    size_t least_busy_dir();
    // take a device out of placement for a while: what it already holds is still readable, nothing new goes there
    void dir_refused(int d, const std::string & why);
    static int64_t now_us();
    // the next sequence number unused in a directory
    uint64_t next_seq_in(size_t d) const;

    // the body read_many() and read_many_into() share: locate every wanted group under the lock, then read each
    // pack file with several threads and verify each group against the hash its journal record gave. Exactly one
    // of `owned` / `ext` is set: buffers of the store's, or destinations of the caller's
    size_t read_many_impl(const std::vector<cache_group_id> & ids, std::vector<cache_group_bytes> * owned,
                          std::vector<cache_group_dst> * ext, std::string & err);

    bool   seeded_ = false;
    size_t n_torn_records_ = 0;
    bool   deferred_ = false; // the last reclaim() found a batch in flight and left the punch for the next pass
    std::atomic<bool> punch_pending_ {false}; // a punch is waiting for the writer to be between batches
    std::atomic<uint64_t> drops_ {0};

    mutable std::mutex mtx_;
    // held by the writer threads for the whole batch they are writing, which happens without the index lock.
    // reclaim() punches and truncates pack files, so it must not run under an in-flight write - and it runs on the
    // request thread, so it only ever tries this lock: a punch that cannot run now is the next pass's. Always
    // taken after mtx_, never before it
    mutable std::mutex io_mtx_;
};

//
// the same direct read, for a file that is not a pack: a cache record's payload sections. The rule is the pack's
// rule - those bytes belong to the disk and not to the page cache - and so is the fallback: a filesystem that
// will not give O_DIRECT gets a buffered descriptor, and a caller that has one reads the way it always did.
//

// a descriptor for reading, and whether the filesystem gave a direct one
int cache_open_read(const std::string & path, bool & direct);
void cache_close_read(int fd);

// read [off, off+n) of a direct descriptor into `dst`. The payload is not on the block grid, so the aligned blocks
// that cover it are read into `bounce` (bounce_n bytes, ALIGN aligned) and the part inside is copied: one copy,
// and none of the pages a buffered read leaves behind it. The range has to end at or before the file's last whole
// block - a file that does not end on a block boundary ends in a partial block, and O_DIRECT cannot read one - so
// the caller reads that tail off a buffered stream
bool cache_read_direct(int fd, uint8_t * bounce, size_t bounce_n, uint8_t * dst,
                       uint64_t off, size_t n, uint64_t file_size, std::string & err);

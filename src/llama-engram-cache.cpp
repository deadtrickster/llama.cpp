#include "llama-engram-cache.h"

#include "llama-impl.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#if __has_include(<linux/io_uring.h>)
#include <linux/io_uring.h>
#define LLAMA_ENGRAM_URING 1
#endif
#define LLAMA_ENGRAM_SUPPORTED 1
#endif

const llama_engram_env & llama_engram_env::get() {
    static const llama_engram_env env = [] {
        llama_engram_env e;
        auto num = [](const char * name, int64_t def) -> int64_t {
            const char * v = getenv(name);
            return v && *v ? atoll(v) : def;
        };
        e.enabled       = num("LLAMA_ENGRAM_DIRECT", 0) != 0;
        e.cache_rows    = std::max<int64_t>(0, num("LLAMA_ENGRAM_CACHE_ROWS", e.cache_rows));
        e.cache_mib     = num("LLAMA_ENGRAM_CACHE_MIB", -1);
        e.bulk_pct      = (int) std::clamp<int64_t>(num("LLAMA_ENGRAM_BULK_PCT", e.bulk_pct), 0, 100);
        e.qd            = (int) std::clamp<int64_t>(num("LLAMA_ENGRAM_QD", e.qd), 1, 4096);
        e.n_threads     = (int) std::clamp<int64_t>(num("LLAMA_ENGRAM_THREADS", e.n_threads), 0, 512);
        e.keepalive_ms  = (int) std::max<int64_t>(0, num("LLAMA_ENGRAM_KEEPALIVE_MS", 0));
        e.warm          = num("LLAMA_ENGRAM_WARM", 1) != 0;
        e.max_ubatch    = (int) std::max<int64_t>(1, num("LLAMA_ENGRAM_MAX_UBATCH", e.max_ubatch));
        e.demand_tokens = (int) std::max<int64_t>(0, num("LLAMA_ENGRAM_DEMAND_TOKENS", e.demand_tokens));
        const char * io = getenv("LLAMA_ENGRAM_IO");
        e.io = io && strcmp(io, "uring") == 0 ? 1 : io && strcmp(io, "pool") == 0 ? 2 : 0;
        return e;
    }();
    return env;
}

#if defined(LLAMA_ENGRAM_SUPPORTED)

namespace {

int64_t now_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
}

// persistent reader threads: run(n, fn) calls fn(0..n-1) across the pool and the caller
struct read_pool {
    std::vector<std::thread> th;
    std::mutex               mtx;
    std::condition_variable  cv_work;
    std::condition_variable  cv_done;
    std::function<void(size_t)> fn;
    std::atomic<size_t>      next{0};
    size_t                   n      = 0;
    uint64_t                 gen    = 0;
    int                      active = 0;
    bool                     stop   = false;

    explicit read_pool(int n_threads) {
        for (int i = 0; i < n_threads; ++i) {
            th.emplace_back([this] { worker(); });
        }
    }

    ~read_pool() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            stop = true;
        }
        cv_work.notify_all();
        for (auto & t : th) {
            t.join();
        }
    }

    read_pool(const read_pool &) = delete;
    read_pool & operator=(const read_pool &) = delete;

    void worker() {
        uint64_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv_work.wait(lk, [&] { return stop || gen != seen; });
                if (stop) {
                    return;
                }
                seen = gen;
            }
            for (size_t i; (i = next.fetch_add(1)) < n;) {
                fn(i);
            }
            std::lock_guard<std::mutex> lk(mtx);
            if (--active == 0) {
                cv_done.notify_one();
            }
        }
    }

    void run(size_t n_jobs, std::function<void(size_t)> f) {
        if (th.empty() || n_jobs <= 1) {
            for (size_t i = 0; i < n_jobs; ++i) {
                f(i);
            }
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mtx);
            fn     = std::move(f);
            n      = n_jobs;
            next   = 0;
            active = (int) th.size();
            ++gen;
        }
        cv_work.notify_all();
        for (size_t i; (i = next.fetch_add(1)) < n;) {
            fn(i);
        }
        std::unique_lock<std::mutex> lk(mtx);
        cv_done.wait(lk, [&] { return active == 0; });
    }
};

#if defined(LLAMA_ENGRAM_URING)
// the subset of io_uring this reader needs, on the raw syscalls so no liburing is required
struct uring {
    int fd = -1;
    unsigned * sq_head = nullptr, * sq_tail = nullptr, * sq_mask = nullptr, * sq_array = nullptr;
    unsigned * cq_head = nullptr, * cq_tail = nullptr, * cq_mask = nullptr;
    io_uring_sqe * sqes = nullptr;
    io_uring_cqe * cqes = nullptr;
    void * sq_ptr = nullptr, * cq_ptr = nullptr;
    size_t sq_sz = 0, cq_sz = 0, sqes_sz = 0;
    unsigned entries = 0;

    uring() = default;
    uring(const uring &) = delete;
    uring & operator=(const uring &) = delete;

    bool init(unsigned n) {
        io_uring_params prm;
        memset(&prm, 0, sizeof(prm));
        fd = (int) syscall(__NR_io_uring_setup, n, &prm);
        if (fd < 0) {
            fd = -1;
            return false;
        }
        entries = prm.sq_entries;
        sq_sz = prm.sq_off.array + prm.sq_entries*sizeof(unsigned);
        cq_sz = prm.cq_off.cqes + prm.cq_entries*sizeof(io_uring_cqe);
        const bool single = prm.features & IORING_FEAT_SINGLE_MMAP;
        if (single) {
            sq_sz = cq_sz = std::max(sq_sz, cq_sz);
        }
        sq_ptr = mmap(nullptr, sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQ_RING);
        if (sq_ptr == MAP_FAILED) {
            sq_ptr = nullptr;
            return false;
        }
        if (single) {
            cq_ptr = sq_ptr;
        } else {
            cq_ptr = mmap(nullptr, cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_CQ_RING);
            if (cq_ptr == MAP_FAILED) {
                cq_ptr = nullptr;
                return false;
            }
        }
        sqes_sz = prm.sq_entries*sizeof(io_uring_sqe);
        void * s = mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQES);
        if (s == MAP_FAILED) {
            return false;
        }
        sqes = (io_uring_sqe *) s;
        auto * sp = (uint8_t *) sq_ptr;
        auto * cp = (uint8_t *) cq_ptr;
        sq_head  = (unsigned *) (sp + prm.sq_off.head);
        sq_tail  = (unsigned *) (sp + prm.sq_off.tail);
        sq_mask  = (unsigned *) (sp + prm.sq_off.ring_mask);
        sq_array = (unsigned *) (sp + prm.sq_off.array);
        cq_head  = (unsigned *) (cp + prm.cq_off.head);
        cq_tail  = (unsigned *) (cp + prm.cq_off.tail);
        cq_mask  = (unsigned *) (cp + prm.cq_off.ring_mask);
        cqes     = (io_uring_cqe *) (cp + prm.cq_off.cqes);
        return true;
    }

    ~uring() {
        if (sqes) {
            munmap(sqes, sqes_sz);
        }
        if (cq_ptr && cq_ptr != sq_ptr) {
            munmap(cq_ptr, cq_sz);
        }
        if (sq_ptr) {
            munmap(sq_ptr, sq_sz);
        }
        if (fd != -1) {
            close(fd);
        }
    }

    // queues one read; false when the submission ring is full
    bool prep_read(int file, void * buf, unsigned len, uint64_t off, uint64_t user) {
        const unsigned tail = *sq_tail;
        if (tail - __atomic_load_n(sq_head, __ATOMIC_ACQUIRE) >= entries) {
            return false;
        }
        const unsigned idx = tail & *sq_mask;
        io_uring_sqe * sqe = &sqes[idx];
        memset(sqe, 0, sizeof(*sqe));
        sqe->opcode    = IORING_OP_READ;
        sqe->fd        = file;
        sqe->addr      = (uint64_t) (uintptr_t) buf;
        sqe->len       = len;
        sqe->off       = off;
        sqe->user_data = user;
        sq_array[idx]  = idx;
        __atomic_store_n(sq_tail, tail + 1, __ATOMIC_RELEASE);
        return true;
    }

    int enter(unsigned to_submit, unsigned min_complete) {
        for (;;) {
            const long r = syscall(__NR_io_uring_enter, fd, to_submit, min_complete,
                    min_complete ? IORING_ENTER_GETEVENTS : 0, nullptr, 0);
            if (r < 0 && errno == EINTR) {
                continue;
            }
            return (int) r;
        }
    }
};
#endif

// zero-filled address space: an element costs memory only once written, so a large cache's bookkeeping grows
// with the rows it holds, not with its capacity
template <typename T>
struct lazy_array {
    T *    p  = nullptr;
    size_t sz = 0;

    lazy_array() = default;
    lazy_array(const lazy_array &) = delete;
    lazy_array & operator=(const lazy_array &) = delete;
    ~lazy_array() {
        if (p) {
            munmap(p, sz);
        }
    }

    bool init(size_t n) {
        sz = std::max<size_t>((n*sizeof(T) + 4095) & ~(size_t) 4095, 4096);
        void * m = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (m == MAP_FAILED) {
            return false;
        }
        p = (T *) m;
        return true;
    }

    T &       operator[](size_t i)       { return p[i]; }
    const T & operator[](size_t i) const { return p[i]; }

    void swap(lazy_array & o) {
        std::swap(p, o.p);
        std::swap(sz, o.sz);
    }
};

constexpr size_t COALESCE_MAX = 128*1024; // one request covers at most this much of the file
constexpr int64_t STATS_PERIOD_US = 60*1000*1000;

} // namespace

struct llama_engram_cache::impl {
    llama_engram_cache_params prm;

    int    fd_direct = -1;
    int    fd_buf    = -1;
    size_t align     = 512; // O_DIRECT offset and length alignment
    size_t mem_align = 512; // O_DIRECT buffer alignment
    size_t file_size = 0;

    uint8_t * slots    = nullptr; // n_slots rows, reserved address space, touched on use
    size_t    slots_sz = 0;
    int64_t   n_slots  = 0;

    // slot state; lists are LRU, head = most recent. a row is resident in exactly one list
    enum : uint8_t { L_FREE = 0, L_DEMAND = 1, L_BULK = 2 };
    // row, links and table entries are stored plus one, so an untouched (zero) element reads as none
    lazy_array<int32_t>  row_b;
    lazy_array<int32_t>  prv_b, nxt_b;
    lazy_array<uint8_t>  list_of;
    lazy_array<uint32_t> used;    // epoch of the last map() that used the slot
    std::vector<int32_t> recycled; // released slots; never-used ones come from fresh
    int64_t fresh = 0;
    int32_t head[3] = { -1, -1, -1 }, tail[3] = { -1, -1, -1 };
    int64_t size[3] = { 0, 0, 0 };
    uint32_t epoch = 2;

    // open addressing, linear probing: slot ids keyed by row(slot)
    // grows with the rows it holds: a hash touches a random page per entry, so a table sized for a large cache
    // would be resident long before the cache fills
    lazy_array<int32_t> table_b;
    uint64_t tmask   = 0;
    int      tshift  = 0;
    int      tbits   = 0;
    int64_t  n_table = 0;

    int32_t row(int32_t s) const { return row_b[s] - 1; }
    int32_t prv(int32_t s) const { return prv_b[s] - 1; }
    int32_t nxt(int32_t s) const { return nxt_b[s] - 1; }
    int32_t tab(uint64_t i) const { return table_b[i] - 1; }

    struct request {
        uint64_t a_off;
        uint32_t len;
        uint32_t need;   // bytes from a_off the rows of this request end at
        uint64_t stage;
        uint32_t k0, k1; // range in miss
        int32_t  res;    // bytes read, or -errno
    };
    // a reader's scratch, kept across calls: map() and the warm worker have one each, so they share no buffers
    struct io_ctx {
        std::vector<int32_t> miss; // slots to fill
        std::vector<request> reqs;
        uint8_t * stage    = nullptr;
        size_t    stage_sz = 0;
        std::unique_ptr<read_pool> pool;
#if defined(LLAMA_ENGRAM_URING)
        std::unique_ptr<uring> ring;
#endif
        io_ctx() = default;
        io_ctx(const io_ctx &) = delete;
        io_ctx & operator=(const io_ctx &) = delete;
        ~io_ctx() {
            pool.reset();
            free(stage);
        }
    };
    struct io_result {
        uint64_t reads = 0;
        uint64_t bytes = 0;
        int64_t  us    = 0;
    };
    io_ctx io_map, io_warm;
    const char * io_name = "pread";

    std::mutex mtx;
    llama_engram_cache_stats st;
    int64_t t_last_stats = 0;

    // warm: rows announced for a coming batch are read on a worker; their slots are pending until the read lands
    lazy_array<uint8_t>      pending;
    int64_t                  n_pending = 0;
    std::condition_variable  cv_ready;
    std::thread              warm_thread;
    std::mutex               warm_mtx;
    std::condition_variable  warm_cv;
    std::vector<int32_t>     warm_queued; // announced, waiting for launch()
    std::vector<int32_t>     warm_ready;  // launched, waiting for the worker
    bool                     warm_stop = false;
    std::atomic<uint64_t>    pings{0};

    // keepalive: while maps keep arriving, one small direct read whenever the device has been idle this long
    std::thread              ka_thread;
    std::mutex               ka_mtx;
    std::condition_variable  ka_cv;
    int64_t                  ka_until = 0;
    bool                     ka_stop  = false;
    std::atomic<int64_t>     last_io{0};
    uint8_t *                ka_buf   = nullptr;

    ~impl() {
        if (warm_thread.joinable()) {
            {
                std::lock_guard<std::mutex> lk(warm_mtx);
                warm_stop = true;
            }
            warm_cv.notify_all();
            warm_thread.join();
        }
        if (ka_thread.joinable()) {
            {
                std::lock_guard<std::mutex> lk(ka_mtx);
                ka_stop = true;
            }
            ka_cv.notify_all();
            ka_thread.join();
        }
        log_stats("final");
        io_map.pool.reset(); // joins before the fds and buffers go
        io_warm.pool.reset();
        free(ka_buf);
        if (slots) {
            munmap(slots, slots_sz);
        }
        if (fd_direct != -1) {
            close(fd_direct);
        }
        if (fd_buf != -1) {
            close(fd_buf);
        }
    }

    void log_stats(const char * what) {
        if (st.maps == 0) {
            return;
        }
        LLAMA_LOG_INFO("[engram-direct] %s: %llu maps, %llu ids, %.1f%% hit, %llu rows read in %llu reads (%.1f MiB), "
                "%llu evicted, %lld resident, %.1f ms reading, %.1f ms mapping, %llu rows warmed, %llu pings\n", what,
                (unsigned long long) st.maps, (unsigned long long) st.ids,
                st.ids ? 100.0*st.hits/st.ids : 0.0, (unsigned long long) st.misses, (unsigned long long) st.reads,
                st.bytes/1048576.0, (unsigned long long) st.evictions, (long long) (size[L_DEMAND] + size[L_BULK]),
                st.t_read_us/1e3, st.t_map_us/1e3, (unsigned long long) st.warmed, (unsigned long long) pings.load());
    }

    uint64_t home(int32_t r) const {
        return ((uint64_t) (uint32_t) r * 0x9E3779B97F4A7C15ull) >> tshift;
    }

    int32_t find(int32_t r) const {
        for (uint64_t i = home(r);; i = (i + 1) & tmask) {
            const int32_t s = tab(i);
            if (s < 0) {
                return -1;
            }
            if (row(s) == r) {
                return s;
            }
        }
    }

    bool set_table_bits(int bits) {
        lazy_array<int32_t> t;
        if (!t.init((size_t) 1 << bits)) {
            return false;
        }
        t.swap(table_b);
        const size_t n_old = tmask ? tmask + 1 : 0;
        tbits  = bits;
        tmask  = ((uint64_t) 1 << bits) - 1;
        tshift = 64 - bits;
        n_table = 0;
        for (size_t i = 0; i < n_old; ++i) {
            if (t[i] > 0) {
                insert(t[i] - 1);
            }
        }
        return true;
    }

    void insert(int32_t s) {
        // half full at most, so probes stay short
        if (2*(n_table + 1) > (int64_t) tmask + 1 && !set_table_bits(tbits + 1) && n_table + 1 >= (int64_t) tmask) {
            GGML_ABORT("[engram-direct] cannot grow the row table past %lld entries", (long long) n_table);
        }
        uint64_t i = home(row(s));
        while (tab(i) >= 0) {
            i = (i + 1) & tmask;
        }
        table_b[i] = s + 1;
        ++n_table;
    }

    void erase(int32_t s) {
        uint64_t i = home(row(s));
        while (tab(i) != s) {
            i = (i + 1) & tmask;
        }
        // backward shift: no tombstones, so a probe for a missing row stays short
        for (uint64_t j = (i + 1) & tmask; tab(j) >= 0; j = (j + 1) & tmask) {
            const uint64_t k = home(row(tab(j)));
            const bool move = i <= j ? (k <= i || k > j) : (k <= i && k > j);
            if (move) {
                table_b[i] = table_b[j];
                i = j;
            }
        }
        table_b[i] = 0;
        --n_table;
    }

    void unlink(int32_t s) {
        const uint8_t l = list_of[s];
        const int32_t a = prv(s), b = nxt(s);
        if (a >= 0) { nxt_b[a] = b + 1; } else { head[l] = b; }
        if (b >= 0) { prv_b[b] = a + 1; } else { tail[l] = a; }
        prv_b[s] = nxt_b[s] = 0;
        --size[l];
        list_of[s] = L_FREE;
    }

    void push_head(uint8_t l, int32_t s) {
        list_of[s] = l;
        prv_b[s] = 0;
        nxt_b[s] = head[l] + 1;
        if (head[l] >= 0) { prv_b[head[l]] = s + 1; } else { tail[l] = s; }
        head[l] = s;
        ++size[l];
    }

    // used by this map or the previous one (a consumer may still read it), or still being read by the warm worker
    bool pinned(int32_t s) const {
        return used[s] + 1 >= epoch || pending[s];
    }

    void release(int32_t s) {
        unlink(s);
        erase(s);
        row_b[s] = 0;
        recycled.push_back(s);
        ++st.evictions;
    }

    // bulk rows go first: a prefill never pushes out what decode keeps using
    int32_t victim() const {
        if (size[L_BULK] > 0 && !pinned(tail[L_BULK])) {
            return tail[L_BULK];
        }
        if (size[L_DEMAND] > 0 && !pinned(tail[L_DEMAND])) {
            return tail[L_DEMAND];
        }
        return -1;
    }

    // -1 when every slot is pinned
    int32_t try_alloc() {
        if (recycled.empty()) {
            if (fresh < n_slots) {
                return (int32_t) fresh++; // low slots first, so the touched span stays small
            }
            const int32_t v = victim();
            if (v < 0) {
                return -1;
            }
            release(v);
        }
        const int32_t s = recycled.back();
        recycled.pop_back();
        return s;
    }

    int32_t alloc_slot(std::unique_lock<std::mutex> & lk) {
        for (;;) {
            const int32_t s = try_alloc();
            if (s >= 0) {
                return s;
            }
            if (n_pending == 0) {
                GGML_ABORT("[engram-direct] all %lld slots are held by the batches in flight (%lld rows cached, "
                        "batch limit %lld ids)", (long long) n_slots, (long long) prm.n_cache, (long long) prm.n_batch);
            }
            cv_ready.wait(lk); // a warm read holds the tail; its slots unpin when it lands
        }
    }

    void trim() {
        const int64_t cap_bulk = prm.n_cache*prm.bulk_pct/100;
        while (size[L_BULK] > cap_bulk && !pinned(tail[L_BULK])) {
            release(tail[L_BULK]);
        }
        while (size[L_DEMAND] + size[L_BULK] > prm.n_cache && size[L_BULK] > 0 && !pinned(tail[L_BULK])) {
            release(tail[L_BULK]);
        }
        // the batch in flight may hold more bulk rows than fit; that is not a reason to drop demand rows
        while (size[L_DEMAND] > prm.n_cache && !pinned(tail[L_DEMAND])) {
            release(tail[L_DEMAND]);
        }
    }

    bool ensure_stage(io_ctx & io, size_t need) {
        if (need <= io.stage_sz) {
            return true;
        }
        const size_t sz = std::max(need, io.stage_sz*2);
        void * p = nullptr;
        if (posix_memalign(&p, std::max<size_t>(mem_align, 4096), sz) != 0) {
            return false;
        }
        free(io.stage);
        io.stage    = (uint8_t *) p;
        io.stage_sz = sz;
        return true;
    }

    // one request, synchronously: O_DIRECT, then buffered row by row if the device refuses
    void copy_out(const io_ctx & io, const request & q, const uint8_t * buf) {
        for (uint32_t k = q.k0; k < q.k1; ++k) {
            const int32_t  s   = io.miss[k];
            const uint64_t off = prm.base_offs + (uint64_t) row(s)*prm.row_bytes;
            memcpy(slots + (size_t) s*prm.row_bytes, buf + (off - q.a_off), prm.row_bytes);
        }
    }

    // one request into buf, synchronously: O_DIRECT, then buffered row by row if the device refuses
    void read_sync(const io_ctx & io, request & q, uint8_t * buf) {
        size_t done = 0;
        while (done < q.len) {
            const ssize_t r = pread(fd_direct, buf + done, q.len - done, (off_t) (q.a_off + done));
            if (r < 0 && errno == EINTR) {
                continue;
            }
            if (r <= 0) {
                break;
            }
            done += (size_t) r;
            if (done % align != 0) {
                break; // end of file
            }
        }
        if (done >= q.need) {
            q.res = (int32_t) done;
            return;
        }
        read_buffered(io, q, buf);
    }

    void read_buffered(const io_ctx & io, request & q, uint8_t * buf) {
        for (uint32_t k = q.k0; k < q.k1; ++k) {
            const int32_t  r   = row(io.miss[k]);
            const uint64_t off = prm.base_offs + (uint64_t) r*prm.row_bytes;
            uint8_t * dst = buf + (off - q.a_off);
            size_t done = 0;
            while (done < prm.row_bytes) {
                const ssize_t n = pread(fd_buf, dst + done, prm.row_bytes - done, (off_t) (off + done));
                if (n < 0 && errno == EINTR) {
                    continue;
                }
                if (n <= 0) {
                    GGML_ABORT("[engram-direct] read of table row %d at offset %llu of '%s' failed: %s",
                            r, (unsigned long long) off, prm.path.c_str(), n == 0 ? "end of file" : strerror(errno));
                }
                done += (size_t) n;
            }
        }
        q.res = (int32_t) q.need;
    }

    // requests [i0, n) on the pool, each into its thread's own buffer
    void read_pool_from(io_ctx & io, size_t i0) {
        io.pool->run(io.reqs.size() - i0, [this, &io, i0](size_t i) {
            struct tbuf {
                uint8_t * p = nullptr;
                ~tbuf() { free(p); }
            };
            thread_local tbuf tb;
            if (!tb.p) {
                void * m = nullptr;
                if (posix_memalign(&m, 4096, COALESCE_MAX) != 0) {
                    GGML_ABORT("[engram-direct] cannot allocate a %zu-byte read buffer", COALESCE_MAX);
                }
                tb.p = (uint8_t *) m;
            }
            request & q = io.reqs[i0 + i];
            if (q.res == 0) {
                read_sync(io, q, tb.p);
                copy_out(io, q, tb.p);
            }
        });
    }

    // reads the rows of io.miss into their slots; called with or without mtx, the slots are pinned either way.
    // staging is bounded: qd buffers of COALESCE_MAX on io_uring, one per thread on the pool
    io_result read_all(io_ctx & io) {
        io_result res;
        auto & miss = io.miss;
        auto & reqs = io.reqs;
        if (miss.empty()) {
            return res;
        }
        const int64_t t0 = now_us();

        std::sort(miss.begin(), miss.end(), [&](int32_t a, int32_t b) { return row(a) < row(b); });

        reqs.clear();
        uint64_t total = 0;
        for (uint32_t k = 0; k < (uint32_t) miss.size(); ++k) {
            const uint64_t off = prm.base_offs + (uint64_t) row(miss[k])*prm.row_bytes;
            const uint64_t a0  = off & ~(uint64_t) (align - 1);
            const uint64_t a1  = (off + prm.row_bytes + align - 1) & ~(uint64_t) (align - 1);
            if (!reqs.empty()) {
                request & q = reqs.back();
                const uint64_t q1 = q.a_off + q.len;
                if (a0 <= q1 && a1 - q.a_off <= COALESCE_MAX) {
                    if (a1 > q1) {
                        total += a1 - q1;
                        q.len = (uint32_t) (a1 - q.a_off);
                    }
                    q.need = (uint32_t) (off + prm.row_bytes - q.a_off);
                    q.k1 = k + 1;
                    continue;
                }
            }
            reqs.push_back({ a0, (uint32_t) (a1 - a0), (uint32_t) (off + prm.row_bytes - a0), 0, k, k + 1, 0 });
            total += a1 - a0;
        }

        bool done = false;
#if defined(LLAMA_ENGRAM_URING)
        if (io.ring) {
            read_uring(io);
            done = true;
        }
#endif
        if (!done) {
            read_pool_from(io, 0);
        }

        last_io.store(now_us(), std::memory_order_relaxed);
        res.reads = reqs.size();
        res.bytes = total;
        res.us    = now_us() - t0;
        return res;
    }

#if defined(LLAMA_ENGRAM_URING)
    void read_uring(io_ctx & io) {
        auto & reqs = io.reqs;
        auto & ring = io.ring;
        const size_t qd = (size_t) prm.qd;
        if (!ensure_stage(io, qd*COALESCE_MAX)) {
            GGML_ABORT("[engram-direct] cannot allocate %zu bytes of read staging", qd*COALESCE_MAX);
        }
        std::vector<uint32_t> free_buf(qd);
        for (size_t b = 0; b < qd; ++b) {
            free_buf[b] = (uint32_t) (qd - 1 - b);
        }
        size_t next = 0, inflight = 0, n_done = 0;
        while (n_done < reqs.size()) {
            unsigned queued = 0;
            while (next < reqs.size() && !free_buf.empty()) {
                request & q = reqs[next];
                q.stage = free_buf.back();
                if (!ring->prep_read(fd_direct, io.stage + q.stage*COALESCE_MAX, q.len, q.a_off, next)) {
                    break;
                }
                free_buf.pop_back();
                ++next;
                ++inflight;
                ++queued;
            }
            if (ring->enter(queued, inflight > 0 ? 1 : 0) < 0) {
                // the ring stopped working: what it holds is unknown, so its buffers are left alone and every
                // request not finished is read again on the pool
                LLAMA_LOG_WARN("[engram-direct] io_uring_enter failed (%s), reading with pread from now on\n", strerror(errno));
                ring.reset();
                io.stage    = nullptr; // the kernel may still write the old staging; it is leaked, not reused
                io.stage_sz = 0;
                read_pool_from(io, 0);
                return;
            }
            unsigned h = *ring->cq_head;
            const unsigned t = __atomic_load_n(ring->cq_tail, __ATOMIC_ACQUIRE);
            for (; h != t; ++h) {
                const io_uring_cqe & c = ring->cqes[h & *ring->cq_mask];
                request & q = reqs[c.user_data];
                uint8_t * buf = io.stage + q.stage*COALESCE_MAX;
                q.res = c.res;
                if (c.res < 0 || (uint32_t) c.res < q.need) {
                    read_sync(io, q, buf);
                }
                copy_out(io, q, buf);
                free_buf.push_back((uint32_t) q.stage);
                --inflight;
                ++n_done;
            }
            __atomic_store_n(ring->cq_head, h, __ATOMIC_RELEASE);
        }
    }
#endif

    void keepalive_main() {
        std::unique_lock<std::mutex> lk(ka_mtx);
        const int64_t interval = (int64_t) prm.keepalive_ms*1000;
        while (!ka_stop) {
            const int64_t now = now_us();
            if (now >= ka_until) {
                ka_cv.wait(lk);
                continue;
            }
            const int64_t due = last_io.load(std::memory_order_relaxed) + interval;
            if (now >= due) {
                lk.unlock();
                const ssize_t r = pread(fd_direct, ka_buf, 4096, 0);
                lk.lock();
                last_io.store(now_us(), std::memory_order_relaxed);
                pings += r == 4096;
                continue;
            }
            ka_cv.wait_for(lk, std::chrono::microseconds(std::min(due, ka_until) - now));
        }
    }

    void map(int32_t * ids, size_t n, bool bulk) {
        std::unique_lock<std::mutex> lk(mtx);
        const int64_t t0 = now_us();
        if ((int64_t) n > prm.n_batch) {
            GGML_ABORT("[engram-direct] a batch of %zu ids is over the limit of %lld (LLAMA_ENGRAM_MAX_UBATCH)",
                    n, (long long) prm.n_batch);
        }
        if (ka_thread.joinable()) {
            {
                std::lock_guard<std::mutex> klk(ka_mtx);
                ka_until = t0 + 250*1000;
            }
            ka_cv.notify_one();
        }

        ++epoch;
        auto & miss = io_map.miss;
        miss.clear();
        bool wait_warm = false;
        const uint8_t l_new = bulk ? L_BULK : L_DEMAND;
        for (size_t i = 0; i < n; ++i) {
            const int32_t r = ids[i];
            if (r < 0 || (int64_t) r >= prm.n_rows) {
                GGML_ABORT("[engram-direct] row id %d is outside the table of %lld rows", r, (long long) prm.n_rows);
            }
            int32_t s = find(r);
            if (s >= 0) {
                ++st.hits;
                wait_warm = wait_warm || pending[s];
                if (used[s] != epoch) {
                    used[s] = epoch;
                    // a demand hit promotes a bulk row; otherwise the row moves to the head of its list
                    const uint8_t l = !bulk ? (uint8_t) L_DEMAND : list_of[s];
                    unlink(s);
                    push_head(l, s);
                }
            } else {
                s = alloc_slot(lk);
                row_b[s] = r + 1;
                insert(s);
                push_head(l_new, s);
                used[s] = epoch;
                miss.push_back(s);
            }
            ids[i] = s;
        }
        st.misses += miss.size();
        st.ids    += n;
        ++st.maps;

        const io_result r = read_all(io_map);
        st.reads     += r.reads;
        st.bytes     += r.bytes;
        st.t_read_us += r.us;
        if (wait_warm) {
            const int64_t tw = now_us();
            cv_ready.wait(lk, [&] {
                for (size_t i = 0; i < n; ++i) {
                    if (pending[ids[i]]) {
                        return false;
                    }
                }
                return true;
            });
            st.t_read_us += now_us() - tw;
        }
        trim();

        const int64_t t1 = now_us();
        st.t_map_us += t1 - t0;
        if (t1 - t_last_stats >= STATS_PERIOD_US) {
            if (t_last_stats != 0) {
                log_stats("stats");
            }
            t_last_stats = t1;
        }
    }

    void warm(const int32_t * ids, size_t n) {
        std::lock_guard<std::mutex> lk(warm_mtx);
        // one batch ahead at most: an announcement past that would pin slots no map needs yet
        const size_t room = (size_t) prm.n_batch > warm_queued.size() ? (size_t) prm.n_batch - warm_queued.size() : 0;
        warm_queued.insert(warm_queued.end(), ids, ids + std::min(n, room));
    }

    void launch() {
        {
            std::lock_guard<std::mutex> lk(warm_mtx);
            if (warm_queued.empty()) {
                return;
            }
            warm_ready.insert(warm_ready.end(), warm_queued.begin(), warm_queued.end());
            warm_queued.clear();
        }
        warm_cv.notify_one();
    }

    void warm_main() {
        std::vector<int32_t> job;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(warm_mtx);
                warm_cv.wait(lk, [&] { return warm_stop || !warm_ready.empty(); });
                if (warm_stop) {
                    return;
                }
                job.swap(warm_ready);
                warm_ready.clear();
            }
            auto & miss = io_warm.miss;
            miss.clear();
            {
                std::lock_guard<std::mutex> lk(mtx);
                for (const int32_t r : job) {
                    if (r < 0 || (int64_t) r >= prm.n_rows || find(r) >= 0) {
                        continue;
                    }
                    // never forces an eviction a map would refuse: stops at the first pinned tail
                    const int32_t s = try_alloc();
                    if (s < 0) {
                        break;
                    }
                    row_b[s] = r + 1;
                    insert(s);
                    push_head(L_BULK, s);
                    used[s] = epoch;
                    pending[s] = 1;
                    miss.push_back(s);
                }
                n_pending += (int64_t) miss.size();
            }
            const io_result res = read_all(io_warm);
            {
                std::lock_guard<std::mutex> lk(mtx);
                for (const int32_t s : miss) {
                    pending[s] = 0;
                }
                n_pending    -= (int64_t) miss.size();
                st.warmed    += miss.size();
                st.reads     += res.reads;
                st.bytes     += res.bytes;
            }
            cv_ready.notify_all();
        }
    }
};

std::unique_ptr<llama_engram_cache> llama_engram_cache::create(const llama_engram_cache_params & prm) {
    auto p = std::make_unique<impl>();
    p->prm = prm;
    if (prm.row_bytes == 0 || prm.n_rows <= 0 || prm.n_rows > INT32_MAX || prm.n_batch <= 0) {
        LLAMA_LOG_WARN("[engram-direct] table geometry is not supported, keeping the mapped table\n");
        return nullptr;
    }

    p->fd_direct = open(prm.path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
    p->fd_buf    = open(prm.path.c_str(), O_RDONLY | O_CLOEXEC);
    if (p->fd_direct == -1 || p->fd_buf == -1) {
        LLAMA_LOG_WARN("[engram-direct] cannot open '%s' with O_DIRECT (%s), keeping the mapped table\n",
                prm.path.c_str(), strerror(errno));
        return nullptr;
    }
    struct stat sb;
    if (fstat(p->fd_buf, &sb) != 0) {
        return nullptr;
    }
    p->file_size = (size_t) sb.st_size;
    if (prm.base_offs + (uint64_t) prm.n_rows*prm.row_bytes > p->file_size) {
        LLAMA_LOG_WARN("[engram-direct] the table runs past the end of '%s', keeping the mapped table\n", prm.path.c_str());
        return nullptr;
    }

#if defined(STATX_DIOALIGN)
    struct statx sx;
    if (statx(p->fd_direct, "", AT_EMPTY_PATH, STATX_DIOALIGN, &sx) == 0 && (sx.stx_mask & STATX_DIOALIGN)
            && sx.stx_dio_offset_align > 0) {
        p->align     = sx.stx_dio_offset_align;
        p->mem_align = std::max<size_t>(sx.stx_dio_mem_align, 1);
    }
#endif
    // probe one aligned read; a device with 4 KiB logical blocks refuses 512
    for (;;) {
        if (!p->ensure_stage(p->io_map, 4096)) {
            return nullptr;
        }
        const ssize_t r = pread(p->fd_direct, p->io_map.stage, p->align, 0);
        if (r >= 0) {
            break;
        }
        if (errno == EINVAL && p->align < 4096) {
            p->align = 4096;
            p->mem_align = 4096;
            continue;
        }
        LLAMA_LOG_WARN("[engram-direct] O_DIRECT reads of '%s' fail (%s), keeping the mapped table\n",
                prm.path.c_str(), strerror(errno));
        return nullptr;
    }

    // the current and the previous batch, plus up to two warm batches, may be pinned at once
    p->n_slots  = prm.n_cache + 4*prm.n_batch;
    if (p->n_slots > INT32_MAX) {
        LLAMA_LOG_WARN("[engram-direct] %lld slots do not fit int32 ids, keeping the mapped table\n", (long long) p->n_slots);
        return nullptr;
    }
    const size_t page = 4096;
    p->slots_sz = ((size_t) p->n_slots*prm.row_bytes + page - 1) / page * page;
    void * m = mmap(nullptr, p->slots_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (m == MAP_FAILED) {
        LLAMA_LOG_WARN("[engram-direct] cannot reserve %zu MiB for the row cache: %s\n", p->slots_sz >> 20, strerror(errno));
        return nullptr;
    }
    p->slots = (uint8_t *) m;

    const size_t ns = (size_t) p->n_slots;
    int bits = 4;
    while (((uint64_t) 1 << bits) < std::min<uint64_t>(2*(uint64_t) ns, 2*(uint64_t) prm.n_batch)) {
        ++bits;
    }
    if (!p->row_b.init(ns) || !p->prv_b.init(ns) || !p->nxt_b.init(ns) || !p->list_of.init(ns) || !p->used.init(ns) ||
            !p->pending.init(ns) || !p->set_table_bits(bits)) {
        LLAMA_LOG_WARN("[engram-direct] cannot reserve the row cache's bookkeeping, keeping the mapped table\n");
        return nullptr;
    }

#if defined(LLAMA_ENGRAM_URING)
    if (prm.io != 2) {
        unsigned n = 1;
        while (n < (unsigned) prm.qd) {
            n <<= 1;
        }
        auto r = std::make_unique<uring>();
        auto w = std::make_unique<uring>();
        if (r->init(n) && w->init(n)) {
            p->io_map.ring  = std::move(r);
            p->io_warm.ring = std::move(w);
            p->io_name = "io_uring";
        } else if (prm.io == 1) {
            LLAMA_LOG_WARN("[engram-direct] io_uring is unavailable (%s), using the pread pool\n", strerror(errno));
        }
    }
#endif
    // the pool also serves retries and the fallback when the ring fails mid-run
    #if defined(LLAMA_ENGRAM_URING)
    const bool has_ring = p->io_map.ring != nullptr;
#else
    const bool has_ring = false;
#endif
    const int n_pool = has_ring ? std::min(prm.n_threads, 4) : prm.n_threads;
    p->io_map.pool  = std::make_unique<read_pool>(n_pool);
    p->io_warm.pool = std::make_unique<read_pool>(n_pool);
    if (prm.warm) {
        impl * ip = p.get();
        p->warm_thread = std::thread([ip] { ip->warm_main(); });
    }

    if (prm.keepalive_ms > 0) {
        void * kb = nullptr;
        if (posix_memalign(&kb, 4096, 4096) == 0) {
            p->ka_buf = (uint8_t *) kb;
            impl * ip = p.get();
            p->ka_thread = std::thread([ip] { ip->keepalive_main(); });
        }
    }

    LLAMA_LOG_INFO("[engram-direct] '%s': %lld rows of %zu bytes at offset %zu, %s (qd %d), O_DIRECT alignment %zu, "
            "%lld cached rows (%.1f MiB) + %lld for batches in flight, bulk keeps %d%%, warm %s, keepalive %d ms\n",
            prm.path.c_str(), (long long) prm.n_rows, prm.row_bytes, prm.base_offs, p->io_name, prm.qd, p->align,
            (long long) prm.n_cache, prm.n_cache*prm.row_bytes/1048576.0, (long long) (4*prm.n_batch), prm.bulk_pct,
            prm.warm ? "on" : "off", prm.keepalive_ms);

    return std::unique_ptr<llama_engram_cache>(new llama_engram_cache(std::move(p)));
}

llama_engram_cache::llama_engram_cache(std::unique_ptr<impl> p) : p(std::move(p)) {}
llama_engram_cache::~llama_engram_cache() = default;

void llama_engram_cache::map(int32_t * ids, size_t n, bool bulk) {
    p->map(ids, n, bulk);
}

void llama_engram_cache::warm(const int32_t * ids, size_t n) {
    if (p->warm_thread.joinable()) {
        p->warm(ids, n);
    }
}

void llama_engram_cache::launch() {
    if (p->warm_thread.joinable()) {
        p->launch();
    }
}

uint8_t * llama_engram_cache::data() const { return p->slots; }
int64_t llama_engram_cache::n_slots() const { return p->n_slots; }
int64_t llama_engram_cache::n_batch() const { return p->prm.n_batch; }
size_t llama_engram_cache::row_bytes() const { return p->prm.row_bytes; }
const char * llama_engram_cache::io_name() const { return p->io_name; }

llama_engram_cache_stats llama_engram_cache::stats() const {
    std::lock_guard<std::mutex> lk(p->mtx);
    llama_engram_cache_stats s = p->st;
    s.resident = p->size[impl::L_DEMAND] + p->size[impl::L_BULK];
    s.pings    = p->pings.load();
    return s;
}

#else

struct llama_engram_cache::impl {};

std::unique_ptr<llama_engram_cache> llama_engram_cache::create(const llama_engram_cache_params &) {
    LLAMA_LOG_WARN("[engram-direct] not supported on this platform, keeping the mapped table\n");
    return nullptr;
}

llama_engram_cache::llama_engram_cache(std::unique_ptr<impl> p) : p(std::move(p)) {}
llama_engram_cache::~llama_engram_cache() = default;
void llama_engram_cache::map(int32_t *, size_t, bool) { GGML_ABORT("[engram-direct] not supported"); }
void llama_engram_cache::warm(const int32_t *, size_t) {}
void llama_engram_cache::launch() {}
uint8_t * llama_engram_cache::data() const { return nullptr; }
int64_t llama_engram_cache::n_slots() const { return 0; }
int64_t llama_engram_cache::n_batch() const { return 0; }
size_t llama_engram_cache::row_bytes() const { return 0; }
const char * llama_engram_cache::io_name() const { return "none"; }
llama_engram_cache_stats llama_engram_cache::stats() const { return {}; }

#endif

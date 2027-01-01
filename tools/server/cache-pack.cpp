#include "cache-pack.h"
#include "common.h"

#include "log.h"
#include "cache-vfs.h"

#include "hash/xxhash/xxhash.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <set>
#include <sstream>
#include <thread>

#if !defined(_WIN32)
#include <sys/mman.h>
#endif

#if defined(_WIN32)
#  include <io.h>
#  include <malloc.h>
#  define LLAMA_PACK_PUNCH_SUPPORTED 0
#else
#  include <fcntl.h>
#  include <sys/stat.h>
#  include <unistd.h>
#  if defined(__linux__) && defined(FALLOC_FL_PUNCH_HOLE) && defined(FALLOC_FL_KEEP_SIZE)
#    define LLAMA_PACK_PUNCH_SUPPORTED 1
#  else
#    define LLAMA_PACK_PUNCH_SUPPORTED 0
#  endif
#endif

// the tier's bytes belong to the disk, not to the page cache: a pack is written once and read once, and either
// leaves the model's own pages competing for memory on a box that has none to spare. Returns false when there
// was nothing to ask the kernel about, for the caller that cares
static bool l2_drop_page_cache(const std::string & path, uint64_t offset, size_t n) {
#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
    const int fd = ::open(path.c_str(), O_RDWR);

    if (fd < 0) {
        return false;
    }

    ::posix_fadvise(fd, (off_t) offset, (off_t) n, POSIX_FADV_DONTNEED);
    ::close(fd);

    return true;
#else
    (void) path;
    (void) offset;
    (void) n;

    return false;
#endif
}

// the same ask on a file the caller already has open, for the reader that holds one pack open and takes groups
// out of it one after another
static void l2_drop_page_cache_fd(int fd, uint64_t offset, size_t n) {
#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
    ::posix_fadvise(fd, (off_t) offset, (off_t) n, POSIX_FADV_DONTNEED);
#else
    (void) fd;
    (void) offset;
    (void) n;
#endif
}

static int64_t l2_pool_now_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

static uint8_t * l2_aligned_alloc(size_t cap) {
#if defined(_WIN32)
    return static_cast<uint8_t *>(_aligned_malloc(cap, cache_pack_store::ALIGN));
#else
    void * p = nullptr;

    if (::posix_memalign(&p, cache_pack_store::ALIGN, cap) != 0) {
        return nullptr;
    }

    return static_cast<uint8_t *>(p);
#endif
}

static void l2_aligned_free(uint8_t * p) {
#if defined(_WIN32)
    if (p != nullptr) {
        _aligned_free(p);
    }
#else
    ::free(p);
#endif
}

size_t cache_buf_pool::readers_cap() {
    // [l2-ring] what readers may hold at once: a whole number of restore rings, never a whole record per restore
    size_t rings = 8;
    if (const char * env = std::getenv("LLAMA_SERVER_L2_RINGS"); env != nullptr && *env != '\0') {
        rings = (size_t) std::max(1LL, std::atoll(env));
    }
    size_t cap = rings * ring_bytes();
    if (const char * env = std::getenv("LLAMA_SERVER_L2_BUF_OUT_MIB"); env != nullptr && *env != '\0') {
        cap = (size_t) std::max(0LL, std::atoll(env)) << 20;
    }
    // test hook: the cap in bytes, small enough to fill with a test model's groups
    if (const char * env = std::getenv("LLAMA_SERVER_L2_BUF_OUT_BYTES"); env != nullptr && *env != '\0') {
        cap = (size_t) std::max(0LL, std::atoll(env));
    }
    return cap;
}

cache_buf_pool::cache_buf_pool(size_t max_idle_bytes) : max_idle_(max_idle_bytes) {
    idle_.reserve(256); // the list itself must not be what allocates in steady state
    max_out_ = readers_cap();
}

cache_buf_pool::cache_buf_pool(size_t n, size_t cap) : max_idle_(n * size_class(cap)) {
    const size_t want = size_class(cap);
    buf_cap_ = want;
    idle_.reserve(n);
    for (size_t k = 0; k < n; ++k) {
        uint8_t * p = l2_aligned_alloc(want);
        if (p == nullptr) {
            break;
        }
        idle_.push_back(item{ p, want });
        c_.n_alloc++;
        c_.n_idle++;
        c_.bytes_idle += want;
    }
    // nothing past what was made: a fresh allocation is always "not now"
    max_out_ = 1;
    fixed_   = true;
    publish_counters();
}

cache_buf_pool::cache_buf_pool(region_t, size_t bytes) : max_idle_(0) {
    fixed_  = true;
    const size_t n = bytes / cache_pack_store::ALIGN;
    if (n == 0) {
        return;
    }
    region_pool_  = true;
    region_bytes_ = n * cache_pack_store::ALIGN;
    if (!map_region_locked()) {
        region_pool_  = false;
        region_bytes_ = 0;
        return;
    }
    max_idle_ = region_bytes_;
    max_out_  = region_bytes_;
}

bool cache_buf_pool::map_region_locked() {
    if (region_base_ != nullptr) {
        return true;
    }
    if (region_bytes_ == 0) {
        return false;
    }
#if defined(_WIN32)
    region_base_ = l2_aligned_alloc(region_bytes_);
#else
    void * m = mmap(nullptr, region_bytes_, PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0);
    region_base_ = m == MAP_FAILED ? nullptr : static_cast<uint8_t *>(m);
    if (region_base_ != nullptr) {
        mlock(region_base_, region_bytes_);
    }
#endif
    if (region_base_ == nullptr) {
        return false;
    }
    region_.init((uint32_t) (region_bytes_ / cache_pack_store::ALIGN));
    c_.bytes_idle    = region_bytes_;
    region_free_us_  = l2_pool_now_us();
    publish_counters();
    return true;
}

size_t cache_buf_pool::release_idle(int64_t idle_ms) {
    if (!region_pool_) {
        return 0;
    }
    std::lock_guard<std::mutex> lk(mtx_);
    if (region_base_ == nullptr || c_.bytes_out != 0) {
        return 0;
    }
    const int64_t now = l2_pool_now_us();
    if (idle_ms > 0 && now - region_free_us_ < idle_ms * 1000) {
        return 0;
    }
    const size_t bytes = region_bytes_;
#if defined(_WIN32)
    l2_aligned_free(region_base_);
#else
    munmap(region_base_, bytes);
#endif
    region_base_  = nullptr;
    region_.init(0);
    c_.bytes_idle = 0;
    publish_counters();
    return bytes;
}

cache_buf_pool::~cache_buf_pool() {
    for (const auto & it : idle_) {
        l2_aligned_free(it.p);
    }
    if (region_base_ != nullptr) {
#if defined(_WIN32)
        l2_aligned_free(region_base_);
#else
        munmap(region_base_, region_bytes_);
#endif
    }
}

static std::once_flag    g_shared_once;
static cache_buf_pool *  g_shared = nullptr;

cache_buf_pool & cache_buf_pool::shared() {
    // idle buffers are resident memory: keep about three restore streams' rings (9 x 4.25 MiB each); a storm frees
    // what it took beyond that when it ends
    std::call_once(g_shared_once, [] {
        size_t mib = 128;

        if (const char * env = std::getenv("LLAMA_SERVER_L2_BUF_POOL_MIB"); env != nullptr && *env != '\0') {
            mib = (size_t) std::max(0LL, std::atoll(env));
        }

        g_shared = new cache_buf_pool(mib << 20);
    });

    return *g_shared;
}

bool cache_buf_pool::make_shared_static(size_t bytes) {
    bool made = false;
    std::call_once(g_shared_once, [&] {
        g_shared = new cache_buf_pool(region_t{}, bytes);
        made     = g_shared->region_bytes() > 0;
    });
    return made;
}

size_t cache_buf_pool::fair_bytes() const {
    // the reserve and the row-prefetch arena have their own budgets; only the shared readers' pool splits its cap
    if (max_out_ <= 1) {
        return SIZE_MAX;
    }
    const size_t n = n_readers_.load(std::memory_order_relaxed);
    if (n <= 1) {
        return max_out_;
    }
    // +2: room for the run in flight and the size-class rounding, so the streams' holds fit under the cap
    return max_out_ / (n + 2);
}

size_t cache_buf_pool::ring_bytes() {
    static const size_t bytes = [] {
        size_t mib = 64;
        if (const char * env = std::getenv("LLAMA_SERVER_L2_RING_MIB"); env != nullptr && *env != '\0') {
            mib = (size_t) std::max(1LL, std::atoll(env));
        }
        // test hook: in bytes, so a test model's groups can be larger than the ring
        if (const char * env = std::getenv("LLAMA_SERVER_L2_RING_BYTES"); env != nullptr && *env != '\0') {
            return (size_t) std::max(1LL, std::atoll(env));
        }
        return mib << 20;
    }();

    return bytes;
}

size_t cache_buf_pool::size_class(size_t n) {
    const size_t a = (size_t) cache_pack_store::align_up(n);

    size_t p = 1;
    while (p <= a / 2) {
        p <<= 1;
    }

    const size_t step = std::max<size_t>(cache_pack_store::ALIGN, p / 16);

    return (a + step - 1) / step * step;
}

uint8_t * cache_buf_pool::acquire(size_t cap, size_t & got, bool * not_now) {
    got = 0;
    if (not_now != nullptr) {
        *not_now = false;
    }

    if (cap == 0) {
        return nullptr;
    }

    if (region_pool_) {
        const size_t want = (size_t) cache_pack_store::align_up(cap);
        if (want > region_bytes_) {
            return nullptr; // larger than the whole region: no give_back could make room
        }
        std::lock_guard<std::mutex> lk(mtx_);
        // [mem-static] the region was released idle: map it again before anyone takes a run out of it
        if (region_base_ == nullptr && !map_region_locked()) {
            c_.n_not_now++;
            if (not_now != nullptr) {
                *not_now = true;
            }
            return nullptr;
        }
        const int64_t i = region_.take((uint32_t) (want / cache_pack_store::ALIGN));
        if (i < 0) {
            c_.n_not_now++;
            if (not_now != nullptr) {
                *not_now = true;
            }
            return nullptr;
        }
        c_.n_reuse++;
        c_.bytes_out  += want;
        c_.bytes_idle -= want;
        c_.peak_out    = std::max(c_.peak_out, c_.bytes_out);
        publish_counters();
        got = want;
        return region_base_ + (size_t) i * cache_pack_store::ALIGN;
    }

    {
        std::lock_guard<std::mutex> lk(mtx_);

        size_t best = idle_.size();

        for (size_t k = 0; k < idle_.size(); ++k) {
            const size_t c = idle_[k].cap;

            if (c >= cap && (fixed_ || c - cap <= cap / 8) && (best == idle_.size() || c < idle_[best].cap)) {
                best = k;
            }
        }

        if (best < idle_.size()) {
            const item it = idle_[best];

            idle_.erase(idle_.begin() + (ptrdiff_t) best);
            c_.n_idle--;
            c_.bytes_idle -= it.cap;
            c_.bytes_out  += it.cap;
            c_.peak_out    = std::max(c_.peak_out, c_.bytes_out);
            c_.n_reuse++;
            publish_counters();

            got = it.cap;

            return it.p;
        }
    }

    const size_t want = size_class(cap);

    if (max_out_ > 0 && !fixed_ && want > max_out_) {
        return nullptr; // larger than the whole cap: waiting would never end
    }

    if (max_out_ > 0) {
        std::lock_guard<std::mutex> lk(mtx_);

        if (fixed_ || c_.bytes_out + want > max_out_) {
            c_.n_not_now++;
            if (not_now != nullptr) {
                *not_now = true;
            }
            return nullptr;
        }
        // claimed under the lock, so two readers cannot both pass the cap
        c_.bytes_out += want;
        publish_counters();
    }

    uint8_t * p = l2_aligned_alloc(want);

    if (p == nullptr && max_out_ > 0) {
        std::lock_guard<std::mutex> lk(mtx_);
        c_.bytes_out -= std::min(c_.bytes_out, want);
        publish_counters();
    }

    if (p == nullptr) {
        return nullptr;
    }

    {
        std::lock_guard<std::mutex> lk(mtx_);

        c_.n_alloc++;
        if (max_out_ == 0) {
            c_.bytes_out += want;
        }
        c_.peak_out = std::max(c_.peak_out, c_.bytes_out);
        publish_counters();
    }

    got = want;

    return p;
}

void cache_buf_pool::give_back(uint8_t * p, size_t cap) {
    if (p == nullptr) {
        return;
    }

    if (region_pool_) {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (region_base_ == nullptr) {
                return; // nothing can be out of a region no ask holds a pointer into
            }
            const size_t len = (size_t) region_.give((uint32_t) ((p - region_base_) / cache_pack_store::ALIGN))
                             * cache_pack_store::ALIGN;
            c_.bytes_out  -= std::min(c_.bytes_out, len);
            c_.bytes_idle += len;
            if (c_.bytes_out == 0) {
                region_free_us_ = l2_pool_now_us();
            }
            publish_counters();
            (void) cap;
        }
        cv_out_.notify_all();
        return;
    }

    {
        std::lock_guard<std::mutex> lk(mtx_);

        c_.bytes_out -= std::min(c_.bytes_out, cap);
        publish_counters();
    }
    cv_out_.notify_all();

    // the oldest idle buffers make room, one free at a time and none under the lock
    for (;;) {
        uint8_t * victim = nullptr;
        bool      done   = false;

        {
            std::lock_guard<std::mutex> lk(mtx_);

            if (cap > max_idle_) {
                victim = p;
                done   = true;
            } else if (c_.bytes_idle + cap > max_idle_ && !idle_.empty()) {
                victim = idle_.front().p;

                c_.bytes_idle -= idle_.front().cap;
                c_.n_idle--;
                idle_.erase(idle_.begin());
            } else {
                idle_.push_back(item{ p, cap });
                c_.n_idle++;
                c_.bytes_idle += cap;
                done = true;
            }

            if (victim != nullptr) {
                c_.n_free++;
            }
            publish_counters();
        }

        l2_aligned_free(victim);

        if (done) {
            return;
        }
    }
}

bool cache_buf_pool::wait_give_back(int64_t ms) {
    std::unique_lock<std::mutex> lk(mtx_);
    const size_t out = c_.bytes_out;
    return cv_out_.wait_for(lk, std::chrono::milliseconds(ms), [&] { return c_.bytes_out < out; });
}

cache_buf_pool::counters cache_buf_pool::stats() const {
    std::lock_guard<std::mutex> lk(mtx_);

    return c_;
}

bool cache_group_bytes::reserve(size_t cap, cache_buf_pool * pool, bool * not_now) {
    release();

    if (cap == 0) {
        return true;
    }

    if (pool != nullptr) {
        size_t got = 0;

        ptr_ = pool->acquire(cap, got, not_now);

        if (ptr_ == nullptr) {
            return false;
        }

        pool_ = pool;
        cap_  = got;

        return true;
    }

    ptr_ = l2_aligned_alloc(cap);

    if (ptr_ == nullptr) {
        return false;
    }

    cap_ = cap;

    return true;
}

void cache_group_bytes::release() {
    if (pool_ != nullptr) {
        pool_->give_back(ptr_, cap_);
    } else {
        l2_aligned_free(ptr_);
    }

    ptr_  = nullptr;
    n_    = 0;
    cap_  = 0;
    pool_ = nullptr;
}

// a pack opened for reading. Direct is asked for and taken when the filesystem gives it: a filesystem that refuses
// the flag is read buffered, which is what every restore did before this - the fallback costs speed, never a restore
static int l2_open_pack(const std::string & path, bool & direct) {
#if defined(_WIN32)
    direct = false;

    return ::_open(path.c_str(), _O_RDONLY | _O_BINARY);
#elif defined(O_DIRECT)
    const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);

    if (fd >= 0) {
        direct = true;

        return fd;
    }

    direct = false;

    return ::open(path.c_str(), O_RDONLY);
#else
    direct = false;

    return ::open(path.c_str(), O_RDONLY);
#endif
}

static void l2_close_pack(int fd) {
#if defined(_WIN32)
    ::_close(fd);
#else
    ::close(fd);
#endif
}

// [read-size] the process-wide queue a stream's group reads go through. A stream's ring bounds its own reads; a
// restore storm ran hundreds of O_DIRECT reads at one device at once and few of them got anywhere. The gate
// bounds how many group reads are between the store and the device at once; the buffers were taken before it, so
// the bytes in flight stay the pools' own (the caller's arena or ring)
// the largest run one read of contiguous groups asks for; LLAMA_SERVER_L2_READ_COALESCE_MIB=0 turns it off
static size_t l2_read_coalesce_max() {
    static const size_t bytes = [] {
        long long mib = 8;
        if (const char * env = std::getenv("LLAMA_SERVER_L2_READ_COALESCE_MIB"); env != nullptr && *env != '\0') {
            mib = std::max(0LL, std::min(64LL, std::atoll(env)));
        }
        return (size_t) mib << 20;
    }();
    return bytes;
}

static size_t l2_read_queue_depth() {
    static const size_t depth = [] {
        long long n = 8;
        if (const char * env = std::getenv("LLAMA_SERVER_L2_READ_QUEUE"); env != nullptr && *env != '\0') {
            n = std::max(1LL, std::min(64LL, std::atoll(env)));
        }
        return (size_t) n;
    }();
    return depth;
}

class l2_read_queue {
public:
    static l2_read_queue & shared() {
        static l2_read_queue q(l2_read_queue_depth());
        return q;
    }

    // wait for a place in the queue, or give up when the stream is stopped. False when it stopped
    bool acquire(const std::atomic<bool> & stop) {
        std::unique_lock<std::mutex> lk(mtx_);
        for (;;) {
            if (stop.load()) {
                return false;
            }
            if (in_flight_ < depth_) {
                in_flight_++;
                peak_ = std::max<uint64_t>(peak_, in_flight_);
                pub_in_flight_.store(in_flight_, std::memory_order_relaxed);
                pub_peak_.store(peak_, std::memory_order_relaxed);
                return true;
            }
            cv_.wait_for(lk, std::chrono::milliseconds(5));
        }
    }

    void release() {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            in_flight_--;
            pub_in_flight_.store(in_flight_, std::memory_order_relaxed);
        }
        cv_.notify_one();
    }

    void stats(uint64_t & peak, uint64_t & depth_out) {
        std::lock_guard<std::mutex> lk(mtx_);
        peak      = peak_;
        depth_out = (uint64_t) depth_;
    }

    // [pool-gauges] the queue's figures read without its mutex
    void gauges(uint64_t & in_flight, uint64_t & peak, uint64_t & depth_out) const {
        in_flight = pub_in_flight_.load(std::memory_order_relaxed);
        peak      = pub_peak_.load(std::memory_order_relaxed);
        depth_out = (uint64_t) depth_;
    }

    void reset_stats() {
        std::lock_guard<std::mutex> lk(mtx_);
        peak_ = in_flight_;
        pub_peak_.store(peak_, std::memory_order_relaxed);
    }

private:
    explicit l2_read_queue(size_t depth) : depth_(depth) {}

    std::mutex              mtx_;
    std::condition_variable cv_;
    size_t                  depth_;
    size_t                  in_flight_ = 0;
    uint64_t                peak_      = 0;
    std::atomic<uint64_t>   pub_in_flight_{0};
    std::atomic<uint64_t>   pub_peak_{0};
};

// [read-size] what the group reads asked the device for
static std::atomic<uint64_t> g_l2_read_calls{0};
static std::atomic<uint64_t> g_l2_read_bytes{0};
static std::atomic<uint64_t> g_l2_read_max{0};

cache_pack_store::read_stats cache_pack_store::read_stats_get() {
    read_stats st;

    st.calls     = g_l2_read_calls.load(std::memory_order_relaxed);
    st.bytes     = g_l2_read_bytes.load(std::memory_order_relaxed);
    st.max_bytes = g_l2_read_max.load(std::memory_order_relaxed);

    l2_read_queue::shared().gauges(st.in_flight, st.peak_in_flight, st.queue_depth);

    return st;
}

void cache_pack_store::read_stats_reset() {
    g_l2_read_calls.store(0, std::memory_order_relaxed);
    g_l2_read_bytes.store(0, std::memory_order_relaxed);
    g_l2_read_max.store(0, std::memory_order_relaxed);

    l2_read_queue::shared().reset_stats();
}

// one whole read at one offset. A direct read must not be retried at a smaller size: an offset or a length off the
// block grid is what O_DIRECT refuses, so a short one ends the attempt and the caller reads it buffered
static bool l2_pread(int fd, uint8_t * dst, size_t n, uint64_t offset) {
    g_l2_read_calls.fetch_add(1, std::memory_order_relaxed);
    g_l2_read_bytes.fetch_add(n, std::memory_order_relaxed);
    {
        uint64_t prev = g_l2_read_max.load(std::memory_order_relaxed);
        while ((uint64_t) n > prev &&
               !g_l2_read_max.compare_exchange_weak(prev, (uint64_t) n, std::memory_order_relaxed)) {
        }
    }

#if defined(_WIN32)
    if (::_lseeki64(fd, (__int64) offset, SEEK_SET) != (__int64) offset) {
        return false;
    }

    size_t done = 0;

    while (done < n) {
        const int got = ::_read(fd, dst + done, (unsigned) std::min<size_t>(n - done, 1u << 30));

        if (got <= 0) {
            return false;
        }

        done += (size_t) got;
    }

    return true;
#else
    size_t done = 0;

    while (done < n) {
        const ssize_t got = ::pread(fd, dst + done, n - done, (off_t) (offset + done));

        if (got < 0 && errno == EINTR) {
            continue;
        }

        if (got <= 0) {
            return false;
        }

        done += (size_t) got;
    }

    return true;
#endif
}

// where a group's bytes land: the memory, and how many bytes the caller made room for. A buffer of the store's is
// reserved with room for the padded read so a direct read always fits; a caller's buffer may hold exactly the
// payload, and then the blocks around it come in through a bounce
struct l2_group_dst {
    uint8_t * ptr;
    size_t    cap;
};

// one group out of one pack file, into memory the caller owns. Direct where the pack's own alignment allows it:
// the bytes then travel drive -> this buffer and nowhere else, instead of drive -> page cache -> this buffer with
// a DONTNEED per group behind them. A destination that cannot take the padded direct read is filled through a
// bounce and copied once; a filesystem without O_DIRECT gets the buffered read of exactly the payload, which
// lands in the destination with no copy of ours
static std::atomic<uint64_t> g_l2_bounce_reads{0};
static std::atomic<uint64_t> g_l2_bounce_bytes{0};

void cache_pack_store::bounce_stats(uint64_t & n_reads, uint64_t & bytes) {
    n_reads = g_l2_bounce_reads.load(std::memory_order_relaxed);
    bytes   = g_l2_bounce_bytes.load(std::memory_order_relaxed);
}

static bool l2_read_group_into(int fd, bool direct, const std::string & path, uint64_t offset, size_t n,
                               const l2_group_dst & dst, std::string & why) {
    if (cache_vfs_remote(path)) {
        if (dst.ptr == nullptr || dst.cap < n) {
            why = "no room for " + std::to_string(n) + " bytes of " + path;
            return false;
        }
        return cache_vfs_pread(path, offset, n, dst.ptr, why);
    }

    const size_t padded  = (size_t) cache_pack_store::align_up(n);
    const bool   aligned = dst.ptr != nullptr && (uintptr_t) dst.ptr % cache_pack_store::ALIGN == 0;

    if (direct && offset % cache_pack_store::ALIGN == 0) {
        if (aligned && dst.cap >= padded) {
            if (l2_pread(fd, dst.ptr, padded, offset)) {
                return true;
            }
        } else if (dst.ptr != nullptr && dst.cap >= n) {
            // [l2-arena] a heap buffer outside every cap: arena destinations are granule-rounded and never get here
            GGML_ASSERT(!common_state_buf_in_arena(dst.ptr) && "an arena destination took the bounce read");
            g_l2_bounce_reads.fetch_add(1, std::memory_order_relaxed);
            g_l2_bounce_bytes.fetch_add(padded, std::memory_order_relaxed);

            cache_group_bytes bounce;

            if (bounce.reserve(padded) && l2_pread(fd, bounce.data(), padded, offset)) {
                std::memcpy(dst.ptr, bounce.data(), n);

                return true;
            }
        }
    }

    if (dst.ptr == nullptr || dst.cap < n) {
        why = "no room for " + std::to_string(n) + " bytes of " + path;

        return false;
    }

    if (!l2_pread(fd, dst.ptr, n, offset)) {
        why = "cannot read " + std::to_string(n) + " bytes at " + std::to_string(offset) + " of " + path;

        return false;
    }

    // a buffered read is the one that leaves the pack's pages behind, and every layer above works from the copy:
    // leaving them costs the model's pages on every device at the same time
    l2_drop_page_cache_fd(fd, offset, n);

    return true;
}

int cache_open_read(const std::string & path, bool & direct) {
    if (cache_vfs_remote(path)) {
        direct = false;
        return -1;
    }
    return l2_open_pack(path, direct);
}

void cache_close_read(int fd) {
    l2_close_pack(fd);
}

bool cache_read_direct(int fd, uint8_t * bounce, size_t bounce_n, uint8_t * dst,
                       uint64_t off, size_t n, uint64_t file_size, std::string & err) {
    if (n == 0) {
        return true;
    }

    if (off + n > file_size) {
        err = "reading " + std::to_string(n) + " bytes at " + std::to_string(off) + " runs past the file's "
            + std::to_string(file_size);

        return false;
    }

    const uint64_t block = cache_pack_store::ALIGN;
    const uint64_t chunk = bounce_n & ~(block - 1);

    if (bounce == nullptr || chunk < block) {
        err = "a direct read needs a bounce buffer of at least one block";

        return false;
    }

    // a file that does not end on a block boundary ends in a partial block, and O_DIRECT cannot read one: the
    // caller reads that tail - at most a block, at the end of the file - off a buffered stream instead
    if (off + n > (file_size & ~(block - 1))) {
        err = "the range ends in the file's partial last block, which a direct read cannot return";

        return false;
    }

    const uint64_t first = off & ~(block - 1);      // the block the payload starts inside
    const uint64_t total = (off + n) - first;       // the span that has to be read to cover it

    for (uint64_t p = 0; p < total; p += chunk) {
        const uint64_t at  = first + p;
              uint64_t len = std::min<uint64_t>(chunk, total - p);

        len = cache_pack_store::align_up(len);      // a direct read is whole blocks

        if (at + len > file_size) {
            // the padding of the last block runs past a file that does not end on one: read what is there
            len = (file_size - at) & ~(block - 1);

            if (len == 0) {
                err = "no whole block left to read at " + std::to_string(at);

                return false;
            }
        }

        if (!l2_pread(fd, bounce, len, at)) {
            err = "cannot read " + std::to_string(len) + " bytes at " + std::to_string(at) + " directly";

            return false;
        }

        // the part of this block that belongs to [off, off+n): the first block begins before the payload and the
        // last ends after it, and the ones in between are all payload
        const uint64_t c0 = std::max<uint64_t>(at, off);
        const uint64_t c1 = std::min<uint64_t>(at + len, off + n);

        if (c1 > c0) {
            std::memcpy(dst + (c0 - off), bounce + (c0 - at), c1 - c0);
        }
    }

    return true;
}

//
// one pack is two files: pkp-<model_key>-<seq>.pack holds the payloads, each 4 KiB aligned and zero-padded, and
// .log one fixed-size record per append, flushed after the payload it describes - so a record is proof the bytes
// are there. Nothing is rewritten in place, so a crash costs the journal tail, and a record that fails its own
// checksum ends the replay: a torn write can shift the records after it rather than drop them.
//

std::string cache_group_key::to_string() const {
    std::ostringstream ss;

    ss << model_key << "/" << pos_lo << "+" << n_window;

    return ss.str();
}

cache_pack_store::cache_pack_store(std::string dir, std::string model_key, int32_t n_window, size_t pack_max_bytes,
                     std::string prefix, bool read_only) :
    dir_(std::move(dir)),
    model_key_(std::move(model_key)),
    prefix_(std::move(prefix)),
    read_only_(read_only),
    n_window_(n_window),
    pack_max_bytes_(pack_max_bytes < 1ull << 20 ? 1ull << 20 : pack_max_bytes) {
    // a pack smaller than a MiB would rotate on every couple of groups and each rotation is a new pair of files
    dirs_.push_back(dir_);
    appended_.push_back(0);
    current_.push_back(-1);
    dead_.push_back(0);
    dead_until_.push_back(0);
    refusals_.push_back(0);
    since_room_.push_back(0);
    inflight_.push_back(0);
}

cache_pack_store::cache_pack_store(std::vector<std::string> dirs, std::string model_key, int32_t n_window,
                                    size_t pack_max_bytes, std::string prefix, bool read_only) {
    std::vector<std::string> trimmed;
    for (auto d : dirs) {
        while (!d.empty() && (d.back() == '/' || d.back() == '\\')) {
            d.pop_back();
        }
        if (!d.empty() && std::find(trimmed.begin(), trimmed.end(), d) == trimmed.end()) {
            trimmed.push_back(d);
        }
    }

    if (trimmed.empty()) {
        trimmed.push_back("");
    }

    dir_      = trimmed[0];
    dirs_     = std::move(trimmed);
    appended_.assign(dirs_.size(), 0);
    current_.assign(dirs_.size(), -1);
    dead_.assign(dirs_.size(), 0);
    dead_until_.assign(dirs_.size(), 0);
    refusals_.assign(dirs_.size(), 0);
    since_room_.assign(dirs_.size(), 0);
    inflight_.assign(dirs_.size(), 0);
    model_key_ = std::move(model_key);
    prefix_    = std::move(prefix);
    read_only_ = read_only;
    n_window_  = n_window;
    pack_max_bytes_ = pack_max_bytes < 1ull << 20 ? 1ull << 20 : pack_max_bytes;
}

// [shard] a group this store may name in a record it writes. A writable store does not count a group that only an
// alias key's pack holds: those packs are read, and the next record of the conversation writes its rows again under
// the store's own key, so a copy of the model that knows only the content key can read every group it names
// a group written under the store's own key replaces the alias copy it was rewritten from: the records that named
// the alias copy keep their references on the id, and the alias bytes are left for the alias files' removal
void cache_pack_store::index_put(entry e) {
    const auto it = index_.find(e.id);

    if (it == index_.end()) {
        index_.emplace(e.id, e);
        return;
    }

    e.refs  = it->second.refs;
    e.lived = it->second.lived;
    it->second = e;
}

bool cache_pack_store::held_(const cache_group_id & key) const {
    const auto it = index_.find(key);
    return it != index_.end() && (read_only_ || !it->second.alias);
}

uint64_t cache_pack_store::model_hash() const {
    return XXH64(model_key_.data(), model_key_.size(), 0);
}

void cache_pack_store::hash128(const void * data, size_t n, uint64_t & hash_hi, uint64_t & hash_lo) {
    const XXH128_hash_t h = XXH3_128bits(data, n);

    hash_lo = h.low64;
    hash_hi = h.high64;
}

std::string cache_pack_store::pack_path(const std::string & dir, const std::string & model_key, uint64_t seq, const std::string & prefix) {
    std::ostringstream ss;

    ss << prefix << model_key << "-" << std::setfill('0') << std::setw(6) << seq << ".pack";

    return dir + "/" + ss.str();
}

cache_group_id cache_pack_store::own(const cache_group_id & id) const {
    cache_group_id out = id;
    out.key.model_key  = model_key_;
    return out;
}

bool cache_pack_store::parse_pack_name(const std::string & name, const std::string & model_key, uint64_t & seq, const std::string & prefix) {
    const std::string want = prefix + model_key + "-";
    const std::string suffix = ".pack";

    if (name.size() <= want.size() + suffix.size() || name.compare(0, want.size(), want) != 0) {
        return false;
    }

    if (name.compare(name.size() - suffix.size(), suffix.size(), suffix) != 0) {
        return false;
    }

    const std::string mid = name.substr(want.size(), name.size() - suffix.size() - want.size());

    if (mid.empty() || mid.size() > 12) {
        return false;
    }

    uint64_t v = 0;

    for (const char c : mid) {
        if (c < '0' || c > '9') {
            return false;
        }

        v = v * 10 + (uint64_t) (c - '0');
    }

    seq = v;

    return true;
}

bool cache_pack_store::parse_pack_name_any(const std::string & name, uint64_t & seq, std::string & key) const {
    if (parse_pack_name(name, model_key_, seq, prefix_)) {
        key = model_key_;
        return true;
    }

    for (const auto & a : aliases_) {
        if (parse_pack_name(name, a, seq, prefix_)) {
            key = a;
            return true;
        }
    }

    return false;
}

bool cache_pack_store::open(std::string & err) {
    std::lock_guard<std::mutex> lock(mtx_);

    index_.clear();
    drops_++;
    packs_.clear();
    std::fill(current_.begin(), current_.end(), -1);
    std::fill(appended_.begin(), appended_.end(), 0);
    std::fill(since_room_.begin(), since_room_.end(), 0);
    std::fill(inflight_.begin(), inflight_.end(), 0);
    std::fill(dead_.begin(), dead_.end(), 0);
    std::fill(dead_until_.begin(), dead_until_.end(), 0);
    std::fill(refusals_.begin(), refusals_.end(), 0);
    deferred_       = false;
    punch_pending_  = false;
    seeded_         = false;   // a fresh index has heard from no record yet
    n_torn_records_ = 0;

    std::error_code ec;

    for (size_t d = 0; d < dirs_.size(); ++d) {
        if (!cache_vfs_remote(dirs_[d]) && !std::filesystem::exists(dirs_[d], ec)) {
            if (read_only_) {
                // a peer's directory that is not there yet is a miss, not something this process creates. The
                // other directories are still indexed: a pool loses a device without losing the rest
                continue;
            }

            std::filesystem::create_directories(dirs_[d], ec);

            if (ec) {
                err = "cannot create " + dirs_[d] + ": " + ec.message();
                return false;
            }
        }

        // collect this model's packs. the journal of a pack is its .log with the same stem, so a pack left
        // behind by a version that named files differently is simply not seen - and not deleted either
        std::vector<std::pair<uint64_t, std::string>> seqs; // seq, the key the pack is named by
        std::map<std::string, uint64_t> sizes; // [shard] a remote directory's sizes come with its listing

        {
            std::vector<cache_vfs_entry> listed;
            std::string                  lerr;

            if (!cache_vfs_list(dirs_[d], listed, lerr) && cache_vfs_remote(dirs_[d])) {
                continue; // a peer that does not answer is a miss for what it holds
            }

            for (const auto & item : listed) {
                sizes[item.name] = item.size;

                uint64_t    seq = 0;
                std::string key;

                if (parse_pack_name_any(item.name, seq, key)) {
                    seqs.emplace_back(seq, key);
                }
            }
        }

        // the alias packs first, so the newest pack of the key this store writes is the one appended to
        std::sort(seqs.begin(), seqs.end(), [&](const auto & a, const auto & b) {
            const bool ma = a.second == model_key_;
            const bool mb = b.second == model_key_;
            return ma != mb ? mb : a.first < b.first;
        });

        for (const auto & [seq, key] : seqs) {
            pack p;

            p.key     = key;
            p.path    = pack_path(dirs_[d], key, seq, prefix_);
            p.journal = p.path.substr(0, p.path.size() - std::string(".pack").size()) + ".log";
            p.seq     = seq;
            p.file    = sizes[std::filesystem::path(p.path).filename().string()];
            p.cursor  = 0;
            p.dir     = (int) d;

            replay(p, 0, (int) packs_.size(), /*quiet*/ false);

            // [copies] a peer's punches are in its .holes: a reader over the network cannot see the hole itself
            if (read_only_) {
                const auto it_h = sizes.find(std::filesystem::path(holes_path(p.path)).filename().string());
                if (it_h != sizes.end() && it_h->second > 0) {
                    apply_holes(p, (int) packs_.size());
                }
            }

            packs_.push_back(std::move(p));
            // the packs found here are not added to appended_[d]: the placement figure is what this run wrote, so
            // a device added to an existing pool starts level with the others. Seeded from the packs' lifetimes,
            // a new directory took every pack until it had caught up with the old one's - the run's writes on one
            // device
        }

        // append to the newest pack of each directory until it passes the cap. an older pack with room left is
        // not reused: a group written into the middle of a pack that has since been punched would make the pack's
        // write cursor meaningless, and the cursor is what the dead-tail reclaim trusts
        for (int i = (int) packs_.size() - 1; i >= 0; --i) {
            if (packs_[i].dir == (int) d && packs_[i].cursor < pack_max_bytes_ && packs_[i].key == model_key_) {
                current_[d] = i;
                break;
            }
        }
    }

    if (read_only_ && packs_.empty() && !dirs_.empty() && !cache_vfs_remote(dirs_[0]) && !std::filesystem::exists(dirs_[0], ec)) {
        err = "no such directory " + dirs_[0];
        return false;
    }

    // the marks of a pack this store no longer has could never be honoured again: the packs and their journals are
    // what was just read, so a location no live pack covers is dead weight in a set that outlives the packs
    prune_dead_locs();

    return true;
}

// whether a range of an already-open file holds no allocated blocks: SEEK_DATA/SEEK_HOLE, with a fallback for the
// platforms that do not have them (where the answer is "not a hole", which punches again, harmlessly). An open
// file is the argument because the caller that sweeps a whole journal reads one file many times
static bool l2_range_is_hole_fd(int fd, uint64_t offset, uint64_t len) {
#if defined(SEEK_DATA) && defined(SEEK_HOLE)
    const off_t data = ::lseek(fd, (off_t) offset, SEEK_DATA);

    return data < 0 || (uint64_t) data >= offset + len;
#else
    (void) fd;
    (void) offset;
    (void) len;

    return false;
#endif
}

size_t cache_pack_store::replay(pack & p, uint64_t from, int pack_index, bool quiet) {
    const auto     fp = cache_vfs_istream(p.journal);
    std::istream & f  = *fp;

    if (!f) {
        // a pack with no journal is a pack whose first append never landed. its bytes are unreachable, which is
        // what the dead-tail pass in reclaim() is for, so the pack is kept and starts empty
        return 0;
    }

    if (from > 0) {
        f.seekg((std::streampos) from);

        if (!f) {
            return 0;
        }
    }

    // the pack itself, to ask which of these records still have bytes under them. one open for the whole sweep
    // a remote pack is not asked about holes: a punched group fails its hash on read, which is a miss
    const int pack_fd = cache_vfs_remote(p.path) ? -1 : ::open(p.path.c_str(), O_RDONLY);
    size_t  n_holes   = 0;
    size_t  n_added   = 0;

    while (true) {
        const std::streampos at = f.tellg();

        record rec;

        if (!f.read(reinterpret_cast<char *>(&rec), sizeof(rec))) {
            // a clean end reads nothing; anything less than a whole record is a tail a crash left, which is worth
            // saying out loud because it means a group was written and is now unreachable. A tail of a journal
            // another process is appending to is that process mid-record, and the next refresh reads it whole
            if (f.gcount() > 0 && !quiet) {
                n_torn_records_++;

                LOG_WRN("cache pack: %s: journal ends with %lld of %zu bytes - ignoring the tail\n",
                        p.journal.c_str(), (long long) f.gcount(), sizeof(rec));
            }

            break;
        }

        const uint64_t crc = XXH64(&rec, sizeof(rec) - sizeof(rec.crc), 0);

        if (rec.magic != REC_MAGIC || rec.type != TYPE_APPEND || rec.crc != crc) {
            if (!quiet) {
                n_torn_records_++;
                LOG_WRN("cache pack: %s: torn journal record at %llu - ignoring the rest of it\n",
                        p.journal.c_str(), (unsigned long long) (f.tellg() - (std::streampos) sizeof(rec)));
            }
            break;
        }

        if (rec.model_hash != XXH64(p.key.data(), p.key.size(), 0)) {
            // another model's journal under a name this model owns. not ours to read, and not ours to keep:
            // stop, because the records after it cannot be trusted to be any particular model's either
            if (!quiet) {
                LOG_WRN("cache pack: %s: journal is for another model - ignoring it\n", p.journal.c_str());
            }
            break;
        }

        if (rec.n_window <= 0 || rec.size == 0 || rec.offset % ALIGN != 0) {
            if (!quiet) {
                n_torn_records_++;
                LOG_WRN("cache pack: %s: impossible record (window %d, size %llu, offset %llu) - ignoring the rest\n",
                        p.journal.c_str(), rec.n_window, (unsigned long long) rec.size, (unsigned long long) rec.offset);
            }
            break;
        }

        // [peer-refresh] a peer's pack size comes from a listing taken before its journal was read: the writer
        // appends the bytes before the record that names them, so a record past that size asks the file again
        if (rec.offset + rec.size > p.file && cache_vfs_remote(p.path)) {
            uint64_t now_size = 0;
            if (cache_vfs_stat(p.path, now_size) && now_size > p.file) {
                p.file = now_size;
            }
        }

        if (rec.offset + rec.size > p.file) {
            // the record says the bytes are there and the file says they are not. stop: the payload write is
            // what precedes the record, so a record this far in means later records name later offsets that
            // may well be intact, but a group that reads back short would be restored as the conversation
            if (!quiet) {
                n_torn_records_++;
                LOG_WRN("cache pack: %s: record names %llu bytes at %llu, the pack is %llu - ignoring the rest\n",
                        p.journal.c_str(), (unsigned long long) rec.size, (unsigned long long) rec.offset,
                        (unsigned long long) p.file);
            }
            break;
        }

        // this record has been read whole and taken as this model's: a later refresh starts after it, whatever it
        // names. A hole is a decision too - re-reading it would decide the same thing again
        p.journal_pos = (uint64_t) at + sizeof(rec);

        cache_group_id id;

        id.key       = cache_group_key { model_key_, rec.pos_lo, rec.n_window };
        id.hash_hi   = rec.hash_hi;
        id.hash_lo   = rec.hash_lo;

        // the cursor is what the journal trusts, hole or not: the dead-tail pass truncates everything the cursor
        // does not reach, and a record whose bytes were punched still marks its place in the file
        p.cursor = std::max(p.cursor, align_up(rec.offset + rec.size));

        if (pack_fd >= 0 && l2_range_is_hole_fd(pack_fd, rec.offset, align_up(rec.size))) {
            // the bytes this record vouches for were punched out. a punch has no word in the journal, so the
            // record outlives the rows it described - and a record whose bytes are a hole is worse than absent:
            // reading it back gives zeros that hash to nothing the conversation expects, so every record naming
            // it is refused as corrupt, and a pass that re-extracts these windows dedups against it and refuses
            // the next one too. So it is not a group. Whoever needs these windows writes them again and journals
            // the record of the copy that is really there
            n_holes++;
            continue;
        }

        if (!dead_locs_.empty() && dead_locs_.count({ p.path, rec.offset }) > 0) {
            n_holes++;   // [copies] a read found this copy gone earlier: the journal still names it
            continue;
        }

        entry e;

        e.id     = id;
        e.alias  = p.key != model_key_;
        e.pack   = pack_index;
        e.offset = rec.offset;
        e.size   = rec.size;

        // the newest record for one id wins. an id is written twice only when the first copy left the index -
        // which happens only once its punch succeeded - so the earlier record describes bytes that were given
        // back and this one describes the rows
        const auto it = index_.find(id);

        if (it == index_.end()) {
            index_.emplace(id, e);
            n_added++;
        } else if (read_only_) {
            // [copies] in a peer's store the same id in another pack is another box's copy of the same bytes: the
            // newest stays first, the others are kept to read when it fails. One copy hid the other before, and a
            // punch on the box that was read cost a group the other box still had
            add_copy_locked(it->second, e);
        } else {
            it->second = e;
        }
    }

    if (pack_fd >= 0) {
        ::close(pack_fd);
    }

    if (n_holes > 0 && !quiet) {
        LOG_INF("cache pack: %s: %zu record(s) point at ranges that are holes, not counted as groups\n",
                p.journal.c_str(), n_holes);
    }

    return n_added;
}

size_t cache_pack_store::refresh(std::string & err) {
    // a store that writes is the one writing its own packs: it already holds every group it made
    if (!read_only_) {
        err = "refresh() is for a read-only store, and this one writes its packs";
        return 0;
    }

    std::lock_guard<std::mutex> lock(mtx_);

    std::error_code ec;
    size_t          n_added = 0;

    // the packs the other process made since the last look: nothing of them is indexed, so they are read whole
    std::map<std::string, uint64_t> sizes; // by path: one listing per directory, not a stat per file
    std::set<size_t>                listed_dirs;

    for (size_t d = 0; d < dirs_.size(); ++d) {
        std::vector<cache_vfs_entry> listed;
        std::string                  lerr;

        if (!cache_vfs_list(dirs_[d], listed, lerr)) {
            continue;
        }

        listed_dirs.insert(d);

        for (const auto & item : listed) {
            sizes[dirs_[d] + "/" + item.name] = item.size;
        }

        for (const auto & item : listed) {
            uint64_t    seq = 0;
            std::string key;

            if (!parse_pack_name_any(item.name, seq, key)) {
                continue;
            }

            const bool known = std::any_of(packs_.begin(), packs_.end(), [&](const pack & p) {
                return p.dir == (int) d && p.seq == seq && p.key == key;
            });

            if (known) {
                continue;
            }

            pack p;

            p.key     = key;
            p.path    = pack_path(dirs_[d], key, seq, prefix_);
            p.journal = p.path.substr(0, p.path.size() - std::string(".pack").size()) + ".log";
            p.seq     = seq;
            p.file    = sizes[p.path];
            p.cursor  = 0;
            p.dir     = (int) d;

            n_added += replay(p, 0, (int) packs_.size(), /*quiet*/ false);

            const auto it_h = sizes.find(holes_path(p.path));
            if (it_h != sizes.end() && it_h->second > 0) {
                apply_holes(p, (int) packs_.size());
            }

            packs_.push_back(std::move(p));
        }
    }

    // and the tails: a pack the other process kept appending to grew its journal and its file, and only the bytes
    // past what this store has read can name a group it does not hold
    for (size_t i = 0; i < packs_.size(); ++i) {
        pack & p = packs_[i];

        if (listed_dirs.count((size_t) p.dir) == 0) {
            continue;   // its directory did not answer: nothing new can be read from it this time
        }

        const auto it_file = sizes.find(p.path);
        const auto it_j    = sizes.find(p.journal);

        if (it_file == sizes.end()) {
            // [dead-packs] the peer removed the pack: its groups fail their read, which the caller takes as a miss,
            // and a store that kept the pack and its index entries would hold them for the process life. The
            // listing of that directory answered without it, so nothing of it is readable there any more
            const size_t n_dropped  = drop_pack_entries((int) i);
            const size_t n_forgotten = forget_dead_locs(p.path);

            drop_pack(p);

            if (n_dropped > 0 || n_forgotten > 0) {
                LOG_INF("cache pack: %s is gone from its peer: %zu group(s) left the index, %zu dead location(s) forgotten\n",
                        p.path.c_str(), n_dropped, n_forgotten);
            }

            continue;
        }

        p.file = it_file->second;

        // [copies] punches the peer made since the last look
        const auto it_h = sizes.find(holes_path(p.path));
        if (it_h != sizes.end() && it_h->second > p.holes_pos) {
            apply_holes(p, (int) i);
        }

        if (it_j == sizes.end()) {
            continue;
        }

        const uint64_t journal = it_j->second;

        if ((uint64_t) journal < p.journal_pos) {
            p.journal_pos = 0;   // a journal that went backwards is not the one in this index: read it again
        }

        if ((uint64_t) journal == p.journal_pos) {
            continue;            // the other process appended nothing: the case most refreshes meet
        }

        n_added += replay(p, p.journal_pos, (int) i, /*quiet*/ true);
    }

    // [dead-locs] a pack that was truncated, or one whose file went without the listing saying so: the marks past
    // every live pack's bytes are dropped with the passes that made them unreachable
    prune_dead_locs();

    // [retire] the packs this store dropped leave the list, so a peer that removes packs does not leave one slot
    // and one journal tail per pack it ever had
    retire_removed_packs();

    return n_added;
}

// [dead-packs] every copy of a group that lives in pack `pack_index` leaves the index: another copy is promoted,
// and a group whose last copy was there goes. Under mtx_
size_t cache_pack_store::drop_pack_entries(int pack_index) {
    size_t n = 0;

    for (auto it = index_.begin(); it != index_.end();) {
        entry & e = it->second;

        e.more.erase(std::remove_if(e.more.begin(), e.more.end(), [&](const entry::copy & c) {
            return c.pack == pack_index;
        }), e.more.end());

        if (e.pack != pack_index) {
            ++it;
            continue;
        }

        if (e.more.empty()) {
            it = index_.erase(it);
            drops_++;
            n++;
            continue;
        }

        e.pack   = e.more.front().pack;
        e.offset = e.more.front().offset;
        e.size   = e.more.front().size;
        e.more.erase(e.more.begin());
        n++;
        ++it;
    }

    return n;
}

size_t cache_pack_store::least_busy_dir() {
    const int64_t now  = now_us();
    size_t       best = dirs_.size();

    for (size_t d = 0; d < dirs_.size(); ++d) {
        // a device that refused the bytes is out of the pool for a while: what it already holds is still there to
        // read, and nothing new goes to it until its wait runs out
        if (dead_[d]) {
            if (now < dead_until_[d]) {
                continue;
            }

            // the wait ran out: back in placement, and the next write there says whether it was enough
            dead_[d] = 0;
        }

        if (!room_.empty()) {
            // [dir-caps] the most room under the cap; a read-only directory is never placed onto. When every
            // device is at its cap this is still the one least over it, and its own trim evicts after the write
            if (room_[d] == ROOM_READ_ONLY) {
                continue;
            }

            if (best == dirs_.size()) {
                best = d;
                continue;
            }

            const int64_t r  = room_[d] - (int64_t) since_room_[d];
            const int64_t rb = room_[best] - (int64_t) since_room_[best];

            if (r > rb || (r == rb && appended_[d] < appended_[best])) {
                best = d;
            }

            continue;
        }

        if (best == dirs_.size() || appended_[d] < appended_[best]) {
            best = d;
        }
    }

    // dirs_.size() when every device is waiting out a refusal: the caller fails the write and the next one
    // retries, since a device comes back on its own. Trying the waiting device anyway is what made a job spin
    // on a disk that could not take a byte - a new pack file per round, for as long as the disk stayed full
    return best;
}

void cache_pack_store::dir_refused(int d, const std::string & why) {
    if (d < 0 || (size_t) d >= dirs_.size()) {
        return;
    }

    // out of placement for a while, not for the run: a device that was full is tried again once the budget has
    // had a chance to reclaim, and one that went away and came back is used again. The second refusal waits
    // longer than the first, so a dead device is not paid for on every group, and no longer than that, so a
    // device that comes back is noticed within seconds. One that takes bytes starts over
    refusals_[d]++;

    const int64_t backoff = refusals_[d] <= 1 ? 1000000ll : 2000000ll; // the first refusal: 1 s, then 2 s

    dead_[d]       = 1;
    current_[d]    = -1;
    dead_until_[d] = now_us() + backoff;

    LOG_WRN("cache pack: device %d of %zu (%s) refused the bytes: %s - out of placement for %.0f s, the pool goes on "
            "without it until then\n",
            d + 1, dirs_.size(), dirs_[d].c_str(), why.c_str(), backoff / 1e6);
}

bool cache_pack_store::dir_takes_writes(size_t d) const {
    std::lock_guard<std::mutex> lock(mtx_);

    if (d < room_.size() && room_[d] == ROOM_READ_ONLY) {
        return false;
    }

    return d >= dead_.size() || !dead_[d] || now_us() >= dead_until_[d];
}

void cache_pack_store::set_dir_room(const std::vector<int64_t> & room) {
    std::lock_guard<std::mutex> lock(mtx_);

    if (room.size() != dirs_.size()) {
        return;
    }

    room_ = room; // same size every call: no allocation once set
    std::fill(since_room_.begin(), since_room_.end(), 0);
}

void cache_pack_store::add_bytes_by_dir(std::vector<uint64_t> & out) const {
    std::lock_guard<std::mutex> lock(mtx_);

    if (out.size() < dirs_.size()) {
        return;
    }

    for (const auto & [id, e] : index_) {
        if (e.pack >= 0 && (size_t) e.pack < packs_.size()) {
            out[(size_t) packs_[e.pack].dir] += e.size;
        }
    }

    for (size_t d = 0; d < dirs_.size(); ++d) {
        out[d] += inflight_[d];
    }
}

bool cache_pack_store::any_in_dir(const std::vector<cache_group_id> & ids, size_t d) const {
    std::lock_guard<std::mutex> lock(mtx_);

    for (const auto & id : ids) {
        if (id.hash_hi == 0 && id.hash_lo == 0) {
            continue;
        }

        const auto it = index_.find(own(id));

        if (it != index_.end() && it->second.pack >= 0 && (size_t) it->second.pack < packs_.size() &&
            (size_t) packs_[it->second.pack].dir == d) {
            return true;
        }
    }

    return false;
}

int64_t cache_pack_store::now_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

uint64_t cache_pack_store::next_seq_in(size_t d) const {
    uint64_t next = 0;
    for (const auto & p : packs_) {
        if (p.dir == (int) d && !p.removed) {
            next = std::max(next, p.seq + 1);
        }
    }
    return next;
}

// a pack whose first write failed: write_at removed the file, so the slot holds nothing and must not be counted as
// a sequence number, chosen again, or charged for bytes it never took. Called under mtx_, with the pack the failed
// write was the first group of
void cache_pack_store::drop_pack(cache_pack_store::pack & p) {
    const size_t d = (size_t) std::max(p.dir, 0);

    if (d < appended_.size()) {
        appended_[d] -= std::min(appended_[d], p.cursor);
        since_room_[d] -= std::min(since_room_[d], p.cursor);
    }

    if (d < current_.size() && current_[d] >= 0 && (size_t) current_[d] < packs_.size() &&
        &packs_[current_[d]] == &p) {
        current_[d] = -1;
    }

    p.removed = true;
    p.cursor  = 0;
    p.file    = 0;

    // [dead-locs] a location of a pack that is gone can never be read again: the mark goes with the pack
    forget_dead_locs(p.path);
}

// [dead-locs] drop the marks of one pack path. A dead location is per (path, offset) and only means something
// while that file is there for a replay to read again
size_t cache_pack_store::forget_dead_locs(const std::string & path) {
    size_t n = 0;

    for (auto it = dead_locs_.lower_bound({ path, 0 }); it != dead_locs_.end() && it->first == path;) {
        it = dead_locs_.erase(it);
        n++;
    }

    return n;
}

// [dead-locs] the marks no live pack file covers: its pack is not in this store, or its bytes end at or below the
// offset. A replay only reads a location a live journal names, so a mark outside every live pack is unreachable
size_t cache_pack_store::prune_dead_locs() {
    if (dead_locs_.empty()) {
        return 0;
    }

    std::map<std::string, uint64_t> live; // path -> the file's bytes, per pack of this store

    for (const auto & p : packs_) {
        if (!p.removed) {
            live[p.path] = p.file;
        }
    }

    size_t n = 0;

    for (auto it = dead_locs_.begin(); it != dead_locs_.end();) {
        const auto f = live.find(it->first);

        if (f != live.end() && it->second < f->second) {
            ++it;
            continue;
        }

        it = dead_locs_.erase(it);
        n++;
    }

    return n;
}

cache_pack_store::pack & cache_pack_store::current_pack() {
    const size_t d = least_busy_dir();
    if (current_[d] >= 0 && !packs_[current_[d]].removed && packs_[current_[d]].cursor < pack_max_bytes_) {
        return packs_[current_[d]];
    }

    pack p;

    p.key = model_key_;
    p.seq = next_seq_in(d);
    p.dir = (int) d;

    for (;;) {
        p.path    = pack_path(dirs_[d], model_key_, p.seq, prefix_);
        p.journal = p.path.substr(0, p.path.size() - std::string(".pack").size()) + ".log";

        if (!std::filesystem::exists(p.path)) {
            break;
        }

        p.seq++; // a pack was removed from the index but its file is still there: do not write over it
    }

    p.file   = 0;
    p.cursor = 0;

    // [retire] the slots of packs dropped at their first group leave the list before the new one takes the last
    // one: a device that refuses the bytes opens one pack per attempt, and its slots would stay for the run
    retire_removed_packs();

    packs_.push_back(p);
    current_[d] = (int) packs_.size() - 1;

    LOG_INF("cache pack: new pack %s (device %zu of %zu, %.3f MiB written there this run)\n", p.path.c_str(),
            d + 1, dirs_.size(), appended_[d] / (1024.0 * 1024.0));

    return packs_.back();
}

// [retire] the dropped packs at the end of the list leave it, so a store that drops a pack per refused device does
// not keep one slot per attempt. Only the end: a pack ahead of a live one keeps its slot, and with it every
// entry's pack index, so nothing has to be renumbered. Under mtx_
size_t cache_pack_store::retire_removed_packs() {
    size_t n = 0;

    while (!packs_.empty() && packs_.back().removed) {
        const int last = (int) packs_.size() - 1;

        // an entry still naming the slot keeps it - it would be renumbered underneath its read
        bool used = false;

        for (const auto & [id, e] : index_) {
            if (e.pack == last || std::any_of(e.more.begin(), e.more.end(), [&](const entry::copy & c) {
                    return c.pack == last;
                })) {
                used = true;
                break;
            }
        }

        if (used) {
            break;
        }

        for (auto & c : current_) {
            if (c == last) {
                c = -1;
            }
        }

        packs_.pop_back();
        n++;
    }

    return n;
}

bool cache_pack_store::journal_append(pack & p, const record & rec, std::string & err) {
    std::ofstream f(p.journal, std::ios::binary | std::ios::app);

    if (!f) {
        err = "cannot open " + p.journal + " for append";
        return false;
    }

    if (!f.write(reinterpret_cast<const char *>(&rec), sizeof(rec))) {
        err = "cannot append to " + p.journal;
        return false;
    }

    f.flush();

    if (!f) {
        err = "cannot flush " + p.journal;
        return false;
    }

    return true;
}

bool cache_pack_store::append(const cache_group_key & key, const void * data, size_t n, cache_group_append & out, std::string & err) {
    out = cache_group_append {};

    cache_group_id id;

    id.key = key;

    hash128(data, n, id.hash_hi, id.hash_lo);

    bool deduped = false;

    if (!append_id(id, data, n, deduped, err)) {
        return false;
    }

    out.id            = std::move(id);
    out.deduped       = deduped;
    out.bytes_written = deduped ? 0 : n;

    return true;
}

// [direct] a group's payload goes to the disk with O_DIRECT through an aligned buffer taken from a small process-wide
// pool (allocated once per concurrent writer, then reused), so an eviction never sits in the page cache as dirty
// pages. false with `refused` set: this file or range cannot take a direct write, and the caller writes buffered
namespace {
struct pack_direct_bufs {
    static constexpr size_t CAP = CACHE_DIRECT_BUF_CAP;
    // [direct-keep] the buffers kept for reuse when the writers are done. A writer that takes a 9th allocates one,
    // and the pool gives it back on release, so a pool of eight serves the writers that run at once
    static constexpr size_t KEEP = 8;
    std::mutex              mtx;
    std::condition_variable cv;
    std::vector<uint8_t *>  free;
    bool                    fixed = false; // [mem-static] the buffers made at load are all there is

    pack_direct_bufs() { free.reserve(64); } // giving a buffer back must not allocate

    uint8_t * take() {
        {
            std::unique_lock<std::mutex> lk(mtx);
            // [mem-static] none free is "not now": wait for one, then nullptr, which every caller takes as buffered
            if (fixed) {
                cv.wait_for(lk, std::chrono::seconds(2), [&] { return !free.empty(); });
            }
            if (!free.empty()) {
                uint8_t * b = free.back();
                free.pop_back();
                return b;
            }
            if (fixed) {
                return nullptr;
            }
        }
        void * b = nullptr;
        return ::posix_memalign(&b, cache_pack_store::ALIGN, CAP) == 0 ? (uint8_t *) b : nullptr;
    }

    void give(uint8_t * b) {
        // [direct-keep] the pool holds the peak of concurrent direct writers and no more: a burst of writers that
        // left their buffers back would otherwise pin 8 MiB each for the process life, taken by nobody
        {
            std::unique_lock<std::mutex> lk(mtx);

            if (fixed || free.size() < KEEP) {
                free.push_back(b);
            } else {
                lk.unlock();
                ::free(b);
                return;
            }
        }
        cv.notify_one();
    }
};

pack_direct_bufs & direct_bufs() {
    static pack_direct_bufs * b = new pack_direct_bufs(); // never destroyed: writers may run at exit
    return *b;
}
}

bool cache_direct_buf_make_static(size_t n) {
    auto & d = direct_bufs();
    std::lock_guard<std::mutex> lk(d.mtx);
    if (d.fixed || n == 0 || n > d.free.capacity()) {
        return false;
    }
    while (d.free.size() < n) {
        void * b = nullptr;
        if (::posix_memalign(&b, cache_pack_store::ALIGN, pack_direct_bufs::CAP) != 0) {
            return false;
        }
        std::memset(b, 0, pack_direct_bufs::CAP); // prefault
        d.free.push_back((uint8_t *) b);
    }
    d.fixed = true;
    return true;
}

uint8_t * cache_direct_buf_take() {
    return direct_bufs().take();
}

void cache_direct_buf_give(uint8_t * b) {
    if (b != nullptr) {
        direct_bufs().give(b);
    }
}

static bool pack_write_direct(const std::string & path, const void * data, size_t n, uint64_t offset, uint64_t padded,
                              bool & refused, std::string & why) {
    refused = false;
#if defined(__linux__) && defined(O_DIRECT)
    static const bool off = [] {
        const char * v = std::getenv("LLAMA_SERVER_PACK_DIRECT");
        return v != nullptr && std::atoi(v) == 0;
    }();
    if (off || offset % cache_pack_store::ALIGN != 0 || padded % cache_pack_store::ALIGN != 0 || padded < offset + n) {
        refused = true;
        return false;
    }
    const int fd = ::open(path.c_str(), O_WRONLY | O_DIRECT | O_CLOEXEC);
    if (fd < 0) {
        refused = true;
        return false;
    }
    uint8_t * buf = direct_bufs().take();
    if (buf == nullptr) {
        ::close(fd);
        refused = true;
        return false;
    }
    bool ok = true;
    const uint64_t total = padded - offset;
    for (uint64_t at = 0; at < total && ok;) {
        const size_t len = (size_t) std::min<uint64_t>(pack_direct_bufs::CAP, total - at);
        const size_t have = at < n ? (size_t) std::min<uint64_t>(len, n - at) : 0;
        if (have > 0) {
            std::memcpy(buf, (const uint8_t *) data + at, have);
        }
        if (have < len) {
            std::memset(buf + have, 0, len - have);
        }
        for (size_t done = 0; done < len;) {
            const ssize_t w = ::pwrite(fd, buf + done, len - done, (off_t) (offset + at + done));
            if (w < 0 && errno == EINTR) {
                continue;
            }
            if (w <= 0) {
                if (at == 0 && done == 0 && w < 0 && errno == EINVAL) {
                    refused = true;   // the filesystem takes no direct writes: nothing was written
                }
                why = std::string("direct write failed: ") + std::strerror(errno);
                ok = false;
                break;
            }
            done += (size_t) w;
        }
        at += len;
    }
    direct_bufs().give(buf);
    ::close(fd);
    return ok;
#else
    (void) path; (void) data; (void) n; (void) offset; (void) padded; (void) why;
    refused = true;
    return false;
#endif
}

bool cache_pack_store::write_at(const pack & p, const cache_group_id & id, const void * data, size_t n,
                               uint64_t offset, uint64_t padded, std::string & why) {
    // a write that fails on a pack's first group leaves a pack that holds nothing: a disk that filled created it
    // and then could not write into it. Removed here, so the next attempt opens the same name instead of moving
    // on to a new one and leaving an empty file per attempt behind
    const auto fail = [&](const std::string & reason) {
        if (offset == 0) {
            std::error_code ec;

            std::filesystem::remove(p.path, ec);
            std::filesystem::remove(p.journal, ec);
        }

        why = reason;

        return false;
    };

    {
        // write at the offset the caller reserved, not at the end: a dead tail a crash left before its journal
        // record is exactly the space this reuses, and the padding keeps the next group's range out of this one's
        // punch hole. The file is created in app mode and then reopened in+out because opening for output alone
        // truncates it
        {
            std::ofstream create(p.path, std::ios::binary | std::ios::app);

            if (!create) {
                return fail("cannot create " + p.path);
            }
        }

        bool        refused = false;
        std::string dwhy;

        if (!cache_vfs_remote(p.path) && pack_write_direct(p.path, data, n, offset, padded, refused, dwhy)) {
            goto journal;
        }
        if (!refused) {
            return fail(dwhy + " (" + p.path + ")");
        }

        std::fstream f(p.path, std::ios::binary | std::ios::in | std::ios::out);

        if (!f) {
            return fail("cannot open " + p.path + " for writing");
        }

        if (!f.seekp((std::streampos) offset)) {
            return fail("cannot seek " + p.path + " to " + std::to_string(offset));
        }

        if (!f.write(static_cast<const char *>(data), n)) {
            return fail("cannot write " + p.path);
        }

        if (padded > offset + n) {
            static const char zeros[ALIGN] = {};

            if (!f.write(zeros, padded - (offset + n))) {
                return fail("cannot pad " + p.path);
            }
        }

        f.flush();

        if (!f) {
            return fail("cannot flush " + p.path);
        }
    }

journal:
    return journal_group(p, id, offset, n, why);
}

bool cache_pack_store::journal_group(const pack & p, const cache_group_id & id, uint64_t offset, size_t n, std::string & why) {
    record rec;

    rec.magic      = REC_MAGIC;
    rec.type       = TYPE_APPEND;
    rec.pos_lo     = id.key.pos_lo;
    rec.n_window   = id.key.n_window;
    rec.model_hash = model_hash();
    rec.hash_hi    = id.hash_hi;
    rec.hash_lo    = id.hash_lo;
    rec.offset     = offset;
    rec.size       = n;
    rec.crc        = XXH64(&rec, sizeof(rec) - sizeof(rec.crc), 0);

    if (!journal_append(const_cast<pack &>(p), rec, why)) {
        // the payload is there and nothing points at it. that is dead space, not damage: reclaim() truncates a
        // tail the index does not claim, and the conversation in RAM never learns the write was attempted.
        // Except on a pack's first group, where there is no tail to keep: the pack goes with the attempt
        if (offset == 0) {
            std::error_code ec;

            std::filesystem::remove(p.path, ec);
            std::filesystem::remove(p.journal, ec);
        }

        return false;
    }

    return true;
}

// [stream] the payload as `fill` produces it, through `buf`: O_DIRECT in whole blocks where the file takes it, else
// buffered. The bytes and the zero padding up to `padded` are the ones pack_write_direct lays down
bool cache_pack_store::write_stream_at(const pack & p, const cache_group_id & id, size_t n, uint64_t offset,
                                       uint64_t padded, const stream_fill & fill, uint8_t * buf,
                                       const std::function<bool()> & valid, std::string & why) {
    const size_t CAP = CACHE_DIRECT_BUF_CAP;

    const auto fail = [&](const std::string & reason) {
        if (offset == 0) {
            std::error_code ec;

            std::filesystem::remove(p.path, ec);
            std::filesystem::remove(p.journal, ec);
        }

        why = reason;

        return false;
    };

    {
        std::ofstream create(p.path, std::ios::binary | std::ios::app);

        if (!create) {
            return fail("cannot create " + p.path);
        }
    }

#if defined(_WIN32)
    (void) id; (void) n; (void) fill; (void) buf; (void) CAP; (void) valid;
    return fail("streamed group writes need POSIX I/O");
#else
    bool direct = false;
    int  fd     = -1;
#if defined(__linux__) && defined(O_DIRECT)
    static const bool direct_off = [] {
        const char * v = std::getenv("LLAMA_SERVER_PACK_DIRECT");
        return v != nullptr && std::atoi(v) == 0;
    }();
    if (!direct_off && !cache_vfs_remote(p.path) && offset % ALIGN == 0 && padded % ALIGN == 0) {
        fd     = ::open(p.path.c_str(), O_WRONLY | O_DIRECT | O_CLOEXEC);
        direct = fd >= 0;
    }
#endif
    if (!direct) {
        fd = ::open(p.path.c_str(), O_WRONLY | O_CLOEXEC);
        if (fd < 0) {
            return fail("cannot open " + p.path + " for writing");
        }
    }

    uint64_t at    = 0;      // payload bytes written
    bool     last  = false;  // a short piece was put: nothing may follow it
    std::string err;

    const auto pwrite_all = [&](const uint8_t * src, size_t len, uint64_t pos) {
        for (size_t done = 0; done < len;) {
            const ssize_t w = ::pwrite(fd, src + done, len - done, (off_t) (pos + done));
            if (w < 0 && errno == EINTR) {
                continue;
            }
            if (w < 0 && errno == EINVAL && direct) {
                // the filesystem took the flag at open and refuses it now: the rest goes buffered
                const int fl = fcntl(fd, F_GETFL);
                if (fl < 0 || fcntl(fd, F_SETFL, fl & ~O_DIRECT) != 0) {
                    err = std::string("write failed: ") + std::strerror(errno);
                    return false;
                }
                direct = false;
                continue;
            }
            if (w <= 0) {
                err = std::string("write failed: ") + std::strerror(errno);
                return false;
            }
            done += (size_t) w;
        }
        return true;
    };

    const stream_put put = [&](const uint8_t * src, size_t k) -> bool {
        if (last || k == 0 || k > CAP || at + k > n) {
            err = "a piece out of shape";
            return false;
        }
        if (src != buf) {
            std::memcpy(buf, src, k);
        }
        size_t len = k;
        if (k < CAP || at + k == n) {
            // the payload's end: zeros up to the padded end, as the copy path writes them
            last = true;
            len  = (size_t) std::min<uint64_t>(padded - offset - at, CAP);
            if (len < k) {
                err = "a piece past the padded end";
                return false;
            }
            std::memset(buf + k, 0, len - k);
        }
        if (!pwrite_all(buf, len, offset + at)) {
            return false;
        }
        at += k;
        return true;
    };

    const bool ok = fill(buf, CAP, put) && at == n;
    ::close(fd);

    if (!ok && err.empty()) {
        fail("");
        why = "the source changed under the read";   // the producer stopped; the device took everything it was given
        return false;
    }
    if (!ok) {
        return fail(err + " (" + p.path + ")");
    }
    // test hook: a slow device, a group at a time, as append_groups has it
    if (const char * delay = std::getenv("LLAMA_SERVER_L2_GROUP_DELAY_MS")) {
        std::this_thread::sleep_for(std::chrono::milliseconds(std::atoi(delay)));
    }
    if (valid && !valid()) {
        fail("");
        why = "the source changed under the read";
        return false;   // the bytes are a dead tail: nothing indexes them
    }

    return journal_group(p, id, offset, n, why);
#endif
}

bool cache_pack_store::append_stream(const cache_group_id & id, size_t n, const stream_fill & fill, bool & deduped,
                                     bool & busy, std::string & err, const std::function<bool()> & valid) {
    deduped = false;
    busy    = false;

    if (read_only_) {
        err = "the store at " + dir_ + " is read-only";
        return false;
    }
    if (n == 0 || id.key.n_window != n_window_) {
        err = n == 0 ? "empty group" : "group window does not match the store's";
        return false;
    }

    const cache_group_id key = own(id);
    {
        std::lock_guard<std::mutex> lock(mtx_);
        if (held_(key)) {
            deduped = true;
            return true;
        }
    }

    uint8_t * buf = cache_direct_buf_take();
    if (buf == nullptr) {
        busy = true;
        err  = "no direct-write buffer is free";
        return false;
    }

    pack     at;
    size_t   pack_index = 0;
    uint64_t offset     = 0;
    uint64_t padded     = 0;
    int      dir        = -1;
    {
        std::lock_guard<std::mutex> lock(mtx_);
        if (held_(key)) {
            cache_direct_buf_give(buf);
            deduped = true;
            return true;
        }
        if (least_busy_dir() == dirs_.size()) {
            cache_direct_buf_give(buf);
            err = "every device of the pool refused the bytes";
            return false;
        }
        pack & p   = current_pack();
        at         = p;
        pack_index = (size_t) current_[p.dir];
        offset     = p.cursor;
        padded     = align_up(offset + n);
        dir        = p.dir;

        p.cursor = padded;
        appended_[dir]   += padded - offset;
        since_room_[dir] += padded - offset;
        inflight_[dir]   += padded - offset;
    }

    bool        ok;
    std::string why;
    {
        // as append_groups: nothing punches or truncates the packs while a payload is being written
        std::lock_guard<std::mutex> io(io_mtx_);
        ok = write_stream_at(at, key, n, offset, padded, fill, buf, valid, why);
    }
    cache_direct_buf_give(buf);

    std::lock_guard<std::mutex> lock(mtx_);
    inflight_[dir] -= std::min(inflight_[dir], padded - offset);
    if (!ok && why == "the source changed under the read") {
        err = why;      // the device is fine: only this group's bytes went stale
        if (offset == 0) {
            drop_pack(packs_[pack_index]);
        }
        return false;
    }
    if (!ok) {
        dir_refused(dir, why);
        if (offset == 0) {
            drop_pack(packs_[pack_index]);
        }
        err = why;
        return false;
    }

    entry e;
    e.id     = key;
    e.pack   = (int) pack_index;
    e.offset = offset;
    e.size   = n;
    e.ours   = true;
    index_put(e);

    refusals_[dir] = 0;

    std::error_code ec;
    packs_[pack_index].file = std::filesystem::file_size(packs_[pack_index].path, ec);

    return true;
}

bool cache_pack_store::append_id(const cache_group_id & id, const void * data, size_t n, bool & deduped, std::string & err) {
    deduped = false;

    if (read_only_) {
        err = "the store at " + dir_ + " is read-only";
        return false;
    }

    if (n == 0) {
        err = "empty group";
        return false;
    }

    if (id.key.n_window <= 0) {
        err = "the group key needs a window length";
        return false;
    }

    if (id.key.n_window != n_window_) {
        // one pack holds one window size. a group of another width would be indexed under a key the next server
        // reads back with this store's window, and the rows it restores would be the wrong span of positions
        err = "group window " + std::to_string(id.key.n_window) + " does not match this store's " + std::to_string(n_window_);
        return false;
    }

    std::lock_guard<std::mutex> lock(mtx_);

    // the caller's model_key is not part of the identity it can see: a record's group list carries the window and
    // the hash, and the model is this store's
    const cache_group_id key = own(id);

    if (held_(key)) {
        // the same window with the same bytes: the case the store exists for. The hash is over the whole span
        // blob because the span stream carries no sequence id, so a shared prefix hashes the same whoever held it
        deduped = true;

        return true;
    }

    // the payload and the journal record that points at it land together, on one device. A device that refuses
    // them - full, read-only, gone - is taken out of the pool for the rest of the run and the same bytes go to
    // the next one. Nothing here is mirrored, so a device that fails costs the conversations whose groups it
    // already held; it does not cost the one being written now
    const auto write_into = [&](pack & p, uint64_t & offset, std::string & why) -> bool {
        offset = p.cursor;

        const uint64_t padded = align_up(offset + n);

        if (!write_at(p, key, data, n, offset, padded, why)) {
            return false;
        }

        p.cursor = padded;
        appended_[p.dir] += padded - offset; // the bytes this group took, which is what the placement weighs
        since_room_[p.dir] += padded - offset;
        refusals_[p.dir]  = 0; // it took bytes: the next refusal starts its wait from the beginning

        std::error_code ec;

        p.file = std::filesystem::file_size(p.path, ec); // what the file claims, for the dead-tail pass of reclaim()

        return true;
    };

    for (size_t attempt = 0; attempt < dirs_.size(); ++attempt) {
        if (least_busy_dir() == dirs_.size()) {
            if (err.empty()) {
                err = "every device of the pool refused the bytes";
            }

            return false;
        }

        pack & p = current_pack();

        uint64_t    offset = 0;
        std::string why;

        if (!write_into(p, offset, why)) {
            dir_refused(p.dir, why);
            err = why;

            if (offset == 0) {
                // its first group did not land: write_at removed the file, and the slot goes with it
                drop_pack(p);
            }

            continue;
        }

        entry e;

        e.id     = key;
        e.pack   = current_[p.dir];
        e.offset = offset;
        e.size   = n;
        e.ours   = true; // this run wrote it, so the placement figure holds its bytes

        index_put(e);

        deduped = false;

        return true;
    }

    return false;
}

size_t cache_pack_store::append_groups(const std::vector<group_write> & groups, std::vector<char> & deduped,
                                       std::vector<char> & written, std::string & err) {
    deduped.assign(groups.size(), 0);
    written.assign(groups.size(), 0);

    if (read_only_) {
        err = "the store at " + dir_ + " is read-only";
        return 0;
    }

    if (groups.empty()) {
        return 0;
    }

    for (const auto & g : groups) {
        if (g.n == 0) {
            err = "empty group";
            return 0;
        }

        if (g.id.key.n_window <= 0) {
            err = "the group key needs a window length";
            return 0;
        }

        if (g.id.key.n_window != n_window_) {
            err = "group window " + std::to_string(g.id.key.n_window) + " does not match this store's "
                    + std::to_string(n_window_);
            return 0;
        }
    }

    // one slot is one group's place in one pack: its offset and everything needed to write it, so the writer
    // threads touch neither the index nor the placement and need no lock between them
    struct slot {
        size_t   i;          // index into groups
        size_t   pack_index; // index into packs_, for the file size afterwards
        pack     at;         // a copy: a path and a journal, taken under the lock so the threads never look at packs_
        uint64_t offset;
        uint64_t padded;
        int      dir;
    };

    std::vector<size_t> todo; // the groups still looking for a device

    for (size_t i = 0; i < groups.size(); ++i) {
        todo.push_back(i);
    }

    std::vector<char> took(dirs_.size(), 0); // which devices actually took bytes, once each
    size_t n_devices = 0;

    while (!todo.empty()) {
        std::vector<slot> slots;
        std::vector<size_t> left_behind;

        {
            std::lock_guard<std::mutex> lock(mtx_);

            for (const size_t i : todo) {
                const cache_group_id key = own(groups[i].id);

                if (held_(key)) {
                    deduped[i] = 1;
                    written[i] = 1;
                    continue;
                }

                if (least_busy_dir() == dirs_.size()) {
                    // nothing to place onto: this group waits for a device that is not coming back
                    left_behind.push_back(i);
                    continue;
                }

                // place it now and write it later. The pack's cursor and the device's byte count move here,
                // under the lock, because placement is one writer's state; the payload is written without it
                pack & p = current_pack();

                slot s;

                s.i          = i;
                s.pack_index = (size_t) current_[p.dir];
                s.at         = p;
                s.offset     = p.cursor;
                s.padded     = align_up(s.offset + groups[i].n);
                s.dir        = p.dir;

                p.cursor = s.padded;
                appended_[p.dir] += s.padded - s.offset; // the bytes this group took, which is what the placement weighs
                since_room_[p.dir] += s.padded - s.offset;
                inflight_[p.dir]   += s.padded - s.offset;

                slots.push_back(s);
            }
        }

        todo = left_behind;

        if (slots.empty()) {
            break;
        }

        // the slots of one device in the order they were placed: one thread per device writes them in that
        // order, and the devices run at once
        std::vector<std::vector<size_t>> by_device(dirs_.size());

        for (size_t s = 0; s < slots.size(); ++s) {
            by_device[slots[s].dir].push_back(s);
        }

        std::vector<std::string> refusals(dirs_.size());
        std::vector<size_t>      n_done(dirs_.size(), 0);

        {
            // the writes happen without the index lock, and nothing else may punch or truncate these files while
            // they do: this lock is held for the batch, and reclaim() only ever tries it - a request thread that
            // reaches a punch while a pass is being written defers the punch to its next pass rather than wait
            std::lock_guard<std::mutex> io(io_mtx_);

            std::vector<std::thread> threads;

            for (size_t d = 0; d < dirs_.size(); ++d) {
                if (by_device[d].empty()) {
                    continue;
                }

                threads.emplace_back([&, d] {
                    for (const size_t s : by_device[d]) {
                        // test hook: a slow device, a group at a time - the pair of LLAMA_SERVER_L2_WRITE_DELAY_MS,
                        // which slows a whole job after the fact and cannot show a punch waiting on a write
                        if (const char * delay = std::getenv("LLAMA_SERVER_L2_GROUP_DELAY_MS")) {
                            std::this_thread::sleep_for(std::chrono::milliseconds(std::atoi(delay)));
                        }

                        if (!write_at(slots[s].at, own(groups[slots[s].i].id), groups[slots[s].i].data,
                                      groups[slots[s].i].n, slots[s].offset, slots[s].padded, refusals[d])) {
                            return;
                        }

                        n_done[d]++;
                    }
                });
            }

            for (auto & t : threads) {
                t.join();
            }
        }

        {
            std::lock_guard<std::mutex> lock(mtx_);

            for (size_t d = 0; d < dirs_.size(); ++d) {
                if (by_device[d].empty()) {
                    continue;
                }

                // indexed below, or handed back to placement: either way no longer in flight
                for (const size_t s : by_device[d]) {
                    inflight_[d] -= std::min(inflight_[d], slots[s].padded - slots[s].offset);
                }

                if (n_done[d] > 0 && !took[d]) {
                    took[d] = 1;
                    n_devices++;
                }

                if (n_done[d] == by_device[d].size()) {
                    refusals_[d] = 0; // it took its whole share: the next refusal starts its wait from the beginning
                }

                for (size_t k = 0; k < n_done[d]; ++k) {
                    const slot & s = slots[by_device[d][k]];

                    entry e;

                    e.id     = own(groups[s.i].id);
                    e.pack   = (int) s.pack_index;
                    e.offset = s.offset;
                    e.size   = groups[s.i].n;
                    e.ours   = true; // this run wrote it, so the placement figure holds its bytes

                    index_put(e);

                    written[s.i] = 1;
                }

                // one stat per pack of this device, for the dead-tail pass of reclaim()
                for (size_t k = 0; k < n_done[d]; ++k) {
                    const slot & s = slots[by_device[d][k]];

                    std::error_code ec;

                    packs_[s.pack_index].file = std::filesystem::file_size(packs_[s.pack_index].path, ec);
                }

                if (n_done[d] < by_device[d].size()) {
                    // the device stopped taking bytes partway through its share: it is out of the pool, and the
                    // groups it did not write go to the devices that are left
                    dir_refused((int) d, refusals[d]);

                    for (size_t k = n_done[d]; k < by_device[d].size(); ++k) {
                        const slot & s = slots[by_device[d][k]];

                        // a pack whose first group did not land holds nothing - write_at removed its file - but
                        // the slot stayed, with its cursor and its share of this run's figure. A batch can open
                        // more than one of those, on one device or several: every one goes, so a disk that is
                        // full leaves no pack name per attempt behind
                        if (s.offset == 0) {
                            drop_pack(packs_[s.pack_index]);
                        }

                        todo.push_back(s.i);
                    }
                }
            }
        }
    }

    for (size_t i = 0; i < groups.size(); ++i) {
        if (!written[i] && err.empty()) {
            err = "no device of the pool would take the group";
        }
    }

    return n_devices;
}

bool cache_pack_store::exists(const cache_group_id & id) const {
    std::lock_guard<std::mutex> lock(mtx_);

    return held_(own(id));
}

bool cache_pack_store::readable(const cache_group_id & id) const {
    if (id.hash_hi == 0 && id.hash_lo == 0) {
        return true;
    }
    located_group l;
    if (prefer_ != nullptr && prefer_->locate_one(id, l)) {
        return true;
    }
    return exists(id);
}

bool cache_pack_store::exists_or_pinned(const cache_group_id & id) const {
    std::lock_guard<std::mutex> lock(mtx_);

    const cache_group_id key = own(id);

    return held_(key) || pinned_.count(key) != 0;
}

// [ckpt-tier] a tier copy is a group in its own right, not a placeholder for a write still in flight: marked here,
// its bytes come back to the disk budget the moment the checkpoint that pinned it lets go, instead of sitting at
// zero references, lived clear, reclaimable by nothing, until a restart
void cache_pack_store::mark_lived(const std::vector<cache_group_id> & ids) {
    if (ids.empty()) {
        return;
    }

    std::lock_guard<std::mutex> lock(mtx_);

    for (const auto & id : ids) {
        const auto it = index_.find(own(id));

        if (it != index_.end() && it->second.refs == 0) {
            it->second.lived = true;
        }
    }
}

bool cache_pack_store::exists_and_pin(const cache_group_id & id) {
    std::lock_guard<std::mutex> lock(mtx_);

    const auto key = own(id);

    if (!held_(key)) {
        return false;
    }

    pinned_[key]++;

    return true;
}

bool cache_pack_store::read(const cache_group_id & id, std::vector<uint8_t> & out, bool verify, std::string & err) {
    std::lock_guard<std::mutex> lock(mtx_);

    const auto it = index_.find(own(id));

    if (it == index_.end()) {
        err = "no group for " + own(id).key.to_string();
        return false;
    }

    if (it->second.pack < 0 || (size_t) it->second.pack >= packs_.size()) {
        err = "group points at a pack that is not open";
        return false;
    }

    const pack & p = packs_[it->second.pack];

    out.assign(it->second.size, 0);

    if (!cache_vfs_pread(p.path, it->second.offset, out.size(), out.data(), err)) {
        err = "cannot read " + std::to_string(out.size()) + " bytes at " + std::to_string(it->second.offset) + " of " + p.path;
        return false;
    }

    if (verify) {
        uint64_t hi = 0;
        uint64_t lo = 0;

        hash128(out.data(), out.size(), hi, lo);

        if (hi != id.hash_hi || lo != id.hash_lo) {
            out.clear();

            err = "group " + id.key.to_string() + " does not hash to what the journal says - it is not this conversation's rows";
            return false;
        }
    }

    // the group is copied out and every layer above works from the copy: the pack's own pages are dead weight.
    // The write side is left alone on purpose: dropping a range the writer just filled was measured to break the
    // pack's space accounting, and those pages are the kernel's to reclaim anyway
    l2_drop_page_cache(p.path, it->second.offset, out.size());

    return true;
}

bool cache_pack_store::locate_one(const cache_group_id & id, located_group & out) const {
    std::lock_guard<std::mutex> lock(mtx_);

    const cache_group_id key = own(id);
    const auto           it  = index_.find(key);

    if (it == index_.end() || it->second.pack < 0 || (size_t) it->second.pack >= packs_.size()) {
        return false;
    }

    const pack & p = packs_[it->second.pack];
    out = located_group{ 0, p.dir, p.path, it->second.offset, (size_t) it->second.size, key, {} };

    return true;
}

// [read-rate] the device directory a located dir index names. A peer store's preferred local copy is numbered
// past its own directories and is named by the directory of the store it prefers
std::string cache_pack_store::dir_path(int dir) const {
    if (dir < 0) {
        return {};
    }
    if ((size_t) dir < dirs_.size()) {
        return dirs_[dir];
    }
    if (prefer_ != nullptr) {
        const int ld = dir - (int) dirs_.size();
        if (ld >= 0 && (size_t) ld < prefer_->dirs_.size()) {
            return prefer_->dirs_[ld];
        }
    }
    return {};
}

bool cache_pack_store::bytes_by_device(const std::vector<cache_group_id> & ids, std::map<std::string, size_t> & out,
                                       const std::string & owner) const {
    out.clear();

    if (ids.empty()) {
        return true;
    }

    std::vector<located_group> loc;
    std::string                err;

    if (!locate(ids, loc, err, owner)) {
        return false;
    }

    for (const auto & l : loc) {
        const std::string d = dir_path(l.dir);

        if (d.empty()) {
            return false;
        }
        out[d] += (size_t) cache_pack_store::align_up(l.size);
    }

    return true;
}

bool cache_pack_store::locate(const std::vector<cache_group_id> & ids, std::vector<located_group> & out,
                             std::string & err, const std::string & owner) const {
    out.clear();
    out.reserve(ids.size());

    std::lock_guard<std::mutex> lock(mtx_);

    for (size_t i = 0; i < ids.size(); ++i) {
        const cache_group_id key = own(ids[i]);

        if (key.hash_hi == 0 && key.hash_lo == 0) {
            continue; // a window that held no rows: nothing to fetch, nothing to install
        }

        // [shard] a group this box already holds is read from its own disk, not over the network
        if (prefer_ != nullptr) {
            located_group l;
            if (prefer_->locate_one(key, l)) {
                l.i = i;
                l.dir = (int) dirs_.size() + l.dir;
                // [copies] the peers' copies of the same bytes stand behind the local one: a local copy punched
                // after it was located reads as zeros (lu2 23:36:38), and the peer's copy is the same group
                const auto itp = index_.find(key);
                if (itp != index_.end()) {
                    const auto add = [&](int pk, uint64_t off, uint64_t sz) {
                        if (pk >= 0 && (size_t) pk < packs_.size()) {
                            l.alts.push_back(located_group::copy_at{ packs_[pk].dir, packs_[pk].path, off, (size_t) sz });
                        }
                    };
                    add(itp->second.pack, itp->second.offset, itp->second.size);
                    for (const auto & c : itp->second.more) {
                        add(c.pack, c.offset, c.size);
                    }
                }
                out.push_back(l);
                n_preferred_++;
                continue;
            }
        }

        const auto it = index_.find(key);

        if (it == index_.end()) {
            err = "no group for " + key.key.to_string();
            return false;
        }

        if (it->second.pack < 0 || (size_t) it->second.pack >= packs_.size()) {
            err = "group points at a pack that is not open";
            return false;
        }

        // [copies] every copy the index knows, the record's owner's first
        struct cand {
            int      pack;
            uint64_t offset;
            uint64_t size;
        };
        std::vector<cand> all;
        all.push_back(cand{ it->second.pack, it->second.offset, it->second.size });
        for (const auto & c : it->second.more) {
            if (c.pack >= 0 && (size_t) c.pack < packs_.size()) {
                all.push_back(cand{ c.pack, c.offset, c.size });
            }
        }
        if (!owner.empty() && all.size() > 1) {
            const std::string pre = owner.back() == '/' ? owner : owner + "/";
            std::stable_partition(all.begin(), all.end(), [&](const cand & c) {
                return packs_[c.pack].path.rfind(pre, 0) == 0;
            });
        }

        const pack & p = packs_[all[0].pack];

        located_group l{ i, p.dir, p.path, all[0].offset, (size_t) all[0].size, key, {} };
        for (size_t k = 1; k < all.size(); ++k) {
            const pack & q = packs_[all[k].pack];
            l.alts.push_back(located_group::copy_at{ q.dir, q.path, all[k].offset, (size_t) all[k].size });
        }
        out.push_back(std::move(l));
    }

    return true;
}

std::string cache_pack_store::holes_path(const std::string & pack_path) {
    const std::string suf = ".pack";
    if (pack_path.size() > suf.size() && pack_path.compare(pack_path.size() - suf.size(), suf.size(), suf) == 0) {
        return pack_path.substr(0, pack_path.size() - suf.size()) + ".holes";
    }
    return pack_path + ".holes";
}

void cache_pack_store::add_copy_locked(entry & have, const entry & e) {
    const auto same = [&](int pk, uint64_t off) { return pk == e.pack && off == e.offset; };

    if (same(have.pack, have.offset)) {
        return;
    }
    for (const auto & c : have.more) {
        if (same(c.pack, c.offset)) {
            return;
        }
    }

    // the newest first, as before; the one it replaces is kept behind it
    have.more.insert(have.more.begin(), entry::copy{ have.pack, have.offset, have.size });
    if (have.more.size() > 3) {
        have.more.pop_back();
    }
    have.pack   = e.pack;
    have.offset = e.offset;
    have.size   = e.size;
    have.alias  = e.alias;
}

bool cache_pack_store::drop_copy_locked(std::map<cache_group_id, entry>::iterator it, int pi, uint64_t offset) {
    entry & e = it->second;

    if (e.pack == pi && e.offset == offset) {
        if (e.more.empty()) {
            return false;
        }
        e.pack   = e.more.front().pack;
        e.offset = e.more.front().offset;
        e.size   = e.more.front().size;
        e.more.erase(e.more.begin());
        return true;
    }

    e.more.erase(std::remove_if(e.more.begin(), e.more.end(), [&](const entry::copy & c) {
        return c.pack == pi && c.offset == offset;
    }), e.more.end());

    return true;
}

bool cache_pack_store::drop_copy(const cache_group_id & id, const std::string & path, uint64_t offset) {
    std::lock_guard<std::mutex> lock(mtx_);

    const auto it = index_.find(own(id));
    if (it == index_.end()) {
        dead_locs_.insert({ path, offset });
        return false;
    }

    int pi = -1;
    for (size_t k = 0; k < packs_.size(); ++k) {
        if (packs_[k].path == path) {
            pi = (int) k;
            break;
        }
    }
    if (pi < 0) {
        // the local copy a peer store prefers: its bytes are gone too (punched under a located read)
        if (prefer_ != nullptr && prefer_ != this) {
            prefer_->drop_local(id, path, offset);
        }
        return true;
    }

    dead_locs_.insert({ path, offset });

    if (!drop_copy_locked(it, pi, offset)) {
        index_.erase(it);
        drops_++;
        return false;
    }

    return true;
}

void cache_pack_store::drop_local(const cache_group_id & id, const std::string & path, uint64_t offset) {
    std::lock_guard<std::mutex> lock(mtx_);

    const auto it = index_.find(own(id));
    if (it == index_.end() || it->second.pack < 0 || (size_t) it->second.pack >= packs_.size()) {
        return;
    }
    if (packs_[it->second.pack].path == path && it->second.offset == offset) {
        // a group whose bytes read back as something else: reading it again gives the same zeros, so it leaves the
        // index and the next restore cuts or reads another copy
        LOG_WRN("cache pack: group %s at %s:%llu failed its read: it leaves the index\n",
                it->first.key.to_string().c_str(), path.c_str(), (unsigned long long) offset);
        index_.erase(it);
        drops_++;
    }
}

size_t cache_pack_store::n_copies(const cache_group_id & id) const {
    std::lock_guard<std::mutex> lock(mtx_);

    const auto it = index_.find(own(id));
    return it == index_.end() ? 0 : 1 + it->second.more.size();
}

size_t cache_pack_store::apply_holes(pack & p, int pack_index) {
    const auto fp = cache_vfs_istream(holes_path(p.path));
    if (!fp || !*fp) {
        return 0;
    }
    std::istream & f = *fp;

    if (p.holes_pos > 0) {
        f.seekg((std::streampos) p.holes_pos);
        if (!f) {
            return 0;
        }
    }

    size_t n = 0;
    record rec;

    while (f.read(reinterpret_cast<char *>(&rec), sizeof(rec))) {
        const uint64_t crc = XXH64(&rec, sizeof(rec) - sizeof(rec.crc), 0);

        if (rec.magic != REC_MAGIC || rec.type != TYPE_HOLE || rec.crc != crc ||
                rec.model_hash != XXH64(p.key.data(), p.key.size(), 0)) {
            break;   // a torn tail is the writer mid-append: the next look reads it whole
        }
        p.holes_pos += sizeof(rec);

        cache_group_id id;
        id.key     = cache_group_key { model_key_, rec.pos_lo, rec.n_window };
        id.hash_hi = rec.hash_hi;
        id.hash_lo = rec.hash_lo;

        const auto it = index_.find(id);
        if (it == index_.end()) {
            continue;
        }
        if (!drop_copy_locked(it, pack_index, rec.offset)) {
            index_.erase(it);
            drops_++;
        }
        n++;
    }

    if (n > 0) {
        LOG_INF("cache pack: %s: %zu punched group(s) from its .holes left the index\n", p.path.c_str(), n);
    }

    return n;
}

void cache_pack_store::note_holes(const pack & p,
        const std::vector<std::pair<cache_group_id, std::pair<uint64_t, uint64_t>>> & punched) {
    if (punched.empty() || cache_vfs_remote(p.path)) {
        return;
    }

    std::vector<record> recs;
    recs.reserve(punched.size());
    for (const auto & [id, at] : punched) {
        record rec{};
        rec.magic      = REC_MAGIC;
        rec.type       = TYPE_HOLE;
        rec.pos_lo     = id.key.pos_lo;
        rec.n_window   = id.key.n_window;
        rec.model_hash = XXH64(p.key.data(), p.key.size(), 0);
        rec.hash_hi    = id.hash_hi;
        rec.hash_lo    = id.hash_lo;
        rec.offset     = at.first;
        rec.size       = at.second;
        rec.crc        = XXH64(&rec, sizeof(rec) - sizeof(rec.crc), 0);
        recs.push_back(rec);
    }

    const std::string path = holes_path(p.path);
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
    if (fd < 0) {
        LOG_WRN("cache pack: cannot open %s to record %zu punch(es)\n", path.c_str(), recs.size());
        return;
    }
    const size_t want = recs.size() * sizeof(record);
    const ssize_t got = ::write(fd, recs.data(), want);
    if (got != (ssize_t) want) {
        LOG_WRN("cache pack: %s: wrote %zd of %zu bytes of punch records\n", path.c_str(), got, want);
    }
    ::close(fd);
}

bool cache_pack_store::piece_reader::open(const cache_pack_store & store, const cache_group_id & id, std::string & err) {
    close();

    const cache_group_id key = store.own(id);

    if (key.hash_hi == 0 && key.hash_lo == 0) {
        err = "a window that held no rows names no group to read";
        return false;
    }

    located_group l;
    int           base = 0;
    bool          found = false;

    // [shard] the same preference locate() takes: a group this box already holds is read from its own disk
    if (store.prefer_ != nullptr && store.prefer_->locate_one(key, l)) {
        base  = (int) store.dirs_.size();
        found = true;
    } else if (store.locate_one(key, l)) {
        found = true;
    }

    if (!found) {
        err = "no group for " + key.key.to_string();
        return false;
    }

    path_   = l.path;
    dir_    = base + l.dir;
    offset_ = l.offset;
    size_   = l.size;
    done_   = 0;

    remote_ = cache_vfs_remote(path_);
    fd_     = remote_ ? -1 : l2_open_pack(path_, direct_);

    if (fd_ < 0 && !remote_) {
        err = "cannot open " + path_;
        return false;
    }

    return true;
}

size_t cache_pack_store::piece_reader::read(uint8_t * dst, size_t cap, size_t n, std::string & err) {
    if (done_ >= size_) {
        return 0;
    }

    const size_t want = std::min(n, size_ - done_);

    if (want == 0) {
        return 0;
    }

    if (!l2_read_group_into(fd_, direct_, path_, offset_ + done_, want, l2_group_dst{ dst, cap }, err)) {
        return 0;
    }

    done_ += want;

    return want;
}

void cache_pack_store::piece_reader::close() {
    if (fd_ >= 0) {
        l2_close_pack(fd_);
        fd_ = -1;
    }

    done_ = size_;
}

size_t cache_pack_store::read_many(const std::vector<cache_group_id> & ids, std::vector<cache_group_bytes> & out,
                                   std::string & err) {
    out.clear();
    out.resize(ids.size());

    return read_many_impl(ids, &out, nullptr, err);
}

size_t cache_pack_store::read_many_into(const std::vector<cache_group_id> & ids, std::vector<cache_group_dst> & dsts,
                                        std::string & err) {
    if (dsts.size() != ids.size()) {
        err = "a destination was given for " + std::to_string(dsts.size()) + " of " + std::to_string(ids.size())
            + " groups";

        return 0;
    }

    return read_many_impl(ids, nullptr, &dsts, err);
}

size_t cache_pack_store::read_many_impl(const std::vector<cache_group_id> & ids,
                                        std::vector<cache_group_bytes> * owned, std::vector<cache_group_dst> * ext,
                                        std::string & err) {
    // where each group lives, resolved under the lock and read without it: the index does not move during a
    // restore, and the writer only appends to the pack being written
    std::vector<located_group> located;

    if (!locate(ids, located, err)) {
        return 0;
    }

    // then what is the caller's to say: an id it does not want read, and a destination with no room for the group
    std::vector<located_group> want;
    want.reserve(located.size());

    for (const auto & l : located) {
        if (ext != nullptr && (*ext)[l.i].ptr == nullptr) {
            continue; // the caller has nowhere for these bytes and does not want them read
        }

        if (ext != nullptr && (l.size != (*ext)[l.i].n || l.size > (*ext)[l.i].cap)) {
            // the caller took the length off the record's header, so a group that does not match it is not the
            // state the record means - and writing one over a buffer sized for something else is worse
            err = "the group " + l.id.key.to_string() + " holds " + std::to_string(l.size)
                + " bytes and the destination was sized for " + std::to_string((*ext)[l.i].n);
            return 0;
        }

        want.push_back(l);
    }

    // one job per pack file: a device holds several packs, and one file is read at a time by each of the threads
    // that share it, in its own stretch. A restore whose groups sit on two devices reads both at once, and a
    // conversation spread over twenty packs does not need twenty threads
    struct job {
        std::string         path;
        int                 dir;
        std::vector<size_t> at; // indices into want, in the order the groups were appended
    };

    std::vector<job>             jobs;
    std::map<std::string, size_t> job_of;

    for (size_t w = 0; w < want.size(); ++w) {
        const auto it = job_of.find(want[w].path);

        if (it == job_of.end()) {
            job_of.emplace(want[w].path, jobs.size());
            jobs.push_back(job{want[w].path, want[w].dir, {w}});
        } else {
            jobs[it->second].at.push_back(w);
        }
    }

    // how many reads one pack file has in flight. A direct read has no readahead behind it, so one group at a time
    // leaves the device idle between them: one reader per file measured 2.2 GB/s in production. Four is where the
    // two-drive harness stops improving (2884 MiB: depth 1 8.39, 2 11.41, 4 11.31, 8 10.67 GB/s) and it keeps
    // eight reads in flight on a device holding two packs
    size_t depth = 4;

    if (const char * env = std::getenv("LLAMA_SERVER_L2_READ_DEPTH")) {
        depth = (size_t) std::max(1, std::atoi(env));
    }

    depth = std::min<size_t>(depth, 64);

    // a device serves a handful of streams at once, not a hundred: a restore over twenty packs gets one thread
    // each and a restore over two gets the whole depth on both
    const size_t per_job = std::max<size_t>(1, std::min<size_t>(depth, 32 / std::max<size_t>(1, jobs.size())));

    std::vector<std::string> errs(jobs.size() * per_job);
    std::vector<std::thread> threads;

    threads.reserve(jobs.size() * per_job);

    for (size_t j = 0; j < jobs.size(); ++j) {
        for (size_t t = 0; t < per_job; ++t) {
            const size_t slot = j * per_job + t;

            threads.emplace_back([&, j, t, slot] {
                const job & jb = jobs[j];

                bool       direct = false;
                const bool remote = cache_vfs_remote(jb.path);
                const int  fd     = remote ? -1 : l2_open_pack(jb.path, direct);

                if (fd < 0 && !remote) {
                    errs[slot] = "cannot open " + jb.path;
                    return;
                }

                for (size_t k = t; k < jb.at.size(); k += per_job) {
                    const located_group & l = want[jb.at[k]];

                    // a buffer of the store's is reserved for the padded read; a caller's destination is used as
                    // it was given, and takes the bounce if it cannot hold the padding
                    l2_group_dst d;

                    if (owned != nullptr) {
                        bool not_now = false;
                        if (!(*owned)[l.i].reserve((size_t) cache_pack_store::align_up(l.size), buf_pool_, &not_now)) {
                            // [l2-ring] at the readers' cap this one-call read stops: the caller rolls back and
                            // prefills (or, for a draft, goes without), nothing is allocated past the cap
                            errs[slot] = not_now ? "the L2 read buffers are at their cap (LLAMA_SERVER_L2_BUF_OUT_MIB)"
                                                 : "cannot allocate " + std::to_string(cache_pack_store::align_up(l.size))
                                                   + " bytes for a group of " + l.path;
                            break;
                        }

                        d.ptr = (*owned)[l.i].data();
                        d.cap = (*owned)[l.i].capacity();
                    } else {
                        d.ptr = (*ext)[l.i].ptr;
                        d.cap = (*ext)[l.i].cap;
                    }

                    std::string why;

                    if (!l2_read_group_into(fd, direct, l.path, l.offset, (size_t) l.size, d, why)) {
                        if (owned != nullptr) {
                            (*owned)[l.i].release();
                        }

                        errs[slot] = why;
                        break;
                    }

                    if (owned != nullptr) {
                        (*owned)[l.i].commit((size_t) l.size);
                    }

                    uint64_t hi = 0;
                    uint64_t lo = 0;

                    hash128(d.ptr, l.size, hi, lo);

                    if (hi != l.id.hash_hi || lo != l.id.hash_lo) {
                        errs[slot] = "group " + l.id.key.to_string()
                                + " does not hash to what the journal says - it is not this conversation's rows";

                        if (owned != nullptr) {
                            (*owned)[l.i].release();
                        }

                        break;
                    }
                }

                if (fd >= 0) {
                    l2_close_pack(fd);
                }
            });
        }
    }

    for (auto & t : threads) {
        t.join();
    }

    for (const auto & e : errs) {
        if (!e.empty()) {
            err = e;

            if (owned != nullptr) {
                for (auto & b : *owned) {
                    b.release();
                }
            }

            return 0;
        }
    }

    // how many of the pool's devices this read spanned: the number the caller puts in its log line, and the
    // whole reason for the pool. Two packs in one directory is one device, not two
    std::vector<int> dirs;

    for (const auto & jb : jobs) {
        if (std::find(dirs.begin(), dirs.end(), jb.dir) == dirs.end()) {
            dirs.push_back(jb.dir);
        }
    }

    return dirs.size();
}

//
// the streaming read: read_many()'s per-pack threads, filling a ring of slots instead of one buffer per group, so
// the caller can install a group while the ones after it are still coming off the disk. The slot a group takes is
// its position in the order the ids were given modulo the ring, and a worker waits while that slot is still held by
// the group the caller has not installed yet: the read can never run further ahead than the ring is deep
//
cache_pack_store::stream::~stream() {
    cancel();
}

void cache_pack_store::stream::finish() {
    {
        std::lock_guard<std::mutex> lk(mtx_);
        stop_ = true;
        if (registered_) {
            if (cache_buf_pool * p = pool_.load()) {
                p->remove_reader();
            }
            registered_ = false;
        }
    }
    cv_.notify_all();

    for (auto & t : threads_) {
        if (t.joinable()) {
            t.join();
        }
    }

    threads_.clear();
}

void cache_pack_store::stream::cancel() {
    finish();

    slots_.clear();
    held_    = false;
    started_ = false;
}

void cache_pack_store::stream::release_held() {
    if (!held_) {
        return;
    }

    // a run whose groups the caller has not all taken keeps its buffer: the next group is inside it
    if (turn_ < want_.size() && run_of_[turn_] == held_run_) {
        return;
    }

    held_ = false;

    // the slot keeps its buffer only for a next run of the same size class, and only while the ring's bytes hold
    // it: a small run never sits in a large buffer, and a run read alone past the ring is not kept
    slot &       sl       = slots_[held_slot_];
    const size_t next_run = delivered_runs_ + slots_.size();

    {
        std::lock_guard<std::mutex> lk(mtx_);
        // a fixed pool (the reserve) has one buffer: the next run takes it, so keeping it is a not-now every run
        const size_t limit = std::min(ring_bytes_, pool_.load()->fair_bytes());
        const bool keep = pool_.load()->max_idle_bytes() > 0 && !pool_.load()->fixed() && next_run < runs_.size() &&
                          buf_fits(sl.bytes, need_run_[next_run]) && held_bytes_ <= limit;
        if (!keep) {
            sl.buf.release();
            held_bytes_ -= std::min(held_bytes_, sl.bytes);
            sl.bytes = 0;
        }
        sl.state = 0;
        delivered_runs_++; // the slot is free now, which is what lets the run `ring` places ahead be read
    }
    cv_.notify_all();
}

void cache_pack_store::stream::drop_bufs() {
    for (auto & sl : slots_) {
        sl.buf.release();
        sl.bytes = 0;
        sl.state = 0;
    }
    held_       = false;
    held_bytes_ = 0;
}

bool cache_pack_store::stream::buf_fits(size_t cap, size_t need) const {
    return cap >= need && (pool_.load()->fixed() || cap - need <= need / 8);
}

size_t cache_pack_store::stream::drop_kept_locked(size_t except) {
    size_t freed = 0;

    for (size_t k = 0; k < slots_.size(); ++k) {
        slot & sl = slots_[k];

        if (k == except || sl.state != 0 || sl.bytes == 0) {
            continue;
        }

        sl.buf.release();
        freed += sl.bytes;
        held_bytes_ -= std::min(held_bytes_, sl.bytes);
        sl.bytes = 0;
    }

    return freed;
}

bool cache_pack_store::stream::begin(cache_pack_store & store, const std::vector<cache_group_id> & ids, size_t ring,
                                     cache_buf_pool * pool, bool no_wait, size_t ring_bytes,
                                     const std::string & owner) {
    cancel();

    want_.clear();
    need_.clear();
    runs_.clear();
    run_of_.clear();
    need_run_.clear();
    jobs_.clear();
    read_bytes_.clear();
    err_.clear();
    too_big_       = false;
    turn_          = 0;
    delivered_runs_ = 0;
    admitted_      = 0;
    held_bytes_    = 0;
    max_group_     = 0;
    ring_bytes_    = ring_bytes > 0 ? ring_bytes : cache_buf_pool::ring_bytes();
    failed_    = false;
    fail_turn_ = SIZE_MAX;
    stop_      = false;
    disk_us_   = 0;
    verify_us_ = 0;
    began_us_  = cache_pack_store::now_us();
    done_us_   = 0;

    pool_    = pool != nullptr ? pool : store.buf_pool();
    no_wait_ = no_wait;

    store_ = &store;

    if (!store.locate(ids, want_, err_, owner)) {
        failed_ = true;
        return false;
    }

    if (want_.empty()) {
        return false; // every window this record names held no rows
    }

    need_.reserve(want_.size());
    for (const auto & l : want_) {
        need_.push_back((size_t) cache_pack_store::align_up(l.size));
        max_group_ = std::max(max_group_, need_.back());
    }

    // a fixed pool (the reserve) can never serve a group larger than one of its buffers: refuse before any
    // worker starts
    if (pool_.load()->fixed() && max_group_ > pool_.load()->max_buf_bytes()) {
        too_big_ = true;
        err_     = "a group of " + std::to_string(max_group_ >> 20) + " MiB is larger than the reserve";
        return false;
    }

    // [read-size] groups that sit next to each other in one pack are one read: a restore of a record whose groups
    // are small otherwise asks the device for each of them on its own. The run never grows past the coalescing
    // cap, the largest buffer the pool can serve, or the ring's bytes - a single group larger than the ring is
    // still read alone, as it always was
    size_t coalesce = std::min<size_t>(l2_read_coalesce_max(), pool_.load()->max_buf_bytes());

    if (ring_bytes_ > 0) {
        coalesce = std::min(coalesce, ring_bytes_);
    }
    if (!pool_.load()->fixed() && pool_.load()->max_out_bytes() > 0) {
        // a heap buffer is size_class(need): cap the run at the largest class the readers' cap still serves
        const size_t cap = pool_.load()->max_out_bytes();
        size_t       lo  = 0;
        size_t       hi  = std::min(coalesce, cap) / cache_pack_store::ALIGN * cache_pack_store::ALIGN;

        while (lo < hi) {
            const size_t mid = (lo + hi + 1) / 2 / cache_pack_store::ALIGN * cache_pack_store::ALIGN;

            if (mid == lo) {
                break;
            }
            if (cache_buf_pool::size_class(mid) <= cap) {
                lo = mid;
            } else {
                hi = mid - cache_pack_store::ALIGN;
            }
        }
        coalesce = lo;
    }

    run_of_.assign(want_.size(), 0);

    for (size_t i0 = 0; i0 < want_.size();) {
        group_run r;

        r.first    = i0;
        r.dir      = want_[i0].dir;
        r.path     = want_[i0].path;
        r.dir_name = store.dir_path(want_[i0].dir);
        r.n        = 1;
        r.bytes    = need_[i0];

        size_t i1 = i0 + 1;

        while (i1 < want_.size()) {
            const located_group & prev = want_[i1 - 1];
            const located_group & g    = want_[i1];

            if (g.path != r.path || g.offset != prev.offset + cache_pack_store::align_up(prev.size)) {
                break;
            }
            const size_t bytes = r.bytes + need_[i1];

            if (bytes > coalesce) {
                break;
            }
            r.n     = i1 - i0 + 1;
            r.bytes = bytes;
            i1++;
        }

        const size_t ridx = runs_.size();

        for (size_t k = i0; k < i1; ++k) {
            run_of_[k] = ridx;
        }
        need_run_.push_back(r.bytes);
        runs_.push_back(std::move(r));
        i0 = i1;
    }

    // one slot more than the ring: the caller holds the groups it is installing in their slot, and the read stays
    // `ring` runs ahead of it
    ring = std::max<size_t>(2, std::min<size_t>(ring, runs_.size()));
    slots_.resize(ring + 1);

    // one job per pack file, as read_many() does: a device holds several packs, and one file is read by several
    // threads, each in its own stretch
    std::map<std::string, size_t> job_of;

    for (size_t w = 0; w < runs_.size(); ++w) {
        const auto it = job_of.find(runs_[w].path);

        if (it == job_of.end()) {
            job_of.emplace(runs_[w].path, jobs_.size());
            jobs_.push_back(job{runs_[w].path, runs_[w].dir, {w}});
        } else {
            jobs_[it->second].at.push_back(w);
        }
    }

    // how many of the pool's devices this read spans, for the caller's line
    {
        std::vector<int> dirs;

        for (const auto & jb : jobs_) {
            if (std::find(dirs.begin(), dirs.end(), jb.dir) == dirs.end()) {
                dirs.push_back(jb.dir);
            }
        }

        n_dev_ = dirs.size();
    }

    size_t depth = 4;

    if (const char * env = std::getenv("LLAMA_SERVER_L2_READ_DEPTH")) {
        depth = (size_t) std::max(1, std::atoi(env));
    }

    depth = std::min<size_t>(depth, 64);

    const size_t per_job = std::max<size_t>(1, std::min<size_t>(depth, 32 / std::max<size_t>(1, jobs_.size())));

    pool_.load()->add_reader();
    registered_ = true;
    started_ = true;
    claim_   = 0;

    // [read-workers] a fixed set of readers that each take the next run, whatever pack it is in
    if (const int nw = workers(); nw > 0) {
        const size_t n_thr = std::min<size_t>((size_t) nw, runs_.size());

        threads_.reserve(n_thr);

        for (size_t t = 0; t < n_thr; ++t) {
            threads_.emplace_back([this] {
                struct open_pack {
                    std::string path;
                    int         fd     = -1;
                    bool        direct = false;
                };
                std::vector<open_pack> fds;

                for (;;) {
                    size_t run = 0;
                    {
                        std::unique_lock<std::mutex> lk(mtx_);

                        cv_.wait(lk, [&] { return stop_ || claim_ >= runs_.size() || admit_ok_locked(claim_); });

                        if (stop_ || claim_ >= runs_.size()) {
                            break;
                        }

                        run = claim_++;
                        slots_[run % slots_.size()].state = 1;
                    }

                    const std::string & path = runs_[run].path;
                    int                 fd   = -1;
                    bool                direct = false;

                    if (!cache_vfs_remote(path)) {
                        auto it = std::find_if(fds.begin(), fds.end(), [&](const open_pack & o) { return o.path == path; });
                        if (it == fds.end()) {
                            open_pack o;
                            o.path = path;
                            o.fd   = l2_open_pack(path, o.direct);
                            fds.push_back(o);
                            it = std::prev(fds.end());
                        }
                        fd     = it->fd;
                        direct = it->direct;

                        if (fd < 0) {
                            std::lock_guard<std::mutex> lk(mtx_);
                            if (err_.empty()) {
                                err_ = "cannot open " + path;
                            }
                            failed_    = true;
                            fail_turn_ = std::min(fail_turn_, runs_[run].first);
                            admitted_  = std::max(admitted_, run + 1);
                            cv_.notify_all();
                            break;
                        }
                    }

                    if (!read_run(run, fd, direct)) {
                        break;
                    }
                }

                for (const auto & o : fds) {
                    if (o.fd >= 0) {
                        l2_close_pack(o.fd);
                    }
                }
            });
        }

        return true;
    }

    threads_.reserve(jobs_.size() * per_job);

    for (size_t j = 0; j < jobs_.size(); ++j) {
        for (size_t t = 0; t < per_job; ++t) {
            threads_.emplace_back([this, j, t, per_job] {
                const job & jb = jobs_[j];

                bool       direct = false;
                const bool remote = cache_vfs_remote(jb.path);
                const int  fd     = remote ? -1 : l2_open_pack(jb.path, direct);

                if (fd < 0 && !remote) {
                    std::lock_guard<std::mutex> lk(mtx_);

                    if (err_.empty()) {
                        err_ = "cannot open " + jb.path;
                    }
                    failed_    = true;
                    fail_turn_ = std::min(fail_turn_, runs_[jb.at.front()].first);

                    cv_.notify_all();
                    return;
                }

                for (size_t k = t; k < jb.at.size(); k += per_job) {
                    const size_t run = jb.at[k];              // its place in the order the ids were given
                    const size_t s   = run % slots_.size();   // the slot it must have to itself

                    {
                        std::unique_lock<std::mutex> lk(mtx_);

                        cv_.wait(lk, [&] { return stop_ || (run == admitted_ && admit_ok_locked(run)); });

                        if (stop_) {
                            break;
                        }

                        slots_[s].state = 1; // being read: the caller waits for this run
                    }

                    if (!read_run(run, fd, direct)) {
                        break;
                    }
                }

                if (fd >= 0) {
                    l2_close_pack(fd);
                }
            });
        }
    }

    return true;
}

// [row-prefetch] the groups not read yet come from `pool` from now on. An install that claims a read-ahead must
// not wait for arena buffers that restores still waiting for cells hold: what was read ahead stays in the arena
// until it is installed, the rest is read through the shared pool like any restore
void cache_pack_store::stream::use_pool(cache_buf_pool * pool) {
    if (pool == nullptr) {
        return;
    }
    {
        std::lock_guard<std::mutex> lk(mtx_);
        cache_buf_pool * old = pool_.load();
        pool_.store(pool);
        if (registered_ && old != pool) {
            if (old != nullptr) {
                old->remove_reader();
            }
            pool->add_reader();
        }
        no_wait_ = false;
        // the claimed read-ahead is an install now: it reads ahead a restore ring's bytes, not the arena share
        ring_bytes_ = std::max(ring_bytes_, cache_buf_pool::ring_bytes());
    }
    cv_.notify_all();
}

// a slot is the read's to fill only once the caller has taken the groups that held it, and runs take buffers in
// order within the ring's bytes. The run the caller waits for is always let in, so a run larger than the ring is
// read alone
bool cache_pack_store::stream::admit_ok_locked(size_t run) const {
    const size_t s = run % slots_.size();
    const size_t limit = std::min(ring_bytes_, pool_.load()->fair_bytes());

    return run == admitted_ && run < delivered_runs_ + slots_.size() &&
           (run == delivered_runs_ || held_bytes_ - std::min(held_bytes_, slots_[s].bytes) + need_run_[run] <= limit);
}

bool cache_pack_store::stream::read_run(size_t run, int fd, bool direct) {
    const size_t       s   = run % slots_.size();
    const group_run &  R   = runs_[run];
    cache_group_bytes & buf = slots_[s].buf;

    const size_t need = R.bytes;

    // a slot keeps its buffer from run to run of one size class and trades it in on a change.
    // A pool capped at 0 is the unpooled path: a fresh buffer per run
    if (pool_.load()->max_idle_bytes() == 0 || !buf_fits(buf.capacity(), need)) {
        buf.release();

        std::lock_guard<std::mutex> lk(mtx_);
        held_bytes_ -= std::min(held_bytes_, slots_[s].bytes);
        slots_[s].bytes = 0;
    }

    bool have    = buf.capacity() >= need;
    bool stopped = false;
    while (!have) {
        bool not_now = false;
        have = buf.reserve(need, pool_.load(), &not_now);
        if (have) {
            std::lock_guard<std::mutex> lk(mtx_);
            slots_[s].bytes  = buf.capacity();
            held_bytes_     += buf.capacity();
            break;
        }
        if (!not_now) {
            break;
        }
        // [l2-ring] the readers' cap: what this stream's free slots kept goes back first, then the
        // slot waits for other readers. Its installer sees the run not ready and yields the loop
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (stop_) {
                stopped = true;
                break;
            }
            if (drop_kept_locked(s) > 0) {
                continue;
            }
        }
        if (no_wait_) {
            break;
        }
        pool_.load()->wait_give_back(20);
    }

    {
        std::lock_guard<std::mutex> lk(mtx_);
        admitted_ = run + 1; // the next run may take its buffer now
    }
    cv_.notify_all();

    if (stopped) {
        return false;
    }

    uint8_t *      base = buf.data();
    const size_t   cap  = buf.capacity();
    size_t         gi_fail = SIZE_MAX; // the first group of the run that cannot be delivered
    std::string    why_fail;
    std::vector<std::pair<std::string, size_t>> read_dev; // what this run asked the devices for

    // [read-size] the process-wide queue: a stream's own ring is not what bounds the reads a restore storm sends
    const auto read_gated = [&](int fdx, bool dx, const std::string & path, uint64_t offset, size_t n,
                                const l2_group_dst & dst, std::string & err) -> bool {
        if (!l2_read_queue::shared().acquire(stop_)) {
            stopped = true;
            err     = "the read was stopped";
            return false;
        }
        const int64_t t0 = cache_pack_store::now_us();
        const bool    ok = l2_read_group_into(fdx, dx, path, offset, n, dst, err);
        disk_us_ += cache_pack_store::now_us() - t0;
        l2_read_queue::shared().release();
        return ok;
    };

    if (have) {
        buf.commit(R.bytes);

        // one read serves every group of the run; a run whose read failed is retried a group at a time, so the
        // group that is actually gone, and only it, leaves the index. a group whose copy could not be read keeps
        // its failure: the copies pass below tries its alternatives before the window counts as missing
        std::string run_why;
        std::vector<std::string> read_why(R.n);

        if (read_gated(fd, direct, R.path, want_[R.first].offset, R.bytes, l2_group_dst{ base, cap }, run_why)) {
            read_dev.emplace_back(R.dir_name, R.bytes);
        } else if (stopped) {
            return false;
        } else {
            for (size_t k = 0; k < R.n; ++k) {
                const located_group & g   = want_[R.first + k];
                const size_t          off = (size_t) (g.offset - want_[R.first].offset);
                std::string gwhy;

                if (read_gated(fd, direct, g.path, g.offset, g.size, l2_group_dst{ base + off, cap - off }, gwhy)) {
                    read_dev.emplace_back(R.dir_name, (size_t) cache_pack_store::align_up(g.size));
                } else {
                    if (stopped) {
                        return false;
                    }
                    read_why[k] = gwhy;
                }
            }
        }

        // [copies] the copy failed its read or its hash: the same bytes in another pack (another peer's) are read
        // before the window counts as missing, and the failed copy leaves the index so the next read skips it
        // a copy is dropped only on an answer that it is gone (a 4xx status, zeros or other bytes), never on a link
        // that did not answer
        const auto is_gone = [](const std::string & w) {
            return w.find("status 4") != std::string::npos || w.find("does not hash") != std::string::npos;
        };

        for (size_t k = 0; k < R.n; ++k) {
            const size_t gi = R.first + k;
            const located_group & g   = want_[gi];
            const size_t          off = (size_t) (g.offset - want_[R.first].offset);
            uint8_t *             p   = base + off;

            std::string primary;

            if (read_why[k].empty()) {
                uint64_t      hi   = 0;
                uint64_t      lo   = 0;
                const int64_t t_h0 = cache_pack_store::now_us();

                hash128(p, g.size, hi, lo);

                verify_us_ += cache_pack_store::now_us() - t_h0;

                if (hi == g.id.hash_hi && lo == g.id.hash_lo) {
                    continue;
                }

                primary = "group " + g.id.key.to_string()
                    + " does not hash to what the journal says - it is not this conversation's rows";
            } else {
                primary = read_why[k];
            }

            if (store_ != nullptr && is_gone(primary)) {
                LOG_WRN("cache pack: group %s is gone from %s (%s): that copy leaves the index\n",
                        g.id.key.to_string().c_str(), g.path.c_str(), primary.c_str());
                store_->drop_copy(g.id, g.path, g.offset);
            }

            bool        fixed_alt = false;
            std::string all_why   = primary;

            for (const auto & c : g.alts) {
                {
                    std::lock_guard<std::mutex> lk(mtx_);
                    if (stop_) {
                        stopped = true;
                        break;
                    }
                }
                bool        d2     = false;
                const bool  remote = cache_vfs_remote(c.path);
                const int   fd2    = remote ? -1 : l2_open_pack(c.path, d2);
                std::string why2;

                if (!remote && fd2 < 0) {
                    why2 = "cannot open " + c.path;
                } else if (c.size != g.size) {
                    why2 = "the copy in " + c.path + " is a different size";
                } else if (cap - off < (size_t) cache_pack_store::align_up(c.size)) {
                    why2 = "the copy in " + c.path + " is larger than the slot's buffer";
                } else if (!l2_read_queue::shared().acquire(stop_)) {
                    stopped = true;
                    if (fd2 >= 0) {
                        l2_close_pack(fd2);
                    }
                    break;
                } else {
                    const int64_t t2  = cache_pack_store::now_us();
                    const bool    ok2 = l2_read_group_into(fd2, d2, c.path, c.offset, c.size,
                                                           l2_group_dst{ p, cap - off }, why2);
                    disk_us_ += cache_pack_store::now_us() - t2;
                    l2_read_queue::shared().release();

                    if (ok2) {
                        uint64_t      h2   = 0;
                        uint64_t      l2v  = 0;
                        const int64_t t_h2 = cache_pack_store::now_us();

                        hash128(p, c.size, h2, l2v);

                        verify_us_ += cache_pack_store::now_us() - t_h2;

                        if (h2 == g.id.hash_hi && l2v == g.id.hash_lo) {
                            if (store_ != nullptr) {
                                read_dev.emplace_back(store_->dir_path(c.dir),
                                                      (size_t) cache_pack_store::align_up(c.size));
                            }
                            LOG_INF("cache pack: group %s read from another copy (%s) after: %s\n",
                                    g.id.key.to_string().c_str(), c.path.c_str(), all_why.c_str());
                            fixed_alt = true;
                        } else {
                            why2 = "the copy in " + c.path + " does not hash to the group";
                        }
                    }
                }
                if (fd2 >= 0) {
                    l2_close_pack(fd2);
                }
                if (stopped || fixed_alt) {
                    break;
                }
                if (store_ != nullptr && is_gone(why2)) {
                    store_->drop_copy(g.id, c.path, c.offset);
                }
                all_why += "; then " + why2;
            }

            if (stopped) {
                return false;
            }
            if (!fixed_alt) {
                gi_fail  = gi;
                why_fail = all_why;
                break;
            }
        }
    } else if (pool_.load()->max_out_bytes() > 0 && !pool_.load()->fixed() &&
               cache_buf_pool::size_class(need) > pool_.load()->max_out_bytes()) {
        gi_fail  = R.first;
        why_fail = "a group of " + std::to_string(need >> 20) + " MiB in " + R.path +
                   " is larger than the readers' cap of " + std::to_string(pool_.load()->max_out_bytes() >> 20) + " MiB";
    } else if (no_wait_) {
        gi_fail  = R.first;
        why_fail = "the reserve has no buffer a group of " + std::to_string(need >> 20) + " MiB in " + R.path + " fits";
    } else {
        gi_fail  = R.first;
        why_fail = "cannot allocate room for a group of " + R.path;
    }

    {
        std::lock_guard<std::mutex> lk(mtx_);

        for (const auto & d : read_dev) {
            if (d.second == 0) {
                continue;
            }
            bool found = false;
            for (auto & e : read_bytes_) {
                if (e.first == d.first) {
                    e.second += d.second;
                    found = true;
                    break;
                }
            }
            if (!found) {
                read_bytes_.emplace_back(d);
            }
        }

        if (gi_fail == SIZE_MAX) {
            slots_[s].state = 2; // ready for the caller
        } else {
            if (gi_fail > R.first) {
                slots_[s].state = 2; // the leading groups verified: they are delivered, the rest not
            }
            if (err_.empty()) {
                err_ = why_fail;
            }
            failed_    = true;
            fail_turn_ = std::min(fail_turn_, gi_fail);
        }

        cv_.notify_all();
    }

    return gi_fail == SIZE_MAX;
}

std::vector<std::pair<std::string, size_t>> cache_pack_store::stream::device_bytes() {
    std::lock_guard<std::mutex> lk(mtx_);

    return read_bytes_;
}

static std::atomic<int> g_stream_workers{ -1 };

void cache_pack_store::stream::set_workers(int n) {
    g_stream_workers.store(std::max(0, n));
}

int cache_pack_store::stream::workers() {
    int n = g_stream_workers.load();
    if (n < 0) {
        const char * env = std::getenv("LLAMA_SERVER_L2_READ_WORKERS");
        n = env != nullptr ? std::max(0, std::atoi(env)) : 0;
        g_stream_workers.store(n);
    }
    return std::min(n, 64);
}

int64_t cache_pack_store::stream::wall_us() const {
    if (began_us_ == 0) {
        return 0;
    }

    return (done_us_ != 0 ? done_us_ : cache_pack_store::now_us()) - began_us_;
}

bool cache_pack_store::stream::ready() {
    release_held(); // the caller is done with the group it holds: the next one may need its bytes

    if (!started_ || turn_ >= want_.size()) {
        return true;
    }

    const size_t s = run_of_[turn_] % slots_.size();

    std::lock_guard<std::mutex> lk(mtx_);

    return slots_[s].state == 2 || (failed_ && fail_turn_ <= turn_) || stop_;
}

bool cache_pack_store::stream::wait_ready(int64_t us) {
    release_held(); // the caller is done with the group it holds: the next one may need its bytes

    if (!started_ || turn_ >= want_.size()) {
        return true;
    }

    std::unique_lock<std::mutex> lk(mtx_);
    const size_t s = run_of_[turn_] % slots_.size();

    return cv_.wait_for(lk, std::chrono::microseconds(us), [&] {
        return slots_[s].state == 2 || (failed_ && fail_turn_ <= turn_) || stop_;
    });
}

bool cache_pack_store::stream::next(size_t & i, cache_group_view & buf, std::string & err) {
    buf = cache_group_view{};

    release_held();

    if (!started_) {
        err = err_.empty() ? "the read is not running" : err_;
        return false;
    }

    if (turn_ >= want_.size()) {
        if (done_us_ == 0) {
            done_us_ = cache_pack_store::now_us();

            // every group is read and installed: the workers are done, and the slots go back to the pool now
            // rather than when the caller drops the stream
            finish();
            drop_bufs();
        }

        return false; // every group has been handed out
    }

    const size_t turn = turn_;
    const size_t run  = run_of_[turn];
    const size_t s    = run % slots_.size();

    {
        std::unique_lock<std::mutex> lk(mtx_);

        // a failure past this turn does not stop it: the groups before a hole are still handed out
        cv_.wait(lk, [&] { return slots_[s].state == 2 || (failed_ && fail_turn_ <= turn) || stop_; });

        if ((failed_ && fail_turn_ <= turn) || slots_[s].state != 2) {
            // a group that could not be read, or a read that was stopped: nothing past this turn is handed out, so
            // the caller cannot install over the hole
            err      = err_.empty() ? "the read stopped before the end" : err_;
            started_ = false;
            done_us_ = cache_pack_store::now_us();
        }
    }

    if (!started_) {
        finish();
        drop_bufs();

        return false;
    }

    const size_t off = (size_t) (want_[turn].offset - want_[runs_[run].first].offset);

    i   = want_[turn].i;
    buf = cache_group_view{ slots_[s].buf.data() + off, want_[turn].size };
    turn_++;

    // the run stays the caller's until it asks for a group outside it
    held_      = true;
    held_slot_ = s;
    held_run_  = run;

    return true;
}

bool cache_pack_store::ref(const cache_group_id & id) {
    if (id.hash_hi == 0 && id.hash_lo == 0) {
        // a window this conversation held no rows in. it is in the record's list because the list names every window
        // of the span, and it is not a group: there is nothing in the store to hold, and answering false here made a
        // sound record look damaged
        return true;
    }

    std::lock_guard<std::mutex> lock(mtx_);

    const auto it = index_.find(own(id));

    if (it == index_.end()) {
        return false;
    }

    it->second.refs++;
    it->second.lived = true; // a record has claimed it: from here, falling to zero references means death

    return true;
}

bool cache_pack_store::unref(const cache_group_id & id) {
    if (id.hash_hi == 0 && id.hash_lo == 0) {
        return true;
    }

    std::lock_guard<std::mutex> lock(mtx_);

    const auto it = index_.find(own(id));

    if (it == index_.end()) {
        return false;
    }

    if (it->second.refs > 0) {
        it->second.refs--;
    }

    return true;
}

void cache_pack_store::pin(const std::vector<cache_group_id> & ids) {
    if (ids.empty()) {
        return;
    }

    std::lock_guard<std::mutex> lock(mtx_);

    for (const auto & id : ids) {
        pinned_[own(id)]++;
    }
}

void cache_pack_store::unpin(const std::vector<cache_group_id> & ids) {
    if (ids.empty()) {
        return;
    }

    std::lock_guard<std::mutex> lock(mtx_);

    for (const auto & id : ids) {
        const auto it = pinned_.find(own(id));

        if (it == pinned_.end()) {
            continue;
        }

        if (--it->second <= 0) {
            pinned_.erase(it);
        }
    }
}

size_t cache_pack_store::n_missing(const std::vector<cache_group_id> & ids) const {
    std::lock_guard<std::mutex> lock(mtx_);

    size_t missing = 0;

    for (const auto & id : ids) {
        if (id.hash_hi == 0 && id.hash_lo == 0) {
            continue; // a window with no rows: nothing to hold, and never missing
        }

        const auto key = own(id);

        if (held_(key) || pinned_.count(key)) {
            continue; // held, or on its way in under a pin
        }

        missing++;
    }

    return missing;
}

size_t cache_pack_store::pin_missing(const std::vector<cache_group_id> & ids,
                                     std::vector<cache_group_id> & pinned) {
    if (ids.empty()) {
        return 0;
    }

    std::lock_guard<std::mutex> lock(mtx_);

    size_t missing = 0;

    for (const auto & id : ids) {
        if (id.hash_hi == 0 && id.hash_lo == 0) {
            continue; // a window with no rows: nothing to hold, and never missing
        }

        const auto key = own(id);

        if (held_(key)) {
            pinned_[key]++;      // held as it is counted: the answer and the claim are one step
            pinned.push_back(key);
            continue;
        }

        if (pinned_.count(key)) {
            continue; // an earlier pass of this seat has it on the way in: not missing, and nothing to hold
        }

        missing++;
    }

    return missing;
}
// the ids a failed job left behind: its rows may have reached the packs, but no record will ever name them, so
// they are dead - and, unlike a group whose record has not been written yet, they were written by this run, which
// is exactly what mark_seeded() would have said about them at the next open. Until then they sat in the index at
// zero references with lived clear, charged to the budget and reclaimable by nothing, until a restart
void cache_pack_store::orphan(const std::vector<cache_group_id> & ids) {
    if (ids.empty()) {
        return;
    }

    std::lock_guard<std::mutex> lock(mtx_);

    for (const auto & id : ids) {
        const auto it = index_.find(own(id));

        if (it != index_.end() && it->second.refs == 0) {
            it->second.lived = true;
        }
    }
}

namespace {

// whether a range of a file holds no allocated blocks - the same question reclaim() asks before punching, for a
// range nobody has open
static bool l2_range_is_hole(const std::string & path, uint64_t offset, uint64_t len) {
    const int fd = ::open(path.c_str(), O_RDONLY);

    if (fd < 0) {
        return false;
    }

    const bool hole = l2_range_is_hole_fd(fd, offset, len);

    ::close(fd);

    return hole;
}

// punch one range out of one file, keeping the file's apparent size so the neighbours' offsets stay valid.
// where the platform has no punch, the range is left alone and the caller reports the space as unrecoverable
// rather than rewriting a whole pack to get it back
bool pack_punch(const std::string & path, uint64_t offset, uint64_t len, std::string & err) {
#if LLAMA_PACK_PUNCH_SUPPORTED
    const int fd = ::open(path.c_str(), O_RDWR);

    if (fd < 0) {
        err = "cannot open " + path + " for punching";
        return false;
    }

#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
    // a page of this range that is still dirty when the hole is cut is written back afterwards, and that write
    // allocates the range again: the hole is only a hole once nothing cached can land in it
    l2_drop_page_cache(path, offset, len);
#endif

    const int res = ::fallocate(fd, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, (off_t) offset, (off_t) len);

    const int saved = errno;

    ::close(fd);

    if (res != 0) {
        err = "cannot punch " + path + ": " + strerror(saved);
        return false;
    }

    return true;
#else
    (void) path;
    (void) offset;
    (void) len;

    err = "hole punching is not supported on this platform";
    return false;
#endif
}

} // namespace

// bytes the file actually holds, not the size its directory entry claims. after a punch the two differ, and the
// difference is the space the store gave back - the number worth checking a punch against
uint64_t cache_pack_store::bytes_allocated() const {
    std::lock_guard<std::mutex> lock(mtx_);

#if defined(_WIN32)
    // no st_blocks here, and the store does not punch on Windows either: a caller that asks gets 0 and treats it
    // as "this platform does not report allocation", the same way it treats a filesystem that refuses fallocate
    return 0;
#else
    uint64_t res = 0;

    for (const auto & p : packs_) {
        struct stat st;

        if (::stat(p.path.c_str(), &st) == 0) {
            res += (uint64_t) st.st_blocks * 512ull;
        }
    }

    return res;
#endif
}

void cache_pack_store::payload_by_path(std::map<std::string, uint64_t> & out) const {
    std::lock_guard<std::mutex> lock(mtx_);

    for (const auto & p : packs_) {
        out.emplace(p.path, 0);
    }
    for (const auto & [id, e] : index_) {
        if (e.pack >= 0 && (size_t) e.pack < packs_.size()) {
            out[packs_[e.pack].path] += e.size;
        }
    }
}

void cache_pack_store::mark_seeded() {
    std::lock_guard<std::mutex> lock(mtx_);

    // a zero reference stops being an excuse here: the caller has finished naming the groups it holds, so an
    // entry still at zero is one no record wants. Marking the dead ones at this one moment is also what keeps a
    // mid-write group safe - it sits at zero for the same reason - and `lived`, not the count, tells the two apart
    for (auto & [id, e] : index_) {
        if (e.refs == 0) {
            e.lived = true;
        }
    }

    seeded_ = true;
}

bool cache_pack_store::reclaim_deferred() {
    std::lock_guard<std::mutex> lock(mtx_);

    const bool was = deferred_;

    deferred_ = false;

    return was;
}

bool cache_pack_store::seeded() const {
    std::lock_guard<std::mutex> lock(mtx_);

    return seeded_;
}

size_t cache_pack_store::reclaim(std::string & err) {
    std::lock_guard<std::mutex> lock(mtx_);

    // a batch of groups may be being written right now by the devices' writer threads, which hold no index lock
    // by design and do hold this one. Punching a hole under one of those writes would put it inside a range
    // somebody is filling, and this runs on the request thread, so it does not wait for the batch: it is tried,
    // and a punch that cannot run now is the next pass's. The writer runs it between jobs - punch_pending() -
    // so a run of passes written back to back does not keep it waiting either
    std::unique_lock<std::mutex> io(io_mtx_, std::try_to_lock);

    if (!io.owns_lock()) {
        deferred_       = true;
        punch_pending_  = true;

        return 0;
    }

    punch_pending_ = false;
    deferred_      = false;

    if (read_only_) {
        return 0; // a peer's packs are the peer's to punch
    }

    if (!seeded_) {
        // the caller has not said it finished naming the groups it holds. at this point an unreferenced group
        // means "nothing has told me about it yet" as often as it means "nothing holds it", and guessing wrong
        // deletes a conversation
        err = "the pack store has not been seeded with its references yet";
        return 0;
    }

    size_t punched = 0;

    // unreferenced groups, grouped by pack so each file is punched in one pass. An id leaves the index only once
    // its punch succeeded: a group whose bytes are still there can still be read, and losing a conversation to a
    // filesystem that refuses fallocate is not a trade worth making
    std::vector<std::vector<cache_group_id>> by_pack(packs_.size());

    for (const auto & [id, e] : index_) {
        if (e.refs > 0 || !e.lived || e.pack < 0 || (size_t) e.pack >= by_pack.size()) {
            continue;
        }

        if (pinned_.count(id)) {
            // a write-through pass is on its way to naming this group. its references land when the record does,
            // and a punch that ran in between would leave that record naming bytes that are gone
            continue;
        }

        by_pack[e.pack].push_back(id);
    }

    std::vector<cache_group_id> gone;

    for (size_t i = 0; i < by_pack.size(); ++i) {
        // [copies] what this pack gave back, for the readers of it over the network
        std::vector<std::pair<cache_group_id, std::pair<uint64_t, uint64_t>>> noted;

        for (const auto & id : by_pack[i]) {
            const auto it = index_.find(id);

            if (it == index_.end()) {
                continue;
            }

            std::string perr;

            const uint64_t len = align_up(it->second.size);

            if (l2_range_is_hole(packs_[i].path, it->second.offset, len)) {
                // punched by an earlier process, whose journal record outlived the punch: counting it again would
                // report space that was already given back, and the bytes are not ours to count twice
                gone.push_back(id);
                noted.emplace_back(id, std::make_pair(it->second.offset, it->second.size));
                continue;
            }

            if (!pack_punch(packs_[i].path, it->second.offset, len, perr)) {
                // one range that would not punch does not stop the others; the space shows up as unrecoverable
                // in the summary and the caller decides whether to keep the pack around
                LOG_WRN("cache pack: %s\n", perr.c_str());
                err = perr;
                continue;
            }

            punched += it->second.size;
            if (it->second.ours && it->second.pack >= 0 && (size_t) it->second.pack < packs_.size()) {
                // only what this run wrote is in the placement figure: an id replayed from a journal was never
                // counted there, and subtracting it drove an old, full device's figure to zero, where it took
                // every new pack
                const size_t d = (size_t) packs_[it->second.pack].dir;
                if (d < appended_.size()) {
                    appended_[d] -= std::min(appended_[d], align_up(it->second.size));
                }
            }
            gone.push_back(id);
            noted.emplace_back(id, std::make_pair(it->second.offset, it->second.size));
        }

        note_holes(packs_[i], noted);

        // the dead tail: bytes a crash left after the last record the index trusts. truncating returns them on
        // every platform that has it, punch or no punch, and the next append extends the file again
#if !defined(_WIN32)
        if (packs_[i].file > packs_[i].cursor) {
            if (::truncate(packs_[i].path.c_str(), (off_t) packs_[i].cursor) == 0) {
                punched += packs_[i].file - packs_[i].cursor;
                packs_[i].file = packs_[i].cursor;
            } else {
                LOG_WRN("cache pack: cannot truncate the tail of %s\n", packs_[i].path.c_str());
            }
        }
#endif
    }

    for (const auto & id : gone) {
        index_.erase(id);
    }
    if (!gone.empty()) {
        drops_++;
    }

    return punched;
}

size_t cache_pack_store::bytes_reclaimable() const {
    std::lock_guard<std::mutex> lock(mtx_);

    size_t res = 0;

    for (const auto & [id, e] : index_) {
        // a pinned group is not coming back this pass: the write that is on its way to naming it will hold it, so
        // counting its bytes as reclaimable would let the budget skip an eviction it actually needs
        if (e.refs == 0 && e.lived && !pinned_.count(id)) {
            res += e.size;
        }
    }

    for (const auto & p : packs_) {
        if (p.file > p.cursor) {
            res += p.file - p.cursor;
        }
    }

    return res;
}

size_t cache_pack_store::n_groups() const {
    std::lock_guard<std::mutex> lock(mtx_);

    return index_.size();
}

size_t cache_pack_store::n_packs() const {
    std::lock_guard<std::mutex> lock(mtx_);

    return packs_.size();
}

cache_pack_stats cache_pack_store::stats() const {
    std::lock_guard<std::mutex> lock(mtx_);

    cache_pack_stats s;

    s.n_packs  = packs_.size();
    s.n_groups = index_.size();

    for (const auto & [id, e] : index_) {
        s.bytes_payload += e.size;

        if (e.refs > 0) {
            s.n_referenced++;
        }
    }

    for (const auto & p : packs_) {
        s.bytes_cursor += p.cursor;
        s.bytes_file   += p.file;
    }

    s.n_torn_records = n_torn_records_;

    for (const auto & [id, e] : index_) {
        if (e.refs == 0) {
            s.bytes_reclaimable += e.size;
        }
    }

    for (const auto & p : packs_) {
        if (p.file > p.cursor) {
            s.bytes_reclaimable += p.file - p.cursor;
        }
    }

#if !LLAMA_PACK_PUNCH_SUPPORTED
    s.punch_supported = false;
#endif

    return s;
}

std::string cache_pack_store::summary() const {
    const auto s = stats();

    std::ostringstream ss;

    ss << s.n_packs << " pack(s), " << s.n_groups << " group(s) (" << s.n_referenced << " referenced), "
       << (double) s.bytes_payload / (1024.0 * 1024.0) << " MiB of payloads";

    if (s.bytes_reclaimable > 0) {
        ss << ", " << (double) s.bytes_reclaimable / (1024.0 * 1024.0) << " MiB reclaimable";
    }

    if (s.n_torn_records > 0) {
        ss << ", " << s.n_torn_records << " torn journal record(s) ignored";
    }

    if (!s.punch_supported) {
        ss << " (hole punching not supported here)";
    }

    return ss.str();
}

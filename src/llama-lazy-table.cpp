#include "llama-lazy-table.h"

#include "llama-impl.h"

#include "ggml.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

#ifdef __linux__
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

static size_t env_size(const char * name, size_t def) {
    const char * v = getenv(name);
    if (!v || !*v) {
        return def;
    }
    return (size_t) strtoull(v, nullptr, 10);
}

llama_lazy_table_mode llama_lazy_table_mode_from_env() {
    const char * v = getenv("LLAMA_LAZY_DIRECT");
    if (!v || !*v || strcmp(v, "0") == 0) {
        return LLAMA_LAZY_TABLE_MMAP;
    }
    if (strcmp(v, "drop") == 0) {
        return LLAMA_LAZY_TABLE_DROP;
    }
    if (strcmp(v, "1") == 0 || strcmp(v, "direct") == 0) {
        return LLAMA_LAZY_TABLE_DIRECT;
    }
    LLAMA_LOG_WARN("%s: unknown LLAMA_LAZY_DIRECT=%s, lazy tensors stay mmap'd\n", __func__, v);
    return LLAMA_LAZY_TABLE_MMAP;
}

const char * llama_lazy_table_mode_name(llama_lazy_table_mode mode) {
    switch (mode) {
        case LLAMA_LAZY_TABLE_MMAP:   return "mmap";
        case LLAMA_LAZY_TABLE_DIRECT: return "direct";
        case LLAMA_LAZY_TABLE_DROP:   return "drop";
    }
    return "?";
}

static std::mutex & registry_mutex() {
    static std::mutex m;
    return m;
}

static std::unordered_map<const ggml_tensor *, llama_lazy_table *> & registry() {
    static std::unordered_map<const ggml_tensor *, llama_lazy_table *> r;
    return r;
}

llama_lazy_table::llama_lazy_table(const std::string & path, size_t offs, size_t size, const std::string & name)
    : path(path), offs(offs), size(size), name(name) {}

llama_lazy_table::~llama_lazy_table() {
    if (tensor) {
        std::lock_guard<std::mutex> lock(registry_mutex());
        registry().erase(tensor);
    }
}

void llama_lazy_table::attach(const ggml_tensor * t, void * d) {
    std::lock_guard<std::mutex> lock(registry_mutex());
    if (tensor) {
        registry().erase(tensor);
    }
    tensor = t;
    data   = (uint8_t *) d;
    registry()[t] = this;
}

bool llama_lazy_table_fill(const ggml_tensor * tensor, const int32_t * rows, size_t n_rows) {
    llama_lazy_table * table = nullptr;
    {
        std::lock_guard<std::mutex> lock(registry_mutex());
        const auto it = registry().find(tensor);
        if (it == registry().end()) {
            return false;
        }
        table = it->second;
    }
    table->fill(rows, n_rows);
    return true;
}

#ifdef __linux__

namespace {

// resident pages of a table, least recently used first. a fill never evicts its own pages, nor those of the fill
// before it when that came from another thread: a context's gathers run on the thread that filled, so a fill
// from the same thread means the previous graph is done with its rows
struct page_lru {
    struct ent {
        uint64_t mask;  // valid blocks of the page
        uint64_t epoch; // of the last fill that touched it
    };

    std::unordered_map<uint64_t, ent>          pages;
    std::deque<std::pair<uint64_t, uint64_t>> order; // (page, epoch), stale when the page was touched again
    uint64_t epoch = 0;

    std::thread::id last_thread;
    size_t          last_touched = 0;

    // how many of the newest pages the fill that touched n_touched must keep
    size_t keep(size_t n_touched) {
        const auto self = std::this_thread::get_id();
        const size_t n = n_touched + (last_thread != self ? last_touched : 0);
        last_thread  = self;
        last_touched = n_touched;
        return n;
    }

    ent & touch(uint64_t page, size_t & n_touched) {
        auto & e = pages.try_emplace(page, ent { 0, 0 }).first->second;
        if (e.epoch != epoch) {
            e.epoch = epoch;
            order.emplace_back(page, epoch);
            n_touched++;
        }
        return e;
    }

    // pops the oldest pages until at most budget remain
    void evict(size_t budget, std::vector<uint64_t> & out) {
        while (pages.size() > budget && !order.empty()) {
            const auto [page, ep] = order.front();
            order.pop_front();
            const auto it = pages.find(page);
            if (it != pages.end() && it->second.epoch == ep) {
                out.push_back(page);
                pages.erase(it);
            }
        }
        // re-touched hot pages leave stale entries behind
        if (order.size() > 2*pages.size() + 4096) {
            std::deque<std::pair<uint64_t, uint64_t>> live;
            for (const auto & o : order) {
                const auto it = pages.find(o.first);
                if (it != pages.end() && it->second.epoch == o.second) {
                    live.push_back(o);
                }
            }
            order.swap(live);
        }
    }
};

// [first, last) page runs of a sorted page list
static std::vector<std::pair<uint64_t, uint64_t>> page_runs(std::vector<uint64_t> & pages) {
    std::sort(pages.begin(), pages.end());
    std::vector<std::pair<uint64_t, uint64_t>> runs;
    for (const uint64_t p : pages) {
        if (!runs.empty() && runs.back().second == p) {
            runs.back().second++;
        } else if (runs.empty() || runs.back().second < p) {
            runs.emplace_back(p, p + 1);
        }
    }
    return runs;
}

struct table_stats {
    size_t  n_fills  = 0;
    size_t  n_rows   = 0;
    size_t  n_reads  = 0;
    size_t  n_bytes  = 0;
    size_t  n_evict  = 0;
    int64_t t_fill   = 0;
    int64_t t_report = 0;
};

struct lazy_table_base : llama_lazy_table {
    lazy_table_base(const std::string & path, size_t offs, size_t size, const std::string & name)
        : llama_lazy_table(path, offs, size, name) {
        page_size  = (size_t) sysconf(_SC_PAGESIZE);
        first      = offs & ~(page_size - 1);
        budget     = env_size("LLAMA_LAZY_DIRECT_MIB", 256)*1024*1024/page_size;
    }

    size_t page_size;
    size_t first;  // file offset of page 0, page aligned
    size_t budget; // pages

    std::mutex fill_mutex;
    page_lru   lru;
    table_stats st;

    // one line a minute while rows are read, and the remainder when the table goes
    void report(const char * mode, bool last = false) {
        const int64_t now = ggml_time_us();
        if (st.t_report == 0 && !last) {
            st.t_report = now;
            return;
        }
        if ((now - st.t_report < 60*1000*1000 && !last) || st.n_fills == 0) {
            return;
        }
        LLAMA_LOG_INFO("%s: %s %s: %zu fills, %zu rows, %zu reads, %.1f MiB read, %zu pages evicted, %.1f ms filling, %zu MiB resident\n",
                __func__, mode, name.c_str(), st.n_fills, st.n_rows, st.n_reads, st.n_bytes/1024.0/1024.0, st.n_evict,
                st.t_fill/1000.0, lru.pages.size()*page_size/1024/1024);
        st = table_stats();
        st.t_report = now;
    }
};

// reads with O_DIRECT into an anonymous mirror of the tensor; the file range is never mapped
struct lazy_table_direct : lazy_table_base {
    struct run {
        uint64_t first; // block
        uint64_t last;
    };

    int      fd     = -1; // O_DIRECT
    int      fd_buf = -1; // buffered, for a read that direct I/O refuses
    size_t   blk    = 0;  // direct I/O offset alignment
    size_t   file_size = 0;
    uint8_t * base  = nullptr;
    size_t   len    = 0;

    std::vector<std::thread> workers;
    std::mutex              mutex;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::vector<run>        runs;
    std::atomic<size_t>     next{0};
    std::atomic<bool>       failed{false};
    std::atomic<size_t>     n_read_bytes{0};
    uint64_t                gen     = 0;
    int                     n_busy  = 0;
    bool                    stop    = false;

    lazy_table_direct(const std::string & path, size_t offs, size_t size, const std::string & name)
        : lazy_table_base(path, offs, size, name) {}

    bool init() {
        fd = open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (fd == -1) {
            LLAMA_LOG_WARN("%s: %s: no direct I/O on %s (%s)\n", __func__, name.c_str(), path.c_str(), strerror(errno));
            return false;
        }
        fd_buf = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd_buf == -1) {
            return false;
        }
        struct stat sb {};
        if (fstat(fd, &sb) != 0) {
            return false;
        }
        file_size = (size_t) sb.st_size;
        blk = (size_t) sb.st_blksize;
#ifdef STATX_DIOALIGN
        // the logical block size, often 512 where st_blksize says 4096: a 272-byte row then costs 512 bytes, not 4 KiB
        struct statx sx {};
        if (statx(fd, "", AT_EMPTY_PATH, STATX_DIOALIGN, &sx) == 0 && (sx.stx_mask & STATX_DIOALIGN) && sx.stx_dio_offset_align > 0) {
            blk = std::max<size_t>(sx.stx_dio_offset_align, sx.stx_dio_mem_align);
        }
#endif
        if (blk == 0 || (blk & (blk - 1)) != 0 || blk > page_size || page_size/blk > 64) {
            LLAMA_LOG_WARN("%s: %s: direct I/O alignment %zu does not fit the page size\n", __func__, name.c_str(), blk);
            return false;
        }

        len = ((offs + size + page_size - 1) & ~(page_size - 1)) - first;
        // NORESERVE: only the pages of rows read are ever backed
        void * p = mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (p == MAP_FAILED) {
            LLAMA_LOG_WARN("%s: %s: cannot reserve %zu MiB of address space (%s)\n", __func__, name.c_str(), len/1024/1024, strerror(errno));
            return false;
        }
        base = (uint8_t *) p;
        // a huge page would back 2 MiB for a 272-byte row, and evicting one 4 KiB page would split it
        madvise(base, len, MADV_NOHUGEPAGE);

        const int n_threads = (int) std::max<size_t>(1, env_size("LLAMA_LAZY_DIRECT_THREADS", 64));
        for (int i = 0; i < n_threads; ++i) {
            workers.emplace_back([this]() { work(); });
        }
        LLAMA_LOG_INFO("%s: %s: direct reads from %s, %zu-byte blocks, %d threads, %zu MiB cache\n", __func__, name.c_str(),
                path.c_str(), blk, n_threads, budget*page_size/1024/1024);
        return true;
    }

    ~lazy_table_direct() override {
        report("direct", true);
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        cv_work.notify_all();
        for (auto & w : workers) {
            w.join();
        }
        if (base) {
            munmap(base, len);
        }
        if (fd != -1) {
            close(fd);
        }
        if (fd_buf != -1) {
            close(fd_buf);
        }
    }

    void * mirror() const override {
        return base + (offs - first);
    }

    bool read_run(const run & r) {
        const size_t beg = first + r.first*blk;
        // the last block may extend past the end of the file
        const size_t end = std::min(first + r.last*blk, file_size);
        uint8_t * dst = base + r.first*blk;
        size_t done = 0;
        while (beg + done < end) {
            const ssize_t n = pread(fd, dst + done, r.last*blk - r.first*blk - done, (off_t) (beg + done));
            if (n <= 0 || (beg + done + n < end && n % blk != 0)) {
                break;
            }
            done += (size_t) n;
        }
        if (beg + done < end) {
            done = 0;
            while (beg + done < end) {
                const ssize_t n = pread(fd_buf, dst + done, end - beg - done, (off_t) (beg + done));
                if (n <= 0) {
                    LLAMA_LOG_ERROR("%s: %s: read of %zu bytes at %zu failed: %s\n", __func__, name.c_str(), end - beg, beg,
                            n < 0 ? strerror(errno) : "end of file");
                    return false;
                }
                done += (size_t) n;
            }
        }
        n_read_bytes += done;
        return true;
    }

    void drain() {
        for (size_t i = next++; i < runs.size(); i = next++) {
            if (!read_run(runs[i])) {
                failed = true;
            }
        }
    }

    void work() {
        uint64_t seen = 0;
        std::unique_lock<std::mutex> lock(mutex);
        while (true) {
            cv_work.wait(lock, [&]() { return stop || gen != seen; });
            if (stop) {
                return;
            }
            seen = gen;
            n_busy++;
            lock.unlock();
            drain();
            lock.lock();
            if (--n_busy == 0) {
                cv_done.notify_all();
            }
        }
    }

    void fill(const int32_t * rows, size_t n_rows) override {
        std::lock_guard<std::mutex> fill_lock(fill_mutex);
        const int64_t t_start = ggml_time_us();

        const size_t row_bytes = ggml_row_size(tensor->type, tensor->ne[0]);
        const size_t bpp       = page_size/blk;

        lru.epoch++;
        size_t n_touched = 0;
        std::vector<uint64_t> missing;
        for (size_t i = 0; i < n_rows; ++i) {
            GGML_ASSERT(rows[i] >= 0 && rows[i] < tensor->ne[1]);
            const size_t beg = offs - first + (size_t) rows[i]*tensor->nb[1];
            const size_t end = beg + row_bytes;
            for (uint64_t b = beg/blk; b < (end + blk - 1)/blk; ++b) {
                auto & e = lru.touch(b/bpp, n_touched);
                const uint64_t bit = 1ull << (b % bpp);
                if (!(e.mask & bit)) {
                    e.mask |= bit;
                    missing.push_back(b);
                }
            }
        }

        std::sort(missing.begin(), missing.end());
        std::vector<run> todo;
        constexpr size_t max_run = 1024*1024;
        for (const uint64_t b : missing) {
            if (!todo.empty() && todo.back().last == b && (todo.back().last - todo.back().first)*blk < max_run) {
                todo.back().last++;
            } else {
                todo.push_back({ b, b + 1 });
            }
        }

        const size_t n_runs = todo.size();
        if (n_runs > 0) {
            {
                // a worker that woke late for the previous fill may still be scanning runs
                std::unique_lock<std::mutex> lock(mutex);
                cv_done.wait(lock, [&]() { return n_busy == 0; });
                runs.swap(todo);
                next = 0;
                n_read_bytes = 0;
                gen++;
            }
            if (n_runs > 1) {
                cv_work.notify_all();
            }
            drain();
            {
                // a worker that woke late finds no run left; wait for the ones still reading
                std::unique_lock<std::mutex> lock(mutex);
                cv_done.wait(lock, [&]() { return n_busy == 0; });
            }
            if (failed) {
                GGML_ABORT("%s: %s: rows could not be read from %s", __func__, name.c_str(), path.c_str());
            }
        }

        std::vector<uint64_t> evicted;
        lru.evict(std::max(budget, lru.keep(n_touched)), evicted);
        for (const auto & [p0, p1] : page_runs(evicted)) {
            madvise(base + p0*page_size, (p1 - p0)*page_size, MADV_DONTNEED);
        }

        st.n_fills++;
        st.n_rows  += n_rows;
        st.n_reads += n_runs;
        st.n_bytes += n_runs > 0 ? n_read_bytes.load() : 0;
        st.n_evict += evicted.size();
        st.t_fill  += ggml_time_us() - t_start;
        report("direct");
    }
};

// keeps the mmap, and drops the pages of rows that left the budget from the page cache
struct lazy_table_drop : lazy_table_base {
    int fd = -1;

    lazy_table_drop(const std::string & path, size_t offs, size_t size, const std::string & name)
        : lazy_table_base(path, offs, size, name) {}

    bool init() {
        fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd == -1) {
            return false;
        }
        LLAMA_LOG_INFO("%s: %s: rows read through mmap, %zu MiB kept in the page cache\n", __func__, name.c_str(),
                budget*page_size/1024/1024);
        return true;
    }

    ~lazy_table_drop() override {
        report("drop", true);
        if (fd != -1) {
            close(fd);
        }
    }

    void * mirror() const override {
        return nullptr;
    }

    void fill(const int32_t * rows, size_t n_rows) override {
        std::lock_guard<std::mutex> fill_lock(fill_mutex);
        const int64_t t_start = ggml_time_us();

        const size_t row_bytes = ggml_row_size(tensor->type, tensor->ne[0]);
        uint8_t * page0 = data - (offs - first);

        lru.epoch++;
        size_t n_touched = 0;
        std::vector<uint64_t> fresh;
        for (size_t i = 0; i < n_rows; ++i) {
            GGML_ASSERT(rows[i] >= 0 && rows[i] < tensor->ne[1]);
            const size_t beg = offs - first + (size_t) rows[i]*tensor->nb[1];
            const size_t end = beg + row_bytes;
            for (uint64_t p = beg/page_size; p < (end + page_size - 1)/page_size; ++p) {
                auto & e = lru.touch(p, n_touched);
                if (!e.mask) {
                    e.mask = 1;
                    fresh.push_back(p);
                }
            }
        }
        const auto fresh_runs = page_runs(fresh);
        for (const auto & [p0, p1] : fresh_runs) {
            madvise(page0 + p0*page_size, (p1 - p0)*page_size, MADV_WILLNEED);
        }

        // a mapped page is skipped by FADV_DONTNEED, so unmap it first; a reader that still wants it faults it back
        std::vector<uint64_t> evicted;
        lru.evict(std::max(budget, lru.keep(n_touched)), evicted);
        for (const auto & [p0, p1] : page_runs(evicted)) {
            madvise(page0 + p0*page_size, (p1 - p0)*page_size, MADV_DONTNEED);
            posix_fadvise(fd, (off_t) (first + p0*page_size), (off_t) ((p1 - p0)*page_size), POSIX_FADV_DONTNEED);
        }

        st.n_fills++;
        st.n_rows  += n_rows;
        st.n_reads += fresh_runs.size();
        st.n_bytes += fresh.size()*page_size;
        st.n_evict += evicted.size();
        st.t_fill  += ggml_time_us() - t_start;
        report("drop");
    }
};

} // namespace

std::unique_ptr<llama_lazy_table> llama_lazy_table::create_direct(const std::string & path, size_t offs, size_t size, const std::string & name) {
    auto t = std::make_unique<lazy_table_direct>(path, offs, size, name);
    if (!t->init()) {
        return nullptr;
    }
    return t;
}

std::unique_ptr<llama_lazy_table> llama_lazy_table::create_drop(const std::string & path, size_t offs, size_t size, const std::string & name) {
    auto t = std::make_unique<lazy_table_drop>(path, offs, size, name);
    if (!t->init()) {
        return nullptr;
    }
    return t;
}

#else

std::unique_ptr<llama_lazy_table> llama_lazy_table::create_direct(const std::string &, size_t, size_t, const std::string & name) {
    LLAMA_LOG_WARN("%s: %s: LLAMA_LAZY_DIRECT needs Linux, the tensor stays mmap'd\n", __func__, name.c_str());
    return nullptr;
}

std::unique_ptr<llama_lazy_table> llama_lazy_table::create_drop(const std::string &, size_t, size_t, const std::string & name) {
    LLAMA_LOG_WARN("%s: %s: LLAMA_LAZY_DIRECT needs Linux, the tensor stays mmap'd\n", __func__, name.c_str());
    return nullptr;
}

#endif

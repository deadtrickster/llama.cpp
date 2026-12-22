#include "llama-par-load.h"

#include "llama-impl.h"

#include <algorithm>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include "llama-uring.h"
#define LLAMA_PAR_LOAD_SUPPORTED 1
#endif

const llama_par_load_env & llama_par_load_env::get() {
    static const llama_par_load_env env = [] {
        llama_par_load_env e;
        auto num = [](const char * name, int64_t def) -> int64_t {
            const char * v = getenv(name);
            return v && *v ? atoll(v) : def;
        };
        e.n_inflight = (int) std::clamp<int64_t>(num("LLAMA_LOAD_PARALLEL", 0), 0, 256);
        e.direct     = num("LLAMA_LOAD_DIRECT", 1) != 0;
        const int64_t kib = std::clamp<int64_t>(num("LLAMA_LOAD_CHUNK_KIB", (int64_t) (e.chunk >> 10)), 64, 256*1024);
        e.chunk      = (size_t) (kib & ~(int64_t) 63) << 10; // a multiple of 64 KiB is a multiple of any O_DIRECT block
        const char * io = getenv("LLAMA_LOAD_IO");
        e.io = io && strcmp(io, "uring") == 0 ? 1 : io && strcmp(io, "pool") == 0 ? 2 : 0;
        return e;
    }();
    return env;
}

#if defined(LLAMA_PAR_LOAD_SUPPORTED)

namespace {

struct slot {
    size_t    piece = 0;
    int       stage = -1;
    uint32_t  file  = 0;
    int       fd    = -1;
    uint64_t  a_off = 0;
    uint64_t  a_len = 0;
    uint8_t * buf   = nullptr;
    int64_t   res   = 0;
    bool      delivered = false;
};

// blocking reads on worker threads, for kernels or sandboxes that refuse io_uring
struct pread_pool {
    std::vector<std::thread> th;
    std::mutex               mtx;
    std::condition_variable  cv_work, cv_done;
    std::deque<int>          todo, done;
    std::vector<slot> *      slots = nullptr;
    size_t                   align = 1;
    bool                     stop  = false;
    std::function<void(int)> post; // runs on the worker after the read, set between runs only

    pread_pool(int n, std::vector<slot> * s, size_t a) : slots(s), align(a) {
        for (int i = 0; i < n; ++i) {
            th.emplace_back([this] { worker(); });
        }
    }
    ~pread_pool() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            stop = true;
        }
        cv_work.notify_all();
        for (auto & t : th) {
            t.join();
        }
    }

    void worker() {
        for (;;) {
            int id;
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv_work.wait(lk, [&] { return stop || !todo.empty(); });
                if (stop) {
                    return;
                }
                id = todo.front();
                todo.pop_front();
            }
            slot & s = (*slots)[id];
            uint64_t got = 0;
            while (got < s.a_len) {
                const ssize_t r = pread(s.fd, s.buf + got, s.a_len - got, (off_t) (s.a_off + got));
                if (r < 0 && errno == EINTR) {
                    continue;
                }
                if (r <= 0) {
                    break;
                }
                got += (uint64_t) r;
                if (got % align != 0) {
                    break; // end of file
                }
            }
            s.res = (int64_t) got;
            if (post) {
                post(id);
            }
            {
                std::lock_guard<std::mutex> lk(mtx);
                done.push_back(id);
            }
            cv_done.notify_one();
        }
    }

    void submit(int id) {
        {
            std::lock_guard<std::mutex> lk(mtx);
            todo.push_back(id);
        }
        cv_work.notify_one();
    }

    void wait(std::vector<int> & out) {
        std::unique_lock<std::mutex> lk(mtx);
        cv_done.wait(lk, [&] { return !done.empty(); });
        out.assign(done.begin(), done.end());
        done.clear();
    }
};

} // namespace

struct llama_par_reader::impl {
    std::vector<std::string> paths;
    std::vector<int> fd_direct, fd_buf;
    size_t align     = 1;
    size_t mem_align = 1;
    size_t chunk     = 0;
    int    qd        = 1;
    int    io_env = 0;
    bool   use_ring = false;

    std::vector<slot> slots;
    std::unique_ptr<pread_pool> pool;
#if defined(LLAMA_URING_SUPPORTED)
    std::unique_ptr<llama_uring> ring;
#endif
    std::vector<void *> owned;

    ~impl() {
        pool.reset();
        for (int fd : fd_direct) {
            if (fd != -1) {
                close(fd);
            }
        }
        for (int fd : fd_buf) {
            if (fd != -1) {
                close(fd);
            }
        }
        for (void * m : owned) {
            free(m);
        }
    }

    // O_DIRECT on every file at one alignment, or on none: a mixed set would make direct_ok() depend on the piece
    bool open_direct() {
        for (const auto & path : paths) {
            const int fd = open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
            if (fd == -1) {
                LLAMA_LOG_WARN("[par-load] cannot open '%s' with O_DIRECT (%s), reading through the page cache\n",
                        path.c_str(), strerror(errno));
                return false;
            }
            fd_direct.push_back(fd);
            bool known = false;
#if defined(STATX_DIOALIGN)
            // the reported memory alignment is often 4: tensors then read straight into host buffers
            struct statx sx;
            if (statx(fd, "", AT_EMPTY_PATH, STATX_DIOALIGN, &sx) == 0 && (sx.stx_mask & STATX_DIOALIGN) &&
                    sx.stx_dio_offset_align > 0) {
                align     = std::max<size_t>(align, sx.stx_dio_offset_align);
                mem_align = std::max<size_t>(mem_align, std::max<size_t>(sx.stx_dio_mem_align, 1));
                known     = true;
            }
#endif
            if (!known) {
                align     = std::max<size_t>(align, 512);
                mem_align = std::max<size_t>(mem_align, 512);
            }
        }
        // probe one aligned read per file; a device with 4 KiB logical blocks refuses 512
        void * probe = nullptr;
        if (posix_memalign(&probe, 4096, 4096) != 0) {
            return false;
        }
        bool ok = true;
        for (size_t i = 0; i < fd_direct.size() && ok; ++i) {
            for (;;) {
                if (pread(fd_direct[i], probe, align, 0) >= 0) {
                    break;
                }
                if (errno == EINVAL && align < 4096) {
                    align     = 4096;
                    mem_align = 4096;
                    continue;
                }
                LLAMA_LOG_WARN("[par-load] O_DIRECT reads of '%s' fail (%s), reading through the page cache\n",
                        paths[i].c_str(), strerror(errno));
                ok = false;
                break;
            }
        }
        free(probe);
        return ok;
    }

    void submit(int id) {
#if defined(LLAMA_URING_SUPPORTED)
        if (use_ring) {
            const slot & s = slots[id];
            if (!ring->prep_read(s.fd, s.buf, (unsigned) s.a_len, s.a_off, (uint64_t) id)) {
                GGML_ABORT("[par-load] io_uring submission ring is full");
            }
            return;
        }
#endif
        pool->submit(id);
    }

    // submits what was prepared and waits for at least one completion
    void wait(unsigned queued, std::vector<int> & out) {
        out.clear();
#if defined(LLAMA_URING_SUPPORTED)
        if (use_ring) {
            GGML_UNUSED(queued);
            // everything prepared and not yet taken by the kernel is submitted, so a refused submission is retried
            for (;;) {
                const unsigned pending = *ring->sq_tail - __atomic_load_n(ring->sq_head, __ATOMIC_ACQUIRE);
                if (ring->enter(pending, 1) >= 0) {
                    break;
                }
                if (errno != EAGAIN && errno != EBUSY) {
                    GGML_ABORT("[par-load] io_uring_enter failed: %s", strerror(errno));
                }
                std::this_thread::yield();
            }
            unsigned h = *ring->cq_head;
            const unsigned t = __atomic_load_n(ring->cq_tail, __ATOMIC_ACQUIRE);
            for (; h != t; ++h) {
                const io_uring_cqe & c = ring->cqes[h & *ring->cq_mask];
                slots[c.user_data].res = c.res;
                out.push_back((int) c.user_data);
            }
            __atomic_store_n(ring->cq_head, h, __ATOMIC_RELEASE);
            return;
        }
#endif
        GGML_UNUSED(queued);
        pool->wait(out);
    }

    // the rest of a short or failed read, through the page cache
    void finish_sync(const slot & sl, uint64_t need) {
        uint64_t got = 0;
        while (got < need) {
            const ssize_t r = pread(fd_buf[sl.file], sl.buf + got, need - got, (off_t) (sl.a_off + got));
            if (r < 0 && errno == EINTR) {
                continue;
            }
            if (r <= 0) {
                GGML_ABORT("[par-load] read of %llu bytes at offset %llu of '%s' failed: %s", (unsigned long long) need,
                        (unsigned long long) sl.a_off, paths[sl.file].c_str(), r == 0 ? "end of file" : strerror(errno));
            }
            got += (uint64_t) r;
        }
    }
};

std::unique_ptr<llama_par_reader> llama_par_reader::create(const std::vector<std::string> & paths, const llama_par_load_env & env) {
    auto r = std::unique_ptr<llama_par_reader>(new llama_par_reader());
    r->p = std::make_unique<impl>();
    impl & p = *r->p;
    p.paths = paths;
    p.chunk = env.chunk;
    p.qd    = std::max(1, env.n_inflight);
    for (const auto & path : paths) {
        const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd == -1) {
            LLAMA_LOG_WARN("[par-load] cannot open '%s' (%s), using the serial loader\n", path.c_str(), strerror(errno));
            return nullptr;
        }
        p.fd_buf.push_back(fd);
    }
    if (!env.direct || !p.open_direct()) {
        for (int fd : p.fd_direct) {
            close(fd);
        }
        p.fd_direct.clear();
        p.align     = 1;
        p.mem_align = 1;
    }
    p.slots.resize(p.qd);
    p.io_env = env.io;

#if defined(LLAMA_URING_SUPPORTED)
    if (env.io != 2) {
        unsigned n = 1;
        while (n < (unsigned) p.qd) {
            n <<= 1;
        }
        auto ring = std::make_unique<llama_uring>();
        if (ring->init(n)) {
            p.ring = std::move(ring);
        } else {
            LLAMA_LOG_WARN("[par-load] io_uring is unavailable (%s), using the pread pool\n", strerror(errno));
        }
    }
#endif
    return r;
}

llama_par_reader::~llama_par_reader() = default;

size_t llama_par_reader::align()      const { return p->align; }
size_t llama_par_reader::mem_align()  const { return p->mem_align; }
size_t llama_par_reader::chunk()      const { return p->chunk; }
int    llama_par_reader::n_stages()   const { return p->qd; }
size_t llama_par_reader::stage_size() const { return p->chunk + 2*p->align; }
const char * llama_par_reader::io_name() const { return p->use_ring ? "io_uring" : "pread pool"; }

bool llama_par_reader::direct_ok(uint64_t off, uint64_t len, const void * dst) const {
    const size_t a = p->align;
    return off % a == 0 && len % a == 0 && (uintptr_t) dst % p->mem_align == 0;
}

bool llama_par_reader::run(const std::vector<llama_par_piece> & pieces,
        const std::function<void(const llama_par_piece &, const uint8_t *, int)> & deliver,
        const std::function<void(int)> & reuse,
        const std::vector<uint8_t *> & stages_in,
        const std::function<bool(uint64_t)> & progress,
        bool deliver_mt) {
    impl & s = *p;
    // a thread-safe deliver runs on the pool workers: host copies, and the page faults of fresh destination
    // memory, then spread over all of them instead of the one thread reaping the ring
#if defined(LLAMA_URING_SUPPORTED)
    s.use_ring = s.ring && (s.io_env == 1 || (s.io_env == 0 && !deliver_mt));
#endif
    if (!s.use_ring && !s.pool) {
        s.pool = std::make_unique<pread_pool>(s.qd, &s.slots, s.align);
    }
    const bool post = !s.use_ring && deliver_mt;
    if (!s.use_ring) {
        s.pool->post = nullptr;
        if (post) {
            s.pool->post = [&](int id) {
                slot & sl = s.slots[id];
                const llama_par_piece & pc = pieces[sl.piece];
                const uint64_t head = pc.off - sl.a_off;
                const uint64_t need = head + (pc.dst ? pc.need : pc.len);
                if (sl.res < 0 || (uint64_t) sl.res < need) {
                    s.finish_sync(sl, need);
                }
                if (!pc.dst) {
                    deliver(pc, sl.buf + head, sl.stage);
                }
                sl.delivered = true;
            };
        }
    }
    const size_t a  = s.align;
    const int    qd = s.qd;

    const bool any_staged = std::any_of(pieces.begin(), pieces.end(), [](const llama_par_piece & pc) { return !pc.dst; });
    if (stages_in.empty() && any_staged && s.owned.empty()) {
        for (int i = 0; i < qd; ++i) {
            void * m = nullptr;
            if (posix_memalign(&m, std::max<size_t>(s.mem_align, 64), stage_size()) != 0) {
                GGML_ABORT("[par-load] cannot allocate a %zu-byte staging buffer", stage_size());
            }
            s.owned.push_back(m);
        }
    }
    std::vector<uint8_t *> stages = stages_in;
    if (stages.empty()) {
        for (void * m : s.owned) {
            stages.push_back((uint8_t *) m);
        }
    }
    for (auto & st : stages) {
        st = (uint8_t *) (((uintptr_t) st + s.mem_align - 1) & ~(uintptr_t) (s.mem_align - 1));
    }

    std::vector<int> free_slots, free_stages, done;
    for (int i = qd - 1; i >= 0; --i) {
        free_slots.push_back(i);
        free_stages.push_back(i);
    }
    std::vector<bool> stage_used(qd, false);

    size_t next = 0, inflight = 0, n_done = 0;
    bool   stop = false;
    while (n_done < pieces.size() && !(stop && inflight == 0)) {
        unsigned queued = 0;
        while (!stop && next < pieces.size() && !free_slots.empty()) {
            const llama_par_piece & pc = pieces[next];
            int stage = -1;
            if (!pc.dst) {
                if (free_stages.empty()) {
                    break;
                }
                stage = free_stages.back();
                free_stages.pop_back();
                if (stage_used[stage]) {
                    reuse(stage);
                }
                stage_used[stage] = true;
            }
            const int id = free_slots.back();
            free_slots.pop_back();
            slot & sl = s.slots[id];
            sl.piece = next;
            sl.stage = stage;
            sl.fd    = s.fd_direct.empty() ? s.fd_buf[pc.file] : s.fd_direct[pc.file];
            sl.file  = pc.file;
            if (pc.dst) {
                sl.a_off = pc.off;
                sl.a_len = pc.len;
                sl.buf   = pc.dst;
            } else {
                sl.a_off = pc.off & ~(uint64_t) (a - 1);
                sl.a_len = ((pc.off + pc.len + a - 1) & ~(uint64_t) (a - 1)) - sl.a_off;
                sl.buf   = stages[stage];
            }
            sl.res = 0;
            sl.delivered = false;
            s.submit(id);
            ++next;
            ++inflight;
            ++queued;
        }
        s.wait(queued, done);
        for (int id : done) {
            slot & sl = s.slots[id];
            const llama_par_piece & pc = pieces[sl.piece];
            const uint64_t head = pc.off - sl.a_off;
            const uint64_t need = head + (pc.dst ? pc.need : pc.len);
            if (!sl.delivered) {
                if (sl.res < 0 || (uint64_t) sl.res < need) {
                    s.finish_sync(sl, need);
                }
                if (!pc.dst) {
                    deliver(pc, sl.buf + head, sl.stage);
                }
            }
            if (!pc.dst) {
                free_stages.push_back(sl.stage);
            }
            free_slots.push_back(id);
            --inflight;
            ++n_done;
            if (!stop && progress && !progress(pc.dst ? pc.need : pc.len)) {
                stop = true;
            }
        }
    }
    if (s.pool) {
        s.pool->post = nullptr;
    }
    return !stop;
}

#else

struct llama_par_reader::impl {};

std::unique_ptr<llama_par_reader> llama_par_reader::create(const std::vector<std::string> &, const llama_par_load_env &) {
    return nullptr;
}
llama_par_reader::~llama_par_reader() = default;
size_t llama_par_reader::align()      const { return 1; }
size_t llama_par_reader::mem_align()  const { return 1; }
size_t llama_par_reader::chunk()      const { return 0; }
int    llama_par_reader::n_stages()   const { return 0; }
size_t llama_par_reader::stage_size() const { return 0; }
const char * llama_par_reader::io_name() const { return ""; }
bool llama_par_reader::direct_ok(uint64_t, uint64_t, const void *) const { return false; }
bool llama_par_reader::run(const std::vector<llama_par_piece> &,
        const std::function<void(const llama_par_piece &, const uint8_t *, int)> &,
        const std::function<void(int)> &, const std::vector<uint8_t *> &, const std::function<bool(uint64_t)> &, bool) {
    return false;
}

#endif

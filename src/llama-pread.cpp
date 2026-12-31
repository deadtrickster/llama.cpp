#include "llama-pread.h"

#include "llama-impl.h"

#include "ggml.h"

#include <algorithm>
#include <cinttypes>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifndef _WIN32
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace {

// LLAMA_LAZY_PREAD_IO: buffered (page cache only), direct (O_DIRECT whenever a bounce read can be
// built), auto (default: direct only for merged spans big enough to pay for a synchronous read)
enum class lazy_pread_io { buffered, direct, automatic };

lazy_pread_io lazy_pread_io_mode() {
    static const lazy_pread_io mode = [] {
        const char * e = std::getenv("LLAMA_LAZY_PREAD_IO");
        if (e && std::strcmp(e, "buffered") == 0) { return lazy_pread_io::buffered; }
        if (e && std::strcmp(e, "direct")    == 0) { return lazy_pread_io::direct; }
        return lazy_pread_io::automatic;
    }();
    return mode;
}

// auto goes O_DIRECT from this merged span up: below it the read is scattered single rows, and a
// warm page cache answers those faster than a synchronous direct read
constexpr size_t LAZY_PREAD_DIRECT_MIN = 64ull * 1024;

// the aligned bounce grows to this; a span larger than it is served buffered instead
constexpr size_t LAZY_PREAD_BOUNCE_MAX = 32ull * 1024 * 1024;

// per-thread scratch kept between gathers: a run staging vector and the aligned bounce are released
// (and made local to the gather instead) once they pass this, so one large gather does not keep its
// high-water mark on every thread that served it
size_t pread_scratch_cap_bytes() {
    static const size_t cap = [] {
        const char * e = std::getenv("LLAMA_PREAD_SCRATCH_MAX_MIB");
        const long mib = e != nullptr ? std::atol(e) : 4;
        return (size_t) std::max(0L, mib) << 20;
    }();
    return cap;
}

// LLAMA_PREAD_WILLNEED=1: before a gather reads its rows one by one, every buffered run is announced with
// POSIX_FADV_WILLNEED, so a cold page cache is filled by many reads in flight instead of one at a time
bool lazy_pread_willneed() {
    static const bool on = [] {
        const char * e = std::getenv("LLAMA_PREAD_WILLNEED");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
}

} // namespace

#ifdef _WIN32
const bool llama_pread_rows::SUPPORTED = false;
#else
const bool llama_pread_rows::SUPPORTED = true;

llama_pread_rows::~llama_pread_rows() {
    if (fd        != -1) { ::close(fd); }
    if (fd_direct != -1) { ::close(fd_direct); }
}

bool llama_pread_rows::set_weight(const std::string & path, enum ggml_type type_, int64_t ne0_, size_t base_offs_, int64_t n_rows_) {
    fd = ::open(path.c_str(), O_RDONLY);
    if (fd == -1) {
        LLAMA_LOG_ERROR("%s: failed to open '%s' for lazy pread reads: %s\n",
                __func__, path.c_str(), strerror(errno));
        return false;
    }

    struct stat st;
    if (::fstat(fd, &st) != 0) {
        LLAMA_LOG_ERROR("%s: failed to stat '%s': %s\n", __func__, path.c_str(), strerror(errno));
        ::close(fd);
        fd = -1;
        return false;
    }
    file_size = (size_t) st.st_size;

    // O_DIRECT is best-effort: a filesystem that refuses it (tmpfs) keeps the buffered path
    fd_direct = ::open(path.c_str(), O_RDONLY | O_DIRECT);
    if (fd_direct != -1) {
        struct stat st_d;
        align = (::fstat(fd_direct, &st_d) == 0 && st_d.st_blksize >= 512) ? (size_t) st_d.st_blksize : 512;
        if ((align & (align - 1)) != 0) {
            align = 512; // posix_memalign and O_DIRECT both want a power of two
        }
    }

    type      = type_;
    ne0       = ne0_;
    base_offs = base_offs_;
    row_bytes = ggml_row_size(type, ne0);
    n_rows    = n_rows_;

    LLAMA_LOG_INFO("%s: serving rows of %zu bytes (%s x %" PRId64 ") from '%s' at offset %zu (O_DIRECT %s, alignment %zu)\n",
            __func__, row_bytes, ggml_type_name(type), ne0, path.c_str(), base_offs,
            fd_direct != -1 ? "available" : "unavailable, buffered", align);
    return true;
}

static void pread_full(int fd, size_t offs, void * p, size_t len, const char * what) {
    size_t done = 0;
    while (done < len) {
        const ssize_t r = ::pread(fd, (uint8_t *) p + done, len - done, (off_t) (offs + done));
        if (r == -1) {
            if (errno == EINTR) {
                continue;
            }
            GGML_ABORT("%s: pread of %zu bytes at %zu failed: %s", what, len, offs, strerror(errno));
        }
        if (r == 0) {
            GGML_ABORT("%s: unexpected end of file at %zu of %zu bytes at %zu", what, done, len, offs);
        }
        done += (size_t) r;
    }
}

void llama_pread_rows::gather_f32(const int32_t * ids, size_t n, float * dst) {
    if (n == 0) {
        return;
    }

    // per-thread scratch: the ids' order
    thread_local std::vector<int32_t> ord;

    ord.resize(n);
    for (size_t i = 0; i < n; ++i) {
        if (ids[i] < 0 || (int64_t) ids[i] >= n_rows) {
            GGML_ABORT("%s: row id %d is outside the table of %zu rows", __func__, ids[i], (size_t) n_rows);
        }
        ord[i] = (int32_t) i;
    }
    std::sort(ord.begin(), ord.end(), [&](int32_t a, int32_t b) { return ids[a] < ids[b]; });
    gather_sorted(ids, ord.data(), 0, n, dst);
}

// positions ord[i0..i1) of a gather whose order is sorted by row id: each distinct row is read once
void llama_pread_rows::gather_sorted(const int32_t * ids, const int32_t * ord, size_t i0, size_t n, float * dst) {
    // the same dequantizer the CPU get_rows kernel uses, so the floats match a resident gather bit for bit
    // (F32 has no to_float in the traits table - a row copy is the dequantization there)
    const ggml_to_float_t to_float = ggml_get_type_traits(type)->to_float;
    auto emit_row = [&](const void * src, float * dst_row) {
        if (to_float) {
            to_float(src, dst_row, ne0);
        } else {
            GGML_ASSERT(ggml_row_size(type, ne0) == (size_t) ne0 * sizeof(float));
            std::memcpy(dst_row, src, row_bytes);
        }
    };

    // per-thread scratch: staging for merged runs and the aligned O_DIRECT bounce, both bounded in bytes:
    // a span past the cap gets a buffer of its own for this gather, freed when it ends
    const size_t scratch_cap = pread_scratch_cap_bytes();
    thread_local std::vector<uint8_t> runbuf_tl;
    // freed at thread exit: the prefetch and split gathers run on short-lived threads
    struct bounce_buf {
        uint8_t * p   = nullptr;
        size_t    cap = 0;
        ~bounce_buf() { free(p); }
    };
    thread_local bounce_buf bb;
    uint8_t * & bounce     = bb.p;
    size_t    & bounce_cap = bb.cap;
    if (runbuf_tl.capacity() > scratch_cap) {
        std::vector<uint8_t>().swap(runbuf_tl);
    }
    if (bounce_cap > scratch_cap) {
        free(bounce);
        bounce     = nullptr;
        bounce_cap = 0;
    }
    std::vector<uint8_t> runbuf_local;
    bounce_buf bounce_local;

    const lazy_pread_io io_mode = lazy_pread_io_mode();

    if (lazy_pread_willneed() && io_mode != lazy_pread_io::direct) {
        const size_t page = 4096;
        size_t       hint_lo = 0, hint_hi = 0; // the pending page span, merged while runs touch it
        for (size_t k = i0; k < n; ++k) {
            if (k > i0 && ids[ord[k]] == ids[ord[k - 1]]) {
                continue;
            }
            const size_t offs = base_offs + (size_t) ids[ord[k]] * row_bytes;
            const size_t lo = offs & ~(page - 1), hi = (offs + row_bytes + page - 1) & ~(page - 1);
            if (hint_hi != 0 && lo <= hint_hi) {
                hint_hi = std::max(hint_hi, hi);
                continue;
            }
            if (hint_hi != 0) {
                posix_fadvise(fd, (off_t) hint_lo, (off_t) (hint_hi - hint_lo), POSIX_FADV_WILLNEED);
            }
            hint_lo = lo;
            hint_hi = hi;
        }
        if (hint_hi != 0) {
            posix_fadvise(fd, (off_t) hint_lo, (off_t) (hint_hi - hint_lo), POSIX_FADV_WILLNEED);
        }
    }

    size_t i = i0;
    while (i < n) {
        // one read covers a run of consecutive table rows; later positions of a repeated row are
        // copied from the same slice, so each distinct row is read at most once
        const int32_t r0    = ids[ord[i]];
        int32_t       last  = r0;
        size_t        j     = i;
        while (j < n) {
            const int32_t r = ids[ord[j]];
            if (r == last)     { ++j; continue; }
            if (r == last + 1) { last = r; ++j; continue; }
            break;
        }

        const size_t offs = base_offs + (size_t) r0 * row_bytes;
        const size_t len  = ((size_t) last - (size_t) r0 + 1) * row_bytes;

        // the aligned span around [offs, offs+len) on the O_DIRECT fd, when one applies
        bool   direct   = fd_direct != -1
            && (io_mode == lazy_pread_io::direct
                || (io_mode == lazy_pread_io::automatic && len >= LAZY_PREAD_DIRECT_MIN));
        size_t a_offs = 0;
        size_t a_len  = 0;
        if (direct) {
            a_offs = offs & ~(align - 1);
            a_len  = std::min((offs + len + align - 1) & ~(align - 1), file_size) - a_offs;
            // a tail block the file cannot return whole, or a span past the bounce cap: buffered
            if (a_len % 512 != 0 || a_len > LAZY_PREAD_BOUNCE_MAX) {
                direct = false;
            }
        }
        uint8_t * bounce_use = bounce;
        size_t    bounce_cap_use = bounce_cap;
        if (direct && a_len > scratch_cap) {
            bounce_use     = bounce_local.p;
            bounce_cap_use = bounce_local.cap;
        }
        if (direct && bounce_cap_use < a_len) {
            void * p = nullptr;
            if (posix_memalign(&p, align, a_len) != 0 || p == nullptr) {
                direct = false; // stay on the buffered path rather than fail the read
            } else {
                if (a_len > scratch_cap) {
                    free(bounce_local.p);
                    bounce_local.p   = (uint8_t *) p;
                    bounce_local.cap = a_len;
                } else {
                    free(bounce);
                    bounce     = (uint8_t *) p;
                    bounce_cap = a_len;
                }
                bounce_use     = (uint8_t *) p;
                bounce_cap_use = a_len;
            }
        }

        std::vector<uint8_t> & runbuf = len > scratch_cap ? runbuf_local : runbuf_tl;

        // a single row read once is dequantized straight into its place in dst, no second staging
        if (!direct && j - i == 1) {
            runbuf.resize(len);
            pread_full(fd, offs, runbuf.data(), len, "llama_pread_rows");
            emit_row(runbuf.data(), dst + (size_t) ord[i] * ne0);
            if (&runbuf == &runbuf_local) {
                std::vector<uint8_t>().swap(runbuf_local);
            }
            i = j;
            continue;
        }

        uint8_t *   span     = nullptr; // holds the file span at span + span_pad
        size_t      span_pad = 0;

        if (direct) {
            span_pad = offs - a_offs;
            pread_full(fd_direct, a_offs, bounce_use, a_len, "llama_pread_rows");
            span = bounce_use;
        } else {
            runbuf.resize(len);
            pread_full(fd, offs, runbuf.data(), len, "llama_pread_rows");
            span = runbuf.data();
        }

        for (size_t k = i; k < j; ++k) {
            const size_t in_span = span_pad + ((size_t) ids[ord[k]] - (size_t) r0) * row_bytes;
            emit_row(span + in_span, dst + (size_t) ord[k] * ne0);
        }
        if (&runbuf == &runbuf_local) {
            std::vector<uint8_t>().swap(runbuf_local);
        }

        i = j;
    }
    if (runbuf_tl.capacity() > scratch_cap) {
        std::vector<uint8_t>().swap(runbuf_tl);
    }
    if (bb.cap > scratch_cap) {
        free(bb.p);
        bb.p   = nullptr;
        bb.cap = 0;
    }
}

#endif

#ifdef _WIN32

// SUPPORTED is false there, so nothing calls these; the mmap lazy path stays in place
llama_pread_rows::~llama_pread_rows() = default;

bool llama_pread_rows::set_weight(const std::string & /*path*/, size_t /*base_offs*/, size_t /*row_bytes*/, int64_t /*n_rows*/) {
    return false;
}

void llama_pread_rows::gather(const int32_t * /*ids*/, size_t /*n*/, void * /*dst*/) {
    GGML_ABORT("%s: not supported on this platform", __func__);
}

#endif

void llama_pread_rows::gather_f32_par(const int32_t * ids, size_t n, float * dst) {
    static const int n_threads = [] {
        const char * e = std::getenv("LLAMA_PLE_GATHER_THREADS");
        return e ? std::max(1, std::atoi(e)) : 1;
    }();
    // LLAMA_PLE_GATHER_SORTED=N (default off): one sort, then N threads over contiguous ranges of distinct rows,
    // so no row is read twice and each thread reads ascending offsets
    static const int n_sorted = [] {
        const char * e = std::getenv("LLAMA_PLE_GATHER_SORTED");
        return e ? std::max(1, std::atoi(e)) : 1;
    }();
#ifndef _WIN32
    if (n_sorted > 1 && n >= 1024) {
        std::vector<int32_t> ord(n);
        for (size_t i = 0; i < n; ++i) {
            if (ids[i] < 0 || (int64_t) ids[i] >= n_rows) {
                GGML_ABORT("%s: row id %d is outside the table of %zu rows", __func__, ids[i], (size_t) n_rows);
            }
            ord[i] = (int32_t) i;
        }
        std::sort(ord.begin(), ord.end(), [&](int32_t a, int32_t b) { return ids[a] < ids[b]; });
        std::vector<size_t> cut(n_sorted + 1, n);
        cut[0] = 0;
        for (int t = 1; t < n_sorted; ++t) {
            size_t c = std::max(cut[t - 1], (size_t) t * n / n_sorted);
            while (c > 0 && c < n && ids[ord[c]] == ids[ord[c - 1]]) {
                ++c;
            }
            cut[t] = c;
        }
        std::vector<std::thread> th;
        for (int t = 1; t < n_sorted; ++t) {
            if (cut[t] < cut[t + 1]) {
                th.emplace_back([this, ids, &ord, &cut, t, dst] { gather_sorted(ids, ord.data(), cut[t], cut[t + 1], dst); });
            }
        }
        gather_sorted(ids, ord.data(), cut[0], cut[1], dst);
        for (auto & x : th) {
            x.join();
        }
        return;
    }
#endif
    if (n_threads == 1 || n < 1024) {
        gather_f32(ids, n, dst);
        return;
    }
    std::vector<std::thread> th;
    const size_t per = (n + n_threads - 1) / n_threads;
    for (int t = 1; t < n_threads; ++t) {
        const size_t a = t * per, b = std::min(n, a + per);
        if (a < b) {
            th.emplace_back([this, ids, dst, a, b] { gather_f32(ids + a, b - a, dst + a * ne0); });
        }
    }
    gather_f32(ids, std::min(n, per), dst);
    for (auto & t : th) {
        t.join();
    }
}

size_t llama_pread_prefetch_spare_cap_bytes() {
    static const size_t cap = [] {
        const char * e = std::getenv("LLAMA_PLE_PREFETCH_SPARE_MIB");
        const long mib = e != nullptr ? std::atol(e) : 16;
        return (size_t) std::max(0L, mib) << 20;
    }();
    return cap;
}

size_t llama_pread_prefetch_jobs_cap_bytes() {
    static const size_t cap = [] {
        const char * e = std::getenv("LLAMA_PLE_PREFETCH_JOBS_MIB");
        const long mib = e != nullptr ? std::atol(e) : 64;
        return (size_t) std::max(0L, mib) << 20;
    }();
    return cap;
}

int llama_pread_prefetch::mode() {
    static const int m = [] {
        const char * e = std::getenv("LLAMA_PLE_PREFETCH_NEXT");
        return e ? std::atoi(e) : 0;
    }();
    return m;
}

llama_pread_prefetch::~llama_pread_prefetch() {
    for (auto & j : jobs) {
        if (j->th.joinable()) {
            j->th.join();
        }
    }
}

void llama_pread_prefetch::finish(job & j) {
    if (j.th.joinable()) {
        j.th.join();
    }
}

static size_t llama_pread_job_bytes(const std::vector<int32_t> & ids, const std::vector<float> & rows) {
    return ids.capacity() * sizeof(int32_t) + rows.capacity() * sizeof(float);
}

void llama_pread_prefetch::note_bytes() {
    const size_t now = jobs_bytes + spare_bytes;
    pub_bytes.store(now, std::memory_order_relaxed);
    if (now > pub_peak.load(std::memory_order_relaxed)) {
        pub_peak.store(now, std::memory_order_relaxed);
    }
}

std::unique_ptr<llama_pread_prefetch::job> llama_pread_prefetch::new_job(size_t n_ids) {
    const size_t n_rows = n_ids * (size_t) ne0;
    size_t best = spare.size();
    for (size_t i = 0; i < spare.size(); ++i) {
        const size_t cap = spare[i]->rows.capacity();
        if (cap >= n_rows && spare[i]->ids.capacity() >= n_ids && (best == spare.size() || cap < spare[best]->rows.capacity())) {
            best = i;
        }
    }
    if (best == spare.size()) {
        return std::make_unique<job>();
    }
    std::unique_ptr<job> j = std::move(spare[best]);
    spare_bytes -= llama_pread_job_bytes(j->ids, j->rows);
    spare[best] = std::move(spare.back());
    spare.pop_back();
    note_bytes();
    return j;
}

void llama_pread_prefetch::retire(size_t i) {
    std::unique_ptr<job> j = std::move(jobs[i]);
    jobs.erase(jobs.begin() + i);
    finish(*j);
    j->started = false;
    j->ids.clear();
    j->rows.clear();
    jobs_bytes -= j->bytes;
    j->bytes = 0;
    note_bytes();

    const size_t b = llama_pread_job_bytes(j->ids, j->rows);
    // retained spares are bounded in bytes, not by a high-water mark of the largest job ever seen: a
    // job too large to keep is freed here and the next such ubatch allocates fresh
    const size_t spare_cap = llama_pread_prefetch_spare_cap_bytes();
    if (b > spare_cap) {
        return;
    }
    // the smallest go first, the retired job too if it is the smallest
    while (!spare.empty() && (spare.size() >= 8 || spare_bytes + b > spare_cap)) {
        size_t smallest = 0;
        for (size_t k = 1; k < spare.size(); ++k) {
            if (spare[k]->rows.capacity() < spare[smallest]->rows.capacity()) {
                smallest = k;
            }
        }
        if (spare[smallest]->rows.capacity() >= j->rows.capacity()) {
            note_bytes();
            return;
        }
        spare_bytes -= llama_pread_job_bytes(spare[smallest]->ids, spare[smallest]->rows);
        spare[smallest] = std::move(spare.back());
        spare.pop_back();
        note_bytes();
    }
    if (spare.capacity() == 0) {
        spare.reserve(8);
    }
    spare_bytes += b;
    spare.push_back(std::move(j));
    note_bytes();
}

void llama_pread_prefetch::announce(int32_t seq, int32_t p0, const std::vector<int32_t> & ids, int64_t n) {
    GGML_ASSERT(ids.size() == (size_t) n * n_per_pos);
    const int32_t p1 = p0 + (int32_t) n;

    // a queued range of seq that disagrees with these ids where they overlap is stale
    for (size_t i = 0; i < jobs.size();) {
        job & j = *jobs[i];
        bool stale = false;
        const int32_t o0 = std::max(j.p0, p0), o1 = std::min(j.p1, p1);
        if (j.seq == seq && o0 < o1) {
            stale = std::memcmp(j.ids.data() + (size_t) (o0 - j.p0) * n_per_pos, ids.data() + (size_t) (o0 - p0) * n_per_pos,
                                (size_t) (o1 - o0) * n_per_pos * sizeof(int32_t)) != 0;
        }
        if (stale) {
            retire(i);
            continue;
        }
        ++i;
    }

    // positions already queued are not read twice
    int32_t start = p0;
    for (bool moved = true; moved;) {
        moved = false;
        for (const auto & j : jobs) {
            if (j->seq == seq && j->p0 <= start && j->p1 > start) {
                start = j->p1;
                moved = true;
            }
        }
    }
    // and the new job stops where a queued one starts
    int32_t end = p1;
    for (const auto & j : jobs) {
        if (j->seq == seq && j->p0 > start && j->p0 < end) {
            end = j->p0;
        }
    }
    if (start >= end) {
        return;
    }

    // a bounded queue: at most 8 jobs and a cap in bytes. A job that does not fit even in an empty
    // queue is not announced and its ubatch falls back to a synchronous gather.
    const size_t need_ids  = (size_t) (end - start) * n_per_pos;
    const size_t need_rows = need_ids * (size_t) ne0;
    const size_t need      = need_ids * sizeof(int32_t) + need_rows * sizeof(float);
    const size_t jobs_cap  = llama_pread_prefetch_jobs_cap_bytes();
    while (!jobs.empty() && (jobs.size() >= 8 || jobs_bytes + need > jobs_cap)) {
        retire(0);
    }
    if (jobs_bytes + need > jobs_cap) {
        return;
    }

    auto j = new_job(need_ids);
    j->seq = seq;
    j->p0  = start;
    j->p1  = end;
    j->ids.assign(ids.begin() + (size_t) (start - p0) * n_per_pos, ids.begin() + (size_t) (end - p0) * n_per_pos);
    // counted from the capacity the job actually holds, so a larger spare reused for a smaller announce
    // does not escape the byte cap
    j->bytes = j->ids.capacity() * sizeof(int32_t) + std::max(j->rows.capacity(), need_rows) * sizeof(float);
    jobs_bytes += j->bytes;
    jobs.push_back(std::move(j));
    note_bytes();
}

void llama_pread_prefetch::launch() {
    for (auto & jp : jobs) {
        job & j = *jp;
        if (j.started) {
            continue;
        }
        j.started = true;
        const size_t had = j.bytes;
        j.rows.resize(j.ids.size() * ne0);
        j.bytes = llama_pread_job_bytes(j.ids, j.rows);
        if (j.bytes > had) {
            jobs_bytes += j.bytes - had;
        } else if (j.bytes < had) {
            jobs_bytes -= had - j.bytes;
        }
        j.th = std::thread([this, &j] { src.gather_f32(j.ids.data(), j.ids.size(), j.rows.data()); });
    }
    note_bytes();
}

void llama_pread_prefetch::take(int32_t seq, const int32_t * pos, int64_t n, const int32_t * ids,
                                float * dst, std::vector<int32_t> & miss, const float ** direct, int64_t * t_wait_us) {
    miss.clear();
    *direct = nullptr;
    *t_wait_us = 0;

    const size_t row_f = (size_t) n_per_pos * ne0;
    job * cur   = nullptr;
    job * first = nullptr;
    bool contiguous = true;
    for (int64_t k = 0; k < n; ++k) {
        const int32_t p = pos[k];
        if (!cur || p < cur->p0 || p >= cur->p1) {
            // a job not started yet is not run here: its whole range would be read inline
            cur = nullptr;
            for (auto & j : jobs) {
                if (j->seq == seq && j->started && p >= j->p0 && p < j->p1) {
                    cur = j.get();
                    break;
                }
            }
            if (cur) {
                const int64_t t0 = ggml_time_us();
                finish(*cur);
                *t_wait_us += ggml_time_us() - t0;
            }
        }
        const size_t off = cur ? (size_t) (p - cur->p0) * n_per_pos : 0;
        if (!cur || std::memcmp(cur->ids.data() + off, ids + k * n_per_pos, n_per_pos * sizeof(int32_t)) != 0) {
            miss.push_back((int32_t) k);
            contiguous = false;
            continue;
        }
        if (k == 0) {
            first = cur;
        } else if (cur != first || p != pos[k - 1] + 1) {
            contiguous = false;
        }
    }

    // one job holds every row in ubatch order: hand its buffer over without copying
    if (contiguous && first) {
        *direct = first->rows.data() + (size_t) (pos[0] - first->p0) * row_f;
        return;
    }

    cur = nullptr;
    size_t mi = 0;
    for (int64_t k = 0; k < n; ++k) {
        if (mi < miss.size() && miss[mi] == k) {
            ++mi;
            continue;
        }
        const int32_t p = pos[k];
        if (!cur || p < cur->p0 || p >= cur->p1) {
            for (auto & j : jobs) {
                if (j->seq == seq && j->started && p >= j->p0 && p < j->p1) {
                    cur = j.get();
                    break;
                }
            }
        }
        std::memcpy(dst + k * row_f, cur->rows.data() + (size_t) (p - cur->p0) * row_f, row_f * sizeof(float));
    }
}

void llama_pread_prefetch::release(int32_t seq, int32_t pos_end) {
    for (size_t i = 0; i < jobs.size();) {
        if (jobs[i]->seq == seq && jobs[i]->p1 <= pos_end) {
            retire(i);
            continue;
        }
        ++i;
    }
}

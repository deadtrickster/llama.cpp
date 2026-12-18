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

    // per-thread scratch: the ids' order, staging for merged runs, and the aligned O_DIRECT bounce
    thread_local std::vector<int32_t> ord;
    thread_local std::vector<uint8_t> runbuf;
    thread_local uint8_t * bounce     = nullptr;
    thread_local size_t    bounce_cap = 0;

    ord.resize(n);
    for (size_t i = 0; i < n; ++i) {
        if (ids[i] < 0 || (int64_t) ids[i] >= n_rows) {
            GGML_ABORT("%s: row id %d is outside the table of %zu rows", __func__, ids[i], (size_t) n_rows);
        }
        ord[i] = (int32_t) i;
    }
    std::sort(ord.begin(), ord.end(), [&](int32_t a, int32_t b) { return ids[a] < ids[b]; });

    const lazy_pread_io io_mode = lazy_pread_io_mode();

    if (lazy_pread_willneed() && io_mode != lazy_pread_io::direct) {
        const size_t page = 4096;
        size_t       hint_lo = 0, hint_hi = 0; // the pending page span, merged while runs touch it
        for (size_t k = 0; k < n; ++k) {
            if (k > 0 && ids[ord[k]] == ids[ord[k - 1]]) {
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

    size_t i = 0;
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
        if (direct && bounce_cap < a_len) {
            void * p = nullptr;
            if (posix_memalign(&p, align, a_len) != 0 || p == nullptr) {
                direct = false; // stay on the buffered path rather than fail the read
            } else {
                free(bounce);
                bounce     = (uint8_t *) p;
                bounce_cap = a_len;
            }
        }

        // a single row read once is dequantized straight into its place in dst, no second staging
        if (!direct && j - i == 1) {
            runbuf.resize(len);
            pread_full(fd, offs, runbuf.data(), len, "llama_pread_rows");
            emit_row(runbuf.data(), dst + (size_t) ord[i] * ne0);
            i = j;
            continue;
        }

        uint8_t *   span     = nullptr; // holds the file span at span + span_pad
        size_t      span_pad = 0;

        if (direct) {
            span_pad = offs - a_offs;
            pread_full(fd_direct, a_offs, bounce, a_len, "llama_pread_rows");
            span = bounce;
        } else {
            runbuf.resize(len);
            pread_full(fd, offs, runbuf.data(), len, "llama_pread_rows");
            span = runbuf.data();
        }

        for (size_t k = i; k < j; ++k) {
            const size_t in_span = span_pad + ((size_t) ids[ord[k]] - (size_t) r0) * row_bytes;
            emit_row(span + in_span, dst + (size_t) ord[k] * ne0);
        }

        i = j;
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

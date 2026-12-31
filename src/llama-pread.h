#pragma once

#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <atomic>
#include <string>

// Row source for lazy tensors when the model file is not mmapped: a gather reads only the rows a
// batch needs, straight from the GGUF with pread. A merged span large enough goes through O_DIRECT
// with an aligned bounce buffer, so it does not push the page cache into RAM the GTT needs; small
// scattered rows stay buffered, where the page cache is the win.
// pread is positional and read-only, so one source serves every gathering thread; the sort order,
// the run staging and the bounce buffer are per-thread scratch.
struct llama_pread_rows {
    static const bool SUPPORTED; // pread(2) is available (POSIX); Windows keeps the mmap lazy path

    ~llama_pread_rows();

    // the table's rows are the n_rows spans of ggml_row_size(type, ne0) bytes starting at base_offs
    // in `path`. opens the buffered fd and, best-effort, one with O_DIRECT. false when the file cannot be opened.
    bool set_weight(const std::string & path, enum ggml_type type, int64_t ne0, size_t base_offs, int64_t n_rows);

    // n table rows into dst as floats (n * ne0): row i of dst is table row ids[i], dequantized with the
    // same type_traits.to_float the CPU get_rows kernel uses, so a pread gather is bit-identical to
    // ggml_get_rows on a resident table. aborts on an I/O error: a row that cannot be read cannot be
    // served any other way either.
    void gather_f32(const int32_t * ids, size_t n, float * dst);

    // the same gather split over LLAMA_PLE_GATHER_THREADS threads (default 1): more reads in flight on a
    // cold page cache; each row is still dequantized alone, so the floats are the same
    void gather_f32_par(const int32_t * ids, size_t n, float * dst);

private:
    void gather_sorted(const int32_t * ids, const int32_t * ord, size_t i0, size_t i1, float * dst);

    int    fd        = -1; // buffered
    int    fd_direct = -1; // O_DIRECT, -1 when the platform or the filesystem refuses
    size_t align     = 0;  // O_DIRECT alignment
    size_t file_size = 0;

    enum ggml_type type = GGML_TYPE_F32;
    int64_t ne0       = 0;
    size_t  base_offs = 0;
    size_t  row_bytes = 0;
    int64_t n_rows    = 0;
};

#include <memory>
#include <thread>
#include <vector>

// host byte caps of the PLE row prefetch: queued jobs and the spares kept between ubatches
size_t llama_pread_prefetch_spare_cap_bytes();
size_t llama_pread_prefetch_jobs_cap_bytes();

// LLAMA_PLE_PREFETCH_NEXT=1: rows of positions announced ahead (llama_ple_hint) are gathered on a
// worker while the current ubatch's graph runs. A ubatch takes a position's rows only when its own
// ids equal the announced ones, so the floats handed over are the same gather of the same ids.
struct llama_pread_prefetch {
    explicit llama_pread_prefetch(llama_pread_rows & src, int64_t ne0, int64_t n_per_pos)
        : src(src), ne0(ne0), n_per_pos(n_per_pos) {}
    ~llama_pread_prefetch();

    // 1 = on, 2 = on and every take is checked against a synchronous gather; 0 = off
    static int mode();

    // queue the rows of positions [p0, p0 + n) of seq, ids n * n_per_pos; positions already queued are dropped
    void announce(int32_t seq, int32_t p0, const std::vector<int32_t> & ids, int64_t n);

    // start the queued gathers; called once the current ubatch's inputs are in place
    void launch();

    // rows for ubatch token k at pos[k] (seq), ids[k * n_per_pos ...]: fills dst rows of matching
    // positions, sets miss to the token indices that did not match. *direct is set to a buffer holding all
    // n rows in order when one job covers them contiguously (dst then untouched), valid until release()
    void take(int32_t seq, const int32_t * pos, int64_t n, const int32_t * ids, float * dst,
              std::vector<int32_t> & miss, const float ** direct, int64_t * t_wait_us);

    // drop jobs of seq that end at or before pos_end
    void release(int32_t seq, int32_t pos_end);

    // host bytes held at most: the queued jobs and the spares are capped in bytes
    size_t bytes_max(int64_t n_pos) const {
        const size_t one = (size_t) n_pos * (size_t) n_per_pos * ((size_t) ne0 * sizeof(float) + sizeof(int32_t));
        const size_t raw = 10*one;
        const size_t cap = llama_pread_prefetch_jobs_cap_bytes() + llama_pread_prefetch_spare_cap_bytes();
        return raw < cap ? raw : cap;
    }

    // observation for the cap test
    size_t spare_bytes_now() const { return spare_bytes; }
    size_t jobs_bytes_now()  const { return jobs_bytes; }
    // [pool-gauges] bytes held now and the high-water mark, read from another thread
    size_t bytes_now()      const { return pub_bytes.load(std::memory_order_relaxed); }
    size_t peak_bytes_now() const { return pub_peak.load(std::memory_order_relaxed); }

private:
    struct job {
        int32_t seq = 0, p0 = 0, p1 = 0;
        std::vector<int32_t> ids;
        std::vector<float>   rows;
        std::thread          th;
        bool                 started = false;
        size_t               bytes = 0; // capacity bytes accounted in jobs_bytes
    };

    void finish(job & j); // waits for a started gather
    void note_bytes();

    // a job for n_ids ids: a finished one whose buffers hold them if there is one
    std::unique_ptr<job> new_job(size_t n_ids);
    // finishes jobs[i] and keeps it for its buffers
    void retire(size_t i);

    llama_pread_rows & src;
    int64_t ne0;
    int64_t n_per_pos;
    std::vector<std::unique_ptr<job>> jobs;

    // finished jobs, at most 8 and capped in bytes, so steady ubatches allocate no rows
    std::vector<std::unique_ptr<job>> spare;
    size_t spare_bytes = 0;
    size_t jobs_bytes  = 0;
    std::atomic<size_t> pub_bytes{0};
    std::atomic<size_t> pub_peak{0};
};

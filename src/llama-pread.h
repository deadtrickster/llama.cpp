#pragma once

#include "ggml.h"

#include <cstddef>
#include <cstdint>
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

private:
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

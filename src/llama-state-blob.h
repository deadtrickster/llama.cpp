#pragma once

#include "llama.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

// [wear] an index over a whole single-sequence state blob (llama_state_seq_get_data_ext, no flags), so a window of
// it can be written as llama_state_seq_get_data_span would have written it from the live sequence. A store that
// names rows by the hash of those bytes then dedups a state that left its seat against the rows it already holds.

struct llama_state_blob_cursor {
    const uint8_t * data = nullptr;
    size_t          size = 0;
    size_t          off  = 0;

    template <typename T>
    T get() {
        T v;
        need(sizeof(T));
        std::memcpy(&v, data + off, sizeof(T));
        off += sizeof(T);
        return v;
    }

    void skip(uint64_t n) {
        need(n);
        off += n;
    }

    void need(uint64_t n) const {
        if (n > size - off) {
            throw std::runtime_error("state blob ends inside a section");
        }
    }
};

// one llama_kv_cache section: its framing, and where each cell's meta and each layer's rows are
struct llama_state_blob_kv {
    uint32_t n_stream   = 0;
    int32_t  strm       = -1; // the stream holding the sequence's rows, -1 when it holds none
    uint32_t cell_count = 0;

    std::vector<llama_pos> pos;      // per cell, in blob order
    std::vector<size_t>    meta_off; // per cell, plus one past the last
    std::vector<uint32_t>  by_pos;   // cell indices in ascending position order, ties in blob order

    size_t data_hdr = 0; // v_trans, n_layer, n_rot_k, n_rot_v

    struct block {
        size_t   hdr_off  = 0;
        size_t   hdr_len  = 0;
        size_t   rows_off = 0;
        uint64_t row      = 0; // bytes per cell, or per element when transposed
        uint32_t n_el     = 0; // > 0: transposed, n_el elements of `row` bytes per cell
    };

    std::vector<block> blocks;
};

struct llama_state_blob_section {
    bool   kv  = false;
    size_t off = 0;
    size_t len = 0;

    llama_state_blob_kv rows;
};

struct llama_state_blob {
    const uint8_t * data = nullptr;
    size_t          size = 0;

    // in blob order; the non-row ones, concatenated, are the PARTIAL_ONLY state
    std::vector<llama_state_blob_section> sections;

    // parses a llama_kv_cache section at the cursor. n_v: the layers with a value tensor
    void add_kv(llama_state_blob_cursor & c, bool has_ext, uint32_t n_v);

    // a section with no rows, already walked by its owner from `off` to the cursor
    void add_opaque(size_t off, size_t end);

    // visit: called with each piece of the span in order instead of copying, when not null
    // rows [r0, r1) of each row section's list for [p0, p1), as llama_kv_cache::state_write_span_rows slices it
    size_t span(llama_pos p0, llama_pos p1, uint32_t r0, uint32_t r1, uint8_t * dst, size_t cap,
                void (*visit)(void * ud, const uint8_t * p, size_t n) = nullptr, void * ud = nullptr) const;
    // the most rows any row section holds in [p0, p1)
    uint32_t n_rows(llama_pos p0, llama_pos p1) const;
    size_t partial(uint8_t * dst, size_t cap) const;
};

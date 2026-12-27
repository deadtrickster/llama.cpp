#include "llama-state-blob.h"

#include "llama-context.h"
#include "llama-ext.h"
#include "llama-impl.h"
#include "llama-kv-cells.h"
#include "llama-memory.h"

#include <algorithm>
#include <functional>
#include <memory>

void llama_state_blob::add_kv(llama_state_blob_cursor & c, bool has_ext, uint32_t n_v) {
    llama_state_blob_section sec;
    sec.kv  = true;
    sec.off = c.off;

    auto & kv = sec.rows;

    kv.n_stream = c.get<uint32_t>();

    for (uint32_t s = 0; s < kv.n_stream; ++s) {
        const uint32_t n = c.get<uint32_t>();

        if (n == 0) {
            continue;
        }
        if (kv.strm >= 0) {
            throw std::runtime_error("state blob holds one sequence in two streams");
        }

        kv.strm       = (int32_t) s;
        kv.cell_count = n;

        kv.pos.resize(n);
        kv.meta_off.resize(n + 1);

        for (uint32_t i = 0; i < n; ++i) {
            kv.meta_off[i] = c.off;
            kv.pos[i]      = c.get<llama_pos>();

            const uint32_t n_seq_id = c.get<uint32_t>();

            c.skip((has_ext ? sizeof(llama_kv_cell_ext) : 0) + (uint64_t) n_seq_id * sizeof(llama_seq_id));
        }
        kv.meta_off[n] = c.off;

        kv.data_hdr = c.off;

        const uint32_t v_trans = c.get<uint32_t>();
        const uint32_t n_layer = c.get<uint32_t>();
        c.skip(2 * sizeof(uint32_t)); // n_rot_k, n_rot_v

        const auto rows = [&](uint32_t n_el) {
            llama_state_blob_kv::block b;
            b.hdr_off = c.off;
            c.skip(sizeof(int32_t)); // type
            if (n_el == 0) {
                b.row = c.get<uint64_t>();
            } else {
                b.row  = c.get<uint32_t>();
                b.n_el = c.get<uint32_t>();
            }
            b.hdr_len  = c.off - b.hdr_off;
            b.rows_off = c.off;
            c.skip((uint64_t) n * b.row * std::max<uint32_t>(1, b.n_el));
            kv.blocks.push_back(b);
        };

        for (uint32_t il = 0; il < n_layer; ++il) {
            rows(0);
        }
        for (uint32_t il = 0; il < n_v; ++il) {
            rows(v_trans ? 1 : 0);
        }
    }

    kv.by_pos.resize(kv.cell_count);
    for (uint32_t i = 0; i < kv.cell_count; ++i) {
        kv.by_pos[i] = i;
    }
    std::stable_sort(kv.by_pos.begin(), kv.by_pos.end(), [&](uint32_t a, uint32_t b) { return kv.pos[a] < kv.pos[b]; });

    sec.len = c.off - sec.off;
    sections.push_back(std::move(sec));
}

void llama_state_blob::add_opaque(size_t off, size_t end) {
    llama_state_blob_section sec;
    sec.off = off;
    sec.len = end - off;
    sections.push_back(std::move(sec));
}

namespace {

struct blob_out {
    uint8_t * dst = nullptr;
    size_t    cap = 0;
    size_t    n   = 0;

    void (*visit)(void * ud, const uint8_t * p, size_t n) = nullptr;
    void * ud = nullptr;

    void put(const void * p, size_t len) {
        if (visit != nullptr) {
            visit(ud, static_cast<const uint8_t *>(p), len);
        } else if (dst != nullptr) {
            if (len > cap - n) {
                throw std::runtime_error("span buffer too small");
            }
            std::memcpy(dst + n, p, len);
        }
        n += len;
    }
};

} // namespace

// the bytes llama_kv_cache::state_write_span_rows writes: the sequence's own stream first, cells in position order
size_t llama_state_blob::span(llama_pos p0, llama_pos p1, uint32_t r0, uint32_t r1, uint8_t * dst, size_t cap,
        void (*visit)(void * ud, const uint8_t * p, size_t n), void * ud) const {
    blob_out out { dst, cap, 0, visit, ud };

    for (const auto & sec : sections) {
        if (!sec.kv) {
            continue;
        }

        const auto & kv = sec.rows;

        out.put(&kv.n_stream, sizeof(kv.n_stream));

        const auto w0 = std::lower_bound(kv.by_pos.begin(), kv.by_pos.end(), p0,
                [&](uint32_t i, llama_pos p) { return kv.pos[i] < p; });
        const auto w1 = std::lower_bound(w0, kv.by_pos.end(), p1,
                [&](uint32_t i, llama_pos p) { return kv.pos[i] < p; });

        const size_t n_win = (size_t) (w1 - w0);
        const auto   lo    = w0 + (std::ptrdiff_t) std::min<size_t>(r0, n_win);
        const auto   hi    = w0 + (std::ptrdiff_t) std::min<size_t>(r1, n_win);

        const uint32_t n = kv.strm >= 0 ? (uint32_t) (hi - lo) : 0;
        const uint32_t zero = 0;

        for (uint32_t s = 0; s < kv.n_stream; ++s) {
            if (s > 0 || n == 0) {
                out.put(&zero, sizeof(zero));
                continue;
            }

            out.put(&n, sizeof(n));

            // runs of consecutive cells are one piece: a pool seat's cells usually are
            const auto runs = [&](const std::function<void(uint32_t, uint32_t)> & fn) {
                for (auto it = lo; it != hi;) {
                    auto end = it + 1;
                    while (end != hi && *end == *(end - 1) + 1) {
                        ++end;
                    }
                    fn(*it, (uint32_t) (end - it));
                    it = end;
                }
            };

            runs([&](uint32_t c0, uint32_t nc) {
                out.put(data + kv.meta_off[c0], kv.meta_off[c0 + nc] - kv.meta_off[c0]);
            });

            out.put(data + kv.data_hdr, 4 * sizeof(uint32_t));

            for (const auto & b : kv.blocks) {
                out.put(data + b.hdr_off, b.hdr_len);

                const uint32_t n_el = std::max<uint32_t>(1, b.n_el);

                for (uint32_t j = 0; j < n_el; ++j) {
                    const size_t base = b.rows_off + (size_t) j * kv.cell_count * b.row;

                    runs([&](uint32_t c0, uint32_t nc) {
                        out.put(data + base + (size_t) c0 * b.row, (size_t) nc * b.row);
                    });
                }
            }
        }
    }

    return out.n;
}

uint32_t llama_state_blob::n_rows(llama_pos p0, llama_pos p1) const {
    uint32_t res = 0;

    for (const auto & sec : sections) {
        if (!sec.kv || sec.rows.strm < 0) {
            continue;
        }

        const auto & kv = sec.rows;

        const auto w0 = std::lower_bound(kv.by_pos.begin(), kv.by_pos.end(), p0,
                [&](uint32_t i, llama_pos p) { return kv.pos[i] < p; });
        const auto w1 = std::lower_bound(w0, kv.by_pos.end(), p1,
                [&](uint32_t i, llama_pos p) { return kv.pos[i] < p; });

        res = std::max(res, (uint32_t) (w1 - w0));
    }

    return res;
}

size_t llama_state_blob::partial(uint8_t * dst, size_t cap) const {
    blob_out out { dst, cap, 0 };

    for (const auto & sec : sections) {
        if (!sec.kv) {
            out.put(data + sec.off, sec.len);
        }
    }

    return out.n;
}

llama_state_blob * llama_state_blob_init(llama_context * ctx, const uint8_t * src, size_t size) {
    // the partial state must not reach the rows, or the row sections would be part of it too
    if (ctx == nullptr || src == nullptr || !ctx->state_seq_span_supported() || ctx->state_seq_partial_has_rows()) {
        return nullptr;
    }

    auto blob = std::make_unique<llama_state_blob>();
    blob->data = src;
    blob->size = size;

    llama_state_blob_cursor c { src, size, 0 };

    try {
        c.skip(sizeof(uint32_t) + sizeof(llama_seq_id)); // io_magic, seq_id
        blob->add_opaque(0, c.off);

        if (!ctx->get_memory()->state_blob_index(c, *blob)) {
            return nullptr;
        }
        if (c.off != size) {
            throw std::runtime_error("state blob has bytes past its last section");
        }
    } catch (const std::exception & err) {
        LLAMA_LOG_WARN("%s: cannot index the state blob: %s\n", __func__, err.what());
        return nullptr;
    }

    return blob.release();
}

void llama_state_blob_free(llama_state_blob * blob) {
    delete blob;
}

size_t llama_state_blob_get_size_span(const llama_state_blob * blob, llama_pos p0, llama_pos p1) {
    return llama_state_blob_get_size_span_rows(blob, p0, p1, 0, UINT32_MAX);
}

size_t llama_state_blob_get_size_span_rows(const llama_state_blob * blob, llama_pos p0, llama_pos p1, uint32_t r0, uint32_t r1) {
    return blob->span(p0, p1, r0, r1, nullptr, 0);
}

uint32_t llama_state_blob_n_rows(const llama_state_blob * blob, llama_pos p0, llama_pos p1) {
    return blob->n_rows(p0, p1);
}

size_t llama_state_blob_get_data_span(const llama_state_blob * blob, uint8_t * dst, size_t size, llama_pos p0, llama_pos p1) {
    return llama_state_blob_get_data_span_rows(blob, dst, size, p0, p1, 0, UINT32_MAX);
}

size_t llama_state_blob_get_data_span_rows(const llama_state_blob * blob, uint8_t * dst, size_t size,
        llama_pos p0, llama_pos p1, uint32_t r0, uint32_t r1) {
    try {
        return blob->span(p0, p1, r0, r1, dst, size);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_state_blob_visit_span(const llama_state_blob * blob, llama_pos p0, llama_pos p1,
        void (*visit)(void * ud, const uint8_t * p, size_t n), void * ud) {
    return llama_state_blob_visit_span_rows(blob, p0, p1, 0, UINT32_MAX, visit, ud);
}

size_t llama_state_blob_visit_span_rows(const llama_state_blob * blob, llama_pos p0, llama_pos p1, uint32_t r0, uint32_t r1,
        void (*visit)(void * ud, const uint8_t * p, size_t n), void * ud) {
    return blob->span(p0, p1, r0, r1, nullptr, 0, visit, ud);
}

llama_pos llama_state_blob_pos_max(const llama_state_blob * blob) {
    llama_pos res = -1;
    for (const auto & sec : blob->sections) {
        for (const llama_pos p : sec.rows.pos) {
            res = std::max(res, p);
        }
    }
    return res;
}

size_t llama_state_blob_get_size_partial(const llama_state_blob * blob) {
    return blob->partial(nullptr, 0);
}

size_t llama_state_blob_get_data_partial(const llama_state_blob * blob, uint8_t * dst, size_t size) {
    try {
        return blob->partial(dst, size);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: %s\n", __func__, err.what());
        return 0;
    }
}

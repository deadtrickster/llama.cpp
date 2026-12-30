#pragma once

#include "llama.h"
#include "llama-graph.h"
#include "llama-recycle.h"

#include <array>
#include <atomic>
#include <map>
#include <shared_mutex>
#include <initializer_list>
#include <algorithm>
#include <memory>
#include <functional>
#include <string>
#include <vector>

struct llama_ubatch;

class llama_batch_allocr;

class llama_io_write_i;
class llama_io_read_i;

struct llama_state_blob;
struct llama_state_span_rows;
struct llama_state_blob_cursor;

struct llama_memory_params {
    // kv cache
    ggml_type type_k;
    ggml_type type_v;

    // use full-size SWA cache
    bool swa_full;

    llama_context_type ctx_type;

    llama_memory_t mem_other;

    // only simulate the memory allocations
    bool no_alloc;
};

// the tensor contexts and backend buffers of a memory instance
// with no_alloc, dummy buffers are attached instead of allocating the tensor data, so the memory use can still be measured
struct llama_memory_bufs {
    explicit llama_memory_bufs(bool no_alloc) : no_alloc(no_alloc) {}

    // allocate the tensors of ctx on buft, or attach a dummy buffer if no_alloc is set
    // returns the buffer, for logging
    ggml_backend_buffer_t emplace(ggml_context_ptr ctx, ggml_backend_buffer_type_t buft, const char * name);

    // the memory used by the tensors: the buffer sizes, or the simulated sizes if no_alloc is set
    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

    // allocate a single ctx buffer - for the memory instances that keep their own buffer layout
    static ggml_backend_buffer_ptr alloc_buf(ggml_context * ctx, ggml_backend_buffer_type_t buft, bool no_alloc, const char * name);

    // [grow] as alloc_buf, with the buffer's address range reserved for `reserve` bytes: a buffer type that can grow
    // maps what the context holds now and keeps the rest for a later resize (see ggml_backend_buft_alloc_buffer_reserved)
    static ggml_backend_buffer_ptr alloc_buf_reserved(ggml_context * ctx, ggml_backend_buffer_type_t buft, bool no_alloc, size_t reserve, const char * name);

    bool empty() const { return bufs.empty(); }

    auto begin()       { return bufs.begin(); }
    auto end()         { return bufs.end();   }
    auto begin() const { return bufs.begin(); }
    auto end()   const { return bufs.end();   }

    std::vector<std::pair<ggml_context_ptr, ggml_backend_buffer_ptr>> bufs;

    const bool no_alloc;
};

enum llama_memory_status {
    LLAMA_MEMORY_STATUS_SUCCESS = 0,
    LLAMA_MEMORY_STATUS_NO_UPDATE,
    LLAMA_MEMORY_STATUS_FAILED_PREPARE,
    LLAMA_MEMORY_STATUS_FAILED_COMPUTE,
};

// helper function for combining the status of two memory contexts
// useful for implementing hybrid memory types (e.g. iSWA)
llama_memory_status llama_memory_status_combine(llama_memory_status s0, llama_memory_status s1);

// helper function for checking if a memory status indicates a failure
bool llama_memory_status_is_fail(llama_memory_status status);

// the interface for managing the memory context during batch processing
// this interface is implemented per memory type. see:
//   - llama_kv_cache_context
//   - llama_kv_cache_iswa_context
//   ...
//
// the only method that should mutate the memory and the memory context is llama_memory_i::apply()
struct llama_memory_context_i {
    virtual ~llama_memory_context_i() = default;

    // one is made and dropped per decode, and per memory update: recycled, see llama-recycle.h
    static void * operator new(size_t size) { return llama_recycle_alloc(size); }
    static void   operator delete(void * ptr, size_t size) { llama_recycle_free(ptr, size); }

    // consume the current ubatch from the context and proceed to the next one
    // return false if we are done
    virtual bool next() = 0;

    // apply the memory state for the current ubatch to the memory object
    // return false on failure
    virtual bool apply() = 0;

    // get the current ubatch
    virtual const llama_ubatch & get_ubatch() const = 0;

    // get the status of the memory context - used for error handling and checking if any updates would be applied
    virtual llama_memory_status get_status() const = 0;
};

using llama_memory_context_ptr = std::unique_ptr<llama_memory_context_i>;

// general concept of LLM memory
// the KV cache is a type of LLM memory, but there can be other types
// [pool] the free cells of a composite memory: the minimum over its parts that know (-1 = unknown)
static inline int64_t llama_memory_min_cells_free(std::initializer_list<int64_t> parts) {
    int64_t res = -1;
    for (const int64_t p : parts) {
        if (p < 0) {
            continue;
        }
        res = res < 0 ? p : std::min(res, p);
    }
    return res;
}

// [draft-price] the cells one sequence holds in a composite memory: the maximum over its parts that know
// (-1 = unknown). Every part writes its own count into the state and checks it against its own cells, so a
// caller sizing room for a blob has to fit the deepest one: too much room costs bytes, too little the state
static inline int64_t llama_memory_max_cells_known(std::initializer_list<int64_t> parts) {
    int64_t res = -1;
    for (const int64_t p : parts) {
        if (p < 0) {
            continue;
        }
        res = res < 0 ? p : std::max(res, p);
    }
    return res;
}

// [pool] the resize reports of the parts of a composite memory, each under a tag and in brackets (a part is
// itself a list of key=value pairs, so it needs delimiting). Empty parts are dropped: a part that did not run
// contributes nothing, which is why a composite SNAPSHOTs its parts as it calls them rather than reading them
// live - read live, a part that was skipped, or re-run by a rollback, would report some other resize.
// `refused` marks the composite's own outcome, which no single part owns.
static inline std::string llama_memory_resize_report_join(std::initializer_list<std::pair<const char *, std::string>> parts, bool refused) {
    std::string res;
    for (const auto & [tag, part] : parts) {
        if (part.empty()) {
            continue;
        }
        if (!res.empty()) {
            res += ' ';
        }
        res += tag;
        res += '[';
        res += part;
        res += ']';
    }
    if (refused) {
        if (!res.empty()) {
            res += ' ';
        }
        res += "refused=1";
    }
    return res;
}

// [stream] bumped before a sequence's cells change, so a reader on another thread can tell its read went stale.
// Sequences share a counter modulo its size: a collision only costs a reader a retry
struct llama_memory_epoch {
    std::atomic<uint64_t>                  all{0};
    std::array<std::atomic<uint64_t>, 256> seq{};

    void bump(llama_seq_id s) {
        if (s < 0) {
            all.fetch_add(1);
        } else {
            seq[(uint32_t) s % seq.size()].fetch_add(1);
        }
    }
    uint64_t get(llama_seq_id s) const {
        return all.load() + (s < 0 ? 0 : seq[(uint32_t) s % seq.size()].load());
    }
};

struct llama_memory_i {
    llama_memory_epoch epoch;
    // [stream] held shared by a plan read on another thread, exclusive while the buffers are resized
    std::shared_mutex  layout_mtx;

    // notified by llama_memory_seq_rm/keep/cp when a sequence stops holding its memory, so the context can drop
    // the device copy it keeps for that sequence (LLAMA_STATE_SEQ_FLAGS_ON_DEVICE). seq_id < 0: every sequence
    std::function<void(llama_seq_id)> on_seq_gone;
    // every sequence except seq_id kept (llama_memory_seq_keep)
    std::function<void(llama_seq_id)> on_seq_kept;

    // this callback is used to filter out layers that should not be included in the cache
    using layer_filter_cb = std::function<bool(int32_t il)>;

    // this callback is used to specify which layers should reuse memory from other layers
    // return negative value to indicate that the layer il should not reuse memory
    using layer_reuse_cb = std::function<int32_t(int32_t il)>;

    using layer_share_cb = std::function<int32_t(int32_t il)>;

    virtual ~llama_memory_i() = default;

    // split the input batch into a set of ubatches and verify that they can fit into the cache
    // return a context object containing the ubatches and memory state required to process them
    // check the llama_memory_context_i::get_status() for the result
    // embd_all: keep all the tokens of a sequence in one ubatch (all tokens are output, or the attention is non-causal)
    virtual llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) = 0;

    // simulate full cache, used for allocating worst-case compute buffers
    virtual llama_memory_context_ptr init_full() = 0;

    // prepare for any pending memory updates, such as shifts, copies, etc.
    // status == LLAMA_MEMORY_STATUS_NO_UPDATE if there is nothing to update
    virtual llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) = 0;

    // getters
    virtual bool get_can_shift() const = 0;

    // [seq-max] the number of sequence ids this memory is sized for (the ceiling). Growing allocates
    // room for the new ids; shrinking requires every id being dropped to hold nothing. Returns false
    // and leaves the memory exactly as it was when the request cannot be honoured: an unsupported
    // memory type, a non-unified attention cache (one stream per id), a live sequence above the new
    // ceiling, or an allocation failure.
    virtual bool seq_max_resize(uint32_t n_seq_max) { GGML_UNUSED(n_seq_max); return false; }

    // [seq-max] bytes, per buffer type, that seq_max_resize(n_seq_max) would ADD: the per-sequence
    // state this memory holds, exact. Growth only - a shrink frees and reports nothing.
    virtual std::map<ggml_backend_buffer_type_t, size_t> seq_max_cost(uint32_t n_seq_max) const { GGML_UNUSED(n_seq_max); return {}; }

    // [pool] the number of KV cells this memory holds (the pool). Growing allocates room for the new
    // cells; shrinking keeps every live cell, packed toward the front when they would not fit where
    // they are, and is refused when there are more live cells than the new size holds. Returns false
    // and leaves the memory exactly as it was when the request cannot be honoured: an unsupported
    // memory type, a non-unified attention cache, a pending position shift, or an allocation failure.
    // A memory with no cells (recurrent state) returns true and does nothing.
    virtual bool n_ctx_resize(uint32_t n_ctx) { GGML_UNUSED(n_ctx); return false; }

    // [pool] bytes, per buffer type, that n_ctx_resize(n_ctx) would ADD: the KV rows of the new
    // cells, exact. Growth only - a shrink frees and reports nothing.
    virtual std::map<ggml_backend_buffer_type_t, size_t> n_ctx_cost(uint32_t n_ctx) const { GGML_UNUSED(n_ctx); return {}; }

    // [pool] what the last n_ctx_resize() did, as one key=value line of phase timings in ms. The library's own
    // INFO never reaches a server running quieter than --verbose (common/log.cpp drops it), and a resize is the
    // one event whose cost the caller has to see: this is how it gets there. "" when nothing has been resized.
    // A composite concatenates its parts, each tagged with the cache that made them.
    virtual std::string n_ctx_resize_report() const { return ""; }

    // [pool] KV cells this memory can still place, as the memory itself counts them: size minus used, the
    // minimum over every cell-backed cache it is made of (a composite is only as free as its fullest part).
    // -1: this memory has no token cells to speak of (recurrent state) - the caller keeps its own count.
    // This is the truth the server's pool accounting must derive from, not compute beside: every pool
    // failure of 2026-09-17/18 was two bookkeepings disagreeing (see tools/server/POOL-SCHEDULER.md).
    virtual int64_t n_cells_free() const { return -1; }

    // [draft-price] the cells this memory holds for one sequence: the number a state blob written for it names as
    // its cell_count, so a caller can size a context before reading the blob instead of being refused after it.
    // The maximum over the parts that know; -1 when none does (recurrent state) or the id is not one.
    virtual int64_t seq_n_cells(llama_seq_id seq_id) const {
        GGML_UNUSED(seq_id);

        return -1;
    }

    // [pool] for a dry run of the compute graph only: the full-memory context reports at most n_kv
    // cells (0 = every cell), so the compute buffers can be sized as if the pool were smaller without
    // reallocating it. Never set while a batch is in flight; reset to 0 after the dry run.
    virtual void set_n_kv_limit(uint32_t n_kv) { GGML_UNUSED(n_kv); }

    //
    // ops
    //

    // [layer-yield] the cells of these sequences belong to a paused graph: a slot search that would move them, or
    // reuse one that a row of the paused ubatch still sees (its first position per sequence is pos_min), fails or
    // looks elsewhere. Empty to release
    virtual void set_pinned_seqs(const std::vector<llama_seq_id> & seqs, const std::vector<llama_pos> & pos_min) {
        GGML_UNUSED(seqs);
        GGML_UNUSED(pos_min);
    }

    // if data == true, the data buffers will also be cleared together with the metadata
    virtual void clear(bool data) = 0;

    virtual bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) = 0;
    virtual void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) = 0;
    virtual void seq_keep(llama_seq_id seq_id) = 0;
    virtual void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) = 0;
    virtual void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) = 0;

    virtual llama_pos seq_pos_min(llama_seq_id seq_id) const = 0;
    virtual llama_pos seq_pos_max(llama_seq_id seq_id) const = 0;

    virtual std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const = 0;

    // [mem-plan] the heap the module holds beside its buffers, per cell (the cells' bookkeeping): a plan that sizes
    // a pool from memory counts it as the cells' host cost
    virtual size_t memory_host_bytes() const { return 0; }

    // number of layers whose K/V are in the --kv-offload-dir file
    virtual uint32_t n_layers_in_file() const { return 0; }

    //
    // state write/read
    //

    virtual void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const = 0;
    virtual void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) = 0;

    // a position window over the row-addressable part of the state. Every wrapper must override and forward
    // these - iswa, dsa, dsa_iswa, msa, hybrid, hybrid_idx, hybrid_iswa: one that forgets leaves the base
    // answer, so every model reports "not supported" and the store skips silently.

    // the cells of seq_id with absolute position in [p0, p1), in ascending POSITION order, read back without
    // emptying the destination. state_write() orders by cell and clears it, so a store can neither share bytes
    // across pools nor assemble a sequence from pieces. A backend with no rows aborts, so probe this flag first.
    virtual bool state_span_supported() const { return false; }

    // whether state_write(STATE_PARTIAL_ONLY) reaches the rows. A store keeping rows and partial state apart can
    // install both only if they are disjoint: with a sliding window the partial state IS the window's own rows.
    // True by default, which costs the caller the optimisation and never the answer.
    virtual bool state_partial_has_rows() const { return true; }

    // n row runs (see llama_state_span_rows), run i into ios[i], with one walk of the cells. Every row cache slices
    // its own row list of the run's window, so each part of a run holds at most r1 - r0 rows
    virtual void state_write_span_rows(llama_io_write_i * const * ios, const llama_state_span_rows * spans, uint32_t n, llama_seq_id seq_id) const {
        GGML_UNUSED(ios);
        GGML_UNUSED(spans);
        GGML_UNUSED(n);
        GGML_UNUSED(seq_id);

        GGML_ABORT("%s: state spans are not supported by this memory backend", __func__);
    }

    // rows of seq_id in each window [p0 + i*win, p0 + (i+1)*win): counts[i] is raised to this memory's count,
    // so a wrapper's answer is the max over its row parts. The caller zeroes counts
    virtual void state_span_n_rows(llama_seq_id seq_id, llama_pos p0, llama_pos win, uint32_t n, uint32_t * counts) const {
        GGML_UNUSED(seq_id);
        GGML_UNUSED(p0);
        GGML_UNUSED(win);
        GGML_UNUSED(n);
        GGML_UNUSED(counts);

        GGML_ABORT("%s: state spans are not supported by this memory backend", __func__);
    }

    // the whole window [p0, p1): rows [0, UINT32_MAX)
    void state_write_span(llama_io_write_i & io, llama_seq_id seq_id, llama_pos p0, llama_pos p1) const;

    // n consecutive whole windows [p0 + i*win, p0 + (i+1)*win), window i into ios[i]
    void state_write_spans(llama_io_write_i * const * ios, uint32_t n, llama_seq_id seq_id, llama_pos p0, llama_pos win) const;

    // [wear] walk this memory's section of a whole single-sequence blob in state_write() order, recording where the
    // rows are, so a window of a state that left its seat can be written as a span. false: not walkable
    virtual bool state_blob_index(llama_state_blob_cursor & c, llama_state_blob & out) const {
        GGML_UNUSED(c);
        GGML_UNUSED(out);

        return false;
    }

    virtual void state_read_span(llama_io_read_i & io, llama_seq_id seq_id) {
        GGML_UNUSED(io);
        GGML_UNUSED(seq_id);

        GGML_ABORT("%s: state spans are not supported by this memory backend", __func__);
    }
};

using llama_memory_ptr = std::unique_ptr<llama_memory_i>;

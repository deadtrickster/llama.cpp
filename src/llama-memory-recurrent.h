#pragma once

#include "llama-batch.h"
#include "llama-graph.h"
#include "llama-memory.h"

#include <map>
#include <set>
#include <vector>

//
// llama_memory_recurrent
//

// TODO: extract the cache state used for graph computation into llama_memory_recurrent_context_i
//       see the implementation of llama_kv_cache_context_i for an example how to do it
class llama_memory_recurrent : public llama_memory_i {
public:
    llama_memory_recurrent(
            const llama_model & model,
                         bool   no_alloc,
                    ggml_type   type_r,
                    ggml_type   type_s,
                         bool   offload,
                     uint32_t   mem_size,
                     uint32_t   n_seq_max,
                     uint32_t   n_rs_seq,
                         bool   rs_replay,
        const layer_filter_cb & filter);

    ~llama_memory_recurrent() = default;

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    void clear(bool data) override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    llama_pos seq_pos_min(llama_seq_id seq_id) const override;
    llama_pos seq_pos_max(llama_seq_id seq_id) const override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    bool prepare(const llama_ubatch_vec & ubatches);

    // find a contiguous slot of memory cells and emplace the ubatch there
    bool find_slot(const llama_ubatch & ubatch);

    void set_pinned_seqs(const std::vector<llama_seq_id> & seqs, const std::vector<llama_pos> & pos_min) override;
    bool has_pinned() const { return !pinned_seqs.empty(); }

    // whether any recurrent layer is resident in this cache. a cache built with every layer
    // filtered out (the glm5next MTP draft context) holds no r_l/s_l and behaves like plain
    // position bookkeeping; every restriction that protects recurrent state is lifted for it.
    bool has_state() const;

    bool get_can_shift() const override;

    // [seq-max] grow or shrink the number of cells (= sequence ids), keeping every live state
    bool seq_max_resize(uint32_t n_seq_max) override;
    std::map<ggml_backend_buffer_type_t, size_t> seq_max_cost(uint32_t n_seq_max) const override;

    // [pool] no KV cells here: a resize is a no-op that succeeds, and costs nothing
    bool n_ctx_resize(uint32_t n_ctx) override { GGML_UNUSED(n_ctx); return true; }

    // state write/load

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    bool state_blob_index(llama_state_blob_cursor & c, llama_state_blob & out) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;

    // one row per sequence, not per token: what the partial state carries is this sequence's slot and nothing
    // else, so it cannot overlap a group of token rows. see llama_memory_i::state_partial_has_rows()
    bool state_partial_has_rows() const override { return false; }

    uint32_t head = 0; // the location where the batch will be placed in the cache (see find_slot())
    uint32_t size = 0; // total number of cells, shared across all sequences
    uint32_t used = 0; // used cells (i.e. at least one seq_id)

    // number of recurrent-state snapshots per seq for rollback; tensors are widened to (1 + n_rs_seq) groups
    uint32_t n_rs_seq = 0;

    // per-seq rollback index
    std::vector<uint32_t> rs_idx;

    // deferred commit: keep one state plane plus the inputs of the last ubatch, replay the accepted part in the next ubatch
    bool rs_replay = false;

    void set_rs_idx(llama_seq_id seq_id, uint32_t idx);

    // computed before each graph build
    uint32_t n = 0;

    // first zero-ed state
    int32_t rs_z = -1;

    // [layer-yield] see set_pinned_seqs
    std::vector<llama_seq_id> pinned_seqs;
    // keep: cells that must not move or be copied (the pinned sequences' cells)
    bool find_slot_impl(const llama_ubatch & ubatch, const std::vector<int32_t> * keep = nullptr);

    // TODO: optimize for recurrent state needs
    struct mem_cell {
        llama_pos pos  = -1;
        int32_t   src  = -1; // used to know where states should be copied from
        int32_t   src0 = -1; // like src, but only used when setting the inputs (allowing to copy once)
        int32_t   tail = -1;

        // largest rollback whose snapshot the last ubatch guarantees: a ubatch of n <= n_rs_seq + 1 tokens
        // writes snapshots 0..n-1, a longer one only guarantees the final state (ggml_ssm_scan)
        uint32_t rs_max = 0;

        // rs_replay: valid tokens in the pending rows, and the pending tokens the current ubatch replays
        uint32_t rs_pend = 0;
        uint32_t rs_rep  = 0;

        std::set<llama_seq_id> seq_id;

        bool has_seq_id(const llama_seq_id & id) const {
            return seq_id.find(id) != seq_id.end();
        }

        bool is_empty() const {
            return seq_id.empty();
        }

        bool is_same_seq(const mem_cell & other) const {
            return seq_id == other.seq_id;
        }
    };

    std::vector<mem_cell> cells;

    // prepare()'s copy of cells and find_slot()'s refcounts, kept for their capacity
    std::vector<mem_cell> prepare_cells;
    std::vector<int32_t>  refcounts_buf;

    // per layer
    std::vector<ggml_tensor *> r_l;
    std::vector<ggml_tensor *> s_l;
    // a second conv history that must stay replicated across devices, so it cannot share the r row
    std::vector<ggml_tensor *> p_l;
    // rs_replay pending gdn inputs: k, v, and the gates then the betas
    std::vector<ggml_tensor *> spk_l;
    std::vector<ggml_tensor *> spv_l;
    std::vector<ggml_tensor *> spgb_l;

    // [in-pass checkpoint] one row per slot: the r, s and PLE rows of a cell as a decode passed a requested
    // position (llama_snapshot_request). state_write reads slot snap_sel instead of the live cell when it is >= 0
    std::vector<ggml_tensor *> snap_r_l;
    std::vector<ggml_tensor *> snap_s_l;
    std::vector<ggml_tensor *> snap_p_l;
    std::vector<llama_pos>     snap_pos;
    int32_t                    snap_sel = -1;

    // allocates the n slots a decode asked for, next to each layer's state, growing the plane when a decode asks
    // for more; false if they cannot be allocated, leaving none
    bool snap_alloc(int32_t n);
    // frees the planes: the columns belong to the decode that took them, nothing of them outlives the checkpoint
    void snap_free();
    // the bytes the snapshot planes hold right now, 0 before the first snapshot is requested
    size_t snap_bytes() const { return snap_bytes_raw; }

    // a memory with no recurrent layer (an MTP draft) holds only cell positions: >= 0 writes them as this
    llama_pos pos_override = -1;
    bool has_layers() const { return !is_empty(); }

private:
    std::vector<std::pair<ggml_context_ptr, ggml_backend_buffer_ptr>> snap_bufs;
    int32_t snap_cap       = 0; // columns the planes have now
    size_t  snap_bytes_raw = 0; // bytes those planes map

    //const llama_model & model;
    const llama_hparams & hparams;

    uint32_t n_seq_max = 1; // [seq-max] == size; both move together in seq_max_resize()

    // [seq-max] per layer, the buffer type its state BELONGS on (the constructor's placement). A resize
    // rebuilds there; when it cannot even rebuild the previous size there it falls back to host memory,
    // and the next resize tries the preferred placement again - so the fallback is transient
    std::vector<ggml_backend_buffer_type_t> buft_pref_l;

    // ggml contexts for the RS cache along with the allocated backend buffers:
    llama_memory_bufs ctxs_bufs;

    // true if no layers - can happen if the layer filter removes all layers
    bool is_empty() const;

    size_t total_size() const;

    size_t size_r_bytes() const;
    size_t size_s_bytes() const;
    size_t size_p_bytes() const;

    void state_write_meta(llama_io_write_i & io, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges, llama_seq_id seq_id = -1) const;
    // `store` is the dtype the r, s and PLE rows are written in - f32 leaves them alone, bf16 halves that stream,
    // f8_e4m3 quarters it. A reader takes the dtype from each section's own tag
    // snap >= 0 reads the r, s and PLE rows from that snapshot slot; the pending rows stay the live cell's
    void state_write_data(llama_io_write_i & io, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges, ggml_type store, int32_t snap = -1) const;

    bool state_read_meta(llama_io_read_i & io, uint32_t cell_count, llama_seq_id dest_seq_id = -1);
    bool state_read_data(llama_io_read_i & io, uint32_t cell_count);

    void state_clear(llama_seq_id seq_id, uint32_t cell_head, uint32_t cell_count);
};

class llama_memory_recurrent_context : public llama_memory_context_i {
public:
    // used for errors
    llama_memory_recurrent_context(llama_memory_status status);

    // used to create a full-cache or update context
    llama_memory_recurrent_context(
            llama_memory_recurrent * mem);

    // used to create a batch processing context from a batch
    llama_memory_recurrent_context(
            llama_memory_recurrent * mem,
            llama_ubatch_vec ubatches);

    virtual ~llama_memory_recurrent_context();

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    llama_memory_status  get_status() const override;
    const llama_ubatch & get_ubatch() const override;

    //
    // llama_memory_recurrent_context specific API
    //

    uint32_t get_n_rs() const;
    uint32_t get_head() const;
    int32_t  get_rs_z() const;
    uint32_t get_size() const;
    bool     get_rs_in_place() const; // every state of the ubatch is read from its own cell

    ggml_tensor * get_r_l(int32_t il) const;
    ggml_tensor * get_s_l(int32_t il) const;
    ggml_tensor * get_p_l(int32_t il) const;
    ggml_tensor * get_spk_l (int32_t il) const;
    ggml_tensor * get_spv_l (int32_t il) const;
    ggml_tensor * get_spgb_l(int32_t il) const;
    ggml_tensor * get_snap_r_l(int32_t il) const;
    ggml_tensor * get_snap_s_l(int32_t il) const;
    ggml_tensor * get_snap_p_l(int32_t il) const;

    int32_t s_copy(int i) const;

    bool     get_rs_replay() const;
    bool     get_rs_snapshots() const; // rollback keeps per-seq snapshots: the states are never in place
    uint32_t get_rs_rep(int i) const; // pending tokens replayed by ubatch seq i

private:
    const llama_memory_status status;

    llama_memory_recurrent * mem;

    size_t i_next = 0;

    llama_ubatch_vec ubatches;

    //
    // data needed for building the compute graph for the current ubatch:
    // TODO: extract all the state like `head` and `n` here
    //

    const bool is_full = false;
};

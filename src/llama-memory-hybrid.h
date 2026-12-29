#pragma once

#include "llama-batch.h"
#include "llama-graph.h"
#include "llama-kv-cache.h"
#include "llama-memory.h"
#include "llama-memory-recurrent.h"

#include <memory>
#include <vector>

//
// llama_memory_hybrid
//

// utilizes instances of llama_memory_recurrent and llama_kv_cache to
//   support models where each layer may be either attention-based or recurrent

class llama_memory_hybrid : public llama_memory_i {
public:
    llama_memory_hybrid(
        const llama_model & model,
                     bool   no_alloc,
                            /* attn */
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                 uint32_t   kv_size,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
                            /* recurrent */
                ggml_type   type_r,
                ggml_type   type_s,
                 uint32_t   rs_size,
                            /* common */
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
                     bool   rs_replay,
                     bool   offload,
                     bool   unified,
                            /* layer filters */
    const layer_filter_cb & filter_attn = nullptr,
    const layer_filter_cb & filter_recr = nullptr,
                            /* optional indexer key cache; absent unless filter_idx */
    const layer_filter_cb & filter_idx  = nullptr,
                ggml_type   type_idx    = GGML_TYPE_F16,
                            /* --kv-vmm, for the caches this memory owns: a grow of the pool reaches them through
                               here, and a wrapper that drops the flag leaves both on the copy path silently */
                     bool   vmm         = false,
                            /* K/V of the sparse attention layers in a mapped file in this dir */
               const char * attn_mmap_dir = nullptr,
    const layer_filter_cb & filter_attn_mmap = nullptr);

    ~llama_memory_hybrid() = default;

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    bool get_can_shift() const override;


    int64_t n_cells_free() const override;
    int64_t seq_n_cells(llama_seq_id seq_id) const override;
    bool seq_max_resize(uint32_t n_seq_max) override;
    std::map<ggml_backend_buffer_type_t, size_t> seq_max_cost(uint32_t n_seq_max) const override;

    bool n_ctx_resize(uint32_t n_ctx) override;
    std::map<ggml_backend_buffer_type_t, size_t> n_ctx_cost(uint32_t n_ctx) const override;
    // [pool] the parts of THIS cache's last resize, snapshotted as they ran (see n_ctx_resize in the .cpp),
    // plus this cache's own outcome. Read live off the parts they would lie: one that was skipped, or re-run
    // by a rollback, keeps the line of the last resize it did run.
    std::string n_ctx_resize_report() const override {
        if (resize_report_parts.empty()) {
            return resize_refused ? "refused=1" : "";
        }
        return resize_refused ? resize_report_parts + " refused=1" : resize_report_parts;
    }
    void set_n_kv_limit(uint32_t n_kv) override;

    void clear(bool data) override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    llama_pos seq_pos_min(llama_seq_id seq_id) const override;
    llama_pos seq_pos_max(llama_seq_id seq_id) const override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;
    size_t memory_host_bytes() const override;

    uint32_t n_layers_in_file() const override;

    // state write/load

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0)       override;

    // a span is the attention cache and, when this memory owns one, the indexer cache. the recurrent half is
    // skipped: it holds one row per sequence, which a group of token rows cannot name, and a checkpoint carries it
    bool state_span_supported() const override;
    bool state_partial_has_rows() const override;

    void state_write_span_rows(llama_io_write_i * const * ios, const llama_state_span_rows * spans, uint32_t n, llama_seq_id seq_id) const override;
    void state_span_n_rows(llama_seq_id seq_id, llama_pos p0, llama_pos win, uint32_t n, uint32_t * counts) const override;
    bool state_blob_index(llama_state_blob_cursor & c, llama_state_blob & out) const override;
    void state_read_span (llama_io_read_i  & io, llama_seq_id seq_id) override;

    //
    // llama_memory_hybrid specific API
    //

    llama_kv_cache * get_mem_attn() const;
    llama_memory_recurrent * get_mem_recr() const;

    void set_pinned_seqs(const std::vector<llama_seq_id> & seqs, const std::vector<llama_pos> & pos_min) override;
    llama_kv_cache * get_mem_idx()  const;   // nullptr when the model has no indexer

protected:
    // [pool] the parts of the last n_ctx_resize on THIS cache and its outcome, kept apart so that
    // llama_memory_hybrid_idx can put its own part in before the marker
    std::string resize_report_parts;
    bool resize_refused = false;

private:
    const llama_hparams & hparams;

    llama_hparams hparams_idx;

    const std::unique_ptr<llama_kv_cache> mem_attn;
    const std::unique_ptr<llama_memory_recurrent> mem_recr;
    const std::unique_ptr<llama_kv_cache> mem_idx;
};

class llama_memory_hybrid_context : public llama_memory_context_i {
public:
    using slot_info_vec_t = llama_kv_cache::slot_info_vec_t;

    // init failure
    explicit llama_memory_hybrid_context(llama_memory_status status);

    // init full
    explicit llama_memory_hybrid_context(llama_memory_hybrid * mem);

    // init update
    explicit llama_memory_hybrid_context(
        llama_memory_hybrid * mem,
              llama_context * lctx,
                       bool   optimize);

    // init success
    llama_memory_hybrid_context(
              llama_memory_hybrid * mem,
                  slot_info_vec_t   sinfos_attn,
        llama_ubatch_vec   ubatches,
                  slot_info_vec_t   sinfos_idx = {});

    ~llama_memory_hybrid_context() = default;

    bool next()  override;
    bool apply() override;

    llama_memory_status  get_status() const override;
    const llama_ubatch & get_ubatch() const override;

    //
    // llama_memory_hybrid_context
    //

    const llama_kv_cache_context * get_attn() const;
    const llama_memory_recurrent_context * get_recr() const;
    const llama_kv_cache_context * get_idx()  const;   // nullptr without an indexer

private:
    // the index of the next ubatch to process
    size_t i_next = 0;

    llama_ubatch_vec ubatches;

    const llama_memory_context_ptr ctx_attn;
    const llama_memory_context_ptr ctx_recr;
    const llama_memory_context_ptr ctx_idx;   // null unless the model has an indexer

    const llama_memory_status status;
};

#pragma once

#include "llama-kv-cache-dsa.h"

#include <vector>

//
// llama_kv_cache_dsa_iswa
//

// utilizes two child memories: llama_kv_cache_dsa for the full-attention (DSA) layers and llama_kv_cache for the SWA layers

class llama_kv_cache_dsa_iswa : public llama_memory_i {
public:
    llama_kv_cache_dsa_iswa(
            const llama_model & model,
                         bool   no_alloc,
                    ggml_type   type_k,
                    ggml_type   type_v,
                         bool   v_trans,
                         bool   offload,
                         bool   swa_full,
                         bool   unified,
                     uint32_t   kv_size,
                     uint32_t   n_seq_max,
                     uint32_t   n_ubatch,
        const layer_filter_cb & filter_mla,
        const layer_filter_cb & filter_lid,
        const  layer_reuse_cb & reuse,
                 const char *   mmap_dir = nullptr,
        const layer_filter_cb & filter_mmap = nullptr);

    ~llama_kv_cache_dsa_iswa() = default;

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
    void clear(bool data) override;
    void set_pinned_seqs(const std::vector<llama_seq_id> & seqs, const std::vector<llama_pos> & pos_min) override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    llama_pos seq_pos_min(llama_seq_id seq_id) const override;
    llama_pos seq_pos_max(llama_seq_id seq_id) const override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    uint32_t n_layers_in_file() const override;

    // state write/load

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;

    // a span is the dsa rows (MLA and indexer), then the SWA rows, in state_write()'s order
    bool state_span_supported() const override;
    bool state_partial_has_rows() const override;

    void state_write_span_rows(llama_io_write_i * const * ios, const llama_state_span_rows * spans, uint32_t n, llama_seq_id seq_id) const override;
    void state_span_n_rows(llama_seq_id seq_id, llama_pos p0, llama_pos win, uint32_t n, uint32_t * counts) const override;
    bool state_blob_index(llama_state_blob_cursor & c, llama_state_blob & out) const override;
    void state_read_span (llama_io_read_i  & io, llama_seq_id seq_id) override;

    //
    // llama_kv_cache_dsa_iswa specific API
    //

    llama_kv_cache_dsa * get_dsa() const;
    llama_kv_cache     * get_swa() const;

private:
    const bool unified;

    std::unique_ptr<llama_kv_cache_dsa> kv_dsa;
    std::unique_ptr<llama_kv_cache>     kv_swa;
};

class llama_kv_cache_dsa_iswa_context : public llama_memory_context_i {
public:
    using slot_info_vec_t = llama_kv_cache::slot_info_vec_t;

    // used for errors
    llama_kv_cache_dsa_iswa_context(llama_memory_status status);

    // used to create a full-cache context
    llama_kv_cache_dsa_iswa_context(
            llama_kv_cache_dsa_iswa * kv);

    // used to create an update context
    llama_kv_cache_dsa_iswa_context(
            llama_kv_cache_dsa_iswa * kv,
            llama_context * lctx,
            bool optimize);

    // used to create a batch processing context from a batch
    llama_kv_cache_dsa_iswa_context(
            llama_kv_cache_dsa_iswa * kv,
            slot_info_vec_t sinfos_mla,
            slot_info_vec_t sinfos_lid,
            slot_info_vec_t sinfos_swa,
            llama_ubatch_vec ubatches);

    virtual ~llama_kv_cache_dsa_iswa_context();

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    llama_memory_status  get_status() const override;
    const llama_ubatch & get_ubatch() const override;

    //
    // llama_kv_cache_dsa_iswa_context specific API
    //

    const llama_kv_cache_dsa_context * get_dsa() const;
    const llama_kv_cache_context     * get_swa() const;

private:
    // the index of the next ubatch to process
    size_t i_next = 0;

    llama_ubatch_vec ubatches;

    const llama_memory_context_ptr ctx_dsa;
    const llama_memory_context_ptr ctx_swa;

    const llama_memory_status status;
};

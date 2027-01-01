#pragma once

#include "llama.h"
#include "llama-ext.h"
#include "llama-cparams.h"
#include "llama-graph.h"
#include "llama-adapter.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-moe-cache.h"

#include "ggml-cpp.h"
#include "ggml-opt.h"

#include <array>
#include <map>
#include <vector>

struct llama_model;
class llama_batch_allocr;
class llama_moe_cache;

class llama_io_read_i;
class llama_io_write_i;

// "memory" as in abstract memory for the context
struct llama_memory_i;
struct llama_memory_context_i;

// stores copy of the memory in device buffer. used for fast state save/load
struct llama_memory_buffer {
    int n_tensors = 0;
    size_t total_size = 0;

    ggml_backend_buffer_ptr buf;

    ggml_context_ptr ctx;

    std::vector<ggml_tensor *> org;
    std::vector<ggml_tensor *> cpy;
};

using llama_memory_buffers = std::map<ggml_backend_buffer_type_t, llama_memory_buffer>;

// a graph kept for reuse by batch shape (LLAMA_GRAPH_WIDTH_CACHE), allocated by its own child scheduler in the
// shared compute buffers, so switching shapes neither builds nor allocates
struct llama_graph_kept {
    llm_graph_result_ptr   res;
    ggml_backend_sched_ptr sched;
    uint64_t               last_used = 0;
    size_t                 bytes = 0; // host bytes counted against gf_res_width_bytes_max
};

struct llama_context {
    // init scheduler and compute buffers, reserve worst-case graphs
    llama_context(
            const llama_model & model,
                  llama_context_params params);

    ~llama_context();

    // reserve a new backend scheduler (if needed)
    // for example, when:
    //   - changing loras
    //   - changing samplers
    //   - changing attention type
    //   - etc.
    void sched_reserve();

    void synchronize();

    const llama_model   & get_model()   const;
    const llama_cparams & get_cparams() const;

    bool uses_kv_rows() const { return kv_rows_active; }

    ggml_backend_sched_t get_sched() const;

    uint32_t n_ctx()     const;
    uint32_t n_ctx_seq() const;
    uint32_t n_batch()   const;
    uint32_t n_ubatch()  const;
    uint32_t n_seq_max() const;

    // [seq-max] change the sequence ceiling of this live context; false = refused, nothing changed
    bool set_n_seq_max(uint32_t n_seq_max);

    // [seq-max] extra bytes per buffer type that raising the ceiling to n_seq_max would need.
    // ok = false when the ceiling cannot change at all (non-unified cache, no memory, out of range)
    std::map<ggml_backend_buffer_type_t, size_t> seq_max_cost(uint32_t n_seq_max, bool & ok);
    // the compute buffer size the given ceiling is projected to need on backend i, 0 when unknown
    size_t seq_cost_projection(size_t i, uint32_t n_seq_max_new) const;

    // [pool] change the KV cell count of this live context; false = refused, nothing changed
    bool set_n_ctx(uint32_t n_ctx);

    // [pool] where the last set_n_ctx() went: the memory's phase report plus this context's own sync and
    // graph-reserve terms, as one key=value line. Empty before the first resize. see llama_get_resize_report()
    const std::string & resize_report() const { return resize_report_str; }

    // [pool] extra bytes per buffer type that growing to n_ctx cells would need.
    // ok = false when the cell count cannot change at all (non-unified cache, no memory, out of range)
    std::map<ggml_backend_buffer_type_t, size_t> n_ctx_cost(uint32_t n_ctx, bool & ok);

    uint32_t n_threads()       const;
    uint32_t n_threads_batch() const;

    llama_memory_t get_memory() const;

    // return true if the memory was updated
    bool memory_update(bool optimize);

    enum llama_pooling_type pooling_type() const;

    float * get_logits();
    float * get_logits_ith(int32_t i);

    float * get_embeddings();
    float * get_embeddings_ith(int32_t i);
    float * get_embeddings_seq(llama_seq_id seq_id);
    float * get_embeddings_span(int32_t span);

    float * get_embeddings_nextn();
    float * get_embeddings_nextn_ith(int32_t i);

    float * get_embeddings_layer_inp(uint32_t lid);

    ggml_tensor * get_layer_inp_dev() const { return layer_inp_dev; }
    ggml_tensor * get_h_nextn_dev()   const { return h_nextn_dev; }

    llama_token * get_sampled_tokens() const;
    llama_token   get_sampled_token_ith(int32_t idx);

    float * get_sampled_logits_ith(int32_t idx);
    size_t  get_sampled_logits_count(int32_t idx);

    float * get_sampled_probs_ith(int32_t idx);
    size_t  get_sampled_probs_count(int32_t idx);

    const llama_token * get_sampled_candidates_ith(int32_t idx);
    size_t get_sampled_candidates_count(int32_t idx);

    bool get_causal_attn() const;

    void attach_threadpool(
            ggml_threadpool_t threadpool,
            ggml_threadpool_t threadpool_batch);

    void detach_threadpool();

    void set_n_threads(int32_t n_threads, int32_t n_threads_batch);

    void set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data);

    bool    set_layer_yield(int32_t every, int32_t min_tokens, llama_yield_callback cb, void * user_data);
    bool    layer_yield_active() const { return yield_depth > 0; }
    bool    layer_yield_ready()  const;
    int64_t layer_yield_count()  const { return n_yield; }

    void set_embeddings (bool value);
    void set_embeddings_nextn(bool value, bool masked);
    void set_embeddings_layer_inp(uint32_t lid, bool enable);
    void set_embeddings_layer_inp_dev(bool value);
    bool set_embeddings_layer_inp_attn(bool value);

    // whether decode accepts entries whose embd is a row of ctx_other's layer input device buffer
    bool supports_embd_row() const;

    // h_nextn device buffer, see llama_set_embeddings_nextn_dev()
    bool set_embeddings_nextn_dev(bool value);
    bool get_h_nextn_rows(int64_t row0, int64_t n_rows, float * out);
    bool set_h_nextn_rows(int64_t row0, int64_t n_rows, const float * data);

    // device speculative accept, see llama_set_spec_accept_dev()
    bool set_spec_accept_dev(bool value);
    bool get_spec_accept_state(llama_seq_id seq_id, int32_t * out);
    ggml_tensor * get_spec_state() const { return spec_state; }
    ggml_tensor * get_spec_eog()   const { return spec_eog; }
    bool get_spec_accept_last()    const { return spec_accept_last; }
    bool get_spec_accept_dev()     const { return cparams.spec_accept_dev; }
    // rows of the h_nextn device buffer: [n_batch] batch rows, [n_batch + seq_id] the accepted row, and with the
    // device accept [n_batch + n_seq_max + seq_id] the accepted row of the round before (the draft catch-up reads
    // it) and [n_batch + 2*n_seq_max + seq_id] the draft's own h row (see build_spec_draft_h())
    int64_t h_nextn_dev_rows() const {
        return (int64_t) cparams.n_batch + (int64_t) cparams.n_seq_max*(cparams.spec_accept_dev ? 3 : 1);
    }
    // the draft scratch rows of ctx_state_src's h_nextn buffer, after its batch and accepted rows
    int64_t spec_draft_base() const {
        return cparams.ctx_state_src ? (int64_t) cparams.ctx_state_src->cparams.n_batch +
            (cparams.ctx_state_src->cparams.spec_accept_dev ? 2 : 1)*cparams.ctx_state_src->cparams.n_seq_max : 0;
    }

    // state rows read from the h_nextn device buffer of ctx_src, see llama_set_ctx_state_src()
    bool set_ctx_state_src(llama_context * ctx_src);
    bool supports_state_row() const;
    void set_nextn_layer_offset(int32_t offset);
    void set_causal_attn(bool value);
    bool set_lm_head_2stage(bool allow);
    void set_lm_head_2stage_topk(int top_k);

    void set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end);

    // process a single ubatch with a specific graph type
    // if memory_context is provided, it will be applied first to the context's memory
    // ret contains the status of the graph computation
    // returns nullptr only if ret != GGML_STATUS_SUCCESS
    llm_graph_result * process_ubatch(
                const llama_ubatch & ubatch,
                    llm_graph_type   gtype,
            llama_memory_context_i * mctx,
                       ggml_status & ret);

    int encode(const llama_batch_ext & batch_inp);
    int decode(const llama_batch_ext & batch_inp);

    // compat version
    int encode(const llama_batch & batch_inp);
    int decode(const llama_batch & batch_inp);

    //
    // state save/load
    //

    size_t state_get_size();
    size_t state_get_data(      uint8_t * dst, size_t size);
    size_t state_set_data(const uint8_t * src, size_t size);

    size_t state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags);

    size_t state_seq_get_data(llama_seq_id seq_id,       uint8_t * dst, size_t size, llama_state_seq_flags flags);
    size_t state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags);

    // a position window over the row-addressable part of one sequence's state; see llama_memory_i::state_write_span
    // for the semantics. false for a model with no rows to group, so callers skip it instead of aborting
    bool state_seq_span_supported() const;

    // whether the model's PARTIAL_ONLY state reaches its rows, so a store can install it beside the rows. see
    // llama_memory_i::state_partial_has_rows()
    bool state_seq_partial_has_rows() const;

    size_t state_seq_get_size_span(llama_seq_id seq_id,                               llama_pos p0, llama_pos p1);
    size_t state_seq_get_data_span(llama_seq_id seq_id,       uint8_t * dst, size_t size, llama_pos p0, llama_pos p1);
    bool   state_seq_get_spans(llama_seq_id seq_id, llama_pos p0, llama_pos win, uint32_t n, size_t * sizes, uint8_t * const * dsts);
    bool   state_seq_get_span_n_rows(llama_seq_id seq_id, llama_pos p0, llama_pos win, uint32_t n, uint32_t * counts);
    bool   state_seq_get_spans_rows(llama_seq_id seq_id, const llama_state_span_rows * spans, uint32_t n, size_t * sizes, uint8_t * const * dsts);
    size_t state_seq_set_data_span(llama_seq_id seq_id, const uint8_t * src, size_t size);
    // the same over any reader, so a span can come in through a buffer the caller owns, a piece at a time
    size_t state_seq_set_data_span_io(llama_seq_id seq_id, llama_io_read_i & io);
    // the bytes of state_seq_get_data / one run of state_seq_get_spans_rows, handed to `io` as they are read
    size_t state_seq_get_data_io(llama_seq_id seq_id, llama_io_write_i & io, llama_state_seq_flags flags);
    size_t state_seq_get_span_rows_io(llama_seq_id seq_id, const llama_state_span_rows & span, llama_io_write_i & io);
    size_t state_seq_get_data_span_io(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_io_write_i & io);

    bool state_load_file(
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    bool state_save_file(
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    size_t state_seq_load_file(
          llama_seq_id   seq_id,
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    size_t state_seq_save_file(
          llama_seq_id   seq_id,
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    //
    // perf
    //

    llama_perf_context_data perf_get_data() const;
    void perf_reset();

    llama_memory_breakdown memory_breakdown() const;

    llama_test_moe_cache_borrow_info moe_cache_borrow_info(ggml_backend_dev_t dev) const;

    size_t moe_cache_borrow_size(ggml_backend_dev_t dev) const;

    // whether this context allows sched_shared_parent, as the parent or as the child
    bool sched_shareable() const;

    //
    // training
    //

    void opt_init(struct llama_model * model, struct llama_opt_params lopt_params);

    // TODO: more flexible combinations of logical/physical batch size and context size
    void opt_epoch(
            ggml_opt_dataset_t      dataset,
            ggml_opt_result_t       result_train,
            ggml_opt_result_t       result_eval,
            int64_t                 idata_split,
            ggml_opt_epoch_callback callback_train,
            ggml_opt_epoch_callback callback_eval);

    void opt_epoch_iter(
            ggml_opt_dataset_t               dataset,
            ggml_opt_result_t                result,
            const std::vector<llama_token> & tokens,
            const std::vector<llama_token> & labels_sparse,
            llama_batch_ext                & batch,
            ggml_opt_epoch_callback          callback,
            bool                             train,
            int64_t                          idata_in_loop,
            int64_t                          ndata_in_loop,
            int64_t                          t_loop_start);

private:
    //
    // output
    //

    // Make sure enough space is available for outputs.
    // Returns max number of outputs for which space was reserved.
    uint32_t output_reserve(int32_t n_outputs);

    void output_reorder();

    // copy t_embd_span rows to embd_span, see llama_ubatch_get_spans()
    void output_embd_spans(const llama_ubatch & ubatch, ggml_tensor * t_embd_span);

    // map the output row index `i` to batch index
    int64_t output_resolve_row(int32_t i) const;

    // async-copy enabled layer-input tensors (per cparams.output_layer_inp)
    // from backend into host-side embd_layer_inp buffers
    bool extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens);

    // (re)allocate the device buffer for cparams.embeddings_layer_inp_dev
    void layer_inp_dev_alloc();

    // (re)allocate the device buffer for cparams.embeddings_nextn_dev, false if it does not fit
    bool h_nextn_dev_alloc();

    ggml_backend_t backend_from_dev(ggml_backend_dev_t dev) const;

    //
    // graph
    //

public:
    uint32_t graph_max_nodes() const;
    llama_graph_keep_info graph_keep_info() const;
    llama_context_mem_info mem_info() const;
    uint32_t graph_nodes_max = 0; // the largest graph reserved, for llama_get_graph_keep_info

    // can reuse the llm_graph_result instance of the context (for example to update a memory module)
    llm_graph_result * get_gf_res_reserve() const;

    // returns the result of ggml_backend_sched_graph_compute_async execution
    ggml_status graph_compute(ggml_cgraph * gf, bool batched);

    // reserve a graph with a dummy ubatch of the specified size
    ggml_cgraph * graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only = false, size_t * sizes = nullptr);

    bool set_sampler(llama_seq_id seq_id, llama_sampler * sampler);

    // [in-pass checkpoint] see llama_snapshot_request
    int32_t snapshot_max() const;
    void    snapshot_request(llama_seq_id seq_id, const llama_pos * pos, int32_t n);
    bool    snapshot_taken(int32_t i) const;
    void    snapshot_select(int32_t i);
    bool    snapshot_pos(llama_pos pos);
    size_t  snapshot_bytes() const;

private:
    class llama_memory_recurrent * snap_mem() const;

    llama_seq_id           snap_seq = -1;
    std::vector<llama_pos> snap_req;
    std::vector<bool>      snap_ok;
    std::vector<int32_t>   snap_cur_at;   // the ubatch being built: its split points, and the slot of the first
    int32_t                snap_cur_base = 0;

    // the split points of ubatch for the request, and which requests they serve; empty if none applies
    void snapshot_plan(const llama_ubatch & ubatch);

    llm_graph_result * get_gf_res_prev();

    llm_graph_params graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype) const;

    // graph_params() written into an existing object: its map and vectors keep their nodes and capacity, so a
    // decode step that reuses its graph allocates nothing here
    void graph_params_fill(
                     llm_graph_params & out,
                     llm_graph_result * res,
                   const llama_ubatch & ubatch,
         const llama_memory_context_i * mctx,
                         llm_graph_type gtype,
                ggml_backend_sched_t sched_build) const;

    // process_ubatch()'s parameters, kept for their capacity
    llm_graph_params gparams_step = {};

    // decode()'s per-sequence output count under backend sampling, kept for its capacity
    std::vector<int32_t> seq_output_count_buf;

    // sched_build is the scheduler that will split and run the graph being built (sched, a kept graph's child or the lane's)
    llm_graph_cb graph_get_cb(ggml_backend_sched_t sched_build) const;

    // parameters defining the backend scheduler instance
    struct sched_params {
        size_t max_nodes  = 0;
        bool   parallel   = false;
        bool   op_offload = false;

        // a scheduler grows to fit larger graphs, max_nodes only sizes a new one
        bool can_reuse(const sched_params & other) const {
            return parallel   == other.parallel
                && op_offload == other.op_offload;
        }
    };

    // create a new backend scheduler with the given parameters, unless the current one can be reused
    void sched_new(const sched_params & params);

    // reserve a small ubatch graph on a new scheduler, returns the compute buffer size it needs on each device that can lend it to the MoE cache
    std::vector<std::pair<ggml_backend_t, size_t>> moe_cache_borrow_reserve(const llama_memory_context_i * mctx);

    // ctx_parent if the scheduler can allocate its graphs in the compute buffers of the parent, see ggml_backend_sched_new_child
    llama_context * sched_shared_parent() const;

    // wait until the parent and the other children, which share the compute buffers, are done with them
    void sched_sync_family();

    // ggml_backend_sched copy callback, copies only the experts used by MUL_MAT_ID and updates the MoE cache
    static bool sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data);

    // ggml_backend_sched realloc callback, counts and traces the graph reallocations of this context
    static void sched_graph_realloc(ggml_backend_sched_t sched, ggml_cgraph * gf, bool backend_ids_changed, bool graph_size_changed, void * user_data);

    // disable auto fused ops (Flash Attention, Gated Delta Net) whose op lands on a device
    // that differs from the layer it belongs to (usually due to missing backend support)
    // returns true if auto flash attention was resolved to disabled
    bool resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs);

    // TODO: read/write lora adapters and cvec
    size_t state_write_data(llama_io_write_i & io);
    size_t state_read_data (llama_io_read_i  & io);

    size_t state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags);
    size_t state_seq_read_data (llama_io_read_i  & io, llama_seq_id seq_id, llama_state_seq_flags flags);

    //
    // members
    //

    const llama_model & model;

    llama_cparams cparams;
    bool kv_rows_active = false;

    llama_adapter_cvec_ptr  cvec;
    llama_adapter_loras_ptr loras;

    llama_cross cross; // TODO: tmp for handling cross-attention - need something better probably

    llama_memory_ptr memory;
    llama_memory_params params_mem = {}; // kept to recreate the memory if auto flash attention resolves to disabled
    llama_moe_cache_ptr moe_cache;

    // decode output (2-dimensional array: [n_outputs][n_vocab])
    buffer_view<float> logits = {nullptr, 0};

    // embeddings output (2-dimensional array: [n_outputs][n_embd])
    // populated only when pooling_type == LLAMA_POOLING_TYPE_NONE
    buffer_view<float> embd = {nullptr, 0};

    // hidden state required by the nextn layers (2-dimensional array: [n_outputs][n_embd])
    // populated only when cparams.embeddings_nextn is enabled and the model graph
    // sets llm_graph_result::t_h_nextn
    buffer_view<float> embd_nextn = {nullptr, 0};

    // host buffers for output layer input embeddings, per layer
    // populated when cparams.output_layer_inp[il] is true
    std::vector<buffer_view<float>> embd_layer_inp;
    std::vector<int32_t> embd_batch_idxs; // extracted index -> original batch index

    struct sampling_info {
        // !samplers.empty() to check if any samplers are active
        std::map<llama_seq_id, llama_sampler *> samplers;

        buffer_view<float>       logits     = {nullptr, 0};
        buffer_view<llama_token> sampled    = {nullptr, 0};
        buffer_view<float>       probs      = {nullptr, 0};
        buffer_view<llama_token> candidates = {nullptr, 0};

        std::vector<uint32_t> logits_count;
        std::vector<uint32_t> probs_count;
        std::vector<uint32_t> candidates_count;

        // optimization
        std::vector<llama_token> token_ids_full_vocab;
    };

    sampling_info sampling;

    // sequence embeddings output (map of [n_embd] vectors)
    // populated only when pooling_type != LLAMA_POOLING_TYPE_NONE
    std::map<llama_seq_id, std::vector<float>> embd_seq;

    // span embeddings output, see llama_get_embeddings_pool_span()
    std::map<int32_t, std::vector<float>> embd_span;

    // reuse the batch_allocr to avoid unnecessary memory allocations
    std::unique_ptr<llama_batch_allocr> balloc;

    uint32_t n_input_tensors = 0; // number of tensors marked as input during the last graph reserve
    uint32_t n_outputs = 0; // number of actually-used outputs in the current ubatch or last logical batch

    std::vector<int32_t> output_ids; // map batch token positions to ids of the logits and embd buffers

    struct swap_info {
        uint32_t i0;
        uint32_t i1;
    };

    std::vector<swap_info> output_swaps;

    ggml_backend_sched_ptr sched;

    // the context passed as llama_context_params::ctx_other, e.g. the target of a draft context, it must outlive this context
    llama_context * ctx_parent = nullptr;

    // the scheduler is a child of the scheduler of ctx_parent and allocates its graphs in the compute buffers of the parent
    bool sched_child = false;

    // the contexts whose scheduler is a child of the scheduler of this context
    std::vector<llama_context *> ctx_children;

    sched_params sched_params_cur;

    bool sched_need_reserve = true;

    // [pool] the phases of the last set_n_ctx(); see resize_report()
    std::string resize_report_str;

    // whether the reserve graph has a logits tensor, set in sched_reserve()
    // true until then, because the first output_reserve() runs before any graph is reserved
    bool graph_has_logits = true;

    // state of sched_copy_experts, reset before each graph compute
    struct copy_experts_info {
        const ggml_tensor *  ids = nullptr;
        std::vector<int32_t> ids_data;
        std::vector<bool>    used;

        // LLAMA_OFFLOAD_PROF: upload time and bytes of the host experts in the current graph, per backend
        int64_t prof_us[16]    = {};
        size_t  prof_bytes[16] = {};
        ggml_backend_t prof_backend[16] = {};
        int     prof_n = 0;
        bool    prof_on = false;
        int     prof_reject = 0;
        const char * prof_reject_op = nullptr;

        void reset() {
            ids = nullptr;
            ids_data.clear();
            used.clear();
            for (int i = 0; i < prof_n; i++) {
                prof_us[i]    = 0;
                prof_bytes[i] = 0;
            }
            prof_reject    = 0;
            prof_reject_op = nullptr;
        }
    };

    copy_experts_info copy_experts;

    // [layer-yield] see llama_set_layer_yield. The paused graph stays allocated in sched; a decode inside the callback
    // builds on sched_lane, whose buffers are its own, and swaps in balloc_lane so the paused ubatch's data survives
    int32_t              yield_every = 0;
    int32_t              yield_min   = 0;
    llama_yield_callback yield_cb    = nullptr;
    void *               yield_ud    = nullptr;
    int32_t              yield_depth = 0;
    int64_t              n_yield     = 0;
    bool                 yield_first_ubatch = false;  // set by decode(): no outputs or layer inputs extracted yet
    bool                 yield_batched      = false;  // the thread setting of the paused graph
    std::vector<llama_seq_id> yield_seqs;             // the sequences of the paused ubatch
    std::vector<llama_pos>    yield_pos_min;          // their first position in it
    int64_t              yield_n_outputs = 0;         // the output reserve of the paused decode
    // the graph whose input tensors the bound samplers point at: building a graph re-points them, so a graph built
    // before another one with samplers cannot be reused (main and lane alternate across a pause)
    const llm_graph_result * sampling_res = nullptr;
    ggml_backend_sched_ptr               sched_lane;
    llm_graph_result_ptr                 gf_res_lane;
    bool                                 gf_res_lane_alloc = false;
    std::unique_ptr<llama_batch_allocr>  balloc_lane;

    bool yield_qualifies(const llama_ubatch & ubatch, llm_graph_type gtype) const;
    void yield_mark(ggml_cgraph * gf) const;
    void yield_run();
    static void yield_trampoline(void * user_data);
    void graph_set_threads(bool batched);

    // graph reallocations during inference where the backend assignments did not change, split by whether the
    // graph size is the same as the previously scheduled one (unexpected) or different
    int32_t n_reallocs_same = 0;
    int32_t n_reallocs_diff = 0;

    ggml_backend_t backend_cpu = nullptr;
    std::vector<ggml_backend_ptr> backends;

    // training
    ggml_opt_context_t opt_ctx = nullptr;

    ggml_threadpool_t threadpool       = nullptr;
    ggml_threadpool_t threadpool_batch = nullptr;

    ggml_abort_callback abort_callback      = nullptr;
    void *              abort_callback_data = nullptr;

    std::vector<std::pair<ggml_backend_t, ggml_backend_set_n_threads_t>> set_n_threads_fns;

    // pointers and buffer types used for the compute buffer of each backend
    std::vector<ggml_backend_t>             backend_ptrs;
    std::vector<ggml_backend_buffer_type_t> backend_buft;
    std::vector<size_t>                     backend_buf_exp_size; // expected buffer sizes

    // [seq-max] worst-case compute size at n_seqs, measured on a throwaway scheduler (no allocation)
    bool compute_size_at(uint32_t n_seqs, std::vector<size_t> & sizes, uint32_t n_kv_limit = 0);

    // [seq-max] marginal compute bytes per sequence, per backend, measured against the last reserve;
    // valid until the next sched_reserve()
    std::vector<size_t> backend_buf_seq_cost;
    std::vector<size_t> backend_buf_size_cur; // compute buffer the current ceiling needs (dry run)
    bool                backend_buf_seq_cost_valid = false;

    // [pool] the compute buffers' marginal cost per KV cell, per backend, measured by a dry run at
    // half the pool; valid until the next sched_reserve()
    std::vector<double> backend_buf_ctx_cost;
    bool                backend_buf_ctx_cost_valid = false;

    // [pool] compute buffer sizes at the largest n_ctx ever reserved (the ceiling, at creation): with the
    // current sizes they bound a grow's cost by a line between two measurements instead of a local slope
    std::vector<size_t> backend_buf_size_ceil;
    uint32_t            n_ctx_ceil = 0;

    // Separate arenas give batches with and without outputs distinct CUDA graph cache keys.
    std::array<llm_graph_result_ptr, 2> gf_res_prev;
    llm_graph_result_ptr gf_res_reserve;

    llm_graph_result * gf_res_prev_active = nullptr;

    // LLAMA_GRAPH_WIDTH_CACHE: one built graph per small batch shape (gtype, layout, n_outputs, n_tokens), so a
    // speculative verify whose width varies re-allocates a kept graph instead of building a new one
    // the sequence-id set is only part of the key when the ubatch is split by equal sequences (the graph's
    // attention views are then bound to its streams); with cap 0 the shapes bound the map, not the conversations
    std::map<uint64_t, llama_graph_kept> gf_res_width;
    uint32_t gf_res_width_max = 0;
    // LLAMA_GRAPH_WIDTH_CACHE_MAX: kept graphs per context, LRU, 0 = no entry cap. Each holds a scheduler sized
    // by its graphs and a graph result; the default covers every shape of one sequence set, as an evicted key
    // rebuilds both
    size_t   gf_res_width_cap  = 0;
    // LLAMA_GRAPH_WIDTH_CACHE_MAX_MIB: host bytes the kept graphs may hold, LRU eviction, 0 = no byte cap
    // (default 64); an entry is kept until the next one evicts it, so the total is the cap plus the one in use
    size_t   gf_res_width_bytes_max = 0;
    size_t   gf_res_width_bytes     = 0; // sum of the kept graphs' bytes
    uint64_t gf_res_width_tick = 0;
    void graph_width_evict_lru(uint64_t keep_key = 0);
    size_t graph_kept_bytes(const llama_graph_kept & kept) const;

    // the scheduler of the last process_ubatch graph: sched, or the one of a kept graph
    ggml_backend_sched_t sched_active = nullptr;
    ggml_backend_sched_t sched_cur() const { return sched_active ? sched_active : sched.get(); }
    void graph_width_clear() {
        sched_active      = nullptr;
        gf_res_width.clear();
        gf_res_width_bytes = 0;
    }

    // host buffer for the model output (logits and embeddings)
    ggml_backend_buffer_ptr buf_output;

    // device buffer with enabled layer inputs, [n_layer_inp*n_embd, n_batch], row = batch index
    ggml_context_ptr        ctx_layer_inp_dev;
    ggml_backend_buffer_ptr buf_layer_inp_dev;
    ggml_tensor *           layer_inp_dev = nullptr;
    ggml_backend_dev_t      layer_inp_dev_dev = nullptr;
    ggml_backend_t          layer_inp_backend = nullptr;

    // ordering with the reader context (no host sync):
    //   written - recorded by this context after the batch, waited on by the reader
    //   read    - recorded by the reader after it consumed the rows, waited on by this context
    ggml_backend_event_ptr ev_layer_inp_written;
    ggml_backend_event_ptr ev_layer_inp_read;
    bool ev_layer_inp_read_recorded = false;

    // device buffer with the h_nextn rows, F32 [n_embd_nextn, n_batch + n_seq_max]:
    // row r < n_batch is the token at batch index r of the last decode, row n_batch + s is set by the host for seq s
    // ordered with the reader context like the layer input buffer
    ggml_context_ptr        ctx_h_nextn_dev;
    ggml_backend_buffer_ptr buf_h_nextn_dev;
    ggml_tensor *           h_nextn_dev = nullptr;
    // the speculative accept's state slots, I32 [16, n_seq_max], and the EOG bitmap, I8 [n_vocab], in the same buffer
    ggml_tensor *           spec_state = nullptr;
    ggml_tensor *           spec_eog   = nullptr;
    // whether the last decode's graph decided the accept on the device (build_spec_accept())
    bool                    spec_accept_last = false;
    ggml_backend_dev_t      h_nextn_dev_dev = nullptr;
    ggml_backend_t          h_nextn_backend = nullptr;
    ggml_backend_event_ptr  ev_h_nextn_written;
    ggml_backend_event_ptr  ev_h_nextn_read;
    bool ev_h_nextn_written_recorded = false;
    bool ev_h_nextn_read_recorded    = false;

    // keep copies of the per-sequence memory on the device
    std::map<llama_seq_id, llama_memory_buffers> mem_storage;
    // LLAMA_STATE_DEVICE_MAX_MIB: device bytes the copies may hold (LRU eviction, 0 = no cap); the copy being
    // written stays, so the total is the cap plus one sequence
    size_t   mem_storage_bytes_max = 0;
    size_t   mem_storage_bytes     = 0;
    uint64_t mem_storage_tick      = 0;
    std::map<llama_seq_id, uint64_t> mem_storage_lru;
    size_t mem_storage_entry_bytes(const llama_memory_buffers & mbufs) const;
    // drop the device copy of seq_id (seq_id < 0: all of them), or of every sequence but seq_id
    void mem_storage_drop(llama_seq_id seq_id);
    void mem_storage_keep(llama_seq_id seq_id);

    bool has_evaluated_once = false;

    // env: LLAMA_GRAPH_REUSE_DISABLE
    bool graph_reuse_disable = false;

    // true after the prism.hadamard coverage check passes on a reserved graph
    bool hadamard_verified = false;

    // perf
    mutable int64_t t_start_us  = 0;
    mutable int64_t t_load_us   = 0;
    mutable int64_t t_p_eval_us = 0;
    mutable int64_t t_eval_us   = 0;

    mutable int64_t t_compute_start_us = 0;

    // LLAMA_HOST_PROF: host time per phase of a large decode, and the time the caller held the thread before it
    bool    hp_on      = false;
    int64_t hp_exit_us = 0;
    int64_t hp_us[8]   = {};
    std::string hp_inputs;
    mutable int64_t n_queued_tokens    = 0;

    mutable int32_t n_p_eval = 0; // number of tokens in eval calls for the prompt (with batch size > 1)
    mutable int32_t n_eval   = 0; // number of eval calls

    mutable int32_t n_reused = 0; // number of times the previous graph was reused
};

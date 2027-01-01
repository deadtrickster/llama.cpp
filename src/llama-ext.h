#pragma once

// this is a staging header for new llama.cpp API
// breaking changes and C++ are allowed. everything here should be considered WIP
// try as much as possible to not include this header in the rest of the codebase

#include "llama.h"
#include "llama-arch.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

//
// llama architecture queries
//

// all the LLM architectures known to the library
LLAMA_API std::vector<llm_arch> llama_arch_all();

// the canonical name of an architecture (e.g. "llama"), or "unknown"
LLAMA_API const char * llama_arch_name(llm_arch arch);

// the architecture with the given canonical name, or LLM_ARCH_UNKNOWN
LLAMA_API llm_arch llama_arch_from_string(const std::string & name);

// the arch-resolved GGUF key of a KV id, e.g. LLM_KV_CONTEXT_LENGTH -> "llama.context_length"
LLAMA_API std::string llama_arch_kv_name(llm_arch arch, llm_kv key);

LLAMA_API bool llama_arch_supports_sm_tensor(llm_arch arch);

LLAMA_API bool llama_arch_supports_mixed_batch(llm_arch arch);

// TODO: remove this soon when mtmd moves into libllama
// copy n_tokens rows from a contiguous F32 tensor [n_embd, n_rows], starting at offset
// src must be ready to read and can be freed on return. Set positions separately
// returns the first batch index, a llama_batch_ext_add() error code or -4 (allocation failed)
LLAMA_API int32_t llama_batch_ext_add_embd_tensor(
        llama_batch_ext * batch,
        llama_seq_id seq_id,
        const ggml_tensor * src,
        int32_t offset,
        int32_t n_tokens);

// FIXME temporary function for better error messages
LLAMA_API bool llama_arch_supports_save(llm_arch arch);

LLAMA_API bool llama_uses_kv_rows(const struct llama_context * ctx);

// Make the layer inputs enabled with llama_set_embeddings_layer_inp() read the input of the layer's attention
// instead of the layer input. Returns false if the model has no such tap (only hyper-connection models do).
LLAMA_API bool llama_set_embeddings_layer_inp_attn(struct llama_context * ctx, bool value);

// Reserve a new compute graph. It is valid until the next call to llama_graph_reserve.
LLAMA_API struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs);

// Get the default ggml_type for a given ftype.
LLAMA_API ggml_type llama_ftype_get_default_type(llama_ftype ftype);

struct quantize_state_impl;

LLAMA_API quantize_state_impl * llama_quant_init(
        const llama_model * model,
        const llama_model_quantize_params * params);

LLAMA_API void llama_quant_free(const quantize_state_impl * qs);

// Descriptor for constructing a mock model for quantization testing.
struct llama_quant_model_desc {
    const char * architecture;
    uint32_t n_embd;
    uint32_t n_ff;
    uint32_t n_layer;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t n_expert;
    uint32_t n_embd_head_k;
    uint32_t n_embd_head_v;
};

// Create a mock model from a metadata descriptor (for testing).
// The returned model must be freed with llama_model_free().
LLAMA_API llama_model * llama_quant_model_from_metadata(const llama_quant_model_desc * desc);

// Returns true if this tensor should be quantized (based on name, dims, params).
LLAMA_API bool llama_quant_tensor_allows_quantization(
        const quantize_state_impl * qs,
        const ggml_tensor * tensor);

// The type that target_bpw_type() uses for this tensor
// It will be removed as part of the quantization refactor (https://github.com/ggml-org/llama.cpp/issues/34801)
LLAMA_API ggml_type llama_quant_get_fallback_type(const ggml_tensor * tensor, ggml_type type);

// Compute quantization type assignments for a list of tensors.
// All tensors should be quantizable (use llama_quant_tensor_allows_quantization to filter).
// result_types: caller-allocated array of n_tensors elements, filled with assigned types.
LLAMA_API void llama_quant_compute_types(
        quantize_state_impl * qs,
        llama_ftype ftype,
        ggml_tensor ** tensors,
        ggml_type * result_types,
        size_t n_tensors);

//
// device memory querying
//

// "memory" as in physical memory for a buffer type, in bytes
struct llama_memory_breakdown_data {
    size_t model   = 0; // memory allocated for the model
    size_t context = 0; // memory allocated for the context
    size_t compute = 0; // memory allocated for temporary compute buffers

    size_t total() const {
        return model + context + compute;
    }
};

// [mem-plan] the graphs a context keeps by batch shape (LLAMA_GRAPH_WIDTH_CACHE) and what each holds on the host
struct llama_graph_keep_info {
    uint32_t n_keep_max = 0; // kept graphs at most, 0 = keeps none
    bool     capped     = true; // false: no cap on the kept graphs; n_keep_max is every key of one sequence set
    uint32_t width_max  = 0; // batches of up to this many tokens keep their graph
    uint32_t n_kept     = 0; // kept now
    size_t   kept_bytes = 0; // host bytes of the kept graphs now (meta buffers + child schedulers)
    size_t   kept_bytes_peak = 0; // high-water mark of kept_bytes since the context was made
    uint32_t n_kept_peak = 0; // high-water mark of n_kept since the context was made
    uint64_t n_dropped  = 0; // graphs not kept because one alone exceeds the byte cap
    size_t   bytes_cap  = 0; // most bytes the kept graphs may hold, 0 = no byte cap (LLAMA_GRAPH_WIDTH_CACHE_MAX_MIB)
    size_t   meta_bytes = 0; // the host meta buffer of one graph result, see llm_graph_result::reset
    uint32_t n_nodes    = 0; // nodes of the largest graph reserved so far
};

// [mem] counters of the host-side caches a context keeps, for the tests that hold their growth
struct llama_context_mem_info {
    uint32_t ubatch_pool_entries  = 0; // entries of llama_batch_allocr's ubatch data pool
    size_t   ubatch_pool_bytes    = 0; // the vector capacity those entries hold
    uint32_t state_device_entries = 0; // sequences whose memory is copied on the device (LLAMA_STATE_SEQ_FLAGS_ON_DEVICE)
    size_t   state_device_bytes   = 0; // their buffers and tensor contexts
    size_t   parent_hash_used     = 0; // slots in use in the parent scheduler's tensor table
    size_t   parent_hash_size     = 0; // slots the parent scheduler's tensor table has
};

LLAMA_API llama_context_mem_info llama_get_context_mem_info(const struct llama_context * ctx);

struct llama_device_memory_data {
    int64_t total;
    int64_t free;
    llama_memory_breakdown_data mb;
    size_t model_lazy = 0; // part of mb.model that is read on demand from the mapped file and not loaded (host only)
    uint32_t moe_borrow_n_tokens = 0; // see llama_model_moe_cache_borrow_n_tokens (devices only)
    size_t moe_borrow = 0; // see llama_get_moe_cache_borrow_size (devices only)
    bool compute_shareable = false; // see llama_get_compute_shareable
    llama_graph_keep_info graph_keep; // see llama_get_graph_keep_info (host entry only)
    size_t host_struct = 0; // [mem-plan] heap the memory module holds beside its buffers (the cells' bookkeeping), per cell
};

LLAMA_API llama_graph_keep_info llama_get_graph_keep_info(const struct llama_context * ctx);

// [mem-plan] the heap a memory module holds beside its buffers: the bookkeeping of its cells, a few hundred bytes
// per cell, which a plan that sizes a pool from memory counts as the cells' host cost
LLAMA_API size_t llama_memory_host_bytes(llama_memory_t mem);

// [mem-plan] host bytes the PLE row prefetch (LLAMA_PLE_PREFETCH_NEXT) holds at most when one announce covers up to
// n_tokens positions, 0 when the model has none
LLAMA_API size_t llama_model_ple_prefetch_bytes_max(const struct llama_model * model, int32_t n_tokens);
// [pool-gauges] the PLE row prefetch's byte cap, bytes held now and high-water mark
struct llama_ple_prefetch_stats {
    size_t cap_bytes  = 0;
    size_t bytes      = 0;
    size_t peak_bytes = 0;
};
LLAMA_API llama_ple_prefetch_stats llama_model_ple_prefetch_stats(const struct llama_model * model);

// TODO: convert to C-style data structure
using llama_memory_breakdown = std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data>;

LLAMA_API int32_t llama_model_n_expert (const struct llama_model * model);
LLAMA_API int32_t llama_model_n_devices(const struct llama_model * model);

// Number of weight layers for device placement, including NextN and excluding extra KV slots.
LLAMA_API uint32_t llama_model_n_layer_offload(const struct llama_model * model);

// bytes of the host tensors that are read on demand from the mapped file (--lazy-mode), whatever the load mode
LLAMA_API size_t llama_model_lazy_size(const struct llama_model * model);

LLAMA_API ggml_backend_dev_t llama_model_get_device(const struct llama_model * model, int i);

LLAMA_API llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx);

// RAM that the system can give without swapping: MemAvailable, or less under a cgroup memory limit, 0 if unknown
LLAMA_API size_t llama_get_memory_available();

// the ubatches of up to this many tokens leave the compute buffer of dev to the MoE cache of the model, which keeps experts in it until a larger ubatch runs
// 0 if dev does not lend its compute buffer
LLAMA_API uint32_t llama_model_moe_cache_borrow_n_tokens(const struct llama_model * model, ggml_backend_dev_t dev);

// size of the experts that the MoE cache of the context keeps in the compute buffer of dev while only small ubatches run, 0 if none
// for a model that is loaded without allocations: of those that it would keep there
LLAMA_API size_t llama_get_moe_cache_borrow_size(const struct llama_context * ctx, ggml_backend_dev_t dev);

// whether the context and one that is paired with it (llama_context_params::ctx_other) on the same devices use the same compute buffers
// e.g. a draft context and its target, false if the MoE cache keeps experts in them
LLAMA_API bool llama_get_compute_shareable(const struct llama_context * ctx);

// the MoE cache layers that a device keeps in its compute buffer while only small ubatches run
// Useful for testing purposes.
struct llama_test_moe_cache_borrow_info {
    int32_t  n_layers; // 0 if none
    uint32_t n_tokens; // the ubatches of up to this many tokens keep them
    int64_t  n_fill;   // times they were filled
};

LLAMA_API llama_test_moe_cache_borrow_info llama_test_get_moe_cache_borrow_info(const struct llama_context * ctx, ggml_backend_dev_t dev);

LLAMA_API std::vector<ggml_tensor *> llama_memory_get_tensors(const llama_memory_t mem);

// the backend buffers that a state write of this memory would touch - empty caches report none
LLAMA_API std::vector<ggml_backend_buffer_t> llama_memory_get_buffers(const llama_memory_t mem);

// sequence state layout and RoPE settings, independent of the tokens in the context
// callers must also check the model weights and adapters
LLAMA_API uint64_t llama_state_seq_compat_id(const llama_context * ctx);

// Turn the KV cache attention rotation on or off for the contexts created from this model.
// Useful for testing purposes.
LLAMA_API void llama_model_set_attn_rot(struct llama_model * model, bool value);

// span id of an entry, 0 (default) = no span
// a span is one run of entries in one sequence, a batch with spans must fit in one ubatch
// with mean, cls or last pooling, each span is pooled instead of each sequence
// note: spans cannot overlap
// to pool overlapping or disjoint ranges, cut them into spans, then join the results:
//   mean       = sum(n_tokens(span) * mean(span)) / sum(n_tokens(span)), before normalization
//   cls / last = result of the first / last span
LLAMA_API bool llama_batch_ext_set_pool_span(struct llama_batch_ext * batch, int32_t idx, int32_t span);

// role of a span, read by a decision head (clef, vllm-decision2)
// See https://github.com/ggml-org/llama.cpp/pull/29831 for details
// An option belongs to the last question before it
enum llama_pool_span_type {
    LLAMA_POOL_SPAN_TYPE_DEFAULT                  = 0, // pooled with the context pooling type
    LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_NOUL   = 1, // text of a question
    LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_CHOICE = 2,
    LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_SCORE  = 3,
    LLAMA_POOL_SPAN_TYPE_DECISION_OPTION          = 4, // text of an option
};
LLAMA_API bool llama_batch_ext_set_pool_span_type(struct llama_batch_ext * batch, int32_t span, enum llama_pool_span_type type);

// result of a span of the last batch, nullptr if none
// n_embd_out pooled values, or 1 score for an option span of a decision head
LLAMA_API float * llama_get_embeddings_pool_span(struct llama_context * ctx, int32_t span);

// max spans accepted in one ubatch: 64 when pooling, 1024 for decision heads
LLAMA_API uint32_t llama_n_spans_max(const struct llama_context * ctx);

// max number of spans pooled in one batch
#define LLAMA_MAX_POOL_SPANS 64

// entries packed after a shared prefix in one sequence, contexts without memory only
// 0 (default) is seen by all, scope k > 0 is hidden from other scopes in full attn layers
LLAMA_API bool llama_batch_ext_set_attn_scope(struct llama_batch_ext * batch, int32_t idx, int32_t scope);

// Label of option i of a decision model ("<arch>.decision.labels"), nullptr past the last one
LLAMA_API const char * llama_model_decision_label(const struct llama_model * model, uint32_t i);

// Calibration table of a decision model ("<arch>.decision.calibration.<name>"): raw, calibrated, raw, calibrated, ...; empty if none
LLAMA_API std::vector<float> llama_model_decision_calibration(const struct llama_model * model, const char * name);

//
// model/context data extraction
//

// retrieves the whole token embedding matrix in F32 format (n_embd * n_vocab)
// returns total number of elements or 0 on error
// if out is nullptr, returns the number of tokens without writing to out
// caller must allocate enough memory for out before calling
LLAMA_API uint32_t llama_model_get_tok_embd(const struct llama_model * model, float * out);

// same as above, but only the rows of the given tokens, in order (n_tokens * n_embd elements)
// returns the number of elements written or 0 on error
LLAMA_API uint32_t llama_model_get_tok_embd_rows(const struct llama_model * model, const llama_token * tokens, uint32_t n_tokens, float * out);

// weights of the loaded model with this name, writing to them changes the model
// can be more than one, e.g. tied embeddings loaded in 2 buffers
// It will be removed as part of the quantization refactor (https://github.com/ggml-org/llama.cpp/issues/34801)
LLAMA_API std::vector<ggml_tensor *> llama_quant_get_tensors(const llama_model * model, const char * name);

// realtime models: number of tokens the output lags behind the audio input, used by mtmd; 0 if not applicable
LLAMA_API uint32_t llama_model_n_tokens_delay(const struct llama_model * model);

// each sequence is paired with an unconditional one at n_seq_max / 2 + seq_id, in a unified KV cache
LLAMA_API bool llama_model_classifier_free_guidance(const struct llama_model * model);

// a span is the rows of seq_id with absolute position in [p0, p1), in ascending position order, read back into a
// sequence that already holds rows. The stream carries no io_magic and no seq_id: a group belongs to a model and
// a window, not to a seat, and either identity in the bytes would make the same KV hash differently.

// false when the model has no row-addressable state to group (recurrent: one row per sequence) or its cache
// shares another one's cells. Check this instead of taking the abort the three functions below raise.
LLAMA_API bool llama_state_seq_span_supported(struct llama_context * ctx);

// whether the model's LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY state reaches the rows themselves. A store that keeps
// rows and partial state apart can install both only if they are disjoint: a sliding window's partial state is
// the window's own rows. True with no memory at all, the answer that declines the optimisation but never lies.
LLAMA_API bool llama_state_seq_partial_has_rows(struct llama_context * ctx);

// the size in bytes of the span [p0, p1) of seq_id, or 0 on error
LLAMA_API size_t llama_state_seq_get_size_span(struct llama_context * ctx, llama_seq_id seq_id, llama_pos p0, llama_pos p1);

// write that span into dst; returns the bytes written, 0 on error
LLAMA_API size_t llama_state_seq_get_data_span(struct llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, llama_pos p0, llama_pos p1);

// n consecutive windows [p0 + i*win, p0 + (i+1)*win) at once, each window's bytes those of the call above, with one
// walk of the cells. dsts == nullptr: sizes[i] gets window i's size. Otherwise window i is written to dsts[i], which
// holds sizes[i] bytes; false when any window does not come out at exactly that size
LLAMA_API bool llama_state_seq_get_spans(struct llama_context * ctx, llama_seq_id seq_id, llama_pos p0, llama_pos win, uint32_t n, size_t * sizes, uint8_t * const * dsts);

// a run of one window's rows: of the cells of seq_id with position in [p0, p1), in span order (position, then
// cell), rows [r0, r1) of each row cache's own list. r0 = 0, r1 = UINT32_MAX is the whole window, byte for byte the
// span above. The runs [k*m, (k+1)*m) of a window installed in any order hold what the whole window holds
struct llama_state_span_rows {
    llama_pos p0;
    llama_pos p1;
    uint32_t  r0;
    uint32_t  r1;
};

// the rows of each window [p0 + i*win, p0 + (i+1)*win) into counts[i]: the most any row cache of the model holds
LLAMA_API bool llama_state_seq_get_span_n_rows(struct llama_context * ctx, llama_seq_id seq_id, llama_pos p0, llama_pos win, uint32_t n, uint32_t * counts);

// n row runs at once with one walk of the cells, as llama_state_seq_get_spans: dsts == nullptr fills sizes,
// otherwise run i is written to dsts[i], which holds sizes[i] bytes; false when any run comes out another size
LLAMA_API bool llama_state_seq_get_spans_rows(struct llama_context * ctx, llama_seq_id seq_id,
                                              const struct llama_state_span_rows * spans, uint32_t n, size_t * sizes, uint8_t * const * dsts);

// add the rows of a span written by the call above to seq_id, leaving the rows it already holds in place.
// returns the bytes consumed, 0 on error; on error only this span's rows are rolled back, the conversation stays
LLAMA_API size_t llama_state_seq_set_data_span(struct llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id);

// the same, for a span whose bytes are not held whole: the reader pulls them from the caller in pieces through `buf`
// (`pull` fills exactly `n` bytes at `dst` from `ud` and returns n; a short fill ends the read as an error), so a
// span of any size is installed through one buffer of `buf_cap` bytes and nothing else. `size` is the bytes the span
// holds. Returns the bytes consumed, 0 on error
typedef size_t (*llama_state_span_pull_fn)(void * ud, uint8_t * dst, size_t n);
LLAMA_API size_t llama_state_seq_set_data_span_pull(struct llama_context * ctx, uint8_t * buf, size_t buf_cap,
                                                    llama_state_span_pull_fn pull, void * ud, size_t size, llama_seq_id seq_id);

// [stream] a sequence state read as a plan: where its bytes lie (framing copied, tensor ranges named), captured on the
// thread that decodes, read later from any thread a buffer-sized piece at a time with one batched device read per
// piece. The bytes are those llama_state_seq_get_data_ext / one run of llama_state_seq_get_spans_rows /
// llama_state_seq_get_data_span write. A plan is valid while the sequence's epoch has not moved and the context's
// buffers stay where they are (a static pool). Narrowed state types are read a row at a time
struct llama_state_plan;
LLAMA_API struct llama_state_plan * llama_state_plan_init(void);
LLAMA_API void                      llama_state_plan_free(struct llama_state_plan * plan);
// each adds a section and returns its index, -1 on error. LLAMA_STATE_SEQ_FLAGS_ON_DEVICE is refused
LLAMA_API int32_t llama_state_plan_add_data(struct llama_state_plan * plan, struct llama_context * ctx, llama_seq_id seq_id,
                                            llama_state_seq_flags flags);
LLAMA_API int32_t llama_state_plan_add_span_rows(struct llama_state_plan * plan, struct llama_context * ctx,
                                                 llama_seq_id seq_id, const struct llama_state_span_rows * span);
LLAMA_API int32_t llama_state_plan_add_data_span(struct llama_state_plan * plan, struct llama_context * ctx,
                                                 llama_seq_id seq_id, llama_pos p0, llama_pos p1);
LLAMA_API size_t  llama_state_plan_size(const struct llama_state_plan * plan, int32_t section);
// the section's bytes through `buf`: `push` gets each piece, every one `buf_cap` bytes but the last, and returns
// false to stop. False on a stop or a bad section
typedef bool (*llama_state_push_fn)(void * ud, const uint8_t * src, size_t n);
LLAMA_API bool    llama_state_plan_read(struct llama_state_plan * plan, int32_t section, uint8_t * buf, size_t buf_cap,
                                        llama_state_push_fn push, void * ud);
// moves before anything changes the sequence's cells; safe to read from any thread
LLAMA_API uint64_t llama_state_seq_epoch(const struct llama_context * ctx, llama_seq_id seq_id);

// [wear] a whole-state blob of one sequence (llama_state_seq_get_data_ext, no flags) indexed so it can be split the
// way the live sequence would have been: the same span bytes for a window, and the same PARTIAL_ONLY state. nullptr
// when the model cannot be split (see the span functions above). The blob must outlive the index, which reads no
// context state after init and may be used from another thread
struct llama_state_blob;

LLAMA_API struct llama_state_blob * llama_state_blob_init(struct llama_context * ctx, const uint8_t * src, size_t size);
LLAMA_API void   llama_state_blob_free(struct llama_state_blob * blob);

LLAMA_API size_t llama_state_blob_get_size_span(const struct llama_state_blob * blob, llama_pos p0, llama_pos p1);
LLAMA_API size_t llama_state_blob_get_data_span(const struct llama_state_blob * blob, uint8_t * dst, size_t size, llama_pos p0, llama_pos p1);
// the same bytes in order, as the pieces they lie in: a caller can hash a window without copying it
LLAMA_API size_t llama_state_blob_visit_span(const struct llama_state_blob * blob, llama_pos p0, llama_pos p1,
                                             void (*visit)(void * ud, const uint8_t * p, size_t n), void * ud);

// the row calls above over a blob: the most rows any row section holds in [p0, p1), and rows [r0, r1) of it
LLAMA_API uint32_t llama_state_blob_n_rows(const struct llama_state_blob * blob, llama_pos p0, llama_pos p1);
LLAMA_API size_t   llama_state_blob_get_size_span_rows(const struct llama_state_blob * blob, llama_pos p0, llama_pos p1, uint32_t r0, uint32_t r1);
LLAMA_API size_t   llama_state_blob_get_data_span_rows(const struct llama_state_blob * blob, uint8_t * dst, size_t size,
                                                       llama_pos p0, llama_pos p1, uint32_t r0, uint32_t r1);
LLAMA_API size_t   llama_state_blob_visit_span_rows(const struct llama_state_blob * blob, llama_pos p0, llama_pos p1, uint32_t r0, uint32_t r1,
                                                    void (*visit)(void * ud, const uint8_t * p, size_t n), void * ud);

// the highest position of a row in the blob, -1 when it holds none: a state with media has more tokens than positions
LLAMA_API llama_pos llama_state_blob_pos_max(const struct llama_state_blob * blob);

LLAMA_API size_t llama_state_blob_get_size_partial(const struct llama_state_blob * blob);
LLAMA_API size_t llama_state_blob_get_data_partial(const struct llama_state_blob * blob, uint8_t * dst, size_t size);

//
// [in-pass checkpoint] recurrent state snapshots taken inside a decode, so a checkpoint inside a prompt needs no
// batch break (and no weight-bound pass for the few tokens after it)
//

// the most snapshots one decode can take, 0 if this model or configuration has none (LLAMA_SNAPSHOT_MAX)
LLAMA_API int32_t llama_snapshot_max(struct llama_context * ctx);

// for the next decode only: the state of seq_id just after the token at each pos (ascending). A ubatch of other
// sequences, or one short enough to stay pending (<= n_rs_seq + 1 tokens), takes none of its snapshots
LLAMA_API void llama_snapshot_request(struct llama_context * ctx, llama_seq_id seq_id, const llama_pos * pos, int32_t n);

// after that decode: whether snapshot i was taken
LLAMA_API bool llama_snapshot_taken(struct llama_context * ctx, int32_t i);

// the partial state calls read snapshot i instead of the live state of the requested sequence; -1 = live again
LLAMA_API void llama_snapshot_select(struct llama_context * ctx, int32_t i);

// for a context whose memory keeps no recurrent rows (an MTP draft): its partial state names its cells at pos, the
// depth of a snapshot of the target; -1 = live. false if the context has recurrent rows
LLAMA_API bool llama_snapshot_pos(struct llama_context * ctx, llama_pos pos);

// the bytes the snapshot planes hold now: they are allocated for the columns a decode takes and freed when the
// caller releases them, 0 before the first decode takes one
LLAMA_API size_t llama_snapshot_bytes(struct llama_context * ctx);

// frees the snapshot planes: the columns belong to the decode that took them, and a checkpoint holds only a copy
LLAMA_API void llama_snapshot_release(struct llama_context * ctx);

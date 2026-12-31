#include "llama-memory-hybrid-idx.h"

#include "llama-state-blob.h"
#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-model.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <iterator>
#include <stdexcept>
#include <type_traits>

//
// llama_memory_hybrid_idx
//

llama_memory_hybrid_idx::llama_memory_hybrid_idx(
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
                 uint32_t   n_ubatch,
                            /* layer filters */
    const layer_filter_cb & filter_attn,
    const layer_filter_cb & filter_recr,
    const layer_filter_cb & filter_idx,
                     bool   vmm,
               const char * attn_mmap_dir,
    const layer_filter_cb & filter_attn_mmap) :
    llama_memory_hybrid(
        model,
        no_alloc,
        type_k, type_v, v_trans, kv_size, n_swa, swa_type,
        type_r, type_s, rs_size,
        n_seq_max, n_rs_seq, rs_replay, offload, unified,
        filter_attn, filter_recr, nullptr, GGML_TYPE_F16, vmm, attn_mmap_dir, filter_attn_mmap),
    hparams_idx(model.hparams),
    mem_idx(filter_idx == nullptr ? nullptr : [&] {
        // MQA with a single key head of indexer_head_size, as llama_kv_cache_dsa shapes its own
        std::fill(hparams_idx.n_head_kv_arr.begin(), hparams_idx.n_head_kv_arr.end(), 1);
        // a k-pool indexer caches its per-token rows and the pooled key side by side
        // (glm5-next: key | gate | pooled, qwen4exp: key | pooled)
        hparams_idx.n_embd_head_k_full = model.hparams.indexer_head_size * (model.hparams.indexer_kpool > 0 ? model.hparams.indexer_kpool_row : 1);

        // the cached indexer keys are raw, rotation happens after pooling at read time, so a
        // K-shift must not rotate them while the stream copies in the same update still apply
        hparams_idx.rope_type = LLAMA_ROPE_TYPE_NONE;

        // fool llama_kv_cache into thinking this is a MLA cache, so it won't cache V tensors
        hparams_idx.n_embd_head_k_mla_impl = model.hparams.indexer_head_size;
        hparams_idx.n_embd_head_v_mla_impl = model.hparams.indexer_head_size;

        LLAMA_LOG_INFO("%s: creating indexer KV cache, size = %u cells\n", __func__, kv_size);

        return new llama_kv_cache(
            model, no_alloc, hparams_idx, type_k, type_v, v_trans, offload, unified,
            kv_size, n_seq_max, n_swa, swa_type,
            nullptr, filter_idx, nullptr, nullptr, "idx_", /* is_indexer */ false, vmm);
    }()),
    n_ubatch(n_ubatch) {}

llama_memory_context_ptr llama_memory_hybrid_idx::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    // note: repeats llama_memory_hybrid::init_batch, as the indexer needs the attention slot infos that the base context hides
    // [layer-yield] one sequence per ubatch is the fallback when cells pinned by a pause block the gather
    for (bool per_seq = false;; per_seq = true) {
        balloc.split_reset();

        // follow the recurrent pattern for creating the ubatch splits
        llama_ubatch_vec ubatches;

        while (true) {
            llama_ubatch ubatch;

            if (embd_all || per_seq) {
                // if all tokens are output, split by sequence
                ubatch = balloc.split_seq(n_ubatch);
            } else {
                // Use non-sequential split when KV cache is unified (needed for hellaswag/winogrande/multiple-choice)
                const bool unified = (get_mem_attn()->get_n_stream() == 1);

                // [TAG_RECURRENT_ROLLBACK_SPLITS]
                // the trailing (1 + n_rs_seq) tokens of each seq must stay in the same ubatch
                //   so that the rollback snapshots remain valid
                const uint32_t n_rs_seq = get_mem_recr()->n_rs_seq;

                ubatch = balloc.split_equal(n_ubatch, !unified, n_rs_seq > 0 ? n_rs_seq + 1 : 0);
            }

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        // the graph reserve is too small for this batch: the context runs a memory update, which reserves again, then retries
        if (kpool_shared_update(ubatches)) {
            break;
        }

        // prepare the recurrent batches first
        if (!get_mem_recr()->prepare(ubatches)) {
            if (!per_seq && !embd_all && get_mem_recr()->has_pinned()) {
                continue;
            }
            // TODO: will the recurrent cache be in an undefined context at this point?
            LLAMA_LOG_ERROR("%s: failed to prepare recurrent ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // prepare the attention cache
        auto heads_attn = get_mem_attn()->prepare(ubatches);
        if (heads_attn.empty()) {
            LLAMA_LOG_ERROR("%s: failed to prepare attention ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // the indexer uses the attention cache's slot layout; a separate one can drift from it
        llama_kv_cache::slot_info_vec_t heads_idx;
        if (mem_idx) {
            heads_idx = heads_attn;
        }

        return std::make_unique<llama_memory_hybrid_idx_context>(
                this, std::move(heads_attn), std::move(heads_idx), std::move(ubatches));
        break;
    }

    return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_full() {
    return std::make_unique<llama_memory_hybrid_idx_context>(this);
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_update(llama_context * lctx, bool optimize) {
    return std::make_unique<llama_memory_hybrid_idx_context>(this, lctx, optimize);
}

void llama_memory_hybrid_idx::clear(bool data) {
    llama_memory_hybrid::clear(data);

    if (mem_idx) {
        mem_idx->clear(data);
        mem_idx_stale_set(-1, 0);
    }
}

// A pooled key is only valid while the grouping that produced it holds. Grouping is sequence relative,
// so an edit at p0 leaves every pool that ends before p0 alone.
void llama_memory_hybrid_idx::mem_idx_stale_set(llama_seq_id seq_id, llama_pos p0) {
    p0 = std::max<llama_pos>(p0, 0);

    if (seq_id < 0) {
        for (auto & p : mem_idx_stale) {
            p = std::min(p, p0);
        }
        for (auto & g : mem_idx_stale_gen) {
            g++;
        }

        return;
    }

    GGML_ASSERT(seq_id < (llama_seq_id) LLAMA_MAX_SEQ);

    mem_idx_stale[seq_id] = std::min(mem_idx_stale[seq_id], p0);
    mem_idx_stale_gen[seq_id]++;
}

void llama_memory_hybrid_idx::mem_idx_stale_consume(const stale_gen_t & gen_read) {
    for (size_t s = 0; s < LLAMA_MAX_SEQ; ++s) {
        if (mem_idx_stale_gen[s] == gen_read[s]) {
            mem_idx_stale[s] = POS_CLEAN;
        }
    }
}

// An edit at or below the first position moves pos_min, which regroups the whole sequence.
llama_pos llama_memory_hybrid_idx::mem_idx_stale_pos(llama_seq_id seq_id, llama_pos p0) const {
    if (seq_id < 0 || p0 <= mem_idx->seq_pos_min(seq_id)) {
        return 0;
    }

    return p0;
}

bool llama_memory_hybrid_idx::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    // same order as llama_memory_hybrid::seq_rm: the recurrent cache can refuse, so try it first
    if (!get_mem_recr()->seq_rm(seq_id, p0, p1)) {
        return false;
    }

    if (mem_idx) {
        const llama_pos stale = mem_idx_stale_pos(seq_id, p0);
        mem_idx->seq_rm(seq_id, p0, p1);
        mem_idx_stale_set(seq_id, stale);
    }

    return get_mem_attn()->seq_rm(seq_id, p0, p1);
}

void llama_memory_hybrid_idx::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    // only whole sequences are copied: the recurrent state ignores the range, and a shared cell holds a single pool grouping
    GGML_ASSERT(p0 <= 0 && p1 < 0 && "partial seq_cp is not supported");

    llama_memory_hybrid::seq_cp(seq_id_src, seq_id_dst, p0, p1);

    if (mem_idx) {
        mem_idx->seq_cp(seq_id_src, seq_id_dst, p0, p1);
        // a whole sequence copy gives the destination the source's pools, rep rows included: the source keeps its
        // pooled keys, the destination rebuilds its layout and re-pools into the same rows
        mem_idx_stale_set(seq_id_dst, 0);
    }
}

void llama_memory_hybrid_idx::seq_keep(llama_seq_id seq_id) {
    llama_memory_hybrid::seq_keep(seq_id);

    if (mem_idx) {
        mem_idx->seq_keep(seq_id);
        // every other sequence loses its cells, so their layouts must rebuild
        mem_idx_stale_set(-1, 0);
    }
}

void llama_memory_hybrid_idx::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    llama_memory_hybrid::seq_add(seq_id, p0, p1, shift);

    if (mem_idx) {
        // a negative shift moves the cells below p0, so they regroup as well
        const llama_pos stale = mem_idx_stale_pos(seq_id, shift < 0 ? p0 + shift : p0);
        mem_idx->seq_add(seq_id, p0, p1, shift);
        mem_idx_stale_set(seq_id, stale);
    }
}

void llama_memory_hybrid_idx::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    llama_memory_hybrid::seq_div(seq_id, p0, p1, d);

    if (mem_idx) {
        mem_idx->seq_div(seq_id, p0, p1, d);
        mem_idx_stale_set(seq_id, 0);
    }
}

bool llama_memory_hybrid_idx::get_can_shift() const {
    if (mem_idx && !mem_idx->get_can_shift()) {
        return false;
    }
    return llama_memory_hybrid::get_can_shift();
}

// same rollback discipline as the base: the attention and recurrent halves first, the indexer
// last, and any refusal puts the others back
bool llama_memory_hybrid_idx::seq_max_resize(uint32_t n_seq_max) {
    const uint32_t n_seq_max_old = get_mem_recr()->size;

    if (!llama_memory_hybrid::seq_max_resize(n_seq_max)) {
        return false;
    }

    if (mem_idx && !mem_idx->seq_max_resize(n_seq_max)) {
        llama_memory_hybrid::seq_max_resize(n_seq_max_old);
        return false;
    }

    return true;
}

bool llama_memory_hybrid_idx::n_ctx_resize(uint32_t n_ctx) {
    const uint32_t n_ctx_old = get_mem_attn()->get_size();

    resize_report_kidx.clear();

    if (!llama_memory_hybrid::n_ctx_resize(n_ctx)) {
        return false;   // the base's snapshot already holds its parts and its refusal
    }

    // the rollback below re-runs the base and rewrites its snapshot, so hold on to what this resize's parts
    // said before it does (see llama_kv_cache_iswa::n_ctx_resize)
    const std::string rep_hybrid = resize_report_parts;

    if (mem_idx) {
        const bool ok_idx = mem_idx->n_ctx_resize(n_ctx);

        resize_report_kidx = mem_idx->n_ctx_resize_report();

        if (!ok_idx) {
            llama_memory_hybrid::n_ctx_resize(n_ctx_old);
            // a refusal can have moved what it rebuilt, so the layout is regrouped on either way out
            mem_idx_stale_set(-1, 0);

            resize_report_parts = rep_hybrid;
            resize_refused = true;

            return false;
        }
    }

    // a shrink packs the live cells toward the front, so every (position, cell) pair the k-pool layout holds
    // names a row that has moved: regroup from the cells as they are now, before the next decode reads them
    mem_idx_stale_set(-1, 0);

    resize_report_parts = rep_hybrid;
    resize_refused = false;

    return true;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_hybrid_idx::n_ctx_cost(uint32_t n_ctx) const {
    auto res = llama_memory_hybrid::n_ctx_cost(n_ctx);

    if (mem_idx) {
        for (const auto & [buft, bytes] : mem_idx->n_ctx_cost(n_ctx)) {
            res[buft] += bytes;
        }
    }

    return res;
}

void llama_memory_hybrid_idx::set_n_kv_limit(uint32_t n_kv) {
    llama_memory_hybrid::set_n_kv_limit(n_kv);

    if (mem_idx) {
        mem_idx->set_n_kv_limit(n_kv);
    }
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_hybrid_idx::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> mb = llama_memory_hybrid::memory_breakdown();

    if (mem_idx) {
        for (const auto & buft_size : mem_idx->memory_breakdown()) {
            mb[buft_size.first] += buft_size.second;
        }
    }

    return mb;
}

size_t llama_memory_hybrid_idx::memory_host_bytes() const {
    size_t n = llama_memory_hybrid::memory_host_bytes();
    if (mem_idx) {
        n += mem_idx->memory_host_bytes();
    }
    return n;
}

void llama_memory_hybrid_idx::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    llama_memory_hybrid::state_write(io, seq_id, flags);

    // [TAG_HYBRID_IDX_STATE] the indexer section goes last, so it is a pure suffix: an old reader stops early instead of misparsing it
    if (mem_idx) {
        mem_idx->state_write(io, seq_id, flags);
    }
}

// the base's row sections, then this class's indexer - the order state_write() uses, which the reader has to
// follow byte for byte
bool llama_memory_hybrid_idx::state_span_supported() const {
    return llama_memory_hybrid::state_span_supported() && (!mem_idx || mem_idx->state_span_supported());
}

// the index part is a row cache like the attention part, so it answers the same way it does
bool llama_memory_hybrid_idx::state_partial_has_rows() const {
    return llama_memory_hybrid::state_partial_has_rows() || (mem_idx && mem_idx->state_partial_has_rows());
}

// [draft-price] a k-pool indexer holds pooled cells that share a position, so its count for a sequence can be
// deeper than the attention part's; the blob names both and each part checks its own, so the answer is the max
int64_t llama_memory_hybrid_idx::seq_n_cells(llama_seq_id seq_id) const {
    return llama_memory_max_cells_known({ llama_memory_hybrid::seq_n_cells(seq_id),
                                         (mem_idx ? mem_idx->seq_n_cells(seq_id) : -1) });
}

void llama_memory_hybrid_idx::state_write_span_rows(llama_io_write_i * const * ios, const llama_state_span_rows * spans, uint32_t n, llama_seq_id seq_id) const {
    llama_memory_hybrid::state_write_span_rows(ios, spans, n, seq_id);

    // [TAG_HYBRID_IDX_STATE] last, so the indexer stays a pure suffix of the stream here as well
    if (mem_idx) {
        mem_idx->state_write_span_rows(ios, spans, n, seq_id);
    }
}

void llama_memory_hybrid_idx::state_span_n_rows(llama_seq_id seq_id, llama_pos p0, llama_pos win, uint32_t n, uint32_t * counts) const {
    llama_memory_hybrid::state_span_n_rows(seq_id, p0, win, n, counts);

    if (mem_idx) {
        mem_idx->state_span_n_rows(seq_id, p0, win, n, counts);
    }
}

void llama_memory_hybrid_idx::state_read_span(llama_io_read_i & io, llama_seq_id seq_id) {
    // [TAG_HYBRID_IDX_SINFO] the indexer adopts the attention cache's cells for these rows: two find_slot calls
    // over the same window agree only while both caches see the same occupancy, which a restore cannot promise
    llama_kv_cache::slot_info_vec_t sinfos_attn;

    try {
        get_mem_attn()->state_read_span_sinfo(io, seq_id, &sinfos_attn, nullptr);

        // [TAG_HYBRID_IDX_STATE] must mirror the write order in state_write_span_rows
        if (mem_idx) {
            mem_idx->state_read_span_sinfo(io, seq_id, nullptr, &sinfos_attn);

            // row i of the indexer section went into the cell the attention part put its row i in. That is the
            // same token only while both parts list a span's rows in one order: check it, a slip is silent otherwise
            for (const auto & si : sinfos_attn) {
                for (size_t k = 0; k < si.idxs.size(); ++k) {
                    for (const uint32_t idx : si.idxs[k]) {
                        if (get_mem_attn()->cell_pos(si.strm[k], idx) != mem_idx->cell_pos(si.strm[k], idx)) {
                            throw std::runtime_error("span install: an indexer row landed on another token's cell");
                        }
                    }
                }
            }

            // these are new cells, so whatever the pooled indexer remembered about them no longer holds
            if (!sinfos_attn.empty()) {
                mem_idx_stale_set(seq_id, 0);
            }
        }
    } catch (...) {
        // only this span goes, from both caches, so they agree again and the groups before it stay for the caller
        // to keep. A whole-sequence drop here zeroes every cell of the conversation one memset at a time
        if (mem_idx) {
            mem_idx->state_span_undo(seq_id, sinfos_attn);
            mem_idx_stale_set(seq_id, 0);
        }
        get_mem_attn()->state_span_undo(seq_id, sinfos_attn);

        throw;
    }
}

void llama_memory_hybrid_idx::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    // note: repeats llama_memory_hybrid::state_read
    // the indexer needs the attention cache's cells, and a half-failed restore must leave all three caches alike

    // [TAG_HYBRID_IDX_SINFO]
    // the indexer restore adopts the attention cache's layout instead of searching for cells of its own
    // two find_slot calls agree only while both caches see the same occupancy, which a restore cannot promise
    llama_kv_cache::slot_info_vec_t sinfos_attn;

    try {
        // the indexer cache has the SWA type of the attention cache, so both read the same partial state
        get_mem_attn()->state_read_sinfo(io, seq_id, flags, mem_idx ? &sinfos_attn : nullptr, nullptr);

        get_mem_recr()->state_read(io, seq_id, flags);

        // [TAG_HYBRID_IDX_STATE] must mirror the write order in state_write
        if (mem_idx) {
            mem_idx->state_read_sinfo(io, seq_id, flags, nullptr, &sinfos_attn);
            // a restore that rewrites cells does it behind the pool layout's back
            if (!sinfos_attn.empty()) {
                mem_idx_stale_set(seq_id, 0);
            }
        }

    } catch (...) {
        // a half-restored context is the one state the indexer cannot fix by itself: attention holds new cells, the indexer old ones
        // drop what was being restored from all of them, which is a state they do agree on.
        state_drop(seq_id);

        throw;
    }
}

void llama_memory_hybrid_idx::state_drop(llama_seq_id seq_id) {
    // dropped directly, not via seq_rm: the recurrent cache may refuse it and then only the other two get cleared
    if (seq_id < 0) {
        clear(true);

        return;
    }

    get_mem_attn()->state_clear(seq_id);
    get_mem_recr()->seq_rm(seq_id, -1, -1);

    if (mem_idx) {
        mem_idx->state_clear(seq_id);
        mem_idx_stale_set(seq_id, 0);
    }
}

llama_kv_cache * llama_memory_hybrid_idx::get_mem_idx() const {
    return mem_idx.get();
}

//
// llama_memory_hybrid_idx_context
//

// streams in each ubatch's slot info, matching get_k/get_v's `ns`
static std::vector<uint32_t> llama_memory_hybrid_idx_ns(const llama_kv_cache::slot_info_vec_t & sinfos) {
    std::vector<uint32_t> res;
    res.reserve(sinfos.size());

    for (const auto & sinfo : sinfos) {
        res.push_back(sinfo.s1 - sinfo.s0 + 1);
    }

    return res;
}

// Which cells of a sequence make up which pool, for the whole cache.
struct llama_memory_hybrid_idx::kpool_layout {
    struct seq {
        llama_pos pos_min = 0;
        uint32_t  strm    = 0; // Stream holding this sequence's cells
        std::vector<std::pair<llama_pos, uint32_t>> cells; // Position and stream local cell pairs, sorted by position.
        std::vector<uint32_t> pools;

        // Where the pool scan stopped, so an append resumes instead of starting over.
        size_t j_next = 0;

        // take the vectors' capacity back: a sequence that holds no cells keeps nothing, and one that shrank
        // far below its old size gives the excess back instead of holding its peak for the layout's life
        void release() {
            std::vector<std::pair<llama_pos, uint32_t>>().swap(cells);
            std::vector<uint32_t>().swap(pools);
            pos_min = 0;
            strm    = 0;
            j_next  = 0;
        }

        void trim() {
            if (cells.capacity() > 2*cells.size() + 4096) {
                std::vector<std::pair<llama_pos, uint32_t>>(cells.begin(), cells.end()).swap(cells);
            }
            if (pools.capacity() > 2*pools.size() + 1024) {
                std::vector<uint32_t>(pools.begin(), pools.end()).swap(pools);
            }
        }
    };

    std::array<seq, LLAMA_MAX_SEQ> seqs;

    uint32_t n_pool_real = 0;
};

// Which pools of the layout the current ubatch must re-pool, in the layout's pool order.
struct llama_memory_hybrid_idx_context::kpool_state {
    std::vector<uint32_t> is_new;
    std::vector<uint32_t> rep_gen; // per global cell, the generation that last marked a pool with that rep
    uint32_t generation = 0;

    uint32_t n_pool_real = 0;
    uint32_t n_pool_ub   = 0; // pools of the ubatch's sequences, the only ones the indexer scores
    uint32_t n_new       = 0;
    uint32_t n_new_g     = 1; // graph size of the new pool list, stable across decode steps
    uint32_t pad         = 64; // the pool count is padded to a multiple of this, see kpool_pad
    uint32_t n_pool_cap  = 0;  // graph pool count: the most pools an ubatch of this layout can hold, padded
    // the live pool count of the ubatch, padded as the shape used to be; bounds what the input fills and the
    // ops read, the graph tensors are sized by n_pool_cap so no depth step changes their shape
    uint32_t n_pool_live = 0;

    // [qsa-bd] the widest sequence's pools, padded and capped like the pool count
    uint32_t n_pool_seq      = 0;
    uint32_t pad_seq         = 64;
    uint32_t n_pool_seq_cap  = 0;
    uint32_t n_pool_seq_live = 0;
    std::vector<llama_memory_hybrid_idx_context::kpool_run> runs;

    // the pool count of the graph: fixed by the ubatch layout, independent of its pools
    uint32_t n_pool_graph() const;
    uint32_t n_pool_seq_graph() const;
};

namespace {

// The last padded pool is always unused.
uint32_t kpool_pad(uint32_t n_pool, uint32_t pad = 64) {
    return std::max<uint32_t>(pad, GGML_PAD(n_pool + 1, pad));
}


// Rank of (pos, cell) in a sequence's cells sorted by position then cell, or -1 when absent.
// In order mode the rank alone places a token: cells sharing a position (M-RoPE images) have distinct ranks.
int64_t kpool_rank(const std::vector<std::pair<llama_pos, uint32_t>> & cells, llama_pos pos, uint32_t cell) {
    auto it = std::lower_bound(cells.begin(), cells.end(), std::make_pair(pos, cell));
    return it != cells.end() && it->second == cell && it->first == pos ? it - cells.begin() : -1;
}

}

uint32_t llama_memory_hybrid_idx_context::kpool_state::n_pool_graph() const {
    return n_pool_cap > 0 ? n_pool_cap : kpool_pad(n_pool_ub, pad);
}

uint32_t llama_memory_hybrid_idx_context::kpool_state::n_pool_seq_graph() const {
    return n_pool_seq_cap > 0 ? n_pool_seq_cap : kpool_pad(n_pool_seq, pad_seq);
}

llama_memory_hybrid_idx::~llama_memory_hybrid_idx() = default;

uint32_t llama_memory_hybrid_idx::get_n_seq_pools_max() const {
    GGML_ASSERT(mem_idx != nullptr && get_kpool() > 0);
    const uint32_t n_cells = n_seq_cells_max > 0 ? std::min(n_seq_cells_max, mem_idx->get_size()) : mem_idx->get_size();
    return n_cells / get_kpool();
}

uint32_t llama_memory_hybrid_idx::get_n_pool_reserve(uint32_t n_seqs) const {
    const uint64_t n = uint64_t(get_n_seq_pools_max()) * n_seqs;
    GGML_ASSERT(n <= UINT32_MAX - 1024);
    return (uint32_t) n;
}

uint32_t llama_memory_hybrid_idx::get_n_new_max() const {
    uint32_t n = get_n_pool_reserve(mem_idx->get_n_seq_max());
    // distinct rep cells: sequences sharing cells may still group them into different pools
    if (n_seq_cells_max > 0) {
        n = std::min(n, mem_idx->get_size());
    }
    // kpool_build_state marks at most ubatch.n_tokens/kpool + ubatch.n_seqs_unq pools new, and a ubatch is at
    // most n_ubatch tokens over n_seq_max sequences: the reserve graph's new-pool list is that, not a whole
    // pool list. At 6 seats and kpool 4 that is 519 entries where it was 262144 (512 MiB of gathered keys).
    const uint32_t kpool = get_kpool();
    if (n_ubatch > 0 && kpool > 0) {
        const uint32_t n_seqs = mem_idx->get_n_seq_max();
        n = std::min(n, (n_ubatch + n_seqs - 1)/kpool + n_seqs);
    }
    return std::max(n, 1u);
}

const llama_memory_hybrid_idx::kpool_layout & llama_memory_hybrid_idx::kpool_layout_get() const {
    GGML_ASSERT(kpool_lay != nullptr);

    return *kpool_lay;
}

// cells checked before the end of the kept part of a layout, covers a speculative step's rejected drafts
static constexpr uint32_t KPOOL_KEEP_CHECK = 16;

// Pools are fixed by the positions relative to the sequence's first one, so the layout survives a plain
// append. A sequence edit can regroup them, and mem_idx_stale tells us it happened.
const llama_memory_hybrid_idx::kpool_layout & llama_memory_hybrid_idx::kpool_layout_update() {
    GGML_ASSERT(mem_idx != nullptr);

    if (!kpool_lay) {
        kpool_lay = std::make_unique<kpool_layout>();
    }

    auto & lay = *kpool_lay;

    const uint32_t kpool       = get_kpool();
    const uint32_t n_stream_kv = mem_idx->get_n_stream();
    const bool     unified     = n_stream_kv == 1;

    lay.n_pool_real = 0;

    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        auto & sq = lay.seqs[s];

        // a non unified cache gives each sequence its own stream, with stream local cell indices
        if (!unified && s >= (llama_seq_id) n_stream_kv) {
            sq.release();
            continue;
        }

        const auto & cells = mem_idx->get_cells(unified ? 0 : s);
        const auto & sp    = cells.seq_pos_get(s);

        // no cells, no layout: the vectors keep no slab for a sequence that is gone
        if (sp.empty()) {
            sq.release();
            continue;
        }

        sq.strm = unified ? 0 : mem_idx->get_stream(s);

        // an append (POS_CLEAN) or an edit after pos_min keeps every cell and pool before the stale position
        // speculative decoding edits the end of the sequence on each rejected draft, a full rebuild there costs O(n_ctx) per step
        const llama_pos stale = mem_idx_stale[s];
        bool keep = !sq.cells.empty() && !sp.empty() && sq.pos_min == sp.begin()->first && stale > sq.pos_min;
        if (keep) {
            if (stale != POS_CLEAN) {
                const auto cut = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(stale, uint32_t(0)));
                sq.cells.erase(cut, sq.cells.end());
                while (!sq.pools.empty() && sq.pools.back() + kpool > sq.cells.size()) {
                    sq.pools.pop_back();
                }
                sq.j_next = sq.pools.empty() ? 0 : sq.pools.back() + kpool;
            }
            auto it = stale == POS_CLEAN ? sp.upper_bound(sq.cells.back()) : sp.lower_bound(std::make_pair(stale, uint32_t(0)));
            // the kept cells end where the appended ones start: an edit nobody marked (rejected drafts re-drafted
            // into other cells) shows there, while the count alone can still match
            auto a = sq.cells.end();
            auto b = it;
            for (uint32_t k = 0; keep && k < KPOOL_KEEP_CHECK && a != sq.cells.begin(); ++k) {
                keep = b != sp.begin() && *--a == *--b;
            }
            for (; keep && it != sp.end(); ++it) {
                sq.cells.push_back(*it);
            }
            keep = keep && sq.cells.size() == sp.size();
            if (!keep) {
                // the pooled keys of the old grouping are stale too
                mem_idx_stale_set(s, 0);
            }
        }

        // a new sequence, an edit at or before pos_min, or cells that do not match: group the whole sequence again
        if (!keep) {
            // sized exactly to the cells, so a rebuilt layout does not inherit the peak of an older one
            std::vector<std::pair<llama_pos, uint32_t>>(sp.begin(), sp.end()).swap(sq.cells);
            std::vector<uint32_t>().swap(sq.pools);
            sq.j_next  = 0;
            sq.pos_min = sp.begin()->first;
        }

        // Pools start at the first valid token
        size_t j = sq.j_next;
        if (hparams_idx.indexer_kpool_by_order) {
            // consecutive cells in sequence order, whatever their positions
            for (; j + kpool <= sq.cells.size(); j += kpool) {
                sq.pools.push_back((uint32_t) j);
            }
        } else {
            while (j + kpool <= sq.cells.size()) {
                const llama_pos p0 = sq.cells[j].first;
                if ((p0 - sq.pos_min) % (llama_pos) kpool != 0) {
                    ++j;
                    continue;
                }
                bool ok = true;
                for (uint32_t k = 1; k < kpool; ++k) {
                    if (sq.cells[j + k].first != p0 + (llama_pos) k) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    sq.pools.push_back((uint32_t) j);
                    j += kpool;
                } else {
                    ++j;
                }
            }
        }
        sq.j_next = j;
        sq.trim();

        lay.n_pool_real += (uint32_t) sq.pools.size();
    }

    return lay;
}

// the reserve already sizes every sequence to its own cap (shared cells included), so kpool_shared_update never grows it
uint32_t llama_memory_hybrid_idx::kpool_n_max() const {
    return get_n_pool_reserve(mem_idx->get_n_seq_max());
}

bool llama_memory_hybrid_idx::kpool_shared_update(const llama_ubatch_vec & ubatches) {
    // only a unified cache shares cells between sequences
    if (!mem_idx || get_kpool() == 0 || kpool_shared || mem_idx->get_n_stream() != 1) {
        return false;
    }

    const auto & cells = mem_idx->get_cells(0);

    std::array<uint32_t, LLAMA_MAX_SEQ> n_cells;
    uint64_t n_cells_all = 0;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        n_cells[s] = (uint32_t) cells.seq_pos_get(s).size();
        n_cells_all += n_cells[s];
    }

    bool shared = n_cells_all > cells.get_used();
    for (const auto & ubatch : ubatches) {
        for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
            for (int32_t k = 0; k < ubatch.n_seq_id[i]; ++k) {
                n_cells[ubatch.seq_id[i][k]]++;
            }
            shared = shared || ubatch.n_seq_id[i] > 1;
        }
    }

    // without shared cells the pools cannot pass the bound, a batch that does not fit fails in prepare
    if (!shared) {
        return false;
    }

    uint64_t n_pool = 0;
    for (const uint32_t n : n_cells) {
        n_pool += n / get_kpool();
    }

    if (n_pool <= kpool_n_max()) {
        return false;
    }

    const uint32_t n_pool_max = kpool_n_max();

    kpool_shared = true;
    kpool_stale  = true;

    LLAMA_LOG_INFO("%s: sequences share cells, the graph reserve grows from %u to %u pools\n", __func__, n_pool_max, kpool_n_max());

    return true;
}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(llama_memory_status status) :
    llama_memory_hybrid_context(status) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(llama_memory_hybrid_idx * mem) :
    llama_memory_hybrid_context(mem),
    mem(mem),
    // graph reservation walks a full context, and qwen4exp builds the sparse attention only when this is set
    // without it the reserved worst case is the dense graph, so ggml-alloc must grow the buffer on the first decode
    ns_ubatch(mem->get_mem_idx() == nullptr ?
        std::vector<uint32_t>() : std::vector<uint32_t>{ mem->get_mem_idx()->get_n_stream() }),
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        new llama_kv_cache_context(mem->get_mem_idx())) {
    if (kpool_track()) {
        mem->kpool_layout_update();
        auto st = kpool_build_sizes();
        const auto * idx = mem->get_mem_idx();
        st.n_pool_ub   = mem->get_n_pool_reserve(idx->get_n_seq_max());
        st.n_pool_real = std::max(st.n_pool_real, st.n_pool_ub);
        st.n_new   = mem->get_n_new_max();
        st.n_new_g = std::max(st.n_new, 1u);
        // the widest pad a ubatch can take, so no runtime pool count pads past the reserve
        st.pad = std::max<uint32_t>(64u, llama_kv_decode_pad() / std::max<uint32_t>(1u, mem->get_kpool()));
        st.n_pool_seq = mem->get_n_seq_pools_max();
        st.pad_seq    = st.pad;
        st.n_pool_cap      = kpool_pad(st.n_pool_ub, st.pad);
        st.n_pool_seq_cap  = kpool_pad(st.n_pool_seq, st.pad);
        st.n_pool_live     = st.n_pool_cap;
        st.n_pool_seq_live = st.n_pool_seq_cap;
        kpool_st = std::make_unique<kpool_state>(std::move(st));
        i_kpool  = 0;
    }
}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(
        llama_memory_hybrid_idx * mem,
                  llama_context * lctx,
                           bool   optimize) :
    llama_memory_hybrid_context(mem, lctx, optimize),
    mem(mem),
    // update() applies a pending cross-stream seq_cp, else the copy keeps stale indexer keys
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        mem->get_mem_idx()->init_update(lctx, optimize)),
    reserve_stale(mem->kpool_reserve_stale()) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(
        llama_memory_hybrid_idx * mem,
                slot_info_vec_t   sinfos_attn,
                slot_info_vec_t   sinfos_idx,
      llama_ubatch_vec   ubatches) :
    // note: the base copies the ubatches; ctx_idx gets a copy of its own
    llama_memory_hybrid_context(mem, std::move(sinfos_attn), ubatches),
    mem(mem),
    ns_ubatch(llama_memory_hybrid_idx_ns(sinfos_idx)),
    sinfos_kpool(mem->get_mem_idx() != nullptr && mem->get_kpool() > 0 && mem->get_kpool_by_order() ? sinfos_idx : slot_info_vec_t()),
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        new llama_kv_cache_context(mem->get_mem_idx(), std::move(sinfos_idx), ubatches)) {
}

// LLAMA_KPOOL_SPARE_MAX_MIB: bytes one thread keeps in the spare k-pool state and the cell scratch (default 4)
static size_t kpool_spare_cap_bytes() {
    static const size_t cap = [] {
        const char * e = getenv("LLAMA_KPOOL_SPARE_MAX_MIB");
        const long mib = e != nullptr ? atol(e) : 4;
        return (size_t) std::max(0L, mib) << 20;
    }();
    return cap;
}

static size_t kpool_state_bytes(const llama_memory_hybrid_idx_context::kpool_state & st) {
    return st.is_new.capacity()  * sizeof(uint32_t) + st.rep_gen.capacity() * sizeof(uint32_t);
}

// the cell scratch set_input_kpool keeps between ubatches; the guard releases it past the cap at the end of
// every call, and at thread exit
static thread_local std::vector<uint8_t> g_kpool_cell_state;
struct kpool_cell_state_guard {
    ~kpool_cell_state_guard() {
        if (g_kpool_cell_state.capacity() > kpool_spare_cap_bytes()) {
            std::vector<uint8_t>().swap(g_kpool_cell_state);
        }
    }
};

// observation for the cap test: bytes one thread still holds in the spare state and the cell scratch
size_t llama_kpool_cell_state_bytes() {
    return g_kpool_cell_state.capacity();
}

// a context lives for one decode: its k-pool state goes back here for the next one instead of being freed, so its
// per-cell vectors keep their capacity (every field is rebuilt by kpool_build_state; generations only compare equal)
// a state larger than the cap is dropped, so an elastic pool growth does not leave its high-water mark on every thread
static thread_local std::unique_ptr<llama_memory_hybrid_idx_context::kpool_state> g_kpool_spare;

size_t llama_kpool_spare_bytes() {
    return g_kpool_spare ? kpool_state_bytes(*g_kpool_spare) : 0;
}

llama_memory_hybrid_idx_context::~llama_memory_hybrid_idx_context() {
    if (kpool_st && !g_kpool_spare && kpool_state_bytes(*kpool_st) <= kpool_spare_cap_bytes()) {
        g_kpool_spare = std::move(kpool_st);
    }
}

bool llama_memory_hybrid_idx_context::next() {
    // Clear only after a successful ubatch, and only the marks its apply() read.
    if (stale_read && i_kpool == i_cur) {
        mem->mem_idx_stale_consume(mem_idx_stale_gen_batch);
    }

    if (ctx_idx) {
        ctx_idx->next();
    }

    ++i_cur;

    return llama_memory_hybrid_context::next();
}

bool llama_memory_hybrid_idx_context::apply() {
    bool res = llama_memory_hybrid_context::apply();

    if (ctx_idx) {
        res = res & ctx_idx->apply();
    }

    if (reserve_stale) {
        mem->kpool_reserve_done();
    }

    // Extend the pool layout with this ubatch's cells, then pick what it must re-pool.
    if (res && kpool_track()) {
        mem->kpool_layout_update();
        // Sequence edits force the touched positions to re-pool, the layout update can add one.
        mem_idx_stale_batch     = mem->mem_idx_stale_get();
        mem_idx_stale_gen_batch = mem->mem_idx_stale_gen_get();
        stale_read              = true;
        if (!kpool_st) {
            if (g_kpool_spare && kpool_state_bytes(*g_kpool_spare) > kpool_spare_cap_bytes()) {
                g_kpool_spare.reset();
            }
            kpool_st = g_kpool_spare ? std::move(g_kpool_spare) : std::make_unique<kpool_state>();
        }
        kpool_build_state(get_ubatch());
        i_kpool  = i_cur;
    }

    return res;
}

llama_memory_status llama_memory_hybrid_idx_context::get_status() const {
    const llama_memory_status res = llama_memory_hybrid_context::get_status();

    // a new pool bound is an update: the context reserves its worst-case graph again after it
    if (res == LLAMA_MEMORY_STATUS_NO_UPDATE && reserve_stale) {
        return LLAMA_MEMORY_STATUS_SUCCESS;
    }

    return res;
}

bool llama_memory_hybrid_idx_context::kpool_track() const {
    // Derived from mem instead of being cached.
    return mem != nullptr && mem->get_mem_idx() != nullptr && mem->get_kpool() > 0 && !ns_ubatch.empty();
}

const llama_kv_cache_context * llama_memory_hybrid_idx_context::get_idx() const {
    return static_cast<const llama_kv_cache_context *>(ctx_idx.get());
}

uint32_t llama_memory_hybrid_idx_context::get_n_stream() const {
    GGML_ASSERT(i_cur < ns_ubatch.size());

    return ns_ubatch[i_cur];
}

llama_memory_hybrid_idx_context::kpool_access::kpool_access(ggml_context * ctx, ggml_tensor * k, int64_t n_embd) : ctx(ctx) {
    // rows are the per-token part (glm5-next: key | gate, qwen4exp: key), then the pooled key
    const int64_t n_tok = k->ne[0] - n_embd;
    GGML_ASSERT(n_tok > 0 && n_tok % n_embd == 0);

    const int64_t n_cells = k->ne[1]*k->ne[2];

    // Pool indices can refer to other streams. Revisit these full-storage views if that changes:
    // https://github.com/ggml-org/llama.cpp/pull/27773#discussion_r4130905603
    key_gate = ggml_view_2d(ctx, k, n_tok,  n_cells, k->nb[1], 0);
    pooled   = ggml_view_2d(ctx, k, n_embd, n_cells, k->nb[1], ggml_row_size(k->type, n_tok));
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::gather_key_gate(ggml_tensor * idxs) const {
    return ggml_get_rows(ctx, key_gate, idxs);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::scatter_pooled(ggml_tensor * values, ggml_tensor * idxs) const {
    return ggml_set_rows(ctx, pooled, values, idxs);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::gather_pooled(ggml_tensor * idxs) const {
    return ggml_get_rows(ctx, pooled, idxs);
}

llama_memory_hybrid_idx_context::kpool_access llama_memory_hybrid_idx_context::get_kpool_access(
        ggml_context * ctx, int32_t il, int64_t n_embd) const {
    GGML_ASSERT(mem != nullptr && mem->get_mem_idx() != nullptr);

    return kpool_access(ctx, mem->get_mem_idx()->get_k_storage(il), n_embd);
}

// k-pool DSA indexer (glm5-next, qwen4exp QSA)

// Sizes only, used by the full cache context so get_n_kpool() works during graph reserve.
llama_memory_hybrid_idx_context::kpool_state llama_memory_hybrid_idx_context::kpool_build_sizes() const {
    const auto & lay = mem->kpool_layout_get();

    kpool_state st;
    st.n_pool_real = lay.n_pool_real;

    return st;
}

// Which pools this ubatch must re-pool.
// Pool cache lifecycle:
// 1. cpy_k writes each token's key | gate into its idx cache row, pooled slot are zeroed.
// 2. This marks the pools the ubatch touches or completes as new, during decode that's one pool every kpool tokens, zero elsewise.
// 3. The graph pools only the new pools and set_rows each result into the pooled slot of the pool's last member row.
// 4. All pools are gathered in one get_rows via pool_cells, fresh ones just written, older ones from whatever batch last wrote them.
// A seq_* edit regroups the pools from the edited position on, so it stales them and the first ubatch of the next batch
// rebuilds them from the still-valid key | gate rows, rewriting the (possibly different) rep rows.
// Orphaned pooled slots are never cleared, a slot is only ever read through pool_cells, which follows the current grouping.
void llama_memory_hybrid_idx_context::kpool_build_state(const llama_ubatch & ubatch) {
    const auto & lay = mem->kpool_layout_get();
    auto & st = *kpool_st;

    const auto *   idx     = mem->get_mem_idx();
    const uint32_t kv_size = idx->get_size();
    const uint32_t kpool   = mem->get_kpool();

    st.n_pool_real = lay.n_pool_real;
    st.n_new       = 0;
    if (++st.generation == 0) {
        std::fill(st.is_new.begin(),  st.is_new.end(),  0);
        std::fill(st.rep_gen.begin(), st.rep_gen.end(), 0);
        st.generation = 1;
    }
    st.is_new.resize(lay.n_pool_real, 0);
    st.rep_gen.resize((size_t) kv_size*idx->get_n_stream(), 0);

    std::array<uint32_t, LLAMA_MAX_SEQ> pool_start;

    // a pool is marked once per rep: sequences sharing cells (a seq_cp, or tokens decoded for several sequences)
    // share their pools, whose single pooled row they all read through pool_cells, so the scatter rows stay unique
    auto mark = [&](llama_seq_id s, size_t k) {
        const auto & sq  = lay.seqs[s];
        const size_t rep = (size_t) sq.strm*kv_size + sq.cells[sq.pools[k] + kpool - 1].second;
        if (st.rep_gen[rep] != st.generation) {
            st.rep_gen[rep] = st.generation;
            st.is_new[pool_start[s] + k] = st.generation;
            ++st.n_new;
        }
    };

    uint32_t ip = 0;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        const auto & sq = lay.seqs[s];
        pool_start[s] = ip;
        ip += (uint32_t) sq.pools.size();

        // A sequence edit invalidates only pools ending after the edited position.
        const llama_pos stale_from = mem_idx_stale_batch[s];
        if (stale_from == llama_memory_hybrid_idx::POS_CLEAN) {
            continue;
        }

        auto first = std::lower_bound(sq.pools.begin(), sq.pools.end(), stale_from,
                [&](uint32_t j, llama_pos p) { return sq.cells[j + kpool - 1].first < p; });
        for (auto it = first; it != sq.pools.end(); ++it) {
            mark(s, it - sq.pools.begin());
        }
    }
    GGML_ASSERT(ip == st.is_new.size());

    // the indexer scores only the pools of the ubatch's sequences
    st.n_pool_ub = 0;
    for (uint32_t i = 0; i < ubatch.n_seqs_unq; ++i) {
        st.n_pool_ub += (uint32_t) lay.seqs[ubatch.seq_id_unq[i]].pools.size();
    }

    // LLAMA_DECODE_PAD: small ubatches pad the pool count like n_kv, so the graph keeps its shape as long
    // a series of sizes pads to the size holding n_pool + 1 pools, as kpool_pad keeps the last one unused
    const uint32_t n_pool_cells = (st.n_pool_ub + (llama_kv_pad_geom().empty() ? 0 : 1))*kpool;
    st.pad = std::max<uint32_t>(64u, llama_kv_pad_cells(ubatch.n_tokens, n_pool_cells) / std::max<uint32_t>(1u, kpool));
    // the graph tensors are sized to the most pools a ubatch of this sequence layout can hold, known from the
    // layout and the memory alone, so a deeper conversation keeps the same shape and reuses the graph; the live
    // pool count below masks the entries past it.
    const uint32_t pad_cap = std::max<uint32_t>(64u, llama_kv_decode_pad() / std::max<uint32_t>(1u, kpool));
    st.n_pool_cap = kpool_pad(mem->get_n_pool_reserve(std::max<uint32_t>(1u, ubatch.n_seqs_unq)), pad_cap);
    st.n_pool_live = std::min(kpool_pad(st.n_pool_ub, st.pad), st.n_pool_cap);

    // [qsa-bd] runs of one sequence's tokens, and where each sequence's pools start in the pool list: the list holds
    // the pools of the ubatch's sequences in sequence order, see set_input_kpool
    {
        std::array<uint32_t, LLAMA_MAX_SEQ> lead;
        std::array<bool, LLAMA_MAX_SEQ> in_ub{};
        for (uint32_t i = 0; i < ubatch.n_seqs_unq; ++i) {
            in_ub[ubatch.seq_id_unq[i]] = true;
        }
        uint32_t acc = 0;
        st.n_pool_seq = 0;
        for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
            lead[s] = acc;
            if (in_ub[s]) {
                const uint32_t n = (uint32_t) lay.seqs[s].pools.size();
                acc += n;
                st.n_pool_seq = std::max(st.n_pool_seq, n);
            }
        }
        st.runs.clear();
        for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
            const llama_seq_id s = ubatch.seq_id[i][0];
            if (st.runs.empty() || ubatch.seq_id[i - 1][0] != s) {
                st.runs.push_back({ i, 0, lead[s] });
            }
            st.runs.back().nt++;
        }
        const uint32_t n_seq_cells = (st.n_pool_seq + (llama_kv_pad_geom().empty() ? 0 : 1))*kpool;
        st.pad_seq = std::max<uint32_t>(64u, llama_kv_pad_cells(ubatch.n_tokens, n_seq_cells) / std::max<uint32_t>(1u, kpool));
        st.n_pool_seq_cap  = kpool_pad(mem->get_n_seq_pools_max(), pad_cap);
        st.n_pool_seq_live = std::min(kpool_pad(st.n_pool_seq, st.pad_seq), st.n_pool_seq_cap);
    }

    // in order mode a token's cell gives its rank, and the rank its pool: positions cannot, as an image shares one
    const bool by_order = mem->get_kpool_by_order();
    const auto *   sinfo = by_order ? &sinfos_kpool[i_cur] : nullptr;
    const uint32_t n_tps = by_order ? (uint32_t) sinfo->size() : 0;

    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        const llama_pos p = ubatch.pos[i];
        for (int32_t k = 0; k < ubatch.n_seq_id[i]; ++k) {
            const llama_seq_id s = ubatch.seq_id[i][k];
            const auto & sq = lay.seqs[s];
            if (by_order) {
                const int64_t r = kpool_rank(sq.cells, p, sinfo->idxs[i / n_tps][i % n_tps]);
                GGML_ASSERT(r >= 0);
                if ((size_t) r / kpool < sq.pools.size()) {
                    mark(s, (size_t) r / kpool);
                }
                continue;
            }
            auto it = std::upper_bound(sq.pools.begin(), sq.pools.end(), p,
                    [&](llama_pos pos, uint32_t j) { return pos < sq.cells[j].first; });
            if (it == sq.pools.begin()) {
                continue;
            }
            --it;
            if (p <= sq.cells[*it + kpool - 1].first) {
                mark(s, it - sq.pools.begin());
            }
        }
    }

    // a ubatch touches at most t_s/kpool + 1 pools per sequence, pad to that bound so the graph keeps its shape
    // as the count moves; the bound depends on the ubatch layout only, never on the depth
    const uint32_t n_pool_max = mem->get_n_new_max();
    const uint32_t bound = ubatch.n_tokens/kpool + ubatch.n_seqs_unq;
    st.n_new_g = std::max({st.n_new, 1u, std::min(bound, n_pool_max)});
}

const llama_memory_hybrid_idx_context::kpool_state & llama_memory_hybrid_idx_context::kpool_cur() const {
    GGML_ASSERT(kpool_st != nullptr && i_kpool == i_cur && "k-pool state read before apply()");

    return *kpool_st;
}

uint32_t llama_memory_hybrid_idx_context::get_n_kpool() const {
    return kpool_cur().n_pool_graph();
}

uint32_t llama_memory_hybrid_idx_context::get_n_kpool_new() const {
    return kpool_cur().n_new_g;
}

uint32_t llama_memory_hybrid_idx_context::get_n_kpool_seq() const {
    return kpool_cur().n_pool_seq_graph();
}

const std::vector<llama_memory_hybrid_idx_context::kpool_run> & llama_memory_hybrid_idx_context::get_kpool_runs() const {
    return kpool_cur().runs;
}

void llama_memory_hybrid_idx_context::set_input_kpool(ggml_tensor * pool_cells, ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
        ggml_tensor * sel_mask, ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep,
        const llama_ubatch * ubatch, ggml_tensor * new_pool_pos, ggml_tensor * pool_cells_seq, ggml_tensor * pool_lead,
        const std::vector<ggml_tensor *> * mask_chunks) const {
    GGML_ASSERT(mem != nullptr && mem->get_mem_idx() != nullptr);
    // a graph that only writes the cache (LLAMA_QWEN4EXP_MTP_KV_ONLY) leaves the selection inputs unallocated
    const bool sel_inputs = pool_cells->buffer != nullptr;
    GGML_ASSERT(sel_inputs == (pool_idxs->buffer != nullptr) && sel_inputs == (pool_mask->buffer != nullptr) &&
            sel_inputs == (tail_idxs->buffer != nullptr) && (sel_inputs || sel_mask == nullptr));
    GGML_ASSERT(!sel_inputs || ggml_backend_buffer_is_host(pool_cells->buffer));
    GGML_ASSERT(!sel_inputs || ggml_backend_buffer_is_host(pool_idxs->buffer));
    GGML_ASSERT(!sel_inputs || ggml_backend_buffer_is_host(pool_mask->buffer));
    GGML_ASSERT(!sel_inputs || ggml_backend_buffer_is_host(tail_idxs->buffer));

    const uint32_t kpool = mem->get_kpool();
    const uint32_t n_kv  = get_idx()->get_n_kv();

    const auto & st  = kpool_cur();
    const auto & lay = mem->kpool_layout_get();

    const uint32_t n_tokens = ubatch->n_tokens;
    const uint32_t n_pool   = (uint32_t) pool_cells->ne[0];
    const uint32_t n_new    = st.n_new;
    // the graph always pools at least one entry, padded to a stable bound, see kpool_build_state
    const uint32_t n_new_g  = st.n_new_g;

    const bool by_order = mem->get_kpool_by_order();

    // [qsa-bd] the mask is over the token's own run, n_pool_seq wide: one I32 visible-key count per row
    const bool     bd       = pool_cells_seq != nullptr;
    const uint32_t n_mask   = bd ? (uint32_t) pool_cells_seq->ne[0] : n_pool;

    GGML_ASSERT(n_pool == st.n_pool_graph());
    GGML_ASSERT(st.n_pool_ub <= st.n_pool_live && st.n_pool_live <= n_pool);
    GGML_ASSERT(!bd || st.n_pool_seq_live <= n_mask);
    GGML_ASSERT(st.is_new.size() == st.n_pool_real);
    const bool     mask_split = mask_chunks != nullptr && !mask_chunks->empty();
    const bool     mask_bits  = pool_mask->type == GGML_TYPE_MASK_BIT;
    uint32_t       mask_rows  = (uint32_t) pool_mask->ne[1];
    if (mask_split) {
        mask_rows = 0;
        for (ggml_tensor * nc : *mask_chunks) {
            GGML_ASSERT(nc->type == GGML_TYPE_I32 && nc->ne[0] == 1);
            GGML_ASSERT(!sel_inputs || ggml_backend_buffer_is_host(nc->buffer));
            mask_rows += (uint32_t) nc->ne[1];
        }
    }
    GGML_ASSERT(mask_rows == n_tokens && bd == mask_split);
    GGML_ASSERT(mask_split || (mask_bits ? (pool_mask->ne[0] == (int64_t) GGML_PAD(n_mask, 32) && ggml_mask_n_kv(pool_mask) == (int64_t) n_mask)
                                         : pool_mask->ne[0] == (int64_t) n_mask));
    GGML_ASSERT(!bd || (pool_lead != nullptr && pool_lead->ne[0] == (int64_t) n_tokens &&
                        pool_cells_seq->ne[1] == (int64_t) st.runs.size() && n_mask == st.n_pool_seq_graph()));
    GGML_ASSERT(tail_idxs->ne[0] == (int64_t) kpool - 1 && tail_idxs->ne[1] == (int64_t) n_tokens);
    GGML_ASSERT(pool_idxs->ne[0] == (int64_t) kpool && pool_idxs->ne[1] == (int64_t) n_pool);
    GGML_ASSERT(ggml_backend_buffer_is_host(new_pool_idxs->buffer));
    GGML_ASSERT(ggml_nelements(new_pool_idxs) == (int64_t) kpool*n_new_g);
    // the graph always scatters the fresh pooled keys back into the cache, see build_qsa_sel
    GGML_ASSERT(new_pool_rep != nullptr && ggml_backend_buffer_is_host(new_pool_rep->buffer));
    GGML_ASSERT(new_pool_rep->ne[0] == (int64_t) n_new_g);
    if (new_pool_pos != nullptr) {
        GGML_ASSERT(ggml_backend_buffer_is_host(new_pool_pos->buffer));
        GGML_ASSERT(new_pool_pos->ne[0] == 4*(int64_t) n_new_g);
    }

    const uint32_t kv_size = mem->get_mem_idx()->get_size();
    const uint32_t n_stream_kv = mem->get_mem_idx()->get_n_stream();

    auto gcell = [&](const llama_memory_hybrid_idx::kpool_layout::seq & sq, uint32_t cell) {
        return (int64_t) sq.strm*kv_size + cell;
    };

    // Sequences present in this ubatch, only their pools are scored.
    std::vector<uint8_t> seq_in_ub(LLAMA_MAX_SEQ, 0);
    for (uint32_t i = 0; i < n_tokens; ++i) {
        for (int32_t k = 0; k < ubatch->n_seq_id[i]; ++k) {
            seq_in_ub[ubatch->seq_id[i][k]] = 1;
        }
    }

    // a cell of this ubatch, written before any read, so the padded pools read a finite K row
    int64_t dummy_cell = 0;
    {
        const llama_seq_id s = ubatch->seq_id[0][0];
        const auto & sq = lay.seqs[s];
        auto it = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(ubatch->pos[0], 0u));
        GGML_ASSERT(it != sq.cells.end() && it->first == ubatch->pos[0]);
        dummy_cell = gcell(sq, it->second);
    }

    // in order mode a token sees the pools and the tail up to its own rank in the sequence, which its cell pins down
    std::vector<int64_t> rank;
    if (by_order) {
        const auto &   sinfo = sinfos_kpool[i_cur];
        const uint32_t n_tps = (uint32_t) sinfo.size();

        rank.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            rank[i] = kpool_rank(lay.seqs[ubatch->seq_id[i][0]].cells, ubatch->pos[i], sinfo.idxs[i / n_tps][i % n_tps]);
            GGML_ASSERT(rank[i] >= 0);
        }
    }

    // padding and absent cells point at the n_kv sentinel row, one past the live cells
    const int32_t sentinel = (int32_t) n_kv;

    float *  gm    = nullptr;
    uint32_t n_sel = 0;
    uint32_t n_top = 0; // Pools per token in the selection.
    if (sel_mask != nullptr) {
        GGML_ASSERT(ggml_backend_buffer_is_host(sel_mask->buffer));
        GGML_ASSERT(sel_mask->type == GGML_TYPE_F32);
        GGML_ASSERT(sel_mask->ne[3] == (int64_t) n_tokens && sel_mask->ne[1] == 1 && sel_mask->ne[2] == 1);
        n_sel = (uint32_t) sel_mask->ne[0];
        // The tail slots, when selected, are the n_sel % kpool != 0 remainder.
        n_top = n_sel / kpool;
        GGML_ASSERT(n_sel % kpool == 0 || n_sel % kpool == kpool - 1);
        gm = (float *) sel_mask->data;
    }

    // pools are laid out per sequence
    std::vector<uint32_t>  seq_pool_start(LLAMA_MAX_SEQ, 0);
    std::vector<llama_pos> pool_end;
    pool_end.reserve(st.n_pool_ub);

    std::vector<int32_t> pcell_tmp, pidx_tmp;
    if (!sel_inputs) {
        pcell_tmp.resize(n_pool);
        pidx_tmp.resize((size_t) n_pool*kpool);
    }
    int32_t * pcell = sel_inputs ? (int32_t *) pool_cells->data : pcell_tmp.data();
    int32_t * pidx  = sel_inputs ? (int32_t *) pool_idxs->data  : pidx_tmp.data();
    int32_t * nidx  = (int32_t *) new_pool_idxs->data;
    int64_t * nrep  = (int64_t *) new_pool_rep->data;
    int32_t * npos  = new_pool_pos != nullptr ? (int32_t *) new_pool_pos->data : nullptr;

    if (npos != nullptr) {
        std::fill(npos, npos + 4*n_new_g, 0);
    }

    // what a padded scatter may write: 0 = no sequence holds this cell, 1 = a sequence holds it, 2 = the rep
    // of a complete pool. a padded entry re-pools a cell whose pooled slot is never read (only reps are, via
    // pool_cells), but a held row is serialised like any other and a row group is named by the hash of those
    // bytes - dirtying one re-keys a window of a conversation that did not change. that is what starting the
    // scan at 0 cost: cell 0 belongs to whoever ran the first batch of the process, so the conversation that
    // ran first published a window 0 the same conversation could not reproduce behind a filler (measured on
    // qwen4exp: 256 bytes at offset 34652 of a 32-token window's blob - the indexer's row 0, the pooled half
    // of a 512-byte row - and one duplicate group per run of the same conversation)
    const int64_t n_cells = (int64_t) kv_size*n_stream_kv;
    // kept across steps: assign() reuses its capacity, released at the end of the call when past the cap
    kpool_cell_state_guard cell_state_guard;
    std::vector<uint8_t> & cell_state = g_kpool_cell_state;
    cell_state.assign(n_new_g > n_new ? n_cells : 0, 0);

    if (!cell_state.empty()) {
        for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
            const auto & sq = lay.seqs[s];

            for (const auto & held : sq.cells) {
                const int64_t g = gcell(sq, held.second);

                if (g >= 0 && g < n_cells) {
                    cell_state[g] = 1;
                }
            }
        }
    }

    uint32_t i_new  = 0;
    uint32_t ip_all = 0;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        const auto & sq = lay.seqs[s];
        seq_pool_start[s] = (uint32_t) pool_end.size();

        for (size_t pi = 0; pi < sq.pools.size(); ++pi, ++ip_all) {
            const uint32_t j = sq.pools[pi];

            // The pooled key lives in the last member's row.
            const uint32_t rep = sq.cells[j + kpool - 1].second;
            if (!cell_state.empty()) {
                // the layout caches the indexer's cells: a resize that packed them has to rebuild it (see
                // llama_memory_hybrid_idx::n_ctx_resize), and this is where a stale one corrupted the heap
                GGML_ASSERT(gcell(sq, rep) < n_cells && "k-pool: a pooled cell outside the cache");
                cell_state[gcell(sq, rep)] = 2;
            }

            if (st.is_new[ip_all] == st.generation) {
                GGML_ASSERT(i_new < n_new);
                for (uint32_t k = 0; k < kpool; ++k) {
                    nidx[(size_t) i_new*kpool + k] = (int32_t) gcell(sq, sq.cells[j + k].second);
                }
                nrep[i_new] = gcell(sq, rep);
                if (npos != nullptr) {
                    // a pooled key is rotated to the M-RoPE position of its first member
                    const uint32_t c = sq.cells[j].second;
                    const auto &   e = mem->get_mem_idx()->get_cells(s).ext_get(c);
                    npos[0*n_new_g + i_new] = sq.cells[j].first;
                    npos[1*n_new_g + i_new] = e.y;
                    npos[2*n_new_g + i_new] = e.x;
                    npos[3*n_new_g + i_new] = sq.cells[j].first;
                }
                ++i_new;
            }

            if (!seq_in_ub[s]) {
                continue;
            }

            const uint32_t ip = (uint32_t) pool_end.size();
            GGML_ASSERT(ip + 1 < n_pool);

            pcell[ip] = (int32_t) gcell(sq, rep);
            for (uint32_t k = 0; k < kpool; ++k) {
                pidx[(size_t) ip*kpool + k] = (int32_t) sq.cells[j + k].second;
            }

            pool_end.push_back(sq.cells[j + kpool - 1].first);
        }
    }
    GGML_ASSERT(i_new == n_new);
    GGML_ASSERT(ip_all == st.n_pool_real && pool_end.size() == st.n_pool_ub);

    // Padded entries re-pool cells whose pooled slot is never read: only the reps of complete pools are read.
    // Each entry takes its own cell, entries sharing one would write it from several threads in the scatter.
    // Cells that no sequence holds come first - nobody serialises those, so the write cannot move what a window
    // hashes to. Only when every cell is held does it fall back to a held non-rep cell, where the cost is a
    // re-keyed window for that run, not a wrong answer.
    if (n_new_g > n_new) {
        const size_t n_pad = n_new_g - n_new;

        std::vector<int64_t> pad;
        pad.reserve(n_pad);

        for (int stage = 0; stage < 2 && pad.size() < n_pad; ++stage) {
            const uint8_t want = stage == 0 ? 0 : 1;

            for (int64_t c = 0; c < n_cells && pad.size() < n_pad; ++c) {
                if (cell_state[c] == want) {
                    pad.push_back(c);
                }
            }
        }

        // with kpool > 1 at most one cell in kpool is a rep, so a cell that is not one always exists;
        // running out means the layout is broken, not that the cache is full
        GGML_ASSERT(pad.size() == n_pad && "k-pool: no cell to absorb the padded scatter");

        for (uint32_t i = n_new; i < n_new_g; ++i) {
            const int64_t pad_cell = pad[i - n_new];

            for (uint32_t k = 0; k < kpool; ++k) {
                nidx[(size_t) i*kpool + k] = (int32_t) pad_cell;
            }
            nrep[i] = pad_cell;
        }
    }

    const uint32_t n_pool_real = (uint32_t) pool_end.size();
    for (uint32_t ip = n_pool_real; ip < n_pool; ++ip) {
        pcell[ip] = (int32_t) dummy_cell; // pool_cells always addresses the K storage
        for (uint32_t k = 0; k < kpool; ++k) {
            pidx[(size_t) ip*kpool + k] = sentinel;
        }
    }

    // a pool is visible when it belongs to the token's sequence and ends at or before it. rows t0 .. t0+nt-1 of the
    // ubatch go into one tensor, row i of it being token t0 + i
    auto fill_mask_rows = [&](auto * data, uint32_t t0, uint32_t nt) {
        using T = std::remove_pointer_t<decltype(data)>;
        const T keep = llama_cast<T>(0.0f);
        const T drop = llama_cast<T>(-INFINITY);

        for (uint32_t t = t0; t < t0 + nt; ++t) {
            const uint32_t     i = t;
            const llama_seq_id s = ubatch->seq_id[i][0];
            const llama_pos    p = ubatch->pos[i];

            T * row = data + (size_t) (i - t0)*n_mask;
            std::fill(row, row + n_mask, drop);

            const uint32_t p0 = seq_pool_start[s];
            const uint32_t p1 = p0 + (uint32_t) lay.seqs[s].pools.size();
            const uint32_t nv = by_order ? std::min(p1 - p0, (uint32_t) ((rank[i] + 1)/kpool)) :
                (uint32_t) (std::upper_bound(pool_end.begin() + p0, pool_end.begin() + p1, p) - (pool_end.begin() + p0));
            const uint32_t m0 = bd ? 0 : p0;
            std::fill(row + m0, row + m0 + nv, keep);

            // Finite visible pools occupy the first min(nv, n_top) ranked slots.
            if (gm != nullptr) {
                const uint32_t nvc = std::min(nv, n_top);
                float * grow = gm + (size_t) i*n_sel;
                std::fill(grow,                        grow + (size_t) nvc*kpool,  0.0f);
                std::fill(grow + (size_t) nvc*kpool,   grow + (size_t) n_top*kpool, -INFINITY);
            }
        }
    };
    auto fill_mask_rows_bits = [&](uint32_t * data, uint32_t t0, uint32_t nt) {
        const int64_t n_words = pool_mask->ne[0]/32;
        for (uint32_t t = t0; t < t0 + nt; ++t) {
            const uint32_t     i = t;
            const llama_seq_id s = ubatch->seq_id[i][0];
            const llama_pos    p = ubatch->pos[i];

            uint32_t * row = data + (size_t) (i - t0)*n_words;
            memset(row, 0, n_words*sizeof(uint32_t));

            const uint32_t p0 = seq_pool_start[s];
            const uint32_t p1 = p0 + (uint32_t) lay.seqs[s].pools.size();
            const uint32_t nv = by_order ? std::min(p1 - p0, (uint32_t) ((rank[i] + 1)/kpool)) :
                (uint32_t) (std::upper_bound(pool_end.begin() + p0, pool_end.begin() + p1, p) - (pool_end.begin() + p0));
            const uint32_t m0 = bd ? 0 : p0;
            uint32_t b = m0;
            const uint32_t b1 = m0 + nv;
            while (b < b1) {
                const uint32_t w = b >> 5;
                const uint32_t sh = b & 31;
                const uint32_t take = std::min<uint32_t>(32 - sh, b1 - b);
                const uint32_t bits = take == 32 ? 0xFFFFFFFFu : ((1u << take) - 1u) << sh;
                row[w] |= bits;
                b += take;
            }
            GGML_ASSERT(b1 <= (uint32_t) pool_mask->ne[0]);

            if (gm != nullptr) {
                const uint32_t nvc = std::min(nv, n_top);
                float * grow = gm + (size_t) i*n_sel;
                std::fill(grow,                        grow + (size_t) nvc*kpool,  0.0f);
                std::fill(grow + (size_t) nvc*kpool,   grow + (size_t) n_top*kpool, -INFINITY);
            }
        }
    };
    if (!sel_inputs) {
        return;
    }
    // the bd mask is one visible-key count per row: the prefix [0, nv) that the dense row spelled out in zeros and -inf
    auto fill_nv_rows = [&](int32_t * data, uint32_t t0, uint32_t nt) {
        for (uint32_t t = t0; t < t0 + nt; ++t) {
            const uint32_t     i = t;
            const llama_seq_id s = ubatch->seq_id[i][0];
            const llama_pos    p = ubatch->pos[i];

            const uint32_t p0 = seq_pool_start[s];
            const uint32_t p1 = p0 + (uint32_t) lay.seqs[s].pools.size();
            const uint32_t nv = by_order ? std::min(p1 - p0, (uint32_t) ((rank[i] + 1)/kpool)) :
                (uint32_t) (std::upper_bound(pool_end.begin() + p0, pool_end.begin() + p1, p) - (pool_end.begin() + p0));
            data[i - t0] = (int32_t) nv;
        }
    };
    if (mask_split) {
        GGML_ASSERT(gm == nullptr); // the split mask is a block-diagonal prompt graph, which has no sel_mask
        uint32_t t0 = 0;
        for (ggml_tensor * nc : *mask_chunks) {
            const uint32_t nt = (uint32_t) nc->ne[1];
            fill_nv_rows((int32_t *) nc->data, t0, nt);
            t0 += nt;
        }
        GGML_ASSERT(t0 == n_tokens);
    } else if (mask_bits) {
        fill_mask_rows_bits((uint32_t *) pool_mask->data, 0, n_tokens);
    } else if (pool_mask->type == GGML_TYPE_F16) {
        fill_mask_rows((ggml_fp16_t *) pool_mask->data, 0, n_tokens);
    } else {
        fill_mask_rows((float *) pool_mask->data, 0, n_tokens);
    }

    if (bd) {
        GGML_ASSERT(ggml_backend_buffer_is_host(pool_cells_seq->buffer) && ggml_backend_buffer_is_host(pool_lead->buffer));
        int32_t * pcs  = (int32_t *) pool_cells_seq->data;
        int32_t * lead = (int32_t *) pool_lead->data;
        for (size_t r = 0; r < st.runs.size(); ++r) {
            const auto & run = st.runs[r];
            const llama_seq_id s = ubatch->seq_id[run.t0][0];
            const uint32_t n_s = (uint32_t) lay.seqs[s].pools.size();
            GGML_ASSERT(run.lead == seq_pool_start[s] && n_s < n_mask);
            int32_t * dst = pcs + r*n_mask;
            std::copy(pcell + run.lead, pcell + run.lead + n_s, dst);
            std::fill(dst + n_s, dst + n_mask, (int32_t) dummy_cell);
            std::fill(lead + run.t0, lead + run.t0 + run.nt, (int32_t) run.lead);
        }
    }

    int32_t * tidx = (int32_t *) tail_idxs->data;
    for (uint32_t i = 0; i < n_tokens; ++i) {
        const llama_seq_id s = ubatch->seq_id[i][0];
        const llama_pos    p = ubatch->pos[i];
        const auto & sq = lay.seqs[s];

        const uint32_t n_tail = by_order ?
            (uint32_t) ((rank[i] + 1) % kpool) :
            (uint32_t) ((p - sq.pos_min + 1) % (llama_pos) kpool);

        for (uint32_t k = 0; k < kpool - 1; ++k) {
            int32_t cell = sentinel;
            bool    real = false;
            if (k < n_tail && by_order) {
                const uint32_t c = sq.cells[rank[i] - k].second;
                cell = (int32_t) c;
                real = true;
            } else if (k < n_tail) {
                const llama_pos pt = p - (llama_pos) k;
                auto it = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(pt, 0u));
                if (it != sq.cells.end() && it->first == pt) {
                    cell = (int32_t) it->second;
                    real = true;
                }
            }
            tidx[(size_t) i*(kpool - 1) + k] = cell;

            if (gm != nullptr && n_sel % kpool != 0) {
                gm[(size_t) i*n_sel + (size_t) n_top*kpool + k] = real ? 0.0f : -INFINITY;
            }
        }
    }
}

// [wear] the children in state_write() order
bool llama_memory_hybrid_idx::state_blob_index(llama_state_blob_cursor & c, llama_state_blob & out) const {
    return llama_memory_hybrid::state_blob_index(c, out) && (!mem_idx || mem_idx->state_blob_index(c, out));
}

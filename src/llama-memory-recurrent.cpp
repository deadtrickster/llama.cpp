#include "llama-memory-recurrent.h"

#include "llama-state-blob.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "llama-impl.h"
#include "llama-io.h"
#include "llama-batch.h"
#include "llama-model.h"

#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>

//
// llama_memory_recurrent
//

llama_memory_recurrent::llama_memory_recurrent(
        const llama_model & model,
                 bool   no_alloc,
                ggml_type   type_r,
                ggml_type   type_s,
                     bool   offload,
                 uint32_t   mem_size,
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
                     bool   rs_replay,
    const layer_filter_cb & filter) : hparams(model.hparams), n_seq_max(n_seq_max), ctxs_bufs(no_alloc) {
    const int32_t n_layer = hparams.n_layer();

    head = 0;
    size = mem_size;
    used = 0;

    this->n_rs_seq  = n_rs_seq;
    this->rs_replay = rs_replay && n_rs_seq > 0;
    rs_idx.assign(n_seq_max, 0);

    cells.clear();
    cells.resize(mem_size);

    // define a comparator for the buft -> ctx map to ensure that the order is well-defined:
    struct ggml_backend_buft_comparator {
        bool operator()(const ggml_backend_buffer_type_t & lhs, const ggml_backend_buffer_type_t & rhs) const {
            return strcmp(ggml_backend_buft_name(lhs), ggml_backend_buft_name(rhs)) < 0;
        }
    };
    std::map<ggml_backend_buffer_type_t, ggml_context_ptr, ggml_backend_buft_comparator> ctx_map;

    // create a context for each buffer type
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            ggml_init_params params = {
                // r and s per layer, plus the separate PLE conv row where the model has one
                /*.mem_size   =*/ size_t((hparams.ple_conv_state() > 0 ? 6u : 5u)*n_layer*ggml_tensor_overhead()),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                return nullptr;
            }

            ctx_map.emplace(buft, ctx);

            return ctx;
        }

        return it->second.get();
    };

    r_l.resize(n_layer);
    s_l.resize(n_layer);
    p_l.resize(n_layer);
    spk_l.resize(n_layer);
    spv_l.resize(n_layer);
    spgb_l.resize(n_layer);
    buft_pref_l.assign(n_layer, nullptr);

    for (int i = 0; i < n_layer; i++) {
        if (filter && !filter(i)) {
            LLAMA_LOG_DEBUG("%s: layer %3d: skipped\n", __func__, i);
            continue;
        }

        const char * dev_name = "CPU";

        ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();

        if (offload) {
            auto * dev = model.dev_layer(i);
            buft = ggml_backend_dev_buffer_type(dev);

            dev_name = ggml_backend_dev_name(dev);
        }

        buft_pref_l[i] = buft;

        LLAMA_LOG_DEBUG("%s, layer %3d: dev = %s\n", __func__, i, dev_name);

        ggml_context * ctx = ctx_for_buft(buft);
        if (!ctx) {
            throw std::runtime_error("failed to create ggml context for rs cache");
        }

        // rs_replay: r is the conv history [channels, d_conv - 1 + n_pend], the window then the pending columns,
        // and spk, spv, spgb hold the gdn k, v, gate and beta of up to n_pend pending tokens
        const int64_t n_pend     = n_rs_seq + 1;
        const int64_t n_steps    = hparams.ssm_householder_count > 0 ? hparams.ssm_householder_count : 1;
        const int64_t n_pend_gdn = n_pend*n_steps;
        const int64_t n_ch       = hparams.n_embd_r() / std::max<int64_t>(1, hparams.ssm_d_conv - 1);
        const int64_t n_embd_r   = this->rs_replay ? n_ch*(hparams.ssm_d_conv - 1 + n_pend) : hparams.n_embd_r();

        const uint32_t n_rows = mem_size * (this->rs_replay ? 1 : 1 + n_rs_seq);
        ggml_tensor * r = ggml_new_tensor_2d(ctx, type_r, n_embd_r, n_rows);
        ggml_tensor * s = ggml_new_tensor_2d(ctx, type_s, hparams.n_embd_s(), n_rows);
        ggml_format_name(r, "cache_r_l%d", i);
        ggml_format_name(s, "cache_s_l%d", i);
        r_l[i] = r;
        s_l[i] = s;

        if (this->rs_replay) {
            // k [S_k, H_k, n_pend], v [S_v, H_v, n_pend], gb [g0, H_v, 2*n_pend]: separate rows, so that a split by heads
            // is one axis of each (-sm tensor). The gate is a scalar per head (g0 = 1), or per key dim for KDA (g0 = S_v)
            const bool    kda  = hparams.n_embd_head_kda != 0;
            const int64_t n_k  = kda ? (int64_t) hparams.n_embd_head_kda*hparams.n_head() : (int64_t) hparams.ssm_d_state*hparams.ssm_n_group;
            int64_t       n_v  = kda ? n_k : (int64_t) hparams.ssm_d_inner;
            if (!kda && n_steps > 1) {
                n_v = (int64_t) hparams.ssm_d_state*hparams.ssm_n_group;
            }
            const int64_t n_gb = kda ? n_k : (int64_t) hparams.ssm_dt_rank;
            ggml_tensor * spk  = ggml_new_tensor_2d(ctx, type_s, n_k*n_pend_gdn, mem_size);
            ggml_tensor * spv  = ggml_new_tensor_2d(ctx, type_s, n_v*n_pend_gdn, mem_size);
            ggml_tensor * spgb = ggml_new_tensor_2d(ctx, type_s, n_gb*2*n_pend_gdn, mem_size);
            ggml_format_name(spk,  "cache_spk_l%d",  i);
            ggml_format_name(spv,  "cache_spv_l%d",  i);
            ggml_format_name(spgb, "cache_spgb_l%d", i);
            spk_l[i]  = spk;
            spv_l[i]  = spv;
            spgb_l[i] = spgb;
        }

        // the PLE history needs its own row: Meta must mirror it while the delta-net conv state next door stays split
        if (hparams.ple_conv_state() > 0 && hparams.is_ple(i)) {
            // rs_replay: [channels, window + n_pend], like r
            const int64_t n_win_p  = (int64_t) (hparams.ple_conv_kernel - 1)*hparams.ple_ngram_size;
            const int64_t n_embd_p = this->rs_replay ? hparams.ple_conv_state()/n_win_p*(n_win_p + n_pend) : hparams.ple_conv_state();

            ggml_tensor * p = ggml_new_tensor_2d(ctx, type_r, n_embd_p, n_rows);
            ggml_format_name(p, "cache_ple_r_l%d", i);
            p_l[i] = p;
        }
    }

    // allocate the tensors and initialize the buffers to avoid NaNs in the padding
    for (auto & [buft, ctx] : ctx_map) {
        ggml_backend_buffer_t buf = ctxs_bufs.emplace(std::move(ctx), buft, "rs cache");

        LLAMA_LOG_INFO("%s: %10s RS buffer size = %8.2f MiB\n", __func__, ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0);
    }

    if (is_empty()) {
        if (n_rs_seq > 0) {
            n_rs_seq  = 0;
            rs_replay = false;
            LLAMA_LOG_INFO("%s: disabling rollback snapshots because the memory module is empty\n", __func__);
        }
    }

    {
        const size_t memory_size_r = size_r_bytes();
        const size_t memory_size_s = size_s_bytes();
        const size_t memory_size_p = size_p_bytes();

        LLAMA_LOG_INFO("%s: size = %7.2f MiB (%6u cells, %3d layers, %2u seqs %2u rs_seq%s), R (%s): %7.2f MiB, S (%s): %7.2f MiB, P (%s): %7.2f MiB\n", __func__,
                (float)(memory_size_r + memory_size_s + memory_size_p) / (1024.0f * 1024.0f), mem_size, n_layer, n_seq_max, n_rs_seq, rs_replay ? " replay" : "",
                ggml_type_name(type_r), (float)memory_size_r / (1024.0f * 1024.0f),
                ggml_type_name(type_s), (float)memory_size_s / (1024.0f * 1024.0f),
                ggml_type_name(type_r), (float)memory_size_p / (1024.0f * 1024.0f));
    }
}

// [seq-max] Resize the number of cells (= sequence ids) this memory holds, keeping every live state.
//
// The state is one 2D [n_embd, n_rows] tensor per layer with n_rows = size * (1 + n_rs_seq): the row
// for (cell, snapshot j) sits at j*size + cell, so a resize is not an append - every snapshot group
// moves. The live rows are staged through host memory. The new buffers are allocated while the old
// ones still exist when there is room for both; when there is not, the old ones are freed first and
// the retry needs room for the new size only - which is what makes growing by one row at the edge of
// a device's memory possible at all. Before anything is freed the device is asked what it has: a
// request that could not fit even in the old buffers' place is refused without touching them, and the
// side-by-side attempt is skipped (not made and reported as an error) when the device already says it
// cannot fit. If the in-place allocation fails the previous buffers are rebuilt from the staging copy
// and false is returned; if THAT fails too they are rebuilt in host memory - slower, but the context
// stays usable and the next resize tries the device again. Only when host memory refuses under a
// gigabyte is this a throw, and by then the staging vectors would have thrown first.
//
// Shrinking requires the dropped cells to be empty and the dropped ids to own no tail; the caller
// removes those sequences first. Nothing changes on a refusal.
bool llama_memory_recurrent::seq_max_resize(uint32_t n_new) {
    if (n_new == size) {
        return true;
    }

    if (n_new < 1 || n_new > LLAMA_MAX_SEQ) {
        LLAMA_LOG_ERROR("%s: n_seq_max = %u is out of range [1, %d]\n", __func__, n_new, LLAMA_MAX_SEQ);
        return false;
    }

    // [seq-max] cells are not sequence ids: a live sequence's state sits in whichever cell find_slot gave
    // it, so a shrink to n_new can drop an occupied cell while only n_new sequences exist. Measured
    // 2026-09-17 on the production server: the server had evicted sequence 3, the surviving state of
    // another sequence sat in cell 3, the shrink was refused, the caller rolled the target context back
    // (1.3 GB staged each way) and tried again on the next batch - one cycle per token. Move the rows of
    // dropped cells into free cells below n_new instead, and refuse only when there is no room for them.
    // The dropped sequence ids must own no tail; that is the caller's condition, as before.
    std::vector<int32_t> cell_map(size);
    for (uint32_t i = 0; i < size; ++i) {
        cell_map[i] = (int32_t) i;
    }
    if (n_new < size) {
        for (uint32_t s = n_new; s < size; ++s) {
            // cells[s].tail is the tail cell of sequence s
            if (cells[s].tail >= 0) {
                LLAMA_LOG_ERROR("%s: cannot shrink to %u: sequence %u still holds state (tail cell %d)\n", __func__, n_new, s, cells[s].tail);
                return false;
            }
        }
        uint32_t j = 0; // next free cell below n_new
        for (uint32_t i = n_new; i < size; ++i) {
            if (cells[i].is_empty() && cells[i].pos < 0) {
                continue;
            }
            while (j < n_new && !(cells[j].is_empty() && cells[j].pos < 0)) {
                ++j;
            }
            if (j >= n_new) {
                LLAMA_LOG_ERROR("%s: cannot shrink to %u cells: %u cells are in use\n", __func__, n_new, n_new + 1);
                return false;
            }
            cell_map[i] = (int32_t) j++;
        }
    }

    const int32_t  n_layer  = hparams.n_layer();
    // rs_replay keeps one row per cell; the snapshot layout keeps 1 + n_rs_seq
    const uint32_t n_groups = rs_replay ? 1 : 1 + n_rs_seq;
    const uint32_t n_copy   = size; // every cell's rows are staged; the map says where they land

    // per layer: where the tensors belong (not necessarily where the old ones are, after a host
    // fallback) and how they are typed, so the new ones match
    std::vector<ggml_backend_buffer_type_t> buft_l(n_layer, nullptr);
    std::vector<ggml_type> type_r_l(n_layer, GGML_TYPE_F32);
    std::vector<ggml_type> type_s_l(n_layer, GGML_TYPE_F32);
    // widths come from the live tensors: rs_replay widens r and p by the pending columns
    std::vector<int64_t> w_r_l(n_layer, 0), w_s_l(n_layer, 0), w_p_l(n_layer, 0);
    std::vector<int64_t> w_spk_l(n_layer, 0), w_spv_l(n_layer, 0), w_spgb_l(n_layer, 0);

    // 1. stage every live row on the host: [layer][group] -> n_copy rows
    using rows_t = std::vector<std::vector<uint8_t>>;
    auto stage = [&](const ggml_tensor * t) {
        rows_t groups(n_groups);
        const size_t row_bytes = t->nb[1];
        for (uint32_t j = 0; j < n_groups; ++j) {
            groups[j].resize((size_t) n_copy * row_bytes);
            ggml_backend_tensor_get(t, groups[j].data(), (size_t) j * size * row_bytes, groups[j].size());
        }
        return groups;
    };

    std::vector<rows_t> st_r(n_layer), st_s(n_layer), st_p(n_layer);
    std::vector<rows_t> st_spk(n_layer), st_spv(n_layer), st_spgb(n_layer);
    size_t n_staged = 0;
    for (int il = 0; il < n_layer; ++il) {
        if (!r_l[il]) {
            continue;
        }
        buft_l[il]   = buft_pref_l[il] ? buft_pref_l[il] : ggml_backend_buffer_get_type(r_l[il]->buffer);
        type_r_l[il] = r_l[il]->type;
        type_s_l[il] = s_l[il]->type;
        w_r_l[il] = r_l[il]->ne[0];
        w_s_l[il] = s_l[il]->ne[0];
        st_r[il] = stage(r_l[il]);
        st_s[il] = stage(s_l[il]);
        if (p_l[il]) {
            w_p_l[il] = p_l[il]->ne[0];
            st_p[il] = stage(p_l[il]);
        }
        if (rs_replay && spk_l[il]) {
            w_spk_l[il]  = spk_l[il]->ne[0];
            w_spv_l[il]  = spv_l[il]->ne[0];
            w_spgb_l[il] = spgb_l[il]->ne[0];
            st_spk[il]  = stage(spk_l[il]);
            st_spv[il]  = stage(spv_l[il]);
            st_spgb[il] = stage(spgb_l[il]);
        }
        for (const auto * st : { &st_r[il], &st_s[il], &st_p[il], &st_spk[il], &st_spv[il], &st_spgb[il] }) {
            for (const auto & g : *st) n_staged += g.size();
        }
    }

    // 2. build a full set of tensors for n_cells cells, one no_alloc context per buffer type, as the constructor does
    struct ggml_backend_buft_comparator {
        bool operator()(const ggml_backend_buffer_type_t & lhs, const ggml_backend_buffer_type_t & rhs) const {
            return strcmp(ggml_backend_buft_name(lhs), ggml_backend_buft_name(rhs)) < 0;
        }
    };

    using ctxs_bufs_t = std::vector<std::pair<ggml_context_ptr, ggml_backend_buffer_ptr>>;

    std::vector<ggml_tensor *> new_spk, new_spv, new_spgb;

    auto build = [&](uint32_t n_cells, ctxs_bufs_t & out, std::vector<ggml_tensor *> & out_r, std::vector<ggml_tensor *> & out_s, std::vector<ggml_tensor *> & out_p,
                     ggml_backend_buffer_type_t buft_override = nullptr) -> bool {
        std::map<ggml_backend_buffer_type_t, ggml_context_ptr, ggml_backend_buft_comparator> ctx_map;

        out.clear();
        out_r.assign(n_layer, nullptr);
        out_s.assign(n_layer, nullptr);
        out_p.assign(n_layer, nullptr);
        new_spk.assign(n_layer, nullptr);
        new_spv.assign(n_layer, nullptr);
        new_spgb.assign(n_layer, nullptr);

        const uint32_t n_rows = n_cells * n_groups;

        for (int il = 0; il < n_layer; ++il) {
            if (!buft_l[il]) {
                continue;
            }
            const ggml_backend_buffer_type_t buft_il = buft_override ? buft_override : buft_l[il];
            auto it = ctx_map.find(buft_il);
            if (it == ctx_map.end()) {
                ggml_init_params params = {
                    /*.mem_size   =*/ size_t(6u*n_layer*ggml_tensor_overhead()),
                    /*.mem_buffer =*/ NULL,
                    /*.no_alloc   =*/ true,
                };
                ggml_context * ctx = ggml_init(params);
                if (!ctx) {
                    return false;
                }
                it = ctx_map.emplace(buft_il, ctx).first;
            }
            ggml_context * ctx = it->second.get();

            ggml_tensor * r = ggml_new_tensor_2d(ctx, type_r_l[il], w_r_l[il], n_rows);
            ggml_tensor * s = ggml_new_tensor_2d(ctx, type_s_l[il], w_s_l[il], n_rows);
            ggml_format_name(r, "cache_r_l%d", il);
            ggml_format_name(s, "cache_s_l%d", il);
            out_r[il] = r;
            out_s[il] = s;

            if (w_p_l[il] > 0) {
                ggml_tensor * p = ggml_new_tensor_2d(ctx, type_r_l[il], w_p_l[il], n_rows);
                ggml_format_name(p, "cache_ple_r_l%d", il);
                out_p[il] = p;
            }

            if (w_spk_l[il] > 0) {
                ggml_tensor * spk  = ggml_new_tensor_2d(ctx, type_s_l[il], w_spk_l[il],  n_cells);
                ggml_tensor * spv  = ggml_new_tensor_2d(ctx, type_s_l[il], w_spv_l[il],  n_cells);
                ggml_tensor * spgb = ggml_new_tensor_2d(ctx, type_s_l[il], w_spgb_l[il], n_cells);
                ggml_format_name(spk,  "cache_spk_l%d",  il);
                ggml_format_name(spv,  "cache_spv_l%d",  il);
                ggml_format_name(spgb, "cache_spgb_l%d", il);
                new_spk[il]  = spk;
                new_spv[il]  = spv;
                new_spgb[il] = spgb;
            }
        }

        for (auto & [buft, ctx] : ctx_map) {
            // a refused allocation throws in llama_memory_bufs; a resize reports it as a clean false
            ggml_backend_buffer_ptr buf;
            try {
                buf = llama_memory_bufs::alloc_buf(ctx.get(), buft, ctxs_bufs.no_alloc, "rs cache");
            } catch (const std::exception &) {
                // already logged by llama_memory_bufs, at a level that knows a probe is expected
            }
            if (!buf) {
                out.clear(); // frees what this attempt already got
                return false;
            }
            // the fork cleared its buffers: an unstaged cell with stale bytes in it is a NaN waiting for a mask
            ggml_backend_buffer_clear(buf.get(), 0);
            out.emplace_back(std::move(ctx), std::move(buf));
        }

        return true;
    };

    ctxs_bufs_t new_ctxs_bufs;
    std::vector<ggml_tensor *> new_r, new_s, new_p;

    uint32_t n_install = n_new;

    // 3. allocate: next to the old buffers when both fit, otherwise in their place.
    //
    // Ask the devices first. Per buffer type the new buffers are the old ones scaled by cells (the rows
    // are one contiguous 2D tensor per layer, so this is exact up to alignment padding), and the device
    // reports what it has free. Three answers: room for both (allocate side by side, the state never
    // leaves the device); room only once the old buffers are gone (free first); or not even that, which
    // is refused here, before anything is touched - the alternative was to free the old buffers, fail the
    // new ones, fail to rebuild the old ones and throw with the state in a staging vector.
    bool room_for_both = true;
    bool room_in_place = true;
    {
        std::map<ggml_backend_buffer_type_t, size_t> old_bytes;
        for (const auto & [ctx, buf] : ctxs_bufs) {
            old_bytes[ggml_backend_buffer_get_type(buf.get())] += ggml_backend_buffer_get_size(buf.get());
        }
        for (const auto & [buft, bytes_old] : old_bytes) {
            // the preferred buffer type is where the new ones go; after a host fallback that is not the old one
            ggml_backend_buffer_type_t buft_new = buft;
            for (int il = 0; il < n_layer; ++il) {
                if (buft_l[il] && r_l[il] && ggml_backend_buffer_get_type(r_l[il]->buffer) == buft) {
                    buft_new = buft_l[il];
                    break;
                }
            }
            const size_t bytes_new = (bytes_old / size) * n_new + (bytes_old % size) * n_new / size;
            const size_t bytes_back = buft_new == buft ? bytes_old : 0; // freeing the old ones returns memory to the same device only

            ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft_new);
            if (dev == nullptr) {
                continue; // no device to ask (the CPU buffer type reports none); attempt and see
            }
            size_t free = 0;
            size_t total = 0;
            ggml_backend_dev_memory(dev, &free, &total);

            if (bytes_new > free) {
                room_for_both = false;
            }
            if (bytes_new > free + bytes_back) {
                room_in_place = false;
                LLAMA_LOG_WARN("%s: %u -> %u cells refused: %s needs %.1f MiB, has %.1f MiB free and %.1f MiB to give back\n", __func__,
                        size, n_new, ggml_backend_buft_name(buft_new), bytes_new / 1048576.0, free / 1048576.0, bytes_back / 1048576.0);
            }
        }
    }

    if (!room_in_place) {
        return false; // nothing was touched
    }

    bool built = false;
    if (room_for_both) {
        // a probe: the device said yes, but its accounting is not the allocator's, so a failure here is
        // a fallback and not an error - the backends log it as such (ggml_backend_alloc_probe_begin)
        ggml_backend_alloc_probe_begin();
        built = build(n_new, new_ctxs_bufs, new_r, new_s, new_p);
        ggml_backend_alloc_probe_end();
    }

    if (!built) {
        LLAMA_LOG_INFO("%s: no room for the old and the new state buffers at once (%u -> %u cells), freeing the old ones first\n", __func__, size, n_new);

        ctxs_bufs.bufs.clear();
        std::fill(r_l.begin(), r_l.end(), nullptr);
        std::fill(s_l.begin(), s_l.end(), nullptr);
        std::fill(p_l.begin(), p_l.end(), nullptr);
        std::fill(spk_l.begin(),  spk_l.end(),  nullptr);
        std::fill(spv_l.begin(),  spv_l.end(),  nullptr);
        std::fill(spgb_l.begin(), spgb_l.end(), nullptr);

        if (!build(n_new, new_ctxs_bufs, new_r, new_s, new_p)) {
            LLAMA_LOG_ERROR("%s: failed to allocate state buffers for %u cells, restoring the previous %u\n", __func__, n_new, size);
            n_install = size;
            if (!build(size, new_ctxs_bufs, new_r, new_s, new_p)) {
                // the device gave the old buffers back and then refused their size: something else took
                // it in between. The rows are in host memory; put them in host buffers, where the context
                // stays usable (the graph reads them through the scheduler, as with --no-kv-offload), and
                // the next resize tries the device again.
                ggml_backend_buffer_type_t buft_host = ggml_backend_cpu_buffer_type();
                LLAMA_LOG_ERROR("%s: could not rebuild the previous %u cells where they were; rebuilding them in %s\n", __func__, size, ggml_backend_buft_name(buft_host));
                if (!build(size, new_ctxs_bufs, new_r, new_s, new_p, buft_host)) {
                    // host memory refused a buffer smaller than the staging copy it just gave us
                    throw std::runtime_error("failed to restore the recurrent state buffers after a refused resize: no device and no host memory for them");
                }
            }
        }
    }

    // 4. put the rows back: (cell, group j) -> row j*n_install + cell_map[cell]. The old layout comes
    // back unmapped when the allocation was refused (n_install == size); a grown layout keeps every cell
    // where it was; a shrunk one lands the dropped cells' rows in the free cells the map picked for them
    const bool remap = n_install == n_new && n_new < size;
    auto unstage = [&](ggml_tensor * t, const rows_t & groups) {
        const size_t row_bytes = t->nb[1];
        for (uint32_t j = 0; j < n_groups; ++j) {
            if (!remap) {
                const size_t n_rows = std::min<size_t>(groups[j].size() / row_bytes, n_install);
                ggml_backend_tensor_set(t, groups[j].data(), (size_t) j * n_install * row_bytes, n_rows * row_bytes);
                continue;
            }
            for (uint32_t i = 0; i < size; ++i) {
                if (cell_map[i] < 0 || (uint32_t) cell_map[i] >= n_install) {
                    continue;
                }
                if (i >= n_new && cells[i].is_empty() && cells[i].pos < 0) {
                    continue; // a dropped empty cell: nothing to carry
                }
                ggml_backend_tensor_set(t, groups[j].data() + (size_t) i * row_bytes,
                        ((size_t) j * n_install + cell_map[i]) * row_bytes, row_bytes);
            }
        }
    };

    for (int il = 0; il < n_layer; ++il) {
        if (!buft_l[il]) {
            continue;
        }
        unstage(new_r[il], st_r[il]);
        unstage(new_s[il], st_s[il]);
        if (new_p[il]) {
            unstage(new_p[il], st_p[il]);
        }
        if (new_spk[il]) {
            unstage(new_spk[il],  st_spk[il]);
            unstage(new_spv[il],  st_spv[il]);
            unstage(new_spgb[il], st_spgb[il]);
        }
    }

    // 5. install
    ctxs_bufs.bufs = std::move(new_ctxs_bufs);
    r_l = std::move(new_r);
    s_l = std::move(new_s);
    p_l = std::move(new_p);
    if (rs_replay) {
        spk_l  = std::move(new_spk);
        spv_l  = std::move(new_spv);
        spgb_l = std::move(new_spgb);
    }

    if (n_install != n_new) {
        return false; // restored the old layout after a refused allocation
    }

    const uint32_t n_old = size;

    if (n_new < size) {
        // move the metadata of the dropped cells the same way, and point sources and tails at the new places.
        // a cell's `tail` field belongs to the sequence of that index, not to the cell: it stays put
        for (uint32_t i = n_new; i < size; ++i) {
            const int32_t j = cell_map[i];
            if (j == (int32_t) i) {
                continue;
            }
            cells[j].pos    = cells[i].pos;
            cells[j].src    = cells[i].src;
            cells[j].src0   = cells[i].src0;
            cells[j].seq_id = std::move(cells[i].seq_id);
            cells[j].rs_max  = cells[i].rs_max;
            cells[j].rs_pend = cells[i].rs_pend;
            cells[j].rs_rep  = cells[i].rs_rep;
            cells[i].pos    = -1;
            cells[i].src    = -1;
            cells[i].src0   = -1;
            cells[i].rs_max  = 0;
            cells[i].rs_pend = 0;
            cells[i].rs_rep  = 0;
            cells[i].seq_id.clear();
        }
        for (uint32_t c = 0; c < n_new; ++c) {
            if (cells[c].src  >= 0) cells[c].src  = cell_map[cells[c].src];
            if (cells[c].src0 >= 0) cells[c].src0 = cell_map[cells[c].src0];
            if (cells[c].tail >= 0) cells[c].tail = cell_map[cells[c].tail];
        }
    }

    size      = n_new;
    n_seq_max = n_new;
    cells.resize(n_new);  // dropped cells are empty now: their rows and metadata moved below n_new
    rs_idx.resize(n_new, 0);
    head = 0;             // a search hint only

    LLAMA_LOG_INFO("%s: %u -> %u cells (%2u rs_seq), %.2f MiB staged through the host, state now %.2f MiB\n",
            __func__, n_old, n_new, n_rs_seq, n_staged / (1024.0 * 1024.0), total_size() / (1024.0 * 1024.0));

    return true;
}

// [seq-max] every cell costs the same: the buffers hold size*(1 + n_rs_seq) rows of every layer that
// lives on that buffer type, so one more cell is one more size-th of each buffer
std::map<ggml_backend_buffer_type_t, size_t> llama_memory_recurrent::seq_max_cost(uint32_t n_new) const {
    std::map<ggml_backend_buffer_type_t, size_t> res;

    if (n_new <= size) {
        return res;
    }

    for (const auto & [_, buf] : ctxs_bufs) {
        const size_t per_cell = ggml_backend_buffer_get_size(buf.get()) / size;
        res[ggml_backend_buffer_get_type(buf.get())] += per_cell * (n_new - size);
    }

    return res;
}

void llama_memory_recurrent::clear(bool data) {
    for (int32_t i = 0; i < (int32_t) size; ++i) {
        cells[i].pos = -1;
        cells[i].seq_id.clear();
        cells[i].src = -1;
        cells[i].tail = -1;
        cells[i].rs_max = 0;
        cells[i].rs_pend = 0;
        cells[i].rs_rep = 0;
    }

    head = 0;
    used = 0;

    if (data) {
        for (auto & [_, buf] : ctxs_bufs) {
            ggml_backend_buffer_clear(buf.get(), 0);
        }
    }

    std::fill(rs_idx.begin(), rs_idx.end(), 0);
}

bool llama_memory_recurrent::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    uint32_t new_head = size;

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    if ((uint32_t) seq_id >= this->n_seq_max) {
        LLAMA_LOG_ERROR("%s: invalid seq_id (%d) - larger than n_seq_max (%d)\n", __func__, seq_id, this->n_seq_max);
        return false;
    }

    const bool rm_all = p0 == 0 && p1 == std::numeric_limits<llama_pos>::max();
    if (rm_all) {
        set_rs_idx(seq_id, 0);
    }

    // models like Mamba or RWKV can't have a state partially erased at the end
    // of the sequence because their state isn't preserved for previous tokens
    if (seq_id >= (int64_t) size) {
        // could be fatal
        return false;
    }
    // a cache with no resident recurrent layers holds no state that could be partially
    // erased, so the restriction does not apply to it. this is the glm5next MTP draft
    // context, which runs only the NextN block and filters every KDA layer out.
    const bool has_state = this->has_state();

    if (0 <= seq_id) {
        int32_t & tail_id = cells[seq_id].tail;
        if (tail_id >= 0) {
            auto & cell = cells[tail_id];

            // partial rollback via per-token snapshot index (bounded by the snapshots of the last ubatch)
            if (0 < p0 && p0 <= cell.pos && p1 > cell.pos) {
                // a cell shared by several sequences cannot move back for only one of them
                if (cell.seq_id.size() > 1) {
                    return false;
                }
                // the filter kept no layer (e.g. an MTP draft context), so only the position moves back
                if (is_empty()) {
                    cell.pos = p0 - 1;
                    return true;
                }
                const llama_pos rollback = cell.pos - (p0 - 1);
                // pending rollback is single-use
                const bool pending = rs_idx[seq_id] != 0;
                if (!pending && rollback >= 1 && rollback <= (llama_pos) cell.rs_max) {
                    if (rs_replay) {
                        // the next ubatch replays only the kept pending tokens
                        cell.rs_pend -= rollback;
                        cell.rs_max = 0;
                    } else {
                        set_rs_idx(seq_id, (uint32_t) rollback);
                    }
                    cell.pos = p0 - 1;
                    return true;
                }
                if (has_state) {
                    return false;
                }
            }
            // invalidate tails which will be cleared
            if (p0 <= cell.pos && cell.pos < p1) {
                tail_id = -1;
            }
        }
    } else if (seq_id < 0) {
        // seq_id is negative, then the range should include everything or nothing
        if (p0 != p1 && (p0 != 0 || p1 != std::numeric_limits<llama_pos>::max())) {
            //printf("[DEBUG] inside `llama_memory_recurrent::seq_rm`: `seq_id` is negative, so returning false\n");
            return false;
        }
    }

    for (uint32_t i = 0; i < size; ++i) {
        if (cells[i].pos >= p0 && cells[i].pos < p1) {
            if (seq_id < 0) {
                cells[i].seq_id.clear();
            } else if (cells[i].has_seq_id(seq_id)) {
                cells[i].seq_id.erase(seq_id);
            } else {
                continue;
            }
            if (cells[i].is_empty()) {
                // keep count of the number of used cells
                if (cells[i].pos >= 0) {
                    used--;
                }
                cells[i].pos = -1;
                cells[i].src = -1;
                if (new_head == size) {
                    new_head = i;
                }
            }
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    if (new_head != size && new_head < head) {
        head = new_head;
    }

    return true;
}

void llama_memory_recurrent::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    if (seq_id_src == seq_id_dst) {
        return;
    }

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    if ((uint32_t) seq_id_dst < size && (uint32_t) seq_id_src < size) {
        auto & tail_src = cells[seq_id_src];
        auto & tail_dst = cells[seq_id_dst];
        if (tail_dst.tail >= 0) {
            // clear destination seq_id if it wasn't empty
            auto & cell_dst = cells[tail_dst.tail];

            cell_dst.seq_id.erase(seq_id_dst);
            tail_dst.tail = -1;
            if (cell_dst.seq_id.empty()) {
                cell_dst.pos = -1;
                cell_dst.src = -1;
                used -= 1;
            }
        }
        if (tail_src.tail >= 0) {
            auto & cell_src = cells[tail_src.tail];

            cell_src.seq_id.insert(seq_id_dst);
            tail_dst.tail = tail_src.tail;
        }
    }
}

void llama_memory_recurrent::seq_keep(llama_seq_id seq_id) {
    uint32_t new_head = size;

    for (uint32_t i = 0; i < size; ++i) {
        if ((llama_seq_id) i != seq_id) {
            cells[i].tail = -1;
        }

        if (!cells[i].has_seq_id(seq_id)) {
            if (cells[i].pos >= 0) {
                used--;
            }

            cells[i].pos = -1;
            cells[i].src = -1;
            cells[i].seq_id.clear();

            if (new_head == size){
                new_head = i;
            }
        } else {
            cells[i].seq_id.clear();
            cells[i].seq_id.insert(seq_id);
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    if (new_head != size && new_head < head) {
        head = new_head;
    }
}

void llama_memory_recurrent::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    if (shift == 0) {
        return;
    }

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // If there is no range then return early to avoid looping over the
    if (p0 == p1) {
        return;
    }

    // for Mamba-like or RWKV models, only the pos needs to be shifted
    if (0 <= seq_id && seq_id < (int64_t) size) {
        const int32_t tail_id = cells[seq_id].tail;
        if (tail_id >= 0) {
            auto & cell = cells[tail_id];
            if (cell.has_seq_id(seq_id) && p0 <= cell.pos && cell.pos < p1) {
                cell.pos += shift;
            }
        }
    }
}

void llama_memory_recurrent::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    if (d == 1) {
        return;
    }

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // If there is no range then return early to avoid looping over the cache.
    if (p0 == p1) {
        return;
    }

    // for Mamba-like or RWKV models, only the pos needs to be changed
    if (0 <= seq_id && seq_id < (int64_t) size) {
        const int32_t tail_id = cells[seq_id].tail;
        if (tail_id >= 0) {
            auto & cell = cells[tail_id];
            if (cell.has_seq_id(seq_id) && p0 <= cell.pos && cell.pos < p1) {
                cell.pos /= d;
            }
        }
    }
}

llama_pos llama_memory_recurrent::seq_pos_min(llama_seq_id seq_id) const {
    llama_pos result = std::numeric_limits<llama_pos>::max();

    for (uint32_t i = 0; i < size; ++i) {
        if (cells[i].has_seq_id(seq_id)) {
            result = std::min(result, cells[i].pos);
        }
    }

    if (result == std::numeric_limits<llama_pos>::max()) {
        result = -1;
    }

    return result;
}

llama_pos llama_memory_recurrent::seq_pos_max(llama_seq_id seq_id) const {
    llama_pos result = -1;

    for (uint32_t i = 0; i < size; ++i) {
        if (cells[i].has_seq_id(seq_id)) {
            result = std::max(result, cells[i].pos);
        }
    }

    return result;
}

void llama_memory_recurrent::set_rs_idx(llama_seq_id seq_id, uint32_t idx) {
    if (seq_id < 0) {
        std::fill(rs_idx.begin(), rs_idx.end(), 0);
        return;
    }

    assert(n_seq_max == rs_idx.size());

    GGML_ASSERT((uint32_t) seq_id < n_seq_max);
    GGML_ASSERT(idx <= n_rs_seq);

    rs_idx[seq_id] = idx;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_recurrent::memory_breakdown() const {
    return ctxs_bufs.memory_breakdown();
}

llama_memory_context_ptr llama_memory_recurrent::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    // [layer-yield] one sequence per ubatch is the fallback when cells pinned by a pause block the gather
    for (bool per_seq = false;; per_seq = true) {
        balloc.split_reset();

        llama_ubatch_vec ubatches;
        while (true) {
            llama_ubatch ubatch;

            if (embd_all || per_seq) {
                // if all tokens are output, split by sequence
                ubatch = balloc.split_seq(n_ubatch);
            } else {
                // TODO: non-sequential equal split can be done if using unified KV cache
                //       for simplicity, we always use sequential equal split for now
                // [TAG_RECURRENT_ROLLBACK_SPLITS]
                // the trailing (1 + n_rs_seq) tokens of each seq must stay in the same ubatch
                //   so that the rollback snapshots remain valid
                ubatch = balloc.split_equal(n_ubatch, true, n_rs_seq > 0 ? n_rs_seq + 1 : 0);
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

        if (!prepare(ubatches)) {
            if (!per_seq && !embd_all && has_pinned()) {
                continue;
            }
            break;
        }

        return std::make_unique<llama_memory_recurrent_context>(this, std::move(ubatches));
        break;
    }

    return std::make_unique<llama_memory_recurrent_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_memory_recurrent::init_full() {
    return std::make_unique<llama_memory_recurrent_context>(this);
}

llama_memory_context_ptr llama_memory_recurrent::init_update(llama_context * lctx, bool optimize) {
    GGML_UNUSED(lctx);
    GGML_UNUSED(optimize);

    return std::make_unique<llama_memory_recurrent_context>(LLAMA_MEMORY_STATUS_NO_UPDATE);
}

bool llama_memory_recurrent::prepare(const llama_ubatch_vec & ubatches) {
    // simply remember the full state because it is very small for this type of cache
    // TODO: optimize
    // copied into a kept buffer: its cells and their seq_id sets keep their nodes, so no decode reaches the heap here
    prepare_cells = cells;
    auto org_used = used;
    auto org_head = head;

    bool success = true;

    for (const auto & ubatch : ubatches) {
        if (!find_slot(ubatch)) {
            success = false;
            break;
        }
    }

    // restore the original state
    cells = prepare_cells;
    used = org_used;
    head = org_head;

    return success;
}

void llama_memory_recurrent::set_pinned_seqs(const std::vector<llama_seq_id> & seqs, const std::vector<llama_pos> & pos_min) {
    GGML_UNUSED(pos_min);
    pinned_seqs = seqs;
}

bool llama_memory_recurrent::find_slot(const llama_ubatch & ubatch) {
    if (pinned_seqs.empty()) {
        return find_slot_impl(ubatch);
    }

    // a pinned cell is read and written by the paused graph at its index: its metadata must come out unchanged,
    // and it must not become the zero source of the new slot
    std::vector<std::pair<llama_seq_id, int32_t>> pinned;
    for (llama_seq_id s : pinned_seqs) {
        if (s >= 0 && (uint32_t) s < size && cells[s].tail >= 0) {
            pinned.emplace_back(s, cells[s].tail);
        }
    }
    const auto org_cells = cells;
    const auto org_used  = used;
    const auto org_head  = head;
    const auto org_n     = n;
    const auto org_rs_z  = rs_z;

    const auto pins_kept = [&]() {
        for (const auto & [seq, cell] : pinned) {
            const auto & a = cells[cell];
            const auto & b = org_cells[cell];
            if (!(a.pos == b.pos && a.src == b.src && a.seq_id == b.seq_id && a.rs_max == b.rs_max &&
                    a.rs_pend == b.rs_pend && a.rs_rep == b.rs_rep && cells[seq].tail == cell && rs_z != cell)) {
                return false;
            }
        }
        return true;
    };
    const auto restore = [&]() {
        cells = org_cells;
        used  = org_used;
        head  = org_head;
        n     = org_n;
        rs_z  = org_rs_z;
    };

    bool ok = find_slot_impl(ubatch) && pins_kept();
    if (!ok && !pinned.empty()) {
        // the gather moved a pinned cell (it lies between this ubatch's cells): gather somewhere else
        restore();
        std::vector<int32_t> keep;
        for (const auto & p : pinned) {
            keep.push_back(p.second);
        }
        ok = find_slot_impl(ubatch, &keep) && pins_kept();
    }
    if (!ok) {
        restore();
    }
    return ok;
}

bool llama_memory_recurrent::find_slot_impl(const llama_ubatch & ubatch, const std::vector<int32_t> * keep) {
    const uint32_t n_seq_tokens = ubatch.n_seq_tokens;
    const uint32_t n_seqs       = ubatch.n_seqs;

    // if we have enough unused cells before the current head ->
    //   better to start searching from the beginning of the cache, hoping to fill it
    if (head > used + 2*n_seqs) {
        head = 0;
    }

    // For recurrent state architectures (like Mamba or RWKV),
    // each cache cell can store the state for a whole sequence.
    // A slot should be always be contiguous.

    // can only process batches with an equal number of new tokens in each sequence
    GGML_ASSERT(ubatch.equal_seqs());

    int32_t min = size - 1;
    int32_t max = 0;

    // everything should fit if all seq_ids are smaller than the max
    for (uint32_t s = 0; s < n_seqs; ++s) {
        const uint32_t i = s*n_seq_tokens; // first token of sequence set s
        const uint32_t n_seq_id = ubatch.n_seq_id[i];

        for (uint32_t j = 0; j < n_seq_id; ++j) {
            const llama_seq_id seq_id = ubatch.seq_id[i][j];

            if (seq_id < 0 || (uint32_t) seq_id >= size) {
                // too big seq_id
                // TODO: would it be possible to resize the cache instead?
                LLAMA_LOG_ERROR("%s: seq_id=%d >= n_seq_max=%u Try using a bigger --parallel value\n", __func__, seq_id, n_seq_max);
                return false;
            }
            if (j > 0) {
                auto & seq = cells[seq_id];
                if (seq.tail >= 0) {
                    auto & cell = cells[seq.tail];
                    // clear cells from seq_ids that become shared
                    // (should not normally happen, but let's handle it anyway)
                    cell.seq_id.erase(seq_id);
                    seq.tail = -1;
                    if (cell.seq_id.empty()) {
                        cell.pos = -1;
                        cell.src = -1;
                        used -= 1;
                    }
                }
            }
        }
    }

#ifndef NDEBUG
    {
        std::vector<int32_t> tails_verif;
        tails_verif.assign(size, -1);
        for (uint32_t i = 0; i < size; ++i) {
            auto & cell = cells[i];
            for (llama_seq_id seq_id : cell.seq_id) {
                if (tails_verif[seq_id] != -1) {
                    LLAMA_LOG_ERROR("%s: duplicate tail for seq_id %d in cell %d and %d\n", __func__, seq_id, i, tails_verif[seq_id]);
                }
                tails_verif[seq_id] = i;
            }
        }
        for (uint32_t i = 0; i < size; ++i) {
            if (tails_verif[i] != cells[i].tail) {
                LLAMA_LOG_ERROR("%s: wrong tail for seq_id %d, (%d instead of %d)\n", __func__, i, cells[i].tail, tails_verif[i]);
            }
        }
    }
#endif

    // find next empty cell
    uint32_t next_empty_cell = head;

    for (uint32_t i = 0; i < size; ++i) {
        if (next_empty_cell >= size) { next_empty_cell -= size; }
        auto & cell = cells[next_empty_cell];
        if (cell.is_empty()) { break; }
        next_empty_cell += 1;
    }

    // find usable cell range
    for (uint32_t s = 0; s < n_seqs; ++s) {
        const uint32_t i = s*n_seq_tokens;
        const llama_seq_id seq_id = ubatch.seq_id[i][0];
        auto & seq_meta = cells[seq_id];
        bool has_cell = false;
        if (seq_meta.tail >= 0) {
            auto & cell = cells[seq_meta.tail];
            GGML_ASSERT(cell.has_seq_id(seq_id));
            // does this seq_id "own" the cell?
            if (cell.seq_id.size() == 1) { has_cell = true; }
        }
        if (!has_cell) {
            auto & empty_cell = cells[next_empty_cell];
            GGML_ASSERT(empty_cell.is_empty());
            // copy old tail into the empty cell
            if (seq_meta.tail >= 0) {
                auto & orig_cell = cells[seq_meta.tail];
                empty_cell.pos = orig_cell.pos;
                empty_cell.src = orig_cell.src;
                empty_cell.rs_pend = orig_cell.rs_pend;
                orig_cell.seq_id.erase(seq_id);
                empty_cell.seq_id.insert(seq_id); // will be overwritten
                GGML_ASSERT(!orig_cell.is_empty()); // has at least one remaining seq_id
            }
            seq_meta.tail = next_empty_cell;
            // find next empty cell
            if (s + 1 < n_seqs) {
                for (uint32_t j = 0; j < size; ++j) {
                    next_empty_cell += 1;
                    if (next_empty_cell >= size) { next_empty_cell -= size; }
                    auto & cell = cells[next_empty_cell];
                    if (cell.is_empty()) { break; }
                }
            }
        }
        if (min > seq_meta.tail) { min = seq_meta.tail; }
        if (max < seq_meta.tail) { max = seq_meta.tail; }
    }

    // the gather moves every cell of [min, min + n_seqs) and the copy covers [min, max]. With cells to keep, gather
    // into a run of empty cells and this ubatch's own cells, and copy that run only: nothing else is displaced
    if (keep != nullptr) {
        const auto usable = [&](uint32_t c) {
            if (std::find(keep->begin(), keep->end(), (int32_t) c) != keep->end()) {
                return false;
            }
            for (llama_seq_id sid : cells[c].seq_id) {
                bool in_ubatch = false;
                for (uint32_t s = 0; s < n_seqs && !in_ubatch; ++s) {
                    in_ubatch = ubatch.seq_id[s*n_seq_tokens][0] == sid;
                }
                if (!in_ubatch) {
                    return false;
                }
            }
            return true;
        };
        int32_t best = -1;
        for (uint32_t s0 = 0; s0 + n_seqs <= size; ++s0) {
            bool fits = true;
            for (uint32_t c = s0; c < s0 + n_seqs && fits; ++c) {
                fits = usable(c);
            }
            if (fits && (best < 0 || std::abs((int32_t) s0 - min) < std::abs(best - min))) {
                best = (int32_t) s0;
            }
        }
        if (best < 0) {
            return false;
        }
        min = best;
        max = best + (int32_t) n_seqs - 1;
    }

    // gather and re-order
    for (uint32_t s = 0; s < n_seqs; ++s) {
        const uint32_t i = s*n_seq_tokens;
        const int32_t dst_id = s + min;
        const int32_t src_id = cells[ubatch.seq_id[i][0]].tail;
        if (dst_id != src_id) {
            auto & dst_cell = cells[dst_id];
            auto & src_cell = cells[src_id];

            std::swap(dst_cell.pos, src_cell.pos);
            std::swap(dst_cell.src, src_cell.src);
            std::swap(dst_cell.rs_max, src_cell.rs_max);
            std::swap(dst_cell.rs_pend, src_cell.rs_pend);
            std::swap(dst_cell.seq_id, src_cell.seq_id);
            // the cell moved out only gets its final state copied, its rollback snapshots stay behind
            if (!rs_replay) {
                src_cell.rs_max = 0;
            }
            // an empty cell left outside the copied range holds no state: a src kept there would mark another cell
            // referenced, so it cannot be the zero source, and would hand that cell's state to the next sequence
            if (keep != nullptr && (src_id < min || src_id > max) && src_cell.is_empty()) {
                src_cell.src = -1;
            }

            // swap tails
            for (uint32_t j = 0; j < size; ++j) {
                int32_t & tail = cells[j].tail;
                if (tail == src_id) {
                    tail = dst_id;
                } else if (tail == dst_id) {
                    tail = src_id;
                }
            }
        }
    }

    // update the pos of the used seqs
    for (uint32_t s = 0; s < n_seqs; ++s) {
        const uint32_t i = s*n_seq_tokens;
        const llama_pos last_pos = ubatch.pos[i + n_seq_tokens - 1];
        const int32_t cell_id = s + min;
        auto & cell = cells[cell_id];

        if (ubatch.n_pos == 1 && cell.pos >= 0 && last_pos != cell.pos + (llama_pos) n_seq_tokens) {
            // What should happen when the pos backtracks or skips a value?
            // Clearing the state mid-batch would require special-casing which isn't done.
            LLAMA_LOG_WARN("%s: non-consecutive token position %d after %d for sequence %d with %u new tokens\n",
                __func__, last_pos, cell.pos, ubatch.seq_id[i][0], n_seq_tokens);
        }
        cell.pos = last_pos;
        cell.rs_max = n_seq_tokens <= n_rs_seq + 1 ? n_seq_tokens - 1 : 0;
        if (rs_replay) {
            // replay what the last ubatch left pending, then keep this ubatch pending if it can be rolled back
            cell.rs_rep  = cell.src >= 0 ? cell.rs_pend : 0;
            cell.rs_pend = cell.rs_max > 0 ? n_seq_tokens : 0;
        }
        // a cell that already holds exactly this one sequence keeps its set node
        if (!(ubatch.n_seq_id[i] == 1 && cell.seq_id.size() == 1 && *cell.seq_id.begin() == ubatch.seq_id[i][0])) {
            cell.seq_id.clear();
            for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
                cell.seq_id.insert(ubatch.seq_id[i][j]);
            }
        }
        for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
            cells[ubatch.seq_id[i][j]].tail = cell_id;
        }
    }

    // Find first cell without src refs, to use as the zero-ed state
    {
        // TODO: bake-in src refcounts in the cell metadata
        auto & refcounts = refcounts_buf;
        refcounts.assign(size, 0);
        for (size_t i = 0; i < size; ++i) {
            const int32_t src = cells[i].src;
            if (src >= 0) {
                refcounts[src] += 1;
            }
        }

        rs_z = -1;
        for (int i = min; i <= max; ++i) {
            if (refcounts[i] == 0) {
                rs_z = i;
                break;
            }
        }

        for (int i = min; i <= max; ++i) {
            if (cells[i].src < 0) {
                GGML_ASSERT(rs_z >= 0);
                cells[i].src0 = rs_z;
            } else {
                // Stage the source ids for all used cells to allow correct seq_* behavior
                // and still make these values available when setting the inputs
                cells[i].src0 = cells[i].src;
            }
            cells[i].src = i; // avoid moving or clearing twice
        }
    }

    // allow getting the range of used cells, from head to head + n
    head = min;
    n    = max - min + 1;
    used = std::count_if(cells.begin(), cells.end(),
        [](const mem_cell & cell){ return !cell.is_empty(); });

    // sanity check
    return n >= n_seqs;
}

bool llama_memory_recurrent::has_state() const {
    return std::any_of(s_l.begin(), s_l.end(), [](const ggml_tensor * t) { return t != nullptr; });
}

bool llama_memory_recurrent::get_can_shift() const {
    // the recurrent state is not a function of position: seq_add moves cell.pos and the state
    // stays exactly what it was, which is right for a context shift (the history is real, the
    // model may keep remembering it). it IS a function of content, so a caller that shifts because
    // tokens were REMOVED from the history (the server's cache reuse) holds state computed over a
    // history the client no longer has; that caller must roll the state back to the last point the
    // two histories share (tools/server/server-context.cpp, cache reuse). measured on glm5next
    // before that was done: "4 document parts" where the truth was "three" (GLM-TODO T3.5).
    return true;
}

bool llama_memory_recurrent::is_empty() const {
    const bool res = ctxs_bufs.empty();
    assert(!res || total_size() == 0);
    return res;
}

size_t llama_memory_recurrent::total_size() const {
    size_t size = 0;
    for (const auto & [_, buf] : ctxs_bufs) {
        size += ggml_backend_buffer_get_size(buf.get());
    }

    return size;
}

size_t llama_memory_recurrent::size_r_bytes() const {
    size_t size_r_bytes = 0;

    for (const auto & r : r_l) {
        if (r != nullptr) {
            size_r_bytes += ggml_nbytes(r);
        }
    }


    return size_r_bytes;
}

size_t llama_memory_recurrent::size_s_bytes() const {
    size_t size_s_bytes = 0;

    for (const auto & s : s_l) {
        if (s != nullptr) {
            size_s_bytes += ggml_nbytes(s);
        }
    }

    for (const auto * sp : { &spk_l, &spv_l, &spgb_l }) {
        for (const auto & s : *sp) {
            if (s != nullptr) {
                size_s_bytes += ggml_nbytes(s);
            }
        }
    }

    return size_s_bytes;
}

size_t llama_memory_recurrent::size_p_bytes() const {
    size_t size_p_bytes = 0;

    for (const auto & p : p_l) {
        if (p != nullptr) {
            size_p_bytes += ggml_nbytes(p);
        }
    }

    return size_p_bytes;
}

void llama_memory_recurrent::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    // a narrowed state is a copy through host memory, so the on-device path cannot carry it. The flag names the
    // dtype a write produces; f8 wins over bf16 if a caller ever sets both, being the narrower ask
    ggml_type store = GGML_TYPE_F32;
    if ((flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) == 0) {
        if (flags & LLAMA_STATE_SEQ_FLAGS_STATE_F8) {
            store = GGML_TYPE_F8_E4M3;
        } else if (flags & LLAMA_STATE_SEQ_FLAGS_STATE_BF16) {
            store = GGML_TYPE_BF16;
        }
    }

    if (io.layout_only()) {
        io.write(&rs_replay, sizeof(rs_replay));
        state_write_data(io, {}, store);
        return;
    }

    std::vector<std::pair<uint32_t, uint32_t>> cell_ranges; // ranges, from inclusive, to exclusive
    std::vector<std::pair<uint32_t, uint32_t>> cell_ranges_data; // logical source row ranges
    uint32_t cell_count = 0;

    // Count the number of cells with the specified seq_id
    // Find all the ranges of cells with this seq id (or all, when -1)
    uint32_t cell_range_begin = size;
    for (uint32_t i = 0; i < size; ++i) {
        const auto & cell = cells[i];
        // TODO: fix incosistent handling of `seq_id < 0` and `seq_id == -1` in the codebase [TAG_LLAMA_SEQ_ID_NEG]
        if ((seq_id == -1 && !cell.is_empty()) || cell.has_seq_id(seq_id)) {
            ++cell_count;
            uint32_t rs_idx_cur = 0;

            if (n_rs_seq != 0) {
                if (seq_id != -1) {
                    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < rs_idx.size());
                    rs_idx_cur = rs_idx[seq_id];
                } else {
                    bool has_rs_idx = false;
                    for (const llama_seq_id cell_seq_id : cell.seq_id) {
                        GGML_ASSERT(cell_seq_id >= 0 && (size_t) cell_seq_id < rs_idx.size());

                        const uint32_t seq_rs_idx = rs_idx[cell_seq_id];
                        if (!has_rs_idx) {
                            rs_idx_cur = seq_rs_idx;
                            has_rs_idx = true;
                        } else if (rs_idx_cur != seq_rs_idx) {
                            GGML_ABORT("cannot write shared recurrent state with different rollback indices");
                        }
                    }
                }
            }

            const uint32_t cell_id = rs_idx_cur * size + (cell.src >= 0 ? cell.src : (int32_t) i);
            if (cell_ranges_data.empty() || cell_ranges_data.back().second != cell_id) {
                cell_ranges_data.emplace_back(cell_id, cell_id + 1);
            } else {
                cell_ranges_data.back().second++;
            }

            if (cell_range_begin == size) {
                cell_range_begin = i;
            }
        } else {
            if (cell_range_begin != size) {
                cell_ranges.emplace_back(cell_range_begin, i);
                cell_range_begin = size;
            }
        }
    }
    if (cell_range_begin != size) {
        cell_ranges.emplace_back(cell_range_begin, size);
    }

    if ((flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) && cell_ranges.size() > 1) {
        GGML_ABORT("cannot save/load multiple ranges of cells to/from device memory\n");
    }

    // DEBUG CHECK: Sum of cell counts in ranges should equal the total cell count
    uint32_t cell_count_check = 0;
    for (const auto & range : cell_ranges) {
        cell_count_check += range.second - range.first;
    }
    GGML_ASSERT(cell_count == cell_count_check);

    cell_count_check = 0;
    for (const auto & range : cell_ranges_data) {
        cell_count_check += range.second - range.first;
    }
    GGML_ASSERT(cell_count == cell_count_check);

    io.write(&cell_count, sizeof(cell_count));

    if (snap_sel >= 0) {
        // the cell as it was at the snapshot: its position, nothing pending (a snapshot is never taken in a
        // ubatch that keeps its tokens pending), the rows of the slot
        GGML_ASSERT(seq_id >= 0 && cell_count == 1 && snap_sel < (int32_t) snap_pos.size());
        const llama_pos pos      = snap_pos[snap_sel];
        const uint32_t  n_seq_id = 0;
        const uint32_t  rs_pend  = 0;
        io.write(&pos,      sizeof(pos));
        io.write(&n_seq_id, sizeof(n_seq_id));
        if (rs_replay) {
            io.write(&rs_pend, sizeof(rs_pend));
        }
        state_write_data(io, cell_ranges_data, store, snap_sel);
        return;
    }

    state_write_meta(io, cell_ranges, seq_id);
    state_write_data(io, cell_ranges_data, store);
}

bool llama_memory_recurrent::snap_alloc(int32_t n) {
    if (n <= 0) {
        return true;
    }
    if (snap_cap >= n) {
        return true;
    }
    // grow: the old planes go first (freeing a device buffer drops the captured graphs that named it; the caller
    // clears its kept graphs when the bytes moved) and the new plane holds only the columns this decode asked for
    snap_bufs.clear();
    snap_r_l.clear();
    snap_s_l.clear();
    snap_p_l.clear();
    snap_cap       = 0;
    snap_bytes_raw = 0;
    snap_sel       = -1;

    const int32_t n_layer = (int32_t) r_l.size();
    std::map<ggml_backend_buffer_type_t, ggml_context *> ctxs;
    std::vector<ggml_context_ptr> owned;

    snap_r_l.assign(n_layer, nullptr);
    snap_s_l.assign(n_layer, nullptr);
    snap_p_l.assign(n_layer, nullptr);

    for (int32_t il = 0; il < n_layer; ++il) {
        if (r_l[il] == nullptr) {
            continue;
        }
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(r_l[il]->buffer);
        auto it = ctxs.find(buft);
        if (it == ctxs.end()) {
            ggml_init_params params = { size_t(3*n_layer*ggml_tensor_overhead()), nullptr, true };
            owned.emplace_back(ggml_init(params));
            it = ctxs.emplace(buft, owned.back().get()).first;
        }
        ggml_context * ctx = it->second;
        snap_r_l[il] = ggml_new_tensor_2d(ctx, r_l[il]->type, r_l[il]->ne[0], n);
        snap_s_l[il] = ggml_new_tensor_2d(ctx, s_l[il]->type, s_l[il]->ne[0], n);
        ggml_format_name(snap_r_l[il], "snap_r_l%d", il);
        ggml_format_name(snap_s_l[il], "snap_s_l%d", il);
        if (p_l[il] != nullptr) {
            snap_p_l[il] = ggml_new_tensor_2d(ctx, p_l[il]->type, p_l[il]->ne[0], n);
            ggml_format_name(snap_p_l[il], "snap_p_l%d", il);
        }
    }

    size_t total = 0;
    for (size_t i = 0; i < owned.size(); ++i) {
        ggml_backend_buffer_type_t buft = nullptr;
        for (const auto & [b, c] : ctxs) {
            if (c == owned[i].get()) {
                buft = b;
            }
        }
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(owned[i].get(), buft);
        if (buf == nullptr) {
            snap_bufs.clear();
            snap_r_l.clear();
            snap_s_l.clear();
            snap_p_l.clear();
            snap_sel = -1;
            LLAMA_LOG_WARN("%s: could not allocate %d snapshot slots, in-pass checkpoints are off\n", __func__, n);
            return false;
        }
        ggml_backend_buffer_clear(buf, 0);
        total += ggml_backend_buffer_get_size(buf);
        snap_bufs.emplace_back(std::move(owned[i]), ggml_backend_buffer_ptr(buf));
    }

    snap_cap = n;
    snap_pos.assign(n, -1);
    snap_bytes_raw = total;
    LLAMA_LOG_INFO("%s: %d snapshot slots, %.2f MiB\n", __func__, n, total/1024.0/1024.0);
    return true;
}

void llama_memory_recurrent::snap_free() {
    if (snap_bufs.empty() && snap_r_l.empty()) {
        return;
    }
    const size_t was = snap_bytes_raw;
    snap_bufs.clear();
    snap_r_l.clear();
    snap_s_l.clear();
    snap_p_l.clear();
    snap_pos.clear();
    snap_cap       = 0;
    snap_bytes_raw = 0;
    snap_sel       = -1;
    LLAMA_LOG_INFO("%s: snapshot planes freed, %.2f MiB\n", __func__, was/1024.0/1024.0);
}

void llama_memory_recurrent::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    GGML_UNUSED(flags);

    uint32_t cell_count;
    io.read(&cell_count, sizeof(cell_count));

    bool res = true;

    // save the head of the restored cells - could be needed to clear the state
    // the head is valid only when state_read_meta() succeeded
    const bool meta_read = state_read_meta(io, cell_count, seq_id);
    const uint32_t cell_head = head;

    res = res && meta_read;

    try {
        res = res && state_read_data(io, cell_count);
    } catch (...) {
        res = false;
    }

    if (!res) {
        state_clear(seq_id, cell_head, meta_read ? cell_count : 0);
        throw std::runtime_error("failed to restore kv cache");
    }

    if (n_rs_seq != 0) {
        set_rs_idx(seq_id, 0);
    }
}

void llama_memory_recurrent::state_write_meta(llama_io_write_i & io, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges, llama_seq_id seq_id) const {
    for (const auto & range : cell_ranges) {
        for (uint32_t i = range.first; i < range.second; ++i) {
            const auto & cell = cells[i];
            const llama_pos pos      = pos_override >= 0 ? pos_override : cell.pos;
            const uint32_t  n_seq_id = seq_id == -1 ? cell.seq_id.size() : 0;

            io.write(&pos,      sizeof(pos));
            io.write(&n_seq_id, sizeof(n_seq_id));

            if (n_seq_id) {
                for (auto seq_id : cell.seq_id) {
                    io.write(&seq_id, sizeof(seq_id));
                }
            }

            if (rs_replay) {
                io.write(&cell.rs_pend, sizeof(cell.rs_pend));
            }
        }
    }
}

void llama_memory_recurrent::state_write_data(llama_io_write_i & io, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges_live, ggml_type store, int32_t snap) const {
    const uint32_t s_trans = 0;
    const uint32_t n_layer = hparams.n_layer();

    const std::vector<std::pair<uint32_t, uint32_t>> snap_range = { { (uint32_t) std::max(snap, 0), (uint32_t) std::max(snap, 0) + 1 } };
    const auto & cell_ranges = snap >= 0 ? snap_range : cell_ranges_live;
    const auto & r_l = snap >= 0 ? snap_r_l : this->r_l;
    const auto & s_l = snap >= 0 ? snap_s_l : this->s_l;
    const auto & p_l = snap >= 0 ? snap_p_l : this->p_l;

    io.write(&s_trans, sizeof(s_trans));
    io.write(&n_layer, sizeof(n_layer));

    // Iterate and write all the R tensors first, each row is a cell
    // Get whole range at a time
    for (uint32_t il = 0; il < n_layer; ++il) {
        // skip null layers (read_data will handle this by checking "r_l" and "s_l" for null)
        if (r_l[il] == nullptr) continue;

        // the type tag travels with the section, so a reader widens this back from the tag alone and a
        // record written narrow still loads without the flag that wrote it
        const ggml_type r_store = store != GGML_TYPE_F32 && r_l[il]->type == GGML_TYPE_F32 ? store : r_l[il]->type;

        // Write R tensor type
        const int32_t r_type_i = (int32_t) r_store;
        io.write(&r_type_i, sizeof(r_type_i));

        // Write row size of R tensor
        const uint64_t r_size_row = llama_io_stored_size(r_l[il], r_l[il]->nb[1], r_store);
        io.write(&r_size_row, sizeof(r_size_row));

        // Write each logical cell row range. With pending recurrent rollback,
        // the logical current state may live in a rollback snapshot plane.
        for (const auto & range : cell_ranges) {
            const size_t range_size = range.second - range.first;
            const size_t buf_size = range_size * r_l[il]->nb[1];
            io.write_tensor_as(r_l[il], range.first * r_l[il]->nb[1], buf_size, r_store);
        }

        // the PLE conv history is a second recurrent row, so it has to travel with the first. It carries no type
        // of its own, so it narrows exactly with the r rows above and a reader takes its dtype from that tag
        if (p_l[il] != nullptr) {
            const size_t    p_row_src = p_l[il]->nb[1];
            const ggml_type p_store   = p_l[il]->type == GGML_TYPE_F32 ? r_store : p_l[il]->type;
            const uint64_t  p_size_row = llama_io_stored_size(p_l[il], p_row_src, p_store);
            io.write(&p_size_row, sizeof(p_size_row));

            for (const auto & range : cell_ranges) {
                const size_t range_size = range.second - range.first;
                io.write_tensor_as(p_l[il], range.first * p_row_src, range_size * p_row_src, p_store);
            }
        }
    }

    if (!s_trans) {
        for (uint32_t il = 0; il < n_layer; ++il) {
            // skip null layers (read_data will handle this by checking "r_l" and "s_l" for null)
            if (s_l[il] == nullptr) continue;

            const ggml_type s_store = store != GGML_TYPE_F32 && s_l[il]->type == GGML_TYPE_F32 ? store : s_l[il]->type;
            const size_t    s_row_src = ggml_row_size(s_l[il]->type, hparams.n_embd_s());

            // Write S tensor type
            const int32_t s_type_i = (int32_t)s_store;
            io.write(&s_type_i, sizeof(s_type_i));

            // Write row size of S tensor
            const uint64_t s_size_row = llama_io_stored_size(s_l[il], s_row_src, s_store);
            io.write(&s_size_row, sizeof(s_size_row));

            // Write each logical cell row range. With pending recurrent rollback,
            // the logical current state may live in a rollback snapshot plane.
            for (const auto & range : cell_ranges) {
                const size_t range_size = range.second - range.first;
                io.write_tensor_as(s_l[il], range.first * s_row_src, range_size * s_row_src, s_store);
            }
        }
    } else {
        // When S tensor is transposed, we also need the element size and get the element ranges from each row
        const uint32_t mem_size = size;
        for (uint32_t il = 0; il < n_layer; ++il) {
            // skip null layers (read_data will handle this by checking "r_l" and "s_l" for null)
            if (s_l[il] == nullptr) continue;

            const uint32_t n_embd_s = hparams.n_embd_s();

            // Write S tensor type
            const int32_t s_type_i = (int32_t)s_l[il]->type;
            io.write(&s_type_i, sizeof(s_type_i));

            // Write element size
            const uint32_t s_size_el = ggml_type_size(s_l[il]->type);
            io.write(&s_size_el, sizeof(s_size_el));

            // Write GQA embedding size
            io.write(&n_embd_s, sizeof(n_embd_s));

            // For each row, we get the element values of each logical cell
            for (uint32_t j = 0; j < n_embd_s; ++j) {
                for (const auto & range : cell_ranges) {
                    const size_t range_size = range.second - range.first;
                    const size_t src_offset = (range.first + j * mem_size) * s_size_el;
                    const size_t buf_size = range_size * s_size_el;
                    io.write_tensor(s_l[il], src_offset, buf_size);
                }
            }
        }
    }

    // rs_replay pending inputs travel with their cells
    if (rs_replay) {
        for (uint32_t il = 0; il < n_layer; ++il) {
            for (ggml_tensor * t : { spk_l[il], spv_l[il], spgb_l[il] }) {
                if (t == nullptr) continue;

                const uint64_t size_row = t->nb[1];
                io.write(&size_row, sizeof(size_row));

                for (const auto & range : cell_ranges_live) {
                    io.write_tensor(t, range.first * size_row, (range.second - range.first) * size_row);
                }
            }
        }
    }
}

bool llama_memory_recurrent::state_read_meta(llama_io_read_i & io, uint32_t cell_count, llama_seq_id dest_seq_id) {
    if (dest_seq_id != -1) {
        // single sequence
        if (cell_count > size) {
            LLAMA_LOG_ERROR("%s: not enough cells in kv cache\n", __func__);
            return false;
        }

        seq_rm(dest_seq_id, -1, -1);

        if (cell_count == 0) {
            return true;
        }

        llama_batch_allocr balloc(hparams.n_pos_per_embd());

        llama_ubatch ubatch = balloc.ubatch_reserve(cell_count, 1);

        std::vector<uint32_t> rs_pend(cell_count, 0);

        for (uint32_t i = 0; i < cell_count; ++i) {
            llama_pos pos;
            uint32_t n_seq_id;

            io.read(&pos,      sizeof(pos));
            io.read(&n_seq_id, sizeof(n_seq_id));

            if (n_seq_id != 0) {
                LLAMA_LOG_ERROR("%s: invalid seq_id-agnostic kv cell\n", __func__);
                return false;
            }

            if (rs_replay) {
                io.read(&rs_pend[i], sizeof(rs_pend[i]));
            }

            ubatch.pos[i] = pos;
        }
        ubatch.n_seq_id[0] = 1;
        ubatch.seq_id[0] = &dest_seq_id;

        if (!find_slot(ubatch)) {
            LLAMA_LOG_ERROR("%s: failed to find available cells in kv cache\n", __func__);
            return false;
        }

        // DEBUG CHECK: kv.head should be our first cell, kv.head + cell_count - 1 should be our last cell (verify seq_id and pos values)
        // Assume that this is one contiguous block of cells
        GGML_ASSERT(head + cell_count <= size);
        GGML_ASSERT(cells[head].pos == ubatch.pos[0]);
        GGML_ASSERT(cells[head + cell_count - 1].pos == ubatch.pos[cell_count - 1]);
        GGML_ASSERT(cells[head].has_seq_id(dest_seq_id));
        GGML_ASSERT(cells[head + cell_count - 1].has_seq_id(dest_seq_id));

        for (uint32_t i = 0; i < cell_count; ++i) {
            cells[head + i].rs_pend = rs_pend[i];
            cells[head + i].rs_max  = 0;
        }
    } else {
        // whole KV cache restore

        if (cell_count > size) {
            LLAMA_LOG_ERROR("%s: not enough cells in kv cache\n", __func__);
            return false;
        }

        clear(true);

        for (uint32_t i = 0; i < cell_count; ++i) {
            auto & cell = cells[i];

            llama_pos pos;
            uint32_t  n_seq_id;

            io.read(&pos,      sizeof(pos));
            io.read(&n_seq_id, sizeof(n_seq_id));

            cell.pos = pos;

            for (uint32_t j = 0; j < n_seq_id; ++j) {
                llama_seq_id seq_id;
                io.read(&seq_id, sizeof(seq_id));

                if (seq_id < 0 || (uint32_t) seq_id >= this->n_seq_max) {
                    LLAMA_LOG_ERROR("%s: invalid seq_id, %d is out of range [0, %u)\n", __func__, seq_id, this->n_seq_max);
                    return false;
                }

                cell.seq_id.insert(seq_id);

                int32_t & tail = cells[seq_id].tail;
                if (tail != -1) {
                    LLAMA_LOG_ERROR("%s: duplicate tail for seq_id %d in cell %d and %d\n", __func__, seq_id, i, tail);
                    return false;
                }
                tail = i;
            }

            if (rs_replay) {
                io.read(&cell.rs_pend, sizeof(cell.rs_pend));
            }
        }

        head = 0;
        used = cell_count;
    }

    for (uint32_t i = 0; i < cell_count; ++i) {
        uint32_t cell_id = head + i;
        // make sure the recurrent states will keep their restored state
        cells[cell_id].src = cell_id;
    }

    return true;
}

bool llama_memory_recurrent::state_read_data(llama_io_read_i & io, uint32_t cell_count) {
    uint32_t s_trans;
    uint32_t n_layer;
    io.read(&s_trans, sizeof(s_trans));
    io.read(&n_layer, sizeof(n_layer));

    if (n_layer != hparams.n_layer()) {
        LLAMA_LOG_ERROR("%s: mismatched layer count (%u instead of %u)\n", __func__, n_layer, hparams.n_layer());
        return false;
    }
    if (cell_count > size) {
        LLAMA_LOG_ERROR("%s: not enough cells in kv cache to restore state (%u > %u)\n", __func__, cell_count, size);
        return false;
    }
    if (false != (bool) s_trans) {
        LLAMA_LOG_ERROR("%s: incompatible s transposition\n", __func__);
        return false;
    }

    // For each layer, read the keys for each cell, one row is one cell, read as one contiguous block
    for (uint32_t il = 0; il < n_layer; ++il) {
        // skip null layers
        if (r_l[il] == nullptr) continue;

        // Read type of key - a bf16 or f8 tag is a state this build wrote narrow, and its rows widen back to f32
        int32_t r_type_i_ref;
        io.read(&r_type_i_ref, sizeof(r_type_i_ref));
        const ggml_type r_store = (ggml_type) r_type_i_ref;
        const int32_t   r_type  = (int32_t) r_l[il]->type;
        if (!llama_io_type_widenable(r_l[il], r_store)) {
            LLAMA_LOG_ERROR("%s: mismatched r type (%d != %d, layer %d)\n", __func__, r_type, r_type_i_ref, il);
            return false;
        }

        // Read row size of key
        uint64_t r_size_row_ref;
        io.read(&r_size_row_ref, sizeof(r_size_row_ref));
        const size_t r_size_row        = r_l[il]->nb[1];
        const size_t r_size_row_stored = llama_io_stored_size(r_l[il], r_size_row, r_store);
        if (r_size_row_stored != r_size_row_ref) {
            LLAMA_LOG_ERROR("%s: mismatched r row size (%zu != %zu, layer %d)\n", __func__, r_size_row_stored, (size_t) r_size_row_ref, il);
            return false;
        }

        if (cell_count) {
            // Read and set the keys for the whole cell range
            io.read_tensor_as(r_l[il], head * r_size_row, cell_count * r_size_row_stored, r_store);
        }

        if (p_l[il] != nullptr) {
            uint64_t p_size_row_ref;
            io.read(&p_size_row_ref, sizeof(p_size_row_ref));
            const size_t    p_size_row        = p_l[il]->nb[1];
            const ggml_type p_store           = p_l[il]->type == GGML_TYPE_F32 ? r_store : p_l[il]->type;
            const size_t    p_size_row_stored = llama_io_stored_size(p_l[il], p_size_row, p_store);
            if (p_size_row_stored != p_size_row_ref) {
                LLAMA_LOG_ERROR("%s: mismatched ple row size (%zu != %zu, layer %d)\n", __func__, p_size_row_stored, (size_t) p_size_row_ref, il);
                return false;
            }

            if (cell_count) {
                io.read_tensor_as(p_l[il], head * p_size_row, cell_count * p_size_row_stored, p_store);
            }
        }
    }

    if (!s_trans) {
        for (uint32_t il = 0; il < n_layer; ++il) {
            // skip null layers
            if (s_l[il] == nullptr) continue;

            // Read type of value
            int32_t s_type_i_ref;
            io.read(&s_type_i_ref, sizeof(s_type_i_ref));
            const ggml_type s_store = (ggml_type) s_type_i_ref;
            const int32_t   s_type  = (int32_t) s_l[il]->type;

            if (!llama_io_type_widenable(s_l[il], s_store)) {
                LLAMA_LOG_ERROR("%s: mismatched s type (%d != %d, layer %d)\n", __func__, s_type, s_type_i_ref, il);
                return false;
            }

            // Read row size of value
            uint64_t s_size_row_ref;
            io.read(&s_size_row_ref, sizeof(s_size_row_ref));
            const size_t s_size_row        = ggml_row_size(s_l[il]->type, hparams.n_embd_s());
            const size_t s_size_row_stored = llama_io_stored_size(s_l[il], s_size_row, s_store);
            if (s_size_row_stored != s_size_row_ref) {
                LLAMA_LOG_ERROR("%s: mismatched s row size (%zu != %zu, layer %d)\n", __func__, s_size_row_stored, (size_t) s_size_row_ref, il);
                return false;
            }

            if (cell_count) {
                // Read and set the values for the whole cell range
                io.read_tensor_as(s_l[il], head * s_size_row, cell_count * s_size_row_stored, s_store);
            }
        }
    } else {
        // For each layer, read the values for each cell (transposed)
        for (uint32_t il = 0; il < n_layer; ++il) {
            // skip null layers
            if (s_l[il] == nullptr) continue;

            const uint32_t n_embd_s = hparams.n_embd_s();

            // Read type of value
            int32_t s_type_i_ref;
            io.read(&s_type_i_ref, sizeof(s_type_i_ref));
            const int32_t s_type_i = (int32_t)s_l[il]->type;
            if (s_type_i != s_type_i_ref) {
                LLAMA_LOG_ERROR("%s: mismatched s type (%d != %d, layer %d)\n", __func__, s_type_i, s_type_i_ref, il);
                return false;
            }

            // Read element size of value
            uint32_t s_size_el_ref;
            io.read(&s_size_el_ref, sizeof(s_size_el_ref));
            const size_t s_size_el = ggml_type_size(s_l[il]->type);
            if (s_size_el != s_size_el_ref) {
                LLAMA_LOG_ERROR("%s: mismatched s element size (%zu != %zu, layer %d)\n", __func__, s_size_el, (size_t) s_size_el_ref, il);
                return false;
            }

            // Read state embedding size
            uint32_t n_embd_s_ref;
            io.read(&n_embd_s_ref, sizeof(n_embd_s_ref));
            if (n_embd_s != n_embd_s_ref) {
                LLAMA_LOG_ERROR("%s: mismatched s embedding size (%u != %u, layer %d)\n", __func__, n_embd_s, n_embd_s_ref, il);
                return false;
            }

            if (cell_count) {
                // For each row in the transposed matrix, read the values for the whole cell range
                for (uint32_t j = 0; j < n_embd_s; ++j) {
                    const size_t dst_offset = (head + j * size) * s_size_el;
                    io.read_tensor(s_l[il], dst_offset, cell_count * s_size_el);
                }
            }
        }
    }

    if (rs_replay) {
        for (uint32_t il = 0; il < n_layer; ++il) {
            for (ggml_tensor * t : { spk_l[il], spv_l[il], spgb_l[il] }) {
                if (t == nullptr) continue;

                uint64_t size_row_ref;
                io.read(&size_row_ref, sizeof(size_row_ref));
                if (size_row_ref != t->nb[1]) {
                    LLAMA_LOG_ERROR("%s: mismatched pending row size (%zu != %zu, layer %d)\n", __func__, t->nb[1], (size_t) size_row_ref, il);
                    return false;
                }

                if (cell_count) {
                    io.read_tensor(t, head * t->nb[1], cell_count * t->nb[1]);
                }
            }
        }
    }

    return true;
}

// the cleared ranges mirror the write pattern of state_read_data() - keep both in sync
// the transposed s layout is not handled - state_read_data() rejects it before any write
void llama_memory_recurrent::state_clear(llama_seq_id seq_id, uint32_t cell_head, uint32_t cell_count) {
    // TODO: fix incosistent handling of `seq_id < 0` and `seq_id == -1` in the codebase [TAG_LLAMA_SEQ_ID_NEG]
    if (seq_id == -1) {
        clear(true);
        return;
    }

    seq_rm(seq_id, -1, -1);

    if (cell_count == 0) {
        return;
    }

    const uint32_t n_layer = hparams.n_layer();

    for (uint32_t il = 0; il < n_layer; ++il) {
        if (r_l[il] != nullptr) {
            const size_t r_size_row = r_l[il]->nb[1];
            ggml_backend_tensor_memset(r_l[il], 0, cell_head * r_size_row, cell_count * r_size_row);
        }

        if (s_l[il] != nullptr) {
            const size_t s_size_row = ggml_row_size(s_l[il]->type, hparams.n_embd_s());
            ggml_backend_tensor_memset(s_l[il], 0, cell_head * s_size_row, cell_count * s_size_row);
        }

        if (p_l[il] != nullptr) {
            const size_t p_size_row = p_l[il]->nb[1];
            ggml_backend_tensor_memset(p_l[il], 0, cell_head * p_size_row, cell_count * p_size_row);
        }
    }
}

//
// llama_memory_recurrent_context
//

llama_memory_recurrent_context::llama_memory_recurrent_context(llama_memory_status status) : status(status) {}

llama_memory_recurrent_context::llama_memory_recurrent_context(
        llama_memory_recurrent * mem) : status(LLAMA_MEMORY_STATUS_SUCCESS), mem(mem), is_full(true) {
}

llama_memory_recurrent_context::llama_memory_recurrent_context(
        llama_memory_recurrent * mem,
        llama_ubatch_vec ubatches) : status(LLAMA_MEMORY_STATUS_SUCCESS), mem(mem), ubatches(std::move(ubatches)) {}

llama_memory_recurrent_context::~llama_memory_recurrent_context() = default;

bool llama_memory_recurrent_context::next() {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    if (++i_next >= ubatches.size()) {
        return false;
    }

    return true;
}

bool llama_memory_recurrent_context::apply() {
    assert(!llama_memory_status_is_fail(status));

    // no ubatches -> this is an update
    if (ubatches.empty()) {
        // recurrent cache never performs updates
        assert(status == LLAMA_MEMORY_STATUS_NO_UPDATE);

        return true;
    }

    mem->find_slot(ubatches[i_next]);

    return true;
}

llama_memory_status llama_memory_recurrent_context::get_status() const {
    return status;
}

const llama_ubatch & llama_memory_recurrent_context::get_ubatch() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return ubatches[i_next];
}

uint32_t llama_memory_recurrent_context::get_n_rs() const {
    return is_full ? mem->size : mem->n;
}

uint32_t llama_memory_recurrent_context::get_head() const {
    return is_full ? 0 : mem->head;
}

int32_t llama_memory_recurrent_context::get_rs_z() const {
    return is_full ? 0 : mem->rs_z;
}

bool llama_memory_recurrent_context::get_rs_in_place() const {
    // rollback snapshots, zeroed states and extra states go through the gather
    if (is_full || get_rs_snapshots() || mem->rs_z >= 0 || mem->n != get_ubatch().n_seqs) {
        return false;
    }

    for (uint32_t i = 0; i < mem->n; ++i) {
        // s_copy() would also reset the rollback idx, which set_input reads later
        if (mem->cells[mem->head + i].src0 != (int32_t) (mem->head + i)) {
            return false;
        }
    }

    return true;
}

uint32_t llama_memory_recurrent_context::get_size() const {
    return mem->size;
}

ggml_tensor * llama_memory_recurrent_context::get_r_l(int32_t il) const {
    return mem->r_l[il];
}

ggml_tensor * llama_memory_recurrent_context::get_s_l(int32_t il) const {
    return mem->s_l[il];
}

ggml_tensor * llama_memory_recurrent_context::get_p_l(int32_t il) const {
    return mem->p_l[il];
}

ggml_tensor * llama_memory_recurrent_context::get_snap_r_l(int32_t il) const {
    return mem->snap_r_l.empty() ? nullptr : mem->snap_r_l[il];
}

ggml_tensor * llama_memory_recurrent_context::get_snap_s_l(int32_t il) const {
    return mem->snap_s_l.empty() ? nullptr : mem->snap_s_l[il];
}

ggml_tensor * llama_memory_recurrent_context::get_snap_p_l(int32_t il) const {
    return mem->snap_p_l.empty() ? nullptr : mem->snap_p_l[il];
}

ggml_tensor * llama_memory_recurrent_context::get_spk_l(int32_t il) const {
    return mem->spk_l[il];
}

ggml_tensor * llama_memory_recurrent_context::get_spv_l(int32_t il) const {
    return mem->spv_l[il];
}

ggml_tensor * llama_memory_recurrent_context::get_spgb_l(int32_t il) const {
    return mem->spgb_l[il];
}

bool llama_memory_recurrent_context::get_rs_replay() const {
    return mem->rs_replay;
}

bool llama_memory_recurrent_context::get_rs_snapshots() const {
    // rs_replay keeps one state plane, so its states can be in place like without rollback
    return mem->n_rs_seq != 0 && !mem->rs_replay;
}

uint32_t llama_memory_recurrent_context::get_rs_rep(int i) const {
    return is_full ? 0 : mem->cells[i + mem->head].rs_rep;
}

int32_t llama_memory_recurrent_context::s_copy(int i) const {
    const uint32_t cell_idx = i + mem->head;
    const int32_t  src0     = mem->cells[cell_idx].src0;

    if (mem->n_rs_seq == 0) {
        return src0;
    }

    uint32_t idx = 0;
    if (!mem->cells[cell_idx].seq_id.empty()) {
        const llama_seq_id seq = *mem->cells[cell_idx].seq_id.begin();
        if (seq >= 0 && (size_t) seq < mem->rs_idx.size()) {
            idx = mem->rs_idx[seq];
            // reset rollback idx
            mem->rs_idx[seq] = 0;
        }
    }
    return (int32_t)(idx * mem->size) + src0;
}

// [wear] state_write()'s section walked without reading it: it has no rows to split, only a length to skip
bool llama_memory_recurrent::state_blob_index(llama_state_blob_cursor & c, llama_state_blob & out) const {
    const size_t off = c.off;

    const uint32_t n = c.get<uint32_t>();

    for (uint32_t i = 0; i < n; ++i) {
        c.skip(sizeof(llama_pos));
        const uint32_t n_seq_id = c.get<uint32_t>();
        c.skip((uint64_t) n_seq_id * sizeof(llama_seq_id) + (rs_replay ? sizeof(cells[0].rs_pend) : 0));
    }

    const uint32_t s_trans = c.get<uint32_t>();
    const uint32_t n_layer = c.get<uint32_t>();

    if (n_layer != hparams.n_layer()) {
        return false;
    }

    const auto has = [](const std::vector<ggml_tensor *> & v, uint32_t il) {
        return il < v.size() && v[il] != nullptr;
    };

    for (uint32_t il = 0; il < n_layer; ++il) {
        if (!has(r_l, il)) {
            continue;
        }
        c.skip(sizeof(int32_t));
        c.skip(n * c.get<uint64_t>());
        if (has(p_l, il)) {
            c.skip(n * c.get<uint64_t>());
        }
    }

    for (uint32_t il = 0; il < n_layer; ++il) {
        if (!has(s_l, il)) {
            continue;
        }
        c.skip(sizeof(int32_t));
        if (!s_trans) {
            c.skip(n * c.get<uint64_t>());
        } else {
            const uint64_t el = c.get<uint32_t>();
            c.skip(n * el * c.get<uint32_t>());
        }
    }

    if (rs_replay) {
        for (uint32_t il = 0; il < n_layer; ++il) {
            for (const auto * v : { &spk_l, &spv_l, &spgb_l }) {
                if (has(*v, il)) {
                    c.skip(n * c.get<uint64_t>());
                }
            }
        }
    }

    out.add_opaque(off, c.off);

    return true;
}

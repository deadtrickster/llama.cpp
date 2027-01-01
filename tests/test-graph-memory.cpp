// The host memory a context keeps for its graphs and batches must follow the live shapes, not the conversations
// that used them: after a warm-up, many conversations on distinct sequence ids and widths may not grow the graphs
// kept by shape, the bytes they hold, the ubatch data pool, the parent scheduler's tensor table, or the copies of
// per-sequence state kept on the device (which follow their sequence when it is removed). The same workload with
// and without kept graphs must produce the same logits.
//
//   test-graph-memory <model.gguf>    (llama-dense)
//
// CPU only.

#include "llama.h"

#include "../src/llama-ext.h"
#include "../src/llama-graph.h"
#include "../src/llama-hparams.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); return 1; } } while (0)

// one decode of `rows` tokens of seq_id starting at `pos`, outputs on every row or on the last row only
static int32_t decode_rows(llama_context * ctx, llama_seq_id seq_id, llama_pos & pos, int rows, bool all_out,
        int32_t n_vocab, int conv, std::vector<float> * logits_out = nullptr) {
    llama_batch batch = llama_batch_init(rows, 0, 1);
    for (int i = 0; i < rows; ++i) {
        batch.token   [i] = 3 + (conv*13 + pos + i) % (n_vocab - 4);
        batch.pos     [i] = pos + i;
        batch.n_seq_id[i] = 1;
        batch.seq_id  [i][0] = seq_id;
        batch.logits  [i] = all_out || i + 1 == rows;
    }
    batch.n_tokens = rows;
    const int32_t ret = llama_decode(ctx, batch);
    llama_batch_free(batch);
    if (ret != 0) {
        return ret;
    }
    if (logits_out != nullptr) {
        const float * l = llama_get_logits_ith(ctx, -1);
        if (l == nullptr) {
            return -1;
        }
        logits_out->assign(l, l + n_vocab);
    }
    pos += rows;
    return 0;
}

struct arm_result {
    std::vector<std::vector<float>> logits;
    size_t   state_dev_bytes = 0; // device bytes of one sequence's saved state
    uint32_t n_kept_warm = 0;
    size_t   kept_bytes_warm = 0;
    size_t   kept_bytes_cap = 0;
    size_t   meta_bytes = 0;
    uint32_t n_keep_max = 0;
};

static int run_arm(const char * model_path, bool keep_graphs, int cap_mib, bool check_flat, arm_result & out) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(model_path, mp);
    CHECK(model, "failed to load %s", model_path);
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    if (keep_graphs) {
        setenv("LLAMA_GRAPH_WIDTH_CACHE", "8", 1);          // widths up to 8 tokens
        setenv("LLAMA_GRAPH_WIDTH_CACHE_MAX", "0", 1);      // no entry cap: the shape and byte caps must bound it
        char buf[32];
        snprintf(buf, sizeof(buf), "%d", cap_mib);
        setenv("LLAMA_GRAPH_WIDTH_CACHE_MAX_MIB", buf, 1);   // the byte cap
    } else {
        unsetenv("LLAMA_GRAPH_WIDTH_CACHE");
        unsetenv("LLAMA_GRAPH_WIDTH_CACHE_MAX");
    }
    setenv("LLAMA_STATE_DEVICE_MAX_MIB", "1", 1);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx             = 4096;
    cp.n_batch           = 128;
    cp.n_ubatch          = 64;
    cp.n_seq_max         = 128;
    cp.kv_unified        = true;
    cp.n_threads         = 4;
    cp.n_threads_batch   = 4;
    llama_context * ctx = llama_init_from_model(model, cp);
    CHECK(ctx, "failed to create the context");
    llama_memory_t mem = llama_get_memory(ctx);
    CHECK(mem != nullptr, "no memory");

    // widths (tokens) and outputs of the step each conversation ends with; the batch before it is a prefill
    static const int shapes[][2] = { { 1, 1 }, { 2, 1 }, { 2, 2 }, { 3, 1 }, { 4, 1 }, { 4, 4 } };
    const int n_shapes = (int) (sizeof(shapes)/sizeof(shapes[0]));
    const int n_conv   = 48;
    const int n_warm   = 12; // two rounds of every shape, on distinct sequence ids

    uint32_t warm_kept = 0, warm_pool_entries = 0;
    size_t   warm_kept_bytes = 0, warm_pool_bytes = 0, warm_hash_used = 0;

    for (int conv = 0; conv < n_conv; ++conv) {
        const llama_seq_id seq_id = conv; // distinct sequence id per conversation
        CHECK(seq_id < (llama_seq_id) cp.n_seq_max, "seq_id %d out of range", (int) seq_id);
        llama_pos pos = 0;

        // a prefill wider than the kept width, then a decode step of the shape
        CHECK(decode_rows(ctx, seq_id, pos, 16 + conv % 5, false, n_vocab, conv) == 0, "prefill %d", conv);
        const int w = shapes[conv % n_shapes][0];
        const int o = shapes[conv % n_shapes][1];
        std::vector<float> logits;
        CHECK(decode_rows(ctx, seq_id, pos, w, o == w, n_vocab, conv, &logits) == 0, "step %d", conv);
        out.logits.push_back(std::move(logits));

        // save the sequence's state on the device, then remove the sequence: the device copy goes with it
        const size_t state_size = llama_state_seq_get_size_ext(ctx, seq_id, LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
        CHECK(state_size > 0, "no device state size for seq %d", (int) seq_id);
        std::vector<uint8_t> state(state_size);
        CHECK(llama_state_seq_get_data_ext(ctx, state.data(), state.size(), seq_id, LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) == state.size(),
                "device state save failed for seq %d", (int) seq_id);

        llama_context_mem_info mi = llama_get_context_mem_info(ctx);
        CHECK(mi.state_device_entries == 1, "conversation %d: %u device state entries, expected 1 (the removed ones stay)",
                conv, mi.state_device_entries);
        CHECK(mi.state_device_bytes >= state_size, "conversation %d: %zu device state bytes < one state %zu",
                conv, mi.state_device_bytes, state_size);
        out.state_dev_bytes = std::max(out.state_dev_bytes, mi.state_device_bytes);

        CHECK(llama_memory_seq_rm(mem, seq_id, -1, -1), "seq_rm %d", (int) seq_id);
        mi = llama_get_context_mem_info(ctx);
        CHECK(mi.state_device_entries == 0, "conversation %d: %u device state entries after seq_rm, expected 0",
                conv, mi.state_device_entries);
        CHECK(mi.state_device_bytes == 0, "conversation %d: %zu device state bytes after seq_rm, expected 0",
                conv, mi.state_device_bytes);

        const llama_graph_keep_info ki = llama_get_graph_keep_info(ctx);
        if (keep_graphs) {
            // the kept graphs stay at or under the byte cap and the entry cap at every admission, peak included
            CHECK(ki.n_kept > 0, "conversation %d: no graph kept", conv);
            CHECK(ki.kept_bytes <= ki.bytes_cap,
                    "conversation %d: kept bytes %zu over cap %zu", conv, ki.kept_bytes, ki.bytes_cap);
            CHECK(ki.kept_bytes_peak <= ki.bytes_cap,
                    "conversation %d: kept bytes peaked at %zu over cap %zu", conv, ki.kept_bytes_peak, ki.bytes_cap);
            CHECK(ki.n_kept <= ki.n_keep_max,
                    "conversation %d: %u kept graphs over n_keep_max %u", conv, ki.n_kept, ki.n_keep_max);
            CHECK(ki.n_kept_peak <= ki.n_keep_max,
                    "conversation %d: kept graphs peaked at %u over n_keep_max %u", conv, ki.n_kept_peak, ki.n_keep_max);
        }

        if (!check_flat || conv + 1 <= n_warm) {
            if (conv + 1 == n_warm) {
                warm_kept         = ki.n_kept;
                warm_kept_bytes   = ki.kept_bytes;
                warm_pool_entries = mi.ubatch_pool_entries;
                warm_pool_bytes   = mi.ubatch_pool_bytes;
                warm_hash_used    = mi.parent_hash_used;
                if (keep_graphs) {
                    CHECK(ki.n_kept > 0, "no graph was kept during the warm-up");
                    CHECK(ki.kept_bytes > 0, "kept graphs hold no bytes");
                    CHECK(ki.bytes_cap > 0, "no byte cap on the kept graphs");
                    out.n_kept_warm     = ki.n_kept;
                    out.kept_bytes_warm = ki.kept_bytes;
                    out.kept_bytes_cap  = ki.bytes_cap;
                    out.meta_bytes      = ki.meta_bytes;
                    out.n_keep_max      = ki.n_keep_max;
                }
            }
            continue;
        }

        // after the warm-up nothing may grow: the shapes repeat on new sequence ids and new positions
        mi = llama_get_context_mem_info(ctx);
        if (keep_graphs) {
            CHECK(ki.n_kept <= warm_kept,
                    "conversation %d: kept graphs grew %u -> %u", conv, warm_kept, ki.n_kept);
            CHECK(ki.kept_bytes <= warm_kept_bytes,
                    "conversation %d: kept bytes grew %zu -> %zu", conv, warm_kept_bytes, ki.kept_bytes);
        } else {
            CHECK(ki.n_kept == 0, "graphs kept with the width cache off: %u", ki.n_kept);
        }
        CHECK(mi.ubatch_pool_entries <= warm_pool_entries + 1,
                "conversation %d: ubatch pool entries grew %u -> %u", conv, warm_pool_entries, mi.ubatch_pool_entries);
        CHECK(mi.ubatch_pool_bytes <= warm_pool_bytes + 65536,
                "conversation %d: ubatch pool bytes grew %zu -> %zu", conv, warm_pool_bytes, mi.ubatch_pool_bytes);
        CHECK(mi.parent_hash_used <= warm_hash_used,
                "conversation %d: parent scheduler table slots grew %zu -> %zu of %zu",
                conv, warm_hash_used, mi.parent_hash_used, mi.parent_hash_size);
        CHECK(mi.parent_hash_used < mi.parent_hash_size,
                "conversation %d: parent scheduler table is full (%zu of %zu)", conv, mi.parent_hash_used, mi.parent_hash_size);
    }

    // the parent scheduler's tensor table: graphs kept while no non-kept graph runs in between must not add slots
    // to it (the backend assignments a kept graph makes belong to its own child scheduler)
    {
        const int n_seqs = 16;
        for (int s = 0; s < n_seqs; ++s) {
            llama_pos pos = 0;
            CHECK(decode_rows(ctx, s, pos, 16, false, n_vocab, 2000 + s) == 0, "parent phase prefill %d", s);
        }
        const llama_context_mem_info mi0 = llama_get_context_mem_info(ctx);
        llama_pos pos[16] = {};
        size_t parent_warm = 0;
        for (int s = 0; s < n_seqs; ++s) {
            pos[s] = 16;
            for (int k = 0; k < n_shapes; ++k) {
                const int w = shapes[k][0];
                const int o = shapes[k][1];
                CHECK(decode_rows(ctx, s, pos[s], w, o == w, n_vocab, 2000 + s) == 0, "parent phase step %d %d", s, k);
            }
            const llama_context_mem_info mi = llama_get_context_mem_info(ctx);
            CHECK(mi.parent_hash_used < mi.parent_hash_size,
                    "parent phase seq %d: parent scheduler table is full (%zu of %zu)",
                    s, mi.parent_hash_used, mi.parent_hash_size);
            if (s == 3) {
                parent_warm = mi.parent_hash_used;
                CHECK(parent_warm >= mi0.parent_hash_used, "parent phase: the table shrank (%zu < %zu)",
                        parent_warm, mi0.parent_hash_used);
            } else if (s >= 4) {
                CHECK(mi.parent_hash_used <= parent_warm,
                        "parent phase seq %d: parent scheduler table slots grew %zu -> %zu of %zu",
                        s, parent_warm, mi.parent_hash_used, mi.parent_hash_size);
            }
        }
        for (int s = 0; s < n_seqs; ++s) {
            llama_memory_seq_rm(mem, s, -1, -1);
        }
    }

    // LLAMA_STATE_DEVICE_MAX_MIB: states kept for sequences that were not removed stay under the cap plus the one
    // being written (saving past the cap evicts the least recently used)
    {
        const size_t cap = (size_t) 1 << 20;
        const size_t per = std::max<size_t>(1, out.state_dev_bytes);
        const int n_try = (int) std::min<size_t>(cp.n_seq_max, cap / per + 16);
        for (int i = 0; i < n_try; ++i) {
            llama_pos pos = 0;
            CHECK(decode_rows(ctx, i, pos, 8, false, n_vocab, 1000 + i) == 0, "cap prefill %d", i);
            const size_t state_size = llama_state_seq_get_size_ext(ctx, i, LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
            std::vector<uint8_t> state(state_size);
            CHECK(llama_state_seq_get_data_ext(ctx, state.data(), state.size(), i, LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) == state.size(),
                    "cap state save %d", i);
            const llama_context_mem_info mi = llama_get_context_mem_info(ctx);
            CHECK(mi.state_device_bytes <= cap + per,
                    "cap check %d: %zu device state bytes over cap %zu + one state %zu",
                    i, mi.state_device_bytes, cap, per);
        }
        for (int i = 0; i < n_try; ++i) {
            llama_memory_seq_rm(mem, i, -1, -1);
        }
        const llama_context_mem_info mi = llama_get_context_mem_info(ctx);
        CHECK(mi.state_device_entries == 0, "%u device state entries after removing every sequence", mi.state_device_entries);
    }

    llama_free(ctx);
    llama_model_free(model);
    return 0;
}

int main(int argc, char ** argv) {
    CHECK(argc == 2, "usage: %s <model.gguf>", argv[0]);

    // the graph inputs carry a reference to the model's hparams, not a 46.5 KiB copy each
    // (TEST_GRAPH_MEMORY_SKIP_SIZE=1: measure the caches of a tree that still copies it)
    if (getenv("TEST_GRAPH_MEMORY_SKIP_SIZE") == nullptr) {
        CHECK(sizeof(llama_hparams) > 8*1024, "sizeof(llama_hparams) = %zu: the check below assumes a large struct", sizeof(llama_hparams));
        CHECK(sizeof(llm_graph_input_attn_kv) < 2048, "llm_graph_input_attn_kv is %zu bytes: it copies hparams or cparams", sizeof(llm_graph_input_attn_kv));
        CHECK(sizeof(llm_graph_input_attn_no_cache) < 2048, "llm_graph_input_attn_no_cache is %zu bytes", sizeof(llm_graph_input_attn_no_cache));
        CHECK(sizeof(llm_graph_input_pos_bucket) < 1024, "llm_graph_input_pos_bucket is %zu bytes", sizeof(llm_graph_input_pos_bucket));
    }

    llama_backend_init();

    arm_result kept, tight, plain;
    if (run_arm(argv[1], true, 4, true, kept) != 0) {
        return 1;
    }
    // a cap smaller than the shapes' total: the kept bytes still stay under it plus the graph in use
    if (run_arm(argv[1], true, 1, false, tight) != 0) {
        return 1;
    }
    if (run_arm(argv[1], false, 0, false, plain) != 0) {
        return 1;
    }

    CHECK(kept.logits.size() == plain.logits.size(), "different conversation counts");
    float max_diff = 0.0f;
    for (size_t i = 0; i < kept.logits.size(); ++i) {
        CHECK(kept.logits[i].size() == plain.logits[i].size(), "conversation %zu: different logit sizes", i);
        for (size_t j = 0; j < kept.logits[i].size(); ++j) {
            const float d = std::fabs(kept.logits[i][j] - plain.logits[i][j]);
            if (d > max_diff) {
                max_diff = d;
            }
        }
    }
    CHECK(max_diff <= 1e-6f, "the kept graphs changed the logits: max diff %g", (double) max_diff);

    printf("ok: %zu conversations on distinct sequence ids: kept graphs %u (%zu MiB of a %zu MiB cap, %u max), "
           "ubatch pool and parent scheduler table flat, device state %zu KiB each and gone with its sequence, "
           "logits identical (max diff %g)\n",
           kept.logits.size(), kept.n_kept_warm, kept.kept_bytes_warm >> 20, kept.kept_bytes_cap >> 20,
           kept.n_keep_max, kept.state_dev_bytes >> 10, (double) max_diff);

    llama_backend_free();
    return 0;
}

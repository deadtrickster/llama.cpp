// The QSA k-pool graph tensors are sized by the most pools a ubatch layout can hold, not by the pools it
// currently holds: a deeper conversation keeps one graph shape, so its decode graph is reused and its tensor
// bytes stay flat. The context is one sequence filled to the whole pool with LLAMA_DECODE_PAD == n_ctx, so
// n_kv is constant while the pool count reaches the reserved per-sequence cap (the last pool jumps one pad
// step at the end of the pool).
//
//   test-kpool-shape <model.gguf>    (qwen4exp: hybrid memory with the QSA/indexer cache)
//
// CPU only. KPOOL_SHAPE_DUMP=<file> writes the probe logits of every depth for a base/fix diff.

#include "llama.h"
#include "../src/llama-ext.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); return 1; } } while (0)

struct node_trace {
    uint64_t shape_hash = 0;
    uint64_t bytes      = 0;
    uint64_t pool_bytes = 0;
    size_t   n_nodes    = 0;

    void feed(const ggml_tensor * t) {
        uint64_t h = 0xcbf29ce484222325ull;
        auto mix = [&](uint64_t v) { h ^= v; h *= 0x100000001b3ull; };
        for (const char * c = t->name; *c; ++c) {
            mix((uint8_t) *c);
        }
        mix((uint64_t) t->type);
        for (int i = 0; i < 4; ++i) {
            mix((uint64_t) t->ne[i]);
        }
        shape_hash ^= h;
        shape_hash *= 0x100000001b3ull;
        const uint64_t nb = (uint64_t) ggml_nbytes(t);
        bytes += nb;
        if (strncmp(t->name, "indexer_", 8) == 0) {
            pool_bytes += nb;
        }
        n_nodes++;
    }
};

static bool g_trace = false;

static bool trace_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    if (ask) {
        return true;
    }
    if (g_trace) {
        static_cast<node_trace *>(user_data)->feed(t);
    }
    return true;
}

static int32_t decode_one(llama_context * ctx, llama_token tok, llama_pos pos) {
    llama_batch batch = llama_batch_init(1, 0, 1);
    batch.token   [0] = tok;
    batch.pos     [0] = pos;
    batch.n_seq_id[0] = 1;
    batch.seq_id  [0][0] = 0;
    batch.logits  [0] = true;
    batch.n_tokens = 1;
    const int32_t ret = llama_decode(ctx, batch);
    llama_batch_free(batch);
    return ret;
}

int main(int argc, char ** argv) {
    CHECK(argc == 2, "usage: %s <model.gguf>", argv[0]);

    setenv("LLAMA_GRAPH_WIDTH_CACHE", "16", 0);
    setenv("LLAMA_DECODE_PAD", "256", 0);
    setenv("LLAMA_DECODE_PAD_ROWS", "8", 0);
    unsetenv("LLAMA_DECODE_PAD_GEOM");
    unsetenv("LLAMA_DECODE_PAD_FROM");
    unsetenv("LLAMA_QSA_ALL_POOLS");

    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    CHECK(model, "failed to load %s", argv[1]);
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    node_trace trace;

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx             = 256;
    cp.n_batch           = 64;
    cp.n_ubatch          = 64;
    cp.n_seq_max         = 1;
    cp.kv_unified        = true;
    cp.n_threads         = 4;
    cp.n_threads_batch   = 4;
    cp.cb_eval           = trace_cb;
    cp.cb_eval_user_data = &trace;
    llama_context * ctx = llama_init_from_model(model, cp);
    CHECK(ctx, "failed to create the context");

    const char * dump_path = getenv("KPOOL_SHAPE_DUMP");
    FILE * dump = dump_path != nullptr ? fopen(dump_path, "wb") : nullptr;

    // probe depths: the pool count grows to 64 complete pools at 256 tokens, where kpool_pad steps past
    // the reserved per-sequence pool count
    const std::vector<int> probes = { 32, 64, 96, 128, 160, 192, 224, 256 };

    std::map<uint64_t, int> probe_shapes;
    std::vector<std::string> fails;
    uint64_t first_bytes = 0;
    size_t   n_probe     = 0;

    for (int depth : probes) {
        for (int pos = (int) n_probe * 32; pos < depth - 1; ++pos) {
            const llama_token tok = 3 + (pos * 7) % (n_vocab - 3);
            CHECK(decode_one(ctx, tok, pos) == 0, "growth decode at %d", pos);
        }

        const int32_t reused0 = llama_perf_context(ctx).n_reused;
        trace = node_trace{};
        g_trace = true;
        CHECK(decode_one(ctx, 3 + (depth * 7) % (n_vocab - 3), depth - 1) == 0, "probe decode at %d", depth);
        g_trace = false;
        const int32_t reused = llama_perf_context(ctx).n_reused - reused0;
        const auto keep = llama_get_graph_keep_info(ctx);

        if (n_probe == 0) {
            first_bytes = trace.bytes;
        } else {
            if (reused != 1) {
                fails.push_back("depth " + std::to_string(depth) + ": the graph was rebuilt (n_reused " +
                        std::to_string(reused) + ")");
            }
            if (trace.bytes != first_bytes) {
                fails.push_back("depth " + std::to_string(depth) + ": graph tensor bytes " +
                        std::to_string(trace.bytes) + ", first probe " + std::to_string(first_bytes));
            }
        }
        probe_shapes[trace.shape_hash]++;
        printf("probe depth %4d: nodes %4zu bytes %9llu indexer bytes %8llu reused %d kept %u\n",
                depth, trace.n_nodes, (unsigned long long) trace.bytes, (unsigned long long) trace.pool_bytes,
                (int) reused, keep.n_kept);

        if (dump != nullptr) {
            const int32_t hdr[2] = { depth, n_vocab };
            fwrite(hdr, sizeof(hdr), 1, dump);
            const float * lg = llama_get_logits_ith(ctx, 0);
            CHECK(lg != nullptr, "no logits at depth %d", depth);
            fwrite(lg, sizeof(float), (size_t) n_vocab, dump);
        }
        n_probe++;
    }

    if (dump != nullptr) {
        fclose(dump);
    }

    if (probe_shapes.size() != 1) {
        fails.push_back("the probe graph had " + std::to_string(probe_shapes.size()) +
                " distinct shapes over increasing depths, expected 1");
    }
    const auto keep = llama_get_graph_keep_info(ctx);
    if (keep.n_kept != 1) {
        fails.push_back("kept graphs " + std::to_string(keep.n_kept) + ", expected 1");
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();

    if (!fails.empty()) {
        for (const auto & f : fails) {
            fprintf(stderr, "FAIL: %s\n", f.c_str());
        }
        return 1;
    }
    printf("ok: %zu probe depths, 1 graph shape, %llu tensor bytes flat, 1 kept graph\n",
            n_probe, (unsigned long long) first_bytes);
    return 0;
}

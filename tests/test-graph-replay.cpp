// Decode graphs keep their shape, their placement and their graph result step after step, so a device graph
// captured once replays. Several seats verify together (seats x rows per step) while a prompt is prefilled
// between the steps; each layout of a step, once warm, must reuse its graph (no rebuild, no reallocation) and
// every node must sit at the same address as on the previous step of that layout.
//
//   test-graph-replay <model.gguf>    (qwen4exp: hybrid memory with the QSA/indexer cache)
//
// CPU only. Device graph capture itself is keyed on the same node addresses, see ggml_cuda_graph_update_required.

#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); return 1; } } while (0)

// node name -> data address of the last computed graph, in node order
struct node_trace {
    std::vector<std::pair<std::string, const void *>> nodes;
};

static bool trace_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    if (!ask) {
        static_cast<node_trace *>(user_data)->nodes.emplace_back(t->name, t->data);
    }
    return true;
}

struct seat {
    llama_seq_id id;
    llama_pos    pos;
    int          vocab_off;
};

static int32_t decode_rows(llama_context * ctx, std::vector<seat> & seats, const std::vector<int> & which, int rows, int32_t n_vocab) {
    llama_batch batch = llama_batch_init((int32_t) (which.size() * rows), 0, 1);
    int n = 0;
    for (int s : which) {
        for (int r = 0; r < rows; ++r) {
            batch.token   [n] = 3 + (seats[s].vocab_off + seats[s].pos + r) % (n_vocab - 3);
            batch.pos     [n] = seats[s].pos + r;
            batch.n_seq_id[n] = 1;
            batch.seq_id  [n][0] = seats[s].id;
            batch.logits  [n] = true;
            n++;
        }
    }
    batch.n_tokens = n;
    const int32_t ret = llama_decode(ctx, batch);
    llama_batch_free(batch);
    for (int s : which) {
        seats[s].pos += rows;
    }
    return ret;
}

static int32_t prefill(llama_context * ctx, seat & st, int n, int n_batch, int32_t n_vocab) {
    for (int off = 0; off < n; off += n_batch) {
        const int m = std::min(n_batch, n - off);
        llama_batch batch = llama_batch_init(m, 0, 1);
        for (int i = 0; i < m; ++i) {
            batch.token   [i] = 3 + (st.vocab_off + st.pos + i) % (n_vocab - 3);
            batch.pos     [i] = st.pos + i;
            batch.n_seq_id[i] = 1;
            batch.seq_id  [i][0] = st.id;
            batch.logits  [i] = i + 1 == m;
        }
        batch.n_tokens = m;
        const int32_t ret = llama_decode(ctx, batch);
        llama_batch_free(batch);
        if (ret != 0) {
            return ret;
        }
        st.pos += m;
    }
    return 0;
}

int main(int argc, char ** argv) {
    CHECK(argc == 2, "usage: %s <model.gguf>", argv[0]);

    // decode ubatches of up to 16 rows pad n_kv to 4096 cells and keep one graph per sequence layout; the
    // environment overrides them, so the test can be run against the old behaviour
    setenv("LLAMA_GRAPH_WIDTH_CACHE", "16", 0);
    setenv("LLAMA_GRAPH_WIDTH_KEY_SEQS", "1", 0);
    setenv("LLAMA_DECODE_PAD_ROWS", "16", 0);
    setenv("LLAMA_DECODE_PAD", "4096", 0);

    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    CHECK(model, "failed to load %s", argv[1]);
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    node_trace trace;

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx             = 4096;
    cp.n_batch           = 256;
    cp.n_ubatch          = 256;
    cp.n_seq_max         = 4;
    cp.kv_unified        = true;
    cp.n_threads         = 4;
    cp.n_threads_batch   = 4;
    cp.cb_eval           = trace_cb;
    cp.cb_eval_user_data = &trace;
    llama_context * ctx = llama_init_from_model(model, cp);
    CHECK(ctx, "failed to create the context");

    std::vector<seat> seats = { { 0, 0, 0 }, { 1, 0, 101 }, { 2, 0, 202 }, { 3, 0, 303 } };
    for (int s = 0; s < 3; ++s) {
        CHECK(prefill(ctx, seats[s], 200 + 150 * s, cp.n_batch, n_vocab) == 0, "prefill of seat %d", s);
    }

    // step layouts: seats taking part and rows per seat (1 + drafts), widths that collide on purpose
    struct layout { std::vector<int> which; int rows; };
    const std::vector<layout> layouts = {
        { { 0, 1, 2 }, 4 },   // 12 rows
        { { 0, 2 },    4 },   //  8 rows
        { { 0, 1 },    4 },   //  8 rows, another pair
        { { 0, 1, 2 }, 1 },   //  3 rows
        { { 1 },       3 },   //  3 rows, one seat
        { { 0 },       1 },   //  1 row
    };

    std::map<size_t, std::vector<std::pair<std::string, const void *>>> last;
    int n_checked = 0;

    for (int round = 0; round < 6; ++round) {
        // a prompt chunk of the fourth seat between rounds grows the used cells, as a prefill does between decodes
        CHECK(prefill(ctx, seats[3], 64, cp.n_batch, n_vocab) == 0, "prefill of seat 3 in round %d", round);

        for (size_t l = 0; l < layouts.size(); ++l) {
            const int32_t reused0 = llama_perf_context(ctx).n_reused;
            trace.nodes.clear();
            CHECK(decode_rows(ctx, seats, layouts[l].which, layouts[l].rows, n_vocab) == 0, "decode, round %d layout %zu", round, l);
            const int32_t reused = llama_perf_context(ctx).n_reused - reused0;

            // round 0 builds every layout once
            if (round >= 1) {
                CHECK(reused == 1, "round %d layout %zu: the graph was rebuilt (%d reused)", round, l, reused);
                const auto & prev = last[l];
                CHECK(prev.size() == trace.nodes.size(), "round %d layout %zu: %zu nodes, was %zu", round, l, trace.nodes.size(), prev.size());
                for (size_t i = 0; i < prev.size(); ++i) {
                    CHECK(prev[i] == trace.nodes[i], "round %d layout %zu: node %zu '%s' moved (%p -> %p)", round, l, i,
                          trace.nodes[i].first.c_str(), prev[i].second, trace.nodes[i].second);
                }
                n_checked++;
            }
            last[l] = trace.nodes;
        }
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    printf("ok: %d warm decode steps reused their graph with every node in place\n", n_checked);
    return 0;
}

// Copy-like graph nodes per decode round: count and bytes of CPY, CONT, DUP, GET_ROWS, SET_ROWS, CONCAT and the
// view ops, from the scheduler's eval callback (ask phase only, no data read). CPU, any model.
// usage: graph-ops <model.gguf> [n_seq=4] [rounds=8] [prompt=32] [n_ctx=8192] [ubatch=512]
// build: see docs/mem-audit.md ("graph copy census")

#include "llama.h"
#include "ggml.h"

#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

namespace {

struct census {
    bool on = false;
    std::map<std::string, std::pair<long, double>> ops;   // op -> (nodes, bytes)
    std::map<std::string, std::pair<long, double>> names; // copy op + node name -> (nodes, bytes)
    long graphs = 0;
};

bool cb(ggml_tensor * t, bool ask, void * ud) {
    auto * c = (census *) ud;
    if (ask && c->on) {
        const ggml_op op = t->op;
        const char * name = ggml_op_name(op);
        auto & e = c->ops[name];
        e.first++;
        // a view op moves nothing; count its nodes, not its bytes
        const bool view = op == GGML_OP_VIEW || op == GGML_OP_RESHAPE || op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE;
        // SET_ROWS returns its destination (the whole cache); what it moves is src[0]
        const double bytes = view ? 0.0 : (double) ggml_nbytes(op == GGML_OP_SET_ROWS ? t->src[0] : t);
        e.second += bytes;
        bool is_copy = false;
        for (const char * k : {"CPY", "CONT", "DUP", "GET_ROWS", "SET_ROWS", "CONCAT", "SET"}) {
            is_copy |= std::string(name) == k;
        }
        if (is_copy) {
            // per-layer names collapse: "k_cache_view-12" -> "k_cache_view-#"
            std::string n = t->name;
            for (auto & ch : n) {
                if (ch >= '0' && ch <= '9') {
                    ch = '#';
                }
            }
            auto & ne = c->names[std::string(name) + " " + n];
            ne.first++;
            ne.second += bytes;
        }
    }
    return false;
}

const char * copy_ops[] = { "CPY", "CONT", "DUP", "GET_ROWS", "SET_ROWS", "CONCAT", "SCATTER_ROWS", "SET" };

void report(const census & c, int rounds, const char * label) {
    double copy_bytes = 0;
    long copy_nodes = 0, nodes = 0;
    printf("== %s: per round (%d rounds)\n", label, rounds);
    for (const auto & [op, e] : c.ops) {
        nodes += e.first;
        bool is_copy = false;
        for (const char * k : copy_ops) {
            is_copy |= op == k;
        }
        if (is_copy) {
            copy_nodes += e.first;
            copy_bytes += e.second;
        }
        if (is_copy || op == "VIEW" || op == "PERMUTE" || op == "TRANSPOSE" || op == "RESHAPE") {
            printf("  %-12s nodes %8.1f  bytes %12.0f%s\n", op.c_str(), (double) e.first / rounds, e.second / rounds,
                   is_copy ? "  [copy]" : "  [view]");
        }
    }
    printf("  all nodes %.1f, copy nodes %.1f, copy bytes %.0f per round\n", (double) nodes / rounds,
           (double) copy_nodes / rounds, copy_bytes / rounds);
    for (const auto & [n, e] : c.names) {
        printf("    %-48s nodes %6.1f  bytes %10.0f\n", n.c_str(), (double) e.first / rounds, e.second / rounds);
    }
}

} // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s model.gguf [n_seq] [rounds] [prompt] [n_ctx] [ubatch]\n", argv[0]);
        return 1;
    }
    const int n_seq  = argc > 2 ? atoi(argv[2]) : 4;
    const int rounds = argc > 3 ? atoi(argv[3]) : 8;
    const int n_prm  = argc > 4 ? atoi(argv[4]) : 32;
    const int n_ctx  = argc > 5 ? atoi(argv[5]) : 8192;
    const int n_ub   = argc > 6 ? atoi(argv[6]) : 512;

    llama_backend_init();
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    llama_model_params mp = llama_model_default_params();
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        fprintf(stderr, "load failed\n");
        return 1;
    }
    census c;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx;
    cp.n_batch = n_ub;
    cp.n_ubatch = n_ub;
    cp.n_seq_max = n_seq;
    cp.n_threads = 4;
    cp.n_threads_batch = 4;
    cp.cb_eval = cb;
    cp.cb_eval_user_data = &c;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        fprintf(stderr, "context failed\n");
        return 1;
    }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    llama_batch batch = llama_batch_init(n_seq * n_prm, 0, n_seq);

    // prefill: one sequence per batch, the prompt as one ubatch
    c.on = true;
    for (int s = 0; s < n_seq; ++s) {
        batch.n_tokens = 0;
        for (int i = 0; i < n_prm; ++i) {
            const int k = batch.n_tokens++;
            batch.token[k] = 10 + (s * 31 + i * 7) % (n_vocab - 10);
            batch.pos[k] = i;
            batch.n_seq_id[k] = 1;
            batch.seq_id[k][0] = s;
            batch.logits[k] = i == n_prm - 1;
        }
        if (llama_decode(ctx, batch) != 0) {
            fprintf(stderr, "prefill decode failed\n");
            return 1;
        }
    }
    report(c, n_seq, "prefill ubatch");
    c.ops.clear();
    c.names.clear();

    // decode rounds: one token per sequence per round, all sequences in one batch
    for (int r = 0; r < rounds; ++r) {
        batch.n_tokens = 0;
        for (int s = 0; s < n_seq; ++s) {
            const int k = batch.n_tokens++;
            batch.token[k] = 10 + (s + r * 3) % (n_vocab - 10);
            batch.pos[k] = n_prm + r;
            batch.n_seq_id[k] = 1;
            batch.seq_id[k][0] = s;
            batch.logits[k] = 1;
        }
        if (llama_decode(ctx, batch) != 0) {
            fprintf(stderr, "decode failed\n");
            return 1;
        }
    }
    report(c, rounds, "decode round");

    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}

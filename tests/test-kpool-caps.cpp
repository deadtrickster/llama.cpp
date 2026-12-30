// The thread-local PLE scratch and k-pool spare state / cell scratch are bounded in bytes: with a zero cap
// the thread keeps none of them after the call/context ends.
//
//   test-kpool-caps <model.gguf>    (qwen4exp)

#include "llama.h"

#include <cstdio>
#include <cstdlib>

#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); return 1; } } while (0)

// observation functions of the fixed tree (internal, see qwen4exp.cpp and llama-memory-hybrid-idx.cpp)
size_t llama_qwen4exp_ple_scratch_bytes();
size_t llama_kpool_spare_bytes();
size_t llama_kpool_cell_state_bytes();

int main(int argc, char ** argv) {
    CHECK(argc == 2, "usage: %s <model.gguf>", argv[0]);

    setenv("LLAMA_PLE_SCRATCH_MAX_MIB",   "0", 0);
    setenv("LLAMA_KPOOL_SPARE_MAX_MIB",   "0", 0);
    setenv("LLAMA_GRAPH_WIDTH_CACHE",     "0", 0);

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    CHECK(model, "failed to load %s", argv[1]);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 256;
    cp.n_batch         = 64;
    cp.n_ubatch        = 64;
    cp.n_seq_max       = 1;
    cp.kv_unified      = true;
    cp.n_threads       = 4;
    cp.n_threads_batch = 4;
    llama_context * ctx = llama_init_from_model(model, cp);
    CHECK(ctx, "failed to create the context");

    llama_batch batch = llama_batch_init(64, 0, 1);
    for (int i = 0; i < 64; ++i) {
        batch.token   [i] = 3 + i;
        batch.pos     [i] = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id  [i][0] = 0;
        batch.logits  [i] = i + 1 == 64;
    }
    batch.n_tokens = 64;
    CHECK(llama_decode(ctx, batch) == 0, "decode failed");
    llama_batch_free(batch);

    const size_t scr = llama_qwen4exp_ple_scratch_bytes();
    const size_t cs  = llama_kpool_cell_state_bytes();
    int fails = 0;
    if (scr != 0) {
        fprintf(stderr, "FAIL: PLE scratch kept %zu B with LLAMA_PLE_SCRATCH_MAX_MIB=0\n", scr);
        fails++;
    }
    if (cs != 0) {
        fprintf(stderr, "FAIL: k-pool cell scratch kept %zu B with LLAMA_KPOOL_SPARE_MAX_MIB=0\n", cs);
        fails++;
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();

    const size_t sp = llama_kpool_spare_bytes();
    if (sp != 0) {
        fprintf(stderr, "FAIL: k-pool spare kept %zu B after the context with LLAMA_KPOOL_SPARE_MAX_MIB=0\n", sp);
        fails++;
    }

    if (fails != 0) {
        return 1;
    }

    printf("ok: thread scratch and k-pool spare released under zero caps\n");
    return 0;
}

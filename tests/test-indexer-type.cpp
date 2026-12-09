// The QSA indexer cache is the one the top-k selection itself reads, so it stays f16 whatever -ctk asks
// for; a q8_0 key cache would narrow the choice the selection makes. The attention cache follows -ctk.
//
//   test-indexer-type <model.gguf>    (needs a model with the QSA/indexer cache: qwen4exp)
//
// CPU only.

#include "llama.h"
#include "llama-kv-cache.h"
#include "llama-memory-hybrid-idx.h"

#include <cstdio>

#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); return 1; } } while (0)

int main(int argc, char ** argv) {
    CHECK(argc == 2, "usage: %s <model.gguf>", argv[0]);
    llama_backend_init();

    llama_model * model = llama_model_load_from_file(argv[1], llama_model_default_params());
    CHECK(model, "failed to load %s", argv[1]);

    for (ggml_type type_k : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
        llama_context_params cp = llama_context_default_params();
        cp.type_k     = type_k;
        cp.type_v     = type_k;
        cp.n_ctx      = 512;
        cp.n_batch    = 128;
        cp.n_seq_max  = 1;
        cp.n_threads  = 4;
        cp.n_threads_batch = 4;
        cp.no_perf    = true;

        llama_context * ctx = llama_init_from_model(model, cp);
        CHECK(ctx, "failed to create a context with type_k = %s", ggml_type_name(type_k));

        auto * mem = dynamic_cast<llama_memory_hybrid_idx *>(llama_get_memory(ctx));
        CHECK(mem != nullptr, "the model did not get a llama_memory_hybrid_idx");
        CHECK(mem->get_mem_idx() != nullptr, "no indexer cache");

        CHECK(mem->get_mem_idx()->type_k() == GGML_TYPE_F16,
              "the indexer cache is %s under -ctk %s, expected f16",
              ggml_type_name(mem->get_mem_idx()->type_k()), ggml_type_name(type_k));
        CHECK(mem->get_mem_attn()->type_k() == type_k,
              "the attention cache is %s under -ctk %s",
              ggml_type_name(mem->get_mem_attn()->type_k()), ggml_type_name(type_k));

        printf("ok: -ctk %-5s -> indexer %s, attention %s\n",
               ggml_type_name(type_k), ggml_type_name(mem->get_mem_idx()->type_k()),
               ggml_type_name(mem->get_mem_attn()->type_k()));

        llama_free(ctx);
    }

    llama_model_free(model);
    llama_backend_free();
    return 0;
}

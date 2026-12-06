// [pool] A pool resize that packs the live cells must regroup the k-pool, or the pooled-indexer input is
// built from cell indices that no longer exist.
//
// llama_kv_cache::n_ctx_resize packs live cells toward the front when the new size cuts the used extent
// (a shrink with holes below the high-water mark). llama_memory_hybrid_idx's k-pool layout caches, per
// sequence, the (position, cell) pairs its pools are made of, and it is rebuilt only when a sequence edit
// marks it stale - a resize marks nothing. The next decode then feeds those old cells to
// set_input_kpool, which writes them into the host vectors the indexer input is staged from: an old cell
// past the new size writes past the end of a std::vector<uint8_t> (heap corruption, the darwin@0 abort of
// 2026-12-06 02:11) and past the rows of the device K tensor (the illegal memory access of the same
// night). One bug, two symptoms.
//
// The shape here: two sequences on a 4096-cell pool, the low one removed (its cells become a hole), a
// shrink to 1024 that fits the survivor but not its old cell indices (2040), then one decode.
//
//   test-kpool-resize <model.gguf>    (needs a model with the QSA/indexer cache: qwen4exp)
//
// CPU only, so it can run next to a busy GPU.

#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); return 1; } } while (0)

static int32_t decode(llama_context * ctx, const std::vector<llama_token> & toks, llama_seq_id seq, llama_pos pos0) {
    llama_batch batch = llama_batch_init((int32_t) toks.size(), 0, 1);
    for (size_t i = 0; i < toks.size(); ++i) {
        batch.token   [i] = toks[i];
        batch.pos     [i] = pos0 + (llama_pos) i;
        batch.n_seq_id[i] = 1;
        batch.seq_id  [i][0] = seq;
        batch.logits  [i] = i + 1 == toks.size();
    }
    batch.n_tokens = (int32_t) toks.size();

    const int32_t ret = llama_decode(ctx, batch);
    llama_batch_free(batch);
    return ret;
}

int main(int argc, char ** argv) {
    CHECK(argc == 2, "usage: %s <model.gguf>", argv[0]);
    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    // KPOOL_TEST_NGL: run the same shape on a card, for compute-sanitizer
    const char * ngl_env = getenv("KPOOL_TEST_NGL");
    mp.n_gpu_layers = ngl_env != nullptr ? atoi(ngl_env) : 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    CHECK(model, "failed to load %s", argv[1]);
    const llama_vocab * vocab = llama_model_get_vocab(model);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 4096;
    cp.n_batch         = 256;
    cp.n_ubatch        = 256;
    cp.n_seq_max       = 2;
    cp.kv_unified      = true;
    cp.n_threads       = 4;
    cp.n_threads_batch = 4;
    cp.no_perf         = true;
    llama_context * ctx = llama_init_from_model(model, cp);
    CHECK(ctx, "failed to create the context");

    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    // seq 0: 2000 tokens, so its cells sit low; seq 1: 40 tokens, so its cells start at 2000
    std::vector<llama_token> a, b;
    for (int i = 0; i < 2000; ++i) a.push_back(3 + (i * 7) % (n_vocab - 3));
    for (int i = 0; i <   40; ++i) b.push_back(3 + (i * 11 + 5) % (n_vocab - 3));

    for (size_t off = 0; off < a.size(); off += cp.n_batch) {
        const size_t n = std::min<size_t>(cp.n_batch, a.size() - off);
        CHECK(decode(ctx, std::vector<llama_token>(a.begin() + off, a.begin() + off + n), 0, (llama_pos) off) == 0,
              "decode of seq 0 at %zu failed", off);
    }
    CHECK(decode(ctx, b, 1, 0) == 0, "decode of seq 1 failed");

    printf("before: n_ctx = %u, seq 1 holds 40 cells above seq 0's 2000\n", llama_n_ctx(ctx));

    // remove the low sequence: its cells become a hole, seq 1 keeps cells at 2000..2040
    CHECK(llama_memory_seq_rm(llama_get_memory(ctx), 0, -1, -1), "seq_rm of sequence 0");

    // the shrink fits the survivor (40 cells) but not the cells it currently sits in: 1024 < 2040, so the
    // live cells are packed toward the front and every index the k-pool layout holds goes stale
    CHECK(llama_set_n_ctx(ctx, 1024), "shrink to 1024 refused");
    printf("after:  n_ctx = %u (the live cells were packed down)\n", llama_n_ctx(ctx));

    // one decode on the survivor: the graph's indexer input is built from the layout
    CHECK(decode(ctx, { b.back() }, 1, 40) == 0, "decode after the compaction failed");

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    printf("ok: the k-pool survived a pack\n");
    return 0;
}

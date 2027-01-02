// The graph width cache under its cap: decode layouts that outnumber the kept graphs evict one per step. Once warm,
// an eviction rebuilds into the evicted key's graph result and scheduler, so no large allocation is made, and the
// logits are byte-identical to a context that keeps every layout.
//
//   test-graph-width-recycle <model.gguf>    (qwen4exp)

#include "llama.h"

#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__GLIBC__) && !defined(__SANITIZE_ADDRESS__)
#define TEST_COUNT_ALLOCS
extern "C" {
void * __libc_malloc(size_t);
void * __libc_calloc(size_t, size_t);
void * __libc_realloc(void *, size_t);
void * __libc_memalign(size_t, size_t);
}
// allocations of 64 KiB or more: graph results, scheduler arrays, allocator buffers
static std::atomic<long> n_big{ 0 };
static inline void count(size_t n) {
    if (n >= (64u << 10)) {
        n_big++;
    }
}
extern "C" void * malloc(size_t n) { count(n); return __libc_malloc(n); }
extern "C" void * calloc(size_t a, size_t b) { count(a * b); return __libc_calloc(a, b); }
extern "C" void * realloc(void * p, size_t n) { count(n); return __libc_realloc(p, n); }
extern "C" void * aligned_alloc(size_t al, size_t n) { count(n); return __libc_memalign(al, n); }
extern "C" void * memalign(size_t al, size_t n) { count(n); return __libc_memalign(al, n); }
extern "C" int posix_memalign(void ** p, size_t al, size_t n) {
    count(n);
    *p = __libc_memalign(al, n);
    return *p ? 0 : ENOMEM;
}
#endif

static long big_allocs() {
#ifdef TEST_COUNT_ALLOCS
    return n_big.load();
#else
    return 0;
#endif
}

#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); return 1; } } while (0)

struct seat {
    llama_seq_id id;
    llama_pos    pos;
    int          vocab_off;
};

// one step: `rows` rows of each seat in `which`, every row an output; the logits are appended to `out`
static int32_t decode_rows(llama_context * ctx, llama_batch & batch, std::vector<seat> & seats, const std::vector<int> & which,
                           int rows, int32_t n_vocab, std::vector<float> & out) {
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
    if (ret != 0) {
        return ret;
    }
    for (int s : which) {
        seats[s].pos += rows;
    }
    const float * lg = llama_get_logits(ctx);
    out.insert(out.end(), lg, lg + (size_t) n * n_vocab);
    return 0;
}

struct layout {
    std::vector<int> which;
    int              rows;
};

static const std::vector<layout> layouts = {
    { { 0, 1, 2 }, 2 }, { { 0, 2 }, 2 }, { { 0, 1 }, 3 }, { { 0, 1, 2 }, 1 }, { { 1 }, 3 }, { { 0 }, 1 },
};

// rounds over every layout; the large allocations of the rounds after the first two go to *n_warm
static int run(llama_model * model, const char * cap, std::vector<float> & out, long * n_warm) {
    setenv("LLAMA_GRAPH_WIDTH_CACHE_MAX", cap, 1);
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 2048;
    cp.n_batch         = 64;
    cp.n_ubatch        = 64;
    cp.n_seq_max       = 3;
    cp.kv_unified      = true;
    cp.n_threads       = 4;
    cp.n_threads_batch = 4;
    llama_context * ctx = llama_init_from_model(model, cp);
    CHECK(ctx, "failed to create the context");

    std::vector<seat> seats = { { 0, 0, 0 }, { 1, 0, 101 }, { 2, 0, 202 } };
    llama_batch       batch = llama_batch_init(64, 0, 1);
    size_t rows_per_round = 0;
    for (const auto & l : layouts) {
        rows_per_round += l.which.size() * (size_t) l.rows;
    }
    out.reserve(out.size() + rows_per_round * 6 * (size_t) n_vocab);
    long b0 = 0;
    for (int round = 0; round < 6; ++round) {
        if (round == 2) {
            b0 = big_allocs();
        }
        for (const auto & l : layouts) {
            CHECK(decode_rows(ctx, batch, seats, l.which, l.rows, n_vocab, out) == 0, "decode, round %d", round);
        }
    }
    *n_warm = big_allocs() - b0;
    llama_batch_free(batch);
    llama_free(ctx);
    return 0;
}

int main(int argc, char ** argv) {
    CHECK(argc == 2, "usage: %s <model.gguf>", argv[0]);
    setenv("LLAMA_GRAPH_WIDTH_CACHE", "16", 0);
    setenv("LLAMA_GRAPH_WIDTH_RECYCLE", "1", 0);
    setenv("LLAMA_GRAPH_WIDTH_KEY_SEQS", "1", 0);

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    CHECK(model, "failed to load %s", argv[1]);

    std::vector<float> ref, capped;
    long n_ref = 0, n_capped = 0;
    CHECK(run(model, "0", ref, &n_ref) == 0, "reference run");
    CHECK(run(model, "2", capped, &n_capped) == 0, "capped run");
    printf("large allocations in 4 warm rounds of %zu layouts: %ld with every layout kept, %ld with 2 kept\n",
           layouts.size(), n_ref, n_capped);
    CHECK(ref.size() == capped.size() && memcmp(ref.data(), capped.data(), ref.size() * sizeof(float)) == 0,
          "logits differ between the capped and the uncapped cache");
#ifdef TEST_COUNT_ALLOCS
    CHECK(n_capped == 0, "evictions under the cap allocated %ld large blocks after warm-up", n_capped);
#endif
    llama_model_free(model);
    llama_backend_free();
    printf("ok: evictions rebuild in place, logits identical\n");
    return 0;
}

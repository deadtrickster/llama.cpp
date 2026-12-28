// Warm decode steps of several sequences over a deep cache: the inputs, the graph and the outputs of a step that ran
// before are set without a large heap allocation (64 KiB or more). Prints the allocations per step and a checksum
// of every logit, so a build can be compared with another byte for byte.
//
//   test-decode-allocs <model.gguf>    (qwen4exp: hybrid memory with the QSA/indexer cache)

#include "llama.h"

#include <atomic>
#include <execinfo.h>
#include <cerrno>
#include <cinttypes>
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
static std::atomic<long> n_all{ 0 };
static std::atomic<long> n_big{ 0 };
static std::atomic<bool> trace_big{ false };  // TEST_ALLOC_TRACE=1: a backtrace per large allocation once warm
static thread_local bool in_trace = false;
static inline void count(size_t n) {
    n_all++;
    if (n >= (64u << 10)) {
        n_big++;
        if (trace_big && !in_trace) {
            in_trace = true;
            void * f[24];
            fprintf(stderr, "large allocation of %zu bytes:\n", n);
            backtrace_symbols_fd(f, backtrace(f, 24), 2);
            in_trace = false;
        }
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

#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); return 1; } } while (0)

struct seat {
    llama_seq_id id;
    llama_pos    pos;
    int          vocab_off;
};

static uint64_t fnv(uint64_t h, const void * p, size_t n) {
    const auto * b = (const uint8_t *) p;
    for (size_t i = 0; i < n; ++i) {
        h = (h ^ b[i]) * 1099511628211ull;
    }
    return h;
}

int main(int argc, char ** argv) {
    CHECK(argc == 2, "usage: %s <model.gguf>", argv[0]);
    setenv("LLAMA_GRAPH_WIDTH_CACHE", "16", 0);

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    CHECK(model, "failed to load %s", argv[1]);
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 65536;
    cp.n_batch         = 2048;
    cp.n_ubatch        = 512;
    cp.n_seq_max       = 3;
    cp.kv_unified      = true;
    cp.n_threads       = 8;
    cp.n_threads_batch = 8;
    llama_context * ctx = llama_init_from_model(model, cp);
    CHECK(ctx, "failed to create the context");

    std::vector<seat> seats = { { 0, 0, 0 }, { 1, 0, 101 }, { 2, 0, 202 } };
    llama_batch       batch = llama_batch_init(2048, 0, 1);

    // a shared prefix in seat 0, copied to the others, then each its own tail: pools are shared and deduplicated
    for (int off = 0; off < 12288; off += 2048) {
        for (int i = 0; i < 2048; ++i) {
            batch.token[i]     = 3 + (off + i) % (n_vocab - 3);
            batch.pos[i]       = off + i;
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i]    = false;
        }
        batch.n_tokens = 2048;
        CHECK(llama_decode(ctx, batch) == 0, "prefix");
    }
    for (auto & s : seats) {
        if (s.id != 0) {
            llama_memory_seq_cp(llama_get_memory(ctx), 0, s.id, -1, -1);
        }
        s.pos = 12288;
    }
    for (auto & s : seats) {
        for (int i = 0; i < 1000 + 300 * s.id; ++i) {
            batch.token[i]     = 3 + (s.vocab_off + s.pos + i) % (n_vocab - 3);
            batch.pos[i]       = s.pos + i;
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = s.id;
            batch.logits[i]    = false;
        }
        batch.n_tokens = 1000 + 300 * s.id;
        CHECK(llama_decode(ctx, batch) == 0, "tail of seat %d", s.id);
        s.pos += batch.n_tokens;
    }

    // a sequence's state size and bytes, as the server asks for them before a suspend or a write: the per-cell
    // metadata walk must not allocate per cell
    uint64_t hs = 1469598103934665603ull;
    long     n_state = 0;
    {
        const size_t n0 = llama_state_seq_get_size(ctx, 0);
        std::vector<uint8_t> blob(n0);
#ifdef TEST_COUNT_ALLOCS
        const long s0 = n_all.load();
#endif
        const size_t n1 = llama_state_seq_get_size(ctx, 0);
#ifdef TEST_COUNT_ALLOCS
        n_state = n_all.load() - s0;
#endif
        CHECK(n1 == n0 && llama_state_seq_get_data(ctx, blob.data(), blob.size(), 0) == n0, "state of seq 0");
        hs = fnv(hs, blob.data(), blob.size());
        printf("state of a %d-cell sequence: %zu bytes, %ld allocations to size it; state checksum %016" PRIx64 "\n",
               seats[0].pos, n0, n_state, hs);
    }
    // the allocation counts are judged at the end, so a build can be compared on every check
    bool counts_ok = true;
#ifdef TEST_COUNT_ALLOCS
    if (n_state >= 1000) {
        fprintf(stderr, "FAIL sizing the state of %d cells made %ld allocations\n", seats[0].pos, n_state);
        counts_ok = false;
    }
#endif

    // verify-shaped steps: 4 rows of every seat, all outputs, through the batch the server uses
    llama_batch_ext * bx = llama_batch_ext_init(ctx);
    CHECK(bx, "llama_batch_ext_init");
    uint64_t h = 1469598103934665603ull;
    long a0 = 0, b0 = 0;
    const int n_steps = 24, n_warm = 4;
    for (int step = 0; step < n_steps; ++step) {
        if (step == n_warm) {
#ifdef TEST_COUNT_ALLOCS
            a0 = n_all.load();
            b0 = n_big.load();
            trace_big = getenv("TEST_ALLOC_TRACE") != nullptr;
#endif
        }
        llama_batch_ext_clear(bx);
        int n = 0;
        for (auto & s : seats) {
            for (int r = 0; r < 4; ++r) {
                const int32_t   idx = llama_batch_ext_add_token(bx, s.id, 3 + (s.vocab_off + s.pos + r) % (n_vocab - 3));
                const llama_pos p   = s.pos + r;
                CHECK(idx >= 0 && llama_batch_ext_set_pos(bx, idx, &p) && llama_batch_ext_set_output_logits(bx, idx, true),
                      "batch entry");
                n++;
            }
        }
        CHECK(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, bx) == 0, "step %d", step);
        for (auto & s : seats) {
            s.pos += 4;
        }
        h = fnv(h, llama_get_logits(ctx), (size_t) n * n_vocab * sizeof(float));
    }
    long n_a = 0, n_b = 0;
#ifdef TEST_COUNT_ALLOCS
    n_a = n_all.load() - a0;
    n_b = n_big.load() - b0;
    trace_big = false;
#endif
    const int n_meas = n_steps - n_warm;
    printf("warm decode steps: %.1f allocations per step, %ld large in %d steps; logits checksum %016" PRIx64 "\n",
           (double) n_a / n_meas, n_b, n_meas, h);
    // a restore of that state into another id, twice: the second reads its cells without a new batch allocator
    long n_restore = 0;
    {
        std::vector<uint8_t> blob(llama_state_seq_get_size(ctx, 0));
        CHECK(llama_state_seq_get_data(ctx, blob.data(), blob.size(), 0) == blob.size(), "state of seq 0");
        for (int k = 0; k < 2; ++k) {
            llama_memory_seq_rm(llama_get_memory(ctx), 2, -1, -1);
#ifdef TEST_COUNT_ALLOCS
            const long r0 = n_all.load();
#endif
            CHECK(llama_state_seq_set_data(ctx, blob.data(), blob.size(), 2) == blob.size(), "restore %d", k);
#ifdef TEST_COUNT_ALLOCS
            n_restore = n_all.load() - r0;
#endif
        }
        std::vector<uint8_t> back(llama_state_seq_get_size(ctx, 2));
        CHECK(llama_state_seq_get_data(ctx, back.data(), back.size(), 2) == blob.size(), "state of seq 2");
        printf("restored state checksum %016" PRIx64 "\n", fnv(1469598103934665603ull, back.data(), back.size()));
        printf("restore of a %zu-byte state: %ld allocations the second time\n", blob.size(), n_restore);
    }

    llama_batch_ext_free(bx);
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
#ifdef TEST_COUNT_ALLOCS
    CHECK(n_b == 0, "%ld large allocations in %d warm decode steps", n_b, n_meas);
    CHECK(n_restore < 1000, "the second restore made %ld allocations", n_restore);
#endif
    CHECK(counts_ok, "allocation counts");
    printf("ok\n");
    return 0;
}

// LD_PRELOAD shim: counts heap allocations process-wide for the zero-allocation gate. The server reads the
// counters through llama_alloc_counts() into its rt-trace step records ("ma" calls, "mb" bytes).
// LLAMA_ALLOC_BIG_LOG=<file>: one backtrace per allocation of LLAMA_ALLOC_BIG_MIB (default 256) or more, with the
// server's context line (llama_alloc_set_ctx).
// LLAMA_ALLOC_SAMPLE_LOG=<file>: one backtrace per LLAMA_ALLOC_SAMPLE_EVERY (default 997) allocations of any size, for
// attributing the steady-state calls by site. Nothing else is traced.
// Build: gcc -O2 -shared -fPIC -o libllama-alloc-count.so alloc-count.c
#define _GNU_SOURCE
#include <errno.h>
#include <execinfo.h>
#include <fcntl.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

extern void * __libc_malloc(size_t);
extern void * __libc_calloc(size_t, size_t);
extern void * __libc_realloc(void *, size_t);
extern void * __libc_memalign(size_t, size_t);

static _Atomic uint64_t g_n;
static _Atomic uint64_t g_b;

static size_t g_big_min;   // 0 = big-allocation log off
static int    g_big_fd = -1;
static void (*_Atomic g_ctx_fn)(char *, size_t);
static __thread int g_in_big;
static int      g_smp_fd = -1;
static uint64_t g_smp_every;

void llama_alloc_set_ctx(void (*fn)(char *, size_t)) {
    g_ctx_fn = fn;
}

__attribute__((constructor)) static void big_init(void) {
    const char * path = getenv("LLAMA_ALLOC_BIG_LOG");
    if (path == NULL || *path == '\0') {
        return;
    }
    const char * mib = getenv("LLAMA_ALLOC_BIG_MIB");
    g_big_fd = open(path, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
    if (g_big_fd < 0) {
        return;
    }
    // backtrace() loads libgcc on its first call, which allocates: do that here, not inside malloc
    void * fr[2];
    backtrace(fr, 2);
    g_big_min = (size_t) (mib != NULL && *mib != '\0' ? atoll(mib) : 256) << 20;
}

__attribute__((constructor)) static void smp_init(void) {
    const char * path = getenv("LLAMA_ALLOC_SAMPLE_LOG");
    if (path == NULL || *path == '\0') {
        return;
    }
    const char * ev = getenv("LLAMA_ALLOC_SAMPLE_EVERY");
    void * fr[2];
    backtrace(fr, 2);
    g_smp_every = ev != NULL && atoll(ev) > 0 ? (uint64_t) atoll(ev) : 997;
    g_smp_fd = open(path, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
}

static void smp_log(size_t sz) {
    if (g_in_big) {
        return;
    }
    g_in_big = 1;
    char line[128];
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    const int n = snprintf(line, sizeof(line), "SAMPLE tid %ld size %zu ms %lld\n", (long) gettid(), sz,
                           (long long) ts.tv_sec * 1000 + ts.tv_nsec / 1000000);
    if (n > 0 && write(g_smp_fd, line, (size_t) n) == n) {
        void * fr[24];
        const int nf = backtrace(fr, 24);
        backtrace_symbols_fd(fr, nf, g_smp_fd);
    }
    g_in_big = 0;
}

static void big_log(size_t sz) {
    if (g_in_big) {
        return;
    }
    g_in_big = 1;
    char   line[512];
    char   ctx[256] = "";
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    void (*fn)(char *, size_t) = g_ctx_fn;
    if (fn != NULL) {
        fn(ctx, sizeof(ctx));
    }
    const int n = snprintf(line, sizeof(line), "BIG %lld.%03ld tid %ld size %zu MiB %s\n", (long long) ts.tv_sec,
                           ts.tv_nsec / 1000000, (long) gettid(), sz >> 20, ctx);
    if (n > 0 && write(g_big_fd, line, (size_t) n) < 0) {
        g_in_big = 0;
        return;
    }
    void * fr[48];
    const int nf = backtrace(fr, 48);
    backtrace_symbols_fd(fr, nf, g_big_fd);
    g_in_big = 0;
}

static inline void count(size_t sz) {
    const uint64_t i = atomic_fetch_add_explicit(&g_n, 1, memory_order_relaxed);
    if (g_smp_fd >= 0 && i % g_smp_every == 0) {
        smp_log(sz);
    }
    atomic_fetch_add_explicit(&g_b, sz, memory_order_relaxed);
    if (g_big_min != 0 && sz >= g_big_min) {
        big_log(sz);
    }
}

void llama_alloc_counts(uint64_t * n, uint64_t * b) {
    *n = atomic_load_explicit(&g_n, memory_order_relaxed);
    *b = atomic_load_explicit(&g_b, memory_order_relaxed);
}

void * malloc(size_t sz) { count(sz); return __libc_malloc(sz); }
void * calloc(size_t n, size_t sz) { count(n * sz); return __libc_calloc(n, sz); }
void * realloc(void * p, size_t sz) { count(sz); return __libc_realloc(p, sz); }
void * memalign(size_t al, size_t sz) { count(sz); return __libc_memalign(al, sz); }
void * aligned_alloc(size_t al, size_t sz) { count(sz); return __libc_memalign(al, sz); }

int posix_memalign(void ** out, size_t al, size_t sz) {
    if (al < sizeof(void *) || (al & (al - 1)) != 0) {
        return EINVAL;
    }
    count(sz);
    void * p = __libc_memalign(al, sz);
    if (p == NULL && sz != 0) {
        return ENOMEM;
    }
    *out = p;
    return 0;
}

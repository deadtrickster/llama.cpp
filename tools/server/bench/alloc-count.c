// LD_PRELOAD shim: counts heap allocations process-wide for the zero-allocation gate. The server reads the
// counters through llama_alloc_counts() into its rt-trace step records ("ma" calls, "mb" bytes).
// Build: gcc -O2 -shared -fPIC -o libllama-alloc-count.so alloc-count.c
#define _GNU_SOURCE
#include <errno.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

extern void * __libc_malloc(size_t);
extern void * __libc_calloc(size_t, size_t);
extern void * __libc_realloc(void *, size_t);
extern void * __libc_memalign(size_t, size_t);

static _Atomic uint64_t g_n;
static _Atomic uint64_t g_b;

static inline void count(size_t sz) {
    atomic_fetch_add_explicit(&g_n, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_b, sz, memory_order_relaxed);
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

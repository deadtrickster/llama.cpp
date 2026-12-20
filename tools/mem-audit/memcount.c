// Counting allocator for LD_PRELOAD: counts heap and mmap calls, optionally samples call stacks.
// MEMCOUNT_OUT=<file>   counters rewritten every 20 ms (one line, key=value)
// MEMCOUNT_CTL=<file>   "1" arms stack capture; on 1 -> 0 the stacks go to <OUT>.stacks.<n> with /proc/self/maps
// MEMCOUNT_BT_EVERY=<n> capture every n-th allocation while armed (default 1)
#define _GNU_SOURCE
#include <dlfcn.h>
#include <execinfo.h>
#include <fcntl.h>
#include <malloc.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

extern void * __libc_malloc(size_t);
extern void * __libc_calloc(size_t, size_t);
extern void * __libc_realloc(void *, size_t);
extern void   __libc_free(void *);
extern void * __libc_memalign(size_t, size_t);

static _Atomic uint64_t n_alloc, n_free, n_realloc, b_alloc, n_mmap, n_munmap, b_mmap, b_munmap, live_bytes;
static _Atomic int armed;
static int bt_every = 1;
static int bt_cpy; // MEMCOUNT_BT_KIND=cpy samples memcpy/memmove stacks instead of allocations

static _Atomic uint64_t bt_tick;
static __thread int in_hook;

#define DEPTH 20
#define NSLOT 65536
struct slot { uint64_t hash; uint64_t count; uint64_t bytes; void * pc[DEPTH]; int n; };
static struct slot * table;
static pthread_mutex_t table_mtx = PTHREAD_MUTEX_INITIALIZER;
static _Atomic uint64_t dropped;

static void sample_any(size_t sz);
static void sample(size_t sz) { if (!bt_cpy) sample_any(sz); }
static void sample_any(size_t sz) {
    if (!atomic_load_explicit(&armed, memory_order_relaxed) || in_hook || !table) return;
    if (bt_every > 1 && (atomic_fetch_add(&bt_tick, 1) % (uint64_t) bt_every) != 0) return;
    in_hook = 1;
    void * pc[DEPTH + 2];
    int n = backtrace(pc, DEPTH + 2);
    // drop sample() and the hook frame
    void ** p = pc + 2; n = n > 2 ? n - 2 : 0;
    uint64_t h = 1469598103934665603ull;
    for (int i = 0; i < n; i++) { h ^= (uint64_t) p[i]; h *= 1099511628211ull; }
    pthread_mutex_lock(&table_mtx);
    uint64_t i = h % NSLOT, probes = 0;
    while (table[i].count && table[i].hash != h && probes < NSLOT) { i = (i + 1) % NSLOT; probes++; }
    if (probes >= NSLOT) { dropped++; }
    else {
        if (!table[i].count) { table[i].hash = h; table[i].n = n; memcpy(table[i].pc, p, n * sizeof(void *)); }
        table[i].count++; table[i].bytes += sz;
    }
    pthread_mutex_unlock(&table_mtx);
    in_hook = 0;
}

static inline void on_alloc(void * r, size_t sz) {
    if (!r || in_hook) return;
    atomic_fetch_add_explicit(&n_alloc, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&b_alloc, sz, memory_order_relaxed);
    atomic_fetch_add_explicit(&live_bytes, malloc_usable_size(r), memory_order_relaxed);
}

void * malloc(size_t sz) { void * r = __libc_malloc(sz); on_alloc(r, sz); sample(sz); return r; }
void * calloc(size_t a, size_t b) { void * r = __libc_calloc(a, b); on_alloc(r, a * b); sample(a * b); return r; }
void * memalign(size_t al, size_t sz) { void * r = __libc_memalign(al, sz); on_alloc(r, sz); sample(sz); return r; }
void * aligned_alloc(size_t al, size_t sz) { return memalign(al, sz); }
void * valloc(size_t sz) { return memalign(4096, sz); }
void * pvalloc(size_t sz) { return memalign(4096, (sz + 4095) & ~(size_t) 4095); }
int posix_memalign(void ** out, size_t al, size_t sz) {
    void * r = __libc_memalign(al, sz);
    if (!r) return 12;
    on_alloc(r, sz); sample(sz); *out = r; return 0;
}
void free(void * p) {
    if (!p) return;
    if (in_hook) { __libc_free(p); return; }
    atomic_fetch_add_explicit(&n_free, 1, memory_order_relaxed);
    atomic_fetch_sub_explicit(&live_bytes, malloc_usable_size(p), memory_order_relaxed);
    __libc_free(p);
}
void * realloc(void * p, size_t sz) {
    size_t old = p ? malloc_usable_size(p) : 0;
    void * r = __libc_realloc(p, sz);
    if (r || sz == 0) {
        atomic_fetch_add_explicit(&n_realloc, 1, memory_order_relaxed);
        atomic_fetch_sub_explicit(&live_bytes, old, memory_order_relaxed);
        if (r) atomic_fetch_add_explicit(&live_bytes, malloc_usable_size(r), memory_order_relaxed);
        if (r) { atomic_fetch_add_explicit(&b_alloc, sz, memory_order_relaxed); sample(sz); }
    }
    return r;
}

// memcpy/memmove through the PLT: only calls from other objects, not glibc-internal or inlined ones
typedef void * (*cpy_fn)(void *, const void *, size_t);
static cpy_fn real_memcpy, real_memmove;
static _Atomic uint64_t n_cpy[5], b_cpy[5];
static inline void on_cpy(size_t n) {
    if (in_hook) return;
    int k = n < 256 ? 0 : n < 4096 ? 1 : n < 65536 ? 2 : n < (1u << 20) ? 3 : 4;
    atomic_fetch_add_explicit(&n_cpy[k], 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&b_cpy[k], n, memory_order_relaxed);
    if (bt_cpy) sample_any(n);
}
static void * slow_cpy(void * d, const void * s, size_t n) {
    unsigned char * dd = d; const unsigned char * ss = s;
    if (dd < ss) for (size_t i = 0; i < n; i++) dd[i] = ss[i];
    else for (size_t i = n; i > 0; i--) dd[i - 1] = ss[i - 1];
    return d;
}
void * memcpy(void * d, const void * s, size_t n) { on_cpy(n); return (real_memcpy ? real_memcpy : slow_cpy)(d, s, n); }
void * memmove(void * d, const void * s, size_t n) { on_cpy(n); return (real_memmove ? real_memmove : slow_cpy)(d, s, n); }

typedef void * (*mmap_fn)(void *, size_t, int, int, int, off_t);
typedef int (*munmap_fn)(void *, size_t);
static mmap_fn real_mmap;
static munmap_fn real_munmap;
void * mmap(void * a, size_t len, int prot, int flags, int fd, off_t off) {
    if (!real_mmap) real_mmap = (mmap_fn) dlsym(RTLD_NEXT, "mmap");
    void * r = real_mmap(a, len, prot, flags, fd, off);
    if (r != MAP_FAILED) { n_mmap++; b_mmap += len; }
    return r;
}
void * mmap64(void * a, size_t len, int prot, int flags, int fd, off_t off) { return mmap(a, len, prot, flags, fd, off); }
int munmap(void * a, size_t len) {
    if (!real_munmap) real_munmap = (munmap_fn) dlsym(RTLD_NEXT, "munmap");
    int r = real_munmap(a, len);
    if (r == 0) { n_munmap++; b_munmap += len; }
    return r;
}

static const char * out_path;
static const char * ctl_path;
static int dump_seq;

static void dump_stacks(void) {
    char path[4096];
    snprintf(path, sizeof path, "%s.stacks.%d", out_path, dump_seq++);
    in_hook = 1;
    FILE * f = fopen(path, "w");
    if (f) {
        pthread_mutex_lock(&table_mtx);
        fprintf(f, "# dropped %llu\n", (unsigned long long) dropped);
        for (int i = 0; i < NSLOT; i++) {
            if (!table[i].count) continue;
            fprintf(f, "S %llu %llu", (unsigned long long) table[i].count, (unsigned long long) table[i].bytes);
            for (int k = 0; k < table[i].n; k++) fprintf(f, " %p", table[i].pc[k]);
            fputc('\n', f);
        }
        memset(table, 0, sizeof(struct slot) * NSLOT);
        dropped = 0;
        pthread_mutex_unlock(&table_mtx);
        FILE * m = fopen("/proc/self/maps", "r");
        char line[1024];
        while (m && fgets(line, sizeof line, m)) fprintf(f, "M %s", line);
        if (m) fclose(m);
        fclose(f);
    }
    in_hook = 0;
}

static void * poller(void * arg) {
    (void) arg;
    in_hook = 1;
    char tmp[4096];
    snprintf(tmp, sizeof tmp, "%s.tmp", out_path);
    for (;;) {
        FILE * f = fopen(tmp, "w");
        if (f) {
            fprintf(f, "cpy_n=%llu,%llu,%llu,%llu,%llu cpy_b=%llu,%llu,%llu,%llu,%llu ",
                (unsigned long long) n_cpy[0], (unsigned long long) n_cpy[1], (unsigned long long) n_cpy[2], (unsigned long long) n_cpy[3], (unsigned long long) n_cpy[4],
                (unsigned long long) b_cpy[0], (unsigned long long) b_cpy[1], (unsigned long long) b_cpy[2], (unsigned long long) b_cpy[3], (unsigned long long) b_cpy[4]);
            fprintf(f, "alloc=%llu free=%llu realloc=%llu alloc_bytes=%llu live_bytes=%llu mmap=%llu munmap=%llu mmap_bytes=%llu munmap_bytes=%llu\n",
                (unsigned long long) n_alloc, (unsigned long long) n_free, (unsigned long long) n_realloc,
                (unsigned long long) b_alloc, (unsigned long long) live_bytes, (unsigned long long) n_mmap,
                (unsigned long long) n_munmap, (unsigned long long) b_mmap, (unsigned long long) b_munmap);
            fclose(f);
            rename(tmp, out_path);
        }
        if (ctl_path) {
            int a = 0;
            int fd = open(ctl_path, O_RDONLY);
            if (fd >= 0) { char c = 0; if (read(fd, &c, 1) == 1 && c == '1') a = 1; close(fd); }
            if (!a && armed) { armed = 0; dump_stacks(); }
            else if (a && !armed) { armed = 1; }
        }
        usleep(20000);
    }
    return NULL;
}

__attribute__((constructor)) static void init(void) {
    real_memcpy  = (cpy_fn) dlsym(RTLD_NEXT, "memcpy");
    real_memmove = (cpy_fn) dlsym(RTLD_NEXT, "memmove");
    out_path = getenv("MEMCOUNT_OUT");
    ctl_path = getenv("MEMCOUNT_CTL");
    const char * e = getenv("MEMCOUNT_BT_EVERY");
    if (e && atoi(e) > 0) bt_every = atoi(e);
    const char * k = getenv("MEMCOUNT_BT_KIND");
    bt_cpy = k && strcmp(k, "cpy") == 0;
    if (!out_path) return;
    in_hook = 1;
    void * warm[4];
    backtrace(warm, 4); // loads libgcc_s before any hook needs it
    if (ctl_path) table = __libc_calloc(NSLOT, sizeof(struct slot));
    in_hook = 0;
    pthread_t t;
    pthread_create(&t, NULL, poller, NULL);
    pthread_detach(t);
}

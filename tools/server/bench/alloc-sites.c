// LD_PRELOAD site tracer for the zero-allocation work: who allocates, how often, how big, per call stack.
// Counts every heap allocation (and exports llama_alloc_counts / llama_alloc_set_ctx like alloc-count.c), samples
// one in AS_SAMPLE small ones with a backtrace, and backtraces every allocation or free of AS_BIG bytes or more,
// every mmap/munmap/mremap/madvise and every KFD memory ioctl. AS_OUT=<prefix>: a table per AS_DUMP_S seconds
// and on SIGUSR2 to <prefix>.<n>, and one line per large event to <prefix>.ev (time, tid, kind, size, site).
// Build: gcc -O2 -shared -fPIC -o libllama-alloc-sites.so alloc-sites.c -lpthread
#define _GNU_SOURCE
#include <errno.h>
#include <execinfo.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

extern void * __libc_malloc(size_t);
extern void   __libc_free(void *);
extern void * __libc_calloc(size_t, size_t);
extern void * __libc_realloc(void *, size_t);
extern void * __libc_memalign(size_t, size_t);

enum { K_SMALL, K_BIG, K_FREE_BIG, K_MMAP, K_MUNMAP, K_MREMAP, K_MADVISE, K_KFD_ALLOC, K_KFD_FREE, K_KFD_OTHER, K_N };
static const char * k_name[K_N] = { "malloc_small", "malloc_big", "free_big", "mmap",     "munmap",
                                    "mremap",       "madvise",    "kfd_alloc", "kfd_free", "kfd_other" };

#define NF   48
#define SKIP 2
#define NCLS 41
// a long run of the small model makes over 65k distinct stacks: a smaller table drops calls (dropped in TOTAL)
#define CAP  (1u << 18)

typedef struct {
    uint64_t h;
    uint32_t kind, nf;
    void *   f[NF];
    uint64_t n, bytes, nsamp;
    uint64_t cls[NCLS];
    uint32_t aux_or;  // madvise advice bits seen, KFD alloc flags seen
} site_t;

static site_t *          g_sites;
static atomic_flag       g_lock = ATOMIC_FLAG_INIT;
static _Atomic uint64_t  g_n, g_b, g_cls_n[NCLS], g_cls_b[NCLS], g_kn[K_N], g_kb[K_N], g_dropped;
static size_t            g_big = 64 << 10;
static uint32_t          g_sample = 1024;
static int               g_ev_fd = -1;
static int               g_on;
static const char *      g_out;
static __thread int      t_in;
static __thread uint64_t t_rng;
static void (*_Atomic g_ctx_fn)(char *, size_t);

void llama_alloc_set_ctx(void (*fn)(char *, size_t)) { g_ctx_fn = fn; }

void llama_alloc_counts(uint64_t * n, uint64_t * b) {
    *n = atomic_load_explicit(&g_n, memory_order_relaxed);
    *b = atomic_load_explicit(&g_b, memory_order_relaxed);
}

static inline int cls_of(size_t sz) { return sz == 0 ? 0 : (int) (64 - __builtin_clzll((unsigned long long) sz)); }

static uint64_t hmix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

// one backtrace into the site table, weight w calls of sz bytes
__attribute__((noinline)) static void record(int kind, size_t sz, uint64_t w, uint32_t aux) {
    if (t_in || !g_on) {
        return;
    }
    t_in = 1;
    void * f[NF + SKIP];
    int    n = backtrace(f, NF + SKIP);
    n        = n > SKIP ? n - SKIP : 0;
    uint64_t h = 1469598103934665603ULL ^ (uint64_t) kind;
    for (int i = 0; i < n; i++) {
        h = hmix(h ^ (uint64_t) f[i + SKIP]);
    }
    h |= 1;
    uint32_t slot = UINT32_MAX;
    while (atomic_flag_test_and_set_explicit(&g_lock, memory_order_acquire)) {
    }
    for (uint32_t i = (uint32_t) h & (CAP - 1), probes = 0; probes < 64; i = (i + 1) & (CAP - 1), probes++) {
        if (g_sites[i].h == h) {
            slot = i;
            break;
        }
        if (g_sites[i].h == 0) {
            g_sites[i].h    = h;
            g_sites[i].kind = (uint32_t) kind;
            g_sites[i].nf   = (uint32_t) n;
            memcpy(g_sites[i].f, f + SKIP, (size_t) n * sizeof(void *));
            slot = i;
            break;
        }
    }
    if (slot != UINT32_MAX) {
        site_t * s = &g_sites[slot];
        s->n += w;
        s->bytes += w * sz;
        s->nsamp++;
        s->cls[cls_of(sz)] += w;
        s->aux_or |= aux;
    }
    atomic_flag_clear_explicit(&g_lock, memory_order_release);
    if (slot == UINT32_MAX) {
        atomic_fetch_add_explicit(&g_dropped, 1, memory_order_relaxed);
    }
    if (kind != K_SMALL && g_ev_fd >= 0) {
        char line[384];
        char ctx[200] = "";
        void (*fn)(char *, size_t) = g_ctx_fn;
        if (fn != NULL && kind != K_FREE_BIG) {
            fn(ctx, sizeof(ctx));
        }
        int k = snprintf(line, sizeof(line), "%.3f %ld %s %zu %016llx %x %s\n", now_s(), (long) syscall(SYS_gettid),
                         k_name[kind], sz, (unsigned long long) h, aux, ctx);
        if (k > 0) {
            ssize_t r = write(g_ev_fd, line, (size_t) k);
            (void) r;
        }
    }
    t_in = 0;
}

static inline void count_kind(int kind, size_t sz) {
    atomic_fetch_add_explicit(&g_kn[kind], 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_kb[kind], sz, memory_order_relaxed);
}

static inline void on_alloc(size_t sz) {
    atomic_fetch_add_explicit(&g_n, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_b, sz, memory_order_relaxed);
    int c = cls_of(sz);
    atomic_fetch_add_explicit(&g_cls_n[c], 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_cls_b[c], sz, memory_order_relaxed);
    if (!g_on || t_in) {
        return;
    }
    if (sz >= g_big) {
        count_kind(K_BIG, sz);
        record(K_BIG, sz, 1, 0);
        return;
    }
    count_kind(K_SMALL, sz);
    // xorshift per thread: a random one-in-N sample, so periodic call patterns do not alias
    uint64_t x = t_rng ? t_rng : (uint64_t) (uintptr_t) &t_rng * 0x9E3779B97F4A7C15ULL;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    t_rng = x;
    if (x % g_sample == 0) {
        record(K_SMALL, sz, g_sample, 0);
    }
}

// glibc chunk header: size in the word before the pointer, low 3 bits flags
static inline size_t chunk_size(void * p) { return ((size_t *) p)[-1] & ~(size_t) 7; }

void * malloc(size_t sz) {
    on_alloc(sz);
    return __libc_malloc(sz);
}
void * calloc(size_t n, size_t sz) {
    on_alloc(n * sz);
    return __libc_calloc(n, sz);
}
void * realloc(void * p, size_t sz) {
    on_alloc(sz);
    return __libc_realloc(p, sz);
}
void * memalign(size_t al, size_t sz) {
    on_alloc(sz);
    return __libc_memalign(al, sz);
}
void * aligned_alloc(size_t al, size_t sz) {
    on_alloc(sz);
    return __libc_memalign(al, sz);
}
int posix_memalign(void ** out, size_t al, size_t sz) {
    if (al < sizeof(void *) || (al & (al - 1)) != 0) {
        return EINVAL;
    }
    on_alloc(sz);
    void * p = __libc_memalign(al, sz);
    if (p == NULL && sz != 0) {
        return ENOMEM;
    }
    *out = p;
    return 0;
}
void free(void * p) {
    if (p != NULL && g_on && !t_in) {
        size_t cs = chunk_size(p);
        if (cs >= g_big) {
            count_kind(K_FREE_BIG, cs);
            record(K_FREE_BIG, cs, 1, 0);
        }
    }
    __libc_free(p);
}

void * mmap(void * a, size_t len, int prot, int fl, int fd, off_t off) {
    void * p = (void *) syscall(SYS_mmap, a, len, prot, fl, fd, off);
    if (g_on) {
        count_kind(K_MMAP, len);
        record(K_MMAP, len, 1, (uint32_t) (fd >= 0 ? 0x80000000u : 0) | (uint32_t) fl);
    }
    return p;
}
void * mmap64(void * a, size_t len, int prot, int fl, int fd, off_t off) __attribute__((alias("mmap")));

int munmap(void * a, size_t len) {
    if (g_on) {
        count_kind(K_MUNMAP, len);
        record(K_MUNMAP, len, 1, 0);
    }
    return (int) syscall(SYS_munmap, a, len);
}

void * mremap(void * a, size_t olen, size_t nlen, int fl, ...) {
    void * na = NULL;
    if (fl & MREMAP_FIXED) {
        va_list ap;
        va_start(ap, fl);
        na = va_arg(ap, void *);
        va_end(ap);
    }
    void * p = (void *) syscall(SYS_mremap, a, olen, nlen, fl, na);
    if (g_on) {
        count_kind(K_MREMAP, nlen);
        record(K_MREMAP, nlen, 1, 0);
    }
    return p;
}

int madvise(void * a, size_t len, int adv) {
    if (g_on) {
        count_kind(K_MADVISE, len);
        record(K_MADVISE, len, 1, 1u << (adv & 31));
    }
    return (int) syscall(SYS_madvise, a, len, adv);
}

// KFD: _IOC type 'K'; 0x16 alloc (va, size, handle, mmap_offset, gpu_id, flags), 0x17 free
struct kfd_alloc_args {
    uint64_t va_addr, size, handle, mmap_offset;
    uint32_t gpu_id, flags;
};

int ioctl(int fd, unsigned long req, ...) {
    va_list ap;
    va_start(ap, req);
    void * arg = va_arg(ap, void *);
    va_end(ap);
    long r = syscall(SYS_ioctl, fd, req, arg);
    if (g_on && _IOC_TYPE(req) == 'K') {
        unsigned nr = _IOC_NR(req);
        if (nr == 0x16) {
            struct kfd_alloc_args * a = arg;
            count_kind(K_KFD_ALLOC, a->size);
            record(K_KFD_ALLOC, a->size, 1, a->flags);
        } else if (nr == 0x17) {
            count_kind(K_KFD_FREE, 0);
            record(K_KFD_FREE, 0, 1, 0);
        } else if (nr == 0x18 || nr == 0x19 || nr == 0x20 || nr == 0x1A) {
            // map / unmap to GPU, SVM, set memory policy: counted per call site, no size
            count_kind(K_KFD_OTHER, 0);
            record(K_KFD_OTHER, 0, 1, nr);
        }
    }
    if (r < 0) {
        return -1;
    }
    return (int) r;
}

static int g_dump_n;

static void wr(int fd, const char * s, size_t n) {
    while (n > 0) {
        ssize_t k = write(fd, s, n);
        if (k <= 0) {
            return;
        }
        s += k;
        n -= (size_t) k;
    }
}

static void dump(void) {
    if (g_out == NULL) {
        return;
    }
    t_in = 1;
    char path[512];
    snprintf(path, sizeof(path), "%s.%d", g_out, g_dump_n++);
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) {
        t_in = 0;
        return;
    }
    static char b[1 << 16];
    int         k = snprintf(b, sizeof(b), "T %.3f\nTOTAL %llu %llu dropped %llu sample %u big %zu\n", now_s(),
                             (unsigned long long) g_n, (unsigned long long) g_b, (unsigned long long) g_dropped, g_sample,
                             g_big);
    wr(fd, b, (size_t) k);
    for (int c = 0; c < NCLS; c++) {
        k = snprintf(b, sizeof(b), "CLS %d %llu %llu\n", c, (unsigned long long) g_cls_n[c],
                     (unsigned long long) g_cls_b[c]);
        wr(fd, b, (size_t) k);
    }
    for (int i = 0; i < K_N; i++) {
        k = snprintf(b, sizeof(b), "KIND %s %llu %llu\n", k_name[i], (unsigned long long) g_kn[i],
                     (unsigned long long) g_kb[i]);
        wr(fd, b, (size_t) k);
    }
    while (atomic_flag_test_and_set_explicit(&g_lock, memory_order_acquire)) {
    }
    for (uint32_t i = 0; i < CAP; i++) {
        site_t * s = &g_sites[i];
        if (s->h == 0) {
            continue;
        }
        int o = snprintf(b, sizeof(b), "S %016llx %s %llu %llu %llu %x", (unsigned long long) s->h, k_name[s->kind],
                         (unsigned long long) s->n, (unsigned long long) s->bytes, (unsigned long long) s->nsamp,
                         s->aux_or);
        o += snprintf(b + o, sizeof(b) - o, " C");
        for (int c = 0; c < NCLS; c++) {
            if (s->cls[c]) {
                o += snprintf(b + o, sizeof(b) - o, " %d:%llu", c, (unsigned long long) s->cls[c]);
            }
        }
        o += snprintf(b + o, sizeof(b) - o, " F");
        for (uint32_t j = 0; j < s->nf; j++) {
            o += snprintf(b + o, sizeof(b) - o, " %llx", (unsigned long long) (uintptr_t) s->f[j]);
        }
        b[o++] = '\n';
        wr(fd, b, (size_t) o);
    }
    atomic_flag_clear_explicit(&g_lock, memory_order_release);
    int mf = open("/proc/self/maps", O_RDONLY | O_CLOEXEC);
    if (mf >= 0) {
        wr(fd, "MAPS\n", 5);
        ssize_t r;
        while ((r = read(mf, b, sizeof(b))) > 0) {
            wr(fd, b, (size_t) r);
        }
        close(mf);
    }
    close(fd);
    t_in = 0;
}

static volatile sig_atomic_t g_want_dump;

static void on_usr2(int sig) {
    (void) sig;
    g_want_dump = 1;
}

static void * dumper(void * arg) {
    (void) arg;
    t_in              = 1;  // this thread's own allocations are not traced
    const char * e    = getenv("AS_DUMP_S");
    int          secs = e ? atoi(e) : 60;
    int          tick = 0;
    for (;;) {
        sleep(1);
        tick++;
        if (g_want_dump || (secs > 0 && tick % secs == 0)) {
            g_want_dump = 0;
            dump();
            t_in = 1;
        }
    }
    return NULL;
}

__attribute__((constructor)) static void as_init(void) {
    g_out = getenv("AS_OUT");
    if (g_out == NULL || *g_out == '\0') {
        g_out = NULL;
        return;
    }
    const char * e = getenv("AS_BIG");
    if (e) {
        g_big = (size_t) atoll(e);
    }
    e = getenv("AS_SAMPLE");
    if (e && atoi(e) > 0) {
        g_sample = (uint32_t) atoi(e);
    }
    t_in    = 1;
    g_sites = (site_t *) syscall(SYS_mmap, NULL, sizeof(site_t) * CAP, PROT_READ | PROT_WRITE,
                                 MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    void * f[4];
    backtrace(f, 4);  // load the unwinder before tracing starts
    char path[512];
    snprintf(path, sizeof(path), "%s.ev", g_out);
    g_ev_fd = open(path, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
    signal(SIGUSR2, on_usr2);
    pthread_t th;
    pthread_create(&th, NULL, dumper, NULL);
    pthread_detach(th);
    t_in = 0;
    g_on = 1;
}

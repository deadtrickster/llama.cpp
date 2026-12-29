// LD_PRELOAD shim: attributes the heap's live bytes to allocation sites, and the anonymous mappings made
// through mmap() to theirs. alloc-count.c counts traffic; this answers "what holds the memory now".
// On SIGUSR2 (or every AS_DUMP_S seconds) it writes a dump to AS_OUT.<n>: every site's calls, bytes, live chunks
// and live bytes, the live mmap regions, mallinfo2, the pointer table's address, and /proc/self/smaps.
// Build: gcc -O2 -shared -fPIC -o libllama-alloc-live.so alloc-live.c
// Rank: alloc-live.py <dump at start> <dump at end>
#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <execinfo.h>
#include <fcntl.h>
#include <malloc.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

extern void * __libc_malloc(size_t);
extern void * __libc_calloc(size_t, size_t);
extern void * __libc_realloc(void *, size_t);
extern void * __libc_memalign(size_t, size_t);
extern void   __libc_free(void *);

#define NF 20          // stack frames kept per site
#define SKIP 2         // the shim's own frames: the tracker and the wrapper
#define SITE_CAP (1u << 18)
#define PBITS 23       // pointer table slots: 2^23 (8M live chunks at most)
#define PSZ (1u << PBITS)
#define MREG_CAP 16384 // live mmap regions kept

enum { K_HEAP = 0, K_MMAP, K_N };
static const char * k_name[K_N] = { "heap", "mmap" };

struct site {
    uint64_t h;
    uint64_t n, bytes;      // calls and bytes since start
    uint64_t live_n;
    int64_t  live_bytes;
    uint64_t live_max;      // largest live chunk now
    uint32_t kind, nf;
    void *   f[NF];
};

struct pslot {
    void *   p;
    uint64_t sz;
    uint32_t site;
    uint32_t pad;
};

struct mreg {
    uintptr_t a;
    size_t    len;
    int       prot, flags;
    uint32_t  site;
};

static struct site *  g_sites;
static uint32_t       g_nsites;
static struct pslot * g_pt;
static uint64_t       g_pt_used, g_pt_tomb, g_pt_full, g_pt_missed;
static struct mreg    g_mreg[MREG_CAP];
static uint32_t       g_nmreg, g_mreg_dropped;

static atomic_flag g_lock;           // cleared in the constructor
static _Atomic uint64_t g_n, g_b;
static int       g_on;
static __thread int t_in;

static const char * g_out;
static int         g_dump_n;
static volatile sig_atomic_t g_want_dump;

static uint64_t hmix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

static inline uint64_t phash(const void * p) {
    return hmix((uint64_t) (uintptr_t) p >> 4);
}

static inline void lock(void) {
    while (atomic_flag_test_and_set_explicit(&g_lock, memory_order_acquire)) {
    }
}

static inline void unlock(void) {
    atomic_flag_clear_explicit(&g_lock, memory_order_release);
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

// the lock is held: the site of this stack, a new entry if unseen; UINT32_MAX when the table is full
static uint32_t site_of(int kind, void * const * f, int n) {
    uint64_t h = 1469598103934665603ULL ^ (uint64_t) kind;
    for (int i = 0; i < n; i++) {
        h = hmix(h ^ (uint64_t) f[i]);
    }
    h |= 1;
    for (uint32_t i = (uint32_t) h & (SITE_CAP - 1), probes = 0; probes < SITE_CAP; i = (i + 1) & (SITE_CAP - 1), probes++) {
        if (g_sites[i].h == h) {
            return i;
        }
        if (g_sites[i].h == 0) {
            g_sites[i].h    = h;
            g_sites[i].kind = (uint32_t) kind;
            g_sites[i].nf   = (uint32_t) n;
            memcpy(g_sites[i].f, f, (size_t) n * sizeof(void *));
            g_nsites++;
            return i;
        }
    }
    return UINT32_MAX;
}

#define TOMB ((void *) (uintptr_t) -1)

// the lock is held
static void pt_insert(struct pslot * t, void * p, uint64_t sz, uint32_t site) {
    for (uint32_t i = (uint32_t) phash(p) & (PSZ - 1);; i = (i + 1) & (PSZ - 1)) {
        if (t[i].p == NULL) {
            t[i].p    = p;
            t[i].sz   = sz;
            t[i].site = site;
            return;
        }
    }
}

// the lock is held: drop the tombstones when they and the live chunks pass 70% of the table, or make room again
// once a full table is below 60%
static void pt_rehash(void) {
    if (g_pt_used < PSZ * 6 / 10) {
        struct pslot * t = (struct pslot *) syscall(SYS_mmap, NULL, sizeof(struct pslot) * PSZ, PROT_READ | PROT_WRITE,
                                                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (t != MAP_FAILED) {
            for (uint32_t i = 0; i < PSZ; i++) {
                if (g_pt[i].p != NULL && g_pt[i].p != TOMB) {
                    pt_insert(t, g_pt[i].p, g_pt[i].sz, g_pt[i].site);
                }
            }
            syscall(SYS_munmap, g_pt, sizeof(struct pslot) * PSZ);
            g_pt      = t;
            g_pt_tomb = 0;
        }
    }
    g_pt_full = g_pt_used >= PSZ * 9 / 10;
}

// the lock is held: a chunk appears; a pointer seen live again means its free went unseen, so the old
// chunk's bytes are taken off first
static void pt_add(void * p, uint64_t sz, uint32_t site) {
    // a full table is asked again at every add: once the chunks that filled it are gone the rehash makes room
    if (g_pt_full || g_pt_used + g_pt_tomb >= PSZ * 7 / 10) {
        pt_rehash();
        if (g_pt_full) {
            g_pt_missed++;
            return;
        }
    }
    uint32_t first_tomb = UINT32_MAX;
    for (uint32_t i = (uint32_t) phash(p) & (PSZ - 1);; i = (i + 1) & (PSZ - 1)) {
        struct pslot * s = &g_pt[i];
        if (s->p == p) {
            if (s->site != UINT32_MAX) {
                g_sites[s->site].live_n--;
                g_sites[s->site].live_bytes -= (int64_t) s->sz;
            }
            s->sz   = sz;
            s->site = site;
            return;
        }
        if (s->p == NULL) {
            if (first_tomb != UINT32_MAX) {
                s = &g_pt[first_tomb];
                g_pt_tomb--;
            }
            s->p    = p;
            s->sz   = sz;
            s->site = site;
            g_pt_used++;
            return;
        }
        if (s->p == TOMB && first_tomb == UINT32_MAX) {
            first_tomb = i;
        }
    }
}

// the lock is held: the chunk of p is gone; false when it was never seen (made before tracing started)
static bool pt_del(void * p, uint32_t * site, uint64_t * sz) {
    for (uint32_t i = (uint32_t) phash(p) & (PSZ - 1);; i = (i + 1) & (PSZ - 1)) {
        struct pslot * s = &g_pt[i];
        if (s->p == NULL) {
            return false;
        }
        if (s->p == p) {
            *site   = s->site;
            *sz     = s->sz;
            s->p    = TOMB;
            g_pt_used--;
            g_pt_tomb++;
            return true;
        }
    }
}

// the caller holds the lock: count the call at its site; -1 when the site table is full
static int site_count(int kind, void * const * f, int n, uint64_t bytes) {
    uint32_t site = site_of(kind, f, n);
    if (site != UINT32_MAX) {
        g_sites[site].n++;
        g_sites[site].bytes += bytes;
    }
    return site == UINT32_MAX ? -1 : (int) site;
}

static __attribute__((noinline)) void track_alloc(void * p, size_t sz) {
    atomic_fetch_add_explicit(&g_n, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_b, sz, memory_order_relaxed);
    if (!g_on || t_in) {
        return;
    }
    t_in = 1;
    void * fr[NF + SKIP];
    int    n = backtrace(fr, NF + SKIP);
    n        = n > SKIP ? n - SKIP : 0;
    lock();
    int site = site_count(K_HEAP, fr + SKIP, n, sz);
    if (site >= 0 && !g_pt_full) {
        g_sites[site].live_n++;
        g_sites[site].live_bytes += (int64_t) sz;
        if (sz > g_sites[site].live_max) {
            g_sites[site].live_max = sz;
        }
        pt_add(p, sz, (uint32_t) site);
    }
    unlock();
    t_in = 0;
}

static __attribute__((noinline)) void track_free(void * p) {
    if (!g_on || t_in || p == NULL) {
        return;
    }
    t_in = 1;
    lock();
    uint32_t site;
    uint64_t sz;
    if (pt_del(p, &site, &sz) && site != UINT32_MAX) {
        g_sites[site].live_n--;
        g_sites[site].live_bytes -= (int64_t) sz;
    }
    unlock();
    t_in = 0;
}

void * malloc(size_t sz) {
    void * p = __libc_malloc(sz);
    if (p != NULL) {
        track_alloc(p, sz);
    }
    return p;
}

void * calloc(size_t n, size_t sz) {
    void * p = __libc_calloc(n, sz);
    if (p != NULL) {
        track_alloc(p, n * sz);
    }
    return p;
}

void * realloc(void * p, size_t sz) {
    track_free(p);
    void * q = __libc_realloc(p, sz);
    if (q != NULL) {
        track_alloc(q, sz);
    }
    return q;
}

void * memalign(size_t al, size_t sz) {
    void * p = __libc_memalign(al, sz);
    if (p != NULL) {
        track_alloc(p, sz);
    }
    return p;
}

void * aligned_alloc(size_t al, size_t sz) {
    return memalign(al, sz);
}

int posix_memalign(void ** out, size_t al, size_t sz) {
    if (al < sizeof(void *) || (al & (al - 1)) != 0) {
        return EINVAL;
    }
    void * p = __libc_memalign(al, sz);
    if (p == NULL && sz != 0) {
        return ENOMEM;
    }
    *out = p;
    if (p != NULL) {
        track_alloc(p, sz);
    }
    return 0;
}

void free(void * p) {
    track_free(p);
    __libc_free(p);
}

void cfree(void * p) {
    free(p);
}

// the mmapped chunks glibc frees itself never pass the shim's munmap: the heap lines above hold them

static void mreg_add(void * a, size_t len, int prot, int flags, int site) {
    lock();
    if (g_nmreg < MREG_CAP) {
        g_mreg[g_nmreg].a     = (uintptr_t) a;
        g_mreg[g_nmreg].len   = len;
        g_mreg[g_nmreg].prot  = prot;
        g_mreg[g_nmreg].flags = flags;
        g_mreg[g_nmreg].site  = site < 0 ? UINT32_MAX : (uint32_t) site;
        g_nmreg++;
    } else {
        g_mreg_dropped++;
    }
    unlock();
}

static void mreg_del(const void * a, size_t len) {
    lock();
    uintptr_t lo = (uintptr_t) a, hi = lo + len;
    for (uint32_t i = 0; i < g_nmreg;) {
        struct mreg * r = &g_mreg[i];
        if (lo < r->a + r->len && hi > r->a) {
            g_mreg[i] = g_mreg[--g_nmreg];
        } else {
            i++;
        }
    }
    unlock();
}

// not inlined, and called after the syscall with a barrier behind it: frame 0 is this, frame 1 the wrapper
static __attribute__((noinline)) void mmap_track(void * p, size_t len, int prot, int fl) {
    if (p == MAP_FAILED || !g_on || t_in) {
        return;
    }
    t_in = 1;
    void * fr[NF + SKIP];
    int    n = backtrace(fr, NF + SKIP);
    n        = n > SKIP ? n - SKIP : 0;
    lock();
    int site = site_count(K_MMAP, fr + SKIP, n, len);
    unlock();
    mreg_add(p, len, prot, fl, site);
    t_in = 0;
}

#define MMAP_BARRIER asm volatile("" ::: "memory")

void * mmap(void * a, size_t len, int prot, int fl, int fd, off_t off) {
    void * p = (void *) syscall(SYS_mmap, a, len, prot, fl, fd, off);
    mmap_track(p, len, prot, fl);
    MMAP_BARRIER;
    return p;
}

void * mmap64(void * a, size_t len, int prot, int fl, int fd, off_t off) {
    void * p = (void *) syscall(SYS_mmap, a, len, prot, fl, fd, off);
    mmap_track(p, len, prot, fl);
    MMAP_BARRIER;
    return p;
}

int munmap(void * a, size_t len) {
    mreg_del(a, len);
    return (int) syscall(SYS_munmap, a, len);
}

// the dumper's own allocations are not traced (t_in stays 1 on its thread)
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
    if (g_out == NULL || g_sites == NULL || g_pt == NULL) {
        return;
    }
    t_in = 1;
    char path[512];
    snprintf(path, sizeof(path), "%s.%d", g_out, g_dump_n++);
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) {
        return;
    }
    static char b[1 << 15];
    struct mallinfo2 mi = mallinfo2();
    int nthreads = 0;
    if (DIR * d = opendir("/proc/self/task")) {
        while (readdir(d) != NULL) {
            nthreads++;
        }
        nthreads -= 2;
        closedir(d);
    }
    int k = snprintf(b, sizeof(b), "T %.3f\nTOTAL %llu %llu\nTHREADS %d\n", now_s(), (unsigned long long) atomic_load(&g_n),
                     (unsigned long long) atomic_load(&g_b), nthreads);
    wr(fd, b, (size_t) k);
    k = snprintf(b, sizeof(b), "MALLINFO arena %lld ordblks %lld hblkhd %lld uordblks %lld fordblks %lld keepcost %lld\n",
                 (long long) mi.arena, (long long) mi.ordblks, (long long) mi.hblkhd, (long long) mi.uordblks,
                 (long long) mi.fordblks, (long long) mi.keepcost);
    wr(fd, b, (size_t) k);
    lock();
    k = snprintf(b, sizeof(b), "PTABLE %llx %zu used %llu tomb %llu full %llu missed %llu\n",
                 (unsigned long long) (uintptr_t) g_pt, sizeof(struct pslot) * PSZ, (unsigned long long) g_pt_used,
                 (unsigned long long) g_pt_tomb, (unsigned long long) g_pt_full, (unsigned long long) g_pt_missed);
    wr(fd, b, (size_t) k);
    k = snprintf(b, sizeof(b), "STABLE %llx %zu sites %u\n", (unsigned long long) (uintptr_t) g_sites,
                 sizeof(struct site) * SITE_CAP, g_nsites);
    wr(fd, b, (size_t) k);
    for (uint32_t i = 0; i < SITE_CAP; i++) {
        const struct site * s = &g_sites[i];
        if (s->h == 0) {
            continue;
        }
        k = snprintf(b, sizeof(b), "S %016llx %s %llu %llu %lld %lld %llu %u F", (unsigned long long) s->h, k_name[s->kind],
                     (unsigned long long) s->n, (unsigned long long) s->bytes, (long long) s->live_n, (long long) s->live_bytes,
                     (unsigned long long) s->live_max, s->nf);
        for (uint32_t j = 0; j < s->nf && j < NF; j++) {
            k += snprintf(b + k, sizeof(b) - (size_t) k, " %llx", (unsigned long long) (uintptr_t) s->f[j]);
        }
        b[k++] = '\n';
        wr(fd, b, (size_t) k);
    }
    for (uint32_t i = 0; i < g_nmreg; i++) {
        const struct mreg * r = &g_mreg[i];
        k = snprintf(b, sizeof(b), "M %llx %zx %x %x %016llx\n", (unsigned long long) r->a, r->len, r->prot, r->flags,
                     r->site == UINT32_MAX ? 0ULL : (unsigned long long) g_sites[r->site].h);
        wr(fd, b, (size_t) k);
    }
    k = snprintf(b, sizeof(b), "MREG %u dropped %u\n", g_nmreg, g_mreg_dropped);
    wr(fd, b, (size_t) k);
    unlock();
    wr(fd, "MAPS\n", 5);
    if (FILE * f = fopen("/proc/self/smaps", "r")) {
        size_t r;
        while ((r = fread(b, 1, sizeof(b), f)) > 0) {
            wr(fd, b, r);
        }
        fclose(f);
    }
    close(fd);
}

static void on_usr2(int sig) {
    (void) sig;
    g_want_dump = 1;
}

static void * dumper(void * arg) {
    (void) arg;
    t_in = 1;
    const char * e    = getenv("AS_DUMP_S");
    int          secs = e ? atoi(e) : 0;
    int          tick = 0;
    for (;;) {
        usleep(100000);
        tick++;
        if (g_want_dump || (secs > 0 && tick % (secs * 10) == 0)) {
            g_want_dump = 0;
            dump();
            t_in = 1;
        }
    }
    return NULL;
}

__attribute__((constructor)) static void al_init(void) {
    g_out = getenv("AS_OUT");
    if (g_out == NULL || *g_out == '\0') {
        return;
    }
    atomic_flag_clear(&g_lock);
    t_in     = 1;
    g_sites  = (struct site *) syscall(SYS_mmap, NULL, sizeof(struct site) * SITE_CAP, PROT_READ | PROT_WRITE,
                                      MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    g_pt     = (struct pslot *) syscall(SYS_mmap, NULL, sizeof(struct pslot) * PSZ, PROT_READ | PROT_WRITE,
                                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (g_sites == MAP_FAILED || g_pt == MAP_FAILED) {
        g_sites = NULL;
        g_pt    = NULL;
        t_in    = 0;
        return;
    }
    void * f[4];
    backtrace(f, 4);   // loads the unwinder, which allocates: not inside malloc
    signal(SIGUSR2, on_usr2);
    pthread_t th;
    if (pthread_create(&th, NULL, dumper, NULL) == 0) {
        pthread_detach(th);
        g_on = 1;
    }
    t_in = 0;
}

// A scheduler's memory must follow the graphs it runs, not its graph size: a context that keeps one scheduler per
// batch shape otherwise holds the worst case once per shape. Checked here:
// - schedulers of a large graph size stay small, resident and virtual (the split context and the node id arrays
//   used to be sized at ~61x the graph size)
// - a child made as the llama graph width cache makes them costs a few KiB beyond its graphs
// - splitting and allocating a graph already seen allocates nothing
// - chains of growing and shrinking length still compute (the previous ids are read past the part the last graph
//   wrote), and a pipelined scheduler whose input copies outgrow the first context chunk still computes

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

#ifdef __linux__
#include <unistd.h>
#endif

#if defined(__GLIBC__) && !defined(__SANITIZE_ADDRESS__)
// count the heap allocations of the whole process, ggml included
#define SCHED_TEST_COUNT_ALLOCS
#include <cerrno>
extern "C" {
void * __libc_malloc(size_t);
void * __libc_calloc(size_t, size_t);
void * __libc_realloc(void *, size_t);
void * __libc_memalign(size_t, size_t);
}
static std::atomic<long> n_allocs { 0 };
extern "C" void * malloc(size_t n) { n_allocs++; return __libc_malloc(n); }
extern "C" void * calloc(size_t a, size_t b) { n_allocs++; return __libc_calloc(a, b); }
extern "C" void * realloc(void * p, size_t n) { n_allocs++; return __libc_realloc(p, n); }
extern "C" void * aligned_alloc(size_t al, size_t n) { n_allocs++; return __libc_memalign(al, n); }
extern "C" int posix_memalign(void ** p, size_t al, size_t n) {
    n_allocs++;
    *p = __libc_memalign(al, n);
    return *p ? 0 : ENOMEM;
}
#endif

static long allocs() {
#ifdef SCHED_TEST_COUNT_ALLOCS
    return n_allocs.load();
#else
    return -1;
#endif
}

// virtual and resident bytes of the process
static bool mem_bytes(long & virt, long & res) {
#ifdef __linux__
    FILE * f = fopen("/proc/self/statm", "r");
    if (!f) {
        return false;
    }
    long pages = 0, rpages = 0;
    const int n = fscanf(f, "%ld %ld", &pages, &rpages);
    fclose(f);
    virt = pages * sysconf(_SC_PAGESIZE);
    res  = rpages * sysconf(_SC_PAGESIZE);
    return n == 2;
#else
    virt = res = 0;
    return false;
#endif
}

// a graph and the context that holds it, built once and run as often as wanted
struct test_graph {
    ggml_context * ctx = nullptr;
    ggml_cgraph *  gf  = nullptr;
    std::vector<ggml_tensor *> inputs;
    ggml_tensor *  out = nullptr;
    float          expect = 0;

    ~test_graph() { ggml_free(ctx); }
};

// x -> x+1 repeated n times, from x = 1
static void make_chain(test_graph & g, int n) {
    const size_t mem = ggml_tensor_overhead() * (3 * n + 8) + ggml_graph_overhead_custom(4096, false);
    ggml_init_params ip = { mem, nullptr, true };
    g.ctx = ggml_init(ip);
    ggml_tensor * x = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, 4);
    ggml_set_input(x);
    g.inputs.push_back(x);
    ggml_tensor * cur = x;
    for (int i = 0; i < n; i++) {
        cur = ggml_scale_bias(g.ctx, cur, 1.0f, 1.0f);
    }
    ggml_set_output(cur);
    g.out = cur;
    g.gf = ggml_new_graph_custom(g.ctx, 4096, false);
    ggml_build_forward_expand(g.gf, cur);
    g.expect = (float) (n + 1);
}

// x_0 + x_1 + ... + x_{n-1}, each x_i an input of ones
static void make_sum(test_graph & g, int n) {
    const size_t mem = ggml_tensor_overhead() * (2 * n + 8) + ggml_graph_overhead_custom(4096, false);
    ggml_init_params ip = { mem, nullptr, true };
    g.ctx = ggml_init(ip);
    ggml_tensor * cur = nullptr;
    for (int i = 0; i < n; i++) {
        ggml_tensor * x = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, 4);
        ggml_set_input(x);
        g.inputs.push_back(x);
        cur = cur ? ggml_add(g.ctx, cur, x) : ggml_scale(g.ctx, x, 1.0f);
    }
    ggml_set_output(cur);
    g.out = cur;
    g.gf = ggml_new_graph_custom(g.ctx, 4096, false);
    ggml_build_forward_expand(g.gf, cur);
    g.expect = (float) n;
}

// *n_alloc: heap allocations made by the split and the allocation of the graph (the CPU compute makes its own)
static bool run(ggml_backend_sched_t sched, test_graph & g, long * n_alloc = nullptr) {
    const long a0 = allocs();
    ggml_backend_sched_reset(sched);
    bool ok = ggml_backend_sched_alloc_graph(sched, g.gf);
    if (n_alloc) {
        *n_alloc += allocs() - a0;
    }
    if (ok) {
        const float one[4] = { 1, 1, 1, 1 };
        for (ggml_tensor * x : g.inputs) {
            ggml_backend_tensor_set(x, one, 0, sizeof(one));
        }
        ok = ggml_backend_sched_graph_compute(sched, g.gf) == GGML_STATUS_SUCCESS;
    }
    if (ok) {
        float out[4];
        ggml_backend_tensor_get(g.out, out, 0, sizeof(out));
        for (float v : out) {
            ok = ok && v == g.expect;
        }
    }
    return ok;
}

int main() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (!cpu) {
        fprintf(stderr, "no CPU backend\n");
        return 1;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(cpu);

    bool ok = true;
    long v0 = 0, r0 = 0, v1 = 0, r1 = 0, v2 = 0, r2 = 0;
    const bool have_mem = mem_bytes(v0, r0);

    // schedulers of a large graph size, as a llama context makes its main scheduler (and made its width cache children)
    constexpr int    N_SCHED    = 8;
    constexpr size_t GRAPH_SIZE = 32768;
    std::vector<ggml_backend_sched_t> scheds;
    for (int i = 0; i < N_SCHED; i++) {
        scheds.push_back(ggml_backend_sched_new(&cpu, &buft, 1, GRAPH_SIZE, false, true));
    }
    mem_bytes(v1, r1);

    const int lens[] = { 4, 40, 10, 400, 3, 1000, 2 };
    for (ggml_backend_sched_t s : scheds) {
        for (int n : lens) {
            test_graph g;
            make_chain(g, n);
            if (!run(s, g)) {
                fprintf(stderr, "chain of %d: wrong result\n", n);
                ok = false;
            }
        }
    }
    mem_bytes(v2, r2);

    if (have_mem) {
        const double res_new  = (double) (r1 - r0) / N_SCHED / 1024.0;
        const double virt_new = (double) (v1 - v0) / N_SCHED / 1024.0;
        const double virt_run = (double) (v2 - v0) / N_SCHED / 1024.0;
        printf("scheduler of graph size %zu: %.0f KiB resident and %.0f KiB virtual at creation, %.0f KiB virtual after chains of up to 1000\n",
                GRAPH_SIZE, res_new, virt_new, virt_run);
        // the hash set of graph_size is written at creation (~0.7 MiB here); nothing else may follow graph_size
        if (res_new > 4096.0) {
            fprintf(stderr, "a new scheduler made %.0f KiB resident, want <= 4096\n", res_new);
            ok = false;
        }
        if (virt_run > 4096.0) {
            fprintf(stderr, "a scheduler of graph size %zu holds %.0f KiB of address space, want <= 4096\n", GRAPH_SIZE, virt_run);
            ok = false;
        }
    } else {
        printf("no /proc/self/statm, memory checks skipped\n");
    }

    // children as the llama graph width cache makes them, each running the small graph of its key
    {
        constexpr int N_CHILD = 48;
        test_graph g;
        make_chain(g, 200);
        long cv0 = 0, cr0 = 0, cv1 = 0, cr1 = 0;
        mem_bytes(cv0, cr0);
        const long a0 = allocs();
        std::vector<ggml_backend_sched_t> children;
        for (int i = 0; i < N_CHILD; i++) {
            children.push_back(ggml_backend_sched_new_child(scheds[0], &cpu, &buft, 1, 256, false, true));
            if (!run(children.back(), g)) {
                fprintf(stderr, "child %d: wrong result\n", i);
                ok = false;
            }
        }
        const long a1 = allocs();
        mem_bytes(cv1, cr1);

        // the same graph again: split and allocated anew, with nothing left to allocate
        long n_warm = 0;
        for (int rep = 0; rep < 3; rep++) {
            for (ggml_backend_sched_t c : children) {
                ok = run(c, g, &n_warm) && ok;
            }
        }

        if (have_mem) {
            const double per_v = (double) (cv1 - cv0) / N_CHILD / 1024.0;
            const double per_r = (double) (cr1 - cr0) / N_CHILD / 1024.0;
            printf("child scheduler of a %d-node graph: %.1f KiB resident, %.1f KiB virtual\n", ggml_graph_n_nodes(g.gf), per_r, per_v);
            if (per_v > 256.0 || per_r > 256.0) {
                fprintf(stderr, "a child scheduler costs %.1f KiB virtual and %.1f KiB resident, want <= 256\n", per_v, per_r);
                ok = false;
            }
        }
        if (a0 >= 0) {
            printf("heap allocations per child: %.1f to create and run it once, %.2f per split of the same graph after\n",
                    (double) (a1 - a0) / N_CHILD, (double) n_warm / (3 * N_CHILD));
            if (n_warm != 0) {
                fprintf(stderr, "splits of a graph already seen made %ld heap allocations, want 0\n", n_warm);
                ok = false;
            }
        }
        for (ggml_backend_sched_t c : children) {
            ggml_backend_sched_free(c);
        }
    }

    // a pipelined scheduler copies every graph input n_copies - 1 times into its context
    {
        ggml_backend_sched_t s = ggml_backend_sched_new(&cpu, &buft, 1, 4096, true, true);
        const int ns[] = { 4, 300, 1000, 50, 1000 };
        for (int n : ns) {
            test_graph g;
            make_sum(g, n);
            for (int rep = 0; rep < 3; rep++) {
                if (!run(s, g)) {
                    fprintf(stderr, "pipelined sum of %d: wrong result\n", n);
                    ok = false;
                }
            }
        }
        ggml_backend_sched_free(s);
    }

    for (ggml_backend_sched_t s : scheds) {
        ggml_backend_sched_free(s);
    }
    ggml_backend_free(cpu);
    printf("%s\n", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}

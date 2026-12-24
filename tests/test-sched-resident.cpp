// A scheduler sizes its node id arrays at ~61x its graph size. Only the entries a graph uses may become resident:
// a context that keeps one scheduler per batch shape otherwise holds tens of MiB of zeroes per shape.
// Each scheduler then computes chains of growing and shrinking length, which reads the previous ids past the
// part the last graph wrote.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

#ifdef __linux__
#include <unistd.h>
#endif

static long resident_bytes() {
#ifdef __linux__
    FILE * f = fopen("/proc/self/statm", "r");
    if (!f) {
        return -1;
    }
    long pages = 0, res = 0;
    const int n = fscanf(f, "%ld %ld", &pages, &res);
    fclose(f);
    return n == 2 ? res * sysconf(_SC_PAGESIZE) : -1;
#else
    return -1;
#endif
}

// x -> x+1 repeated n times, from x = 1
static bool run_chain(ggml_backend_sched_t sched, int n) {
    const size_t mem = ggml_tensor_overhead() * (3 * n + 8) + ggml_graph_overhead_custom(4096, false);
    ggml_init_params ip = { mem, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);
    ggml_set_input(x);
    ggml_tensor * cur = x;
    for (int i = 0; i < n; i++) {
        cur = ggml_scale_bias(ctx, cur, 1.0f, 1.0f);
    }
    ggml_set_output(cur);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 4096, false);
    ggml_build_forward_expand(gf, cur);

    ggml_backend_sched_reset(sched);
    bool ok = ggml_backend_sched_alloc_graph(sched, gf);
    if (ok) {
        const float one[4] = { 1, 1, 1, 1 };
        ggml_backend_tensor_set(x, one, 0, sizeof(one));
        ok = ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS;
    }
    if (ok) {
        float out[4];
        ggml_backend_tensor_get(cur, out, 0, sizeof(out));
        for (float v : out) {
            ok = ok && v == (float) (n + 1);
        }
    }
    ggml_free(ctx);
    return ok;
}

int main() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (!cpu) {
        fprintf(stderr, "no CPU backend\n");
        return 1;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(cpu);

    constexpr int    N_SCHED    = 8;
    constexpr size_t GRAPH_SIZE = 32768; // node id arrays: 4 x 32768 x 61 x 4 B = 32 MiB per scheduler

    const long rss0 = resident_bytes();
    std::vector<ggml_backend_sched_t> scheds;
    for (int i = 0; i < N_SCHED; i++) {
        scheds.push_back(ggml_backend_sched_new(&cpu, &buft, 1, GRAPH_SIZE, false, true));
    }
    const long rss1 = resident_bytes();

    bool ok = true;
    const int lens[] = { 4, 40, 10, 400, 3, 1000, 2 };
    for (ggml_backend_sched_t s : scheds) {
        for (int n : lens) {
            if (!run_chain(s, n)) {
                fprintf(stderr, "chain of %d: wrong result\n", n);
                ok = false;
            }
        }
    }

    if (rss0 >= 0 && rss1 >= 0) {
        const double per = (double) (rss1 - rss0) / N_SCHED / (1024.0 * 1024.0);
        printf("resident per scheduler of graph size %zu: %.2f MiB\n", GRAPH_SIZE, per);
        // the hash set and its backend ids are written at creation (~0.5 MiB here), the 32 MiB of node ids are not
        if (per > 4.0) {
            fprintf(stderr, "a new scheduler made %.2f MiB resident, want <= 4\n", per);
            ok = false;
        }
    } else {
        printf("no /proc/self/statm, resident check skipped\n");
    }

    for (ggml_backend_sched_t s : scheds) {
        ggml_backend_sched_free(s);
    }
    ggml_backend_free(cpu);
    printf("%s\n", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}

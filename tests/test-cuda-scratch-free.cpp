// [scratch] a scratch that grows with the token count (the f32-split scratch: (N + M) * (3K + 64) * 2 bytes,
// M monotone in tokens) must not keep every previous buffer until the context dies. A captured graph embeds the
// scratch pointer its kernels ran with, so a growth drops the context's captured graphs and frees the replaced
// buffer before allocating the new one (graph-cache.h [graph-exec]). The fake runtime refuses to free a pointer
// a captured graph still names and counts the device bytes.

#include "../ggml/src/ggml-cuda/scratch-cache.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <map>
#include <utility>
#include <vector>

static const size_t  MiB = 1024 * 1024;
static const int64_t N   = 512;  // the MoE router: N 512, K 2048
static const int64_t K   = 2048;

static size_t split_need(int64_t m) {
    return (size_t) (N + m) * (size_t) (3 * K + 64) * 2;
}

struct fake_runtime {
    size_t                           live = 0, peak = 0;
    int                              n_alloc = 0, n_free = 0, n_drop = 0;
    std::map<const void *, size_t>   bufs;
    std::map<uint64_t, const void *> * graphs = nullptr; // graph key -> the pointer its kernels run with

    void sync_stream() {}
    void drop_graphs() {
        n_drop++;
        if (graphs != nullptr) {
            graphs->clear(); // the execs go with the graphs: nothing names the old buffer any more
        }
    }
    void free_buf(void * p) {
        auto it = bufs.find(p);
        if (it == bufs.end()) {
            fprintf(stderr, "FAIL: free of %p, which is not live\n", p);
            return;
        }
        live -= it->second;
        bufs.erase(it);
        n_free++;
    }
    void * alloc_buf(size_t n) {
        void * p = (void *) (uintptr_t) (0x10000000u + (size_t) n_alloc * 0x100000u);
        n_alloc++;
        bufs[p] = n;
        live += n;
        peak = std::max(peak, live);
        return p;
    }
    void zero_buf(void *, size_t) {}
    void grew(size_t, size_t) {}
};

struct fake_ctx {
    std::map<const void *, ggml_scratch_slot> slots;  // one per tag, as ctx-state.cu keeps them per context
    std::map<uint64_t, const void *>          graphs; // captured graphs and the scratch pointer they run with

    void drop(fake_runtime & rt) {
        for (auto & [tag, s] : slots) {
            (void) tag;
            if (s.buf != nullptr) {
                rt.free_buf(s.buf);
                s = ggml_scratch_slot();
            }
        }
        slots.clear();
        graphs.clear();
    }
};

struct result {
    size_t live_end = 0, peak = 0, growth = 0;
    int    n_alloc = 0, n_free = 0, n_drop = 0, n_dangling = 0;
    size_t steady_alloc = 0;
    int    steady_drop = 0;
};

static const char split_tag = 0;

// M climbs 64..2048 by 64 (the prefill chunks of growing prompts), then repeats at widths already reached
static result replay() {
    fake_ctx           c;
    fake_runtime       rt;
    ggml_scratch_slot & s = c.slots[&split_tag];
    rt.graphs = &c.graphs;
    result     r;
    const int    n_warm   = 32; // 64..2048
    const int    n_steps  = 4000;
    const size_t max_need = split_need(2048);

    for (int step = 0; step < n_steps; step++) {
        const int64_t m    = step < n_warm ? (int64_t) (step + 1) * 64 : 64 * (int64_t) (1 + step % n_warm);
        const size_t  need = split_need(m);
        void *        buf  = ggml_scratch_ensure(s, need, false, rt);

        const uint64_t key = (uint64_t) m;
        if (c.graphs.find(key) == c.graphs.end()) {
            c.graphs[key] = buf; // captured with the scratch pointer it ran with
        } else if (c.graphs[key] != buf) {
            fprintf(stderr, "FAIL: the graph of width %lld runs with %p, the scratch is %p\n", (long long) m, c.graphs[key], buf);
            r.n_dangling++;
        }
        for (const auto & kv : c.graphs) {
            if (rt.bufs.find(kv.second) == rt.bufs.end()) {
                r.n_dangling++; // a captured graph names a freed buffer
            }
        }
    }

    // once the widest width has run, no width below it allocates or drops a graph
    const int alloc0 = rt.n_alloc, drop0 = rt.n_drop;
    for (int i = 0; i < 2000; i++) {
        const int64_t m    = 64 * (int64_t) (1 + i % n_warm);
        const size_t  need = split_need(m);
        void *        buf  = ggml_scratch_ensure(s, need, false, rt);
        if (c.graphs.find((uint64_t) m) == c.graphs.end()) {
            c.graphs[(uint64_t) m] = buf;
        }
    }
    r.steady_alloc = (size_t) (rt.n_alloc - alloc0);
    r.steady_drop  = rt.n_drop - drop0;
    r.peak         = rt.peak;
    r.growth       = rt.peak > max_need ? rt.peak - max_need : 0;
    r.n_alloc      = rt.n_alloc;
    r.n_free       = rt.n_free;
    r.n_drop       = rt.n_drop;
    r.live_end     = rt.live;
    c.drop(rt);
    if (rt.live != 0) {
        fprintf(stderr, "FAIL: %zu bytes still live after the context was dropped\n", rt.live);
        r.n_dangling++;
    }
    return r;
}

// the base layout: every replaced buffer stays mapped in an old list until the context is dropped
static size_t replay_keep_old() {
    struct old_slot {
        void *              buf = nullptr;
        size_t              cap = 0;
        std::vector<void *> old;
    };
    fake_runtime rt;
    old_slot     s;
    for (int step = 0; step < 32; step++) {
        const size_t need = split_need((int64_t) (step + 1) * 64);
        if (s.cap < need) {
            if (s.buf != nullptr) {
                s.old.push_back(s.buf);
            }
            s.buf = rt.alloc_buf(need);
            s.cap = need;
        }
    }
    return rt.live;
}

int main() {
    bool         ok       = true;
    const size_t max_need = split_need(2048);

    const size_t base_live = replay_keep_old();
    printf("keep_old: %.2f MiB mapped after the widths 64..2048 (widest %.2f MiB)\n",
            base_live / (double) MiB, max_need / (double) MiB);
    if (base_live < 4 * max_need) {
        fprintf(stderr, "FAIL: the workload does not accumulate old buffers, the test proves nothing\n");
        ok = false;
    }

    const result fixed = replay();
    printf("grown scratch: %.2f MiB live at the widest width (%.2f), %.2f MiB peak over it, %d allocations, %d frees, %d graph drops, %d dangling, %zu steady allocs, %d steady drops\n",
            fixed.live_end / (double) MiB, max_need / (double) MiB, fixed.growth / (double) MiB, fixed.n_alloc, fixed.n_free,
            fixed.n_drop, fixed.n_dangling, fixed.steady_alloc, fixed.steady_drop);
    if (fixed.live_end != max_need) {
        fprintf(stderr, "FAIL: %.2f MiB live at the widest width, want one buffer of %.2f MiB\n",
                fixed.live_end / (double) MiB, max_need / (double) MiB);
        ok = false;
    }
    if (fixed.growth != 0) {
        fprintf(stderr, "FAIL: peak %.2f MiB over the widest buffer: the replaced buffer was freed after the new one\n",
                fixed.growth / (double) MiB);
        ok = false;
    }
    if (fixed.n_dangling != 0) {
        fprintf(stderr, "FAIL: %d captured graphs name a freed buffer or a stale pointer\n", fixed.n_dangling);
        ok = false;
    }
    if (fixed.n_alloc != 32 || fixed.n_free != 31 || fixed.n_drop != 31) {
        fprintf(stderr, "FAIL: %d allocations, %d frees, %d graph drops (want 32 allocations, 31 frees and drops: 64..2048 by 64)\n",
                fixed.n_alloc, fixed.n_free, fixed.n_drop);
        ok = false;
    }
    if (fixed.steady_alloc != 0 || fixed.steady_drop != 0) {
        fprintf(stderr, "FAIL: the steady widths allocated %zu buffers and dropped %d graphs\n",
                fixed.steady_alloc, fixed.steady_drop);
        ok = false;
    }

    printf("%s\n", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}

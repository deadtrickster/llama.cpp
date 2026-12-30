// [moe-h16] the f16 GLU rows of a stream's gate/up live in a per-context stash until that stream's down reads
// them. The stash registry is a member of the backend context and its buffers go with it: the base kept a
// process-global st[64] keyed by raw cudaStream_t, never freed and filling up as contexts (each with fresh
// streams) came and went. The fake runtime counts the device bytes and frees only what is live.

#include "../ggml/src/ggml-cuda/moe-h16.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <map>
#include <utility>
#include <vector>

static const int64_t N_SLOT = 128; // n_used * n_tokens of one ubatch

static const int64_t widths[] = { 256, 512, 1024, 2048 }; // gate/up M (rows of its FF output per expert)
static const int     n_widths = (int) (sizeof(widths) / sizeof(widths[0]));

static size_t stash_need(int64_t m) {
    return (size_t) N_SLOT * (size_t) m * 2;
}

struct fake_rt {
    size_t                         live = 0, peak = 0;
    int                            n_alloc = 0, n_free = 0, n_sync = 0, n_grew = 0;
    std::map<const void *, size_t> bufs;

    bool is_live(const void * p) const { return bufs.find(p) != bufs.end(); }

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
        void * p = (void *) (uintptr_t) (0x30000000u + (size_t) n_alloc * 0x100000u);
        n_alloc++;
        bufs[p] = n;
        live += n;
        peak = std::max(peak, live);
        return p;
    }
};

struct stash_rt {
    fake_rt & rt;
    void sync_stream() { rt.n_sync++; }
    void free_buf(void * p) { rt.free_buf(p); }
    void * alloc_buf(size_t n) { return rt.alloc_buf(n); }
    void grew(size_t, size_t) { rt.n_grew++; }
};

struct fake_ctx {
    ggml_moe_h16_registry reg; // a member of ggml_backend_cuda_context
};

static const void * stream_id(int ctx, int s) {
    return (const void *) (uintptr_t) (0x400000u + (uintptr_t) ctx * 16 + (uintptr_t) s);
}

struct result {
    int    slot_fail = 0, dangling = 0, too_small = 0, bad_state = 0, n_alloc = 0, n_free = 0, n_grew = 0;
    size_t leak_bytes = 0, live_peak = 0;
    int    slot_max = 0;
};

// one context: every stream runs the gate/up at each width in turn, its down consumes the rows, the context dies
static result one_context(int ctx_id, int n_streams, int n_reps) {
    fake_ctx  c;
    fake_rt   frt;
    stash_rt  rt = { frt };
    result    r;
    int       glu_obj = 0, key_obj = 0;

    for (int j = 0; j < n_streams; j++) {
        const void * stream = stream_id(ctx_id, j);
        const int    slot   = ggml_moe_h16_find(c.reg, stream, true);
        if (slot < 0) {
            r.slot_fail++;
            continue;
        }
        for (int rep = 0; rep < n_reps; rep++) {
            for (int w = 0; w < n_widths; w++) {
                const int64_t m    = widths[w];
                const size_t  need = stash_need(m);
                ggml_moe_h16_stash & st = c.reg.st[slot];
                if (st.key != nullptr) {
                    r.bad_state++; // the previous down did not consume the rows
                }
                void * buf = ggml_moe_h16_ensure(st, need, rt);
                if (!frt.is_live(buf) || st.buf != buf || st.cap < need) {
                    r.dangling++;
                }
                st.glu  = (const ggml_tensor *) &glu_obj;
                st.key  = &key_obj;
                st.rows = N_SLOT;
                st.m    = m;
                st.glu  = nullptr;
                st.key  = nullptr;
            }
        }
    }
    r.slot_max   = c.reg.n;
    r.live_peak  = frt.peak;
    r.n_alloc    = frt.n_alloc;
    r.n_grew     = frt.n_grew;
    for (int j = 0; j < n_streams && j < c.reg.n; j++) {
        const ggml_moe_h16_stash & st = c.reg.st[j];
        if (st.buf == nullptr || !frt.is_live(st.buf)) {
            r.dangling++;
        } else if (st.cap < stash_need(widths[n_widths - 1])) {
            r.too_small++;
        }
    }
    ggml_moe_h16_release(c.reg, rt);
    r.leak_bytes = frt.live;
    r.n_free     = frt.n_free;
    return r;
}

// the wide mix: 40 contexts x 2 fresh streams, each run at all widths, destroyed before the next starts
static result many_contexts() {
    result r;
    for (int c = 0; c < 40; c++) {
        const result one = one_context(c, 2, 1);
        r.slot_fail += one.slot_fail;
        r.dangling  += one.dangling;
        r.too_small += one.too_small;
        r.bad_state += one.bad_state;
        r.leak_bytes += one.leak_bytes;
        r.n_alloc   += one.n_alloc;
        r.n_free    += one.n_free;
        r.n_grew    += one.n_grew;
        r.slot_max   = std::max(r.slot_max, one.slot_max);
        r.live_peak  = std::max(r.live_peak, one.live_peak);
    }
    return r;
}

// a new context whose stream handles equal a destroyed context's handles: separate stashes, separate buffers
static result reused_stream_handles() {
    fake_rt   frt;
    stash_rt  rt = { frt };
    fake_ctx  a, b;
    result    r;
    const void * s0 = stream_id(0, 0);

    const int ia = ggml_moe_h16_find(a.reg, s0, true);
    const int ib = ggml_moe_h16_find(b.reg, s0, true);
    if (ia < 0 || ib < 0) {
        r.slot_fail++;
        return r;
    }
    const size_t need = stash_need(1024);
    void * ba = ggml_moe_h16_ensure(a.reg.st[ia], need, rt);
    void * bb = ggml_moe_h16_ensure(b.reg.st[ib], need, rt);
    if (ba == bb || !frt.is_live(ba) || !frt.is_live(bb)) {
        r.bad_state++; // two contexts must not share one buffer
    }
    ggml_moe_h16_stash & sa = a.reg.st[ia];
    ggml_moe_h16_stash & sb = b.reg.st[ib];
    sa.rows = 7;
    sb.rows = 9;
    if (sa.rows != 7 || sb.rows != 9) {
        r.bad_state++;
    }
    ggml_moe_h16_release(a.reg, rt); // a's context dies
    if (!frt.is_live(bb) || frt.is_live(ba)) {
        r.dangling++; // b's buffer must survive a's destruction, a's must be gone
    }
    ggml_moe_h16_release(b.reg, rt);
    r.leak_bytes = frt.live;
    return r;
}

// the base layout: a process-global st[64] keyed by raw stream, no destructor, no release on context death
static result base_global(int n_ctx) {
    struct old_reg {
        int         n = 0;
        void *      buf[64] = {};
        size_t      cap[64] = {};
        const void * stream[64] = {};
    } r;
    fake_rt frt;
    result  res;
    for (int c = 0; c < n_ctx; c++) {
        for (int s = 0; s < 2; s++) {
            const void * stream = stream_id(c, s);
            int slot = -1;
            for (int i = 0; i < r.n; i++) {
                if (r.stream[i] == stream) {
                    slot = i;
                    break;
                }
            }
            if (slot < 0) {
                if (r.n >= 64) {
                    res.slot_fail++; // GGML_ASSERT(r.n < 64) in the base
                    continue;
                }
                slot             = r.n++;
                r.stream[slot]   = stream;
            }
            const size_t need = stash_need(widths[n_widths - 1]);
            if (r.cap[slot] < need) {
                if (r.buf[slot] != nullptr) {
                    frt.free_buf(r.buf[slot]);
                }
                r.buf[slot] = frt.alloc_buf(need);
                r.cap[slot] = need;
            }
        }
    }
    res.leak_bytes = frt.live; // nothing frees these when the context is destroyed
    return res;
}

int main() {
    bool         ok      = true;
    const size_t max_need = stash_need(widths[n_widths - 1]);

    const result base = base_global(40);
    printf("base registry: %.2f MiB live from destroyed contexts, %d streams refused past the 64 slots\n",
            base.leak_bytes / 1048576.0, base.slot_fail);
    if (base.slot_fail == 0 || base.leak_bytes == 0) {
        fprintf(stderr, "FAIL: the workload does not reproduce the process-global registry, the test proves nothing\n");
        ok = false;
    }

    const result one = one_context(0, 2, 3);
    printf("one context, 2 streams x 3 runs of 4 widths: %d allocations, %d frees, %d grew, %.2f MiB peak, %zu bytes leaked, slots %d\n",
            one.n_alloc, one.n_free, one.n_grew, one.live_peak / 1048576.0, one.leak_bytes, one.slot_max);
    if (one.leak_bytes != 0 || one.dangling != 0 || one.too_small != 0 || one.bad_state != 0 || one.slot_fail != 0) {
        fprintf(stderr, "FAIL: one context of 2 streams: %zu leaked, %d dangling, %d too small, %d bad, %d slot fail\n",
                one.leak_bytes, one.dangling, one.too_small, one.bad_state, one.slot_fail);
        ok = false;
    }
    if (one.n_alloc != 2 * n_widths || one.n_free != 2 * n_widths || one.n_grew != 2 * n_widths) {
        fprintf(stderr, "FAIL: %d allocations, %d frees, %d grew (want %d each: 4 widths on 2 streams, freed at context drop)\n",
                one.n_alloc, one.n_free, one.n_grew, 2 * n_widths);
        ok = false;
    }
    if (one.live_peak != 2 * max_need) {
        fprintf(stderr, "FAIL: peak %.2f MiB, want one buffer per stream at the widest width (%.2f MiB)\n",
                one.live_peak / 1048576.0, 2 * max_need / 1048576.0);
        ok = false;
    }

    const result many = many_contexts();
    printf("40 contexts x 2 fresh streams: %zu bytes leaked, %d slot fails, %d dangling, slots max %d\n",
            many.leak_bytes, many.slot_fail, many.dangling, many.slot_max);
    if (many.leak_bytes != 0 || many.slot_fail != 0 || many.dangling != 0 || many.too_small != 0 || many.bad_state != 0) {
        fprintf(stderr, "FAIL: 40 contexts: %zu leaked, %d slot fail, %d dangling, %d too small, %d bad\n",
                many.leak_bytes, many.slot_fail, many.dangling, many.too_small, many.bad_state);
        ok = false;
    }
    if (many.slot_max != 2) {
        fprintf(stderr, "FAIL: a context holds %d slots for 2 streams\n", many.slot_max);
        ok = false;
    }

    const result reused = reused_stream_handles();
    printf("two live contexts with the same stream handle: %zu bytes leaked, %d bad, %d dangling\n",
            reused.leak_bytes, reused.bad_state, reused.dangling);
    if (reused.leak_bytes != 0 || reused.bad_state != 0 || reused.dangling != 0 || reused.slot_fail != 0) {
        fprintf(stderr, "FAIL: reused stream handles: %zu leaked, %d bad, %d dangling, %d slot fail\n",
                reused.leak_bytes, reused.bad_state, reused.dangling, reused.slot_fail);
        ok = false;
    }

    printf("%s\n", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}

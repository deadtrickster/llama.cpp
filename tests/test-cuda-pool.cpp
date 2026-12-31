// [pool] the legacy device pool and the attention temporaries taken from it must stay bounded by the working set
// of a step, not by the history of sizes and KV depths a server has run: a fake runtime counts the device bytes
// the pool holds over growing request sizes and over decode steps at growing KV depths. Red on the old policy:
// every new size class (and every new KV depth) stays cached, so the retained bytes grow with the run.

#include "../ggml/src/ggml-cuda/attn-scratch.h"
#include "../ggml/src/ggml-cuda/pool-leg.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <vector>

static const size_t MiB = 1024 * 1024;

struct fake_graph {
    uint64_t           key = 0;
    std::vector<void *> refs; // pool buffers handed out while this graph was capturing
};

// counts the device bytes allocated and not freed; a captured graph keeps the pool buffers its kernels name,
// and a buffer given back to the device takes the graphs that name it with it
struct fake_runtime : ggml_cuda_leg_pool_runtime {
    size_t live = 0;
    size_t peak = 0;
    int    n_malloc = 0;
    int    n_free = 0;

    std::map<void *, size_t> allocs;
    uintptr_t next_ptr = 1;

    std::map<uint64_t, fake_graph> graphs;
    int    graphs_dropped = 0;
    int    graphs_captured = 0;
    bool   in_capture = false;
    uint64_t capture_key = 0;

    void * device_malloc(size_t size) override {
        void * ptr = (void *) (next_ptr++ << 16); // never dereferenced, just unique
        allocs[ptr] = size;
        live += size;
        peak = std::max(peak, live);
        n_malloc++;
        return ptr;
    }

    void device_free(void * ptr, size_t size) override {
        auto it = allocs.find(ptr);
        if (it == allocs.end() || it->second != size) {
            fprintf(stderr, "device_free of a buffer not allocated at this size: %p %zu\n", ptr, size);
            abort();
        }
        allocs.erase(it);
        live -= size;
        n_free++;
    }

    void on_released(void * ptr, size_t size) override {
        (void) size;
        for (auto it = graphs.begin(); it != graphs.end(); ) {
            const auto & refs = it->second.refs;
            if (std::find(refs.begin(), refs.end(), ptr) != refs.end()) {
                it = graphs.erase(it);
                graphs_dropped++;
            } else {
                ++it;
            }
        }
    }

    void note_use(void * ptr) override {
        if (!in_capture || ptr == nullptr) {
            return;
        }
        fake_graph & g = graphs[capture_key];
        g.key = capture_key;
        if (std::find(g.refs.begin(), g.refs.end(), ptr) == g.refs.end()) {
            g.refs.push_back(ptr);
        }
    }

    bool capturing() const override { return in_capture; }
    void prepare_retry() override {}
    void out_of_memory(size_t size) override {
        fprintf(stderr, "fake device out of memory: %zu bytes\n", size);
        abort();
    }

    void capture_begin(uint64_t key) {
        in_capture = true;
        capture_key = key;
        graphs[key].key = key;
        graphs[key].refs.clear();
        graphs_captured++;
    }

    void capture_end() { in_capture = false; }
};

// one pool allocation held until the guard dies, as ggml_cuda_pool_alloc does
struct alloc_guard {
    ggml_cuda_leg_pool & pool;
    void * ptr = nullptr;
    size_t size = 0;

    alloc_guard(ggml_cuda_leg_pool & pool, size_t bytes) : pool(pool) {
        ptr = pool.alloc(bytes, &size);
    }
    ~alloc_guard() {
        pool.free(ptr, size);
    }
    alloc_guard(const alloc_guard &) = delete;
};

// the efficiency loop of launch_fattn (fattn-common.cuh): parallel blocks for the non-stream-K path
static int choose_parallel_blocks(int ntiles_kv, int ntiles_dst, int blocks_per_wave, int max_blocks_per_sm) {
    int parallel_blocks = std::min(max_blocks_per_sm, ntiles_kv);
    int nwaves_best = 0;
    int efficiency_percent_best = 0;
    for (int p = parallel_blocks; p <= ntiles_kv; ++p) {
        const int nblocks_total = ntiles_dst * p;
        const int nwaves = (nblocks_total + blocks_per_wave - 1) / blocks_per_wave;
        const int efficiency_percent = 100 * nblocks_total / (nwaves * blocks_per_wave);
        if (efficiency_percent_best >= 95 && nwaves > nwaves_best) {
            break;
        }
        if (efficiency_percent > efficiency_percent_best) {
            nwaves_best = nwaves;
            efficiency_percent_best = efficiency_percent;
            parallel_blocks = p;
        }
    }
    return parallel_blocks;
}

// model-sized constants of one attention launch (a 4096-wide, 8:1 GQA model, decode verify or a prefill chunk)
struct attn_shape {
    int     ncols1 = 8;
    int     n_head = 32;
    int     n_head_kv = 4;
    int     n_stream = 1;
    int     max_blocks_per_sm = 2;
    int     nsm = 64;
    int     nbatch_fa = 128;
    int64_t n_kv_max_query = 2048;
    int32_t scan_env_chunks = 4;
};

struct attn_alloc {
    size_t kv_max = 0;
    size_t dst_tmp = 0;
    size_t dst_tmp_meta = 0;
};

// the device bytes one launch_fattn takes from the pool (non-stream-K path)
static attn_alloc attn_launch_sizes(const attn_shape & s, int64_t depth, int tokens, int64_t depth_max, bool sparse) {
    const ggml_cuda_attn_limits lim = { depth, depth_max };
    attn_alloc a;

    if (sparse) {
        const int64_t n_kv_max = std::min<int64_t>(depth, int64_t(s.ncols1) * s.n_kv_max_query); // the rows the kernel reads
        (void) n_kv_max;
        const int64_t rows_alloc = ggml_cuda_attn_kv_max_rows(lim, s.n_kv_max_query, s.ncols1);
        const size_t  n_lists = size_t((tokens + s.ncols1 - 1) / s.ncols1);
        const int32_t n_chunks = ggml_cuda_attn_scan_chunks_for(lim, s.scan_env_chunks, depth, tokens);
        a.kv_max = ggml_cuda_attn_kv_max_elems(rows_alloc, n_lists, n_chunks) * sizeof(int32_t);
    }

    const int ntiles_x = (tokens + s.ncols1 - 1) / s.ncols1;
    const int gqa_ratio = s.n_head / s.n_head_kv;
    const int ntiles_z_gqa = (gqa_ratio + s.ncols1 - 1) / s.ncols1; // ncols2 = ncols1 here
    const int ntiles_dst = ntiles_x * ntiles_z_gqa * s.n_head_kv * s.n_stream;
    const int ntiles_kv = int((depth + s.nbatch_fa - 1) / s.nbatch_fa);
    const int blocks_per_wave = s.nsm * s.max_blocks_per_sm;

    const int parallel_blocks = choose_parallel_blocks(ntiles_kv, ntiles_dst, blocks_per_wave, s.max_blocks_per_sm);
    const int blocks_alloc = ggml_cuda_attn_parallel_blocks_max(lim, parallel_blocks, ntiles_dst,
            blocks_per_wave, s.max_blocks_per_sm, s.nbatch_fa);
    if (blocks_alloc > 1) {
        const size_t head_dim  = 128;
        const size_t kqv_elems = head_dim * s.n_head * size_t(tokens) * s.n_stream;
        const size_t kqv_rows  = size_t(tokens) * s.n_head * s.n_stream;
        a.dst_tmp      = ggml_cuda_attn_dst_tmp_elems(blocks_alloc, kqv_elems) * sizeof(float);
        a.dst_tmp_meta = ggml_cuda_attn_dst_tmp_meta_elems(blocks_alloc, kqv_rows) * sizeof(float) * 2;
    }
    return a;
}

// one compute of `tokens` rows (decode width or prefill chunk) at KV depth `depth`: the attention temporaries,
// and a prefill-sized node scratch the way a MUL_MAT output class is taken from the same pool
static void run_step(fake_runtime & rt, ggml_cuda_leg_pool & pool, const attn_shape & s,
        int64_t depth, int tokens, int64_t depth_max, bool sparse, uint64_t graph_key) {
    rt.capture_begin(graph_key);
    {
        const attn_alloc a = attn_launch_sizes(s, depth, tokens, depth_max, sparse);
        alloc_guard kv_max(pool, std::max<size_t>(a.kv_max, 1));
        alloc_guard dst_tmp(pool, std::max<size_t>(a.dst_tmp, 1));
        alloc_guard dst_tmp_meta(pool, std::max<size_t>(a.dst_tmp_meta, 1));
        // a node's float scratch, proportional to the token count (grows with the prompt chunk)
        alloc_guard node_scratch(pool, size_t(tokens) * 4096 * 4);
    }
    rt.capture_end();
    pool.flush(); // the capture closed: releases it held wait no longer
}

int main() {
    int fail = 0;
    const attn_shape s;
    const int64_t depth_max = 32768;
    const int widths[] = { 1, 2, 3, 4, 5 };

    // 0. a class holds its request with at most 1/16 (6.25%) over it, so the rounding waste of a working set of
    //    classes is half what 1/8 granularity cost
    for (size_t v = 1; v <= 512 * MiB; v = v * 3 / 2 + 1) {
        const size_t cls = ggml_cuda_leg_pool::size_class(v);
        if (cls < v || cls - v > std::max<size_t>(256, v / 16) + 256) {
            fprintf(stderr, "FAIL: class of %zu is %zu, more than 1/16 over the request\n", v, cls);
            fail = 1;
        }
    }

    // 1. warm-up at the widest shapes (a 2048-token prefill chunk and every verify width), then traffic with
    //    growing KV depths and varying chunk sizes up to those widths
    {
        fake_runtime rt;
        ggml_cuda_leg_pool pool(rt);

        // warm-up: widest prefill and every decode width, at shallow KV depth
        run_step(rt, pool, s, 16, 2048, depth_max, true, 1000);
        for (int w : widths) {
            run_step(rt, pool, s, 16, w, depth_max, true, 2000 + uint64_t(w));
        }
        const size_t retained_warm = rt.live;
        const int    dropped_warm  = rt.graphs_dropped;

        size_t retained_max = retained_warm;
        int    depth_peak = 0;
        for (int r = 0; r < 120; r++) {
            // KV depth grows across the run from the warm-up's 16 to the deepest the cache holds
            const int64_t depth = 16 + (depth_max - 16) * (r + 1) / 120;
            depth_peak = (int) depth;
            // a prefill chunk whose token count moves within the warm-up width
            const int prefill_tokens = 512 + 256 * (r % 7);
            run_step(rt, pool, s, depth, prefill_tokens, depth_max, true, 1000);
            for (int k = 0; k < 4; k++) {
                run_step(rt, pool, s, depth, widths[(r + k) % 5], depth_max, true, 2000 + uint64_t((r + k) % 5));
            }
            retained_max = std::max(retained_max, rt.live);
        }

        printf("test-cuda-pool: depth %d..%d, retained warm %.1f MiB, max after warm-up %.1f MiB (pool allocs %zu, "
               "reused %zu, releases %zu), graphs dropped after warm-up %d\n",
              16, depth_peak, retained_warm / double(MiB), retained_max / double(MiB),
              pool.n_alloc, pool.n_reused, pool.n_released, rt.graphs_dropped - dropped_warm);

        if (retained_max > retained_warm) {
            fprintf(stderr, "FAIL: retained device bytes grew %.1f -> %.1f MiB after warm-up over growing KV depths\n",
                    retained_warm / double(MiB), retained_max / double(MiB));
            fail = 1;
        }
        if (rt.graphs_dropped != dropped_warm) {
            fprintf(stderr, "FAIL: %d captured graphs were dropped after warm-up\n", rt.graphs_dropped - dropped_warm);
            fail = 1;
        }
        // one class per role at its widest: no sum over the 120 depths
        const attn_alloc widest = attn_launch_sizes(s, 16, 2048, depth_max, true);
        const size_t widest_sum = widest.kv_max + widest.dst_tmp + widest.dst_tmp_meta + size_t(2048) * 4096 * 4;
        if (retained_warm > 2 * widest_sum + 4096) {
            fprintf(stderr, "FAIL: warm-up retained %.1f MiB, more than twice the widest step's %.1f MiB\n",
                    retained_warm / double(MiB), widest_sum / double(MiB));
            fail = 1;
        }
    }

    // 2a. a captured graph naming a buffer goes only when that buffer is released; one naming a live buffer stays
    {
        fake_runtime rt;
        ggml_cuda_leg_pool pool(rt);

        {
            rt.capture_begin(1);
            {
                alloc_guard g(pool, 4 * MiB);
            } // freed to the cache while capturing: graph 1 names the 4 MiB buffer
            rt.capture_end();
        }

        void * live_ptr = nullptr;
        size_t live_size = 0;
        rt.capture_begin(2);
        live_ptr = pool.alloc(8 * MiB, &live_size); // a larger class releases the cached 4 MiB
        rt.capture_end();
        pool.flush();

        void * big_ptr = pool.alloc(200 * MiB + 1234, &live_size); // releases the cached 8 MiB, not the live 8 MiB
        if (rt.graphs.find(1) != rt.graphs.end()) {
            fprintf(stderr, "FAIL: a graph naming the released 4 MiB buffer was not dropped\n");
            fail = 1;
        }
        if (rt.graphs.find(2) == rt.graphs.end()) {
            fprintf(stderr, "FAIL: a graph naming a live buffer was dropped\n");
            fail = 1;
        }
        (void) live_ptr;
        (void) big_ptr;
    }

    // 2b. growing requests with no warm-up: retained must track the largest request, not their sum
    {
        fake_runtime rt;
        ggml_cuda_leg_pool pool(rt);

        size_t largest = 0;
        size_t retained_max = 0;
        for (int i = 1; i <= 64; i++) {
            const size_t bytes = size_t(i) * MiB + size_t(i) * 1234;
            largest = std::max(largest, bytes);
            alloc_guard g(pool, bytes);
            retained_max = std::max(retained_max, rt.live);
        }
        printf("test-cuda-pool: 64 growing requests, largest %.1f MiB, retained max %.1f MiB (allocs %zu, releases %zu)\n",
               largest / double(MiB), retained_max / double(MiB), pool.n_alloc, pool.n_released);
        if (retained_max > 2 * largest + 256) {
            fprintf(stderr, "FAIL: retained %.1f MiB for a largest request of %.1f MiB\n",
                    retained_max / double(MiB), largest / double(MiB));
            fail = 1;
        }
    }

    return fail;
}

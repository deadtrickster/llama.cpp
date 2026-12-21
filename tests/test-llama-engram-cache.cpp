// [engram-direct] the row cache serves exactly the table's bytes, and a get_rows over its slots gives the same
// floats as a get_rows over the table, for both I/O engines, under eviction and with both PLE row geometries.

#include "llama-engram-cache.h"

#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <chrono>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

static int n_fail = 0;

#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); ++n_fail; } } while (0)

struct table_file {
    std::string path;
    std::vector<uint8_t> bytes; // the table rows
    size_t offs = 0;
    size_t row_bytes = 0;
    int64_t n_rows = 0;
    int64_t ne0 = 0;
};

// Q8_0 rows with finite scales, behind an unaligned header
static table_file make_table(const std::string & dir, int64_t ne0, int64_t n_rows, size_t offs, uint32_t seed) {
    table_file t;
    t.path = dir + "/engram-cache-test-" + std::to_string(getpid()) + "-" + std::to_string(ne0) + ".bin";
    t.offs = offs;
    t.ne0 = ne0;
    t.n_rows = n_rows;
    t.row_bytes = ggml_row_size(GGML_TYPE_Q8_0, ne0);
    t.bytes.resize(t.row_bytes * n_rows);
    std::mt19937 rng(seed);
    std::vector<float> f(ne0);
    std::uniform_real_distribution<float> u(-2.0f, 2.0f);
    for (int64_t r = 0; r < n_rows; ++r) {
        for (auto & x : f) {
            x = u(rng);
        }
        ggml_quantize_chunk(GGML_TYPE_Q8_0, f.data(), t.bytes.data() + r * t.row_bytes, 0, 1, ne0, nullptr);
    }
    FILE * fp = fopen(t.path.c_str(), "wb");
    if (!fp) {
        fprintf(stderr, "cannot create %s\n", t.path.c_str());
        exit(1);
    }
    std::vector<uint8_t> head(offs, 0xAB);
    fwrite(head.data(), 1, head.size(), fp);
    fwrite(t.bytes.data(), 1, t.bytes.size(), fp);
    std::vector<uint8_t> tail(333, 0xCD); // the table does not end at the end of the file
    fwrite(tail.data(), 1, tail.size(), fp);
    fflush(fp);
    fsync(fileno(fp));
    fclose(fp);
    const int fd = open(t.path.c_str(), O_RDONLY);
    posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    close(fd);
    return t;
}

static size_t pages_cached(const std::string & path) {
    const int fd = open(path.c_str(), O_RDONLY);
    const off_t sz = lseek(fd, 0, SEEK_END);
    void * m = mmap(nullptr, sz, PROT_READ, MAP_SHARED, fd, 0);
    const size_t pg = 4096, n = (sz + pg - 1) / pg;
    std::vector<unsigned char> v(n);
    mincore(m, sz, v.data());
    size_t c = 0;
    for (auto x : v) {
        c += x & 1;
    }
    munmap(m, sz);
    close(fd);
    return c;
}

// get_rows over (data, n rows) with ids, on the CPU backend, as F32
static std::vector<float> get_rows(const uint8_t * data, int64_t ne0, int64_t n, const std::vector<int32_t> & ids) {
    ggml_init_params ip = { 64 * 1024 * 1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    ggml_init_params tp = { ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx_t = ggml_init(tp); // the table wraps data, no copy
    ggml_tensor * t = ggml_new_tensor_2d(ctx_t, GGML_TYPE_Q8_0, ne0, n);
    t->data = const_cast<uint8_t *>(data); // read only
    ggml_tensor * i = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) ids.size());
    memcpy(i->data, ids.data(), ids.size() * sizeof(int32_t));
    ggml_tensor * out = ggml_get_rows(ctx, t, i);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_graph_compute_with_ctx(ctx, gf, 2);
    std::vector<float> res((const float *) out->data, (const float *) out->data + ggml_nelements(out));
    ggml_free(ctx);
    ggml_free(ctx_t);
    return res;
}

static void run(const table_file & t, int io, int64_t n_cache, int bulk_pct, uint32_t seed) {
    llama_engram_cache_params p;
    p.path      = t.path;
    p.base_offs = t.offs;
    p.row_bytes = t.row_bytes;
    p.n_rows    = t.n_rows;
    p.n_cache   = n_cache;
    p.n_batch   = 6000;
    p.bulk_pct  = bulk_pct;
    p.io        = io;
    p.qd        = 32;
    p.n_threads = 8;
    auto c = llama_engram_cache::create(p);
    if (!c) {
        CHECK(false, "create failed for %s", t.path.c_str());
        return;
    }
    const char * name = c->io_name();
    if (io == 1 && strcmp(name, "io_uring") != 0) {
        printf("  io_uring unavailable here, ran %s\n", name);
    }

    std::mt19937 rng(seed);
    std::vector<int32_t> prev_rows, prev_slots;
    int n_bad = 0, n_bad_prev = 0, n_bad_f = 0;
    for (int it = 0; it < 300; ++it) {
        const size_t n = 1 + rng() % 6000;
        std::vector<int32_t> rows(n);
        for (size_t i = 0; i < n; ++i) {
            const uint32_t k = rng() % 10;
            if (k == 0 && i > 0) {
                rows[i] = rows[i - 1]; // duplicate
            } else if (k == 1 && i > 0) {
                rows[i] = std::min<int32_t>(rows[i - 1] + 1, (int32_t) t.n_rows - 1); // adjacent
            } else if (k == 2 && !prev_rows.empty()) {
                rows[i] = prev_rows[rng() % prev_rows.size()]; // a hit
            } else if (k == 3) {
                rows[i] = (int32_t) (t.n_rows - 1 - rng() % 3); // the last rows, near the end of the file
            } else {
                rows[i] = (int32_t) (rng() % t.n_rows);
            }
        }
        std::vector<int32_t> slots = rows;
        const bool bulk = rng() % 2;
        if (rng() % 2) {
            // announced ahead, as llama_ple_hint does: read on the warm worker, the map may catch it mid-read
            c->warm(rows.data(), n);
            c->launch();
            if (rng() % 2) {
                std::this_thread::sleep_for(std::chrono::microseconds(rng() % 2000));
            }
        }
        c->map(slots.data(), n, bulk);
        for (size_t i = 0; i < n; ++i) {
            if (memcmp(c->data() + (size_t) slots[i] * t.row_bytes, t.bytes.data() + (size_t) rows[i] * t.row_bytes, t.row_bytes) != 0) {
                ++n_bad;
            }
        }
        // the previous batch's slots must still hold its rows
        for (size_t i = 0; i < prev_rows.size(); ++i) {
            if (memcmp(c->data() + (size_t) prev_slots[i] * t.row_bytes, t.bytes.data() + (size_t) prev_rows[i] * t.row_bytes, t.row_bytes) != 0) {
                ++n_bad_prev;
            }
        }
        if (it % 25 == 0) {
            const auto a = get_rows(t.bytes.data(), t.ne0, t.n_rows, rows);
            const auto b = get_rows(c->data(), t.ne0, c->n_slots(), slots);
            n_bad_f += a.size() != b.size() || memcmp(a.data(), b.data(), a.size() * sizeof(float)) != 0;
        }
        prev_rows  = rows;
        prev_slots = slots;
    }
    const auto st = c->stats();
    printf("  %-8s ne0 %3lld cache %6lld bulk %3d%%: %llu ids, %.1f%% hit, %llu rows in %llu reads, %llu evicted, %lld resident\n",
            name, (long long) t.ne0, (long long) n_cache, bulk_pct, (unsigned long long) st.ids, 100.0 * st.hits / st.ids,
            (unsigned long long) st.misses, (unsigned long long) st.reads, (unsigned long long) st.evictions, (long long) st.resident);
    CHECK(n_bad == 0, "%d rows differ from the table", n_bad);
    CHECK(n_bad_prev == 0, "%d rows of the previous batch were overwritten", n_bad_prev);
    CHECK(n_bad_f == 0, "%d get_rows outputs differ from the table's", n_bad_f);
    CHECK(st.resident <= std::max<int64_t>(n_cache, 0) + 4 * 6000, "resident %lld over the bound", (long long) st.resident);
}

// a prefill streams more rows than the cache holds; the decode working set stays resident
static void demand_first(const table_file & t, int io) {
    llama_engram_cache_params p;
    p.path = t.path; p.base_offs = t.offs; p.row_bytes = t.row_bytes; p.n_rows = t.n_rows;
    p.n_cache = 4000; p.n_batch = 3000; p.bulk_pct = 25; p.io = io; p.qd = 32; p.n_threads = 4;
    auto c = llama_engram_cache::create(p);
    std::mt19937 rng(7);
    std::vector<int32_t> work(600);
    for (auto & r : work) {
        r = (int32_t) (rng() % t.n_rows);
    }
    std::vector<int32_t> s = work;
    c->map(s.data(), s.size(), false);
    for (int it = 0; it < 20; ++it) {
        std::vector<int32_t> pf(3000);
        for (auto & r : pf) {
            r = (int32_t) (rng() % t.n_rows);
        }
        c->map(pf.data(), pf.size(), true);
    }
    const auto before = c->stats();
    s = work;
    c->map(s.data(), s.size(), false);
    const auto after = c->stats();
    printf("  demand-first %s: %llu of %zu decode rows re-read after 60000 prefill rows\n", c->io_name(),
            (unsigned long long) (after.misses - before.misses), work.size());
    CHECK(after.misses == before.misses, "the prefill evicted %llu decode rows", (unsigned long long) (after.misses - before.misses));
    CHECK(after.resident <= 4000 + 3000, "resident %lld", (long long) after.resident);
}

// rows warmed ahead are hits when their batch maps, and hold the file's bytes
static void warm_ahead(const table_file & t) {
    llama_engram_cache_params p;
    p.path = t.path; p.base_offs = t.offs; p.row_bytes = t.row_bytes; p.n_rows = t.n_rows;
    p.n_cache = 100000; p.n_batch = 4000; p.io = 1; p.qd = 32; p.n_threads = 4;
    auto c = llama_engram_cache::create(p);
    std::mt19937 rng(9);
    std::vector<int32_t> rows(4000);
    for (auto & r : rows) {
        r = (int32_t) (rng() % t.n_rows);
    }
    c->warm(rows.data(), rows.size());
    c->launch();
    for (int i = 0; i < 2000 && c->stats().warmed == 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    const auto before = c->stats();
    std::vector<int32_t> s = rows;
    c->map(s.data(), s.size(), true);
    const auto after = c->stats();
    int bad = 0;
    for (size_t i = 0; i < rows.size(); ++i) {
        bad += memcmp(c->data() + (size_t) s[i] * t.row_bytes, t.bytes.data() + (size_t) rows[i] * t.row_bytes, t.row_bytes) != 0;
    }
    printf("  warm ahead %s: %llu rows warmed, %llu of %zu ids read by the map\n", c->io_name(),
            (unsigned long long) after.warmed, (unsigned long long) (after.misses - before.misses), rows.size());
    CHECK(bad == 0, "%d warmed rows differ from the table", bad);
    CHECK(after.warmed > 0 && after.misses == before.misses, "the map read %llu rows the warm had", (unsigned long long) (after.misses - before.misses));
}

int main() {
    const char * d = getenv("LLAMA_TEST_TMPDIR");
    const std::string dir = d ? d : ".";

    // DeepSeek V4.1 Engram rows (Q8_0 x 256 = 272 bytes) and qwen4exp PLE rows (Q8_0 x 160 = 170 bytes)
    const table_file t1 = make_table(dir, 256, 100000, 192 + 4096 * 3 + 77, 1);
    const table_file t2 = make_table(dir, 160, 150000, 5000, 2);

    for (const table_file * t : { &t1, &t2 }) {
        for (int io : { 1, 2 }) {
            run(*t, io, 0, 25, 11);
            run(*t, io, 3000, 25, 12);
            run(*t, io, 50000, 0, 13);
            run(*t, io, 524288, 100, 14);
        }
        warm_ahead(*t);
        demand_first(*t, 1);
        demand_first(*t, 2);
        const size_t pc = pages_cached(t->path);
        printf("  page cache after direct reads of %s: %zu pages\n", t->path.c_str(), pc);
        CHECK(pc <= 4, "the table is in the page cache: %zu pages", pc);
    }

    unlink(t1.path.c_str());
    unlink(t2.path.c_str());
    printf("%s\n", n_fail == 0 ? "OK" : "FAILED");
    return n_fail == 0 ? 0 : 1;
}

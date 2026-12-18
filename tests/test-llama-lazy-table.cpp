#include "testing.h"

#include "../src/llama-lazy-table.h"

#include "ggml.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <vector>

#ifdef __linux__
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

static uint8_t test_byte(size_t offset) {
    uint64_t value = offset;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return static_cast<uint8_t>(value ^ (value >> 31));
}

// a Q8_0 table of 256-wide rows (272 bytes, as DeepSeek V4.1's Engram table) at an offset that is not page aligned
static constexpr int64_t n_embd = 256;
static constexpr int64_t n_rows = 200000;
static constexpr size_t  t_offs = 3*4096 + 3136;

struct fixture {
    std::string     path;
    ggml_context  * ctx = nullptr;
    ggml_tensor   * t   = nullptr;
    size_t          size = 0;

    fixture() {
        path = (std::filesystem::temp_directory_path() / ("test-llama-lazy-table-" + std::to_string(getpid()) + ".bin")).string();
        ggml_init_params params = { ggml_tensor_overhead()*4, nullptr, true };
        ctx  = ggml_init(params);
        t    = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, n_embd, n_rows);
        size = ggml_nbytes(t);

        std::vector<uint8_t> buf(t_offs + size + 777);
        for (size_t i = 0; i < buf.size(); ++i) {
            buf[i] = test_byte(i);
        }
        std::ofstream(path, std::ios::binary).write((const char *) buf.data(), buf.size());
#ifdef __linux__
        // the write left the file in the page cache; start from a cold cache so residency counts mean something
        const int fd = open(path.c_str(), O_RDONLY);
        fdatasync(fd);
        posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        close(fd);
#endif
    }

    ~fixture() {
        ggml_free(ctx);
        std::filesystem::remove(path);
    }

    bool row_ok(int32_t r) const {
        const size_t row = t->nb[1];
        const auto * p = (const uint8_t *) t->data + (size_t) r*row;
        for (size_t i = 0; i < ggml_row_size(t->type, n_embd); ++i) {
            if (p[i] != test_byte(t_offs + (size_t) r*row + i)) {
                return false;
            }
        }
        return true;
    }

#ifdef __linux__
    // pages of the table range that sit in the page cache
    size_t cached_pages() const {
        const int fd = open(path.c_str(), O_RDONLY);
        const size_t len = t_offs + size;
        void * addr = mmap(nullptr, len, PROT_READ, MAP_SHARED, fd, 0);
        const size_t page = (size_t) sysconf(_SC_PAGESIZE);
        std::vector<unsigned char> vec((len + page - 1)/page);
        mincore(addr, len, vec.data());
        size_t n = 0;
        for (size_t i = t_offs/page; i < vec.size(); ++i) {
            n += vec[i] & 1;
        }
        munmap(addr, len);
        close(fd);
        return n;
    }
#endif
};

static void fill_and_check(testing & t, fixture & f, llama_lazy_table & table, int n_iter, uint32_t seed) {
    std::mt19937 rng(seed);
    int bad = 0;
    for (int it = 0; it < n_iter; ++it) {
        // ubatch-sized sets with duplicates and some adjacent rows, as hashed n-gram ids give
        std::vector<int32_t> rows(1 + rng() % 3000);
        for (auto & r : rows) {
            r = rng() % 8 == 0 && &r != rows.data() ? std::min<int32_t>((&r)[-1] + 1, n_rows - 1) : (int32_t) (rng() % n_rows);
        }
        rows.push_back(rows[0]);
        rows.push_back(0);
        rows.push_back(n_rows - 1);
        table.fill(rows.data(), rows.size());
        for (const int32_t r : rows) {
            bad += !f.row_ok(r);
        }
    }
    t.assert_equal("rows that read back wrong", 0, bad);
}

#ifdef __linux__
static void check_direct(testing & t, size_t mib) {
    fixture f;
    setenv("LLAMA_LAZY_DIRECT_MIB", std::to_string(mib).c_str(), 1);
    auto table = llama_lazy_table::create_direct(f.path, t_offs, f.size, "test");
    if (!table) {
        t.skip("no direct I/O on " + f.path);
        return;
    }
    t.assert_true("the mirror keeps the file offset's alignment", ((uintptr_t) table->mirror() & 4095) == (t_offs & 4095));
    f.t->data = table->mirror();
    table->attach(f.t, f.t->data);

    fill_and_check(t, f, *table, 200, 42);
    t.assert_true("fill finds the table through the registry", llama_lazy_table_fill(f.t, std::vector<int32_t>{ 1, 2, 3 }.data(), 3));
    t.assert_true("rows filled through the registry read back", f.row_ok(1) && f.row_ok(2) && f.row_ok(3));
    t.assert_equal("table pages in the page cache", (size_t) 0, f.cached_pages());

    table.reset();
    t.assert_true("a dropped table leaves the registry", !llama_lazy_table_fill(f.t, std::vector<int32_t>{ 1 }.data(), 1));
}

static bool row_zero(const fixture & f, int32_t r) {
    const auto * p = (const uint8_t *) f.t->data + (size_t) r*f.t->nb[1];
    return std::all_of(p, p + ggml_row_size(f.t->type, n_embd), [](uint8_t b) { return b == 0; });
}

// with no cache, a fill evicts the previous fill of its own thread, but keeps the last fill of another thread
static void check_direct_threads(testing & t) {
    fixture f;
    setenv("LLAMA_LAZY_DIRECT_MIB", "0", 1);
    auto table = llama_lazy_table::create_direct(f.path, t_offs, f.size, "test");
    if (!table) {
        t.skip("no direct I/O on " + f.path);
        return;
    }
    f.t->data = table->mirror();
    table->attach(f.t, f.t->data);

    // rows far apart, so no two share a page
    const std::vector<int32_t> a1 = { 1000, 21000 }, a2 = { 41000, 61000 }, b = { 81000, 101000 };
    table->fill(a1.data(), a1.size());
    table->fill(a2.data(), a2.size());
    t.assert_true("a fill evicts its own thread's previous rows", row_zero(f, a1[0]) && row_zero(f, a1[1]));
    t.assert_true("and reads its own", f.row_ok(a2[0]) && f.row_ok(a2[1]));

    std::thread([&]() { table->fill(b.data(), b.size()); }).join();
    table->fill(a1.data(), a1.size());
    t.assert_true("a fill keeps another thread's last rows", f.row_ok(b[0]) && f.row_ok(b[1]));
    t.assert_true("and reads its own again after eviction", f.row_ok(a1[0]) && f.row_ok(a1[1]));
}

static void check_drop(testing & t, size_t mib) {
    fixture f;
    setenv("LLAMA_LAZY_DIRECT_MIB", std::to_string(mib).c_str(), 1);
    const int fd = open(f.path.c_str(), O_RDONLY);
    const size_t len = t_offs + f.size;
    void * addr = mmap(nullptr, len, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);

    auto table = llama_lazy_table::create_drop(f.path, t_offs, f.size, "test");
    t.assert_true("drop table created", table != nullptr);
    t.assert_true("drop keeps the mapping", table->mirror() == nullptr);
    f.t->data = (uint8_t *) addr + t_offs;
    table->attach(f.t, f.t->data);

    fill_and_check(t, f, *table, 200, 7);
    // the last fill touched at most ~3000 rows of one or two pages each, and only those stay
    const size_t cached = f.cached_pages();
    const size_t limit  = std::max<size_t>(mib*256, 2*3003) + 64;
    t.out << t.indent() << "table pages in the page cache: " << cached << " (limit " << limit << ")\n";
    t.assert_true("the page cache holds no more than the budget", cached <= limit);
    table.reset();
    munmap(addr, len);
}
#endif

int main() {
    testing t;
#ifdef __linux__
    t.test("direct, 256 MiB cache", [](testing & t) { check_direct(t, 256); });
    t.test("direct, evicting every fill", [](testing & t) { check_direct(t, 0); });
    t.test("direct, eviction across threads", [](testing & t) { check_direct_threads(t); });
    t.test("drop, 4 MiB budget", [](testing & t) { check_drop(t, 4); });
    t.test("drop, evicting every fill", [](testing & t) { check_drop(t, 0); });
#endif
    return t.summary();
}

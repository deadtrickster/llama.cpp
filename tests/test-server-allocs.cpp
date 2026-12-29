// Serving-path allocation counts: each case warms its path up, then runs it again and wants 0 heap allocations,
// with output byte-identical to what the path wrote before.
#include "../tools/server/server-slot-sched.h"

#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>
#include <ostream>
#include <string>
#include <vector>

#include <unistd.h>

#if defined(__GLIBC__) && !defined(__SANITIZE_ADDRESS__)
#define TEST_COUNT_ALLOCS
extern "C" {
void * __libc_malloc(size_t);
void * __libc_calloc(size_t, size_t);
void * __libc_realloc(void *, size_t);
void * __libc_memalign(size_t, size_t);
}
static std::atomic<long> n_allocs{ 0 };
extern "C" void * malloc(size_t n) { n_allocs++; return __libc_malloc(n); }
extern "C" void * calloc(size_t a, size_t b) { n_allocs++; return __libc_calloc(a, b); }
extern "C" void * realloc(void * p, size_t n) { n_allocs++; return __libc_realloc(p, n); }
extern "C" void * aligned_alloc(size_t al, size_t n) { n_allocs++; return __libc_memalign(al, n); }
extern "C" void * memalign(size_t al, size_t n) { n_allocs++; return __libc_memalign(al, n); }
extern "C" int posix_memalign(void ** p, size_t al, size_t n) {
    n_allocs++;
    *p = __libc_memalign(al, n);
    return *p ? 0 : ENOMEM;
}
#endif

static long allocs() {
#ifdef TEST_COUNT_ALLOCS
    return n_allocs.load();
#else
    return 0;
#endif
}

static int n_fail = 0;

static void check(bool ok, const char * what) {
    printf("%s: %s\n", ok ? "ok  " : "FAIL", what);
    n_fail += ok ? 0 : 1;
}

static std::string slurp(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

// a record through l2_write_durable: the 8 MiB block buffer, the .tmp name, rename and directory sync
static void test_l2_write_durable(const std::string & dir) {
    std::vector<char> payload(3 * CACHE_DIRECT_BUF_CAP / 2 + 12345);
    for (size_t i = 0; i < payload.size(); ++i) {
        payload[i] = (char) (i * 2654435761u >> 13);
    }
    const std::string path = dir + "/record-with-a-name-longer-than-sso.bin";
    std::string       err;
    err.reserve(256);
    const auto body = [&](std::ostream & f) {
        f.write(payload.data(), (std::streamsize) payload.size());
        return f.good();
    };
    const std::function<bool(std::ostream &)> fn = body;
    for (bool direct : { false, true }) {
        check(l2_write_durable(path, direct, err, fn), "warm-up write");
        const long a0 = allocs();
        bool       ok = true;
        for (int i = 0; i < 16; ++i) {
            ok = ok && l2_write_durable(path, direct, err, fn);
        }
        const long n = allocs() - a0;
        printf("l2_write_durable direct=%d: %ld allocations in 16 writes after warm-up\n", (int) direct, n);
        check(ok, "writes succeed");
#ifdef TEST_COUNT_ALLOCS
        check(n == 0, "l2_write_durable allocates nothing after warm-up");
#endif
        const std::string got = slurp(path);
        check(got.size() == payload.size() && memcmp(got.data(), payload.data(), payload.size()) == 0,
              "record bytes identical to the payload");
        check(access((path + ".tmp").c_str(), F_OK) != 0, "no .tmp left behind");
    }
    unlink(path.c_str());
}

// the bounce a restore reads its blocks through, and the buffer of a record write: taken and given back
static void test_direct_bufs() {
    uint8_t * a = cache_direct_buf_take();
    uint8_t * b = cache_direct_buf_take();
    cache_direct_buf_give(a);
    cache_direct_buf_give(b);
    const long a0 = allocs();
    bool       ok = true;
    for (int i = 0; i < 64; ++i) {
        uint8_t * x = cache_direct_buf_take();
        uint8_t * y = cache_direct_buf_take();
        ok = ok && x != nullptr && y != nullptr && x != y && ((uintptr_t) x % 4096) == 0;
        cache_direct_buf_give(y);
        cache_direct_buf_give(x);
    }
    const long n = allocs() - a0;
    printf("direct buffers: %ld allocations in 64 rounds of two readers after warm-up\n", n);
    check(ok, "two distinct aligned buffers per round");
#ifdef TEST_COUNT_ALLOCS
    check(n == 0, "the direct buffer pool allocates nothing after warm-up");
#endif
}

int main(int argc, char ** argv) {
    std::string dir = argc > 1 ? argv[1] : "";
    if (dir.empty()) {
        char tmpl[] = "/tmp/test-server-allocs-XXXXXX";
        dir         = mkdtemp(tmpl) ? tmpl : ".";
    }
    test_direct_bufs();
    test_l2_write_durable(dir);
    if (argc <= 1) {
        rmdir(dir.c_str());
    }
    printf("%s\n", n_fail == 0 ? "ALL OK" : "FAILURES");
    return n_fail == 0 ? 0 : 1;
}

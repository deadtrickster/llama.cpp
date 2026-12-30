// The PLE row prefetch keeps at most a byte cap of queued jobs and spares, not a high-water mark of the
// largest job ever retired: a job bigger than the queue is not announced, and a retired job bigger than the
// spare cap is freed.
//
//   test-ple-prefetch-cap
//
// CPU only, no model.

#include "../src/llama-pread.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#endif

#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); return 1; } } while (0)

static const size_t MIB = 1024ull * 1024ull;

int main() {
    if (!llama_pread_rows::SUPPORTED) {
        printf("skip: pread is not available\n");
        return 77;
    }
    setenv("LLAMA_PLE_PREFETCH_SPARE_MIB", "16", 0);
    setenv("LLAMA_PLE_PREFETCH_JOBS_MIB", "64", 0);

    char path[] = "/tmp/pread-cap-XXXXXX";
#ifdef _WIN32
    (void) path;
    return 77;
#else
    const int fd = mkstemp(path);
    CHECK(fd != -1, "mkstemp failed");
    std::vector<uint8_t> row(256, 0); // F32 row of 64 elements
    CHECK(write(fd, row.data(), row.size()) == (ssize_t) row.size(), "write row");
    close(fd);
#endif

    llama_pread_rows src;
    CHECK(src.set_weight(path, GGML_TYPE_F32, 64, 0, 1), "set_weight failed");
    llama_pread_prefetch pf(src, 64, 4);

    // the documented bound is capped in bytes whatever n_pos is asked (a 512k-position announce is ~500 MB)
    const size_t bm = pf.bytes_max(512 * 1024);
    CHECK(bm <= 80 * MIB, "bytes_max(512k positions) is %zu B, the caps are 64 + 16 MiB", bm);

    // one 100k-position announce is ~102 MB of rows: more than the 64 MiB queue, so it is not queued
    auto announce = [&](int32_t seq, int32_t p0, int64_t n) {
        std::vector<int32_t> ids((size_t) n * 4, 0);
        pf.announce(seq, p0, ids, n);
    };
    announce(1, 0, 100000);
    CHECK(pf.jobs_bytes_now() <= 64 * MIB, "queued jobs hold %zu B after a 100k announce, cap is 64 MiB", pf.jobs_bytes_now());
    pf.launch();
    pf.release(1, 200000);
    CHECK(pf.spare_bytes_now() <= 16 * MIB, "spares hold %zu B after retiring the big job, cap is 16 MiB", pf.spare_bytes_now());

    // a job that fits the queue and the spare cap is kept, and the spare total stays capped
    announce(2, 0, 12000);
    CHECK(pf.jobs_bytes_now() <= 64 * MIB, "queued jobs hold %zu B, cap is 64 MiB", pf.jobs_bytes_now());
    pf.launch();
    pf.release(2, 20000);
    CHECK(pf.spare_bytes_now() <= 16 * MIB, "spares hold %zu B, cap is 16 MiB", pf.spare_bytes_now());

    unlink(path);
    printf("ok: prefetch caps hold (jobs %zu B, spares %zu B)\n", pf.jobs_bytes_now(), pf.spare_bytes_now());
    return 0;
}

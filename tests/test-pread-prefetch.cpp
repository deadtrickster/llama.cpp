// The PLE row prefetch under prefill ubatches and decode steps of two sequences: once warm, the main thread makes
// no allocation for a job (its rows, its ids, the job itself), and every take hands over the rows a synchronous
// gather would read.

#include "llama-impl.h"
#include "llama-pread.h"

#include "ggml.h"

#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

// llama-pread.cpp logs through libllama, which this test does not link
void llama_log_internal(ggml_log_level, const char *, ...) {}

static std::thread::id main_id;
static std::atomic<long> n_main { 0 };
static std::atomic<long> n_other { 0 };

void * operator new(size_t n) {
    (std::this_thread::get_id() == main_id ? n_main : n_other)++;
    void * p = std::malloc(n ? n : 1);
    if (!p) {
        throw std::bad_alloc();
    }
    return p;
}
void operator delete(void * p) noexcept { std::free(p); }
void operator delete(void * p, size_t) noexcept { std::free(p); }

constexpr int64_t NE0 = 64, N_PER_POS = 4, N_ROWS = 4096;

static void ids_of(int32_t seq, int32_t p0, int64_t n, std::vector<int32_t> & ids) {
    ids.resize((size_t) (n * N_PER_POS));
    for (int64_t k = 0; k < n * N_PER_POS; ++k) {
        ids[k] = (int32_t) (((p0 * N_PER_POS + k) * 2654435761u + (uint32_t) seq * 977u) % N_ROWS);
    }
}

int main() {
    main_id = std::this_thread::get_id();

    char path[] = "/tmp/test-pread-prefetch-XXXXXX";
    const int fd = mkstemp(path);
    if (fd == -1) {
        fprintf(stderr, "mkstemp failed\n");
        return 1;
    }
    {
        std::vector<float> table((size_t) (N_ROWS * NE0));
        for (size_t i = 0; i < table.size(); ++i) {
            table[i] = (float) i * 0.5f;
        }
        const ssize_t w = write(fd, table.data(), table.size() * sizeof(float));
        close(fd);
        if (w != (ssize_t) (table.size() * sizeof(float))) {
            fprintf(stderr, "write failed\n");
            unlink(path);
            return 1;
        }
    }

    bool ok = true;
    {
        llama_pread_rows rows;
        if (!rows.set_weight(path, GGML_TYPE_F32, NE0, 0, N_ROWS)) {
            fprintf(stderr, "set_weight failed\n");
            unlink(path);
            return 1;
        }
        llama_pread_prefetch pf(rows, NE0, N_PER_POS);

        std::vector<int32_t> ids, miss, pos;
        std::vector<float>   dst, ref;
        long main_warm = 0, other_warm = 0, n_jobs_warm = 0;
        int  n_direct = 0, n_takes = 0;

        // one ubatch of seq at [p0, p0 + n): its rows were announced and launched while the previous one ran
        auto ubatch = [&](int32_t seq, int32_t p0, int64_t n, int32_t next_p0, int64_t next_n) {
            ids_of(seq, p0, n, ids);
            pos.resize(n);
            for (int64_t k = 0; k < n; ++k) {
                pos[k] = p0 + (int32_t) k;
            }
            dst.resize(ids.size() * NE0);
            const float * direct = nullptr;
            int64_t t_wait = 0;
            pf.take(seq, pos.data(), n, ids.data(), dst.data(), miss, &direct, &t_wait);
            for (int32_t m : miss) {
                rows.gather_f32(ids.data() + (size_t) m * N_PER_POS, N_PER_POS, dst.data() + (size_t) m * N_PER_POS * NE0);
            }
            ref.resize(dst.size());
            rows.gather_f32(ids.data(), ids.size(), ref.data());
            const float * got = direct ? direct : dst.data();
            if (memcmp(got, ref.data(), ref.size() * sizeof(float)) != 0) {
                fprintf(stderr, "seq %d pos %d: prefetched rows differ from a synchronous gather\n", seq, p0);
                ok = false;
            }
            n_direct += direct != nullptr;
            n_takes++;
            pf.release(seq, p0 + (int32_t) n);
            if (next_n > 0) {
                ids_of(seq, next_p0, next_n, ids);
                pf.announce(seq, next_p0, ids, next_n);
            }
            pf.launch();
        };

        for (int round = 0; round < 6; round++) {
            const long m0 = n_main, o0 = n_other;
            // a prompt of 4 ubatches of 256 for each sequence, then 40 decode steps of 1..4 tokens
            for (int32_t seq = 0; seq < 2; seq++) {
                const int32_t base = round * 4096;
                ids_of(seq, base, 256, ids);
                pf.announce(seq, base, ids, 256);
                pf.launch();
                for (int u = 0; u < 4; u++) {
                    const int32_t p0 = base + u * 256;
                    ubatch(seq, p0, 256, p0 + 256, u < 3 ? 256 : 1);
                }
                int32_t p = base + 1024;
                for (int s = 0; s < 40; s++) {
                    const int64_t n = 1 + s % 4;
                    ubatch(seq, p, 1, p + 1, n);
                    p += 1;
                    ubatch(seq, p, n, p + (int32_t) n, s < 39 ? 1 : 0);
                    p += (int32_t) n;
                }
            }
            if (round >= 2) {
                main_warm  += n_main - m0;
                other_warm += n_other - o0;
                n_jobs_warm += 2 * (4 + 80);
            }
        }
        printf("%d takes, %d handed over without a copy\n", n_takes, n_direct);
        printf("after warm-up, per job: %.2f allocations on the main thread, %.2f on the gather threads\n",
                (double) main_warm / n_jobs_warm, (double) other_warm / n_jobs_warm);
        if (n_direct == 0) {
            fprintf(stderr, "no take found its rows prefetched, the test proves nothing\n");
            ok = false;
        }
        // std::thread allocates its state on the main thread, one per launched job
        if (main_warm > n_jobs_warm) {
            fprintf(stderr, "%ld main thread allocations for %ld jobs after warm-up, want at most one per job (its thread)\n",
                    main_warm, n_jobs_warm);
            ok = false;
        }
    }
    unlink(path);
    printf("%s\n", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}

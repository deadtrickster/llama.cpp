// [engram-direct] reader microbenchmark: batches of table rows gathered through mmap page faults (what the lazy
// table does), mmap with readahead advice first, or the row cache. Prints one TSV line per pass.
//
// bench-engram-cache --file F --offs O --row-bytes B [--rows N] --mode mmap|willneed|direct --tokens T
//     [--ids-per-token 48] [--batches K] [--passes P] [--threads 16] [--cache-rows C] [--bulk-pct 25] [--io uring|pool]
//     [--qd 128] [--ids FILE] [--cold] [--seed S] [--demand-tokens 32] [--gap-ms G] [--keepalive-ms K]
// --gap-ms: idle time before each batch, as between decode steps; not counted in the latency.
// --ids FILE: int32 row ids, ids-per-token per token, replayed instead of uniform random rows.

#include "llama-engram-cache.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static long long io_read_bytes() {
    FILE * f = fopen("/proc/self/io", "r");
    if (!f) {
        return -1;
    }
    char k[64];
    long long v, r = -1;
    while (fscanf(f, "%63s %lld", k, &v) == 2) {
        if (strcmp(k, "read_bytes:") == 0) {
            r = v;
        }
    }
    fclose(f);
    return r;
}

static long majflt() {
    rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    return ru.ru_majflt;
}

// copies rows [i0, i1) of the batch with n_threads, like the CPU get_rows splitting rows over threads
template <typename F>
static void par(size_t n, int n_threads, F f) {
    if (n_threads <= 1 || n < 64) {
        f(0, n);
        return;
    }
    std::vector<std::thread> th;
    const size_t per = (n + n_threads - 1) / n_threads;
    for (int t = 1; t < n_threads; ++t) {
        const size_t a = t * per, b = std::min(n, a + per);
        if (a < b) {
            th.emplace_back([=] { f(a, b); });
        }
    }
    f(0, std::min(n, per));
    for (auto & x : th) {
        x.join();
    }
}

int main(int argc, char ** argv) {
    std::string file, mode = "direct", io = "auto", ids_file;
    size_t offs = 0, row_bytes = 0;
    long long n_rows = 0, cache_rows = 524288;
    int tokens = 1, ids_per_token = 48, batches = 200, passes = 1, threads = 16, bulk_pct = 25, qd = 128, demand_tokens = 32;
    int gap_ms = 0, keepalive_ms = 0;
    bool cold = false;
    unsigned seed = 1;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto nx = [&]() -> const char * { if (i + 1 >= argc) { fprintf(stderr, "%s needs a value\n", a.c_str()); exit(2); } return argv[++i]; };
        if      (a == "--file")          file = nx();
        else if (a == "--offs")          offs = strtoull(nx(), nullptr, 10);
        else if (a == "--row-bytes")     row_bytes = strtoull(nx(), nullptr, 10);
        else if (a == "--rows")          n_rows = atoll(nx());
        else if (a == "--mode")          mode = nx();
        else if (a == "--tokens")        tokens = atoi(nx());
        else if (a == "--ids-per-token") ids_per_token = atoi(nx());
        else if (a == "--batches")       batches = atoi(nx());
        else if (a == "--passes")        passes = atoi(nx());
        else if (a == "--threads")       threads = atoi(nx());
        else if (a == "--cache-rows")    cache_rows = atoll(nx());
        else if (a == "--bulk-pct")      bulk_pct = atoi(nx());
        else if (a == "--io")            io = nx();
        else if (a == "--qd")            qd = atoi(nx());
        else if (a == "--ids")           ids_file = nx();
        else if (a == "--cold")          cold = true;
        else if (a == "--seed")          seed = (unsigned) atoi(nx());
        else if (a == "--demand-tokens") demand_tokens = atoi(nx());
        else if (a == "--gap-ms")        gap_ms = atoi(nx());
        else if (a == "--keepalive-ms")  keepalive_ms = atoi(nx());
        else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (file.empty() || row_bytes == 0) {
        fprintf(stderr, "--file and --row-bytes are required\n");
        return 2;
    }
    struct stat sb;
    if (stat(file.c_str(), &sb) != 0) {
        perror(file.c_str());
        return 1;
    }
    if (n_rows == 0) {
        n_rows = (long long) ((sb.st_size - offs) / row_bytes);
    }

    const size_t per_batch = (size_t) tokens * ids_per_token;
    std::vector<int32_t> stream;
    if (!ids_file.empty()) {
        FILE * f = fopen(ids_file.c_str(), "rb");
        if (!f) {
            perror(ids_file.c_str());
            return 1;
        }
        int32_t v;
        while (fread(&v, sizeof(v), 1, f) == 1) {
            stream.push_back(v);
        }
        fclose(f);
        batches = std::min<long long>(batches, (long long) (stream.size() / per_batch));
        stream.resize((size_t) batches * per_batch);
    } else {
        std::mt19937_64 rng(seed);
        stream.resize((size_t) batches * per_batch);
        for (auto & r : stream) {
            r = (int32_t) (rng() % (uint64_t) n_rows);
        }
    }

    if (cold) {
        const int fd = open(file.c_str(), O_RDONLY);
        posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        close(fd);
    }

    const uint8_t * map = nullptr;
    std::unique_ptr<llama_engram_cache> cache;
    if (mode == "mmap" || mode == "willneed") {
        const int fd = open(file.c_str(), O_RDONLY);
        void * m = mmap(nullptr, sb.st_size, PROT_READ, MAP_SHARED, fd, 0);
        close(fd);
        if (m == MAP_FAILED) {
            perror("mmap");
            return 1;
        }
        madvise(m, sb.st_size, MADV_RANDOM); // what the loader sets on a lazy table
        map = (const uint8_t *) m + offs;
    } else if (mode == "direct") {
        llama_engram_cache_params p;
        p.path      = file;
        p.base_offs = offs;
        p.row_bytes = row_bytes;
        p.n_rows    = n_rows;
        p.n_cache   = cache_rows;
        p.n_batch   = (int64_t) per_batch;
        p.bulk_pct  = bulk_pct;
        p.io        = io == "uring" ? 1 : io == "pool" ? 2 : 0;
        p.qd        = qd;
        p.n_threads = threads > 0 ? std::max(threads, 32) : 32;
        p.keepalive_ms = keepalive_ms;
        cache = llama_engram_cache::create(p);
        if (!cache) {
            return 1;
        }
    } else {
        fprintf(stderr, "unknown mode %s\n", mode.c_str());
        return 2;
    }

    std::vector<uint8_t> out(per_batch * row_bytes);
    std::vector<int32_t> ids(per_batch);
    std::vector<double>  lat(batches);
    const bool bulk = tokens > demand_tokens;
    const long page = 4096;

    printf("mode\tio\ttokens\tids\tbatches\tpass\tids_per_s\tmib_per_s_useful\tmib_per_s_device\tdevice_mib\tp50_ms\tp99_ms\tmajflt\thit_pct\n");
    for (int pass = 0; pass < passes; ++pass) {
        const long long rb0 = io_read_bytes();
        const long mf0 = majflt();
        const auto st0 = cache ? cache->stats() : llama_engram_cache_stats{};
        const double t0 = now_s();
        double t_gap = 0.0;
        for (int b = 0; b < batches; ++b) {
            if (gap_ms > 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(gap_ms));
                t_gap += gap_ms / 1e3;
            }
            const double tb = now_s();
            memcpy(ids.data(), stream.data() + (size_t) b * per_batch, per_batch * sizeof(int32_t));
            const uint8_t * src = map;
            if (cache) {
                cache->map(ids.data(), per_batch, bulk);
                src = cache->data();
            } else if (mode == "willneed") {
                for (size_t i = 0; i < per_batch; ++i) {
                    const uintptr_t a = (uintptr_t) (map + (size_t) ids[i] * row_bytes);
                    const uintptr_t lo = a & ~(uintptr_t) (page - 1);
                    madvise((void *) lo, a + row_bytes - lo, MADV_WILLNEED);
                }
            }
            par(per_batch, threads, [&](size_t i0, size_t i1) {
                for (size_t i = i0; i < i1; ++i) {
                    memcpy(out.data() + i * row_bytes, src + (size_t) ids[i] * row_bytes, row_bytes);
                }
            });
            lat[b] = now_s() - tb;
        }
        const double dt = now_s() - t0 - t_gap;
        const long long rb1 = io_read_bytes();
        const auto st1 = cache ? cache->stats() : llama_engram_cache_stats{};
        std::vector<double> s = lat;
        std::sort(s.begin(), s.end());
        const double n_ids = (double) batches * per_batch;
        // O_DIRECT reads are counted in read_bytes too, so one counter serves every mode
        const double dev = rb0 >= 0 ? (double) (rb1 - rb0) : -1.0;
        const double hit = cache && st1.ids > st0.ids ? 100.0 * (st1.hits - st0.hits) / (st1.ids - st0.ids) : -1.0;
        printf("%s\t%s\t%d\t%zu\t%d\t%d\t%.0f\t%.1f\t%.1f\t%.1f\t%.3f\t%.3f\t%ld\t%.1f\n", mode.c_str(),
                cache ? cache->io_name() : "fault", tokens, per_batch, batches, pass + 1, n_ids / dt,
                n_ids * row_bytes / dt / 1048576.0, dev / dt / 1048576.0, dev / 1048576.0,
                s[s.size() / 2] * 1e3, s[std::min(s.size() - 1, s.size() * 99 / 100)] * 1e3, majflt() - mf0, hit);
        fflush(stdout);
    }
    return 0;
}

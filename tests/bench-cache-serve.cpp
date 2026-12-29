// bench-cache-serve: concurrent range reads against a running llama-cache-serve, through the tier's own client.
//
//   bench-cache-serve --url http://127.0.0.1:PORT --name FILE [--conc N] [--range-mib R] [--seconds S] [--pid PID]
//                     [--usr2]
//
// N threads each read R MiB ranges of FILE (in the serve's d0) at random aligned offsets for S seconds. With --pid the
// serve's RSS and thread count are sampled every 50 ms; --usr2 sends it SIGUSR2 before and after the timed part (an
// allocation-counting preload prints its count then).

#include "cache-vfs.h"

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

static int64_t now_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

static void sample(int pid, long & rss_kib, int & threads) {
    char path[64];
    snprintf(path, sizeof(path), "/proc/%d/status", pid);
    FILE * f = fopen(path, "r");
    if (!f) {
        return;
    }
    char line[256];
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "VmRSS:", 6) == 0) {
            rss_kib = std::max(rss_kib, atol(line + 6));
        } else if (strncmp(line, "Threads:", 8) == 0) {
            threads = std::max(threads, atoi(line + 8));
        }
    }
    fclose(f);
}

int main(int argc, char ** argv) {
    std::string url;
    std::string name;
    int         conc    = 1;
    double      range   = 16;
    double      seconds = 10;
    int         pid     = 0;
    bool        usr2    = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto              v = [&]() -> const char * { return i + 1 < argc ? argv[++i] : "0"; };
        if (a == "--url") {
            url = v();
        } else if (a == "--name") {
            name = v();
        } else if (a == "--conc") {
            conc = atoi(v());
        } else if (a == "--range-mib") {
            range = atof(v());
        } else if (a == "--seconds") {
            seconds = atof(v());
        } else if (a == "--pid") {
            pid = atoi(v());
        } else if (a == "--usr2") {
            usr2 = true;
        } else {
            fprintf(stderr, "unknown argument %s\n", a.c_str());
            return 2;
        }
    }
    if (url.empty() || name.empty()) {
        fprintf(stderr, "--url and --name are required\n");
        return 2;
    }

    const std::string path = url + "/d0/" + name;
    uint64_t          size = 0;
    if (!cache_vfs_stat(path, size)) {
        fprintf(stderr, "cannot stat %s\n", path.c_str());
        return 1;
    }
    const size_t r = (size_t) (range * 1048576.0) / 4096 * 4096;
    if (r == 0 || r > size) {
        fprintf(stderr, "range %zu does not fit a file of %llu bytes\n", r, (unsigned long long) size);
        return 1;
    }

    std::atomic<uint64_t> bytes{0};
    std::atomic<uint64_t> reqs{0};
    std::atomic<uint64_t> fails{0};
    std::atomic<bool>     go{false};
    std::atomic<bool>     stop{false};
    std::atomic<bool>     timed{false};

    std::vector<std::thread> thr;
    for (int t = 0; t < conc; ++t) {
        thr.emplace_back([&, t] {
            std::vector<char> buf(r);
            std::mt19937_64   rng(1234 + t);
            const uint64_t    slots = (size - r) / 4096 + 1;
            while (!go.load()) {
                std::this_thread::yield();
            }
            while (!stop.load()) {
                const uint64_t off = (rng() % slots) * 4096;
                std::string    err;
                if (!cache_vfs_pread(path, off, r, buf.data(), err)) {
                    fails++;
                    continue;
                }
                if (timed.load()) {
                    bytes += r;
                    reqs++;
                }
            }
        });
    }

    long rss = 0;
    int  threads = 0;
    go = true;
    // a short warm-up: connections up, the serve's buffers in use
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    if (usr2 && pid > 0) {
        kill(pid, SIGUSR2);
    }
    timed = true;
    const int64_t t0 = now_us();
    while (now_us() - t0 < (int64_t) (seconds * 1e6)) {
        if (pid > 0) {
            sample(pid, rss, threads);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    timed = false;
    const double el = (now_us() - t0) / 1e6;
    if (usr2 && pid > 0) {
        kill(pid, SIGUSR2);
    }
    stop = true;
    for (auto & t : thr) {
        t.join();
    }

    printf("conc=%d range=%.2fMiB: %.2f GB/s, %llu requests, %llu failed, serve rss max %.1f MiB, threads max %d\n", conc,
           r / 1048576.0, bytes.load() / el / 1e9, (unsigned long long) reqs.load(), (unsigned long long) fails.load(),
           rss / 1024.0, threads);
    return 0;
}

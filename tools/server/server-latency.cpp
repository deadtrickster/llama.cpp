#include "server-latency.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <mutex>

namespace {

// 8192 samples cover the big run's whole decode phase and the last few thousand steps of a concurrent run
constexpr size_t LAT_WINDOW = 8192;

struct latency_ring {
    double   sample[LAT_WINDOW] = {};
    uint64_t pos                = 0; // where the next sample goes, modulo LAT_WINDOW
    uint64_t count              = 0;
    double   sum_ms             = 0.0;
    double   sum_sq_ms          = 0.0;
    double   min_ms             = -1.0;
    double   max_ms             = 0.0;
};

latency_ring g_rings[SL_COUNT];
std::mutex   g_mtx;
double       g_sort[LAT_WINDOW]; // percentile scratch, guarded by g_mtx

void add_row(std::string & out, const char * name, const char * help, const char * type, double v) {
    char buf[320];
    const int n = snprintf(buf, sizeof(buf),
                           "# HELP llamacpp:%s %s\n# TYPE llamacpp:%s %s\nllamacpp:%s %.4f\n",
                           name, help, name, type, name, v);
    if (n > 0) {
        out.append(buf, (size_t) std::min(n, (int) sizeof(buf) - 1));
    }
}

void add_row_u64(std::string & out, const char * name, const char * help, const char * type, uint64_t v) {
    char buf[320];
    const int n = snprintf(buf, sizeof(buf),
                           "# HELP llamacpp:%s %s\n# TYPE llamacpp:%s %s\nllamacpp:%s %llu\n",
                           name, help, name, type, name, (unsigned long long) v);
    if (n > 0) {
        out.append(buf, (size_t) std::min(n, (int) sizeof(buf) - 1));
    }
}

} // namespace

const char * server_latency_name(server_latency_kind k) {
    switch (k) {
        case SL_DECODE_STEP: return "decode_step";
        case SL_TTFT:        return "ttft";
        case SL_RESTORE:     return "restore";
        default:             return "unknown";
    }
}

void server_latency_add(server_latency_kind k, double ms) {
    if (k < 0 || k >= SL_COUNT || !(ms >= 0.0)) {
        return;
    }
    latency_ring & r = g_rings[k];
    std::lock_guard<std::mutex> lk(g_mtx);
    r.sample[r.pos] = ms;
    r.pos           = (r.pos + 1) % LAT_WINDOW;
    r.count++;
    r.sum_ms    += ms;
    r.sum_sq_ms += ms * ms;
    r.min_ms     = r.min_ms < 0.0 ? ms : std::min(r.min_ms, ms);
    r.max_ms     = std::max(r.max_ms, ms);
}

void server_latency_metrics(std::string & out) {
    std::lock_guard<std::mutex> lk(g_mtx);
    for (int i = 0; i < SL_COUNT; i++) {
        const latency_ring & r    = g_rings[i];
        const char *         name = server_latency_name((server_latency_kind) i);
        const size_t         n    = (size_t) std::min<uint64_t>(r.count, LAT_WINDOW);
        double               p50 = 0.0, p99 = 0.0, wmax = 0.0, mean = 0.0, sd = 0.0;
        if (n > 0) {
            for (size_t j = 0; j < n; j++) {
                g_sort[j] = r.sample[j];
            }
            std::sort(g_sort, g_sort + n);
            p50  = g_sort[n / 2];
            p99  = g_sort[std::min(n - 1, (size_t) (0.99 * (double) n))];
            wmax = g_sort[n - 1];
        }
        if (r.count > 0) {
            mean = r.sum_ms / (double) r.count;
            const double var = r.sum_sq_ms / (double) r.count - mean * mean;
            sd = var > 0.0 ? std::sqrt(var) : 0.0;
        }
        char k[64];
        snprintf(k, sizeof(k), "latency_%s_count_total", name);
        add_row_u64(out, k, "Samples recorded since start", "counter", r.count);
        snprintf(k, sizeof(k), "latency_%s_mean_ms", name);
        add_row(out, k, "Mean latency since start, ms", "gauge", mean);
        snprintf(k, sizeof(k), "latency_%s_stddev_ms", name);
        add_row(out, k, "Standard deviation of latency since start, ms", "gauge", sd);
        snprintf(k, sizeof(k), "latency_%s_p50_ms", name);
        add_row(out, k, "Median of the last samples, ms", "gauge", p50);
        snprintf(k, sizeof(k), "latency_%s_p99_ms", name);
        add_row(out, k, "99th percentile of the last samples, ms", "gauge", p99);
        snprintf(k, sizeof(k), "latency_%s_max_ms", name);
        add_row(out, k, "Largest of the last samples, ms", "gauge", wmax);
        snprintf(k, sizeof(k), "latency_%s_max_since_start_ms", name);
        add_row(out, k, "Largest since start, ms", "gauge", r.max_ms);
    }
}

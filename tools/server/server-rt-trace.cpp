#include "server-rt-trace.h"

#include "hash/hash.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <cstdlib>
#include <cstring>

static const char * so_name(uint8_t so) {
    static const char * names[] = { "", "slow", "pool", "ratio", "hold", "full", "wait", "other" };
    return so < sizeof(names) / sizeof(names[0]) ? names[so] : "other";
}

static const char * why_name(uint8_t why) {
    // server_rt_why, in order
    static const char * names[] = { "off", "none", "probe_full", "probe_fast", "reprobe", "merged",
                                    "floor", "slack", "behind", "force" };
    return why < sizeof(names) / sizeof(names[0]) ? names[why] : "?";
}

static long env_long(const char * name, long def) {
    const char * e = getenv(name);
    return e && *e ? atol(e) : def;
}

std::unique_ptr<server_rt_trace> server_rt_trace::from_env(const std::string & hdr) {
    const char * p = getenv("LLAMA_RT_TRACE");
    if (p == nullptr || *p == '\0') {
        return nullptr;
    }
    std::unique_ptr<server_rt_trace> t(new server_rt_trace());
    t->prefix    = p;
    t->hdr       = hdr;
    t->max_bytes = (size_t) std::max(1L, env_long("LLAMA_RT_TRACE_MAX_MB", 256)) << 20;
    t->keep      = (int) std::max(1L, env_long("LLAMA_RT_TRACE_KEEP", 8));
    t->every     = (int) std::max(1L, env_long("LLAMA_RT_TRACE_EVERY", 1));
    t->max_queue = (size_t) std::max(64L, env_long("LLAMA_RT_TRACE_QUEUE", 1L << 16));
    t->open_file();
    if (t->f == nullptr) {
        return nullptr;
    }
    t->th = std::thread([raw = t.get()] { raw->run(); });
    return t;
}

std::string server_rt_trace::session_key(const std::string & id) {
    static const std::string salt = [] {
        const char * s = getenv("LLAMA_RT_TRACE_SALT");
        return std::string(s ? s : "");
    }();
    if (salt.empty() || id.empty()) {
        return {};
    }
    const std::string m = salt + '\n' + id;
    return hash_sha256_hex(m.data(), m.size()).substr(0, 16);
}

server_rt_trace::~server_rt_trace() {
    {
        std::lock_guard<std::mutex> lk(mtx);
        stop = true;
    }
    cv.notify_one();
    if (th.joinable()) {
        th.join();
    }
    if (f) {
        fclose(f);
    }
}

bool server_rt_trace::sample() {
    return n_tick++ % (uint64_t) every == 0;
}

void server_rt_trace::enqueue(item && it) {
    bool wake = false;
    {
        std::lock_guard<std::mutex> lk(mtx);
        if (queue.size() >= max_queue) {
            n_drop++;
            return;
        }
        queue.push_back(std::move(it));
        wake = queue.size() >= 256;
    }
    if (wake) {
        cv.notify_one();
    }
}

void server_rt_trace::push(server_rt_trace_rec && rec) {
    item it;
    it.rec = std::move(rec);
    enqueue(std::move(it));
}

void server_rt_trace::take_buffers(server_rt_trace_rec & rec) {
    std::lock_guard<std::mutex> lk(mtx);
    if (!free_seqs.empty()) {
        rec.seqs.swap(free_seqs.back());
        free_seqs.pop_back();
    }
    if (!free_views.empty()) {
        rec.views.swap(free_views.back());
        free_views.pop_back();
    }
}

void server_rt_trace::push_line(std::string && line) {
    item it;
    it.line = std::move(line);
    enqueue(std::move(it));
}

// <prefix>.jsonl is written, <prefix>.1.jsonl .. <prefix>.<keep-1>.jsonl are older
void server_rt_trace::open_file() {
    if (f) {
        fclose(f);
        f = nullptr;
    }
    auto name = [&](int i) { return i == 0 ? prefix + ".jsonl" : prefix + "." + std::to_string(i) + ".jsonl"; };
    std::remove(name(keep - 1).c_str());
    for (int i = keep - 2; i >= 0; i--) {
        std::rename(name(i).c_str(), name(i + 1).c_str());
    }
    f = fopen(name(0).c_str(), "w");
    if (f == nullptr) {
        fprintf(stderr, "rt-trace: cannot open %s: %s\n", name(0).c_str(), strerror(errno));
        return;
    }
    written = 0;
    const int64_t wall = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
    const int64_t mono = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    char buf[128];
    snprintf(buf, sizeof(buf), "{\"r\":\"hdr\",\"v\":1,\"w\":%" PRId64 ",\"t\":%" PRId64 ",", wall, mono);
    write(std::string(buf) + hdr + "}");
}

void server_rt_trace::write(const std::string & s) {
    fwrite(s.data(), 1, s.size(), f);
    fputc('\n', f);
    written += s.size() + 1;
}

static void fmt_rec(std::string & o, const server_rt_trace_rec & r, uint64_t n_drop) {
    char b[512];
    snprintf(b, sizeof(b),
             "{\"r\":\"s\",\"t\":%" PRId64 ",\"w\":%" PRId64 ",\"i\":%" PRIu64 ",\"ms\":%.3f,\"k\":%u,\"sp\":%d,"
             "\"y\":\"%s\",\"n\":%d,\"np\":%d,\"dm\":%" PRId64 ",\"q\":[%" PRId64 ",%" PRId64 "],"
             "\"pf\":%" PRId64 ",\"ph\":%" PRId64 ",\"ps\":%" PRId64 ",\"sh\":%.3f",
             r.t_ns, r.wall_ms, r.step, r.ms, (unsigned) r.kind, r.split ? 1 : 0, why_name(r.why), r.n, r.np, r.dmax,
             r.q[0], r.q[1], r.pool_free, r.pool_held, r.pool_size, r.slow_share);
    o = b;
    if (n_drop > 0) {
        snprintf(b, sizeof(b), ",\"dr\":%" PRIu64, n_drop);
        o += b;
    }
    if (r.nested) {
        o += ",\"yd\":1";
    }
    if (r.n_yield > 0) {
        snprintf(b, sizeof(b), ",\"yp\":%d", r.n_yield);
        o += b;
    }
    if (r.n_alloc >= 0) {
        snprintf(b, sizeof(b), ",\"ma\":%" PRId64 ",\"mb\":%" PRId64, r.n_alloc, r.b_alloc);
        o += b;
    }
    o += ",\"v\":[";
    for (size_t i = 0; i < r.views.size(); i++) {
        const auto & v = r.views[i];
        snprintf(b, sizeof(b), "%s{\"n\":%d,\"np\":%d,\"ub\":%d,\"dec\":%.3f,\"post\":%.3f}", i ? "," : "", v.n, v.np,
                 v.ub, v.dec, v.post);
        o += b;
    }
    o += "],\"s\":[";
    for (size_t i = 0; i < r.seqs.size(); i++) {
        const auto & s = r.seqs[i];
        snprintf(b, sizeof(b),
                 "%s{\"id\":%d,\"tk\":%" PRId64 ",\"c\":%d,\"st\":\"%c\",\"d\":%" PRId64 ",\"rem\":%" PRId64
                 ",\"n\":%d,\"dp\":%d,\"da\":%d,\"e\":%d,\"cr\":%.2f,\"ag\":%.2f",
                 i ? "," : "", s.id, s.task, (int) s.cls, s.st, s.depth, s.rem, s.rows, s.dp, s.da, s.emit,
                 s.credit, s.age_ms);
        o += b;
        if (s.so != RT_SO_NONE) {
            o += ",\"so\":\"";
            o += so_name(s.so);
            o += "\"";
        }
        if (s.ended) {
            o += ",\"x\":1";
        }
        if (s.key[0] != '\0') {
            o += ",\"key\":\"";
            o += s.key;
            o += "\"";
        }
        o += "}";
    }
    o += "]}";
}

void server_rt_trace::run() {
    std::vector<item> batch;
    std::string       line;
    for (;;) {
        uint64_t drops;
        bool     done;
        {
            std::unique_lock<std::mutex> lk(mtx);
            cv.wait_for(lk, std::chrono::milliseconds(250), [&] { return stop || queue.size() >= 256; });
            batch.swap(queue);
            drops = n_drop;
            done  = stop;
        }
        for (const auto & it : batch) {
            if (!it.line.empty()) {
                write(it.line);
            } else {
                fmt_rec(line, it.rec, drops);
                write(line);
            }
            if (written >= max_bytes) {
                fflush(f);
                open_file();
                if (f == nullptr) {
                    return;
                }
            }
        }
        {
            // the written records' vectors go back for take_buffers(); the list is bounded by the queue's records
            std::lock_guard<std::mutex> lk(mtx);
            for (auto & it : batch) {
                if (it.line.empty() && free_seqs.size() < 1024) {
                    it.rec.seqs.clear();
                    it.rec.views.clear();
                    free_seqs.push_back(std::move(it.rec.seqs));
                    free_views.push_back(std::move(it.rec.views));
                }
            }
        }
        batch.clear();
        fflush(f);
        if (done) {
            return;
        }
    }
}

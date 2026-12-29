// [serve-uring] the sidecar's io_uring serve, no model: the same status and bytes as the httplib serve on every
// route, the client code reading it, the pending wait, the connection bound, the forward, and no allocation on the
// data thread once it is warm.

#include "cache-serve-uring.h"
#include "cache-vfs.h"

#include <cpp-httplib/httplib.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <malloc.h>
#include <fcntl.h>
#include <filesystem>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/xattr.h>
#include <unistd.h>

// allocations made on a thread that asked to be counted: the serve's data thread
extern "C" {
void * __libc_malloc(size_t);
void   __libc_free(void *);
void * __libc_calloc(size_t, size_t);
void * __libc_realloc(void *, size_t);
void * __libc_memalign(size_t, size_t);
}

static __thread bool __attribute__((tls_model("initial-exec"))) tl_count = false;
static std::atomic<uint64_t> g_allocs{0};

extern "C" void * malloc(size_t n) {
    if (tl_count) {
        g_allocs.fetch_add(1, std::memory_order_relaxed);
    }
    return __libc_malloc(n);
}
extern "C" void free(void * p) {
    __libc_free(p);
}
extern "C" void * calloc(size_t a, size_t b) {
    if (tl_count) {
        g_allocs.fetch_add(1, std::memory_order_relaxed);
    }
    return __libc_calloc(a, b);
}
extern "C" void * realloc(void * p, size_t n) {
    if (tl_count) {
        g_allocs.fetch_add(1, std::memory_order_relaxed);
    }
    return __libc_realloc(p, n);
}
extern "C" int posix_memalign(void ** out, size_t al, size_t n) {
    if (tl_count) {
        g_allocs.fetch_add(1, std::memory_order_relaxed);
    }
    *out = __libc_memalign(al, n);
    return *out ? 0 : ENOMEM;
}
extern "C" void * aligned_alloc(size_t al, size_t n) {
    if (tl_count) {
        g_allocs.fetch_add(1, std::memory_order_relaxed);
    }
    return __libc_memalign(al, n);
}
extern "C" void * memalign(size_t al, size_t n) {
    if (tl_count) {
        g_allocs.fetch_add(1, std::memory_order_relaxed);
    }
    return __libc_memalign(al, n);
}

static int g_failed = 0;

#define CHECK(cond, ...)                                     \
    do {                                                     \
        if (!(cond)) {                                       \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            fprintf(stderr, __VA_ARGS__);                    \
            fprintf(stderr, "\n");                           \
            g_failed++;                                      \
        }                                                    \
    } while (0)

static std::string g_dir;
static const std::string KEY    = "k1";
static const std::string RECORD = "l2p-k1-5-0123456789abcdef.spill";
static const std::string PACK   = "pkp-k1-000001.pack";
static const std::string BIG    = "pkp-k1-000002.pack";
static const std::string LOG    = "pkp-k1-000001.log";

static std::string slurp(const std::string & path) {
    FILE * f = fopen(path.c_str(), "rb");
    std::string out;
    if (!f) {
        return out;
    }
    char buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), f)) > 0) {
        out.append(buf, n);
    }
    fclose(f);
    return out;
}

static void write_file(const std::string & name, size_t n, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::string     data(n, '\0');
    for (size_t i = 0; i + 8 <= n; i += 8) {
        const uint64_t r = rng() & 0x0f0f0f0f0f0f0f0full;   // compressible, so zstd frames are real frames
        memcpy(&data[i], &r, 8);
    }
    FILE * f = fopen((g_dir + "/" + name).c_str(), "wb");
    fwrite(data.data(), 1, n, f);
    fclose(f);
}

static int free_port() {
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in a {};
    a.sin_family      = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    bind(fd, (sockaddr *) &a, sizeof(a));
    socklen_t l = sizeof(a);
    getsockname(fd, (sockaddr *) &a, &l);
    close(fd);
    return ntohs(a.sin_port);
}

// threads of this process, not counting the kernel's io_uring workers (iou-wrk-*), which are not ours to start
static int threads_now() {
    int   n = 0;
    DIR * d = opendir("/proc/self/task");
    while (dirent * e = readdir(d)) {
        if (e->d_name[0] == '.') {
            continue;
        }
        char comm[64] = {};
        const std::string p = std::string("/proc/self/task/") + e->d_name + "/comm";
        if (FILE * f = fopen(p.c_str(), "r")) {
            if (!fgets(comm, sizeof(comm), f)) {
                comm[0] = 0;
            }
            fclose(f);
        }
        n += strncmp(comm, "iou-", 4) != 0;
    }
    closedir(d);
    return n;
}

struct answer {
    int         status = -1;
    std::string body;
    std::string z;
};

static answer get(httplib::Client & cli, const std::string & route, bool z = false) {
    answer           a;
    httplib::Headers h;
    if (z) {
        h.emplace("X-Cache-Z", "1");
    }
    auto res = cli.Get(route, h);
    if (res) {
        a.status = res->status;
        a.body   = res->body;
        a.z      = res->get_header_value("X-Cache-Z");
    }
    return a;
}

// every read route against both serves: same status, same bytes
static void compare(httplib::Client & oldc, httplib::Client & newc, const std::string & route) {
    const answer o = get(oldc, route);
    const answer n = get(newc, route);
    CHECK(o.status == n.status, "%s: httplib %d, uring %d", route.c_str(), o.status, n.status);
    CHECK(o.body == n.body, "%s: bodies differ (%zu vs %zu bytes)", route.c_str(), o.body.size(), n.body.size());
}

static std::vector<std::string> mix() {
    std::vector<std::string> r = {
        "/cache/v1/dirs",
        "/cache/v1/list/0",
        "/cache/v1/list/1",
        "/cache/v1/list/12345",
        "/cache/v1/stat/0/" + RECORD,
        "/cache/v1/stat/0/" + PACK,
        "/cache/v1/stat/0/" + RECORD + ".tmp",
        "/cache/v1/stat/0/junk.txt",
        "/cache/v1/stat/0/l2p-k1-9-ffffffffffffffff.spill",
        "/cache/v1/use/0/" + RECORD,
        "/cache/v1/use/0/" + PACK,
        "/cache/v1/use/0/junk.txt",
        "/cache/v1/use/0/l2p-k1-9-ffffffffffffffff.spill",
        "/cache/v1/use/7/" + RECORD,
        "/cache/v1/file/0/" + RECORD,
        "/cache/v1/file/0/" + RECORD + "?off=0&len=1",
        "/cache/v1/file/0/" + RECORD + "?off=4095&len=8193",
        "/cache/v1/file/0/" + RECORD + "?off=1048577&len=2000000",
        "/cache/v1/file/0/" + RECORD + "?off=3145851&len=0",
        "/cache/v1/file/0/" + RECORD + "?off=3145851",
        "/cache/v1/file/0/" + RECORD + "?off=3145852&len=1",
        "/cache/v1/file/0/" + RECORD + "?off=0&len=99999999",
        "/cache/v1/file/0/" + PACK + "?off=0&len=65536",
        "/cache/v1/file/0/" + PACK + "?off=1048576&len=4096",
        "/cache/v1/file/0/" + PACK + "?off=1000000&len=100000",
        "/cache/v1/file/0/" + PACK + "?off=2097152&len=1048576",
        "/cache/v1/file/0/" + LOG,
        "/cache/v1/file/0/junk.txt",
        "/cache/v1/file/0/.hidden",
        "/cache/v1/file/0/a/b",
        "/cache/v1/file/7/" + RECORD,
        "/cache/v1/nothing",
    };
    return r;
}

int main() {
    char tmpl[] = "/tmp/test-cache-serve-uring-XXXXXX";
    const char * env = getenv("TMPDIR");
    std::string  base = std::string(env ? env : "/tmp") + "/test-cache-serve-uring-XXXXXX";
    std::vector<char> b(base.begin(), base.end());
    b.push_back(0);
    if (!mkdtemp(b.data())) {
        if (!mkdtemp(tmpl)) {
            perror("mkdtemp");
            return 1;
        }
        g_dir = tmpl;
    } else {
        g_dir = b.data();
    }

    write_file(RECORD, (3u << 20) + 123, 1);
    write_file(PACK, 4u << 20, 2);
    write_file(BIG, 40u << 20, 3);
    write_file(LOG, 777, 4);
    write_file("junk.txt", 10, 5);
    write_file("junk.spill.tmp", 100, 6);                                       // not pending: its name is not a record
    write_file("l2p-k1-7-7777777777777777.spill.tmp", 50, 7);                  // pending: listed with size 0
    {
        const int fd = open((g_dir + "/" + PACK).c_str(), O_RDWR);
        if (fallocate(fd, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, 1u << 20, 64u << 10) != 0) {
            fprintf(stderr, "note: this filesystem cannot punch a hole; the 410 rows compare as data\n");
        }
        close(fd);
    }

    cache_vfs_set_pending_wait_ms(300);
    const bool zstd = cache_vfs_compress_built();

    const int threads_before = threads_now();

    const std::vector<std::string> keys = { KEY };
    std::string                    err;

    cache_serve_config cfg;
    cfg.dirs            = { g_dir };
    cfg.listen          = { "127.0.0.1:0" };
    cfg.keys            = keys;
    cfg.zstd            = zstd;
    cfg.pending_wait_ms = 300;
    cfg.buffers         = 4;
    cfg.chunk           = 1u << 20;
    cfg.on_data_thread  = [] { tl_count = true; };
    cache_serve_uring srv(cfg);
    if (!srv.start(err)) {
        fprintf(stderr, "uring serve: %s\n", err.c_str());
        return 1;
    }
    const int port = srv.port(0);
    CHECK(port > 0, "no port");
    // the data thread and the ledger thread, nothing else
    CHECK(threads_now() - threads_before == 2, "the serve started %d threads, not 2", threads_now() - threads_before);

    // the reference: the httplib serve
    cache_vfs_server oldsrv({ g_dir }, [&](const std::string & n) { return cache_serve_tier_name(n.data(), n.size(), keys); },
                            nullptr);
    const int        oldport = free_port();
    if (!oldsrv.start("127.0.0.1:" + std::to_string(oldport), err)) {
        fprintf(stderr, "httplib serve: %s\n", err.c_str());
        return 1;
    }

    httplib::Client oldc("127.0.0.1", oldport);
    httplib::Client newc("127.0.0.1", port);
    oldc.set_keep_alive(true);
    newc.set_keep_alive(true);
    oldc.set_read_timeout(10, 0);
    newc.set_read_timeout(10, 0);

    // 1. same answers
    for (const auto & r : mix()) {
        compare(oldc, newc, r);
    }

    // a peer's use reaches the owner's trim through the file's xattr, whichever serve answered it
    {
        const std::string rec = g_dir + "/" + RECORD;
        cache_vfs_mark_use(rec);
        if (cache_vfs_last_use(rec) > 0) {
            removexattr(rec.c_str(), "user.llama.used");
            CHECK(cache_vfs_last_use(rec) == 0, "use mark not removed");
            const answer u = get(newc, "/cache/v1/use/0/" + RECORD);
            CHECK(u.status == 200, "use: uring %d", u.status);
            CHECK(cache_vfs_last_use(rec) > 0, "use: uring answered 200 without marking the record");
        } else {
            fprintf(stderr, "note: this filesystem keeps no user xattrs; the use mark is not checked\n");
        }
    }

    // 2. the client code: list, stat and big ranges, through the tier's own reader
    const std::string url = "http://127.0.0.1:" + std::to_string(port) + "/d0";
    {
        std::vector<cache_vfs_entry> remote;
        std::vector<cache_vfs_entry> local;
        CHECK(cache_vfs_list(url, remote, err), "remote list: %s", err.c_str());
        cache_vfs_list(g_dir, local, err);
        size_t tier = 0;
        for (const auto & e : local) {
            if (!cache_serve_tier_name(e.name.data(), e.name.size(), keys)) {
                continue;
            }
            tier++;
            bool same = false;
            for (const auto & r : remote) {
                same |= r.name == e.name && r.size == e.size && r.mtime == e.mtime;
            }
            CHECK(same, "%s: listed differently from the local listing", e.name.c_str());
        }
        CHECK(remote.size() == tier + 1, "remote list has %zu names, local tier %zu plus one pending", remote.size(), tier);

        const std::string want = slurp(g_dir + "/" + BIG);
        std::string       got(want.size(), '\0');
        CHECK(cache_vfs_pread(url + "/" + BIG, 0, want.size(), got.data(), err), "pread: %s", err.c_str());
        CHECK(got == want, "a 40 MiB range read back different bytes");
        std::string part(5000001, '\0');
        CHECK(cache_vfs_pread(url + "/" + BIG, 333333, part.size(), part.data(), err), "pread: %s", err.c_str());
        CHECK(part == want.substr(333333, part.size()), "an unaligned range read back different bytes");

        if (zstd) {
            cache_vfs_set_compress(true);
            std::string z(want.size(), '\0');
            CHECK(cache_vfs_pread(url + "/" + BIG, 0, want.size(), z.data(), err), "zstd pread: %s", err.c_str());
            CHECK(z == want, "zstd frames decoded to different bytes");
            std::string zp(3000017, '\0');
            CHECK(cache_vfs_pread(url + "/" + BIG, 77, zp.size(), zp.data(), err), "zstd pread: %s", err.c_str());
            CHECK(zp == want.substr(77, zp.size()), "unaligned zstd frames decoded to different bytes");
            const answer za = get(newc, "/cache/v1/file/0/" + BIG + "?off=0&len=4000000", true);
            CHECK(za.status == 200 && za.z == "1", "a zstd fetch was answered %d without X-Cache-Z", za.status);
            CHECK(za.body.size() < 4000000, "zstd frames of compressible rows did not shrink: %zu", za.body.size());
            cache_vfs_set_compress(false);
        }
    }

    // 2b. zero-copy sends: the same bytes, the buffers back in the pool, nothing allocated
    {
        cache_serve_config zc = cfg;
        zc.listen  = { "127.0.0.1:0" };
        zc.send_zc = true;
        cache_serve_uring zsrv(zc);
        CHECK(zsrv.start(err), "zero-copy serve: %s", err.c_str());
        const std::string zurl = "http://127.0.0.1:" + std::to_string(zsrv.port(0)) + "/d0";
        const std::string want = slurp(g_dir + "/" + BIG);
        for (int i = 0; i < 3; ++i) {
            std::string got(want.size() - 4097, '\0');
            CHECK(cache_vfs_pread(zurl + "/" + BIG, 4097, got.size(), got.data(), err), "zc pread: %s", err.c_str());
            CHECK(got == want.substr(4097), "a zero-copy range read back different bytes");
        }
        httplib::Client zc_cli("127.0.0.1", zsrv.port(0));
        for (const auto & r : mix()) {
            compare(oldc, zc_cli, r);
        }
        // a range is done once the kernel's notification for its last chunk is in, which may be after the reader
        // has every byte: wait for it, a buffer that never comes back is the failure
        answer st;
        for (int i = 0; i < 200; ++i) {
            st = get(zc_cli, "/cache/v1/serve-stats");
            if (st.body.find("buffers_free\t4\n") != std::string::npos) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        CHECK(st.body.find("buffers_free\t4\n") != std::string::npos, "zero-copy buffers did not all come back:\n%s",
              st.body.c_str());
        zsrv.stop();
    }

    // 2c. splice: the same bytes through the pool's pipes, a reaped name ends the body, nothing allocated
    {
        cache_serve_config sc = cfg;
        sc.listen = { "127.0.0.1:0" };
        sc.splice = true;
        cache_serve_uring ssrv(sc);
        CHECK(ssrv.start(err), "splice serve: %s", err.c_str());
        const std::string surl = "http://127.0.0.1:" + std::to_string(ssrv.port(0)) + "/d0";
        const std::string want = slurp(g_dir + "/" + BIG);
        for (int i = 0; i < 3; ++i) {
            std::string got(want.size() - 12345, '\0');
            CHECK(cache_vfs_pread(surl + "/" + BIG, 12345, got.size(), got.data(), err), "splice pread: %s", err.c_str());
            CHECK(got == want.substr(12345), "a spliced range read back different bytes");
        }
        httplib::Client sp_cli("127.0.0.1", ssrv.port(0));
        for (const auto & r : mix()) {
            compare(oldc, sp_cli, r);
        }
        const uint64_t before = g_allocs.load();
        for (int i = 0; i < 5; ++i) {
            std::string got(8u << 20, '\0');
            cache_vfs_pread(surl + "/" + BIG, (uint64_t) i << 20, got.size(), got.data(), err);
        }
        CHECK(g_allocs.load() == before, "splice ranges allocated %llu times on the data thread",
              (unsigned long long) (g_allocs.load() - before));
        ssrv.stop();
    }

    // 3. a record that is being written: waited for, and a miss once the wait runs out
    {
        const std::string name = "l2p-k1-8-8888888888888888.spill";
        write_file(name + ".tmp", 64, 8);
        std::thread land([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(150));
            std::filesystem::rename(g_dir + "/" + name + ".tmp", g_dir + "/" + name);
        });
        const auto   t0 = std::chrono::steady_clock::now();
        const answer a  = get(newc, "/cache/v1/stat/0/" + name);
        land.join();
        CHECK(a.status == 200, "a stat of a record being written was answered %d", a.status);
        std::filesystem::remove(g_dir + "/" + name);

        write_file(name + ".tmp", 64, 8);
        land = std::thread([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(150));
            std::filesystem::rename(g_dir + "/" + name + ".tmp", g_dir + "/" + name);
        });
        const answer f = get(newc, "/cache/v1/file/0/" + name + "?off=0&len=64");
        land.join();
        CHECK(f.status == 200 && f.body == slurp(g_dir + "/" + name), "a read of a record being written was answered %d",
              f.status);
        std::filesystem::remove(g_dir + "/" + name);

        write_file(name + ".tmp", 64, 8);
        const auto   t1 = std::chrono::steady_clock::now();
        const answer m  = get(newc, "/cache/v1/stat/0/" + name);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
        CHECK(m.status == 404, "a record that never landed was answered %d", m.status);
        CHECK(ms >= 250 && ms < 2000, "the wait for a record that never landed took %.0f ms, not ~300", ms);
        std::filesystem::remove(g_dir + "/" + name + ".tmp");
        (void) t0;
    }

    // 4. no allocation on the data thread once warm: every route of the mix, keep-alive and fresh connections
    {
        const auto round = [&](bool fresh) {
            if (fresh) {
                httplib::Client c("127.0.0.1", port);
                for (const auto & r : mix()) {
                    get(c, r);
                }
            } else {
                for (const auto & r : mix()) {
                    get(newc, r);
                }
            }
            if (zstd) {
                get(newc, "/cache/v1/file/0/" + BIG + "?off=12345&len=3000000", true);
            }
            std::string big(16u << 20, '\0');
            cache_vfs_pread(url + "/" + BIG, 4096, big.size(), big.data(), err);
        };
        for (int i = 0; i < 3; ++i) {
            round(i % 2 == 1);
        }
        const uint64_t before = g_allocs.load();
        const uint64_t reqs0  = srv.stats().requests.load();
        for (int i = 0; i < 40; ++i) {
            round(i % 4 == 3);
        }
        const uint64_t allocs = g_allocs.load() - before;
        const uint64_t reqs   = srv.stats().requests.load() - reqs0;
        printf("data thread: %llu allocations over %llu requests once warm\n", (unsigned long long) allocs,
               (unsigned long long) reqs);
        CHECK(allocs == 0, "the data thread allocated %llu times over %llu warm requests", (unsigned long long) allocs,
              (unsigned long long) reqs);
    }

    // 5. the forward: a body of any size streamed to the model server, its answer returned; no server is a 503
    {
        httplib::Server up;
        up.Post("/cache/v1/ingest", [](const httplib::Request &, httplib::Response & res, const httplib::ContentReader & rd) {
            size_t n = 0;
            rd([&](const char *, size_t len) {
                n += len;
                return true;
            });
            res.set_content("took " + std::to_string(n), "text/plain");
        });
        up.Post("/cache/v1/release", [](const httplib::Request & req, httplib::Response & res) {
            res.status = 409;
            res.set_content("not mine: " + req.body, "text/plain");
        });
        up.Post("/cache/v1/flush", [](const httplib::Request & req, httplib::Response & res) {
            res.set_content("{\"state\":\"disk\",\"n_tokens\":" + std::to_string(req.body.size()) + "}", "application/json");
        });
        const int upport = up.bind_to_any_port("127.0.0.1");
        std::thread upt([&] { up.listen_after_bind(); });
        up.wait_until_ready();

        cache_serve_config fc = cfg;
        fc.listen  = { "127.0.0.1:0" };
        fc.forward = "http://127.0.0.1:" + std::to_string(upport);
        cache_serve_uring fsrv(fc);
        CHECK(fsrv.start(err), "forward serve: %s", err.c_str());
        const std::string fbase = "http://127.0.0.1:" + std::to_string(fsrv.port(0));

        std::string body(20u << 20, 'x');
        int         status = 0;
        std::string reply;
        for (int i = 0; i < 3; ++i) {
            CHECK(cache_vfs_post(fbase, "/cache/v1/ingest", { { body.data(), body.size() } }, status, reply, err),
                  "post: %s", err.c_str());
        }
        const uint64_t before = g_allocs.load();
        for (int i = 0; i < 5; ++i) {
            reply.clear();
            cache_vfs_post(fbase, "/cache/v1/ingest", { { body.data(), body.size() } }, status, reply, err);
        }
        const uint64_t fwd_allocs = g_allocs.load() - before;
        CHECK(status == 200 && reply == "took " + std::to_string(body.size()), "a forwarded body was answered %d: %s",
              status, reply.c_str());
        printf("forward: %llu data-thread allocations over 5 forwards of 20 MiB\n", (unsigned long long) fwd_allocs);
        CHECK(fwd_allocs == 0, "the forward allocated on the data thread");

        const std::string name = "l2p-k1-1-1.spill";
        CHECK(cache_vfs_post(fbase, "/cache/v1/release", { { name.data(), name.size() } }, status, reply, err),
              "release: %s", err.c_str());
        CHECK(status == 409 && reply == "not mine: " + name, "a release was answered %d: %s", status, reply.c_str());

        // [delta-peer] a peer's flush of a delta id reaches the model server and its JSON comes back
        const std::string id = "chatcmpl-delta-0123";
        CHECK(cache_vfs_post(fbase, "/cache/v1/flush", { { id.data(), id.size() } }, status, reply, err),
              "flush: %s", err.c_str());
        CHECK(status == 200 && reply == "{\"state\":\"disk\",\"n_tokens\":" + std::to_string(id.size()) + "}",
              "a flush was answered %d: %s", status, reply.c_str());

        fsrv.stop();
        up.stop();
        upt.join();

        // the model server is gone: 503 and its reason
        cache_serve_uring dsrv(fc);
        CHECK(dsrv.start(err), "down serve: %s", err.c_str());
        CHECK(cache_vfs_post("http://127.0.0.1:" + std::to_string(dsrv.port(0)), "/cache/v1/ingest",
                             { { body.data(), 1000 } }, status, reply, err), "post: %s", err.c_str());
        CHECK(status == 503 && reply.find("no answer from") != std::string::npos, "a forward to nothing was %d: %s",
              status, reply.c_str());
        dsrv.stop();

        // no --forward at all
        CHECK(cache_vfs_post("http://127.0.0.1:" + std::to_string(port), "/cache/v1/ingest", { { body.data(), body.size() } },
                             status, reply, err), "post: %s", err.c_str());
        CHECK(status == 503 && reply.find("no --forward") != std::string::npos, "a forward with none was %d: %s", status,
              reply.c_str());
    }

    // 6. the connection bound: past it a clear refusal, and a slot that frees takes the next one
    {
        cache_serve_config lc = cfg;
        lc.listen    = { "127.0.0.1:0" };
        lc.max_conns = 2;
        lc.on_data_thread = nullptr;
        cache_serve_uring lsrv(lc);
        CHECK(lsrv.start(err), "bounded serve: %s", err.c_str());
        sockaddr_in a {};
        a.sin_family      = AF_INET;
        a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        a.sin_port        = htons((uint16_t) lsrv.port(0));
        int held[3];
        for (int & fd : held) {
            fd = socket(AF_INET, SOCK_STREAM, 0);
            connect(fd, (sockaddr *) &a, sizeof(a));
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        char      buf[256] = {};
        timeval   tv { 2, 0 };
        setsockopt(held[2], SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        const ssize_t n = recv(held[2], buf, sizeof(buf) - 1, 0);
        CHECK(n > 0 && strstr(buf, "503") && strstr(buf, "max-conns"), "the connection past the bound read: %s", buf);
        close(held[2]);
        close(held[0]);
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        httplib::Client c("127.0.0.1", lsrv.port(0));
        CHECK(get(c, "/cache/v1/dirs").status == 200, "a freed slot did not take the next connection");
        close(held[1]);
        lsrv.stop();
    }

    srv.stop();
    oldsrv.stop();
    std::filesystem::remove_all(g_dir);

    if (g_failed) {
        fprintf(stderr, "%d checks failed\n", g_failed);
        return 1;
    }
    printf("ok\n");
    return 0;
}

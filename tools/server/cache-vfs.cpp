#include "cache-vfs.h"

#if defined(LLAMA_CACHE_SERVE_STANDALONE)
// [serve-start] the sidecar links no model libraries: on a HIP build those pulled the ROCm and LLVM stacks into a
// process that only serves files, and loading them was most of its restart
#    include <cstdio>
#    define LOG_INF(...) fprintf(stderr, __VA_ARGS__)
#    define LOG_WRN(...) fprintf(stderr, __VA_ARGS__)
#else
#    include "log.h"
#endif

#include <cpp-httplib/httplib.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <thread>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

std::atomic<uint64_t> g_cache_read_units{0};
std::atomic<uint64_t> g_cache_peer_bytes_in{0};
std::atomic<uint64_t> g_cache_read_refused{0};

uint64_t cache_read_counted() {
    return g_cache_read_units.load(std::memory_order_relaxed) + g_cache_peer_bytes_in.load(std::memory_order_relaxed);
}

#if !defined(_WIN32)
#  include <fcntl.h>
#  include <sys/resource.h>
#  include <sys/socket.h>
#  include <sys/stat.h>
#  include <sys/syscall.h>
#  include <unistd.h>
#endif

#if defined(__linux__)
#  include <sys/xattr.h>
#endif

#if defined(LLAMA_CACHE_ZSTD)
#  include <zstd.h>
#endif

static constexpr const char * VFS_SCHEME = "http://";

cache_vfs_counters & cache_vfs_stats() {
    static cache_vfs_counters c;
    return c;
}

static int64_t vfs_now_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
}

static std::mutex          g_rate_mtx;
static double              g_rate_bytes_per_us = 0.0;
static int64_t             g_rate_next_us      = 0;

void cache_vfs_set_rate(double mb_per_s) {
    std::lock_guard<std::mutex> lk(g_rate_mtx);
    g_rate_bytes_per_us = mb_per_s > 0.0 ? mb_per_s : 0.0; // 1 MB/s = 1 byte/us
}

// one bucket for every transfer of the process: the slot it reserves starts when the ones before it end
static void vfs_rate_wait(size_t n) {
    if (n < (1u << 20)) {
        return;
    }

    int64_t wait_us = 0;
    {
        std::lock_guard<std::mutex> lk(g_rate_mtx);
        if (g_rate_bytes_per_us <= 0.0) {
            return;
        }
        const int64_t now   = vfs_now_us();
        const int64_t start = std::max(now, g_rate_next_us);
        g_rate_next_us = start + (int64_t) ((double) n / g_rate_bytes_per_us);
        wait_us = start - now;
    }

    if (wait_us > 0) {
        std::this_thread::sleep_for(std::chrono::microseconds(wait_us));
    }
}

bool cache_vfs_remote(const std::string & path) {
    return path.rfind(VFS_SCHEME, 0) == 0;
}

// http://HOST:PORT/dN[/name] -> base, N, name
static bool vfs_split(const std::string & path, std::string & base, int & dir, std::string & name) {
    if (!cache_vfs_remote(path)) {
        return false;
    }

    const size_t host_at = std::strlen(VFS_SCHEME);
    const size_t slash   = path.find('/', host_at);

    if (slash == std::string::npos || slash + 2 > path.size() || path[slash + 1] != 'd') {
        return false;
    }

    base = path.substr(0, slash);

    const size_t name_at = path.find('/', slash + 1);
    const std::string d  = path.substr(slash + 2, name_at == std::string::npos ? std::string::npos : name_at - slash - 2);

    if (d.empty() || d.find_first_not_of("0123456789") != std::string::npos) {
        return false;
    }

    dir  = std::atoi(d.c_str());
    name = name_at == std::string::npos ? std::string() : path.substr(name_at + 1);

    return true;
}

std::string cache_vfs_base(const std::string & path) {
    std::string base;
    std::string name;
    int         dir = 0;

    return vfs_split(path, base, dir, name) ? base : std::string();
}

// a peer that does not answer is skipped for a few seconds: the loop lists peers on a miss, and a dead one must
// not cost every request a connect timeout
static std::mutex                     g_down_mtx;
static std::map<std::string, int64_t> g_down_until;
static std::map<std::string, int>     g_down_fails;   // failures in a row, for the window's backoff

// [loop-io] see cache_vfs_mark_loop_thread()
static thread_local bool    t_loop_thread = false;
static thread_local int64_t t_deadline_us = 0;

void cache_vfs_mark_loop_thread() {
    t_loop_thread = true;
}

cache_vfs_deadline::cache_vfs_deadline(int64_t ms) : prev_us(t_deadline_us) {
    const int64_t d = vfs_now_us() + ms * 1000;
    t_deadline_us = prev_us != 0 ? std::min(prev_us, d) : d;
}

cache_vfs_deadline::~cache_vfs_deadline() {
    t_deadline_us = prev_us;
}

// the time a request from this thread may take, < 0 when its deadline passed; 0 = no bound
static int64_t vfs_budget_us() {
    // the loop's own bound: a listing or a header over a working link is milliseconds, and the bound is the time
    // without a byte, not the transfer's length
    constexpr int64_t loop_us = 300 * 1000;
    if (t_deadline_us == 0) {
        return t_loop_thread ? loop_us : 0;
    }
    const int64_t rem = t_deadline_us - vfs_now_us();
    return rem > 0 ? (t_loop_thread ? std::min<int64_t>(rem, loop_us) : rem) : -1;
}

// [hol] bumped when a peer goes down or its down window ends: waits priced against its records ask again
static std::atomic<uint64_t> g_peer_epoch{0};

uint64_t cache_vfs_peer_epoch() {
    return g_peer_epoch.load(std::memory_order_relaxed);
}

static thread_local bool t_try_down = false;

cache_vfs_try_down::cache_vfs_try_down() : prev(t_try_down) {
    t_try_down = true;
}

cache_vfs_try_down::~cache_vfs_try_down() {
    t_try_down = prev;
}

static bool vfs_is_down(const std::string & base) {
    std::lock_guard<std::mutex> lk(g_down_mtx);
    const auto it = g_down_until.find(base);
    if (it == g_down_until.end()) {
        return false;
    }
    if (vfs_now_us() < it->second) {
        return !t_try_down;
    }
    g_down_until.erase(it);
    g_peer_epoch++;
    return false;
}

// the window starts when the failed request returned, and doubles per failure in a row: a window no longer than the
// read timeout let every request of one refresh try the hung peer again (lu1/lu3 16:00: 78.6 s and 90.1 s on the loop)
static void vfs_mark_down(const std::string & base) {
    std::lock_guard<std::mutex> lk(g_down_mtx);
    const bool was_up = g_down_until.find(base) == g_down_until.end();
    const int  fails  = std::min(++g_down_fails[base], 6);
    g_down_until[base] = vfs_now_us() + std::min<int64_t>((int64_t) 5000000 << (fails - 1), 120000000);
    if (was_up) {
        g_peer_epoch++;
    }
}

static void vfs_mark_up(const std::string & base) {
    std::lock_guard<std::mutex> lk(g_down_mtx);
    g_down_fails.erase(base);
}

// a request bounded by this thread's budget: the client's timeouts for this call only
struct vfs_bound {
    httplib::Client & c;
    bool              on = false;
    vfs_bound(httplib::Client & c_, int64_t budget_us) : c(c_) {
        if (budget_us > 0) {
            on = true;
            const int64_t conn = std::min<int64_t>(budget_us, 300 * 1000);
            // [shutdown-bound] the budget bounds the whole call between reads; one read without a byte is a peer
            // that is gone, and a long budget must not turn a hung peer into a call the stop waits out
            const int64_t read = std::min<int64_t>(budget_us, 5 * 1000 * 1000);
            c.set_connection_timeout(0, (time_t) conn);
            c.set_read_timeout((time_t) (read / 1000000), (time_t) (read % 1000000));
        }
    }
    ~vfs_bound() {
        if (on) {
            c.set_connection_timeout(0, 500 * 1000);
            c.set_read_timeout(5, 0);
        }
    }
};

//
// [stripe] the paths to one peer: its base URL and any --cache-tier-peer-alt. A read goes to the path that would finish
// it first, judged by the bytes each path has in flight and the rate it delivered while busy
//

struct vfs_path {
    std::string url;
    uint64_t    inflight   = 0;   // bytes asked for and not yet in
    int         n_inflight = 0;
    int64_t     busy_since = 0;
    double      bytes_done = 0;   // raw bytes delivered, decayed
    double      busy_us    = 0;   // time with at least one request in flight, decayed
    uint64_t    total      = 0;
    uint64_t    wire       = 0;
    int         max_inflight = 0; // [path-cap] ALT@N: at most N requests at once on this path, 0 = no cap
};

static std::mutex                                     g_paths_mtx;
static std::map<std::string, std::vector<vfs_path>>   g_paths;
static int                                            g_streams  = 1;
static std::atomic<bool>                              g_compress{false};

// [path-cap] ALT may end in @N: the path carries at most N requests at once (a LAN that also carries client
// streams). A capped path is taken only while it has room, or when every other path is down
void cache_vfs_add_path(const std::string & base, const std::string & alt_spec) {
    std::string alt = alt_spec;
    int         cap = 0;
    const size_t at = alt.rfind('@');
    if (at != std::string::npos && at > alt.find("://") + 3 && alt.find('/', at) == std::string::npos) {
        cap = std::max(0, std::atoi(alt.c_str() + at + 1));
        alt = alt.substr(0, at);
    }
    std::lock_guard<std::mutex> lk(g_paths_mtx);
    auto & v = g_paths[base];
    if (v.empty()) {
        v.push_back(vfs_path{});
        v.back().url = base;
    }
    for (auto & p : v) {
        if (p.url == alt) {
            p.max_inflight = cap;
            return;
        }
    }
    v.push_back(vfs_path{});
    v.back().url          = alt;
    v.back().max_inflight = cap;
}

void cache_vfs_set_streams(int n) {
    std::lock_guard<std::mutex> lk(g_paths_mtx);
    g_streams = std::max(1, std::min(n, 32));
}

bool cache_vfs_compress_built() {
#if defined(LLAMA_CACHE_ZSTD)
    return true;
#else
    return false;
#endif
}

bool cache_vfs_set_compress(bool on) {
    g_compress = on && cache_vfs_compress_built();
    return g_compress.load() == on;
}

std::string cache_vfs_path_summary() {
    std::lock_guard<std::mutex> lk(g_paths_mtx);
    std::string out;
    for (const auto & kv : g_paths) {
        if (kv.second.size() < 2) {
            continue; // a peer with one path has nothing to compare
        }
        for (const auto & p : kv.second) {
            char buf[256];
            snprintf(buf, sizeof(buf), "%s%s %.1f MiB (wire %.1f) at %.0f MB/s", out.empty() ? "" : ", ",
                     p.url.c_str(), p.total / 1048576.0, p.wire / 1048576.0,
                     p.busy_us > 0 ? p.bytes_done / p.busy_us : 0.0);
            out += buf;
        }
    }
    return out;
}

// one keep-alive client per thread and owner: httplib's client is not shared between threads
static httplib::Client & vfs_client(const std::string & base) {
    thread_local std::map<std::string, std::unique_ptr<httplib::Client>> clients;

    auto & c = clients[base];

    if (!c) {
        c = std::make_unique<httplib::Client>(base);
        c->set_keep_alive(true);
        c->set_connection_timeout(0, 500 * 1000);
        // a peer that went silent mid-range is asked again from the bytes already in, not waited out
        c->set_read_timeout(5, 0);
        c->set_write_timeout(30, 0);
        c->set_tcp_nodelay(true);
    }

    return *c;
}

// every URL of a peer, its base first
static std::vector<std::string> vfs_urls(const std::string & base) {
    std::lock_guard<std::mutex> lk(g_paths_mtx);
    const auto it = g_paths.find(base);
    if (it == g_paths.end()) {
        return { base };
    }
    std::vector<std::string> out;
    for (const auto & p : it->second) {
        out.push_back(p.url);
    }
    return out;
}

// [peer-wait] every path to the peer this path names is in its down window
bool cache_vfs_down(const std::string & path) {
    const std::string base = cache_vfs_base(path);
    if (base.empty()) {
        return false;
    }
    for (const auto & url : vfs_urls(base)) {
        if (!vfs_is_down(url)) {
            return false;
        }
    }
    return true;
}

void cache_vfs_expire_down() {
    std::vector<std::string> urls;
    {
        std::lock_guard<std::mutex> lk(g_down_mtx);
        for (const auto & d : g_down_until) {
            urls.push_back(d.first);
        }
    }
    for (const auto & u : urls) {
        (void) vfs_is_down(u);
    }
}

static bool vfs_get(const std::string & base, const std::string & route, std::string & body, int & status,
                    std::string & err) {
    bool tried = false;

    for (const auto & url : vfs_urls(base)) {
        if (vfs_is_down(url)) {
            continue;
        }
        const int64_t budget = vfs_budget_us();
        if (budget < 0) {
            err = url + route + ": the caller's deadline passed";
            return false;
        }
        tried = true;

        httplib::Result res;
        {
            vfs_bound b(vfs_client(url), budget);
            res = vfs_client(url).Get(route);
        }

        if (!res) {
            err = url + route + ": " + httplib::to_string(res.error());
            vfs_mark_down(url);
            cache_vfs_stats().failures++;
            continue;
        }
        vfs_mark_up(url);

        status = res->status;
        body   = std::move(res->body);

        return true;
    }

    if (!tried) {
        err = base + " is down";
    }

    return false;
}

int cache_vfs_dirs(const std::string & base, std::string & err) {
    std::string body;
    int         status = 0;

    if (!vfs_get(base, "/cache/v1/dirs", body, status, err) || status != 200) {
        if (err.empty()) {
            err = "status " + std::to_string(status);
        }
        return 0;
    }

    return std::max(0, std::atoi(body.c_str()));
}

// [media-embd] the tower's rows a peer holds for an image chunk, asked by the chunk's own key
bool cache_vfs_embd_get(const std::string & base, const std::string & chunk_key_hex, std::vector<uint8_t> & out,
                        int & status, std::string & err) {
    if (chunk_key_hex.size() != 64) {
        err = "a chunk key is 64 hex digits";
        return false;
    }
    std::string body;
    status = 0;
    if (!vfs_get(base, "/cache/v1/embd/" + chunk_key_hex, body, status, err)) {
        return false;
    }
    if (status == 200) {
        out.assign(body.begin(), body.end());
    }
    return true;
}

static bool vfs_parse_entries(const std::string & body, std::vector<cache_vfs_entry> & out) {
    std::istringstream ss(body);
    std::string        line;

    while (std::getline(ss, line)) {
        if (line.empty()) {
            continue;
        }

        const size_t t1 = line.find('\t');
        const size_t t2 = t1 == std::string::npos ? std::string::npos : line.find('\t', t1 + 1);

        if (t2 == std::string::npos) {
            return false;
        }

        cache_vfs_entry e;
        e.name  = line.substr(0, t1);
        e.size  = std::strtoull(line.c_str() + t1 + 1, nullptr, 10);
        e.mtime = std::strtoll(line.c_str() + t2 + 1, nullptr, 10);
        out.push_back(std::move(e));
    }

    return true;
}

bool cache_vfs_list(const std::string & dir, std::vector<cache_vfs_entry> & out, std::string & err) {
    out.clear();

    if (!cache_vfs_remote(dir)) {
        std::error_code ec;

        for (const auto & item : std::filesystem::directory_iterator(dir, ec)) {
            std::error_code ei;

            if (!item.is_regular_file(ei)) {
                continue;
            }

            cache_vfs_entry e;
            e.name = item.path().filename().string();

            std::error_code es;
            e.size = (uint64_t) std::filesystem::file_size(item.path(), es);

            if (es) {
                continue;
            }

            const auto mt = std::filesystem::last_write_time(item.path(), es);
            e.mtime = es ? 0 : (int64_t) mt.time_since_epoch().count();

            out.push_back(std::move(e));
        }

        if (ec) {
            err = dir + ": " + ec.message();
            return false;
        }

        return true;
    }

    std::string base;
    std::string name;
    int         d = 0;

    if (!vfs_split(dir, base, d, name)) {
        err = "not a cache URL: " + dir;
        return false;
    }

    std::string body;
    int         status = 0;

    if (!vfs_get(base, "/cache/v1/list/" + std::to_string(d), body, status, err)) {
        return false;
    }

    if (status != 200) {
        err = dir + ": status " + std::to_string(status);
        return false;
    }

    return vfs_parse_entries(body, out);
}

static constexpr const char * VFS_USE_XATTR = "user.llama.used";

int64_t cache_vfs_last_use(const std::string & path) {
#if defined(__linux__)
    char          buf[32];
    const ssize_t n = ::getxattr(path.c_str(), VFS_USE_XATTR, buf, sizeof(buf) - 1);
    if (n > 0) {
        buf[n] = '\0';
        return std::strtoll(buf, nullptr, 10);
    }
#else
    (void) path;
#endif
    return 0;
}

void cache_vfs_note_use(const std::string & path) {
    std::string base;
    std::string name;
    int         d = 0;

    if (!vfs_split(path, base, d, name)) {
        cache_vfs_mark_use(path);
        return;
    }

    std::string body;
    std::string err;
    int         status = 0;
    vfs_get(base, "/cache/v1/use/" + std::to_string(d) + "/" + name, body, status, err);
}

void cache_vfs_mark_use(const std::string & path) {
#if defined(__linux__)
    if (cache_vfs_remote(path)) {
        return;
    }
    const std::string v = std::to_string((long long) time(nullptr));
    ::setxattr(path.c_str(), VFS_USE_XATTR, v.data(), v.size(), 0);
#else
    (void) path;
#endif
}

bool cache_vfs_stat(const std::string & path, uint64_t & size, int64_t * mtime) {
    if (!cache_vfs_remote(path)) {
        std::error_code ec;
        size = (uint64_t) std::filesystem::file_size(path, ec);

        if (ec) {
            return false;
        }

        if (mtime != nullptr) {
            const auto mt = std::filesystem::last_write_time(path, ec);
            *mtime = ec ? 0 : (int64_t) mt.time_since_epoch().count();
        }

        return true;
    }

    std::string base;
    std::string name;
    int         d = 0;

    if (!vfs_split(path, base, d, name) || name.empty()) {
        return false;
    }

    std::string body;
    std::string err;
    int         status = 0;

    if (!vfs_get(base, "/cache/v1/stat/" + std::to_string(d) + "/" + name, body, status, err) || status != 200) {
        return false;
    }

    std::vector<cache_vfs_entry> e;

    if (!vfs_parse_entries(body, e) || e.size() != 1) {
        return false;
    }

    size = e[0].size;

    if (mtime != nullptr) {
        *mtime = e[0].mtime;
    }

    return true;
}

//
// [wire] the compressed form of a file range: frames of at most VFS_Z_FRAME raw bytes, each
// [u32 raw][u32 len][u8 codec][u8 width][u16 0] then `len` bytes. Codec 0 is the raw bytes (what did not shrink),
// codec 1 is zstd of the frame byte-shuffled at `width` (byte k of every element together)
//

static constexpr size_t   VFS_Z_FRAME = 1u << 20;
static constexpr size_t   VFS_Z_HDR   = 12;
static constexpr uint8_t  VFS_Z_RAW   = 0;
static constexpr uint8_t  VFS_Z_ZSTD  = 1;

static void vfs_shuffle(const char * src, char * dst, size_t n, size_t w) {
    const size_t m = n / w;
    for (size_t b = 0; b < w; ++b) {
        char * o = dst + b * m;
        for (size_t i = 0; i < m; ++i) {
            o[i] = src[i * w + b];
        }
    }
    std::memcpy(dst + m * w, src + m * w, n - m * w);
}

static void vfs_unshuffle(const char * src, char * dst, size_t n, size_t w) {
    const size_t m = n / w;
    for (size_t b = 0; b < w; ++b) {
        const char * in = src + b * m;
        for (size_t i = 0; i < m; ++i) {
            dst[i * w + b] = in[i];
        }
    }
    std::memcpy(dst + m * w, src + m * w, n - m * w);
}

// a range of a file whose blocks were punched is a hole, not zeros. SEEK_HOLE names the first hole in a range in
// one syscall; a filesystem that cannot answer says EINVAL and the range is served as it always was
static bool vfs_range_has_hole(int fd, uint64_t off, uint64_t len) {
#if defined(SEEK_HOLE) && defined(SEEK_DATA)
    if (len == 0) {
        return false;
    }

    const off_t h = ::lseek(fd, (off_t) off, SEEK_HOLE);

    if (h < 0) {
        return errno == ENXIO;
    }

    return (uint64_t) h < off + len;
#else
    (void) fd;
    (void) off;
    (void) len;

    return false;
#endif
}

// the name still holds the inode this response was opened on: a record reaped, superseded or replaced under its
// name mid-read is a miss for the whole read, never a body stitched out of two files
static bool vfs_names_inode(const std::string & path, uint64_t dev, uint64_t ino) {
    struct stat st {};

    return ::stat(path.c_str(), &st) == 0 && (uint64_t) st.st_dev == dev && (uint64_t) st.st_ino == ino;
}

// [serve-pending] how long a read of a record the writer is still writing waits for it, and how old the record's
// .tmp may be before it stops being a promise (a writer killed mid-write leaves one behind)
static std::atomic<int>     g_pending_wait_ms{10000};
static constexpr int64_t    VFS_PENDING_MAX_AGE_S = 60;
static constexpr const char * VFS_WRITING_SUFFIX = ".tmp";

void cache_vfs_set_pending_wait_ms(int ms) {
    g_pending_wait_ms = ms;
}

// whether <dir>/<name> is a record being written: its own .tmp is there - the writer puts the record's header in it
// and the row data after, and renames it onto <name> when the record is whole - and is recent enough to be one
static bool vfs_pending(const std::string & dir, const std::string & name) {
    if (g_pending_wait_ms.load() <= 0) {
        return false;
    }

    struct stat st {};

    if (::stat((dir + "/" + name + VFS_WRITING_SUFFIX).c_str(), &st) != 0) {
        return false;
    }

    return (int64_t) time(nullptr) - (int64_t) st.st_mtime <= VFS_PENDING_MAX_AGE_S;
}

// a record that is being written is not a miss yet: wait for it to land, bounded by g_pending_wait_ms. Used by every
// route that would otherwise answer 404 for a name that is on its way (a peer reading this box while it flushes)
static bool vfs_wait_pending(const std::string & dir, const std::string & name) {
    const int wait_ms = g_pending_wait_ms.load();

    if (wait_ms <= 0 || !vfs_pending(dir, name)) {
        return false;
    }

    const std::string path = dir + "/" + name;
    const int64_t     end  = vfs_now_us() + (int64_t) wait_ms * 1000;
    std::error_code   ec;

    while (!std::filesystem::exists(path, ec)) {
        if (vfs_now_us() >= end) {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }

    return true;
}

// the compression work runs below the decode threads: a fetch must not take cycles from a box's own requests
static void vfs_nice_thread() {
#if defined(__linux__)
    thread_local bool done = false;
    if (!done) {
        done = true;
        setpriority(PRIO_PROCESS, (id_t) syscall(SYS_gettid), 10);
    }
#endif
}

namespace {
// the reader's side of a compressed range: frames are decoded into the caller's buffer as they arrive
struct vfs_unz {
    char *            dst  = nullptr;
    size_t            n    = 0;
    size_t            got  = 0;
    size_t            wire = 0;
    int64_t           us   = 0;
    std::string       pend;
    std::vector<char> tmp;
    bool              bad  = false;

    bool feed(const char * data, size_t len) {
        wire += len;
        pend.append(data, len);

        size_t at = 0;

        while (pend.size() - at >= VFS_Z_HDR) {
            uint32_t raw = 0;
            uint32_t clen = 0;
            std::memcpy(&raw, pend.data() + at, 4);
            std::memcpy(&clen, pend.data() + at + 4, 4);
            const uint8_t codec = (uint8_t) pend[at + 8];
            const uint8_t width = (uint8_t) pend[at + 9];

            if (raw > VFS_Z_FRAME || got + raw > n || width == 0) {
                bad = true;
                return false;
            }
            if (pend.size() - at - VFS_Z_HDR < clen) {
                break;
            }

            const char * src = pend.data() + at + VFS_Z_HDR;
            const int64_t t0 = vfs_now_us();

            if (codec == VFS_Z_RAW) {
                if (clen != raw) {
                    bad = true;
                    return false;
                }
                std::memcpy(dst + got, src, raw);
            } else if (codec == VFS_Z_ZSTD) {
#if defined(LLAMA_CACHE_ZSTD)
                thread_local ZSTD_DCtx * dctx = ZSTD_createDCtx();
                tmp.resize(raw);
                const size_t r = ZSTD_decompressDCtx(dctx, tmp.data(), raw, src, clen);
                if (ZSTD_isError(r) || r != raw) {
                    bad = true;
                    return false;
                }
                vfs_unshuffle(tmp.data(), dst + got, raw, width);
#else
                bad = true;
                return false;
#endif
            } else {
                bad = true;
                return false;
            }

            us  += vfs_now_us() - t0;
            got += raw;
            at  += VFS_Z_HDR + clen;
        }

        pend.erase(0, at);

        return true;
    }
};
}

// the path a read of n bytes to `base` should take: the one that would finish it first. -1 when every path is down
static int vfs_pick(const std::string & base, size_t n, const std::vector<char> & skip, std::string & url) {
    std::lock_guard<std::mutex> lk(g_paths_mtx);

    auto it = g_paths.find(base);
    if (it == g_paths.end()) {
        it = g_paths.emplace(base, std::vector<vfs_path>(1)).first;
        it->second[0].url = base;
    }

    auto & v    = it->second;
    int    best = -1;
    double best_t = 0.0;

    // [path-cap] a capped path at its cap is left out while an uncapped path is up
    bool other_up = false;
    for (size_t i = 0; i < v.size(); ++i) {
        if (v[i].max_inflight == 0 && !(i < skip.size() && skip[i]) && !vfs_is_down(v[i].url)) {
            other_up = true;
            break;
        }
    }

    for (size_t i = 0; i < v.size(); ++i) {
        if ((i < skip.size() && skip[i]) || vfs_is_down(v[i].url)) {
            continue;
        }
        if (v[i].max_inflight > 0 && v[i].n_inflight >= v[i].max_inflight && other_up) {
            continue;
        }
        // a path not measured yet is taken to run at 1 GB/s until 4 MiB have come through it
        const double rate = v[i].bytes_done >= (4u << 20) && v[i].busy_us > 0 ? v[i].bytes_done / v[i].busy_us : 1000.0;
        const double t    = (double) (v[i].inflight + n) / std::max(rate, 1.0);
        if (best < 0 || t < best_t) {
            best   = (int) i;
            best_t = t;
        }
    }

    if (best >= 0) {
        auto & p = v[best];
        if (p.n_inflight++ == 0) {
            p.busy_since = vfs_now_us();
        }
        p.inflight += n;
        url = p.url;
    }

    return best;
}

static void vfs_done(const std::string & base, int i, size_t n, size_t got, size_t wire) {
    std::lock_guard<std::mutex> lk(g_paths_mtx);

    auto & p = g_paths[base][i];
    p.inflight -= std::min<uint64_t>(p.inflight, n);
    p.bytes_done += (double) got;
    p.total += got;
    p.wire  += wire;

    if (--p.n_inflight == 0) {
        p.busy_us += (double) (vfs_now_us() - p.busy_since);
    }

    // a rate that follows the link as it is now: the history halves past 2 GB
    if (p.bytes_done > 2e9) {
        p.bytes_done /= 2;
        p.busy_us    /= 2;
    }
}

// [peer-retry] how long a connection the peer refused or dropped is asked again, with a backoff, before the peer
// counts as down: a serve that restarts is back in about a second, and a down peer costs a restore its rung
static int64_t vfs_retry_us() {
    static const int64_t us = [] {
        const char * e = std::getenv("LLAMA_CACHE_VFS_RETRY_MS");
        return (int64_t) (e != nullptr ? std::max(0, std::atoi(e)) : 3000) * 1000;
    }();
    return us;
}

static bool vfs_conn_error(httplib::Error e) {
    return e == httplib::Error::Connection || e == httplib::Error::Read || e == httplib::Error::Write ||
           e == httplib::Error::ConnectionClosed || e == httplib::Error::ConnectionTimeout ||
           e == httplib::Error::Timeout;
}

// one range of a remote file into dst, over whichever of the peer's paths would finish it first. A connection that
// fails is asked again with a backoff (another path first, when there is one); the bytes that came in stay and the
// next request asks for the rest of the range only. A peer already in its down window gets one try, no backoff
static bool vfs_pread_any(const std::string & base, const std::string & route_base, uint64_t off, size_t n,
                          char * dst, std::string & err) {
    const bool ask_z = g_compress.load();
    auto &     st    = cache_vfs_stats();

    const int64_t t_begin  = vfs_now_us();
    const bool    was_down = vfs_is_down(base);
    int64_t       backoff  = 50 * 1000;
    size_t        done     = 0;   // the bytes of the range that are in dst already
    size_t        wire_all = 0;
    int64_t       unz_us   = 0;

    std::vector<char> skip;

    for (int attempt = 0;; ++attempt) {
        std::string url;
        int         pi = vfs_pick(base, n - done, skip, url);

        if (pi < 0 && !skip.empty()) {
            // every path was tried once: the backoff below decides whether they are tried again
            skip.assign(skip.size(), 0);
            pi = vfs_pick(base, n - done, skip, url);
        }
        if (pi < 0) {
            // every path is in its down window: one plain attempt on the base, so the read itself finds out
            if (attempt > 0 || !was_down) {
                err = base + " is down";
                return false;
            }
            std::lock_guard<std::mutex> lk(g_paths_mtx);
            auto & v = g_paths[base];
            if (v.empty()) {
                v.resize(1);
                v[0].url = base;
            }
            pi = 0;
            v[0].n_inflight++;
            v[0].busy_since = vfs_now_us();
            v[0].inflight  += n - done;
            url = v[0].url;
        }

        if (skip.size() <= (size_t) pi) {
            skip.resize(pi + 1, 0);
        }
        skip[pi] = 1;

        const uint64_t    at    = off + done;
        const size_t      want  = n - done;
        const std::string route = route_base + "?off=" + std::to_string(at) + "&len=" + std::to_string(want);

        const int64_t t0 = vfs_now_us();

        size_t  got    = 0;
        int     status = 0;
        bool    z      = false;
        vfs_unz unz;
        unz.dst = dst + done;
        unz.n   = want;

        httplib::Headers hdrs;
        if (ask_z) {
            hdrs.emplace("X-Cache-Z", "1");
        }

        const int64_t budget = vfs_budget_us();
        if (budget < 0) {
            vfs_done(base, pi, want, 0, 0);
            err = url + route + ": the caller's deadline passed";
            return false;
        }
        vfs_bound bound(vfs_client(url), budget);
        auto res = vfs_client(url).Get(route, hdrs,
                [&](const httplib::Response & r) {
                    status = r.status;
                    z      = r.get_header_value("X-Cache-Z") == "1";
                    return r.status == 200;
                },
                [&](const char * data, size_t len) {
                    g_cache_peer_bytes_in.fetch_add(len, std::memory_order_relaxed);
                    if (z) {
                        return unz.feed(data, len);
                    }
                    if (got + len > want) {
                        return false;
                    }
                    std::memcpy(dst + done + got, data, len);
                    got += len;
                    return true;
                });

        if (z) {
            // a compressed frame is whole or not there: only the frames that decoded count
            got = unz.bad ? 0 : unz.got;
        }

        const size_t wire = z ? unz.wire : got;

        vfs_done(base, pi, want, res && status == 200 && got == want ? got : 0, wire);
        wire_all += wire;
        unz_us   += unz.us;

        if (res && status == 200 && got == want && (!z || (!unz.bad && unz.pend.empty()))) {
            vfs_mark_up(url);
            st.bytes += n;
            st.bytes_wire += wire_all;
            st.requests++;
            st.us += (uint64_t) (vfs_now_us() - t0);
            st.us_unz += (uint64_t) unz_us;
            return true;
        }

        // a status other than 200 cancels the read in the response handler, so the result is an error with the
        // server's answer in `status`: that is the answer (410 punched, 404 gone), not a connection problem
        const bool answered = status != 0 && status != 200;
        err = url + route + ": " + (answered || res ? "status " + std::to_string(status) : httplib::to_string(res.error())) +
              ", " + std::to_string(got) + " of " + std::to_string(want) + " bytes" + (unz.bad ? " (bad frame)" : "");
        st.failures++;

        // a range the server answered no to is not a path problem
        if (answered) {
            return false;
        }

        // [peer-retry] what came in stays: the next request asks for the rest of the range
        if (!unz.bad) {
            done += got;
            if (got > 0) {
                st.resumed++;
            }
        }

        const bool conn = !res && vfs_conn_error(res.error());
        const bool more = conn && !was_down && vfs_now_us() - t_begin + backoff <= vfs_retry_us() &&
                          (t_deadline_us == 0 || vfs_now_us() + backoff < t_deadline_us);

        if (!more) {
            if (conn) {
                vfs_mark_down(url);
            }
            return false;
        }

        // another path is asked at once; the same one after the backoff
        if (std::find(skip.begin(), skip.end(), 0) == skip.end() || vfs_urls(base).size() <= 1) {
            std::this_thread::sleep_for(std::chrono::microseconds(backoff));
            backoff = std::min<int64_t>(backoff * 2, 1000 * 1000);
        }
        st.retries++;
    }
}

bool cache_vfs_pread(const std::string & path, uint64_t off, size_t n, void * dst, std::string & err) {
    if (n == 0) {
        return true;
    }

    if (!cache_vfs_remote(path)) {
        std::ifstream f(path, std::ios::binary);

        if (!f || !f.seekg((std::streamoff) off) || !f.read(static_cast<char *>(dst), (std::streamsize) n)) {
            err = "cannot read " + std::to_string(n) + " bytes at " + std::to_string(off) + " of " + path;
            return false;
        }

        return true;
    }

    std::string base;
    std::string name;
    int         d = 0;

    if (!vfs_split(path, base, d, name) || name.empty()) {
        err = "not a cache URL: " + path;
        return false;
    }

    vfs_rate_wait(n);

    const std::string route_base = "/cache/v1/file/" + std::to_string(d) + "/" + name;

    int streams = 1;
    {
        std::lock_guard<std::mutex> lk(g_paths_mtx);
        streams = g_streams;
    }

    constexpr size_t SPLIT = 16u << 20;

    if (streams <= 1 || n <= SPLIT) {
        return vfs_pread_any(base, route_base, off, n, static_cast<char *>(dst), err);
    }

    // [stripe] a big read as parallel ranges, each to the path that would finish it first
    const size_t piece    = std::max<size_t>(4u << 20, (n + (size_t) streams * 2 - 1) / ((size_t) streams * 2));
    const size_t n_pieces = (n + piece - 1) / piece;
    const size_t n_thr    = std::min<size_t>((size_t) streams, n_pieces);

    std::atomic<size_t> next{0};
    std::atomic<bool>   failed{false};
    std::mutex          err_mtx;

    const auto work = [&] {
        for (;;) {
            const size_t i = next++;
            if (i >= n_pieces || failed) {
                return;
            }
            const size_t at  = i * piece;
            const size_t len = std::min(piece, n - at);
            std::string  e;
            if (!vfs_pread_any(base, route_base, off + at, len, static_cast<char *>(dst) + at, e)) {
                failed = true;
                std::lock_guard<std::mutex> lk(err_mtx);
                err = e;
                return;
            }
        }
    };

    std::vector<std::thread> thr;
    for (size_t t = 1; t < n_thr; ++t) {
        thr.emplace_back(work);
    }
    work();
    for (auto & t : thr) {
        t.join();
    }

    return !failed;
}

// a seekable read of a remote file: small reads come out of a block it fetched, a read of a block or more goes
// straight into the caller's buffer
class vfs_remote_buf : public std::streambuf {
public:
    vfs_remote_buf(std::string path, uint64_t size) : path_(std::move(path)), size_(size) {}

    bool failed() const { return failed_; }

protected:
    int_type underflow() override {
        if (gptr() < egptr()) {
            return traits_type::to_int_type(*gptr());
        }

        const uint64_t at = tell();

        if (at >= size_) {
            return traits_type::eof();
        }

        const size_t n = (size_t) std::min<uint64_t>(BLOCK, size_ - at);

        blk_.resize(n);

        std::string err;

        if (!cache_vfs_pread(path_, at, n, blk_.data(), err)) {
            LOG_WRN("cache vfs: %s\n", err.c_str());
            failed_ = true;
            return traits_type::eof();
        }

        base_ = at;
        setg(blk_.data(), blk_.data(), blk_.data() + n);

        return traits_type::to_int_type(*gptr());
    }

    std::streamsize xsgetn(char * s, std::streamsize n) override {
        std::streamsize done = 0;

        // what the block already holds
        const std::streamsize have = egptr() - gptr();

        if (have > 0) {
            const std::streamsize take = std::min(have, n);
            std::memcpy(s, gptr(), (size_t) take);
            gbump((int) take);
            done += take;
        }

        if (done == n) {
            return done;
        }

        const uint64_t at   = tell();
        const uint64_t left = at < size_ ? size_ - at : 0;
        const size_t   want = (size_t) std::min<uint64_t>((uint64_t) (n - done), left);

        if (want >= BLOCK) {
            std::string err;

            if (!cache_vfs_pread(path_, at, want, s + done, err)) {
                LOG_WRN("cache vfs: %s\n", err.c_str());
                failed_ = true;
                return done;
            }

            reposition(at + want);

            return done + (std::streamsize) want;
        }

        return done + std::streambuf::xsgetn(s + done, n - done);
    }

    pos_type seekoff(off_type off, std::ios_base::seekdir dir, std::ios_base::openmode) override {
        int64_t target = 0;

        if (dir == std::ios_base::beg) {
            target = off;
        } else if (dir == std::ios_base::cur) {
            target = (int64_t) tell() + off;
        } else {
            target = (int64_t) size_ + off;
        }

        return seekpos((pos_type) target, std::ios_base::in);
    }

    pos_type seekpos(pos_type pos, std::ios_base::openmode) override {
        const int64_t target = (int64_t) pos;

        if (target < 0 || (uint64_t) target > size_) {
            return pos_type(off_type(-1));
        }

        if (eback() != nullptr && (uint64_t) target >= base_ && (uint64_t) target < base_ + (uint64_t) (egptr() - eback())) {
            setg(eback(), eback() + (target - (int64_t) base_), egptr());
        } else {
            reposition((uint64_t) target);
        }

        return pos;
    }

    std::streamsize showmanyc() override {
        const uint64_t at = tell();
        return at < size_ ? (std::streamsize) (size_ - at) : -1;
    }

private:
    static constexpr size_t BLOCK = 1u << 20;

    uint64_t tell() const {
        return eback() == nullptr ? base_ : base_ + (uint64_t) (gptr() - eback());
    }

    void reposition(uint64_t at) {
        base_ = at;
        setg(nullptr, nullptr, nullptr);
    }

    std::string       path_;
    uint64_t          size_   = 0;
    uint64_t          base_   = 0;
    std::vector<char> blk_;
    bool              failed_ = false;
};

class vfs_remote_istream : public std::istream {
public:
    vfs_remote_istream(const std::string & path, uint64_t size, bool ok) : std::istream(nullptr), buf_(path, size) {
        rdbuf(&buf_);

        if (!ok) {
            setstate(std::ios::failbit);
        }
    }

private:
    vfs_remote_buf buf_;
};

std::unique_ptr<std::istream> cache_vfs_istream(const std::string & path) {
    if (!cache_vfs_remote(path)) {
        return std::make_unique<std::ifstream>(path, std::ios::binary);
    }

    uint64_t size = 0;
    const bool ok = cache_vfs_stat(path, size, nullptr);

    return std::make_unique<vfs_remote_istream>(path, size, ok);
}

bool cache_vfs_post(const std::string & base, const std::string & route,
                    const std::vector<std::pair<const void *, size_t>> & pieces, int & status, std::string & reply,
                    std::string & err) {
    // the first path that is up: a forward is one body and goes whole down one link
    std::string url;
    for (const auto & u : vfs_urls(base)) {
        if (!vfs_is_down(u)) {
            url = u;
            break;
        }
    }

    if (url.empty()) {
        err = base + " is down";
        return false;
    }

    size_t total = 0;

    for (const auto & p : pieces) {
        total += p.second;
    }

    // a provider over the pieces: httplib asks for [offset, offset+length) of the whole body
    auto provider = [&](size_t offset, size_t length, httplib::DataSink & sink) {
        size_t at = 0;

        for (const auto & p : pieces) {
            if (offset < at + p.second) {
                const size_t in   = offset - at;
                const size_t take = std::min(p.second - in, std::min<size_t>(length, 8u << 20));

                return sink.write(static_cast<const char *>(p.first) + in, take);
            }
            at += p.second;
        }

        return false;
    };

    vfs_rate_wait(total);

    const int64_t t0 = vfs_now_us();

    const int64_t budget = vfs_budget_us();
    if (budget < 0) {
        err = url + route + ": the caller's deadline passed";
        return false;
    }
    httplib::Result res;
    {
        vfs_bound b(vfs_client(url), budget);
        res = vfs_client(url).Post(route, total, provider, "application/octet-stream");
    }

    if (!res) {
        err = url + route + ": " + httplib::to_string(res.error());
        if (res.error() == httplib::Error::Connection || res.error() == httplib::Error::ConnectionTimeout ||
                res.error() == httplib::Error::Read) {
            vfs_mark_down(url);
        }
        cache_vfs_stats().failures++;
        return false;
    }

    status = res->status;
    reply  = res->body;

    cache_vfs_stats().bytes_sent += total;
    cache_vfs_stats().us += (uint64_t) (vfs_now_us() - t0);

    return true;
}

bool cache_vfs_post_parts(const std::string & base, const std::string & route, const std::vector<cache_vfs_part> & parts,
                          int & status, std::string & reply, std::string & err) {
    std::string url;
    for (const auto & u : vfs_urls(base)) {
        if (!vfs_is_down(u)) {
            url = u;
            break;
        }
    }
    if (url.empty()) {
        err = base + " is down";
        return false;
    }

    size_t total = 0;
    for (const auto & p : parts) {
        total += p.n;
    }

    std::string why;
    // the whole body in the first call: a producer reads its source once and cannot be asked to start over
    auto provider = [&](size_t offset, size_t, httplib::DataSink & sink) {
        if (offset != 0) {
            why = "the send restarted";
            return false;
        }
        for (const auto & p : parts) {
            if (!p.produce) {
                for (size_t at = 0; at < p.n;) {
                    const size_t k = std::min<size_t>(p.n - at, 8u << 20);
                    if (!sink.write(static_cast<const char *>(p.p) + at, k)) {
                        return false;
                    }
                    at += k;
                }
                continue;
            }
            size_t got = 0;
            const bool ok = p.produce([&](const void * src, size_t k) {
                if (got + k > p.n || !sink.write(static_cast<const char *>(src), k)) {
                    return false;
                }
                got += k;
                return true;
            });
            if (!ok || got != p.n) {
                why = "a part did not come out whole";
                return false;
            }
        }
        return true;
    };

    vfs_rate_wait(total);

    const int64_t t0     = vfs_now_us();
    const int64_t budget = vfs_budget_us();
    if (budget < 0) {
        err = url + route + ": the caller's deadline passed";
        return false;
    }
    httplib::Result res;
    {
        vfs_bound b(vfs_client(url), budget);
        res = vfs_client(url).Post(route, total, provider, "application/octet-stream");
    }

    if (!res) {
        err = url + route + ": " + httplib::to_string(res.error()) + (why.empty() ? "" : " (" + why + ")");
        if (why.empty() && (res.error() == httplib::Error::Connection || res.error() == httplib::Error::ConnectionTimeout ||
                res.error() == httplib::Error::Read)) {
            vfs_mark_down(url);
        }
        cache_vfs_stats().failures++;
        return false;
    }

    status = res->status;
    reply  = res->body;

    cache_vfs_stats().bytes_sent += total;
    cache_vfs_stats().us += (uint64_t) (vfs_now_us() - t0);

    return true;
}

//
// the owner's side
//

namespace {
// [serve-activate] a listener systemd holds across restarts is adopted instead of bound: connects queue in its
// backlog while the process is away, so a restart refuses nothing. It is closed on stop, never shut down: a
// shutdown() ends the socket for systemd and for the next process as well
struct vfs_http_server : httplib::Server {
    int held = -1;

    void adopt(int fd) {
        svr_sock_ = fd;
        held      = fd;
    }

    // the accept loop sees the socket gone at its next idle tick; the fd is closed once the loop has ended
    void stop_serving() {
        if (held >= 0) {
            svr_sock_.exchange(INVALID_SOCKET);
        } else {
            stop();
        }
    }
};
}

struct cache_vfs_server::impl {
    std::vector<std::string>                     dirs;
    accept_fn                                    accept;
    ingest_fn                                    ingest;
    release_fn                                   release;
    flush_fn                                     flush;
    embd_fn                                      embd;
    std::vector<std::unique_ptr<vfs_http_server>> servers;
    std::vector<std::thread>                     threads;

    bool name_ok(const std::string & name) const {
        if (name.empty() || name.size() > 200 || name.find_first_not_of(
                "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-") != std::string::npos ||
                name[0] == '.') {
            return false;
        }

        return accept(name);
    }

    bool dir_ok(const std::string & d, size_t & out) const {
        if (d.empty() || d.size() > 4 || d.find_first_not_of("0123456789") != std::string::npos) {
            return false;
        }
        out = (size_t) std::atoi(d.c_str());
        return out < dirs.size();
    }

    void routes(httplib::Server & s) {
        s.Get("/cache/v1/dirs", [this](const httplib::Request &, httplib::Response & res) {
            res.set_content(std::to_string(dirs.size()) + "\n", "text/plain");
        });

        s.Get(R"(/cache/v1/list/(\d+))", [this](const httplib::Request & req, httplib::Response & res) {
            size_t d = 0;

            if (!dir_ok(req.matches[1], d)) {
                res.status = 404;
                return;
            }

            std::vector<cache_vfs_entry> all;
            std::string                  err;

            if (!cache_vfs_list(dirs[d], all, err)) {
                res.status = 503;
                res.set_content(err, "text/plain");
                return;
            }

            std::string body;

            for (const auto & e : all) {
                // [delta-stub] id stubs are read by name only
                if (!name_ok(e.name) || e.name.rfind("dls-", 0) == 0 || e.name.rfind("dlw-", 0) == 0) {
                    continue;
                }
                body += e.name + "\t" + std::to_string(e.size) + "\t" + std::to_string(e.mtime) + "\n";
            }

            // [serve-pending] a record the writer is still writing: its .tmp is there and its name is not yet, so the
            // listing names the record with a size of 0 - a peer indexes it, asks for it, and the ask is what waits
            if (g_pending_wait_ms.load() > 0) {
                std::error_code ec;

                for (const auto & entry : std::filesystem::directory_iterator(dirs[d], ec)) {
                    const std::string fn  = entry.path().filename().string();
                    const size_t      suf = strlen(VFS_WRITING_SUFFIX);

                    if (fn.size() <= suf || fn.compare(fn.size() - suf, suf, VFS_WRITING_SUFFIX) != 0) {
                        continue;
                    }

                    const std::string name = fn.substr(0, fn.size() - suf);

                    if (!name_ok(name) || all.end() != std::find_if(all.begin(), all.end(),
                            [&](const cache_vfs_entry & e) { return e.name == name; }) || !vfs_pending(dirs[d], name)) {
                        continue;
                    }

                    struct stat st {};
                    const int64_t mtime = ::stat(entry.path().c_str(), &st) == 0 ? (int64_t) st.st_mtime : 0;

                    body += name + "\t0\t" + std::to_string(mtime) + "\n";
                }
            }

            res.set_content(body, "text/plain");
        });

        s.Get(R"(/cache/v1/stat/(\d+)/([^/]+))", [this](const httplib::Request & req, httplib::Response & res) {
            size_t d = 0;
            const std::string name = req.matches[2];

            uint64_t size  = 0;
            int64_t  mtime = 0;
            bool     found = dir_ok(req.matches[1], d) && name_ok(name) && cache_vfs_stat(dirs[d] + "/" + name, size, &mtime);

            // [serve-pending] the record is on its way: wait for it rather than miss it
            if (!found && dir_ok(req.matches[1], d) && name_ok(name) && vfs_wait_pending(dirs[d], name)) {
                found = cache_vfs_stat(dirs[d] + "/" + name, size, &mtime);
            }

            if (!found) {
                res.status = 404;
                return;
            }

            res.set_content(name + "\t" + std::to_string(size) + "\t" + std::to_string(mtime) + "\n", "text/plain");
        });

        // [trim] a peer's restore of a record is a use of it: marked on the file, where the owner's trim reads it.
        // A route of its own, so the reads that only index a record's header are not uses
        s.Get(R"(/cache/v1/use/(\d+)/([^/]+))", [this](const httplib::Request & req, httplib::Response & res) {
            size_t d = 0;
            const std::string name = req.matches[2];

            if (!dir_ok(req.matches[1], d) || !name_ok(name) || name.rfind("l2p-", 0) != 0) {
                res.status = 404;
                return;
            }
            const std::string path = dirs[d] + "/" + name;
            struct stat st {};
            if (::stat(path.c_str(), &st) != 0) {
                res.status = 404;
                return;
            }
            cache_vfs_mark_use(path);
            res.set_content("ok\n", "text/plain");
        });

        s.Get(R"(/cache/v1/file/(\d+)/([^/]+))", [this](const httplib::Request & req, httplib::Response & res) {
            size_t d = 0;
            const std::string name = req.matches[2];

            if (!dir_ok(req.matches[1], d) || !name_ok(name)) {
                res.status = 404;
                return;
            }

            const std::string path = dirs[d] + "/" + name;
            int fd = ::open(path.c_str(), O_RDONLY);

            // [serve-pending] not a miss: the writer said it is writing this record, so wait for it to land
            if (fd < 0 && vfs_wait_pending(dirs[d], name)) {
                fd = ::open(path.c_str(), O_RDONLY);
            }

            if (fd < 0) {
                res.status = 404;
                return;
            }

            struct stat st {};

            if (::fstat(fd, &st) != 0) {
                ::close(fd);
                res.status = 404;
                return;
            }

            const uint64_t size = (uint64_t) st.st_size;
            const uint64_t dev  = (uint64_t) st.st_dev;
            const uint64_t ino  = (uint64_t) st.st_ino;
            const uint64_t off  = req.has_param("off") ? std::strtoull(req.get_param_value("off").c_str(), nullptr, 10) : 0;
            const uint64_t len  = req.has_param("len") ? std::strtoull(req.get_param_value("len").c_str(), nullptr, 10)
                                                       : (off <= size ? size - off : 0);

            if (off > size || len > size - off) {
                ::close(fd);
                res.status = 416;
                return;
            }

            // the record was replaced under its name between the open and now: this request is a miss, not a
            // range of one file answered from another
            if (!vfs_names_inode(path, dev, ino)) {
                ::close(fd);
                res.status = 404;
                return;
            }

            // a group the owner punched: its bytes are gone for every reader of this directory, and the zero page
            // is not them. 410, so the reader prices a prefill instead of verifying a group it cannot get
            if (vfs_range_has_hole(fd, off, len)) {
                ::close(fd);
                res.status = 410;
                return;
            }

#if defined(LLAMA_CACHE_ZSTD)
            // [wire] the reader asked and this box is willing: frames of shuffled zstd-1. Rows are f16, states f32
            if (g_compress.load() && req.get_header_value("X-Cache-Z") == "1") {
                const size_t width = name.rfind("pkp-", 0) == 0 ? 2 : 4;

                res.set_header("X-Cache-Z", "1");
                res.set_chunked_content_provider("application/octet-stream",
                    [fd, off, len, width, path, dev, ino, at = (uint64_t) 0](size_t, httplib::DataSink & sink) mutable {
                        if (at >= len) {
                            sink.done();
                            return true;
                        }

                        if (!vfs_names_inode(path, dev, ino)) {
                            return false;
                        }

                        vfs_nice_thread();

                        thread_local std::vector<char> raw;
                        thread_local std::vector<char> shuf;
                        thread_local std::vector<char> out;
                        thread_local ZSTD_CCtx *       cctx = ZSTD_createCCtx();

                        // a few frames per call: one write of each keeps the socket fed while the next compresses
                        for (int k = 0; k < 4 && at < len; ++k) {
                            const size_t n = (size_t) std::min<uint64_t>(VFS_Z_FRAME, len - at);

                            // a hole under this frame is a group the owner no longer has: the body ends here and the
                            // reader sees the short read, not zeros it would have to hash to find out
                            if (vfs_range_has_hole(fd, off + at, n)) {
                                return false;
                            }

                            raw.resize(n);

                            size_t have = 0;
                            while (have < n) {
                                const ssize_t got = ::pread(fd, raw.data() + have, n - have, (off_t) (off + at + have));
                                if (got <= 0) {
                                    return false;
                                }
                                have += (size_t) got;
                            }
#if defined(POSIX_FADV_DONTNEED)
                            ::posix_fadvise(fd, (off_t) (off + at), n, POSIX_FADV_DONTNEED);
#endif
                            const int64_t t0 = vfs_now_us();

                            shuf.resize(n);
                            vfs_shuffle(raw.data(), shuf.data(), n, width);

                            out.resize(VFS_Z_HDR + ZSTD_compressBound(n));
                            size_t  c     = ZSTD_compressCCtx(cctx, out.data() + VFS_Z_HDR, out.size() - VFS_Z_HDR,
                                                              shuf.data(), n, 1);
                            uint8_t codec = VFS_Z_ZSTD;

                            if (ZSTD_isError(c) || c >= n) {
                                std::memcpy(out.data() + VFS_Z_HDR, raw.data(), n);
                                c     = n;
                                codec = VFS_Z_RAW;
                            }

                            const uint32_t r32 = (uint32_t) n;
                            const uint32_t c32 = (uint32_t) c;
                            std::memcpy(out.data(), &r32, 4);
                            std::memcpy(out.data() + 4, &c32, 4);
                            out[8]  = (char) codec;
                            out[9]  = (char) width;
                            out[10] = 0;
                            out[11] = 0;

                            auto & st = cache_vfs_stats();
                            st.us_z        += (uint64_t) (vfs_now_us() - t0);
                            st.served_raw  += n;
                            st.served_wire += VFS_Z_HDR + c;

                            if (!sink.write(out.data(), VFS_Z_HDR + c)) {
                                return false;
                            }

                            at += n;
                        }

                        return true;
                    },
                    [fd](bool) { ::close(fd); });
                return;
            }
#endif

            res.set_content_provider((size_t) len, "application/octet-stream",
                [fd, off, path, dev, ino](size_t offset, size_t length, httplib::DataSink & sink) {
                    thread_local std::vector<char> buf;

                    const size_t n = std::min<size_t>(length, 8u << 20);

                    if (!vfs_names_inode(path, dev, ino) || vfs_range_has_hole(fd, off + offset, n)) {
                        return false;
                    }

                    buf.resize(n);

                    const ssize_t got = ::pread(fd, buf.data(), n, (off_t) (off + offset));

                    if (got <= 0) {
                        return false;
                    }

                    // served once, read once: the pages belong to the disk, not to this box's page cache
#if defined(POSIX_FADV_DONTNEED)
                    ::posix_fadvise(fd, (off_t) (off + offset), got, POSIX_FADV_DONTNEED);
#endif
                    return sink.write(buf.data(), (size_t) got);
                },
                [fd](bool) { ::close(fd); });
        });

        if (release) {
            s.Post("/cache/v1/release", [this](const httplib::Request & req, httplib::Response & res) {
                std::string reply;
                res.status = release(req.body, reply);
                res.set_content(reply, "text/plain");
            });
        }

        if (flush) {
            s.Post("/cache/v1/flush", [this](const httplib::Request & req, httplib::Response & res) {
                std::string reply;
                res.status = flush(req.body, reply);
                res.set_content(reply, "application/json");
            });
        }

        if (ingest) {
            s.Post("/cache/v1/ingest", [this](const httplib::Request &, httplib::Response & res,
                                              const httplib::ContentReader & reader) {
                std::string reply;

                const body_reader read = [&](const std::function<bool(const char *, size_t)> & sink) {
                    return reader([&](const char * data, size_t len) { return sink(data, len); });
                };

                res.status = ingest(read, reply);
                res.set_content(reply, "text/plain");
            });
        }

        if (embd) {
            s.Get(R"(/cache/v1/embd/([0-9a-f]{64}))", [this](const httplib::Request & req, httplib::Response & res) {
                std::vector<uint8_t> out;
                embd(req.matches[1], out);
                if (out.empty()) {
                    res.status = 404;
                    return;
                }
                res.set_content((const char *) out.data(), out.size(), "application/octet-stream");
            });
        }
    }
};

cache_vfs_server::cache_vfs_server(std::vector<std::string> dirs, accept_fn accept, ingest_fn ingest,
                                   release_fn release, flush_fn flush, embd_fn embd)
    : p(std::make_unique<impl>()) {
    p->release = std::move(release);
    p->flush   = std::move(flush);
    p->embd    = std::move(embd);
    p->dirs   = std::move(dirs);
    p->accept = std::move(accept);
    p->ingest = std::move(ingest);
}

cache_vfs_server::~cache_vfs_server() {
    stop();
}

namespace {
// the socket-activated fd (LISTEN_FDS, starting at 3) listening on host:port, or -1
int vfs_activated_fd(const std::string & host, int port) {
    const char * pid = std::getenv("LISTEN_PID");
    const char * nfd = std::getenv("LISTEN_FDS");
    if (pid == nullptr || nfd == nullptr || std::atoll(pid) != (long long) getpid()) {
        return -1;
    }
    const int n = std::atoi(nfd);
    for (int fd = 3; fd < 3 + n; ++fd) {
        struct sockaddr_storage ss {};
        socklen_t               len = sizeof(ss);
        if (getsockname(fd, reinterpret_cast<struct sockaddr *>(&ss), &len) != 0 || ss.ss_family != AF_INET) {
            continue;
        }
        const auto * in = reinterpret_cast<const struct sockaddr_in *>(&ss);
        char         buf[INET_ADDRSTRLEN] = {};
        inet_ntop(AF_INET, &in->sin_addr, buf, sizeof(buf));
        if (ntohs(in->sin_port) == port && (host == buf || host == "0.0.0.0")) {
            return fd;
        }
    }
    return -1;
}
}

bool cache_vfs_server::start(const std::string & host_port, std::string & err) {
    const size_t colon = host_port.rfind(':');

    if (colon == std::string::npos) {
        err = "expected HOST:PORT, got " + host_port;
        return false;
    }

    const std::string host = host_port.substr(0, colon);
    const int         port = std::atoi(host_port.c_str() + colon + 1);

    auto s = std::make_unique<vfs_http_server>();

    // a keep-alive connection holds its thread until the peer closes it or it idles out: a fixed pool smaller than the
    // readers' connections stalls every request past it for the keep-alive timeout
    s->new_task_queue = [] { return new httplib::ThreadPool(8, 128); };
    s->set_read_timeout(30, 0);
    s->set_write_timeout(30, 0);
    s->set_tcp_nodelay(true);
    // a forwarded record carries the windows the owner lacks: a first forward is the whole conversation
    s->set_payload_max_length(16ull << 30);

    p->routes(*s);

    // a restart must not wait out the TIME_WAIT sockets of the listener before it, and two processes must never
    // end up serving one address: SO_REUSEADDR on its own, never SO_REUSEPORT, which is what httplib takes
    s->set_socket_options([](socket_t sock) {
        const int yes = 1;
        ::setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
    });

    if (const int fd = vfs_activated_fd(host, port); fd >= 0) {
        s->adopt(fd);
        LOG_INF("cache vfs: serving %s on the listener systemd holds (fd %d)\n", host_port.c_str(), fd);
    } else if (!s->bind_to_port(host, port)) {
        err = "cannot bind " + host_port + ": " + strerror(errno);
        return false;
    }

    vfs_http_server * raw = s.get();

    p->servers.push_back(std::move(s));
    p->threads.emplace_back([raw] { raw->listen_after_bind(); });

    return true;
}

void cache_vfs_server::stop() {
    if (!p) {
        return;
    }

    for (auto & s : p->servers) {
        s->stop_serving();
    }

    for (auto & t : p->threads) {
        if (t.joinable()) {
            t.join();
        }
    }

    for (auto & s : p->servers) {
        if (s->held >= 0) {
            ::close(s->held);
            s->held = -1;
        }
    }

    p->threads.clear();
    p->servers.clear();
}

#include "cache-vfs.h"

#include "log.h"

#include <cpp-httplib/httplib.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <thread>

#if !defined(_WIN32)
#  include <fcntl.h>
#  include <sys/stat.h>
#  include <unistd.h>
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

static bool vfs_is_down(const std::string & base) {
    std::lock_guard<std::mutex> lk(g_down_mtx);
    const auto it = g_down_until.find(base);
    return it != g_down_until.end() && vfs_now_us() < it->second;
}

static void vfs_mark_down(const std::string & base) {
    std::lock_guard<std::mutex> lk(g_down_mtx);
    g_down_until[base] = vfs_now_us() + 5 * 1000 * 1000;
}

// one keep-alive client per thread and owner: httplib's client is not shared between threads
static httplib::Client & vfs_client(const std::string & base) {
    thread_local std::map<std::string, std::unique_ptr<httplib::Client>> clients;

    auto & c = clients[base];

    if (!c) {
        c = std::make_unique<httplib::Client>(base);
        c->set_keep_alive(true);
        c->set_connection_timeout(0, 500 * 1000);
        c->set_read_timeout(30, 0);
        c->set_write_timeout(30, 0);
        c->set_tcp_nodelay(true);
    }

    return *c;
}

static bool vfs_get(const std::string & base, const std::string & route, std::string & body, int & status,
                    std::string & err) {
    if (vfs_is_down(base)) {
        err = base + " is down";
        return false;
    }

    auto res = vfs_client(base).Get(route);

    if (!res) {
        err = base + route + ": " + httplib::to_string(res.error());
        vfs_mark_down(base);
        cache_vfs_stats().failures++;
        return false;
    }

    status = res->status;
    body   = std::move(res->body);

    return true;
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

    if (vfs_is_down(base)) {
        err = base + " is down";
        return false;
    }

    vfs_rate_wait(n);

    const int64_t t0 = vfs_now_us();

    const std::string route = "/cache/v1/file/" + std::to_string(d) + "/" + name + "?off=" + std::to_string(off) +
                              "&len=" + std::to_string(n);

    size_t got    = 0;
    int    status = 0;

    auto res = vfs_client(base).Get(route, httplib::Headers{},
            [&](const httplib::Response & r) {
                status = r.status;
                return r.status == 200;
            },
            [&](const char * data, size_t len) {
                if (got + len > n) {
                    return false;
                }
                std::memcpy(static_cast<char *>(dst) + got, data, len);
                got += len;
                return true;
            });

    auto & st = cache_vfs_stats();

    if (!res || status != 200 || got != n) {
        if (!res && res.error() == httplib::Error::Connection) {
            vfs_mark_down(base);
        }

        err = path + ": " + (!res ? httplib::to_string(res.error()) : "status " + std::to_string(status)) + ", " +
              std::to_string(got) + " of " + std::to_string(n) + " bytes";
        st.failures++;
        return false;
    }

    st.bytes += n;
    st.requests++;
    st.us += (uint64_t) (vfs_now_us() - t0);

    return true;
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
    if (vfs_is_down(base)) {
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

    auto res = vfs_client(base).Post(route, total, provider, "application/octet-stream");

    if (!res) {
        err = base + route + ": " + httplib::to_string(res.error());
        if (res.error() == httplib::Error::Connection) {
            vfs_mark_down(base);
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

struct cache_vfs_server::impl {
    std::vector<std::string>                     dirs;
    accept_fn                                    accept;
    ingest_fn                                    ingest;
    release_fn                                   release;
    std::vector<std::unique_ptr<httplib::Server>> servers;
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
                if (!name_ok(e.name)) {
                    continue;
                }
                body += e.name + "\t" + std::to_string(e.size) + "\t" + std::to_string(e.mtime) + "\n";
            }

            res.set_content(body, "text/plain");
        });

        s.Get(R"(/cache/v1/stat/(\d+)/([^/]+))", [this](const httplib::Request & req, httplib::Response & res) {
            size_t d = 0;
            const std::string name = req.matches[2];

            uint64_t size  = 0;
            int64_t  mtime = 0;

            if (!dir_ok(req.matches[1], d) || !name_ok(name) || !cache_vfs_stat(dirs[d] + "/" + name, size, &mtime)) {
                res.status = 404;
                return;
            }

            res.set_content(name + "\t" + std::to_string(size) + "\t" + std::to_string(mtime) + "\n", "text/plain");
        });

        s.Get(R"(/cache/v1/file/(\d+)/([^/]+))", [this](const httplib::Request & req, httplib::Response & res) {
            size_t d = 0;
            const std::string name = req.matches[2];

            if (!dir_ok(req.matches[1], d) || !name_ok(name)) {
                res.status = 404;
                return;
            }

            const std::string path = dirs[d] + "/" + name;
            const int fd = ::open(path.c_str(), O_RDONLY);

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
            const uint64_t off  = req.has_param("off") ? std::strtoull(req.get_param_value("off").c_str(), nullptr, 10) : 0;
            const uint64_t len  = req.has_param("len") ? std::strtoull(req.get_param_value("len").c_str(), nullptr, 10)
                                                       : (off <= size ? size - off : 0);

            if (off > size || len > size - off) {
                ::close(fd);
                res.status = 416;
                return;
            }

            res.set_content_provider((size_t) len, "application/octet-stream",
                [fd, off](size_t offset, size_t length, httplib::DataSink & sink) {
                    thread_local std::vector<char> buf;

                    const size_t n = std::min<size_t>(length, 8u << 20);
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
    }
};

cache_vfs_server::cache_vfs_server(std::vector<std::string> dirs, accept_fn accept, ingest_fn ingest,
                                   release_fn release)
    : p(std::make_unique<impl>()) {
    p->release = std::move(release);
    p->dirs   = std::move(dirs);
    p->accept = std::move(accept);
    p->ingest = std::move(ingest);
}

cache_vfs_server::~cache_vfs_server() {
    stop();
}

bool cache_vfs_server::start(const std::string & host_port, std::string & err) {
    const size_t colon = host_port.rfind(':');

    if (colon == std::string::npos) {
        err = "expected HOST:PORT, got " + host_port;
        return false;
    }

    const std::string host = host_port.substr(0, colon);
    const int         port = std::atoi(host_port.c_str() + colon + 1);

    auto s = std::make_unique<httplib::Server>();

    s->new_task_queue = [] { return new httplib::ThreadPool(8); };
    s->set_read_timeout(30, 0);
    s->set_write_timeout(30, 0);
    s->set_tcp_nodelay(true);
    // a forwarded record carries the windows the owner lacks: a first forward is the whole conversation
    s->set_payload_max_length(16ull << 30);

    p->routes(*s);

    if (!s->bind_to_port(host, port)) {
        err = "cannot bind " + host_port;
        return false;
    }

    httplib::Server * raw = s.get();

    p->servers.push_back(std::move(s));
    p->threads.emplace_back([raw] { raw->listen_after_bind(); });

    return true;
}

void cache_vfs_server::stop() {
    if (!p) {
        return;
    }

    for (auto & s : p->servers) {
        s->stop();
    }

    for (auto & t : p->threads) {
        if (t.joinable()) {
            t.join();
        }
    }

    p->threads.clear();
    p->servers.clear();
}

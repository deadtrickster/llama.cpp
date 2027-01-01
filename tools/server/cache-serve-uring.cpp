#include "cache-serve-uring.h"

#include "cache-serve-ledger.h"
#include "cache-uring.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <thread>

#include <arpa/inet.h>
#include <dirent.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <sys/eventfd.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <sys/xattr.h>
#include <time.h>
#include <unistd.h>

#if defined(LLAMA_CACHE_ZSTD)
#    include <zstd.h>
#endif

namespace {

void note(const char * fmt, ...) __attribute__((format(gnu_printf, 1, 2)));

void note(const char * fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    char line[1024];
    int  n = snprintf(line, sizeof(line), "llama-cache-serve: ");
    n += vsnprintf(line + n, sizeof(line) - (size_t) n - 1, fmt, ap);
    n = std::min<int>(n, (int) sizeof(line) - 2);
    line[n++] = '\n';
    ssize_t w = ::write(STDERR_FILENO, line, (size_t) n);
    (void) w;
    va_end(ap);
}

int64_t now_us() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t) ts.tv_sec * 1000000 + ts.tv_nsec / 1000;
}

constexpr size_t   IN_CAP        = 4096;        // a request head; past it the request is refused with 431
constexpr size_t   OUT_CAP       = 1024;        // a response head, or a small response whole
constexpr size_t   BUF_SLACK     = 16u << 10;   // O_DIRECT alignment and zstd's bound over a frame
constexpr size_t   ALIGN         = 4096;
constexpr size_t   DENT_AREA     = 32u << 10;   // the listing's getdents buffer, carved from its pool buffer
constexpr size_t   LIST_LINE_MAX = 256;
constexpr size_t   FWD_REPLY_MAX = 256u << 10;
constexpr int64_t  PENDING_MAX_AGE_S = 60;
constexpr int64_t  PENDING_POLL_MS   = 20;
constexpr int      LINGER_MS     = 2000;
constexpr int      CONNECT_MS    = 2000;
constexpr size_t   EVENTS_CAP    = 4096;

// [wire] the compressed form of a range, as cache-vfs.cpp reads it: frames of at most Z_FRAME raw bytes, each
// [u32 raw][u32 len][u8 codec][u8 width][u16 0] then `len` bytes
constexpr size_t  Z_FRAME = 1u << 20;
constexpr size_t  Z_HDR   = 12;

const char * const WRITING_SUFFIX = ".tmp";

enum op_kind : uint8_t {
    OP_ACCEPT = 1,
    OP_ACCEPT_TIMER,
    OP_WAKE,
    OP_RECV,
    OP_SEND,
    OP_READ0,
    OP_READ1,
    OP_LTIMEOUT,
    OP_TIMER,
    OP_CONNECT,
    OP_UP_SEND,
    OP_UP_RECV,
    OP_SENDZC0,
    OP_SENDZC1,
    OP_HEAD,
    OP_SPLICE_IN,
    OP_SPLICE_OUT,
};

uint64_t ud_make(op_kind op, uint32_t idx, uint32_t gen) {
    return ((uint64_t) op << 56) | ((uint64_t) (idx & 0xffffffu) << 32) | gen;
}

enum cstate : uint8_t {
    C_FREE,
    C_HEAD,      // waiting for a request
    C_SMALL,     // sending a response held in out[] (and maybe a pool buffer)
    C_FILE,      // a range, chunk by chunk
    C_Z,         // a range as zstd frames, chunked
    C_LIST,      // a listing, maybe chunked
    C_PENDING,   // a record that is being written: polled until it lands or the wait runs out
    C_BUFWAIT,   // waiting for pool buffers
    C_PROXY,     // a write route streamed to the model server
    C_LINGER,    // the response is out; reading what the peer still sends until it closes
    C_SPLICE,    // a range spliced from the page cache through a pipe of the pool
};

enum route : uint8_t { R_NONE, R_DIRS, R_LIST, R_STAT, R_FILE, R_INGEST, R_RELEASE, R_STATS, R_FLUSH };

// SL_NOTIF: sent, and the kernel still reads the buffer (a zero-copy send whose notification has not come)
enum slot_state : uint8_t { SL_IDLE, SL_READING, SL_READY, SL_SENDING, SL_NOTIF };

struct slot {
    int32_t    buf  = -1;
    slot_state st   = SL_IDLE;
    uint64_t   pos  = 0;
    uint32_t   len  = 0;
    uint32_t   skew = 0;
    bool       dio  = false;   // issued as an O_DIRECT read
    uint8_t    notifs = 0;     // zero-copy notifications still to come
};

enum proxy_phase : uint8_t { P_CONNECT, P_UP_SEND, P_BODY, P_REPLY };

struct conn {
    uint32_t idx      = 0;
    uint32_t gen      = 0;
    int      fd       = -1;
    cstate   st       = C_FREE;
    int      inflight = 0;
    bool     closing  = false;
    bool     sending  = false;

    char *   in      = nullptr;
    uint32_t in_len  = 0;
    char *   out     = nullptr;
    uint32_t out_len = 0;
    char *   path    = nullptr;

    // the request
    route        rt         = R_NONE;
    bool         keep_alive = true;
    bool         want_z     = false;
    bool         expect_100 = false;
    bool         chunked_in = false;
    bool         waited     = false;
    uint32_t     d          = 0;
    const char * name       = nullptr;
    uint32_t     name_len   = 0;
    uint64_t     q_off      = 0;
    uint64_t     q_len      = 0;
    bool         has_off    = false;
    bool         has_len    = false;
    uint64_t     content_length = 0;
    uint32_t     head_end   = 0;   // bytes of in[] the head took
    uint32_t     consumed   = 0;   // bytes of in[] this request took, head and body

    // the send in flight
    msghdr  msg {};
    iovec   iov[3] {};
    size_t  send_left = 0;

    // a file range
    int      file_fd   = -1;
    bool     direct    = false;
    uint64_t dev = 0, ino = 0;
    uint64_t start = 0, end = 0, next_read = 0, next_send = 0;
    bool     head_sent = false;
    bool     pin_open  = false;
    uint8_t  width     = 4;
    bool     z_final   = false;
    int8_t   zc_slot   = -1;   // the slot a zero-copy send is reading from
    uint32_t sp_len    = 0;    // the chunk the splice chain in flight moves
    int      sp_in     = 0;    // what the file -> pipe half answered
    bool     sp_dirty  = false;  // a chain went out and did not come back whole: the pipe may hold its bytes
    slot     sl[2];

    // a listing
    int      dir_fd       = -1;
    uint8_t  pass         = 0;
    uint32_t dent_pos     = 0;
    uint32_t dent_len     = 0;
    bool     list_chunked = false;
    bool     list_done    = false;

    // the pending wait
    int64_t pend_deadline = 0;

    // a forwarded write
    int         up_fd     = -1;
    proxy_phase pphase    = P_CONNECT;
    uint64_t    body_left = 0;
    uint32_t    reply_len = 0;

    // pool buffers wanted
    uint8_t need      = 0;
    int32_t wait_next = -1;
    bool    in_wait   = false;

    __kernel_timespec ts_link {};
    __kernel_timespec ts_timer {};
};

struct listener {
    int               fd   = -1;
    bool              held = false;   // systemd's: closed on stop, never shut down
    int               port = 0;
    std::string       addr;
    __kernel_timespec ts {};
};

const char * reason(int status) {
    switch (status) {
        case 100: return "Continue";
        case 200: return "OK";
        case 400: return "Bad Request";
        case 404: return "Not Found";
        case 410: return "Gone";
        case 411: return "Length Required";
        case 416: return "Range Not Satisfiable";
        case 431: return "Request Header Fields Too Large";
        case 500: return "Internal Server Error";
        case 503: return "Service Unavailable";
        default:  return "Status";
    }
}

bool ieq(const char * a, size_t an, const char * b) {
    const size_t bn = strlen(b);
    if (an != bn) {
        return false;
    }
    for (size_t i = 0; i < an; ++i) {
        if (tolower((unsigned char) a[i]) != b[i]) {
            return false;
        }
    }
    return true;
}

bool starts(const char * s, size_t n, const char * pfx) {
    const size_t m = strlen(pfx);
    return n >= m && memcmp(s, pfx, m) == 0;
}

bool ends(const char * s, size_t n, const char * suf) {
    const size_t m = strlen(suf);
    return n > m && memcmp(s + n - m, suf, m) == 0;
}

// strtoull over the leading digits, as httplib's params were read
uint64_t num(const char * s, size_t n) {
    uint64_t v = 0;
    for (size_t i = 0; i < n && s[i] >= '0' && s[i] <= '9'; ++i) {
        v = v * 10 + (uint64_t) (s[i] - '0');
    }
    return v;
}

// the socket-activated fd (LISTEN_FDS, starting at 3) listening on host:port, or -1
int activated_fd(const std::string & host, int port) {
    const char * pid = std::getenv("LISTEN_PID");
    const char * nfd = std::getenv("LISTEN_FDS");
    if (pid == nullptr || nfd == nullptr || std::atoll(pid) != (long long) getpid()) {
        return -1;
    }
    const int n = std::atoi(nfd);
    for (int fd = 3; fd < 3 + n; ++fd) {
        sockaddr_storage ss {};
        socklen_t        len = sizeof(ss);
        if (getsockname(fd, reinterpret_cast<sockaddr *>(&ss), &len) != 0 || ss.ss_family != AF_INET) {
            continue;
        }
        const auto * in = reinterpret_cast<const sockaddr_in *>(&ss);
        char         buf[INET_ADDRSTRLEN] = {};
        inet_ntop(AF_INET, &in->sin_addr, buf, sizeof(buf));
        if (ntohs(in->sin_port) == port && (host == buf || host == "0.0.0.0")) {
            return fd;
        }
    }
    return -1;
}

void shuffle(const char * src, char * dst, size_t n, size_t w) {
    const size_t m = n / w;
    for (size_t b = 0; b < w; ++b) {
        char * o = dst + b * m;
        for (size_t i = 0; i < m; ++i) {
            o[i] = src[i * w + b];
        }
    }
    memcpy(dst + m * w, src + m * w, n - m * w);
}

} // namespace

bool cache_serve_stub_name(const char * s, size_t n, const std::vector<std::string> & keys) {
    // [media-embd] the tower rows of an image: named by the projector's identity, not the model key
    if (starts(s, n, "me-") && ends(s, n, ".emb") && n > 4 + 64 + 4) {
        return true;
    }
    const auto one = [&](const char * key, size_t kn) {
        const auto lead = [&](const char * kind, const char * suf) {
            if (!starts(s, n, kind) || !ends(s, n, suf) || n < 4 + kn + 1 + strlen(suf) + 1) {
                return false;
            }
            return kn == 0 || (memcmp(s + 4, key, kn) == 0 && s[4 + kn] == '-');
        };
        return lead("dls-", ".bin") || lead("dlw-", ".json");
    };
    if (keys.empty()) {
        return one("", 0);
    }
    for (const auto & k : keys) {
        if (one(k.data(), k.size())) {
            return true;
        }
    }
    return false;
}

bool cache_serve_tier_name(const char * s, size_t n, const std::vector<std::string> & keys) {
    const auto any = [&](const char * key, size_t kn) {
        const auto lead = [&](const char * kind) {
            if (!starts(s, n, kind) || n < 4 + kn + (kn ? 1 : 0)) {
                return false;
            }
            if (kn == 0) {
                return true;
            }
            return memcmp(s + 4, key, kn) == 0 && s[4 + kn] == '-';
        };
        return (lead("l2p-") && ends(s, n, ".spill")) ||
               ((lead("pkp-") || lead("pkc-")) && (ends(s, n, ".pack") || ends(s, n, ".log") || ends(s, n, ".holes")));
    };

    if (keys.empty()) {
        return any("", 0);
    }
    for (const auto & k : keys) {
        if (any(k.data(), k.size())) {
            return true;
        }
    }
    return false;
}

struct cache_serve_uring::impl {
    cache_serve_config cfg;
    cache_serve_stats  st;

    std::vector<listener> lis;
    cache_uring::ring     ring;
    bool                  fixed_bufs = false;

    std::vector<conn>    conns;
    std::vector<int32_t> free_conns;
    char *               slab    = nullptr;
    size_t               slab_sz = 0;
    size_t               path_cap = 0;

    char *               bufs       = nullptr;
    size_t               buf_stride = 0;
    size_t               bufs_sz    = 0;
    std::vector<int32_t> free_bufs;
    std::vector<int>     pipe_r;   // [splice] one pipe per pool buffer: a range holds both
    std::vector<int>     pipe_w;
    size_t               pipe_sz = 0;
    int32_t              wait_head = -1;
    int32_t              wait_tail = -1;

    std::string      fwd_base;
    sockaddr_storage fwd_addr {};
    socklen_t        fwd_len = 0;
    bool             has_fwd = false;
    char             fwd_host[128] = {};

    int64_t mtime_offset_ns = 0;   // std::filesystem's file clock minus the realtime clock, in ns

    int      wake_fd  = -1;
    uint64_t wake_val = 0;

    std::atomic<bool> stopping{false};
    std::atomic<int>  ready{0};
    std::string       ring_err;
    std::thread       data_thr;
    std::thread       ledger_thr;
    std::atomic<bool> ledger_stop{false};

    std::unique_ptr<cache_ledger::spsc_ring<cache_ledger::event, EVENTS_CAP>> events;
    cache_ledger::triple_buffer<cache_ledger::snapshot>                       snap;
    uint64_t                                                                  snap_seen = 0;

    bool  z_on = false;
    char * zshuf = nullptr;
#if defined(LLAMA_CACHE_ZSTD)
    ZSTD_CCtx * cctx = nullptr;
#endif

    // a pipe of the chunk's size; past the user's pipe budget the kernel gives less, and the chunk follows it
    bool pipe_open(int i) {
        int fds[2];
        if (::pipe2(fds, O_CLOEXEC) != 0) {
            return false;
        }
        const int got = ::fcntl(fds[1], F_SETPIPE_SZ, (int) pipe_sz);
        if (got > 0 && (size_t) got < pipe_sz) {
            pipe_sz = (size_t) got / ALIGN * ALIGN;
        } else if (got < 0) {
            const int now = ::fcntl(fds[1], F_GETPIPE_SZ);
            pipe_sz       = std::min(pipe_sz, (size_t) std::max(now, (int) ALIGN));
        }
        pipe_r[(size_t) i] = fds[0];
        pipe_w[(size_t) i] = fds[1];
        return true;
    }

    // a chain that failed may have left bytes in the pipe: the next range must not read them
    void pipe_reset(int i) {
        ::close(pipe_r[(size_t) i]);
        ::close(pipe_w[(size_t) i]);
        if (!pipe_open(i)) {
            note("--splice: cannot reopen a pipe: %s", strerror(errno));
            abort();
        }
    }

    ~impl() {
        for (size_t i = 0; i < pipe_r.size(); ++i) {
            ::close(pipe_r[i]);
            ::close(pipe_w[i]);
        }
        if (slab) {
            ::munmap(slab, slab_sz);
        }
        if (bufs) {
            ::munmap(bufs, bufs_sz);
        }
        if (zshuf) {
            ::munmap(zshuf, Z_FRAME);
        }
#if defined(LLAMA_CACHE_ZSTD)
        if (cctx) {
            ZSTD_freeCCtx(cctx);
        }
#endif
        if (wake_fd >= 0) {
            ::close(wake_fd);
        }
    }

    //
    // setup
    //

    bool setup(std::string & err) {
        // memory: everything a request touches, sized here and nowhere else
        if (cfg.max_conns < 1) {
            cfg.max_conns = 1;
        }
        if (cfg.buffers < 2) {
            cfg.buffers = 2;
        }
        cfg.chunk = std::max<size_t>(ALIGN, cfg.chunk / ALIGN * ALIGN);

        size_t dir_max = 0;
        for (const auto & d : cfg.dirs) {
            dir_max = std::max(dir_max, d.size());
        }
        path_cap = (dir_max + 1 + 256 + 8 + 63) / 64 * 64;

        const size_t per = IN_CAP + OUT_CAP + path_cap;
        slab_sz = (size_t) cfg.max_conns * per;
        slab    = (char *) ::mmap(nullptr, slab_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE,
                                  -1, 0);
        if (slab == MAP_FAILED) {
            slab = nullptr;
            err  = std::string("connection slab: ") + strerror(errno);
            return false;
        }
        conns.resize((size_t) cfg.max_conns);
        free_conns.reserve((size_t) cfg.max_conns);
        for (int i = cfg.max_conns - 1; i >= 0; --i) {
            conn & c = conns[(size_t) i];
            c.idx  = (uint32_t) i;
            c.in   = slab + (size_t) i * per;
            c.out  = c.in + IN_CAP;
            c.path = c.out + OUT_CAP;
            free_conns.push_back(i);
        }

        // zstd frames are Z_FRAME raw bytes whatever the chunk is
        z_on = false;
#if defined(LLAMA_CACHE_ZSTD)
        if (cfg.zstd) {
            cfg.chunk = std::max(cfg.chunk, Z_FRAME);
            cctx      = ZSTD_createCCtx();
            zshuf     = (char *) ::mmap(nullptr, Z_FRAME, PROT_READ | PROT_WRITE,
                                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0);
            if (cctx == nullptr || zshuf == MAP_FAILED) {
                zshuf = nullptr;
                err   = "zstd context";
                return false;
            }
            z_on = true;
        }
#endif

        buf_stride = cfg.chunk + BUF_SLACK;
        bufs_sz    = buf_stride * (size_t) cfg.buffers;
        bufs       = (char *) ::mmap(nullptr, bufs_sz, PROT_READ | PROT_WRITE,
                                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0);
        if (bufs == MAP_FAILED) {
            bufs = nullptr;
            err  = std::string("buffer pool: ") + strerror(errno);
            return false;
        }
        free_bufs.reserve((size_t) cfg.buffers);
        for (int i = cfg.buffers - 1; i >= 0; --i) {
            free_bufs.push_back(i);
        }

        if (cfg.splice) {
            pipe_r.assign((size_t) cfg.buffers, -1);
            pipe_w.assign((size_t) cfg.buffers, -1);
            pipe_sz = cfg.chunk;
            for (int i = 0; i < cfg.buffers; ++i) {
                if (!pipe_open(i)) {
                    err = std::string("--splice: pipe: ") + strerror(errno);
                    return false;
                }
            }
        }

        events = std::make_unique<cache_ledger::spsc_ring<cache_ledger::event, EVENTS_CAP>>();

        // the forward target, resolved once
        if (!cfg.forward.empty()) {
            std::string f = cfg.forward;
            while (!f.empty() && f.back() == '/') {
                f.pop_back();
            }
            fwd_base = f;
            if (f.rfind("http://", 0) == 0) {
                f = f.substr(7);
            }
            const size_t colon = f.rfind(':');
            if (colon == std::string::npos || f.size() >= sizeof(fwd_host)) {
                err = "--forward expects http://HOST:PORT, got " + cfg.forward;
                return false;
            }
            const std::string host = f.substr(0, colon);
            const std::string port = f.substr(colon + 1);
            addrinfo hints {};
            hints.ai_family   = AF_UNSPEC;
            hints.ai_socktype = SOCK_STREAM;
            addrinfo * res    = nullptr;
            if (getaddrinfo(host.c_str(), port.c_str(), &hints, &res) != 0 || res == nullptr) {
                err = "--forward " + cfg.forward + ": cannot resolve " + host;
                return false;
            }
            memcpy(&fwd_addr, res->ai_addr, res->ai_addrlen);
            fwd_len = res->ai_addrlen;
            freeaddrinfo(res);
            snprintf(fwd_host, sizeof(fwd_host), "%s", f.c_str());
            has_fwd = true;
        }

        // the listing's mtimes are std::filesystem's file clock, as cache_vfs_list writes them
        {
            std::error_code ec;
            struct stat     s {};
            const auto      lwt = std::filesystem::last_write_time("/", ec);
            if (!ec && ::stat("/", &s) == 0) {
                const int64_t rt = (int64_t) s.st_mtim.tv_sec * 1000000000 + s.st_mtim.tv_nsec;
                mtime_offset_ns  = (int64_t) lwt.time_since_epoch().count() - rt;
            }
        }

        // a connection holds a socket, a file and maybe a socket to the model server
        rlimit rl {};
        if (getrlimit(RLIMIT_NOFILE, &rl) == 0) {
            const rlim_t want = (rlim_t) cfg.max_conns * 4 + 64 + cfg.listen.size();
            if (rl.rlim_cur < want && rl.rlim_cur < rl.rlim_max) {
                rl.rlim_cur = std::min(rl.rlim_max, want);
                setrlimit(RLIMIT_NOFILE, &rl);
            }
        }

        wake_fd = eventfd(0, EFD_CLOEXEC);
        if (wake_fd < 0) {
            err = std::string("eventfd: ") + strerror(errno);
            return false;
        }

        return true;
    }

    bool bind_all(std::string & err) {
        int bound = 0;
        for (const auto & a : cfg.listen) {
            listener l;
            l.addr = a;
            const size_t colon = a.rfind(':');
            if (colon == std::string::npos) {
                note("--listen %s: expected HOST:PORT", a.c_str());
                continue;
            }
            const std::string host = a.substr(0, colon);
            const int         port = std::atoi(a.c_str() + colon + 1);

            if (const int fd = activated_fd(host, port); fd >= 0) {
                l.fd   = fd;
                l.held = true;
                l.port = port;
                note("serving %s on the listener systemd holds (fd %d)", a.c_str(), fd);
            } else {
                addrinfo hints {};
                hints.ai_family   = AF_UNSPEC;
                hints.ai_socktype = SOCK_STREAM;
                hints.ai_flags    = AI_PASSIVE | AI_NUMERICSERV;
                addrinfo * res    = nullptr;
                const std::string ps = std::to_string(port);
                if (getaddrinfo(host.c_str(), ps.c_str(), &hints, &res) != 0 || res == nullptr) {
                    note("--listen %s: cannot bind %s: cannot resolve", a.c_str(), a.c_str());
                    continue;
                }
                const int sfd = ::socket(res->ai_family, SOCK_STREAM | SOCK_CLOEXEC, 0);
                // a restart must not wait out the TIME_WAIT sockets of the listener before it, and two processes
                // must never serve one address: SO_REUSEADDR alone, never SO_REUSEPORT
                const int yes = 1;
                if (sfd >= 0) {
                    ::setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
                }
                if (sfd < 0 || ::bind(sfd, res->ai_addr, res->ai_addrlen) != 0 || ::listen(sfd, SOMAXCONN) != 0) {
                    note("--listen %s: cannot bind %s: %s", a.c_str(), a.c_str(), strerror(errno));
                    if (sfd >= 0) {
                        ::close(sfd);
                    }
                    freeaddrinfo(res);
                    continue;
                }
                freeaddrinfo(res);
                sockaddr_storage ss {};
                socklen_t        sl = sizeof(ss);
                getsockname(sfd, reinterpret_cast<sockaddr *>(&ss), &sl);
                l.port = ss.ss_family == AF_INET6 ? ntohs(reinterpret_cast<sockaddr_in6 *>(&ss)->sin6_port)
                                                  : ntohs(reinterpret_cast<sockaddr_in *>(&ss)->sin_port);
                l.fd   = sfd;
            }
            note("serving %zu cache director%s read-only on %s%s", cfg.dirs.size(), cfg.dirs.size() == 1 ? "y" : "ies",
                 a.c_str(), has_fwd ? " (forwarding writes to the model server)" : "");
            lis.push_back(std::move(l));
            bound++;
        }
        if (bound == 0) {
            err = "no address bound: nothing is served";
            return false;
        }
        return true;
    }

    int ring_init() {
        const unsigned sq = (unsigned) std::min<size_t>(4096, std::max<size_t>(256, (size_t) cfg.max_conns * 8));
        int r = ring.init(sq, sq * 4, IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN |
                                          IORING_SETUP_SUBMIT_ALL);
        if (r < 0) {
            return r;
        }

        // fixed buffers spare a page walk per read; they are locked memory, and a memlock limit below the pool
        // leaves the reads unfixed rather than the sidecar unstarted
        std::vector<iovec> iov((size_t) cfg.buffers);
        for (int i = 0; i < cfg.buffers; ++i) {
            iov[(size_t) i].iov_base = bufs + (size_t) i * buf_stride;
            iov[(size_t) i].iov_len  = buf_stride;
        }
        if (cache_uring::sys_register(ring.fd, IORING_REGISTER_BUFFERS, iov.data(), (unsigned) iov.size()) == 0) {
            fixed_bufs = true;
        } else {
            note("the buffer pool is not registered with the ring (%s): reads go unfixed", strerror(errno));
        }

        // the kernel's own workers (buffered reads that block, connects): bounded, not one per request
        unsigned maxw[2] = { 4, cfg.splice || cfg.async_send ? 16u : 4u };
        cache_uring::sys_register(ring.fd, IORING_REGISTER_IOWQ_MAX_WORKERS, maxw, 2);
        return 0;
    }

    //
    // ring helpers
    //

    io_uring_sqe * sqe() {
        io_uring_sqe * s = ring.get_sqe();
        if (s == nullptr) {
            ring.submit_and_wait(0);
            s = ring.get_sqe();
        }
        if (s == nullptr) {
            note("the submission ring is full after a submit: stopping");
            abort();
        }
        return s;
    }

    void link_timeout(conn & c, int ms) {
        c.ts_link.tv_sec  = ms / 1000;
        c.ts_link.tv_nsec = (long long) (ms % 1000) * 1000000;
        io_uring_sqe * t  = sqe();
        cache_uring::prep_rw(t, IORING_OP_LINK_TIMEOUT, -1, &c.ts_link, 1, 0);
        t->user_data = ud_make(OP_LTIMEOUT, c.idx, c.gen);
        c.inflight++;
    }

    void arm_accept(size_t i) {
        io_uring_sqe * s = sqe();
        cache_uring::prep_rw(s, IORING_OP_ACCEPT, lis[i].fd, nullptr, 0, 0);
        s->ioprio       = IORING_ACCEPT_MULTISHOT;
        s->accept_flags = SOCK_CLOEXEC;
        s->user_data    = ud_make(OP_ACCEPT, (uint32_t) i, 0);
    }

    void arm_wake() {
        io_uring_sqe * s = sqe();
        cache_uring::prep_rw(s, IORING_OP_READ, wake_fd, &wake_val, sizeof(wake_val), 0);
        s->user_data = ud_make(OP_WAKE, 0, 0);
    }

    void arm_recv(conn & c, char * buf, size_t len, int timeout_ms, op_kind op = OP_RECV, int fd = -1) {
        io_uring_sqe * s = sqe();
        cache_uring::prep_rw(s, IORING_OP_RECV, fd >= 0 ? fd : c.fd, buf, (unsigned) len, 0);
        s->user_data = ud_make(op, c.idx, c.gen);
        s->flags |= IOSQE_IO_LINK;
        c.inflight++;
        link_timeout(c, timeout_ms);
    }

    // send the conn's iovecs whole, to the peer or to the model server
    void send_iov(conn & c, int niov, op_kind op = OP_SEND) {
        c.send_left = 0;
        for (int i = 0; i < niov; ++i) {
            c.send_left += c.iov[i].iov_len;
        }
        memset(&c.msg, 0, sizeof(c.msg));
        c.msg.msg_iov    = c.iov;
        c.msg.msg_iovlen = (size_t) niov;
        c.sending        = true;
        submit_send(c, op);
    }

    void submit_send(conn & c, op_kind op) {
        io_uring_sqe * s  = sqe();
        const bool     zc = op == OP_SEND && c.st == C_FILE && c.zc_slot >= 0;
        cache_uring::prep_rw(s, zc ? IORING_OP_SENDMSG_ZC : IORING_OP_SENDMSG, op == OP_UP_SEND ? c.up_fd : c.fd,
                             &c.msg, 1, 0);
        s->msg_flags = MSG_WAITALL | MSG_NOSIGNAL;
        s->user_data = ud_make(zc ? (c.zc_slot == 0 ? OP_SENDZC0 : OP_SENDZC1) : op, c.idx, c.gen);
        if (cfg.async_send && c.st == C_FILE) {
            s->flags |= IOSQE_ASYNC;
        }
        s->flags |= IOSQE_IO_LINK;
        c.inflight++;
        link_timeout(c, cfg.io_timeout_ms);
    }

    // how much of the iovecs is left after `n` bytes went: true when all of it went
    static bool iov_advance(conn & c, size_t n) {
        c.send_left -= std::min(n, c.send_left);
        while (n > 0 && c.msg.msg_iovlen > 0) {
            iovec & v = c.msg.msg_iov[0];
            if (n >= v.iov_len) {
                n -= v.iov_len;
                c.msg.msg_iov++;
                c.msg.msg_iovlen--;
            } else {
                v.iov_base = (char *) v.iov_base + n;
                v.iov_len -= n;
                n = 0;
            }
        }
        while (c.msg.msg_iovlen > 0 && c.msg.msg_iov[0].iov_len == 0) {
            c.msg.msg_iov++;
            c.msg.msg_iovlen--;
        }
        return c.send_left == 0;
    }

    //
    // buffers
    //

    char * buf_ptr(int32_t b) const { return bufs + (size_t) b * buf_stride; }

    // the buffers a request needs, now or when they are free: FIFO, so a range is never starved by later ones
    bool want_bufs(conn & c, uint8_t need) {
        if (wait_head < 0 && free_bufs.size() >= need) {
            grant(c, need);
            return true;
        }
        c.need      = need;
        c.st        = C_BUFWAIT;
        c.in_wait   = true;
        c.wait_next = -1;
        if (wait_tail >= 0) {
            conns[(size_t) wait_tail].wait_next = (int32_t) c.idx;
        } else {
            wait_head = (int32_t) c.idx;
        }
        wait_tail = (int32_t) c.idx;
        st.buffer_waits.fetch_add(1, std::memory_order_relaxed);
        return false;
    }

    void grant(conn & c, uint8_t need) {
        for (uint8_t k = 0; k < need; ++k) {
            c.sl[k].buf = free_bufs.back();
            c.sl[k].st  = SL_IDLE;
            free_bufs.pop_back();
        }
    }

    void unwait(conn & c) {
        if (!c.in_wait) {
            return;
        }
        int32_t prev = -1;
        for (int32_t i = wait_head; i >= 0; i = conns[(size_t) i].wait_next) {
            if (i == (int32_t) c.idx) {
                if (prev >= 0) {
                    conns[(size_t) prev].wait_next = c.wait_next;
                } else {
                    wait_head = c.wait_next;
                }
                if (wait_tail == i) {
                    wait_tail = prev;
                }
                break;
            }
            prev = i;
        }
        c.in_wait   = false;
        c.wait_next = -1;
    }

    void release_buf(int32_t b) {
        free_bufs.push_back(b);
        while (wait_head >= 0) {
            conn & w = conns[(size_t) wait_head];
            if (free_bufs.size() < w.need) {
                break;
            }
            wait_head = w.wait_next;
            if (wait_head < 0) {
                wait_tail = -1;
            }
            w.in_wait   = false;
            w.wait_next = -1;
            grant(w, w.need);
            resume(w);
        }
    }

    //
    // connections
    //

    void on_accept(size_t li, int res, uint32_t flags) {
        if (!(flags & IORING_CQE_F_MORE)) {
            // the multishot ended (an error, or the kernel's own reasons): ask again shortly, never in a spin
            lis[li].ts.tv_sec  = 0;
            lis[li].ts.tv_nsec = res < 0 ? 100 * 1000000 : 0;
            if (res < 0) {
                io_uring_sqe * s = sqe();
                cache_uring::prep_rw(s, IORING_OP_TIMEOUT, -1, &lis[li].ts, 1, 0);
                s->user_data = ud_make(OP_ACCEPT_TIMER, (uint32_t) li, 0);
            } else {
                arm_accept(li);
            }
        }
        if (res < 0) {
            return;
        }
        const int fd = res;
        if (free_conns.empty()) {
            // a clear refusal: the peer reads a status, not a reset, and the log says why
            static const char refuse[] =
                "HTTP/1.1 503 Service Unavailable\r\nContent-Type: text/plain\r\nContent-Length: 48\r\n"
                "Connection: close\r\n\r\nllama-cache-serve: at its --max-conns connections";
            ssize_t w = ::send(fd, refuse, sizeof(refuse) - 1, MSG_DONTWAIT | MSG_NOSIGNAL);
            (void) w;
            ::shutdown(fd, SHUT_WR);
            ::close(fd);
            if (st.refused.fetch_add(1, std::memory_order_relaxed) % 1000 == 0) {
                note("refused a connection: all %d connections are in use (--max-conns)", cfg.max_conns);
            }
            return;
        }
        const int yes = 1;
        ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &yes, sizeof(yes));

        conn & c = conns[(size_t) free_conns.back()];
        free_conns.pop_back();
        c.fd       = fd;
        c.closing  = false;
        c.inflight = 0;
        c.in_len   = 0;
        reset_request(c);
        st.accepted.fetch_add(1, std::memory_order_relaxed);
        st.conns_open.fetch_add(1, std::memory_order_relaxed);
        c.st = C_HEAD;
        arm_recv(c, c.in, IN_CAP, cfg.idle_ms);
    }

    void reset_request(conn & c) {
        c.rt = R_NONE;
        c.keep_alive = true;
        c.want_z = c.expect_100 = c.chunked_in = c.waited = false;
        c.name = nullptr;
        c.name_len = 0;
        c.has_off = c.has_len = false;
        c.q_off = c.q_len = 0;
        c.content_length = 0;
        c.head_end = c.consumed = 0;
        c.head_sent = false;
        c.z_final = false;
        c.zc_slot = -1;
        c.sending = false;
        c.list_chunked = c.list_done = false;
        c.pass = 0;
        c.dent_pos = c.dent_len = 0;
        c.reply_len = 0;
        c.body_left = 0;
        c.need = 0;
    }

    void end_request(conn & c) {
        if (c.pin_open) {
            ledger_event(c, cache_ledger::event_kind::read_close);
            c.pin_open = false;
        }
        if (c.file_fd >= 0) {
            ::close(c.file_fd);
            c.file_fd = -1;
        }
        if (c.dir_fd >= 0) {
            ::close(c.dir_fd);
            c.dir_fd = -1;
        }
        if (c.up_fd >= 0) {
            ::close(c.up_fd);
            c.up_fd = -1;
        }
        unwait(c);
        if (c.sp_dirty && c.sl[0].buf >= 0) {
            pipe_reset(c.sl[0].buf);
        }
        c.sp_dirty = false;
        for (auto & s : c.sl) {
            if (s.buf >= 0) {
                const int32_t b = s.buf;
                s.buf = -1;
                s.st  = SL_IDLE;
                release_buf(b);
            }
        }
    }

    void close_conn(conn & c) {
        if (c.closing || c.st == C_FREE) {
            return;
        }
        c.closing = true;
        // whatever is in flight on the sockets ends now; reads of the file end by themselves
        ::shutdown(c.fd, SHUT_RDWR);
        if (c.up_fd >= 0) {
            ::shutdown(c.up_fd, SHUT_RDWR);
        }
        unwait(c);
        if (c.inflight == 0) {
            free_conn(c);
        }
    }

    void free_conn(conn & c) {
        end_request(c);
        ::close(c.fd);
        c.fd = -1;
        c.st = C_FREE;
        c.closing = false;
        c.gen++;
        free_conns.push_back((int32_t) c.idx);
        st.conns_open.fetch_sub(1, std::memory_order_relaxed);
    }

    // the response is out: the next request on this connection, or a close
    void finish_response(conn & c) {
        end_request(c);
        if (!c.keep_alive) {
            linger(c);
            return;
        }
        const uint32_t rest = c.in_len - std::min(c.consumed, c.in_len);
        if (rest > 0 && c.consumed > 0) {
            memmove(c.in, c.in + c.consumed, rest);
        }
        c.in_len = rest;
        reset_request(c);
        c.st = C_HEAD;
        if (rest > 0) {
            process_input(c);
        } else {
            arm_recv(c, c.in, IN_CAP, cfg.idle_ms);
        }
    }

    // a close with the peer's last bytes read, so it gets the response and not a reset over unread data
    void linger(conn & c) {
        c.st = C_LINGER;
        ::shutdown(c.fd, SHUT_WR);
        arm_recv(c, c.in, IN_CAP, LINGER_MS);
    }

    //
    // requests
    //

    void process_input(conn & c) {
        const char * h   = c.in;
        const size_t n   = c.in_len;
        const char * end = nullptr;
        for (size_t i = 3; i < n; ++i) {
            if (h[i] == '\n' && h[i - 1] == '\r' && h[i - 2] == '\n' && h[i - 3] == '\r') {
                end = h + i + 1;
                break;
            }
        }
        if (end == nullptr) {
            if (n >= IN_CAP) {
                c.keep_alive = false;
                respond(c, 431, "text/plain", nullptr, 0);
                return;
            }
            arm_recv(c, c.in + n, IN_CAP - n, n == 0 ? cfg.idle_ms : cfg.io_timeout_ms);
            return;
        }
        c.head_end = (uint32_t) (end - h);
        c.consumed = c.head_end;
        st.requests.fetch_add(1, std::memory_order_relaxed);
        handle(c);
    }

    void handle(conn & c) {
        const char * h  = c.in;
        const char * he = c.in + c.head_end;

        // request line
        const char * sp1 = (const char *) memchr(h, ' ', (size_t) (he - h));
        const char * sp2 = sp1 ? (const char *) memchr(sp1 + 1, ' ', (size_t) (he - sp1 - 1)) : nullptr;
        const char * eol = (const char *) memchr(h, '\r', (size_t) (he - h));
        if (!sp1 || !sp2 || !eol || sp2 > eol) {
            c.keep_alive = false;
            respond(c, 400, "text/plain", nullptr, 0);
            return;
        }
        const bool get  = (size_t) (sp1 - h) == 3 && memcmp(h, "GET", 3) == 0;
        const bool post = (size_t) (sp1 - h) == 4 && memcmp(h, "POST", 4) == 0;
        c.keep_alive    = (size_t) (eol - sp2 - 1) == 8 && memcmp(sp2 + 1, "HTTP/1.1", 8) == 0;

        // headers
        bool has_cl = false;
        for (const char * l = eol + 2; l < he - 2;) {
            const char * le = (const char *) memchr(l, '\r', (size_t) (he - l));
            if (!le) {
                break;
            }
            const char * colon = (const char *) memchr(l, ':', (size_t) (le - l));
            if (colon) {
                const char * v = colon + 1;
                while (v < le && (*v == ' ' || *v == '\t')) {
                    v++;
                }
                const size_t kn = (size_t) (colon - l);
                const size_t vn = (size_t) (le - v);
                if (ieq(l, kn, "content-length")) {
                    c.content_length = num(v, vn);
                    has_cl = true;
                } else if (ieq(l, kn, "transfer-encoding")) {
                    c.chunked_in = vn > 0;
                } else if (ieq(l, kn, "connection")) {
                    if (ieq(v, vn, "close")) {
                        c.keep_alive = false;
                    } else if (ieq(v, vn, "keep-alive")) {
                        c.keep_alive = true;
                    }
                } else if (ieq(l, kn, "x-cache-z")) {
                    c.want_z = vn == 1 && v[0] == '1';
                } else if (ieq(l, kn, "expect")) {
                    c.expect_100 = ieq(v, vn, "100-continue");
                }
            }
            l = le + 2;
        }
        (void) has_cl;

        // target: path and query
        const char * t  = sp1 + 1;
        const char * te = sp2;
        const char * q  = (const char *) memchr(t, '?', (size_t) (te - t));
        const char * pe = q ? q : te;
        const size_t pn = (size_t) (pe - t);
        if (q) {
            for (const char * a = q + 1; a < te;) {
                const char * amp = (const char *) memchr(a, '&', (size_t) (te - a));
                const char * ae  = amp ? amp : te;
                const char * eq  = (const char *) memchr(a, '=', (size_t) (ae - a));
                if (eq) {
                    if ((size_t) (eq - a) == 3 && memcmp(a, "off", 3) == 0) {
                        c.has_off = true;
                        c.q_off   = num(eq + 1, (size_t) (ae - eq - 1));
                    } else if ((size_t) (eq - a) == 3 && memcmp(a, "len", 3) == 0) {
                        c.has_len = true;
                        c.q_len   = num(eq + 1, (size_t) (ae - eq - 1));
                    }
                }
                a = ae + 1;
            }
        }

        if (!get && !post) {
            c.keep_alive = false;
            respond(c, 400, "text/plain", nullptr, 0);
            return;
        }
        // a GET carries no body; one that says otherwise is not a request of this protocol
        if (get && (c.content_length > 0 || c.chunked_in)) {
            c.keep_alive = false;
            respond(c, 400, "text/plain", nullptr, 0);
            return;
        }

        const auto exact = [&](const char * s) { return pn == strlen(s) && memcmp(t, s, pn) == 0; };

        // /<prefix><digits>[/<name>]: the dir index and the name, as the httplib routes matched them
        const auto split = [&](const char * prefix, bool with_name) {
            const size_t m = strlen(prefix);
            if (pn <= m || memcmp(t, prefix, m) != 0) {
                return false;
            }
            const char * dp = t + m;
            const char * de = dp;
            while (de < pe && *de >= '0' && *de <= '9') {
                de++;
            }
            if (de == dp) {
                return false;
            }
            if (!with_name) {
                if (de != pe) {
                    return false;
                }
            } else {
                if (de == pe || *de != '/' || de + 1 == pe || memchr(de + 1, '/', (size_t) (pe - de - 1))) {
                    return false;
                }
                c.name     = de + 1;
                c.name_len = (uint32_t) (pe - de - 1);
            }
            // dir_ok: at most four digits and a directory this process serves
            c.d = (size_t) (de - dp) <= 4 ? (uint32_t) num(dp, (size_t) (de - dp)) : UINT32_MAX;
            return true;
        };

        if (get && exact("/cache/v1/dirs")) {
            char b[32];
            const int n = snprintf(b, sizeof(b), "%zu\n", cfg.dirs.size());
            respond(c, 200, "text/plain", b, (size_t) n);
        } else if (get && exact("/cache/v1/serve-stats")) {
            route_stats(c);
        } else if (get && split("/cache/v1/list/", false)) {
            c.rt = R_LIST;
            route_list(c);
        } else if (get && split("/cache/v1/stat/", true)) {
            c.rt = R_STAT;
            route_stat(c);
        } else if (get && split("/cache/v1/use/", true)) {
            c.rt = R_STAT;
            route_use(c);
        } else if (get && split("/cache/v1/file/", true)) {
            c.rt = R_FILE;
            route_file(c);
        } else if (post && exact("/cache/v1/ingest")) {
            c.rt = R_INGEST;
            route_forward(c);
        } else if (post && exact("/cache/v1/release")) {
            c.rt = R_RELEASE;
            route_forward(c);
        } else if (post && exact("/cache/v1/flush")) {
            c.rt = R_FLUSH;
            route_forward(c);
        } else {
            if (post) {
                discard_body_or_close(c);
            }
            respond(c, 404, "text/plain", nullptr, 0);
        }
    }

    // a response held in out[] whole: head and body
    void respond(conn & c, int status, const char * type, const char * body, size_t n) {
        n = std::min(n, OUT_CAP - 256);
        int h = snprintf(c.out, OUT_CAP, "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\n%s\r\n", status,
                         reason(status), type, n, c.keep_alive ? "" : "Connection: close\r\n");
        if (n) {
            memcpy(c.out + h, body, n);
        }
        c.out_len        = (uint32_t) (h + n);
        c.st             = C_SMALL;
        c.iov[0].iov_base = c.out;
        c.iov[0].iov_len  = c.out_len;
        send_iov(c, 1);
    }

    // a head in out[] and a body somewhere else (a pool buffer)
    void respond_with(conn & c, int status, const char * type, const char * body, size_t n) {
        int h = snprintf(c.out, OUT_CAP, "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\n%s\r\n", status,
                         reason(status), type, n, c.keep_alive ? "" : "Connection: close\r\n");
        c.st              = C_SMALL;
        c.iov[0].iov_base = c.out;
        c.iov[0].iov_len  = (size_t) h;
        c.iov[1].iov_base = const_cast<char *>(body);
        c.iov[1].iov_len  = n;
        send_iov(c, n ? 2 : 1);
    }

    void discard_body_or_close(conn & c) {
        const uint64_t have = c.in_len - c.head_end;
        if (!c.chunked_in && c.content_length <= have) {
            c.consumed = c.head_end + (uint32_t) c.content_length;
        } else {
            c.keep_alive = false;
        }
    }

    bool name_ok(const char * s, size_t n, bool listing = false) const {
        if (n == 0 || n > 200 || s[0] == '.') {
            return false;
        }
        for (size_t i = 0; i < n; ++i) {
            const char ch = s[i];
            if (!((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || ch == '.' ||
                  ch == '_' || ch == '-')) {
                return false;
            }
        }
        return cache_serve_tier_name(s, n, cfg.keys) || (!listing && cache_serve_stub_name(s, n, cfg.keys));
    }

    bool dir_ok(const conn & c) const { return c.d < cfg.dirs.size(); }

    void make_path(conn & c, const char * suffix = "") {
        snprintf(c.path, path_cap, "%s/%.*s%s", cfg.dirs[c.d].c_str(), (int) c.name_len, c.name, suffix);
    }

    // [serve-pending] the record's .tmp is there and recent: the writer is in the middle of it
    bool pending(conn & c) {
        if (cfg.pending_wait_ms <= 0 || c.waited) {
            return false;
        }
        make_path(c, WRITING_SUFFIX);
        struct stat s {};
        const bool  is = ::stat(c.path, &s) == 0 && (int64_t) time(nullptr) - (int64_t) s.st_mtime <= PENDING_MAX_AGE_S;
        make_path(c);
        return is;
    }

    void start_pending(conn & c) {
        c.st            = C_PENDING;
        c.pend_deadline = now_us() + (int64_t) cfg.pending_wait_ms * 1000;
        st.pending_waits.fetch_add(1, std::memory_order_relaxed);
        arm_timer(c, PENDING_POLL_MS);
    }

    void arm_timer(conn & c, int64_t ms) {
        c.ts_timer.tv_sec  = ms / 1000;
        c.ts_timer.tv_nsec = (long long) (ms % 1000) * 1000000;
        io_uring_sqe * s   = sqe();
        cache_uring::prep_rw(s, IORING_OP_TIMEOUT, -1, &c.ts_timer, 1, 0);
        s->user_data = ud_make(OP_TIMER, c.idx, c.gen);
        c.inflight++;
    }

    void on_timer(conn & c) {
        if (c.st != C_PENDING) {
            return;
        }
        struct stat s {};
        const bool  landed = ::stat(c.path, &s) == 0;
        if (!landed && now_us() < c.pend_deadline) {
            arm_timer(c, PENDING_POLL_MS);
            return;
        }
        c.waited = true;
        if (c.rt == R_STAT) {
            route_stat(c);
        } else {
            route_file(c);
        }
    }

    int64_t mtime_ns(const struct stat & s) const {
        return (int64_t) s.st_mtim.tv_sec * 1000000000 + s.st_mtim.tv_nsec + mtime_offset_ns;
    }

    void route_stat(conn & c) {
        if (!dir_ok(c) || !name_ok(c.name, c.name_len)) {
            respond(c, 404, "text/plain", nullptr, 0);
            return;
        }
        make_path(c);
        struct stat s {};
        const bool  found = ::stat(c.path, &s) == 0 && S_ISREG(s.st_mode);
        if (!found && pending(c)) {
            start_pending(c);
            return;
        }
        if (!found) {
            respond(c, 404, "text/plain", nullptr, 0);
            return;
        }
        char b[320];
        const int n = snprintf(b, sizeof(b), "%.*s\t%llu\t%lld\n", (int) c.name_len, c.name,
                               (unsigned long long) s.st_size, (long long) mtime_ns(s));
        respond(c, 200, "text/plain", b, (size_t) n);
    }

    // [trim] a peer's restore of a record is a use of it, marked on the file where the owner's trim reads it
    void route_use(conn & c) {
        if (!dir_ok(c) || !name_ok(c.name, c.name_len) || c.name_len < 4 || memcmp(c.name, "l2p-", 4) != 0) {
            respond(c, 404, "text/plain", nullptr, 0);
            return;
        }
        make_path(c);
        struct stat s {};
        if (::stat(c.path, &s) != 0 || !S_ISREG(s.st_mode)) {
            respond(c, 404, "text/plain", nullptr, 0);
            return;
        }
        char      v[24];
        const int n = snprintf(v, sizeof(v), "%lld", (long long) time(nullptr));
        ::setxattr(c.path, "user.llama.used", v, (size_t) n, 0);
        respond(c, 200, "text/plain", "ok\n", 3);
    }

    void route_stats(conn & c) {
        const auto &        sn = snap.read();
        char                b[640];
        const auto          ld = [](const std::atomic<uint64_t> & a) { return (unsigned long long) a.load(); };
        const int n = snprintf(b, sizeof(b),
            "accepted\t%llu\nrefused\t%llu\nrequests\t%llu\nbody_bytes\t%llu\nbuffer_waits\t%llu\npending_waits\t%llu\n"
            "forwards\t%llu\nconns_open\t%llu\nconns_max\t%d\nbuffers\t%d\nbuffers_free\t%zu\nchunk\t%zu\n"
            "fixed_buffers\t%d\nledger_dropped\t%llu\nledger_generation\t%llu\nledger_pins_open\t%llu\n",
            ld(st.accepted), ld(st.refused), ld(st.requests), ld(st.body_bytes), ld(st.buffer_waits),
            ld(st.pending_waits), ld(st.forwards), ld(st.conns_open), cfg.max_conns, cfg.buffers, free_bufs.size(),
            cfg.chunk, fixed_bufs ? 1 : 0, ld(st.ledger_dropped), (unsigned long long) sn.generation,
            (unsigned long long) sn.pins_open);
        respond(c, 200, "text/plain", b, (size_t) n);
    }

    void ledger_event(conn & c, cache_ledger::event_kind k) {
        cache_ledger::event e;
        e.kind     = k;
        e.dir      = (uint8_t) c.d;
        e.conn     = c.idx;
        e.off      = c.start;
        e.len      = c.end - c.start;
        e.name_len = (uint16_t) std::min<size_t>(c.name_len, sizeof(e.name));
        memcpy(e.name, c.name, e.name_len);
        if (!events->push(e)) {
            st.ledger_dropped.fetch_add(1, std::memory_order_relaxed);
        }
    }

    //
    // the file route
    //

    // a range of a file whose blocks were punched is a hole, not zeros: SEEK_HOLE answers in one syscall
    static bool range_has_hole(int fd, uint64_t off, uint64_t len) {
        if (len == 0) {
            return false;
        }
        const off_t h = ::lseek(fd, (off_t) off, SEEK_HOLE);
        if (h < 0) {
            return errno == ENXIO;
        }
        return (uint64_t) h < off + len;
    }

    // the name still holds the inode this response was opened on
    bool names_inode(conn & c) {
        struct stat s {};
        return ::stat(c.path, &s) == 0 && (uint64_t) s.st_dev == c.dev && (uint64_t) s.st_ino == c.ino;
    }

    void route_file(conn & c) {
        if (!dir_ok(c) || !name_ok(c.name, c.name_len)) {
            respond(c, 404, "text/plain", nullptr, 0);
            return;
        }
        make_path(c);

        int fd = -1;
        c.direct = cfg.direct && !cfg.splice;
        if (c.direct) {
            fd = ::open(c.path, O_RDONLY | O_CLOEXEC | O_DIRECT);
            if (fd < 0 && errno == EINVAL) {
                c.direct = false;
            }
        }
        if (fd < 0 && (!c.direct || errno != ENOENT)) {
            c.direct = false;
            fd = ::open(c.path, O_RDONLY | O_CLOEXEC);
        }
        if (fd < 0 && pending(c)) {
            start_pending(c);
            return;
        }
        if (fd < 0) {
            respond(c, 404, "text/plain", nullptr, 0);
            return;
        }

        struct stat s {};
        if (::fstat(fd, &s) != 0 || !S_ISREG(s.st_mode)) {
            ::close(fd);
            respond(c, 404, "text/plain", nullptr, 0);
            return;
        }
        const uint64_t size = (uint64_t) s.st_size;
        const uint64_t off  = c.has_off ? c.q_off : 0;
        const uint64_t len  = c.has_len ? c.q_len : (off <= size ? size - off : 0);
        c.file_fd = fd;
        c.dev     = (uint64_t) s.st_dev;
        c.ino     = (uint64_t) s.st_ino;
        c.start   = off;
        c.end     = off + len;

        if (off > size || len > size - off) {
            respond(c, 416, "text/plain", nullptr, 0);
            return;
        }
        // the record was replaced under its name between the open and now: a miss, never a range of another file
        if (!names_inode(c)) {
            respond(c, 404, "text/plain", nullptr, 0);
            return;
        }
        // a group the owner punched: 410, so the reader prices a prefill instead of verifying zeros
        if (range_has_hole(fd, off, len)) {
            ledger_event(c, cache_ledger::event_kind::served_410);
            respond(c, 410, "text/plain", nullptr, 0);
            return;
        }
        if (len == 0) {
            respond(c, 200, "application/octet-stream", nullptr, 0);
            return;
        }
        if (c.want_z && z_on) {
            if (want_bufs(c, 2)) {
                start_z(c);
            }
            return;
        }
        if (want_bufs(c, 1)) {
            start_xfer(c);
        }
    }

    void resume(conn & c) {
        switch (c.rt) {
            case R_FILE:
                if (c.want_z && z_on) {
                    start_z(c);
                } else {
                    start_xfer(c);
                }
                break;
            case R_LIST:    start_list(c); break;
            case R_INGEST:
            case R_RELEASE:
            case R_FLUSH:   start_proxy(c); break;
            default:        close_conn(c); break;
        }
    }

    void start_xfer(conn & c) {
        if (cfg.splice) {
            start_splice(c);
            return;
        }
        c.st        = C_FILE;
        c.next_read = c.start;
        c.next_send = c.start;
        c.head_sent = false;
        c.sending   = false;
        c.pin_open  = true;
        ledger_event(c, cache_ledger::event_kind::read_open);
        c.out_len = (uint32_t) snprintf(c.out, OUT_CAP,
                                        "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\n"
                                        "Content-Length: %llu\r\n%s\r\n",
                                        (unsigned long long) (c.end - c.start),
                                        c.keep_alive ? "" : "Connection: close\r\n");
        pump(c);
    }

    // one read into slot k: [p, the next chunk boundary). O_DIRECT reads the aligned blocks around it
    void issue_read(conn & c, int k, uint64_t p, uint64_t e) {
        slot & s = c.sl[k];
        s.pos    = p;
        s.len    = (uint32_t) (e - p);
        s.st     = SL_READING;
        uint64_t at   = p;
        size_t   rlen = s.len;
        s.skew        = 0;
        s.dio         = c.direct;
        if (c.direct) {
            at     = p & ~(uint64_t) (ALIGN - 1);
            s.skew = (uint32_t) (p - at);
            rlen   = (s.skew + s.len + ALIGN - 1) & ~(ALIGN - 1);
        }
        io_uring_sqe * q = sqe();
        if (fixed_bufs) {
            cache_uring::prep_rw(q, IORING_OP_READ_FIXED, c.file_fd, buf_ptr(s.buf), (unsigned) rlen, at);
            q->buf_index = (uint16_t) s.buf;
        } else {
            cache_uring::prep_rw(q, IORING_OP_READ, c.file_fd, buf_ptr(s.buf), (unsigned) rlen, at);
        }
        q->user_data = ud_make(k == 0 ? OP_READ0 : OP_READ1, c.idx, c.gen);
        c.inflight++;
    }

    uint64_t chunk_end(const conn & c, uint64_t p, uint64_t frame) const {
        // chunks after the first start aligned, so only the first and the last read more than they send
        const uint64_t lim = std::min<uint64_t>((p & ~(uint64_t) (ALIGN - 1)) + frame, p + frame);
        return std::min(c.end, std::max(lim, p + 1));
    }

    void pump(conn & c) {
        // a second buffer keeps the disk busy while the socket drains, when no one is waiting for one
        for (auto & s : c.sl) {
            if (s.buf < 0 && wait_head < 0 && !free_bufs.empty() && c.next_read < c.end) {
                s.buf = free_bufs.back();
                s.st  = SL_IDLE;
                free_bufs.pop_back();
            }
        }
        for (int k = 0; k < 2; ++k) {
            if (c.sl[k].buf >= 0 && c.sl[k].st == SL_IDLE && c.next_read < c.end) {
                const uint64_t e = chunk_end(c, c.next_read, cfg.chunk);
                issue_read(c, k, c.next_read, e);
                c.next_read = e;
            }
        }
        if (!c.sending) {
            for (int k = 0; k < 2; ++k) {
                slot & s = c.sl[k];
                if (s.buf < 0 || s.st != SL_READY || s.pos != c.next_send) {
                    continue;
                }
                // between two chunks the name may have been reaped or a group punched: the body ends short
                if (!names_inode(c) || range_has_hole(c.file_fd, s.pos, s.len)) {
                    close_conn(c);
                    return;
                }
                s.st = SL_SENDING;
                int n = 0;
                if (!c.head_sent) {
                    c.iov[n].iov_base = c.out;
                    c.iov[n].iov_len  = c.out_len;
                    n++;
                }
                c.iov[n].iov_base = buf_ptr(s.buf) + s.skew;
                c.iov[n].iov_len  = s.len;
                n++;
                c.zc_slot = cfg.send_zc ? (int8_t) (&s - c.sl) : -1;
                send_iov(c, n);
                break;
            }
        }
        // a buffer the kernel still reads goes back to the pool only once it is done with it
        if (c.next_send == c.end && !c.sending && c.sl[0].st != SL_NOTIF && c.sl[1].st != SL_NOTIF) {
            finish_response(c);
        }
    }

    void on_read(conn & c, int k, int res) {
        slot & s = c.sl[k];
        if (res == -EINVAL && s.dio && c.direct) {
            // this filesystem takes O_DIRECT at open and not at read: the file goes buffered, same inode or a miss
            const int fd = ::open(c.path, O_RDONLY | O_CLOEXEC);
            struct stat t {};
            if (fd < 0 || ::fstat(fd, &t) != 0 || (uint64_t) t.st_ino != c.ino || (uint64_t) t.st_dev != c.dev) {
                if (fd >= 0) {
                    ::close(fd);
                }
                close_conn(c);
                return;
            }
            ::close(c.file_fd);
            c.file_fd = fd;
            c.direct  = false;
        }
        if (res == -EINVAL && s.dio) {
            issue_read(c, k, s.pos, s.pos + s.len);
            return;
        }
        if (res < 0 || (uint64_t) res < (uint64_t) s.skew + s.len) {
            close_conn(c);
            return;
        }
        // served once, read once: the pages belong to the disk, not to this box's page cache
        if (!c.direct) {
            ::posix_fadvise(c.file_fd, (off_t) s.pos, (off_t) s.len, POSIX_FADV_DONTNEED);
        }
        s.st = SL_READY;
        if (c.st == C_Z) {
            z_send(c);
        } else {
            pump(c);
        }
    }

    void file_sent(conn & c) {
        c.zc_slot = -1;
        for (auto & s : c.sl) {
            if (s.st == SL_SENDING) {
                s.st = s.notifs ? SL_NOTIF : SL_IDLE;
                c.next_send += s.len;
                st.body_bytes.fetch_add(s.len, std::memory_order_relaxed);
            }
        }
        c.head_sent = true;
        // someone is waiting for a buffer: give back the idle second one
        if (wait_head >= 0) {
            for (auto & s : c.sl) {
                if (s.buf >= 0 && s.st == SL_IDLE && (c.sl[0].buf >= 0) + (c.sl[1].buf >= 0) > 1) {
                    const int32_t b = s.buf;
                    s.buf = -1;
                    release_buf(b);
                    break;
                }
            }
        }
        pump(c);
    }

    //
    // [splice] page cache -> pipe -> socket: no copy in this process, the kernel's io-wq workers move page references
    //

    void start_splice(conn & c) {
        c.st        = C_SPLICE;
        c.next_send = c.start;
        c.head_sent = false;
        c.pin_open  = true;
        ledger_event(c, cache_ledger::event_kind::read_open);
        c.out_len = (uint32_t) snprintf(c.out, OUT_CAP,
                                        "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\n"
                                        "Content-Length: %llu\r\n%s\r\n",
                                        (unsigned long long) (c.end - c.start),
                                        c.keep_alive ? "" : "Connection: close\r\n");
        splice_next(c);
    }

    void splice_next(conn & c) {
        if (c.next_send >= c.end) {
            ::posix_fadvise(c.file_fd, (off_t) c.start, (off_t) (c.end - c.start), POSIX_FADV_DONTNEED);
            finish_response(c);
            return;
        }
        const uint64_t e = chunk_end(c, c.next_send, pipe_sz);
        c.sp_len = (uint32_t) (e - c.next_send);
        c.sp_in  = 0;
        if (!names_inode(c) || range_has_hole(c.file_fd, c.next_send, c.sp_len)) {
            close_conn(c);
            return;
        }
        const int b = c.sl[0].buf;
        if (!c.head_sent) {
            io_uring_sqe * h = sqe();
            cache_uring::prep_rw(h, IORING_OP_SEND, c.fd, c.out, c.out_len, 0);
            h->msg_flags = MSG_WAITALL | MSG_NOSIGNAL | MSG_MORE;
            h->user_data = ud_make(OP_HEAD, c.idx, c.gen);
            h->flags |= IOSQE_IO_LINK;
            c.inflight++;
        }
        io_uring_sqe * in = sqe();
        cache_uring::prep_rw(in, IORING_OP_SPLICE, pipe_w[(size_t) b], nullptr, c.sp_len, (uint64_t) -1);
        in->splice_off_in = c.next_send;
        in->splice_fd_in  = c.file_fd;
        in->splice_flags  = SPLICE_F_MOVE;
        in->user_data     = ud_make(OP_SPLICE_IN, c.idx, c.gen);
        in->flags |= IOSQE_IO_LINK;
        c.inflight++;
        io_uring_sqe * out = sqe();
        cache_uring::prep_rw(out, IORING_OP_SPLICE, c.fd, nullptr, c.sp_len, (uint64_t) -1);
        out->splice_off_in = (uint64_t) -1;
        out->splice_fd_in  = pipe_r[(size_t) b];
        out->splice_flags  = SPLICE_F_MOVE;
        out->user_data     = ud_make(OP_SPLICE_OUT, c.idx, c.gen);
        out->flags |= IOSQE_IO_LINK;
        c.inflight++;
        c.sp_dirty = true;
        link_timeout(c, cfg.io_timeout_ms);
    }

    void on_splice_out(conn & c, int res) {
        if (c.sp_in != (int) c.sp_len || res != (int) c.sp_len) {
            close_conn(c);
            return;
        }
        c.sp_dirty = false;
        c.head_sent = true;
        // served once, read once: the pages go back to the disk. The chunk just sent may still sit in socket buffers,
        // and a referenced page is not dropped, so each chunk is dropped one chunk later
        if (c.next_send > c.start) {
            const uint64_t from = c.next_send > c.start + pipe_sz ? c.next_send - pipe_sz : c.start;
            ::posix_fadvise(c.file_fd, (off_t) from, (off_t) (c.next_send - from), POSIX_FADV_DONTNEED);
        }
        c.next_send += c.sp_len;
        st.body_bytes.fetch_add(c.sp_len, std::memory_order_relaxed);
        splice_next(c);
    }

    //
    // [wire] zstd frames
    //

    void start_z(conn & c) {
        c.st        = C_Z;
        c.next_send = c.start;
        c.head_sent = false;
        c.z_final   = false;
        c.pin_open  = true;
        ledger_event(c, cache_ledger::event_kind::read_open);
        // rows are f16, states f32
        c.width   = (c.name_len >= 4 && memcmp(c.name, "pkp-", 4) == 0) ? 2 : 4;
        c.out_len = (uint32_t) snprintf(c.out, OUT_CAP,
                                        "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nX-Cache-Z: 1\r\n"
                                        "Transfer-Encoding: chunked\r\n%s\r\n",
                                        c.keep_alive ? "" : "Connection: close\r\n");
        z_next(c);
    }

    void z_next(conn & c) {
        if (c.next_send >= c.end) {
            c.z_final = true;
            static const char last[] = "0\r\n\r\n";
            c.iov[0].iov_base = const_cast<char *>(last);
            c.iov[0].iov_len  = sizeof(last) - 1;
            send_iov(c, 1);
            return;
        }
        const uint64_t n = std::min<uint64_t>(Z_FRAME, c.end - c.next_send);
        if (!names_inode(c) || range_has_hole(c.file_fd, c.next_send, n)) {
            close_conn(c);
            return;
        }
        issue_read(c, 0, c.next_send, c.next_send + n);
    }

    void z_send(conn & c) {
#if defined(LLAMA_CACHE_ZSTD)
        slot &       s   = c.sl[0];
        const char * raw = buf_ptr(s.buf) + s.skew;
        const size_t n   = s.len;
        char *       o   = buf_ptr(c.sl[1].buf);
        char *       f   = o + 32;   // the chunk's size line goes in front of the frame

        shuffle(raw, zshuf, n, c.width);
        size_t  zc    = ZSTD_compressCCtx(cctx, f + Z_HDR, buf_stride - 64 - Z_HDR, zshuf, n, 1);
        uint8_t codec = 1;
        if (ZSTD_isError(zc) || zc >= n) {
            memcpy(f + Z_HDR, raw, n);
            zc    = n;
            codec = 0;
        }
        const uint32_t r32 = (uint32_t) n;
        const uint32_t c32 = (uint32_t) zc;
        memcpy(f, &r32, 4);
        memcpy(f + 4, &c32, 4);
        f[8]  = (char) codec;
        f[9]  = (char) c.width;
        f[10] = 0;
        f[11] = 0;
        const size_t frame = Z_HDR + zc;

        char      line[24];
        const int ln = snprintf(line, sizeof(line), "%zx\r\n", frame);
        memcpy(f - ln, line, (size_t) ln);
        memcpy(f + frame, "\r\n", 2);

        s.st = SL_SENDING;
        int k = 0;
        if (!c.head_sent) {
            c.iov[k].iov_base = c.out;
            c.iov[k].iov_len  = c.out_len;
            k++;
        }
        c.iov[k].iov_base = f - ln;
        c.iov[k].iov_len  = (size_t) ln + frame + 2;
        k++;
        send_iov(c, k);
#else
        close_conn(c);
#endif
    }

    void z_sent(conn & c) {
        if (c.z_final) {
            finish_response(c);
            return;
        }
        c.head_sent = true;
        c.sl[0].st  = SL_IDLE;
        c.next_send += c.sl[0].len;
        st.body_bytes.fetch_add(c.sl[0].len, std::memory_order_relaxed);
        z_next(c);
    }

    //
    // the list route
    //

    void route_list(conn & c) {
        if (!dir_ok(c)) {
            respond(c, 404, "text/plain", nullptr, 0);
            return;
        }
        if (want_bufs(c, 1)) {
            start_list(c);
        }
    }

    void start_list(conn & c) {
        c.st     = C_LIST;
        c.dir_fd = ::open(cfg.dirs[c.d].c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (c.dir_fd < 0) {
            char * b = buf_ptr(c.sl[0].buf);
            const int n = snprintf(b, buf_stride, "%s: %s", cfg.dirs[c.d].c_str(), strerror(errno));
            respond_with(c, 503, "text/plain", b, (size_t) n);
            return;
        }
        c.pass = 0;
        c.dent_pos = c.dent_len = 0;
        list_send(c, true);
    }

    // fill the buffer with lines: false when the directory is done
    size_t list_fill(conn & c, char * o, size_t cap) {
        char * dents = buf_ptr(c.sl[0].buf);
        size_t n = 0;
        while (cap - n >= LIST_LINE_MAX) {
            if (c.dent_pos >= c.dent_len) {
                const long got = ::syscall(SYS_getdents64, c.dir_fd, dents, DENT_AREA);
                if (got <= 0) {
                    if (c.pass == 0 && cfg.pending_wait_ms > 0) {
                        c.pass = 1;
                        ::lseek(c.dir_fd, 0, SEEK_SET);
                        c.dent_pos = c.dent_len = 0;
                        continue;
                    }
                    c.list_done = true;
                    break;
                }
                c.dent_pos = 0;
                c.dent_len = (uint32_t) got;
            }
            struct linux_dirent64 {
                uint64_t       d_ino;
                int64_t        d_off;
                unsigned short d_reclen;
                unsigned char  d_type;
                char           d_name[1];
            };
            const auto * de = reinterpret_cast<const linux_dirent64 *>(dents + c.dent_pos);
            c.dent_pos += de->d_reclen;
            const char * fn  = de->d_name;
            const size_t fnn = strlen(fn);
            struct stat  s {};

            if (c.pass == 0) {
                if (!name_ok(fn, fnn, /*listing*/ true) || ::fstatat(c.dir_fd, fn, &s, 0) != 0 || !S_ISREG(s.st_mode)) {
                    continue;
                }
                n += (size_t) snprintf(o + n, cap - n, "%s\t%llu\t%lld\n", fn, (unsigned long long) s.st_size,
                                       (long long) mtime_ns(s));
            } else {
                // [serve-pending] a record the writer is still writing: its .tmp is there and its name is not yet,
                // so the listing names it with a size of 0. A peer indexes it, asks for it, and the ask waits
                const size_t sn = strlen(WRITING_SUFFIX);
                if (fnn <= sn || memcmp(fn + fnn - sn, WRITING_SUFFIX, sn) != 0 || !name_ok(fn, fnn - sn)) {
                    continue;
                }
                char base[256];
                memcpy(base, fn, fnn - sn);
                base[fnn - sn] = 0;
                struct stat b {};
                if (::fstatat(c.dir_fd, base, &b, 0) == 0 && S_ISREG(b.st_mode)) {
                    continue;
                }
                if (::fstatat(c.dir_fd, fn, &s, 0) != 0 ||
                    (int64_t) time(nullptr) - (int64_t) s.st_mtime > PENDING_MAX_AGE_S) {
                    continue;
                }
                n += (size_t) snprintf(o + n, cap - n, "%s\t0\t%lld\n", base, (long long) s.st_mtime);
            }
        }
        return n;
    }

    void list_send(conn & c, bool first) {
        char *       area = buf_ptr(c.sl[0].buf) + DENT_AREA;
        char *       o    = area + 16;
        const size_t cap  = buf_stride - DENT_AREA - 32;
        const size_t n    = list_fill(c, o, cap);

        if (first && c.list_done) {
            // the whole listing in one fill: a plain body, as it always was
            respond_with(c, 200, "text/plain", o, n);
            c.st = C_LIST;
            return;
        }
        int k = 0;
        if (first) {
            c.list_chunked = true;
            c.out_len = (uint32_t) snprintf(c.out, OUT_CAP,
                                            "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nTransfer-Encoding: chunked\r\n%s\r\n",
                                            c.keep_alive ? "" : "Connection: close\r\n");
            c.iov[k].iov_base = c.out;
            c.iov[k].iov_len  = c.out_len;
            k++;
        }
        char * from = o;
        size_t len  = 0;
        if (n > 0) {
            char      line[24];
            const int ln = snprintf(line, sizeof(line), "%zx\r\n", n);
            from         = o - ln;
            memcpy(from, line, (size_t) ln);
            memcpy(o + n, "\r\n", 2);
            len = (size_t) ln + n + 2;
        }
        if (c.list_done) {
            memcpy(from + len, "0\r\n\r\n", 5);
            len += 5;
        }
        c.iov[k].iov_base = from;
        c.iov[k].iov_len  = len;
        k++;
        send_iov(c, k);
    }

    //
    // the write routes: streamed to the model server on this loop
    //

    static const char * fwd_route(const conn & c) {
        return c.rt == R_INGEST ? "/cache/v1/ingest" : c.rt == R_FLUSH ? "/cache/v1/flush" : "/cache/v1/release";
    }

    void route_forward(conn & c) {
        if (!has_fwd) {
            discard_body_or_close(c);
            static const char m[] = "llama-cache-serve: this process serves the tier read-only and has no --forward server";
            respond(c, 503, "text/plain", m, sizeof(m) - 1);
            return;
        }
        if (c.chunked_in) {
            c.keep_alive = false;
            respond(c, 411, "text/plain", nullptr, 0);
            return;
        }
        st.forwards.fetch_add(1, std::memory_order_relaxed);
        if (want_bufs(c, 1)) {
            start_proxy(c);
        }
    }

    void start_proxy(conn & c) {
        c.st = C_PROXY;
        if (c.expect_100) {
            static const char cont[] = "HTTP/1.1 100 Continue\r\n\r\n";
            ssize_t w = ::send(c.fd, cont, sizeof(cont) - 1, MSG_DONTWAIT | MSG_NOSIGNAL);
            (void) w;
        }
        const uint64_t have    = c.in_len - c.head_end;
        const uint64_t from_in = std::min<uint64_t>(have, c.content_length);
        c.consumed  = c.head_end + (uint32_t) from_in;
        c.body_left = c.content_length - from_in;

        c.up_fd = ::socket(fwd_addr.ss_family, SOCK_STREAM | SOCK_CLOEXEC, 0);
        if (c.up_fd < 0) {
            proxy_fail(c, -errno);
            return;
        }
        const int yes = 1;
        ::setsockopt(c.up_fd, IPPROTO_TCP, TCP_NODELAY, &yes, sizeof(yes));
        c.pphase = P_CONNECT;
        io_uring_sqe * s = sqe();
        cache_uring::prep_rw(s, IORING_OP_CONNECT, c.up_fd, &fwd_addr, 0, fwd_len);
        s->user_data = ud_make(OP_CONNECT, c.idx, c.gen);
        s->flags |= IOSQE_IO_LINK;
        c.inflight++;
        link_timeout(c, CONNECT_MS);
    }

    void on_connect(conn & c, int res) {
        if (res < 0) {
            proxy_fail(c, res == -ECANCELED ? -ETIMEDOUT : res);
            return;
        }
        const char * route = fwd_route(c);
        c.out_len = (uint32_t) snprintf(c.out, OUT_CAP,
                                        "POST %s HTTP/1.1\r\nHost: %s\r\nContent-Type: application/octet-stream\r\n"
                                        "Content-Length: %llu\r\nConnection: close\r\n\r\n",
                                        route, fwd_host, (unsigned long long) c.content_length);
        c.pphase          = P_UP_SEND;
        c.iov[0].iov_base = c.out;
        c.iov[0].iov_len  = c.out_len;
        c.iov[1].iov_base = c.in + c.head_end;
        c.iov[1].iov_len  = c.consumed - c.head_end;
        send_iov(c, c.iov[1].iov_len ? 2 : 1, OP_UP_SEND);
    }

    void proxy_up_sent(conn & c) {
        if (c.body_left > 0) {
            c.pphase = P_BODY;
            const size_t want = (size_t) std::min<uint64_t>(c.body_left, cfg.chunk);
            arm_recv(c, buf_ptr(c.sl[0].buf), want, cfg.io_timeout_ms);
            return;
        }
        proxy_reply_recv(c);
    }

    void proxy_reply_recv(conn & c) {
        c.pphase         = P_REPLY;
        const size_t cap = std::min(buf_stride - 64, FWD_REPLY_MAX + 8192);
        arm_recv(c, buf_ptr(c.sl[0].buf) + c.reply_len, cap - c.reply_len, cfg.fwd_reply_ms, OP_UP_RECV, c.up_fd);
    }

    void on_body(conn & c, int res) {
        if (res <= 0) {
            // the peer stopped sending before the body ended: nothing reached the server as a whole body
            close_conn(c);
            return;
        }
        c.body_left -= (uint64_t) res;
        c.pphase          = P_UP_SEND;
        c.iov[0].iov_base = buf_ptr(c.sl[0].buf);
        c.iov[0].iov_len  = (size_t) res;
        send_iov(c, 1, OP_UP_SEND);
    }

    void on_up_recv(conn & c, int res) {
        const size_t cap = std::min(buf_stride - 64, FWD_REPLY_MAX + 8192);
        if (res > 0) {
            c.reply_len += (uint32_t) res;
            if (c.reply_len < cap) {
                proxy_reply_recv(c);
                return;
            }
        }
        if (res < 0 && c.reply_len == 0) {
            proxy_fail(c, res == -ECANCELED ? -ETIMEDOUT : res);
            return;
        }
        // the server's answer: status, and the body by its length
        char *       b    = buf_ptr(c.sl[0].buf);
        const size_t n    = c.reply_len;
        int          code = 0;
        if (n > 12 && memcmp(b, "HTTP/1.", 7) == 0) {
            code = (int) num(b + 9, 3);
        }
        const char * he = nullptr;
        for (size_t i = 3; i < n; ++i) {
            if (b[i] == '\n' && b[i - 1] == '\r' && b[i - 2] == '\n' && b[i - 3] == '\r') {
                he = b + i + 1;
                break;
            }
        }
        if (code == 0 || he == nullptr) {
            proxy_fail(c, -EPROTO);
            return;
        }
        size_t blen = (size_t) (b + n - he);
        for (const char * l = b; l < he - 2;) {
            const char * le = (const char *) memchr(l, '\r', (size_t) (he - l));
            if (!le) {
                break;
            }
            const char * colon = (const char *) memchr(l, ':', (size_t) (le - l));
            if (colon && ieq(l, (size_t) (colon - l), "content-length")) {
                const char * v = colon + 1;
                while (v < le && *v == ' ') {
                    v++;
                }
                blen = std::min(blen, (size_t) num(v, (size_t) (le - v)));
            }
            l = le + 2;
        }
        blen = std::min(blen, FWD_REPLY_MAX);
        ::close(c.up_fd);
        c.up_fd = -1;
        if (code != 200) {
            note("%s: the model server answered %d: %.*s", fwd_route(c) + 10, code,
                 (int) std::min<size_t>(blen, 300), he);
        }
        if (c.body_left > 0) {
            c.keep_alive = false;
        }
        respond_with(c, code, "text/plain", he, blen);
    }

    void proxy_fail(conn & c, int err) {
        if (c.up_fd >= 0) {
            ::close(c.up_fd);
            c.up_fd = -1;
        }
        char * b = buf_ptr(c.sl[0].buf);
        const int n = snprintf(b, 1024, "llama-cache-serve: no answer from %s (%s)", fwd_base.c_str(), strerror(-err));
        note("%s: %.*s", fwd_route(c) + 10, n, b);
        if (c.body_left > 0) {
            c.keep_alive = false;
        }
        respond_with(c, 503, "text/plain", b, (size_t) n);
    }

    //
    // completions
    //

    void on_send(conn & c, int res, op_kind op) {
        if (res <= 0) {
            if (op == OP_UP_SEND && c.st == C_PROXY) {
                // the server stopped taking the body: its answer, if it gave one, is the truth
                c.sending = false;
                proxy_reply_recv(c);
                return;
            }
            close_conn(c);
            return;
        }
        if (!iov_advance(c, (size_t) res)) {
            submit_send(c, op);
            return;
        }
        c.sending = false;
        switch (c.st) {
            case C_SMALL: finish_response(c); break;
            case C_FILE:  file_sent(c); break;
            case C_Z:     z_sent(c); break;
            case C_LIST:
                if (c.list_done) {
                    finish_response(c);
                } else {
                    list_send(c, false);
                }
                break;
            case C_PROXY:
                if (op == OP_UP_SEND) {
                    proxy_up_sent(c);
                } else {
                    finish_response(c);
                }
                break;
            default: close_conn(c); break;
        }
    }

    void on_recv(conn & c, int res) {
        if (c.st == C_LINGER) {
            if (res > 0) {
                arm_recv(c, c.in, IN_CAP, LINGER_MS);
            } else {
                close_conn(c);
            }
            return;
        }
        if (c.st == C_PROXY) {
            on_body(c, res);
            return;
        }
        if (res <= 0) {
            close_conn(c);
            return;
        }
        c.in_len += (uint32_t) res;
        process_input(c);
    }

    void dispatch(uint64_t ud, int res, uint32_t flags) {
        const op_kind  op  = (op_kind) (ud >> 56);
        const uint32_t idx = (uint32_t) ((ud >> 32) & 0xffffffu);
        const uint32_t gen = (uint32_t) ud;

        switch (op) {
            case OP_ACCEPT:       on_accept(idx, res, flags); return;
            case OP_ACCEPT_TIMER: arm_accept(idx); return;
            case OP_WAKE:
                if (!stopping.load()) {
                    arm_wake();
                }
                return;
            default: break;
        }

        conn & c = conns[idx];
        if (c.gen != gen || c.st == C_FREE) {
            return;
        }
        c.inflight--;
        const bool zc = op == OP_SENDZC0 || op == OP_SENDZC1;
        // a zero-copy send answers twice: the bytes, then the notification that the buffer is free again
        if (zc && !(flags & IORING_CQE_F_NOTIF) && (flags & IORING_CQE_F_MORE)) {
            c.sl[op == OP_SENDZC0 ? 0 : 1].notifs++;
            c.inflight++;
        }
        if (c.closing) {
            if (c.inflight == 0) {
                free_conn(c);
            }
            return;
        }
        if (zc) {
            slot & z = c.sl[op == OP_SENDZC0 ? 0 : 1];
            if (flags & IORING_CQE_F_NOTIF) {
                if (z.notifs > 0) {
                    z.notifs--;
                }
                if (z.notifs == 0 && z.st == SL_NOTIF) {
                    z.st = SL_IDLE;
                    if (!c.closing) {
                        pump(c);
                    }
                }
                if (c.closing && c.inflight == 0) {
                    free_conn(c);
                }
                return;
            }
            on_send(c, res, OP_SEND);
            if (c.closing && c.inflight == 0) {
                free_conn(c);
            }
            return;
        }
        switch (op) {
            case OP_LTIMEOUT:  break;
            case OP_RECV:      on_recv(c, res); break;
            case OP_SEND:
            case OP_UP_SEND:   on_send(c, res, op); break;
            case OP_READ0:     on_read(c, 0, res); break;
            case OP_READ1:     on_read(c, 1, res); break;
            case OP_TIMER:     on_timer(c); break;
            case OP_CONNECT:   on_connect(c, res); break;
            case OP_UP_RECV:   on_up_recv(c, res); break;
            case OP_HEAD:      break;
            case OP_SPLICE_IN: c.sp_in = res; break;
            case OP_SPLICE_OUT: on_splice_out(c, res); break;
            default: break;
        }
        if (c.closing && c.inflight == 0) {
            free_conn(c);
        }
    }

    void data_main() {
        pthread_setname_np(pthread_self(), "cache-data");
        if (cfg.on_data_thread) {
            cfg.on_data_thread();
        }
        const int r = ring_init();
        if (r < 0) {
            ring_err = std::string("io_uring: ") + strerror(-r);
            ready    = -1;
            return;
        }
        for (size_t i = 0; i < lis.size(); ++i) {
            arm_accept(i);
        }
        arm_wake();
        ready = 1;

        while (!stopping.load(std::memory_order_relaxed)) {
            const int w = ring.submit_and_wait(1);
            if (w < 0) {
                note("io_uring_enter: %s", strerror(-w));
                break;
            }
            while (io_uring_cqe * e = ring.peek_cqe()) {
                const uint64_t ud    = e->user_data;
                const int      res   = e->res;
                const uint32_t flags = e->flags;
                ring.cqe_seen();
                dispatch(ud, res, flags);
            }
            // the ledger's newest snapshot, read without a lock
            snap_seen = snap.read().generation;
        }

        for (auto & c : conns) {
            if (c.st != C_FREE) {
                end_request(c);
                ::close(c.fd);
                c.fd = -1;
                c.st = C_FREE;
            }
        }
        ring.close_ring();
    }

    // [ledger] the Raft member's thread. A stub: it drains the data thread's events, keeps the local read pins and
    // publishes a snapshot every tick
    void ledger_main() {
        pthread_setname_np(pthread_self(), "cache-ledger");
        uint64_t pins = 0;
        uint64_t seen = 0;
        uint64_t gen  = 0;
        while (!ledger_stop.load(std::memory_order_relaxed)) {
            cache_ledger::event e;
            bool any = false;
            while (events->pop(e)) {
                any = true;
                seen++;
                if (e.kind == cache_ledger::event_kind::read_open) {
                    pins++;
                } else if (e.kind == cache_ledger::event_kind::read_close && pins > 0) {
                    pins--;
                }
            }
            if (any || gen == 0) {
                auto & b       = snap.back();
                b.generation   = ++gen;
                b.pins_open    = pins;
                b.events_seen  = seen;
                b.commit_index = 0;
                snap.publish();
            }
            timespec ts { 0, (long) cfg.ledger_tick_ms * 1000000L };
            nanosleep(&ts, nullptr);
        }
    }
};

cache_serve_uring::cache_serve_uring(cache_serve_config cfg) : p(std::make_unique<impl>()) {
    p->cfg = std::move(cfg);
}

cache_serve_uring::~cache_serve_uring() {
    stop();
}

bool cache_serve_uring::start(std::string & err) {
    if (!p->setup(err) || !p->bind_all(err)) {
        return false;
    }
    // a ring the kernel refuses once is asked for again before the caller falls back to something else
    for (int attempt = 0; attempt < 3; ++attempt) {
        p->ready = 0;
        p->data_thr = std::thread([this] { p->data_main(); });
        while (p->ready.load() == 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (p->ready.load() > 0) {
            break;
        }
        p->data_thr.join();
        note("%s (attempt %d of 3)", p->ring_err.c_str(), attempt + 1);
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    if (p->ready.load() < 0) {
        err = p->ring_err;
        for (auto & l : p->lis) {
            if (!l.held) {
                ::close(l.fd);
            }
        }
        p->lis.clear();
        return false;
    }
    p->ledger_thr = std::thread([this] { p->ledger_main(); });
    return true;
}

void cache_serve_uring::stop() {
    if (!p || !p->data_thr.joinable()) {
        return;
    }
    p->stopping = true;
    const uint64_t one = 1;
    ssize_t w = ::write(p->wake_fd, &one, sizeof(one));
    (void) w;
    p->data_thr.join();
    p->ledger_stop = true;
    if (p->ledger_thr.joinable()) {
        p->ledger_thr.join();
    }
    for (auto & l : p->lis) {
        ::close(l.fd);
        l.fd = -1;
    }
}

int cache_serve_uring::port(size_t i) const {
    return i < p->lis.size() ? p->lis[i].port : 0;
}

const cache_serve_stats & cache_serve_uring::stats() const {
    return p->st;
}

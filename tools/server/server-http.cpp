#include "common.h"
#include "http.h"
#include "server-http.h"
#include "server-common.h"
#include "server-ingest.h"
#include "server-req-metrics.h"
#include "ui.h"

#include <cpp-httplib/httplib.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <future>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <mutex>
#include <condition_variable>

//
// HTTP implementation using cpp-httplib
//

// [shutdown-bound] one process-wide record of the stop, read by the watchdog while the stop runs: it outlives main
// on purpose, so a watchdog that wakes after the stop finished never touches a destroyed static
struct server_shutdown_state {
    std::mutex                mtx;
    std::atomic<int64_t>      deadline_us{0};
    std::atomic<bool>         finished{false};
    std::atomic<bool>         stopping{false};
    std::atomic<const char *> stage{"start"};
    struct request {
        uint64_t    id = 0;
        std::string path;
        int64_t     t_us = 0;
    };
    std::vector<request> requests;
    uint64_t             next_id = 1;
    std::string          writes;
};

static server_shutdown_state & shutdown_state() {
    static server_shutdown_state * s = new server_shutdown_state();
    return *s;
}

void server_shutdown_begin(int64_t budget_ms) {
    server_shutdown_state & s = shutdown_state();
    std::lock_guard<std::mutex> lk(s.mtx);
    s.finished.store(false);
    s.deadline_us.store(budget_ms > 0 ? ggml_time_us() + budget_ms * 1000 : 0);
}

void server_shutdown_stage(const char * stage) {
    shutdown_state().stage.store(stage);
}

void server_shutdown_finished() {
    shutdown_state().finished.store(true);
}

bool server_shutdown_done() {
    return shutdown_state().finished.load();
}

void server_shutdown_stop_requests() {
    shutdown_state().stopping.store(true);
}

bool server_shutdown_stopping() {
    return shutdown_state().stopping.load();
}

// [shutdown-bound] the request's stop test: its client gone, or the server stopping
static std::function<bool()> request_stop(const std::function<bool()> & client_gone) {
    return [client_gone]() { return server_shutdown_stopping() || (client_gone && client_gone()); };
}

bool server_shutdown_begun() {
    return shutdown_state().deadline_us.load() != 0;
}

int64_t server_shutdown_deadline_us() {
    return shutdown_state().deadline_us.load();
}

int64_t server_shutdown_remaining_ms() {
    const int64_t d = shutdown_state().deadline_us.load();
    return d == 0 ? 0 : (d - ggml_time_us()) / 1000;
}

void server_shutdown_set_writes(const std::string & report) {
    server_shutdown_state & s = shutdown_state();
    std::lock_guard<std::mutex> lk(s.mtx);
    s.writes = report;
}

std::string server_shutdown_report() {
    server_shutdown_state & s = shutdown_state();
    std::lock_guard<std::mutex> lk(s.mtx);
    std::string out = std::string("stage ") + s.stage.load() + "; requests in flight " +
                      std::to_string(s.requests.size());
    const int64_t now = ggml_time_us();
    for (const auto & r : s.requests) {
        out += string_format(" [%s %.1f s]", r.path.c_str(), (now - r.t_us) / 1e6);
    }
    out += "; writes in flight: " + (s.writes.empty() ? std::string("none") : s.writes);
    return out;
}

std::shared_ptr<void> server_shutdown_request_begin(const std::string & path) {
    uint64_t id = 0;
    {
        server_shutdown_state & s = shutdown_state();
        std::lock_guard<std::mutex> lk(s.mtx);
        id = s.next_id++;
        s.requests.push_back({ id, path, ggml_time_us() });
    }
    uint64_t * held = new uint64_t(id);
    return std::shared_ptr<void>(held, [](void * p) {
        const uint64_t gone = *static_cast<uint64_t *>(p);
        delete static_cast<uint64_t *>(p);
        server_shutdown_state & s = shutdown_state();
        std::lock_guard<std::mutex> lk(s.mtx);
        for (auto it = s.requests.begin(); it != s.requests.end(); ++it) {
            if (it->id == gone) {
                s.requests.erase(it);
                break;
            }
        }
    });
}

// [req-metrics] one account per POST request; its destructor fires when the Response is destroyed, after the
// response has been written and the connection flushed
struct req_account_guard {
    std::shared_ptr<server_req_account> acct;
    explicit req_account_guard(std::shared_ptr<server_req_account> a) : acct(std::move(a)) {}
    req_account_guard(const req_account_guard &) : acct(nullptr) {}
    req_account_guard &operator=(const req_account_guard &) { return *this; }
    req_account_guard(req_account_guard && o) noexcept : acct(std::move(o.acct)) {}
    req_account_guard &operator=(req_account_guard && o) noexcept { acct = std::move(o.acct); return *this; }
    ~req_account_guard() {
        if (acct) {
            server_req_metrics_http_response_done(acct);
        }
    }
};

// [admit] a POST of 64 KiB or more is parsed only once admitted; a waiting one holds its raw body and nothing else.
// The budget is bytes (--http-admit-mib) and the requests waiting ahead keep their share. A request leaves once its
// work is posted or its handler returns. Interactive before batch, then arrival order. Intrusive list: no allocation
struct server_http_admit_gate {
    std::mutex              mtx;
    std::condition_variable cv;
    bool     on         = false;
    int      cap        = 0;          // requests holding bytes at once; 0 = no count limit
    size_t   cap_bytes  = 0;          // their raw bytes at once; a request alone is always admitted; 0 = no limit
    size_t   wait_cap   = 0;          // raw bytes the waiting requests may hold; over it a request gets a 503
    size_t   min_body   = 64u << 10;  // smaller POSTs are not gated
    int      n_in       = 0;
    size_t   bytes_in   = 0;
    int      n_wait     = 0;
    size_t   bytes_wait = 0;
    uint64_t next       = 0;
    // [pool-gauges] high-water marks and caps read by /metrics without the gate's mutex
    std::atomic<size_t> pub_peak_bytes_in{0};
    std::atomic<size_t> pub_peak_bytes_wait{0};
    std::atomic<size_t> pub_max_body{0};
    std::atomic<size_t> pub_cap_bytes{0};
    std::atomic<size_t> pub_wait_cap{0};

    // [queue-pos] a place in line that its holder waits on in steps, so a stream can talk while it waits
    struct ticket {
        std::pair<int, uint64_t> key;
        size_t   n      = 0;
        bool     queued = false;
        ticket * prev   = nullptr;
        ticket * nxt    = nullptr;
    };
    ticket * head = nullptr;   // the waiting requests in key order
    ticket * tail = nullptr;

    // the raw bytes of the waiting requests ahead of `key`: they keep their share of the budget
    size_t bytes_ahead_locked(const std::pair<int, uint64_t> & key) const {
        size_t b = 0;
        for (const ticket * w = head; w != nullptr && w->key < key; w = w->nxt) {
            b += w->n;
        }
        return b;
    }

    bool room_locked(size_t ahead, size_t n) const {
        if (cap > 0 && n_in >= cap) {
            return false;
        }
        if (cap_bytes == 0 || (n_in == 0 && ahead == 0)) {
            return true;
        }
        return bytes_in + ahead + n <= cap_bytes;
    }

    bool fits_locked(const ticket & t) const {
        return t.queued && room_locked(bytes_ahead_locked(t.key), t.n);
    }

    void link_locked(ticket & t) {
        ticket * at = head;
        while (at != nullptr && at->key < t.key) {
            at = at->nxt;
        }
        t.nxt  = at;
        t.prev = at != nullptr ? at->prev : tail;
        (t.prev != nullptr ? t.prev->nxt : head) = &t;
        (at != nullptr ? at->prev : tail)        = &t;
        t.queued = true;
        n_wait++;
        bytes_wait += t.n;
        if (bytes_wait > pub_peak_bytes_wait.load(std::memory_order_relaxed)) {
            pub_peak_bytes_wait.store(bytes_wait, std::memory_order_relaxed);
        }
    }

    void unlink_locked(ticket & t) {
        (t.prev != nullptr ? t.prev->nxt : head) = t.nxt;
        (t.nxt != nullptr ? t.nxt->prev : tail)  = t.prev;
        t.prev   = nullptr;
        t.nxt    = nullptr;
        t.queued = false;
        n_wait--;
        bytes_wait -= t.n;
    }

    server_http_admit admit_locked(size_t n) {
        n_in++;
        bytes_in += n;
        if (bytes_in > pub_peak_bytes_in.load(std::memory_order_relaxed)) {
            pub_peak_bytes_in.store(bytes_in, std::memory_order_relaxed);
        }
        if (n > pub_max_body.load(std::memory_order_relaxed)) {
            pub_max_body.store(n, std::memory_order_relaxed);
        }
        return server_http_admit(n, ggml_time_us());
    }

    void release(size_t n) {
        std::lock_guard<std::mutex> g(mtx);
        n_in--;
        bytes_in -= n;
        cv.notify_all();
    }

    // take a place; false (status 503) over the waiting cap. `token` is set when the request fits at once, and then
    // the request never waited
    bool enqueue(int cls, size_t n, ticket & t, server_http_admit & token, int & status) {
        std::unique_lock<std::mutex> lk(mtx);
        if (n > pub_max_body.load(std::memory_order_relaxed)) {
            pub_max_body.store(n, std::memory_order_relaxed);
        }
        if (wait_cap > 0 && n_wait > 0 && bytes_wait + n > wait_cap) {
            status = 503;
            return false;
        }
        t.key = std::make_pair(cls, next++);
        t.n   = n;
        if (room_locked(bytes_ahead_locked(t.key), n)) {
            token = admit_locked(n);
            return true;
        }
        link_locked(t);
        return true;
    }

    // wait up to `ms` for the turn: the token once admitted, an empty one until then
    server_http_admit wait(ticket & t, int ms) {
        std::unique_lock<std::mutex> lk(mtx);
        if (!fits_locked(t)) {
            cv.wait_for(lk, std::chrono::milliseconds(ms));
        }
        if (!fits_locked(t)) {
            return server_http_admit();
        }
        unlink_locked(t);
        return admit_locked(t.n);
    }

    void cancel(ticket & t) {
        std::unique_lock<std::mutex> lk(mtx);
        if (!t.queued) {
            return;
        }
        unlink_locked(t);
        cv.notify_all();
    }

    // 1-based place among the requests waiting here, and how many wait
    void place(const ticket & t, int & pos, int & n) {
        std::unique_lock<std::mutex> lk(mtx);
        pos = 0;
        for (const ticket * w = head; w != nullptr; w = w->nxt) {
            pos++;
            if (w == &t) {
                break;
            }
        }
        n = n_wait;
    }

    // a token whose release admits the next request; an empty one and a status when the request is not admitted
    server_http_admit acquire(int cls, size_t n, const std::function<bool()> & closed, int & status) {
        ticket t;
        server_http_admit token;
        if (!enqueue(cls, n, t, token, status)) {
            return token;
        }
        while (!token) {
            token = wait(t, 250);
            if (!token && closed && closed()) {
                cancel(t);
                status = 499;
                break;
            }
        }
        return token;
    }
};

static server_http_admit_gate g_admit;

void server_http_admit::release() {
    if (!held) {
        return;
    }
    held = false;
    g_admit.release(n);
}

void server_http_req::posted() const {
    admit.release();
    if (ingest != nullptr) {
        ingest_release_slot_if(ingest, ingest_lease);
        ingest = nullptr;
    }
}

// [queue-pos] requests waiting for a seat inside the server: they are ahead of everything at the gate
static std::function<int()> g_queue_waiting;

void server_http_set_queue_waiting(std::function<int()> fn) {
    g_queue_waiting = std::move(fn);
}

void server_http_admit_stats(int & n_in, size_t & bytes_in, int & n_wait, size_t & bytes_wait) {
    std::lock_guard<std::mutex> g(g_admit.mtx);
    n_in       = g_admit.n_in;
    bytes_in   = g_admit.bytes_in;
    n_wait     = g_admit.n_wait;
    bytes_wait = g_admit.bytes_wait;
}

void server_http_admit_peaks(size_t & admit_peak_bytes, size_t & wait_peak_bytes, size_t & max_body_bytes,
                             size_t & admit_cap_bytes, size_t & wait_cap_bytes) {
    admit_peak_bytes = g_admit.pub_peak_bytes_in.load(std::memory_order_relaxed);
    wait_peak_bytes  = g_admit.pub_peak_bytes_wait.load(std::memory_order_relaxed);
    max_body_bytes   = g_admit.pub_max_body.load(std::memory_order_relaxed);
    admit_cap_bytes  = g_admit.pub_cap_bytes.load(std::memory_order_relaxed);
    wait_cap_bytes   = g_admit.pub_wait_cap.load(std::memory_order_relaxed);
}

class server_http_context::Impl {
public:
    std::vector<std::unique_ptr<httplib::Server>> servers;
    std::vector<std::string> hosts;
    std::vector<std::thread> threads; // one thread per listener
    std::unique_ptr<httplib::ThreadPool> pool; // single pool shared among all listeners
    int n_threads_http = 0;
};

class server_http_task_queue : public httplib::TaskQueue {
    httplib::ThreadPool & pool;
public:
    explicit server_http_task_queue(httplib::ThreadPool & pool) : pool(pool) {}
    bool enqueue(std::function<void()> fn) override { return pool.enqueue(std::move(fn)); }
    // note: must call join() to drain the pool
    void shutdown() override { /* no-op */ }
};

server_http_context::server_http_context()
    : pimpl(std::make_unique<Impl>())
{}

server_http_context::~server_http_context() {
    // just in case any exit paths that forget to call join()
    try {
        stop();
        join();
    } catch (const std::exception & e) {
        SRV_ERR("failed to stop HTTP server: %s\n", e.what());
    } catch (...) {
        SRV_ERR("%s", "failed to stop HTTP server\n");
    }
}

static void log_server_request(const httplib::Request & req, const httplib::Response & res) {
    // skip logging requests that are regularly sent, to avoid log spam
    if (req.path == "/health"
        || req.path == "/v1/health"
        || req.path == "/models"
        || req.path == "/v1/models"
        || req.path == "/props"
        || req.path == "/metrics"
    ) {
        return;
    }

    // reminder: this function is not covered by httplib's exception handler; if someone does more complicated stuff, think about wrapping it in try-catch

    SRV_TRC("done request: %s %s %s %d\n", req.method.c_str(), req.path.c_str(), req.remote_addr.c_str(), res.status);

    SRV_DBG("request:  %s\n", req.body.c_str());
    SRV_DBG("response: %s\n", res.body.c_str());
}

static std::string ascii_lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
    return s;
}

// true if the text is a dotted IPv4 address in 127.0.0.0/8
static bool ipv4_is_loopback(const std::string & s) {
    unsigned a, b, c, d;
    char tail;
    return std::sscanf(s.c_str(), "%u.%u.%u.%u%c", &a, &b, &c, &d, &tail) == 4 && a == 127 && b < 256 && c < 256 && d < 256;
}

// true if the address is loopback: 127.0.0.0/8, ::1 or an IPv4 mapped 127.0.0.0/8
static bool addr_is_loopback(const std::string & addr) {
    static const std::string mapped = "::ffff:";
    if (addr.compare(0, mapped.size(), mapped) == 0) {
        return ipv4_is_loopback(addr.substr(mapped.size()));
    }
    return addr == "::1" || ipv4_is_loopback(addr);
}

// the name of a Host header value, lowercase, without port and IPv6 brackets
static std::string host_name(const std::string & host) {
    if (!host.empty() && host[0] == '[') {
        const size_t end = host.find(']');
        return end == std::string::npos ? "" : ascii_lower(host.substr(1, end - 1));
    }
    return ascii_lower(host.substr(0, host.find(':')));
}

// DNS rebinding guard: a page whose own name resolves to 127.0.0.1 reaches a loopback
// connection with that name in Host, so Host names loopback or the host of an allowed origin
static bool request_host_is_allowed(const std::string & cors_origins, const httplib::Request & req) {
    if (!addr_is_loopback(req.local_addr)) {
        return true;
    }
    const std::string host = req.get_header_value("Host");
    const std::string name = host_name(host);
    // the unspecified addresses only reach this machine, e.g. curl http://0.0.0.0:8080
    if (name == "localhost" || name == "0.0.0.0" || name == "::" || addr_is_loopback(name)) {
        return true;
    }
    if (cors_origins == "localhost") {
        return false;
    }
    for (const auto & entry : string_split<std::string>(cors_origins, ',')) {
        const std::string allowed = string_strip(entry);
        const size_t sep = allowed.find("://");
        if (sep != std::string::npos && ascii_lower(allowed.substr(sep + 3)) == ascii_lower(host)) {
            return true;
        }
    }
    return false;
}

// CSRF guard when CORS is not "*"
// no ACAO header only hides the response, browsers still send simple requests (text/plain POST, no-cors GET), so reject them here
static bool request_origin_is_allowed(const std::string & cors_origins, const httplib::Request & req, bool is_frontend_path) {
    if (cors_origins == "*") {
        return true;
    }

    if (!request_host_is_allowed(cors_origins, req)) {
        return false;
    }

    const std::string origin = req.get_header_value("Origin");
    if (!origin.empty()) {
        // same-origin, e.g. UI opened via LAN address
        const std::string host = req.get_header_value("Host");
        const size_t sep = origin.find("://");
        if (!host.empty() && sep != std::string::npos && ascii_lower(origin.substr(sep + 3)) == ascii_lower(host)) {
            return true;
        }
        if (cors_origins == "localhost") {
            return false; // same-origin only, other localhost ports can be untrusted apps
        }
        for (const auto & allowed : string_split<std::string>(cors_origins, ',')) {
            if (string_strip(allowed) == origin) {
                return true;
            }
        }
        return false;
    }

    // no Origin: non-browser client or browser no-cors GET; if cross-site, only allow navigation to the UI
    const std::string site = req.get_header_value("Sec-Fetch-Site");
    if (site == "cross-site" || site == "same-site") {
        return req.method == "GET" && req.get_header_value("Sec-Fetch-Mode") == "navigate" && is_frontend_path;
    }
    return true;
}

// For Google Cloud Platform deployment compatibility
struct gcp_params {
    bool enabled;
    std::string path_health;
    std::string path_predict;
    int port;

    // Ref: https://docs.cloud.google.com/vertex-ai/docs/predictions/custom-container-requirements#aip-variables
    gcp_params() {
        enabled = getenv("AIP_MODE", "") == "PREDICTION";
        path_health = getenv("AIP_HEALTH_ROUTE", "", true); // default: using the route defined in server.cpp
        path_predict = getenv("AIP_PREDICT_ROUTE", "/predict", true);
        port = std::stoi(getenv("AIP_HTTP_PORT", "8080"));
    }

    static std::string getenv(const char * name, const std::string & default_value, bool ensure_leading_slash = false) {
        const auto * value = std::getenv(name);
        if (value == nullptr || value[0] == '\0') {
            return default_value;
        }
        std::string val = value;
        if (ensure_leading_slash && !val.empty() && val[0] != '/') {
            val.insert(val.begin(), '/');
        }
        return val;
    }
};

bool server_http_context::init(const common_params & params) {
    const gcp_params gcp;

    path_prefix = params.api_prefix;
    port = params.port;

    if (gcp.enabled) {
        SRV_TRC("Google Cloud Platform compat: health route = %s, predict route = %s, port = %d\n", gcp.path_health.c_str(), gcp.path_predict.c_str(), gcp.port);

        if (port != gcp.port) {
            SRV_WRN("Google Cloud Platform compat: overriding server port %d with AIP_HTTP_PORT %d\n", port, gcp.port);
        }

        port = gcp.port;
    }

    pimpl->hosts = params.hostnames;
    size_t n_tcp_hosts = 0;
    for (const auto & host : pimpl->hosts) {
        if (!string_ends_with(host, ".sock")) {
            n_tcp_hosts++;
        }
    }
    if (port == 0 && n_tcp_hosts > 1) {
        SRV_ERR("%s", "--port 0 is not supported with multiple TCP addresses\n");
        return false;
    }
    for (size_t i = 0; i < pimpl->hosts.size(); ++i) {
        pimpl->servers.emplace_back();
        if (!init_listener(params)) {
            return false;
        }
        // with multiple TCP addresses, [::] must not also claim 0.0.0.0
        if (n_tcp_hosts > 1) {
            pimpl->servers.back()->set_ipv6_v6only(true);
        }
    }

    pimpl->n_threads_http = params.n_threads_http;
    if (pimpl->n_threads_http < 1) {
        // +4 threads for monitoring, health and MCP.
        pimpl->n_threads_http = std::max(params.n_parallel + 4, static_cast<int32_t>(std::thread::hardware_concurrency() - 1));
    }
    SRV_TRC("using %d threads for HTTP server\n", pimpl->n_threads_http);

    {
        std::lock_guard<std::mutex> g(g_admit.mtx);
        g_admit.on        = params.http_admit != 0;
        g_admit.cap       = std::max(0, params.http_admit);
        g_admit.cap_bytes = (size_t) std::max(0, params.http_admit_mib) << 20;
        g_admit.wait_cap  = (size_t) std::max(0, params.http_wait_mib) << 20;
        g_admit.pub_cap_bytes.store(g_admit.cap_bytes, std::memory_order_relaxed);
        g_admit.pub_wait_cap.store(g_admit.wait_cap, std::memory_order_relaxed);
    }
    if (g_admit.on) {
        SRV_INF("[admit] %d MiB of request bodies resident at once%s, waiting bodies capped at %d MiB\n",
                params.http_admit_mib,
                g_admit.cap > 0 ? string_format(", at most %d requests", g_admit.cap).c_str() : "",
                params.http_wait_mib);
    }
    return true;
}

bool server_http_context::init_listener(const common_params & params) {
    auto & srv = pimpl->servers.back();

#ifdef CPPHTTPLIB_OPENSSL_SUPPORT
    if (!params.ssl_file_key.empty() && !params.ssl_file_cert.empty()) {
        SRV_TRC("running with SSL: key = %s, cert = %s\n", params.ssl_file_key.c_str(), params.ssl_file_cert.c_str());
        srv = std::make_unique<httplib::SSLServer>(
            params.ssl_file_cert.c_str(), params.ssl_file_key.c_str()
        );
        is_ssl = true;
    } else {
        SRV_TRC("%s", "running without SSL\n");
        srv = std::make_unique<httplib::Server>();
    }
#else
    if (params.ssl_file_key != "" && params.ssl_file_cert != "") {
        SRV_ERR("%s", "the server is built without SSL support\n");
        return false;
    }
    srv.reset(new httplib::Server());
#endif

    srv->set_default_headers({{"Server", "llama.cpp"}});
    // srv->set_logger(log_server_request); // TODO @ngxson : this is too spamy, no very useful; improve it in the future
    srv->set_exception_handler([](const httplib::Request &, httplib::Response & res, const std::exception_ptr & ep) {
        // this is fail-safe; exceptions should already handled by `ex_wrapper`

        std::string message;
        try {
            std::rethrow_exception(ep);
        } catch (const std::exception & e) {
            message = e.what();
        } catch (...) {
            message = "Unknown Exception";
        }

        res.status = 500;
        res.set_content(message, "text/plain");
        SRV_ERR("got exception: %s\n", message.c_str());
    });

    srv->set_error_handler([](const httplib::Request &, httplib::Response & res) {
        if (res.status == 404) {
            res.set_content(
                safe_json_to_str(json {
                    {"error", {
                        {"message", "File Not Found"},
                        {"type", "not_found_error"},
                        {"code", 404}
                    }}
                }),
                "application/json; charset=utf-8"
            );
        }
        // for other error codes, we skip processing here because it's already done by res->error()
    });

    // set timeouts and change hostname and port
    srv->set_read_timeout (params.timeout_read);
    srv->set_write_timeout(params.timeout_write);
    srv->set_socket_options([reuse_port = params.reuse_port](const socket_t sock) {
        httplib::set_socket_opt(sock, SOL_SOCKET, SO_REUSEADDR, 1);
        if (reuse_port) {
#ifdef SO_REUSEPORT
            httplib::set_socket_opt(sock, SOL_SOCKET, SO_REUSEPORT, 1);
#else
            SRV_WRN("%s", "SO_REUSEPORT is not supported\n");
#endif
        }
    });

    if (params.api_keys.size() == 1) {
        const auto key = params.api_keys[0];
        const std::string substr = key.substr(std::max(static_cast<int>(key.length() - 4), 0));
        SRV_TRC("api_keys: ****%s\n", substr.c_str());
    } else if (params.api_keys.size() > 1) {
        SRV_TRC("api_keys: %zu keys loaded\n", params.api_keys.size());
    }

    //
    // Middlewares
    //

    // Frontend paths - all embedded UI assets
    static const std::unordered_set<std::string> frontend_paths = []() {
        std::unordered_set<std::string> paths { "/" };
        for (const llama_ui_asset & a : llama_ui_get_assets()) {
            paths.insert("/" + a.name);
        }
        return paths;
    }();

    // Public endpoints - API routes plus all embedded UI assets
    static const std::unordered_set<std::string> get_public_endpoints = []() {
        std::unordered_set<std::string> endpoints {
            "/health",
            "/v1/health",
        };
        endpoints.insert(frontend_paths.begin(), frontend_paths.end());
        return endpoints;
    }();

    auto middleware_validate_api_key = [api_keys = params.api_keys](const httplib::Request & req, httplib::Response & res) {
        // If API key is not set, skip validation
        if (api_keys.empty()) {
            return true;
        }

        // If path is public or a UI asset, skip validation
        if (get_public_endpoints.count(req.path)) {
            return true;
        }

        // Check for API key in the Authorization header
        std::string req_api_key = req.get_header_value("Authorization");
        if (req_api_key.empty()) {
            // retry with anthropic header
            req_api_key = req.get_header_value("X-Api-Key");
        }

        // remove the "Bearer " prefix if needed
        static std::string prefix = "Bearer ";
        if (req_api_key.substr(0, prefix.size()) == prefix) {
            req_api_key = req_api_key.substr(prefix.size());
        }

        // validate the API key
        if (std::find(api_keys.begin(), api_keys.end(), req_api_key) != api_keys.end()) {
            return true; // API key is valid
        }

        // API key is invalid or not provided
        res.status = 401;
        res.set_content(
            safe_json_to_str(json {
                {"error", {
                    {"message", "Invalid API Key"},
                    {"type", "authentication_error"},
                    {"code", 401}
                }}
            }),
            "application/json; charset=utf-8"
        );

        SRV_WRN("%s", "unauthorized: Invalid API Key\n");

        return false;
    };

    auto middleware_server_state = [this](const httplib::Request & req, httplib::Response & res) {
        if (!is_ready.load()) {
            if (frontend_paths.count(req.path)) {
                return true; // frontend asset, allow it to load and show "loading"
            }
            if (req.path == "/models/sse") {
                return true; // reports the download and loading progress
            }
            // no endpoints are allowed to be accessed when the server is not ready
            // this is to prevent any data races or inconsistent states
            res.status = 503;
            res.set_content(
                safe_json_to_str(json {
                    {"error", {
                        {"message", "Loading model"},
                        {"type", "unavailable_error"},
                        {"code", 503}
                    }}
                }),
                "application/json; charset=utf-8"
            );
            return false;
        }
        return true;
    };

    // [drain] a draining server takes no new work: every POST is answered at once, before its body is read, except
    // the exempt paths
    auto middleware_draining = [this](const httplib::Request & req, httplib::Response & res) {
        if (req.method != "POST" || !draining.load(std::memory_order_relaxed) || drain_exempt.count(req.path) != 0) {
            return false;
        }
        n_drain_refused.fetch_add(1, std::memory_order_relaxed);
        res.status = 503;
        res.set_content(
            safe_json_to_str(json {
                {"error", {
                    {"message", "server is shutting down"},
                    {"type", "unavailable_error"},
                    {"code", 503}
                }}
            }),
            "application/json; charset=utf-8"
        );
        return true;
    };

    // a router child has no API key; the router strips the browser headers, so only a browser sends them here
    const bool managed_by_router = std::getenv(SERVER_ENV_ROUTER_PORT) != nullptr;

    // register server middlewares
    srv->set_pre_routing_handler([&params, managed_by_router, middleware_validate_api_key, middleware_server_state, middleware_draining](const httplib::Request & req, httplib::Response & res) {
        if (req.method == "POST") {
            auto acct = server_req_metrics_http_begin();
            res.user_data.set("llamacpp_req_account", req_account_guard(std::move(acct)));
        }
        if (managed_by_router && (req.has_header("Origin") || req.has_header("Sec-Fetch-Site") || req.has_header("Sec-Fetch-Mode"))) {
            SRV_WRN("rejected browser request on router child: %s %s\n", req.method.c_str(), req.path.c_str());
            res.status = 403;
            res.set_content(
                safe_json_to_str(json {
                    {"error", {
                        {"message", "Browser requests must go through the router"},
                        {"type", "permission_error"},
                        {"code", 403}
                    }}
                }),
                "application/json; charset=utf-8"
            );
            return httplib::Server::HandlerResponse::Handled;
        }
        if (params.cors_origins == "*") {
            // any origin: with credentials the header can't be "*", so the request's own origin is echoed back
            res.set_header("Access-Control-Allow-Origin", params.cors_credentials ? req.get_header_value("Origin") : "*");
        } else if (params.cors_origins == "localhost") {
            // special case: same-origin only, no CORS header needed
        } else {
            // a list of origins: the header takes one origin, never the list, so the request's
            // own origin is echoed back when it is one of them, and left out otherwise
            const std::string origin = req.get_header_value("Origin");
            for (const auto & allowed : string_split<std::string>(params.cors_origins, ',')) {
                if (!origin.empty() && string_strip(allowed) == origin) {
                    res.set_header("Access-Control-Allow-Origin", origin);
                    res.set_header("Vary", "Origin");
                    break;
                }
            }
        }
        // If this is OPTIONS request, skip validation because browsers don't include Authorization header
        if (req.method == "OPTIONS") {
            res.set_header("Access-Control-Allow-Credentials", params.cors_credentials ? "true" : "false");
            res.set_header("Access-Control-Allow-Methods",     params.cors_methods);
            res.set_header("Access-Control-Allow-Headers",     params.cors_headers);
            res.set_content("", "text/html"); // blank response, no data
            return httplib::Server::HandlerResponse::Handled; // skip further processing
        }
        if (!request_origin_is_allowed(params.cors_origins, req, frontend_paths.count(req.path) > 0)) {
            SRV_WRN("(CORS) rejected cross-origin request: %s %s, host = '%s', origin = '%s', sec-fetch-site = '%s'\n",
                    req.method.c_str(), req.path.c_str(), req.get_header_value("Host").c_str(),
                    req.get_header_value("Origin").c_str(), req.get_header_value("Sec-Fetch-Site").c_str());
            res.status = 403;
            res.set_content(
                safe_json_to_str(json {
                    {"error", {
                        {"message", "Cross-origin request not allowed (see --cors-origins)"},
                        {"type", "permission_error"},
                        {"code", 403}
                    }}
                }),
                "application/json; charset=utf-8"
            );
            return httplib::Server::HandlerResponse::Handled;
        }
        if (!middleware_server_state(req, res)) {
            return httplib::Server::HandlerResponse::Handled;
        }
        if (!middleware_validate_api_key(req, res)) {
            return httplib::Server::HandlerResponse::Handled;
        }
        if (middleware_draining(req, res)) {
            return httplib::Server::HandlerResponse::Handled;
        }
        return httplib::Server::HandlerResponse::Unhandled;
    });

    srv->new_task_queue = [this] {
        return new server_http_task_queue(*pimpl->pool);
    };

    //
    // Llama Chat setup
    //

    // Use new `params.ui` field (backed by old `params.webui` for compat)
    if (!params.ui) {
        SRV_INF("%s", "The UI is disabled\n");
        SRV_INF("%s", "Use --ui/--no-ui (or deprecated --webui/--no-webui) to enable/disable\n");
    } else {
        // register static assets routes
        if (!params.public_path.empty()) {
            // Set the base directory for serving static files
            if (const auto is_found = srv->set_mount_point(params.api_prefix + "/", params.public_path); !is_found) {
                SRV_ERR("static assets path not found: %s\n", params.public_path.c_str());
                return false;
            }
        } else {
#if defined(LLAMA_UI_HAS_ASSETS)
            static auto handle_gzip_header = [](const httplib::Request & req, httplib::Response & res) {
                if (!llama_ui_use_gzip()) {
                    // no gzip build, skip
                    return true;
                }
                if (req.get_header_value("Accept-Encoding").find("gzip") == std::string::npos) {
                    res.status = 415; // unsupported media type
                    res.set_content("Error: gzip is not supported by this browser", "text/plain");
                    return false;
                } else {
                    res.set_header("Content-Encoding", "gzip");
                }
                return true;
            };

            // Hashed assets never change under a given name, so they can be cached forever.
            // `index.html` is the exception: its name is stable while its contents change on
            // every build, and it is what names the hashed asset versions the UI loads.
            static constexpr auto cache_immutable  = "public, max-age=31536000, immutable";
            static constexpr auto cache_revalidate = "no-cache";

            // Serves an asset with ETag/304 handling, under the given caching policy.
            auto serve_asset_cached = [](const std::string & name, bool isolation, const char * cache_control) {
                return [name, isolation, cache_control](const httplib::Request & req, httplib::Response & res) {
                    if (!handle_gzip_header(req, res)) {
                        return true; // returns error message
                    }
                    const llama_ui_asset * a = llama_ui_find_asset(name);
                    if (!a) { res.status = 404; return false; }
                    res.set_header("ETag", a->etag);
                    if (const std::string & inm = req.get_header_value("If-None-Match");
                        !inm.empty() && (inm == a->etag || inm == std::string("W/") + a->etag)) {
                        res.status = 304;
                        return false;
                    }
                    if (isolation) {
                        // credentialless, not require-corp: remote images such as MCP server icons
                        // load straight from their host, without credentials
                        res.set_header("Cross-Origin-Embedder-Policy", "credentialless");
                        res.set_header("Cross-Origin-Opener-Policy",   "same-origin");
                    }
                    res.set_header("Cache-Control", cache_control);
                    res.set_content(reinterpret_cast<const char*>(a->data), a->size, a->type.c_str());
                    return false;
                };
            };

            auto serve_asset_nocache = [](const std::string & name) {
                return [name](const httplib::Request & req, httplib::Response & res) {
                    if (!handle_gzip_header(req, res)) {
                        return true; // returns error message
                    }
                    const llama_ui_asset * a = llama_ui_find_asset(name);
                    if (!a) {
                        res.status = 404;
                        return false;
                    }
                    res.set_header("Cache-Control", "no-cache");
                    res.set_content(reinterpret_cast<const char*>(a->data), a->size, a->type.c_str());
                    return false;
                };
            };

            // main index file -- revalidated, so a new build is picked up on the next load
            srv->Get(params.api_prefix + "/",           serve_asset_cached("index.html", true, cache_revalidate));
            srv->Get(params.api_prefix + "/index.html", serve_asset_cached("index.html", true, cache_revalidate));

            // All remaining assets registered directly from the embedded asset table.
            // PWA revalidation files (service workers, manifest, version.json) use no-cache;
            // everything else is immutable.
            static const std::unordered_set<std::string> no_cache_names = {
                "service-worker.js",
                "sw.js",
                "manifest.webmanifest",
                "_app/version.json",
                "build.json"
            };

            for (const auto & a : llama_ui_get_assets()) {
                if (a.name == "index.html") continue;  // served at "/" and "/index.html" above
                if (no_cache_names.count(a.name)) {
                    SRV_DBG("serve nocache for %s\n", a.name.c_str());
                    srv->Get(params.api_prefix + "/" + a.name, serve_asset_nocache(a.name));
                } else {
                    srv->Get(params.api_prefix + "/" + a.name, serve_asset_cached(a.name, false, cache_immutable));
                }
            }

#endif
        }
    }

    // a browser that used the built-in UI keeps its service worker, so it shows the old UI even after the UI is replaced or disabled
    // answer the worker's update check with a worker that removes itself; a worker file in public_path is served first
    // sw.js is the worker path of older UI builds, service-worker.js the current one
    if (!params.ui || !params.public_path.empty()) {
        const auto serve_sw_remove = [](const httplib::Request &, httplib::Response & res) {
            static constexpr const char * sw_remove_js = R"(
self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', (e) => e.waitUntil((async () => {
    await self.registration.unregister();
    for (const key of await caches.keys()) await caches.delete(key);
    for (const c of await self.clients.matchAll({ type: 'window' })) c.navigate(c.url);
})()));
)";
            res.set_header("Cache-Control", "no-cache");
            res.set_content(sw_remove_js, "application/javascript");
        };
        srv->Get(params.api_prefix + "/sw.js", serve_sw_remove);
        srv->Get(params.api_prefix + "/service-worker.js", serve_sw_remove);
    }
    return true;
}

bool server_http_context::start() {
    // Bind and listen

    listening_addresses.clear();
    for (size_t i = 0; i < pimpl->servers.size(); ++i) {
        const auto & srv = pimpl->servers[i];
        const auto & host = pimpl->hosts[i];
        const bool is_sock = string_ends_with(host, ".sock");
        bool was_bound;
        if (is_sock) {
            SRV_TRC("%s", "setting address family to AF_UNIX\n");
            srv->set_address_family(AF_UNIX);
            // AF_UNIX ignores the port, but bind_to_port requires a nonzero value.
            was_bound = srv->bind_to_port(host, 8080);
        } else if (port == 0) {
            const auto bound_port = srv->bind_to_any_port(host);
            was_bound = bound_port >= 0;
            if (was_bound) {
                port = bound_port;
            }
        } else {
            was_bound = srv->bind_to_port(host, port);
        }
        if (!was_bound) {
            SRV_ERR("couldn't bind HTTP server socket, hostname: %s, port: %d\n", host.c_str(), port);
            stop();
            listening_addresses.clear();
            return false;
        }
        std::string display_host = common_http_format_host(host);
        if (host == "127.0.0.1" || host == "::1") {
            std::vector<std::string> addrs;
            httplib::hosted_at("localhost", addrs);
            if (std::find(addrs.begin(), addrs.end(), host) != addrs.end()) {
                display_host = "localhost";
            }
        }
        listening_addresses.push_back(is_sock ? string_format("unix://%s", host.c_str())
                                              : string_format("%s://%s:%d", is_ssl ? "https" : "http", display_host.c_str(), port));
    }

    // n_threads_http fixed threads (always alive), plus up to 1024 dynamic threads destroyed after each request
    // ref: https://github.com/yhirose/cpp-httplib/pull/2368
    pimpl->pool = std::make_unique<httplib::ThreadPool>(pimpl->n_threads_http, pimpl->n_threads_http + 1024);
    for (size_t i = 0; i < pimpl->servers.size(); ++i) {
        const auto & srv = pimpl->servers[i];
        pimpl->threads.emplace_back([srv = srv.get(), addr = listening_addresses[i]] {
            if (!srv->listen_after_bind()) {
                SRV_ERR("listener on %s stopped unexpectedly\n", addr.c_str());
            }
        });
        srv->wait_until_ready();
        if (!srv->is_running()) {
            SRV_ERR("couldn't start HTTP listener on %s\n", listening_addresses[i].c_str());
            stop();
            join();
            listening_addresses.clear();
            return false;
        }
    }
    return true;
}

void server_http_context::stop() const {
    for (const auto & srv : pimpl->servers) {
        if (srv) {
            srv->stop();
        }
    }
}

void server_http_context::join() {
    for (auto & thread : pimpl->threads) {
        if (thread.joinable()) {
            thread.join();
        }
    }
    // Queued requests still refer to their servers until the workers finish.
    if (pimpl->pool) {
        pimpl->pool->shutdown();
        pimpl->pool.reset();
    }
}

static void set_headers(httplib::Response & res, const std::map<std::string, std::string> & headers) {
    for (const auto & [key, value] : headers) {
        res.set_header(key, value);
    }
}

// percent-decode a path component (%XX). path params arrive raw from httplib, unlike query
// params, so a conv id like "conv::model" sent as "conv%3A%3Amodel" must be decoded here to
// match the value the client put in the X-Conversation-Id header
static std::string decode_path_component(const std::string & in) {
    std::string out;
    out.reserve(in.size());
    for (size_t i = 0; i < in.size(); i++) {
        if (in[i] == '%' && i + 2 < in.size()) {
            auto hex = [](char c) -> int {
                if (c >= '0' && c <= '9') return c - '0';
                if (c >= 'a' && c <= 'f') return c - 'a' + 10;
                if (c >= 'A' && c <= 'F') return c - 'A' + 10;
                return -1;
            };
            int hi = hex(in[i + 1]);
            int lo = hex(in[i + 2]);
            if (hi >= 0 && lo >= 0) {
                out.push_back(char((hi << 4) | lo));
                i += 2;
                continue;
            }
        }
        out.push_back(in[i]);
    }
    return out;
}

static std::map<std::string, std::string> get_params(const httplib::Request & req) {
    std::map<std::string, std::string> params;
    for (const auto & [key, value] : req.params) {
        params[key] = value;
    }
    for (const auto & [key, value] : req.path_params) {
        params[key] = decode_path_component(value);
    }
    return params;
}

static std::map<std::string, std::string> get_headers(const httplib::Request & req) {
    std::map<std::string, std::string> headers;
    for (const auto & [key, value] : req.headers) {
        headers[key] = value;
    }
    return headers;
}

static std::string build_query_string(const httplib::Request & req) {
    std::string qs;
    for (const auto & [key, value] : req.params) {
        if (!qs.empty()) {
            qs += '&';
        }
        qs += httplib::encode_query_component(key) + "=" + httplib::encode_query_component(value);
    }
    return qs;
}

// using unique_ptr for request to allow safe capturing in lambdas
using server_http_req_ptr = std::unique_ptr<server_http_req>;

static void process_handler_response(server_http_req_ptr && request, server_http_res_ptr & response, httplib::Response & res) {
    if (response->is_stream()) {
        res.status = response->status;
        // Tell Nginx to not buffer any streamed response
        response->headers["X-Accel-Buffering"] = "no";
        set_headers(res, response->headers);
        const std::string content_type = response->content_type;
        // convert to shared_ptr as both chunked_content_provider() and on_complete() need to use it
        std::shared_ptr<server_http_req> q_ptr = std::move(request);
        std::shared_ptr<server_http_res> r_ptr = std::move(response);

        const auto chunked_content_provider = [response = r_ptr](size_t, httplib::DataSink & sink) -> bool {
            // one buffer per HTTP worker, reused for every chunk of every stream it serves
            static thread_local std::string chunk;
            chunk.clear();
            if (chunk.capacity() > (4u << 20)) {
                chunk.shrink_to_fit();
            }
            const bool has_next = response->next(chunk);
            if (!chunk.empty()) {
                if (!sink.write(chunk.data(), chunk.size())) {
                    return false;
                }
                SRV_DBG("http: streamed chunk: %s\n", chunk.c_str());
            }
            if (!has_next) {
                sink.done();
                SRV_DBG("%s", "http: stream ended\n");
            }
            return true;
        };
        const auto on_complete = [request = q_ptr, response = r_ptr](bool) mutable {
            response->on_complete();
            response.reset();
            request.reset();
        };
        res.set_chunked_content_provider(content_type, chunked_content_provider, on_complete);
    } else {
        res.status = response->status;
        set_headers(res, response->headers);
        res.set_content(response->data, response->content_type);
        response->on_complete();
    }
}

void server_http_context::get(const std::string & path, const server_http_context::handler_t & handler) const {
    handlers.emplace(path, handler);
    auto callback = [handler](const httplib::Request & req, httplib::Response & res) {
        server_http_req_ptr request = std::make_unique<server_http_req>(server_http_req{
            get_params(req),
            get_headers(req),
            req.path,
            build_query_string(req),
            req.body,
            {},
            request_stop(req.is_connection_closed)
        });
        request->shutdown_watch = server_shutdown_request_begin(request->path);
        server_http_res_ptr response = handler(*request);
        process_handler_response(std::move(request), response, res);
    };
    const std::string full_path = path_prefix + path;
    for (const auto & srv : pimpl->servers) {
        srv->Get(full_path, callback);
    }
}

static int request_class(const httplib::Request & req) {
    int cls = 0;
    for (const auto & [key, value] : req.headers) {
        std::string k = key, v = value;
        std::transform(k.begin(), k.end(), k.begin(), [](unsigned char c) { return (char) std::tolower(c); });
        std::transform(v.begin(), v.end(), v.begin(), [](unsigned char c) { return (char) std::tolower(c); });
        if (k == "x-llama-priority" && (v == "batch" || v == "background")) {
            cls = 1;
        }
    }
    return cls;
}

static void set_admit_refusal(httplib::Response & res, int status) {
    res.status = status;
    res.set_header("Retry-After", "5");
    res.set_content(safe_json_to_str(json {
        {"error", {
            {"message", status == 503 ? "too many request bytes waiting (see --http-wait-mib)" : "client gone"},
            {"type", "unavailable_error"},
            {"code", status}
        }}
    }), "application/json; charset=utf-8");
}

// test hook (LLAMA_SERVER_TEST_INGEST_THROW=N): throw once per count from the ingest receive path, after a
// request took its ring slot and the conversation lock, to test what a throw leaves behind. Off by default
static void ingest_test_after_acquire() {
    static std::atomic<int> left = [] {
        const char * e = getenv("LLAMA_SERVER_TEST_INGEST_THROW");
        return e != nullptr ? atoi(e) : 0;
    }();
    if (left.load() > 0 && left.fetch_sub(1) > 0) {
        throw std::runtime_error("ingest test throw");
    }
}

// run the handler on an admitted body (with ingest, in the slot's ring); a form is translated first
static void run_handler(const server_http_context::handler_t & handler, const httplib::Request & req,
                        std::string body, std::map<std::string, uploaded_file> files, server_http_admit admit,
                        ingest_slot * slot, int64_t t_arrive_us, server_http_req_ptr & request,
                        server_http_res_ptr & response) {
    // RAII: a throw below (the request's allocations, the handler) gives the slot back with its conversation
    // lock; the explicit release after the handler stays, so a streaming response never holds the ring
    ingest_slot_guard slot_guard(slot);
    server_req_metrics_handler_start();
    if (slot == nullptr && req.is_multipart_form_data()) {
        // translate text fields to a JSON object and use it as the body
        json form_json = json::object();
        for (const auto & [key, field] : req.form.fields) {
            if (form_json.contains(key)) {
                // if the key already exists, convert it to an array
                if (!form_json[key].is_array()) {
                    json existing_value = form_json[key];
                    form_json[key] = json::array({existing_value});
                }
                form_json[key].push_back(field.content);
            } else {
                form_json[key] = field.content;
            }
        }
        body = form_json.dump();

        // populate files from multipart form
        for (const auto & [key, file] : req.form.files) {
            files[key] = uploaded_file{
                raw_buffer(file.content.begin(), file.content.end()),
                file.filename,
                file.content_type,
            };
        }
    }

    const int64_t t_gate_us = admit ? std::max<int64_t>(0, admit.t_admit_us - t_arrive_us) : 0;
    request = std::make_unique<server_http_req>(server_http_req{
        get_params(req),
        get_headers(req),
        req.path,
        build_query_string(req),
        std::move(body),
        std::move(files),
        request_stop(req.is_connection_closed),
        std::move(admit)
    });
    request->shutdown_watch = server_shutdown_request_begin(request->path);
    const uint64_t lease = slot_guard.lease;
    request->ingest       = slot_guard.get();
    request->ingest_lease = lease;
    request->t_arrive_us  = t_arrive_us;
    request->t_gate_us    = t_gate_us;
    // [media-store] a request waiting for room for its media stops waiting when its client goes or the stop starts
    struct closed_scope {
        explicit closed_scope(const std::function<bool()> * fn) { server_media_set_closed(fn); }
        ~closed_scope() { server_media_set_closed(nullptr); }
    } closed(&request->should_stop);
    response = handler(*request);
    // the handler is done with the ring and the conversation (it may have let them go already); the response
    // may stream on without them
    request->ingest = nullptr;
    slot_guard.release();
    request->admit.release();
    // a stream outlives the handler; its raw body is not read again
    if (response && response->is_stream()) {
        std::string().swap(request->body);
    }
}

static bool wants_event_stream(const httplib::Request & req) {
    return req.get_header_value("Accept").find("text/event-stream") != std::string::npos;
}

static void sse_error_event(std::string & out, int code, const std::string & message) {
    out += "data: ";
    out += safe_json_to_str(json {{"error", {{"code", code}, {"message", message}, {"type", "invalid_request_error"}}}});
    out += "\n\n";
}

// [queue-pos] a request that asked for an event stream and has to wait at the gate: the headers go out now, the
// wait is told as `: queued N/M` comments, and the handler runs when the gate admits it. Its body is held, counted
// as waiting bytes, as on the plain path
struct gate_stream {
    const server_http_context::handler_t * handler = nullptr;
    const httplib::Request *               req     = nullptr;
    std::string                            body;
    bool                                   use_ring = false;
    server_http_admit_gate::ticket         t;
    server_http_admit                      admit;
    int64_t                                t_arrive_us = 0;
    server_http_req_ptr                    inner_req;
    server_http_res_ptr                    inner_res;
    bool    streaming = false;   // the handler answered with a stream, which is forwarded from here
    bool    seated    = false;   // the handler's stream did not say `: seated` itself
    int     pos       = 0;
    int     depth     = 0;
    int64_t t_sent_ms = 0;

    ~gate_stream() {
        g_admit.cancel(t);
        if (inner_res) {
            inner_res->on_complete();
        }
    }

    void place(int & p, int & d) {
        int gp = 0, gn = 0;
        g_admit.place(t, gp, gn);
        const int ahead = g_queue_waiting ? g_queue_waiting() : 0;
        p = ahead + gp;
        d = ahead + gn;
    }

    // the body goes into an ingest ring as it would have from the socket
    ingest_slot * fill_ring() {
        ingest_slot_guard guard(ingest_acquire_slot(request_stop(req->is_connection_closed)));
        if (!guard) {
            return nullptr;
        }
        ingest_slot * slot = guard.get();
        ingest_request & ir = slot->req;
        ir.key = req->get_header_value("X-Session-Id");
        ingest_conv * conv = ingest_find_conv(ir.key, ir.conv_lock);
        ingest_test_after_acquire();
        ir.begin(&slot->ring, body.size(), conv);
        for (size_t off = 0; off < body.size(); off += 64u << 10) {
            const size_t len = std::min<size_t>(64u << 10, body.size() - off);
            slot->ring.write(body.data() + off, len);
            ir.size += len;
            ir.on_bytes();
        }
        ir.finish();
        std::string().swap(body);
        // next() takes the ownership with its own backstop guard
        return guard.dismiss();
    }

    bool next(std::string & out) {
        if (streaming) {
            if (seated) {
                seated = false;
                out += ": seated\n\n";
            }
            static thread_local std::string chunk;
            chunk.clear();
            const bool more = inner_res->next(chunk);
            out += chunk;
            return more;
        }
        if (!admit) {
            admit = g_admit.wait(t, 250);
        }
        if (!admit) {
            if (req->is_connection_closed() || server_shutdown_stopping()) {
                return false;
            }
            int p = 0, d = 0;
            place(p, d);
            const int64_t now = ggml_time_ms();
            if (p != pos || d != depth || now - t_sent_ms >= 5000) {
                pos       = p;
                depth     = d;
                t_sent_ms = now;
                char buf[64];
                const int n = snprintf(buf, sizeof(buf), ": queued %d/%d\n\n", p, d);
                out.append(buf, std::min<size_t>((size_t) std::max(n, 0), sizeof(buf) - 1));
            }
            return true;
        }

        ingest_slot * slot = nullptr;
        if (use_ring) {
            slot = fill_ring();
            if (slot == nullptr) {
                sse_error_event(out, 499, "client gone");
                return false;
            }
        }
        // run_handler releases the slot itself; this guard only covers a throw before its own one
        const ingest_slot_guard backstop(slot);
        run_handler(*handler, *req, use_ring ? std::string() : std::move(body), {}, std::move(admit), slot,
                    t_arrive_us, inner_req, inner_res);
        if (inner_res->is_stream()) {
            streaming = true;
            seated    = inner_res->headers.find("X-Llama-Queue-Position") == inner_res->headers.end();
            return true;
        }
        if (inner_res->status == 200) {
            sse_error_event(out, 400, "stream expected: the request sent Accept: text/event-stream without \"stream\": true");
        } else {
            // the headers said 200 already: the error object carries the status the request would have had
            json err;
            try {
                err = json::parse(inner_res->data);
            } catch (const std::exception &) {
                err = json();
            }
            if (err.is_object() && err.contains("error") && err.at("error").is_object()) {
                err["error"]["status"] = inner_res->status;
                out += "data: " + safe_json_to_str(err);
            } else {
                out += "data: " + inner_res->data;
            }
            out += "\n\n";
        }
        return false;
    }
};

// the body is in hand or about to be read; `n_body` is its declared size. True when the request went into a gate
// stream; `admit` is set when it was admitted at once, and the caller goes on as before
static bool gate_or_stream(const server_http_context::handler_t & handler, const httplib::Request & req,
                           httplib::Response & res, size_t n_body, server_http_admit & admit,
                           const std::function<bool(std::string &)> & read_body, std::string * body, bool use_ring,
                           const server_http_context::handler_t * precheck, int64_t t_arrive_us) {
    int status = 0;
    if (!wants_event_stream(req) || req.is_multipart_form_data()) {
        admit = g_admit.acquire(request_class(req), n_body, request_stop(req.is_connection_closed), status);
        if (!admit) {
            set_admit_refusal(res, status);
        }
        return false;
    }
    auto st = std::make_shared<gate_stream>();
    if (!g_admit.enqueue(request_class(req), n_body, st->t, admit, status)) {
        set_admit_refusal(res, status);
        return false;
    }
    if (admit) {
        return false;   // its turn at once: no early headers, the request runs as before
    }
    if (body != nullptr) {
        st->body = std::move(*body);
    } else if (!read_body(st->body)) {
        res.status = 400;
        return true;
    }
    // a refusal the body earns by itself is answered now, with its own status: past the headers below it could only
    // be an event inside a 200
    if (precheck != nullptr && *precheck) {
        server_http_req_ptr pre = std::make_unique<server_http_req>(server_http_req{
            get_params(req),
            get_headers(req),
            req.path,
            build_query_string(req),
            std::move(st->body),
            {},
            request_stop(req.is_connection_closed),
            {}
        });
        pre->shutdown_watch = server_shutdown_request_begin(pre->path);
        server_http_res_ptr refused = (*precheck)(*pre);
        if (refused) {
            process_handler_response(std::move(pre), refused, res);
            return true;   // st goes with this scope, and its ticket with it
        }
        st->body = std::move(pre->body);
    }
    st->handler     = &handler;
    st->req         = &req;
    st->use_ring    = use_ring;
    st->t_arrive_us = t_arrive_us;
    st->place(st->pos, st->depth);
    st->t_sent_ms = ggml_time_ms();
    res.status = 200;
    res.set_header("X-Accel-Buffering", "no");
    res.set_header("X-Llama-Queue-Position", std::to_string(st->pos));
    res.set_header("X-Llama-Queue-Depth", std::to_string(st->depth));
    std::string first = ": queued " + std::to_string(st->pos) + "/" + std::to_string(st->depth) + "\n\n";
    res.set_chunked_content_provider("text/event-stream",
        [st, first = std::move(first)](size_t, httplib::DataSink & sink) mutable -> bool {
            static thread_local std::string out;
            out.clear();
            bool more = true;
            if (!first.empty()) {
                out.swap(first);
            } else {
                more = st->next(out);
            }
            if (!out.empty() && !sink.write(out.data(), out.size())) {
                return false;
            }
            if (!more) {
                sink.done();
            }
            return true;
        },
        [st](bool) mutable { st.reset(); });
    SRV_DBG("[queue-pos] a stream waits at the admission gate at %d/%d: headers sent\n", st->pos, st->depth);
    return true;
}

// the body is in hand (or, with ingest, in the slot's ring): admit, translate a form, run the handler
static void post_body(const server_http_context::handler_t & handler, const httplib::Request & req,
                      httplib::Response & res, std::string body, std::map<std::string, uploaded_file> files,
                      server_http_admit admit, size_t n_body, ingest_slot * slot,
                      const server_http_context::handler_t * precheck, int64_t t_arrive_us) {
    if (!admit && g_admit.on && n_body >= g_admit.min_body) {
        if (slot == nullptr && files.empty()) {
            if (gate_or_stream(handler, req, res, n_body, admit, {}, &body, /*use_ring*/ false, precheck,
                               t_arrive_us)) {
                return;
            }
        } else {
            int status = 0;
            admit = g_admit.acquire(request_class(req), n_body, request_stop(req.is_connection_closed), status);
            if (!admit) {
                set_admit_refusal(res, status);
            }
        }
        if (!admit) {
            return;
        }
    }

    server_http_req_ptr request;
    server_http_res_ptr response;
    run_handler(handler, req, std::move(body), std::move(files), std::move(admit), slot, t_arrive_us, request,
                response);
    process_handler_response(std::move(request), response, res);
}

void server_http_context::post(const std::string & path, const server_http_context::handler_t & handler,
                               const server_http_context::handler_t & precheck) const {
    handlers.emplace(path, handler);
    auto callback = [handler, precheck](const httplib::Request & req, httplib::Response & res) {
        const int64_t t_arrive_us = ggml_time_us();
        // the body is taken, not copied: httplib does not read it after the handler
        std::string body = std::move(const_cast<httplib::Request &>(req).body);
        const size_t n = body.size();
        post_body(handler, req, res, std::move(body), {}, {}, n, nullptr, &precheck, t_arrive_us);
    };
    const std::string full_path = path_prefix + path;
    for (const auto & srv : pimpl->servers) {
        srv->Post(full_path, callback);
    }
}

void server_http_context::post_ingest(const std::string & path, const server_http_context::handler_t & handler,
                                      const server_http_context::handler_t & precheck) const {
    if (!ingest_get_config().enabled) {
        post(path, handler, precheck);
        return;
    }
    handlers.emplace(path, handler);
    // [ingest] the body goes from the socket into a fixed ring as it arrives, see server-ingest.h
    auto callback = [handler, precheck](const httplib::Request & req, httplib::Response & res,
                              const httplib::ContentReader & reader) {
        const int64_t t_arrive_us = ggml_time_us();
        const std::string cl = req.get_header_value("Content-Length");
        const bool chunked = !req.get_header_value("Transfer-Encoding").empty();
        // a body larger than the ring (images, long base64) takes the old path instead of a 413
        const size_t declared = cl.empty() ? 0 : (size_t) std::strtoull(cl.c_str(), nullptr, 10);
        const bool oversize = declared > ingest_get_config().ring_bytes;
        if (req.is_multipart_form_data() || cl.empty() || chunked || oversize) {
            // [ingest] a body the ring cannot hold waits at the admission gate before it is read: an ingest
            // that does not fit is "not now" (503 + Retry-After) without a whole-body buffer held while it
            // waits, and the request that is admitted is read only once its turn came
            server_http_admit admit;
            if (!wants_event_stream(req) && g_admit.on && declared >= g_admit.min_body) {
                int status = 0;
                admit = g_admit.acquire(request_class(req), declared, request_stop(req.is_connection_closed), status);
                if (!admit) {
                    set_admit_refusal(res, status);
                    return;
                }
            }
            // the old way: the whole body in a string
            std::string body;
            std::map<std::string, uploaded_file> files;
            if (req.is_multipart_form_data()) {
                json form_json = json::object();
                std::string name, filename, content_type, content;
                bool is_file = false;
                const auto flush = [&] {
                    if (name.empty()) {
                        return;
                    }
                    if (is_file) {
                        files[name] = uploaded_file{ raw_buffer(content.begin(), content.end()), filename, content_type };
                    } else if (form_json.contains(name)) {
                        if (!form_json[name].is_array()) {
                            json existing_value = form_json[name];
                            form_json[name] = json::array({existing_value});
                        }
                        form_json[name].push_back(content);
                    } else {
                        form_json[name] = content;
                    }
                    name.clear();
                    content.clear();
                };
                reader(
                    [&](const httplib::FormData & fd) {
                        flush();
                        name = fd.name;
                        filename = fd.filename;
                        content_type = fd.content_type;
                        is_file = !fd.filename.empty();
                        return true;
                    },
                    [&](const char * data, size_t len) {
                        content.append(data, len);
                        return true;
                    });
                flush();
                body = form_json.dump();
            } else {
                reader([&](const char * data, size_t len) {
                    body.append(data, len);
                    return true;
                });
            }
            const size_t n = body.size();
            post_body(handler, req, res, std::move(body), std::move(files), std::move(admit), n, nullptr, &precheck,
                      t_arrive_us);
            return;
        }

        const size_t n = (size_t) std::strtoull(cl.c_str(), nullptr, 10);

        // admitted on the declared length, before the body is read: a waiting request holds its socket only.
        // [queue-pos] one that asked for an event stream reads its body and waits in a gate stream instead
        server_http_admit admit;
        if (g_admit.on && n >= g_admit.min_body) {
            const auto read_all = [&](std::string & body) {
                body.reserve(n);
                const bool ok = reader([&](const char * data, size_t len) {
                    if (body.size() + len > n) {
                        return false;
                    }
                    body.append(data, len);
                    return true;
                });
                return ok && body.size() == n;
            };
            if (gate_or_stream(handler, req, res, n, admit, read_all, nullptr, /*use_ring*/ true, &precheck,
                               t_arrive_us)) {
                return;
            }
            if (!admit) {
                return;
            }
        }
        // the slot is RAII from here: a throw before the handler's release gives it back, and with it the
        // conversation lock the request takes. run_handler releases it first; after that the guard is a no-op
        ingest_slot_guard slot_guard(ingest_acquire_slot(request_stop(req.is_connection_closed)));
        if (!slot_guard) {
            set_admit_refusal(res, 499);
            return;
        }
        ingest_slot * slot = slot_guard.get();
        ingest_request & ir = slot->req;
        ir.key = req.get_header_value("X-Session-Id");
        ingest_conv * conv = ingest_find_conv(ir.key, ir.conv_lock);
        ingest_test_after_acquire();
        ir.begin(&slot->ring, n, conv);
        const bool ok = reader([&](const char * data, size_t len) {
            if (ir.size + len > n) {
                return false;
            }
            slot->ring.write(data, len);
            ir.size += len;
            ir.on_bytes();
            return true;
        });
        if (!ok || ir.size != n) {
            res.status = 400;
            return;
        }
        ir.finish();
        post_body(handler, req, res, std::string(), {}, std::move(admit), n, slot, &precheck, t_arrive_us);
    };
    const std::string full_path = path_prefix + path;
    for (const auto & srv : pimpl->servers) {
        srv->Post(full_path, callback);
    }
}

void server_http_context::ws(const std::string & path, const server_http_context::ws_handler_t & handler) const {
    const std::string full_path = path_prefix + path;

    auto callback = [handler](const httplib::Request & req, httplib::ws::WebSocket & sock) {
        struct conn_impl : server_http_context::ws_conn {
            httplib::ws::WebSocket & sock;
            std::mutex mutex_send;
            conn_impl(httplib::ws::WebSocket & sock) : sock(sock) {}
            int read(std::string & msg) override {
                switch (sock.read(msg)) {
                    case httplib::ws::Text:   return 1;
                    case httplib::ws::Binary: return 2;
                    default:                  return 0;
                }
            }
            bool send(const std::string & msg) override {
                std::lock_guard<std::mutex> lock(mutex_send);
                return sock.send(msg);
            }
            bool send_binary(const std::string & msg) override {
                std::lock_guard<std::mutex> lock(mutex_send);
                return sock.send(msg.data(), msg.size());
            }
            bool is_open() const override {
                return sock.is_open();
            }
            void close() override {
                sock.close();
            }
        };
        conn_impl conn(sock);
        const std::function<bool()> should_stop = request_stop([&sock]() {
            return !sock.is_open();
        });
        server_http_req request{
            get_params(req),
            get_headers(req),
            req.path,
            build_query_string(req),
            req.body,
            {},
            should_stop
        };
        request.shutdown_watch = server_shutdown_request_begin(request.path);
        handler(request, conn);
    };
    for (const auto & srv : pimpl->servers) {
        srv->WebSocket(full_path, callback);
    }
}

void server_http_context::del(const std::string & path, const server_http_context::handler_t & handler) const {
    handlers.emplace(path, handler);
    auto callback = [handler](const httplib::Request & req, httplib::Response & res) {
        server_http_req_ptr request = std::make_unique<server_http_req>(server_http_req{
            get_params(req),
            get_headers(req),
            req.path,
            build_query_string(req),
            req.body,
            {},
            request_stop(req.is_connection_closed)
        });
        request->shutdown_watch = server_shutdown_request_begin(request->path);
        server_http_res_ptr response = handler(*request);
        process_handler_response(std::move(request), response, res);
    };
    const std::string full_path = path_prefix + path;
    for (const auto & srv : pimpl->servers) {
        srv->Delete(full_path, callback);
    }
}

//
// Vertex AI Prediction protocol (AIP_PREDICT_ROUTE)
// https://cloud.google.com/vertex-ai/docs/predictions/custom-container-requirements
//

// Derives the camelCase @requestFormat alias for a registered path.
// e.g. "/v1/chat/completions" -> "chatCompletions", "/apply-template" -> "applyTemplate"
static std::string path_to_gcp_format(const std::string & path) {
    std::string s = path;
    if (s.size() > 3 && s[0] == '/' && s[1] == 'v' && s[2] == '1') {
        s = s.substr(3);
    }
    if (!s.empty() && s[0] == '/') {
        s = s.substr(1);
    }
    std::string result;
    bool cap = false;
    for (unsigned char c : s) {
        if (c == ':') break; // stop before path parameters
        if (c == '/' || c == '-' || c == '_') {
            cap = true;
        } else {
            result += static_cast<char>(cap ? std::toupper(c) : c);
            cap = false;
        }
    }
    return result;
}

static json parse_gcp_predict_response(const server_http_res_ptr & res) {
    if (res == nullptr) {
        throw std::runtime_error("empty response from internal handler");
    }
    if (res->is_stream()) {
        throw std::invalid_argument("predict route does not support streaming responses");
    }
    if (res->data.empty()) {
        return nullptr;
    }
    try {
        return json::parse(res->data);
    } catch (...) {
        return res->data;
    }
}

void server_http_context::register_gcp_compat() const {
    const gcp_params gcp;

    if (!gcp.enabled) {
        // do nothing
        return;
    }

    if (handlers.count(gcp.path_predict)) {
        SRV_ERR("AIP_PREDICT_ROUTE=%s conflicts with an existing llama-server route\n", gcp.path_predict.c_str());
        exit(1);
    }

    // camelCase alias -> canonical path (first registration wins on collision)
    // e.g. "chatCompletions" -> "/v1/chat/completions"
    std::unordered_map<std::string, std::string> alias_to_path;
    for (const auto & [path, _] : handlers) {
        alias_to_path.emplace(path_to_gcp_format(path), path);
    }

    if (!gcp.path_health.empty()) {
        const auto health_handler = handlers.find("/health");
        GGML_ASSERT(health_handler != handlers.end());
        get(gcp.path_health, health_handler->second);
    }

    post(gcp.path_predict, [this, alias_to_path = std::move(alias_to_path)](const server_http_req & req) -> server_http_res_ptr {
        static const auto build_error = [](const std::string & message, error_type type) -> json {
            return json {{"error", format_error_response(message, type)}};
        };

        json data;
        try {
            data = json::parse(req.body);
        } catch (const std::exception & e) {
            auto res = std::make_unique<server_http_res>();
            res->status = 400;
            res->data = safe_json_to_str({{"error", format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST)}});
            return res;
        }
        if (!data.is_object()) {
            auto res = std::make_unique<server_http_res>();
            res->status = 400;
            res->data = safe_json_to_str({{"error", format_error_response("request body must be a JSON object", ERROR_TYPE_INVALID_REQUEST)}});
            return res;
        }
        if (!data.contains("instances") || !data.at("instances").is_array()) {
            auto res = std::make_unique<server_http_res>();
            res->status = 400;
            res->data = safe_json_to_str({{"error", format_error_response("request body must include an array field named instances", ERROR_TYPE_INVALID_REQUEST)}});
            return res;
        }

        const json & instances = data.at("instances");
        static const size_t MAX_INSTANCES = 128;
        if (instances.size() > MAX_INSTANCES) {
            auto res = std::make_unique<server_http_res>();
            res->status = 400;
            res->data = safe_json_to_str({{"error", format_error_response("instances array exceeds maximum size of " + std::to_string(MAX_INSTANCES), ERROR_TYPE_INVALID_REQUEST)}});
            return res;
        }

        std::vector<std::future<json>> futures;
        futures.reserve(instances.size());

        for (const auto & instance : instances) {
            futures.push_back(std::async(std::launch::async, [this, &req, &alias_to_path, instance]() -> json {
                if (!instance.is_object()) {
                    return build_error("each instance must be a JSON object", ERROR_TYPE_INVALID_REQUEST);
                }
                if (!instance.contains("@requestFormat") || !instance.at("@requestFormat").is_string()) {
                    return build_error("each instance must include a string @requestFormat", ERROR_TYPE_INVALID_REQUEST);
                }

                try {
                    json payload = instance;
                    const std::string format = payload.at("@requestFormat").get<std::string>();
                    payload.erase("@requestFormat");

                    if (payload.contains("stream")) {
                        SRV_WRN("%s", "ignoring client-provided stream field in instance, streaming is not supported in predict route\n");
                        payload["stream"] = false;
                    }

                    // accept both camelCase aliases (e.g. "chatCompletions") and direct paths
                    std::string dispatch_path;
                    auto it_alias = alias_to_path.find(format);
                    if (it_alias != alias_to_path.end()) {
                        dispatch_path = it_alias->second;
                    } else if (handlers.count(format)) {
                        dispatch_path = format;
                    } else {
                        return build_error("no handler registered for @requestFormat: " + format, ERROR_TYPE_INVALID_REQUEST);
                    }

                    const server_http_req internal_req {
                        req.params,
                        req.headers,
                        path_prefix + dispatch_path,
                        req.query_string,
                        payload.dump(),
                        {},
                        req.should_stop,
                    };

                    server_http_res_ptr internal_res = handlers.at(dispatch_path)(internal_req);
                    return parse_gcp_predict_response(internal_res);
                } catch (const std::invalid_argument & e) {
                    return build_error(e.what(), ERROR_TYPE_INVALID_REQUEST);
                } catch (const std::exception & e) {
                    return build_error(e.what(), ERROR_TYPE_SERVER);
                } catch (...) {
                    return build_error("unknown error", ERROR_TYPE_SERVER);
                }
            }));
        }

        json predictions = json::array();
        for (auto & future : futures) {
            predictions.push_back(future.get());
        }

        auto res = std::make_unique<server_http_res>();
        res->data = safe_json_to_str({{"predictions", predictions}});
        return res;
    });
}

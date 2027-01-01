#pragma once

#include <atomic>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>
#include <cstdint>
#include <set>
#include <unordered_map>

struct common_params;

// generator-like API for HTTP response generation
// this object response with one of the 2 modes:
// 1) normal response: `data` contains the full response body
// 2) streaming response: each call to next(output) generates the next chunk
//    when next(output) returns false, no more data after the current chunk
//    note: some chunks can be empty, in which case no data is sent for that chunk
struct server_http_res {
    std::string content_type = "application/json; charset=utf-8";
    int status = 200;
    std::string data;
    std::map<std::string, std::string> headers;

    std::function<bool(std::string &)> next = nullptr;
    bool is_stream() const {
        return next != nullptr;
    }

    // fired before req and res are destroyed
    virtual void on_complete() {}

    virtual ~server_http_res() = default;
};

// unique pointer, used by set_chunked_content_provider
// httplib requires the stream provider to be stored in heap
using server_http_res_ptr = std::unique_ptr<server_http_res>;
using raw_buffer = std::vector<uint8_t>;

struct uploaded_file {
    raw_buffer data;
    std::string filename;
    std::string content_type;
};

// [admit] a request's raw bytes counted at the HTTP admission gate, given back on release or destruction
struct server_http_admit {
    size_t  n          = 0;
    int64_t t_admit_us = 0;
    bool    held       = false;

    server_http_admit() = default;
    server_http_admit(size_t n, int64_t t_admit_us) : n(n), t_admit_us(t_admit_us), held(true) {}
    server_http_admit(const server_http_admit &) = delete;
    server_http_admit & operator=(const server_http_admit &) = delete;
    server_http_admit(server_http_admit && o) noexcept : n(o.n), t_admit_us(o.t_admit_us), held(o.held) {
        o.held = false;
    }
    server_http_admit & operator=(server_http_admit && o) noexcept {
        if (this != &o) {
            release();
            n          = o.n;
            t_admit_us = o.t_admit_us;
            held       = o.held;
            o.held     = false;
        }
        return *this;
    }
    ~server_http_admit() { release(); }

    void release();
    explicit operator bool() const { return held; }
};

struct server_http_req {
    std::map<std::string, std::string> params; // path_params + query_params
    std::map<std::string, std::string> headers; // used by MCP proxy
    std::string path;
    std::string query_string; // query parameters string (e.g. "action=save")
    std::string body;
    std::map<std::string, uploaded_file> files; // used for file uploads (form data)
    // [shutdown-bound] the client gone, or the server stopping: owned, so the stop test outlives the handler
    std::function<bool()> should_stop;
    mutable server_http_admit admit; // [admit] the request's place at the gate, given back once its work is posted
    mutable struct ingest_slot * ingest = nullptr; // [ingest] the body is in this slot's ring, not in `body`
    uint64_t ingest_lease = 0;
    int64_t t_arrive_us = 0; // [admit] when the request reached the server, before the gate; 0 = not known
    int64_t t_gate_us   = 0; // [admit] time it waited at the gate
    std::shared_ptr<void> shutdown_watch; // [shutdown-bound] names this request while it is in flight

    // the handler has parsed the body and posted its tasks: the gate's place and the receive ring go now, not when
    // the tasks are seated or answered
    void posted() const;

    std::string get_param(const std::string & key, const std::string & def = "") const {
        auto it = params.find(key);
        if (it != params.end()) {
            return it->second;
        }
        return def;
    }
};

// [admit] requests whose bodies are resident past the gate, and those waiting with only their raw body
void server_http_admit_stats(int & n_in, size_t & bytes_in, int & n_wait, size_t & bytes_wait);
// [pool-gauges] the gate's high-water marks, largest body and caps, read without its mutex
void server_http_admit_peaks(size_t & admit_peak_bytes, size_t & wait_peak_bytes, size_t & max_body_bytes,
                             size_t & admit_cap_bytes, size_t & wait_cap_bytes);
// [queue-pos] how many requests wait for a seat inside the server, ahead of those at the gate
void server_http_set_queue_waiting(std::function<int()> fn);

// [shutdown-bound] the stop's clock, and what it is waiting on when the clock runs out: the watchdog logs the
// stage, the requests and the writes it abandons, then exits instead of the supervisor's SIGKILL minutes later
void    server_shutdown_begin(int64_t budget_ms);
void    server_shutdown_stage(const char * stage);
void    server_shutdown_finished();
bool    server_shutdown_done();
bool    server_shutdown_begun();
int64_t server_shutdown_deadline_us();   // 0 = no bound
int64_t server_shutdown_remaining_ms();  // 0 = no bound, <= 0 = the bound passed
void    server_shutdown_set_writes(const std::string & report);
std::string server_shutdown_report();
// the stop is real (not a drain): a handler waiting on a peer or on room gives up at once
void    server_shutdown_stop_requests();
bool    server_shutdown_stopping();
// marks one request in flight until the shared_ptr is released (the stream's end, or the response written)
std::shared_ptr<void> server_shutdown_request_begin(const std::string & path);

struct server_http_context {
    class Impl;
    std::unique_ptr<Impl> pimpl;

    std::atomic<bool> is_ready = false;

    // [drain] a draining server (LLAMA_ARG_DRAIN_MODE live) answers every POST 503 at once, before its body is read,
    // except the paths in drain_exempt (the control route of a request already running). /health is a GET
    std::atomic<bool> draining = false;
    std::set<std::string> drain_exempt;
    std::atomic<int> n_drain_refused = 0; // POSTs answered that way

    // note: the handler should never throw exceptions
    using handler_t = std::function<server_http_res_ptr(const server_http_req & req)>;
    mutable std::unordered_map<std::string, handler_t> handlers;

    // websocket connection, see ws()
    struct ws_conn {
        // blocking read, returns 1 for a text message, 2 for a binary message, 0 when the connection is closed
        virtual int  read(std::string & msg) = 0;
        // thread-safe, can be called while another thread is in read()
        virtual bool send(const std::string & msg) = 0;
        virtual bool send_binary(const std::string & msg) = 0;
        virtual bool is_open() const = 0;
        virtual void close() = 0;
        virtual ~ws_conn() = default;
    };
    // the handler runs on its own HTTP thread for the whole lifetime of the connection
    using ws_handler_t = std::function<void(const server_http_req & req, ws_conn & conn)>;

    std::string path_prefix;
    int port    = 9931;
    bool is_ssl = false;

    server_http_context();
    ~server_http_context();

    bool init(const common_params & params);
    bool start();
    void stop() const;
    void join();

    void get(const std::string & path, const handler_t & handler) const;
    // precheck: run on the body before a streaming request waits at the admission gate, whose stream sends its 200
    // headers at once. A response it returns is the answer, with its own status; nullptr lets the request wait
    void post(const std::string & path, const handler_t & handler, const handler_t & precheck = nullptr) const;
    // [ingest] like post(), with the body received into a fixed ring unless LLAMA_SERVER_INGEST=0
    void post_ingest(const std::string & path, const handler_t & handler, const handler_t & precheck = nullptr) const;
    void del(const std::string & path, const handler_t & handler) const;
    void ws(const std::string & path, const ws_handler_t & handler) const;

    // Register the Google Cloud Platform (Vertex AI) compat (AIP_PREDICT_ROUTE env var, or /predict)
    // Must be called AFTER all other API routes are registered
    void register_gcp_compat() const;

    // for debugging
    std::vector<std::string> listening_addresses;

private:
    bool init_listener(const common_params & params);
};

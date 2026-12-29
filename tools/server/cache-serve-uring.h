#pragma once

// llama-cache-serve's serving side: one io_uring loop on one data thread for every listener and connection, and a
// second thread reserved for the segment ledger. Same routes and bytes as cache_vfs_server; everything it uses is
// allocated by start() from the config, and a warm request allocates nothing.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

struct cache_serve_config {
    std::vector<std::string> dirs;     // in the server's order: d0 first
    std::vector<std::string> listen;   // HOST:PORT; port 0 binds any free port (tests)
    std::vector<std::string> keys;     // serve only these model keys' names; empty = every tier name
    std::string              forward;  // http://HOST:PORT of the model server, "" = write routes answer 503
    bool                     zstd             = false;
    int                      pending_wait_ms  = 10000;

    int    max_conns      = 512;          // connections held at once; past it a connection is answered 503 and closed
    int    buffers        = 32;           // file buffers in the pool
    size_t chunk          = 1u << 20;     // bytes per buffer: one read and one send of a range
    int    idle_ms        = 5000;         // a keep-alive connection with no request in this long is closed
    int    io_timeout_ms  = 30000;        // a send or a partial request that makes no progress this long ends it
    int    fwd_reply_ms   = 600000;       // how long the model server may take to answer a forwarded body
    bool   direct         = true;         // O_DIRECT file reads (falls back per file where the filesystem refuses)
    bool   send_zc        = false;        // ranges sent with SENDMSG_ZC: the NIC reads the pool buffer itself
    bool   splice         = false;        // ranges spliced page cache -> pipe -> socket by the kernel's workers
    bool   async_send     = false;        // range sends run in the kernel's io-wq workers, off the data thread
    int    ledger_tick_ms = 20;

    // tests: runs first on the data thread
    std::function<void()> on_data_thread;
};

struct cache_serve_stats {
    std::atomic<uint64_t> accepted{0};
    std::atomic<uint64_t> refused{0};       // past max_conns
    std::atomic<uint64_t> requests{0};
    std::atomic<uint64_t> body_bytes{0};
    std::atomic<uint64_t> buffer_waits{0};  // a range that waited for a pool buffer
    std::atomic<uint64_t> pending_waits{0};
    std::atomic<uint64_t> forwards{0};
    std::atomic<uint64_t> ledger_dropped{0};
    std::atomic<uint64_t> conns_open{0};
};

// whether `name` is a file of the tier: a whole record, a pack, its journal or its hole log. `keys` narrows it to
// those model keys; empty serves every key (the reader opens only its own)
bool cache_serve_tier_name(const char * name, size_t n, const std::vector<std::string> & keys);

// [delta-stub] a response id's tokens (dls-<key>-<id>.bin) or a window it names (dlw-<key>-<hash>.json): served by
// name, never listed
bool cache_serve_stub_name(const char * name, size_t n, const std::vector<std::string> & keys);

class cache_serve_uring {
public:
    explicit cache_serve_uring(cache_serve_config cfg);
    ~cache_serve_uring();

    // binds (or adopts from systemd) every listener, sets the ring up and starts both threads. Addresses that cannot
    // be bound are logged and skipped; false only when none is served or the ring cannot be set up
    bool start(std::string & err);
    void stop();

    // the port listener i ended up on (after port 0), or 0 when it was not bound
    int port(size_t i) const;

    const cache_serve_stats & stats() const;

    struct impl;

private:
    std::unique_ptr<impl> p;
};

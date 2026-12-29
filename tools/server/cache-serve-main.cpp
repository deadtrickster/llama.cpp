// llama-cache-serve: this box's disk cache tier, served read-only by a process with no model loaded.
//
// The serve endpoint used to live inside llama-server, so while a box restarted (60-100 s on darwin) a
// conversation moved to it could not be read back and re-prefilled in full. This process serves the same
// directories, the same routes and the same bytes over the same address, so a peer reads this box's records
// whether or not the model server is up. The directory still has exactly one writer: llama-server.
//
//   llama-cache-serve --dir DIR [--dir DIR ...] --listen HOST:PORT [--listen HOST:PORT ...]
//                     [--key KEY ...] [--forward http://127.0.0.1:PORT] [--zstd] [--pending-wait-ms N]
//                     [--max-conns N] [--buffers N] [--chunk-kib N] [--idle-ms N] [--no-direct] [--send-zc]
//                     [--splice] [--async-send] [--legacy]
//
// --dir     one of the server's own cache directories, in the server's order: d0 is the first. A record is named
//           by its directory index, so the order is part of the name a peer indexes.
// --listen  the address peers reach, as the server's --cache-tier-serve names it.
// --key     serve only this model key's records and packs. Absent, every tier name is served and the reader's
//           own key in the name decides what it opens.
// --forward the llama-server that owns the store. The two write routes a peer uses - a forwarded record and a
//           release - are streamed there; without it they answer 503 and the peer's --cache-tier-peer-fallback
//           makes that box the writer.
// --zstd    answer the wire's compressed fetch (the server's --cache-tier-wire-zstd).
// --pending-wait-ms  how long a read of a record the writer said it is writing waits for it to land, in ms
//           (default 10000; 0 turns off both the wait and the listing of pending records)
// --max-conns, --buffers, --chunk-kib  the serve's whole memory: connections held at once (past it one is answered
//           503), file buffers in the pool and their size. Allocated at start, nothing per request
// --send-zc send ranges with SENDMSG_ZC: a NIC that does scatter-gather reads the buffer itself (loopback copies)
// --splice  ranges move page cache -> pipe -> socket in the kernel's io_uring workers: no copy in this process
// --async-send  range sends run in the kernel's io_uring workers instead of on the data thread
// --legacy  serve with the httplib thread pool instead of the io_uring loop (a refused io_uring exits instead)

#include "cache-serve-uring.h"
#include "cache-vfs.h"

#include <cpp-httplib/httplib.h>

#include <atomic>
#include <condition_variable>
#include <csignal>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <unistd.h>

namespace {

void note(const char * fmt, ...) __attribute__((format(gnu_printf, 1, 2)));

void note(const char * fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "llama-cache-serve: ");
    vfprintf(stderr, fmt, ap);
    fprintf(stderr, "\n");
    fflush(stderr);
    va_end(ap);
}

void usage(const char * argv0) {
    fprintf(stderr,
            "%s: this box's disk cache tier served read-only, with no model loaded\n"
            "usage: %s --dir DIR [--dir DIR ...] --listen HOST:PORT [--listen HOST:PORT ...]\n"
            "          [--key KEY ...] [--forward http://127.0.0.1:PORT] [--zstd] [--pending-wait-ms N]\n"
            "          [--max-conns N] [--buffers N] [--chunk-kib N] [--idle-ms N] [--no-direct] [--send-zc] [--splice]\n"
            "          [--async-send] [--legacy]\n",
            argv0, argv0);
}

// the files of the tier, and only files that are whole: a record is written to its .tmp, synced and renamed, so a
// name of one of these shapes holds all of it and the .tmp of a record being written matches nothing here. The
// server's accept() names its one model key because it computed it; this process has no model, and the reader
// opens only the records of the key it reads, so the key in the name decides and --key only narrows it
bool tier_name(const std::string & name, const std::vector<std::string> & keys) {
    return cache_serve_tier_name(name.data(), name.size(), keys) || cache_serve_stub_name(name.data(), name.size(), keys);
}

// bytes in flight between the peer that sends a record and the server that appends it
constexpr size_t FWD_QUEUE_MAX = 16u << 20;
constexpr size_t FWD_CHUNK     = 1u << 20;
constexpr size_t FWD_REPLY_MAX = 256u << 10;

struct fwd_pipe {
    std::mutex              mtx;
    std::condition_variable not_empty;
    std::condition_variable not_full;
    std::deque<std::string> chunks;
    size_t                  queued = 0;
    bool                    in_eof = false;   // the peer's body ended
    bool                    broken = false;   // one side gave up: the other stops at once
};

// POST a body through to the llama-server that owns the store. Both sides stream, so a forwarded record costs
// the queue above and nothing else however large it is; the reply - a few words and a status - is what comes back
int fwd_post(const std::string & base, const std::string & route,
             const cache_vfs_server::body_reader & read, std::string & reply) {
    fwd_pipe    p;
    int         status = 0;
    std::string err;

    std::thread up([&] {
        httplib::Client cli(base);
        cli.set_connection_timeout(2, 0);
        cli.set_write_timeout(60, 0);
        cli.set_read_timeout(600, 0);
        cli.set_tcp_nodelay(true);

        auto res = cli.Post(route,
            [&p](size_t, httplib::DataSink & sink) {
                std::string chunk;
                {
                    std::unique_lock<std::mutex> lk(p.mtx);
                    p.not_empty.wait(lk, [&] { return !p.chunks.empty() || p.in_eof || p.broken; });
                    if (p.broken) {
                        return false;
                    }
                    if (p.chunks.empty()) {
                        // the peer's body ended: a body with no length is finished by done(), not by returning
                        // false, which httplib reads as a canceled upload
                        sink.done();
                        return true;
                    }
                    chunk = std::move(p.chunks.front());
                    p.chunks.pop_front();
                    p.queued -= chunk.size();
                }
                p.not_full.notify_one();

                return sink.write(chunk.data(), chunk.size());
            },
            "application/octet-stream",
            [&reply](const char * data, size_t len) {
                if (reply.size() < FWD_REPLY_MAX) {
                    reply.append(data, std::min(len, FWD_REPLY_MAX - reply.size()));
                }
                return true;
            });

        if (res) {
            status = res->status;
        } else {
            err    = httplib::to_string(res.error());
            status = 0;
        }

        // a server that stopped taking the body must not leave the peer's handler waiting for room
        {
            std::lock_guard<std::mutex> lk(p.mtx);
            p.broken = true;
        }
        p.not_full.notify_all();
    });

    std::string batch;
    batch.reserve(FWD_CHUNK);

    const bool ok = read([&](const char * data, size_t len) {
        batch.append(data, len);

        while (batch.size() >= FWD_CHUNK) {
            std::string chunk = batch.substr(0, FWD_CHUNK);
            batch.erase(0, FWD_CHUNK);

            std::unique_lock<std::mutex> lk(p.mtx);
            p.not_full.wait(lk, [&] { return p.broken || p.queued < FWD_QUEUE_MAX; });
            if (p.broken) {
                return false;
            }
            p.queued += chunk.size();
            p.chunks.push_back(std::move(chunk));
            lk.unlock();
            p.not_empty.notify_one();
        }

        return true;
    });

    {
        std::lock_guard<std::mutex> lk(p.mtx);
        if (ok && !batch.empty()) {
            p.queued += batch.size();
            p.chunks.push_back(std::move(batch));
        }
        p.in_eof = true;
    }
    p.not_empty.notify_all();
    up.join();

    if (status == 0) {
        reply = "llama-cache-serve: no answer from " + base + " (" + err + ")";
        return 503;
    }
    // the server answered, and its answer is the truth: a refusal (409, 400) is the reader's to act on. Only a
    // success over a body the peer did not finish is a lie about a record this process never forwarded
    if (!ok && status == 200) {
        reply = "llama-cache-serve: the peer stopped sending before the body ended";
        return 400;
    }

    return status;
}

// the release route carries one record name in its body: no stream, just a small POST
int fwd_small(const std::string & base, const std::string & route, const std::string & body, std::string & reply) {
    httplib::Client cli(base);
    cli.set_connection_timeout(2, 0);
    cli.set_write_timeout(10, 0);
    cli.set_read_timeout(10, 0);
    cli.set_tcp_nodelay(true);

    auto res = cli.Post(route, body, "application/octet-stream");

    if (!res) {
        reply = "llama-cache-serve: no answer from " + base + " (" + httplib::to_string(res.error()) + ")";
        return 503;
    }

    reply = res->body;

    return res->status;
}

} // namespace

int main(int argc, char ** argv) {
    cache_serve_config cfg;
    bool               legacy = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];

        if (a == "--help" || a == "-h") {
            usage(argv[0]);
            return 0;
        } else if (a == "--dir" && i + 1 < argc) {
            std::string d = argv[++i];
            while (d.size() > 1 && d.back() == '/') {
                d.pop_back();
            }
            cfg.dirs.push_back(d);
        } else if (a == "--listen" && i + 1 < argc) {
            cfg.listen.push_back(argv[++i]);
        } else if (a == "--key" && i + 1 < argc) {
            cfg.keys.push_back(argv[++i]);
        } else if (a == "--forward" && i + 1 < argc) {
            cfg.forward = argv[++i];
            while (!cfg.forward.empty() && cfg.forward.back() == '/') {
                cfg.forward.pop_back();
            }
        } else if (a == "--zstd") {
            cfg.zstd = true;
        } else if (a == "--pending-wait-ms" && i + 1 < argc) {
            cfg.pending_wait_ms = std::atoi(argv[++i]);
        } else if (a == "--max-conns" && i + 1 < argc) {
            cfg.max_conns = std::atoi(argv[++i]);
        } else if (a == "--buffers" && i + 1 < argc) {
            cfg.buffers = std::atoi(argv[++i]);
        } else if (a == "--chunk-kib" && i + 1 < argc) {
            cfg.chunk = (size_t) std::atoll(argv[++i]) << 10;
        } else if (a == "--idle-ms" && i + 1 < argc) {
            cfg.idle_ms = std::atoi(argv[++i]);
        } else if (a == "--no-direct") {
            cfg.direct = false;
        } else if (a == "--send-zc") {
            cfg.send_zc = true;
        } else if (a == "--splice") {
            cfg.splice = true;
        } else if (a == "--async-send") {
            cfg.async_send = true;
        } else if (a == "--legacy") {
            legacy = true;
        } else {
            fprintf(stderr, "llama-cache-serve: unknown or incomplete argument %s\n", a.c_str());
            usage(argv[0]);
            return 2;
        }
    }

    if (cfg.dirs.empty() || cfg.listen.empty()) {
        usage(argv[0]);
        return 2;
    }

    for (const auto & d : cfg.dirs) {
        if (access(d.c_str(), R_OK) != 0) {
            note("--dir %s is not readable yet: a directory that is not there reads as no entry here", d.c_str());
        }
    }

    if (cfg.zstd && !cache_vfs_compress_built()) {
        note("--zstd: this build has no zstd, fetches stay uncompressed");
        cfg.zstd = false;
    }

    // SIGINT and SIGTERM are taken by sigwait below: every thread started from here has them blocked
    sigset_t sigs;
    sigemptyset(&sigs);
    sigaddset(&sigs, SIGINT);
    sigaddset(&sigs, SIGTERM);
    pthread_sigmask(SIG_BLOCK, &sigs, nullptr);
    signal(SIGPIPE, SIG_IGN);

    std::unique_ptr<cache_serve_uring> uring;
    std::unique_ptr<cache_vfs_server>  srv;

    if (!legacy) {
        uring = std::make_unique<cache_serve_uring>(cfg);
        std::string err;
        if (!uring->start(err)) {
            // no silent fallback: a sidecar that quietly serves through the thread pool is a different deployment.
            // systemd restarts it; --legacy is the explicit way to run without io_uring
            note("%s - exiting (run with --legacy to serve without io_uring)", err.c_str());
            return 1;
        } else {
            note("one io_uring loop: %d connections, %d buffers of %zu KiB", cfg.max_conns, cfg.buffers,
                 cfg.chunk >> 10);
        }
    }

    if (legacy) {
        if (cfg.zstd) {
            cache_vfs_set_compress(true);
        }
        cache_vfs_set_pending_wait_ms(cfg.pending_wait_ms);

        const auto keys   = cfg.keys;
        const auto accept = [keys](const std::string & name) { return tier_name(name, keys); };
        const auto forward = cfg.forward;

        // the write routes: a peer that restored a conversation from here forwards its own records back, and the
        // only process that may append to the store is the model server
        cache_vfs_server::ingest_fn ingest = [forward](const cache_vfs_server::body_reader & read, std::string & reply) {
            if (forward.empty()) {
                reply = "llama-cache-serve: this process serves the tier read-only and has no --forward server";
                return 503;
            }
            const int status = fwd_post(forward, "/cache/v1/ingest", read, reply);
            if (status != 200) {
                note("ingest: the model server answered %d: %s", status, reply.c_str());
            }
            return status;
        };

        cache_vfs_server::release_fn release = [forward](const std::string & body, std::string & reply) {
            if (forward.empty()) {
                reply = "llama-cache-serve: this process serves the tier read-only and has no --forward server";
                return 503;
            }
            const int status = fwd_small(forward, "/cache/v1/release", body, reply);
            if (status != 200) {
                note("release: the model server answered %d: %s", status, reply.c_str());
            }
            return status;
        };

        // [delta-peer] a peer asks the model server to write the state of a delta id it was sent; nothing is written here
        cache_vfs_server::flush_fn flush = [forward](const std::string & body, std::string & reply) {
            if (forward.empty()) {
                reply = "{\"state\":\"none\"}";
                return 503;
            }
            return fwd_small(forward, "/cache/v1/flush", body, reply);
        };

        srv = std::make_unique<cache_vfs_server>(cfg.dirs, accept, ingest, release, flush);

        int bound = 0;
        for (const auto & addr : cfg.listen) {
            std::string err;
            if (srv->start(addr, err)) {
                bound++;
                note("serving %zu cache director%s read-only on %s%s", cfg.dirs.size(),
                     cfg.dirs.size() == 1 ? "y" : "ies", addr.c_str(),
                     cfg.forward.empty() ? "" : " (forwarding writes to the model server)");
            } else {
                note("--listen %s: %s", addr.c_str(), err.c_str());
            }
        }
        if (bound == 0) {
            note("no address bound: nothing is served");
            return 1;
        }
    }

    for (const auto & d : cfg.dirs) {
        note("  directory %s", d.c_str());
    }

    int sig = 0;
    sigwait(&sigs, &sig);

    if (uring) {
        uring->stop();
    }
    if (srv) {
        srv->stop();
    }
    note("stopped");

    return 0;
}

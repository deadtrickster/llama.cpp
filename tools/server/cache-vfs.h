#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <istream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

// [idle-progress] process-wide: units of a record read back, bytes received from peers, and what restores the state
// arena refused gave back of both. A read still moving bytes is progress, and the server's idle watchdog must not force
// a release under it; the bytes of a refused restore landed nowhere, and the next asking reads them again
extern std::atomic<uint64_t> g_cache_read_units;
extern std::atomic<uint64_t> g_cache_peer_bytes_in;
extern std::atomic<uint64_t> g_cache_read_refused;

// [idle-progress] the two counters above, summed
uint64_t cache_read_counted();

// [idle-progress] one restore's read, from its first byte. When the state arena refuses the restore, everything counted
// while it ran goes off the watchdog's progress: the rows its stream fetched, the payload, a staged read's units
struct cache_read_attempt {
    uint64_t counted0 = cache_read_counted();

    void refused() const {
        const uint64_t counted = cache_read_counted();
        g_cache_read_refused.fetch_add(counted - std::min(counted, counted0), std::memory_order_relaxed);
    }
};

//
// [shard] the files of the disk tier, wherever they are. A local path is the directory it always was; a path
// that starts with http:// names a directory another box serves read-only (--cache-tier-serve), and its bytes come
// over the network straight into the caller's memory. Nothing here writes a remote file.
//
// remote layout: dir = http://HOST:PORT/dN (N = the owner's own directory index), file = dir + "/" + name
//

struct cache_vfs_entry {
    std::string name;
    uint64_t    size  = 0;
    int64_t     mtime = 0;
};

bool cache_vfs_remote(const std::string & path);

// the owner's base URL (http://HOST:PORT) of a remote path, "" for a local one
std::string cache_vfs_base(const std::string & path);

// the regular files of a directory: name, size, mtime. false when it cannot be listed (gone, a peer down)
bool cache_vfs_list(const std::string & dir, std::vector<cache_vfs_entry> & out, std::string & err);

bool cache_vfs_stat(const std::string & path, uint64_t & size, int64_t * mtime = nullptr);

// a local record's last use, unix seconds: an xattr the server sets on a restore and a serve sets on a peer's read.
// An xattr, not atime: relatime moves atime on the server's own reads, so a restart would read every record as used
int64_t cache_vfs_last_use(const std::string & path);
void    cache_vfs_mark_use(const std::string & path);
// the same for a record wherever it is: a peer's is marked by its serve, which an older serve answers 404 to
void    cache_vfs_note_use(const std::string & path);

// exactly n bytes at off, or false
bool cache_vfs_pread(const std::string & path, uint64_t off, size_t n, void * dst, std::string & err);

// an ifstream for a local path; for a remote one a seekable stream that fetches what is read, large reads
// straight into the caller's buffer. A stream that could not be opened has its failbit set
std::unique_ptr<std::istream> cache_vfs_istream(const std::string & path);

// how many directories the owner at `base` serves; 0 when it does not answer
int cache_vfs_dirs(const std::string & base, std::string & err);

// POST a body made of `pieces`, in order, without copying them into one buffer
bool cache_vfs_post(const std::string & base, const std::string & route,
                    const std::vector<std::pair<const void *, size_t>> & pieces, int & status, std::string & reply,
                    std::string & err);

// [stream] a body part: bytes in memory, or `n` bytes a producer hands over in order through `put`
struct cache_vfs_part {
    const void * p = nullptr;
    size_t       n = 0;
    std::function<bool(const std::function<bool(const void *, size_t)> & put)> produce;
};

// POST a body of parts, written as they are produced: nothing is held whole. A producer that fails, or a send that
// would have to start over, fails the request
bool cache_vfs_post_parts(const std::string & base, const std::string & route, const std::vector<cache_vfs_part> & parts,
                          int & status, std::string & reply, std::string & err);

// bytes and time the remote reads took, process-wide
struct cache_vfs_counters {
    std::atomic<uint64_t> bytes{0};
    std::atomic<uint64_t> requests{0};
    std::atomic<uint64_t> us{0};
    std::atomic<uint64_t> failures{0};
    std::atomic<uint64_t> bytes_sent{0};
    // [wire] what fetched bytes cost on the wire, and the time spent decompressing them
    std::atomic<uint64_t> bytes_wire{0};
    std::atomic<uint64_t> us_unz{0};
    // [wire] the serving side: raw bytes compressed, compressed bytes sent, time spent compressing
    std::atomic<uint64_t> served_raw{0};
    std::atomic<uint64_t> served_wire{0};
    std::atomic<uint64_t> us_z{0};
    // [peer-retry] connections asked again after a failure, and ranges that went on from the bytes already in
    std::atomic<uint64_t> retries{0};
    std::atomic<uint64_t> resumed{0};
};

cache_vfs_counters & cache_vfs_stats();

// [hol] changes whenever a peer goes down or comes back
uint64_t cache_vfs_peer_epoch();
// [peer-wait] whether every path to the peer `path` names is in its down window
bool cache_vfs_down(const std::string & path);

// [loop-io] the decode loop's thread: every peer request it makes is bounded - connect and 300 ms without a byte -
// and a deadline, when set, ends the requests of a whole pass of work (a peer refresh) at once. A peer that hung
// or refused is skipped for a window that doubles per failure (5 s up to 2 min) and resets on an answer
void cache_vfs_mark_loop_thread();
struct cache_vfs_deadline {
    explicit cache_vfs_deadline(int64_t ms);
    ~cache_vfs_deadline();
    int64_t prev_us;
};
// end the down windows that have run out, so the epoch says the peer may be asked again
void cache_vfs_expire_down();

// [delta-409] a request thread that waits on the answer anyway asks a peer in its down window once: the window keeps
// the decode loop off a hung peer, and a sidecar whose model server just died is marked down with it
struct cache_vfs_try_down {
    cache_vfs_try_down();
    ~cache_vfs_try_down();
    bool prev;
};

// [wire] byte-shuffle + zstd-1 on fetches, negotiated per request: a reader that has it on asks, a server that has
// it on answers compressed. Disk formats do not change. False when the build has no zstd
bool cache_vfs_set_compress(bool on);
bool cache_vfs_compress_built();

// [stripe] another URL of the same peer (e.g. its LAN address beside its Thunderbolt one). Reads to `base` are
// spread over every path by measured throughput; a path that fails is skipped for a few seconds
void cache_vfs_add_path(const std::string & base, const std::string & alt);

// [stripe] a remote read past 16 MiB runs as up to n parallel range requests (1 = one request, the default)
void cache_vfs_set_streams(int n);

// [serve-pending] a writer that is in the middle of a record says so with a <name>.pending marker beside it: a
// listing names the record, and a read of a name that is pending waits for it to land instead of answering a
// miss. How long a wait may be, in ms (default 10000; 0 turns the whole thing off)
void cache_vfs_set_pending_wait_ms(int ms);

// [stripe] bytes, wire bytes and busy time per path, one line
std::string cache_vfs_path_summary();

// [shard] cap the bytes this box moves over the network for the tier, MB/s (0 = no cap). A transfer that would
// pass it waits on its own thread; reads of a header or a listing (under 1 MiB) are never held
void cache_vfs_set_rate(double mb_per_s);

// [media-embd] the vision tower's rows a peer holds for an image chunk, asked by the chunk's own key (64 hex
// digits): the entry as that peer keeps it, 404 when it has no rows for that chunk
bool cache_vfs_embd_get(const std::string & base, const std::string & chunk_key_hex, std::vector<uint8_t> & out,
                        int & status, std::string & err);

//
// the owner's side: a read-only listener over this box's cache directories, one per --cache-tier-serve address
//
class cache_vfs_server {
public:
    // `accept` says whether a file name may be served (this model's records, packs and journals)
    using accept_fn = std::function<bool(const std::string & name)>;
    // POST /cache/v1/ingest: `read` hands the body over chunk by chunk to `sink`; returns the HTTP status
    using body_reader = std::function<bool(const std::function<bool(const char *, size_t)> & sink)>;
    using ingest_fn   = std::function<int(const body_reader & read, std::string & reply)>;

    // POST /cache/v1/release: the body is a record name this box no longer owns
    using release_fn  = std::function<int(const std::string & name, std::string & reply)>;

    // [delta-peer] POST /cache/v1/flush: the body is a delta response id; the owner writes the state that carries it
    using flush_fn    = std::function<int(const std::string & id, std::string & reply)>;

    // [media-embd] GET /cache/v1/embd/<chunk key hex>: the tower's rows this box holds for that chunk, empty when it
    // has none
    using embd_fn     = std::function<void(const std::string & chunk_key_hex, std::vector<uint8_t> & out)>;

    cache_vfs_server(std::vector<std::string> dirs, accept_fn accept, ingest_fn ingest, release_fn release = nullptr,
                     flush_fn flush = nullptr, embd_fn embd = nullptr);
    ~cache_vfs_server();

    // listen on HOST:PORT on a thread of its own. false when the address could not be bound
    bool start(const std::string & host_port, std::string & err);
    void stop();

    struct impl;

private:
    std::unique_ptr<impl> p;
};

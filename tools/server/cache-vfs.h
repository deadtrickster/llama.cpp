#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <istream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

//
// [shard] the files of the disk tier, wherever they are. A local path is the directory it always was; a path
// that starts with http:// names a directory another box serves read-only (--cache-serve), and its bytes come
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

// bytes and time the remote reads took, process-wide
struct cache_vfs_counters {
    std::atomic<uint64_t> bytes{0};
    std::atomic<uint64_t> requests{0};
    std::atomic<uint64_t> us{0};
    std::atomic<uint64_t> failures{0};
    std::atomic<uint64_t> bytes_sent{0};
};

cache_vfs_counters & cache_vfs_stats();

// [shard] cap the bytes this box moves over the network for the tier, MB/s (0 = no cap). A transfer that would
// pass it waits on its own thread; reads of a header or a listing (under 1 MiB) are never held
void cache_vfs_set_rate(double mb_per_s);

//
// the owner's side: a read-only listener over this box's cache directories, one per --cache-serve address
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

    cache_vfs_server(std::vector<std::string> dirs, accept_fn accept, ingest_fn ingest, release_fn release = nullptr);
    ~cache_vfs_server();

    // listen on HOST:PORT on a thread of its own. false when the address could not be bound
    bool start(const std::string & host_port, std::string & err);
    void stop();

    struct impl;

private:
    std::unique_ptr<impl> p;
};

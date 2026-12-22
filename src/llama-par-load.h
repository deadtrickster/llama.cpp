#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

// [par-load] LLAMA_LOAD_PARALLEL=N: the weights read into backend buffers are read with N requests in flight
// (io_uring, a pread pool where io_uring is refused), with O_DIRECT where the file allows it

struct llama_par_load_env {
    int    n_inflight = 0;               // LLAMA_LOAD_PARALLEL, 0 = the serial loader
    int    io         = 0;               // LLAMA_LOAD_IO=uring|pool, 0 auto
    bool   direct     = true;            // LLAMA_LOAD_DIRECT=0 reads through the page cache
    size_t chunk      = 4u*1024*1024;    // LLAMA_LOAD_CHUNK_KIB

    static const llama_par_load_env & get();
};

struct llama_par_piece {
    uint32_t  file;
    uint64_t  off;  // file offset of the bytes wanted
    uint64_t  len;  // bytes wanted, at most chunk(); for a direct piece, may run past the end of the file
    uint64_t  need; // bytes that must be read; less than len only for a direct piece at the end of the file
    uint8_t * dst;  // read straight here when set (direct_ok() held), else through a staging buffer
    size_t    tag;
};

class llama_par_reader {
public:
    // nullptr when the platform has neither O_DIRECT nor threads to offer, or a file cannot be opened
    static std::unique_ptr<llama_par_reader> create(const std::vector<std::string> & paths, const llama_par_load_env & env);
    ~llama_par_reader();

    size_t align() const;      // file offset and length alignment of a direct read (1 without O_DIRECT)
    size_t mem_align() const;  // buffer alignment of a direct read
    size_t chunk() const;
    int    n_stages() const;   // staging buffers run() needs
    size_t stage_size() const; // bytes of each, before mem_align() padding
    const char * io_name() const;

    bool direct_ok(uint64_t off, uint64_t len, const void * dst) const;

    // reads every piece. a staged piece is handed to deliver(piece, data, stage) on the calling thread; reuse(stage)
    // is called before a stage is read into again. stages: n_stages() buffers of stage_size() + mem_align() bytes,
    // or empty to have them allocated here. deliver_mt: deliver may run on any thread, concurrently.
    // returns false when progress() asks to stop
    bool run(const std::vector<llama_par_piece> & pieces,
             const std::function<void(const llama_par_piece &, const uint8_t *, int)> & deliver,
             const std::function<void(int)> & reuse,
             const std::vector<uint8_t *> & stages,
             const std::function<bool(uint64_t)> & progress,
             bool deliver_mt);

    struct impl;

private:
    std::unique_ptr<impl> p;
};

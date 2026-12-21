#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

// [engram-direct] rows of a file-backed lookup table (the DeepSeek V4.1 Engram table, the qwen4exp PLE
// n-gram table) served from a bounded row cache instead of the mapped file. A batch's missing rows are
// read with O_DIRECT in one io_uring submission (a pread pool where io_uring is refused), so the table
// never enters the page cache and the reads are in flight together instead of one page fault at a time.

struct llama_engram_cache_params {
    std::string path;
    size_t  base_offs = 0;  // file offset of table row 0
    size_t  row_bytes = 0;
    int64_t n_rows    = 0;  // rows in the table
    int64_t n_cache   = 0;  // rows kept between batches
    int64_t n_batch   = 0;  // most ids one map() call may carry
    int     bulk_pct  = 25; // share of n_cache that bulk (prefill) batches may keep
    int     io        = 0;  // 0 auto, 1 io_uring, 2 pread pool
    int     qd        = 128; // reads in flight
    int     n_threads = 32; // pread pool size
    int     keepalive_ms = 0;
    bool    warm      = true; // a worker thread reads announced rows ahead of their batch
};

struct llama_engram_cache_stats {
    uint64_t maps      = 0;
    uint64_t ids       = 0;
    uint64_t hits      = 0; // ids found resident, duplicates in a batch included
    uint64_t misses    = 0; // distinct rows read
    uint64_t reads     = 0; // I/O requests after coalescing
    uint64_t bytes     = 0; // bytes read from the device
    uint64_t evictions = 0;
    uint64_t warmed    = 0; // rows read ahead by warm()
    uint64_t pings     = 0; // keepalive reads
    int64_t  t_read_us = 0; // time map() waited for reads
    int64_t  t_map_us  = 0; // all of map()
    int64_t  resident  = 0;
};

struct llama_engram_cache {
    // nullptr (and a log line) when the file cannot be opened with O_DIRECT or memory cannot be reserved
    static std::unique_ptr<llama_engram_cache> create(const llama_engram_cache_params & params);

    ~llama_engram_cache();

    // ids are table rows; on return each is the slot in data() that holds that row. bulk admits the
    // batch's new rows under the bulk cap. the slots of this call and the previous one stay valid
    // until the call after next, so one consumer may still read the previous batch.
    void map(int32_t * ids, size_t n, bool bulk);

    // rows a coming batch will map: queued now, read on the warm worker after launch(), as bulk rows. a map that
    // finds a row still being read waits for it. at most one batch of ids is queued; the rest is dropped
    void warm(const int32_t * ids, size_t n);
    void launch();

    uint8_t * data() const;
    int64_t   n_slots() const;
    int64_t   n_batch() const; // most ids one map() takes
    size_t    row_bytes() const;
    const char * io_name() const;

    llama_engram_cache_stats stats() const;

    struct impl;

private:
    explicit llama_engram_cache(std::unique_ptr<impl> p);
    std::unique_ptr<impl> p;
};

// LLAMA_ENGRAM_* environment, read once; enabled() is LLAMA_ENGRAM_DIRECT
struct llama_engram_env {
    bool enabled      = false;
    int64_t cache_rows = 524288; // LLAMA_ENGRAM_CACHE_ROWS, or LLAMA_ENGRAM_CACHE_MIB converted per table
    int64_t cache_mib  = -1;
    int     bulk_pct   = 25;     // LLAMA_ENGRAM_BULK_PCT
    int     io         = 0;      // LLAMA_ENGRAM_IO=uring|pool
    int     qd         = 128;    // LLAMA_ENGRAM_QD
    int     n_threads  = 32;     // LLAMA_ENGRAM_THREADS
    int     keepalive_ms = 0;    // LLAMA_ENGRAM_KEEPALIVE_MS
    bool    warm       = true;   // LLAMA_ENGRAM_WARM: read announced rows ahead (llama_ple_hint)
    int     max_ubatch = 8192;   // LLAMA_ENGRAM_MAX_UBATCH: sizes the slots a batch may pin
    int     demand_tokens = 32;  // LLAMA_ENGRAM_DEMAND_TOKENS: a ubatch of more tokens is bulk

    static const llama_engram_env & get();
};

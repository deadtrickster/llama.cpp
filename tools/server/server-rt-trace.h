#pragma once

// [rt-trace] LLAMA_RT_TRACE=<prefix>: one JSONL record per scheduler step plus request lifecycle records, numbers
// only - never prompt text, completions or token ids. The loop hands records over under a short lock; a thread
// formats and writes them, and a full queue drops and counts instead of waiting.

#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

enum server_rt_trace_so : uint8_t {
    RT_SO_NONE = 0,  // stepped
    RT_SO_SLOW,      // in the slow set during a fast step
    RT_SO_POOL,      // refused admission by the KV pool
    RT_SO_RATIO,     // prefill held back for decode-only batches
    RT_SO_HOLD,      // prefill: another prompt holds the pass
    RT_SO_FULL,      // the batch or the pass budget was full
    RT_SO_WAIT,      // waiting on a parent, an audio stream, a restore or a snapshot
    RT_SO_OTHER,
};

struct server_rt_trace_seq {
    int32_t     id     = -1;   // slot
    int64_t     task   = -1;
    int8_t      cls    = 0;    // 0 interactive, 1 background
    char        st     = 'w';  // p prefill, d decode, w waiting
    int64_t     depth  = 0;    // n_past at the step start
    int64_t     rem    = 0;    // prompt tokens left to prefill
    int32_t     rows   = 0;    // tokens this sequence put in the batch
    int32_t     dp     = 0;    // draft tokens proposed this step
    int32_t     da     = 0;    // draft tokens accepted this step
    int32_t     emit   = 0;    // tokens emitted this step
    float       credit = 0;    // rt credit in tokens: + ahead of the ITL rate, - behind
    float       age_ms = -1;   // since the last emission, -1 before the first
    uint8_t     so     = RT_SO_NONE;
    bool        ended  = false;
    char        key[17] = {};  // salted session hash (16 hex), empty when none
    int64_t     n_gen0 = 0, n_dp0 = 0, n_da0 = 0;
};

struct server_rt_trace_view {
    int32_t n    = 0;   // tokens in this llama_decode call
    int32_t np   = 0;   // of which prompt tokens
    int32_t ub   = 0;   // ubatch the KV cache runs at the step's depth
    float   dec  = 0;   // ms in decode()
    float   post = 0;   // ms in post_decode(): the sync on the logits, sampling, acceptance
};

struct server_rt_trace_rec {
    int64_t  t_ns       = 0;    // steady clock at the step start
    int64_t  wall_ms    = 0;    // unix ms at the step start
    uint64_t step       = 0;    // tick counter, gaps are unsampled or empty ticks
    float    ms         = 0;    // whole tick, draft to sends
    uint8_t  kind       = 0;    // 0 all, 1 fast, 2 full
    bool     split      = false;
    uint8_t  why        = 0;    // server_rt_why
    int32_t  n          = 0;
    int32_t  np         = 0;
    int64_t  dmax       = 0;    // deepest position the batch reaches (depth + rows)
    int64_t  q[2]       = {0, 0};
    int64_t  pool_free  = -1;
    int64_t  pool_held  = -1;
    int64_t  pool_size  = -1;
    float    slow_share = 0;
    bool     nested     = false; // [layer-yield] a decode step inside a prefill's pause
    int32_t  n_yield    = 0;     // [layer-yield] decode steps that ran inside this step's pauses
    // allocations in the whole process since the previous record, -1 without the counting shim
    int64_t  n_alloc    = -1;
    int64_t  b_alloc    = -1;
    std::vector<server_rt_trace_seq>  seqs;
    std::vector<server_rt_trace_view> views;
};

class server_rt_trace {
public:
    // null unless LLAMA_RT_TRACE is set; hdr is the body of the JSON object that opens every file
    static std::unique_ptr<server_rt_trace> from_env(const std::string & hdr);

    // salted session hash of an X-Session-Id value; empty when LLAMA_RT_TRACE_SALT is unset or the id is empty
    static std::string session_key(const std::string & id);

    ~server_rt_trace();

    // whether this tick is recorded (LLAMA_RT_TRACE_EVERY)
    bool     sample();
    uint64_t step() const { return n_tick; }

    void push(server_rt_trace_rec && rec);

    // hands rec the empty seqs/views vectors of a record already written, so a step record allocates nothing
    void take_buffers(server_rt_trace_rec & rec);
    void push_line(std::string && line);  // a whole JSON object, no newline

private:
    server_rt_trace() = default;

    struct item {
        server_rt_trace_rec rec;
        std::string         line;
    };

    void enqueue(item && it);
    void run();
    void open_file();
    void write(const std::string & s);

    std::string prefix;
    std::string hdr;
    size_t      max_bytes = 256u << 20;
    int         keep      = 8;
    int         every     = 1;
    size_t      max_queue = 1u << 16;

    uint64_t n_tick = 0;

    std::mutex              mtx;
    std::condition_variable cv;
    std::vector<item>       queue;
    std::vector<std::vector<server_rt_trace_seq>>  free_seqs;  // written records' vectors, cleared, for reuse
    std::vector<std::vector<server_rt_trace_view>> free_views;
    uint64_t                n_drop = 0;
    bool                    stop   = false;

    FILE *      f       = nullptr;
    size_t      written = 0;
    std::thread th;
};

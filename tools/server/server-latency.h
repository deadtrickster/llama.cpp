#pragma once

// [latency] determinism figures: a fixed window of the last samples per kind plus totals since start, read by
// /metrics and the harness. Nothing is allocated: the window and the sort scratch are static, sized at start.

#include <cstdint>
#include <string>

enum server_latency_kind : int {
    SL_DECODE_STEP = 0, // one loop tick that decoded generated tokens: draft, forward, sampling, sends
    SL_TTFT,            // request arrival (t_arrive_us) to its first token
    SL_RESTORE,         // a request's restore of a cached state: first restoring mark to processing
    SL_COUNT,
};

const char * server_latency_name(server_latency_kind k);
void         server_latency_add(server_latency_kind k, double ms);
// appends the llamacpp:latency_* rows to out
void         server_latency_metrics(std::string & out);

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct server_task;
struct server_req_account;
struct server_req_unit;

// [req-metrics] every state an accepted request can be in while its response has not finished. The states are
// exclusive: requests_received equals requests_processing + requests_deferred + the states exported here.
enum server_req_state {
    SERVER_REQ_PARSING = 0,        // body being received or at the admission gate, or render/tokenize/ingest before a task
    SERVER_REQ_QUEUED,             // task posted and in the main queue (or declined while yielding)
    SERVER_REQ_DEFERRED,           // deferred waiting for a seat
    SERVER_REQ_IO_WAIT,            // deferred waiting on bytes moving (a fetch on the mover, or a write)
    SERVER_REQ_RESTORING,          // restoring or installing a prompt state, or waiting for restore room
    SERVER_REQ_PROCESSING,         // a seat is processing the task (counted by requests_processing)
    SERVER_REQ_SUSPENDED,          // a generation moved off its seat, waiting to resume
    SERVER_REQ_STREAMING_TAIL,     // task finished, the HTTP response is still being written or closed
    SERVER_REQ_STATE_COUNT,
};

// HTTP side: one account per POST request, one unit until its tasks are posted
std::shared_ptr<server_req_account> server_req_metrics_http_begin();
void server_req_metrics_handler_start();
void server_req_metrics_http_response_done(const std::shared_ptr<server_req_account> & acct);

// task side: attach the account's units to the posted tasks
void server_req_metrics_attach_task(server_task & task);
void server_req_metrics_attach_tasks(std::vector<server_task> & tasks);

// task side: state transitions, allocation-free atomics
void server_req_task_queued(const server_task & task);
void server_req_task_processing(const server_task & task);
void server_req_task_deferred(const server_task & task);
void server_req_task_restoring(const server_task & task);
void server_req_task_suspended(const server_task & task);
void server_req_task_released(const server_task & task);

int64_t server_req_metrics_count(server_req_state st);
// [pool-gauges] restores in flight now and the high-water mark since start
void server_req_metrics_restore_concurrency(int64_t & restoring, int64_t & restoring_peak);
void server_req_metrics_render(std::string & out);

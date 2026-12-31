#include "server-req-metrics.h"
#include "server-task.h"

#include <atomic>
#include <cinttypes>
#include <cstdio>
#include <mutex>

// [req-metrics] the account of accepted requests. Every unit sits in exactly one state; the sum of all states
// equals requests_received. Transitions are two atomic increments on the hot path (the loop's defer/launch and
// the HTTP accept/response), nothing is allocated after the unit itself is made.
struct server_req_unit {
    std::atomic<int>                     state{SERVER_REQ_STATE_COUNT};
    std::shared_ptr<std::atomic<bool>>   http_done;
};

namespace {

std::atomic<int64_t> g_req_count[SERVER_REQ_STATE_COUNT];
std::atomic<int64_t> g_req_received{0};
// [pool-gauges] high-water mark of the restoring state since start
std::atomic<int64_t> g_restoring_peak{0};

thread_local std::shared_ptr<server_req_account> tl_req_account;

void note_restoring_peak() {
    const int64_t now = g_req_count[SERVER_REQ_RESTORING].load(std::memory_order_relaxed);
    int64_t peak = g_restoring_peak.load(std::memory_order_relaxed);
    while (now > peak && !g_restoring_peak.compare_exchange_weak(peak, now, std::memory_order_relaxed)) {
    }
}

void req_unit_apply(server_req_unit & u, int to) {
    int from = u.state.load(std::memory_order_acquire);
    while (true) {
        if (from == -1 || from == to) {
            return;
        }
        // a unit whose response already finished goes straight to DONE once its task is done
        if (to == SERVER_REQ_STREAMING_TAIL && u.http_done && u.http_done->load(std::memory_order_relaxed)) {
            to = -1;
        }
        if (u.state.compare_exchange_weak(from, to, std::memory_order_acq_rel)) {
            if (from >= 0 && from < SERVER_REQ_STATE_COUNT) {
                g_req_count[from].fetch_sub(1, std::memory_order_relaxed);
            }
            if (to >= 0 && to < SERVER_REQ_STATE_COUNT) {
                g_req_count[to].fetch_add(1, std::memory_order_relaxed);
            } else {
                g_req_received.fetch_sub(1, std::memory_order_relaxed);
            }
            if (from == SERVER_REQ_RESTORING || to == SERVER_REQ_RESTORING) {
                note_restoring_peak();
            }
            return;
        }
    }
}

std::shared_ptr<server_req_unit> req_unit_new(int st, const std::shared_ptr<std::atomic<bool>> & http_done) {
    auto u    = std::make_shared<server_req_unit>();
    u->state.store(st, std::memory_order_relaxed);
    u->http_done = http_done;
    g_req_count[st].fetch_add(1, std::memory_order_relaxed);
    g_req_received.fetch_add(1, std::memory_order_relaxed);
    return u;
}

bool req_task_tracked(server_task_type type) {
    switch (type) {
        case SERVER_TASK_TYPE_COMPLETION:
        case SERVER_TASK_TYPE_INFILL:
        case SERVER_TASK_TYPE_TRANSCRIBE_RT:
        case SERVER_TASK_TYPE_REALTIME:
        case SERVER_TASK_TYPE_EMBEDDING:
        case SERVER_TASK_TYPE_RERANK:
        case SERVER_TASK_TYPE_TTS:
        case SERVER_TASK_TYPE_DECISION:
            return true;
        default:
            return false;
    }
}

void req_task_set(const server_task & task, int st) {
    if (task.runit) {
        req_unit_apply(*task.runit, st);
    }
}

} // namespace

struct server_req_account {
    std::shared_ptr<std::atomic<bool>> http_done = std::make_shared<std::atomic<bool>>(false);
    mutable std::mutex                 mu;
    std::vector<std::shared_ptr<server_req_unit>> units;
    std::shared_ptr<server_req_unit>   pending; // the request's unit before its tasks are posted

    std::shared_ptr<server_req_unit> take_pending() {
        std::lock_guard<std::mutex> lk(mu);
        auto u = std::move(pending);
        pending.reset();
        return u;
    }

    std::shared_ptr<server_req_unit> new_unit(int st) {
        auto u = req_unit_new(st, http_done);
        std::lock_guard<std::mutex> lk(mu);
        units.push_back(u);
        return u;
    }
};

std::shared_ptr<server_req_account> server_req_metrics_http_begin() {
    auto acct = std::make_shared<server_req_account>();
    acct->pending = req_unit_new(SERVER_REQ_PARSING, acct->http_done);
    acct->units.push_back(acct->pending);
    tl_req_account = acct;
    return acct;
}

void server_req_metrics_handler_start() {
    if (!tl_req_account || !tl_req_account->pending) {
        return;
    }
    req_unit_apply(*tl_req_account->pending, SERVER_REQ_PARSING);
}

void server_req_metrics_http_response_done(const std::shared_ptr<server_req_account> & acct) {
    if (!acct || acct->http_done->exchange(true, std::memory_order_acq_rel)) {
        return;
    }
    if (tl_req_account == acct) {
        tl_req_account.reset();
    }
    {
        std::lock_guard<std::mutex> lk(acct->mu);
        // the pre-task unit has no server work behind it: it ends with the response
        if (acct->pending) {
            req_unit_apply(*acct->pending, -1);
            acct->pending.reset();
        }
    }
    // a task unit in the tail ends now; one still queued, deferred or processing stays live until its task
    // ends, so requests_received still counts the work the server has not finished for it
    for (const auto & u : acct->units) {
        if (u->state.load(std::memory_order_acquire) == SERVER_REQ_STREAMING_TAIL) {
            req_unit_apply(*u, -1);
        }
    }
}

void server_req_metrics_attach_task(server_task & task) {
    if (!tl_req_account) {
        return;
    }
    if (!req_task_tracked(task.type)) {
        return;
    }
    auto acct = tl_req_account;
    auto u = acct->take_pending();
    if (u) {
        req_unit_apply(*u, SERVER_REQ_QUEUED);
    } else {
        u = acct->new_unit(SERVER_REQ_QUEUED);
    }
    task.runit = std::move(u);
}

void server_req_metrics_attach_tasks(std::vector<server_task> & tasks) {
    if (!tl_req_account) {
        return;
    }
    std::vector<server_task *> tracked;
    for (auto & task : tasks) {
        if (!req_task_tracked(task.type)) {
            continue;
        }
        tracked.push_back(&task);
        for (auto & child : task.child_tasks) {
            tracked.push_back(&child);
        }
    }
    if (tracked.empty()) {
        return;
    }
    auto acct = tl_req_account;
    for (size_t i = 0; i < tracked.size(); ++i) {
        auto u = i == 0 ? acct->take_pending() : nullptr;
        if (u) {
            req_unit_apply(*u, SERVER_REQ_QUEUED);
        } else {
            u = acct->new_unit(SERVER_REQ_QUEUED);
        }
        tracked[i]->runit = std::move(u);
    }
}

void server_req_task_queued(const server_task & task) {
    req_task_set(task, SERVER_REQ_QUEUED);
}

void server_req_task_processing(const server_task & task) {
    req_task_set(task, SERVER_REQ_PROCESSING);
}

void server_req_task_restoring(const server_task & task) {
    req_task_set(task, SERVER_REQ_RESTORING);
}

void server_req_task_suspended(const server_task & task) {
    req_task_set(task, SERVER_REQ_SUSPENDED);
}

void server_req_task_released(const server_task & task) {
    req_task_set(task, SERVER_REQ_STREAMING_TAIL);
}

void server_req_task_deferred(const server_task & task) {
    if (!task.runit) {
        return;
    }
    int st = SERVER_REQ_DEFERRED;
    if ((task.fetch_key >> 63) != 0) {
        st = SERVER_REQ_RESTORING;         // a sliced install owns a seat and fills it between decodes
    } else if (task.fetch_key != 0 || task.io_wait) {
        st = SERVER_REQ_IO_WAIT;           // reading a record on the mover, or waiting for a write to land
    } else if (task.restore_wait_deadline_ms != 0 || task.arena_wait_started_ms != 0) {
        st = SERVER_REQ_RESTORING;         // waiting for the cells/arena a restore needs
    }
    req_unit_apply(*task.runit, st);
}

int64_t server_req_metrics_count(server_req_state st) {
    if (st < 0 || st >= SERVER_REQ_STATE_COUNT) {
        return 0;
    }
    return g_req_count[st].load(std::memory_order_relaxed);
}

void server_req_metrics_restore_concurrency(int64_t & restoring, int64_t & restoring_peak) {
    restoring      = g_req_count[SERVER_REQ_RESTORING].load(std::memory_order_relaxed);
    restoring_peak = g_restoring_peak.load(std::memory_order_relaxed);
}

void server_req_metrics_render(std::string & out) {
    const int64_t received  = g_req_received.load(std::memory_order_relaxed);
    const int64_t parsing   = g_req_count[SERVER_REQ_PARSING].load(std::memory_order_relaxed);
    const int64_t queued    = g_req_count[SERVER_REQ_QUEUED].load(std::memory_order_relaxed);
    const int64_t io_wait   = g_req_count[SERVER_REQ_IO_WAIT].load(std::memory_order_relaxed);
    const int64_t restoring = g_req_count[SERVER_REQ_RESTORING].load(std::memory_order_relaxed);
    const int64_t susp      = g_req_count[SERVER_REQ_SUSPENDED].load(std::memory_order_relaxed);
    const int64_t tail      = g_req_count[SERVER_REQ_STREAMING_TAIL].load(std::memory_order_relaxed);

    char buf[4096];
    snprintf(buf, sizeof(buf),
             "# HELP llamacpp:requests_received Requests accepted by HTTP whose response has not finished\n"
             "# TYPE llamacpp:requests_received gauge\n"
             "llamacpp:requests_received %" PRId64 "\n"
             "# HELP llamacpp:requests_parsing Requests receiving their body or at the admission gate, rendering, tokenizing or ingesting before a task is posted\n"
             "# TYPE llamacpp:requests_parsing gauge\n"
             "llamacpp:requests_parsing %" PRId64 "\n"
             "# HELP llamacpp:requests_queued Requests posted and waiting in the main task queue\n"
             "# TYPE llamacpp:requests_queued gauge\n"
             "llamacpp:requests_queued %" PRId64 "\n"
             "# HELP llamacpp:requests_io_wait Requests deferred while waiting on bytes moving\n"
             "# TYPE llamacpp:requests_io_wait gauge\n"
             "llamacpp:requests_io_wait %" PRId64 "\n"
             "# HELP llamacpp:requests_restoring Requests restoring or installing a prompt state\n"
             "# TYPE llamacpp:requests_restoring gauge\n"
             "llamacpp:requests_restoring %" PRId64 "\n"
             "# HELP llamacpp:requests_suspended Generations moved off their seat, waiting to resume\n"
             "# TYPE llamacpp:requests_suspended gauge\n"
             "llamacpp:requests_suspended %" PRId64 "\n"
             "# HELP llamacpp:requests_streaming_tail Requests whose task finished while the response is still writing\n"
             "# TYPE llamacpp:requests_streaming_tail gauge\n"
             "llamacpp:requests_streaming_tail %" PRId64 "\n",
             received, parsing, queued, io_wait, restoring, susp, tail);
    out += buf;
}

#include "server-task.h"
#include "server-queue.h"
#include "server-req-metrics.h"
#include "server-common.h"

#include "log.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <thread>

#define QUE_INF(fmt, ...) LOG_INF("que  %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define QUE_WRN(fmt, ...) LOG_WRN("que  %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define QUE_ERR(fmt, ...) LOG_ERR("que  %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define QUE_DBG(fmt, ...) LOG_DBG("que  %12.*s: " fmt, 12, __func__, __VA_ARGS__)

#define RES_INF(fmt, ...) LOG_INF("res  %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define RES_WRN(fmt, ...) LOG_WRN("res  %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define RES_ERR(fmt, ...) LOG_ERR("res  %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define RES_DBG(fmt, ...) LOG_DBG("res  %12.*s: " fmt, 12, __func__, __VA_ARGS__)

//
// server_queue
//

static bool task_resets_idle_timer(server_task_type type) {
    return type != SERVER_TASK_TYPE_METRICS;
}

// [queue-cap] bytes from an env var that holds either a byte count or MiB
static size_t queue_env_bytes(const char * bytes_env, const char * mib_env, size_t def_bytes) {
    if (const char * e = getenv(bytes_env); e != nullptr && *e != '\0') {
        return (size_t) std::max<double>(0.0, atof(e));
    }
    if (const char * e = getenv(mib_env); e != nullptr && *e != '\0') {
        return (size_t) std::max<double>(0.0, atof(e) * (1024.0 * 1024.0));
    }
    return def_bytes;
}

// what a waiting task holds: the base object, its prompt tokens, the params' buffers and its children
static size_t estimate_task_bytes(const server_task & t) {
    size_t b = sizeof(server_task);
    b += t.tokens.capacity() * sizeof(llama_token);
    b += t.tokens.n_media() * 128;
    b += t.params.prediction.capacity() * sizeof(llama_token);
    b += t.params.control_audio.capacity() * sizeof(float);
    b += t.params.control_text.capacity() + t.params.oaicompat_model.capacity() +
         t.params.oaicompat_cmpl_id.capacity() + t.params.control_cmpl_id.capacity();
    b += t.params.antiprompt.capacity() * sizeof(std::string);
    for (const auto & s : t.params.antiprompt) {
        b += s.capacity();
    }
    b += t.params.response_fields.capacity() * sizeof(std::string);
    for (const auto & s : t.params.response_fields) {
        b += s.capacity();
    }
    b += t.params.lora.size() * 64;
    b += t.decision.labels.capacity() * sizeof(llama_token);
    b += t.decision.label_groups.capacity() * sizeof(int32_t);
    b += t.decision.label_pos.capacity() * sizeof(int32_t);
    b += t.decision.markers.capacity() * sizeof(int32_t);
    b += t.decision.span.capacity() * sizeof(int32_t);
    b += t.decision.span_types.capacity() * sizeof(int32_t);
    b += t.decision.attn_scope.capacity() * sizeof(int32_t);
    b += t.pool.span.capacity() * sizeof(int32_t);
    b += t.pool.groups.capacity() * sizeof(std::vector<int32_t>);
    for (const auto & g : t.pool.groups) {
        b += g.capacity() * sizeof(int32_t);
    }
    b += t.cli_prompt.capacity() + t.delta_lookup_id.capacity() + t.delta_flush_id.capacity();
    b += t.session_id.capacity() + t.trace_key.capacity() + t.router_req.capacity() + t.cache_owner.capacity();
    b += sizeof(t.tts_inp);
    for (const auto & child : t.child_tasks) {
        b += estimate_task_bytes(child);
    }
    return b;
}

size_t server_queue::cap_bytes() {
    static const size_t cap = queue_env_bytes("LLAMA_SERVER_TASK_QUEUE_BYTES", "LLAMA_SERVER_TASK_QUEUE_MIB", 256u << 20);
    return cap;
}

int server_queue::post(server_task && task, bool front) {
    std::unique_lock<std::mutex> lock(mutex_tasks);
    GGML_ASSERT(task.id != -1);
    const size_t bytes = estimate_task_bytes(task);
    const size_t cap   = cap_bytes();
    if (task.is_work() && cap > 0 && queued_task_bytes.load(std::memory_order_relaxed) + bytes > cap) {
        n_task_refused.fetch_add(1, std::memory_order_relaxed);
        return -1;
    }
    // if this is cancel task make sure to clean up pending tasks
    if (task.type == SERVER_TASK_TYPE_CANCEL) {
        cleanup_pending_task(task.id_target);
    }
    const int  task_id     = task.id;
    const bool reset_timer = task_resets_idle_timer(task.type);
    task.queue_bytes = bytes;
    queued_task_bytes.fetch_add(bytes, std::memory_order_relaxed);
    QUE_DBG("new task, id = %d, front = %d\n", task_id, front);
    if (front) {
        queue_tasks.push_front(std::move(task));
    } else {
        queue_tasks.push_back(std::move(task));
    }
    invalidate_cell_head_locked();
    if (reset_timer) {
        time_last_task = ggml_time_ms();
    }
    condition_tasks.notify_one();
    return task_id;
}

void server_queue::post_next_response() {
    std::unique_lock<std::mutex> lock(mutex_tasks);
    next_response  = true;
    time_last_task = ggml_time_ms();
    condition_tasks.notify_one();
}

int server_queue::post(std::vector<server_task> && tasks, bool front) {
    std::unique_lock<std::mutex> lock(mutex_tasks);
    size_t add_bytes = 0;
    bool   has_work  = false;
    for (const auto & task : tasks) {
        add_bytes += estimate_task_bytes(task);
        has_work  |= task.is_work();
    }
    const size_t cap = cap_bytes();
    if (has_work && cap > 0 && queued_task_bytes.load(std::memory_order_relaxed) + add_bytes > cap) {
        n_task_refused.fetch_add(1, std::memory_order_relaxed);
        return -1;
    }
    bool reset_timer = false;
    for (auto & task : tasks) {
        if (task.id == -1) {
            task.id = id++;
        }
        // if this is cancel task make sure to clean up pending tasks
        if (task.type == SERVER_TASK_TYPE_CANCEL) {
            cleanup_pending_task(task.id_target);
        }
        reset_timer |= task_resets_idle_timer(task.type);
        task.queue_bytes = estimate_task_bytes(task);
        queued_task_bytes.fetch_add(task.queue_bytes, std::memory_order_relaxed);
        QUE_DBG("new task, id = %d/%d, front = %d\n", task.id, (int) tasks.size(), front);
        if (front) {
            queue_tasks.push_front(std::move(task));
        } else {
            queue_tasks.push_back(std::move(task));
        }
    }
    invalidate_cell_head_locked();
    if (reset_timer) {
        time_last_task = ggml_time_ms();
    }
    condition_tasks.notify_one();
    return 0;
}

void server_queue::defer(server_task && task) {
    std::unique_lock<std::mutex> lock(mutex_tasks);
    QUE_DBG("defer task, id = %d, state rank %d\n", task.id, task.residency);
    // the age is counted from the FIRST defer: a task that loses the seat twice has still waited since it
    // first asked, and that is what the aging bound promises
    if (task.t_deferred_ms == 0) {
        task.t_deferred_ms = ggml_time_ms();
    }
    // arrival order, kept across re-defers: the list order is not, because a re-deferred task goes to the back
    if (task.defer_seq < 0) {
        task.defer_seq = get_next_id_for_defer();
    }
    // [pool-restore-wait] remember the earliest bound among launches waiting for pool cells, so the loop's
    // 1 s wake can ask whether one has expired without walking the list
    if (task.restore_wait_deadline_ms != 0
            && (restore_wait_earliest_ms == 0 || task.restore_wake_ms() < restore_wait_earliest_ms)) {
        restore_wait_earliest_ms = task.restore_wake_ms();
    }
    deferred_wait_events |= task.wait_events;
    if (task.restore_wait_stall_due != 0) {
        const uint64_t e = restore_stall_earliest.load(std::memory_order_relaxed);
        if (e == 0 || task.restore_wait_stall_due < e) {
            restore_stall_earliest.store(task.restore_wait_stall_due, std::memory_order_relaxed);
        }
    }
    invalidate_cell_head_locked();
    server_req_task_deferred(task);
    queued_task_bytes.fetch_add(task.queue_bytes, std::memory_order_relaxed);
    queue_tasks_deferred.push_back(std::move(task));
    time_last_task = ggml_time_ms();
    condition_tasks.notify_one();
}

int server_queue::get_new_id() {
    std::unique_lock<std::mutex> lock(mutex_tasks);
    int new_id = id++;
    return new_id;
}

void server_queue::pop_deferred_task(int id_slot, const std::function<int(const server_task &)> & rank_fn) {
    std::unique_lock<std::mutex> lock(mutex_tasks);
    if (!queue_tasks_deferred.empty()) {
        auto pick = queue_tasks_deferred.end();

        // try to find a task that uses the specified slot: it waits for THIS seat and nothing else can
        // serve it, so it keeps its claim. -1 means "no particular seat" (the fetch poll): it must not match
        // every unpinned task, which is what it did and what made the poll pop the list head, unpriced and
        // unready, instead of the task whose bytes had arrived
        if (id_slot >= 0) {
            for (auto it = queue_tasks_deferred.begin(); it != queue_tasks_deferred.end(); ++it) {
                if (it->id_slot == id_slot) {
                    pick = it;
                    break;
                }
            }
        }

        // otherwise the cheapest state wins: a conversation still resident in the KV resumes with a
        // pointer move, one in the RAM tier pays a copy, one on NVMe a read and a copy, and one with
        // nothing cached pays a prefill. The class of work comes first: an interactive request (a person
        // waiting on this answer) takes the seat before a job result, before background work. Equal ranks
        // keep the order they arrived in. Aging overrides both - a task that has waited deferred_aging_ms
        // is ranked as resident, so a stream of cheap arrivals cannot starve a costly one.
        // A rank of -1 from rank_fn means the server is not ranking at all (no hint on any task, no flag):
        // the order is arrival, exactly as it was before admission priced anything
        if (pick == queue_tasks_deferred.end()) {
            const int64_t now   = ggml_time_ms();
            bool          ranking = false;
            const auto ready = [&](const server_task & t) {
                // [mover] its read landed: that is the event it waited for, whatever its cell bound says
                if (t.fetch_key != 0) {
                    return !fetch_ready || fetch_ready(t.fetch_key);
                }
                // [pool-restore-wait] a launch waiting for a wait other than a read is ready when its bound
                // passes and not before: its retry is asked for by its event, and treating it as ready while
                // it waits would make every unrelated pop cycle it through a defer and a re-defer
                if (t.restore_wait_deadline_ms != 0) {
                    return now >= t.restore_wake_ms();
                }
                // [wait-event] a waiter whose event did not move would go straight back and the wake would be lost
                return !t.wait_armed || !wait_ready || wait_ready(t);
            };

            // [seat-priority] the class comes before everything else: an aged batch task (0), interactive (1),
            // batch (2). Without --seat-priority every task is class 0 and the order is what it was
            const auto seat_class = [&](const server_task & t) {
                if (!seat_priority) {
                    return 0;
                }
                if (t.priority == 0) {
                    return 1;
                }
                return seat_priority_max_passes > 0 && t.n_seat_passed >= seat_priority_max_passes ? 0 : 2;
            };

            // asked once per task, outside the comparison, so a ranking function that is not free cannot
            // make this quadratic
            std::vector<std::pair<int, int>> priced;   // (lane, rank), parallel to the list
            priced.reserve(queue_tasks_deferred.size());
            for (const auto & t : queue_tasks_deferred) {
                if (!ready(t)) {
                    priced.emplace_back(INT32_MAX, INT32_MAX);   // its bytes are not here: not a candidate
                    continue;
                }
                const bool aged = now - t.t_deferred_ms >= deferred_aging_ms;
                const int  lane = aged ? -1 : std::max(0, t.lane);
                const int  rank = rank_fn ? rank_fn(t) : -1;
                if (rank >= 0) {
                    ranking = true;
                }
                // aged, both the class and the state stop counting: the task has waited its bound and is
                // ordered by arrival again, which is what the bound promises
                priced.emplace_back(lane, aged ? 0 : (rank < 0 ? 3 : rank));
            }

            if (ranking) {
                int                    best_cls  = INT32_MAX;
                int                    best_lane = INT32_MAX;
                int                    best_rank = INT32_MAX;
                server_task_arrival    best_arr  = { INT64_MAX, -1 };
                size_t  i = 0;
                for (auto it = queue_tasks_deferred.begin(); it != queue_tasks_deferred.end(); ++it, ++i) {
                    const int lane = priced[i].first;
                    const int rank = priced[i].second;
                    if (lane == INT32_MAX) {
                        continue;
                    }
                    const int cls = seat_class(*it);
                    const server_task_arrival arr = it->arrival_key();
                    // an aged tie is broken by arrival, not by where the task sits in the list: a re-deferred
                    // task goes to the back, so list order would let it jump a task that arrived earlier
                    if (cls < best_cls || (cls == best_cls && (lane < best_lane || (lane == best_lane &&
                            (rank < best_rank || (rank == best_rank && arr < best_arr)))))) {
                        best_cls  = cls;
                        best_lane = lane;
                        best_rank = rank;
                        best_arr  = arr;
                        pick      = it;
                    }
                }
            } else {
                // arrival order inside a class: the earliest arrival (first defer, or X-Queue-Since)
                int                 best_cls = INT32_MAX;
                server_task_arrival best_arr = { INT64_MAX, -1 };
                for (auto it = queue_tasks_deferred.begin(); it != queue_tasks_deferred.end(); ++it) {
                    if (!ready(*it)) {
                        continue;
                    }
                    const int cls = seat_class(*it);
                    const server_task_arrival arr = it->arrival_key();
                    if (cls < best_cls || (cls == best_cls && arr < best_arr)) {
                        best_cls = cls;
                        best_arr = arr;
                        pick     = it;
                    }
                }
            }

            // [seat-priority] a handover to an interactive task passes every waiting batch one over once; an aged
            // batch task that wins starts aging again
            if (seat_priority && pick != queue_tasks_deferred.end()) {
                const int cls_pick = seat_class(*pick);
                if (cls_pick == 1) {
                    for (auto & t : queue_tasks_deferred) {
                        if (&t != &*pick && seat_class(t) == 2 && ready(t)) {
                            t.n_seat_passed++;
                        }
                    }
                } else if (cls_pick == 0 && pick->priority != 0) {
                    QUE_INF("[seat-priority] batch task %d goes first after %d handovers to interactive tasks\n",
                            pick->id, pick->n_seat_passed);
                    pick->n_seat_passed = 0;
                }
            }
        }

        if (pick == queue_tasks_deferred.end()) {
            // every deferred task is waiting for its bytes: nothing to move, and the fetch's completion will ask
            // again
            time_last_task = ggml_time_ms();
            condition_tasks.notify_one();
            return;
        }

        QUE_DBG("pop deferred task, id_task = %d, state rank %d, waited %lld ms, %zu deferred\n",
                pick->id, pick->residency, (long long) (ggml_time_ms() - pick->t_deferred_ms),
                queue_tasks_deferred.size());
        server_req_task_queued(*pick);
        queue_tasks.emplace_front(std::move(*pick));
        queue_tasks_deferred.erase(pick);
        invalidate_cell_head_locked();
        recompute_restore_wait_locked();
    }

    time_last_task = ggml_time_ms();
    condition_tasks.notify_one();
}

size_t server_queue::n_deferred_interactive() {
    std::unique_lock<std::mutex> lock(mutex_tasks);
    size_t n = 0;
    for (const auto & t : queue_tasks_deferred) {
        n += t.priority == 0 || (seat_priority_max_passes > 0 && t.n_seat_passed >= seat_priority_max_passes);
    }
    // popped for a seat and not yet handed one: a completed read moves its task here before the loop serves it
    for (const auto & t : queue_tasks) {
        n += t.priority == 0 && (t.type == SERVER_TASK_TYPE_COMPLETION || t.type == SERVER_TASK_TYPE_INFILL);
    }
    return n;
}

size_t server_queue::pop_restore_waits(uint8_t events) {
    std::unique_lock<std::mutex> lock(mutex_tasks);
    if ((deferred_wait_events & events) == 0) {
        return 0;
    }
    size_t n = 0;
    // [backfill] the heads go first, in arrival order: a later arrival popped by the same event must not take the
    // cells a head is about to ask for
    std::deque<server_task> heads;
    for (auto it = queue_tasks_deferred.begin(); it != queue_tasks_deferred.end();) {
        if ((it->wait_events & events) == 0) {
            ++it;
            continue;
        }
        server_req_task_queued(*it);
        heads.push_back(std::move(*it));
        it = queue_tasks_deferred.erase(it);
        n++;
    }
    for (auto it = heads.rbegin(); it != heads.rend(); ++it) {
        queue_tasks.push_front(std::move(*it));
    }
    if (n > 0) {
        invalidate_cell_head_locked();
        recompute_restore_wait_locked();
        time_last_task = ggml_time_ms();
        condition_tasks.notify_one();
    }
    return n;
}

size_t server_queue::pop_restore_stalls(uint64_t pass) {
    std::unique_lock<std::mutex> lock(mutex_tasks);
    size_t n = 0;
    std::deque<server_task> heads;
    for (auto it = queue_tasks_deferred.begin(); it != queue_tasks_deferred.end();) {
        if (it->restore_wait_stall_due == 0 || it->restore_wait_stall_due > pass) {
            ++it;
            continue;
        }
        // spent here: a task deferred again before its launch (no seat) must not be popped on every pass
        it->restore_wait_stall_due   = 0;
        it->restore_wait_stall_fired = true;
        server_req_task_queued(*it);
        heads.push_back(std::move(*it));
        it = queue_tasks_deferred.erase(it);
        n++;
    }
    for (auto it = heads.rbegin(); it != heads.rend(); ++it) {
        queue_tasks.push_front(std::move(*it));
    }
    // recomputed even when nothing was due: a stale earliest bound must not make every pass walk the list
    recompute_restore_wait_locked();
    if (n > 0) {
        invalidate_cell_head_locked();
        time_last_task = ggml_time_ms();
        condition_tasks.notify_one();
    }
    return n;
}

size_t server_queue::pop_deferred_if(const std::function<bool(const server_task &)> & pred) {
    std::unique_lock<std::mutex> lock(mutex_tasks);
    size_t n = 0;
    std::deque<server_task> picked;
    for (auto it = queue_tasks_deferred.begin(); it != queue_tasks_deferred.end();) {
        if (!pred(*it)) {
            ++it;
            continue;
        }
        server_req_task_queued(*it);
        picked.push_back(std::move(*it));
        it = queue_tasks_deferred.erase(it);
        n++;
    }
    for (auto it = picked.rbegin(); it != picked.rend(); ++it) {
        queue_tasks.push_front(std::move(*it));
    }
    if (n > 0) {
        invalidate_cell_head_locked();
        recompute_restore_wait_locked();
        time_last_task = ggml_time_ms();
        condition_tasks.notify_one();
    }
    return n;
}

server_queue::cell_head_info server_queue::cell_head() {
    std::unique_lock<std::mutex> lock(mutex_tasks);
    if (!cell_head_dirty) {
        return cell_head_cache;
    }
    cell_head_info h;
    for (const auto * q : { &queue_tasks_deferred, &queue_tasks }) {
        for (const auto & w : *q) {
            if (w.restore_wait_deadline_ms == 0 || w.io_wait) {
                continue;
            }
            const int                 lane = std::max(0, w.lane);
            const server_task_arrival arr  = w.arrival_key();
            if (!h.set || lane < h.lane || (lane == h.lane && arr < h.arrival)) {
                h.set        = true;
                h.id         = w.id;
                h.lane       = lane;
                h.need       = w.restore_wait_need;
                h.started_ms = w.restore_wait_started_ms;
                h.arrival    = arr;
            }
        }
    }
    cell_head_cache = h;
    cell_head_dirty = false;
    return h;
}

size_t server_queue::pop_all_deferred() {
    std::unique_lock<std::mutex> lock(mutex_tasks);
    const size_t n = queue_tasks_deferred.size();
    for (auto & t : queue_tasks_deferred) {
        server_req_task_queued(t);
        queue_tasks.push_back(std::move(t));
    }
    queue_tasks_deferred.clear();
    invalidate_cell_head_locked();
    if (n > 0) {
        recompute_restore_wait_locked();
        time_last_task = ggml_time_ms();
        condition_tasks.notify_one();
    }
    return n;
}

bool server_queue::is_shutting_down() {
    std::unique_lock<std::mutex> lock(mutex_tasks);
    return shutting_down;
}

void server_queue::begin_shutdown() {
    std::unique_lock<std::mutex> lock(mutex_tasks);
    shutting_down = true;
    condition_tasks.notify_all();
}

bool server_queue::begin_drain(int64_t bound_ms) {
    std::unique_lock<std::mutex> lock(mutex_tasks);
    // asleep there is nothing to let finish, and a wake would load the model the stop is about to free
    if (!loop_running || sleeping || !running || shutting_down) {
        return false;
    }
    drain_deadline_ms = ggml_time_ms() + bound_ms;
    draining.store(true, std::memory_order_relaxed);
    condition_tasks.notify_all();
    return true;
}

void server_queue::waiting_work(std::vector<int> & queued, std::vector<int> & deferred) {
    std::unique_lock<std::mutex> lock(mutex_tasks);
    for (const auto * q : { &queue_tasks, &queue_tasks_unhandled }) {
        for (const auto & t : *q) {
            if (t.is_work()) {
                queued.push_back(t.id);
            }
        }
    }
    for (const auto & t : queue_tasks_deferred) {
        if (t.is_work()) {
            deferred.push_back(t.id);
        }
    }
}

bool server_queue::drain_check(std::unique_lock<std::mutex> & lock) {
    if (!drain_begun) {
        drain_begun = true;
        lock.unlock();
        if (on_drain_begin) {
            on_drain_begin();
        }
        lock.lock();
    }
    bool over = ggml_time_ms() >= drain_deadline_ms;
    if (!over) {
        lock.unlock();
        const bool left = on_drain_poll && on_drain_poll();
        lock.lock();
        over = !left;
    }
    if (over) {
        running = false;
        condition_tasks.notify_all();
    }
    return over;
}

void server_queue::wait_until_no_sleep() {
    std::unique_lock<std::mutex> lock(mutex_tasks);
    if (sleeping && !shutting_down) {
        if (!req_stop_sleeping) {
            QUE_DBG("%s", "requesting to stop sleeping\n");
            req_stop_sleeping = true;
            condition_tasks.notify_one(); // only main thread is waiting on this
        }
        QUE_DBG("%s", "waiting until no sleep\n");
        condition_tasks.wait(lock, [&]{
            return !sleeping;
        });
    }
    n_inflight++;
}

void server_queue::release_inflight() {
    std::unique_lock<std::mutex> lock(mutex_tasks);
    GGML_ASSERT(n_inflight > 0);
    n_inflight--;
}

void server_queue::terminate() {
    std::unique_lock<std::mutex> lock(mutex_tasks);
    running = false;
    condition_tasks.notify_all();
}

bool server_queue::process_new_tasks(bool is_yielding) {
    if (!is_yielding) {
        std::unique_lock<std::mutex> lock(mutex_tasks);
        next_response = false; // this pass is the one it asked for
    }
    while (true) {
        std::unique_lock<std::mutex> lock(mutex_tasks);
        if (!running) {
            QUE_DBG("%s", "terminate\n");
            if (!is_yielding) {
                lock.unlock();
                if (on_stopped) {
                    on_stopped();
                }
            }
            return true;
        }
        if (queue_tasks.empty()) {
            return false;
        }
        server_task task = std::move(queue_tasks.front());
        queue_tasks.pop_front();
        queued_task_bytes.fetch_sub(task.queue_bytes, std::memory_order_relaxed);
        invalidate_cell_head_locked();
        lock.unlock();

        QUE_DBG("processing task, id = %d\n", task.id);
        if (!callback_new_task(std::move(task), is_yielding)) {
            // set it aside, do not put it back in the queue, else we offer it again in a loop
            GGML_ASSERT(is_yielding && "a task can only be declined while yielding");
            QUE_DBG("task declined, id = %d\n", task.id);
            lock.lock();
            queued_task_bytes.fetch_add(task.queue_bytes, std::memory_order_relaxed);
            queue_tasks_unhandled.push_back(std::move(task));
        }
    }
}

void server_queue::worker_loop() {
    while (true) {
        {
            std::unique_lock<std::mutex> lock(mutex_tasks);
            // wait on busy instead of yielding - busy stays set even when the yield already ended
            worker.cv.wait(lock, [&]{
                return worker.stop || worker.busy;
            });
            if (worker.stop) {
                return;
            }
        }

        // process tasks while the yield is active
        while (true) {
            bool terminated = false;
            try {
                // note: do not hold any lock here, the callback may post new tasks
                terminated = process_new_tasks(true);
            } catch (...) {
                std::unique_lock<std::mutex> lock(mutex_tasks);
                worker.exception = std::current_exception();
                break;
            }

            std::unique_lock<std::mutex> lock(mutex_tasks);
            if (terminated || worker.stop || !worker.yielding) {
                break;
            }
            if (!queue_tasks.empty()) {
                continue; // a new task arrived in the meantime
            }
            condition_tasks.wait(lock, [&]{
                return worker.stop || !running || !worker.yielding || !queue_tasks.empty();
            });
        }

        // signal to yield_to_queue() that no more tasks will be processed
        {
            std::unique_lock<std::mutex> lock(mutex_tasks);
            worker.busy = false;
        }
        condition_tasks.notify_all();
    }
}

void server_queue::worker_stop() {
    if (!worker.thread.joinable()) {
        return;
    }
    {
        std::unique_lock<std::mutex> lock(mutex_tasks);
        worker.stop = true;
    }
    worker.cv.notify_one();
    condition_tasks.notify_all();
    worker.thread.join();
}

void server_queue::yield_run(void * work, void (*fn)(void *)) {
    GGML_ASSERT(worker.thread.joinable() && "yield_to_queue() requires start_loop() to be running");

    QUE_DBG("%s", "yielding to queue\n");

    {
        std::unique_lock<std::mutex> lock(mutex_tasks);
        GGML_ASSERT(!worker.busy && "yield_to_queue() cannot be nested");
        worker.busy     = true;
        worker.yielding = true;
    }
    worker.cv.notify_one();

    // run the work on the current thread, so that all ggml compute stays on the same thread
    std::exception_ptr exception;
    try {
        fn(work);
    } catch (...) {
        exception = std::current_exception();
    }

    {
        std::unique_lock<std::mutex> lock(mutex_tasks);

        // the yield is over, wait for the worker to finish its current task
        worker.yielding = false;
        condition_tasks.notify_all();
        condition_tasks.wait(lock, [&]{
            return !worker.busy;
        });

        // put the declined tasks back, keeping their order
        while (!queue_tasks_unhandled.empty()) {
            queue_tasks.push_front(std::move(queue_tasks_unhandled.back()));
            queue_tasks_unhandled.pop_back();
        }
        invalidate_cell_head_locked();

        // make sure to avoid idle timeout here
        time_last_task = ggml_time_ms();

        // an exception from work() takes precedence over the one from the worker
        if (!exception) {
            std::swap(exception, worker.exception);
        } else {
            worker.exception = nullptr;
        }
    }

    QUE_DBG("%s", "done yielding to queue\n");

    // note: rethrow only after the declined tasks are back in the queue, so they are not lost
    if (exception) {
        std::rethrow_exception(exception);
    }
}

void server_queue::start_loop(int64_t idle_sleep_ms, std::function<bool()> ram_pressure,
                              std::function<bool()> periodic_wake) {
    time_last_task = ggml_time_ms();

    // spawn the worker thread used by yield_to_queue()
    GGML_ASSERT(!worker.thread.joinable() && "start_loop() is already running");
    worker.stop     = false;
    worker.busy     = false;
    worker.yielding = false;
    worker.thread = std::thread([this]() { worker_loop(); });
    {
        std::unique_lock<std::mutex> lock(mutex_tasks);
        loop_running = true;
    }

    constexpr auto max_wait_time = std::chrono::seconds(1);
    auto should_sleep = [&]() -> bool {
        // caller must hold mutex_tasks
        if (idle_sleep_ms < 0 || n_inflight > 0 || draining.load(std::memory_order_relaxed)) {
            return false;
        }
        // [sleep-pressure] idle alone is not enough: the sleep unloads the model
        // and drains the RAM cache, so it must only fire when that RAM is actually
        // worth reclaiming (the cache near its limit). Otherwise a quiet-but-small
        // cache pays a reload + reprefill for nothing.
        if (ram_pressure && !ram_pressure()) {
            return false;
        }
        int64_t now = ggml_time_ms();
        return (now - time_last_task) >= idle_sleep_ms;
    };

    while (true) {
        QUE_DBG("%s", "processing new tasks\n");
        if (process_new_tasks(false)) {
            break; // terminate
        }

        // all tasks in the current loop is processed, slots data is now ready
        QUE_DBG("%s", "update slots\n");

        // this will run the main inference process for all slots
        const int64_t t_update_slots = ggml_time_ms();
        callback_update_slots();
        {
            // update_slots() may take a while to finish, we need to make sure it's not counted as idle
            // shift instead of reset, so that non-task_resets_idle_timer tasks do not delay the sleep
            std::unique_lock<std::mutex> lock(mutex_tasks);
            const int64_t now = ggml_time_ms();
            time_last_task = std::min(now, time_last_task + (now - t_update_slots));
        }

        QUE_DBG("%s", "waiting for new tasks\n");
        while (true) {
            std::unique_lock<std::mutex> lock(mutex_tasks);
            // [drain] the loop thread owns the seats, so it is the one that sees when the drain is over
            if (draining.load(std::memory_order_relaxed)) {
                drain_check(lock);
            }
            if (!running || !queue_tasks.empty() || next_response || wake_requested) {
                wake_requested = false;
                break; // go back to process new tasks or terminate
            }

            // no tasks, check for sleeping state
            if (should_sleep()) {
                QUE_INF("%s", "entering sleeping state\n");
                sleeping = true;
                // cleared before the teardown, not after it: the callbacks run without the lock, and a request that
                // asks for the wake while they run must find the flag still set when the wait begins, or its wake
                // is lost and the server sleeps until something else arrives
                req_stop_sleeping = false;
                // the callbacks tear the context down, which waits on the cache's writer and on the backends: run
                // them without the queue's lock, or a shutdown that needs it waits for the teardown it asked for
                lock.unlock();
                // Call order cb0 -> cb1 -> cb{N}
                for (auto & cb : callback_sleeping_state) {
                    cb(true);
                }
                lock.lock();
                // wait until we are requested to exit sleeping state
                condition_tasks.wait(lock, [&]{
                    return (!running || req_stop_sleeping || shutting_down);
                });
                if (!running || shutting_down) { // may have changed during sleep
                    sleeping = false;
                    lock.unlock();
                    if (on_stopped) {
                        on_stopped();
                    }
                    break; // terminate: the spill is on disk, nothing is loaded again
                }
                QUE_INF("%s", "exiting sleeping state\n");
                req_stop_sleeping = false;
                // and the wake loads the model: same reason, no lock held while it runs
                lock.unlock();
                // Call order cb{N} -> cb1 -> cb0
                for (size_t i = callback_sleeping_state.size(); i > 0; i--) {
                    callback_sleeping_state[i - 1](false);
                }
                lock.lock();
                sleeping = false;
                time_last_task = ggml_time_ms();
                condition_tasks.notify_all(); // notify wait_until_no_sleep()
                break; // process new tasks
            } else {
                // wait for new tasks or timeout for checking sleeping condition
                const auto max_wait = std::chrono::duration_cast<std::chrono::milliseconds>(max_wait_time);
                auto wait_time = max_wait;
                if (draining.load(std::memory_order_relaxed)) {
                    // [drain] never asleep past the drain's bound
                    wait_time = std::min(max_wait, std::max(std::chrono::milliseconds(1),
                                                           std::chrono::milliseconds(drain_deadline_ms - ggml_time_ms())));
                }
                bool res = condition_tasks.wait_for(lock, wait_time, [&]{
                    return (!queue_tasks.empty() || next_response || !running || wake_requested
                            || draining.load(std::memory_order_relaxed));
                });
                if (res) {
                    wake_requested = false;
                    break; // new task arrived or terminate
                }
                if (periodic_wake) {
                    // called without the queue's lock: it asks the server, and the server asks the queue back
                    lock.unlock();
                    const bool wake = periodic_wake();
                    lock.lock();
                    if (wake) {
                        // nothing to do, but the main loop has work of its own that must not wait for a task:
                        // go round the outer loop so update_slots() runs. the idle timer is shifted by the
                        // pass below, so this costs the sleep feature nothing
                        break;
                    }
                }
                // otherwise, loop again to check sleeping condition
            }
        }
    }

    worker_stop();

    {
        std::unique_lock<std::mutex> lock(mutex_tasks);
        loop_running = false;
    }
}

void server_queue::wake() {
    wake_requested = true;
    condition_tasks.notify_one();
}

void server_queue::cleanup_pending_task(int id_target) {
    // no need lock because this is called exclusively by post()
    // [queue-pos] a deferred task waiting for a read or an install: the restore it leaves behind was cancelled
    for (const auto & t : queue_tasks_deferred) {
        if (t.id == id_target && t.fetch_key != 0) {
            cancelled_keys[cancelled_next] = t.fetch_key;
            cancelled_next = (cancelled_next + 1) % n_cancelled_keys;
        }
    }
    // [hol] a cancelled head of the line: the launches waiting behind it ask again
    bool head_gone = false;
    for (const auto * q : { &queue_tasks, &queue_tasks_deferred }) {
        for (const auto & t : *q) {
            head_gone |= t.id == id_target && t.restore_wait_deadline_ms != 0;
        }
    }
    // [req-metrics] a removed task's request is done being served here: its unit enters the response tail
    for (const auto * q : { &queue_tasks, &queue_tasks_unhandled, &queue_tasks_deferred }) {
        for (const auto & t : *q) {
            if (t.id == id_target) {
                server_req_task_released(t);
                for (const auto & child : t.child_tasks) {
                    server_req_task_released(child);
                }
            }
        }
    }
    auto erase_id = [&](std::deque<server_task> & q) {
        for (auto it = q.begin(); it != q.end();) {
            if (it->id == id_target) {
                queued_task_bytes.fetch_sub(it->queue_bytes, std::memory_order_relaxed);
                it = q.erase(it);
            } else {
                ++it;
            }
        }
    };
    erase_id(queue_tasks);
    // a task declined while yielding is not in queue_tasks yet, but it can still be cancelled
    erase_id(queue_tasks_unhandled);
    erase_id(queue_tasks_deferred);
    if (head_gone) {
        for (auto & t : queue_tasks_deferred) {
            server_req_task_queued(t);
            queue_tasks.push_back(std::move(t));
        }
        queue_tasks_deferred.clear();
    }
    invalidate_cell_head_locked();
    // [pool-restore-wait] a cancelled launch must not keep the loop waking for its bound
    recompute_restore_wait_locked();
}

//
// [queue-pos]
//

// a sliced restore's key (server_prompt_cache::install_key_bit): the task holds the seat the install fills
static bool task_holds_seat(const server_task & t) {
    return (t.fetch_key >> 63) != 0;
}

static bool task_waits(const server_task & t) {
    return t.defer_seq >= 0 && !task_holds_seat(t);
}

void server_queue::queue_position(const std::unordered_set<int> & ids, int & pos, int & depth) {
    std::unique_lock<std::mutex> lock(mutex_tasks);
    // [queue-since] the place is arrival order, the same key pop_deferred_task picks by
    bool                mine_set = false;
    server_task_arrival mine;
    depth = 0;
    const auto scan = [&](const std::deque<server_task> & q) {
        for (const auto & t : q) {
            if (!task_waits(t)) {
                continue;
            }
            depth++;
            if (ids.count(t.id) != 0) {
                const server_task_arrival arr = t.arrival_key();
                if (!mine_set || arr < mine) {
                    mine_set = true;
                    mine     = arr;
                }
            }
        }
    };
    scan(queue_tasks_deferred);
    scan(queue_tasks);
    scan(queue_tasks_unhandled);
    pos = 0;
    if (!mine_set) {
        return;
    }
    const auto ahead = [&](const std::deque<server_task> & q) {
        for (const auto & t : q) {
            if (task_waits(t) && t.arrival_key() <= mine) {
                pos++;
            }
        }
    };
    ahead(queue_tasks_deferred);
    ahead(queue_tasks);
    ahead(queue_tasks_unhandled);
}

int server_queue::eta_waiters(eta_waiter_in * out, int cap, int & n_total) {
    std::unique_lock<std::mutex> lock(mutex_tasks);
    int n = 0;
    n_total = 0;
    for (const auto * q : { &queue_tasks_deferred, &queue_tasks, &queue_tasks_unhandled }) {
        for (const auto & t : *q) {
            if (t.defer_seq < 0) {
                continue;
            }
            n_total++;
            if (n >= cap) {
                continue;
            }
            eta_waiter_in w;
            w.task       = t.id;
            w.arrival    = t.arrival_key();
            w.holds_seat = task_holds_seat(t);
            w.n_tokens   = (size_t) std::max(0, t.n_tokens());
            w.cached     = (size_t) std::max(0, t.eta_cached);
            w.src        = t.eta_src;
            // in line: a seat holder first, then arrival order
            int i = n++;
            while (i > 0 && (out[i - 1].holds_seat < w.holds_seat ||
                             (out[i - 1].holds_seat == w.holds_seat && w.arrival < out[i - 1].arrival))) {
                out[i] = out[i - 1];
                --i;
            }
            out[i] = w;
        }
    }
    return n;
}

int server_queue::n_waiting() {
    std::unique_lock<std::mutex> lock(mutex_tasks);
    int n = 0;
    for (const auto * q : { &queue_tasks_deferred, &queue_tasks, &queue_tasks_unhandled }) {
        for (const auto & t : *q) {
            n += task_waits(t) ? 1 : 0;
        }
    }
    return n;
}

const double server_queue::wait_bucket_le_s[server_queue::n_wait_buckets] = {
    0.1, 0.5, 1, 2, 5, 10, 30, 60, 120, 300, 600, 1800,
};

void server_queue::observe_wait(int64_t us) {
    us = std::max<int64_t>(0, us);
    const double s = us / 1e6;
    for (int i = 0; i < n_wait_buckets; i++) {
        if (s <= wait_bucket_le_s[i]) {
            wait_hist[i].fetch_add(1, std::memory_order_relaxed);
            break;
        }
    }
    wait_count.fetch_add(1, std::memory_order_relaxed);
    wait_sum_us.fetch_add(us, std::memory_order_relaxed);
}

void server_queue::wait_metrics(std::string & out, int n_gate_waiting) {
    char buf[256];
    snprintf(buf, sizeof(buf),
             "# HELP llamacpp:queue_depth Requests waiting for a seat: deferred, restore-waiting, at the HTTP admission gate\n"
             "# TYPE llamacpp:queue_depth gauge\n"
             "llamacpp:queue_depth %d\n", n_waiting() + n_gate_waiting);
    out += buf;
    out += "# HELP llamacpp:queue_wait_seconds Time from a request's arrival to its seat\n"
           "# TYPE llamacpp:queue_wait_seconds histogram\n";
    uint64_t cum = 0;
    for (int i = 0; i < n_wait_buckets; i++) {
        cum += wait_hist[i].load(std::memory_order_relaxed);
        snprintf(buf, sizeof(buf), "llamacpp:queue_wait_seconds_bucket{le=\"%g\"} %llu\n",
                 wait_bucket_le_s[i], (unsigned long long) cum);
        out += buf;
    }
    // read after the buckets, so +Inf is never below one of them
    const uint64_t n = std::max<uint64_t>(cum, wait_count.load(std::memory_order_relaxed));
    snprintf(buf, sizeof(buf),
             "llamacpp:queue_wait_seconds_bucket{le=\"+Inf\"} %llu\n"
             "llamacpp:queue_wait_seconds_sum %.6f\n"
             "llamacpp:queue_wait_seconds_count %llu\n",
             (unsigned long long) n, wait_sum_us.load(std::memory_order_relaxed) / 1e6, (unsigned long long) n);
    out += buf;
}

bool server_queue::fetch_cancelled(uint64_t key) {
    if (key == 0) {
        return false;
    }
    std::unique_lock<std::mutex> lock(mutex_tasks);
    for (const uint64_t k : cancelled_keys) {
        if (k == key) {
            return true;
        }
    }
    return false;
}

//
// server_response
//

void server_response::add_waiting_task_id(int id_task) {
    RES_DBG("add task %d to waiting list. current waiting = %d (before add)\n", id_task, (int) waiting_task_ids.size());

    std::unique_lock<std::mutex> lock(mutex_results);
    waiting_task_ids.insert(id_task);
}

void server_response::add_waiting_task_ids(const std::unordered_set<int> & id_tasks) {
    std::unique_lock<std::mutex> lock(mutex_results);

    for (const auto & id_task : id_tasks) {
        RES_DBG("add task %d to waiting list. current waiting = %d (before add)\n", id_task, (int) waiting_task_ids.size());
        waiting_task_ids.insert(id_task);
    }
}

void server_response::remove_waiting_task_id(int id_task) {
    RES_DBG("remove task %d from waiting list. current waiting = %d (before remove)\n", id_task, (int) waiting_task_ids.size());

    std::unique_lock<std::mutex> lock(mutex_results);
    waiting_task_ids.erase(id_task);
    // make sure to clean up all pending results, and give their bytes back to the budget
    size_t w = 0;
    for (size_t i = 0; i < queue_results.size(); ++i) {
        if (queue_results[i]->id == id_task) {
            continue;
        }
        if (w != i) {
            queue_results[w] = std::move(queue_results[i]);
        }
        ++w;
    }
    queue_results.resize(w);
    auto it = result_bytes_by_task.find(id_task);
    if (it != result_bytes_by_task.end()) {
        result_bytes_total = result_bytes_total > it->second ? result_bytes_total - it->second : 0;
        result_bytes_by_task.erase(it);
    }
}

void server_response::remove_waiting_task_ids(const std::unordered_set<int> & id_tasks) {
    std::unique_lock<std::mutex> lock(mutex_results);

    for (const auto & id_task : id_tasks) {
        RES_DBG("remove task %d from waiting list. current waiting = %d (before remove)\n", id_task, (int) waiting_task_ids.size());
        waiting_task_ids.erase(id_task);
        auto it = result_bytes_by_task.find(id_task);
        if (it != result_bytes_by_task.end()) {
            result_bytes_total = result_bytes_total > it->second ? result_bytes_total - it->second : 0;
            result_bytes_by_task.erase(it);
        }
    }
    // [result-cap] the plural purges the queued results too, as the singular does
    size_t w = 0;
    for (size_t i = 0; i < queue_results.size(); ++i) {
        if (id_tasks.count(queue_results[i]->id) != 0) {
            continue;
        }
        if (w != i) {
            queue_results[w] = std::move(queue_results[i]);
        }
        ++w;
    }
    queue_results.resize(w);
}

size_t server_response::result_queue_cap_bytes() {
    static const size_t cap = queue_env_bytes("LLAMA_SERVER_RESULT_QUEUE_BYTES", "LLAMA_SERVER_RESULT_QUEUE_MIB", 16u << 20);
    return cap;
}

size_t server_response::result_bytes_for(int id_task) const {
    std::unique_lock<std::mutex> lock(mutex_results);
    auto it = result_bytes_by_task.find(id_task);
    return it != result_bytes_by_task.end() ? it->second : 0;
}

bool server_response::result_queue_over(int id_task) const {
    const size_t cap = result_queue_cap_bytes();
    if (cap == 0) {
        return false;
    }
    std::unique_lock<std::mutex> lock(mutex_results);
    auto it = result_bytes_by_task.find(id_task);
    return it != result_bytes_by_task.end() && it->second >= cap;
}

size_t server_response::result_queue_bytes() const {
    std::unique_lock<std::mutex> lock(mutex_results);
    return result_bytes_total;
}

size_t server_response::result_queue_count() const {
    std::unique_lock<std::mutex> lock(mutex_results);
    return queue_results.size();
}

static server_task_result_ptr make_result_terminated(const std::unordered_set<int> & id_tasks) {
    GGML_ASSERT(!id_tasks.empty());
    auto res = std::make_unique<server_task_result_error>();
    res->id       = *id_tasks.begin();
    res->err_type = ERROR_TYPE_UNAVAILABLE;
    res->err_msg  = "server is shutting down";
    return res;
}

void server_response::notify_readers_locked(int id_task) {
    for (auto * r : readers) {
        if (r->ids->count(id_task) != 0) {
            r->cv.notify_one();
        }
    }
}

void server_response::notify_all_readers_locked() {
    for (auto * r : readers) {
        r->cv.notify_one();
    }
}

server_task_result_ptr server_response::recv(const std::unordered_set<int> & id_tasks) {
    std::unique_lock<std::mutex> lock(mutex_results);
    reader_wait  w{ &id_tasks, {} };
    reader_scope scope(readers, &w);
    while (true) {
        for (size_t i = 0; i < queue_results.size(); i++) {
            if (id_tasks.find(queue_results[i]->id) != id_tasks.end()) {
                server_task_result_ptr res = std::move(queue_results[i]);
                queue_results.erase(queue_results.begin() + i);
                const int    id   = res->id;
                const size_t n    = res->queued_bytes;
                const size_t cap  = result_queue_cap_bytes();
                size_t       before = 0, after = 0;
                auto it = result_bytes_by_task.find(id);
                if (it != result_bytes_by_task.end()) {
                    before = it->second;
                    it->second = before > n ? before - n : 0;
                    result_bytes_total = result_bytes_total > n ? result_bytes_total - n : 0;
                    after = it->second;
                    if (after == 0) {
                        result_bytes_by_task.erase(it);
                    }
                }
                if (cap > 0 && before >= cap && after < cap && wake_loop) {
                    wake_loop();
                }
                return res;
            }
        }

        if (!running) {
            RES_DBG("%s", "queue result stop\n");
            return make_result_terminated(id_tasks);
        }

        w.cv.wait(lock);
    }

    // should never reach here
}

server_task_result_ptr server_response::recv_with_timeout(const std::unordered_set<int> & id_tasks, int timeout) {
    return recv_with_timeout_ms(id_tasks, timeout * 1000);
}

server_task_result_ptr server_response::recv_with_timeout_ms(const std::unordered_set<int> & id_tasks, int timeout_ms) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    std::unique_lock<std::mutex> lock(mutex_results);
    reader_wait  w{ &id_tasks, {} };
    reader_scope scope(readers, &w);
    while (true) {
        for (int i = 0; i < (int) queue_results.size(); i++) {
            if (id_tasks.find(queue_results[i]->id) != id_tasks.end()) {
                server_task_result_ptr res = std::move(queue_results[i]);
                queue_results.erase(queue_results.begin() + i);
                const int    id   = res->id;
                const size_t n    = res->queued_bytes;
                const size_t cap  = result_queue_cap_bytes();
                size_t       before = 0, after = 0;
                auto it = result_bytes_by_task.find(id);
                if (it != result_bytes_by_task.end()) {
                    before = it->second;
                    it->second = before > n ? before - n : 0;
                    result_bytes_total = result_bytes_total > n ? result_bytes_total - n : 0;
                    after = it->second;
                    if (after == 0) {
                        result_bytes_by_task.erase(it);
                    }
                }
                if (cap > 0 && before >= cap && after < cap && wake_loop) {
                    wake_loop();
                }
                return res;
            }
        }

        if (!running) {
            RES_DBG("%s", "queue result stop\n");
            return make_result_terminated(id_tasks);
        }

        if (w.cv.wait_until(lock, deadline) == std::cv_status::timeout) {
            return nullptr;
        }
    }

    // should never reach here
}

server_task_result_ptr server_response::recv(int id_task) {
    std::unordered_set<int> id_tasks = {id_task};
    return recv(id_tasks);
}

void server_response::send(server_task_result_ptr && result) {
    RES_DBG("sending result for task id = %d\n", result->id);

    std::unique_lock<std::mutex> lock(mutex_results);
    for (const auto & id_task : waiting_task_ids) {
        if (result->id == id_task) {
            RES_DBG("task id = %d pushed to result queue\n", result->id);

            const int    id = result->id;
            const size_t n  = result->bytes_held();
            result->queued_bytes = n;
            result_bytes_by_task[id] += n;
            result_bytes_total += n;
            queue_results.emplace_back(std::move(result));
            notify_readers_locked(id);
            return;
        }
    }
}

void server_response::broadcast(server_task_result_ptr && result) {
    std::unique_lock<std::mutex> lock(mutex_results);
    for (const auto & id_task : waiting_task_ids) {
        RES_DBG("task id = %d pushed to result queue\n", id_task);
        server_task_result_ptr res_copy(result->clone());
        res_copy->id = id_task; // override id with target task id
        const size_t n = res_copy->bytes_held();
        res_copy->queued_bytes = n;
        result_bytes_by_task[id_task] += n;
        result_bytes_total += n;
        queue_results.emplace_back(std::move(res_copy));
    }
    notify_all_readers_locked();
}

void server_response::terminate() {
    std::unique_lock<std::mutex> lock(mutex_results);
    running = false;
    notify_all_readers_locked();
}

//
// server_response_reader
//

void server_response_reader::post_task(server_task && task, bool front) {
    GGML_ASSERT(id_tasks.empty() && "post_task() can only be called once per reader");
    GGML_ASSERT(!task.is_parent() && "not supported, use post_tasks() instead");
    task.index = 0;
    server_req_metrics_attach_task(task);
    id_tasks.insert(task.id);
    states.push_back(task_result_state());
    queue_results.add_waiting_task_id(task.id);
    if (queue_tasks.post(std::move(task), front) < 0) {
        server_req_task_released(task);
        queue_results.remove_waiting_task_ids(id_tasks);
        id_tasks.clear();
        states.clear();
        throw server_queue_full("task queue is full");
    }
}

void server_response_reader::post_tasks(std::vector<server_task> && tasks, const common_chat_session & session, bool front) {
    GGML_ASSERT(id_tasks.empty() && "post_tasks() can only be called once per reader");
    id_tasks = server_task::get_list_id(tasks);
    states.reserve(tasks.size());
    size_t index = 0;
    for (auto & task : tasks) {
        task.index = index++;
        states.push_back(task_result_state(session));
        // for child tasks
        for (auto & child_task : task.child_tasks) {
            child_task.index = index++;
            states.push_back(task_result_state(session));
        }
    }
    GGML_ASSERT(states.size() == id_tasks.size());
    server_req_metrics_attach_tasks(tasks);
    queue_results.add_waiting_task_ids(id_tasks);
    if (queue_tasks.post(std::move(tasks), front) < 0) {
        for (auto & task : tasks) {
            server_req_task_released(task);
            for (auto & child : task.child_tasks) {
                server_req_task_released(child);
            }
        }
        queue_results.remove_waiting_task_ids(id_tasks);
        id_tasks.clear();
        states.clear();
        throw server_queue_full("task queue is full");
    }
}

bool server_response_reader::has_next() const {
    return !cancelled && received_count < id_tasks.size();
}

// return nullptr if should_stop() is true before receiving a result
// note: if one error is received, it will stop further processing and return error result
server_task_result_ptr server_response_reader::next(const std::function<bool()> & should_stop, int poll_ms) {
    while (true) {
        server_task_result_ptr result = poll_ms > 0
            ? queue_results.recv_with_timeout_ms(id_tasks, poll_ms)
            : queue_results.recv_with_timeout(id_tasks, polling_interval_seconds);
        if (result == nullptr) {
            // timeout, check stop condition
            if (should_stop()) {
                return nullptr;
            }
        } else {
            if (result->is_error()) {
                stop(); // cancel remaining tasks
                SRV_DBG("%s", "received error result, stopping further processing\n");
                return result;
            }
            if (!states.empty()) {
                // update the generation state if needed
                const size_t idx = result->index;
                GGML_ASSERT(idx < states.size());
                result->update(states[idx]);
            }
            if (result->is_stop()) {
                received_count++;
            }
            return result;
        }
    }

    // should not reach here
}

server_response_reader::batch_response server_response_reader::wait_for_all(const std::function<bool()> & should_stop) {
    batch_response batch_res;
    batch_res.results.clear();
    batch_res.results.resize(id_tasks.size());
    while (has_next()) {
        auto res = next(should_stop);
        if (res == nullptr) {
            batch_res.is_terminated = true;
            return batch_res;
        }
        if (res->is_error()) {
            batch_res.error = std::move(res);
            return batch_res;
        }
        const size_t idx = res->index;
        GGML_ASSERT(idx < batch_res.results.size() && "index out of range");
        GGML_ASSERT(batch_res.results[idx] == nullptr && "duplicate result received");
        batch_res.results[idx] = std::move(res);
    }
    return batch_res;
}

void server_response_reader::stop() {
    queue_results.remove_waiting_task_ids(id_tasks);
    if (has_next() && !cancelled) {
        // if tasks is not finished yet, cancel them
        cancelled = true;
        std::vector<server_task> cancel_tasks;
        cancel_tasks.reserve(id_tasks.size());
        for (const auto & id_task : id_tasks) {
            SRV_WRN("cancel task, id_task = %d\n", id_task);
            server_task task(SERVER_TASK_TYPE_CANCEL);
            task.id_target = id_task;
            queue_results.remove_waiting_task_id(id_task);
            cancel_tasks.push_back(std::move(task));
        }
        // push to beginning of the queue, so it has highest priority
        queue_tasks.post(std::move(cancel_tasks), true);
    } else {
        SRV_DBG("%s", "all tasks already finished, no need to cancel\n");
    }
}

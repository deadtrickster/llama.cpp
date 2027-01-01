#pragma once

#include "server-task.h"
#include "server-sched-eta.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <string>
#include <exception>
#include <functional>
#include <type_traits>
#include <mutex>
#include <thread>
#include <vector>
#include <unordered_map>
#include <unordered_set>

// struct for managing server tasks
// in most cases, use server_response_reader to post new tasks and retrieve results
struct server_queue {
    // [queue-pos] buckets of the wait histogram, see observe_wait()
    static constexpr int n_wait_buckets = 12;

    struct cell_head_info {
        bool    set        = false;
        int     id         = -1;
        int     lane       = 1;
        size_t  need       = 0;
        int64_t started_ms = 0;
        // [queue-since] the head's arrival key: a later arrival is compared by arrival, not by task id
        server_task_arrival arrival;
    };

private:
    int id = 0;
    bool running  = true; // set to false by terminate(), also before start_loop()
    bool sleeping = false;
    bool req_stop_sleeping = false;
    bool next_response = false; // a NEXT_RESPONSE without its task object, see post_next_response()
    std::atomic<bool> wake_requested{false}; // [media-store] see wake()
    int64_t time_last_task = 0;
    int n_inflight = 0; // requests that keep the server awake, see wait_until_no_sleep()
    bool shutting_down = false; // set once, before the cache is flushed on the way out

    // [drain] a stop that lets the running requests finish, see begin_drain(). `draining` is read without the lock by
    // the handlers and the loop; the rest is guarded by mutex_tasks
    std::atomic<bool> draining{false};
    bool    drain_begun       = false; // the loop thread ran on_drain_begin
    int64_t drain_deadline_ms = 0;
    bool    loop_running      = false; // start_loop() is on the stack

    // queues
    std::deque<server_task> queue_tasks;
    std::deque<server_task> queue_tasks_deferred;
    // tasks declined while yielding, put back in queue_tasks once the yield is done
    // note: kept as a member so that cleanup_pending_task() can also reach them
    std::deque<server_task> queue_tasks_unhandled;

    // [queue-cap] bytes and refusals of the waiting tasks (queue_tasks + deferred + unhandled), against the cap
    std::atomic<size_t>   queued_task_bytes{0};
    std::atomic<uint64_t> n_task_refused{0};

    std::mutex mutex_tasks;
    std::condition_variable condition_tasks;

    // used by yield_to_queue, all fields are guarded by mutex_tasks
    struct worker_t {
        std::thread             thread;
        std::condition_variable cv;        // the worker sleeps on this until a yield starts
        std::exception_ptr      exception; // exception thrown while processing tasks, if any
        bool stop     = false;
        bool busy     = false; // set by yield_to_queue(), cleared by the worker once it is done processing tasks
        bool yielding = false; // work() is still running on the start_loop() thread
    };
    worker_t worker;

    // callback functions
    std::function<bool(server_task &&, bool)> callback_new_task;
    std::function<void(void)>                 callback_update_slots;
    std::vector<std::function<void(bool)>>    callback_sleeping_state;

public:
    ~server_queue() { worker_stop(); }

    // Add a new task to the end of the queue
    // what posting a SERVER_TASK_TYPE_NEXT_RESPONSE does (one more pass of the loop, the idle timer reset), as a
    // flag: no task is built, and a yield's worker does not decline and re-queue it
    void post_next_response();

    // [media-store] go round the loop once, without a task: room the loop waits for has come free. Takes no lock, so
    // it may run from a reference dropped under the queue's lock; a wake lost to the race is the loop's 1 s poll
    void wake();

    // [media-store] every deferred task, under the queue's lock; `fn` must not call back into the queue
    template <typename F>
    void visit_deferred(F && fn) {
        std::unique_lock<std::mutex> lock(mutex_tasks);
        for (const auto & t : queue_tasks_deferred) {
            fn(t);
        }
    }

    // [anti-churn] every deferred task, newest arrival first, so the head of the line is seen last; `fn`
    // returns false to stop early and must not call back into the queue
    template <typename F>
    void visit_deferred_newest_first(F && fn) {
        std::unique_lock<std::mutex> lock(mutex_tasks);
        std::vector<const server_task *> order;
        order.reserve(queue_tasks_deferred.size());
        for (const auto & t : queue_tasks_deferred) {
            order.push_back(&t);
        }
        std::sort(order.begin(), order.end(), [](const server_task * a, const server_task * b) {
            return b->arrival_key() < a->arrival_key();
        });
        for (const auto * t : order) {
            if (!fn(*t)) {
                break;
            }
        }
    }

    int post(server_task && task, bool front = false);

    // multi-task version of post()
    int post(std::vector<server_task> && tasks, bool front = false);

    // returns -1 (task not taken) when a work task would push the waiting bytes past the cap

    // Add a new task, but defer until one slot is available
    void defer(server_task && task);

    // [admission] how long a deferred task may lose the seat to a cheaper one before it outranks every
    // state: past this it is ranked as resident whatever its conversation costs, so nobody starves.
    // Set once, before start_loop()
    int64_t deferred_aging_ms = 2000;

    // [mover] is the record this task is waiting for read yet? Set by the server, asked while a seat is handed
    // out; a task with no fetch key (0) is always ready. A not-ready task is not moved to the main queue - the
    // one that is ready goes instead
    std::function<bool(uint64_t)> fetch_ready;
    // [wait-event] has the event a deferred task waits on moved? Set by the server and asked under the lock: a pop
    // by count must not hand its wake to a waiter that would only be deferred again
    std::function<bool(const server_task &)> wait_ready;
    // is a deferred task still waiting for the read with this key? (the mover's prune asks)
    bool deferred_with_fetch(uint64_t key) {
        std::unique_lock<std::mutex> lock(mutex_tasks);
        for (const auto & t : queue_tasks_deferred) {
            if (t.fetch_key == key) {
                return true;
            }
        }
        return false;
    }

    // [row-prefetch] is this task still queued at all (deferred, or waiting for the loop)? A read-ahead whose task
    // was cancelled or answered is dropped at once
    bool has_task(int id) {
        std::unique_lock<std::mutex> lock(mutex_tasks);
        for (const auto * q : { &queue_tasks, &queue_tasks_unhandled, &queue_tasks_deferred }) {
            for (const auto & t : *q) {
                if (t.id == id) {
                    return true;
                }
            }
        }
        return false;
    }

    // [pool-restore-wait] has a deferred launch that waits for pool cells passed its bound? The loop asks on
    // its 1 s wake and once per update pass, so an expired wait runs its prefill fallback without waiting
    // for a seat to free. The earliest bound is kept as a member so the ask is O(1)
    bool restore_wait_expired(int64_t now_ms) {
        std::unique_lock<std::mutex> lock(mutex_tasks);
        return restore_wait_earliest_ms != 0 && now_ms >= restore_wait_earliest_ms;
    }

    // [restore-priced-exit] has a deferred wait reached its stall bound? One load per pass, no lock
    bool restore_stall_due(uint64_t pass) const {
        const uint64_t e = restore_stall_earliest.load(std::memory_order_relaxed);
        return e != 0 && pass >= e;
    }

    // [restore-priced-exit] the waits whose stall bound is due go back in line to ask again. Returns how many
    size_t pop_restore_stalls(uint64_t pass);

  private:
    std::atomic<uint64_t> wait_hist[n_wait_buckets] = {};
    std::atomic<uint64_t> wait_count{0};
    std::atomic<int64_t>  wait_sum_us{0};

    // keys of restores whose task was cancelled while deferred, newest last; guarded by mutex_tasks
    static constexpr int n_cancelled_keys = 64;
    uint64_t cancelled_keys[n_cancelled_keys] = {};
    int      cancelled_next = 0;

    int64_t restore_wait_earliest_ms = 0;   // guarded by mutex_tasks; 0 = nothing waiting
    // [wait-event] which events the deferred tasks wait on, O(1) to ask without walking the list
    uint8_t deferred_wait_events = 0;
    // [restore-priced-exit] the earliest stall bound among deferred waits, in loop passes; written under
    // mutex_tasks, read by the loop without it
    std::atomic<uint64_t> restore_stall_earliest{0};
    void recompute_restore_wait_locked() {
        restore_wait_earliest_ms = 0;
        deferred_wait_events     = 0;
        uint64_t stall_earliest  = 0;
        for (const auto & t : queue_tasks_deferred) {
            deferred_wait_events |= t.wait_events;
            if (t.restore_wait_stall_due != 0 && (stall_earliest == 0 || t.restore_wait_stall_due < stall_earliest)) {
                stall_earliest = t.restore_wait_stall_due;
            }
            if (t.restore_wait_deadline_ms != 0
                    && (restore_wait_earliest_ms == 0 || t.restore_wake_ms() < restore_wait_earliest_ms)) {
                restore_wait_earliest_ms = t.restore_wake_ms();
            }
        }
        restore_stall_earliest.store(stall_earliest, std::memory_order_relaxed);
    }

    // [wait-event] the cell head is walked only when the queue changed: a pass that pops nothing must not walk
    // every waiting task (the decode step's cost would grow with the number of waiters)
    mutable bool             cell_head_dirty = true;
    mutable cell_head_info   cell_head_cache;
    void invalidate_cell_head_locked() {
        cell_head_dirty = true;
    }

  public:

    // Get the next id for creating a new task
    int get_new_id();

    int get_next_id_for_defer() { return defer_seq++; }
    int defer_seq = 0;   // arrival order of deferred tasks, a tie-break that survives a re-defer

    // Call when the state of one slot is changed, it will move one task from deferred to main queue
    // prioritize tasks that use the specified slot (otherwise, pop the first deferred task).
    // `rank_fn` prices one deferred task (the server's admission rule); -1 means "this server is not
    // ranking", and the order is arrival. It is asked here, not at defer time: a rank stamped when the
    // task was queued is stale by the time a seat frees up
    void pop_deferred_task(int id_slot, const std::function<int(const server_task &)> & rank_fn = {});

    // [restore-wait] the launches deferred on `events` (server_task::WAIT_EV_*) go back in line to ask again.
    // Returns how many. A launch whose wait did not change is deferred again by the server without a launch
    size_t pop_restore_waits(uint8_t events);

    // [wait-event] is any deferred task waiting on one of these events? O(1), guarded by mutex_tasks
    bool has_wait_event(uint8_t events) {
        std::unique_lock<std::mutex> lock(mutex_tasks);
        return (deferred_wait_events & events) != 0;
    }

    // [backfill] the launch waiting for pool cells that holds the reservation: the best class, then the earliest
    // [io-wait] a launch waiting on bytes moving (a read, or a write it owes landing) is not one of them: only a
    // memory refusal holds the reservation, so a wait on I/O leaves the head
    cell_head_info cell_head();

    // [hol] every deferred task goes back in line to ask again: a head of the line left
    size_t pop_all_deferred();

    // [wait-event] the deferred tasks `pred` picks go back in line, in list order at the front. Returns how many
    size_t pop_deferred_if(const std::function<bool(const server_task &)> & pred);

    bool has_restore_waits() {
        std::unique_lock<std::mutex> lock(mutex_tasks);
        return restore_wait_earliest_ms != 0;
    }

    // [idle-watch] every task waiting for a seat, under the lock; for a check that runs only while nothing runs
    void for_each_waiting(const std::function<void(const server_task &)> & fn) {
        std::unique_lock<std::mutex> lock(mutex_tasks);
        for (const auto * q : { &queue_tasks_deferred, &queue_tasks }) {
            for (const auto & t : *q) {
                if (t.defer_seq >= 0) {
                    fn(t);
                }
            }
        }
    }

    size_t n_deferred() {
        std::unique_lock<std::mutex> lock(mutex_tasks);
        return queue_tasks_deferred.size();
    }

    // if sleeping, request exiting sleep state and wait until it is done
    // returns immediately if not sleeping
    // the server then stays awake until the caller calls release_inflight()
    void wait_until_no_sleep();

    // a request that arrives while the server is stopping must not wake it: the wake loads the model, and the
    // stop then spends its timeout loading a model it is about to free
    void begin_shutdown();
    // [delta] a stopping server answers a delta turn 503 so the router resends it to another box
    bool is_shutting_down();

    // [drain] the stop asked for a drain (LLAMA_ARG_DRAIN_MODE live): true when the loop is up and awake, and it then
    // ends the stop itself, by terminate(), once the work in flight is done or `bound_ms` passed. False: the caller
    // stops the server as before
    bool begin_drain(int64_t bound_ms);
    bool is_draining() const {
        return draining.load(std::memory_order_relaxed);
    }
    // [drain] when the drain's bound passes, in ggml ms
    int64_t drain_deadline() {
        std::unique_lock<std::mutex> lock(mutex_tasks);
        return drain_deadline_ms;
    }
    // [drain] the tasks waiting for a seat that the model computes for, by where they wait
    void waiting_work(std::vector<int> & queued, std::vector<int> & deferred);

    // [drain] hooks of the loop thread, each called with the queue's lock let go. Set once, before start_loop()
    std::function<void()> on_drain_begin; // once, before the loop looks at anything else of the drain
    std::function<bool()> on_drain_poll;  // is a request the drain began with still in flight?
    std::function<void()> on_stopped;     // the loop ends by terminate(), the stop without a drain
    // let the server sleep again once the caller no longer uses the server state
    void release_inflight();

    bool is_sleeping() {
        std::unique_lock<std::mutex> lock(mutex_tasks);
        return sleeping;
    }

    // end the start_loop routine
    void terminate();

    /**
     * Main loop consists of these steps:
     * - Wait until a new task arrives
     * - Process the task (i.e. maybe copy data into slot)
     * - Check if multitask is finished
     * - Update all slots
     *
     * Sleeping procedure (disabled if idle_sleep_ms < 0):
     * - If there is no task after idle_sleep_ms, enter sleeping state
     *   note: metrics tasks are processed as usual, but do not reset the idle timer
     * - Call callback_sleeping_state(true)
     * - Wait until req_stop_sleeping is set to true
     * - Call callback_sleeping_state(false)
     * - Exit sleeping state
     *
     * `ram_pressure` (optional) is consulted on top of the idle timer: the server
     * only sleeps when it returns true, so an idle-but-not-pressured cache keeps
     * the model and its resident conversations loaded instead of draining them.
     *
     * `periodic_wake` (optional) is consulted when the wait times out with no task in
     * flight: returning true ends the wait, so the main loop runs one more pass. The
     * idle timer is shifted, not reset, by each pass, so this does not postpone sleep.
     */
    void start_loop(int64_t idle_sleep_ms = -1, std::function<bool()> ram_pressure = nullptr,
                    std::function<bool()> periodic_wake = nullptr);

    // while waiting for work() to finish, run process_new_tasks on the worker thread
    // returns once work() is done (may throw exceptions)
    // must be called from start_loop() thread (ideally inside callback_update_slots)
    // use case: return metrics while encode/decode is running
    // ref: https://github.com/ggml-org/llama.cpp/pull/27041
    //
    // tasks declined by callback_new_task are put back in the queue once this returns
    // work is called by reference, not wrapped in a std::function: a capturing lambda costs no allocation
    template <typename F>
    void yield_to_queue(F && work) {
        yield_run(const_cast<void *>(static_cast<const void *>(&work)),
                  [](void * w) { (*static_cast<std::remove_reference_t<F> *>(w))(); });
    }
    void yield_run(void * work, void (*fn)(void *));

    // true inside yield_to_queue(): the worker may be handling tasks, and a nested yield aborts
    bool in_yield() {
        std::unique_lock<std::mutex> lock(mutex_tasks);
        return worker.busy;
    }

    // for metrics
    // how many deferred tasks satisfy `pred`: the yield trigger asks for the ones a given seat could serve
    size_t count_deferred_if(const std::function<bool(const server_task &)> & pred) {
        std::unique_lock<std::mutex> lock(mutex_tasks);
        size_t n = 0;
        for (const auto & t : queue_tasks_deferred) {
            if (pred(t)) {
                n++;
            }
        }
        return n;
    }

    size_t queue_tasks_deferred_size() {
        std::unique_lock<std::mutex> lock(mutex_tasks);
        return queue_tasks_deferred.size();
    }

    // [seats] deferred tasks an idle seat would serve now. A task waiting for its own read or install, for bytes to
    // move, or for pool cells cannot take a seat this pass
    size_t n_deferred_seat_takers() {
        std::unique_lock<std::mutex> lock(mutex_tasks);
        size_t n = 0;
        for (const auto & t : queue_tasks_deferred) {
            if (t.fetch_key == 0 && !t.io_wait && t.restore_wait_deadline_ms == 0) {
                n++;
            }
        }
        return n;
    }

    // [queue-pos] a request's 1-based place among the tasks waiting for a seat, in arrival order, and how many wait.
    // Waiting: deferred, or back in the main queue for a retry, and holding no seat (a sliced restore holds one).
    // `pos` is 0 when none of `ids` waits. A walk of the lists under the lock, nothing allocated
    void queue_position(const std::unordered_set<int> & ids, int & pos, int & depth);

    // [eta] the tasks waiting for a seat, in arrival order (a sliced restore holding its seat first), into a fixed
    // array; returns how many were written and sets n_total to how many wait. Nothing allocated
    struct eta_waiter_in {
        int32_t             task;
        server_task_arrival arrival;
        bool                holds_seat;
        size_t              n_tokens;
        size_t              cached;
        uint8_t             src;
    };
    int eta_waiters(eta_waiter_in * out, int cap, int & n_total);
    int  n_waiting();

    // [queue-pos] time from arrival to seat, one observation per launched request: a fixed histogram
    static const double wait_bucket_le_s[n_wait_buckets];   // upper bounds in seconds; +Inf is the count
    void observe_wait(int64_t us);
    // [queue-cap] the waiting-task byte cap (--task-queue-mib, 0 = no cap)
    static size_t task_queue_cap_bytes() {
        return cap_bytes();
    }
    size_t   task_queue_bytes() const { return queued_task_bytes.load(std::memory_order_relaxed); }
    uint64_t task_queue_refused() const { return n_task_refused.load(std::memory_order_relaxed); }
    int64_t  task_queue_entries() {
        std::unique_lock<std::mutex> lock(mutex_tasks);
        return (int64_t) (queue_tasks.size() + queue_tasks_deferred.size() + queue_tasks_unhandled.size());
    }

    // the histogram and the depth in Prometheus text, appended to `out`
    void wait_metrics(std::string & out, int n_gate_waiting);

    // [queue-pos] was the restore with this key asked for by a task its client cancelled? A cancel is not a lost
    // restore, so the restore counters ask before they count a drop
    bool fetch_cancelled(uint64_t key);

    //
    // Functions below are not thread-safe, must only be used before start_loop() is called
    //

    // Register function to process a new task
    // the second argument tells whether the queue is currently yielding (see yield_to_queue)
    // only then may the callback return false to decline the task, and it must leave it
    // untouched, so that it can be put back in the queue later
    // note: while yielding, the callback runs on worker thread, not main thread
    void on_new_task(std::function<bool(server_task &&, bool)> callback) {
        callback_new_task = std::move(callback);
    }

    // Register the function to be called when all slots data is ready to be processed
    void on_update_slots(std::function<void(void)> callback) {
        callback_update_slots = std::move(callback);
    }

    // [delta] a queued task with a pinned delta state left the queue before it restored: release its pin on the loop
    std::function<void(uint64_t)> on_delta_pin_cancel;

    // Register callback for sleeping state change; multiple callbacks are allowed
    // for example: register order cb0, cb1, cb2
    // entering sleep: queue.sleeping = true --> cb0(true) --> cb1(true) --> cb2(true)
    // leaving sleep: cb2(false) --> cb1(false) --> cb0(false) --> queue.sleeping = false
    // note: caller will hold mutex_tasks while calling the callbacks
    void on_sleeping_state(std::function<void(bool)> callback) {
        callback_sleeping_state.push_back(std::move(callback));
    }

private:
    static size_t cap_bytes();
    void cleanup_pending_task(int id_target);

    // [drain] the loop thread looks at the drain before it waits: the first look runs on_drain_begin, and the drain is
    // over when nothing it began with is left or its bound passed. True when it is over: the loop then ends as after
    // terminate(). The lock is let go around each hook
    bool drain_check(std::unique_lock<std::mutex> & lock);

    // process all pending tasks in the queue
    // returns true if the queue is terminated, false if there is no more task to process
    // while yielding, declined tasks are moved to queue_tasks_unhandled
    bool process_new_tasks(bool is_yielding);

    // for worker_t
    void worker_loop();
    void worker_stop();
};

// struct for managing server responses
// in most cases, use server_response_reader to retrieve results
struct server_response {
private:
    bool running = true;

    // for keeping track of all tasks waiting for the result
    std::unordered_set<int> waiting_task_ids;

    // the main result queue (using ptr for polymorphism)
    std::vector<server_task_result_ptr> queue_results;

    // [result-cap] queued result bytes per task id and in total, for the per-task result queue budget
    std::unordered_map<int, size_t> result_bytes_by_task;
    size_t                          result_bytes_total = 0;

    mutable std::mutex mutex_results;

    // a reader blocked in recv*(): send() wakes only the readers of the result's task, so a token does not wake
    // every request waiting for a seat. Guarded by mutex_results
    struct reader_wait {
        const std::unordered_set<int> * ids;
        std::condition_variable         cv;
    };
    std::vector<reader_wait *> readers;

    // registers a reader for one recv*() call; mutex_results is held whenever the list is touched
    struct reader_scope {
        std::vector<reader_wait *> & list;
        reader_wait *                self;
        reader_scope(std::vector<reader_wait *> & list, reader_wait * self) : list(list), self(self) { list.push_back(self); }
        ~reader_scope() { list.erase(std::find(list.begin(), list.end(), self)); }
    };

    void notify_readers_locked(int id_task);
    void notify_all_readers_locked();

public:
    // add the id_task to the list of tasks waiting for response
    void add_waiting_task_id(int id_task);

    void add_waiting_task_ids(const std::unordered_set<int> & id_tasks);

    // when the request is finished, we can remove task associated with it
    void remove_waiting_task_id(int id_task);

    // remove multiple tasks from waiting list
    void remove_waiting_task_ids(const std::unordered_set<int> & id_tasks);

    // This function blocks the thread until there is a response for one of the id_tasks
    // after terminate(), return the pending results first, then an ERROR_TYPE_UNAVAILABLE error
    server_task_result_ptr recv(const std::unordered_set<int> & id_tasks);

    // same as recv(), but have timeout in seconds
    // if timeout is reached, nullptr is returned
    server_task_result_ptr recv_with_timeout(const std::unordered_set<int> & id_tasks, int timeout);

    // the same in milliseconds: a caller that must answer an HTTP request quickly polls in small steps rather
    // than waiting a whole second to find out nothing came
    server_task_result_ptr recv_with_timeout_ms(const std::unordered_set<int> & id_tasks, int timeout_ms);

    // single-task version of recv()
    server_task_result_ptr recv(int id_task);

    // Send a new result to a waiting id_task
    void send(server_task_result_ptr && result);

    // broadcast a new result to all waiting tasks
    // (used by router mode)
    void broadcast(server_task_result_ptr && result);

    // wake up all readers, used when no more results will be sent
    void terminate();

    // [result-cap] bytes one task's unconsumed results hold, and whether they are at the cap
    size_t result_bytes_for(int id_task) const;
    bool   result_queue_over(int id_task) const;
    size_t result_queue_bytes() const;
    size_t result_queue_count() const;
    // --result-queue-mib (0 = no cap): the per-task byte budget of the result queue
    static size_t result_queue_cap_bytes();

    // [result-cap] called without mutex_results held when a task's queue drops from over its cap to under it,
    // so the loop can resume a generation it held back. Set once by the server
    std::function<void()> wake_loop;
};

// RAII wrapper to make working with server_queue and server_response easier
// it provides a generator-like API for server responses
// support pooling connection state and aggregating multiple results
struct server_response_reader {
    std::unordered_set<int> id_tasks;
    server_queue & queue_tasks;
    server_response & queue_results;
    size_t received_count = 0;
    bool cancelled = false;
    int polling_interval_seconds;

    // tracking generation state and partial tool calls
    // only used by streaming completions
    std::vector<task_result_state> states;

    // should_stop function will be called each polling_interval_seconds
    server_response_reader(server_queue & queue_tasks, server_response & queue_results, int polling_interval_seconds)
        : queue_tasks(queue_tasks), queue_results(queue_results), polling_interval_seconds(polling_interval_seconds) {}
    ~server_response_reader() {
        stop();
    }

    int get_new_id() {
        return queue_tasks.get_new_id();
    }

    // if front = true, the task will be posted to the front of the queue (high priority)
    void post_task(server_task && task, bool front = false);
    void post_tasks(std::vector<server_task> && tasks, const common_chat_session & session = {}, bool front = false);
    bool has_next() const;

    // return nullptr if should_stop() is true before receiving a result
    // note: if one error is received, it will stop further processing and return error result
    // poll_ms: how long to wait between checks of should_stop(), 0 = the reader's own interval
    server_task_result_ptr next(const std::function<bool()> & should_stop, int poll_ms = 0);

    struct batch_response {
        bool is_terminated = false; // if true, indicates that processing was stopped before all results were received
        std::vector<server_task_result_ptr> results;
        server_task_result_ptr error; // nullptr if no error
    };
    // aggregate multiple results
    batch_response wait_for_all(const std::function<bool()> & should_stop);

    void stop();
};

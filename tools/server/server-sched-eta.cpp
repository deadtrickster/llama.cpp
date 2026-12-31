#include "server-sched-eta.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <limits>

static constexpr double ETA_INF = std::numeric_limits<double>::infinity();

const char * eta_src_str(eta_src s) {
    switch (s) {
        case ETA_SRC_NONE:  return "none";
        case ETA_SRC_RAM:   return "ram";
        case ETA_SRC_DISK:  return "disk";
        case ETA_SRC_PEER:  return "peer";
        case ETA_SRC_VRAM:  return "vram";
        case ETA_SRC_COUNT: break;
    }
    return "?";
}

eta_src eta_src_parse(const char * s, size_t n) {
    const auto is = [&](const char * w) { return std::strlen(w) == n && std::memcmp(s, w, n) == 0; };
    if (s == nullptr) {
        return ETA_SRC_NONE;
    }
    if (is("ram")) {
        return ETA_SRC_RAM;
    }
    if (is("disk") || is("local")) {
        return ETA_SRC_DISK;
    }
    if (is("peer")) {
        return ETA_SRC_PEER;
    }
    if (is("vram")) {
        return ETA_SRC_VRAM;
    }
    return ETA_SRC_NONE;
}

double eta_rates::restore_s(size_t cached, eta_src src) const {
    if (cached == 0 || src == ETA_SRC_NONE || src == ETA_SRC_VRAM) {
        return 0.0;
    }
    double tps = restore_tps[src];
    if (tps <= 0.0) {
        tps = restore_tps[ETA_SRC_DISK];
    }
    return tps > 0.0 ? cached / tps : ETA_INF;
}

double eta_rates::prefill_s(size_t n) const {
    if (n == 0) {
        return 0.0;
    }
    const double b   = prefill_tps_busy[std::clamp(busy, 0, 4)];
    const double tps = b > 0.0 ? b : prefill_tps;
    return tps > 0.0 ? n / tps : ETA_INF;
}

bool eta_held_reuse(const eta_snapshot::held_t & h, size_t n_tokens, size_t & cached) {
    if (h.depth > 0 && h.depth <= n_tokens) {
        cached = h.depth;
        return true;
    }
    if (h.ck > 0 && h.ck <= n_tokens) {
        cached = h.ck;
        return true;
    }
    return false;
}

void eta_turns::add(double tokens) {
    if (!(tokens >= 1.0)) {
        return;
    }
    for (double & x : w) {
        x *= 0.995;
    }
    total *= 0.995;
    const int i = std::clamp((int) std::floor(std::log2(tokens)), 0, N_BINS - 1);
    w[i] += 1.0;
    total += 1.0;
}

double eta_turns::expected_left(double n_gen, double budget_left) const {
    double sw = 0.0, s = 0.0;
    for (int i = 0; i < N_BINS; ++i) {
        const double lo = std::ldexp(1.0, i), hi = std::ldexp(1.0, i + 1);
        if (w[i] <= 0.0 || hi <= n_gen) {
            continue;
        }
        // the part of the bin past n, at its middle
        const double from = std::max(lo, n_gen);
        const double frac = (hi - from) / (hi - lo);
        sw += w[i] * frac;
        s  += w[i] * frac * ((from + hi) / 2.0 - n_gen);
    }
    if (sw <= 1e-9) {
        return -1.0;
    }
    const double left = s / sw;
    return budget_left >= 0.0 ? std::min(left, budget_left) : left;
}

double eta_turns::mass() const {
    double s = 0.0;
    for (const double x : w) {
        s += x;
    }
    return s;
}

double eta_turns::cdf(double tokens) const {
    const double m = mass();
    if (m <= 0.0 || tokens <= 0.0) {
        return 0.0;
    }
    double s = 0.0;
    for (int i = 0; i < N_BINS; ++i) {
        if (w[i] <= 0.0) {
            continue;
        }
        const double lo = std::ldexp(1.0, i), hi = std::ldexp(1.0, i + 1);
        if (tokens >= hi) {
            s += w[i];
            continue;
        }
        if (tokens > lo) {
            s += w[i] * (tokens - lo) / (hi - lo);
        }
        break;
    }
    return std::clamp(s / m, 0.0, 1.0);
}

double eta_turns::quantile(double q) const {
    const double m = mass();
    if (m <= 0.0) {
        return -1.0;
    }
    const double at = std::clamp(q, 0.0, 1.0) * m;
    double acc = 0.0;
    for (int i = 0; i < N_BINS; ++i) {
        if (w[i] <= 0.0) {
            continue;
        }
        const double lo = std::ldexp(1.0, i), hi = std::ldexp(1.0, i + 1);
        if (at <= acc + w[i]) {
            return lo + (hi - lo) * std::clamp((at - acc) / w[i], 0.0, 1.0);
        }
        acc += w[i];
    }
    for (int i = N_BINS - 1; i >= 0; --i) {
        if (w[i] > 0.0) {
            return std::ldexp(1.0, i + 1);
        }
    }
    return -1.0;
}

double eta_turns::left_quantile(double n_gen, double budget_left, double q) const {
    if (mass() <= 0.0) {
        return -1.0;
    }
    const double f = cdf(n_gen);
    if (f >= 1.0 - 1e-9) {
        return -1.0;   // no finished turn ran past n
    }
    const double v = quantile(f + std::clamp(q, 0.0, 1.0) * (1.0 - f));
    if (v < 0.0) {
        return -1.0;
    }
    const double left = std::max(0.0, v - n_gen);
    return budget_left >= 0.0 ? std::min(left, budget_left) : left;
}

// P(Binom(n, p) >= j), summed out from the mode so the terms neither overflow nor underflow
static double eta_binom_tail(int n, double p, int j) {
    if (j <= 0) {
        return 1.0;
    }
    if (j > n) {
        return 0.0;
    }
    p = std::clamp(p, 1e-12, 1.0 - 1e-12);
    const int k0 = std::clamp((int) std::floor((n + 1) * p), 0, n);
    const double peak = std::exp(std::lgamma(n + 1.0) - std::lgamma(k0 + 1.0) - std::lgamma(n - k0 + 1.0) +
                                 k0 * std::log(p) + (n - k0) * std::log(1.0 - p));
    double s    = k0 >= j ? peak : 0.0;
    double term = peak;
    for (int k = k0 + 1; k <= n; ++k) {
        term *= (double) (n - k + 1) / k * p / (1.0 - p);
        if (k >= j) {
            s += term;
        }
    }
    term = peak;
    for (int k = k0 - 1; k >= 0; --k) {
        term *= (double) (k + 1) / (n - k) * (1.0 - p) / p;
        if (k >= j) {
            s += term;
        }
    }
    return std::clamp(s, 0.0, 1.0);
}

double eta_turns::order_p(int n, int j) {
    if (n <= 0 || j <= 0) {
        return 0.0;
    }
    if (j > n) {
        j = n;
    }
    double lo = 0.0, hi = 1.0;
    for (int it = 0; it < 32; ++it) {
        const double p = 0.5 * (lo + hi);
        if (eta_binom_tail(n, p, j) < 0.5) {
            lo = p;
        } else {
            hi = p;
        }
    }
    return 0.5 * (lo + hi);
}

void eta_state::reset(int seats_, size_t pool_cells_, size_t cells_free_, const eta_turns * hist, double turn_tps_) {
    seats       = std::max(1, seats_);
    pool_cells  = pool_cells_;
    cells_free  = (int64_t) cells_free_;
    t_floor     = 0.0;
    placed      = 0;
    seats_now   = seats;
    spare_now   = cells_free;
    head_s      = ETA_INF;
    head_cells  = 0;
    head        = false;
    no_backfill = false;
    n_jobs      = 0;
    turns       = hist != nullptr ? *hist : eta_turns{};
    turn_tps    = turn_tps_;
    n_random    = 0;
}

bool eta_state::hold(double end_s, size_t cells) {
    seats_now--;
    return insert(end_s, cells);
}

bool eta_state::hold_seat(double n_gen, double gen, double budget, double end_s, size_t cells) {
    eta_job j;
    j.end_s = end_s;
    j.cells = cells;
    j.kind  = (gen > 0.0 && std::isfinite(end_s)) ? 1 : 0;
    j.a     = n_gen;
    j.b     = gen;
    j.c     = budget;
    if (j.kind != 0) {
        n_random++;
    }
    seats_now--;
    return insert(j);
}

bool eta_state::insert(const eta_job & j) {
    if (n_jobs >= ETA_MAX_JOBS) {
        return false;
    }
    int i = n_jobs++;
    while (i > 0 && jobs[i - 1].end_s > j.end_s) {
        jobs[i] = jobs[i - 1];
        --i;
    }
    jobs[i] = j;
    return true;
}

bool eta_state::insert(double end_s, size_t cells) {
    eta_job j;
    j.end_s = end_s;
    j.cells = cells;
    return insert(j);
}

// [eta-order] when a job gives its seat back at level p of the finished turns' distribution
static double eta_job_end(const eta_state & st, const eta_job & j, double p) {
    if (j.kind == 1) {
        if (j.b <= 0.0) {
            return j.end_s;
        }
        const double left = st.turns.left_quantile(j.a, j.c, p);
        return left >= 0.0 ? left / j.b : j.end_s;
    }
    if (j.kind == 2) {
        if (st.turn_tps <= 0.0) {
            return j.end_s;
        }
        const double tok = st.turns.quantile(p);
        return tok >= 0.0 ? j.a + j.b + tok / st.turn_tps : j.end_s;
    }
    return j.end_s;
}

// the earliest time from t_floor at which a seat is free and `need` cells are; a seat alone into *seat_s.
// [eta-order] the ends are read at the level of the rank the schedule needs: a seat frees at the j-th smallest of
// the jobs' ends, whose median for a heavy-tailed turn length is well under the mean of every draw
static double eta_start(const eta_state & st, size_t need, double * seat_s) {
    if (!std::isfinite(st.t_floor)) {
        *seat_s = ETA_INF;
        return ETA_INF;
    }
    if (st.pool_cells > 0) {
        need = std::min(need, st.pool_cells);
    }
    struct eta_end_t {
        double t;
        size_t cells;
        bool   point;
    };
    eta_end_t ends[ETA_MAX_JOBS];
    double p       = 0.5;
    double done    = ETA_INF;
    double seat_at = ETA_INF;
    for (int it = 0; it < 4; ++it) {
        for (int i = 0; i < st.n_jobs; ++i) {
            ends[i] = { eta_job_end(st, st.jobs[i], p), st.jobs[i].cells, st.jobs[i].kind == 0 };
        }
        std::sort(ends, ends + st.n_jobs, [](const eta_end_t & a, const eta_end_t & b) { return a.t < b.t; });
        double  t        = st.t_floor;
        int     k        = 0;
        int     rank     = 0;
        int64_t released = 0;
        while (k < st.n_jobs && ends[k].t <= t) {
            released += (int64_t) ends[k].cells;
            k++;
        }
        done    = ETA_INF;
        seat_at = ETA_INF;
        for (;;) {
            const bool seat = st.n_jobs - k < st.seats;
            if (seat && !std::isfinite(seat_at)) {
                seat_at = t;
            }
            if (seat && st.cells_free + released >= (int64_t) need) {
                done = t;
                break;
            }
            if (k >= st.n_jobs || !std::isfinite(ends[k].t)) {
                break;
            }
            t = ends[k].t;
            while (k < st.n_jobs && ends[k].t <= t) {
                released += (int64_t) ends[k].cells;
                k++;
            }
            rank = k;
        }
        if (!std::isfinite(done) || rank <= 0 || st.n_random <= 0) {
            break;
        }
        int n_point = 0;
        for (int i = 0; i < rank && i < st.n_jobs; ++i) {
            n_point += ends[i].point ? 1 : 0;
        }
        const int j = rank - n_point;
        if (j <= 0) {
            break;
        }
        const double pn = eta_turns::order_p(st.n_random, std::min(j, st.n_random));
        if (std::fabs(pn - p) < 0.01) {
            break;
        }
        p = pn;
    }
    *seat_s = seat_at;
    return done;
}

eta_parts eta_place_fill(const eta_state & st, size_t cells, double fill_s, bool rates_known, double turn_s) {
    eta_parts p;
    p.cells   = st.pool_cells > 0 ? std::min(cells, st.pool_cells) : cells;
    p.ahead   = st.placed;
    p.start_s = eta_start(st, p.cells, &p.seat_s);
    // EASY: a free seat now, and cells the head never needs, or the head's own cells when it is done before the
    // head starts
    if (!st.no_backfill && !(p.start_s <= 0.0) && st.seats_now > 0 && std::isfinite(fill_s)) {
        const bool spare    = (int64_t) p.cells <= st.spare_now;
        const bool finishes = st.head && fill_s + std::max(0.0, turn_s) <= st.head_s &&
                              (int64_t) p.cells <= st.spare_now + (int64_t) st.head_cells;
        if (spare || finishes) {
            p.start_s  = 0.0;
            p.seat_s   = 0.0;
            p.backfill = true;
        }
    }
    p.total_s = p.start_s + fill_s;
    p.known   = rates_known && std::isfinite(p.total_s);
    return p;
}

eta_parts eta_place(const eta_state & st, const eta_rates & r, size_t n_tokens, size_t cached, eta_src src) {
    cached = std::min(cached, n_tokens);
    const double restore = r.restore_s(cached, src);
    const double prefill = r.prefill_s(n_tokens - cached);
    const size_t cells   = n_tokens + (size_t) std::max(0.0, r.turn_tokens);
    eta_parts p = eta_place_fill(st, cells, r.fixed_s + restore + prefill, r.prefill_tps > 0.0 && r.turn_s > 0.0,
                                 r.turn_s);
    p.restore_s = restore;
    p.prefill_s = prefill;
    p.fixed_s   = r.fixed_s;
    // [eta-order] the saved state of a queued request is read into the prefetch arena while the request waits for
    // its seat, so that read overlaps the wait instead of following it
    if (std::isfinite(p.start_s) && std::isfinite(restore)) {
        p.total_s = std::max(p.start_s, restore) + r.fixed_s + prefill;
    }
    return p;
}

void eta_commit(eta_state & st, const eta_parts & p, double turn_s) {
    st.placed++;
    if (!std::isfinite(p.start_s) || !std::isfinite(p.total_s)) {
        // a line that never moves: nothing behind it is known, and what it takes now no backfill has
        if (p.start_s <= 0.0) {
            st.seats_now--;
            st.spare_now -= (int64_t) p.cells;
        }
        st.t_floor   = ETA_INF;
        st.seats_now = std::min(st.seats_now, 0);
        return;
    }
    st.cells_free -= (int64_t) p.cells;
    if (p.start_s <= 0.0) {
        st.seats_now--;
        st.spare_now -= (int64_t) p.cells;
    } else if (!st.head) {
        st.head       = true;
        st.head_s     = p.start_s;
        st.head_cells = p.cells;
        st.spare_now -= (int64_t) p.cells;
    }
    // a backfill jumped the line: the FIFO floor stays where the line is
    if (!p.backfill) {
        st.t_floor = std::max(st.t_floor, p.start_s);
    }
    // holders that ended before the floor gave their cells back for good: no later placement looks earlier
    int k = 0;
    while (k < st.n_jobs && st.jobs[k].end_s <= st.t_floor) {
        st.cells_free += (int64_t) st.jobs[k].cells;
        k++;
    }
    if (k > 0) {
        std::memmove(st.jobs, st.jobs + k, (size_t) (st.n_jobs - k) * sizeof(eta_job));
        st.n_jobs -= k;
    }
    eta_job j;
    j.end_s = p.total_s + std::max(0.0, turn_s);
    j.cells = p.cells;
    // [eta-order] a queued seat: its end is a finished turn past its start and fill, not that turn's mean
    j.kind  = 2;
    j.a     = p.start_s;
    j.b     = std::max(0.0, p.total_s - p.start_s);
    j.c     = 0.0;
    if (!st.insert(j)) {
        st.t_floor = ETA_INF;   // past the table: not modelled
    } else {
        st.n_random++;
    }
}

double eta_snapshot::eta_of(int32_t task, int32_t * pos) const {
    for (int i = 0; i < n_listed; ++i) {
        if (listed[i].task == task) {
            if (pos != nullptr) {
                *pos = listed[i].pos;
            }
            return listed[i].eta_s;
        }
    }
    return -1.0;
}

void eta_board::publish(const eta_snapshot & s) {
    std::lock_guard<std::mutex> lk(mtx_);
    const uint64_t seq = snap_.seq + 1;
    snap_       = s;
    snap_.seq   = seq;
    snap_.valid = true;
}

uint64_t eta_key_hash(const char * s, size_t n) {
    uint64_t h = 1469598103934665603ULL;   // FNV-1a
    for (size_t i = 0; i < n; ++i) {
        h ^= (uint8_t) s[i];
        h *= 1099511628211ULL;
    }
    return h == 0 ? 1 : h;
}

eta_parts eta_board::probe(size_t n_tokens, size_t cached, eta_src src, int64_t now_ms, eta_meta * meta,
                           uint64_t key, size_t * cached_out, eta_src * src_out) const {
    std::lock_guard<std::mutex> lk(mtx_);
    eta_parts p;
    if (key != 0) {
        for (int i = 0; i < snap_.n_held; ++i) {
            size_t c = 0;
            if (snap_.held[i].key == key && eta_held_reuse(snap_.held[i], n_tokens, c)) {
                cached = c;
                src    = (eta_src) snap_.held[i].src;
                break;
            }
        }
    }
    if (cached_out != nullptr) {
        *cached_out = cached;
    }
    if (src_out != nullptr) {
        *src_out = src;
    }
    if (!snap_.valid) {
        return p;
    }
    p = eta_place(snap_.tail, snap_.rates, n_tokens, cached, src);
    const double age = std::max<int64_t>(0, now_ms - snap_.t_ms) / 1000.0;
    if (std::isfinite(p.start_s)) {
        p.start_s = std::max(0.0, p.start_s - age);
        p.total_s = std::max(p.start_s, p.restore_s) + p.fixed_s + p.prefill_s;
    }
    if (std::isfinite(p.seat_s)) {
        p.seat_s = std::max(0.0, p.seat_s - age);
    }
    if (meta != nullptr) {
        meta->age_ms      = std::max<int64_t>(0, now_ms - snap_.t_ms);
        meta->seats       = snap_.tail.seats;
        meta->n_running   = snap_.n_running;
        meta->n_waiting   = snap_.n_waiting;
        meta->n_gate      = snap_.n_gate;
        meta->cells_free  = snap_.tail.cells_free;
        meta->prefill_tps = snap_.rates.prefill_tps_busy[std::clamp(snap_.rates.busy, 0, 4)] > 0.0
                          ? snap_.rates.prefill_tps_busy[std::clamp(snap_.rates.busy, 0, 4)] : snap_.rates.prefill_tps;
        meta->turn_s      = snap_.rates.turn_s;
        const double rs   = snap_.rates.restore_s(1000000, src == ETA_SRC_NONE ? ETA_SRC_DISK : src);
        meta->restore_tps = src == ETA_SRC_VRAM ? 0.0 : std::isfinite(rs) && rs > 0.0 ? 1000000 / rs : 0.0;
    }
    return p;
}

int64_t eta_board::eta_ms(int32_t task, int64_t now_ms) const {
    std::lock_guard<std::mutex> lk(mtx_);
    if (!snap_.valid) {
        return -1;
    }
    const double e = snap_.eta_of(task);
    if (e < 0.0 || !std::isfinite(e)) {
        return -1;
    }
    return std::max<int64_t>(0, (int64_t) std::llround(e * 1000.0) - std::max<int64_t>(0, now_ms - snap_.t_ms));
}

eta_board & eta_board_get() {
    static eta_board b;
    return b;
}

static long long eta_ms_or_neg(double s) {
    return std::isfinite(s) ? (long long) std::llround(s * 1000.0) : -1LL;
}

int eta_format_json(char * buf, size_t n, const eta_parts & p, const eta_meta & m, size_t n_tokens, size_t cached,
                    eta_src src) {
    const double seat  = std::isfinite(p.seat_s) ? p.seat_s : -1.0;
    const double cells = std::isfinite(p.start_s) && std::isfinite(p.seat_s) ? p.start_s - p.seat_s : -1.0;
    const int r = snprintf(buf, n,
        "{\"known\":%s,\"eta_ms\":%lld,\"wait_ms\":%lld,\"wait_seat_ms\":%lld,\"wait_cells_ms\":%lld,"
        "\"restore_ms\":%lld,\"prefill_ms\":%lld,\"fixed_ms\":%lld,\"ahead\":%d,\"n\":%zu,\"d\":%zu,\"src\":\"%s\","
        "\"seats\":%d,\"running\":%d,\"waiting\":%d,\"gate\":%d,\"cells_free\":%lld,\"prefill_tps\":%.1f,"
        "\"restore_tps\":%.1f,\"turn_ms\":%lld,\"age_ms\":%lld}",
        p.known ? "true" : "false", eta_ms_or_neg(p.total_s), eta_ms_or_neg(p.start_s),
        seat >= 0.0 ? (long long) std::llround(seat * 1000.0) : -1LL,
        cells >= 0.0 ? (long long) std::llround(cells * 1000.0) : -1LL, eta_ms_or_neg(p.restore_s),
        eta_ms_or_neg(p.prefill_s), eta_ms_or_neg(p.fixed_s), p.ahead, n_tokens, cached, eta_src_str(src), m.seats, m.n_running, m.n_waiting,
        m.n_gate, (long long) m.cells_free, m.prefill_tps, m.restore_tps, eta_ms_or_neg(m.turn_s),
        (long long) m.age_ms);
    return r < 0 ? 0 : std::min(r, (int) n - 1);
}

void eta_board::copy(eta_snapshot & out) const {
    std::lock_guard<std::mutex> lk(mtx_);
    out = snap_;
}

bool eta_board_copy(eta_snapshot & out) {
    eta_board_get().copy(out);
    return out.valid;
}

eta_dataset & eta_dataset::get() {
    static eta_dataset d;
    return d;
}

void eta_dataset::start(const std::string & dir) {
    if (started_ || dir.empty()) {
        return;
    }
    dir_ = dir;
    const auto env_bytes = [](const char * bytes_name, const char * mib_name, size_t def_mib) {
        const auto parse = [](const char * v, size_t scale, size_t def) {
            if (v == nullptr || *v == '\0') {
                return def;
            }
            char * end = nullptr;
            const unsigned long long x = std::strtoull(v, &end, 10);
            return end != v && x > 0 ? (size_t) x * scale : def;
        };
        if (const char * b = std::getenv(bytes_name); b != nullptr && *b != '\0') {
            return parse(b, 1, def_mib << 20);
        }
        return parse(std::getenv(mib_name), 1ull << 20, def_mib << 20);
    };
    max_file_bytes_  = env_bytes("LLAMA_SERVER_ETA_DATASET_FILE_BYTES", "LLAMA_SERVER_ETA_DATASET_FILE_MIB", max_file_bytes_ >> 20);
    max_total_bytes_ = env_bytes("LLAMA_SERVER_ETA_DATASET_TOTAL_BYTES", "LLAMA_SERVER_ETA_DATASET_TOTAL_MIB", max_total_bytes_ >> 20);
    buf_.assign(SLOT * SLOTS, 0);
    started_ = true;
    th_      = std::thread([this] { run(); });
}

eta_dataset::~eta_dataset() {
    if (started_) {
        {
            std::lock_guard<std::mutex> lk(wmtx_);
            stop_ = true;
        }
        cv_.notify_one();
        th_.join();
    }
}

void eta_dataset::push(const char * s, size_t n) {
    if (!started_ || n == 0) {
        return;
    }
    {
        std::lock_guard<std::mutex> lk(wmtx_);
        if (head_ - tail_ >= SLOTS || n + 1 > SLOT) {
            dropped_++;
            return;
        }
        const size_t i = head_ % SLOTS;
        std::memcpy(buf_.data() + i * SLOT, s, n);
        buf_[i * SLOT + n] = '\n';
        len_[i] = n + 1;
        head_++;
    }
    cv_.notify_one();
}

// [pipeline-memory] move the full active file aside to the next free eta-YYYYMMDD-NNN.jsonl so a new one can
// start; the suffixed names sort before the active one, so a replay of the directory is in time order
bool eta_dataset::rotate(const char * day) {
    std::error_code ec;
    const std::string active = dir_ + "/eta-" + day + ".jsonl";
    if (!std::filesystem::exists(active, ec)) {
        return false;
    }
    for (int seq = 0; seq < 1000; seq++) {
        char suffix[32];
        std::snprintf(suffix, sizeof(suffix), "-%03d.jsonl", seq);
        const std::string dst = dir_ + "/eta-" + day + suffix;
        if (std::filesystem::exists(dst, ec)) {
            continue;
        }
        std::filesystem::rename(active, dst, ec);
        return !ec;
    }
    return false;
}

// [pipeline-memory] delete the oldest files (suffixed names, then older days) until the directory fits the total
void eta_dataset::trim_total(const std::string & keep) {
    std::error_code ec;
    struct file_t { std::string path; std::string name; uint64_t bytes; };
    std::vector<file_t> files;
    uint64_t total = 0;
    for (const auto & e : std::filesystem::directory_iterator(dir_, ec)) {
        if (ec) {
            break;
        }
        const std::string name = e.path().filename().string();
        if (name.size() < 10 || name.compare(0, 4, "eta-") != 0 ||
                name.compare(name.size() - 6, 6, ".jsonl") != 0) {
            continue;
        }
        uint64_t sz = 0;
        if (const auto s = e.file_size(ec); !ec) {
            sz = s;
        }
        files.push_back({ e.path().string(), name, sz });
        total += sz;
    }
    std::sort(files.begin(), files.end(), [](const file_t & a, const file_t & b) { return a.name < b.name; });
    size_t alive = files.size();
    for (const auto & f : files) {
        if (total <= max_total_bytes_ || alive <= 1) {
            break;
        }
        if (f.path == keep) {
            continue;
        }
        std::filesystem::remove(f.path, ec);
        if (!ec) {
            total -= std::min<uint64_t>(total, f.bytes);
            alive--;
        }
    }
}

void eta_dataset::run() {
    FILE *      f          = nullptr;
    char        day[16]    = "";
    std::string cur_path;
    size_t      file_bytes = 0;
    for (;;) {
        size_t i = 0, n = 0;
        {
            std::unique_lock<std::mutex> lk(wmtx_);
            cv_.wait(lk, [this] { return stop_ || head_ != tail_; });
            if (head_ == tail_ && stop_) {
                break;
            }
            i = tail_ % SLOTS;
            n = len_[i];
        }
        const std::time_t now = std::time(nullptr);
        std::tm tmv;
        localtime_r(&now, &tmv);
        char d[16];
        std::strftime(d, sizeof(d), "%Y%m%d", &tmv);
        if (f == nullptr || std::strcmp(d, day) != 0) {
            if (f != nullptr) {
                std::fclose(f);
                f = nullptr;
            }
            std::strcpy(day, d);
            cur_path = dir_ + "/eta-" + day + ".jsonl";
            std::error_code ec;
            const auto sz = std::filesystem::file_size(cur_path, ec);
            file_bytes = ec ? 0 : (size_t) sz;
            if (file_bytes >= max_file_bytes_ && rotate(day)) {
                file_bytes = 0;
            }
            f = std::fopen(cur_path.c_str(), "a");
            trim_total(cur_path);
        }
        if (f != nullptr) {
            const size_t wrote = std::fwrite(buf_.data() + i * SLOT, 1, n, f);
            std::fflush(f);
            file_bytes += wrote;
            if (file_bytes >= max_file_bytes_) {
                std::fclose(f);
                f = nullptr;
                if (rotate(day)) {
                    file_bytes = 0;
                }
                f = std::fopen(cur_path.c_str(), "a");
                trim_total(cur_path);
            }
        }
        std::lock_guard<std::mutex> lk(wmtx_);
        tail_++;
    }
    if (f != nullptr) {
        std::fclose(f);
    }
}

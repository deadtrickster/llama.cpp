#include "server-sched-observe.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstring>

static const char * const DECISION_NAMES[SD_COUNT] = {
    "admit", "cells", "victim", "move", "resume", "yield", "chunk", "restore", "pause",
};

const char * sched_decision_name(uint8_t t) {
    return t < SD_COUNT ? DECISION_NAMES[t] : "?";
}

const char * sched_action_name(uint8_t type, uint8_t a) {
    static const char * const admit[]   = { "launch", "defer_aged_offload", "defer_cells", "defer_no_seat",
                                            "defer_seat_busy", "defer_children", "defer_fetch" };
    static const char * const cells[]   = { "no", "spare", "finishes", "movable" };
    static const char * const victim[]  = { "none", "runner", "prefill", "self", "backfill", "drop" };
    static const char * const move[]    = { "disk", "host", "drop", "staged", "kept" };
    static const char * const resume[]  = { "idle_seat", "deadline", "new_seat", "preempted", "wait" };
    static const char * const yield[]   = { "yield", "keep" };
    static const char * const chunk[]   = { "capped", "full" };
    static const char * const restore[] = { "restore_now", "wait_cells", "wait_arena", "prefill", "fetching" };
    static const char * const pause[]   = { "wait", "near", "no_victim", "cold", "pause" };

    const auto pick = [a](const char * const * names, size_t n) { return a < n ? names[a] : "?"; };
#define SCHED_PICK(arr) pick(arr, sizeof(arr) / sizeof(arr[0]))
    switch (type) {
        case SD_ADMIT:   return SCHED_PICK(admit);
        case SD_CELLS:   return SCHED_PICK(cells);
        case SD_VICTIM:  return SCHED_PICK(victim);
        case SD_MOVE:    return SCHED_PICK(move);
        case SD_RESUME:  return SCHED_PICK(resume);
        case SD_YIELD:   return SCHED_PICK(yield);
        case SD_CHUNK:   return SCHED_PICK(chunk);
        case SD_RESTORE: return SCHED_PICK(restore);
        case SD_PAUSE:   return SCHED_PICK(pause);
        default:         return "?";
    }
#undef SCHED_PICK
}

const char * sched_mode_name(uint8_t m) {
    static const char * const names[] = { "off", "heuristic", "cost" };
    return m < 3 ? names[m] : "?";
}

const char * sched_trust_name(uint8_t t) {
    static const char * const names[] = { "trusted", "cold", "cv", "stale", "residual", "none" };
    return t < 6 ? names[t] : "?";
}

const char * sched_stat_name(uint8_t s) {
    static const char * const names[SS_COUNT] = { "prefill_tps", "decode_ms", "restore_gbps", "move_ms_per_ktok",
                                                  "park_ms", "resume_ms" };
    return s < SS_COUNT ? names[s] : "?";
}

void sched_explain_field_names(uint8_t type, const char * const ** est, const char * const ** v) {
    static const char * const none[4]      = { "", "", "", "" };
    static const char * const e_cells[4]   = { "reserve_s", "finish_s", "move_s", "overrun_share" };
    static const char * const v_cells[4]   = { "cells", "spare", "head_need", "head_task" };
    static const char * const e_victim[4]  = { "chosen_cost_ms", "shadow_cost_ms", "", "" };
    static const char * const v_victim[4]  = { "n_more", "n_candidates", "", "" };
    static const char * const e_move[4]    = { "ms", "est_ms", "", "" };
    static const char * const v_move[4]    = { "cells", "parking", "", "" };
    static const char * const e_resume[4]  = { "waited_ms", "restore_ms", "", "" };
    static const char * const v_resume[4]  = { "cells", "free_after", "margin", "aged" };
    static const char * const e_yield[4]   = { "seated_ms", "min_quantum_ms", "", "" };
    static const char * const v_yield[4]   = { "n_gen", "waiting", "", "" };
    static const char * const e_chunk[4]   = { "tick_ms", "shadow_tick_ms", "", "" };
    static const char * const v_chunk[4]   = { "chunk_cap", "streams", "depth", "configured" };
    static const char * const e_restore[4] = { "restore_ms", "prefill_ms", "wait_left_ms", "" };
    static const char * const v_restore[4] = { "tokens", "cached", "bytes", "tier" };
    static const char * const v_admit[4]   = { "tokens", "lane", "", "" };
    static const char * const e_pause[4]   = { "reserve_s", "bound_s", "cost_s", "benefit_s" };
    static const char * const v_pause[4]   = { "need", "victim_cells", "waited_ms", "n_unblocked" };
    switch (type) {
        case SD_CELLS:   *est = e_cells;   *v = v_cells;   return;
        case SD_VICTIM:  *est = e_victim;  *v = v_victim;  return;
        case SD_MOVE:    *est = e_move;    *v = v_move;    return;
        case SD_RESUME:  *est = e_resume;  *v = v_resume;  return;
        case SD_YIELD:   *est = e_yield;   *v = v_yield;   return;
        case SD_CHUNK:   *est = e_chunk;   *v = v_chunk;   return;
        case SD_RESTORE: *est = e_restore; *v = v_restore; return;
        case SD_PAUSE:   *est = e_pause;   *v = v_pause;   return;
        case SD_ADMIT:   *est = none;      *v = v_admit;   return;
        default:         *est = none;      *v = none;      return;
    }
}

//
// statistics
//

void sched_stats::add(sched_stat s, int bucket, double x, int64_t now_ms) {
    if (s >= SS_COUNT || bucket < 0 || bucket >= SCHED_STAT_BUCKETS || !std::isfinite(x) || x < 0.0) {
        return;
    }
    std::lock_guard<std::mutex> lk(mtx);
    sched_stat_row & r = rows[s][bucket];
    if (r.n == 0) {
        r.mean = x;
        r.var  = 0.0;
        r.resid = 0.0;
    } else {
        // the estimate this sample would have been given, before it moves the row
        const double est = r.mean;
        const double rel = est > 0.0 ? std::fabs(x - est) / est : 0.0;
        // a running median: a step toward the sample's side, scaled to the median itself
        const double step = 0.05 * std::max(r.resid, 0.02);
        r.resid += rel > r.resid ? step : -step;
        r.resid = std::max(0.0, r.resid);

        // a plain mean while the row is young, then the EWMA
        const double a = std::max(alpha, 1.0 / (double) (r.n + 1));
        const double d = x - r.mean;
        r.mean += a * d;
        r.var = (1.0 - a) * (r.var + a * d * d);
    }
    r.n++;
    r.t_ms = now_ms;
}

sched_trust sched_stats::trust_of(const sched_stat_row & r, int64_t now_ms) const {
    if (r.n < min_n) {
        return ST_COLD;
    }
    if (r.mean <= 0.0 || std::sqrt(r.var) / r.mean > max_cv) {
        return ST_CV;
    }
    if (now_ms - r.t_ms > max_age_ms) {
        return ST_STALE;
    }
    if (r.resid > max_resid) {
        return ST_RESIDUAL;
    }
    return ST_TRUSTED;
}

sched_stat_row sched_stats::row(sched_stat s, int bucket) const {
    if (s >= SS_COUNT || bucket < 0 || bucket >= SCHED_STAT_BUCKETS) {
        return {};
    }
    std::lock_guard<std::mutex> lk(mtx);
    return rows[s][bucket];
}

sched_estimate sched_stats::get(sched_stat s, int bucket, int64_t now_ms) const {
    sched_estimate e;
    const sched_stat_row r = row(s, bucket);
    if (r.n == 0) {
        return e;
    }
    e.value = r.mean;
    e.upper = r.mean + 1.28 * std::sqrt(r.var);
    e.trust = trust_of(r, now_ms);
    return e;
}

int sched_stats::prefill_bucket(int64_t depth, int streams) {
    const int d = (int) std::clamp<int64_t>(depth / 32768, 0, 15);
    return d * 4 + std::clamp(streams, 0, 3);
}

int sched_stats::decode_bucket(int rows, int streams, int64_t depth) {
    int r = 0;
    for (int lim = 1; r < 7 && rows > lim; lim *= 2) {
        r++;   // 1, 2, 3-4, 5-8, 9-16, 17-32, 33-64, 65+
    }
    return r * 8 + std::clamp(streams - 1, 0, 3) * 2 + (depth >= 65536 ? 1 : 0);
}

int sched_stats::size_bin(int64_t tokens) {
    if (tokens < 8192) {
        return 0;
    }
    if (tokens < 32768) {
        return 1;
    }
    if (tokens < 131072) {
        return 2;
    }
    return tokens < 524288 ? 3 : 4;
}

int sched_stats::tier_bucket(int tier, int64_t tokens) {
    return std::clamp(tier, 0, 11) * 5 + size_bin(tokens);
}

void sched_stats::bucket_desc(sched_stat s, int b, char * buf, size_t n) {
    static const char * const sizes[]   = { "<8k", "8k-32k", "32k-128k", "128k-512k", ">=512k" };
    static const char * const tiers[]   = { "ram", "disk", "peer" };
    static const char * const paths[]   = { "disk", "host", "drop", "staged", "kept" };
    static const char * const phases[]  = { "prefill", "generation" };
    static const char * const rowbins[] = { "1", "2", "3-4", "5-8", "9-16", "17-32", "33-64", "65+" };
    switch (s) {
        case SS_PREFILL_TPS:
            snprintf(buf, n, "depth %dk-%dk, %d%s decoding", (b / 4) * 32, (b / 4 + 1) * 32, b % 4, b % 4 == 3 ? "+" : "");
            return;
        case SS_DECODE_MS:
            snprintf(buf, n, "rows %s, %d%s streams, depth %s", rowbins[std::min(b / 8, 7)], (b % 8) / 2 + 1,
                     (b % 8) / 2 == 3 ? "+" : "", b % 2 ? ">=64k" : "<64k");
            return;
        case SS_RESTORE_GBPS:
            snprintf(buf, n, "%s, %s", b / 5 < 3 ? tiers[b / 5] : "?", sizes[b % 5]);
            return;
        case SS_MOVE_MS:
            snprintf(buf, n, "%s, %s", b / 5 < 5 ? paths[b / 5] : "?", sizes[b % 5]);
            return;
        case SS_PARK_MS:
        case SS_RESUME_MS:
            snprintf(buf, n, "%s, %s", b / 5 < 2 ? phases[b / 5] : "?", sizes[b % 5]);
            return;
        default:
            snprintf(buf, n, "%d", b);
            return;
    }
}

//
// the shadow cost model
//

static void worst(sched_trust * t, sched_trust x) {
    if (t != nullptr && (*t == ST_NONE || (x != ST_NONE && x > *t))) {
        *t = x;
    }
}

double sched_cost::prefill_ms(int64_t n_tokens, int64_t depth, int streams, sched_trust * trust) const {
    const sched_estimate e = st.get(SS_PREFILL_TPS, sched_stats::prefill_bucket(depth, streams), now_ms);
    worst(trust, e.trust);
    return e.value > 0.0 ? n_tokens / e.value * 1000.0 : -1.0;
}

double sched_cost::decode_ms(int rows, int streams, int64_t depth, sched_trust * trust) const {
    const sched_estimate e = st.get(SS_DECODE_MS, sched_stats::decode_bucket(rows, streams, depth), now_ms);
    worst(trust, e.trust);
    return e.value;
}

double sched_cost::restore_ms(int tier, int64_t tokens, double bytes, sched_trust * trust) const {
    const sched_estimate e = st.get(SS_RESTORE_GBPS, sched_stats::tier_bucket(tier, tokens), now_ms);
    worst(trust, e.trust);
    return e.value > 0.0 ? bytes / (e.value * 1e9) * 1000.0 : -1.0;
}

double sched_cost::move_ms(int path, int64_t tokens, sched_trust * trust) const {
    const sched_estimate e = st.get(SS_MOVE_MS, sched_stats::tier_bucket(path, tokens), now_ms);
    worst(trust, e.trust);
    return e.value >= 0.0 ? e.value * tokens / 1000.0 : -1.0;
}

double sched_cost::park_ms(int phase, int64_t tokens, sched_trust * trust) const {
    const sched_estimate e = st.get(SS_PARK_MS, sched_stats::tier_bucket(phase, tokens), now_ms);
    worst(trust, e.trust);
    return e.value;
}

double sched_cost::resume_ms(int phase, int64_t tokens, sched_trust * trust) const {
    const sched_estimate e = st.get(SS_RESUME_MS, sched_stats::tier_bucket(phase, tokens), now_ms);
    worst(trust, e.trust);
    return e.value;
}

double sched_cost::victim_ms(bool generating, bool dropped, int64_t tokens, int64_t depth, sched_trust * trust) const {
    const int phase = generating ? 1 : 0;
    if (dropped) {
        // nothing is written; the whole held prefix is computed again
        return prefill_ms(tokens, depth, 0, trust);
    }
    const double out = park_ms(phase, tokens, trust);
    const double in  = resume_ms(phase, tokens, trust);
    return out >= 0.0 && in >= 0.0 ? out + in : -1.0;
}

double sched_cost::prefill_span_ms(int64_t from, int64_t to, int streams, sched_trust * trust) const {
    double ms = 0.0;
    for (int64_t at = from; at < to;) {
        const int64_t end = std::min(to, (at / 32768 + 1) * 32768);
        const double part = prefill_ms(end - at, at, streams, trust);
        if (part < 0.0) {
            return -1.0;
        }
        ms += part;
        at = end;
    }
    return ms;
}

int32_t sched_cost::cadence_chunk(int32_t cap, int64_t depth, int streams, double stall_ms, sched_trust * trust,
                                  double * tick_ms) const {
    // the prefill rows are keyed by the decoding streams that rode in the same step, so a row's rate already
    // prices the mixed tick: chunk / rate is the tick
    static const int32_t shapes[] = { 512, 1024, 2048, 4096, 8192 };
    int32_t best = -1;
    double  best_tick = -1.0;
    for (const int32_t c : shapes) {
        if (c > cap) {
            break;
        }
        const double tick = prefill_ms(c, depth, streams, trust);
        if (tick < 0.0) {
            return -1;
        }
        if (best < 0 || tick <= stall_ms) {
            best      = c;
            best_tick = tick;
        }
        if (tick > stall_ms) {
            break;
        }
    }
    if (tick_ms != nullptr) {
        *tick_ms = best_tick;
    }
    return best;
}

//
// the ring
//

void sched_explain_ring::init(size_t cap) {
    std::lock_guard<std::mutex> lk(mtx_);
    buf_.assign(cap, sched_explain_rec{});
    cap_  = cap;
    next_ = 1;
}

uint64_t sched_explain_ring::push(sched_explain_rec & r) {
    std::lock_guard<std::mutex> lk(mtx_);
    if (cap_ == 0) {
        return 0;
    }
    r.id = next_++;
    buf_[(r.id - 1) % cap_] = r;
    return r.id;
}

uint64_t sched_explain_ring::total() const {
    std::lock_guard<std::mutex> lk(mtx_);
    return next_ - 1;
}

void sched_explain_ring::read(const filter & f, std::vector<sched_explain_rec> & out) const {
    out.clear();
    std::lock_guard<std::mutex> lk(mtx_);
    if (cap_ == 0 || f.n == 0) {
        return;
    }
    const uint64_t last  = next_ - 1;
    const uint64_t first = last > cap_ ? last - cap_ + 1 : 1;
    // newest first while collecting, reversed at the end
    for (uint64_t id = last; id >= first && id > f.since && out.size() < f.n; --id) {
        const sched_explain_rec & r = buf_[(id - 1) % cap_];
        if ((f.type >= 0 && r.type != f.type) || (f.task >= 0 && r.task != f.task) ||
                (f.slot >= 0 && r.slot != f.slot && r.chosen != f.slot) || (f.disagree && r.agree)) {
            continue;
        }
        out.push_back(r);
    }
    std::reverse(out.begin(), out.end());
}

//
// formatting
//

static void fmt_float(char * buf, size_t n, double x) {
    if (x < 0.0 || !std::isfinite(x)) {
        snprintf(buf, n, "-");
    } else if (x >= 100.0) {
        snprintf(buf, n, "%.0f", x);
    } else {
        snprintf(buf, n, "%.3g", x);
    }
}

const char * sched_explain_format(const sched_explain_rec & r, char * buf, size_t n) {
    const char * const * en;
    const char * const * vn;
    sched_explain_field_names(r.type, &en, &vn);

    size_t off = (size_t) snprintf(buf, n, "[explain] #%" PRIu64 " %s %s task %d slot %d", r.id,
                                   sched_decision_name(r.type), sched_action_name(r.type, r.action), r.task, r.slot);
    const auto app = [&](const char * fmt, auto... args) {
        if (off < n) {
            off += (size_t) snprintf(buf + off, n - off, fmt, args...);
        }
    };
    if (r.site[0] != '\0') {
        app(" at %s", r.site);
    }
    if (r.chosen >= 0) {
        app(" chosen %d", r.chosen);
    }
    for (int i = 0; i < 4; ++i) {
        if (vn[i][0] != '\0') {
            app(" %s=%" PRId64, vn[i], r.v[i]);
        }
    }
    char f[32];
    for (int i = 0; i < 4; ++i) {
        if (en[i][0] != '\0' && r.est[i] >= 0.0f) {
            fmt_float(f, sizeof(f), r.est[i]);
            app(" %s=%s", en[i], f);
        }
    }
    if (r.heur != 0) {
        app(" H%d", r.heur);
    }
    for (int i = 0; i < r.n_cand && i < SCHED_EXPLAIN_CANDS; ++i) {
        const sched_explain_cand & c = r.cand[i];
        app(" | s%d/t%d %d", c.slot, c.task, c.n_tokens);
        if (c.rule != SR_NONE) {
            if (c.rule == SR_OUT) {
                app("%s", " out");
            } else {
                app(" R%d", c.rule);
            }
        } else if (c.cost_ms >= 0.0f) {
            fmt_float(f, sizeof(f), c.cost_ms);
            app(" %sms", f);
        }
    }
    if (r.mode != SM_OFF) {
        app(" || shadow %s %s", sched_mode_name(r.mode), sched_action_name(r.type, r.shadow));
        if (r.shadow_chosen >= 0) {
            app(" %d", r.shadow_chosen);
        }
        if (r.mode == SM_HEURISTIC) {
            app(" (%s)", sched_trust_name(r.trust));
        }
        app("%s", r.agree ? " agree" : " DISAGREE");
    }
    return buf;
}

//
// the observer
//

static sched_observer * g_sched_observer = nullptr;

sched_observer * sched_observer_get() {
    return g_sched_observer;
}

void sched_observer_set(sched_observer * o) {
    g_sched_observer = o;
}

void sched_observer::init(size_t ring_cap, bool log, bool stats, bool shadow) {
    explain   = ring_cap > 0;
    log_lines = log && explain;
    shadow_on = shadow;
    stats_on  = stats || shadow;
    ring.init(ring_cap);
}

bool sched_observer::record(sched_explain_rec & r) {
    if (r.type >= SD_COUNT) {
        return false;
    }
    n_type[r.type].fetch_add(1, std::memory_order_relaxed);
    if (!r.agree) {
        n_disagree[r.type].fetch_add(1, std::memory_order_relaxed);
    }
    if (!explain) {
        return false;
    }
    ring.push(r);
    return log_lines;
}

static void json_str(std::string & out, const char * s) {
    out += '"';
    for (const char * p = s; *p; ++p) {
        if (*p == '"' || *p == '\\') {
            out += '\\';
        }
        out += *p;
    }
    out += '"';
}

static void json_num(std::string & out, double x) {
    char b[48];
    if (!std::isfinite(x)) {
        snprintf(b, sizeof(b), "null");
    } else {
        snprintf(b, sizeof(b), "%.6g", x);
    }
    out += b;
}

std::string sched_observer::explain_json(const sched_explain_ring::filter & f) const {
    std::vector<sched_explain_rec> recs;
    ring.read(f, recs);
    std::string out;
    out.reserve(256 + recs.size() * 512);
    char b[96];
    snprintf(b, sizeof(b), "{\"capacity\":%zu,\"total\":%" PRIu64 ",\"records\":[", ring.capacity(), ring.total());
    out += b;
    for (size_t i = 0; i < recs.size(); ++i) {
        const sched_explain_rec & r = recs[i];
        const char * const * en;
        const char * const * vn;
        sched_explain_field_names(r.type, &en, &vn);
        if (i > 0) {
            out += ',';
        }
        snprintf(b, sizeof(b), "{\"id\":%" PRIu64 ",\"t_ms\":%" PRId64 ",\"type\":", r.id, r.t_ms);
        out += b;
        json_str(out, sched_decision_name(r.type));
        out += ",\"action\":";
        json_str(out, sched_action_name(r.type, r.action));
        out += ",\"site\":";
        json_str(out, r.site);
        snprintf(b, sizeof(b), ",\"task\":%d,\"slot\":%d,\"lane\":%d,\"chosen\":%d,\"heuristic\":%d", r.task, r.slot,
                 r.cls, r.chosen, r.heur);
        out += b;
        out += ",\"values\":{";
        bool first = true;
        for (int k = 0; k < 4; ++k) {
            if (vn[k][0] == '\0') {
                continue;
            }
            if (!first) {
                out += ',';
            }
            first = false;
            json_str(out, vn[k]);
            snprintf(b, sizeof(b), ":%" PRId64, r.v[k]);
            out += b;
        }
        out += "},\"estimates\":{";
        first = true;
        for (int k = 0; k < 4; ++k) {
            if (en[k][0] == '\0' || r.est[k] < 0.0f) {
                continue;
            }
            if (!first) {
                out += ',';
            }
            first = false;
            json_str(out, en[k]);
            out += ':';
            json_num(out, r.est[k]);
        }
        out += "},\"candidates\":[";
        for (int k = 0; k < r.n_cand && k < SCHED_EXPLAIN_CANDS; ++k) {
            const sched_explain_cand & c = r.cand[k];
            if (k > 0) {
                out += ',';
            }
            snprintf(b, sizeof(b), "{\"slot\":%d,\"task\":%d,\"tokens\":%d,\"flags\":%d,\"pruned_by\":", c.slot, c.task,
                     c.n_tokens, c.flags);
            out += b;
            if (c.rule == SR_NONE) {
                out += "null";
            } else if (c.rule == SR_OUT) {
                out += "\"out\"";
            } else {
                snprintf(b, sizeof(b), "\"R%d\"", c.rule);
                out += b;
            }
            out += ",\"cost_ms\":";
            if (c.cost_ms >= 0.0f) {
                json_num(out, c.cost_ms);
            } else {
                out += "null";
            }
            out += '}';
        }
        out += "],\"shadow\":";
        if (r.mode == SM_OFF) {
            out += "null";
        } else {
            out += "{\"mode\":";
            json_str(out, sched_mode_name(r.mode));
            out += ",\"trust\":";
            json_str(out, sched_trust_name(r.trust));
            out += ",\"action\":";
            json_str(out, sched_action_name(r.type, r.shadow));
            snprintf(b, sizeof(b), ",\"chosen\":%d,\"agree\":%s}", r.shadow_chosen, r.agree ? "true" : "false");
            out += b;
        }
        out += '}';
    }
    out += "]}";
    return out;
}

std::string sched_observer::stats_json(int64_t now_ms) const {
    std::string out;
    char b[160];
    snprintf(b, sizeof(b), "{\"enabled\":%s,\"shadow\":%s,\"trust\":{\"min_n\":%" PRIu64
             ",\"max_cv\":%.2f,\"max_age_s\":%" PRId64 ",\"max_residual\":%.2f},\"decisions\":{",
             stats_on ? "true" : "false", shadow_on ? "true" : "false", stats.min_n, stats.max_cv,
             stats.max_age_ms / 1000, stats.max_resid);
    out += b;
    for (int t = 0; t < SD_COUNT; ++t) {
        if (t > 0) {
            out += ',';
        }
        json_str(out, sched_decision_name((uint8_t) t));
        snprintf(b, sizeof(b), ":{\"n\":%" PRIu64 ",\"shadow_disagree\":%" PRIu64 "}",
                 n_type[t].load(std::memory_order_relaxed), n_disagree[t].load(std::memory_order_relaxed));
        out += b;
    }
    out += "},\"rows\":[";
    bool first = true;
    char desc[96];
    for (int s = 0; s < SS_COUNT; ++s) {
        for (int k = 0; k < SCHED_STAT_BUCKETS; ++k) {
            const sched_stat_row r = stats.row((sched_stat) s, k);
            if (r.n == 0) {
                continue;
            }
            if (!first) {
                out += ',';
            }
            first = false;
            sched_stats::bucket_desc((sched_stat) s, k, desc, sizeof(desc));
            out += "{\"stat\":";
            json_str(out, sched_stat_name((uint8_t) s));
            snprintf(b, sizeof(b), ",\"bucket\":%d,\"key\":", k);
            out += b;
            json_str(out, desc);
            const double sd = std::sqrt(r.var);
            snprintf(b, sizeof(b), ",\"n\":%" PRIu64 ",\"mean\":", r.n);
            out += b;
            json_num(out, r.mean);
            out += ",\"sd\":";
            json_num(out, sd);
            out += ",\"cv\":";
            json_num(out, r.mean > 0.0 ? sd / r.mean : 0.0);
            out += ",\"residual\":";
            json_num(out, r.resid);
            snprintf(b, sizeof(b), ",\"age_s\":%.1f,\"trust\":", (now_ms - r.t_ms) / 1000.0);
            out += b;
            json_str(out, sched_trust_name(stats.trust_of(r, now_ms)));
            out += '}';
        }
    }
    out += "]}";
    return out;
}

std::string sched_observer::metrics(int64_t now_ms) const {
    std::string out;
    char b[256];
    out += "# HELP llamacpp:sched_decisions_total Scheduling decisions recorded, by type\n"
           "# TYPE llamacpp:sched_decisions_total counter\n";
    for (int t = 0; t < SD_COUNT; ++t) {
        snprintf(b, sizeof(b), "llamacpp:sched_decisions_total{type=\"%s\"} %" PRIu64 "\n", sched_decision_name((uint8_t) t),
                 n_type[t].load(std::memory_order_relaxed));
        out += b;
    }
    out += "# HELP llamacpp:sched_shadow_disagree_total Decisions the shadow cost model would have made differently\n"
           "# TYPE llamacpp:sched_shadow_disagree_total counter\n";
    for (int t = 0; t < SD_COUNT; ++t) {
        snprintf(b, sizeof(b), "llamacpp:sched_shadow_disagree_total{type=\"%s\"} %" PRIu64 "\n",
                 sched_decision_name((uint8_t) t), n_disagree[t].load(std::memory_order_relaxed));
        out += b;
    }
    if (!stats_on) {
        return out;
    }
    out += "# HELP llamacpp:sched_stat_mean Moving mean of a scheduling statistic per bucket\n"
           "# TYPE llamacpp:sched_stat_mean gauge\n"
           "# HELP llamacpp:sched_stat_n Samples in a statistic bucket\n"
           "# TYPE llamacpp:sched_stat_n counter\n"
           "# HELP llamacpp:sched_stat_trusted 1 when the bucket passes the trust rule\n"
           "# TYPE llamacpp:sched_stat_trusted gauge\n";
    char desc[96];
    for (int s = 0; s < SS_COUNT; ++s) {
        for (int k = 0; k < SCHED_STAT_BUCKETS; ++k) {
            const sched_stat_row r = stats.row((sched_stat) s, k);
            if (r.n == 0) {
                continue;
            }
            sched_stats::bucket_desc((sched_stat) s, k, desc, sizeof(desc));
            const char * name = sched_stat_name((uint8_t) s);
            snprintf(b, sizeof(b), "llamacpp:sched_stat_mean{stat=\"%s\",key=\"%s\"} %.6g\n", name, desc, r.mean);
            out += b;
            snprintf(b, sizeof(b), "llamacpp:sched_stat_n{stat=\"%s\",key=\"%s\"} %" PRIu64 "\n", name, desc, r.n);
            out += b;
            snprintf(b, sizeof(b), "llamacpp:sched_stat_trusted{stat=\"%s\",key=\"%s\"} %d\n", name, desc,
                     stats.trust_of(r, now_ms) == ST_TRUSTED ? 1 : 0);
            out += b;
        }
    }
    return out;
}

std::string sched_observer::summary(int64_t now_ms) const {
    std::string out = "decisions";
    char b[160];
    for (int t = 0; t < SD_COUNT; ++t) {
        snprintf(b, sizeof(b), " %s %" PRIu64 "/%" PRIu64, sched_decision_name((uint8_t) t),
                 n_type[t].load(std::memory_order_relaxed), n_disagree[t].load(std::memory_order_relaxed));
        out += b;
    }
    out += " (n/shadow disagreements) | rows";
    for (int s = 0; s < SS_COUNT; ++s) {
        int n_rows = 0, n_trusted = 0;
        for (int k = 0; k < SCHED_STAT_BUCKETS; ++k) {
            const sched_stat_row r = stats.row((sched_stat) s, k);
            if (r.n > 0) {
                n_rows++;
                n_trusted += stats.trust_of(r, now_ms) == ST_TRUSTED ? 1 : 0;
            }
        }
        snprintf(b, sizeof(b), " %s %d/%d", sched_stat_name((uint8_t) s), n_trusted, n_rows);
        out += b;
    }
    out += " (trusted/used)";
    return out;
}

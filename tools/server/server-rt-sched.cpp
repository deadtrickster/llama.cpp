#include "server-rt-sched.h"

#include <algorithm>
#include <cmath>

double server_rt_sched::price::get() const {
    const int k = std::min(n, N);
    if (k == 0) {
        return -1;
    }
    double w[N];
    std::copy(v, v + k, w);
    std::nth_element(w, w + k / 2, w + k);
    return w[k / 2];
}

void server_rt_sched::book(int64_t now_us, const server_rt_seq & s) {
    if (s.id < 0) {
        return;
    }
    if ((int) seq.size() <= s.id) {
        seq.resize(s.id + 1);
    }
    auto & st = seq[s.id];
    if (st.task_id != s.task_id) {
        st = seq_state{};
        st.task_id   = s.task_id;
        st.n_gen     = s.n_gen;
        st.t_cred_us = now_us;
        return;
    }
    const int64_t k = s.n_gen - st.n_gen;
    if (k > 0) {
        const int cls = s.cls ? 1 : 0;
        n_tokens[cls] += (uint64_t) k;
        // the first token is the prompt's, its wait is TTFT and not an inter-token gap
        if (st.t_emit_us > 0) {
            const float gap = (float) (now_us - st.t_emit_us) / 1000.0f;
            auto & r = ring[cls];
            const sample smp = { now_us, gap / (float) k, gap, (int) k };
            if ((int) r.size() < RING) {
                r.push_back(smp);
            } else {
                r[ring_pos[cls]] = smp;
            }
            ring_pos[cls] = (ring_pos[cls] + 1) % RING;
        }
        st.t_emit_us = now_us;
        st.n_gen     = s.n_gen;
    }
    // a prompt being read owes nothing: the rate target starts with its first token
    if (s.cls == 0 && !s.prefill && st.t_emit_us > 0) {
        const double due = (double) (now_us - st.t_cred_us) / 1000.0 / p.itl_ms;
        st.credit = std::clamp(st.credit + (double) std::max<int64_t>(k, 0) - due, (double) -p.burst, (double) p.burst);
    }
    st.t_cred_us = now_us;
}

void server_rt_sched::book(int64_t now_us, const std::vector<server_rt_seq> & seqs) {
    for (const auto & s : seqs) {
        book(now_us, s);
    }
}

void server_rt_sched::plan_into(int64_t now_us, const std::vector<server_rt_seq> & seqs, int n_slots, server_rt_plan & res) {
    res.kind  = RT_ALL;
    res.why   = RT_WHY_OFF;
    res.split = false;
    res.slow.assign(std::max(n_slots, 0), false);

    for (const auto & s : seqs) {
        book(now_us, s);
    }
    t_now_us = now_us;

    if (!p.on) {
        return;
    }
    res.why = RT_WHY_NONE;

    // the cut is relative to the shallowest interactive generation: deep is what costs it most
    int64_t i_min = INT64_MAX;
    bool    any_i = false;
    for (const auto & s : seqs) {
        if (s.cls == 0) {
            any_i = true;
            if (!s.prefill) {
                i_min = std::min(i_min, s.depth);
            }
        }
    }
    const int64_t cut = std::max<int64_t>(p.deep_min, i_min == INT64_MAX ? 0 : (int64_t) (p.deep_ratio * (double) i_min));

    int  n_slow = 0;
    bool fast_i = false;
    slow_interactive = false;
    auto & sig = sig_buf;
    sig.clear();
    for (const auto & s : seqs) {
        // a background prompt's chunk is a long step at any depth; an interactive one is a human's first token
        const bool slow = s.prefill ? s.cls == 1 : s.depth > cut;
        if (slow) {
            n_slow++;
            slow_interactive |= s.cls == 0;
            if (s.id >= 0 && s.id < (int) res.slow.size()) {
                res.slow[s.id] = true;
            }
        } else if (s.cls == 0) {
            fast_i = true;
        }
        sig.push_back(((s.task_id * 64 + s.id) * 2 + (slow ? 1 : 0)) * 2 + (s.prefill ? 1 : 0));
    }
    if (!any_i || n_slow == 0 || !fast_i) {
        ep_sig.clear();
        std::fill(res.slow.begin(), res.slow.end(), false);
        return;
    }

    std::sort(sig.begin(), sig.end());
    if (sig != ep_sig) {
        ep_sig     = sig;
        ep_fast.clear();
        ep_full.clear();
        ep_fast_ms = -1;
        ep_full_ms = -1;
    }

    // both step prices are measured before either is trusted
    if (ep_full.count() < 1) {
        res.why   = RT_WHY_PROBE_FULL;
        res.kind  = RT_FULL;
        res.split = true;
        return;
    }
    if (ep_fast.count() < 2) {
        res.why   = RT_WHY_PROBE_FAST;
        res.kind  = RT_FAST;
        res.split = true;
        return;
    }

    // a split that does not pay merges once enough fast steps agree, and re-measures them every second as depths
    // move. Merging wrongly costs a human the deep step's rate; splitting wrongly costs background a little
    if (ep_fast.count() >= price::N && ep_full_ms < p.split_ratio * ep_fast_ms) {
        if (now_us - t_fast_us > 1000 * 1000) {
            ep_fast.clear();
            ep_fast_ms = -1;
            res.why    = RT_WHY_REPROBE;
            res.kind   = RT_FAST;
            res.split  = true;
        } else {
            res.why   = RT_WHY_MERGED;
            res.kind  = RT_FULL;
            res.split = false;
        }
        return;
    }

    res.split = true;

    // the floor first: a deep human conversation shares wall time evenly, background takes at least its share
    const double floor = slow_interactive ? std::max(0.5, (double) p.bg_share) : (double) p.bg_share;
    if (share_all > 0 && share_slow / share_all < floor) {
        res.why  = RT_WHY_FLOOR;
        res.kind = RT_FULL;
        return;
    }

    // then the slack: a full step is free when every fast interactive sequence stays on its rate through it.
    // It emits one token in the full step itself, hence the + 1
    const double need = ep_full_ms / p.itl_ms;
    bool slack = true;
    for (const auto & s : seqs) {
        if (s.cls != 0 || res.is_slow(s.id)) {
            continue;
        }
        if (s.prefill || seq[s.id].credit + 1.0 < need) {
            slack = false;
            break;
        }
    }
    res.kind = slack ? RT_FULL : RT_FAST;
    res.why  = slack ? RT_WHY_SLACK : RT_WHY_BEHIND;
    return;
}

server_rt_plan server_rt_sched::plan(int64_t now_us, const std::vector<server_rt_seq> & seqs, int n_slots) {
    server_rt_plan res;
    plan_into(now_us, seqs, n_slots, res);
    return res;
}

void server_rt_sched::observe(server_rt_kind kind, bool split, int64_t dt_us) {
    if (kind == RT_ALL || dt_us <= 0) {
        return;
    }
    const double d = std::exp(-(double) dt_us / 2.0e6);
    share_slow = share_slow * d + (kind == RT_FULL ? (double) dt_us : 0.0);
    share_all  = share_all * d + (double) dt_us;

    // the first fast step after a full one pays for the new graph: booked, not priced, since fast steps run in a row
    const bool   switched = kind != last_kind;
    const double x        = (double) dt_us / 1000.0;
    last_kind = kind;
    if (kind == RT_FAST) {
        if (!switched) {
            ep_fast.add(x);
            ep_fast_ms = ep_fast.get();
        }
        t_fast_us = t_now_us;
        n_fast++;
    } else {
        // a full step mostly runs alone between fast ones, so its rebuild is part of its steady price
        ep_full.add(x);
        ep_full_ms = ep_full.get();
        if (split) {
            n_full++;
        } else {
            n_merged++;
        }
    }
}

void server_rt_sched::summarize(int64_t now_us, server_rt_stats & out) const {
    const int64_t window_us = 30LL * 1000 * 1000;
    for (int c = 0; c < 2; c++) {
        auto & itl = sum_itl;
        auto & gap = sum_gap;
        itl.clear();
        gap.clear();
        double sum_gap = 0;
        double sum_n   = 0;
        for (const auto & s : ring[c]) {
            if (now_us - s.t_us > window_us) {
                continue;
            }
            itl.push_back(s.itl_ms);
            gap.push_back(s.gap_ms);
            sum_gap += s.gap_ms;
            sum_n   += s.n;
        }
        auto pct = [](std::vector<float> & v, double q) -> double {
            if (v.empty()) {
                return 0.0;
            }
            const size_t i = std::min(v.size() - 1, (size_t) (q * (double) (v.size() - 1) + 0.5));
            std::nth_element(v.begin(), v.begin() + i, v.end());
            return v[i];
        };
        out.tokens[c]  = n_tokens[c];
        out.itl_p50[c] = pct(itl, 0.50);
        out.itl_p95[c] = pct(itl, 0.95);
        out.gap_p50[c] = pct(gap, 0.50);
        out.gap_p95[c] = pct(gap, 0.95);
        out.tps[c]     = sum_gap > 0 ? sum_n / (sum_gap / 1000.0) : 0.0;
    }
    out.steps_fast   = n_fast;
    out.steps_full   = n_full;
    out.steps_merged = n_merged;
}

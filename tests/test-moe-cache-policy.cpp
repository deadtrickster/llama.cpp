// MoE cache eviction policy on a synthetic routing trace: hit rate with and without near-miss credit and cycle shift
// the routes of a token are the ranks of drifting per-layer expert scores, the near misses are the ranks after top-k

#include "../src/llama-moe-cache-lru.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

namespace {

struct trace_params {
    int32_t  n_layer   = 8;
    int32_t  n_expert  = 128;
    int32_t  n_used    = 6;
    int32_t  n_near    = 6;  // ranks n_used+1 .. n_used+n_near
    int32_t  n_tokens  = 4000;
    int32_t  ubatch    = 1;
    double   drift     = 0.08; // random-walk step of the slow part of a score
    double   noise     = 1.0;  // per-token noise
    uint32_t seed      = 1234;
};

// [n_tokens][n_layer][n_used + n_near] ranked experts, best first
std::vector<int32_t> make_trace(const trace_params & tp) {
    std::mt19937 rng(tp.seed);
    std::normal_distribution<double> nd(0.0, 1.0);
    const int32_t width = tp.n_used + tp.n_near;

    std::vector<double> base((size_t) tp.n_layer*tp.n_expert);
    std::vector<double> slow((size_t) tp.n_layer*tp.n_expert, 0.0);
    for (auto & b : base) {
        b = 1.0*nd(rng); // some experts are more popular in a layer
    }

    std::vector<int32_t> res((size_t) tp.n_tokens*tp.n_layer*width);
    std::vector<double>  score(tp.n_expert);
    std::vector<int32_t> order(tp.n_expert);
    for (int32_t t = 0; t < tp.n_tokens; ++t) {
        for (int32_t il = 0; il < tp.n_layer; ++il) {
            for (int32_t e = 0; e < tp.n_expert; ++e) {
                double & s = slow[(size_t) il*tp.n_expert + e];
                s = 0.995*s + tp.drift*nd(rng);
                score[e] = base[(size_t) il*tp.n_expert + e] + 3.0*s + tp.noise*nd(rng);
            }
            std::iota(order.begin(), order.end(), 0);
            std::partial_sort(order.begin(), order.begin() + width, order.end(), [&](int32_t a, int32_t b) {
                return score[a] > score[b];
            });
            std::copy_n(order.begin(), width, res.begin() + ((size_t) t*tp.n_layer + il)*width);
        }
    }
    return res;
}

struct run_result {
    size_t hits  = 0;
    size_t total = 0;
    double rate() const { return total ? (double) hits/total : 0.0; }
};

bool check_invariants(const llama_moe_cache_lru & lru, int32_t n_layer) {
    int32_t filled = 0;
    for (int32_t s = 0; s < lru.n_slots; ++s) {
        const int32_t key = lru.key_of[s];
        if (key < 0) {
            continue;
        }
        filled++;
        if (lru.slot_map[lru.key_layer(key)][lru.key_expert(key)] != s) {
            return false;
        }
    }
    int32_t listed = 0;
    for (int c = 0; c < llama_moe_cache_lru::n_class; ++c) {
        for (int32_t s = lru.head[c]; s >= 0; s = lru.next[s]) {
            if (lru.list_of[s] != c) {
                return false;
            }
            listed++;
        }
    }
    for (int32_t il = 0; il < n_layer; ++il) {
        for (int32_t e = 0; e < lru.n_expert; ++e) {
            const int32_t s = lru.slot_map[il][e];
            if (s < lru.n_slots && lru.key_of[s] != lru.make_key(il, e)) {
                return false;
            }
        }
    }
    return filled == lru.n_filled && listed == lru.n_slots;
}

run_result run(const trace_params & tp, const std::vector<int32_t> & trace, int32_t n_slots, bool near_miss, bool cycle_shift, bool & ok) {
    llama_moe_cache_lru lru;
    lru.init(tp.n_layer, tp.n_expert, n_slots);
    lru.cycle_shift = cycle_shift;
    std::vector<std::vector<int32_t>> maps(tp.n_layer, std::vector<int32_t>(tp.n_expert, n_slots));
    for (int32_t il = 0; il < tp.n_layer; ++il) {
        lru.slot_map[il] = maps[il].data();
    }

    const int32_t width = tp.n_used + tp.n_near;
    std::vector<llama_moe_cache_lru::fill> fills, cpu;
    std::vector<int32_t> ids, near;
    run_result res;
    for (int32_t t0 = 0; t0 < tp.n_tokens; t0 += tp.ubatch) {
        const int32_t nt = std::min(tp.ubatch, tp.n_tokens - t0);
        for (int32_t il = 0; il < tp.n_layer; ++il) {
            ids.clear();
            near.clear();
            for (int32_t t = t0; t < t0 + nt; ++t) {
                const int32_t * row = trace.data() + ((size_t) t*tp.n_layer + il)*width;
                ids.insert(ids.end(), row, row + tp.n_used);
                near.insert(near.end(), row + tp.n_used, row + width);
            }
            size_t n_hit = 0;
            auto no_cpu = [](size_t) { return (size_t) 0; };
            if (!lru.plan(il, ids.data(), ids.size(), nt, tp.n_used, 0, no_cpu, fills, cpu, n_hit,
                    near_miss ? near.data() : nullptr, near_miss ? near.size() : 0)) {
                ok = false;
                return res;
            }
            // distinct experts of the plan
            std::vector<int32_t> uniq(ids);
            std::sort(uniq.begin(), uniq.end());
            uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
            for (int32_t e : uniq) {
                if (maps[il][e] >= n_slots) {
                    ok = false; // a selected expert without a slot
                }
            }
            res.hits  += n_hit;
            res.total += uniq.size();
        }
    }
    ok = ok && check_invariants(lru, tp.n_layer);
    ok = ok && (near_miss && tp.n_near > 0) == (lru.n_near_credit > 0);
    return res;
}

} // namespace

int main(int argc, char ** argv) {
    trace_params tp;
    if (argc > 1) {
        tp.n_tokens = atoi(argv[1]);
    }
    const std::vector<int32_t> trace = make_trace(tp);

    bool ok = true;
    int  n_better = 0;
    int  n_cases  = 0;
    printf("%-8s %-7s %10s %10s %10s %10s\n", "slots", "ubatch", "base", "near-miss", "shift", "both");
    for (int32_t ubatch : { 1, 4 }) {
        for (double frac : { 0.10, 0.20, 0.30, 0.50 }) {
            trace_params tpu = tp;
            tpu.ubatch = ubatch;
            const int32_t n_slots = std::max<int32_t>(tp.n_used*ubatch, (int32_t) (frac*tp.n_layer*tp.n_expert));
            const run_result base  = run(tpu, trace, n_slots, false, false, ok);
            const run_result near  = run(tpu, trace, n_slots, true,  false, ok);
            const run_result shift = run(tpu, trace, n_slots, false, true,  ok);
            const run_result both  = run(tpu, trace, n_slots, true,  true,  ok);
            printf("%-8d %-7d %9.2f%% %9.2f%% %9.2f%% %9.2f%%\n", n_slots, ubatch,
                    100*base.rate(), 100*near.rate(), 100*shift.rate(), 100*both.rate());
            n_cases++;
            n_better += near.rate() > base.rate();
            ok = ok && base.total == near.total && base.total == shift.total;
        }
    }

    // without the options the policy is the one the cache ran before them: same plan as a run that passes no near list
    {
        trace_params tpu = tp;
        tpu.n_near = 0;
        const std::vector<int32_t> narrow = make_trace(tpu);
        const int32_t n_slots = (int32_t) (0.25*tp.n_layer*tp.n_expert);
        bool ok2 = true;
        const run_result a = run(tpu, narrow, n_slots, false, false, ok2);
        const run_result b = run(tpu, narrow, n_slots, true,  false, ok2); // an empty near list
        ok = ok && ok2 && a.hits == b.hits;
    }

    printf("near-miss credit raised the hit rate in %d of %d cases\n", n_better, n_cases);
    if (!ok) {
        printf("FAIL: invariants\n");
        return 1;
    }
    printf("OK\n");
    return 0;
}

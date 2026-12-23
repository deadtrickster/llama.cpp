#pragma once

// [loop-guard] LLAMA_SERVER_LOOP_GUARD=1 ends a generation with finish_reason length when one token period repeats
// exactly over a long window (a tool call or thinking block looping until max_tokens); N > 1 sets the window.
// Idea from FastAsFuck 128805e (AGPL-3.0, reimplemented from its description, no code taken). Default off.

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <vector>

#include "llama.h"

struct server_loop_guard {
    // a hit needs at least max(min_window, 4 * period) tokens equal to the tokens one period earlier
    int32_t min_tokens = 1536;
    int32_t min_window = 1024;
    int32_t max_period = 512;
    int32_t every      = 64;

    // 0 when off
    static int32_t env_window() {
        static const int32_t v = [] {
            const char * e = std::getenv("LLAMA_SERVER_LOOP_GUARD");
            return e != nullptr ? std::max(0, std::atoi(e)) : 0;
        }();
        return v;
    }

    void configure(int32_t window) {
        if (window > 1) {
            min_window = window;
            min_tokens = window + window / 2;
            every      = std::clamp(window / 8, 1, 64);
        }
    }

    void reset() {
        toks.clear();
        n_seen = 0;
    }

    // the period of a loop that ends at this token, 0 when there is none
    int32_t push(llama_token tok) {
        const size_t cap = (size_t) (std::max(min_window, 4 * max_period) + max_period);
        if (toks.size() == 2 * cap) {
            toks.erase(toks.begin(), toks.begin() + cap);
        }
        toks.push_back(tok);
        n_seen++;
        if (n_seen < min_tokens || n_seen % every != 0) {
            return 0;
        }
        const int64_t n = (int64_t) toks.size();
        for (int32_t period = 1; period <= max_period; ++period) {
            const int64_t window = std::max<int64_t>(min_window, 4 * (int64_t) period);
            if (window + period > n) {
                break;
            }
            int64_t i = n - 1;
            while (i >= n - window && toks[i] == toks[i - period]) {
                --i;
            }
            if (i < n - window) {
                return period;
            }
        }
        return 0;
    }

    int64_t n_seen = 0;

  private:
    std::vector<llama_token> toks;
};

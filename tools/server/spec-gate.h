#pragma once
// [spec-gate] a sequence's draft-depth tier from its own miss-rate regime, after sushi's SpecGate
// (upstreams/sushi 6b184b52, dsv41_moe.zig). Tiers are 1, 3 and 4 drafted tokens per round: 4 for a
// near-perfect streak, 3 for the ordinary regime, 1 for cold, burst or cooled-down sequences.
// Two signals, both per sequence. The EMA samples every drafted token (accepted = hit, rejected = miss),
// so it reads on the same scale as the server's own acceptance stat and stays comparable across tiers;
// the burst guard counts rounds that accepted NOTHING, the fully wasted draft sushi calls a miss. The
// boundaries sit inside this fork's traffic (darwin per-task acceptance p05 0.42, p50 0.64, p90 0.85),
// not at sushi's near-zero-miss layer numbers.
struct server_spec_gate {
    static constexpr int tier_cold = 1;
    static constexpr int tier_warm = 3;
    static constexpr int tier_deep = 4;

    static constexpr int ema_window        = 16;   // expanding mean, then EMA with alpha = 1/16
    static constexpr int ema_scale         = 16384; // Q14
    static constexpr int warm_min_samples  = 4;    // a cold sequence starts at tier 1
    static constexpr int deep_streak_min   = 8;    // consecutive fully-accepted rounds to enter tier 4
    static constexpr int burst_miss_streak = 2;    // consecutive rounds that accepted nothing
    static constexpr int burst_window_len  = 10;   // ... or this many wasted rounds in the last 10
    static constexpr int burst_window_misses = 4;
    static constexpr int cooldown_init     = 8;    // rounds held at tier 1 after a burst
    static constexpr int cooldown_max      = 32;   // doubling on each failed recovery probe

    static constexpr int hot_miss_max_q14   = 2458; // 15.0% miss (acceptance 0.85, darwin p90)
    static constexpr int cold_miss_min_q14  = 8192; // 50.0% miss (acceptance 0.50, darwin p10-p25 tail)

    int miss_ema_q14   = 0;   // miss rate over drafted tokens, Q14
    int samples        = 0;   // drafted tokens sampled, capped at ema_window
    int hit_streak     = 0;   // consecutive rounds that accepted everything drafted
    int miss_streak    = 0;   // consecutive rounds that accepted nothing
    int window         = 0;   // bitmask of the last <= burst_window_len rounds: 1 = accepted nothing
    int window_len     = 0;   // rounds actually recorded in the window, capped at burst_window_len
    int cooldown       = 0;   // rounds still to hold at tier 1
    int next_cooldown  = cooldown_init;
    bool probing       = false; // the first round after a cooldown: 1/1 clears it, 0/1 re-arms at double

    int tier() const {
        if (cooldown > 0 || probing) {
            return tier_cold;
        }
        if (samples < warm_min_samples) {
            return tier_cold;
        }
        if (miss_streak >= burst_miss_streak) {
            return tier_cold;
        }
        if (window_misses(window) >= burst_window_misses) {
            return tier_cold;
        }
        if (miss_ema_q14 > cold_miss_min_q14) {
            return tier_cold;
        }
        if (miss_ema_q14 < hot_miss_max_q14 && hit_streak >= deep_streak_min) {
            return tier_deep;
        }
        return tier_warm;
    }

    double miss_rate() const {
        return (double) miss_ema_q14 / (double) ema_scale;
    }

    static int window_misses(int bits) {
        int n = 0;
        for (int b = bits; b; b >>= 1) {
            n += b & 1;
        }
        return n;
    }

    void reset() {
        miss_ema_q14 = 0;
        samples      = 0;
        hit_streak   = 0;
        miss_streak  = 0;
        window       = 0;
        window_len   = 0;
        cooldown     = 0;
        next_cooldown = cooldown_init;
        probing      = false;
    }

    // one settled verify round: n_draft offered, n_accepted survived (0 <= n_accepted <= n_draft)
    void note_round(int n_draft, int n_accepted) {
        if (n_draft <= 0) {
            return;
        }
        n_accepted = n_accepted < 0 ? 0 : (n_accepted > n_draft ? n_draft : n_accepted);

        const bool full  = n_accepted == n_draft;
        const bool empty = n_accepted == 0;

        // the EMA is per drafted token, hits first, then the rejected ones
        for (int i = 0; i < n_accepted; ++i) {
            update_ema(false);
        }
        for (int i = n_accepted; i < n_draft; ++i) {
            update_ema(true);
        }

        if (cooldown > 0) {
            // held at tier 1: outcomes feed the EMA, but the forced-depth rounds earn no streak and only the
            // probe can end the cooldown
            if (--cooldown == 0) {
                probing = true;
            }
            return;
        }
        if (probing) {
            probing = false;
            if (full) {
                next_cooldown = cooldown_init;
                miss_streak   = 0;
                window        = 0;
                window_len    = 0;
            } else {
                cooldown      = next_cooldown;
                next_cooldown = cooldown_max < next_cooldown * 2 ? cooldown_max : next_cooldown * 2;
            }
            return;
        }

        // a partial reject falls tier 4 -> tier 3, never to 1. Rounds settled while cooled down or probing
        // earned no streak above, so recovery climbs 1 -> 3 -> 4 rather than jumping straight to deep
        hit_streak = full ? hit_streak + 1 : 0;

        miss_streak = empty ? miss_streak + 1 : 0;
        push_window(empty);

        if (miss_streak >= burst_miss_streak || window_misses(window) >= burst_window_misses) {
            cooldown      = next_cooldown;
            next_cooldown = cooldown_max < next_cooldown * 2 ? cooldown_max : next_cooldown * 2;
        }
    }

private:
    void update_ema(bool miss) {
        if (samples < ema_window) {
            samples += 1;
        }
        if (miss) {
            const int diff = ema_scale - miss_ema_q14;
            if (diff > 0) {
                int step = (diff + samples / 2) / samples;
                if (step < 1) {
                    step = 1;
                }
                miss_ema_q14 = miss_ema_q14 + step > ema_scale ? ema_scale : miss_ema_q14 + step;
            }
        } else if (miss_ema_q14 > 0) {
            int step = (miss_ema_q14 + samples / 2) / samples;
            if (step < 1) {
                step = 1;
            }
            miss_ema_q14 -= step;
        }
    }

    void push_window(bool miss) {
        const int mask = (1 << burst_window_len) - 1;
        window = ((window << 1) | (miss ? 1 : 0)) & mask;
        if (window_len < burst_window_len) {
            window_len += 1;
        }
    }
};

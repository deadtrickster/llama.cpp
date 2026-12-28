// [spec-policy] deterministic tests of the draft policies: the adapt state machine, the survival calibration, the
// cost model, the depth selector, the copy width and the copy agreement rule

#include "spec-policy.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static int n_fail = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
            n_fail++;                                                            \
        }                                                                        \
    } while (0)

static bool near(double a, double b, double eps) {
    return std::fabs(a - b) <= eps;
}

static void test_adapt() {
    {
        const auto c = common_spec_adapt_cfg::parse("32,0.35,64");
        CHECK(c.on() && c.window == 32 && near(c.thresh, 0.35, 1e-6) && c.serial == 64);
        CHECK(!common_spec_adapt_cfg::parse(nullptr).on());
        CHECK(!common_spec_adapt_cfg::parse("0").on());
        const auto d = common_spec_adapt_cfg::parse("1");
        CHECK(d.on() && d.window == 32 && d.serial == 64);
        const auto e = common_spec_adapt_cfg::parse("8,0.5,4");
        CHECK(e.window == 8 && near(e.thresh, 0.5, 1e-6) && e.serial == 4);
    }

    // a window under the threshold trips on its last round, and only then
    {
        const auto c = common_spec_adapt_cfg::parse("32,0.35,64");
        common_spec_adapt a;
        for (int i = 0; i < 31; ++i) {
            CHECK(a.allow_draft());
            CHECK(!a.on_round(c, 4, 1));
        }
        CHECK(a.on_round(c, 4, 1)); // 32 / 128 = 0.25
        CHECK(a.n_trips == 1);
        int refused = 0;
        while (!a.allow_draft()) {
            refused++;
            CHECK(refused <= 64);
        }
        CHECK(refused == 64);
        CHECK(a.allow_draft());
    }

    // at the threshold it does not trip; rounds without a draft do not count
    {
        const auto c = common_spec_adapt_cfg::parse("4,0.5,10");
        common_spec_adapt a;
        CHECK(!a.on_round(c, 0, 0));
        for (int i = 0; i < 3; ++i) {
            CHECK(!a.on_round(c, 4, 2));
        }
        CHECK(!a.on_round(c, 4, 2)); // exactly 0.5
        CHECK(a.allow_draft());
        // accepted is clamped to drafted
        for (int i = 0; i < 3; ++i) {
            CHECK(!a.on_round(c, 2, 9));
        }
        CHECK(!a.on_round(c, 2, 0)); // 6 / 8
    }

    // off: never trips
    {
        common_spec_adapt a;
        for (int i = 0; i < 100; ++i) {
            CHECK(!a.on_round(common_spec_adapt_cfg{}, 4, 0));
            CHECK(a.allow_draft());
        }
    }
}

static void test_calib() {
    common_spec_calib k;

    // the prior is Ciru's selector: sigmoid(0.68 logit(g) - 0.10 - 0.045 j)
    {
        const double x = 0.68 * std::log(0.9 / 0.1) - 0.10;
        CHECK(near(k.prior(0.9f, 0), 1.0 / (1.0 + std::exp(-x)), 1e-5));
        CHECK(k.prior(0.9f, 3) < k.prior(0.9f, 0));
        CHECK(k.prior(0.3f, 0) < k.prior(0.9f, 0));
    }

    // without evidence the fit is the prior at the bin centre, non-decreasing in g
    for (int j = 0; j < 4; ++j) {
        float prev = -1.0f;
        for (int b = 0; b < common_spec_calib::n_bin; ++b) {
            const float g = ((float) b + 0.5f) / common_spec_calib::n_bin;
            const float s = k.survival(g, j);
            CHECK(near(s, k.prior(g, j), 1e-5));
            CHECK(s >= prev);
            prev = s;
        }
    }

    // evidence at the first token moves the deeper positions with it: a drafter whose confidence reads low but
    // whose first tokens are always accepted is trusted deeper too
    {
        common_spec_calib c;
        const float lo = 0.1f;
        const float before = c.survival(lo, 3);
        for (int i = 0; i < 200; ++i) {
            c.observe(&lo, 1, 1, 1);
        }
        CHECK(c.survival(lo, 0) > 0.8f); // pooled with the higher bins, which must not read lower
        CHECK(c.survival(lo, 3) > 0.7f);
        CHECK(c.survival(lo, 3) > before + 0.3f);
        CHECK(c.survival(lo, 3) < c.survival(lo, 0));
    }

    // reached tokens only: 4 drafted, 1 accepted -> token 0 accepted, token 1 rejected, 2 and 3 never reached
    {
        common_spec_calib c;
        c.decay = 1.0f;
        const float g[4] = { 0.95f, 0.95f, 0.95f, 0.95f };
        c.observe(g, 4, 4, 1);
        const int b = common_spec_calib::bin_of(0.95f);
        CHECK(near(c.att[0][b], 1, 1e-6) && near(c.acc[0][b], 1, 1e-6));
        CHECK(near(c.att[1][b], 1, 1e-6) && near(c.acc[1][b], 0, 1e-6));
        CHECK(near(c.att[2][b], 0, 1e-6) && near(c.att[3][b], 0, 1e-6));
        // no confidence lands in the unknown bin
        c.observe(nullptr, 0, 2, 2);
        CHECK(near(c.att[0][common_spec_calib::n_bin], 1, 1e-6));
        CHECK(near(c.att[1][common_spec_calib::n_bin], 1, 1e-6));
    }

    // evidence moves the estimate to the observed rate; contradicting bins are pooled so g stays monotone
    {
        common_spec_calib c;
        const float hi = 0.95f, lo = 0.15f;
        for (int i = 0; i < 2000; ++i) {
            c.observe(&hi, 1, 1, 0); // high confidence, always rejected
            c.observe(&lo, 1, 1, 1); // low confidence, always accepted
        }
        const float s_hi = c.survival(hi, 0);
        const float s_lo = c.survival(lo, 0);
        CHECK(s_hi >= s_lo);
        float prev = -1.0f;
        for (int b = 0; b < common_spec_calib::n_bin; ++b) {
            const float s = c.survival(((float) b + 0.5f) / common_spec_calib::n_bin, 0);
            CHECK(s >= prev - 1e-6f);
            prev = s;
        }
    }
    {
        common_spec_calib c;
        const float hi = 0.95f;
        for (int i = 0; i < 2000; ++i) {
            c.observe(&hi, 1, 1, 1);
        }
        CHECK(c.survival(hi, 0) > 0.97f);
        common_spec_calib d;
        const float mid = 0.55f;
        for (int i = 0; i < 2000; ++i) {
            d.observe(&mid, 1, 1, 0);
        }
        CHECK(d.survival(mid, 0) < 0.05f);
    }
}

static void test_cost() {
    common_spec_cost c; // prior 40 + 5.5 (rows - 1), draft 1.9
    CHECK(near(c.verify(1, 0), 40.0, 1e-9));
    CHECK(near(c.verify(5, 0), 62.0, 1e-9));
    CHECK(near(c.draft_step(1), 1.9, 1e-6));

    // one width measured: its level, the prior's slope
    c.add_verify(5, 100, 70.0f);
    CHECK(near(c.verify(5, 100), 70.0, 1e-6));
    CHECK(near(c.verify(6, 100), 75.5, 1e-6));
    // other buckets keep the prior
    CHECK(near(c.verify(5, 40000), 62.0, 1e-9));

    // two widths: the line through them; outside, the prior's slope continues it
    common_spec_cost d;
    d.decay = 1.0f;
    for (int i = 0; i < 10; ++i) {
        d.add_verify(1, 0, 30.0f);
        d.add_verify(5, 0, 50.0f);
    }
    CHECK(near(d.verify(3, 0), 40.0, 1e-6));
    CHECK(near(d.verify(5, 0), 50.0, 1e-6));
    CHECK(near(d.verify(7, 0), 50.0 + 2 * 5.5, 1e-6));

    // a cost never falls with rows
    common_spec_cost e;
    e.decay = 1.0f;
    e.add_verify(1, 0, 50.0f);
    e.add_verify(4, 0, 40.0f);
    CHECK(e.verify(4, 0) >= e.verify(1, 0) - 1e-9);

    // measured draft steps replace the prior
    d.add_draft_step(2, 3.0f);
    CHECK(near(d.draft_step(2), 3.0, 1e-6));
    CHECK(d.draft_step(3) > d.draft_step(1));

    CHECK(e.parse_prior("35,4,2") && near(e.c0, 35, 1e-6) && !e.frozen);
    CHECK(!e.parse_prior("x"));

    // a frozen prior ignores measurements
    common_spec_cost f;
    CHECK(f.parse_prior("56,1.5,1.9,1") && f.frozen);
    f.add_verify(1, 0, 1.0f);
    f.add_verify(9, 0, 9.0f);
    f.add_draft_step(1, 0.1f);
    CHECK(near(f.verify(9, 0), 56 + 8 * 1.5, 1e-6));
    CHECK(near(f.draft_step(1), 1.9, 1e-6));
}

// [spike-proof] a steady 8 ms per row with a 59.3 ms per row cold read every few rounds, as sushi 9adcd14dd measured
static double slope_after(float outlier, bool spikes, float row_ms, int rounds, common_spec_cost * out = nullptr) {
    common_spec_cost c;
    c.outlier = outlier;
    for (int t = 0; t < rounds; ++t) {
        const int  rows  = 1 + t % 8;
        const bool spike = spikes && (t % 15 == 5 || t % 15 == 6);
        c.add_verify(rows, 1000, 60.0f + (float) (rows - 1) * (spike ? 59.3f : row_ms));
    }
    if (out) {
        *out = c;
    }
    return (c.verify(8, 1000) - c.verify(1, 1000)) / 7.0;
}

static void test_cost_spikes() {
    // without the guard the spikes pull the per-row cost far up, with it the fit stays near 8
    const double raw     = slope_after(0.0f, true, 8.0f, 200);
    const double guarded = slope_after(2.0f, true, 8.0f, 200);
    CHECK(raw > 11.0);
    CHECK(guarded < 10.0 && guarded < raw - 2.0);
    // no spikes: the guard changes nothing
    CHECK(near(slope_after(0.0f, false, 8.0f, 200), slope_after(2.0f, false, 8.0f, 200), 1e-6));
    // a lasting slowdown is not a spike: 20 ms per row is followed
    common_spec_cost c;
    slope_after(2.0f, false, 8.0f, 100, &c);
    for (int t = 0; t < 200; ++t) {
        const int rows = 1 + t % 8;
        c.add_verify(rows, 1000, 60.0f + (float) (rows - 1) * 20.0f);
    }
    CHECK((c.verify(8, 1000) - c.verify(1, 1000)) / 7.0 > 17.0);

    // draft steps: one slow step moves the cell by at most the cap
    common_spec_cost d;
    d.outlier = 2.0f;
    for (int i = 0; i < 20; ++i) {
        d.add_draft_step(1, 2.0f);
    }
    d.add_draft_step(1, 40.0f);
    CHECK(d.draft_step(1) < 2.3);
    for (int i = 0; i < 40; ++i) {
        d.add_draft_step(1, 6.0f);
    }
    CHECK(d.draft_step(1) > 5.5);
}

// brute force of the selector, written independently of the library
static int ref_pick(const std::vector<std::vector<float>> & surv, int d_max, double c0, double c_row, double fixed) {
    int best = 0;
    double br = -1;
    for (int d = 0; d <= d_max; ++d) {
        double e = 0;
        int rows = 0;
        for (const auto & s : surv) {
            double reach = 1, es = 1;
            int n = std::min<int>(d, (int) s.size());
            for (int i = 0; i < n; ++i) {
                reach *= s[i];
                es += reach;
            }
            e += es;
            rows += 1 + n;
        }
        const double r = e / (c0 + c_row * (rows - 1) + fixed);
        if (r > br * (1 + 1e-9)) {
            br = r;
            best = d;
        }
    }
    return best;
}

static void test_pick() {
    common_spec_cost c;

    CHECK(near(common_spec_expect({ 1, 1, 1 }, 2), 3.0, 1e-9));
    CHECK(near(common_spec_expect({ 0.5f, 0.5f }, 2), 1.75, 1e-9));
    CHECK(near(common_spec_expect({ 0.5f }, 4), 1.5, 1e-9));

    // against the brute force over a grid of survivals, depths and group sizes
    for (float p = 0.05f; p < 1.0f; p += 0.05f) {
        for (int k = 1; k <= 4; ++k) {
            std::vector<std::vector<float>> surv(k, std::vector<float>(7, p));
            surv[0][2] = std::min(1.0f, p + 0.1f);
            for (double fixed : { 0.0, 7.6 }) {
                CHECK(common_spec_ctrl_pick(surv, 7, c, 0, fixed) == ref_pick(surv, 7, 40, 5.5, fixed));
            }
        }
    }

    // more survival never picks shallower
    int prev = 0;
    for (float p = 0.0f; p <= 1.0f; p += 0.02f) {
        const int d = common_spec_ctrl_pick({ std::vector<float>(6, p) }, 6, c, 0, 0.0);
        CHECK(d >= prev);
        prev = d;
    }
    CHECK(prev == 6);
    CHECK(common_spec_ctrl_pick({ std::vector<float>(6, 0.0f) }, 6, c, 0, 0.0) == 0);

    // a draft shorter than d contributes its own length; a tie goes to the shallower depth
    CHECK(common_spec_ctrl_pick({ { 0.99f, 0.99f } }, 6, c, 0, 0.0) == 2);

    // dearer rows pick shallower (a 32k verify row costs more)
    common_spec_cost dear;
    dear.c_row = 20.0f;
    const std::vector<std::vector<float>> s7 = { std::vector<float>(7, 0.8f) };
    CHECK(common_spec_ctrl_pick(s7, 7, dear, 0, 0.0) < common_spec_ctrl_pick(s7, 7, c, 0, 0.0));
}

static void test_extend() {
    common_spec_cost c;
    // high survival keeps drafting, low stops; a lone sequence at depth 0
    CHECK(common_spec_ctrl_extend({ {} }, { 0.9f }, c, 0, 0.0));
    CHECK(!common_spec_ctrl_extend({ {} }, { 0.05f }, c, 0, 0.0));
    CHECK(!common_spec_ctrl_extend({ { 0.9f } }, { -1.0f }, c, 0, 1.9));

    // consistent with the pick: drafting the chain step by step stops where the pick would place it, when the
    // predicted survival is the one the token then has
    for (float p = 0.3f; p < 1.0f; p += 0.1f) {
        std::vector<std::vector<float>> s = { {} };
        double spent = 0;
        int steps = 0;
        while (steps < 7 && common_spec_ctrl_extend(s, { p }, c, 0, spent)) {
            s[0].push_back(p);
            spent += c.draft_step(1);
            steps++;
        }
        const int d = common_spec_ctrl_pick(s, steps, c, 0, spent);
        CHECK(d == steps);
    }

    // a group decides together: two confident sequences extend, one confident and three hopeless do not
    CHECK(common_spec_ctrl_extend({ {}, {} }, { 0.9f, 0.9f }, c, 0, 0.0));
    CHECK(!common_spec_ctrl_extend({ {}, {}, {}, {} }, { 0.9f, 0.02f, 0.02f, 0.02f }, c, 0, 0.0));
}

static void test_copy_width() {
    common_spec_cost c;
    c.c0 = 56.0f;
    c.c_row = 1.5f; // a wide verify is cheap per row, as in Super Roc's price table

    common_spec_copy_width w;
    CHECK(w.pick(16, 200, 64, c, 0) == 16); // off
    w.max_len = 127;
    CHECK(w.pick(16, 200, 64, c, 0) == 16); // no streak yet
    for (int i = 0; i < 3; ++i) {
        w.observe(16, 16);
    }
    CHECK(w.streak == 3);
    for (int i = 0; i < 50; ++i) {
        w.observe(16, 16);
    }
    CHECK(w.pick(16, 200, 8, c, 0) == 16);    // weak match
    CHECK(w.pick(16, 200, 64, c, 0) == 127);  // strong match, long streak, cheap rows
    CHECK(w.pick(16, 40, 64, c, 0) == 31);    // the source holds 40 more tokens
    CHECK(w.pick(16, 10, 64, c, 0) == 10);

    common_spec_copy_width cap = w;
    cap.max_len = 63;
    CHECK(cap.pick(16, 200, 64, c, 0) == 63);

    // one miss resets the streak
    w.observe(16, 3);
    CHECK(w.streak == 0);
    CHECK(w.pick(16, 200, 64, c, 0) == 16);

    // poor survival stays narrow even with a streak
    common_spec_copy_width p;
    p.max_len = 127;
    p.hits = 1.0f;
    p.misses = 3.0f;
    p.streak = 5;
    CHECK(p.pick(16, 200, 64, c, 0) == 16);
}

static void test_copy_agree() {
    const int32_t copy[6] = { 5, 6, 7, 8, 9, 10 };
    const int32_t same[3] = { 5, 6, 1 };
    const int32_t diff[3] = { 4, 6, 7 };
    CHECK(common_spec_copy_agrees(copy, 6, same, 3, 4));
    CHECK(!common_spec_copy_agrees(copy, 6, diff, 3, 4));
    CHECK(!common_spec_copy_agrees(copy, 3, same, 3, 1)); // not longer than the draft
    CHECK(!common_spec_copy_agrees(copy, 4, same, 1, 5)); // under the minimum length
    CHECK(!common_spec_copy_agrees(copy, 6, same, 0, 1)); // no draft to agree with
}


// [spec-ctrl] a sampled chain cut after the draw: exact enumeration of a 3-token toy (two drafted tokens drawn from
// q, rejection-verified against p up to the picked depth). The first emitted token must follow p. A pick that reads
// the drawn tokens' confidences breaks that; the prior survival (common_spec_cut_surv with prior) keeps it
static double cut_tv(const float * q, const float * p, bool prior, double fixed_ms, int * n_depths) {
    common_spec_calib cal;
    common_spec_cost  c;
    double out[3] = {};
    bool seen[8] = {};
    for (int x0 = 0; x0 < 3; ++x0) {
        for (int x1 = 0; x1 < 3; ++x1) {
            const double w = (double) q[x0] * q[x1];
            std::vector<float> sv;
            common_spec_cut_surv(cal, { q[x0], q[x1] }, 2, prior, 2, sv);
            const int d = common_spec_ctrl_pick({ sv }, 2, c, 0, fixed_ms);
            seen[d] = true;
            if (d == 0) {
                for (int t = 0; t < 3; ++t) {
                    out[t] += w * p[t];
                }
                continue;
            }
            const double acc = std::min(1.0, (double) p[x0] / q[x0]);
            double res[3];
            double z = 0.0;
            for (int t = 0; t < 3; ++t) {
                res[t] = std::max(0.0, (double) p[t] - q[t]);
                z += res[t];
            }
            out[x0] += w * acc;
            for (int t = 0; t < 3 && z > 0.0; ++t) {
                out[t] += w * (1.0 - acc) * res[t] / z;
            }
        }
    }
    *n_depths = 0;
    for (bool b : seen) {
        *n_depths += b ? 1 : 0;
    }
    double tv = 0.0;
    for (int t = 0; t < 3; ++t) {
        tv += 0.5 * std::fabs(out[t] - p[t]);
    }
    return tv;
}

static void test_cut_sampled() {
    const float p[3] = { 0.40f, 0.35f, 0.25f };
    bool biased = false;
    double tv_max = 0.0;
    for (float a = 0.30f; a < 0.99f; a += 0.03f) {
        const float q[3] = { a, (1.0f - a) * 0.7f, (1.0f - a) * 0.3f };
        for (double fixed : { 0.0, 5.0, 20.0, 60.0, 200.0 }) {
            int nd = 0;
            CHECK(cut_tv(q, p, true, fixed, &nd) < 1e-6); // float q sums to 1 within ~1e-7
            CHECK(nd == 1);
            const double tv = cut_tv(q, p, false, fixed, &nd);
            tv_max = std::max(tv_max, tv);
            if (tv > 1e-3 && nd > 1) {
                biased = true;
            }
        }
    }
    // the confidence-reading cut is skewed somewhere on the grid, else the toy proves nothing
    CHECK(biased);
    printf("test-spec-policy: confidence-read cut, largest total variation on the toy %.4f\n", tv_max);

    // the prior vector ignores conf and len and has n_nom positions
    common_spec_calib cal;
    std::vector<float> a, b;
    common_spec_cut_surv(cal, { 0.99f, 0.98f }, 2, true, 4, a);
    common_spec_cut_surv(cal, { 0.01f }, 1, true, 4, b);
    CHECK(a.size() == 4 && a == b);
    common_spec_cut_surv(cal, { 0.99f, 0.01f }, 2, false, 4, a);
    CHECK(a.size() == 2 && a[0] > a[1]);
}

int main() {
    test_cost_spikes();
    test_adapt();
    test_calib();
    test_cost();
    test_pick();
    test_extend();
    test_copy_width();
    test_copy_agree();
    test_cut_sampled();
    if (n_fail) {
        fprintf(stderr, "test-spec-policy: %d check(s) failed\n", n_fail);
        return 1;
    }
    printf("test-spec-policy: ok\n");
    return 0;
}

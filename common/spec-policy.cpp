#include "spec-policy.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// ---------------------------------------------------------------------------------------------------------------
// [spec-adapt]

common_spec_adapt_cfg common_spec_adapt_cfg::parse(const char * s) {
    common_spec_adapt_cfg cfg;
    if (s == nullptr || *s == '\0') {
        return cfg;
    }
    int   w = 0, n = 0;
    float t = 0.0f;
    if (sscanf(s, "%d,%f,%d", &w, &t, &n) != 3 || w <= 0 || t < 0.0f || t > 1.0f || n <= 0) {
        // "1" alone, or anything malformed, takes Halogen's defaults
        if (atoi(s) == 0) {
            return cfg;
        }
        w = 32;
        t = 0.35f;
        n = 64;
    }
    cfg.window = w;
    cfg.thresh = t;
    cfg.serial = n;
    return cfg;
}

const common_spec_adapt_cfg & common_spec_adapt_cfg::env() {
    static const common_spec_adapt_cfg cfg = parse(getenv("LLAMA_SPEC_ADAPT"));
    return cfg;
}

bool common_spec_adapt::allow_draft() {
    if (serial_left > 0) {
        serial_left--;
        return false;
    }
    return true;
}

bool common_spec_adapt::on_round(const common_spec_adapt_cfg & cfg, int32_t drafted, int32_t accepted) {
    if (!cfg.on() || drafted <= 0) {
        return false;
    }
    n_rounds++;
    n_drafted  += drafted;
    n_accepted += std::min(accepted, drafted);
    if (n_rounds < cfg.window) {
        return false;
    }
    const bool low = (double) n_accepted < (double) cfg.thresh * (double) n_drafted;
    n_rounds = n_drafted = n_accepted = 0;
    if (low) {
        serial_left = cfg.serial;
        n_trips++;
    }
    return low;
}

// ---------------------------------------------------------------------------------------------------------------
// [spec-ctrl] calibration

static float sigmoidf(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

int common_spec_calib::bin_of(float g) {
    if (!(g >= 0.0f)) {
        return n_bin;
    }
    const int b = (int) (g * n_bin);
    return std::min(b, n_bin - 1);
}

float common_spec_calib::prior(float g, int j) const {
    const float gc = std::min(std::max(g < 0.0f ? g_unknown : g, 1e-4f), 1.0f - 1e-4f);
    return sigmoidf(a * std::log(gc / (1.0f - gc)) + b + c * (float) j);
}

// the prior of a cell: Ciru's model at position 0; at later positions position 0's fit shifted by the position
// term in logit space, so evidence at the first token, which every round yields, informs the deeper ones
float common_spec_calib::cell_prior(int j, int bi) const {
    const float g = bi < n_bin ? ((float) bi + 0.5f) / (float) n_bin : -1.0f;
    if (j == 0) {
        return prior(g, 0);
    }
    const float f0 = std::min(std::max(fit[0][bi], 1e-4f), 1.0f - 1e-4f);
    return sigmoidf(std::log(f0 / (1.0f - f0)) + c * (float) j);
}

void common_spec_calib::refit() {
    for (int j = 0; j < n_pos; ++j) {
        // pool-adjacent-violators over the confidence bins, weighted by evidence plus prior weight
        double sw[n_bin];
        double sv[n_bin];
        int    cnt[n_bin];
        int    top = 0;
        for (int bi = 0; bi < n_bin; ++bi) {
            const double w = (double) att[j][bi] + m;
            const double v = ((double) acc[j][bi] + m * cell_prior(j, bi)) / w;
            sw[top]  = w;
            sv[top]  = w * v;
            cnt[top] = 1;
            ++top;
            while (top >= 2 && sv[top - 2] / sw[top - 2] > sv[top - 1] / sw[top - 1]) {
                sw[top - 2]  += sw[top - 1];
                sv[top - 2]  += sv[top - 1];
                cnt[top - 2] += cnt[top - 1];
                --top;
            }
        }
        int bi = 0;
        for (int t = 0; t < top; ++t) {
            const float v = (float) (sv[t] / sw[t]);
            for (int k = 0; k < cnt[t]; ++k) {
                fit[j][bi++] = v;
            }
        }
        fit[j][n_bin] = (acc[j][n_bin] + m * cell_prior(j, n_bin)) / (att[j][n_bin] + m);
    }
    dirty = false;
}

float common_spec_calib::survival(float g, int j) {
    if (dirty) {
        refit();
    }
    return fit[std::min(std::max(j, 0), n_pos - 1)][bin_of(g)];
}

void common_spec_calib::observe(const float * conf, int32_t n_conf, int32_t n_draft, int32_t n_accepted) {
    if (n_draft <= 0) {
        return;
    }
    for (int j = 0; j < n_pos; ++j) {
        for (int bi = 0; bi <= n_bin; ++bi) {
            att[j][bi] *= decay;
            acc[j][bi] *= decay;
        }
    }
    // a token is reached when every token before it was accepted; the first rejected one is the last reached
    const int32_t n_reached = std::min(n_draft, n_accepted + 1);
    for (int32_t i = 0; i < n_reached; ++i) {
        const int j  = std::min<int>(i, n_pos - 1);
        const int bi = conf != nullptr && i < n_conf ? bin_of(conf[i]) : n_bin;
        att[j][bi] += 1.0f;
        acc[j][bi] += i < n_accepted ? 1.0f : 0.0f;
    }
    dirty = true;
}

// ---------------------------------------------------------------------------------------------------------------
// [spec-ctrl] cost

int common_spec_cost::bucket_of(int32_t n_ctx) {
    if (n_ctx < 8192) {
        return 0;
    }
    if (n_ctx < 32768) {
        return 1;
    }
    return n_ctx < 131072 ? 2 : 3;
}

float common_spec_cost::ratio_window::admit(float ms, float pred, float outlier) {
    if (!(outlier > 1.0f) || !(pred > 0.0f)) {
        return ms;
    }
    r[idx] = ms / pred;
    idx = (idx + 1) % n;
    len = std::min(len + 1, n);
    float s[n];
    std::copy(r, r + len, s);
    std::sort(s, s + len);
    const float med = s[(len - 1) / 2];
    return med > outlier ? ms : std::min(ms, outlier * pred);
}

void common_spec_cost::add_verify(int32_t rows, int32_t n_ctx, float ms) {
    if (frozen || rows <= 0 || !(ms > 0.0f)) {
        return;
    }
    auto & f = fits[bucket_of(n_ctx)];
    if (outlier > 1.0f) {
        ms = f.win.admit(ms, (float) verify(rows, n_ctx), outlier);
    }
    f.sw  = f.sw  * decay + 1.0;
    f.sx  = f.sx  * decay + rows;
    f.sy  = f.sy  * decay + ms;
    f.sxx = f.sxx * decay + (double) rows * rows;
    f.sxy = f.sxy * decay + (double) rows * ms;
    f.r_lo = f.r_lo == 0 ? rows : std::min(f.r_lo, rows);
    f.r_hi = std::max(f.r_hi, rows);
}

void common_spec_cost::add_draft_step(int32_t k, float ms) {
    if (frozen || k <= 0 || !(ms > 0.0f)) {
        return;
    }
    float & cell = draft_ms[std::min(k, n_k) - 1];
    if (outlier > 1.0f && cell > 0.0f) {
        ms = draft_win[std::min(k, n_k) - 1].admit(ms, cell, outlier);
    }
    cell = cell > 0.0f ? 0.9f * cell + 0.1f * ms : ms;
}

double common_spec_cost::verify(int32_t rows, int32_t n_ctx) const {
    rows = std::max(rows, 1);
    const auto prior = [&](int32_t r) { return (double) c0 + (double) c_row * (double) (r - 1); };

    const auto & f = fits[bucket_of(n_ctx)];
    if (f.sw <= 0.0) {
        return prior(rows);
    }
    const double x_mean = f.sx / f.sw;
    const double y_mean = f.sy / f.sw;
    const double den    = f.sw * f.sxx - f.sx * f.sx;

    // one width measured: its level with the prior's slope
    if (f.r_lo == f.r_hi || den <= 1e-6 * f.sw * f.sw) {
        return std::max(1e-3, y_mean + (prior(rows) - prior((int32_t) std::lround(x_mean))));
    }

    // a cost never falls with rows; outside the measured widths the prior's slope continues the line
    const double slope = std::max(0.0, (f.sw * f.sxy - f.sx * f.sy) / den);
    const auto   line  = [&](int32_t r) { return y_mean + slope * ((double) r - x_mean); };
    double y;
    if (rows > f.r_hi) {
        y = line(f.r_hi) + (prior(rows) - prior(f.r_hi));
    } else if (rows < f.r_lo) {
        y = line(f.r_lo) - (prior(f.r_lo) - prior(rows));
    } else {
        y = line(rows);
    }
    return std::max(1e-3, y);
}

double common_spec_cost::draft_step(int32_t k) const {
    k = std::max(k, 1);
    const float m = draft_ms[std::min(k, n_k) - 1];
    if (m > 0.0f) {
        return m;
    }
    return (double) c_draft * (1.0 + 0.25 * (double) (k - 1));
}

bool common_spec_cost::parse_prior(const char * s) {
    float a0 = 0, a1 = 0, a2 = 0;
    int   fz = 0;
    const int n = s == nullptr ? 0 : sscanf(s, "%f,%f,%f,%d", &a0, &a1, &a2, &fz);
    if (n < 3 || a0 <= 0 || a1 < 0 || a2 < 0) {
        return false;
    }
    c0      = a0;
    c_row   = a1;
    c_draft = a2;
    frozen  = n == 4 && fz != 0;
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// [spec-ctrl] selection

double common_spec_expect(const std::vector<float> & surv, int32_t d) {
    double e     = 1.0;
    double reach = 1.0;
    const int32_t n = std::min<int32_t>(d, (int32_t) surv.size());
    for (int32_t i = 0; i < n; ++i) {
        reach *= std::min(1.0f, std::max(0.0f, surv[i]));
        e += reach;
    }
    return e;
}

static void group_at(const std::vector<std::vector<float>> & surv, int32_t d, double & e, int32_t & rows) {
    e    = 0.0;
    rows = 0;
    for (const auto & s : surv) {
        e    += common_spec_expect(s, d);
        rows += 1 + std::min<int32_t>(d, (int32_t) s.size());
    }
}

void common_spec_cut_surv(common_spec_calib & cal, const std::vector<float> & conf, int32_t len, bool prior, int32_t n_nom,
        std::vector<float> & sv) {
    sv.resize(std::max<int32_t>(0, prior ? n_nom : len));
    for (int32_t j = 0; j < (int32_t) sv.size(); ++j) {
        sv[j] = cal.survival(!prior && j < (int32_t) conf.size() ? conf[j] : -1.0f, j);
    }
}

bool common_spec_cut_sampled_prior() {
    static const bool on = getenv("LLAMA_SPEC_CUT_SAMPLED_PRIOR") != nullptr && atoi(getenv("LLAMA_SPEC_CUT_SAMPLED_PRIOR")) != 0;
    return on;
}

int32_t common_spec_ctrl_pick(const std::vector<std::vector<float>> & surv, int32_t d_max, const common_spec_cost & cost,
        int32_t n_ctx, double fixed_ms, double * best_ratio) {
    int32_t best   = 0;
    double  best_r = -1.0;
    double  c_run  = 0.0;
    for (int32_t d = 0; d <= std::max(0, d_max); ++d) {
        double  e;
        int32_t rows;
        group_at(surv, d, e, rows);
        c_run = std::max(c_run, cost.verify(rows, n_ctx));
        const double r = e / (c_run + fixed_ms);
        if (r > best_r * (1.0 + 1e-9)) {
            best_r = r;
            best   = d;
        }
    }
    if (best_ratio) {
        *best_ratio = best_r;
    }
    return best;
}

bool common_spec_ctrl_extend(const std::vector<std::vector<float>> & surv, const std::vector<float> & next,
        const common_spec_cost & cost, int32_t n_ctx, double spent_ms) {
    int32_t k = 0;
    int32_t d = 0;
    for (size_t s = 0; s < surv.size(); ++s) {
        d = std::max<int32_t>(d, (int32_t) surv[s].size());
        k += s < next.size() && next[s] >= 0.0f ? 1 : 0;
    }
    if (k == 0) {
        return false;
    }

    double best = 0.0;
    common_spec_ctrl_pick(surv, d, cost, n_ctx, spent_ms, &best);

    std::vector<std::vector<float>> ext = surv;
    for (size_t s = 0; s < ext.size(); ++s) {
        if (s < next.size() && next[s] >= 0.0f) {
            ext[s].push_back(next[s]);
        }
    }
    double  e;
    int32_t rows;
    group_at(ext, d + 1, e, rows);

    int32_t rows_now;
    double  e_now;
    group_at(surv, d, e_now, rows_now);
    const double v = std::max(cost.verify(rows, n_ctx), cost.verify(rows_now, n_ctx));

    return e / (v + spent_ms + cost.draft_step(k)) > best;
}

const common_spec_ctrl_cfg & common_spec_ctrl_cfg::env() {
    static const common_spec_ctrl_cfg cfg = [] {
        common_spec_ctrl_cfg c;
        const char * e = getenv("LLAMA_SPEC_CTRL");
        c.on = e != nullptr && atoi(e) != 0;
        if (const char * p = getenv("LLAMA_SPEC_CTRL_PRIOR")) {
            float a = 0, b = 0, cc = 0;
            if (sscanf(p, "%f,%f,%f", &a, &b, &cc) == 3) {
                c.a = a;
                c.b = b;
                c.c = cc;
            } else {
                fprintf(stderr, "[spec-ctrl] LLAMA_SPEC_CTRL_PRIOR=%s is not a,b,c; keeping the default prior\n", p);
            }
        }
        if (const char * p = getenv("LLAMA_SPEC_CTRL_COST")) {
            if (!c.cost_prior.parse_prior(p)) {
                fprintf(stderr, "[spec-ctrl] LLAMA_SPEC_CTRL_COST=%s is not c0,c_row,c_draft; keeping the default\n", p);
            }
        }
        if (const char * p = getenv("LLAMA_SPEC_CTRL_OUTLIER")) {
            c.cost_prior.outlier = (float) atof(p);
        }
        return c;
    }();
    return cfg;
}

// ---------------------------------------------------------------------------------------------------------------
// [spec-copy-wide]

int32_t common_spec_copy_width::env_max() {
    static const int32_t v = [] {
        const char * e = getenv("LLAMA_SPEC_COPY_WIDE");
        return e != nullptr ? std::max(0, atoi(e)) : 0;
    }();
    return v;
}

int32_t common_spec_copy_width::pick(int32_t base, int32_t avail, int32_t match_len, const common_spec_cost & cost,
        int32_t n_ctx) const {
    const int32_t narrow = std::min(base, avail);
    if (max_len <= base || match_len < strong || streak < streak_min) {
        return narrow;
    }
    static const int32_t ladder[] = { 15, 31, 63, 95, 127 };

    const double s = survival();

    // expected tokens of a copy of length L, the bonus token included
    const auto expect = [&](int32_t L) {
        double e = 1.0, reach = 1.0;
        for (int32_t i = 0; i < L; ++i) {
            reach *= s;
            e += reach;
        }
        return e;
    };

    int32_t best   = narrow;
    double  best_r = expect(narrow) / cost.verify(narrow + 1, n_ctx);
    for (const int32_t L : ladder) {
        if (L <= narrow || L > max_len || L > avail) {
            continue;
        }
        const double r = expect(L) / cost.verify(L + 1, n_ctx);
        if (r > best_r * (1.0 + 1e-9)) {
            best_r = r;
            best   = L;
        }
    }
    return best;
}

void common_spec_copy_width::observe(int32_t n_draft, int32_t n_accepted) {
    if (n_draft <= 0) {
        return;
    }
    n_accepted = std::min(n_accepted, n_draft);
    hits   = 0.98f * hits   + (float) n_accepted;
    misses = 0.98f * misses + (n_accepted < n_draft ? 1.0f : 0.0f);
    streak = n_accepted == n_draft ? streak + 1 : 0;
}

// ---------------------------------------------------------------------------------------------------------------
// [spec-copy-agree]

int32_t common_spec_copy_agree_min() {
    static const int32_t v = [] {
        const char * e = getenv("LLAMA_SPEC_COPY_AGREE");
        return e != nullptr ? std::max(0, atoi(e)) : 0;
    }();
    return v;
}

bool common_spec_copy_agrees(const int32_t * copy, int32_t n_copy, const int32_t * draft, int32_t n_draft, int32_t len_min) {
    if (n_copy <= 0 || n_draft <= 0 || copy == nullptr || draft == nullptr) {
        return false;
    }
    return copy[0] == draft[0] && n_copy > n_draft && n_copy >= len_min;
}

#pragma once

// [spec-policy] draft-length and drafter-choice policies, kept free of llama state so the math is unit tested
// (tests/test-spec-policy.cpp). Every policy is default off; the env readers return a disabled config.

#include <cstdint>
#include <vector>

// [spec-adapt] LLAMA_SPEC_ADAPT=window,thresh,serial: a window of `window` drafted rounds that accepts under
// `thresh` of its drafted tokens switches the sequence to serial decode for `serial` tokens, then a fresh window
struct common_spec_adapt_cfg {
    int32_t window = 0; // 0 = off
    float   thresh = 0.35f;
    int32_t serial = 64;

    bool on() const { return window > 0; }

    static common_spec_adapt_cfg parse(const char * s);
    static const common_spec_adapt_cfg & env();
};

struct common_spec_adapt {
    int32_t  n_rounds    = 0;
    int32_t  n_drafted   = 0;
    int32_t  n_accepted  = 0;
    int32_t  serial_left = 0;
    uint64_t n_trips     = 0;

    void reset() { n_rounds = n_drafted = n_accepted = serial_left = 0; }

    // drafting allowed this round; a refused round is one serial token, so it counts down here
    bool allow_draft();

    // a verified round; true when this round closed a window under the threshold
    bool on_round(const common_spec_adapt_cfg & cfg, int32_t drafted, int32_t accepted);
};

// [spec-ctrl] survival of draft token j given the drafter's confidence g in [0, 1] (negative: unknown).
// Prior p = sigmoid(a * logit(g) + b + c * j) (Ciru's dflash_selector), corrected online per position and
// confidence bin and kept non-decreasing in g (pool-adjacent-violators)
struct common_spec_calib {
    static constexpr int n_pos = 16;
    static constexpr int n_bin = 10; // bins over g; bin n_bin holds drafts without a confidence

    float a = 0.68f;
    float b = -0.10f;
    float c = -0.045f;
    float g_unknown = 0.8f; // the confidence the prior assumes when a drafter reports none
    float m         = 8.0f; // prior weight in pseudo-observations
    float decay     = 0.998f;

    float att[n_pos][n_bin + 1] = {};
    float acc[n_pos][n_bin + 1] = {};
    float fit[n_pos][n_bin + 1] = {};
    bool  dirty = true;

    static int bin_of(float g);

    float prior(float g, int j) const;
    float survival(float g, int j);

    // one verified draft: conf[i] for draft token i (nullptr or shorter: unknown), n_accepted of n_draft accepted
    void observe(const float * conf, int32_t n_conf, int32_t n_draft, int32_t n_accepted);

private:
    float cell_prior(int j, int bi) const;
    void  refit();
};

// [spec-ctrl] what a verify of `rows` rows costs and what one draft step for k sequences costs, in ms. A decayed
// least-squares line per context bucket, the prior until two distinct widths were measured there
struct common_spec_cost {
    static constexpr int n_bucket = 4; // context depth: < 8k, < 32k, < 128k, more
    static constexpr int n_k      = 16;

    float c0      = 40.0f; // prior verify of one row
    float c_row   = 5.5f;  // prior per further row
    float c_draft = 1.9f;  // prior draft step

    // [spike-proof] the last few samples over the fit's own prediction: a sample above outlier times the
    // prediction counts as that much unless the median of the window is above it too, so one slow round (a cold
    // read, a page fault) moves the fit by a bounded step and a lasting slowdown still moves it fully
    struct ratio_window {
        static constexpr int n = 5;
        float r[n] = {};
        int   len  = 0;
        int   idx  = 0;

        // the sample to fit, after recording ms / pred
        float admit(float ms, float pred, float outlier);
    };

    struct fit_acc {
        double sw = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
        int    r_lo = 0, r_hi = 0; // smallest and largest width seen
        ratio_window win;
    };
    fit_acc fits[n_bucket];
    float   draft_ms[n_k] = {};
    ratio_window draft_win[n_k];
    float   decay  = 0.99f;
    bool    frozen = false; // the prior only, nothing measured: an A/B of the survival side alone
    float   outlier = 0.0f; // [spike-proof] LLAMA_SPEC_CTRL_OUTLIER, 0 = off

    static int bucket_of(int32_t n_ctx);

    void add_verify(int32_t rows, int32_t n_ctx, float ms);
    void add_draft_step(int32_t k, float ms);

    double verify(int32_t rows, int32_t n_ctx) const;
    double draft_step(int32_t k) const;

    // "c0,c_row,c_draft[,frozen]"
    bool parse_prior(const char * s);
};

// expected tokens of a round per sequence at depth d: 1 + sum_{i<min(d,n)} prod_{j<=i} surv[j]
double common_spec_expect(const std::vector<float> & surv, int32_t d);

// the depth d in [0, d_max] with the most expected tokens per ms for the whole group. surv[s] is sequence s's
// survival per drafted token; rows at d are sum_s (1 + min(d, n_s)); fixed_ms is paid at every depth (a draft
// already run). Ties go to the shallower depth
// [spec-ctrl] the survival vector a drafted chain enters the depth pick with: cal.survival of conf[j] for its len
// positions, or, when prior, of no confidence for n_nom positions. A sampled chain needs the prior form: a cut that
// reads the drawn tokens' confidences keeps a token more often when the drafter liked it, and the rejection test then
// no longer reproduces the target distribution. LLAMA_SPEC_CUT_SAMPLED_PRIOR=1 turns it on for sampled chains
void common_spec_cut_surv(common_spec_calib & cal, const std::vector<float> & conf, int32_t len, bool prior, int32_t n_nom,
        std::vector<float> & sv);
bool common_spec_cut_sampled_prior();

int32_t common_spec_ctrl_pick(const std::vector<std::vector<float>> & surv, int32_t d_max, const common_spec_cost & cost,
        int32_t n_ctx, double fixed_ms, double * best_ratio = nullptr);

// whether one more draft step pays: surv[s] holds the tokens drafted so far, next[s] the predicted survival of the
// next one (< 0: sequence s stops drafting). spent_ms is the draft time already paid
bool common_spec_ctrl_extend(const std::vector<std::vector<float>> & surv, const std::vector<float> & next,
        const common_spec_cost & cost, int32_t n_ctx, double spent_ms);

// [spec-ctrl] LLAMA_SPEC_CTRL=1 turns the controller on; LLAMA_SPEC_CTRL_PRIOR=a,b,c and
// LLAMA_SPEC_CTRL_COST=c0,c_row,c_draft[,1] override the priors (a trailing 1 keeps the cost prior fixed).
// LLAMA_SPEC_CTRL_OUTLIER=<mult> (e.g. 2) caps a cost sample at mult times the fit's prediction while it is a spike
struct common_spec_ctrl_cfg {
    bool  on = false;
    float a = 0.68f, b = -0.10f, c = -0.045f;
    common_spec_cost cost_prior;

    static const common_spec_ctrl_cfg & env();
};

// [spec-copy-wide] LLAMA_SPEC_COPY_WIDE=N: a copy may verify up to N tokens. The length comes from a ladder,
// priced by the verify cost and a per-token copy survival from hits and misses; a length past the base offer
// needs a strong match and `streak_min` fully accepted copies in a row (Super Roc's copy_width, MIT)
struct common_spec_copy_width {
    int32_t max_len    = 0; // 0 = off
    int32_t strong     = 16;
    int32_t streak_min = 3;

    float   hits   = 0.0f;
    float   misses = 0.0f;
    int32_t streak = 0;

    static int32_t env_max();

    float survival() const { return (hits + 1.0f) / (hits + misses + 2.0f); }

    // the copy length to verify: base is the length the copy drafter would offer, avail what the source holds
    int32_t pick(int32_t base, int32_t avail, int32_t match_len, const common_spec_cost & cost, int32_t n_ctx) const;

    void observe(int32_t n_draft, int32_t n_accepted);
};

// [spec-copy-agree] LLAMA_SPEC_COPY_AGREE=N: a context copy with a match of at least N tokens (3-4 is the useful
// range) is taken only when its first token equals the drafter's first; returns 0 when off
int32_t common_spec_copy_agree_min();

// whether a copy candidate replaces the drafter's draft: the first tokens agree and the copy is longer
bool common_spec_copy_agrees(const int32_t * copy, int32_t n_copy, const int32_t * draft, int32_t n_draft, int32_t len_min);

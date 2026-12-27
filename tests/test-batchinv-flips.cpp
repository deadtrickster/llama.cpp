// Discrete-choice flips of a DeepSeek V4.1 model under different ubatch cuts, teacher-forced.
//
// One sequence of P prompt tokens plus G continuation tokens is evaluated twice per trial: the reference cuts the
// prompt into ubatches of --ub and feeds the continuation one token per call (decode); a trial cuts both at random
// sizes in [1, --ub] (prefill chunks, verify batches). The token stream is the same, so every difference is
// numerical. Per layer and position it compares the routed expert set (ffn_moe_topk) and the indexer's top-k set
// (idx_top_k), and at every continuation position the logits: argmax and max |difference|.
//
// The batch-invariance env (GGML_BATCH_INVARIANT, GGML_BATCH_INVARIANT_SELECTORS) is read from the process
// environment, so one run is one arm. CPU only (the callback reads host memory).
//
//   test-batchinv-flips -m deepseek41-moe.gguf [-p 3000] [-g 128] [-r 8] [--ub 512] [--seed 1] [-t 8]
//                       [--top-k 16] [--cand-blocks 4] [--min-pos 256]

#include "common.h"
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

// selections[name][pos] = sorted ids of one row
using sel_map = std::map<std::string, std::map<int, std::vector<int32_t>>>;

struct capture {
    int     pos0 = 0;
    int     n    = 0; // tokens of the current ubatch
    sel_map sel;
};

// the named node itself, not the views and reshapes that inherit its name with a suffix
bool is_sel_name(const char * name) {
    return (strncmp(name, "ffn_moe_topk-", 13) == 0 || strncmp(name, "idx_top_k-", 10) == 0) && strchr(name, ' ') == nullptr;
}

bool cb_eval(struct ggml_tensor * t, bool ask, void * ud) {
    if (!is_sel_name(t->name)) {
        return ask ? false : true;
    }
    if (ask) {
        return true;
    }
    auto * cap = (capture *) ud;
    // layers after the output pruning see only the output rows: their rows are not positions
    if (t->ne[1] != cap->n) {
        return true;
    }
    GGML_ASSERT(t->type == GGML_TYPE_I32);
    GGML_ASSERT(t->buffer && ggml_backend_buffer_is_host(t->buffer));
    // [k, rows, 1, streams]: one sequence, so one stream and the rows are positions in order
    if (t->ne[2] != 1 || t->ne[3] != 1) {
        fprintf(stderr, "%s: unexpected shape [%lld, %lld, %lld, %lld]\n", t->name, (long long) t->ne[0], (long long) t->ne[1],
                (long long) t->ne[2], (long long) t->ne[3]);
        exit(1);
    }
    const char * base = (const char *) t->data;
    for (int64_t r = 0; r < t->ne[1]; ++r) {
        std::vector<int32_t> ids(t->ne[0]);
        for (int64_t i = 0; i < t->ne[0]; ++i) {
            ids[i] = *(const int32_t *) (base + i*t->nb[0] + r*t->nb[1]);
        }
        std::sort(ids.begin(), ids.end());
        cap->sel[t->name][cap->pos0 + (int) r] = std::move(ids);
    }
    return true;
}

struct run_result {
    sel_map                         sel;
    std::vector<std::vector<float>> logits; // one row per continuation position
};

// evaluates tokens with the given cut sizes; logits are kept for positions >= n_prompt - 1
run_result run(llama_context * lctx, const std::vector<llama_token> & tokens, const std::vector<int> & cuts,
               int n_prompt, int n_vocab, capture & cap) {
    llama_memory_clear(llama_get_memory(lctx), true);
    cap.sel.clear();
    run_result res;
    common_batch batch(lctx);
    int pos = 0;
    for (int n : cuts) {
        batch.clear();
        for (int i = 0; i < n; ++i) {
            batch.add(tokens[pos + i], pos + i, 0, pos + i >= n_prompt - 1);
        }
        cap.pos0 = pos;
        cap.n    = n;
        if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            fprintf(stderr, "llama_process failed at pos %d n %d\n", pos, n);
            exit(1);
        }
        for (int i = 0; i < n; ++i) {
            if (pos + i >= n_prompt - 1) {
                const float * l = llama_get_logits_ith(lctx, i);
                res.logits.emplace_back(l, l + n_vocab);
            }
        }
        pos += n;
    }
    GGML_ASSERT(pos == (int) tokens.size());
    res.sel = std::move(cap.sel);
    return res;
}

int argmax(const std::vector<float> & v) {
    return (int) (std::max_element(v.begin(), v.end()) - v.begin());
}

} // namespace

int main(int argc, char ** argv) {
    std::string model_path;
    int n_prompt = 3000, n_gen = 128, trials = 8, ub = 512, threads = 8, top_k = 16, cand_blocks = 4, min_pos = 256;
    uint32_t seed = 1;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const auto next = [&]() { return i + 1 < argc ? argv[++i] : (fprintf(stderr, "missing value for %s\n", a.c_str()), exit(2), nullptr); };
        if (a == "-m") { model_path = next(); }
        else if (a == "-p") { n_prompt = atoi(next()); }
        else if (a == "-g") { n_gen = atoi(next()); }
        else if (a == "-r") { trials = atoi(next()); }
        else if (a == "--ub") { ub = atoi(next()); }
        else if (a == "-t") { threads = atoi(next()); }
        else if (a == "--seed") { seed = (uint32_t) atoi(next()); }
        else if (a == "--top-k") { top_k = atoi(next()); }
        else if (a == "--cand-blocks") { cand_blocks = atoi(next()); }
        else if (a == "--min-pos") { min_pos = atoi(next()); }
        else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (model_path.empty()) {
        fprintf(stderr, "usage: %s -m model.gguf [-p N] [-g N] [-r N] [--ub N] [--seed N] [-t N]\n", argv[0]);
        return 2;
    }

    llama_backend_init();
    std::vector<llama_model_kv_override> kvo(4);
    const auto set_i = [](llama_model_kv_override & o, const char * k, int64_t v) {
        o.tag = LLAMA_KV_OVERRIDE_TYPE_INT;
        snprintf(o.key, sizeof(o.key), "%s", k);
        o.val_i64 = v;
    };
    set_i(kvo[0], "deepseek41.context_length", 65536);
    set_i(kvo[1], "deepseek41.attention.indexer.top_k", top_k);
    set_i(kvo[2], "deepseek41.attention.indexer.candidate_top_k_blocks", cand_blocks);
    kvo[3].key[0] = 0;

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.kv_overrides = kvo.data();
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) {
        fprintf(stderr, "failed to load %s\n", model_path.c_str());
        return 1;
    }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    capture cap;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = GGML_PAD(n_prompt + n_gen + 16, 256);
    cp.n_batch         = ub;
    cp.n_ubatch        = ub;
    cp.n_seq_max       = 1;
    cp.n_threads       = threads;
    cp.n_threads_batch = threads;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.cb_eval           = cb_eval;
    cp.cb_eval_user_data = &cap;
    llama_context * lctx = llama_init_from_model(model, cp);
    if (!lctx) {
        fprintf(stderr, "failed to create the context\n");
        return 1;
    }

    // the continuation is the reference's own greedy output, so the trial is teacher-forced on a natural stream
    std::mt19937 rng(seed);
    std::vector<llama_token> tokens(n_prompt);
    for (auto & t : tokens) {
        t = (llama_token) (rng() % n_vocab);
    }
    {
        llama_memory_clear(llama_get_memory(lctx), true);
        common_batch batch(lctx);
        int pos = 0;
        while (pos < n_prompt) {
            const int n = std::min(ub, n_prompt - pos);
            batch.clear();
            for (int i = 0; i < n; ++i) {
                batch.add(tokens[pos + i], pos + i, 0, pos + i == n_prompt - 1);
            }
            cap.pos0 = pos;
            cap.n    = n;
            GGML_ASSERT(llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
            pos += n;
        }
        for (int g = 0; g < n_gen; ++g) {
            const float * l = llama_get_logits_ith(lctx, -1);
            const llama_token t = (llama_token) (std::max_element(l, l + n_vocab) - l);
            tokens.push_back(t);
            if (g + 1 == n_gen) {
                break;
            }
            batch.clear();
            batch.add(t, n_prompt + g, 0, true);
            cap.pos0 = n_prompt + g;
            cap.n    = 1;
            GGML_ASSERT(llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
        }
    }
    const int n_total = (int) tokens.size() - 1; // the last generated token is never fed

    std::vector<int> ref_cuts;
    for (int pos = 0; pos < n_prompt; pos += std::min(ub, n_prompt - pos)) {
        ref_cuts.push_back(std::min(ub, n_prompt - pos));
    }
    for (int pos = n_prompt; pos < n_total; ++pos) {
        ref_cuts.push_back(1);
    }
    std::vector<llama_token> feed(tokens.begin(), tokens.begin() + n_total);
    const run_result ref = run(lctx, feed, ref_cuts, n_prompt, n_vocab, cap);
    const run_result aa  = run(lctx, feed, ref_cuts, n_prompt, n_vocab, cap);

    const auto compare = [&](const run_result & x, const char * label) {
        long router_n = 0, router_flip = 0, idx_n = 0, idx_flip = 0;
        for (const auto & [name, rows] : ref.sel) {
            const bool router = strncmp(name.c_str(), "ffn_moe_topk-", 13) == 0;
            const auto it = x.sel.find(name);
            for (const auto & [pos, ids] : rows) {
                if (pos < min_pos) {
                    continue;
                }
                if (it == x.sel.end()) {
                    continue;
                }
                const auto jt = it->second.find(pos);
                if (jt == it->second.end()) {
                    continue; // a pruned layer in one of the two runs
                }
                const bool flip = jt->second != ids;
                (router ? router_n : idx_n)++;
                (router ? router_flip : idx_flip) += flip;
            }
        }
        int argmax_flip = 0, exact = 0, first_inexact = -1;
        double maxdiff = 0.0;
        for (size_t p = 0; p < ref.logits.size(); ++p) {
            const auto & a = ref.logits[p];
            const auto & b = x.logits[p];
            argmax_flip += argmax(a) != argmax(b);
            const bool eq = memcmp(a.data(), b.data(), a.size()*sizeof(float)) == 0;
            exact += eq;
            if (!eq && first_inexact < 0) {
                first_inexact = n_prompt - 1 + (int) p;
            }
            for (size_t v = 0; v < a.size(); ++v) {
                maxdiff = std::max(maxdiff, (double) std::fabs(a[v] - b[v]));
            }
        }
        printf("%-8s router flips %5ld/%-6ld indexer flips %5ld/%-6ld | logits rows %4zu exact %4d argmax flips %3d max|dlogit| %.3g first inexact pos %d\n",
               label, router_flip, router_n, idx_flip, idx_n, ref.logits.size(), exact, argmax_flip, maxdiff, first_inexact);
        return std::make_pair(router_flip + idx_flip, argmax_flip);
    };

    const char * e1 = getenv("GGML_BATCH_INVARIANT");
    const char * e2 = getenv("GGML_BATCH_INVARIANT_SELECTORS");
    printf("prompt %d, continuation %d, ub %d, trials %d, GGML_BATCH_INVARIANT=%s GGML_BATCH_INVARIANT_SELECTORS=%s\n",
           n_prompt, n_total - n_prompt + 1, ub, trials, e1 ? e1 : "-", e2 ? e2 : "-");
    compare(aa, "A/A");
    long sel_flips = 0, tok_flips = 0;
    for (int r = 0; r < trials; ++r) {
        std::vector<int> cuts;
        if (const char * fixed = getenv("FLIPS_TRIAL_CUTS")) {
            // comma-separated sizes, the rest one token per call
            int pos = 0;
            for (const char * c = fixed; *c; ) {
                const int n = atoi(c);
                cuts.push_back(n);
                pos += n;
                c = strchr(c, ',');
                if (!c) {
                    break;
                }
                ++c;
            }
            for (; pos < n_total; ++pos) {
                cuts.push_back(1);
            }
        }
        for (int pos = std::accumulate(cuts.begin(), cuts.end(), 0); pos < n_total;) {
            const int n = std::min<int>(1 + (int) (rng() % ub), n_total - pos);
            cuts.push_back(n);
            pos += n;
        }
        if (getenv("FLIPS_CUTS")) {
            printf("cuts %d:", r);
            for (int pos = 0, i = 0; i < (int) cuts.size(); pos += cuts[i++]) {
                printf(" %d+%d", pos, cuts[i]);
            }
            printf("\n");
        }
        const run_result x = run(lctx, feed, cuts, n_prompt, n_vocab, cap);
        char label[32];
        snprintf(label, sizeof(label), "trial %d", r);
        const auto [s, t] = compare(x, label);
        sel_flips += s;
        tok_flips += t;
    }
    printf("total: selection flips %ld, argmax flips %ld over %d trials\n", sel_flips, tok_flips, trials);

    llama_free(lctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}

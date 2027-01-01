// depth-kl: teacher-forced log-probs of the last DKL_SCORE positions of a DKL_DEPTH-token corpus prompt.
// The prefix is decoded in n_batch pieces with one output each; the scored tail is decoded with every row an
// output, so the scored rows run the prefill path at depth. DKL_SAVE writes the log-probs (f32 [score, n_vocab]);
// DKL_REF compares against such a file: KL(ref || this), top-1 agreement, next-token log-prob deltas.
// Env: DKL_TEXT (corpus), DKL_OFFSET (chars), DKL_DEPTHS (comma list), DKL_SCORE, DKL_SAVE / DKL_REF (prefix,
// ".<depth>" appended). Other arguments are the usual common ones (model, layout, -c, -b, -ub).
// DKL_LAYER_DUMP=<prefix>: also dump every l_out-N residual and result_output of the last ubatch of each depth
// to <prefix>.<depth>.<name>.bin (the eval callback cuts the graph at each of them, so keep the depth small).

#include "arg.h"
#include "common.h"
#include "ggml-backend.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#pragma GCC diagnostic ignored "-Wdeprecated-declarations"

static std::string env_s(const char * k, const char * d) {
    const char * v = getenv(k);
    return v ? v : d;
}

static std::string g_dump_prefix;
static int g_dump_depth = 0;
static int g_dump_n = 0;

static bool layer_dump_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    (void) user_data;
    const char * name = t->name;
    if (!name || !(strncmp(name, "ffn_out-", 8) == 0 || strncmp(name, "hc_combine-", 11) == 0 ||
                   strcmp(name, "result_norm") == 0 || strcmp(name, "result_output") == 0)) {
        return false;
    }
    if (ask) {
        return true;
    }
    std::vector<char> buf(ggml_nbytes(t));
    ggml_backend_tensor_get(t, buf.data(), 0, buf.size());
    char fn[1024];
    snprintf(fn, sizeof fn, "%s.%d.%s.bin", g_dump_prefix.c_str(), g_dump_depth, name);
    FILE * o = fopen(fn, "wb");
    if (!o || fwrite(buf.data(), 1, buf.size(), o) != buf.size()) {
        fprintf(stderr, "layer-dump: write %s failed\n", fn);
        if (o) fclose(o);
        return true;
    }
    fclose(o);
    if (g_dump_n++ < 200) {
        fprintf(stderr, "layer-dump: %s %lldx%lldx%lldx%lld %s %zu bytes\n", name,
                (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3],
                ggml_type_name(t->type), buf.size());
    }
    return true;
}

static void log_softmax(const float * x, int n, std::vector<float> & out) {
    double mx = x[0];
    for (int i = 1; i < n; i++) mx = std::max(mx, (double) x[i]);
    double s = 0;
    for (int i = 0; i < n; i++) s += std::exp((double) x[i] - mx);
    const double lse = mx + std::log(s);
    out.resize(n);
    for (int i = 0; i < n; i++) out[i] = (float) ((double) x[i] - lse);
}

static bool decode_range(llama_context * ctx, const std::vector<llama_token> & toks, int p0, int p1, int n_batch,
                         bool all_out, std::vector<float> & logits, int n_vocab) {
    llama_batch b = llama_batch_init(n_batch, 0, 1);
    for (int s = p0; s < p1; s += n_batch) {
        const int e = std::min(p1, s + n_batch);
        b.n_tokens = 0;
        for (int i = s; i < e; i++) {
            const int j = b.n_tokens++;
            b.token[j] = toks[i];
            b.pos[j] = i;
            b.n_seq_id[j] = 1;
            b.seq_id[j][0] = 0;
            b.logits[j] = all_out || i == e - 1;
        }
        if (llama_decode(ctx, b) != 0) {
            fprintf(stderr, "decode failed at %d\n", s);
            llama_batch_free(b);
            return false;
        }
        if (all_out) {
            for (int j = 0; j < b.n_tokens; j++) {
                const float * l = llama_get_logits_ith(ctx, j);
                logits.insert(logits.end(), l, l + n_vocab);
            }
        }
    }
    llama_batch_free(b);
    return true;
}

int main(int argc, char ** argv) {
    common_params params;
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_PERPLEXITY)) {
        return 1;
    }
    common_init();
    llama_backend_init();
    llama_numa_init(params.numa);
    g_dump_prefix = env_s("DKL_LAYER_DUMP", "");
    if (!g_dump_prefix.empty()) {
        params.cb_eval = layer_dump_cb;
        params.cb_eval_user_data = nullptr;
    }
    auto init = common_init_from_params(params);
    llama_model * model = init->model();
    llama_context * ctx = init->context();
    if (!model || !ctx) {
        fprintf(stderr, "load failed\n");
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const int n_batch = params.n_batch;

    std::ifstream f(env_s("DKL_TEXT", "/build/tmp/window-1224/client/corpus.txt"));
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string all = ss.str();
    const size_t off = std::stoull(env_s("DKL_OFFSET", "1000000"));
    const int n_score = std::stoi(env_s("DKL_SCORE", "2048"));
    const std::string save = env_s("DKL_SAVE", ""), ref = env_s("DKL_REF", "");

    std::vector<int> depths;
    {
        std::stringstream ds(env_s("DKL_DEPTHS", "32768"));
        std::string t;
        while (std::getline(ds, t, ',')) depths.push_back(std::stoi(t));
    }
    const int d_max = *std::max_element(depths.begin(), depths.end());
    std::vector<llama_token> toks = common_tokenize(ctx, all.substr(off, (size_t) d_max * 6), true, false);
    if ((int) toks.size() < d_max) {
        fprintf(stderr, "corpus slice too short: %zu tokens\n", toks.size());
        return 1;
    }

    for (int depth : depths) {
        g_dump_depth = depth;
        llama_memory_clear(llama_get_memory(ctx), true);
        std::vector<float> logits;
        logits.reserve((size_t) n_score * n_vocab);
        const int p_tail = depth - n_score;
        if (!decode_range(ctx, toks, 0, p_tail, n_batch, false, logits, n_vocab) ||
            !decode_range(ctx, toks, p_tail, depth, n_batch, true, logits, n_vocab)) {
            return 1;
        }
        std::vector<float> lp((size_t) n_score * n_vocab), row;
        double nll = 0;
        for (int r = 0; r < n_score; r++) {
            log_softmax(&logits[(size_t) r * n_vocab], n_vocab, row);
            std::copy(row.begin(), row.end(), lp.begin() + (size_t) r * n_vocab);
            if (p_tail + r + 1 < (int) toks.size()) nll -= row[toks[p_tail + r + 1]];
        }
        printf("depth %d scored %d nll %.6f ppl %.4f\n", depth, n_score, nll / n_score, std::exp(nll / n_score));
        if (!save.empty()) {
            const std::string fn = save + "." + std::to_string(depth);
            FILE * o = fopen(fn.c_str(), "wb");
            if (!o || fwrite(lp.data(), sizeof(float), lp.size(), o) != lp.size()) {
                fprintf(stderr, "write %s failed\n", fn.c_str());
                return 1;
            }
            fclose(o);
        }
        if (!ref.empty()) {
            const std::string fn = ref + "." + std::to_string(depth);
            std::vector<float> rp(lp.size());
            FILE * in = fopen(fn.c_str(), "rb");
            if (!in || fread(rp.data(), sizeof(float), rp.size(), in) != rp.size()) {
                fprintf(stderr, "read %s failed\n", fn.c_str());
                return 1;
            }
            fclose(in);
            std::vector<double> kls;
            int top1 = 0;
            double max_dnext = 0, max_dall = 0;
            size_t n_diff = 0;
            for (int r = 0; r < n_score; r++) {
                const float * a = &rp[(size_t) r * n_vocab];
                const float * b = &lp[(size_t) r * n_vocab];
                double kl = 0;
                int ia = 0, ib = 0;
                for (int i = 0; i < n_vocab; i++) {
                    kl += std::exp((double) a[i]) * ((double) a[i] - (double) b[i]);
                    if (a[i] > a[ia]) ia = i;
                    if (b[i] > b[ib]) ib = i;
                    if (a[i] != b[i]) n_diff++;
                    if (a[i] > -20.0f) max_dall = std::max(max_dall, (double) std::fabs(a[i] - b[i]));
                }
                kls.push_back(kl);
                top1 += ia == ib;
                if (p_tail + r + 1 < (int) toks.size()) {
                    const int t = toks[p_tail + r + 1];
                    max_dnext = std::max(max_dnext, (double) std::fabs(a[t] - b[t]));
                }
            }
            std::vector<double> sorted = kls;
            std::sort(sorted.begin(), sorted.end());
            double mean = 0;
            for (double k : kls) mean += k;
            mean /= kls.size();
            printf("depth %d vs ref: KL mean %.3e p99 %.3e max %.3e, top1 %d/%d, max |dlogp next| %.4f, "
                   "max |dlogp| (p>2e-9) %.4f, differing values %zu of %zu\n",
                   depth, mean, sorted[(size_t) (0.99 * (sorted.size() - 1))], sorted.back(), top1, n_score, max_dnext,
                   max_dall, n_diff, lp.size());
        }
        fflush(stdout);
    }
    return 0;
}

// llama_draft_vocab_scatter: every draft row gets its subset logits at the subset's token ids and -1e30 elsewhere,
// and a batch of rows equals the same rows scattered one at a time

#include "ggml.h"
#include "ggml-cpu.h"

#include "../src/llama-lm-head.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static std::vector<float> scatter(const std::vector<float> & sub, const std::vector<int32_t> & ids, int64_t n_vocab, int64_t n) {
    const int64_t n_sub = (int64_t) ids.size();
    ggml_init_params ip = { 64u * 1024 * 1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * t_sub = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_sub, n);
    ggml_tensor * t_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_sub);
    ggml_tensor * t_neg = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_vocab);
    memcpy(t_sub->data, sub.data(), sub.size() * sizeof(float));
    memcpy(t_ids->data, ids.data(), ids.size() * sizeof(int32_t));
    for (int64_t i = 0; i < n_vocab; ++i) {
        ((float *) t_neg->data)[i] = -1e30f;
    }
    ggml_tensor * out = llama_draft_vocab_scatter(ctx, t_sub, t_ids, t_neg);
    GGML_ASSERT(out->ne[0] == n_vocab && out->ne[1] == n && ggml_is_contiguous(out));
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_graph_compute_with_ctx(ctx, gf, 2);
    std::vector<float> res((const float *) out->data, (const float *) out->data + n_vocab * n);
    ggml_free(ctx);
    return res;
}

int main() {
    std::mt19937 rng(1234);
    const int64_t n_vocab = 1000;
    int failures = 0;
    for (int64_t n_sub : { 1, 37, 400, 1000 }) {
        std::vector<int32_t> perm(n_vocab);
        for (int64_t i = 0; i < n_vocab; ++i) {
            perm[i] = (int32_t) i;
        }
        std::shuffle(perm.begin(), perm.end(), rng);
        std::vector<int32_t> ids(perm.begin(), perm.begin() + n_sub);
        for (int64_t n : { 1, 2, 3, 4, 8, 13 }) {
            std::vector<float> sub(n_sub * n);
            std::normal_distribution<float> nd(0.0f, 3.0f);
            for (auto & v : sub) {
                v = nd(rng);
            }
            const std::vector<float> got = scatter(sub, ids, n_vocab, n);
            std::vector<float> want((size_t) (n_vocab * n), -1e30f);
            for (int64_t r = 0; r < n; ++r) {
                for (int64_t j = 0; j < n_sub; ++j) {
                    want[r * n_vocab + ids[j]] = sub[r * n_sub + j];
                }
            }
            if (memcmp(got.data(), want.data(), want.size() * sizeof(float)) != 0) {
                fprintf(stderr, "FAIL n_sub=%lld n=%lld: scatter differs from the reference\n", (long long) n_sub, (long long) n);
                failures++;
                continue;
            }
            for (int64_t r = 0; r < n && n > 1; ++r) {
                const std::vector<float> row(sub.begin() + r * n_sub, sub.begin() + (r + 1) * n_sub);
                const std::vector<float> one = scatter(row, ids, n_vocab, 1);
                if (memcmp(one.data(), got.data() + r * n_vocab, n_vocab * sizeof(float)) != 0) {
                    fprintf(stderr, "FAIL n_sub=%lld n=%lld row %lld: batch differs from one row\n", (long long) n_sub, (long long) n, (long long) r);
                    failures++;
                }
            }
        }
    }
    printf("%s\n", failures == 0 ? "OK" : "FAILED");
    return failures == 0 ? 0 : 1;
}

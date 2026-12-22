// loads a model the way llama-server does with --load-mode none and prints a hash of every tensor and of the logits
// of a short prompt; run it with LLAMA_LOAD_PARALLEL unset and set, and diff the output
//
// usage: test-par-load <model.gguf> [repack] [gpu] [lazy]
//   repack: extra buffer types on, so repacked tensors take the one-set_tensor path; only the logits are comparable
//   gpu: all layers offloaded (-ngl all); lazy: --lazy-mode on

#include "llama.h"
#include "../src/llama-model.h"

#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

static uint64_t hash64(const uint8_t * p, size_t n) {
    uint64_t h = 0x9e3779b97f4a7c15ull ^ n;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t v;
        memcpy(&v, p + i, 8);
        h = (h ^ v) * 0xff51afd7ed558ccdull;
        h ^= h >> 32;
    }
    for (; i < n; ++i) {
        h = (h ^ p[i]) * 0x100000001b3ull;
    }
    return h;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <model.gguf> [repack] [gpu] [lazy]\n", argv[0]);
        return 1;
    }
    bool repack = false, gpu = false, lazy = false;
    for (int i = 2; i < argc; ++i) {
        repack |= strcmp(argv[i], "repack") == 0;
        gpu    |= strcmp(argv[i], "gpu") == 0;
        lazy   |= strcmp(argv[i], "lazy") == 0;
    }

    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers    = gpu ? -1 : 0;
    mp.lazy_mode       = lazy ? LLAMA_LAZY_MODE_ON : LLAMA_LAZY_MODE_OFF;
    mp.load_mode       = LLAMA_LOAD_MODE_NONE;
    mp.use_extra_bufts = repack;

    const auto t0 = std::chrono::steady_clock::now();
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!model) {
        fprintf(stderr, "load failed\n");
        return 1;
    }
    fprintf(stderr, "load %.2f s\n", load_s);

    if (!repack) {
        const auto & tbn = model->tensors_by_name;
        std::vector<uint64_t> h(tbn.size());
        const int nt = (int) std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
        std::vector<std::thread> th;
        for (int k = 0; k < nt; ++k) {
            th.emplace_back([&, k] {
                for (size_t i = k; i < tbn.size(); i += nt) {
                    ggml_tensor * t = tbn[i].second;
                    const size_t n = ggml_nbytes(t);
                    // device tensors are read back on the main thread below
                    if (t->buffer && t->data && ggml_backend_buffer_is_host(t->buffer)) {
                        h[i] = hash64((const uint8_t *) t->data, n);
                    }
                }
            });
        }
        for (auto & t : th) {
            t.join();
        }
        std::vector<uint8_t> buf;
        for (size_t i = 0; i < tbn.size(); ++i) {
            ggml_tensor * t = tbn[i].second;
            if (t->buffer && t->data && !ggml_backend_buffer_is_host(t->buffer)) {
                buf.resize(ggml_nbytes(t));
                ggml_backend_tensor_get(t, buf.data(), 0, buf.size());
                h[i] = hash64(buf.data(), buf.size());
            }
        }
        for (size_t i = 0; i < tbn.size(); ++i) {
            printf("T %s %016" PRIx64 "\n", tbn[i].first.c_str(), h[i]);
        }
    }

    auto cp = llama_context_default_params();
    cp.n_ctx     = 256;
    cp.n_batch   = 64;
    cp.n_threads = cp.n_threads_batch = 8;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (ctx) {
        const llama_vocab * vocab = llama_model_get_vocab(model);
        const std::string text = "The quick brown fox jumps over the lazy dog because";
        std::vector<llama_token> toks(64);
        const int n = llama_tokenize(vocab, text.c_str(), (int) text.size(), toks.data(), (int) toks.size(), true, false);
        toks.resize(std::max(n, 0));
        if (!toks.empty() && llama_decode(ctx, llama_batch_get_one(toks.data(), (int) toks.size())) == 0) {
            const float * lg = llama_get_logits_ith(ctx, -1);
            if (lg) {
                printf("L %016" PRIx64 "\n", hash64((const uint8_t *) lg, sizeof(float)*llama_vocab_n_tokens(vocab)));
            }
        }
        llama_free(ctx);
    }

    llama_model_free(model);
    llama_backend_free();
    return 0;
}

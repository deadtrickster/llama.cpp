// the speculative verify step saves the sampler and may restore it. It used to clone the sampler every round; it now
// copies the state into a kept snapshot (llama_sampler_copy, copy_state). This checks that the copy leaves exactly the
// state a clone leaves, for the server's default chain and for strict and lazy grammars, and that the copy of the
// chain does not allocate.
// usage: test-sampler-snapshot <vocab gguf>

#if defined(NDEBUG)
#    undef NDEBUG
#endif

#include "llama.h"
#include "reasoning-budget.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <string>
#include <vector>

static long g_n_alloc  = 0;
static bool g_counting = false;

static void * counted_alloc(size_t n) {
    if (g_counting) {
        ++g_n_alloc;
    }
    void * p = std::malloc(n ? n : 1);
    if (!p) {
        throw std::bad_alloc();
    }
    return p;
}

void * operator new(size_t n) { return counted_alloc(n); }
void * operator new[](size_t n) { return counted_alloc(n); }
void * operator new(size_t n, const std::nothrow_t &) noexcept { try { return counted_alloc(n); } catch (...) { return nullptr; } }
void * operator new[](size_t n, const std::nothrow_t &) noexcept { try { return counted_alloc(n); } catch (...) { return nullptr; } }
void operator delete(void * p) noexcept { std::free(p); }
void operator delete[](void * p) noexcept { std::free(p); }
void operator delete(void * p, size_t) noexcept { std::free(p); }
void operator delete[](void * p, size_t) noexcept { std::free(p); }

static const char * k_grammar_strict = R"(root ::= item+
item ::= "{\"name\": \"" [a-z_]{1,12} "\", \"n\": " [0-9]{1,4} "}\n")";

static const char * k_grammar_lazy = R"(root ::= "<tool_call>" ws "{" ws "\"name\"" ws ":" ws "\"" [a-z_]+ "\"" ws "}" ws "</tool_call>" ws root?
ws ::= [ \n]*)";

struct samplers {
    llama_sampler * grmr  = nullptr;
    llama_sampler * chain = nullptr;
};

// the server's chain (common_sampler_init): with the default params (penalties, dry, top-n-sigma, typical and xtc
// off, so those are empty samplers), or with every sampler on
static samplers make(const llama_vocab * vocab, int grammar_kind, bool all_on) {
    samplers s;
    if (grammar_kind == 1) {
        s.grmr = llama_sampler_init_grammar(vocab, k_grammar_strict, "root");
    } else if (grammar_kind == 2) {
        const char * patterns[] = { "[\\s\\S]*?(<tool_call>[\\s\\S]*)" };
        s.grmr = llama_sampler_init_grammar_lazy_patterns(vocab, k_grammar_lazy, "root", patterns, 1, nullptr, 0);
    }
    assert(grammar_kind == 0 || s.grmr != nullptr);

    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    const char * breakers[] = { "\n", ":", "\"", "*" };

    s.chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(s.chain, all_on ? llama_sampler_init_penalties(n_vocab, 64, 1.1f, 0.1f, 0.1f)
                                            : llama_sampler_init_penalties(n_vocab, 64, 1.0f, 0.0f, 0.0f));
    llama_sampler_chain_add(s.chain, llama_sampler_init_dry(vocab, all_on ? 0.8f : 0.0f, 1.75f, 2, 64, breakers, 4));
    llama_sampler_chain_add(s.chain, llama_sampler_init_top_n_sigma(all_on ? 2.0f : -1.0f));
    llama_sampler_chain_add(s.chain, llama_sampler_init_top_k(40));
    llama_sampler_chain_add(s.chain, llama_sampler_init_typical(all_on ? 0.9f : 1.0f, 1));
    llama_sampler_chain_add(s.chain, llama_sampler_init_top_p(0.95f, 1));
    llama_sampler_chain_add(s.chain, llama_sampler_init_min_p(0.05f, 1));
    llama_sampler_chain_add(s.chain, llama_sampler_init_xtc(all_on ? 0.5f : 0.0f, 0.1f, 1, 7));
    llama_sampler_chain_add(s.chain, llama_sampler_init_temp_ext(0.8f, 0.0f, 1.0f));
    llama_sampler_chain_add(s.chain, llama_sampler_init_dist(1234));
    return s;
}

static void destroy(samplers & s) {
    llama_sampler_free(s.grmr);
    llama_sampler_free(s.chain);
    s = {};
}

static uint32_t mix(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352d; x ^= x >> 15; x *= 0x846ca68b; x ^= x >> 16;
    return x;
}

// one sampled token from logits that depend only on the step number
static llama_token step(samplers & s, const llama_vocab * vocab, std::vector<llama_token_data> & cur, int it) {
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    cur.resize(n_vocab);
    for (llama_token id = 0; id < n_vocab; ++id) {
        const float logit = llama_vocab_is_eog(vocab, id) ? -INFINITY : (float) (mix(it * 2654435761u + id) % 10000) / 1000.0f;
        cur[id] = { id, logit, 0.0f };
    }
    llama_token_data_array arr = { cur.data(), cur.size(), -1, false };
    if (s.grmr) {
        llama_sampler_apply(s.grmr, &arr);
    }
    llama_sampler_apply(s.chain, &arr);
    assert(arr.selected >= 0);
    const llama_token tok = arr.data[arr.selected].id;
    if (s.grmr) {
        llama_sampler_accept(s.grmr, tok);
    }
    llama_sampler_accept(s.chain, tok);
    return tok;
}

static void accept_text(samplers & s, const llama_vocab * vocab, const std::string & text) {
    std::vector<llama_token> toks(text.size() + 8);
    const int n = llama_tokenize(vocab, text.c_str(), (int) text.size(), toks.data(), (int) toks.size(), false, true);
    assert(n > 0);
    for (int i = 0; i < n; ++i) {
        if (s.grmr) {
            llama_sampler_accept(s.grmr, toks[i]);
        }
        llama_sampler_accept(s.chain, toks[i]);
    }
}

// rounds of: a few tokens, save, a few tokens, restore on even rounds. use_copy = false is the reference: the save
// is a clone and a restore continues from that clone
static std::vector<llama_token> run(const llama_vocab * vocab, int grammar_kind, bool all_on, bool use_copy, long * n_alloc_chain_copy) {
    samplers s = make(vocab, grammar_kind, all_on);
    samplers snap;
    std::vector<llama_token_data> cur;
    std::vector<llama_token> out;
    int it = 0;

    if (grammar_kind == 2) {
        // text before the trigger goes to the lazy grammar's buffer, the rest is parsed once it fires
        out.push_back(step(s, vocab, cur, it++));
        accept_text(s, vocab, "Calling it now. <tool_call>\n{\"name\": \"rea");
    }

    long n_alloc = 0;
    for (int round = 0; round < 24; ++round) {
        for (int k = 0; k < 2; ++k) {
            out.push_back(step(s, vocab, cur, it++));
        }

        if (grammar_kind == 2 && round == 12) {
            // close the call so the grammar waits for the next one inside root?
            accept_text(s, vocab, "d\"}\n</tool_call>\n");
        }

        if (use_copy) {
            if (!snap.chain) {
                snap.grmr  = s.grmr ? llama_sampler_clone(s.grmr) : nullptr;
                snap.chain = llama_sampler_clone(s.chain);
            } else {
                if (s.grmr) {
                    llama_sampler_copy(s.grmr, snap.grmr);
                }
                const long n0 = g_n_alloc;
                g_counting = round >= 4;
                llama_sampler_copy(s.chain, snap.chain);
                g_counting = false;
                n_alloc += g_n_alloc - n0;
            }
        } else {
            destroy(snap);
            snap.grmr  = s.grmr ? llama_sampler_clone(s.grmr) : nullptr;
            snap.chain = llama_sampler_clone(s.chain);
        }

        for (int k = 0; k < 3; ++k) {
            out.push_back(step(s, vocab, cur, it++));
        }

        if (round % 2 == 0) {
            if (use_copy) {
                const long n0 = g_n_alloc;
                g_counting = round >= 4;
                llama_sampler_copy(snap.chain, s.chain);
                g_counting = false;
                n_alloc += g_n_alloc - n0;
                if (s.grmr) {
                    llama_sampler_copy(snap.grmr, s.grmr);
                }
            } else {
                destroy(s);
                s = snap;
                snap = {};
            }
            it -= 3; // the rejected tokens are drawn again from the same logits
        }
    }

    destroy(s);
    destroy(snap);
    if (n_alloc_chain_copy) {
        *n_alloc_chain_copy = n_alloc;
    }
    return out;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <vocab gguf>\n", argv[0]);
        return 1;
    }
    setvbuf(stdout, nullptr, _IONBF, 0);
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.vocab_only = true;
    llama_model * model = llama_model_load_from_file(argv[1], mparams);
    assert(model);
    const llama_vocab * vocab = llama_model_get_vocab(model);

    const char * names[] = { "no grammar", "strict grammar", "lazy grammar" };
    for (int kind = 0; kind < 6; ++kind) {
        const bool all_on = kind >= 3;
        long n_alloc = -1;
        const auto ref = run(vocab, kind % 3, all_on, false, nullptr);
        const auto got = run(vocab, kind % 3, all_on, true, &n_alloc);
        if (ref != got) {
            fprintf(stderr, "%s%s: copy and clone diverge\n", names[kind % 3], all_on ? ", all samplers" : "");
            for (size_t i = 0; i < ref.size() && i < got.size(); ++i) {
                if (ref[i] != got[i]) {
                    fprintf(stderr, "  first difference at token %zu: %d vs %d\n", i, ref[i], got[i]);
                    break;
                }
            }
            return 1;
        }
        printf("%-15s %-13s %zu tokens identical to the clone path, chain copy allocations after warm-up: %ld\n",
                names[kind % 3], all_on ? "all samplers" : "defaults", got.size(), n_alloc);
        // the penalties sampler counts tokens in a hash map, which a copy can grow
        assert(all_on || n_alloc == 0);
    }

    // the reasoning budget sampler copies by assignment
    {
        llama_sampler * a = common_reasoning_budget_init(vocab, { { 1, 2 } }, { { 3, 4 } }, { 5, 6, 7 }, 16);
        llama_sampler * b = llama_sampler_clone(a);
        for (llama_token t : { 9, 1, 2, 9, 9 }) {
            llama_sampler_accept(a, t);
        }
        llama_sampler_copy(a, b);
        assert(common_reasoning_budget_get_state(b) == common_reasoning_budget_get_state(a));
        g_n_alloc  = 0;
        g_counting = true;
        llama_sampler_copy(a, b);
        g_counting = false;
        printf("reasoning budget copy allocations: %ld\n", g_n_alloc);
        assert(g_n_alloc == 0);
        llama_sampler_free(a);
        llama_sampler_free(b);
    }

    llama_model_free(model);
    llama_backend_free();
    return 0;
}

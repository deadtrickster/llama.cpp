// A lazy grammar buffers the text it has seen while it waits for its trigger. The buffer and the per-token position
// list were unbounded: a reply that ran long before its tool call (or never made one) kept every token's text and a
// 24 B position for it until the request ended, and the speculative snapshot copied both every round.
// It is now the tail a pattern can still match in (trigger_buffer_max), which is exact: a match ending in the new
// piece starts inside the longest match a pattern can make.
// usage: test-grammar-trigger-bound <vocab gguf>

#if defined(NDEBUG)
#    undef NDEBUG
#endif

#include "llama.h"

#include "../src/llama-grammar.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

static const char * k_grammar =
    "root ::= call ws \"{\" ws \"\\\"name\\\"\" ws \":\" ws \"\\\"\" [a-z_]+ \"\\\"\" ws \"}\" ws \"</tool_call>\" ws\n"
    "call ::= \"<tool_call>\"\n"
    "ws ::= [ \\n]*";

// the same, with the whitespace the anchored pattern matches part of the grammar
static const char * k_grammar_small = "root ::= ws \"to\" ws\nws ::= [ \\n]*";

// the anchored start-of-text case: the text is exactly the trigger word
static const char * k_grammar_to = "root ::= \"to\" ws\nws ::= [ \\n]*";

static llama_grammar * make_lazy(const llama_vocab * vocab, const char * grammar_str, const std::vector<const char *> & patterns) {
    std::vector<const char *> pats = patterns;
    return llama_grammar_init_impl(vocab, grammar_str, "root", /*lazy*/ true,
                                   pats.data(), pats.size(), nullptr, 0);
}

static std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & text) {
    std::vector<llama_token> out(text.size() + 8);
    const int n = llama_tokenize(vocab, text.c_str(), (int) text.size(), out.data(), (int) out.size(), false, true);
    assert(n > 0);
    out.resize(n);
    return out;
}

// what the grammar allows next, over the whole vocabulary: 1 = allowed, 0 = masked
static std::vector<char> allowed_mask(const llama_grammar & g, const llama_vocab * vocab) {
    const int n_vocab = (int) llama_vocab_n_tokens(vocab);
    std::vector<llama_token_data> cur(n_vocab);
    for (int i = 0; i < n_vocab; ++i) {
        cur[i] = { i, 0.0f, 0.0f };
    }
    llama_token_data_array arr = { cur.data(), cur.size(), -1, false };
    llama_grammar_apply_impl(g, &arr);
    std::vector<char> m(n_vocab, 0);
    for (int i = 0; i < n_vocab; ++i) {
        m[i] = cur[i].logit != -INFINITY ? 1 : 0;
    }
    return m;
}

// a pattern nothing in the stream matches: the buffer must stay the size of its longest pattern, not of the reply
static void test_buffer_bounded(const llama_vocab * vocab) {
    const std::vector<const char *> patterns = { "<tool_call>" };
    llama_grammar * g = make_lazy(vocab, k_grammar, patterns);
    assert(g != nullptr);
    assert(g->trigger_buffer_max == 11); // the longest match "<tool_call>" can make

    const std::string sentence = "the quick brown fox jumps over the lazy dog and keeps on running far away ";
    const std::vector<llama_token> toks = tokenize(vocab, sentence);

    size_t bytes_max_seen = 0;
    size_t positions_max_seen = 0;

    // 200 copies of the sentence: a few thousand tokens of text with no trigger in it
    for (int rep = 0; rep < 200; ++rep) {
        for (const llama_token t : toks) {
            llama_grammar_accept_impl(*g, t);
        }
        assert(g->awaiting_trigger);
        bytes_max_seen = std::max(bytes_max_seen, g->trigger_buffer.size());
        positions_max_seen = std::max(positions_max_seen, g->trigger_buffer_positions.size());
    }

    printf("awaiting trigger over %d tokens: buffer %zu B (bound %zu), positions %zu\n",
            200 * (int) toks.size(), bytes_max_seen, g->trigger_buffer_max, positions_max_seen);

    // base: the buffer holds every accepted token's text (thousands of bytes) and a position per token
    assert(bytes_max_seen <= g->trigger_buffer_max);
    assert(positions_max_seen <= g->trigger_buffer_max);

    // the trigger still fires after the trimming, and the grammar ends in the state the matched text alone gives
    const std::vector<llama_token> trigger = tokenize(vocab, "<tool_call>");
    for (const llama_token t : trigger) {
        llama_grammar_accept_impl(*g, t);
    }
    assert(!g->awaiting_trigger);

    llama_grammar * ref = make_lazy(vocab, k_grammar, patterns);
    ref->awaiting_trigger = false;
    llama_grammar_accept_str(*ref, "<tool_call>");
    assert(allowed_mask(*g, vocab) == allowed_mask(*ref, vocab));

    // and the rest of the call is accepted only as the grammar spells it
    for (const llama_token t : tokenize(vocab, " {\"name\": \"foo\"} </tool_call>")) {
        llama_grammar_accept_impl(*g, t);
    }
    assert(!g->live.empty());
    llama_grammar_free_impl(g);
    llama_grammar_free_impl(ref);
}

// a ^...$ pattern is matched against the whole generated text: a trimmed buffer is not that text, and a ^ pattern
// must not match the tail it was trimmed to
static void test_anchored_does_not_match_a_trimmed_tail(const llama_vocab * vocab) {
    const std::vector<const char *> patterns = { "^\\s+to$" };
    llama_grammar * g = make_lazy(vocab, k_grammar_small, patterns);
    assert(g != nullptr);
    assert(g->trigger_buffer_max == LLAMA_GRAMMAR_TRIGGER_BUFFER_MAX); // unbounded repetition: the cap

    // a long text, then a tail that would match if the buffer had been cut to it
    const std::string text = "the quick brown fox jumps over the lazy dog and keeps on running far away ";
    std::string long_text;
    while (long_text.size() < 3 * LLAMA_GRAMMAR_TRIGGER_BUFFER_MAX) {
        long_text += text;
    }
    for (const llama_token t : tokenize(vocab, long_text)) {
        llama_grammar_accept_impl(*g, t);
    }
    assert(g->trigger_buffer_trimmed);
    for (const llama_token t : tokenize(vocab, " to")) {
        llama_grammar_accept_impl(*g, t);
    }
    assert(g->awaiting_trigger); // the whole text is not "\s+to": no trigger

    llama_grammar_free_impl(g);

    // the short case is the one it always was: the buffer still starts where the text does
    llama_grammar * s = make_lazy(vocab, k_grammar_small, patterns);
    assert(s != nullptr);
    for (const llama_token t : tokenize(vocab, " to")) {
        llama_grammar_accept_impl(*s, t);
    }
    assert(!s->awaiting_trigger);
    llama_grammar_free_impl(s);
}

// the same token stream through the fixed lazy grammar (a trimmed window) and through the same grammar with an
// unbounded trigger buffer (trigger_buffer_max = SIZE_MAX: what the base did) has to accept and reject identically:
// same awaiting_trigger and same allowed set for every token, anchored patterns included
static void check_differential(const llama_vocab * vocab, const char * grammar_str,
                               const std::vector<const char *> & patterns, const std::vector<std::string> & chunks) {
    llama_grammar * fixed = make_lazy(vocab, grammar_str, patterns);
    llama_grammar * base  = make_lazy(vocab, grammar_str, patterns);
    assert(fixed != nullptr && base != nullptr);
    base->trigger_buffer_max = (size_t) -1; // never trims

    for (const std::string & text : chunks) {
        for (const llama_token t : tokenize(vocab, text)) {
            llama_grammar_accept_impl(*fixed, t);
            llama_grammar_accept_impl(*base, t);
            assert(fixed->awaiting_trigger == base->awaiting_trigger);
            assert(allowed_mask(*fixed, vocab) == allowed_mask(*base, vocab));
        }
    }

    llama_grammar_free_impl(fixed);
    llama_grammar_free_impl(base);
}

static void test_trigger_window_matches_base(const llama_vocab * vocab) {
    const std::string chatter = "the quick brown fox jumps over the lazy dog and keeps on running far away ";

    // a bounded literal trigger: trimming must not move where it fires, nor what the grammar takes afterwards
    {
        const std::vector<const char *> patterns = { "<tool_call>" };
        check_differential(vocab, k_grammar, patterns,
                { chatter, chatter, "<tool_call>", " {\"name\": \"foo\"} </tool_call>" });
    }

    // an anchored full match with a bounded repetition, on a long text (does not match) and on the short one (does)
    {
        const std::vector<const char *> patterns = { "^\\s{1,4}to$" };
        check_differential(vocab, k_grammar_small, patterns, { chatter, chatter, " to" });
        check_differential(vocab, k_grammar_small, patterns, { " to" });
    }

    // an anchored start: a trimmed tail that starts with the trigger must not fire, a text that starts with it must
    {
        const std::vector<const char *> patterns = { "^to" };
        check_differential(vocab, k_grammar_to, patterns, { chatter, "to" });
        check_differential(vocab, k_grammar_to, patterns, { "to" });
    }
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

    test_buffer_bounded(vocab);
    test_anchored_does_not_match_a_trimmed_tail(vocab);
    test_trigger_window_matches_base(vocab);

    llama_model_free(model);
    llama_backend_free();
    printf("grammar trigger buffer bounded\n");
    return 0;
}

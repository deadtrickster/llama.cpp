// ngram-cache speculation keeps, per sequence, an unordered_map of every 1..4-gram its prompt ever had. Nothing
// evicted from it: a conversation of 100k tokens left ~400k n-grams (tens of MB) mapped for the life of the
// process, and every new conversation on the same seat added its own on top. It is now a bounded window of the
// conversation (4 MiB of n-grams) that starts empty at every begin().
// No model: the ngram-cache drafter reads token ids only.
//
// usage: test-speculative-ngram-bound

#if defined(NDEBUG)
#    undef NDEBUG
#endif

#include "speculative.h"
#include "common.h"

#include <cassert>
#include <cstdio>
#include <malloc.h>
#include <random>
#include <vector>

static size_t heap_live() {
#if defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 33))
    struct mallinfo2 mi = mallinfo2();
    return mi.uordblks + mi.hblkhd;
#else
    return 0;
#endif
}

static common_speculative * make_spec() {
    common_params_speculative params;
    params.types = { COMMON_SPECULATIVE_TYPE_NGRAM_CACHE };
    return common_speculative_init(params, /*n_seq*/ 1);
}

// one draft call over a conversation of `prompt`, the target having just sampled id_last
static void draft(common_speculative * spec, llama_tokens & prompt, llama_token id_last, llama_tokens & out) {
    out.clear();
    auto & dp = common_speculative_get_draft_params(spec, 0);
    dp.drafting = true;
    dp.n_max    = 8;
    dp.pos0     = (llama_pos) prompt.size();
    dp.id_last  = id_last;
    dp.prompt   = &prompt;
    dp.result   = &out;
    dp.result_q = nullptr;
    dp.result_p = nullptr;
    common_speculative_draft(spec);
}

// a 1000-token conversation chunk, random tokens: every token adds a distinct 1..4-gram
static void append_chunk(llama_tokens & prompt, std::mt19937 & rng, size_t n) {
    for (size_t k = 0; k < n; ++k) {
        prompt.push_back((llama_token) (rng() % 100000));
    }
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);

    common_speculative * spec = make_spec();
    assert(spec != nullptr);

    std::mt19937 rng(4242);
    const size_t chunk = 1000;
    llama_tokens prompt;
    llama_tokens out;

    // warm-up: the first rounds build the map's own nodes and buckets
    for (int i = 0; i < 4; ++i) {
        append_chunk(prompt, rng, chunk);
        draft(spec, prompt, (llama_token) (rng() % 100000), out);
    }

    const size_t heap0 = heap_live();

    // 200 rounds of 1000 new tokens: a 200k-token conversation, ~800k n-grams of it
    for (int i = 0; i < 200; ++i) {
        append_chunk(prompt, rng, chunk);
        draft(spec, prompt, (llama_token) (rng() % 100000), out);
    }

    const size_t heap1 = heap_live();
    const size_t grew = heap1 > heap0 ? heap1 - heap0 : 0;
    printf("ngram-cache context after %zu tokens: heap grew %.1f MiB\n", prompt.size(), (double) grew / 1024.0 / 1024.0);
    // base: ~120 MiB (a node per distinct n-gram of the whole conversation); bounded: the 4 MiB budget plus the
    // round that crossed it
    assert(grew < 24ull << 20);

    // a conversation that repeats itself is still drafted from, bound or not
    llama_tokens repeated;
    for (int i = 0; i < 5000; ++i) {
        repeated.push_back(i % 3 == 0 ? 11 : (i % 3 == 1 ? 22 : 33));
    }
    common_speculative_begin(spec, 0, repeated);
    draft(spec, repeated, 11, out);
    printf("draft from a repeated conversation: %zu tokens, first %d\n", out.size(), out.empty() ? -1 : out[0]);
    assert(!out.empty() && out[0] == 22);

    // begin() starts a new conversation: the previous one's n-grams are gone, not merged with the new prompt
    llama_tokens conv = { 700001, 700002, 700003, 700004, 700005, 700001, 700002, 700003, 700004, 700005 };
    common_speculative_begin(spec, 0, conv);
    draft(spec, conv, 700001, out);
    llama_tokens probe = { 700001, 700002, 700003, 700004 };
    draft(spec, probe, 700004, out);
    printf("draft inside the conversation: %zu tokens, first %d\n", out.size(), out.empty() ? -1 : out[0]);
    assert(!out.empty() && out[0] == 700005);

    common_speculative_begin(spec, 0, probe);   // a new conversation that never showed 700004
    llama_tokens fresh = { 800001, 800002 };
    draft(spec, fresh, 800002, out);
    draft(spec, probe, 700004, out);
    printf("draft after begin() on an unseen prefix: %zu tokens\n", out.size());
    assert(out.empty());

    common_speculative_free(spec);
    printf("ngram-cache context bounded\n");
    return 0;
}

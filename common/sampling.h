#pragma once

#include "llama.h"

#include "common.h"

#include <string>
#include <vector>

// common_sampler extends llama_sampler with additional functionality:
//
//  - grammar support
//  - custom sampler logic based on the parameters
//  - history of the last accepted tokens
//  - performance metrics
//
// This goal is to have a common implementation of the sampling logic shared across the examples.
// For example, depending on the temperature, the sampling chain can be very simple (greedy) or more
// complex (top-k, top-p, etc).
//
// Another example is related to the grammar. In general, the grammar constraints applied on the full
// vocabulary can be very taxing. To improve performance, the grammar can be applied only to the sampled
// token in order to verify if it fits the grammar. And only if the token doesn't fit the grammar, the
// grammar constraints are applied to the full vocabulary and the token is resampled.
//
// The common_sampler also maintains a container with the last accepted tokens. In the future, this can
// be moved into the core llama library.
//
// For convenience, the common_sampler also maintains a container with the current candidate tokens.
// This can be used to access the probabilities of the rest of the non-sampled tokens.
//
// TODO: measure grammar performance
//

struct common_sampler;

// llama_sampler API overloads

// note: can mutate params in some cases
struct common_sampler * common_sampler_init(
        const struct llama_model * model,
        struct common_params_sampling & params);

void common_sampler_free(struct common_sampler * gsmpl);

// if is_generated is true, the token is accepted by the sampling chain, the reasoning budget sampler, and the grammar sampler
void                    common_sampler_accept(struct common_sampler * gsmpl, llama_token token, bool is_generated);
void                    common_sampler_reset (struct common_sampler * gsmpl);
struct common_sampler * common_sampler_clone (struct common_sampler * gsmpl);
void                    common_sampler_copy  (const struct common_sampler * src, struct common_sampler * dst);

// a snapshot kept inside the sampler, for the speculative verify step: save copies the state into it (cloned on the
// first save), restore copies it back. After the first save neither allocates, as long as every sampler in the
// chain has a copy_state
void common_sampler_save   (struct common_sampler * gsmpl);
void common_sampler_restore(struct common_sampler * gsmpl);

// arguments can be nullptr to skip printing
void common_perf_print(const struct llama_context * ctx, const struct common_sampler * gsmpl);

// get the underlying llama_sampler_chain
struct llama_sampler * common_sampler_get(const struct common_sampler * gsmpl);

// extended sampling implementation:
//
// - set logits
// - apply the configured sampler chain
// - check if the token fits the grammar (if any)
// - if not: resample by first applying the grammar constraints and then sampling again (slower path)
//
// if grammar_first is true, the grammar is applied before the samplers (slower)
// useful in cases where all the resulting candidates (not just the sampled one) must fit the grammar
//
llama_token common_sampler_sample(struct common_sampler * gsmpl, struct llama_context * ctx, int idx, bool grammar_first = false);

// generalized version of common_sampler_sample
//
// will cross-reference the sampled tokens with a batch of draft tokens and accept those that match
// if the sampler disagrees at some point, we stop and return the accepted tokens up to now
//
//      common_sampler_sample_n(gsmpl, ctx, { idx }, {});
//
// is equivalent to
//
//      common_sampler_sample(gsmpl, ctx, idx);
//      common_sampler_accept(gsmpl, token, true);
//
// requires: idxs.size() == draft.size() + 1
//
// returns at least 1 token, up to idxs.size()
//
std::vector<llama_token> common_sampler_sample_and_accept_n(struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs, const llama_tokens & draft, bool grammar_first = false);
// the same into result, which keeps its capacity across rounds
void common_sampler_sample_and_accept_n_into(struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs, const llama_tokens & draft, std::vector<llama_token> & result, bool grammar_first = false);

// as above, but verifies by rejection sampling; draft_q holds the draft's candidates per token
std::vector<llama_token> common_sampler_sample_and_accept_n_rejection(struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs, const llama_tokens & draft, const std::vector<std::vector<llama_token_data>> & draft_q, bool grammar_first = false);
void common_sampler_sample_and_accept_n_rejection_into(struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs, const llama_tokens & draft, const std::vector<std::vector<llama_token_data>> & draft_q, std::vector<llama_token> & result, bool grammar_first = false);

// [grammar-draft] the draft cut at its first token the grammar rejects, then, if all of it passed, the text the
// grammar forces next, tokenized, up to n_max tokens. Verification decides every token, so this changes no output.
// Returns the draft unchanged without an active gbnf grammar
llama_tokens common_sampler_grammar_draft(struct common_sampler * gsmpl, const struct llama_vocab * vocab, const llama_tokens & draft, int32_t n_max);

// The verdict of a speculative round from tokens the backend already sampled: one int per verify row instead of
// a vocab of logits per row. Empty result means a row was not sampled on the device - nothing has been accepted
// in that case, and the caller falls back to the host path.
// lazy_masks: a lazy grammar still awaiting its trigger and a budget that is not forcing mask nothing, so their
// presence does not decline the round. The round then stops at the first row whose acceptance wakes the grammar
// or moves the budget to forcing - that row's token is the round's last. fallback reports why the device
// declined (NONE when it decided the round).
enum common_sampler_backend_fallback {
    COMMON_SAMPLER_BACKEND_FALLBACK_NONE    = 0,
    COMMON_SAMPLER_BACKEND_FALLBACK_GRAMMAR = 1, // a grammar masks now (trigger seen, or its state cannot be read)
    COMMON_SAMPLER_BACKEND_FALLBACK_BUDGET  = 2, // the reasoning budget is forcing
    COMMON_SAMPLER_BACKEND_FALLBACK_NO_ROWS = 3, // a verify row the device did not sample (probs, unbound chain)
};

std::vector<llama_token> common_sampler_sample_and_accept_n_backend(struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs, const llama_tokens & draft, bool lazy_masks = false, enum common_sampler_backend_fallback * fallback = nullptr);
void common_sampler_sample_and_accept_n_backend_into(struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs, const llama_tokens & draft, std::vector<llama_token> & result, bool lazy_masks = false, enum common_sampler_backend_fallback * fallback = nullptr);

// Whether the chain survived the checks that rule backend sampling out (a grammar, a reasoning budget). Binding a
// chain the device cannot run would have it pick a token the host's mask never saw, so callers ask the sampler.
// lazy_masks allows the masks that are currently off: a lazy gbnf grammar awaiting its trigger, a budget not
// forcing.
bool common_sampler_backend_sampling(const struct common_sampler * gsmpl, bool lazy_masks = false);

// Why the lazy rule declines the device right now, or NONE. Reports nothing when no mask exists at all.
enum common_sampler_backend_fallback common_sampler_backend_veto(const struct common_sampler * gsmpl);

// Allow common_sampler_sample to take a backend pick while a grammar or a budget sits in this sampler, as long
// as nothing masks at that moment - the state --spec-device-round-lazy binds the chain in. Off, a pick beside
// such a mask is the bug it always was.
void common_sampler_set_backend_masks_lazy(struct common_sampler * gsmpl, bool value);

// assume idxs == [ 0, 1, 2, ..., draft.size() ]
std::vector<llama_token> common_sampler_sample_and_accept_n(struct common_sampler * gsmpl, struct llama_context * ctx, const llama_tokens & draft, bool grammar_first = false);

uint32_t common_sampler_get_seed(const struct common_sampler * gsmpl);

// force the reasoning budget sampler (if any) to begin forcing its end sequence now.
bool common_sampler_reasoning_budget_force(struct common_sampler * gsmpl);

// helpers

// access the internal list of current candidate tokens
// if do_sort == true, the candidates are guaranteed to be sorted afterwards (in descending order of probability)
// the .sorted flag of the result indicates whether the returned candidates are sorted
llama_token_data_array * common_sampler_get_candidates(struct common_sampler * gsmpl, bool do_sort);

// get the last accepted token
llama_token common_sampler_last(const struct common_sampler * gsmpl);

// print the sampler chain into a string
std::string common_sampler_print(const struct common_sampler * gsmpl);

// get a string representation of the last accepted tokens
std::string common_sampler_prev_str(common_sampler * gsmpl, llama_context * ctx, int n);

char        common_sampler_type_to_chr(enum common_sampler_type cnstr);
std::string common_sampler_type_to_str(enum common_sampler_type cnstr);

std::vector<enum common_sampler_type> common_sampler_types_from_names(const std::vector<std::string> & names);
std::vector<enum common_sampler_type> common_sampler_types_from_chars(const std::string & chars);

// add the strings that are a single token in the vocab to the preserved tokens
void common_sampling_add_preserved_tokens(common_params_sampling & sampling, const llama_vocab * vocab, const std::vector<std::string> & tokens);

// add grammar triggers, a trigger word that is a single token becomes a token trigger and must be a preserved token
void common_sampling_add_grammar_triggers(common_params_sampling & sampling, const llama_vocab * vocab, std::vector<common_grammar_trigger> triggers);

llama_sampler * llama_sampler_init_llg(const llama_vocab * vocab,
                const char * grammar_kind, const char * grammar_data);

struct common_sampler_deleter {
    void operator()(common_sampler * s) { common_sampler_free(s); }
};

typedef std::unique_ptr<common_sampler, common_sampler_deleter> common_sampler_ptr;

// Various helper functions and utilities

#pragma once

#include <cstring>   // [state-buf] memcpy
#include <type_traits>   // [no-init] allocator
#include <memory>   // [no-init] allocator
#include "llama-cpp.h"

#include "ggml-opt.h"
#include "ggml.h"
#include "llama.h"

#include <array>
#include <list>
#include <set>
#include <sstream>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#include <map>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <cstdio>
#include <new>

#if defined(__APPLE__)
#include <sys/mman.h>
#endif

#if defined(_WIN32) && !defined(_WIN32_WINNT)
#define _WIN32_WINNT 0x0A00
#endif

#ifdef _WIN32
#define DIRECTORY_SEPARATOR '\\'
#else
#define DIRECTORY_SEPARATOR '/'
#endif // _WIN32

#define COMMON_RECURSIVE_LIMIT 128

#define COM_DBG(fmt, ...) LOG_DBG("cmn  %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define COM_TRC(fmt, ...) LOG_TRC("cmn  %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define COM_INF(fmt, ...) LOG_INF("cmn  %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define COM_WRN(fmt, ...) LOG_WRN("cmn  %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define COM_ERR(fmt, ...) LOG_ERR("cmn  %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define COM_CNT(fmt, ...) LOG_CNT(""              fmt,               __VA_ARGS__)

#define die(msg)          do { fputs("error: " msg "\n", stderr);                exit(1); } while (0)
#define die_fmt(fmt, ...) do { fprintf(stderr, "error: " fmt "\n", __VA_ARGS__); exit(1); } while (0)

struct common_time_meas {
    common_time_meas(int64_t & t_acc, bool disable = false);
    ~common_time_meas();

    const int64_t t_start_us;

    int64_t & t_acc;
};

struct common_adapter_lora_info {
    std::string path;
    float scale;

    std::string task_name;
    std::string prompt_prefix;

    struct llama_adapter_lora * ptr;
};

using llama_tokens = std::vector<llama_token>;

struct common_control_vector_load_info;

//
// CPU utils
//

struct common_cpu_params {
    int      n_threads                   = -1;
    bool     cpumask[GGML_MAX_N_THREADS] = {false}; // CPU affinity mask.
    bool     mask_valid                  = false;   // Default: any CPU
    enum ggml_sched_priority  priority   = GGML_SCHED_PRIO_NORMAL;  // Scheduling prio : (0 - normal, 1 - medium, 2 - high, 3 - realtime)
    bool     strict_cpu                  = false;   // Use strict CPU placement
    uint32_t poll                        = 50;      // Polling (busywait) level (0 - no polling, 100 - mostly polling)
};

int32_t common_cpu_get_num_physical_cores();
int32_t common_cpu_get_num_math();

//
// Common params
//

enum llama_example {
    LLAMA_EXAMPLE_BATCHED,
    LLAMA_EXAMPLE_DEBUG,
    LLAMA_EXAMPLE_COMMON,
    LLAMA_EXAMPLE_SPECULATIVE,
    LLAMA_EXAMPLE_COMPLETION,
    LLAMA_EXAMPLE_CLI,
    LLAMA_EXAMPLE_EMBEDDING,
    LLAMA_EXAMPLE_PERPLEXITY,
    LLAMA_EXAMPLE_RETRIEVAL,
    LLAMA_EXAMPLE_PASSKEY,
    LLAMA_EXAMPLE_IMATRIX,
    LLAMA_EXAMPLE_BENCH,
    LLAMA_EXAMPLE_SERVER,
    LLAMA_EXAMPLE_CVECTOR_GENERATOR,
    LLAMA_EXAMPLE_EXPORT_LORA,
    LLAMA_EXAMPLE_MTMD,
    LLAMA_EXAMPLE_LOOKUP,
    LLAMA_EXAMPLE_PARALLEL,
    LLAMA_EXAMPLE_TTS,
    LLAMA_EXAMPLE_DIFFUSION,
    LLAMA_EXAMPLE_FINETUNE,
    LLAMA_EXAMPLE_FIT_PARAMS,
    LLAMA_EXAMPLE_RESULTS,
    LLAMA_EXAMPLE_EXPORT_GRAPH_OPS,
    LLAMA_EXAMPLE_DOWNLOAD,
    LLAMA_EXAMPLE_TOKENIZE,

    LLAMA_EXAMPLE_COUNT,
};

enum common_sampler_type {
    COMMON_SAMPLER_TYPE_NONE        = 0,
    COMMON_SAMPLER_TYPE_DRY         = 1,
    COMMON_SAMPLER_TYPE_TOP_K       = 2,
    COMMON_SAMPLER_TYPE_TOP_P       = 3,
    COMMON_SAMPLER_TYPE_MIN_P       = 4,
  //COMMON_SAMPLER_TYPE_TFS_Z       = 5,
    COMMON_SAMPLER_TYPE_TYPICAL_P   = 6,
    COMMON_SAMPLER_TYPE_TEMPERATURE = 7,
    COMMON_SAMPLER_TYPE_XTC         = 8,
    COMMON_SAMPLER_TYPE_INFILL      = 9,
    COMMON_SAMPLER_TYPE_PENALTIES   = 10,
    COMMON_SAMPLER_TYPE_TOP_N_SIGMA = 11,
    COMMON_SAMPLER_TYPE_ADAPTIVE_P  = 12,
};

// dimensionality reduction methods, used by cvector-generator
enum dimre_method {
    DIMRE_METHOD_PCA,
    DIMRE_METHOD_MEAN,
};

enum common_conversation_mode {
    COMMON_CONVERSATION_MODE_DISABLED = 0,
    COMMON_CONVERSATION_MODE_ENABLED  = 1,
    COMMON_CONVERSATION_MODE_AUTO     = 2,
};

// what the server does on SIGTERM while requests run, see --drain-mode
enum common_drain_mode {
    COMMON_DRAIN_OFF    = 0,  // stop at once
    COMMON_DRAIN_SHADOW = 1,  // the same stop, with a log of what a drain would have done
    COMMON_DRAIN_LIVE   = 2,  // refuse new work and let the running requests finish
};

enum common_grammar_trigger_type {
    COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN,
    COMMON_GRAMMAR_TRIGGER_TYPE_WORD,
    COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN,
    COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN_FULL,
};

struct common_grammar_trigger {
    common_grammar_trigger_type type;
    std::string value;
    llama_token token = LLAMA_TOKEN_NULL;
};

enum common_params_sampling_config : uint64_t {
    COMMON_PARAMS_SAMPLING_CONFIG_SAMPLERS        = 1 << 0,
    COMMON_PARAMS_SAMPLING_CONFIG_TOP_K           = 1 << 1,
    COMMON_PARAMS_SAMPLING_CONFIG_TOP_P           = 1 << 2,
    COMMON_PARAMS_SAMPLING_CONFIG_MIN_P           = 1 << 3,
    COMMON_PARAMS_SAMPLING_CONFIG_XTC_PROBABILITY = 1 << 4,
    COMMON_PARAMS_SAMPLING_CONFIG_XTC_THRESHOLD   = 1 << 5,
    COMMON_PARAMS_SAMPLING_CONFIG_TEMP            = 1 << 6,
    COMMON_PARAMS_SAMPLING_CONFIG_PENALTY_LAST_N  = 1 << 7,
    COMMON_PARAMS_SAMPLING_CONFIG_PENALTY_REPEAT  = 1 << 8,
    COMMON_PARAMS_SAMPLING_CONFIG_MIROSTAT        = 1 << 9,
    COMMON_PARAMS_SAMPLING_CONFIG_MIROSTAT_TAU    = 1 << 10,
    COMMON_PARAMS_SAMPLING_CONFIG_MIROSTAT_ETA    = 1 << 11,
};

enum common_speculative_type {
    COMMON_SPECULATIVE_TYPE_NONE,           // no speculative decoding
    COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE,   // standalone draft model speculative decoding
    COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3,   // Eagle3 speculative decoding
    COMMON_SPECULATIVE_TYPE_DRAFT_MTP,      // Multi-token prediction
    COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH,   // DFlash speculative decoding
    COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK,   // DSpark speculative decoding (DFlash + Markov head)
    COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2,  // DFlash2 speculative decoding (DFlash + selector)
    COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR, // LiliCorr speculative decoding (DFlash + scorer)
    COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE,   // simple self-speculative decoding based on n-grams
    COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K,    // self-speculative decoding with n-gram keys only
    COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V,  // self-speculative decoding with n-gram keys and 4 m-gram values
    COMMON_SPECULATIVE_TYPE_NGRAM_MOD,
    COMMON_SPECULATIVE_TYPE_NGRAM_CACHE,    // self-speculative decoding with 3-level n-gram cache
    COMMON_SPECULATIVE_TYPE_COPY,           // [spec-copy] copies the request's prediction (and optionally its context) ahead of the drafter
    COMMON_SPECULATIVE_TYPE_COUNT           // number of types, unknown type
};

// Grammar type enumeration
enum common_grammar_type {
    COMMON_GRAMMAR_TYPE_NONE,           // no grammar set
    COMMON_GRAMMAR_TYPE_USER,           // user-provided GBNF (--grammar / "grammar" API field)
    COMMON_GRAMMAR_TYPE_OUTPUT_FORMAT,  // auto-generated from JSON schema (--json-schema / "json_schema" API field)
    COMMON_GRAMMAR_TYPE_TOOL_CALLS,     // auto-generated by chat template parser for function calling
};

// Grammar variant struct with type and grammar string
struct common_grammar {
    common_grammar_type type = COMMON_GRAMMAR_TYPE_NONE;
    std::string grammar;

    // Default constructor - no grammar
    common_grammar() = default;

    // Constructor with type and grammar string
    common_grammar(common_grammar_type t, std::string g) : type(t), grammar(std::move(g)) {
        GGML_ASSERT(type != COMMON_GRAMMAR_TYPE_NONE || !grammar.empty());
    }

    // Check if a grammar is set
    bool empty() const { return type == COMMON_GRAMMAR_TYPE_NONE || grammar.empty(); }
};

// Returns the raw grammar string, or empty string if no grammar is set.
inline const std::string & common_grammar_value(const common_grammar & g) {
    return g.grammar;
}

// Returns true when the generation_prompt should be prefilled into the grammar sampler.
// Only output-format and tool-call grammars need prefill; user-supplied grammars must not be prefilled.
inline bool common_grammar_needs_prefill(const common_grammar & g) {
    return g.type == COMMON_GRAMMAR_TYPE_OUTPUT_FORMAT
        || g.type == COMMON_GRAMMAR_TYPE_TOOL_CALLS;
}

// sampling parameters
struct common_params_sampling {
    uint32_t seed = LLAMA_DEFAULT_SEED; // the seed used to initialize llama_sampler

    int32_t n_prev             = 64;     // number of previous tokens to remember
    int32_t n_probs            = 0;      // if greater than 0, output the probabilities of top n_probs tokens.
    int32_t min_keep           = 0;      // 0 = disabled, otherwise samplers should return at least min_keep tokens
    int32_t top_k              = 40;     // <= 0 to use vocab size
    float   top_p              = 0.95f;  // 1.0 = disabled
    float   min_p              = 0.05f;  // 0.0 = disabled
    float   xtc_probability    = 0.00f;  // 0.0 = disabled
    float   xtc_threshold      = 0.10f;  // > 0.5 disables XTC
    float   typ_p              = 1.00f;  // typical_p, 1.0 = disabled
    float   temp               = 0.80f;  // <= 0.0 to sample greedily, 0.0 to not output probabilities
    float   dynatemp_range     = 0.00f;  // 0.0 = disabled
    float   dynatemp_exponent  = 1.00f;  // controls how entropy maps to temperature in dynamic temperature sampler
    int32_t penalty_last_n     = 64;     // last n tokens to penalize (0 = disable penalty)
    float   penalty_repeat     = 1.00f;  // 1.0 = disabled
    float   penalty_freq       = 0.00f;  // 0.0 = disabled
    float   penalty_present    = 0.00f;  // 0.0 = disabled
    float   dry_multiplier     = 0.0f;   // 0.0 = disabled;      DRY repetition penalty for tokens extending repetition:
    float   dry_base           = 1.75f;  // 0.0 = disabled;      multiplier * base ^ (length of sequence before token - allowed length)
    int32_t dry_allowed_length = 2;      // tokens extending repetitions beyond this receive penalty
    int32_t dry_penalty_last_n = 64;     // how many tokens to scan for repetitions (0 = disable penalty)
    float   adaptive_target    = -1.0f;  // select tokens near this probability (valid range 0.0 to 1.0; negative = disabled)
    float   adaptive_decay     = 0.90f;  // EMA decay for adaptation; history ≈ 1/(1-decay) tokens (0.0 - 0.99)
    int32_t mirostat           = 0;      // 0 = disabled, 1 = mirostat, 2 = mirostat 2.0
    float   top_n_sigma        = -1.00f; // -1.0 = disabled
    float   mirostat_tau       = 5.00f;  // target entropy
    float   mirostat_eta       = 0.10f;  // learning rate
    bool    ignore_eos         = false;
    bool    no_perf            = false;  // disable performance metrics
    bool    timing_per_token   = false;

    uint64_t user_sampling_config = 0; // bitfield to track user-specified samplers

    std::vector<std::string> dry_sequence_breakers = {"\n", ":", "\"", "*"};     // default sequence breakers for DRY

    std::vector<enum common_sampler_type> samplers = {
        COMMON_SAMPLER_TYPE_PENALTIES,
        COMMON_SAMPLER_TYPE_DRY,
        COMMON_SAMPLER_TYPE_TOP_N_SIGMA,
        COMMON_SAMPLER_TYPE_TOP_K,
        COMMON_SAMPLER_TYPE_TYPICAL_P,
        COMMON_SAMPLER_TYPE_TOP_P,
        COMMON_SAMPLER_TYPE_MIN_P,
        COMMON_SAMPLER_TYPE_XTC,
        COMMON_SAMPLER_TYPE_TEMPERATURE,
    };

    common_grammar                      grammar;          // optional grammar constraint (user / output-format / tool-calls)
    bool                                grammar_lazy = false;
    std::vector<common_grammar_trigger> grammar_triggers; // optional triggers (for lazy grammars)
    std::string                         json_schema;      // schema the output-format grammar was built from, applied through the chat template
    std::set<llama_token>               preserved_tokens;

    std::vector<llama_logit_bias> logit_bias;     // logit biases to apply
    std::vector<llama_logit_bias> logit_bias_eog; // pre-calculated logit biases for EOG tokens

    // The assistant generation prompt already prefilled into the prompt.
    // Fed to the grammar sampler (to advance past pre-existing tokens) and used
    // to determine the reasoning budget sampler's initial state.
    // Only applied when the grammar is of output-format or tool-calls type.
    std::string generation_prompt;

    // reasoning budget sampler parameters
    // these are populated by the server/CLI based on chat template params
    int32_t                   reasoning_budget_tokens   = -1;  // -1 = disabled, >= 0 = token budget
    std::vector<llama_token>  reasoning_budget_start;          // start tag token sequence
    std::vector<llama_tokens> reasoning_budget_end;            // end tag token sequences; the first tag is used as the forcing sequence
    std::vector<llama_token>  reasoning_budget_forced;         // forced sequence (message + first end tag)
    std::string               reasoning_budget_message;        // message injected before end tag when budget exhausted
    bool                      reasoning_control = false;       // create the budget sampler on demand so reasoning can be ended at runtime

    bool backend_sampling = false;

    // print the parameters into a string
    std::string print() const;
};

struct common_params_model {
    std::string path        = ""; // model local path
    std::string url         = ""; // model url to download
    std::string hf_repo     = ""; // HF repo
    std::string hf_file     = ""; // HF file
    std::string docker_repo = ""; // Docker repo

    std::vector<std::string> shards;

    std::vector<std::string> get_paths() const {
        std::vector<std::string> paths = { path };
        for (const auto & shard : shards) {
            if (std::find(paths.begin(), paths.end(), shard) == paths.end()) {
                paths.push_back(shard);
            }
        }
        return paths;
    }

    std::string get_name() const {
        if (!hf_repo.empty()) {
            return hf_repo;
        }
        if (!docker_repo.empty()) {
            return docker_repo;
        }
        return path;
    }

    bool empty() const {
        return get_name().empty();
    }
};

// draft-model-based speculative decoding parameters
struct common_params_speculative_draft {
    int32_t n_max = 3; // maximum number of tokens to draft during speculative decoding
    int32_t n_min = 0; // minimum number of draft tokens to use for speculative decoding

    bool adaptive_n_max = false; // shorten a sequence's draft length from its recent acceptance, see --spec-adaptive-n-max

    // Choose each round's draft depth by measured tokens per ms, over 1..min(this, n_max). 0 = off, see
    // --spec-cost-depth. The round pays for the verify rows it adds, and at a concurrency where the group's
    // rows cross the matvec-to-matmul cliff the deepest draft is not the cheapest per token
    int32_t cost_depth_max = 0;

    // [spec-group-rows] verify rows the generating group may put in one round (0 = off, see --spec-group-rows):
    // each of k generating sequences drafts at most rows/k - 1 tokens
    int32_t group_rows = 0;

    // [spec-group-depth] one draft depth for all generating sequences, chosen each round from their acceptance and
    // a round price by streams and depth (LLAMA_SPEC_GROUP_MS), see --spec-group-depth
    bool group_depth = false;

    float p_split = 0.1f; // speculative decoding split probability
    float p_min   = 0.0f; // minimum speculative decoding probability (greedy)

    bool backend_sampling = true; // offload draft sampling to the backend (default: on)

    bool probabilistic = false; // sample the draft and verify by rejection, instead of argmax and match

    common_params_model mparams;

    llama_context * ctx_tgt = nullptr;
    llama_context * ctx_dft = nullptr;

    // set before the target model is loaded by a program that creates the draft context with common_speculative_init_from_params:
    // that context has the target context as its ctx_other and can use its compute buffers, which --fit then counts once
    bool ctx_paired = false;

    int32_t n_gpu_layers = -1; // number of layers to store in VRAM for the draft model (-1 - use default)

    int32_t n_ubatch = 0; // physical batch size of the draft context (0 - use the target's n_ubatch)

    ggml_type cache_type_k = GGML_TYPE_F16; // KV cache data type for the K
    ggml_type cache_type_v = GGML_TYPE_F16; // KV cache data type for the V

    common_cpu_params cpuparams;
    common_cpu_params cpuparams_batch;

    std::vector<ggml_backend_dev_t> devices; // devices to use for offloading

    std::vector<llama_model_tensor_buft_override> tensor_buft_overrides;
};

struct common_params_speculative_ngram_mod {
    int32_t n_match = 24;

    int32_t n_max = 64;
    int32_t n_min = 48;
};

// [spec-copy] drafts by copying: the OpenAI `prediction` of the request, and with from_prompt the prompt and the reply
struct common_params_speculative_copy {
    int32_t n_max       = 16;    // longest copy draft; only a lone generating sequence drafts past the group depth
    int32_t n_first     = 8;     // first offer after a miss; a fully accepted draft raises the offer to n_max
    int32_t min_match   = 12;    // tokens a context match must share with the tail (a prediction match needs 3)
    bool    from_prompt = false; // also copy from the prompt and the reply, not only from a prediction
};

struct common_params_speculative_ngram_map {
    uint16_t size_n   = 12; // ngram size for lookup
    uint16_t size_m   = 48; // mgram size for speculative tokens
    uint16_t min_hits = 1;  // minimum hits at ngram/mgram lookup for mgram to be proposed
};

struct common_params_speculative_ngram_cache {
    std::string lookup_cache_static;  // path of static ngram cache file for lookup decoding
    std::string lookup_cache_dynamic; // path of dynamic ngram cache file for lookup decoding
};

struct common_params_speculative {
    std::vector<enum common_speculative_type> types = { COMMON_SPECULATIVE_TYPE_NONE };

    // Keep the round's verdict on the device: the target samples every verify row on the backend and the accept
    // decision is read from those device samples, so no vocab of logits crosses to the host per row. A row the
    // backend did not sample (grammar, pre-sampling logprobs, an unsupported chain) falls back to the host path.
    bool device_round = false;

    // Decide rounds for requests that carry a lazy grammar or a reasoning budget: while the grammar has not seen
    // its trigger and the budget is not forcing, nothing masks and the device can still decide the round. The
    // round stops at the row whose acceptance turns a mask on, and the host path runs as today from there.
    bool device_round_lazy = false;

    double synth_len = -1.0;
    std::vector<double> synth_rates;

    // used by Simple, MTP, Eagle3, etc. - all methods that require some kind of draft model
    common_params_speculative_draft draft;

    common_params_speculative_ngram_mod ngram_mod;
    common_params_speculative_ngram_map ngram_simple;
    common_params_speculative_ngram_map ngram_map_k;
    common_params_speculative_ngram_map ngram_map_k4v;

    common_params_speculative_ngram_cache ngram_cache;

    common_params_speculative_copy copy;

    bool has_dft() const {
        return !draft.mparams.empty();
    }

    bool has_synth() const {
        return synth_len != -1.0 || !synth_rates.empty();
    }

    // The snapshot rows a rollback needs are sized by this and are part of the state blob's shape, so they are
    // fixed at boot: --spec-cost-depth raises n_max there rather than choosing a depth that would need rows
    // nothing allocated
    uint32_t need_n_rs_seq() const {
        bool needs_rs_seq = std::any_of(types.begin(), types.end(), [&](auto t) {
            return t == COMMON_SPECULATIVE_TYPE_DRAFT_MTP     ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3  ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH  ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK  ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR;
        });

        return needs_rs_seq ? draft.n_max : 0u;
    }
};

struct common_params_diffusion {
    int32_t steps         = 128;
    bool    visual_mode   = false;

    float   eps           = 0;        // epsilon for timesteps
    int32_t block_length  = 0;        // block length for generation

    int32_t algorithm     = 4;        // default algorithm: low-confidence
    float   alg_temp      = 0.0f;     // algorithm temperature

    float   cfg_scale     = 0;        // classifier-free guidance scale
    bool    add_gumbel_noise = false; // add gumbel noise to the logits if temp > 0.0
};

// reasoning API response format (not to be confused as chat template's reasoning format)
// only used by server
enum common_reasoning_format {
    COMMON_REASONING_FORMAT_NONE,
    COMMON_REASONING_FORMAT_AUTO,            // Same as deepseek, using `message.reasoning_content`
    COMMON_REASONING_FORMAT_DEEPSEEK_LEGACY, // Extract thinking tag contents and return as `message.reasoning_content`, or leave inline in <think> tags in stream mode
    COMMON_REASONING_FORMAT_DEEPSEEK,        // Extract thinking tag contents and return as `message.reasoning_content`, including in streaming deltas.
    // do not extend this enum unless you absolutely have to
    // in most cases, use COMMON_REASONING_FORMAT_AUTO
    // see: https://github.com/ggml-org/llama.cpp/pull/15408
};


struct lr_opt {
    float    lr0          = 1e-5; // learning rate at first epoch
    float    lr_min       = -1;
    float    decay_epochs = -1;   // if >0, the learning rate starts at lr0 and decays to lr_min after this many epochs
    float    scale_epoch  = 0;
    float    wd           = 0;
    unsigned epochs       = 2;

    unsigned epoch; // set by optimizer outer (epochs) loop
    // learning rate decay - constant LR per epoch only for now
    float get_lr(float e) const;
    float get_lr() const { return get_lr(epoch); }
    // must call after arg parse, before get_lr
    void init();
};

struct ggml_opt_optimizer_params common_opt_lr_pars(void * userdata);

// the dtype a stored state's recurrent half is kept in. A hybrid's r, s and PLE rows are f32 in memory; bf16 halves
// that stream, f8_e4m3 quarters it (one absmax scale per row, in front of that row's bytes). A state blob names the
// dtype of every section, so a record written in any of these loads with any setting - this only decides what a
// write produces
enum common_cache_state_dtype {
    COMMON_CACHE_STATE_DTYPE_F32  = 0,
    COMMON_CACHE_STATE_DTYPE_BF16 = 1,
    COMMON_CACHE_STATE_DTYPE_F8   = 2,
};

struct common_params {
    int32_t n_predict             =    -1; // max. number of new tokens to predict, -1 == no limit
    int32_t n_ctx                 =     0; // context size, 0 == context the model was trained with
    int32_t n_batch               =  2048; // logical batch size for prompt processing (must be >=32 to use BLAS)
    int32_t n_ubatch              =   512; // physical batch size for prompt processing (must be >=32 to use BLAS)
    int32_t n_keep                =     0; // number of tokens to keep from initial prompt
    int32_t n_chunks              =    -1; // max number of chunks to process (-1 = unlimited)
    int32_t n_parallel            =     1; // number of parallel sequences to decode
    int32_t n_seq_max             =     0; // number of sequence ids the context is allocated for (0 = n_parallel); a residency ceiling, NOT free - see --seq-max
    int32_t n_parallel_max        =     0; // [seats] the most batch seats the server may add on top of --parallel (0 = derive from the pool); see --parallel-max
    int32_t seq_max_headroom_mib  =     0; // [seq-max] free device memory to keep when raising the ceiling at runtime, see --seq-max-headroom
    int32_t pool_min_ctx          =     0; // [pool] cells one conversation can always have (the reserve's context term and the pool's floor); 0 = derive from n_batch. see --pool-min-ctx
    bool    pool_static           = false; // [pool] never move the KV cell count at runtime: -c is what it always was
    int32_t pool_min_grow         = 0;     // [pool] the fewest cells a grow may add while another sequence holds cells; 0 = derived (n_batch, never below pool/64), 1 = no floor
    // [pool] a grow at the wall falls back to a crumb that costs a full resize; with this a finished conversation
    // nobody is decoding gives its cells up first, which is free by comparison
    bool    pool_free_idle_first  = false;
    int32_t pool_admit_policy     = 0;     // [pool-admit] 0 = the newcomer waits, 1 = the runner is suspended for it
    int32_t pool_turn_tokens      = 0;     // [pool-admit] tokens a resumed generation may run before it can be taken again (0 = off)
    int32_t pool_grow_refuse_ms   = 250;   // [pool] how long a refused grow is remembered (0 = re-price it every tick)
    // [pool-restore-evict] a restore refused by the launch ladder keeps driving the batch path's own routine
    // (pool_make_room) for itself until the record fits or nothing can move. see --pool-restore-evict
    bool    pool_restore_evict    = false;
    // [pool-restore-wait] a restore refused for cells defers its launch and retries instead of prefilling from 0,
    // bounded by the prefill it replaces and capped by this (0 = off). see --pool-restore-wait-ms
    int32_t pool_restore_wait_ms  = 1800000; // a restore refused for cells waits this long before it may prefill

    // the n_seq_max the context is actually created with. llama sizes per-sequence state (recurrent memory,
    // KV streams, samplers, output reservation) by this, not by n_parallel - so must anything that feeds it
    int32_t n_seq_max_eff() const { return n_seq_max > 0 ? n_seq_max : n_parallel; }
    int32_t n_sequences           =     1; // number of sequences to decode
    int32_t n_outputs_max         =     0; // max outputs in a batch (0 = n_batch)
    int32_t n_outputs_max_per_seq =     1; // max outputs per sequence
    int32_t grp_attn_n            =     1; // group-attention factor
    int32_t grp_attn_w            =   512; // group-attention width
    int32_t n_print               =    -1; // print token count every n tokens (-1 = disabled)
    float   rope_freq_base        =  0.0f; // RoPE base frequency
    float   rope_freq_scale       =  0.0f; // RoPE frequency scaling factor
    float   yarn_ext_factor       = -1.0f; // YaRN extrapolation mix factor
    float   yarn_attn_factor      = -1.0f; // YaRN magnitude scaling factor
    float   yarn_beta_fast        = -1.0f; // YaRN low correction dim
    float   yarn_beta_slow        = -1.0f; // YaRN high correction dim
    int32_t yarn_orig_ctx         =     0; // YaRN original context length

    // offload params
    std::vector<ggml_backend_dev_t> devices; // devices to use for offloading

    // --tp-devices: each group becomes one tensor-parallel meta device TP<g>, layers split over [TP0, TP1, .., rest]
    std::vector<std::vector<ggml_backend_dev_t>> tp_groups;
    std::vector<ggml_backend_dev_t> tp_devices;      // model device list built from tp_groups, nullptr-terminated
    std::vector<int32_t>            tp_device_groups; // group of each entry of tp_devices

    int32_t n_gpu_layers       = -1;    // number of layers to store in VRAM, -1 is auto, <= -2 is all
    int32_t main_gpu           = 0;     // the GPU that is used for scratch and small tensors
    float   tensor_split[128]  = {0};   // how split tensors should be distributed across GPUs
    bool    fit_params         = true;  // whether to fit unset model/context parameters to free device memory
    bool    fit_params_print   = false; // print the estimated required memory to run the model
    int32_t fit_params_min_ctx = 4096;  // minimum context size to set when trying to reduce memory use
    int32_t fit_params_seq     = 1;     // sequences beyond n_seq_max to hold device memory in reserve for, see --fit-seq

    // margin per device in bytes for fitting parameters to free memory:
    std::vector<size_t> fit_params_target = std::vector<size_t>(llama_max_devices(), 1024 * 1024*1024);

    enum llama_split_mode split_mode = LLAMA_SPLIT_MODE_LAYER; // how to split the model across GPUs
    enum llama_load_mode  load_mode  = LLAMA_LOAD_MODE_AUTO; // how to load the model

    enum llama_lazy_mode lazy_mode = LLAMA_LAZY_MODE_AUTO; // on-demand reading of tensors marked by the arch

    common_cpu_params cpuparams;
    common_cpu_params cpuparams_batch;

    ggml_backend_sched_eval_callback cb_eval = nullptr;
    void * cb_eval_user_data                 = nullptr;

    ggml_numa_strategy numa = GGML_NUMA_STRATEGY_DISABLED;

    enum llama_rope_scaling_type rope_scaling_type = LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED;
    enum llama_pooling_type      pooling_type      = LLAMA_POOLING_TYPE_UNSPECIFIED; // pooling type for embeddings
    enum llama_attention_type    attention_type    = LLAMA_ATTENTION_TYPE_UNSPECIFIED; // attention type for embeddings
    enum llama_flash_attn_type   flash_attn_type   = LLAMA_FLASH_ATTN_TYPE_AUTO; // whether to use Flash Attention

    struct common_params_sampling    sampling;
    struct common_params_speculative speculative;
    struct common_params_diffusion   diffusion;

    struct common_params_model model;

    std::set<std::string> model_alias;     // model aliases                                                 // NOLINT
    std::set<std::string> model_tags;      // model tags (informational, not used for routing)              // NOLINT
    std::string hf_token             = ""; // HF token (aka bearer token)                                   // NOLINT
    std::string prompt               = "";                                                                  // NOLINT
    std::string system_prompt        = "";                                                                  // NOLINT
    std::string prompt_file          = ""; // store the external prompt file name                           // NOLINT
    std::string path_prompt_cache    = ""; // path to file for saving/loading prompt eval state             // NOLINT
    std::string input_prefix         = ""; // string to prefix user inputs with                             // NOLINT
    std::string input_suffix         = ""; // string to suffix user inputs with                             // NOLINT
    std::string logits_file          = ""; // file for saving *all* logits                                  // NOLINT
    std::string path_prompts_log_dir = ""; // directory with logged prompts                                 // NOLINT

    // llama-debug specific options
    std::string logits_output_dir = "data"; // directory for saving logits output files                     // NOLINT
    bool        save_logits       = false;  // whether to save logits to files                              // NOLINT
    std::vector<std::string> tensor_filter; // filter tensor names for debug output (regex)                 // NOLINT

    std::vector<std::string> in_files;   // all input files
    std::vector<std::string> antiprompt; // strings upon which more user input is prompted (a.k.a. reverse prompts)
    std::vector<llama_model_kv_override> kv_overrides;
    std::vector<llama_model_tensor_buft_override> tensor_buft_overrides;

    bool lora_init_without_apply = false; // only load lora to memory, but do not apply it to ctx (user can manually apply lora later using llama_adapter_lora_apply)
    std::vector<common_adapter_lora_info> lora_adapters; // lora adapter path with user defined scale

    std::vector<common_control_vector_load_info> control_vectors; // control vector with user defined scale

    int32_t verbosity                  = 3;  // LOG_LEVEL_INFO
    int32_t control_vector_layer_start = -1; // layer range for control vector
    int32_t control_vector_layer_end   = -1; // layer range for control vector
    bool    offline                    = false;

    int32_t ppl_stride      = 0;     // stride for perplexity calculations. If left at 0, the pre-existing approach will be used.
    int32_t ppl_output_type = 0;     // = 0 -> ppl output is as usual, = 1 -> ppl output is num_tokens, ppl, one per line
                                     //                                       (which is more convenient to use for plotting)
                                     //
    bool   hellaswag        = false; // compute HellaSwag score over random tasks from datafile supplied in prompt
    size_t hellaswag_tasks  = 400;   // number of tasks to use when computing the HellaSwag score

    bool   winogrande       = false; // compute Winogrande score over random tasks from datafile supplied in prompt
    size_t winogrande_tasks = 0;     // number of tasks to use when computing the Winogrande score. If 0, all tasks will be computed

    bool   multiple_choice  = false;  // compute TruthfulQA score over random tasks from datafile supplied in prompt
    size_t multiple_choice_tasks = 0; // number of tasks to use when computing the TruthfulQA score. If 0, all tasks will be computed

    bool   kl_divergence    = false; // compute KL divergence

    bool check             = false; // check rather than generate results for llama-results

    bool usage             = false; // print usage
    bool completion        = false; // print source-able completion script
    bool use_color         = false; // use color to distinguish generations and inputs
    bool special           = false; // enable special token output
    bool interactive       = false; // interactive mode
    bool interactive_first = false; // wait for user input immediately
    bool prompt_cache_all  = false; // save user input and generations to prompt cache
    bool prompt_cache_ro   = false; // open the prompt cache read-only and do not update it

    bool escape            = true;  // escape "\n", "\r", "\t", "\'", "\"", and "\\"
    bool multiline_input   = false; // reverse the usage of `\`
    bool simple_io         = false; // improves compatibility with subprocesses and limited consoles
    bool cont_batching     = true;  // insert new sequences for decoding on-the-fly
    bool no_perf           = false; // disable performance metrics
    bool show_timings      = true;  // show timing information on CLI
    bool ctx_shift         = false; // context shift on infinite text generation
    bool swa_full          = false; // use full-size SWA cache (https://github.com/ggml-org/llama.cpp/pull/13194#issuecomment-2868343055)
    bool kv_unified        = false; // enable unified KV cache
    bool kv_vmm            = false; // [grow] reserve the KV buffers' address range so a resize maps pages instead of copying every live row (CUDA only, --kv-vmm)

    bool input_prefix_bos  = false; // prefix BOS to user inputs, preceding input_prefix
    bool verbose_prompt    = false; // print prompt tokens before generation
    bool display_prompt    = true;  // print prompt before generation
    bool no_kv_offload     = false; // disable KV offloading
    bool warmup            = true;  // warmup run
    bool warmup_ubatch     = false; // [prefault] the warmup decodes a full ubatch so pools and buffers are touched before the first prompt
    bool check_tensors     = false; // validate tensor data
    bool no_op_offload     = false; // globally disable offload host tensor operations to device
    bool no_extra_bufts    = false; // disable extra buffer types (used for weight repacking)
    bool no_host           = false; // bypass host buffer allowing extra buffers to be used
    int  cpu_weights_file  = -1;    // [mem-static] read the CPU-placed weights from the mapped model file (page cache) instead of a host buffer; -1 = on with --mem-static, 0 off, 1 on
    bool load_mtp          = false; // load MTP/NextN layers

    bool single_turn       = false; // single turn chat conversation

    ggml_type cache_type_k = GGML_TYPE_F16; // KV cache data type for the K
    ggml_type cache_type_v = GGML_TYPE_F16; // KV cache data type for the V

    size_t moe_cache_size      = 0;     // GPU cache size in bytes for the MoE experts kept in the CPU, split among the GPUs like the layers
    float  moe_cache_cpu_share = 0.0f;  // share of the MoE cache misses computed on the CPU instead of uploaded
    bool   moe_cache_fit       = false; // pick the MoE cache parameters that are not set, see common_moe_cache_fit

    std::string kv_offload_dir; // directory for the mapped K/V file of the sparse attention layers, empty = off

    // parameters set by the user, which moe_cache_fit keeps
    struct {
        bool load_mode     = false;
        bool threads       = false;
        bool threads_batch = false;
        bool n_ubatch      = false;
        bool n_batch       = false;
        bool cpu_share     = false;
    } moe_cache_fit_keep;

    common_conversation_mode conversation_mode = COMMON_CONVERSATION_MODE_AUTO;

    // multimodal models (see tools/mtmd)
    struct common_params_model mmproj;
    bool mmproj_use_gpu = true;                 // use GPU for multimodal model
    ggml_backend_dev_t mmproj_device = nullptr; // GPU device to use for multimodal model
    bool no_mmproj = false;                     // explicitly disable multimodal model
    std::vector<std::string> image;             // path to image file(s) ; TODO: change the name to "media"
    int image_min_tokens = -1;
    int image_max_tokens = -1;
    int mtmd_batch_max_tokens = 1024;

    // for video input
    float       video_fps                   = 4.0f;
    int64_t     video_timestamp_interval_ms = 5000;
    std::string video_ffmpeg_bin_dir        = "";

    // finetune
    struct lr_opt lr;
    enum ggml_opt_optimizer_type optimizer = GGML_OPT_OPTIMIZER_TYPE_ADAMW;
    float val_split = 0.05f; // fraction of the data used for the validation set

    // embedding
    bool embedding         = false; // get only sentence embedding
    int32_t embd_normalize = 2;     // normalisation for embeddings (-1=none, 0=max absolute int16, 1=taxicab, 2=euclidean, >2=p-norm)
    std::string embd_out   = "";    // empty = default, "array" = [[],[]...], "json" = openai style, "json+" = same "json" + cosine similarity matrix
    std::string embd_sep   = "\n";  // separator of embeddings
    std::string cls_sep    = "\t";  // separator of classification sequences

    // server params
    int32_t port                = 9931;          // server listens on this network port
    bool    reuse_port          = false;         // allow multiple sockets to bind to the same port
    int32_t timeout_read        = 3600;          // http read timeout in seconds
    int32_t timeout_write       = timeout_read;  // http write timeout in seconds
    int32_t sse_ping_interval   = 30;            // SSE ping interval in seconds
    int32_t n_threads_http      = -1;    // number of threads to process HTTP requests (TODO: support threadpool)
    int32_t malloc_arena_max    = -1;    // glibc arenas at most N (mallopt M_ARENA_MAX); -1 = 8 under --mem-static, else glibc's own
    int32_t http_admit          = -1;    // [admit] -1 = gate by bytes only, N > 0 = also N requests, 0 = no gate
    int32_t http_admit_mib      = 256;   // [admit] raw bytes of the admitted requests at once
    int32_t http_wait_mib       = 512;   // [admit] raw bytes the waiting requests may hold; over it a 503
    int32_t media_store_chunks  = 64;    // [media-store] decoded media chunks held at once; 0 = no store, no cap
    int32_t media_store_mib     = 0;     // [media-store] byte cap; 0 = the chunks times the largest chunk the projector makes
    int32_t media_embd_mib      = 1024;  // [media-embd] the vision tower's rows kept on disk beside the cache tier; 0 = none
    int32_t media_embd_hot_mib  = 64;    // [media-embd] and their RAM hot set; 0 = disk only
    int32_t n_cache_reuse       = 0;     // min chunk size to reuse from the cache via KV shifting
    bool    cache_prompt        = true;  // whether to enable prompt caching
    bool    cache_idle_slots    = true;  // save and clear idle slots upon starting a new task
    bool    kv_unified_preempt  = false; // upstream KV preemption; the server here admits batches against the pool instead and does not read it
    int32_t n_ctx_checkpoints   = 32;    // max number of context checkpoints per slot
    int32_t kv_unified_per_slot = 0;     // max context per parallel slot; 0 = unset
    int32_t checkpoint_min_step = 8192;  // minimum spacing between context checkpoints
    int32_t checkpoint_max_gap  = 0;     // exponential thinning never leaves two kept checkpoints further apart than this (0 = no floor)
    // absolute placement: the schedule fallback measures from the last checkpoint, so its positions drift
    // (a chain of min_step + 1) and nothing about a conversation on disk says where a resume point sits
    int32_t checkpoint_grid     = 8192;  // take a context checkpoint at every multiple of N tokens, so a request that diverges from a restored conversation re-prefills at most N (0 = relative placement only)
    bool    checkpoint_no_sliver = false; // the schedule fallback counts from a checkpoint taken at the batch start, so a grid point does not cut a 1-token batch
    bool    checkpoint_tip_ubatch = false; // the near-end checkpoint offsets are capped by n_ubatch, not n_batch
    int32_t cache_ram_mib       = 8192;  // -1 = no limit, 0 - disable, 1 = 1 MiB, etc.
    bool    cache_ram_explicit  = false; // set by --cache-ram, decision models disable the cache otherwise
    int32_t cache_disk_mib      =  0;    // [l2-spill] level-2 disk cache limit in MiB, 0 = unlimited
    // [cache-pool] the directories this replica writes its disk cache into, one per device; repeatable. The
    // budget (--cache-tier-disk-mib) is one figure across all of them. Empty = --slot-save-path alone
    std::vector<std::string> cache_dirs;
    // [dir-caps] per entry of cache_dirs, from PATH@MIB: -1 = no cap of its own, 0 = read-only, N = MiB
    std::vector<int64_t> cache_dir_caps;
    int32_t cache_spill_seconds =  0;    // [l2-spill] spill resident cache entries to disk every N seconds (0 = only on full/exit/sleep)
    int32_t cache_active_seconds = 0;    // an entry hit within N seconds stays resident; older spills first (0 = LRU decides)
    int32_t cache_reap_seconds   = 0;    // reap spilled entries idle longer than N seconds from disk (0 = size-only)
    int32_t cache_stale_key_seconds = 3600; // remove this model's files under another key once idle this long (0 = keep)
    int32_t cache_trim_recent_min  = 30;    // [trim] the disk budget never takes a record used in the last N minutes
    int32_t cache_trim_mib_per_min = 4096;  // [trim] the disk budget trims at most N MiB a minute (0 = no bound)
    int32_t cache_trim_free_gib    = 20;    // [trim] under N GiB free on a cache filesystem the rate bound is off
    // -1 = auto: on only where a snapshot of this model can be priced, which means row groups; a whole-state
    // snapshot writes (N/wt + 1)/2 times the final state, so auto declines that form rather than pay it.
    // 0 = write-through off, which is the default: a conversation is written when it leaves its seat, not every
    // turn. Measured on a day of production (phase 1): 83.9 % of the bytes write-through wrote were never read
    int32_t cache_wt_tokens      = 0;       // min tokens past the written point before a prefill chunk is written through (-1 = auto, 0 = off)
    int32_t cache_wt_stage_mib   = 0;       // [stage-cap] the most row bytes one write-through pass walks (0 = the whole snapshot, as before)
    // the shape of the snapshot written when a conversation stops, is evicted or the server shuts down: grouped
    // writes its rows into the packs and names them - the form write-through produces, which a restore reads
    // through the row-group path - and whole writes one file holding the whole state. A conversation whose rows can
    // no longer be read back from a seat is written whole either way, so a tier holds both forms
    bool cache_record_grouped = true;
    // whether the end of a reply writes the conversation down when write-through is off: a turn followed by another
    // one would otherwise write the whole conversation twice, and what a reply end buys is a record that is there
    // when the seat is taken away later
    bool cache_write_at_reply_end = true;
    // the row-group window: with it on, a write-through snapshot writes only the groups past the seat's written
    // point and names them in its file. 256 is the window the store was designed around - one copy of a shared
    // prefix, and small enough that a divergent conversation adds a group rather than a whole state
    int32_t cache_group_tokens   = 256;
    // directories other replicas of this model write their cache into: read on a local miss, never written to.
    // --cache-tier-disk-peer, repeatable
    std::vector<std::string> cache_disk_peer;
    // a peer keeps writing after this replica listed its directory, so a miss re-lists it - at most this often,
    // in ms, because a burst of misses would otherwise stat every peer file once per request. 0 = list once, at
    // startup
    int32_t cache_peer_refresh_ms = 2000;
    // [peer-index] the most bytes the views of the peers' records may hold: a view is the index of a peer's
    // record (a hash per block of tokens, the groups it names, its paths) and the RAM budget does not see it.
    // Least recently used views are evicted past it. 0 = no cap
    int32_t cache_peer_index_mib  = 32;
    // [index-view] the same cap for the views of our own disk-only records
    int32_t cache_own_index_mib   = 64;
    // [index-view] the count cap on the views in the disk index: -1 sizes it at startup from the byte budget and
    // the worst-case entry, 0 = no count cap, N = that many views
    int32_t cache_index_entries   = -1;
    // a record names the whole window list, and the part of it a pass rewrites is the state a span cannot carry:
    // writing that with every pass is the remaining amplification. N defers the record until the rows past the
    // newest one reach N tokens; 0 = a record with every pass
    int32_t cache_record_tokens  = 0;
    // [cache-wt] a write-through record waits this many seconds before its write starts; a newer record of the
    // same conversation replaces it and restarts the clock, and an eviction or a shutdown flushes at once. 0 =
    // write immediately, which is what the tier did before the flag existed
    int32_t cache_wt_delay_s      = 0;
    // [wear] the safety net: a conversation that has been idle (no seat, no request) for N seconds and is not on
    // the disk yet is written down. 0 = off. An eviction writes when a conversation is pushed out, and this is what
    // covers one that is never pushed out and never comes back either
    int32_t cache_idle_write_seconds = 60;
    // [ram-first] the RAM tier keeps what it is given and the disk is power-loss insurance: written by a slow
    // periodic checkpointer, before a RAM eviction, and at shutdown. Batch-class conversations stay in RAM only
    bool    cache_ram_first               = false;
    int32_t cache_disk_interval_s         = 600; // interactive: a conversation unsaved this long is written
    int32_t cache_disk_batch_interval_s   = 3600; // batch: 0 = never periodically
    bool    cache_batch_drop              = false; // batch evicted from RAM: dropped (true) or written
    bool    cache_disk_batch_shutdown     = true;  // batch at graceful shutdown: written (true) or dropped
    int32_t cache_ram_min_free_mib        = 20480; // the RAM tier shrinks while MemAvailable is under this
    int32_t cache_restore_min_tokens      = 0; // an entry that resumes the request shallower than this is not restored
    bool    cache_restore_ckpt_lcp        = true; // a restore below the tip reads only the state it resumes from
    int32_t cache_batch_active_s          = 600; // a batch entry used within this is a running session
    int32_t cache_disk_mib_per_s          = 256; // periodic writes pace themselves to this; 0 = no cap
    bool    cache_disk_direct             = true; // records are written with O_DIRECT where the filesystem allows
    // [wear] how often a new checkpoint STATE may be written to the disk tier, in tokens past the deepest one the
    // conversation already has there. -1 = with every record (a hybrid model's state is one position, so a growth
    // of a few tokens makes a new one); 0 = only when the conversation is evicted; N = at most every N tokens
    int32_t cache_ckpt_tokens      = -1;
    // [cache-wt] a prefill shorter than N tokens writes no chunks: the record that follows would name rows the
    // chunk path had already appended, and a short conversation is cheaper written once. -1 = no threshold (every
    // prefill chunks, as before), 0 = never chunk, N > 0 = chunk only past N tokens
    int32_t cache_chunk_tokens    = -1;
    int32_t cache_wt_permit_mib  = 8192; // host MiB the writer may stage at once; 0 = RAM/128 clamped to 128..8192 MiB
    int32_t cache_stage_mib        = 0;     // [mover] host RAM the staged reads may hold at once (0 = a share of --cache-ram, clamped)
    int32_t cache_restore_unit_mib = 256; // read a spilled state in units of N MiB, yielding to the queue between them (0 = one read)
    // [restore-slice] install a grouped restore in slices of at most N ms of install work per loop pass, so the other
    // seats decode between them. 0 = one blocking install, as before
    int32_t restore_install_slice_ms = 0;
    int32_t restore_peer_wait_ms = 0; // [peer-wait] 0 = a peer that stops answering rolls the restore back
    int32_t restore_prefetch_mib = 0; // [row-prefetch] 0 = rows are read after the cells are granted
    int32_t mem_plan_margin_mib  = 0; // [mem-plan] MemAvailable to keep; > 0 logs the cells the pool could hold at it
    // [mem-static] every speed buffer is made once at load at its cap, prefaulted and locked; full is "not now"
    bool    mem_static           = false;
    int32_t state_arena_mib      = -1; // [mem-static] the state arena; -1 = LLAMA_STATE_BUF_ARENA_MIB
    int32_t read_buf_mib         = -1; // [mem-static] the shared group-read buffers; -1 = the readers' cap (rings x ring)
    // [mem-plan] -c from MemAvailable after the load and the fixed buffers, less the margin; -c given is a ceiling
    bool    mem_plan             = false;
    int32_t mem_plan_pools_mib   = -1; // [mem-plan] device pools grown by the first ubatches; -1 = 1280 with a GPU, else 0
    int64_t mem_plan_host_fixed  = 0;  // [mem-plan] bytes the server makes after the context, set by the server
    int64_t mem_plan_index_bytes = 0;  // [mem-plan] the disk index at its count cap x fixed entry size
    int64_t mem_plan_index_entries = 0;
    int64_t mem_plan_index_entry_bytes = 0;
    int64_t mem_plan_dev_fixed   = 0;  // [mem-plan] device bytes the server makes after the context (mmproj)
    int32_t mem_plan_kept_graph_mib = -1; // [mem-plan] host per kept graph; -1 = the meta buffer + 512 B per node
    int32_t mem_plan_graph_map_mib  = -1; // [mem-plan] per captured target graph in the device graph map; -1 = 11
    int64_t mem_plan_floor          = 0;  // [mem-plan] the MemAvailable the plan leaves, set by the plan
    int64_t mem_plan_kept_graph     = 0;  // [mem-plan] host bytes the plan counted per kept target graph
    int64_t mem_plan_graph_map      = 0;  // [mem-plan] bytes the plan counted per captured target graph
    int64_t mem_plan_dev_pools      = -1; // [mem-plan] device bytes the load-time warmup grew (the pools), -1 = not measured
    std::string mem_plan_measured;        // [mem-plan] the file of the last warm-up's measurements; empty = under --slot-save-path
    int32_t mem_plan_heap_mib       = 512; // [mem-plan] host memory the request path grows into (glibc arenas, stacks, per-request buffers); 0 = not counted
    int32_t restore_install_share = 0; // [install-share] percent of the previous loop pass a restore slice may take
    int32_t cache_spill_ckpt_mib   = 512; // spill an entry's newest checkpoint states up to N MiB per entry, so a restored conversation has a resume point below its tip (0 = metadata only)
    // [cache-trail] whether a record carries the checkpoint states the local store does not hold yet, newest first,
    // under the same byte and count caps. A conversation that hops replicas or comes back from disk otherwise keeps
    // only the newest state, and a client that rewrites the tail of its last turn then diverges below every state
    // the record left. Each state is written once, then deduped; off restores the bytes-first-record wear rule
    bool cache_carry_ckpt_trail = true;
    // [budget] whether --cache-ram may take a resume point no record gives back, from an entry whose record already
    // landed. The conversation still restores, at its tip or at the nearest depth a record names; a divergence below
    // the remaining depths then re-prefills. Off: the tier refuses the next entry instead of dropping a resume point
    bool cache_shed_unwritten_ckpt = false;
    // [host-ram] a ceiling on everything the state-buffer pool maps - the RAM tier, the slot and registry
    // checkpoints, the suspended generations' copies and the freed slabs still mapped - measured so that the number
    // is live + pooled + staging, the same figure [mem] prints. 0 = off, which is exactly today's behaviour
    int32_t host_ram_budget_mib = 0;
    // [registry-budget] a ceiling in MiB on the heap the stopped sequence records keep: prompt tokens and record
    // lists. Checkpoint state slabs are common_state_buf (the state arena or the state-buf pool), priced there and
    // not counted here. Over it the least valuable finished conversation is evicted through the prompt cache, as id
    // or cell pressure would. 0 = off
    int32_t seq_registry_mib = 256;
    // [pool-suspend] a ceiling on the host bytes the suspended generations hold: the copies the sequence registry
    // keeps for conversations off their seat, which neither --cache-ram nor --host-ram-budget-mib counts (a copy is a
    // vector, not a state buffer) and which production grows to 30-44 GiB across seven sequences. Over it the oldest
    // copy is written down and given back; if that yields nothing the copy is taken over the ceiling and never
    // refused. 0 = off, which is exactly today's behaviour
    int32_t pool_suspend_host_max_mib = 0;
    // [pool-suspend] a client can leave without the server seeing a cancel, so a host copy not resumed within this
    // many seconds is written down to the disk tier, or dropped with an error when it cannot be. 0 = never
    int32_t pool_suspend_abandon_s = 600;
    // [wear] keep a superseded record's checkpoint states for the longer record that replaced it, up to N depths,
    // newest first. A dead record is the only namer of the states it named, so they become punchable, and the
    // conversation's next record writes the same state again to name that depth (measured: 148 of 311 states written
    // in 38 min were such rewrites). The pin makes that a naming of bytes the store already holds, which costs
    // nothing, and it lets go as soon as a record names the depth itself. 0 = a state lives only while a live
    // record names it, which is what the tier did before
    int32_t cache_ckpt_trail_keep = 0;
    // [wear] when --cache-tier-ckpt-tokens says no new state is due, name the checkpoint states the store already holds
    // instead of naming none. Naming a stored state writes no bytes, so with this the interval is a write cadence
    // and not a coverage cliff: the record keeps the resume points the store has, it only stops adding new ones.
    // false = a closed gate drops the whole trail, which is what it did before the flag
    bool cache_ckpt_interval_names = true;
    // [ckpt-tier] keep only the newest checkpoint state of a live conversation (and the pinned preamble rung) in the
    // state arena; an older one goes to the checkpoint store the records already name their states in, and its arena
    // slab is given back. A cut below the newest reads the state back on demand. Off = every checkpoint state stays
    // resident, which is what the arena held before (24 x 125 MiB over 6 conversations on darwin)
    bool cache_ckpt_tier = true;
    // [wear] hold a superseded record's ROW groups for the longer record that replaced it. A whole-state snapshot
    // covers those rows inside its own file but names no window list, so the record that dies was the only namer of
    // them, the next punch takes the bytes, and the seat still writing the conversation - whose cursor names those
    // windows - re-extracts every one of them out of its own KV: the same rows written twice. N is a count of row
    // groups (windows); the list is held whole or not at all, because a hole anywhere in it restarts the whole
    // list. 0 = a row group lives only while a record names it, which is what the tier did before
    int32_t cache_wt_trail_keep = 0;
    // [wear] write the reply-end record at the conversation's tip instead of at its last whole window, and let the
    // release adopt that file instead of writing the same conversation a second time one second later. One record
    // per turn instead of two: the second one is a full state plus a trail, and it supersedes the first
    bool cache_record_at_tip = false;
    // [shard] "path": records are keyed by the model's path and mtime. "content": by the GGUF headers and sampled
    // tensor bytes (or a <model>.cache-id sidecar), so a copy at another path or mtime reads the same records.
    // Records under the path key stay readable. "portable": content plus the --shard files, without n_ctx and the
    // slot count
    std::string cache_model_key = "path";
    std::vector<int32_t> cache_key_legacy_ctx; // [shard] pool sizes whose old content keys stay readable
    // [shard] read-only record endpoints for peers, one listener per HOST:PORT (a Thunderbolt address)
    std::vector<std::string> cache_serve;
    // [shard] the endpoints also take records forwarded by a reader that restored a conversation from here
    bool cache_serve_ingest = false;
    // [shard] the URL peers are told to reach this box's records on, when that is not the listener's address (a
    // llama-cache-serve holds the public one and this server keeps the writes on loopback)
    std::string cache_serve_advertise;
    // [shard] another box's --cache-tier-serve endpoint: its records are matched on a miss and streamed into RAM
    std::vector<std::string> cache_peer_url;
    // [shard] a conversation restored from a --cache-tier-peer-url box is written by that box: this one forwards
    bool cache_peer_forward = false;
    // [shard] named checkpoint states a restore over the network fetches, deepest first (-1 = all)
    int32_t cache_peer_ckpt = 1;
    // [shard] MB/s the tier may move between boxes (0 = no cap)
    int32_t cache_peer_mbps = 0;
    // [shard] a network restore fetches the named checkpoint states at or below the request's divergence, not the deepest
    bool cache_peer_ckpt_lcp = false;
    // [shard] whole-state records (a model with no row groups) forward to their owner, release on a takeover and
    // fetch divergence-picked states like grouped ones
    bool cache_peer_whole = false;
    // [shard] a forward the owner does not take is written here instead, and this box becomes the owner
    bool cache_peer_fallback = false;
    // [wire] byte-shuffle + zstd-1 on fetches between boxes, negotiated per request (both sides)
    bool cache_wire_zstd = false;
    // [stripe] parallel range requests for one big remote read (1 = one request)
    int32_t cache_peer_streams = 1;
    int32_t cache_read_workers = 0; // [read-workers] 0 = a reader thread per pack file
    // [stripe] more URLs of a peer: "BASE,ALT[,ALT...]", BASE as given to --cache-tier-peer-url
    std::vector<std::string> cache_peer_alt;
    // [shard] forwarded rows and checkpoint states go in bodies of at most N MiB, the record in its own (0 = one body)
    int32_t cache_peer_forward_batch_mib = 0;
    // [tip] write tip records (reply-end tail, idle seated conversations) under a disk-write budget
    bool    cache_tip_records       = false;
    // [tip-resume] every record keeps one state below its tip: a request ending at the tip resumes, not re-prefills
    bool    cache_tip_resume        = true;
    int32_t cache_tip_budget_mib    = 2048;
    int32_t cache_tip_window_s      = 600;
    float   cache_tip_mib_per_token = 0.0f;
    int32_t cache_tip_idle_s        = 30;
    // [wear] a conversation the disk already covers is released with only the rows past its record, and nothing at
    // all when the record is as long. Off: every release copies the state whole however much of it is already on
    // disk, and the tier writes that whole copy out again when it evicts it
    bool cache_covered_release = true;
    // [wear] a state that left its seat is split into the row groups a seat would write, deduped against the packs,
    // instead of being written whole. Off: the whole state, as before
    bool cache_spill_grouped = true;
    // [near-superseded] how much of an older record's own tokens a longer record of the same conversation must
    // cover for the older one to be a stale depth of it: letibot re-tokenizes the reply it re-sends, so turn N's
    // record shares 99% of its tokens with turn N+1's and is not a prefix of it, and an exact-prefix test found
    // 0-2 superseded records among 496 files (814 GiB) while the budget had no room for other conversations.
    // A restore of the older record's prompt still runs, from the longer one, and re-prefills only its tail.
    // 0 = off: only exact prefixes are superseded, which is what the tier did before this
    int32_t cache_near_superseded_pct = 0;
    // [near-superseded] and at least this many of the older record's tokens must be covered, so two short prompts
    // that happen to begin alike are not one conversation. 0 = no floor
    int32_t cache_near_superseded_min_tokens = 1024;
    // [near-superseded] say what the rule would reap from --cache-tier-dir and exit, without unlinking or opening
    // anything for writing: the dry run for a box that has the files but not the disk
    bool cache_near_superseded_report = false;
    // [respell] where a returning prompt diverges inside the reply the record already carries, but the detokenized
    // bytes of the two spellings are equal, keep the cached tokens and tokenize only what is past them. The prompt
    // then extends the record instead of branching off it, which is what makes the next record supersede it. Off:
    // the prompt is used as the client sent it, and a divergence inside the reply leaves a record nobody reads
    bool cache_respell = false;
    // [respell] a take may cross a control token the re-sent prompt spells with the same token, see
    // --cache-tier-respell-control. Off: the whole take is refused the moment the run holds any control token,
    // which is every reply bounded by its turn markers
    bool cache_respell_control = false;
    // [wear] keep the newest prompt-end and reply-end state in host RAM and write it only when the conversation
    // leaves RAM (an eviction, --cache-tier-idle-write-seconds, an unload or a shutdown). Agent turns arrive seconds
    // apart, so most of those states are superseded before anything reads them. Off: one record per turn.
    // A crash loses the states still held in RAM: one --cache-tier-ckpt-tokens interval per conversation that already has
    // a record, and everything of one that has not written its first yet
    bool cache_hold_tip = false;
    // [preamble] take and pin a context checkpoint at the first user turn's start - the end of the system/tools
    // preamble a client re-sends with every conversation. It is the deepest state a conversation has, so a request
    // that shares only the preamble (a compaction, a new thread on the same prompt) resumes there instead of
    // re-prefilling it. Off: no such checkpoint, and the grid/min-step placement alone
    bool cache_pin_preamble = true;
    // [cache-ladder] whether the pressure rung that sheds RAM leaves the entry its MTP draft state. The draft is not
    // a copy of anything the server can rebuild from the tokens that follow it, so an entry that gives it up writes a
    // record that cannot restore a seat able to speculate. Off restores the old rung, for a box that must have the RAM
    bool cache_degrade_keep_draft = true;
    // [state-dtype] see common_cache_state_dtype above. The attention rows are left alone - they are already the
    // record's smaller half
    common_cache_state_dtype cache_state_dtype = COMMON_CACHE_STATE_DTYPE_F32;

    // [state-buf-pool] freed state-buffer slabs stay mapped and mlocked for reuse, so a box under memory pressure
    // sees RSS that no tier owns (measured on darwin@0: 14.8 GiB pooled against 21.4 GiB in use). 0 = off, which
    // is what the pool did before these flags
    int32_t state_buf_pool_max_mib = 0;  // pooled bytes above N MiB are unmapped back to the OS
    int32_t slots_live_ms          = 0;  // [fast-read] rebuild the /slots fallback snapshot at most every N ms, 0 = every pass
    int32_t state_buf_pool_idle_s  = 300; // a slab untouched for N seconds is unmapped whatever the cap
    std::string cache_disk_path;             // --cache-disk: upstream disk prompt cache directory, empty = disabled
    int32_t cache_disk_max_size_mib = -1;       // -1 = no limit
    int32_t cache_disk_min_tokens = 1024;          // shorter prompts are not saved to disk

    // llama-connect params
    bool        server_connect      = false;
    std::string server_connect_code = "";

    // after this many generated tokens a slot yields to waiting work, snapshotting its state so it
    // resumes identically. 0 = disabled (run-to-completion)
    int32_t slot_quantum = 0;
    bool    drop_cut_calls = false; // [cut-call] a whole reply drops a tool call whose arguments do not parse; see --drop-cut-calls
    int32_t prefill_short  = 0;     // [prefill-short] a prompt with at most this many tokens left is never held back for decode; see --prefill-short
    bool    defer_wake_all = false;
    bool    seq_relocate   = false; // [seq-relocate] a returning conversation on an id that splits the running set moves to one that keeps it; see --seq-relocate
    bool    seq_pack_all   = false; // [seq-pack-all] any seating that splits the running ids moves the task beside them; see --seq-pack-all
    bool    seq_pack       = false; // [seq-pack] a new conversation takes the id that keeps the running ids consecutive; see --seq-pack // a finished disk read re-offers every deferred task, not one; see --defer-wake-all

    // a suspended task waiting longer than this resumes even when new work is still queued
    int32_t slot_resume_after_ms = 30000;
    bool    pool_resume_draft_drop = true; // [resume] a state whose draft half cannot be paid for comes back as the conversation without drafting; see --pool-resume-draft-drop
    bool    slot_deadline_preempt = false; // [deadline] past --slot-resume-after, take a seat/id/room from a running generation; see --slot-deadline-preempt
    int32_t decode_per_prefill    = 0;     // [ratio] decode-only batches between two prefill batches while both exist (0 = merge them, the old greedy loop); see --decode-per-prefill
    int32_t prefill_chunk         = 0;     // [chunk] tokens of one prompt this server evaluates in one batch while another slot is generating (0 = the whole n_batch); see --prefill-chunk
    bool    prefill_fair          = false; // [chunk] a capped prefill pass goes to the prompt that has gone longest without one, not to the first slot; see --prefill-fair
    int32_t prefill_order_policy  = 0;     // [srf] who spends a capped prefill pass: 0 = rotate by wait, 1 = shortest remaining first; see --prefill-order
    int32_t prefill_max_wait_ms   = 2000;  // [srf] a prompt that has gone this long without a chunk goes next whatever its length; 0 = no bound; superseded by --prefill-max-wait-passes when that is set
    int32_t prefill_max_wait_passes = -1;  // [srf] a prompt passed over this many capped prefill passes goes next whatever its length; 0 = no bound, -1 = unset (the ms bound rules); see --prefill-max-wait-passes
    bool    prefill_priority       = false; // [priority] the capped prefill pass goes to the lowest (class, key): interactive before batch; see --prefill-priority
    int32_t prefill_priority_max_passes = 16; // [priority] a batch prompt passed over this many capped passes ranks as interactive for the next one, then ages again; see --prefill-priority-max-passes
    int32_t decode_per_prefill_interactive = -1; // [priority] decode-only batches between prefill batches while a batch prompt holds the pass (default 2*--decode-per-prefill); -1 = unset; see --decode-per-prefill-interactive
    int32_t decode_per_prefill_batch       = -1; // [priority] decode-only batches while an interactive prompt holds the pass and only batch slots generate (default max(1, d/4)); -1 = unset; see --decode-per-prefill-batch
    // [rt-sched] soft-realtime decode: deep or background work sits out steps while an interactive sequence is behind
    // its rate; see --rt-sched
    bool    rt_sched          = false;
    float   rt_itl_ms         = 20.0f;
    float   rt_bg_share       = 0.2f;
    float   rt_split_ratio    = 2.0f;
    int32_t rt_burst          = 8;
    int32_t rt_deep_min       = 16384;
    int32_t rt_bg_chunk       = 0;
    int32_t prefill_yield_layers  = 0;     // [layer-yield] a prefill ubatch pauses after every N layers to step the generating slots; see --prefill-yield-layers
    int32_t prefill_yield_min     = 256;   // [layer-yield] smallest prefill ubatch that pauses; see --prefill-yield-min
    int32_t decode_share_ms       = 0;     // [ratio] ms of forward time the generating slots get between two prefill passes; 0 = off, --decode-per-prefill counts batches instead; see --decode-share-ms
    int32_t slot_defer_aging_ms   = 2000;  // [admission] a deferred task that has waited this long outranks every state in the deferred queue; see --slot-defer-aging
    bool    slot_defer_rank      = false; // [admission] order deferred tasks by the depth their conversation would resume from; off = arrival order; see --slot-defer-rank

    std::string public_path   = "";                                                                         // NOLINT
    std::string api_prefix    = "";                                                                         // NOLINT
    std::string chat_template = "";                                                                         // NOLINT
    std::vector<std::string> hostnames = {"127.0.0.1"};
    bool use_jinja = true;                                                                                  // NOLINT

    // server CORS params
    std::string cors_origins = "*";
    std::string cors_methods = "GET, POST, DELETE, OPTIONS";
    std::string cors_headers = "*";
    bool cors_credentials = true;
    bool cors_origins_explicit = false; // for --agent option

    bool enable_chat_template = true;
    bool prompt_hints = false; // off: it changes the prompt text, and so every cached prefix of such a request
    bool force_pure_content_parser = false;
    common_reasoning_format reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
    int enable_reasoning = -1; // -1 = auto, 0 = disable, 1 = enable
    bool prefill_assistant = true; // if true, any trailing assistant message will be prefilled into the response
    bool chat_input_special = true; // if false, special tokens in user input are tokenized as plain text
    bool tool_grammar_lazy = false; // hand the tool grammar to the sampler lazily: it masks only once a tool call starts
    bool tool_none_strip   = false; // [tool-none-strip] tool_choice=none drops tool-call blocks from the reply; see --tool-none-strip
    int sleep_idle_seconds = -1;   // if >0, server will sleep after this many seconds of idle time
    bool sleep_on_ram_pressure = false; // the idle sleep is also gated on the prompt cache being near --cache-ram
    common_drain_mode drain_mode = COMMON_DRAIN_SHADOW; // [drain] what SIGTERM does while requests run, see --drain-mode
    int32_t drain_ms = 120000;     // [drain] how long a draining server waits for its running requests, see --drain-ms

    std::vector<std::string> api_keys;

    std::string ssl_file_key  = "";                                                                         // NOLINT
    std::string ssl_file_cert = "";                                                                         // NOLINT

    std::map<std::string, std::string> default_template_kwargs;
    bool preserve_reasoning_specified = false;

    // CLI params
    std::string server_base; // if set, connect to this server instead of starting a new one

    // UI configs
    bool ui = true;
    bool ui_mcp_proxy = false;
    bool ui_mcp_proxy_allow_private_urls = false; // allow the MCP CORS proxy to reach local or private addresses
    std::string ui_config_json;

    // "advanced" endpoints are disabled by default for better security
    bool endpoint_slots   = true;
    bool    delta_turns     = true;  // [delta] previous_response_id + new messages, docs/delta-turns.md
    int32_t delta_turns_mib = 512;
    // [delta-peer] an id this box does not hold is asked of the --cache-tier-peer-url boxes, which write its state;
    // the request waits while a peer is writing it or still running its turn, at most N ms (0 = off)
    int32_t delta_peer_wait_ms = 600000;
    // [delta-durable] the final event that hands out a turn's id waits until the turn's record is on a disk; past N ms
    // it goes without the id and the next turn is a full request. Off by default: RAM first, disk is power-loss
    // insurance and a graceful stop flushes every seat (0 = the id goes at once)
    int32_t delta_durable_ms = 0;
    // [delta-durable] a ceiling in MiB on the finals held until their record lands: past it a final goes at once
    // without its id, as it does when the time bound expires. 0 = hold nothing
    int32_t delta_hold_mib = 64;
    bool endpoint_props   = false; // only control POST requests, not GET
    bool endpoint_metrics = false;

    // [sched] observation only: EXPLAIN records, the statistics collector and the shadow cost model; see --sched-explain
    int32_t sched_explain     = 0;     // ring size, 0 = off
    bool    sched_explain_log = false; // one log line per record
    bool    sched_stats       = false; // measured rates per shape, at /sched/stats and /metrics
    bool    sched_shadow      = false; // what the cost model would choose, beside each decision
    bool    sched_priced_pause = false; // [priced-pause] a cell-waiting head may pause a running generation past its priced bound

    // enable built-in tools
    std::vector<std::string> server_tools;
    std::string server_tools_runtime;
    bool server_tools_allow_unauth = false; // allow tools/MCP on a non-loopback address without API key

    // MCP server configs (Cursor-compatible JSON)
    std::string mcp_servers_config;   // path to JSON file with MCP server definitions
    std::string mcp_servers_json;     // inline JSON with MCP server definitions

    // router server configs
    std::string models_dir    = "";     // directory containing models for the router server
    std::string models_preset = "";     // directory containing model presets for the router server
    int models_max = 4;                 // maximum number of models to load simultaneously
    int models_memory_margin = 0;       // MiB of device memory to keep free when loading models (0 = no memory accounting)
    bool models_autoload = true;        // automatically load models when requested via the router server
    std::string models_preset_hf = "";  // show a warning about remote presets on router loaded (if not empty)
    std::string service_sock     = "";  // router: UNIX socket of the service API, empty = disabled

    bool log_json = false;

    std::string slot_save_path;
    std::string media_path; // path to directory for loading media files
    bool media_allow_private_urls = false; // allow http(s) media URLs on local or private addresses

    float slot_prompt_similarity = 0.1f;

    // batched-bench params
    bool is_pp_shared   = false;
    bool is_tg_separate = false;

    std::vector<int32_t> n_pp;
    std::vector<int32_t> n_tg;
    std::vector<int32_t> n_pl;

    // retrieval params
    std::vector<std::string> context_files; // context files to embed

    int32_t chunk_size = 64; // chunk size for context embedding

    std::string chunk_separator = "\n"; // chunk separator for context embedding

    // passkey params
    int32_t n_junk = 250; // number of times to repeat the junk text
    int32_t i_pos  = -1;  // position of the passkey in the junk text

    // imatrix params
    int32_t n_out_freq     = 10; // output the imatrix every n_out_freq iterations
    int32_t n_save_freq    =  0; // save the imatrix every n_save_freq iterations
    int32_t i_chunk        =  0; // start processing from this chunk
    int8_t  imat_dat       =  0; // whether the legacy imatrix.dat format should be output (gguf <= 0 < dat)
    int32_t n_probe_chunks =  2; // chunks the dkl probe scores per tensor

    bool process_output         = false; // collect data for the output tensor
    bool compute_ppl            = true;  // whether to compute perplexity
    bool show_statistics        = false; // show imatrix statistics per tensor
    bool activation_statistics  = false; // generate data to calculate activation based statistics
    bool parse_special          = false; // whether to parse special tokens during imatrix tokenization
    bool dkl_probe              = false; // measure the degrade-one delta-KL of each tensor

    // cvector-generator params
    int n_pca_batch = 100;
    int n_pca_iterations = 1000;
    dimre_method cvector_dimre_method = DIMRE_METHOD_PCA;
    std::string cvector_positive_file = "tools/cvector-generator/positive.txt";
    std::string cvector_negative_file = "tools/cvector-generator/negative.txt";

    bool spm_infill = false; // suffix/prefix/middle pattern for infill

    // batched-bench params
    bool batched_bench_output_jsonl = false;

    // tokenize params
    bool tokenize_ids        = false; // if true, only print the token IDs
    bool tokenize_stdin      = false; // if true, read the prompt from stdin
    bool tokenize_no_bos     = false; // if true, do not add the BOS token
    bool tokenize_show_count = false; // if true, print the total token count

    // common params
    std::string out_file; // output filename for all example programs
    // optional callback for model loading progress and cancellation:
    // called with a progress value between 0.0 and 1.0.
    // return false from callback to abort model loading or true to continue
    llama_progress_callback load_progress_callback = NULL;
    void *                  load_progress_callback_user_data = NULL;
    bool no_alloc = false; // Don't allocate model buffers

    // TTS params
    std::string tts_lang = "";
    std::string tts_voice = "";
    std::string tts_speaker_file = "";
    std::string tts_speaker_text = "";

    bool is_gen_docs = false; // whether we are running inside llama-gen-docs
};

// call once at the start of a program if it uses libcommon
// initializes the logging system and prints info about the build
void common_init();

void common_params_print_info(const common_params & params, bool print_devices = true);
std::string common_params_get_system_info(const common_params & params);

bool parse_cpu_range(const std::string & range, bool(&boolmask)[GGML_MAX_N_THREADS]);
bool parse_cpu_mask(const std::string & mask, bool(&boolmask)[GGML_MAX_N_THREADS]);
void postprocess_cpu_params(common_cpu_params & cpuparams, const common_cpu_params * role_model = nullptr);
bool set_process_priority(enum ggml_sched_priority prio);

//
// String utils
//

#ifdef __GNUC__
#    if defined(__MINGW32__) && !defined(__clang__)
#        define LLAMA_COMMON_ATTRIBUTE_FORMAT(...) __attribute__((format(gnu_printf, __VA_ARGS__)))
#    else
#        define LLAMA_COMMON_ATTRIBUTE_FORMAT(...) __attribute__((format(printf, __VA_ARGS__)))
#    endif
#else
#    define LLAMA_COMMON_ATTRIBUTE_FORMAT(...)
#endif

LLAMA_COMMON_ATTRIBUTE_FORMAT(1, 2)
std::string string_format(const char * fmt, ...);

std::string string_strip(const std::string & str);
std::string string_get_sortable_timestamp();
std::string string_lcs(std::string_view a, std::string_view b);

std::string string_join(const std::vector<std::string> & values, const std::string & separator);
std::vector<std::string> string_split(const std::string & str, const std::string & delimiter);
std::string string_repeat(const std::string & str, size_t n);

void string_replace_all(std::string & s, const std::string & search, const std::string & replace);

std::string regex_escape(const std::string & s);

template<class T>
static std::vector<T> string_split(const std::string & str, char delim) {
    static_assert(!std::is_same<T, std::string>::value, "Please use the specialized version for std::string");
    std::vector<T> values;
    std::istringstream str_stream(str);
    std::string token;
    while (std::getline(str_stream, token, delim)) {
        T value;
        std::istringstream token_stream(token);
        if (!(token_stream >> value)) {
            throw std::invalid_argument("invalid value: \"" + token + "\"");
        }
        values.push_back(value);
    }
    return values;
}

template<>
inline std::vector<std::string> string_split<std::string>(const std::string & str, char delim)
{
    std::vector<std::string> parts;
    size_t begin_pos = 0;
    size_t delim_pos = str.find(delim);
    while (delim_pos != std::string::npos) {
        std::string part = str.substr(begin_pos, delim_pos - begin_pos);
        parts.emplace_back(part);
        begin_pos = delim_pos + 1;
        delim_pos = str.find(delim, begin_pos);
    }
    parts.emplace_back(str.substr(begin_pos));
    return parts;
}

// remove when moving to c++20
inline bool string_starts_with(std::string_view str, std::string_view prefix) {
    return str.size() >= prefix.size() &&
           str.compare(0, prefix.size(), prefix) == 0;
}

// remove when moving to c++20
inline bool string_starts_with(std::string_view str, char prefix) {
    return !str.empty() && str.front() == prefix;
}

// remove when moving to c++20
inline bool string_ends_with(std::string_view str, std::string_view suffix) {
    return str.size() >= suffix.size() &&
           str.compare(str.size() - suffix.size(), suffix.size(), suffix) == 0;
}

inline bool string_remove_suffix(std::string & str, std::string_view suffix) {
    if (string_ends_with(str, suffix)) {
        str.resize(str.size() - suffix.size());
        return true;
    }
    return false;
}

inline size_t string_find_partial_stop(std::string_view str, std::string_view stop) {
    if (!str.empty() && !stop.empty()) {
        const size_t max_len = std::min(str.size(), stop.size());
        const char last_char = str.back();
        for (size_t len = max_len; len > 0; --len) {
            if (stop[len - 1] == last_char) {
                if (string_ends_with(str, stop.substr(0, len))) {
                    return str.size() - len;
                }
            }
        }
    }
    return std::string::npos;
}

bool string_parse_kv_override(const char * data, std::vector<llama_model_kv_override> & overrides);
void string_process_escapes(std::string & input);

std::string string_from(bool value);
std::string string_from(const std::vector<int> & values);
std::string string_from(const struct llama_context * ctx, const std::vector<llama_token> & tokens);

bool glob_match(const std::string & pattern, const std::string & str);

//
// Unicode utils
//

#ifdef _WIN32
std::string wstring_to_utf8(const std::wstring & str);
#endif

//
// Environment utils
//

// portable environment access, an unset variable reads as an empty string
// and setting an empty value unsets the variable
std::string common_get_env(const std::string & name);
void        common_set_env(const std::string & name, const std::string & value);

//
// Filesystem utils
//

bool fs_validate_filename(const std::string & filename, bool allow_subdirs = false);
bool fs_is_directory(const std::string & path);

// some old libstdc++ versions don't follow symlinks here, so adding a trailing "/" fixes it: https://gcc.gnu.org/bugzilla/show_bug.cgi?id=101510
inline bool common_create_directories(const std::filesystem::path & path, std::error_code & ec) {
#if defined(__linux__)
    return std::filesystem::create_directories(path / "", ec);
#else
    return std::filesystem::create_directories(path, ec);
#endif
}

std::filesystem::path fs_get_cache_directory();
std::filesystem::path fs_get_cache_file(const std::string & filename);
// what the user edits: ${XDG_CONFIG_HOME:-~/.config}/llama (%APPDATA%\llama on windows)
std::filesystem::path fs_get_config_directory();
// the config directory of older builds, to migrate from: ${XDG_CONFIG_HOME:-~/.config}/llama.cpp (%APPDATA%\llama.cpp on windows)
std::filesystem::path fs_get_legacy_config_directory();
// what llama writes on its own: $LLAMA_HOME, else ~/.llama (%LOCALAPPDATA%\llama on windows)
std::filesystem::path fs_get_data_directory();

// owner_only: other users cannot read the file (no effect on windows)
void fs_write_atomic(const std::filesystem::path & path, const std::string & data, bool owner_only = false);

//
// TTY utils
//

// Auto-detect if colors can be enabled based on terminal and environment
bool tty_can_use_colors();
bool tty_enable_ansi(); // false when stdout or stderr is a console that cannot render ANSI sequences

// Check if the given file is attached to a terminal
bool common_is_tty(FILE * file);

//
// Model utils
//

struct common_sampler;

// typed decision models, see "<arch>.decision.type" in the model metadata
enum common_decision_type {
    COMMON_DECISION_TYPE_NONE,    // not a decision model
    COMMON_DECISION_TYPE_OPENJEV, // logits of one label token per option, read at the last prompt token
    COMMON_DECISION_TYPE_LEV,     // same as openjev, noul is read from a rating scale
    COMMON_DECISION_TYPE_KEV,     // dot product of the hidden states of the last token and of one end token per option
    COMMON_DECISION_TYPE_NIMBLE,  // same as openjev, the prompt lists all the questions of the request
    COMMON_DECISION_TYPE_LAYA,    // score of one marker token per option, read from the embeddings output
    COMMON_DECISION_TYPE_CLEF,    // all questions in one prompt, score of option i read from the embeddings output at row i
    COMMON_DECISION_TYPE_PPLX_DECIDER, // same as openjev, label codes of 1 or 2 letters
    COMMON_DECISION_TYPE_VLLM_DECISION2, // score of each option read from the embeddings output, the options of a question are marked in the batch
    COMMON_DECISION_TYPE_VLLM_D3, // same as pplx-decider, non-causal attention
    COMMON_DECISION_TYPE_LFM2_D1, // same as openjev, the labels depend on the question type
    COMMON_DECISION_TYPE_LFM2_D1_OMNI, // same as laya, other prompt layout
    COMMON_DECISION_TYPE_GRANITE_SWITCH, // same as openjev, run by the decision aLoRA of granite switch
    COMMON_DECISION_TYPE_H2O_LIGHTNING, // same as openjev, the labels are read after an answer prefill
    COMMON_DECISION_TYPE_MINICPM_OCR_JEV, // one score per class, the pooled embeddings output of the last token
    COMMON_DECISION_TYPE_LFM3_D1,       // same as lfm2-d1, non-causal, label codes A..Z then AA, AB..
    COMMON_DECISION_TYPE_LFM3_D1_OMNI,  // same as lfm3-d1
    COMMON_DECISION_TYPE_CLEF_OMNI,     // same as clef, with audio input and no video input
    COMMON_DECISION_TYPE_NEMOTRON_DECISION, // option logits at the final mask of a bidirectional read
    COMMON_DECISION_TYPE_UNKNOWN, // a decision model of a type that is not supported
};

// lfm3-d1: max questions packed in one prompt, and max positions their answers are read at
#define COMMON_DECISION_LFM3_D1_SET_SIZE    16
#define COMMON_DECISION_LFM3_D1_MAX_OUTPUTS 256

common_decision_type common_get_decision_type(const struct llama_model * model);

// metadata of a GGUF file, read without loading the model
struct common_gguf_info {
    common_decision_type decision_type = COMMON_DECISION_TYPE_UNKNOWN; // UNKNOWN if the file is missing, unreadable, or invalid
    uint32_t             n_ctx_train   = 0;                            // 0 if unknown
    bool                 has_chat_tmpl = false;                        // has the default tokenizer.chat_template
    bool                 is_enc_dec    = false;                        // encoder-decoder model, it has a decoder start token
};

common_gguf_info common_get_gguf_info(const std::string & fname);

// note: defines the model, context, samplers, ets. lifetimes
struct common_init_result {
    common_init_result(common_params & params, bool model_only = false);
    ~common_init_result();

    llama_model * model();
    llama_context * context();

    common_sampler * sampler(llama_seq_id seq_id);
    void reset_samplers();

    std::vector<llama_adapter_lora_ptr> & lora();

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using common_init_result_ptr = std::unique_ptr<common_init_result>;

common_init_result_ptr common_init_from_params(common_params & params, bool model_only = false);

// [mem-static] decode each {n_tokens, n_outputs} shape reps times on seq_id and remove the sequence again (from
// ctx_also's memory too), so the graphs kept by shape and the device graphs captured for them are made now.
// Returns the shapes whose decode failed
int32_t common_warm_graphs(llama_context * ctx, llama_seq_id seq_id, const std::vector<std::pair<int32_t, int32_t>> & shapes,
                           int32_t reps, llama_context * ctx_also = nullptr);

struct llama_model_params   common_model_params_to_llama  (      common_params & params);
void                        common_build_tp_devices       (      common_params & params); // fills tp_devices from tp_groups
struct llama_context_params common_context_params_to_llama(const common_params & params);

// --moe-cache-fit: pick the MoE cache params that the user did not set (experts in the CPU, cache size, load mode, threads, ubatch)
// from the free memory and the CPUs, no-op if params.moe_cache_fit is false
void common_moe_cache_fit(common_params & params);

// apply --fit to mparams and cparams, no-op if params.fit_params is false
void common_fit_apply(common_params & params, struct llama_model_params & mparams, struct llama_context_params & cparams);

struct llama_model * common_model_load(const std::vector<std::string> & paths, const struct llama_model_params & mparams);

// clear LoRA adapters from context, then apply new list of adapters
void common_set_adapter_lora(struct llama_context * ctx, std::vector<common_adapter_lora_info> & lora);

// model endpoint from env
std::string common_get_model_endpoint();

// for testing purposes
char * common_get_model_or_exit(int, char*[]);

//
// Threadpool utils
//

struct ggml_threadpool_params ggml_threadpool_params_from_cpu_params(const common_cpu_params & params);

struct common_threadpools {
    common_threadpools() = default;
    ~common_threadpools();

    common_threadpools(const common_threadpools &) = delete;
    common_threadpools & operator=(const common_threadpools &) = delete;

    void init(llama_context * ctx, const common_params & params);

private:
    ggml_threadpool * threadpool       = nullptr;
    ggml_threadpool * threadpool_batch = nullptr;

    decltype(ggml_threadpool_free) * free_fn = nullptr;
};

//
// Context utils
//

enum common_context_seq_rm_type {
    COMMON_CONTEXT_SEQ_RM_TYPE_NO           = 0, // seq_rm not supported (e.g. no memory module)
    COMMON_CONTEXT_SEQ_RM_TYPE_PART         = 1, // can seq_rm partial sequences
    COMMON_CONTEXT_SEQ_RM_TYPE_FULL         = 2, // can seq_rm full sequences only
    COMMON_CONTEXT_SEQ_RM_TYPE_RS = 3, // can seq_rm partial sequences, bounded by n_rs_seq
};

// check if the llama_context can remove sequences
// note: clears the memory of the context
common_context_seq_rm_type common_context_can_seq_rm(llama_context * ctx);

struct common_memory {
    llama_context * ctx_tgt = nullptr;
    llama_context * ctx_dft = nullptr;

    void init(llama_context * ctx_tgt, llama_context * ctx_dft = nullptr);

    // aborts execution on failure
    void seq_rm (llama_seq_id seq_id, llama_pos p0, llama_pos p1) const;
    void seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos delta) const;
    void seq_cp (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) const;
};

//
// Batch utils
//

// wrapper around llama_batch_ext that provide getter functions for downstream code
// entries can exceed n_batch, use get_sub_batch() to decode them in chunks
struct common_batch {
    struct embd_source {
        virtual ~embd_source() = default;
        virtual int32_t transfer(llama_batch_ext * dst, llama_seq_id seq_id, int32_t offset, int32_t n) const = 0;
    };

    struct token {
        llama_token  id;
        std::array<llama_pos, GGML_MROPE_SECTIONS> pos; // only pos[0] is used for text tokens
        llama_seq_id seq_id; // the first sequence id, see add_seq()
        bool         output;
        llama_embd   embd; // non-owning view of the data passed to add_embd()/set_embd(), data == NULL if none
        llama_embd   state; // non-owning view of the data passed to set_embd_state(), data == NULL if none
        std::vector<llama_seq_id> seq_ids_extra; // see add_seq()
        int32_t      span = 0; // see llama_batch_ext_set_pool_span()
        int32_t      span_type = 0; // see llama_batch_ext_set_pool_span_type()
        int32_t      attn_scope = 0; // see llama_batch_ext_set_attn_scope()
        int32_t      embd_row = -1; // see add_embd_row(), -1 if none
        int32_t      state_row = -1; // see set_embd_state_row(), -1 if none
        const embd_source * source = nullptr;
        int32_t source_row = 0;
    };

    std::vector<token> tokens; // mirror of the entries, tokens[i] describes batch index i
    llama_batch_ext_ptr batch;

    int32_t n_pos = 1; // positions per embedding entry, GGML_MROPE_SECTIONS for MROPE/IMROPE

    common_batch() = default;
    common_batch(struct llama_context * ctx);

    llama_batch_ext * get() { return get_sub_batch(0, size()); }

    // render entries [off, off + n) into batch, the result is overwritten by the next call
    llama_batch_ext * get_sub_batch(int32_t off, int32_t n);

    // content type of the batch, all entries carry the same combination
    bool has_token() const { return !tokens.empty() && tokens[0].id != LLAMA_TOKEN_NULL; }
    bool has_embd () const { return !tokens.empty() && (tokens[0].embd.data || tokens[0].source); }

    void clear();

    // returns the batch index
    int32_t add(llama_token id, llama_pos pos, llama_seq_id seq_id, bool output);

    // same, with the entry shared by all seq_ids (must not be empty)
    int32_t add(llama_token id, llama_pos pos, const std::vector<llama_seq_id> & seq_ids, bool output);

    // add the entry at idx to another sequence, tokens[idx].seq_id keeps the first one
    bool add_seq(int32_t idx, llama_seq_id seq_id);

    bool set_output(int32_t idx, bool value);

    // attach a token embedding to the entry at idx, can only be set once per entry
    bool set_embd(int32_t idx, llama_embd embd);

    // attach a state embedding (e.g. the target hidden state for MTP) to the entry at idx, can only be set once per entry
    bool set_embd_state(int32_t idx, llama_embd state);

    // the state of entry idx is row `row` of the h_nextn device buffer of the state source context, see llama_set_ctx_state_src()
    bool set_embd_state_row(int32_t idx, int32_t row);

    // add an embedding-only entry (no token id)
    // pos points to n_pos positions
    int32_t add_embd(llama_embd embd, const llama_pos * pos, llama_seq_id seq_id, bool output);
    int32_t add_embd(const embd_source & source, int32_t row, size_t width, const llama_pos * pos, llama_seq_id seq_id, bool output);

    // add an entry whose embedding is row `row` of the layer input device buffer of the context's ctx_other
    // pos points to n_pos positions
    int32_t add_embd_row(int32_t row, const llama_pos * pos, llama_seq_id seq_id, bool output);

    int32_t size() const { return (int32_t) tokens.size(); }
};

// create a single-sequence batch from a list of tokens
// positions continue from the memory, last token always have output_logits set to true
common_batch common_batch_get_one(struct llama_context * ctx, const llama_token * tokens, int32_t n_tokens);
common_batch common_batch_get_one(struct llama_context * ctx, const llama_tokens & tokens);

// decodes a single batch of tokens for a prompt and manages session tokens
//
// Note: We save state before the last token so that we can replay it to ensure
// compatibility with all memory types. Recurrent/hybrid models cannot remove
// tokens from memory, so this approach works across all model architectures.
bool common_prompt_batch_decode(
              struct llama_context * ctx,
                const llama_tokens & all_tokens,
                               int   n_new,
                               int & n_past,
                               int   n_batch,
                  std::string_view   state_path,
                              bool   save_state);

// replays the last token after loading state to regenerate logits
// used after loading session state to ensure the sampling context has valid logits
bool common_replay_last_token(struct llama_context * ctx, llama_token last_token, int32_t pos);

//
// Vocab utils
//

// tokenizes a string into a vector of tokens
// should work similar to Python's `tokenizer.encode`
std::vector<llama_token> common_tokenize(
  const struct llama_context * ctx,
           const std::string & text,
                        bool   add_special,
                        bool   parse_special = false);

std::vector<llama_token> common_tokenize(
    const struct llama_vocab * vocab,
           const std::string & text,
                        bool   add_special,
                        bool   parse_special = false);

// tokenizes a token into a piece, optionally renders special/control tokens
// should work similar to Python's `tokenizer.id_to_piece`
std::string common_token_to_piece(
        const struct llama_context * ctx,
                       llama_token   token,
                       bool          special = true);

std::string common_token_to_piece(
          const struct llama_vocab * vocab,
                       llama_token   token,
                       bool          special = true);

// detokenizes a vector of tokens into a string
// should work similar to Python's `tokenizer.decode`
// optionally renders special/control tokens
std::string common_detokenize(
            const struct llama_context * ctx,
        const std::vector<llama_token> & tokens,
                                  bool   special = true);

std::string common_detokenize(
              const struct llama_vocab * vocab,
        const std::vector<llama_token> & tokens,
                                  bool   special = true);

//
// Embedding utils
//

// TODO: replace embd_norm with an enum
void common_embd_normalize(const float * inp, float * out, int n, int embd_norm);

float common_embd_similarity_cos(const float * embd1, const float * embd2, int n);

//
// Control vector utils
//

struct common_control_vector_data {
    int n_embd;

    // stores data for layers [1, n_layer] where n_layer = data.size() / n_embd
    std::vector<float> data;
};

struct common_control_vector_load_info {
    float strength;

    std::string fname;
};

// Load control vectors, scale each by strength, and add them together.
// Direction layer indices must be in [1, n_layer].
// On error, returns {-1, empty}
common_control_vector_data common_control_vector_load(const std::vector<common_control_vector_load_info> & load_infos, int32_t n_layer);

//
// Split utils
//

namespace {

const char * const LLM_KV_SPLIT_NO            = "split.no";
const char * const LLM_KV_SPLIT_COUNT         = "split.count";
const char * const LLM_KV_SPLIT_TENSORS_COUNT = "split.tensors.count";

}

//
// FFN offload utils
//

const char * const LLM_FFN_EXPS_REGEX = "\\.ffn_(up|down|gate|gate_up)_(ch|)exps";

const char * const LLM_FFN_DENSE_REGEX = "\\.ffn_(up|down|gate)\\.";

inline std::string llm_ffn_block_regex(int idx, const char * ffn_regex) {
    return string_format("blk\\.%d%s", idx, ffn_regex);
}

inline llama_model_tensor_buft_override llm_ffn_exps_cpu_override() {
    return { LLM_FFN_EXPS_REGEX, ggml_backend_cpu_buffer_type() };
}

inline void llm_add_n_cpu_ffn_overrides(int n, const char * ffn_regex, std::vector<llama_model_tensor_buft_override> & overrides) {
    // keep strings alive and avoid leaking memory by storing them in a static list
    static std::list<std::string> buft_override_strings;
    for (int i = 0; i < n; ++i) {
        buft_override_strings.push_back(llm_ffn_block_regex(i, ffn_regex));
        overrides.push_back({buft_override_strings.back().c_str(), ggml_backend_cpu_buffer_type()});
    }
}

//
// training utils
//

ggml_opt_dataset_t common_opt_dataset_init(struct llama_context * ctx, const std::vector<llama_token> & tokens, int64_t stride);

// "adamw" or "sgd" (case insensitive)
enum ggml_opt_optimizer_type common_opt_get_optimizer(const char *);

//
// prompt utils
//

// [state-buf] Byte buffer for KV state: mmap, prefaulted and mlocked, recycled
// through a free list. std::vector zero-fills pages the copy overwrites anyway,
// and its pages fault during DMA. Locked pages let the driver DMA straight in:
// 6.17 -> 24.94 GiB/s on gfx1201. The state arena (LLAMA_STATE_BUF_ARENA_MIB)
// is one mapping prefaulted and locked at load: the serving path never takes
// memory from the OS. Its size is the measured peak plus a margin, not the cap.
// thrown by common_state_buf::resize when the state arena is strict and cannot place the request: nothing was
// allocated and the buffer is as it was. The caller's answer is "not now"
struct common_state_buf_full : std::bad_alloc {
    size_t need;
    explicit common_state_buf_full(size_t n) : need(n) {}
    const char * what() const noexcept override { return "state arena full"; }
};

class common_state_buf {
    // Shared payload with copy-on-write. Checkpoints are immutable once
    // captured, so the cache and the slot can share one instead of copying
    // 2.33 GiB per conversation; a writer detaches first.
    struct payload {
        uint8_t * ptr    = nullptr;
        size_t    cap    = 0;
        bool      pinned = false;   // registered with the GPU backend (LLAMA_STATE_BUF_PIN_MIB)
        ~payload();
    };

public:
    common_state_buf() = default;

    common_state_buf(const common_state_buf & o) = default;              // shares
    common_state_buf & operator=(const common_state_buf & o) = default;  // shares
    common_state_buf(common_state_buf &&) noexcept = default;
    common_state_buf & operator=(common_state_buf &&) noexcept = default;

    const uint8_t * data() const { return buf_ ? buf_->ptr : nullptr; }
    uint8_t *       data()       { detach(); return buf_ ? buf_->ptr : nullptr; }

    size_t size()  const { return size_; }
    size_t capacity() const { return buf_ ? buf_->cap : 0; } // the mapping's bytes (resident: MAP_POPULATE)
    bool   empty() const { return size_ == 0; }
    // identity of the shared payload: two buffers sharing one slab answer the same, for accounting
    const void * payload_id() const { return buf_.get(); }

    void clear() { size_ = 0; }     // keeps the mapping for reuse (a slot re-saved next turn fits its slab)
    void shrink_to_fit() {          // on an emptied buffer: give the slab back (to the pool, or unmapped past its cap)
        if (size_ == 0) {
            buf_.reset();
        }
    }

    // pin: register the slab with the GPU backend within LLAMA_STATE_BUF_PIN_MIB, for device reads into it
    void resize(size_t n, bool pin = false);

private:
    void detach();                  // make the payload uniquely owned

    std::shared_ptr<payload> buf_;
    size_t                   size_ = 0;
};

// the pool of freed slabs behind common_state_buf: bytes kept for reuse, and the cap on them
void common_state_buf_pool_stats(size_t & n_slabs, size_t & bytes);
// slabs currently owned by live buffers: their count and the bytes they map (what RSS sees for them)
void common_state_buf_live_stats(size_t & n_live, size_t & bytes);
void common_state_buf_pool_set_cap(size_t bytes);
// what one trim pass gave back, and the pooled figure on either side of it
struct common_state_buf_trim {
    size_t bytes_released   = 0;
    size_t n_slabs_released = 0;
    size_t pooled_before    = 0;
    size_t pooled_after     = 0;
};
// release pooled slabs the operator bounded: the byte cap first, then any slab untouched for idle_ms. 0 on
// either turns that rule off. Call it from a periodic path, never from take()/give()
common_state_buf_trim common_state_buf_pool_trim(size_t cap_bytes, int64_t idle_ms);
// unmap pooled slabs until at most keep_bytes are pooled, leaving the cap alone; returns the bytes released
size_t common_state_buf_pool_release(size_t keep_bytes);
// slabs mapped since the process started and their bytes (fresh mmaps, not reuses from the pool)
void common_state_buf_fresh_stats(size_t & n_slabs, size_t & bytes);
// the fixed state arena (LLAMA_STATE_BUF_ARENA_MIB): its size, the bytes in use, and requests it could not place
void common_state_buf_arena_stats(size_t & size, size_t & used, size_t & n_fallback);
// the arena's requested bytes now, and the peaks of its blocks and of its requests since start
void common_state_buf_arena_peaks(size_t & need, size_t & peak_used, size_t & peak_need);
// [pool-gauges] the arena's cap, bytes in use and high-water marks, read without the pool's mutex
void common_state_buf_arena_gauges(size_t & cap, size_t & used, size_t & peak_used, size_t & peak_need);
// [mem-plan] MemAvailable less CmaFree, and CmaFree alone, in bytes
size_t common_mem_available();
size_t common_mem_cma_free();
// [mem-plan] the memory in use on every device but the CPU, in bytes
int64_t common_mem_device_used();
// [mem] the device bytes the GPU backend's runtime allocations hold, and the bytes its device pools keep cached;
// 0 when the build has no GPU backend
int64_t common_mem_device_runtime_bytes();
int64_t common_mem_device_pool_bytes();
// [pool-gauges] the CUDA graph map's entries and node property bytes, their high-water marks and caps
struct common_graph_map_stats {
    int64_t entries       = 0;
    int64_t entries_peak  = 0;
    int64_t cap_entries   = 0;
    int64_t bytes         = 0;
    int64_t bytes_peak    = 0;
    int64_t cap_bytes     = 0;
    int64_t captured      = 0; // entries of the fullest map that hold a captured graph
    int64_t captured_peak = 0; // high-water mark of any one map's captured graphs
    int64_t dropped       = 0; // graphs not cached because one alone exceeds the byte cap
};
// false when the build has no CUDA graph map (CPU only), leaving out zero
bool common_mem_graph_map_stats(common_graph_map_stats & out);

// [mem-plan] what the last warm-up of the same shape measured, under --slot-save-path or --mem-plan-measured; -1 = not measured
struct common_mem_plan_measured {
    int64_t kept_graph_host = -1; // host bytes per kept target graph, touched pages
    int64_t dev_warm        = -1; // legacy: device bytes the load time and the graph warm-ups grew, pools and graphs together
    int64_t dev_pools       = -1; // device bytes the runtime alloc sites hold after the warm-up: pools and scratches
    int64_t dev_graph       = -1; // device bytes one captured target graph holds in the device graph map
    int64_t dev_graph_dft   = -1; // device bytes one captured draft or MTP graph holds in the device graph map
    int32_t dev_graphs        = 0;  // device graphs captured in all
    int32_t dev_graphs_tgt    = 0;  // device target graphs the graph warm-up captured
    int32_t dev_graphs_dft    = 0;  // device draft or MTP graphs the graph warm-up captured
    int32_t dev_graphs_captured = 0; // captured entries the fullest graph map held, a high-water mark across runs
    int64_t arena_peak      = -1; // state arena bytes in use at its peak since start, a high-water mark across runs
    int64_t dev_snap        = -1; // bytes the target's in-pass checkpoint snapshot planes held, a high-water mark across runs
    int32_t ckpt_tier       = -1; // [ckpt-tier] whether the run that measured arena_peak kept only the newest checkpoint resident
};
// read: false when there is no file or it was measured for another shape.
// write: a field the warm-up could not measure (kept_graph_host <= 0, dev_pools < 0, dev_graph <= 0,
// dev_graph_dft <= 0, dev_graphs_tgt <= 0, dev_graphs_dft <= 0, arena_peak <= 0, dev_snap < 0) keeps the file's own
// value. arena_peak, dev_snap and dev_graphs_captured are high-water marks across runs: a smaller new figure keeps the
// stored larger one
bool common_mem_plan_measured_read (const common_params & params, common_mem_plan_measured & out);
void common_mem_plan_measured_write(const common_params & params, const common_mem_plan_measured & m);
std::string common_mem_plan_measured_path(const common_params & params);
// [mem-plan] what a context's device graph map costs: the measured count times the per-graph bytes, never above
// GGML_CUDA_GRAPH_MAX; a count the measurement did not give falls back to the cap
int64_t common_mem_plan_graph_map_bytes(int64_t per_graph_bytes, int32_t measured_count, int64_t map_max);

// [mem-static] make the state arena now at `bytes` (2 MiB granules), not at first use from LLAMA_STATE_BUF_ARENA_MIB.
// exact: a block is the run of granules a request needs, best fit, instead of a power-of-two block. strict: a request
// it cannot place is refused (common_state_buf_full), never mapped on its own. False when it already exists or failed
bool common_state_buf_arena_init(size_t bytes, bool exact, bool strict);
// [mem-static] the arena bytes from the measured peak and a margin, rounded up to 2 MiB granules and capped: an arena
// prefaulted and locked at load pays for its whole size, so it is the measured peak plus a margin, never the cap
size_t common_state_buf_arena_bytes_for_peak(size_t peak_bytes, size_t margin_bytes, size_t cap_bytes);
// the largest block the arena could place now, and whether it runs exact
void common_state_buf_arena_frag(size_t & largest_free, bool & exact);
// whether `p` lies inside the state arena's mapping (false with no arena)
bool common_state_buf_in_arena(const void * p);
// whether a request the arena cannot place is refused (common_state_buf_full) rather than mapped on its own
bool common_state_buf_arena_strict();

struct common_prompt_checkpoint {
    int64_t n_tokens;

    // (optional) id of the task that created the checkpoint
    int id_task = -1;

    llama_pos pos_min;
    llama_pos pos_max;

    common_state_buf data_tgt;
    common_state_buf data_dft;

    // (optional) speculative-decoding implementation state stashed with the checkpoint
    // (e.g. eagle3's deferred-boundary g_embd row)
    common_state_buf data_spec;

    // [ckpt-tier] the checkpoint store's entry for the target state when the arena does not hold it: the hash over
    // the bytes (cache_pack_store::hash128) and the byte count. The id is (pos_lo = n_tokens, n_window = 1), the same
    // one a record names. A valid descriptor with an empty data_tgt says the state is on the disk tier and is read
    // back when a cut needs it. Written on the server thread only: the checkpoint is shared by the seat, the
    // registry and the cache entry, so the tier transition is a const_cast on that one thread, never a copy
    struct tier_desc {
        uint64_t hi = 0;
        uint64_t lo = 0;
        uint64_t n  = 0;   // bytes of the state in the store
        bool valid() const { return n > 0 && (hi != 0 || lo != 0); }
    };
    tier_desc tier_tgt;
    bool      tier_pending  = false;   // [ckpt-tier] a tier write is on the writer thread
    int64_t   tier_retry_ms = 0;       // [ckpt-tier] a failed tier write waits until this time

    size_t size() const;

    bool empty() const;
    void clear();

    // [ckpt-tier] whether the target state exists at all (resident or in the store), its bytes, and whether the
    // arena does not hold it. A checkpoint with a tiered state is not empty: load_tgt() refuses it, and the cut
    // reads the bytes back first
    bool   has_tgt() const { return !data_tgt.empty() || tier_tgt.valid(); }
    size_t bytes_tgt() const { return data_tgt.empty() ? (size_t) tier_tgt.n : data_tgt.size(); }
    bool   tiered_tgt() const { return data_tgt.empty() && tier_tgt.valid(); }
    size_t state_bytes() const { return bytes_tgt() + data_dft.size() + data_spec.size(); }
    // the tier transition (server thread, on the shared object): tier_set records the store entry and gives the
    // arena slab back; tier_clear says the bytes are resident again
    void tier_set(uint64_t hi, uint64_t lo, uint64_t n);
    void tier_clear();

    void update_pos(
            int64_t n_tokens,
            llama_pos pos_min,
            llama_pos pos_max);

    void update_tgt(
            llama_context * ctx,
            llama_seq_id seq_id,
            llama_state_seq_flags flags);

    void update_dft(
            llama_context * ctx,
            llama_seq_id seq_id,
            llama_state_seq_flags flags);

    // return false if the state could not be restored
    bool load_tgt(
            llama_context * ctx,
            llama_seq_id seq_id,
            llama_state_seq_flags flags) const;

    bool load_dft(
            llama_context * ctx,
            llama_seq_id seq_id,
            llama_state_seq_flags flags) const;

    void clear_tgt();
    void clear_dft();
};

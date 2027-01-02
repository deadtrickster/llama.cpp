#pragma once

#include "llama.h"
#include "ggml-cpp.h"

#include "llama-arch.h"
#include "llama-cparams.h"
#include "llama-recycle.h"

#include <array>
#include <initializer_list>
#include <vector>
#include <set>
#include <bitset>
#include <memory>
#include <unordered_map>
#include <unordered_set>

// keep this struct lightweight
struct llama_ubatch {
    bool equal_seqs() const {
        return b_equal_seqs != 0;
    }

    // typical for M-RoPE cases:
    //   0 - sequential position of the tokens/embeddings in the sequence
    //   1 - y position in the image
    //   2 - x position in the image
    //   3 - other
    bool is_pos_2d() const {
        // TODO @ngxson : we may need to check for model arch when more models use >1 positions
        return n_pos >= 3;
    }

    // mixed: type picks token or embd per row, pos has n_pos sections for all rows
    bool is_mixed() const {
        return type != nullptr;
    }

    bool has_embd() const {
        return embd || (data && data->embd_tensor);
    }

    void set_input_embd(ggml_tensor * dst) const;

    uint32_t b_equal_seqs; // note: this is a boolean, but we use an int32_t for alignment
                           //       otherwise address sanitizer complains
    // TODO: whole_seqs for embeddings?

    uint32_t n_tokens;     // total tokens (n_seq_tokens * n_seqs)
    uint32_t n_seq_tokens; // tokens per sequence set
    uint32_t n_seqs;       // sequence sets in the ubatch
    uint32_t n_seqs_unq;   // unique sequence ids in the ubatch
    uint32_t n_pos;        // number of position inputs for each token/embedding

    // seq_id_unq: unique sequence ids in the ubatch
    // seq_idx:    indices of the unique sequence ids in the ubatch in [0, n_seqs_unq)
    //             used for extracting sequence pooled embeddings

    //                          // size                     | idx | val
    llama_token  *  token;      // [n_tokens]               | i   | id, token
    float        *  embd;       // [n_embd, n_tokens]       | i   | embd
    float        *  embd_state; // [n_embd_state, n_tokens] | i   | hidden state carried over from a previous stage (e.g. MTP)
    int32_t      *  embd_row;   // [n_tokens]               | i   | embd is this row of ctx_other's layer input device buffer
    llama_pos    *  pos;        // [n_tokens*n_pos]         | i   | pos
    int32_t      *  n_seq_id;   // [n_tokens]         | i   | -
    llama_seq_id ** seq_id;     // [n_tokens]         | s   | s0, s1, seq_id
    llama_seq_id *  seq_id_unq; // [n_seqs_unq]       | s   | seq_id
    int32_t      *  seq_idx;    // [LLAMA_MAX_SEQ]    | -   | seq_idx
    int8_t       *  output;     // [n_tokens]         | i   | -
    int8_t       *  type;       // [n_tokens]         | i   | -     (mixed ubatch only, 0 - token, 1 - embd)
    int32_t      *  span;       // [n_tokens], NULL if no entry has one, see llama_batch_ext_set_pool_span()
    int32_t      *  span_type;  // [n_tokens], NULL if no entry has a span
    int32_t      *  attn_scope; // [n_tokens], NULL if no entry has one, see llama_batch_ext_set_attn_scope()

    struct data_t {
        const ggml_tensor * embd_tensor = nullptr;
        std::vector<llama_token>    token;
        std::vector<float>          embd;
        std::vector<float>          embd_state;
        std::vector<int32_t>        embd_row;
        std::vector<int32_t>        embd_state_row; // the state is this row of ctx_state_src's h_nextn device buffer, empty if none
        std::vector<llama_pos>      pos;
        std::vector<int32_t>        n_seq_id;
        std::vector<llama_seq_id *> seq_id;      // these point into the seq_id_data below
        std::vector<llama_seq_id>   seq_id_unq;
        std::vector<int32_t>        seq_idx;
        std::vector<int8_t>         output;
        std::vector<int8_t>         type;
        std::vector<int32_t>        batch_idxs;  // original batch index for each token
        std::vector<int32_t>        span;
        std::vector<int32_t>        span_type;
        std::vector<int32_t>        attn_scope;

        std::vector<llama_seq_id> seq_id_data;
    };

    // the llama_ubatch pointers above point to this data if set. otherwise - point to external non-owning data
    std::shared_ptr<data_t> data;
};

// the ubatch list of one decode: recycled, so building and dropping it per decode reaches no heap once warm
using llama_ubatch_vec = std::vector<llama_ubatch, llama_recycle_allocator<llama_ubatch>>;

// a span of a ubatch, see llama_batch_ext_set_pool_span()
struct llama_ubatch_span {
    int32_t id;
    int32_t type;  // see llama_pool_span_type
    int32_t start; // [start, end) in ubatch token indices
    int32_t end;
};

// the spans of the ubatch, in the order of their first token
std::vector<llama_ubatch_span> llama_ubatch_get_spans(const llama_ubatch & ubatch);

// crash if a mixed ubatch reaches code that expects only tokens or only embd
#define ASSERT_EMBD_OR_TOKEN(ubatch) GGML_ASSERT(!(ubatch).is_mixed() && "mixed token/embd ubatch is not supported here")

struct llama_hparams;

// DFlash batches carry the fused target features at the encoder input width (n_embd_inp_enc size).
// Other batches carry token embeddings (n_embd_inp size).
size_t llama_batch_ext_select_n_embd_inp(llama_context_type ctx_type, llm_arch arch, const llama_hparams & hparams);

// MTP contexts also take the target model's hidden state (n_embd_nextn size), 0 = no state input
size_t llama_batch_ext_select_n_embd_state(llama_context_type ctx_type, const llama_hparams & hparams);

// the sequences of one batch entry: a fixed bitset, so adding an entry never allocates. Iterates in ascending id
// order. An id outside [0, LLAMA_MAX_SEQ) is kept in one extra slot, so llama_batch_allocr::init can reject it
class llama_seq_id_set {
public:
    llama_seq_id_set() = default;
    llama_seq_id_set(std::initializer_list<llama_seq_id> ids) {
        for (const llama_seq_id id : ids) {
            insert(id);
        }
    }

    void insert(llama_seq_id id) {
        if (id >= 0 && id < LLAMA_MAX_SEQ) {
            if (!bits.test(id)) {
                bits.set(id);
                n++;
            }
        } else if (!has_other) {
            other     = id;
            has_other = true;
            n++;
        }
    }

    size_t size()  const { return n; }
    bool   empty() const { return n == 0; }

    size_t count(llama_seq_id id) const {
        if (id >= 0 && id < LLAMA_MAX_SEQ) {
            return bits.test(id) ? 1 : 0;
        }
        return has_other && other == id ? 1 : 0;
    }

    bool operator==(const llama_seq_id_set & o) const {
        return n == o.n && bits == o.bits && has_other == o.has_other && (!has_other || other == o.other);
    }
    bool operator!=(const llama_seq_id_set & o) const { return !(*this == o); }

    class iterator {
    public:
        iterator(const llama_seq_id_set * s, int32_t i) : s(s), i(i) { skip(); }
        llama_seq_id operator*() const { return i < LLAMA_MAX_SEQ ? i : s->other; }
        iterator & operator++() { ++i; skip(); return *this; }
        bool operator!=(const iterator & o) const { return i != o.i; }
        bool operator==(const iterator & o) const { return i == o.i; }
    private:
        void skip() {
            while (i < LLAMA_MAX_SEQ && !s->bits.test(i)) {
                ++i;
            }
            if (i == LLAMA_MAX_SEQ && !s->has_other) {
                ++i;
            }
        }
        const llama_seq_id_set * s;
        int32_t i;
    };

    iterator begin() const { return iterator(this, 0); }
    iterator end()   const { return iterator(this, LLAMA_MAX_SEQ + 1); }

private:
    std::bitset<LLAMA_MAX_SEQ> bits;
    uint32_t     n         = 0;
    llama_seq_id other     = 0;
    bool         has_other = false;
};

struct llama_batch_ext {
    const size_t n_tokens_max;     // max number of tokens that can be stored in the batch
    const size_t n_embd_inp;       // decoder embd row width
    const size_t n_embd_inp_enc;   // encoder embd row width (e.g. eagle3/dflash extracted features)
    const size_t n_embd_state;     // state embd row width, 0 if the context takes no state
    const llama_seq_id n_seq_max;  // max number of sequences
    llama_memory_i * mem;          // memory for position inference
    const llama_token n_vocab;     // max token ID that we accept
    const size_t n_pos_per_embd;
    const llama_context * ctx = nullptr; // set when built from a context: llama_set_n_seq_max can raise its limit later

    llama_seq_id seq_max() const;

    // actual embd row width of this batch, set by the first set_token_embd()
    // must be either n_embd_inp or n_embd_inp_enc; encode/decode verify it against the graph input
    size_t n_embd = 0;

    struct token {
        llama_token  id = LLAMA_TOKEN_NULL;
        bool         has_embd = false;
        size_t       embd_off = 0; // index offset in the embd array
        bool         has_state = false; // whether state_off is set
        size_t       state_off = 0; // index offset in the state array
        int32_t      embd_row = -1; // row of ctx_other's layer input device buffer used as embd, -1 if none
        int32_t      state_row = -1; // row of ctx_state_src's h_nextn device buffer used as state, -1 if none
        bool         output = false; // TODO: have dedicated output flags
        int32_t      span = 0; // see llama_batch_ext_set_pool_span()
        int32_t      attn_scope = 0; // see llama_batch_ext_set_attn_scope()
        llama_seq_id_set seq_ids;
        std::array<llama_pos, GGML_MROPE_SECTIONS> pos = {0, 0, 0, 0};
    };
    std::vector<token> tokens;
    ggml_backend_dev_t embd_dev = nullptr;
    ggml_context_ptr embd_ctx;
    ggml_backend_buffer_ptr embd_buf;
    ggml_tensor * embd_tensor = nullptr;

    bool has_device_embd() const {
        return embd_tensor && ggml_backend_buffer_get_type(embd_buf.get()) != ggml_backend_cpu_buffer_type();
    }
    std::vector<float> embd;
    std::vector<float> state;
    std::unordered_map<int32_t, int32_t> span_types; // span id -> llama_pool_span_type, default if missing

    llama_batch_ext(llama_context * ctx);

    // build without a llama_context, used by tests
    llama_batch_ext(
            size_t n_tokens_max,
            size_t n_embd_inp,
            size_t n_embd_inp_enc,
            llama_seq_id n_seq_max,
            llama_memory_i * mem,
            llama_token n_vocab,
            size_t n_pos_per_embd);

    void clear();

    // add an entry with an undefined position
    // the caller must set it explicitly via set_token_pos()
    int32_t add_token(llama_seq_id seq_id);

    bool add_seq(int32_t idx, llama_seq_id seq_id);
    bool set_token_id(int32_t idx, llama_token id);
    bool set_token_embd(int32_t idx, llama_embd embd_in);
    bool set_token_state(int32_t idx, llama_embd state_in);
    bool set_token_embd_row(int32_t idx, int32_t row);
    bool set_token_state_row(int32_t idx, int32_t row);
    bool set_token_pos(int32_t idx, const llama_pos * pos_in);
    bool set_output(int32_t idx, bool output_last);
    bool set_span(int32_t idx, int32_t span);
    bool set_span_type(int32_t span, int32_t type);
    bool set_attn_scope(int32_t idx, int32_t scope);
};

// a helper for sanitizing, fulfilling and splitting a batch
class llama_batch_allocr {
public:
    llama_batch_allocr(uint32_t n_pos_per_embd, bool allow_mixed = false);

    // convert a llama_batch_ext to internal llama_batch and sanitize it
    bool init(
            const llama_batch_ext & batch_inp,
            const llama_vocab & vocab,
            bool output_all);

    const llama_batch & get_batch() const;

    uint32_t get_n_tokens()  const;
    uint32_t get_n_outputs() const;
    uint32_t get_n_used()    const;
    uint32_t get_n_used_seqs() const; // sequences with at least one token in the batch

    bool     has_spans()   const;
    uint32_t get_n_spans() const;

    // the array of output indices in the order they were encountered during the ubatch splitting
    std::vector<int32_t> & get_out_ids();

    // min/max positions of each sequence in the current ubatch
    llama_pos seq_pos_min(llama_seq_id seq_id) const;
    llama_pos seq_pos_max(llama_seq_id seq_id) const;

    // how many entries the ubatch data pool holds and the vector capacity those entries keep
    uint32_t udata_pool_size() const;
    size_t   udata_pool_bytes() const;

    // call once before splitting the batch to reset the internal state
    void split_reset();

    // simple split, unknown number of sequence sets of unequal lengths
    llama_ubatch split_simple(uint32_t n_ubatch);

    // make ubatches of equal-length sequences sets
    // if sequential == true, the tokens in the ubatch will have increasing sequential sequence ids
    // n_keep_tail = minimum trailing tokens of a seq that must land in the same ubatch
    // gaps: a sequential split may skip ids (increasing, not consecutive), for a memory whose graph pads the holes
    llama_ubatch split_equal(uint32_t n_ubatch, bool sequential, uint32_t n_keep_tail, bool gaps = false);

    // sequence-set-wise split - each ubatch contains a single sequence-set
    // TODO: extend to support multiple _full_ sequences in the ubatch
    llama_ubatch split_seq(uint32_t n_ubatch);

    // whether an embd_all batch can be split into ubatches of whole sequences (split_whole): single, uncoupled
    // sequences of equal length (DSpark draft blocks); LLAMA_EMBD_ALL_SPLIT_EQUAL=N, N > 1 caps a ubatch at N tokens
    bool embd_all_split_equal(uint32_t n_ubatch) const;

    // ubatches of up to n_tokens_max tokens made of whole consecutive-id sequences of equal length
    llama_ubatch split_whole(uint32_t n_tokens_max);

    // a helper method for creating a well-defined ubatch of tokens
    // TODO: support embeddings if needed in the future
    llama_ubatch ubatch_reserve(uint32_t n_seq_tokens, uint32_t n_seqs);

private:
    void clear();

    // the data of the last ubatch_reserve(), reused by the next one once its ubatch is dropped
    std::shared_ptr<llama_ubatch::data_t> udata_reserve;

    // create the next ubatch based on the provided batch indices (idxs) and the number of sequence sets (n_seqs)
    // return llama_ubatch.n_tokens == 0 if the entire batch was consumed
    llama_ubatch ubatch_add(const std::vector<int32_t> & idxs, uint32_t n_seqs, bool equal_seqs);

    // for debugging, start with LLAMA_BATCH_DEBUG=2
    void ubatch_print(const llama_ubatch & ubatch, int debug);

    llama_batch batch;

    // only for debugging purposes
    const llama_vocab * vocab;

    // TODO: this is more of a temporary solution until we have a better way to handle multiple positions per token/embd
    //       ref: https://github.com/ggml-org/llama.cpp/issues/13694#issuecomment-2983871762
    const uint32_t n_pos_per_embd;

    const bool allow_mixed;

    uint32_t n_embd;
    uint32_t n_embd_state;
    uint32_t n_seq_max;
    uint32_t n_outputs;

    std::vector<llama_token>    token_vec;    // owned token IDs built from llama_batch_ext
    std::vector<float>          embd_vec;     // owned embeddings built from llama_batch_ext
    const ggml_tensor *         embd_tensor = nullptr;
    std::vector<int8_t>         is_embd_vec;  // mixed batch only (= 1 if embd, 0 if text token)
    std::vector<float>          state_vec;    // owned state embeddings built from llama_batch_ext, llama_batch has no slot for them
    std::vector<int32_t>        embd_row_vec; // owned embd rows built from llama_batch_ext, llama_batch has no slot for them
    std::vector<int32_t>        state_row_vec; // owned state rows built from llama_batch_ext, llama_batch has no slot for them
    std::vector<llama_seq_id>   seq_id_data;  // flat storage for seq_id pointers below

    std::vector<llama_pos>      pos;
    std::vector<int32_t>        n_seq_id;
    std::vector<llama_seq_id *> seq_id;
    std::vector<llama_seq_id>   seq_id_unq;
    std::array<int32_t, LLAMA_MAX_SEQ> seq_idx{};
    std::vector<int8_t>         output;
    std::vector<int32_t>        span;       // empty if no entry has one
    uint32_t                    n_spans = 0;
    std::vector<int32_t>        span_type;  // empty if no entry has a span
    std::vector<int32_t>        attn_scope; // empty if no entry has one

    using seq_cpl_t = std::bitset<LLAMA_MAX_SEQ>;

    // helper flag to quickly determine if there are any coupled sequences in the batch
    bool has_cpl = false;

    // the positions of sequence s in the batch: n entries between min and max, n == 0 if s is not in the batch
    struct seq_pos_info {
        llama_pos min = -1;
        llama_pos max = -1;
        uint32_t  n   = 0;
    };

    std::array<seq_pos_info, LLAMA_MAX_SEQ> seq_pos;
    // seq_cpl[s0][s1]: if sequence s0 is coupled to sequence s1. A fixed table: the allocator is built per
    // decode step and per restore span, and resizing this one was a heap call for every sequence
    std::array<seq_cpl_t, LLAMA_MAX_SEQ> seq_cpl{};

    using idx_vec_t = std::vector<int32_t>;
    using seq_set_t = std::bitset<LLAMA_MAX_SEQ>;

    std::vector<seq_set_t> seq_set; // seq_set[i]: the sequence set of token i

    // the distinct sequence sets of the batch and the indices at which each appears. Only the first n_seq_sets
    // entries are live; the rest keep their capacity for the next batch
    struct seq_set_entry {
        seq_set_t set;
        idx_vec_t idxs;
    };
    std::vector<seq_set_entry> seq_sets;
    uint32_t                   n_seq_sets = 0;
    std::vector<int32_t>       seq_set_id; // seq_set_id[i]: index in seq_sets of the set of token i

    uint32_t seq_set_find(const seq_set_t & set) const; // index in seq_sets, n_seq_sets if absent

    // batch indices of the output
    std::vector<int32_t> out_ids;

    uint32_t n_used;

    // used[i] indicates if token i has already been used in a previous ubatch
    std::vector<bool> used;

    // scratch reused by init and the splits, so that a steady stream of batches does not allocate
    std::vector<uint8_t>   pos_seen;
    std::vector<uint32_t>  pos_distinct;
    std::vector<int32_t>   span_seen;
    std::vector<seq_set_t> split_sets;
    std::vector<uint32_t>  split_set_ids;
    std::vector<int32_t>   split_order;
    std::vector<int32_t>   split_cur_idx;
    std::vector<idx_vec_t> split_idxs_per_seq;
    std::vector<int32_t>   split_idxs;
    std::vector<std::pair<llama_seq_id, uint32_t>> split_whole_seqs;

    // ubatch data: an entry is reused once no ubatch refers to it any more (use_count() == 1). The pool holds the
    // entries the live graph results keep plus one; free entries beyond that are dropped in udata_get()
    std::vector<std::shared_ptr<llama_ubatch::data_t>> udata_pool;
    std::shared_ptr<llama_ubatch::data_t> udata_get();

    int debug;
};

// RAII translation layer: converts a llama_batch (old API) into a llama_batch_ext
struct llama_batch_compat {
    llama_batch_ext * batch_ext;

    // n_embd_row is the embd row width of batch_inp, 0 = use the decoder width
    llama_batch_compat(llama_context * ctx, const llama_batch & batch_inp, size_t n_embd_row = 0);
    ~llama_batch_compat();

    // fill an existing llama_batch_ext from a llama_batch (old API)
    // note: this is called directly by the tests, skipping llama_context creation
    static void init(llama_batch_ext & batch_ext, const llama_batch & batch_inp, size_t n_embd_row = 0);
};

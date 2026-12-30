#pragma once

#include "llama.h"

#include <map>
#include <memory>
#include <regex>
#include <string>
#include <vector>

struct llama_vocab;

// grammar element type
enum llama_gretype {
    // end of rule definition
    LLAMA_GRETYPE_END            = 0,

    // start of alternate definition for rule
    LLAMA_GRETYPE_ALT            = 1,

    // non-terminal element: reference to rule
    LLAMA_GRETYPE_RULE_REF       = 2,

    // terminal element: character (code point)
    LLAMA_GRETYPE_CHAR           = 3,

    // inverse char(s) ([^a], [^a-b] [^abc])
    LLAMA_GRETYPE_CHAR_NOT       = 4,

    // modifies a preceding LLAMA_GRETYPE_CHAR or LLAMA_GRETYPE_CHAR_ALT to
    // be an inclusive range ([a-z])
    LLAMA_GRETYPE_CHAR_RNG_UPPER = 5,

    // modifies a preceding LLAMA_GRETYPE_CHAR or
    // LLAMA_GRETYPE_CHAR_RNG_UPPER to add an alternate char to match ([ab], [a-zA])
    LLAMA_GRETYPE_CHAR_ALT       = 6,

    // any character (.)
    LLAMA_GRETYPE_CHAR_ANY       = 7,

    // terminal element: token (<[token-id]>, <[token-id,token-id-token-id]>)
    LLAMA_GRETYPE_TOKEN          = 8,

    // inverse token (!<[token-id]>, !<[token-id,token-id-token-id]>)
    LLAMA_GRETYPE_TOKEN_NOT      = 9,

    // modifies a preceding LLAMA_GRETYPE_TOKEN, LLAMA_GRETYPE_TOKEN_NOT, or LLAMA_GRETYPE_TOKEN_ALT to be an inclusive range (<[1-5]>)
    LLAMA_GRETYPE_TOKEN_RNG_UPPER = 10,

    // modifies a preceding LLAMA_GRETYPE_TOKEN, LLAMA_GRETYPE_TOKEN_NOT, or LLAMA_GRETYPE_TOKEN_RNG_UPPER to add an alternate token to match (<[1,5]>, <[1-5,9]>)
    LLAMA_GRETYPE_TOKEN_ALT       = 11,
};

typedef struct llama_grammar_element {
    enum llama_gretype type;
    uint32_t           value; // Unicode code point, rule ID, or token ID
} llama_grammar_element;

struct llama_partial_utf8 {
    uint32_t value;    // bit value so far (unshifted)
    int      n_remain; // num bytes remaining; -1 indicates invalid sequence
};

struct llama_grammar_candidate {
    size_t               index;
    const uint32_t     * code_points;
    llama_partial_utf8   partial_utf8;
    llama_token          id;
    bool                 opaque;
};

using llama_grammar_rule  = std::vector<      llama_grammar_element>;
using llama_grammar_stack = std::vector<const llama_grammar_element *>;

using llama_grammar_rules      = std::vector<llama_grammar_rule>;
using llama_grammar_stacks     = std::vector<llama_grammar_stack>;
using llama_grammar_candidates = std::vector<llama_grammar_candidate>;

// TODO: remove, needed for tests atm
const llama_grammar_rules  & llama_grammar_get_rules (const struct llama_grammar * grammar);
      llama_grammar_stacks & llama_grammar_get_stacks(      struct llama_grammar * grammar);

// takes a set of possible pushdown stacks on a grammar, which are required to
// be positioned at a character range (see `llama_grammar_advance_stack`), and
// produces the N possible stacks if the given char is accepted at those
// positions
void llama_grammar_accept(struct llama_grammar * grammar, uint32_t chr);

std::vector<llama_grammar_candidate> llama_grammar_reject_candidates_for_stack(
        const llama_grammar_rules      & rules,
        const llama_grammar_stack      & stack,
        const llama_grammar_candidates & candidates);

std::pair<std::vector<uint32_t>, llama_partial_utf8> llama_grammar_decode_utf8(
        const std::string  & src,
        llama_partial_utf8   partial_start);

// every token's code points decoded once per vocab, as llama_grammar_decode_utf8 from a clean state
struct llama_grammar_vocab {
    enum : uint8_t {
        FLAG_EOG   = 1,
        FLAG_EMPTY = 2, // empty piece or one starting with NUL, never matches
        FLAG_CONT  = 4, // starts with a continuation byte, the only kind that can finish a partial character
    };

    std::vector<uint32_t>           cps;   // each token's code points and a terminating 0, in token order
    std::vector<uint32_t>           off;   // token -> its first code point in cps
    std::vector<llama_partial_utf8> end;   // token -> the partial sequence its piece ends in
    std::vector<uint8_t>            flags; // token -> FLAG_*

    uint32_t              max_cps  = 0; // longest run in cps, terminator included
    size_t                cont_cps = 0; // room to re-decode every FLAG_CONT token after a partial character
    std::vector<uint32_t> n_len_ge;     // [d]: tokens with at least d code points, d in [0, max_cps]

    explicit llama_grammar_vocab(const llama_vocab & vocab);
};

// a parse stack is a node id: its top element and the id of the stack below, -1 for the empty stack.
// nodes are hash-consed, so two stacks are equal iff their ids are; a parent is always created before its child.
struct llama_grammar_node {
    const llama_grammar_element * pos;
    int32_t                       parent;
};

struct llama_grammar_arena {
    std::vector<llama_grammar_node> nodes;
    std::vector<int32_t>            table; // open addressing over node ids, -1 free; holds nodes inserted in id order

    int32_t intern(const llama_grammar_element * pos, int32_t parent);

    // drops the nodes from n on; exact because linear probing undoes inserts in reverse order
    void rollback(size_t n);
    void rehash(size_t n_slots);
    void unindex();  // empties the table, keeps the nodes
    void reinsert(); // inserts every node into an empty table
    void clear();
};

struct llama_grammar_parser {
    const llama_vocab * vocab;
    std::map<std::string, uint32_t> symbol_ids;

    llama_grammar_rules rules;

    llama_grammar_parser(const struct llama_vocab * vocab = nullptr) : vocab(vocab) {}

    llama_grammar_stack c_rules() const;

    uint32_t get_symbol_id(const char * src, size_t len);
    uint32_t generate_symbol_id(const std::string & base_name);

    void add_rule(uint32_t rule_id, const llama_grammar_rule & rule);

    const char * parse_alternates(
            const char        * src,
            const std::string & rule_name,
            uint32_t            rule_id,
            bool                is_nested,
            uint32_t            depth = 0);

    const char * parse_sequence(
            const char         * src,
            const std::string  & rule_name,
            llama_grammar_rule & rule,
            bool               is_nested,
            uint32_t           depth = 0);

    const char * parse_rule(const char * src);

    bool parse(const char * src);
    void print(FILE * file);
};

// a lazy grammar's trigger buffer keeps the longest match its patterns can make; a pattern with an unbounded
// repetition is capped here, in bytes of buffered text (the positions kept beside it cost 24 B a token)
#define LLAMA_GRAMMAR_TRIGGER_BUFFER_MAX 4096

struct llama_grammar_trigger_pattern {
    std::string pattern;
    std::regex  regex;
    // the most bytes one match of the pattern can span; SIZE_MAX when a repetition has no upper bound, or the
    // pattern uses something the analysis does not model
    size_t      max_len = (size_t) -1;

    // input is the lazily buffered text; bol says input still begins where the generated text began, which a trimmed
    // buffer no longer does, so ^ (and a ^...$ full match) must not be decided on it
    size_t find(const std::string & input, bool bol = true) const;
};

struct llama_grammar {
    // maintain a list of llama_tokens and their positions in the trigger_buffer
    using token_pos = std::pair<llama_token, std::pair<size_t, size_t>>;

    // note: allow null vocab for testing (not great)
    const llama_vocab * vocab;

    const std::shared_ptr<const llama_grammar_rules> rules;

    // the stacks as element vectors, kept only once llama_grammar_get_stacks() or llama_grammar_accept() asked for
    // them (tests and tools); then they are the parse state between calls and may be assigned
    llama_grammar_stacks stacks;

    // buffer for partially generated UTF-8 sequence from accepted tokens
    llama_partial_utf8 partial_utf8;

    // lazy grammars wait for trigger words or tokens before constraining the sampling.
    // we still have trigger_tokens for non-lazy grammars to force printing of special trigger tokens.
    // (useful e.g. for tool_choice=required)
    bool                     lazy             = false;
    bool                     awaiting_trigger = false; // Initialized to true for lazy grammars only
    std::string              trigger_buffer;           // Output buffered by lazy grammar. Will be cleared once trigger is found.
    std::vector<token_pos>   trigger_buffer_positions; // Tokens buffered by lazy grammar. Used to replay when a trigger is found.
    std::vector<llama_token> trigger_tokens;           // Tokens that trigger a lazy grammar, or tokens to force printing of (even if special).
    std::vector<llama_grammar_trigger_pattern>
                             trigger_patterns;         // Regular expressions that trigger a lazy grammar. Must be a full match of the entire generated
                                                       // string, and the grammar will be given the string from the first match group onwards.

    // token ids named by token rules, as sorted inclusive ranges. char rules never match these tokens.
    std::vector<std::pair<uint32_t, uint32_t>> opaque_tokens;

    // the parse state: the live stacks in order, -1 is the empty stack (the grammar may end here).
    // apply adds nodes and rolls them back, so both are mutable and one grammar takes one apply at a time.
    mutable llama_grammar_arena  arena;
    mutable std::vector<int32_t> live;

    bool mirror = false; // stacks is kept, see above

    // a lazy grammar's trigger buffer keeps only the tail bytes a pattern can still match in: the longest match any
    // pattern can make, and no more. trigger_buffer_trimmed says the buffer no longer starts at the beginning of the
    // generated text
    size_t trigger_buffer_max     = 1;
    bool   trigger_buffer_trimmed = false;

    // stacks -> live when mirrored
    void sync_in() const;
    // live -> stacks when mirrored
    void sync_out();
};

//
// internal API
//

// note: needed for tests (not great)
struct llama_grammar * llama_grammar_init_impl(
        const struct llama_vocab * vocab,
        const llama_grammar_element ** rules,
        size_t n_rules,
        size_t start_rule_index);

struct llama_grammar * llama_grammar_init_impl(
        const struct llama_vocab * vocab,
                      const char * grammar_str,
                      const char * grammar_root,
                              bool lazy,
                     const char ** trigger_patterns,
                            size_t num_trigger_patterns,
               const llama_token * trigger_tokens,
                            size_t num_trigger_tokens);

void llama_grammar_free_impl(struct llama_grammar * grammar);

struct llama_grammar * llama_grammar_clone_impl(const struct llama_grammar & grammar);

// the parse state of src into dst, two grammars sharing one set of rules; reuses dst's buffers
void llama_grammar_copy_state(const struct llama_grammar & src, struct llama_grammar & dst);

// TODO: move the API below as member functions of llama_grammar
void llama_grammar_apply_impl(
        const struct llama_grammar & grammar,
            llama_token_data_array * cur_p);

void llama_grammar_accept_impl(
              struct llama_grammar & grammar,
                       llama_token   token);

void llama_grammar_accept_str(
              struct llama_grammar & grammar,
                 const std::string & piece);

void llama_grammar_accept_token(
              struct llama_grammar & grammar,
                       llama_token   token,
                 const std::string & piece);

// true if a token rule names the token, char rules do not match it
bool llama_grammar_is_opaque(const llama_grammar & grammar, llama_token token);

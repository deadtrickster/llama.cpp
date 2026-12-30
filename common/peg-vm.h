#pragma once

// Allocation-free executor for common_peg_arena that resumes where the last run first examined the end of the
// input. Input only grows, so every step before that one repeats identically (Dubroy & Warth, "Incremental Packrat
// Parsing", SLE 2017). Results are node chains in a stack that is reused, names stay in the arena.

#include "peg-parser.h"

#include <cstdint>
#include <string>
#include <vector>

constexpr uint32_t COMMON_PEG_VM_NONE = UINT32_MAX;

struct common_peg_vm_node {
    uint32_t pid;      // the rule or tag parser that made the node
    uint32_t first;    // children chain, COMMON_PEG_VM_NONE if none
    uint32_t last;
    uint32_t next;     // next sibling, valid while this node is not the last of its chain
    uint32_t iu_first; // invalid UTF-8 chain
    uint32_t iu_last;
    size_t   start;
    size_t   end;
    bool     is_tag;
    bool     is_partial;
};

struct common_peg_vm_invalid_utf8 {
    size_t   pos;
    size_t   len;
    uint32_t next;
};

struct common_peg_vm_result {
    common_peg_parse_result_type type = COMMON_PEG_PARSE_RESULT_FAIL;
    size_t   start    = 0;
    size_t   end      = 0;
    uint32_t first    = COMMON_PEG_VM_NONE;
    uint32_t last     = COMMON_PEG_VM_NONE;
    uint32_t iu_first = COMMON_PEG_VM_NONE;
    uint32_t iu_last  = COMMON_PEG_VM_NONE;

    bool fail() const { return type == COMMON_PEG_PARSE_RESULT_FAIL; }
    bool need_more_input() const { return type == COMMON_PEG_PARSE_RESULT_NEED_MORE_INPUT; }
    bool success() const { return type == COMMON_PEG_PARSE_RESULT_SUCCESS; }
};

// Token ids at the byte positions where tokens start, LLAMA_TOKEN_NULL at every other byte, as
// common_chat_input spells it: one (start, id) per token, not one int32 per byte of text.
struct common_peg_vm_tokens {
    struct token {
        uint32_t    start;
        llama_token id;
    };

    std::vector<token> v;
    size_t             nbytes = 0;

    void clear() { v.clear(); nbytes = 0; }

    // toks is one id per byte of piece: the token that starts at the byte, LLAMA_TOKEN_NULL in the rest
    void append(size_t base, const std::string & piece, const std::vector<llama_token> & toks);
    // the dense form common_peg_parse_context takes, from byte offset `from`
    void to_dense(std::vector<llama_token> & out, size_t from = 0) const;

    // the token map common_trie reads
    llama_token at(size_t pos) const;
    size_t      size() const { return nbytes; }
    size_t      next_start_after(size_t pos) const;

    size_t bytes() const;
    void   release();
};

class common_peg_vm {
  public:
    struct frame {
        uint32_t pid;
        uint8_t  op;
        uint8_t  stage;
        uint32_t i;        // child, branch or match count
        uint32_t first;    // nodes gathered so far
        uint32_t last;
        uint32_t iu_first;
        uint32_t iu_last;
        uint32_t c_first;  // through: the content's chains, restored when a branch fails
        uint32_t c_last;
        uint32_t c_iu_first;
        uint32_t c_iu_last;
        uint32_t node_mark;
        uint32_t iu_mark;
        uint32_t node_mark2;
        uint32_t iu_mark2;
        size_t   start;
        size_t   pos;
        size_t   aux;
    };

    // the effective input, generation prompt included
    std::string           text;
    common_peg_vm_tokens tokens;

    std::vector<common_peg_vm_node>         nodes;
    std::vector<common_peg_vm_invalid_utf8> iu;

    // binds the tables to an arena, keeps the capacity; drops the checkpoint
    void bind(const common_peg_arena & arena);
    bool bound_to(const common_peg_arena & arena) const { return bound == &arena; }
    void rebind(const common_peg_arena & arena) { bound = &arena; }

    void reset_input();
    void append(const std::string & piece, const std::vector<llama_token> & toks);

    // resume: continue from the checkpoint of the previous run, or start over when there is none
    common_peg_vm_result run(const common_peg_arena & arena, common_peg_parse_flags flags, bool resume);

    void invalidate() { snap_valid = false; }

    // the AST the recursive executor would have built, for mappers that read it
    void to_ast(const common_peg_arena & arena, const common_peg_vm_result & res, common_peg_ast_arena & ast,
                common_peg_parse_result & out) const;

    // stats of the last run
    size_t last_resume_pos = 0; // input position of the frame the run resumed at, 0 for a full run
    size_t last_steps      = 0;

    // buffer bytes kept by this machine, and their release for a state going back to the pool
    size_t bytes() const;
    void   release();

  private:
    const common_peg_arena * bound = nullptr;
    std::vector<uint8_t>     ops;
    std::vector<uint32_t>    target; // ref -> rule, or COMMON_PEG_VM_NONE
    std::vector<int>         rule_depth;

    std::vector<frame> frames;
    std::vector<frame> snap_frames;
    uint32_t           snap_nodes = 0;
    uint32_t           snap_iu    = 0;
    bool               snap_valid = false;
    bool               snap_taken = false; // in this run

    common_peg_parse_flags flags_ = COMMON_PEG_PARSE_FLAG_NONE;
    common_peg_vm_result   R;
    bool                   have_R = false;

    bool lenient() const { return flags_ & COMMON_PEG_PARSE_FLAG_LENIENT; }
    bool complete() const { return flags_ & COMMON_PEG_PARSE_FLAG_COMPLETE; }

    void call(uint32_t pid, size_t pos);
    void ret(common_peg_parse_result_type type, size_t start, size_t end);
    void ret_chain(common_peg_parse_result_type type, size_t start, size_t end, uint32_t first, uint32_t last,
                   uint32_t iu_first, uint32_t iu_last);
    void touch(size_t fi, uint8_t stage, size_t pos, size_t aux);
    void truncate(uint32_t node_mark, uint32_t iu_mark);
    void add_iu(frame & f, size_t pos, size_t len);
    void append_chain(frame & f, const common_peg_vm_result & r);

    void step(const common_peg_arena & arena);
};

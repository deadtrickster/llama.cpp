#include "peg-vm.h"

#include "unicode.h"

#include <algorithm>
#include <cctype>
#include <stdexcept>
#include <variant>

// must match RULE_RECURSIVE_LIMIT in peg-parser.cpp
static constexpr int VM_RULE_RECURSIVE_LIMIT = 64;

template <typename T> static size_t vec_bytes(const std::vector<T> & v) {
    return v.capacity() * sizeof(T);
}

static size_t str_bytes(const std::string & s) {
    return s.capacity();
}

void common_peg_vm_tokens::append(size_t base, const std::string & piece, const std::vector<llama_token> & toks) {
    GGML_ASSERT(toks.empty() || toks.size() == piece.size());
    GGML_ASSERT(base + piece.size() <= (size_t) UINT32_MAX);
    for (size_t i = 0; i < toks.size(); i++) {
        if (toks[i] != LLAMA_TOKEN_NULL) {
            v.push_back({ (uint32_t) (base + i), toks[i] });
        }
    }
    nbytes = base + piece.size();
}

void common_peg_vm_tokens::to_dense(std::vector<llama_token> & out, size_t from) const {
    out.assign(nbytes > from ? nbytes - from : 0, LLAMA_TOKEN_NULL);
    for (const auto & t : v) {
        if (t.start >= from && t.start - from < out.size()) {
            out[t.start - from] = t.id;
        }
    }
}

llama_token common_peg_vm_tokens::at(size_t pos) const {
    if (pos > (size_t) UINT32_MAX) {
        return LLAMA_TOKEN_NULL;
    }
    const auto it = std::lower_bound(v.begin(), v.end(), (uint32_t) pos,
                                     [](const token & t, uint32_t p) { return t.start < p; });
    return it != v.end() && it->start == pos ? it->id : LLAMA_TOKEN_NULL;
}

size_t common_peg_vm_tokens::next_start_after(size_t pos) const {
    if (pos > (size_t) UINT32_MAX) {
        return nbytes;
    }
    const auto it = std::upper_bound(v.begin(), v.end(), (uint32_t) pos,
                                     [](uint32_t p, const token & t) { return p < t.start; });
    return it != v.end() ? (size_t) it->start : nbytes;
}

size_t common_peg_vm_tokens::bytes() const {
    return vec_bytes(v);
}

void common_peg_vm_tokens::release() {
    std::vector<token>().swap(v);
    nbytes = 0;
}

template <typename T, typename V> struct vm_index_of;
template <typename T, typename... Ts> struct vm_index_of<T, std::variant<Ts...>> {
    static constexpr size_t value = [] {
        constexpr bool same[] = { std::is_same_v<T, Ts>... };
        for (size_t i = 0; i < sizeof...(Ts); i++) {
            if (same[i]) {
                return i;
            }
        }
        return sizeof...(Ts);
    }();
};
template <typename T> constexpr uint8_t OP = (uint8_t) vm_index_of<T, common_peg_parser_variant>::value;

enum : uint8_t {
    ST_ENTER  = 0,
    ST_CHILD  = 1, // a child result is in R
    ST_RESUME = 2, // a scanning primitive continues at pos
    ST_LOOP   = 3, // repetition: before the next iteration
    ST_FINISH = 4, // repetition: after the last iteration
    ST_REST   = 5, // through: the delimiter matched, the rest returned
    ST_NOMATCH = 6, // through: no branch matched
};

void common_peg_vm::bind(const common_peg_arena & arena) {
    bound = &arena;
    ops.assign(arena.size(), 0);
    for (size_t i = 0; i < arena.size(); i++) {
        ops[i] = (uint8_t) arena.get(i).index();
    }
    rule_depth.assign(arena.size(), 0);
    snap_valid = false;
}

void common_peg_vm::reset_input() {
    text.clear();
    tokens.clear();
    snap_valid = false;
}

void common_peg_vm::append(const std::string & piece, const std::vector<llama_token> & toks) {
    const size_t base = text.size();
    text.append(piece);
    tokens.append(base, piece, toks);
}

size_t common_peg_vm::bytes() const {
    return str_bytes(text) + tokens.bytes() + vec_bytes(nodes) + vec_bytes(iu) + vec_bytes(ops) + vec_bytes(target) +
           vec_bytes(rule_depth) + vec_bytes(frames) + vec_bytes(snap_frames);
}

void common_peg_vm::release() {
    std::string().swap(text);
    tokens.release();
    std::vector<common_peg_vm_node>().swap(nodes);
    std::vector<common_peg_vm_invalid_utf8>().swap(iu);
    std::vector<uint8_t>().swap(ops);
    std::vector<uint32_t>().swap(target);
    std::vector<int>().swap(rule_depth);
    std::vector<frame>().swap(frames);
    std::vector<frame>().swap(snap_frames);
    bound           = nullptr;
    snap_nodes      = 0;
    snap_iu         = 0;
    snap_valid      = false;
    snap_taken      = false;
    flags_          = COMMON_PEG_PARSE_FLAG_NONE;
    R               = {};
    have_R          = false;
    last_resume_pos = 0;
    last_steps      = 0;
}

void common_peg_vm::call(uint32_t pid, size_t pos) {
    frame f;
    f.pid        = pid;
    f.op         = ops[pid];
    f.stage      = ST_ENTER;
    f.i          = 0;
    f.first      = COMMON_PEG_VM_NONE;
    f.last       = COMMON_PEG_VM_NONE;
    f.iu_first   = COMMON_PEG_VM_NONE;
    f.iu_last    = COMMON_PEG_VM_NONE;
    f.c_first    = COMMON_PEG_VM_NONE;
    f.c_last     = COMMON_PEG_VM_NONE;
    f.c_iu_first = COMMON_PEG_VM_NONE;
    f.c_iu_last  = COMMON_PEG_VM_NONE;
    f.node_mark  = (uint32_t) nodes.size();
    f.iu_mark    = (uint32_t) iu.size();
    f.node_mark2 = f.node_mark;
    f.iu_mark2   = f.iu_mark;
    f.start      = pos;
    f.pos        = pos;
    f.aux        = 0;
    frames.push_back(f);
}

// nodes the checkpoint refers to are never reclaimed: what a failure leaves above them is garbage no chain reaches
void common_peg_vm::truncate(uint32_t node_mark, uint32_t iu_mark) {
    const uint32_t pn = snap_valid ? snap_nodes : 0;
    const uint32_t pi = snap_valid ? snap_iu : 0;
    if (node_mark < pn) {
        node_mark = pn;
    }
    if (iu_mark < pi) {
        iu_mark = pi;
    }
    if (node_mark < nodes.size()) {
        nodes.resize(node_mark);
    }
    if (iu_mark < iu.size()) {
        iu.resize(iu_mark);
    }
}

void common_peg_vm::ret_chain(common_peg_parse_result_type type, size_t start, size_t end, uint32_t first,
                              uint32_t last, uint32_t iu_first, uint32_t iu_last) {
    const frame & f = frames.back();
    if (type == COMMON_PEG_PARSE_RESULT_FAIL) {
        truncate(f.node_mark, f.iu_mark);
        first = last = iu_first = iu_last = COMMON_PEG_VM_NONE;
    }
    R.type     = type;
    R.start    = start;
    R.end      = end;
    R.first    = first;
    R.last     = last;
    R.iu_first = iu_first;
    R.iu_last  = iu_last;
    frames.pop_back();
    have_R = true;
}

void common_peg_vm::ret(common_peg_parse_result_type type, size_t start, size_t end) {
    ret_chain(type, start, end, COMMON_PEG_VM_NONE, COMMON_PEG_VM_NONE, COMMON_PEG_VM_NONE, COMMON_PEG_VM_NONE);
}

void common_peg_vm::add_iu(frame & f, size_t pos, size_t len) {
    const uint32_t id = (uint32_t) iu.size();
    iu.push_back({ pos, len, COMMON_PEG_VM_NONE });
    if (f.iu_first == COMMON_PEG_VM_NONE) {
        f.iu_first = id;
    } else {
        iu[f.iu_last].next = id;
    }
    f.iu_last = id;
}

void common_peg_vm::append_chain(frame & f, const common_peg_vm_result & r) {
    if (r.first != COMMON_PEG_VM_NONE) {
        if (f.first == COMMON_PEG_VM_NONE) {
            f.first = r.first;
        } else {
            nodes[f.last].next = r.first;
        }
        f.last = r.last;
    }
    if (r.iu_first != COMMON_PEG_VM_NONE) {
        if (f.iu_first == COMMON_PEG_VM_NONE) {
            f.iu_first = r.iu_first;
        } else {
            iu[f.iu_last].next = r.iu_first;
        }
        f.iu_last = r.iu_last;
    }
}

// The step about to run in frame fi examines the end of the input. Everything before it is final, so the first
// such step of a run is where the next run resumes. stage/pos/aux give the frame's state to resume with.
void common_peg_vm::touch(size_t fi, uint8_t stage, size_t pos, size_t aux) {
    if (snap_taken) {
        return;
    }
    snap_taken = true;
    snap_frames.assign(frames.begin(), frames.end());
    frame & s = snap_frames[fi];
    s.stage   = stage;
    s.pos     = pos;
    s.aux     = aux;
    snap_nodes = (uint32_t) nodes.size();
    snap_iu    = (uint32_t) iu.size();
    snap_valid = true;
}

common_peg_vm_result common_peg_vm::run(const common_peg_arena & arena, common_peg_parse_flags flags, bool resume) {
    if (arena.root() == COMMON_PEG_INVALID_PARSER_ID) {
        throw std::runtime_error("No root parser set");
    }
    flags_     = flags;
    snap_taken = false;
    have_R     = false;
    last_steps = 0;

    if (resume && snap_valid) {
        frames.assign(snap_frames.begin(), snap_frames.end());
        nodes.resize(snap_nodes);
        iu.resize(snap_iu);
        for (const auto & f : frames) {
            if (f.op == OP<common_peg_rule_parser> && f.stage == ST_CHILD) {
                rule_depth[std::get<common_peg_rule_parser>(arena.get(f.pid)).child]++;
            }
        }
        last_resume_pos = frames.empty() ? 0 : frames.back().pos;
    } else {
        snap_valid = false;
        frames.clear();
        nodes.clear();
        iu.clear();
        last_resume_pos = 0;
        call((uint32_t) arena.root(), 0);
    }

    try {
        while (!frames.empty()) {
            step(arena);
            last_steps++;
        }
    } catch (...) {
        snap_valid = false;
        frames.clear();
        rule_depth.assign(rule_depth.size(), 0);
        throw;
    }
    return R;
}

void common_peg_vm::step(const common_peg_arena & arena) {
    using T            = common_peg_parse_result_type;
    constexpr T FAIL   = COMMON_PEG_PARSE_RESULT_FAIL;
    constexpr T OK     = COMMON_PEG_PARSE_RESULT_SUCCESS;
    constexpr T MORE   = COMMON_PEG_PARSE_RESULT_NEED_MORE_INPUT;

    const size_t fi = frames.size() - 1;
    frame &      f  = frames[fi];
    const auto & pv = arena.get(f.pid);
    const size_t n  = text.size();
    const std::string_view sv(text);

    have_R = false;

    switch (f.op) {
        case OP<common_peg_epsilon_parser>:
            ret(OK, f.start, f.start);
            return;

        case OP<common_peg_start_parser>:
            ret(f.start == 0 ? OK : FAIL, f.start, f.start);
            return;

        case OP<common_peg_end_parser>:
            if (f.start >= n) {
                touch(fi, ST_ENTER, f.start, 0);
                ret(OK, f.start, f.start);
            } else {
                ret(FAIL, f.start, f.start);
            }
            return;

        case OP<common_peg_literal_parser>: {
            const auto & lit = std::get<common_peg_literal_parser>(pv).literal;
            size_t pos = f.start;
            for (size_t i = 0; i < lit.size(); ++i) {
                if (pos >= n) {
                    touch(fi, ST_ENTER, f.start, 0);
                    if (!lenient()) {
                        ret(FAIL, f.start, f.start);
                    } else {
                        ret(MORE, f.start, pos);
                    }
                    return;
                }
                if (text[pos] != lit[i]) {
                    ret(FAIL, f.start, f.start);
                    return;
                }
                ++pos;
            }
            ret(OK, f.start, pos);
            return;
        }

        case OP<common_peg_token_parser>:
        case OP<common_peg_token_not_parser>: {
            const size_t start = f.start;
            if (start >= n) {
                touch(fi, ST_ENTER, start, 0);
                ret(lenient() ? MORE : FAIL, start, start);
                return;
            }
            const llama_token tok = tokens.at(start);
            bool              fail;
            if (f.op == OP<common_peg_token_parser>) {
                const auto & p = std::get<common_peg_token_parser>(pv);
                fail = tok != p.token;
            } else {
                const auto & p = std::get<common_peg_token_not_parser>(pv);
                fail = tok == LLAMA_TOKEN_NULL;
                for (size_t k = 0; !fail && k < p.tokens.size(); k++) {
                    fail = p.tokens[k] == tok;
                }
            }
            if (fail) {
                ret(FAIL, start, start);
                return;
            }
            size_t pos = tokens.next_start_after(start);
            if (pos > n) {
                pos = n;
            }
            if (pos >= n) {
                // the piece may go on in the next chunk
                touch(fi, ST_ENTER, start, 0);
            }
            ret(OK, start, pos);
            return;
        }

        case OP<common_peg_any_parser>: {
            auto r = common_parse_utf8_codepoint(sv, f.start);
            if (r.status == utf8_parse_result::INCOMPLETE) {
                touch(fi, ST_ENTER, f.start, 0);
                ret(lenient() ? MORE : FAIL, f.start, f.start);
                return;
            }
            if (r.status == utf8_parse_result::INVALID) {
                ret(FAIL, f.start, f.start);
                return;
            }
            ret(OK, f.start, f.start + r.bytes_consumed);
            return;
        }

        case OP<common_peg_space_parser>: {
            size_t pos = f.stage == ST_RESUME ? f.pos : f.start;
            while (pos < n && std::isspace(static_cast<unsigned char>(text[pos]))) {
                ++pos;
            }
            if (pos >= n) {
                touch(fi, ST_RESUME, pos, 0);
            }
            ret(OK, f.start, pos);
            return;
        }

        case OP<common_peg_chars_parser>: {
            const auto & p     = std::get<common_peg_chars_parser>(pv);
            const size_t start = f.start;
            size_t       pos   = f.stage == ST_RESUME ? f.pos : start;
            int          count = f.stage == ST_RESUME ? (int) f.aux : 0;

            while (p.max_count == -1 || count < p.max_count) {
                auto r = common_parse_utf8_codepoint(sv, pos);
                if (r.status == utf8_parse_result::INCOMPLETE) {
                    touch(fi, ST_RESUME, pos, (size_t) count);
                    if (count >= p.min_count) {
                        ret(OK, start, pos);
                    } else if (!lenient()) {
                        ret(FAIL, start, start);
                    } else {
                        ret(MORE, start, pos);
                    }
                    return;
                }
                if (r.status == utf8_parse_result::INVALID) {
                    if (count >= p.min_count) {
                        ret(OK, start, pos);
                    } else {
                        ret(FAIL, start, start);
                    }
                    return;
                }
                bool matches = false;
                for (const auto & range : p.ranges) {
                    if (range.contains(r.codepoint)) {
                        matches = true;
                        break;
                    }
                }
                if (p.negated) {
                    matches = !matches;
                }
                if (!matches) {
                    break;
                }
                pos += r.bytes_consumed;
                ++count;
            }
            if (count < p.min_count) {
                if (pos >= n) {
                    touch(fi, ST_RESUME, pos, (size_t) count);
                    if (lenient()) {
                        ret(MORE, start, pos);
                        return;
                    }
                }
                ret(FAIL, start, pos);
                return;
            }
            ret(OK, start, pos);
            return;
        }

        case OP<common_peg_string_parser>: {
            const char   delim = std::get<common_peg_string_parser>(pv).delimiter;
            const size_t start = f.start;
            size_t       pos   = f.stage == ST_RESUME ? f.pos : start;
            while (pos < n) {
                const char c = text[pos];
                if (c == delim) {
                    ret(OK, start, pos);
                    return;
                }
                if (c == '\\') {
                    const size_t save = pos;
                    ++pos;
                    if (pos >= n) {
                        touch(fi, ST_RESUME, save, 0);
                        if (!lenient()) {
                            ret(FAIL, start, start);
                        } else {
                            ret(MORE, start, save);
                        }
                        return;
                    }
                    const char e = text[pos];
                    if (e == delim || e == '\\' || e == '/' || e == 'b' || e == 'f' || e == 'n' || e == 'r' ||
                        e == 't') {
                        ++pos;
                        continue;
                    }
                    if (e == 'u') {
                        ++pos;
                        for (int k = 0; k < 4; ++k) {
                            if (pos >= n) {
                                touch(fi, ST_RESUME, save, 0);
                                if (!lenient()) {
                                    ret(FAIL, start, start);
                                } else {
                                    ret(MORE, start, save);
                                }
                                return;
                            }
                            const char h = text[pos];
                            if (!((h >= '0' && h <= '9') || (h >= 'a' && h <= 'f') || (h >= 'A' && h <= 'F'))) {
                                ret(FAIL, start, start);
                                return;
                            }
                            ++pos;
                        }
                        continue;
                    }
                    ret(FAIL, start, start);
                    return;
                }
                auto r = common_parse_utf8_codepoint(sv, pos);
                if (r.status == utf8_parse_result::INCOMPLETE) {
                    touch(fi, ST_RESUME, pos, 0);
                    if (!lenient()) {
                        ret(FAIL, start, start);
                    } else {
                        ret(MORE, start, pos);
                    }
                    return;
                }
                if (r.status == utf8_parse_result::INVALID) {
                    ret(FAIL, start, start);
                    return;
                }
                pos += r.bytes_consumed;
            }
            touch(fi, ST_RESUME, pos, 0);
            ret(lenient() ? MORE : FAIL, start, pos);
            return;
        }

        case OP<common_peg_until_parser>: {
            const auto & p = std::get<common_peg_until_parser>(pv);
            if (!p.include) {
                const auto & matcher = p.matcher;
                const size_t start   = f.start;
                size_t       pos     = f.stage == ST_RESUME ? f.pos : start;
                while (pos < n) {
                    auto st = matcher.next(sv, tokens, pos);
                    if (st.status == utf8_parse_result::INCOMPLETE) {
                        touch(fi, ST_RESUME, pos, 0);
                        if (lenient()) {
                            ret_chain(MORE, start, pos, COMMON_PEG_VM_NONE, COMMON_PEG_VM_NONE, f.iu_first, f.iu_last);
                            return;
                        }
                    }
                    if (st.status != utf8_parse_result::SUCCESS) {
                        add_iu(f, pos, st.bytes_consumed);
                        pos += st.bytes_consumed;
                        continue;
                    }
                    if (st.symbol.is_token() && pos + st.bytes_consumed >= n) {
                        // a token's piece may go on in the next chunk, resume at its start
                        touch(fi, ST_RESUME, pos, 0);
                    }
                    auto match = matcher.check_at(sv, tokens, pos);
                    if (match == common_trie::COMPLETE_MATCH) {
                        ret_chain(OK, start, pos, COMMON_PEG_VM_NONE, COMMON_PEG_VM_NONE, f.iu_first, f.iu_last);
                        return;
                    }
                    if (match == common_trie::PARTIAL_MATCH) {
                        touch(fi, ST_RESUME, pos, 0);
                        if (!complete()) {
                            ret_chain(OK, start, pos, COMMON_PEG_VM_NONE, COMMON_PEG_VM_NONE, f.iu_first, f.iu_last);
                            return;
                        }
                    }
                    pos += st.bytes_consumed;
                }
                touch(fi, ST_RESUME, pos, 0);
                ret_chain(lenient() ? MORE : OK, start, pos, COMMON_PEG_VM_NONE, COMMON_PEG_VM_NONE, f.iu_first,
                          f.iu_last);
                return;
            }

            // through: content, then the first branch whose delimiter and rest follow it
            const size_t nb = p.branches.size();
            if (f.stage == ST_ENTER) {
                f.stage = ST_CHILD;
                call((uint32_t) p.content, f.start);
                return;
            }
            if (f.stage == ST_CHILD) {
                if (R.fail() || R.need_more_input()) {
                    ret_chain(R.type, R.start, R.end, R.first, R.last, R.iu_first, R.iu_last);
                    return;
                }
                f.aux        = R.end;
                f.first      = R.first;
                f.last       = R.last;
                f.iu_first   = R.iu_first;
                f.iu_last    = R.iu_last;
                f.c_first    = f.first;
                f.c_last     = f.last;
                f.c_iu_first = f.iu_first;
                f.c_iu_last  = f.iu_last;
                f.node_mark2 = (uint32_t) nodes.size();
                f.iu_mark2   = (uint32_t) iu.size();
                f.i          = 0;
                f.pos        = f.aux;
                f.stage      = ST_RESUME; // waiting for the delimiter
                call((uint32_t) p.branches[0].delimiter, f.pos);
                return;
            }
            if (f.stage == ST_RESUME || f.stage == ST_REST) {
                bool next_branch = false;
                if (R.fail()) {
                    next_branch = true;
                } else {
                    append_chain(f, R);
                    f.pos = R.end;
                    if (R.need_more_input()) {
                        ret_chain(MORE, f.start, f.pos, f.first, f.last, f.iu_first, f.iu_last);
                        return;
                    }
                    const auto rest = p.branches[f.i].rest;
                    if (f.stage == ST_RESUME && rest != COMMON_PEG_INVALID_PARSER_ID) {
                        f.stage = ST_REST;
                        call((uint32_t) rest, f.pos);
                        return;
                    }
                    ret_chain(OK, f.start, f.pos, f.first, f.last, f.iu_first, f.iu_last);
                    return;
                }
                if (next_branch) {
                    truncate(f.node_mark2, f.iu_mark2);
                    f.first    = f.c_first;
                    f.last     = f.c_last;
                    f.iu_first = f.c_iu_first;
                    f.iu_last  = f.c_iu_last;
                    f.i++;
                    if (f.i < nb) {
                        f.pos   = f.aux;
                        f.stage = ST_RESUME;
                        call((uint32_t) p.branches[f.i].delimiter, f.pos);
                        return;
                    }
                    f.stage = ST_NOMATCH;
                }
            }
            // ST_NOMATCH
            const size_t pos = f.aux;
            if (p.optional) {
                const bool at_end = pos == n;
                if (at_end || pos > n) {
                    touch(fi, ST_NOMATCH, f.pos, f.aux);
                }
                if (at_end) {
                    ret_chain(lenient() ? MORE : OK, f.start, pos, f.first, f.last, f.iu_first, f.iu_last);
                    return;
                }
            }
            ret(FAIL, f.start, pos);
            return;
        }

        case OP<common_peg_sequence_parser>: {
            const auto & ch = std::get<common_peg_sequence_parser>(pv).children;
            if (f.stage == ST_ENTER) {
                if (ch.empty()) {
                    ret(OK, f.start, f.start);
                    return;
                }
                f.stage = ST_CHILD;
                f.i     = 0;
                f.pos   = f.start;
                call((uint32_t) ch[0], f.pos);
                return;
            }
            if (R.fail()) {
                ret(FAIL, f.start, R.end);
                return;
            }
            append_chain(f, R);
            if (R.need_more_input()) {
                ret_chain(MORE, f.start, R.end, f.first, f.last, f.iu_first, f.iu_last);
                return;
            }
            f.pos = R.end;
            f.i++;
            if (f.i == ch.size()) {
                ret_chain(OK, f.start, f.pos, f.first, f.last, f.iu_first, f.iu_last);
                return;
            }
            call((uint32_t) ch[f.i], f.pos);
            return;
        }

        case OP<common_peg_choice_parser>: {
            const auto & ch = std::get<common_peg_choice_parser>(pv).children;
            if (f.stage == ST_ENTER) {
                if (ch.empty()) {
                    ret(FAIL, f.start, f.start);
                    return;
                }
                f.stage = ST_CHILD;
                f.i     = 0;
                call((uint32_t) ch[0], f.start);
                return;
            }
            if (!R.fail()) {
                ret_chain(R.type, R.start, R.end, R.first, R.last, R.iu_first, R.iu_last);
                return;
            }
            f.i++;
            if (f.i == ch.size()) {
                ret(FAIL, f.start, f.start);
                return;
            }
            call((uint32_t) ch[f.i], f.start);
            return;
        }

        case OP<common_peg_repetition_parser>: {
            const auto & p = std::get<common_peg_repetition_parser>(pv);
            if (f.stage == ST_ENTER) {
                f.pos   = f.start;
                f.i     = 0;
                f.stage = ST_LOOP;
            } else if (f.stage == ST_CHILD) {
                if (R.success()) {
                    if (R.end == f.pos) {
                        // an empty match is dropped, and stops the loop
                        truncate(f.node_mark2, f.iu_mark2);
                        f.stage = ST_FINISH;
                    } else {
                        append_chain(f, R);
                        f.pos = R.end;
                        f.i++;
                        f.stage = ST_LOOP;
                    }
                } else if (R.need_more_input()) {
                    append_chain(f, R);
                    ret_chain(MORE, f.start, R.end, f.first, f.last, f.iu_first, f.iu_last);
                    return;
                } else {
                    f.stage = ST_FINISH;
                }
            }
            if (f.stage == ST_LOOP) {
                if (p.max_count == -1 || (int) f.i < p.max_count) {
                    if (f.pos >= n) {
                        touch(fi, ST_LOOP, f.pos, 0);
                        f.stage = ST_FINISH;
                    } else {
                        f.node_mark2 = (uint32_t) nodes.size();
                        f.iu_mark2   = (uint32_t) iu.size();
                        f.stage      = ST_CHILD;
                        call((uint32_t) p.child, f.pos);
                        return;
                    }
                } else {
                    f.stage = ST_FINISH;
                }
            }
            // ST_FINISH
            if (p.min_count > 0 && (int) f.i < p.min_count) {
                if (f.pos >= n) {
                    touch(fi, ST_FINISH, f.pos, 0);
                    if (lenient()) {
                        ret_chain(MORE, f.start, f.pos, f.first, f.last, f.iu_first, f.iu_last);
                        return;
                    }
                }
                ret(FAIL, f.start, f.pos);
                return;
            }
            ret_chain(OK, f.start, f.pos, f.first, f.last, f.iu_first, f.iu_last);
            return;
        }

        case OP<common_peg_and_parser>:
        case OP<common_peg_not_parser>: {
            if (f.stage == ST_ENTER) {
                f.stage = ST_CHILD;
                const auto c = f.op == OP<common_peg_and_parser> ? std::get<common_peg_and_parser>(pv).child :
                                                                   std::get<common_peg_not_parser>(pv).child;
                call((uint32_t) c, f.start);
                return;
            }
            // a lookahead consumes nothing and keeps nothing it saw
            truncate(f.node_mark, f.iu_mark);
            if (f.op == OP<common_peg_and_parser>) {
                ret(R.type, f.start, f.start);
            } else if (R.success()) {
                ret(FAIL, f.start, f.start);
            } else if (R.need_more_input()) {
                ret(MORE, f.start, f.start);
            } else {
                ret(OK, f.start, f.start);
            }
            return;
        }

        case OP<common_peg_atomic_parser>:
            if (f.stage == ST_ENTER) {
                f.stage = ST_CHILD;
                call((uint32_t) std::get<common_peg_atomic_parser>(pv).child, f.start);
                return;
            }
            if (R.need_more_input()) {
                ret_chain(R.type, R.start, R.end, COMMON_PEG_VM_NONE, COMMON_PEG_VM_NONE, R.iu_first, R.iu_last);
            } else {
                ret_chain(R.type, R.start, R.end, R.first, R.last, R.iu_first, R.iu_last);
            }
            return;

        case OP<common_peg_schema_parser>:
        case OP<common_peg_gbnf_parser>:
        case OP<common_peg_ref_parser>:
            if (f.stage == ST_ENTER) {
                f.stage = ST_CHILD;
                common_peg_parser_id c;
                if (f.op == OP<common_peg_schema_parser>) {
                    c = std::get<common_peg_schema_parser>(pv).child;
                } else if (f.op == OP<common_peg_gbnf_parser>) {
                    c = std::get<common_peg_gbnf_parser>(pv).child;
                } else {
                    c = arena.get_rule(std::get<common_peg_ref_parser>(pv).name);
                }
                call((uint32_t) c, f.start);
                return;
            }
            ret_chain(R.type, R.start, R.end, R.first, R.last, R.iu_first, R.iu_last);
            return;

        case OP<common_peg_rule_parser>:
        case OP<common_peg_tag_parser>: {
            const bool is_rule = f.op == OP<common_peg_rule_parser>;
            const auto c = is_rule ? std::get<common_peg_rule_parser>(pv).child : std::get<common_peg_tag_parser>(pv).child;
            if (f.stage == ST_ENTER) {
                if (is_rule) {
                    if (rule_depth[c] >= VM_RULE_RECURSIVE_LIMIT) {
                        throw common_peg_recursion_error("input is nested more than " +
                                                         std::to_string(VM_RULE_RECURSIVE_LIMIT) + " levels deep");
                    }
                    rule_depth[c]++;
                }
                f.stage = ST_CHILD;
                call((uint32_t) c, f.start);
                return;
            }
            if (is_rule) {
                rule_depth[c]--;
            }
            if (R.fail()) {
                ret(FAIL, R.start, R.end);
                return;
            }
            const uint32_t id = (uint32_t) nodes.size();
            common_peg_vm_node node;
            node.pid        = f.pid;
            node.first      = R.first;
            node.last       = R.last;
            node.next       = COMMON_PEG_VM_NONE;
            node.iu_first   = R.iu_first;
            node.iu_last    = R.iu_last;
            node.start      = R.start;
            node.end        = R.end;
            node.is_tag     = !is_rule;
            node.is_partial = R.need_more_input();
            nodes.push_back(node);
            ret_chain(R.type, R.start, R.end, id, id, R.iu_first, R.iu_last);
            return;
        }

        default:
            GGML_ABORT("peg vm: unknown parser kind");
    }
}

void common_peg_vm::to_ast(const common_peg_arena & arena, const common_peg_vm_result & res, common_peg_ast_arena & ast,
                           common_peg_parse_result & out) const {
    static const std::string empty;
    ast.clear();
    std::vector<common_peg_ast_id> children;
    std::vector<common_peg_invalid_utf8> inv;
    for (size_t i = 0; i < nodes.size(); i++) {
        const auto & nd = nodes[i];
        children.clear();
        for (uint32_t c = nd.first; c != COMMON_PEG_VM_NONE; c = nodes[c].next) {
            children.push_back(c);
            if (c == nd.last) {
                break;
            }
        }
        inv.clear();
        for (uint32_t k = nd.iu_first; k != COMMON_PEG_VM_NONE; k = iu[k].next) {
            inv.push_back({ iu[k].pos, iu[k].len });
            if (k == nd.iu_last) {
                break;
            }
        }
        std::string_view tv;
        if (nd.start < text.size()) {
            tv = std::string_view(text).substr(nd.start, nd.end - nd.start);
        }
        const auto & pv = arena.get(nd.pid);
        const std::string & rule = nd.is_tag ? empty : std::get<common_peg_rule_parser>(pv).name;
        const std::string & tag  = nd.is_tag ? std::get<common_peg_tag_parser>(pv).tag : empty;
        ast.add_node(rule, tag, nd.start, nd.end, tv, children, nd.is_partial, inv);
    }
    std::vector<common_peg_ast_id> top;
    for (uint32_t c = res.first; c != COMMON_PEG_VM_NONE; c = nodes[c].next) {
        top.push_back(c);
        if (c == res.last) {
            break;
        }
    }
    inv.clear();
    for (uint32_t k = res.iu_first; k != COMMON_PEG_VM_NONE; k = iu[k].next) {
        inv.push_back({ iu[k].pos, iu[k].len });
        if (k == res.iu_last) {
            break;
        }
    }
    out = common_peg_parse_result(res.type, res.start, res.end, std::move(top), std::move(inv));
}

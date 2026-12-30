#include "llama-grammar.h"

#include "llama-impl.h"
#include "llama-vocab.h"
#include "llama-sampler.h"

#include <cmath>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <set>
#include <numeric>
#include <stdexcept>

#define MAX_REPETITION_THRESHOLD 2000
#define GRAMMAR_RECURSIVE_LIMIT 256
//
// helpers
//

// NOTE: assumes valid utf8 (but checks for overrun)
static std::pair<uint32_t, const char *> decode_utf8(const char * src) {
    static const int lookup[] = { 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4 };
    uint8_t  first_byte = static_cast<uint8_t>(*src);
    uint8_t  highbits   = first_byte >> 4;
    int      len        = lookup[highbits];
    uint8_t  mask       = (1 << (8 - len)) - 1;
    uint32_t value      = first_byte & mask;
    const char * end    = src + len; // may overrun!
    const char * pos    = src + 1;
    for ( ; pos < end && *pos; pos++) {
        value = (value << 6) + (static_cast<uint8_t>(*pos) & 0x3F);
    }
    return std::make_pair(value, pos);
}

// decodes the NUL-terminated src continuing partial_start into out (room for strlen(src) + 1), a 0 after the code
// points; an invalid sequence yields the single 0 and n_remain < 0. returns the count written, the 0 included.
static size_t llama_grammar_decode_utf8_into(
        const char         * pos,
        llama_partial_utf8   partial_start,
        uint32_t           * out,
        llama_partial_utf8 * partial_end) {
    static const int lookup[] = { 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 2, 2, 3, 4 };

    size_t   n        = 0;
    uint32_t value    = partial_start.value;
    int      n_remain = partial_start.n_remain;

    // continue previous decode, if applicable
    while (*pos != 0 && n_remain > 0) {
        uint8_t next_byte = static_cast<uint8_t>(*pos);
        if ((next_byte >> 6) != 2) {
            // invalid sequence, abort
            out[0]       = 0;
            *partial_end = { 0, -1 };
            return 1;
        }
        value = (value << 6) + (next_byte & 0x3F);
        ++pos;
        --n_remain;
    }

    if (partial_start.n_remain > 0 && n_remain == 0) {
        out[n++] = value;
    }

    // decode any subsequent utf-8 sequences, which may end in an incomplete one
    while (*pos != 0) {
        uint8_t first_byte = static_cast<uint8_t>(*pos);
        uint8_t highbits   = first_byte >> 4;
        n_remain   = lookup[highbits] - 1;

        if (n_remain < 0) {
            // invalid sequence, abort
            out[0]       = 0;
            *partial_end = { 0, n_remain };
            return 1;
        }

        uint8_t mask  = (1 << (7 - n_remain)) - 1;
        value = first_byte & mask;

        ++pos;
        while (*pos != 0 && n_remain > 0) {
            value = (value << 6) + (static_cast<uint8_t>(*pos) & 0x3F);
            ++pos;
            --n_remain;
        }
        if (n_remain == 0) {
            out[n++] = value;
        }
    }
    out[n++] = 0;

    *partial_end = { value, n_remain };
    return n;
}

std::pair<std::vector<uint32_t>, llama_partial_utf8> llama_grammar_decode_utf8(
        const std::string  & src,
        llama_partial_utf8   partial_start) {
    std::vector<uint32_t> code_points(strlen(src.c_str()) + 1);
    llama_partial_utf8    partial_end;
    code_points.resize(llama_grammar_decode_utf8_into(src.c_str(), partial_start, code_points.data(), &partial_end));
    return std::make_pair(std::move(code_points), partial_end);
}

llama_grammar_vocab::llama_grammar_vocab(const llama_vocab & vocab) {
    const uint32_t n_vocab = vocab.n_tokens();

    size_t n_cps = 0;
    for (uint32_t id = 0; id < n_vocab; id++) {
        n_cps += strlen(vocab.token_to_piece(id).c_str()) + 1;
    }

    cps.resize(n_cps);
    off.resize(n_vocab);
    end.resize(n_vocab);
    flags.resize(n_vocab);

    size_t at = 0;
    for (uint32_t id = 0; id < n_vocab; id++) {
        const std::string & piece = vocab.token_to_piece(id);

        uint8_t f = 0;
        if (vocab.is_eog(id)) {
            f |= FLAG_EOG;
        }
        if (piece.empty() || piece[0] == 0) {
            f |= FLAG_EMPTY;
        } else if ((static_cast<uint8_t>(piece[0]) >> 6) == 2) {
            f |= FLAG_CONT;
            cont_cps += strlen(piece.c_str()) + 1;
        }
        flags[id] = f;

        const size_t n = llama_grammar_decode_utf8_into(piece.c_str(), { 0, 0 }, cps.data() + at, &end[id]);
        off[id] = (uint32_t) at;
        at += n;
        max_cps = std::max(max_cps, (uint32_t) n);
    }
    cps.resize(at);
    cps.shrink_to_fit();

    n_len_ge.assign(max_cps + 1, 0);
    for (uint32_t id = 0; id < n_vocab; id++) {
        const uint32_t * p = cps.data() + off[id];
        uint32_t n = 0;
        while (p[n] != 0) {
            n++;
        }
        n_len_ge[n]++;
    }
    for (uint32_t d = max_cps; d-- > 0; ) {
        n_len_ge[d] += n_len_ge[d + 1];
    }
}

static bool is_digit_char(char c) {
    return '0' <= c && c <= '9';
}

static bool is_word_char(char c) {
    return ('a' <= c && c <= 'z') || ('A' <= c && c <= 'Z') || c == '-' || is_digit_char(c);
}

static std::pair<uint32_t, const char *> parse_hex(const char * src, int size) {
    const char * pos   = src;
    const char * end   = src + size;
    uint32_t     value = 0;
    for ( ; pos < end && *pos; pos++) {
        value <<= 4;
        char c = *pos;
        if ('a' <= c && c <= 'f') {
            value += c - 'a' + 10;
        } else if ('A' <= c && c <= 'F') {
            value += c - 'A' + 10;
        } else if ('0' <= c && c <= '9') {
            value += c - '0';
        } else {
            break;
        }
    }
    if (pos != end) {
        throw std::runtime_error("expecting " + std::to_string(size) + " hex chars at " + src);
    }
    return std::make_pair(value, pos);
}

static const char * parse_space(const char * src, bool newline_ok) {
    const char * pos = src;
    while (*pos == ' ' || *pos == '\t' || *pos == '#' ||
            (newline_ok && (*pos == '\r' || *pos == '\n'))) {
        if (*pos == '#') {
            while (*pos && *pos != '\r' && *pos != '\n') {
                pos++;
            }
        } else {
            pos++;
        }
    }
    return pos;
}

static const char * parse_name(const char * src) {
    const char * pos = src;
    while (is_word_char(*pos)) {
        pos++;
    }
    if (pos == src) {
        throw std::runtime_error(std::string("expecting name at ") + src);
    }
    return pos;
}

static const char * parse_int(const char * src) {
    const char * pos = src;
    while (is_digit_char(*pos)) {
        pos++;
    }
    if (pos == src) {
        throw std::runtime_error(std::string("expecting integer at ") + src);
    }
    return pos;
}

static std::pair<uint32_t, const char *> parse_char(const char * src) {
    if (*src == '\\') {
        switch (src[1]) {
            case 'x': return parse_hex(src + 2, 2);
            case 'u': return parse_hex(src + 2, 4);
            case 'U': return parse_hex(src + 2, 8);
            case 't': return std::make_pair('\t', src + 2);
            case 'r': return std::make_pair('\r', src + 2);
            case 'n': return std::make_pair('\n', src + 2);
            case '\\':
            case '"':
            case '[':
            case ']':
            case '-':
                      return std::make_pair(src[1], src + 2);
            default:
                      throw std::runtime_error(std::string("unknown escape at ") + src);
        }
    } else if (*src) {
        return decode_utf8(src);
    }
    throw std::runtime_error("unexpected end of input");
}

static std::pair<uint32_t, const char *> parse_token_id(const char * src) {
    const char * int_end = parse_int(src);
    unsigned long id = std::stoul(std::string(src, int_end - src));
    if (id > std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error(std::string("parsed token id is too big at ") + src);
    }
    return std::make_pair(static_cast<uint32_t>(id), int_end);
}

static const char * parse_token(const llama_vocab * vocab, const char * src, llama_gretype type, llama_grammar_rule & rule) {
    const char * pos = src;
    if (*pos != '<') {
        throw std::runtime_error(std::string("expecting '<' at ") + pos);
    }
    pos++;

    // Parse <[id,id-id,...]>
    if (*pos == '[') {
        pos++;
        const size_t start = rule.size();
        while (true) {
            auto id_pair = parse_token_id(pos);
            uint32_t token_id = id_pair.first;
            pos = id_pair.second;
            rule.push_back({rule.size() == start ? type : LLAMA_GRETYPE_TOKEN_ALT, token_id});
            if (*pos == '-') {
                pos++;
                auto end_pair = parse_token_id(pos);
                if (end_pair.first < token_id) {
                    throw std::runtime_error(std::string("invalid token range at ") + pos);
                }
                pos = end_pair.second;
                rule.push_back({LLAMA_GRETYPE_TOKEN_RNG_UPPER, end_pair.first});
            }
            if (*pos != ',') {
                break;
            }
            pos++;
        }
        if (*pos != ']') {
            throw std::runtime_error(std::string("expecting ']' at ") + pos);
        }
        pos++;
        if (*pos != '>') {
            throw std::runtime_error(std::string("expecting '>' at ") + pos);
        }
        pos++;
        return pos;
    }

    if (vocab == nullptr) {
        throw std::runtime_error(std::string("no vocab to parse token at ") + src);
    }

    // Parse <token> and tokenize to obtain the token id
    while (*pos != 0 && *pos != '>') {
        pos++;
    }
    if (*pos != '>') {
        throw std::runtime_error(std::string("expecting '>' at ") + pos);
    }
    pos++;

    llama_token tokens[2];
    int32_t n_tokens = vocab->tokenize(src, static_cast<int32_t>(pos - src), tokens, 2, false, true);
    if (n_tokens != 1) {
        // must tokenize to exactly 1 token
        throw std::runtime_error("invalid token '" + std::string(src, pos - src) + "'");
    }
    rule.push_back({type, static_cast<uint32_t>(tokens[0])});
    return pos;
}

static void print_grammar_char(FILE * file, uint32_t c) {
    if (0x20 <= c && c <= 0x7f) {
        fprintf(file, "%c", static_cast<char>(c));
    } else {
        // cop out of encoding UTF-8
        fprintf(file, "<U+%04X>", c);
    }
}

static bool is_token_element(llama_grammar_element elem) {
    switch (elem.type) {
        case LLAMA_GRETYPE_TOKEN:           return true;
        case LLAMA_GRETYPE_TOKEN_NOT:       return true;
        case LLAMA_GRETYPE_TOKEN_ALT:       return true;
        case LLAMA_GRETYPE_TOKEN_RNG_UPPER: return true;
        default:                            return false;
    }
}

static bool is_char_element(llama_grammar_element elem) {
    switch (elem.type) {
        case LLAMA_GRETYPE_CHAR:           return true;
        case LLAMA_GRETYPE_CHAR_NOT:       return true;
        case LLAMA_GRETYPE_CHAR_ALT:       return true;
        case LLAMA_GRETYPE_CHAR_RNG_UPPER: return true;
        case LLAMA_GRETYPE_CHAR_ANY:       return true;
        default:                           return false;
    }
}

static void print_rule_binary(FILE * file, const llama_grammar_rule & rule) {
    for (auto elem : rule) {
        switch (elem.type) {
            case LLAMA_GRETYPE_END:             fprintf(file, "END");             break;
            case LLAMA_GRETYPE_ALT:             fprintf(file, "ALT");             break;
            case LLAMA_GRETYPE_RULE_REF:        fprintf(file, "RULE_REF");        break;
            case LLAMA_GRETYPE_CHAR:            fprintf(file, "CHAR");            break;
            case LLAMA_GRETYPE_CHAR_NOT:        fprintf(file, "CHAR_NOT");        break;
            case LLAMA_GRETYPE_CHAR_RNG_UPPER:  fprintf(file, "CHAR_RNG_UPPER");  break;
            case LLAMA_GRETYPE_CHAR_ALT:        fprintf(file, "CHAR_ALT");        break;
            case LLAMA_GRETYPE_CHAR_ANY:        fprintf(file, "CHAR_ANY");        break;
            case LLAMA_GRETYPE_TOKEN:           fprintf(file, "TOKEN");           break;
            case LLAMA_GRETYPE_TOKEN_NOT:       fprintf(file, "TOKEN_NOT");       break;
            case LLAMA_GRETYPE_TOKEN_RNG_UPPER: fprintf(file, "TOKEN_RNG_UPPER"); break;
            case LLAMA_GRETYPE_TOKEN_ALT:       fprintf(file, "TOKEN_ALT");       break;
        }
        switch (elem.type) {
            case LLAMA_GRETYPE_END:
            case LLAMA_GRETYPE_ALT:
            case LLAMA_GRETYPE_RULE_REF:
                fprintf(file, "(%u) ", elem.value);
                break;
            case LLAMA_GRETYPE_CHAR:
            case LLAMA_GRETYPE_CHAR_NOT:
            case LLAMA_GRETYPE_CHAR_RNG_UPPER:
            case LLAMA_GRETYPE_CHAR_ALT:
            case LLAMA_GRETYPE_CHAR_ANY:
                fprintf(file, "(\"");
                print_grammar_char(file, elem.value);
                fprintf(file, "\") ");
                break;
            case LLAMA_GRETYPE_TOKEN:
                fprintf(file, "<[");
                fprintf(file, "%u", elem.value);
                fprintf(file, "]> ");
                break;
            case LLAMA_GRETYPE_TOKEN_NOT:
                fprintf(file, "!");
                fprintf(file, "<[");
                fprintf(file, "%u", elem.value);
                fprintf(file, "]> ");
                break;
            case LLAMA_GRETYPE_TOKEN_RNG_UPPER:
            case LLAMA_GRETYPE_TOKEN_ALT:
                fprintf(file, "(%u) ", elem.value);
                break;
        }
    }
    fprintf(file, "\n");
}

static void print_rule(
        FILE     * file,
        uint32_t   rule_id,
        const llama_grammar_rule & rule,
        const std::map<uint32_t, std::string> & symbol_id_names) {
    if (rule.empty() || rule.back().type != LLAMA_GRETYPE_END) {
        throw std::runtime_error(
            "malformed rule, does not end with LLAMA_GRETYPE_END: " + std::to_string(rule_id));
    }
    fprintf(file, "%s ::= ", symbol_id_names.at(rule_id).c_str());
    for (size_t i = 0, end = rule.size() - 1; i < end; i++) {
        llama_grammar_element elem = rule[i];
        switch (elem.type) {
            case LLAMA_GRETYPE_END:
                throw std::runtime_error(
                    "unexpected end of rule: " + std::to_string(rule_id) + "," +
                    std::to_string(i));
            case LLAMA_GRETYPE_ALT:
                fprintf(file, "| ");
                break;
            case LLAMA_GRETYPE_RULE_REF:
                fprintf(file, "%s ", symbol_id_names.at(elem.value).c_str());
                break;
            case LLAMA_GRETYPE_CHAR:
                fprintf(file, "[");
                print_grammar_char(file, elem.value);
                break;
            case LLAMA_GRETYPE_CHAR_NOT:
                fprintf(file, "[^");
                print_grammar_char(file, elem.value);
                break;
            case LLAMA_GRETYPE_CHAR_RNG_UPPER:
                if (i == 0 || !is_char_element(rule[i - 1])) {
                    throw std::runtime_error(
                        "LLAMA_GRETYPE_CHAR_RNG_UPPER without preceding char: " +
                        std::to_string(rule_id) + "," + std::to_string(i));
                }
                fprintf(file, "-");
                print_grammar_char(file, elem.value);
                break;
            case LLAMA_GRETYPE_CHAR_ALT:
                if (i == 0 || !is_char_element(rule[i - 1])) {
                    throw std::runtime_error(
                        "LLAMA_GRETYPE_CHAR_ALT without preceding char: " +
                        std::to_string(rule_id) + "," + std::to_string(i));
                }
                print_grammar_char(file, elem.value);
                break;
            case LLAMA_GRETYPE_CHAR_ANY:
                fprintf(file, ".");
                break;
            case LLAMA_GRETYPE_TOKEN:
                fprintf(file, "<[");
                fprintf(file, "%u", elem.value);
                break;
            case LLAMA_GRETYPE_TOKEN_NOT:
                fprintf(file, "!");
                fprintf(file, "<[");
                fprintf(file, "%u", elem.value);
                break;
            case LLAMA_GRETYPE_TOKEN_RNG_UPPER:
                if (i == 0 || !is_token_element(rule[i - 1])) {
                    throw std::runtime_error(
                        "LLAMA_GRETYPE_TOKEN_RNG_UPPER without preceding token: " +
                        std::to_string(rule_id) + "," + std::to_string(i));
                }
                fprintf(file, "-%u", elem.value);
                break;
            case LLAMA_GRETYPE_TOKEN_ALT:
                if (i == 0 || !is_token_element(rule[i - 1])) {
                    throw std::runtime_error(
                        "LLAMA_GRETYPE_TOKEN_ALT without preceding token: " +
                        std::to_string(rule_id) + "," + std::to_string(i));
                }
                fprintf(file, ",%u", elem.value);
                break;
        }
        if (is_token_element(elem) &&
                rule[i + 1].type != LLAMA_GRETYPE_TOKEN_ALT && rule[i + 1].type != LLAMA_GRETYPE_TOKEN_RNG_UPPER) {
            fprintf(file, "]> ");
        }
        if (is_char_element(elem)) {
            switch (rule[i + 1].type) {
                case LLAMA_GRETYPE_CHAR_ALT:
                case LLAMA_GRETYPE_CHAR_RNG_UPPER:
                case LLAMA_GRETYPE_CHAR_ANY:
                    break;
                default:
                    fprintf(file, "] ");
            }
        }
    }
    fprintf(file, "\n");
}

//
// Regex utilities
//

// the longest text one match of an ECMAScript pattern can take, in bytes of UTF-8: SIZE_MAX when a repetition
// has no upper bound, or the pattern uses something this does not model (a backreference, an unknown group)
static size_t llama_grammar_pattern_max_len(const std::string & pattern) {
    constexpr size_t cp_max = 4; // one code point of a class, a dot or a unicode escape

    struct parser {
        const std::string & s;
        size_t i = 0;

        static size_t sat(size_t a, size_t b) {
            const size_t inf = (size_t) -1;
            return (a == inf || b == inf || a > inf - b) ? inf : a + b;
        }

        // alternatives of concatenations
        size_t alt() {
            size_t best = cat();
            while (i < s.size() && s[i] == '|') {
                ++i;
                best = std::max(best, cat());
            }
            return best;
        }

        size_t cat() {
            size_t sum = 0;
            while (i < s.size() && s[i] != '|' && s[i] != ')') {
                sum = sat(sum, quantified());
            }
            return sum;
        }

        size_t quantified() {
            const size_t one = atom();
            if (i >= s.size()) {
                return one;
            }
            const char c = s[i];
            size_t hi = 0; // 0 = not quantified
            if (c == '?') {
                ++i;
                hi = 1;
            } else if (c == '*') {
                ++i;
                hi = (size_t) -1;
            } else if (c == '+') {
                ++i;
                hi = (size_t) -1;
            } else if (c == '{') {
                size_t j = i + 1;
                size_t lo = 0;
                size_t n = 0;
                while (j < s.size() && std::isdigit((unsigned char) s[j]) && n++ < 9) {
                    lo = lo * 10 + (size_t) (s[j++] - '0');
                }
                if (j > i + 1) {
                    if (j < s.size() && s[j] == '}') {
                        hi = lo;
                        i = j + 1;
                    } else if (j < s.size() && s[j] == ',') {
                        size_t k = j + 1;
                        size_t m = 0;
                        size_t n2 = 0;
                        while (k < s.size() && std::isdigit((unsigned char) s[k]) && n2++ < 9) {
                            m = m * 10 + (size_t) (s[k++] - '0');
                        }
                        if (k < s.size() && s[k] == '}') {
                            hi = k == j + 1 ? (size_t) -1 : m;
                            i = k + 1;
                        }
                    }
                }
            }
            if (hi == 0) {
                return one; // not quantified
            }
            if (i < s.size() && s[i] == '?') {
                ++i; // lazy quantifier: the lengths are the same
            }
            if (hi == (size_t) -1) {
                return one == 0 ? 0 : (size_t) -1; // a repetition over text: no upper bound
            }
            if (one != 0 && hi > ((size_t) -1) / one) {
                return (size_t) -1;
            }
            return hi * one;
        }

        size_t atom() {
            const char c = s[i];
            if (c == '^' || c == '$') {
                ++i;
                return 0;
            }
            if (c == '.') {
                ++i;
                return cp_max;
            }
            if (c == '[') {
                size_t j = i + 1;
                if (j < s.size() && s[j] == '^') {
                    ++j;
                }
                if (j < s.size() && s[j] == ']') {
                    ++j;
                }
                for (; j < s.size(); j++) {
                    if (s[j] == '\\' && j + 1 < s.size()) {
                        ++j;
                        continue;
                    }
                    if (s[j] == ']') {
                        i = j + 1;
                        return cp_max;
                    }
                }
                return (size_t) -1; // unterminated class
            }
            if (c == '\\') {
                ++i;
                if (i >= s.size()) {
                    return 1;
                }
                const char e = s[i++];
                if (e == 'b' || e == 'B') {
                    return 0;
                }
                if (e >= '1' && e <= '9') {
                    return (size_t) -1; // backreference: not modelled
                }
                return cp_max;
            }
            if (c == '(') {
                ++i;
                if (i < s.size() && s[i] == '?') {
                    if (i + 1 < s.size() && (s[i + 1] == '=' || s[i + 1] == '!')) {
                        i += 2;
                        alt();
                        if (i < s.size() && s[i] == ')') {
                            ++i;
                            return 0; // lookahead consumes nothing
                        }
                        return (size_t) -1;
                    }
                    if (i + 1 < s.size() && s[i + 1] == ':') {
                        i += 2;
                    } else if (i + 1 < s.size() && s[i + 1] == '<' && i + 2 < s.size() && s[i + 2] != '=' && s[i + 2] != '!') {
                        while (i < s.size() && s[i] != '>') {
                            ++i;
                        }
                        if (i < s.size()) {
                            ++i;
                        }
                    } else {
                        return (size_t) -1; // an unknown (?...) construct
                    }
                }
                const size_t inner = alt();
                if (i < s.size() && s[i] == ')') {
                    ++i;
                    return inner;
                }
                return (size_t) -1;
            }
            if (c == ')' || c == '*' || c == '+' || c == '?') {
                return (size_t) -1; // unbalanced
            }
            // a literal character: its length in bytes
            const unsigned char u = (unsigned char) s[i];
            if (u < 0x80) {
                ++i;
                return 1;
            }
            size_t len = 1;
            if ((u & 0xE0) == 0xC0) {
                len = 2;
            } else if ((u & 0xF0) == 0xE0) {
                len = 3;
            } else if ((u & 0xF8) == 0xF0) {
                len = 4;
            }
            i = std::min(s.size(), i + len);
            return len;
        }
    };

    parser p{ pattern };
    const size_t n = p.alt();
    return p.i == pattern.size() ? n : (size_t) -1;
}

size_t llama_grammar_trigger_pattern::find(const std::string & input, bool bol) const {
    auto find_start_pos = [](const std::smatch & match) {
        // get from the first matched capturing group to the end of the string
        size_t start = std::string::npos;
        for (auto i = 1u; i < match.size(); i++) {
            if (match.length(i) > 0) {
                start = match.position(i);
                break;
            }
        }
        if (start == std::string::npos) {
            start = match.position(0);
        }
        return start;
    };

    if (!pattern.empty() && pattern.front() == '^' && pattern.back() == '$') {
        // match against the entire input, which a trimmed buffer is not
        if (!bol) {
            return std::string::npos;
        }
        std::smatch match;
        if (std::regex_match(input, match, regex)) {
            return find_start_pos(match);
        }
        // some regex implementations match ^/$ at line breaks
        return std::string::npos;
    }

    // search anywhere: a trimmed buffer has text before it, so ^ must not match at its first byte
    std::smatch match;
    const auto flags = bol ? std::regex_constants::match_default : std::regex_constants::match_not_bol;
    if (std::regex_search(input.begin(), input.end(), match, regex, flags)) {
        return find_start_pos(match);
    }

    return std::string::npos;
}


//
// implementation
//

uint32_t llama_grammar_parser::get_symbol_id(const char * src, size_t len) {
    uint32_t next_id = static_cast<uint32_t>(symbol_ids.size());
    auto result = symbol_ids.emplace(std::string(src, len), next_id);
    return result.first->second;
}

uint32_t llama_grammar_parser::generate_symbol_id(const std::string & base_name) {
    uint32_t next_id = static_cast<uint32_t>(symbol_ids.size());
    symbol_ids[base_name + '_' + std::to_string(next_id)] = next_id;
    return next_id;
}

void llama_grammar_parser::add_rule(uint32_t rule_id, const llama_grammar_rule & rule) {
    if (rules.size() <= rule_id) {
        rules.resize(rule_id + 1);
    }
    rules[rule_id] = rule;
}

const char * llama_grammar_parser::parse_alternates(
        const char        * src,
        const std::string & rule_name,
        uint32_t            rule_id,
        bool                is_nested,
        uint32_t            depth) {
    llama_grammar_rule rule;
    const char * pos = parse_sequence(src, rule_name, rule, is_nested, depth);
    while (*pos == '|') {
        rule.push_back({LLAMA_GRETYPE_ALT, 0});
        pos = parse_space(pos + 1, true);
        pos = parse_sequence(pos, rule_name, rule, is_nested, depth);
    }
    rule.push_back({LLAMA_GRETYPE_END, 0});
    add_rule(rule_id, rule);
    return pos;
}

const char * llama_grammar_parser::parse_sequence(
        const char         * src,
        const std::string  & rule_name,
        llama_grammar_rule & rule,
        bool               is_nested,
        uint32_t           depth) {
    size_t last_sym_start = rule.size();
    const char * pos = src;
    uint64_t n_prev_rules = 1;

    // use UINT64_MAX as the empty value because we aligned to the proper uint64_t type so -1 can't be used
    // (though it's technically the same as -1 now)
    auto handle_repetitions = [&](uint64_t min_times, uint64_t max_times) {
        if (min_times > max_times) {
            throw std::runtime_error("min_times cannot be greater than max_times");
        }
        bool no_max = max_times == UINT64_MAX;
        if (last_sym_start == rule.size()) {
            throw std::runtime_error(std::string("expecting preceding item to */+/?/{ at ") + pos);
        }

        // apply transformation to previous symbol (last_sym_start to end) according to
        // the following rewrite rules:
        // S{m,n} --> S S S (m times) S'(n-m)
        //            S'(x)   ::= S S'(x-1) |
        //            (... n-m definitions of these S' rules ...)
        //            S'(1)   ::= S |
        // S{m,} -->  S S S (m times) S'
        //            S'     ::= S S' |
        // S*     --> S{0,}
        //        --> S'     ::= S S' |
        // S+     --> S{1,}
        //        --> S S'
        //            S'     ::= S S' |
        // S?     --> S{0,1}
        //        --> S'
        //            S'     ::= S |

        llama_grammar_rule prev_rule(rule.begin() + last_sym_start, rule.end());
        // Calculate the total number of rules that will be generated by this repetition
        uint64_t total_rules = 1; // Start with 1 for the original rule
        if (!no_max && max_times > 0) {
            total_rules = max_times;
        } else if (min_times > 0) {
            total_rules = min_times;
        }

        if (n_prev_rules * total_rules > MAX_REPETITION_THRESHOLD) {
            throw std::runtime_error("number of rules that are going to be repeated multiplied by the new repetition exceeds sane defaults, please reduce the number of repetitions or rule complexity");
        }

        if (min_times == 0) {
            rule.resize(last_sym_start);
        } else {
            // Repeat the previous elements (min_times - 1) times
            for (uint64_t i = 1; i < min_times; i++) {
                rule.insert(rule.end(), prev_rule.begin(), prev_rule.end());
            }
        }

        uint32_t last_rec_rule_id = 0;
        auto n_opt = no_max ? 1 : max_times - min_times;

        llama_grammar_rule rec_rule(prev_rule);
        for (uint64_t i = 0; i < n_opt; i++) {
            rec_rule.resize(prev_rule.size());
            uint32_t rec_rule_id = generate_symbol_id( rule_name);
            if (i > 0 || no_max) {
                rec_rule.push_back({LLAMA_GRETYPE_RULE_REF, no_max ? rec_rule_id : last_rec_rule_id});
            }
            rec_rule.push_back({LLAMA_GRETYPE_ALT, 0});
            rec_rule.push_back({LLAMA_GRETYPE_END, 0});
            add_rule( rec_rule_id, rec_rule);
            last_rec_rule_id = rec_rule_id;
        }
        if (n_opt > 0) {
            rule.push_back({LLAMA_GRETYPE_RULE_REF, last_rec_rule_id});
        }
        n_prev_rules *= total_rules;
        GGML_ASSERT(n_prev_rules >= 1);
    };

    while (*pos) {
        if (*pos == '"') { // literal string
            pos++;
            last_sym_start = rule.size();
            n_prev_rules = 1;
            while (*pos != '"') {
                if (!*pos) {
                    throw std::runtime_error("unexpected end of input");
                }
                auto char_pair = parse_char(pos);
                     pos       = char_pair.second;
                rule.push_back({LLAMA_GRETYPE_CHAR, char_pair.first});
            }
            pos = parse_space(pos + 1, is_nested);
        } else if (*pos == '[') { // char range(s)
            pos++;
            enum llama_gretype start_type = LLAMA_GRETYPE_CHAR;
            if (*pos == '^') {
                pos++;
                start_type = LLAMA_GRETYPE_CHAR_NOT;
            }
            last_sym_start = rule.size();
            n_prev_rules = 1;
            while (*pos != ']') {
                if (!*pos) {
                    throw std::runtime_error("unexpected end of input");
                }
                auto char_pair = parse_char(pos);
                     pos       = char_pair.second;
                enum llama_gretype type = last_sym_start < rule.size()
                    ? LLAMA_GRETYPE_CHAR_ALT
                    : start_type;

                rule.push_back({type, char_pair.first});
                if (pos[0] == '-' && pos[1] != ']') {
                    if (!pos[1]) {
                        throw std::runtime_error("unexpected end of input");
                    }
                    auto endchar_pair = parse_char(pos + 1);
                         pos          = endchar_pair.second;
                    rule.push_back({LLAMA_GRETYPE_CHAR_RNG_UPPER, endchar_pair.first});
                }
            }
            pos = parse_space(pos + 1, is_nested);
        } else if (*pos == '<' || *pos == '!') { // token
            auto type = LLAMA_GRETYPE_TOKEN;
            if (*pos == '!') { // token inverse
                type = LLAMA_GRETYPE_TOKEN_NOT;
                pos++;
            }
            last_sym_start = rule.size();
            n_prev_rules = 1;
            const char * token_end = parse_token(vocab, pos, type, rule);
            pos = parse_space(token_end, is_nested);
        } else if (is_word_char(*pos)) { // rule reference
            const char * name_end    = parse_name(pos);
            uint32_t ref_rule_id = get_symbol_id(pos, name_end - pos);
            pos = parse_space(name_end, is_nested);
            last_sym_start = rule.size();
            n_prev_rules = 1;
            rule.push_back({LLAMA_GRETYPE_RULE_REF, ref_rule_id});
        } else if (*pos == '(') { // grouping
            if (depth >= GRAMMAR_RECURSIVE_LIMIT) {
                throw std::runtime_error("grammar recursion depth limit exceeded (max " + std::to_string(GRAMMAR_RECURSIVE_LIMIT) + "), please reduce nesting depth");
            }
            // parse nested alternates into synthesized rule
            pos = parse_space(pos + 1, true);
            uint32_t n_rules_before = symbol_ids.size();
            uint32_t sub_rule_id = generate_symbol_id(rule_name);
            pos = parse_alternates(pos, rule_name, sub_rule_id, true, depth + 1);
            n_prev_rules = std::max(1u, (uint32_t)symbol_ids.size() - n_rules_before);
            last_sym_start = rule.size();
            // output reference to synthesized rule
            rule.push_back({LLAMA_GRETYPE_RULE_REF, sub_rule_id});
            if (*pos != ')') {
                throw std::runtime_error(std::string("expecting ')' at ") + pos);
            }
            pos = parse_space(pos + 1, is_nested);
        } else if (*pos == '.') { // any char
            last_sym_start = rule.size();
            n_prev_rules = 1;
            rule.push_back({LLAMA_GRETYPE_CHAR_ANY, 0});
            pos = parse_space(pos + 1, is_nested);
        } else if (*pos == '*') {
            pos = parse_space(pos + 1, is_nested);
            handle_repetitions(0, -1);
        } else if (*pos == '+') {
            pos = parse_space(pos + 1, is_nested);
            handle_repetitions(1, -1);
        } else if (*pos == '?') {
            pos = parse_space(pos + 1, is_nested);
            handle_repetitions(0, 1);
        } else if (*pos == '{') {
            pos = parse_space(pos + 1, is_nested);

            if (!is_digit_char(*pos)) {
                throw std::runtime_error(std::string("expecting an int at ") + pos);
            }
            const char * int_end = parse_int(pos);
            uint64_t min_times = std::stoull(std::string(pos, int_end - pos));
            pos = parse_space(int_end, is_nested);

            uint64_t max_times = UINT64_MAX; // default: no max limit

            if (*pos == '}') {
                max_times = min_times;
                pos = parse_space(pos + 1, is_nested);
            } else if (*pos == ',') {
                pos = parse_space(pos + 1, is_nested);

                if (is_digit_char(*pos)) {
                    const char * int_end = parse_int(pos);
                    max_times = std::stoull(std::string(pos, int_end - pos));
                    pos = parse_space(int_end, is_nested);
                }

                if (*pos != '}') {
                    throw std::runtime_error(std::string("expecting '}' at ") + pos);
                }
                pos = parse_space(pos + 1, is_nested);
            } else {
                throw std::runtime_error(std::string("expecting ',' at ") + pos);
            }
            if (min_times > MAX_REPETITION_THRESHOLD) {
                throw std::runtime_error(std::string("number of repetitions exceeds sane defaults, please reduce the number of repetitions"));
            }
            if (max_times != UINT64_MAX && max_times > MAX_REPETITION_THRESHOLD) {
                max_times = UINT64_MAX;
            }
            if (max_times < min_times) {
                throw std::runtime_error(std::string("incorrect number of repetitions"));
            }
            handle_repetitions(min_times, max_times);
        } else {
            break;
        }
    }
    return pos;
}

const char * llama_grammar_parser::parse_rule(const char * src) {
    const char * name_end = parse_name(src);
    const char * pos      = parse_space(name_end, false);
    size_t       name_len = name_end - src;
    uint32_t     rule_id  = get_symbol_id(src, name_len);
    const std::string name(src, name_len);

    if (!(pos[0] == ':' && pos[1] == ':' && pos[2] == '=')) {
        throw std::runtime_error(std::string("expecting ::= at ") + pos);
    }
    pos = parse_space(pos + 3, true);

    pos = parse_alternates(pos, name, rule_id, false);

    if (*pos == '\r') {
        pos += pos[1] == '\n' ? 2 : 1;
    } else if (*pos == '\n') {
        pos++;
    } else if (*pos) {
        throw std::runtime_error(std::string("expecting newline or end at ") + pos);
    }
    return parse_space(pos, true);
}

bool llama_grammar_parser::parse(const char * src) {
    try {
        const char * pos = parse_space(src, true);
        while (*pos) {
            pos = parse_rule(pos);
        }
        // Validate the state to ensure that all rules are defined
        for (const auto & rule : rules) {
            if (rule.empty()) {
                throw std::runtime_error("Undefined rule");
            }
            for (const auto & elem : rule) {
                if (elem.type == LLAMA_GRETYPE_RULE_REF) {
                    // Ensure that the rule at that location exists
                    if (elem.value >= rules.size() || rules[elem.value].empty()) {
                        // Get the name of the rule that is missing
                        for (const auto & kv : symbol_ids) {
                            if (kv.second == elem.value) {
                                throw std::runtime_error("Undefined rule identifier '" + kv.first + "'");
                            }
                        }
                    }
                }
            }
        }
    } catch (const std::exception & err) {
        fprintf(stderr, "%s: error parsing grammar: %s\n\n%s\n", __func__, err.what(), src);
        rules.clear();
        return false;
    }

    return true;
}

void llama_grammar_parser::print(FILE * file) {
    try {
        std::map<uint32_t, std::string> symbol_id_names;
        for (const auto & kv : symbol_ids) {
            symbol_id_names[kv.second] = kv.first;
        }
        for (size_t i = 0, end = rules.size(); i < end; i++) {
            // fprintf(file, "%zu: ", i);
            // print_rule_binary(file, rules[i]);
            print_rule(file, uint32_t(i), rules[i], symbol_id_names);
            // fprintf(file, "\n");
        }
    } catch (const std::exception & err) {
        fprintf(stderr, "\n%s: error printing grammar: %s\n", __func__, err.what());
    }
}

llama_grammar_stack llama_grammar_parser::c_rules() const {
    llama_grammar_stack ret;
    ret.reserve(rules.size());
    for (const auto & rule : rules) {
        ret.push_back(rule.data());
    }
    return ret;
}

// returns true iff pos points to the end of one of the definitions of a rule
static bool llama_grammar_is_end_of_sequence(const llama_grammar_element * pos) {
    switch (pos->type) {
        case LLAMA_GRETYPE_END: return true;  // NOLINT
        case LLAMA_GRETYPE_ALT: return true;  // NOLINT
        default:                return false;
    }
}

// returns true iff chr satisfies the char range at pos (regular or inverse range)
// asserts that pos is pointing to a char range element
static std::pair<bool, const llama_grammar_element *> llama_grammar_match_char(
        const llama_grammar_element * pos,
        const uint32_t                chr) {
    bool found            = false;
    bool is_positive_char = pos->type == LLAMA_GRETYPE_CHAR || pos->type == LLAMA_GRETYPE_CHAR_ANY;

    GGML_ASSERT(is_positive_char || pos->type == LLAMA_GRETYPE_CHAR_NOT); // NOLINT

    do {
        if (pos[1].type == LLAMA_GRETYPE_CHAR_RNG_UPPER) {
            // inclusive range, e.g. [a-z]
            found = found || (pos->value <= chr && chr <= pos[1].value);
            pos += 2;
        } else if (pos->type == LLAMA_GRETYPE_CHAR_ANY) {
            // Any character matches "."
            found = true;
            pos += 1;
        } else {
            // exact char match, e.g. [a] or "a"
            found = found || pos->value == chr;
            pos += 1;
        }
    } while (pos->type == LLAMA_GRETYPE_CHAR_ALT);

    return std::make_pair(found == is_positive_char, pos);
}

// returns true iff some continuation of the given partial UTF-8 sequence could satisfy the char
// range at pos (regular or inverse range)
// asserts that pos is pointing to a char range element
static bool llama_grammar_match_partial_char(
        const llama_grammar_element * pos,
        const llama_partial_utf8      partial_utf8) {
    bool is_positive_char = pos->type == LLAMA_GRETYPE_CHAR || pos->type == LLAMA_GRETYPE_CHAR_ANY;
    GGML_ASSERT(is_positive_char || pos->type == LLAMA_GRETYPE_CHAR_NOT);

    uint32_t partial_value = partial_utf8.value;
    int      n_remain      = partial_utf8.n_remain;

    // invalid sequence or 7-bit char split across 2 bytes (overlong)
    if (n_remain < 0 || (n_remain == 1 && partial_value < 2)) {
        return false;
    }

    // range of possible code points this partial UTF-8 sequence could complete to
    uint32_t low  = partial_value << (n_remain * 6);
    uint32_t high = low | ((1 << (n_remain * 6)) - 1);

    if (low == 0) {
        if (n_remain == 2) {
            low = 1 << 11;
        } else if (n_remain == 3) {
            low = 1 << 16;
        }
    }

    do {
        if (pos[1].type == LLAMA_GRETYPE_CHAR_RNG_UPPER) {
            // inclusive range, e.g. [a-z]
            if (pos->value <= high && low <= pos[1].value) {
                return is_positive_char;
            }
            pos += 2;
        } else if (pos->type == LLAMA_GRETYPE_CHAR_ANY) {
            // Any character matches "."
            return true;
        } else {
            // exact char match, e.g. [a] or "a"
            if (low <= pos->value && pos->value <= high) {
                return is_positive_char;
            }
            pos += 1;
        }
    } while (pos->type == LLAMA_GRETYPE_CHAR_ALT);

    return !is_positive_char;
}

// returns true iff token matches the rule at pos (regular or inverse)
// asserts that pos is pointing to a token element
static std::pair<bool, const llama_grammar_element *> llama_grammar_match_token(
    const llama_grammar_element * pos,
    const llama_token             token) {
    bool is_positive_token = pos->type == LLAMA_GRETYPE_TOKEN;

    GGML_ASSERT(is_positive_token || pos->type == LLAMA_GRETYPE_TOKEN_NOT);

    const uint32_t id = static_cast<uint32_t>(token);

    bool found = false;
    do {
        if (pos[1].type == LLAMA_GRETYPE_TOKEN_RNG_UPPER) {
            // inclusive range, e.g. <[1-5]>
            found = found || (pos->value <= id && id <= pos[1].value);
            pos += 2;
        } else {
            found = found || pos->value == id;
            pos += 1;
        }
    } while (pos->type == LLAMA_GRETYPE_TOKEN_ALT);

    return std::make_pair(found == is_positive_token, pos);
}

// every token id a token rule names, merged into sorted inclusive ranges
static std::vector<std::pair<uint32_t, uint32_t>> llama_grammar_opaque_tokens(const llama_grammar_rules & rules) {
    std::vector<std::pair<uint32_t, uint32_t>> ranges;
    for (const auto & rule : rules) {
        for (size_t i = 0; i < rule.size(); i++) {
            const auto type = rule[i].type;
            if (type == LLAMA_GRETYPE_TOKEN || type == LLAMA_GRETYPE_TOKEN_NOT || type == LLAMA_GRETYPE_TOKEN_ALT) {
                const bool is_range = i + 1 < rule.size() && rule[i + 1].type == LLAMA_GRETYPE_TOKEN_RNG_UPPER;
                ranges.emplace_back(rule[i].value, is_range ? rule[i + 1].value : rule[i].value);
            }
        }
    }
    std::sort(ranges.begin(), ranges.end());
    std::vector<std::pair<uint32_t, uint32_t>> merged;
    for (const auto & r : ranges) {
        if (!merged.empty() && r.first <= (uint64_t) merged.back().second + 1) {
            merged.back().second = std::max(merged.back().second, r.second);
        } else {
            merged.push_back(r);
        }
    }
    return merged;
}

bool llama_grammar_is_opaque(const llama_grammar & grammar, llama_token token) {
    const auto id = static_cast<uint32_t>(token);
    auto it = std::upper_bound(grammar.opaque_tokens.begin(), grammar.opaque_tokens.end(), std::make_pair(id, UINT32_MAX));
    return it != grammar.opaque_tokens.begin() && std::prev(it)->second >= id;
}

//
// stack arena
//

static inline size_t llama_grammar_node_hash(const llama_grammar_element * pos, int32_t parent) {
    uint64_t h = (uint64_t) (uintptr_t) pos * 0x9E3779B97F4A7C15ull ^ (uint64_t) (uint32_t) parent * 0xC2B2AE3D27D4EB4Full;
    h ^= h >> 29;
    return (size_t) h;
}

int32_t llama_grammar_arena::intern(const llama_grammar_element * pos, int32_t parent) {
    if ((nodes.size() + 1) * 2 > table.size()) {
        rehash(std::max<size_t>(256, table.size() * 2));
    }
    const size_t mask = table.size() - 1;
    size_t i = llama_grammar_node_hash(pos, parent) & mask;
    for (; ; i = (i + 1) & mask) {
        const int32_t id = table[i];
        if (id < 0) {
            break;
        }
        if (nodes[id].pos == pos && nodes[id].parent == parent) {
            return id;
        }
    }
    const int32_t id = (int32_t) nodes.size();
    nodes.push_back({ pos, parent });
    table[i] = id;
    return id;
}

void llama_grammar_arena::rollback(size_t n) {
    const size_t mask = table.size() - 1;
    while (nodes.size() > n) {
        const int32_t id = (int32_t) nodes.size() - 1;
        const auto &  nd = nodes.back();
        size_t i = llama_grammar_node_hash(nd.pos, nd.parent) & mask;
        while (table[i] != id) {
            i = (i + 1) & mask;
        }
        table[i] = -1;
        nodes.pop_back();
    }
}

void llama_grammar_arena::unindex() {
    const size_t mask = table.size() - 1;
    for (int32_t id = (int32_t) nodes.size() - 1; id >= 0; id--) {
        size_t i = llama_grammar_node_hash(nodes[id].pos, nodes[id].parent) & mask;
        while (table[i] != id) {
            i = (i + 1) & mask;
        }
        table[i] = -1;
    }
}

void llama_grammar_arena::rehash(size_t n_slots) {
    table.assign(n_slots, -1);
    reinsert();
}

void llama_grammar_arena::reinsert() {
    const size_t mask = table.size() - 1;
    for (int32_t id = 0; id < (int32_t) nodes.size(); id++) {
        size_t i = llama_grammar_node_hash(nodes[id].pos, nodes[id].parent) & mask;
        while (table[i] >= 0) {
            i = (i + 1) & mask;
        }
        table[i] = id;
    }
}

void llama_grammar_arena::clear() {
    nodes.clear();
    std::fill(table.begin(), table.end(), -1);
}

// per-thread scratch of the engine: buffers keep their capacity, so a warm thread allocates nothing.
// a function that holds one of them never calls another that uses the same one.
struct llama_grammar_scratch {
    // stack sets: membership by node id + 1, a fresh tag per set, one array per set that can be open at once
    std::vector<uint32_t> mark_seen;
    std::vector<uint32_t> mark_a;
    std::vector<uint32_t> mark_b;
    uint32_t              tag = 0;

    std::vector<int32_t> todo;
    std::vector<int32_t> set_a;
    std::vector<int32_t> set_b;
    std::vector<int32_t> set_c;
    std::vector<int32_t> remap;

    std::vector<uint32_t> piece_cps;

    // apply
    struct level {
        size_t                beg = 0;  // its stacks in lvl_stacks
        size_t                end = 0;
        size_t                i   = 0;  // the stack in progress
        size_t                run = 1;  // the stacks checked with it
        std::vector<uint32_t> cur;      // the candidates rejected by stacks [beg, beg + i)
        std::vector<uint32_t> rejects;  // the rejects of the stack in progress
    };
    std::vector<level>                   levels;
    std::vector<int32_t>                 lvl_stacks;
    std::vector<llama_grammar_candidate> cands;
    std::vector<uint32_t>                part_cps;
    const llama_grammar_vocab *          sized_for = nullptr;

    // sizes the apply buffers for a vocab: a candidate reaches level d only with at least d code points
    void reserve(const llama_grammar_vocab & tv) {
        if (sized_for == &tv) {
            return;
        }
        sized_for = &tv;
        const size_t n_vocab = tv.flags.size();
        if (levels.size() < tv.max_cps + 1) {
            levels.resize(tv.max_cps + 1);
        }
        for (size_t d = 0; d <= tv.max_cps; d++) {
            const size_t n = d == 0 ? n_vocab : tv.n_len_ge[d];
            levels[d].cur.reserve(n);
            levels[d].rejects.reserve(n);
        }
        cands.reserve(n_vocab);
        part_cps.resize(std::max(part_cps.size(), tv.cont_cps));
    }

    // the stack-side buffers get room for large grammars up front, they then only grow past it
    llama_grammar_scratch() {
        for (auto * m : { &mark_seen, &mark_a, &mark_b }) {
            m->resize(65536, 0);
        }
        for (auto * v : { &todo, &set_a, &set_b, &set_c }) {
            v->reserve(4096);
        }
        remap.reserve(65536);
        lvl_stacks.reserve(16384);
        piece_cps.resize(256);
    }

    uint32_t new_tag() {
        if (++tag == 0) {
            std::fill(mark_seen.begin(), mark_seen.end(), 0);
            std::fill(mark_a.begin(),    mark_a.end(),    0);
            std::fill(mark_b.begin(),    mark_b.end(),    0);
            tag = 1;
        }
        return tag;
    }
};

static llama_grammar_scratch & llama_grammar_scratch_get() {
    static thread_local llama_grammar_scratch s;
    return s;
}

// true if id was not in the set yet
static inline bool llama_grammar_mark(std::vector<uint32_t> & mark, int32_t id, uint32_t tag) {
    const size_t k = (size_t) (id + 1);
    if (k >= mark.size()) {
        mark.resize(std::max<size_t>(k + 1, mark.size() * 2), 0);
    }
    if (mark[k] == tag) {
        return false;
    }
    mark[k] = tag;
    return true;
}

// a stack list that drops duplicates
struct llama_grammar_stack_out {
    std::vector<int32_t>  & ids;
    std::vector<uint32_t> & mark;
    uint32_t                tag;

    void add(int32_t id) {
        if (llama_grammar_mark(mark, id, tag)) {
            ids.push_back(id);
        }
    }
};

// transforms a grammar pushdown stack into N possible stacks, all ending
// at a character range (terminal element)
static void llama_grammar_advance_stack(
        llama_grammar_arena     & arena,
        const llama_grammar_rules & rules,
        int32_t                   stack,
        llama_grammar_stack_out & new_stacks) {
    auto & s = llama_grammar_scratch_get();

    auto & todo = s.todo;
    todo.clear();
    todo.push_back(stack);

    const uint32_t seen = s.new_tag();

    while (!todo.empty()) {
        const int32_t curr = todo.back();
        todo.pop_back();

        if (!llama_grammar_mark(s.mark_seen, curr, seen)) {
            continue;
        }

        if (curr < 0) {
            new_stacks.add(curr);
            continue;
        }

        const llama_grammar_element * pos    = arena.nodes[curr].pos;
        const int32_t                 parent = arena.nodes[curr].parent;

        switch (pos->type) {
        case LLAMA_GRETYPE_RULE_REF: {
            const size_t                  rule_id = static_cast<size_t>(pos->value);
            const llama_grammar_element * subpos  = rules[rule_id].data();
            do {
                // the stack without the top (pos)
                int32_t next = parent;
                if (!llama_grammar_is_end_of_sequence(pos + 1)) {
                    // if this rule ref is followed by another element, add that to stack
                    next = arena.intern(pos + 1, next);
                }
                if (!llama_grammar_is_end_of_sequence(subpos)) {
                    // if alternate is nonempty, add to stack
                    next = arena.intern(subpos, next);
                }
                todo.push_back(next);
                while (!llama_grammar_is_end_of_sequence(subpos)) {
                    // scan to end of alternate def
                    subpos++;
                }
                if (subpos->type == LLAMA_GRETYPE_ALT) {
                    // there's another alternate def of this rule to process
                    subpos++;
                } else {
                    break;
                }
            } while (true);
            break;
        }
        case LLAMA_GRETYPE_CHAR:
        case LLAMA_GRETYPE_CHAR_NOT:
        case LLAMA_GRETYPE_CHAR_ANY:
        case LLAMA_GRETYPE_TOKEN:
        case LLAMA_GRETYPE_TOKEN_NOT:
            new_stacks.add(curr);
            break;
        default:
            // end of alternate (LLAMA_GRETYPE_END, LLAMA_GRETYPE_ALT) or middle of char range
            // (LLAMA_GRETYPE_CHAR_ALT, LLAMA_GRETYPE_CHAR_RNG_UPPER) or token set (LLAMA_GRETYPE_TOKEN_ALT, LLAMA_GRETYPE_TOKEN_RNG_UPPER); stack should never be left on those
            GGML_ABORT("fatal error");
        }
    }
}

// the stack under the top with next on it, unless next ends the sequence
static inline int32_t llama_grammar_replace_top(llama_grammar_arena & arena, int32_t stack, const llama_grammar_element * next) {
    const int32_t parent = arena.nodes[stack].parent;
    return llama_grammar_is_end_of_sequence(next) ? parent : arena.intern(next, parent);
}

// drops the nodes no live stack reaches and renumbers the rest in order
static void llama_grammar_compact(llama_grammar_arena & arena, std::vector<int32_t> & live) {
    auto & s = llama_grammar_scratch_get();
    auto & remap = s.remap;

    const size_t n = arena.nodes.size();
    remap.assign(n, -1); // -1: dead, 0: live until renumbered
    for (const int32_t id : live) {
        if (id >= 0) {
            remap[id] = 0;
        }
    }
    for (size_t id = n; id-- > 0; ) {
        if (remap[id] == 0 && arena.nodes[id].parent >= 0) {
            remap[arena.nodes[id].parent] = 0;
        }
    }
    if (std::find(remap.begin(), remap.end(), -1) == remap.end()) {
        return;
    }
    // empty the table entry by entry: the table can be much larger than the nodes in it
    arena.unindex();
    int32_t k = 0;
    for (size_t id = 0; id < n; id++) {
        if (remap[id] < 0) {
            continue;
        }
        const llama_grammar_node nd = arena.nodes[id];
        remap[id] = k++;
        arena.nodes[remap[id]] = { nd.pos, nd.parent < 0 ? -1 : remap[nd.parent] };
    }
    arena.nodes.resize(k);
    arena.reinsert();
    for (int32_t & id : live) {
        if (id >= 0) {
            id = remap[id];
        }
    }
}

// Left-factor grammar rules to reduce redundant parallel stacks.
//
// When a rule has many alternates (e.g. tool-choice ::= tc0 | tc1 | ... | tc119)
// and the referenced rules share a common element-content prefix, extract that
// prefix so the parser processes it once instead of N times.
//
// Handles two cases:
// 1. Inline common prefix: rule = "ab1" | "ab2" -> rule = "ab" rule', rule' = "1" | "2"
// 2. Cross-rule prefix: rule = A | B | C where A,B,C start with same elements
//    -> rule = common_prefix rule', rule' = A_suffix | B_suffix | C_suffix
static void llama_grammar_left_factor(llama_grammar_rules & rules) {
    auto elem_eq = [](const llama_grammar_element & a, const llama_grammar_element & b) {
        return a.type == b.type && a.value == b.value;
    };

    // Keep the prefix boundary outside character classes.
    auto trim_prefix = [](const llama_grammar_rule & rule, size_t start, size_t length) {
        while (length > 0) {
            const auto type = rule[start + length].type;
            if (type != LLAMA_GRETYPE_CHAR_ALT && type != LLAMA_GRETYPE_CHAR_RNG_UPPER) {
                break;
            }
            length--;
        }
        return length;
    };

    struct alt_info {
        size_t rule_idx;
        size_t start;
        size_t end;
    };

    const size_t n_rules_original = rules.size();
    // Original rules factor at most once; generated rules do not resolve references.
    // Each new suffix removes a non-empty prefix.
    bool changed = true;
    while (changed) {
        changed = false;
        const size_t n_rules = rules.size();

        for (size_t ri = 0; ri < n_rules; ri++) {
            const auto & rule = rules[ri];

            // Split rule into alternates
            std::vector<std::pair<size_t, size_t>> alt_ranges;
            size_t alt_start = 0;
            for (size_t j = 0; j < rule.size(); j++) {
                if (rule[j].type == LLAMA_GRETYPE_ALT || rule[j].type == LLAMA_GRETYPE_END) {
                    alt_ranges.push_back({alt_start, j});
                    alt_start = j + 1;
                }
            }

            if (alt_ranges.size() < 4) {
                continue;
            }

            // Resolve each alternate: if it's a single RULE_REF, follow it to get the
            // actual element sequence from the referenced rule.
            std::vector<alt_info> resolved;
            resolved.reserve(alt_ranges.size());
            bool all_single_refs = true;

            for (const auto & [astart, aend] : alt_ranges) {
                size_t len = aend - astart;
                // Resolving references in generated suffixes can expand recursive rules forever.
                if (ri < n_rules_original && len == 1 && rule[astart].type == LLAMA_GRETYPE_RULE_REF) {
                    size_t ref_id = static_cast<size_t>(rule[astart].value);
                    if (ref_id < rules.size()) {
                        size_t ref_end = 0;
                        for (size_t k = 0; k < rules[ref_id].size(); k++) {
                            if (rules[ref_id][k].type == LLAMA_GRETYPE_ALT ||
                                rules[ref_id][k].type == LLAMA_GRETYPE_END) {
                                ref_end = k;
                                break;
                            }
                        }
                        bool single_alt = (rules[ref_id][ref_end].type == LLAMA_GRETYPE_END);
                        if (single_alt) {
                            resolved.push_back({ref_id, 0, ref_end});
                            continue;
                        }
                    }
                }
                all_single_refs = false;
                resolved.push_back({ri, astart, aend});
            }

            if (!all_single_refs) {
                resolved.clear();
                for (const auto & [astart, aend] : alt_ranges) {
                    resolved.push_back({ri, astart, aend});
                }
            }

            size_t prefix_len = 0;
            bool prefix_match = true;
            while (prefix_match) {
                const auto & first = resolved[0];
                if (first.start + prefix_len >= first.end) {
                    break;
                }
                const auto & ref_elem = rules[first.rule_idx][first.start + prefix_len];

                for (size_t ai = 1; ai < resolved.size(); ai++) {
                    const auto & alt = resolved[ai];
                    if (alt.start + prefix_len >= alt.end ||
                        !elem_eq(rules[alt.rule_idx][alt.start + prefix_len], ref_elem)) {
                        prefix_match = false;
                        break;
                    }
                }
                if (prefix_match) {
                    prefix_len++;
                }
            }

            for (const auto & alt : resolved) {
                prefix_len = trim_prefix(rules[alt.rule_idx], alt.start, prefix_len);
            }
            if (prefix_len == 0) {
                continue;
            }

            uint32_t suffix_choice_id = static_cast<uint32_t>(rules.size());
            llama_grammar_rule suffix_choice;

            for (size_t ai = 0; ai < resolved.size(); ai++) {
                if (ai > 0) {
                    suffix_choice.push_back({LLAMA_GRETYPE_ALT, 0});
                }
                const auto & alt = resolved[ai];
                for (size_t j = alt.start + prefix_len; j < alt.end; j++) {
                    suffix_choice.push_back(rules[alt.rule_idx][j]);
                }
            }
            suffix_choice.push_back({LLAMA_GRETYPE_END, 0});

            llama_grammar_rule new_rule;
            const auto & first = resolved[0];
            for (size_t j = 0; j < prefix_len; j++) {
                new_rule.push_back(rules[first.rule_idx][first.start + j]);
            }
            new_rule.push_back({LLAMA_GRETYPE_RULE_REF, suffix_choice_id});
            new_rule.push_back({LLAMA_GRETYPE_END, 0});

            rules.push_back(std::move(suffix_choice));
            rules[ri] = std::move(new_rule);
            changed = true;
        }
    }
}

static bool llama_grammar_detect_left_recursion(
        const llama_grammar_rules & rules,
        size_t rule_index,
        std::vector<bool> * rules_visited,
        std::vector<bool> * rules_in_progress,
        std::vector<bool> * rules_may_be_empty,
        uint32_t depth = 0) {
    if ((*rules_in_progress)[rule_index]) {
        return true;
    }
    if (depth > GRAMMAR_RECURSIVE_LIMIT) {
        throw std::runtime_error("grammar rules are chained more than " + std::to_string(GRAMMAR_RECURSIVE_LIMIT) + " levels deep");
    }

    (*rules_in_progress)[rule_index] = true;

    const llama_grammar_rule & rule = rules[rule_index];

    // First check if the rule might produce the empty string. This could be done combined with the second
    // step but it's more readable as two steps.
    bool at_rule_start = true;
    for (size_t i = 0; i < rule.size(); i++) {
        if (llama_grammar_is_end_of_sequence(&rule[i])) {
            if (at_rule_start) {
                (*rules_may_be_empty)[rule_index] = true;
                break;
            }
            at_rule_start = true;
        } else {
            at_rule_start = false;
        }
    }

    // Second, recurse into leftmost nonterminals (or next-leftmost as long as the previous nonterminal may
    // be empty)
    bool recurse_into_nonterminal = true;
    for (size_t i = 0; i < rule.size(); i++) {
        if (rule[i].type == LLAMA_GRETYPE_RULE_REF && recurse_into_nonterminal) {
            if (llama_grammar_detect_left_recursion(rules, (size_t)rule[i].value, rules_visited, rules_in_progress, rules_may_be_empty, depth + 1)) {
                return true;
            }
            if (!((*rules_may_be_empty)[(size_t)rule[i].value])) {
                recurse_into_nonterminal = false;
            }
        } else if (llama_grammar_is_end_of_sequence(&rule[i])) {
            recurse_into_nonterminal = true;
        } else {
            recurse_into_nonterminal = false;
        }
    }

    (*rules_in_progress)[rule_index] = false;
    (*rules_visited)[rule_index] = true;

    return false;
}

const llama_grammar_rules & llama_grammar_get_rules(const struct llama_grammar * grammar) {
    return *grammar->rules;
}

llama_grammar_stacks & llama_grammar_get_stacks(struct llama_grammar * grammar) {
    if (!grammar->mirror) {
        grammar->mirror = true;
        grammar->sync_out();
    }
    return grammar->stacks;
}

void llama_grammar::sync_in() const {
    if (!mirror) {
        return;
    }
    arena.clear();
    live.clear();
    for (const auto & stack : stacks) {
        int32_t id = -1;
        for (const auto * pos : stack) {
            id = arena.intern(pos, id);
        }
        live.push_back(id);
    }
}

void llama_grammar::sync_out() {
    if (!mirror) {
        return;
    }
    stacks.resize(live.size());
    for (size_t i = 0; i < live.size(); i++) {
        auto & stack = stacks[i];
        stack.clear();
        for (int32_t id = live[i]; id >= 0; id = arena.nodes[id].parent) {
            stack.push_back(arena.nodes[id].pos);
        }
        std::reverse(stack.begin(), stack.end());
    }
}

static void llama_grammar_accept_chr(
        llama_grammar_arena       & arena,
        const llama_grammar_rules & rules,
        int32_t                     stack,
        uint32_t                    chr,
        llama_grammar_stack_out   & new_stacks) {
    if (stack < 0) {
        return;
    }

    const llama_grammar_element * pos = arena.nodes[stack].pos;

    // ignore if this turns into a token
    if (pos->type == LLAMA_GRETYPE_TOKEN || pos->type == LLAMA_GRETYPE_TOKEN_NOT) {
        return;
    }

    auto match = llama_grammar_match_char(pos, chr);
    if (match.first) {
        llama_grammar_advance_stack(arena, rules, llama_grammar_replace_top(arena, stack, match.second), new_stacks);
    }
}

// accepts chr on every live stack, the result into live
static void llama_grammar_accept_live(const llama_grammar & grammar, uint32_t chr) {
    auto & s = llama_grammar_scratch_get();

    s.set_a.clear();
    llama_grammar_stack_out out { s.set_a, s.mark_a, s.new_tag() };
    for (const int32_t stack : grammar.live) {
        llama_grammar_accept_chr(grammar.arena, *grammar.rules, stack, chr, out);
    }
    grammar.live.assign(s.set_a.begin(), s.set_a.end());
}

void llama_grammar_accept(struct llama_grammar * grammar, uint32_t chr) {
    llama_grammar_get_stacks(grammar);
    grammar->sync_in();
    llama_grammar_accept_live(*grammar, chr);
    llama_grammar_compact(grammar->arena, grammar->live);
    grammar->sync_out();
}

// checks the code point at depth of each candidate (an index into the input) against the stacks
// [run_beg, run_end) of stacks, which share their top element: the check depends on the top alone.
// returns true when some match: they go to next, and the stacks that follow each of the run to next_stacks.
static bool llama_grammar_reject_step(
        llama_grammar_arena            & arena,
        const llama_grammar_rules      & rules,
        const std::vector<int32_t>     & stacks,
        size_t                           run_beg,
        size_t                           run_end,
        const llama_grammar_candidate  * candidates,
        size_t                           depth,
        const std::vector<uint32_t>    & cur,
              std::vector<uint32_t>    & rejects,
              std::vector<uint32_t>    & next,
              llama_grammar_stack_out  & next_stacks) {
    const int32_t stack = stacks[run_beg];
    if (stack < 0) {
        for (const uint32_t i : cur) {
            const auto & tok = candidates[i];
            if (tok.code_points[depth] != 0 || tok.partial_utf8.n_remain != 0) {
                rejects.push_back(i);
            }
        }
        return false;
    }

    const llama_grammar_element * stack_pos = arena.nodes[stack].pos;

    // if the top of the stack is a token rule, then we only need to check the token id
    if (stack_pos->type == LLAMA_GRETYPE_TOKEN || stack_pos->type == LLAMA_GRETYPE_TOKEN_NOT) {
        for (const uint32_t i : cur) {
            const auto & tok = candidates[i];
            if (depth > 0) {
                // char rules already consumed part of this token, so it cannot match by id.
                // accept it only if they consumed all of it and did not end in a partial sequence.
                if (tok.code_points[depth] != 0 || tok.partial_utf8.n_remain != 0) {
                    rejects.push_back(i);
                }
            } else if (tok.partial_utf8.n_remain < 0 || !llama_grammar_match_token(stack_pos, tok.id).first) {
                rejects.push_back(i);
            }
        }
        return false;
    }

    for (const uint32_t i : cur) {
        const auto & tok = candidates[i];
        if (tok.opaque) {
            // a token named by a token rule only matches token rules
            rejects.push_back(i);
        } else if (tok.code_points[depth] == 0) {
            // reached end of full codepoints in token, reject iff it ended in a partial sequence
            // that cannot satisfy this position in grammar
            if (tok.partial_utf8.n_remain != 0 &&
                    !llama_grammar_match_partial_char(stack_pos, tok.partial_utf8)) {
                rejects.push_back(i);
            }
        } else if (llama_grammar_match_char(stack_pos, tok.code_points[depth]).first) {
            next.push_back(i);
        } else {
            rejects.push_back(i);
        }
    }

    // no candidate goes deeper: the stacks that follow would check nobody
    if (next.empty()) {
        return false;
    }

    // update top of stack to next element, if any. stacks may grow here, its run stays in place.
    const auto * stack_pos_after = llama_grammar_match_char(stack_pos, 0).second;
    for (size_t k = run_beg; k < run_end; k++) {
        llama_grammar_advance_stack(arena, rules, llama_grammar_replace_top(arena, stacks[k], stack_pos_after), next_stacks);
    }

    return true;
}

static inline const llama_grammar_element * llama_grammar_top(const llama_grammar_arena & arena, int32_t stack) {
    return stack < 0 ? nullptr : arena.nodes[stack].pos;
}

// the candidates that no stack accepts, as indices into candidates in s.levels[0].cur;
// each stack narrows the rejects of the previous one, a level per code point.
// group: stacks of a level that share their top element are checked as one, their continuations merged. the
// rejected set is the same, a token is accepted if some stack accepts it; only the order of the rejects differs.
// the nodes it adds to arena are rolled back before it returns.
static const std::vector<uint32_t> & llama_grammar_reject_candidates(
        llama_grammar_arena           & arena,
        const llama_grammar_rules     & rules,
        const int32_t                 * stacks,
        size_t                          n_stacks,
        const llama_grammar_candidate * candidates,
        size_t                          n_candidates,
        size_t                          max_cps,
        bool                            group) {
    GGML_ASSERT(n_stacks > 0); // REVIEW

    auto & s = llama_grammar_scratch_get();
    auto & levels = s.levels;

    // a candidate goes one level deeper per code point it matched, the terminator is never matched
    if (levels.size() < max_cps + 1) {
        levels.resize(max_cps + 1);
    }

    const size_t watermark = arena.nodes.size();

    s.lvl_stacks.assign(stacks, stacks + n_stacks);
    {
        auto & lv0 = levels[0];
        lv0.beg = 0;
        lv0.end = n_stacks;
        lv0.i   = 0;
        lv0.cur.resize(n_candidates);
        std::iota(lv0.cur.begin(), lv0.cur.end(), 0u);
        lv0.rejects.clear();
    }

    size_t d = 0;
    while (true) {
        auto & lv = levels[d];

        if (lv.i == lv.end - lv.beg || lv.cur.empty()) {
            if (d == 0) {
                break;
            }
            // the rejects at the next code point belong to the stack in progress of the parent level
            auto & parent = levels[d - 1];
            parent.rejects.insert(parent.rejects.end(), lv.cur.begin(), lv.cur.end());
            s.lvl_stacks.resize(lv.beg);
            d--;
            std::swap(parent.cur, parent.rejects);
            parent.rejects.clear();
            parent.i += parent.run;
            continue;
        }

        GGML_ASSERT(d + 1 < levels.size());
        auto & child = levels[d + 1];
        child.cur.clear();
        lv.rejects.clear();

        const size_t run_beg = lv.beg + lv.i;
        size_t       run_end = run_beg + 1;
        if (group) {
            if (lv.i == 0) {
                std::sort(s.lvl_stacks.begin() + lv.beg, s.lvl_stacks.begin() + lv.end, [&](int32_t a, int32_t b) {
                    const auto * pa = llama_grammar_top(arena, a);
                    const auto * pb = llama_grammar_top(arena, b);
                    return pa != pb ? pa < pb : a < b;
                });
            }
            const auto * top = llama_grammar_top(arena, s.lvl_stacks[run_beg]);
            while (run_end < lv.end && llama_grammar_top(arena, s.lvl_stacks[run_end]) == top) {
                run_end++;
            }
        }
        lv.run = run_end - run_beg;

        const size_t child_beg = s.lvl_stacks.size();
        llama_grammar_stack_out next_stacks { s.lvl_stacks, s.mark_a, s.new_tag() };

        if (!llama_grammar_reject_step(arena, rules, s.lvl_stacks, run_beg, run_end, candidates, d, lv.cur, lv.rejects, child.cur, next_stacks)) {
            std::swap(lv.cur, lv.rejects);
            lv.rejects.clear();
            lv.i += lv.run;
            continue;
        }

        GGML_ASSERT(s.lvl_stacks.size() > child_beg);
        child.beg = child_beg;
        child.end = s.lvl_stacks.size();
        child.i   = 0;
        child.rejects.clear();
        d++;
    }

    arena.rollback(watermark);

    return levels[0].cur;
}

llama_grammar_candidates llama_grammar_reject_candidates_for_stack(
        const llama_grammar_rules      & rules,
        const llama_grammar_stack      & stack,
        const llama_grammar_candidates & candidates) {
    llama_grammar_arena arena;
    int32_t id = -1;
    for (const auto * pos : stack) {
        id = arena.intern(pos, id);
    }

    size_t max_cps = 1;
    for (const auto & tok : candidates) {
        size_t n = 1;
        while (tok.code_points[n - 1] != 0) {
            n++;
        }
        max_cps = std::max(max_cps, n);
    }

    const auto & idx = llama_grammar_reject_candidates(arena, rules, &id, 1, candidates.data(), candidates.size(), max_cps, false);

    llama_grammar_candidates rejects;
    rejects.reserve(idx.size());
    for (const uint32_t i : idx) {
        rejects.push_back(candidates[i]);
    }
    return rejects;
}

// the stacks of the start rule's alternates become the live stacks.
// the stacks point into the rules, which the grammar owns and never moves.
static void llama_grammar_init_live(llama_grammar & grammar, size_t start_rule_index) {
    auto & s = llama_grammar_scratch_get();

    // room for the stacks of a deep parse: twice the grammar's elements, so that only rare depths grow it
    size_t n_elements = 0;
    for (const auto & rule : *grammar.rules) {
        n_elements += rule.size();
    }
    size_t cap = 1024;
    while (cap < 2 * n_elements && cap < 8192) {
        cap *= 2;
    }
    grammar.arena.nodes.reserve(cap);
    grammar.arena.rehash(2 * cap);
    grammar.live.reserve(256);

    // the vocab's decode table is built by the first grammar, not by the first apply
    if (grammar.vocab != nullptr) {
        grammar.vocab->grammar_vocab();
    }

    s.set_a.clear();
    llama_grammar_stack_out out { s.set_a, s.mark_a, s.new_tag() };

    const llama_grammar_element * pos = (*grammar.rules)[start_rule_index].data();
    do {
        // if alternate is nonempty, add to stack
        const int32_t stack = llama_grammar_is_end_of_sequence(pos) ? -1 : grammar.arena.intern(pos, -1);
        llama_grammar_advance_stack(grammar.arena, *grammar.rules, stack, out);
        while (!llama_grammar_is_end_of_sequence(pos)) {
            // scan to end of alternate def
            pos++;
        }
        if (pos->type == LLAMA_GRETYPE_ALT) {
            // there's another alternate def of this rule to process
            pos++;
        } else {
            break;
        }
    } while (true);

    grammar.live.assign(s.set_a.begin(), s.set_a.end());
    llama_grammar_compact(grammar.arena, grammar.live);
}

////////////////////

struct llama_grammar * llama_grammar_init_impl(
        const struct llama_vocab * vocab,
        const llama_grammar_element ** rules,
        size_t n_rules,
        size_t start_rule_index) {
    const llama_grammar_element * pos;

    // copy rule definitions into vectors
    llama_grammar_rules vec_rules(n_rules);
    for (size_t i = 0; i < n_rules; i++) {
        for (pos = rules[i]; pos->type != LLAMA_GRETYPE_END; pos++) {
            vec_rules[i].push_back(*pos);
        }
        vec_rules[i].push_back({LLAMA_GRETYPE_END, 0});
    }

    // Validate that all rule references point to valid rules
    for (size_t i = 0; i < n_rules; i++) {
        for (const auto & elem : vec_rules[i]) {
            if (elem.type == LLAMA_GRETYPE_RULE_REF) {
                if (elem.value >= n_rules || vec_rules[elem.value].empty()) {
                    LLAMA_LOG_ERROR("invalid grammar: rule %zu references undefined rule %u\n", i, elem.value);
                    return nullptr;
                }
            }
        }
    }

    // Left-factor rules to reduce redundant parallel stacks
    llama_grammar_left_factor(vec_rules);

    // Check for left recursion (use post-factoring rule count)
    const size_t n_rules_total = vec_rules.size();
    std::vector<bool> rules_visited(n_rules_total);
    std::vector<bool> rules_in_progress(n_rules_total);
    std::vector<bool> rules_may_be_empty(n_rules_total);
    try {
        for (size_t i = 0; i < n_rules_total; i++) {
            if (rules_visited[i]) {
                continue;
            }
            if (llama_grammar_detect_left_recursion(vec_rules, i, &rules_visited, &rules_in_progress, &rules_may_be_empty)) {
                LLAMA_LOG_ERROR("unsupported grammar, left recursion detected for nonterminal at index %zu", i);
                return nullptr;
            }
        }
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("unsupported grammar: %s\n", err.what());
        return nullptr;
    }

    auto opaque_tokens = llama_grammar_opaque_tokens(vec_rules);

    auto * grammar = new llama_grammar {
        vocab,
        std::make_shared<const llama_grammar_rules>(std::move(vec_rules)),
        /* .stacks = */                   {},
        /* .partial_utf8 = */             {},
        /* .lazy = */                     false,
        /* .awaiting_trigger = */         false,
        /* .trigger_buffer = */           "",
        /* .trigger_buffer_positions = */ {},
        /* .trigger_tokens = */           {},
        /* .trigger_patterns = */         {},
        /* .opaque_tokens = */            std::move(opaque_tokens),
        /* .arena = */                    {},
        /* .live = */                     {},
        /* .mirror = */                   false,
    };
    llama_grammar_init_live(*grammar, start_rule_index);
    return grammar;
}

struct llama_grammar * llama_grammar_init_impl(
        const struct llama_vocab * vocab,
                      const char * grammar_str,
                      const char * grammar_root,
                              bool lazy,
                     const char ** trigger_patterns,
                            size_t num_trigger_patterns,
               const llama_token * trigger_tokens,
                            size_t num_trigger_tokens) {
    llama_grammar_parser parser(vocab);

    // if there is a grammar, parse it
    // rules will be empty (default) if there are parse errors
    if (!parser.parse(grammar_str) || parser.rules.empty()) {
        LLAMA_LOG_ERROR("failed to parse grammar\n");
        return nullptr;
    }

    // Ensure that the grammar contains the start symbol
    if (parser.symbol_ids.find(grammar_root) == parser.symbol_ids.end()) {
        LLAMA_LOG_ERROR("grammar does not contain a '%s' symbol\n", grammar_root);
        return nullptr;
    }

    std::vector<const llama_grammar_element *> grammar_rules(parser.c_rules());

    const size_t n_rules = grammar_rules.size();
    const size_t start_rule_index = parser.symbol_ids.at(grammar_root);

    const llama_grammar_element * pos;

    // copy rule definitions into vectors
    llama_grammar_rules vec_rules(n_rules);
    for (size_t i = 0; i < n_rules; i++) {
        for (pos = grammar_rules[i]; pos->type != LLAMA_GRETYPE_END; pos++) {
            vec_rules[i].push_back(*pos);
        }
        vec_rules[i].push_back({LLAMA_GRETYPE_END, 0});
    }

    // Left-factor rules to reduce redundant parallel stacks
    llama_grammar_left_factor(vec_rules);

    // Check for left recursion (use post-factoring rule count)
    const size_t n_rules_total = vec_rules.size();
    std::vector<bool> rules_visited(n_rules_total);
    std::vector<bool> rules_in_progress(n_rules_total);
    std::vector<bool> rules_may_be_empty(n_rules_total);
    try {
        for (size_t i = 0; i < n_rules_total; i++) {
            if (rules_visited[i]) {
                continue;
            }
            if (llama_grammar_detect_left_recursion(vec_rules, i, &rules_visited, &rules_in_progress, &rules_may_be_empty)) {
                LLAMA_LOG_ERROR("unsupported grammar, left recursion detected for nonterminal at index %zu\n", i);
                return nullptr;
            }
        }
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("unsupported grammar: %s\n", err.what());
        return nullptr;
    }

    std::vector<llama_token>    vec_trigger_tokens;
    std::vector<llama_grammar_trigger_pattern> vec_trigger_patterns;
    for (size_t i = 0; i < num_trigger_tokens; i++) {
        GGML_ASSERT(trigger_tokens != nullptr);
        vec_trigger_tokens.push_back(trigger_tokens[i]);
    }
    for (size_t i = 0; i < num_trigger_patterns; i++) {
        GGML_ASSERT(trigger_patterns != nullptr);
        auto & trigger = vec_trigger_patterns.emplace_back();
        trigger.pattern = trigger_patterns[i];
        // a pattern that does not compile is a parse failure like any other: nullptr, not a throw out of the caller's
        // half-built sampler
        try {
            trigger.regex = std::regex(trigger.pattern);
        } catch (const std::regex_error & err) {
            LLAMA_LOG_ERROR("failed to parse grammar trigger pattern '%s': %s\n", trigger.pattern.c_str(), err.what());
            return nullptr;
        }
        trigger.max_len = llama_grammar_pattern_max_len(trigger.pattern);
    }

    // the lazy trigger buffer keeps only the tail any pattern can still match in: the longest match a pattern can
    // make, and never more than the cap
    size_t trigger_buffer_max = 1;
    for (const auto & trigger : vec_trigger_patterns) {
        trigger_buffer_max = std::max(trigger_buffer_max, std::min(trigger.max_len, (size_t) LLAMA_GRAMMAR_TRIGGER_BUFFER_MAX));
    }

    auto opaque_tokens = llama_grammar_opaque_tokens(vec_rules);

    auto * grammar = new llama_grammar {
        vocab,
        std::make_shared<const llama_grammar_rules>(std::move(vec_rules)),
        /* .stacks = */                   {},
        /* .partial_utf8 = */             {},
        /* .lazy = */                     lazy,
        /* .awaiting_trigger = */         lazy,
        /* .trigger_buffer = */           "",
        /* .trigger_buffer_positions = */ {},
        std::move(vec_trigger_tokens),
        std::move(vec_trigger_patterns),
        std::move(opaque_tokens),
        /* .arena = */                    {},
        /* .live = */                     {},
        /* .mirror = */                   false,
        trigger_buffer_max,
        false,
    };
    llama_grammar_init_live(*grammar, start_rule_index);
    return grammar;
}

void llama_grammar_free_impl(struct llama_grammar * grammar) {
    if (grammar == nullptr) {
        return;
    }

    delete grammar;
}

struct llama_grammar * llama_grammar_clone_impl(const struct llama_grammar & grammar) {
    auto * clone = new llama_grammar(grammar);
    // a copied vector keeps only its size, the clone gets the arena's room too
    clone->arena.nodes.reserve(grammar.arena.nodes.capacity());
    clone->live.reserve(grammar.live.capacity());
    return clone;
}

void llama_grammar_copy_state(const struct llama_grammar & src, struct llama_grammar & dst) {
    GGML_ASSERT(src.rules == dst.rules);

    src.sync_in();

    // rules, vocab, trigger patterns and opaque tokens are fixed when the grammar is built
    dst.arena.nodes              = src.arena.nodes;
    dst.arena.table              = src.arena.table;
    dst.live                     = src.live;
    dst.mirror                   = src.mirror;
    dst.stacks                   = src.stacks;
    dst.partial_utf8             = src.partial_utf8;
    dst.lazy                     = src.lazy;
    dst.awaiting_trigger         = src.awaiting_trigger;
    dst.trigger_buffer           = src.trigger_buffer;
    dst.trigger_buffer_positions = src.trigger_buffer_positions;
    dst.trigger_tokens           = src.trigger_tokens;
    dst.trigger_buffer_trimmed   = src.trigger_buffer_trimmed;
}

void llama_grammar_apply_impl(const struct llama_grammar & grammar, llama_token_data_array * cur_p) {
    GGML_ASSERT(grammar.vocab != nullptr);

    if (grammar.awaiting_trigger) {
        return;
    }

    grammar.sync_in();

    bool allow_eog = false;
    for (const int32_t stack : grammar.live) {
        if (stack < 0) {
            allow_eog = true;
            break;
        }
    }

    const auto & tv = grammar.vocab->grammar_vocab();
    auto       & s  = llama_grammar_scratch_get();

    // after a partial character a piece decodes differently, only one that starts with a continuation byte can
    // finish it; the table holds the clean decode
    const bool     partial = grammar.partial_utf8.n_remain > 0;
    const uint32_t n_vocab = (uint32_t) tv.flags.size();
    static const uint32_t zero = 0;

    s.reserve(tv);
    if (partial && s.part_cps.size() < tv.cont_cps) {
        s.part_cps.resize(tv.cont_cps);
    }
    size_t part_at = 0;

    auto & cands = s.cands;
    cands.clear();

    const bool any_opaque = !grammar.opaque_tokens.empty();

    for (size_t i = 0; i < cur_p->size; ++i) {
        const llama_token id = cur_p->data[i].id;
        GGML_ASSERT(id >= 0 && (uint32_t) id < n_vocab);

        const uint8_t f = tv.flags[id];
        if (f & llama_grammar_vocab::FLAG_EOG) {
            if (!allow_eog) {
                cur_p->data[i].logit = -INFINITY;
            }
            continue;
        }
        if (f & llama_grammar_vocab::FLAG_EMPTY) {
            cur_p->data[i].logit = -INFINITY;
            continue;
        }

        const uint32_t *   cps;
        llama_partial_utf8 end;
        if (!partial) {
            cps = tv.cps.data() + tv.off[id];
            end = tv.end[id];
        } else if (!(f & llama_grammar_vocab::FLAG_CONT)) {
            cps = &zero;
            end = { 0, -1 };
        } else {
            cps = s.part_cps.data() + part_at;
            part_at += llama_grammar_decode_utf8_into(grammar.vocab->token_to_piece(id).c_str(), grammar.partial_utf8,
                                                      s.part_cps.data() + part_at, &end);
        }

        cands.push_back({ i, cps, end, id, any_opaque && llama_grammar_is_opaque(grammar, id) });
    }

    const auto & rejects = llama_grammar_reject_candidates(grammar.arena, *grammar.rules, grammar.live.data(), grammar.live.size(),
                                                           cands.data(), cands.size(), tv.max_cps, true);
    for (const uint32_t k : rejects) {
        cur_p->data[cands[k].index].logit = -INFINITY;
    }
}

void llama_grammar_accept_impl(struct llama_grammar & grammar, llama_token token) {
    GGML_ASSERT(grammar.vocab != nullptr);

    const auto & piece = grammar.vocab->token_to_piece(token);

    if (grammar.awaiting_trigger) {
        if (std::find(grammar.trigger_tokens.begin(), grammar.trigger_tokens.end(), token) != grammar.trigger_tokens.end()) {
            grammar.awaiting_trigger = false;
            grammar.trigger_buffer.clear();
            grammar.trigger_buffer_positions.clear();
            llama_grammar_accept_token(grammar, token, piece);
            LLAMA_LOG_DEBUG("Grammar triggered on token %u (`%s`)", token, piece.c_str());
            return;
        } else {
            if (grammar.trigger_patterns.empty()) {
                // nothing will read the buffer: a token trigger needs no text
                LLAMA_LOG_DEBUG("Grammar still awaiting trigger after token %d (`%s`)\n", token, piece.c_str());
                return;
            }

            if (!piece.empty()) {
                auto position = std::make_pair(grammar.trigger_buffer.size(), grammar.trigger_buffer.size() + piece.size());
                grammar.trigger_buffer_positions.push_back(std::make_pair(token, position));
                grammar.trigger_buffer += piece;
            }

            for (const auto & trigger_pattern : grammar.trigger_patterns) {
                auto start = trigger_pattern.find(grammar.trigger_buffer, !grammar.trigger_buffer_trimmed);
                if (start != std::string::npos) {
                    grammar.awaiting_trigger = false;

                    // replay tokens that overlap with [start, end)
                    for (const auto & [tok, tok_pos] : grammar.trigger_buffer_positions) {
                        auto [tok_start, tok_end] = tok_pos;
                        if (tok_end <= start) {
                            continue;
                        }

                        size_t piece_start = (tok_start < start) ? start : tok_start; // allow for partial token pieces
                        size_t piece_len = tok_end - piece_start;
                        auto tok_piece = grammar.trigger_buffer.substr(piece_start, piece_len);
                        llama_grammar_accept_token(grammar, tok, tok_piece);
                    }

                    auto constrained_str = grammar.trigger_buffer.substr(start);
                    grammar.trigger_buffer.clear();
                    grammar.trigger_buffer_positions.clear();
                    LLAMA_LOG_DEBUG("Grammar triggered on regex: '%s'\n", constrained_str.c_str());
                    return;
                }
            }

            // no match yet: keep only the tail a pattern can still match in. a match ending in the next piece
            // starts at most trigger_buffer_max bytes back, so the text before that can never be part of it again
            if (grammar.trigger_buffer.size() > grammar.trigger_buffer_max) {
                const size_t drop = grammar.trigger_buffer.size() - grammar.trigger_buffer_max;
                grammar.trigger_buffer.erase(0, drop);
                grammar.trigger_buffer_trimmed = true;

                auto & positions = grammar.trigger_buffer_positions;
                size_t keep = 0;
                for (const auto & pos : positions) {
                    if (pos.second.second <= drop) {
                        continue; // this token's text is all before the kept tail
                    }
                    const size_t lo = pos.second.first > drop ? pos.second.first - drop : 0;
                    positions[keep++] = { pos.first, { lo, pos.second.second - drop } };
                }
                positions.resize(keep);
            }

            LLAMA_LOG_DEBUG("Grammar still awaiting trigger after token %d (`%s`)\n", token, piece.c_str());
            return;
        }
    }

    if (grammar.vocab->is_eog(token)) {
        grammar.sync_in();
        for (const int32_t stack : grammar.live) {
            if (stack < 0) {
                return;
            }
        }
        GGML_ABORT("fatal error");
    }

    llama_grammar_accept_token(grammar, token, piece);
}

// the piece's code points in scratch, its terminator included
static const uint32_t * llama_grammar_decode_piece(const std::string & piece, llama_partial_utf8 partial_start, size_t & n, llama_partial_utf8 & partial_end) {
    auto & buf = llama_grammar_scratch_get().piece_cps;
    const size_t need = strlen(piece.c_str()) + 1;
    if (buf.size() < need) {
        buf.resize(std::max<size_t>(need, 64));
    }
    n = llama_grammar_decode_utf8_into(piece.c_str(), partial_start, buf.data(), &partial_end);
    return buf.data();
}

void llama_grammar_accept_str(struct llama_grammar & grammar, const std::string & piece) {
    grammar.sync_in();

    // Note terminating 0 in decoded string
    size_t             n;
    llama_partial_utf8 partial_end;
    const uint32_t *   code_points = llama_grammar_decode_piece(piece, grammar.partial_utf8, n, partial_end);

    for (size_t k = 0; k + 1 < n; k++) {
        llama_grammar_accept_live(grammar, code_points[k]);
    }
    llama_grammar_compact(grammar.arena, grammar.live);
    grammar.sync_out();

    grammar.partial_utf8 = partial_end;
    if (grammar.live.empty()) {
        throw std::runtime_error("Unexpected empty grammar stack after accepting piece: " + piece);
    }
}

void llama_grammar_accept_token(struct llama_grammar & grammar, llama_token token, const std::string & piece) {
    grammar.sync_in();

    // Note terminating 0 in decoded string
    size_t             n;
    llama_partial_utf8 partial_end;
    const uint32_t *   code_points = llama_grammar_decode_piece(piece, grammar.partial_utf8, n, partial_end);

    // the mask rejects a piece that does not continue a partial character, so accepting one has to fail too
    if (partial_end.n_remain < 0) {
        throw std::runtime_error("Invalid UTF-8 continuation in piece: " + piece + " (" + std::to_string(token) + ")");
    }

    const bool opaque = llama_grammar_is_opaque(grammar, token);

    auto & s     = llama_grammar_scratch_get();
    auto & arena = grammar.arena;
    const auto & rules = *grammar.rules;

    auto & stacks_new = s.set_a;
    stacks_new.clear();
    llama_grammar_stack_out out_new { stacks_new, s.mark_a, s.new_tag() };

    for (const int32_t stack : grammar.live) {
        if (stack < 0) {
            continue;
        }

        const llama_grammar_element * pos = arena.nodes[stack].pos;

        if (pos->type == LLAMA_GRETYPE_TOKEN || pos->type == LLAMA_GRETYPE_TOKEN_NOT) {
            auto match = llama_grammar_match_token(pos, token);
            if (match.first) {
                llama_grammar_advance_stack(arena, rules, llama_grammar_replace_top(arena, stack, match.second), out_new);
            }
        } else if (!opaque) {
            auto & current_stacks = s.set_b;
            current_stacks.assign(1, stack);

            for (size_t k = 0; k + 1 < n; k++) {
                auto & next_stacks = s.set_c;
                next_stacks.clear();
                llama_grammar_stack_out out_next { next_stacks, s.mark_b, s.new_tag() };

                for (const int32_t cur_stack : current_stacks) {
                    llama_grammar_accept_chr(arena, rules, cur_stack, code_points[k], out_next);
                }

                std::swap(current_stacks, next_stacks);
                if (current_stacks.empty()) {
                    break;
                }
            }

            for (const int32_t surviving_stack : current_stacks) {
                out_new.add(surviving_stack);
            }
        }
    }

    grammar.live.assign(stacks_new.begin(), stacks_new.end());
    llama_grammar_compact(arena, grammar.live);
    grammar.sync_out();
    grammar.partial_utf8 = partial_end;

    if (grammar.live.empty()) {
        throw std::runtime_error("Unexpected empty grammar stack after accepting piece: " + piece + " (" + std::to_string(token) + ")");
    }
}

#include "server-ingest.h"

#include "log.h"
#include "llama.h"
#include "hash/xxhash/xxhash.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <random>

#include <sys/mman.h>
#include <unistd.h>

#define ING_INF(fmt, ...) LOG_INF("ingest: " fmt, __VA_ARGS__)
#define ING_WRN(fmt, ...) LOG_WRN("ingest: " fmt, __VA_ARGS__)

//
// ring
//

ingest_ring::~ingest_ring() {
    if (base != nullptr) {
        munmap(base, 2 * cap);
    }
}

bool ingest_ring::init(size_t bytes) {
    const size_t pg = (size_t) sysconf(_SC_PAGESIZE);
    bytes = (bytes + pg - 1) / pg * pg;
    const int fd = memfd_create("llama-ingest-ring", MFD_CLOEXEC);
    if (fd < 0) {
        return false;
    }
    if (ftruncate(fd, (off_t) bytes) != 0) {
        close(fd);
        return false;
    }
    void * area = mmap(nullptr, 2 * bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (area == MAP_FAILED) {
        close(fd);
        return false;
    }
    char * a = (char *) area;
    // neither half is populated at init: a ring faults only the pages of the bodies it carries, so an idle
    // server holds none of it (the low half used to MAP_POPULATE, n_rings x ring_bytes resident for life)
    void * lo = mmap(a,         bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, fd, 0);
    void * hi = mmap(a + bytes, bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, fd, 0);
    close(fd);
    if (lo == MAP_FAILED || hi == MAP_FAILED) {
        munmap(area, 2 * bytes);
        return false;
    }
    base = a;
    cap  = bytes;
    page = pg;
    touched = 0;
    head = tail = 0;
    return true;
}

void ingest_ring::write(const char * data, size_t n) {
    // the second mapping makes a wrapping write contiguous
    memcpy(at(head), data, n);
    head += n;
    if ((size_t) head > touched) {
        touched = (size_t) head;
    }
}

void ingest_ring::release_pages() {
    if (base == nullptr || touched == 0) {
        return;
    }
    // every body starts at 0 (ingest_request::begin), so the pages up to `touched` are the body's alone: punch
    // them out of the memfd, so an idle slot holds no shmem and the next body faults zero pages
    const size_t len = std::min(cap, (touched + page - 1) / page * page);
#if defined(MADV_REMOVE)
    if (madvise(base, len, MADV_REMOVE) != 0)
#endif
    {
        madvise(base, len, MADV_DONTNEED);
    }
    touched = 0;
}

//
// scanner
//

void ingest_scan::reset(uint64_t at) {
    depth = 0;
    st    = S_VALUE;
    lex   = L_NONE;
    esc   = 0;
    pos   = at;
    error = nullptr;
}

void ingest_scan::resume_in_array(uint64_t at) {
    reset(at);
    stack[0] = '{';
    stack[1] = '[';
    depth    = 2;
    st       = S_COMMA_OR_END;
}

static inline bool is_ws(char c) {
    return c == ' ' || c == '\n' || c == '\r' || c == '\t';
}

static inline bool is_hex(char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

void ingest_scan::value_done(sink & s, uint64_t end) {
    s.on_value_end(depth, end);
    st = depth == 0 ? S_DONE : S_COMMA_OR_END;
}

bool ingest_scan::end_number(sink & s) {
    // accepting states: 2 a lone zero, 3 integer digits, 5 fraction digits, 8 exponent digits
    if (num != 2 && num != 3 && num != 5 && num != 8) {
        return fail("bad number");
    }
    lex = L_NONE;
    value_done(s, pos);
    return true;
}

bool ingest_scan::structural(char c, sink & s) {
    if (is_ws(c)) {
        return true;
    }
    switch (st) {
        case S_VALUE_OR_END:
            if (c == ']') {
                depth--;
                value_done(s, pos + 1);
                return true;
            }
            [[fallthrough]];
        case S_VALUE:
            s.on_value_begin(depth, pos);
            switch (c) {
                case '{':
                    if (depth == MAX_DEPTH) {
                        return fail("too deep");
                    }
                    stack[depth++] = '{';
                    st = S_KEY_OR_END;
                    return true;
                case '[':
                    if (depth == MAX_DEPTH) {
                        return fail("too deep");
                    }
                    stack[depth++] = '[';
                    st = S_VALUE_OR_END;
                    return true;
                case '"':
                    lex = L_STRING; str_key = false; str_esc_seen = false; esc = 0; tok_start = pos;
                    return true;
                case 't': lex = L_LITERAL; lit = "true";  lit_len = 4; lit_pos = 1; return true;
                case 'f': lex = L_LITERAL; lit = "false"; lit_len = 5; lit_pos = 1; return true;
                case 'n': lex = L_LITERAL; lit = "null";  lit_len = 4; lit_pos = 1; return true;
                case '-': lex = L_NUMBER; num = 1; return true;
                case '0': lex = L_NUMBER; num = 2; return true;
                default:
                    if (c >= '1' && c <= '9') {
                        lex = L_NUMBER; num = 3;
                        return true;
                    }
                    return fail("unexpected character");
            }
        case S_KEY_OR_END:
            if (c == '}') {
                depth--;
                value_done(s, pos + 1);
                return true;
            }
            [[fallthrough]];
        case S_KEY:
            if (c != '"') {
                return fail("expected a key");
            }
            lex = L_STRING; str_key = true; str_esc_seen = false; esc = 0; tok_start = pos;
            return true;
        case S_COLON:
            if (c != ':') {
                return fail("expected ':'");
            }
            st = S_VALUE;
            return true;
        case S_COMMA_OR_END:
            if (c == ',') {
                st = stack[depth - 1] == '{' ? S_KEY : S_VALUE;
                return true;
            }
            if ((c == '}' && stack[depth - 1] == '{') || (c == ']' && stack[depth - 1] == '[')) {
                depth--;
                value_done(s, pos + 1);
                return true;
            }
            return fail("expected ',' or a closing bracket");
        case S_DONE:
            return fail("data after the value");
        case S_ERROR:
            return false;
    }
    return fail("bad state");
}

bool ingest_scan::feed(const char * data, size_t n, sink & s) {
    if (st == S_ERROR) {
        return false;
    }
    size_t i = 0;
    while (i < n) {
        const char c = data[i];
        switch (lex) {
            case L_STRING: {
                if (esc == 0) {
                    // the bulk of a body: plain string bytes up to the next quote, backslash or control byte
                    size_t j = i;
                    while (j < n) {
                        const unsigned char b = (unsigned char) data[j];
                        if (b == '"' || b == '\\' || b < 0x20) {
                            break;
                        }
                        j++;
                    }
                    pos += j - i;
                    i = j;
                    if (i == n) {
                        return true;
                    }
                    const char b = data[i];
                    if (b == '"') {
                        lex = L_NONE;
                        if (str_key) {
                            s.on_key(depth, tok_start, pos + 1, str_esc_seen);
                            st = S_COLON;
                        } else {
                            value_done(s, pos + 1);
                        }
                    } else if (b == '\\') {
                        esc = 1;
                        str_esc_seen = true;
                    } else {
                        return fail("control character in a string");
                    }
                } else if (esc == 1) {
                    switch (c) {
                        case '"': case '\\': case '/': case 'b': case 'f': case 'n': case 'r': case 't':
                            esc = 0;
                            break;
                        case 'u':
                            esc = 5;
                            break;
                        default:
                            return fail("bad escape");
                    }
                } else {
                    if (!is_hex(c)) {
                        return fail("bad \\u escape");
                    }
                    esc = esc == 2 ? 0 : esc - 1;
                }
                pos++;
                i++;
                break;
            }
            case L_NUMBER: {
                bool more = true;
                switch (num) {
                    case 1: if (c == '0') { num = 2; } else if (c >= '1' && c <= '9') { num = 3; } else { return fail("bad number"); } break;
                    case 2: if (c == '.') { num = 4; } else if (c == 'e' || c == 'E') { num = 6; } else { more = false; } break;
                    case 3: if (c >= '0' && c <= '9') { } else if (c == '.') { num = 4; } else if (c == 'e' || c == 'E') { num = 6; } else { more = false; } break;
                    case 4: if (c >= '0' && c <= '9') { num = 5; } else { return fail("bad number"); } break;
                    case 5: if (c >= '0' && c <= '9') { } else if (c == 'e' || c == 'E') { num = 6; } else { more = false; } break;
                    case 6: if (c == '+' || c == '-') { num = 7; } else if (c >= '0' && c <= '9') { num = 8; } else { return fail("bad number"); } break;
                    case 7: if (c >= '0' && c <= '9') { num = 8; } else { return fail("bad number"); } break;
                    case 8: if (!(c >= '0' && c <= '9')) { more = false; } break;
                    default: return fail("bad number");
                }
                if (more) {
                    pos++;
                    i++;
                } else if (!end_number(s)) {
                    return false;
                }
                // the terminating byte is handled as structure on the next pass
                break;
            }
            case L_LITERAL:
                if (c != lit[lit_pos]) {
                    return fail("bad literal");
                }
                lit_pos++;
                pos++;
                i++;
                if (lit_pos == lit_len) {
                    lex = L_NONE;
                    value_done(s, pos);
                }
                break;
            case L_NONE:
                if (!structural(c, s)) {
                    return false;
                }
                pos++;
                i++;
                break;
        }
    }
    return true;
}

bool ingest_scan::finish(sink & s) {
    if (st == S_ERROR) {
        return false;
    }
    if (lex == L_NUMBER && depth == 0) {
        if (!end_number(s)) {
            return false;
        }
    }
    if (!done()) {
        return fail("truncated");
    }
    return true;
}

//
// hashing, stubs, tokens
//

void ingest_hash(const char * data, size_t n, uint64_t & h0, uint64_t & h1) {
    const XXH128_hash_t h = XXH3_128bits(data, n);
    h0 = h.low64;
    h1 = h.high64;
}

// printable ASCII, so that a template's tojson or escape filters leave it as it is; the nonce is fixed at init
static std::string g_sentinel;

static const std::string & sentinel() {
    static std::once_flag once;
    std::call_once(once, [] {
        std::random_device rd;
        char buf[32];
        snprintf(buf, sizeof(buf), "~~ingest%08x%08x:", rd(), rd());
        g_sentinel = buf;
    });
    return g_sentinel;
}

bool ingest_has_sentinel(const std::string & text) {
    const std::string & s = sentinel();
    return text.size() >= s.size() && memmem(text.data(), text.size(), s.data(), s.size()) != nullptr;
}

static constexpr size_t STUB_KEEP = 256; // strings up to this size stay as they are
static constexpr size_t STUB_END  = 64;  // a longer string keeps its first and last 64 bytes

static std::string stub_string(const std::string & s, size_t idx) {
    if (s.size() <= STUB_KEEP) {
        return s;
    }
    size_t h = STUB_END;
    while (h > 0 && ((unsigned char) s[h] & 0xC0) == 0x80) {
        h--;
    }
    size_t t = s.size() - STUB_END;
    while (t < s.size() && ((unsigned char) s[t] & 0xC0) == 0x80) {
        t++;
    }
    std::string out;
    out.reserve(h + sentinel().size() + 16 + (s.size() - t));
    out.append(s, 0, h);
    out += sentinel();
    out += std::to_string(idx);
    out += "~~";
    out.append(s, t, std::string::npos);
    return out;
}

static common_json stub_value(const common_json & v, size_t idx, int depth) {
    if (v.is_string()) {
        return common_json(stub_string(v.get<std::string>(), idx));
    }
    if (depth > 32) {
        return v;
    }
    if (v.is_array()) {
        common_json out = common_json::array();
        for (const auto & e : v) {
            out.push_back(stub_value(e, idx, depth + 1));
        }
        return out;
    }
    if (v.is_object()) {
        common_json out = common_json::object();
        for (const auto & [k, e] : v.items()) {
            if (k == "arguments" && e.is_string()) {
                // a template may parse the arguments: keep them parseable, with their long strings cut
                const std::string raw = e.get<std::string>();
                common_json parsed = common_json::parse_no_throw(raw);
                if (parsed.is_object() && raw.size() > STUB_KEEP) {
                    out[k] = stub_value(parsed, idx, depth + 1).dump();
                    continue;
                }
            }
            out[k] = stub_value(e, idx, depth + 1);
        }
        return out;
    }
    return v;
}

common_json ingest_stub_message(const common_json & msg, size_t idx, bool & has_media) {
    has_media = false;
    if (msg.is_object() && msg.contains("content") && msg.at("content").is_array()) {
        for (const auto & p : msg.at("content")) {
            if (!p.is_object() || !p.contains("type") || !p.at("type").is_string() ||
                p.at("type").get<std::string>() != "text") {
                has_media = true;
            }
        }
    }
    return stub_value(msg, idx, 0);
}

// append the tokens of text, written straight into out
static void tok_append(const llama_vocab * vocab, const std::string & text, bool special, llama_tokens & out) {
    const size_t off = out.size();
    size_t room = text.size() + 1;
    out.resize(off + room);
    int32_t n = llama_tokenize(vocab, text.data(), (int32_t) text.size(), out.data() + off, (int32_t) room, false, special);
    if (n < 0) {
        room = (size_t) -n;
        out.resize(off + room);
        n = llama_tokenize(vocab, text.data(), (int32_t) text.size(), out.data() + off, (int32_t) room, false, special);
        GGML_ASSERT(n == (int32_t) room);
    }
    out.resize(off + (size_t) n);
}

static uint64_t text_hash(const std::string & t) {
    return XXH3_64bits(t.data(), t.size());
}

// Special tokens by their first byte, for finding a cut: a prompt tokenized as one string is split at special
// tokens first and each piece is tokenized on its own, so the tokens of a string cut right before a special
// token are the tokens of the two sides (unless the token strips the whitespace before it)
namespace {
struct special_index {
    const llama_vocab * vocab = nullptr;
    std::vector<std::vector<std::string>> by_byte = std::vector<std::vector<std::string>>(256);
};
}

static const special_index & specials(const llama_vocab * vocab) {
    static std::mutex mtx;
    static std::vector<std::unique_ptr<special_index>> all;
    std::lock_guard<std::mutex> lk(mtx);
    for (const auto & si : all) {
        if (si->vocab == vocab) {
            return *si;
        }
    }
    auto si = std::make_unique<special_index>();
    si->vocab = vocab;
    const int32_t n = llama_vocab_n_tokens(vocab);
    char buf[512];
    for (llama_token id = 0; id < n; id++) {
        const llama_token_attr attr = llama_vocab_get_attr(vocab, id);
        if (!(attr & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED | LLAMA_TOKEN_ATTR_UNKNOWN))) {
            continue;
        }
        if (attr & LLAMA_TOKEN_ATTR_LSTRIP) {
            continue; // it takes the whitespace before it: no cut in front of it
        }
        const int32_t len = llama_token_to_piece(vocab, id, buf, sizeof(buf), 0, true);
        if (len <= 0 || len > (int32_t) sizeof(buf)) {
            continue;
        }
        si->by_byte[(unsigned char) buf[0]].emplace_back(buf, (size_t) len);
    }
    all.push_back(std::move(si));
    return *all.back();
}

// the length of a special token starting at text[x], 0 when none does
static size_t special_at(const special_index & si, const char * text, size_t n, size_t x) {
    size_t best = 0;
    for (const auto & sp : si.by_byte[(unsigned char) text[x]]) {
        if (sp.size() > best && n - x >= sp.size() && memcmp(text + x, sp.data(), sp.size()) == 0) {
            best = sp.size();
        }
    }
    return best;
}

// The prompt as pieces: input parts whole, template parts cut before each special token they hold when the prompt
// is tokenized as one string (so a segment can start there), and every part its own segment otherwise
static void make_pieces(const special_index * si, const common_chat_prompt & prompt, std::vector<ingest_piece> & out) {
    out.clear();
    for (const auto & p : prompt.parts) {
        const char * t = p.text.data();
        const size_t n = p.text.size();
        if (si == nullptr || p.is_input() || n == 0) {
            out.push_back({ t, n, p.mark, false });
            continue;
        }
        size_t start   = 0;
        size_t covered = 0; // a special token found earlier reaches here: no cut inside it
        for (size_t x = 0; x < n; x++) {
            const size_t len = special_at(*si, t, n, x);
            if (len == 0) {
                continue;
            }
            if (x >= covered && x > start) {
                out.push_back({ t + start, x - start, 0, false });
                start = x;
            }
            covered = std::max(covered, x + len);
        }
        out.push_back({ t + start, n - start, 0, false });
    }
    for (size_t i = 0; i < out.size(); i++) {
        ingest_piece & pc = out[i];
        pc.cut = i == 0 || si == nullptr || (pc.mark == 0 && pc.len > 0 && special_at(*si, pc.ptr, pc.len, 0) > 0);
    }
}

static void push_part(ingest_tokenized & out, const ingest_piece & p, bool seg, uint64_t hash) {
    ingest_part ip;
    ip.mark = p.mark;
    ip.seg  = seg ? 1 : 0;
    if (p.mark != 0) {
        ip.hash = hash;
    } else {
        ip.text_off = (uint32_t) out.tmpl_text.size();
        ip.text_len = (uint32_t) p.len;
        out.tmpl_text.append(p.ptr, p.len);
    }
    out.parts.push_back(ip);
}

// the tokens of the segment that starts at part `first` and holds `text`
static void close_segment(const llama_vocab * vocab, ingest_tokenized & out, size_t first, const std::string & text,
                          bool special) {
    const uint32_t off = (uint32_t) out.tokens.size();
    tok_append(vocab, text, special, out.tokens);
    for (size_t j = first; j < out.parts.size(); j++) {
        out.parts[j].tok_off = off;
    }
    out.parts[first].tok_len = (uint32_t) (out.tokens.size() - off);
    out.n_tokenized += text.size();
}

static uint64_t piece_hash(const ingest_piece & p) {
    return XXH3_64bits(p.ptr, p.len);
}

static bool piece_has_sentinel(const ingest_piece & p) {
    const std::string & s = sentinel();
    return p.len >= s.size() && memmem(p.ptr, p.len, s.data(), s.size()) != nullptr;
}

static void tokenized_clear(ingest_tokenized & out) {
    out.tokens.clear();
    out.parts.clear();
    out.tmpl_text.clear();
    out.seg_text.clear();
    out.n_reused = 0;
    out.n_tokenized = 0;
}

void ingest_tokenize_full(const llama_vocab * vocab, const common_chat_prompt & prompt, bool whole,
                          ingest_tokenized & out) {
    tokenized_clear(out);
    make_pieces(whole ? &specials(vocab) : nullptr, prompt, out.pieces);
    // BOS and EOS go around the whole sequence, not around each part (same as tokenize_chat_prompt)
    if (llama_vocab_get_add_bos(vocab)) {
        out.tokens.push_back(llama_vocab_bos(vocab));
    }
    size_t first = 0;
    bool special = true;
    for (size_t i = 0; i < out.pieces.size(); i++) {
        const ingest_piece & p = out.pieces[i];
        if (p.cut && i > 0) {
            close_segment(vocab, out, first, out.seg_text, special);
            out.seg_text.clear();
        }
        if (p.cut) {
            first = i;
            special = whole || p.mark == 0;
        }
        out.seg_text.append(p.ptr, p.len);
        push_part(out, p, p.cut, p.mark != 0 ? piece_hash(p) : 0);
    }
    if (!out.pieces.empty()) {
        close_segment(vocab, out, first, out.seg_text, special);
    }
    if (llama_vocab_get_add_eos(vocab)) {
        out.tokens.push_back(llama_vocab_eos(vocab));
    }
}

bool ingest_tokenize_tail(const llama_vocab * vocab, const ingest_conv & conv, const common_chat_prompt & prompt,
                          bool whole, ingest_tokenized & out) {
    tokenized_clear(out);
    make_pieces(whole ? &specials(vocab) : nullptr, prompt, out.pieces);
    if (llama_vocab_get_add_bos(vocab)) {
        out.tokens.push_back(llama_vocab_bos(vocab));
    }
    const auto & pieces = out.pieces;
    const auto same_part = [&](size_t i, uint64_t & hash) {
        if (i >= conv.parts.size()) {
            return false;
        }
        const ingest_part & cp = conv.parts[i];
        const ingest_piece & p = pieces[i];
        hash = 0;
        if (p.mark == 0) {
            return cp.mark == 0 && cp.text_len == p.len && memcmp(conv.tmpl_text.data() + cp.text_off, p.ptr, p.len) == 0;
        }
        if (cp.mark != p.mark) {
            return false;
        }
        hash = cp.hash;
        // a matched message's content stands in as a stub: its real tokens are the previous prompt's
        return piece_has_sentinel(p) || piece_hash(p) == cp.hash;
    };
    bool diverged = false;
    size_t i = 0;
    while (i < pieces.size()) {
        // the segment [i, j)
        size_t j = i + 1;
        while (j < pieces.size() && !pieces[j].cut) {
            j++;
        }
        bool reuse = !diverged && i < conv.parts.size() && conv.parts[i].seg &&
                     (j == conv.parts.size() || (j < conv.parts.size() && conv.parts[j].seg));
        const size_t n_out  = out.parts.size();
        const size_t n_tmpl = out.tmpl_text.size();
        for (size_t k = i; reuse && k < j; k++) {
            uint64_t hash;
            reuse = same_part(k, hash);
            if (reuse) {
                push_part(out, pieces[k], k == i, hash);
            }
        }
        if (reuse) {
            const ingest_part & cp = conv.parts[i];
            const uint32_t off = (uint32_t) out.tokens.size();
            out.tokens.insert(out.tokens.end(), conv.tokens.begin() + cp.tok_off,
                              conv.tokens.begin() + cp.tok_off + cp.tok_len);
            for (size_t k = n_out; k < out.parts.size(); k++) {
                out.parts[k].tok_off = off;
            }
            out.parts[n_out].tok_len = cp.tok_len;
            out.n_reused += cp.tok_len;
        } else {
            diverged = true;
            out.parts.resize(n_out);
            out.tmpl_text.resize(n_tmpl);
            out.seg_text.clear();
            for (size_t k = i; k < j; k++) {
                if (piece_has_sentinel(pieces[k])) {
                    // the template rendered a matched message differently than last turn: its real text is not here
                    return false;
                }
                out.seg_text.append(pieces[k].ptr, pieces[k].len);
                push_part(out, pieces[k], k == i, pieces[k].mark != 0 ? piece_hash(pieces[k]) : 0);
            }
            close_segment(vocab, out, n_out, out.seg_text, whole || pieces[i].mark == 0);
        }
        i = j;
    }
    if (llama_vocab_get_add_eos(vocab)) {
        out.tokens.push_back(llama_vocab_eos(vocab));
    }
    return true;
}

int32_t ingest_prefix_tokens(const llama_vocab * vocab, const ingest_tokenized & tok, size_t chars, size_t * tokenized) {
    const auto & pieces = tok.pieces;
    if (pieces.empty() || tok.parts.size() != pieces.size()) {
        return -1;
    }
    const int32_t bos = llama_vocab_get_add_bos(vocab) ? 1 : 0;
    const int32_t eos = llama_vocab_get_add_eos(vocab) ? 1 : 0;
    size_t at = 0, seg = 0, seg_at = 0;
    bool inside = false;
    for (size_t p = 0; p < pieces.size(); p++) {
        if (tok.parts[p].seg) {
            seg    = p;
            seg_at = at;
        }
        if (chars < at + pieces[p].len) {
            inside = true;
            break;
        }
        at += pieces[p].len;
    }
    if (!inside) {
        return chars == at ? (int32_t) tok.tokens.size() - bos - eos : -1;
    }
    const int32_t base = (int32_t) tok.parts[seg].tok_off - bos;
    if (chars == seg_at) {
        return base;
    }
    // a segment after the first starts with a special token: an offset inside it leaves raw text that the side before
    // the cut would tokenize together with it
    if (seg > 0 && chars < seg_at + special_at(specials(vocab), pieces[seg].ptr, pieces[seg].len, 0)) {
        return -1;
    }
    static thread_local std::string head;
    head.clear();
    for (size_t p = seg; p < pieces.size() && seg_at + head.size() < chars; p++) {
        head.append(pieces[p].ptr, std::min(pieces[p].len, chars - seg_at - head.size()));
    }
    if (tokenized != nullptr) {
        *tokenized += head.size();
    }
    // a buffer of 0 tokens: the count comes back negated, nothing is written
    const int32_t n = llama_tokenize(vocab, head.data(), (int32_t) head.size(), nullptr, 0, false, true);
    return base + (n < 0 ? -n : n);
}

//
// request
//

static constexpr uint32_t CHUNK = 4096;

void ingest_request::begin(ingest_ring * r, uint64_t content_length, ingest_conv * c) {
    // the slot's ring holds one body at a time: starting at 0 keeps its resident pages to the largest body seen
    r->head = r->tail = 0;
    ring    = r;
    base    = r->head;
    size    = 0;
    expect  = content_length;
    conv    = c;
    matching = false;
    match_chunk = 0;
    match_msgs  = 0;
    snap        = 0;
    scanning    = false;
    scanned_to  = 0;
    scan_ok     = true;
    doubt       = false;
    fields.clear();
    msgs.clear();
    messages_field = -1;
    cur_field   = -1;
    in_messages = false;
    msgs_closed = false;
    tail_mode   = false;
    if (conv != nullptr && conv->valid && !conv->disabled && !conv->chunks.empty()) {
        matching = true;
    } else {
        start_scan(0, false);
    }
}

void ingest_request::start_scan(uint64_t from, bool resume) {
    scanning = true;
    scanned_to = from;
    if (resume) {
        scan.resume_in_array(from);
        in_messages = true;
    } else {
        scan.reset(0);
    }
}

void ingest_request::advance_match() {
    while (matching && match_chunk < conv->chunks.size()) {
        const ingest_chunk & ch = conv->chunks[match_chunk];
        if (size < ch.end) {
            return;
        }
        const uint64_t start = match_chunk > 0 ? conv->chunks[match_chunk - 1].end : 0;
        uint64_t h0, h1;
        const std::string_view v = view(start, ch.end);
        ingest_hash(v.data(), v.size(), h0, h1);
        if (h0 != ch.h0 || h1 != ch.h1) {
            matching = false;
            break;
        }
        match_chunk++;
        while (match_msgs < conv->msg_end.size() && conv->msg_end[match_msgs] <= ch.end) {
            match_msgs++;
        }
        snap = match_msgs > 0 ? conv->msg_end[match_msgs - 1] : 0;
        // matched bytes are done with: nothing reads them again unless the request falls back
        ring->release_to(base + snap);
    }
    if (matching && match_chunk == conv->chunks.size()) {
        matching = false;
    }
    if (!matching) {
        // snap back to the last message end inside the matched bytes
        if (match_msgs > 0) {
            // chunks past the snap point matched too, but they belong to a message that did not
            while (match_chunk > 0 && conv->chunks[match_chunk - 1].end > snap) {
                match_chunk--;
            }
            start_scan(snap, true);
        } else {
            snap = 0;
            match_chunk = 0;
            start_scan(0, false);
        }
    }
}

void ingest_request::on_bytes() {
    if (matching) {
        advance_match();
    }
    if (scanning && scan_ok && scanned_to < size) {
        const std::string_view v = view(scanned_to, size);
        scan_ok = scan.feed(v.data(), v.size(), *this);
        scanned_to = size;
    }
}

void ingest_request::finish() {
    if (matching) {
        // the body ended inside the previous one: whatever matched up to a message end stands
        matching = false;
        if (match_msgs > 0) {
            while (match_chunk > 0 && conv->chunks[match_chunk - 1].end > snap) {
                match_chunk--;
            }
            start_scan(snap, true);
        } else {
            snap = 0;
            match_chunk = 0;
            start_scan(0, false);
        }
    }
    on_bytes();
    if (scan_ok) {
        scan_ok = scan.finish(*this);
    }
    tail_mode = scan_ok && !doubt && snap > 0 && msgs_closed;
}

void ingest_request::on_key(int depth, uint64_t start, uint64_t end, bool escaped) {
    if (depth != 1) {
        return;
    }
    if (escaped) {
        doubt = true; // a key spelled with escapes: compare it after unescaping, which is the full path
    }
    ingest_field f;
    f.key = { start, end };
    fields.push_back(f);
    cur_field = (int) fields.size() - 1;
    const std::string_view k = view(start, end);
    if (k == "\"messages\"") {
        if (messages_field >= 0 || snap > 0) {
            doubt = true; // a second `messages`: the old path decides which one counts
        }
        messages_field = cur_field;
    }
}

void ingest_request::on_value_begin(int depth, uint64_t p) {
    if (depth == 0) {
        if (*ring->at(base + p) != '{') {
            doubt = true;
        }
    } else if (depth == 1) {
        if (cur_field >= 0) {
            fields[cur_field].val.start = p;
        }
        if (cur_field >= 0 && cur_field == messages_field) {
            if (*ring->at(base + p) != '[') {
                doubt = true;
            } else {
                in_messages = true;
            }
        }
    } else if (depth == 2 && in_messages) {
        if (*ring->at(base + p) != '{') {
            doubt = true;
        }
        msgs.push_back({ p, 0 });
    }
}

void ingest_request::on_value_end(int depth, uint64_t end) {
    if (depth == 1) {
        if (in_messages) {
            in_messages = false;
            msgs_closed = true;
        }
        if (cur_field >= 0) {
            fields[cur_field].val.end = end;
        }
    } else if (depth == 2 && in_messages && !msgs.empty()) {
        msgs.back().end = end;
    }
}

void ingest_request::release() {
    if (conv_lock.owns_lock()) {
        conv_lock.unlock();
    }
    conv = nullptr;
}

ingest_request::~ingest_request() {
    release();
}

//
// process-wide state
//

namespace {

struct ingest_global {
    ingest_config cfg;

    std::mutex                               ring_mtx;
    std::condition_variable                  ring_cv;
    std::vector<std::unique_ptr<ingest_slot>> slots;
    std::vector<ingest_slot *>               free_slots;

    std::mutex                               conv_mtx;
    std::vector<std::unique_ptr<ingest_conv>> convs;
    uint64_t                                 tick = 0;

    std::mutex   stats_mtx;
    ingest_stats stats;
};

ingest_global & G() {
    static ingest_global g;
    return g;
}

size_t env_size(const char * name, size_t def) {
    const char * e = getenv(name);
    return e != nullptr && *e != '\0' ? (size_t) std::max(0LL, atoll(e)) : def;
}

} // namespace

const ingest_config & ingest_get_config() {
    return G().cfg;
}

void ingest_init(const common_params & params) {
    auto & g = G();
    const char * on = getenv("LLAMA_SERVER_INGEST");
    g.cfg.enabled = on == nullptr || atoi(on) > 0;
    if (!g.cfg.enabled) {
        return;
    }
    const char * v = getenv("LLAMA_SERVER_INGEST_VERIFY");
    g.cfg.verify = v != nullptr && atoi(v) > 0;

    // measured, not n_ctx * 8: the largest body the admission gate saw in production is 0.67 MiB
    // (http_body_max_bytes) and a 262k-token conversation with its tool schema is about 1.2 MiB; 2 MiB is
    // three times that. The rings fault their pages only as bodies arrive and give them back when the
    // body is done, so n_rings x ring is the cap, not the resident
    size_t ring = (size_t) 2 << 20;
    ring = env_size("LLAMA_SERVER_INGEST_RING_MIB", 0) > 0 ? env_size("LLAMA_SERVER_INGEST_RING_MIB", 0) << 20 : ring;
    g.cfg.ring_bytes = ring;
    // one ring per body in flight: n_parallel + 4, the count still comes from the flag
    g.cfg.n_rings = (int) env_size("LLAMA_SERVER_INGEST_RINGS", (size_t) std::max(params.n_parallel, 1) + 4);
    g.cfg.n_convs = (int) env_size("LLAMA_SERVER_INGEST_CONVS", 64);
    // [ingest-cap] what one conversation may keep for its next turn, in bytes: the kept state tracks the body
    // (~1-2.5x), so twice a ring holds any body the ingest path takes, and the table is n_convs caps by
    // construction. A commit past it keeps nothing: "not now", never unbounded
    const size_t conv_cap = env_size("LLAMA_SERVER_INGEST_CONV_BYTES", 0);
    g.cfg.conv_cap_bytes = conv_cap > 0 ? conv_cap : 2 * ring;

    for (int i = 0; i < g.cfg.n_rings; i++) {
        auto s = std::make_unique<ingest_slot>();
        if (!s->ring.init(ring)) {
            ING_WRN("%s", "could not map a receive ring, ingest is off\n");
            g.cfg.enabled = false;
            g.slots.clear();
            g.free_slots.clear();
            return;
        }
        // the scan tables and token buffers keep their capacity across requests
        s->req.fields.reserve(64);
        s->req.msgs.reserve(4096);
        g.free_slots.push_back(s.get());
        g.slots.push_back(std::move(s));
    }
    for (int i = 0; i < g.cfg.n_convs; i++) {
        g.convs.push_back(std::make_unique<ingest_conv>());
    }
    sentinel();
    ING_INF("%d receive rings of %zu MiB, %d conversations kept for the byte match%s\n", g.cfg.n_rings,
            ring >> 20, g.cfg.n_convs, g.cfg.verify ? ", every request verified" : "");
}

ingest_slot * ingest_acquire_slot(const std::function<bool()> & closed) {
    auto & g = G();
    std::unique_lock<std::mutex> lk(g.ring_mtx);
    while (g.free_slots.empty()) {
        g.ring_cv.wait_for(lk, std::chrono::milliseconds(250));
        if (!g.free_slots.empty()) {
            break;
        }
        lk.unlock();
        const bool gone = closed && closed();
        lk.lock();
        if (gone) {
            return nullptr;
        }
    }
    ingest_slot * s = g.free_slots.back();
    g.free_slots.pop_back();
    return s;
}

void ingest_release_slot(ingest_slot * s) {
    if (s == nullptr) {
        return;
    }
    ingest_release_slot_if(s, ingest_slot_lease(s));
}

uint64_t ingest_slot_lease(ingest_slot * s) {
    auto & g = G();
    std::lock_guard<std::mutex> lk(g.ring_mtx);
    return s->lease;
}

void ingest_release_slot_if(ingest_slot * s, uint64_t lease) {
    if (s == nullptr) {
        return;
    }
    auto & g = G();
    std::lock_guard<std::mutex> lk(g.ring_mtx);
    if (s->lease != lease) {
        return;
    }
    s->lease++;
    s->req.release();
    s->ring.release_pages();
    g.free_slots.push_back(s);
    g.ring_cv.notify_one();
}

ingest_slot_guard::ingest_slot_guard(ingest_slot * s) : slot(s), lease(s != nullptr ? ingest_slot_lease(s) : 0) {}

ingest_slot_guard::~ingest_slot_guard() {
    release();
}

void ingest_slot_guard::release() {
    if (slot != nullptr) {
        ingest_release_slot_if(slot, lease);
        slot = nullptr;
    }
}

ingest_slot * ingest_slot_guard::dismiss() {
    ingest_slot * s = slot;
    slot = nullptr;
    return s;
}

ingest_conv * ingest_find_conv(const std::string & key, std::unique_lock<std::mutex> & lock) {
    auto & g = G();
    if (key.empty() || g.convs.empty()) {
        return nullptr;
    }
    for (int attempt = 0; attempt < 4; attempt++) {
        ingest_conv * found = nullptr;
        {
            std::lock_guard<std::mutex> lk(g.conv_mtx);
            for (auto & c : g.convs) {
                if (c->key == key) {
                    found = c.get();
                    break;
                }
            }
            if (found == nullptr) {
                // recycle the least recently used entry nobody holds
                ingest_conv * victim = nullptr;
                for (auto & c : g.convs) {
                    if (c->mtx.try_lock()) {
                        if (victim == nullptr || c->last_use < victim->last_use) {
                            if (victim != nullptr) {
                                victim->mtx.unlock();
                            }
                            victim = c.get();
                        } else {
                            c->mtx.unlock();
                        }
                    }
                }
                if (victim == nullptr) {
                    return nullptr;
                }
                // [ingest-cap] the evicted conversation's buffers go now, not when the new one commits
                ingest_conv_free_state(*victim);
                victim->key      = key;
                victim->valid    = false;
                victim->disabled = false;
                victim->verified = false;
                victim->last_use = ++g.tick;
                lock = std::unique_lock<std::mutex>(victim->mtx, std::adopt_lock);
                return victim;
            }
            found->last_use = ++g.tick;
        }
        lock = std::unique_lock<std::mutex>(found->mtx);
        if (found->key == key) {
            return found;
        }
        lock.unlock();
        lock = std::unique_lock<std::mutex>();
    }
    return nullptr;
}

bool ingest_conv_holds(const std::string & key) {
    auto & g = G();
    if (key.empty() || g.convs.empty()) {
        return false;
    }
    ingest_conv * found = nullptr;
    {
        std::lock_guard<std::mutex> lk(g.conv_mtx);
        for (auto & c : g.convs) {
            if (c->key == key) {
                found = c.get();
                break;
            }
        }
    }
    if (found == nullptr) {
        return false;
    }
    // a request reading it holds the lock for as long as its body is parsed: it is not waited for
    std::unique_lock<std::mutex> lk(found->mtx, std::try_to_lock);
    if (!lk.owns_lock()) {
        return false;
    }
    return found->key == key && found->valid && !found->disabled && !found->chunks.empty();
}

bool ingest_conv_ready(const ingest_conv & c) {
    return c.valid && !c.disabled && !c.chunks.empty();
}

bool ingest_forget_conv(const std::string & key) {
    auto & g = G();
    if (key.empty() || g.convs.empty()) {
        return false;
    }
    ingest_conv * found = nullptr;
    {
        std::lock_guard<std::mutex> lk(g.conv_mtx);
        for (auto & c : g.convs) {
            if (c->key == key) {
                found = c.get();
                break;
            }
        }
    }
    if (found == nullptr) {
        return false;
    }
    std::lock_guard<std::mutex> lk(found->mtx);
    if (found->key != key) {
        return false; // recycled for another key while this waited
    }
    // [ingest-cap] freed, not cleared: the released session gives its buffers back
    ingest_conv_free_state(*found);
    std::string().swap(found->key);
    found->disabled = false;
    found->last_use = 0;
    return true;
}

ingest_stats ingest_get_stats() {
    auto & g = G();
    std::lock_guard<std::mutex> lk(g.stats_mtx);
    return g.stats;
}

void ingest_set_last(bool hit, uint64_t us, uint64_t allocs) {
    auto & g = G();
    std::lock_guard<std::mutex> lk(g.stats_mtx);
    g.stats.last_hit    = hit ? 1 : 0;
    g.stats.last_us     = us;
    g.stats.last_allocs = allocs;
}

void ingest_count(uint64_t ingest_stats::*field, uint64_t n) {
    auto & g = G();
    std::lock_guard<std::mutex> lk(g.stats_mtx);
    g.stats.*field += n;
}

//
// the next turn's state
//

void ingest_commit_bytes(ingest_request & r) {
    ingest_conv & c = *r.conv;
    // chunks and message ends of the matched prefix stay, the scanned messages are appended
    c.chunks.resize(r.match_chunk);
    c.msg_end.resize(r.match_msgs);
    uint64_t prev = c.chunks.empty() ? 0 : c.chunks.back().end;
    for (const auto & m : r.msgs) {
        while (prev < m.end) {
            const uint64_t e = std::min<uint64_t>(m.end, prev + CHUNK);
            ingest_chunk ch;
            ch.end = (uint32_t) e;
            const std::string_view v = r.view(prev, e);
            ingest_hash(v.data(), v.size(), ch.h0, ch.h1);
            c.chunks.push_back(ch);
            prev = e;
        }
        c.msg_end.push_back((uint32_t) m.end);
    }
}

// [ingest-cap] rough heap bytes of a parsed JSON tree: the wrapper node, the container slots and the string
// bytes. The stubs and pre_fields of a conversation are walked with it once per commit, over what changed
size_t ingest_json_est(const common_json & v) {
    if (v.is_string()) {
        return 32 + v.size();
    }
    if (v.is_object()) {
        size_t n = 48;
        for (const auto & it : v.items()) {
            n += 32 + it.key().size() + ingest_json_est(it.value());
        }
        return n;
    }
    if (v.is_array()) {
        size_t n = 32;
        for (const auto & e : v) {
            n += ingest_json_est(e);
        }
        return n;
    }
    return 24;
}

size_t ingest_conv_retained(const ingest_conv & c) {
    return c.key.capacity()
         + c.chunks.capacity()  * sizeof(ingest_chunk)
         + c.msg_end.capacity() * sizeof(uint32_t)
         + c.stubs.capacity()   * sizeof(common_json) + c.est_stubs
         + c.has_media.capacity()
         + c.parts.capacity()   * sizeof(ingest_part)
         + c.tmpl_text.capacity()
         + c.tokens.capacity()  * sizeof(llama_token)
         + c.est_pre;
}

void ingest_conv_free_state(ingest_conv & c) {
    // keep nothing: swapped, so the buffers are freed and not held at their high-water mark
    std::vector<ingest_chunk>().swap(c.chunks);
    std::vector<uint32_t>().swap(c.msg_end);
    std::vector<common_json>().swap(c.stubs);
    std::vector<uint8_t>().swap(c.has_media);
    std::vector<ingest_part>().swap(c.parts);
    std::string().swap(c.tmpl_text);
    llama_tokens().swap(c.tokens);
    c.pre_fields = common_json::object();
    c.est_stubs = 0;
    c.est_pre   = 0;
    c.est       = 0;
    c.valid     = false;
    c.verified  = false;
}

size_t ingest_conv_bytes() {
    auto & g = G();
    std::lock_guard<std::mutex> lk(g.conv_mtx);
    size_t n = 0;
    for (auto & c : g.convs) {
        n += c->est.load(std::memory_order_relaxed);
    }
    return n;
}

bool ingest_conv_stats_on() {
    static const bool on = [] {
        const char * e = getenv("LLAMA_SERVER_INGEST_CONV_STATS");
        return e != nullptr && atoi(e) > 0;
    }();
    return on;
}

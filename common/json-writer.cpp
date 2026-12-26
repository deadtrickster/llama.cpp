#include "json-writer.h"

#include "ggml.h"
#include "json.h"

#define JSON_ASSERT GGML_ASSERT
#include <nlohmann/json.hpp>

#include <array>
#include <charconv>
#include <cmath>

// the UTF-8 decoder of nlohmann's serializer (Bjoern Hoehrmann's DFA), so invalid input is replaced at the same bytes
static const std::array<uint8_t, 400> k_utf8d = {{
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // 00..1F
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // 20..3F
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // 40..5F
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // 60..7F
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, // 80..9F
    7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, // A0..BF
    8, 8, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, // C0..DF
    0xA, 0x3, 0x3, 0x3, 0x3, 0x3, 0x3, 0x3, 0x3, 0x3, 0x3, 0x3, 0x3, 0x4, 0x3, 0x3, // E0..EF
    0xB, 0x6, 0x6, 0x6, 0x5, 0x8, 0x8, 0x8, 0x8, 0x8, 0x8, 0x8, 0x8, 0x8, 0x8, 0x8, // F0..FF
    0x0, 0x1, 0x2, 0x3, 0x5, 0x8, 0x7, 0x1, 0x1, 0x1, 0x4, 0x6, 0x1, 0x1, 0x1, 0x1, // s0..s0
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1, // s1..s2
    1, 2, 1, 1, 1, 1, 1, 2, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1, // s3..s4
    1, 2, 1, 1, 1, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 3, 1, 3, 1, 1, 1, 1, 1, 1, // s5..s6
    1, 3, 1, 1, 1, 1, 1, 3, 1, 3, 1, 1, 1, 1, 1, 1, 1, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1  // s7..s8
}};

static constexpr uint8_t UTF8_ACCEPT = 0;
static constexpr uint8_t UTF8_REJECT = 1;

static uint8_t utf8_decode(uint8_t & state, uint32_t & codep, uint8_t byte) {
    const uint8_t type = k_utf8d[byte];
    codep = state != UTF8_ACCEPT ? (byte & 0x3fu) | (codep << 6u) : (0xFFu >> type) & byte;
    state = k_utf8d[256u + state * 16u + type];
    return state;
}

static void throw_utf8_error(const char * what, size_t index, bool has_index, uint8_t byte) {
    static const char hex[] = "0123456789ABCDEF";
    std::string msg = "[json.exception.type_error.316] ";
    msg += what;
    if (has_index) {
        msg += std::to_string(index);
        msg += ": 0x";
    }
    msg += hex[byte >> 4];
    msg += hex[byte & 15];
    throw common_json_error(msg);
}

// nlohmann's dump_escaped(s, ensure_ascii = false) with error_handler_t::replace, or with error_handler_t::strict for
// str_strict(). Its output buffer is only flushed at an accepted code point, so rewinding to the last accept within
// the output string is the same rewind
static void escape(std::string & out, std::string_view s, bool strict) {
    uint32_t codepoint = 0;
    uint8_t  state     = UTF8_ACCEPT;
    size_t   last_accept    = out.size();
    size_t   undumped_chars = 0;

    for (size_t i = 0; i < s.size(); ++i) {
        const auto byte = (uint8_t) s[i];

        switch (utf8_decode(state, codepoint, byte)) {
            case UTF8_ACCEPT:
                {
                    switch (codepoint) {
                        case 0x08: out += "\\b";  break;
                        case 0x09: out += "\\t";  break;
                        case 0x0A: out += "\\n";  break;
                        case 0x0C: out += "\\f";  break;
                        case 0x0D: out += "\\r";  break;
                        case 0x22: out += "\\\""; break;
                        case 0x5C: out += "\\\\"; break;
                        default:
                            if (codepoint <= 0x1F) {
                                static const char hex[] = "0123456789abcdef";
                                const char esc[6] = { '\\', 'u', '0', '0', hex[codepoint >> 4], hex[codepoint & 0xF] };
                                out.append(esc, 6);
                            } else {
                                out += s[i];
                            }
                            break;
                    }
                    last_accept    = out.size();
                    undumped_chars = 0;
                    break;
                }
            case UTF8_REJECT:
                {
                    if (strict) {
                        throw_utf8_error("invalid UTF-8 byte at index ", i, true, byte);
                    }
                    // the byte may be fine on its own, only not after the bytes before it: read it again
                    if (undumped_chars > 0) {
                        --i;
                    }
                    out.resize(last_accept);
                    out += "\xEF\xBF\xBD";
                    last_accept    = out.size();
                    undumped_chars = 0;
                    state          = UTF8_ACCEPT;
                    break;
                }
            default:
                {
                    // an incomplete multi-byte code point, copied as is
                    out += s[i];
                    ++undumped_chars;
                    break;
                }
        }
    }

    if (state != UTF8_ACCEPT) {
        // the string ended inside a code point
        if (strict) {
            throw_utf8_error("incomplete UTF-8 string; last byte: 0x", 0, false, (uint8_t) s.back());
        }
        out.resize(last_accept);
        out += "\xEF\xBF\xBD";
    }
}

common_json_writer & common_json_writer::str(std::string_view s) {
    out += '"';
    escape(out, s, false);
    out += '"';
    return *this;
}

common_json_writer & common_json_writer::str_strict(std::string_view s, bool quotes) {
    // nothing of a string that throws is left in the buffer
    const size_t n0 = out.size();
    try {
        if (quotes) {
            out += '"';
        }
        escape(out, s, true);
        if (quotes) {
            out += '"';
        }
    } catch (...) {
        out.resize(n0);
        throw;
    }
    return *this;
}

common_json_writer & common_json_writer::i64(int64_t v) {
    char buf[24];
    const auto res = std::to_chars(buf, buf + sizeof(buf), v);
    out.append(buf, res.ptr);
    return *this;
}

common_json_writer & common_json_writer::u64(uint64_t v) {
    char buf[24];
    const auto res = std::to_chars(buf, buf + sizeof(buf), v);
    out.append(buf, res.ptr);
    return *this;
}

common_json_writer & common_json_writer::f64(double v) {
    if (!std::isfinite(v)) {
        return null();
    }
    std::array<char, 64> buf;
    char * end = nlohmann::detail::to_chars(buf.data(), buf.data() + buf.size(), v);
    out.append(buf.data(), end);
    return *this;
}

#pragma once

#include <cstdint>
#include <string>
#include <string_view>

// appends JSON text straight to a caller's buffer, byte for byte what common_json::dump_safe() gives for the same
// value: strings escaped the same way with bad UTF-8 replaced by U+FFFD, numbers formatted the same way. Nothing is
// allocated beyond the buffer's own growth, so a buffer reused per stream stops allocating once it is warm
struct common_json_writer {
    std::string & out;

    explicit common_json_writer(std::string & out) : out(out) {}

    common_json_writer & raw(std::string_view s) { out.append(s.data(), s.size()); return *this; }
    common_json_writer & str(std::string_view s);

    // what common_json::dump() gives instead: bad UTF-8 throws common_json_error with the same message.
    // with quotes = false only the escaped body is written
    common_json_writer & str_strict(std::string_view s, bool quotes = true);
    common_json_writer & i64(int64_t v);
    common_json_writer & u64(uint64_t v);
    common_json_writer & f64(double v);
    common_json_writer & null() { return raw("null"); }

    // "key": - keys are written as given, they must not need escaping
    common_json_writer & key(std::string_view k) { out += '"'; out.append(k.data(), k.size()); out += "\":"; return *this; }
};

#pragma once

// [think-guard] LLAMA_SERVER_THINK_GUARD=1: with thinking on, after 3 or more trailing assistant tool-call turns with
// empty reasoning, the first generated token may not close the think block. Empty-think turns in context induce
// more of them and the agent loops without reasoning. N > 1 sets the streak. Idea from Ciru CROWN a03f6caff59b.

#include "json.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace server_think_guard {

// 0 when off, else the streak that arms the guard
inline int32_t env_streak() {
    static const int32_t v = [] {
        const char * e = std::getenv("LLAMA_SERVER_THINK_GUARD");
        const int32_t n = e != nullptr ? std::atoi(e) : 0;
        return n <= 0 ? 0 : (n == 1 ? 3 : n);
    }();
    return v;
}

inline std::string text_of(const common_json & v) {
    if (v.is_string()) {
        return v.get<std::string>();
    }
    std::string out;
    if (v.is_array()) {
        for (const auto & part : v) {
            if (part.is_object() && part.contains("text") && part.at("text").is_string()) {
                out += part.at("text").get<std::string>();
            }
        }
    }
    return out;
}

inline std::string trim(const std::string & s) {
    size_t b = 0;
    size_t e = s.size();
    while (b < e && std::isspace((unsigned char) s[b])) {
        b++;
    }
    while (e > b && std::isspace((unsigned char) s[e - 1])) {
        e--;
    }
    return s.substr(b, e - b);
}

inline bool has_text(const common_json & msg, const char * key) {
    return msg.contains(key) && !trim(text_of(msg.at(key))).empty();
}

// 0 skip, 1 empty-think tool-call turn, 2 ends the streak
inline int classify(const common_json & msg) {
    if (!msg.is_object() || !msg.contains("role") || !msg.at("role").is_string()) {
        return 2;
    }
    const std::string role = msg.at("role").get<std::string>();
    if (role == "tool" || role == "system" || role == "developer") {
        return 0;
    }
    if (role == "user") {
        // a tool result the client sends as a user turn is not a query
        const std::string t = trim(msg.contains("content") ? text_of(msg.at("content")) : std::string());
        const std::string open  = "<tool_response>";
        const std::string close = "</tool_response>";
        const bool wrapped = t.size() >= open.size() + close.size() && t.compare(0, open.size(), open) == 0 &&
                             t.compare(t.size() - close.size(), close.size(), close) == 0;
        return wrapped ? 0 : 2;
    }
    if (role != "assistant") {
        return 2;
    }
    const bool tool_calls = msg.contains("tool_calls") && msg.at("tool_calls").is_array() && !msg.at("tool_calls").empty();
    if (!tool_calls || has_text(msg, "reasoning_content") || has_text(msg, "reasoning")) {
        return 2;
    }
    return 1;
}

// consecutive empty-think tool-call turns at the end of messages, back to the last real query or reasoned turn
inline int32_t trailing_streak(const common_json & messages) {
    if (!messages.is_array()) {
        return 0;
    }
    int32_t streak = 0;
    for (size_t i = messages.size(); i-- > 0;) {
        const int c = classify(messages.at(i));
        if (c == 2) {
            break;
        }
        streak += c;
    }
    return streak;
}

// whether the rendered prompt leaves the model inside an open think block
inline bool prompt_opens_think(const std::string & prompt, const std::string & start_tag) {
    if (start_tag.empty()) {
        return false;
    }
    size_t e = prompt.size();
    while (e > 0 && std::isspace((unsigned char) prompt[e - 1])) {
        e--;
    }
    return e >= start_tag.size() && prompt.compare(e - start_tag.size(), start_tag.size(), start_tag) == 0;
}

} // namespace server_think_guard

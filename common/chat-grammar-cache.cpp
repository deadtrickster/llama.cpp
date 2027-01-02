#include "chat-grammar-cache.h"

#include "chat-auto-parser.h"

#include <cstdlib>
#include <deque>
#include <mutex>
#include <unordered_map>

namespace common_chat_grammar_cache {

namespace {

size_t cache_cap() {
    static const size_t cap = [] {
        const char * e = std::getenv("LLAMA_CHAT_GRAMMAR_CACHE");
        const long n = e != nullptr ? std::atol(e) : 8;
        return (size_t) (n > 0 ? n : 0);
    }();
    return cap;
}

struct cache {
    std::mutex mutex;
    std::unordered_map<key, std::shared_ptr<const entry>, key_hash> entries;
    std::deque<key> order;  // oldest first
};

cache & get_cache() {
    static cache c;
    return c;
}

}  // namespace

void key::bytes(const void * p, size_t n) {
    const auto * d = static_cast<const unsigned char *>(p);
    for (size_t i = 0; i < n; i++) {
        a = (a ^ d[i]) * 0x100000001b3ull;
        b = (b ^ d[i]) * 0x9e3779b185ebca87ull;
    }
}

void key::str(const std::string & s) {
    num((int64_t) s.size());
    bytes(s.data(), s.size());
}

void key::num(int64_t v) {
    bytes(&v, sizeof(v));
}

void key::flag(bool v) {
    const unsigned char c = v ? 1 : 0;
    bytes(&c, 1);
}

key key_for(const common_chat_template & tmpl, const autoparser::generation_params & inputs,
            const std::string & generation_prompt) {
    key k;
    k.str(tmpl.source());
    k.str(generation_prompt);
    k.str(inputs.tools.is_object() || inputs.tools.is_array() ? inputs.tools.dump() : std::string());
    k.num((int64_t) inputs.tool_choice.mode);
    for (const auto & name : inputs.tool_choice.allowed) {
        k.str(name);
    }
    k.str(inputs.json_schema.is_object() ? inputs.json_schema.dump() : std::string());
    k.num((int64_t) inputs.reasoning_format);
    k.flag(inputs.parallel_tool_calls);
    k.flag(inputs.tool_grammar_lazy);
    // the builder resolves special pieces to token ids of this vocab
    for (const auto & [piece, token] : inputs.specials.ids) {
        k.str(piece);
        k.num(token);
    }
    return k;
}

std::shared_ptr<const entry> find(const key & k) {
    if (cache_cap() == 0) {
        return nullptr;
    }
    auto & c = get_cache();
    std::lock_guard<std::mutex> lock(c.mutex);
    auto it = c.entries.find(k);
    return it != c.entries.end() ? it->second : nullptr;
}

void store(const key & k, std::shared_ptr<const entry> e) {
    const size_t cap = cache_cap();
    if (cap == 0) {
        return;
    }
    auto & c = get_cache();
    std::lock_guard<std::mutex> lock(c.mutex);
    if (!c.entries.emplace(k, std::move(e)).second) {
        return;
    }
    c.order.push_back(k);
    while (c.entries.size() > cap) {
        c.entries.erase(c.order.front());
        c.order.pop_front();
    }
}

}  // namespace common_chat_grammar_cache

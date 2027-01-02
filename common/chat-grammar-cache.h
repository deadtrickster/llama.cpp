#pragma once

#include "chat.h"
#include "peg-parser.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

// A kept parser and its grammar: a delta turn re-applies the template with the same tools and schema, and
// rebuilding the parser tree and its GBNF for every turn is most of the turn's allocations. The key hashes
// everything the build reads; the cache is bounded (LLAMA_CHAT_GRAMMAR_CACHE, default 8, 0 = off).
struct common_chat_template;

namespace autoparser {
struct generation_params;
}

namespace common_chat_grammar_cache {

struct entry {
    common_peg_arena                   parser;
    std::string                        grammar;
    bool                               grammar_lazy = false;
    std::vector<common_grammar_trigger> triggers;
};

struct key {
    uint64_t a = 0xcbf29ce484222325ull;
    uint64_t b = 0x9e3779b97f4a7c15ull;

    void bytes(const void * p, size_t n);
    void str(const std::string & s);
    void num(int64_t v);
    void flag(bool v);

    bool operator==(const key & other) const { return a == other.a && b == other.b; }
};

struct key_hash {
    size_t operator()(const key & k) const { return (size_t) (k.a ^ (k.b * 0x9e3779b97f4a7c15ull)); }
};

// the template and the generation inputs that decide the parser and its grammar; generation_prompt is the
// one the parser was built with (empty when the dialect builds its own)
key key_for(const common_chat_template & tmpl, const autoparser::generation_params & inputs,
            const std::string & generation_prompt = "");

// the cached entry for this key, or nullptr
std::shared_ptr<const entry> find(const key & k);

// keeps the entry when the cache is on; the oldest entry is dropped past the bound
void store(const key & k, std::shared_ptr<const entry> e);

template <typename F>
std::shared_ptr<const entry> get(const key & k, F && make) {
    if (auto e = find(k)) {
        return e;
    }
    auto e = std::make_shared<entry>(make());
    store(k, e);
    return e;
}

}  // namespace common_chat_grammar_cache

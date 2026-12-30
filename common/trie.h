#pragma once

#include "unicode.h"

#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <vector>

// no token starts anywhere: the token map of an input parsed without token ids
struct common_no_token_map {
    int32_t at(size_t) const { return -1; }
    size_t  size() const { return 0; }
    size_t  next_start_after(size_t) const { return 0; }
};

// Trie for matching multiple literals.
// This is used in common_peg_until_parser and to build a GBNF exclusion grammar
struct common_trie {
    // A symbol is either a UTF-8 codepoint or a token
    struct symbol {
        enum kind_type : uint8_t { CODEPOINT, TOKEN };

        kind_type kind  = CODEPOINT;
        uint32_t  value = 0;

        static symbol codepoint(uint32_t cpt) { return { CODEPOINT, cpt }; }
        static symbol token(int32_t id) { return { TOKEN, (uint32_t) id }; }

        bool is_token() const { return kind == TOKEN; }

        bool operator<(const symbol & other) const {
            return kind != other.kind ? kind < other.kind : value < other.value;
        }
        bool operator==(const symbol & other) const {
            return kind == other.kind && value == other.value;
        }
    };

    struct step {
        enum utf8_parse_result::status status;
        common_trie::symbol            symbol;
        size_t                         bytes_consumed;
    };

    struct node {
        std::map<symbol, size_t> children;
        int32_t pattern = -1;                 // index of the pattern ending at this node, -1 if none
    };

    std::vector<node> nodes;

    // every token id used by a pattern, the input is split so these match as single symbols
    std::set<int32_t> tokens;

    common_trie() {
        create_node(); // root node
    }

    common_trie(const std::vector<std::string> & words) : common_trie() {
        for (const auto & w : words) {
            insert(w);
        }
    }

    enum match_result { NO_MATCH, PARTIAL_MATCH, COMPLETE_MATCH };

    // Read the symbol at pos. It is a token if a pattern uses the token at pos, else a UTF-8 codepoint.
    // token_map answers the token that starts at a byte position, LLAMA_TOKEN_NULL where none does:
    //   at(pos), size(), next_start_after(pos)
    template <typename TokenMap>
    step next(std::string_view sv, const TokenMap & token_map, size_t pos) const {
        if (!tokens.empty() && pos < token_map.size()) {
            const int32_t id = token_map.at(pos);
            if (id >= 0 && tokens.find(id) != tokens.end()) {
                return { utf8_parse_result::SUCCESS, symbol::token(id), token_map.next_start_after(pos) - pos };
            }
        }

        auto result = common_parse_utf8_codepoint(sv, pos);
        return { result.status, symbol::codepoint(result.codepoint), result.bytes_consumed };
    }

    // Check if a delimiter starts at the given position
    match_result check_at(std::string_view sv, size_t start_pos) const;
    template <typename TokenMap>
    match_result check_at(std::string_view sv, const TokenMap & token_map, size_t start_pos) const {
        size_t current = 0; // Start at root
        size_t pos = start_pos;

        while (pos < sv.size()) {
            auto step = next(sv, token_map, pos);
            if (step.status != utf8_parse_result::SUCCESS) {
                break;
            }

            auto it = nodes[current].children.find(step.symbol);
            if (it == nodes[current].children.end()) {
                // Can't continue matching
                return match_result{match_result::NO_MATCH};
            }

            current = it->second;
            pos += step.bytes_consumed;

            // Check if we've matched a complete word
            if (nodes[current].pattern >= 0) {
                return match_result{match_result::COMPLETE_MATCH};
            }
        }

        // Reached end of input while still in the trie (not at root)
        if (current != 0) {
            // We're in the middle of a potential match
            return match_result{match_result::PARTIAL_MATCH};
        }

        // Reached end at root (no match)
        return match_result{match_result::NO_MATCH};
    }

    // Insert a word as a sequence of Unicode codepoints, returns its pattern index
    int32_t insert(const std::string & word);

    // Insert a symbol sequence, returns its pattern index (insertion order, duplicates keep the first index)
    int32_t insert(const std::vector<symbol> & symbols);

    // Child of node on a symbol, created if missing
    size_t extend(size_t node, symbol ch);

    // Mark node as the end of a pattern with a value from the caller. Returns the value already there, or value if the node had none.
    // A trie must take its values from mark or from insert, not both.
    int32_t mark(size_t node, int32_t value);

  private:
    int32_t n_patterns = 0;

    size_t create_node() {
        size_t index = nodes.size();
        nodes.emplace_back();
        return index;
    }
};

// Aho-Corasick automaton
struct common_aho_corasick {
    common_trie                   t;
    std::vector<size_t>           fail;     // failure links
    std::vector<size_t>           order;    // states in BFS order
    std::vector<int32_t>          match;    // longest pattern ending at each state (directly or via a suffix link), -1 if none
    std::set<common_trie::symbol> alphabet; // every symbol with a transition

    common_aho_corasick(common_trie trie);

    common_aho_corasick(const std::vector<std::string> & strings)
        : common_aho_corasick(common_trie(strings)) {}

    size_t num_states()          const { return t.nodes.size(); }
    bool   is_terminal(size_t s) const { return match[s] >= 0; }

    // index of the longest pattern ending at this state, -1 if none
    int32_t match_pattern(size_t s) const { return match[s]; }

    // follow failure links until a transition on `ch` exists.
    size_t next(size_t state, common_trie::symbol ch) const;
};

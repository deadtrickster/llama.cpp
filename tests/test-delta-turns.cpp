// [delta] delta turns against the full path: the prompt a delta request builds from the previous response's record must
// be the full render's prompt, token for token. Runs a template over generated multi-turn conversations with a real
// tokenizer (a vocab-only gguf), and times both paths at a given depth.
//
//   test-delta-turns <vocab.gguf> <template.jinja> [--body letibot-body.json] [--turns N] [--seed S]
//                    [--time 50000,120000,250000] [--kwargs '{"k":v}'] [--no-tools] [--no-reasoning]

#include "server-common.h"
#include "server-delta.h"

#include "chat.h"
#include "common.h"
#include "llama.h"

#include <chrono>
#include <cstdio>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>


static std::string read_file(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct gen_ctx {
    std::mt19937 rng;
    json tools = json::array();
    bool reasoning = true;
    int  n_call = 0;

    explicit gen_ctx(uint32_t seed) : rng(seed) {}

    int pick(int n) { return (int) (rng() % (uint32_t) n); }

    std::string words(int n) {
        static const char * w[] = { "the", "server", "keeps", "a", "record", "of", "each", "response", "tokens", "seam",
            "window", "\n", "fn", "main()", "{", "}", "//", "if", "x", "==", "0", "return", "\"quoted\"", "<tag>", "</tag>",
            "\t", "é", "日本", "  ", "<|im_start|>", "<think>", "</think>", "<tool_call>", "\\n", "`code`", "1.5e3", "-",
            "<｜User｜>", "\r\n", "end." };
        std::string s;
        for (int i = 0; i < n; i++) {
            if (i) {
                s += ' ';
            }
            s += w[pick((int) (sizeof(w) / sizeof(w[0])))];
        }
        return s;
    }

    json tool_call() {
        std::string name = "read_file";
        if (!tools.empty()) {
            name = tools[pick((int) tools.size())]["function"]["name"].get<std::string>();
        }
        json args = { { "path", "src/" + words(2) + ".cpp" } };
        if (pick(2)) {
            args["limit"] = pick(500);
        }
        if (pick(3) == 0) {
            args["pattern"] = words(3);
        }
        return {
            { "id", "call_" + std::to_string(++n_call) },
            { "type", "function" },
            { "function", { { "name", name }, { "arguments", args.dump() } } },
        };
    }

    json assistant(bool final) {
        json m = { { "role", "assistant" } };
        m["content"] = final || pick(3) == 0 ? words(5 + pick(60)) : "";
        if (reasoning) {
            m["reasoning_content"] = words(10 + pick(120));
        }
        if (!final) {
            json calls = json::array();
            const int n = 1 + (pick(4) == 0 ? pick(3) : 0);
            for (int i = 0; i < n; i++) {
                calls.push_back(tool_call());
            }
            m["tool_calls"] = calls;
        }
        return m;
    }

    json user(int n_words) {
        json m = { { "role", "user" } };
        if (pick(4) == 0) {
            m["content"] = json::array({ { { "type", "text" }, { "text", words(n_words) } },
                                          { { "type", "text" }, { "text", words(3) } } });
        } else {
            m["content"] = words(n_words);
        }
        return m;
    }

    // the tool results of an assistant message, in a shuffled order sometimes (DeepSeek V4 sorts them back)
    std::vector<json> results(const json & a, int n_words) {
        std::vector<json> out;
        for (const auto & c : a["tool_calls"]) {
            out.push_back({ { "role", "tool" }, { "tool_call_id", c["id"] }, { "content", words(n_words) } });
        }
        if (out.size() > 1 && pick(2)) {
            std::swap(out[0], out[1]);
        }
        return out;
    }
};

struct path_ctx {
    const llama_vocab *  vocab;
    server_chat_params & opt;
    bool                 single; // --chat-input-special, the server default
};

static llama_tokens full_tokens(path_ctx & pc, json body, common_chat_session & s) {
    std::vector<raw_buffer> files;
    oaicompat_chat_params_parse(pc.vocab, body, pc.opt, files, s);
    return tokenize_chat_parts(pc.vocab, server_delta_chat_prompt(s, pc.single));
}

struct step_result {
    bool         delta  = false;
    std::string  refuse;
    llama_tokens tokens;
};

// one request: the delta path when there is a record, else the full path; returns the record for the response
static step_result delta_step(path_ctx & pc, const json & base, const json & tail, server_delta_record_ptr & rec,
                              const json & history) {
    step_result r;
    if (rec) {
        json body = base;
        json msgs = rec->window;
        for (const auto & m : tail) {
            msgs.push_back(m);
        }
        body["messages"] = msgs;
        std::vector<raw_buffer> files;
        common_chat_session s;
        oaicompat_chat_params_parse(pc.vocab, body, pc.opt, files, s, false, /* message_spans */ false);
        if (server_delta_params_key(s.templates_inputs()) != rec->params_key) {
            r.refuse = "params_changed";
        } else {
            auto c = server_delta_compose_prompt(pc.vocab, *rec, s, tail);
            if (c.refuse.empty()) {
                r.delta  = true;
                // [token-share] the composed prompt is one immutable list, shared with the record
                r.tokens = c.tokens ? *c.tokens : llama_tokens();
                rec      = c.next;
                if (!rec) {
                    r.refuse = "no_record";
                }
                return r;
            }
            r.refuse = c.refuse + ": " + c.detail;
        }
    }
    // the client resends the whole conversation
    json body = base;
    body["messages"] = history;
    common_chat_session s;
    std::vector<size_t> ntok;
    std::vector<raw_buffer> files;
    json msgs = history;
    oaicompat_chat_params_parse(pc.vocab, body, pc.opt, files, s);
    const common_chat_prompt prompt = server_delta_chat_prompt(s, pc.single);
    r.tokens = tokenize_chat_parts(pc.vocab, prompt, &ntok);
    std::string why;
    rec = server_delta_record_full(pc.vocab, s, prompt, pc.single, msgs,
            std::make_shared<const llama_tokens>(r.tokens), ntok, why);
    if (!rec && r.refuse.empty()) {
        r.refuse = "no_record: " + why;
    }
    return r;
}

// [delta] the params key reads JSON by value: key order and 1.0 vs 1 do not change it, a changed value does
static void test_params_key_is_canonical() {
    common_chat_templates_inputs a, b, c;
    a.tools.push_back({ "read_file", "read a file",
        R"({"type":"object","properties":{"path":{"type":"string","maxLength":10}},"required":["path"]})" });
    b.tools.push_back({ "read_file", "read a file",
        R"({"required":["path"],"properties":{"path":{"maxLength":10.0,"type":"string"}},"type":"object"})" });
    c.tools.push_back({ "read_file", "read a file",
        R"({"type":"object","properties":{"path":{"type":"string","maxLength":11}},"required":["path"]})" });
    a.chat_template_kwargs["opts"] = R"({"x":1,"y":[2,{"b":1,"a":2}]})";
    b.chat_template_kwargs["opts"] = R"({"y":[2,{"a":2,"b":1}],"x":1.0})";
    c.chat_template_kwargs["opts"] = a.chat_template_kwargs["opts"];
    GGML_ASSERT(server_delta_params_key(a) == server_delta_params_key(b));
    GGML_ASSERT(server_delta_params_key(a) != server_delta_params_key(c));
    // the legacy key is the bytes as sent, which records written before carry
    GGML_ASSERT(server_delta_params_key(a, true) != server_delta_params_key(b, true));
    fprintf(stderr, "params key: canonical ok\n");
}

int main(int argc, char ** argv) {
    test_params_key_is_canonical();
    if (argc < 3) {
        fprintf(stderr, "usage: %s <vocab.gguf> <template.jinja> [--body f] [--turns N] [--seed S] [--time a,b,c] "
                "[--kwargs json] [--no-tools] [--no-reasoning]\n", argv[0]);
        return 2;
    }
    const std::string vocab_path = argv[1];
    const std::string tmpl_path  = argv[2];
    std::string body_path;
    std::string kwargs_s;
    std::vector<int> time_depths;
    int  turns = 60;
    uint32_t seed = 1;
    bool use_tools = true;
    bool single    = true;
    bool shadow    = false; // prefill-only extensions: user summaries, no generation prompt
    bool reasoning = true;
    for (int i = 3; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--body" && i + 1 < argc) {
            body_path = argv[++i];
        } else if (a == "--turns" && i + 1 < argc) {
            turns = atoi(argv[++i]);
        } else if (a == "--seed" && i + 1 < argc) {
            seed = (uint32_t) atoi(argv[++i]);
        } else if (a == "--kwargs" && i + 1 < argc) {
            kwargs_s = argv[++i];
        } else if (a == "--no-tools") {
            use_tools = false;
        } else if (a == "--shadow") {
            shadow = true;
        } else if (a == "--parts") {
            single = false;
        } else if (a == "--no-reasoning") {
            reasoning = false;
        } else if (a == "--time" && i + 1 < argc) {
            std::stringstream ss(argv[++i]);
            std::string t;
            while (std::getline(ss, t, ',')) {
                time_depths.push_back(atoi(t.c_str()));
            }
        }
    }

    llama_backend_init();
    auto mparams = llama_model_default_params();
    mparams.vocab_only = true;
    llama_model * model = llama_model_load_from_file(vocab_path.c_str(), mparams);
    if (!model) {
        fprintf(stderr, "cannot load %s\n", vocab_path.c_str());
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    server_chat_params opt {};
    opt.use_jinja        = true;
    opt.prefill_assistant = true;
    opt.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
    const std::string tmpl_src = read_file(tmpl_path);
    if (tmpl_src.empty()) {
        fprintf(stderr, "cannot read %s\n", tmpl_path.c_str());
        return 2;
    }
    opt.tmpls            = common_chat_templates_init(model, tmpl_src);
    opt.enable_thinking  = true;
    path_ctx pc { vocab, opt, single };

    gen_ctx g(seed);
    g.reasoning = reasoning;

    json base = { { "model", "m" } };
    json system = { { "role", "system" }, { "content", "You are a careful assistant." } };
    json first_user = { { "role", "user" }, { "content", "Look at the tree and fix the bug." } };
    if (!body_path.empty()) {
        json w = json::parse(read_file(body_path));
        json b = w.contains("body") ? (w["body"].is_string() ? json::parse(w["body"].get<std::string>()) : w["body"]) : w;
        if (b.contains("tools")) {
            g.tools = b["tools"];
        }
        for (const auto & m : b["messages"]) {
            if (m["role"] == "system") {
                system = m;
            } else if (m["role"] == "user") {
                first_user = m;
            }
        }
    }
    if (use_tools) {
        if (g.tools.empty()) {
            g.tools = json::array({ { { "type", "function" }, { "function", { { "name", "read_file" },
                { "description", "read a file" }, { "parameters", { { "type", "object" }, { "properties",
                { { "path", { { "type", "string" } } }, { "limit", { { "type", "integer" } } } } } } } } } } });
        }
        base["tools"] = g.tools;
    } else {
        g.tools = json::array();
    }
    if (!kwargs_s.empty()) {
        base["chat_template_kwargs"] = json::parse(kwargs_s);
    }
    if (shadow) {
        base["add_generation_prompt"] = false;
    }

    // identity: every request of a growing conversation, delta against full
    int n_delta = 0, n_refused = 0, n_bad = 0;
    std::map<std::string, int> reasons;
    {
        json history = json::array({ system, first_user });
        server_delta_record_ptr rec;
        size_t sent = 0;
        for (int t = 0; t < turns; t++) {
            json tail = json::array();
            for (size_t i = sent; i < history.size(); i++) {
                tail.push_back(history[i]);
            }
            json fb = base;
            fb["messages"] = history;
            common_chat_session fs;
            llama_tokens want;
            try {
                want = full_tokens(pc, fb, fs);
            } catch (const std::exception & e) {
                printf("identity %s: the full path fails at turn %d: %s\n", tmpl_path.c_str(), t,
                       std::string(e.what()).substr(0, 300).c_str());
                return 3;
            }

            const bool had = rec != nullptr;
            step_result r = delta_step(pc, base, tail, rec, history);
            if (r.delta) {
                n_delta++;
                if (r.tokens != want) {
                    size_t i = 0;
                    while (i < want.size() && i < r.tokens.size() && want[i] == r.tokens[i]) {
                        i++;
                    }
                    fprintf(stderr, "MISMATCH turn %d: delta %zu tokens, full %zu, first difference at %zu\n", t,
                            r.tokens.size(), want.size(), i);
                    auto piece = [&](const llama_tokens & v, size_t from) {
                        std::string s;
                        for (size_t k = from; k < std::min(v.size(), from + 12); k++) {
                            s += common_token_to_piece(vocab, v[k], true) + "|";
                        }
                        return s;
                    };
                    const size_t from = i > 4 ? i - 4 : 0;
                    fprintf(stderr, "  full : %s\n  delta: %s\n", piece(want, from).c_str(), piece(r.tokens, from).c_str());
                    n_bad++;
                    rec.reset();
                }
            } else if (had) {
                n_refused++;
                reasons[r.refuse.substr(0, r.refuse.find(':'))]++;
                if (getenv("DELTA_TEST_VERBOSE")) {
                    fprintf(stderr, "turn %d refused: %s\n", t, r.refuse.c_str());
                }
            }
            if (!r.delta && r.tokens != want) {
                fprintf(stderr, "full path differs from itself at turn %d\n", t);
                n_bad++;
            }
            sent = history.size();

            if (shadow) {
                // the next compacted chunk: a summary, sometimes with an assistant acknowledgement
                history.push_back(g.user(20 + g.pick(200)));
                if (g.pick(3) == 0) {
                    history.push_back({ { "role", "assistant" }, { "content", "Noted." } });
                    history.push_back(g.user(10));
                }
                continue;
            }
            // the reply, then the next tail: tool results, or a new user turn
            const bool final = g.tools.empty() || g.pick(4) == 0;
            json a = g.assistant(final);
            history.push_back(a);
            if (final) {
                history.push_back(g.user(5 + g.pick(40)));
            } else {
                for (auto & m : g.results(a, 20 + g.pick(200))) {
                    history.push_back(m);
                }
            }
        }
    }
    printf("identity %s%s: %d turns, %d delta (token-identical %d), %d refused", tmpl_path.c_str(), single ? "" : " (parts)", turns, n_delta,
           n_delta - n_bad, n_refused);
    for (const auto & [k, v] : reasons) {
        printf(" [%s %d]", k.c_str(), v);
    }
    printf(", %d mismatches\n", n_bad);

    // host time per turn at depth: the full path (parse the body, render, tokenize, hash, record) against the delta
    // path (parse the tail, render the window, compose, hash, record)
    for (int depth : time_depths) {
        json history = json::array({ system, first_user });
        server_delta_record_ptr rec;
        // grow the conversation to the depth with tool turns
        while (true) {
            json a = g.assistant(g.tools.empty());
            history.push_back(a);
            if (g.tools.empty()) {
                history.push_back(g.user(400));
            } else {
                for (auto & m : g.results(a, 400 + g.pick(800))) {
                    history.push_back(m);
                }
            }
            json fb = base;
            fb["messages"] = history;
            common_chat_session s;
            if ((int) full_tokens(pc, fb, s).size() >= depth) {
                break;
            }
        }
        // the previous turn's record, as the server holds it
        json prev = history;
        json a = g.assistant(g.tools.empty());
        json tail = json::array({ a });
        if (g.tools.empty()) {
            tail.push_back(g.user(30));
        } else {
            for (auto & m : g.results(a, 60)) {
                tail.push_back(m);
            }
        }
        {
            step_result r0 = delta_step(pc, base, json::array(), rec, prev);
            (void) r0;
        }
        json full_hist = prev;
        for (const auto & m : tail) {
            full_hist.push_back(m);
        }
        json fbody = base;
        fbody["messages"] = full_hist;
        const std::string fbody_s = fbody.dump();
        json dbody = base;
        dbody["previous_response_id"] = "chatcmpl-x";
        dbody["conversation_hash"] = "0";
        dbody["messages"] = tail;
        const std::string dbody_s = dbody.dump();

        const int reps = 3;
        double t_full = 1e9, t_delta = 1e9;
        double d_json = 0, d_parse = 0, d_render = 0, d_tok = 0, d_rest = 0;
        double f_json = 0, f_parse = 0, f_tok = 0, f_rec = 0;
        size_t n_full = 0, n_delta_tok = 0;
        bool same = false;
        llama_tokens want;
        for (int k = 0; k < reps; k++) {
            const double t0 = now_ms();
            json b = json::parse(fbody_s);
            json msgs = b["messages"];
            std::vector<raw_buffer> files;
            common_chat_session s;
            const double t1 = now_ms();
            oaicompat_chat_params_parse(vocab, b, opt, files, s);
            const double t2 = now_ms();
            std::vector<size_t> ntok;
            const common_chat_prompt prompt = server_delta_chat_prompt(s, single);
            want = tokenize_chat_parts(vocab, prompt, &ntok);
            const double t3 = now_ms();
            std::string why;
            auto r = server_delta_record_full(vocab, s, prompt, single, msgs,
                    std::make_shared<const llama_tokens>(want), ntok, why);
            const std::string h = server_delta_body_hash(fbody_s);
            if (now_ms() - t0 < t_full) {
                f_json = t1 - t0;
                f_parse = t2 - t1;
                f_tok = t3 - t2;
                f_rec = now_ms() - t3;
            }
            t_full = std::min(t_full, now_ms() - t0);
            n_full = want.size();
            (void) r;
            (void) h;
        }
        for (int k = 0; k < reps; k++) {
            const double t0 = now_ms();
            json b = json::parse(dbody_s);
            json tl = b["messages"];
            b.erase("previous_response_id");
            b.erase("conversation_hash");
            json msgs = rec->window;
            for (const auto & m : tl) {
                msgs.push_back(m);
            }
            b["messages"] = msgs;
            std::vector<raw_buffer> files;
            common_chat_session s;
            const double t1 = now_ms();
            oaicompat_chat_params_parse(vocab, b, opt, files, s, false, /* message_spans */ false);
            const double t2 = now_ms();
            const bool pk = server_delta_params_key(s.templates_inputs()) == rec->params_key;
            auto c = server_delta_compose_prompt(vocab, *rec, s, tl);
            const std::string h = server_delta_body_hash(dbody_s);
            const double t3 = now_ms();
            if (now_ms() - t0 < t_delta) {
                d_json = t1 - t0;
                d_parse = t2 - t1;
                d_render = c.t_render_ms;
                d_tok = c.t_tokenize_ms;
                d_rest = t3 - t2 - c.t_render_ms - c.t_tokenize_ms;
            }
            t_delta = std::min(t_delta, now_ms() - t0);
            n_delta_tok = c.tokens ? c.tokens->size() : 0;
            same = pk && c.refuse.empty() && c.tokens && *c.tokens == want;
            if (!c.refuse.empty()) {
                fprintf(stderr, "timing: delta refused at depth %d: %s %s\n", depth, c.refuse.c_str(), c.detail.c_str());
            }
            (void) h;
        }
        printf("time %s depth %zu tokens (body %.1f KiB, tail %.1f KiB): full %.2f ms, delta %.2f ms (%zu tokens, %s)\n",
               tmpl_path.c_str(), n_full, fbody_s.size() / 1024.0, dbody_s.size() / 1024.0, t_full, t_delta,
               n_delta_tok, same ? "identical" : "DIFFERENT");
        printf("  full: json %.1f, parse+render %.1f, tokenize %.1f, record+hash %.1f | delta: json %.1f, parse+window render %.1f, "
               "delta renders %.1f, tokenize %.1f, record+hash %.1f (ms)\n", f_json, f_parse, f_tok, f_rec, d_json, d_parse,
               d_render, d_tok, d_rest);
        if (!same) {
            n_bad++;
        }
    }

    llama_model_free(model);
    llama_backend_free();
    return n_bad == 0 ? 0 : 1;
}

// the chat output parser on long streamed generations, for each LLAMA_CHAT_PARSER mode: the final message is the
// same in every mode, the allocation-free modes allocate nothing per token once their state is warm, and the time
// per token. Pass a token count to change the length of the generations (default 20000), "quick" for 2000.

#if defined(NDEBUG)
#    undef NDEBUG
#endif

#include "server-common.h"
#include "server-chat.h"
#include "server-task.h"

#include "chat.h"

#include <algorithm>
#include <execinfo.h>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <new>
#include <random>
#include <sstream>
#include <string>
#include <vector>

static long g_n_alloc  = 0;
static bool g_counting = false;

static bool g_trace_env = getenv("TRACE_ALLOC") != nullptr;
static bool g_trace     = false;

static void * counted_alloc(size_t n) {
    if (g_counting) {
        ++g_n_alloc;
        if (g_trace) {
            g_counting = false;
            void * bt[24];
            const int k = backtrace(bt, 24);
            fprintf(stderr, "alloc %zu\n", n);
            backtrace_symbols_fd(bt, k, 2);
            g_counting = true;
        }
    }
    void * p = std::malloc(n ? n : 1);
    if (!p) {
        throw std::bad_alloc();
    }
    return p;
}

void * operator new(size_t n) { return counted_alloc(n); }
void * operator new[](size_t n) { return counted_alloc(n); }
void * operator new(size_t n, const std::nothrow_t &) noexcept { try { return counted_alloc(n); } catch (...) { return nullptr; } }
void * operator new[](size_t n, const std::nothrow_t &) noexcept { try { return counted_alloc(n); } catch (...) { return nullptr; } }
void operator delete(void * p) noexcept { std::free(p); }
void operator delete[](void * p) noexcept { std::free(p); }
void operator delete(void * p, size_t) noexcept { std::free(p); }
void operator delete[](void * p, size_t) noexcept { std::free(p); }

static std::string read_file(const std::string & path) {
    std::ifstream f(path);
    assert(f.good());
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static const char * k_tools = R"([
  {"type": "function", "function": {"name": "edit", "description": "Replace text",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "old": {"type": "string"},
                   "new": {"type": "string"}}, "required": ["path", "old", "new"]}}}
])";

struct generation {
    const char * name;
    const char * tmpl;
    bool         thinking;
    const char * tools;
    std::string  text;
};

// about n_tokens pieces of 1-7 bytes of source code, as a model writes a file
static std::string code_lines(size_t n_bytes, bool json_escaped) {
    std::string out;
    std::mt19937 rng(7);
    int i = 0;
    while (out.size() < n_bytes) {
        char line[160];
        snprintf(line, sizeof(line), "    if (buf[%d] != \"x%d\\t\") { total += step(%d, 'q'); } // \xc3\xa9t\xc3\xa9 %u\n", i,
                 i, i, (unsigned) (rng() % 1000));
        if (json_escaped) {
            for (const char * c = line; *c; ++c) {
                switch (*c) {
                    case '"':  out += "\\\""; break;
                    case '\\': out += "\\\\"; break;
                    case '\n': out += "\\n"; break;
                    case '\t': out += "\\t"; break;
                    default:   out += *c;
                }
            }
        } else {
            out += line;
        }
        i++;
    }
    return out;
}

static std::string prose(size_t n_bytes) {
    static const char * words[] = { "the", "arena", "holds", "every", "node", "until", "the", "stream", "ends,",
                                    "and", "a", "checkpoint", "keeps", "what", "is", "final.", "So", "parsing",
                                    "resumes", "there.\n" };
    std::string out;
    std::mt19937 rng(11);
    while (out.size() < n_bytes) {
        out += words[rng() % (sizeof(words) / sizeof(words[0]))];
        out += ' ';
    }
    return out;
}

static std::vector<generation> generations(size_t n_tokens) {
    const size_t n = n_tokens * 4;
    return {
        { "hermes tool call (qwen3)", "models/templates/Qwen-Qwen3-0.6B.jinja", false, k_tools,
          "<tool_call>\n{\"name\": \"edit\", \"arguments\": {\"path\": \"src/x.cpp\", \"old\": \"a\", \"new\": \"" +
              code_lines(n, true) + "\"}}\n</tool_call>" },
        { "qwen3-coder xml tool call", "models/templates/Qwen3-Coder.jinja", false, k_tools,
          "<tool_call>\n<function=edit>\n<parameter=path>\nsrc/x.cpp\n</parameter>\n<parameter=old>\na\n"
          "</parameter>\n<parameter=new>\n" + code_lines(n, false) + "\n</parameter>\n</function>\n</tool_call>" },
        { "reasoning and content (qwen3)", "models/templates/Qwen-Qwen3-0.6B.jinja", true, "",
          "<think>\n" + prose(n / 2) + "\n</think>\n\n" + prose(n / 2) },
    };
}

static common_chat_session make_session(const generation & g) {
    server_chat_params opt;
    opt.tmpls            = common_chat_templates_ptr(common_chat_templates_init(nullptr, read_file(g.tmpl)));
    opt.use_jinja        = true;
    opt.enable_thinking  = g.thinking;
    opt.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;

    json body = json::parse(std::string(R"({"messages": [{"role": "system", "content": "You are careful."},
        {"role": "user", "content": "Go."}], "stream": true})"));
    if (g.tools[0] != '\0') {
        body["tools"] = json::parse(std::string(g.tools));
    }
    std::vector<raw_buffer> files;
    common_chat_session session;
    oaicompat_chat_params_parse(nullptr, body, opt, files, session);
    return session;
}

static std::vector<common_chat_input> pieces(const std::string & text) {
    std::vector<common_chat_input> out;
    std::mt19937 rng(1234);
    size_t pos = 0;
    while (pos < text.size()) {
        size_t n = 1 + rng() % 7;
        n = std::min(n, text.size() - pos);
        while (pos + n < text.size() && ((unsigned char) text[pos + n] & 0xC0) == 0x80) {
            ++n;
        }
        out.emplace_back(text.substr(pos, n));
        pos += n;
    }
    return out;
}

struct run_result {
    common_chat_msg msg;
    double          ms_total    = 0;
    double          us_last1k   = 0; // mean per token over the last 1000 tokens
    double          parse_us_last1k = 0;
    double          map_us_last1k   = 0;
    double          steps_last1k    = 0;
    double          back_last1k     = 0; // bytes between the resume point and the end of the input
    long            allocs      = 0;
    long            allocs_max  = 0; // in one token
    size_t          tokens_with_allocs = 0;
};

static run_result run(const generation & g, const std::vector<common_chat_input> & chunks, bool server_path) {
    run_result r;
    common_chat_session session = make_session(g);
    task_result_state   state(session);
    std::vector<common_chat_msg_diff> diffs;
    std::vector<double> us(chunks.size());

    for (size_t i = 0; i < chunks.size(); i++) {
        const bool partial = i + 1 < chunks.size();
        g_n_alloc  = 0;
        g_counting = true;
        const auto t0 = std::chrono::steady_clock::now();
        if (server_path) {
            diffs.clear();
            state.update_chat_msg(chunks[i], partial, diffs);
        } else if (partial) {
            session.feed(chunks[i]);
        } else {
            session.finish(chunks[i]);
        }
        const auto t1 = std::chrono::steady_clock::now();
        g_counting = false;
        us[i] = std::chrono::duration<double, std::micro>(t1 - t0).count();
        if (i + 1000 >= chunks.size()) {
            const auto & st = common_chat_parser_last_stats();
            r.parse_us_last1k += st.parse_us / 1000.0;
            r.map_us_last1k   += st.map_us / 1000.0;
            r.steps_last1k    += (double) st.steps / 1000.0;
            r.back_last1k     += (double) (st.input_bytes - st.resume_pos) / 1000.0;
        }
        if (partial) {
            r.allocs += g_n_alloc;
            r.allocs_max = std::max(r.allocs_max, g_n_alloc);
            r.tokens_with_allocs += g_n_alloc > 0;
        }
    }
    r.msg = server_path ? state.chat_msg : session.msg();
    for (double v : us) {
        r.ms_total += v / 1000.0;
    }
    const size_t k = std::min<size_t>(1000, us.size());
    for (size_t i = us.size() - k; i < us.size(); i++) {
        r.us_last1k += us[i] / (double) k;
    }
    return r;
}

// the server path gives tool calls random ids
static bool same(const common_chat_msg & a, const common_chat_msg & b, bool ids) {
    if (a.content != b.content || a.reasoning_content != b.reasoning_content || a.tool_calls.size() != b.tool_calls.size()) {
        return false;
    }
    for (size_t i = 0; i < a.tool_calls.size(); i++) {
        const auto & x = a.tool_calls[i];
        const auto & y = b.tool_calls[i];
        if (x.name != y.name || x.arguments != y.arguments || (ids && x.id != y.id)) {
            return false;
        }
    }
    return true;
}

int main(int argc, char ** argv) {
    size_t n_tokens = 20000;
    bool   server   = false;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "quick") == 0) {
            n_tokens = 2000;
        } else if (strcmp(argv[i], "server") == 0) {
            server = true;
        } else {
            n_tokens = (size_t) atol(argv[i]);
        }
    }

    for (const auto & g : generations(n_tokens)) {
        const auto chunks = pieces(g.text);
        printf("%s: %zu bytes in %zu tokens%s\n", g.name, g.text.size(), chunks.size(),
               server ? ", through update_chat_msg" : "");
        common_chat_msg ref;
        for (int mode = 0; mode <= 2; mode++) {
            common_chat_parser_set_mode(mode, false);
            if (mode > 0) {
                run(g, chunks, server); // warms the pooled state
            }
            g_trace = g_trace_env && mode > 0;
            const auto r = run(g, chunks, server);
            g_trace = false;
            if (mode == 0) {
                ref = r.msg;
                assert(!ref.empty());
            } else if (!same(ref, r.msg, !server)) {
                fprintf(stderr, "mode %d: the final message differs from mode 0\n", mode);
                return 1;
            }
            printf("  mode %d: %9.1f ms total, %8.2f us/token mean, %8.2f us/token over the last 1000, "
                   "%ld allocations (%zu tokens allocate, at most %ld in one)\n",
                   mode, r.ms_total, r.ms_total * 1000.0 / (double) chunks.size(), r.us_last1k, r.allocs,
                   r.tokens_with_allocs, r.allocs_max);
            if (mode > 0) {
                printf("          last 1000: parse %.2f us, map %.2f us, %.0f steps, resumed %.0f bytes before the end\n",
                       r.parse_us_last1k, r.map_us_last1k, r.steps_last1k, r.back_last1k);
            }
            if (mode > 0 && !server) {
                assert(r.allocs == 0);
            }
        }
    }
    return 0;
}

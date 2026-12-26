// golden test of the OpenAI chat stream writer: for recorded generations (reasoning, content, tool calls, bad UTF-8,
// several choices) fed token by token through the server's request parsing and result state, every chunk written by
// write_sse_oaicompat_chat() must be byte for byte what format_oai_sse(to_json()) gives, progress and usage included.
// Also the JSON writer against common_json::dump_safe() on random strings and numbers, and no allocation per chunk.

#if defined(NDEBUG)
#    undef NDEBUG
#endif

#include "server-common.h"
#include "server-chat.h"
#include "server-task.h"

#include "chat.h"
#include "json-writer.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <new>
#include <random>
#include <sstream>
#include <string>
#include <vector>

static long g_n_alloc  = 0;
static bool g_counting = false;

static void * counted_alloc(size_t n) {
    if (g_counting) {
        ++g_n_alloc;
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

// the clock can tick between the two calls, so "created" is compared without its value
static std::string strip_created(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    const std::string key = "\"created\":";
    size_t i = 0;
    while (i < s.size()) {
        if (s.compare(i, key.size(), key) == 0) {
            out += key;
            i += key.size();
            while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
                ++i;
            }
            out += '0';
            continue;
        }
        out += s[i++];
    }
    return out;
}

static long g_n_chunks = 0;

static long g_n_final_errors = 0;

// tool call ids are random per stream
static std::string strip_ids(const std::string & s) {
    std::string out;
    const std::string key = "\"id\":\"";
    size_t i = 0;
    while (i < s.size()) {
        if (s.compare(i, key.size(), key) == 0) {
            size_t j = i + key.size();
            while (j < s.size() && isalnum((unsigned char) s[j])) {
                ++j;
            }
            if (j < s.size() && s[j] == '"' && j - (i + key.size()) == 32) {
                out += key + "<id>\"";
                i = j + 1;
                continue;
            }
        }
        out += s[i++];
    }
    return out;
}

// every chunk written, to compare the parser modes
static std::vector<std::string> * g_capture = nullptr;

// what the compared chunks covered, so a recorded set that stops exercising a field fails the test
static const char * k_fields[] = { "\"reasoning_content\":", "\"content\":\"", "\"tool_calls\":", "\"arguments\":",
                                   "\"prompt_progress\":", "\"usage\":", "\"timings\":", "\"finish_reason\":\"tool_calls\"",
                                   "\"finish_reason\":\"stop\"", "\"finish_reason\":\"length\"", "\\ufffd", "\xef\xbf\xbd",
                                   "\\u0001", "\"index\":1" };
static long g_field_hits[sizeof(k_fields) / sizeof(k_fields[0])] = {};

static void expect_same(server_task_result & r, const char * what) {
    std::string got;
    if (!r.write_sse_oaicompat_chat(got)) {
        fprintf(stderr, "%s: the writer refused a result it should take\n", what);
        abort();
    }
    const std::string want = format_oai_sse(r.to_json());
    if (strip_created(want) != strip_created(got)) {
        fprintf(stderr, "%s: bytes differ\n--- json path\n%s\n--- writer\n%s\n", what, want.c_str(), got.c_str());
        abort();
    }
    if (g_capture != nullptr) {
        g_capture->push_back(strip_ids(strip_created(got)));
    }
    g_n_chunks += std::count(got.begin(), got.end(), '\n') / 2;
    for (size_t i = 0; i < sizeof(k_fields) / sizeof(k_fields[0]); ++i) {
        g_field_hits[i] += got.find(k_fields[i]) != std::string::npos;
    }
}

// a recorded generation: the template it came from, the request's tools and the model's raw text
struct recorded_stream {
    const char * name;
    const char * tmpl;
    bool         thinking;
    const char * tools;  // JSON array, may be empty
    std::string  text;
};

static const char * k_tools = R"([
  {"type": "function", "function": {"name": "read", "description": "Read a file",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "offset": {"type": "integer"},
                   "limit": {"type": "integer"}}, "required": ["path"]}}},
  {"type": "function", "function": {"name": "bash", "description": "Run a command",
    "parameters": {"type": "object", "properties": {"command": {"type": "string"}, "timeout_s": {"type": "number"}},
                   "required": ["command"]}}},
  {"type": "function", "function": {"name": "edit", "description": "Replace text",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "old": {"type": "string"},
                   "new": {"type": "string"}}, "required": ["path", "old", "new"]}}}
])";

static std::vector<recorded_stream> recorded() {
    return {
        { "qwen3 reasoning and text", "models/templates/Qwen-Qwen3-0.6B.jinja", true, "",
          "<think>\nOkay, the user wants a haiku about memory allocators. Let me count syllables: \"free lists\" "
          "is two, \"arena\" three.\n</think>\n\nFree lists drift and fold,\narenas hold what we forget,\n"
          "malloc dreams in heaps." },
        { "qwen3 reasoning then a tool call", "models/templates/Qwen-Qwen3-0.6B.jinja", true, k_tools,
          "<think>\nI need README.md, so call read with the path.\n</think>\n\n"
          "<tool_call>\n{\"name\": \"read\", \"arguments\": {\"path\": \"README.md\", \"limit\": 40}}\n</tool_call>" },
        { "qwen3 two tool calls, escapes and unicode", "models/templates/Qwen-Qwen3-0.6B.jinja", false, k_tools,
          "<tool_call>\n{\"name\": \"bash\", \"arguments\": {\"command\": \"grep -rn \\\"TODO\\\" src/ | head\\n\", "
          "\"timeout_s\": 2.5}}\n</tool_call>\n<tool_call>\n{\"name\": \"edit\", \"arguments\": {\"path\": "
          "\"notes.txt\", \"old\": \"foo\\tbar\", \"new\": \"b\\u00e4r \\u2014 \xe2\x9c\x93 \xf0\x9f\x98\x80\"}}\n"
          "</tool_call>" },
        { "qwen3 text with control and bad bytes", "models/templates/Qwen-Qwen3-0.6B.jinja", false, "",
          std::string("tab\there, bell\x07, nul-free \x01\x1f, a stray \xff byte, a cut \xe2\x82 euro, "
                      "quote \" backslash \\ and \xc3\xa9t\xc3\xa9.") },
        { "qwen3-coder xml tool call", "models/templates/Qwen3-Coder.jinja", false, k_tools,
          "Let me look.\n<tool_call>\n<function=read>\n<parameter=path>\nsrc/llama-batch.cpp\n</parameter>\n"
          "<parameter=offset>\n200\n</parameter>\n</function>\n</tool_call>" },
        { "qwen3-coder text only", "models/templates/Qwen3-Coder.jinja", false, "",
          "17 * 23 = 391. Done; nothing else to add {\"json\": [1, 2]} </tool_call> stays text." },
        { "qwen3 reasoning with partial markers", "models/templates/Qwen-Qwen3-0.6B.jinja", true, k_tools,
          "<think>\nmaybe </thin and </think nope, <tool_ca is not a call either\n</think>\n\n"
          "answer with <tool_call nearly and </tool_call> stray" },
        { "qwen3 tool call cut in its arguments", "models/templates/Qwen-Qwen3-0.6B.jinja", false, k_tools,
          "Reading it.\n<tool_call>\n{\"name\": \"read\", \"arguments\": {\"path\": \"src/llama-con" },
        { "qwen3-coder two calls, number and JSON parameters", "models/templates/Qwen3-Coder.jinja", false, k_tools,
          "<tool_call>\n<function=bash>\n<parameter=command>\nls -la | head -n 3\n</parameter>\n"
          "<parameter=timeout_s>\n2.5\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=edit>\n"
          "<parameter=path>\na.txt\n</parameter>\n<parameter=old>\n{\"k\": [1, 2], 'q': True}\n</parameter>\n"
          "<parameter=new>\nx\n</parameter>\n</function>\n</tool_call>" },
        { "qwen3-coder long string parameter", "models/templates/Qwen3-Coder.jinja", false, k_tools,
          "<tool_call>\n<function=edit>\n<parameter=path>\nsrc/main.cpp\n</parameter>\n<parameter=old>\nint x;\n"
          "</parameter>\n<parameter=new>\nint main() {\n\tprintf(\"%d \\\\ %s\\n\", 1, \"\xc3\xa9t\xc3\xa9\");\n"
          "\t// \xe2\x80\x94 a longer body so the value is escaped in pieces \xf0\x9f\x98\x80 </para not yet\n"
          "\treturn 0;\n}\n</parameter>\n</function>\n</tool_call>" },
        { "qwen3-coder bad bytes in a parameter", "models/templates/Qwen3-Coder.jinja", false, k_tools,
          std::string("<tool_call>\n<function=bash>\n<parameter=command>\necho \xff\xfe and a cut \xe2\x82 euro and "
                      "enough text after it to pass sixty-four bytes\n</parameter>\n</function>\n</tool_call>") },
        { "hermes 2 pro tool call", "models/templates/NousResearch-Hermes-2-Pro-Llama-3-8B-tool_use.jinja", false,
          k_tools, "<tool_call>\n{\"arguments\": {\"command\": \"make -j\"}, \"name\": \"bash\"}\n</tool_call>" },
    };
}

static server_slot_stats make_stats(int n_gen) {
    server_slot_stats st;
    st.n_prompt_cached    = 8192;
    st.n_prompt_processed = 731;
    st.n_gen              = n_gen;
    st.n_draft_tokens     = n_gen > 4 ? n_gen * 2 : 0;
    st.n_draft_accepted   = n_gen > 4 ? n_gen - 3 : 0;
    st.t_start            = 1000000;
    st.t_prompt_last      = 1000000 + 1733417;
    st.t_gen_last         = st.t_prompt_last + 31337 * n_gen + 7;
    return st;
}

static void run_stream(const recorded_stream & rs, size_t index, bool include_usage, stop_type stop, bool timings_per_token) {
    server_chat_params opt;
    opt.tmpls            = common_chat_templates_ptr(common_chat_templates_init(nullptr, read_file(rs.tmpl)));
    opt.use_jinja        = true;
    opt.enable_thinking  = rs.thinking;
    opt.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;

    json body = json::parse(std::string(R"({"messages": [{"role": "system", "content": "You are careful."},
        {"role": "user", "content": "Go."}], "stream": true})"));
    if (rs.tools[0] != '\0') {
        body["tools"] = json::parse(std::string(rs.tools));
    }
    std::vector<raw_buffer> files;
    common_chat_session session;
    oaicompat_chat_params_parse(nullptr, body, opt, files, session);

    task_result_state state(session);

    const std::string model = "darwin";
    const std::string id    = "chatcmpl-6f1Xq2ZJ0bNwR8kTtA3sVmCe9LdUyPhG";
    char what[256];

    // prompt progress before the first token, the way return_progress sends it
    for (int i = 0; i < 3; ++i) {
        server_task_result_cmpl_partial p;
        p.index             = index;
        p.res_type          = TASK_RESPONSE_TYPE_OAI_CHAT;
        p.oaicompat_model   = model;
        p.oaicompat_cmpl_id = id;
        p.n_decoded         = 0;
        p.is_progress       = true;
        p.progress          = { 4096, 1024, 1024 + 1000 * i, 12 + 340 * i };
        p.update(state);
        snprintf(what, sizeof(what), "%s, progress %d", rs.name, i);
        expect_same(p, what);
    }

    // the generation in pieces of 1 to 7 bytes, not cut inside a UTF-8 sequence (the server holds those back)
    std::mt19937 rng(1234 + (uint32_t) index);
    size_t pos = 0;
    int n_decoded = 0;
    std::string last;
    while (pos < rs.text.size()) {
        size_t n = 1 + rng() % 7;
        n = std::min(n, rs.text.size() - pos);
        while (pos + n < rs.text.size() && ((unsigned char) rs.text[pos + n] & 0xC0) == 0x80 && n < 12) {
            ++n;
        }
        const std::string piece = rs.text.substr(pos, n);
        pos += n;
        if (pos == rs.text.size()) {
            last = piece; // the final result carries the last piece
            break;
        }
        server_task_result_cmpl_partial p;
        p.index             = index;
        p.res_type          = TASK_RESPONSE_TYPE_OAI_CHAT;
        p.oaicompat_model   = model;
        p.oaicompat_cmpl_id = id;
        p.content           = common_chat_input(piece);
        p.n_decoded         = ++n_decoded;
        if (timings_per_token) {
            p.stats = make_stats(n_decoded);
        }
        p.update(state);
        snprintf(what, sizeof(what), "%s, token %d", rs.name, n_decoded);
        expect_same(p, what);
    }

    server_task_result_cmpl_final f;
    f.index                 = index;
    f.res_type              = TASK_RESPONSE_TYPE_OAI_CHAT;
    f.stream                = true;
    f.include_usage         = include_usage;
    f.oaicompat_model       = model;
    f.oaicompat_cmpl_id     = id;
    f.content               = common_chat_input(last);
    f.n_decoded             = ++n_decoded;
    f.n_prompt_tokens       = 9123;
    f.n_prompt_tokens_cache = 8192;
    f.stop                  = stop;
    f.stats                 = make_stats(n_decoded);
    // output that does not parse fails the final result, the same way in every parser mode
    try {
        f.update(state);
    } catch (const std::exception & e) {
        if (g_capture != nullptr) {
            g_capture->push_back(std::string("error: ") + e.what());
        }
        ++g_n_final_errors;
        return;
    }
    snprintf(what, sizeof(what), "%s, final", rs.name);
    expect_same(f, what);
}

// common_json_writer against dump_safe() on random values
static void test_writer_fuzz() {
    std::mt19937_64 rng(42);
    int n_strict_err = 0;
    const char alphabet[] = "ab\"\\/\b\f\n\r\t\x01\x1f\x7f \xc3\xa9\xe2\x82\xac\xf0\x9f\x98\x80\xff\xfe\xc0\x80\xed\xa0\x80";
    std::string got;
    for (int it = 0; it < 200000; ++it) {
        std::string s;
        const int len = (int) (rng() % 24);
        for (int i = 0; i < len; ++i) {
            if (rng() % 4 == 0) {
                s += (char) (rng() & 0xFF);
            } else {
                s += alphabet[rng() % (sizeof(alphabet) - 1)];
            }
        }
        got.clear();
        common_json_writer(got).str(s);
        const std::string want = common_json(common_json_value(s)).dump_safe();
        if (got != want) {
            fprintf(stderr, "string %d differs\n  want %s\n  got  %s\n", it, want.c_str(), got.c_str());
            abort();
        }
        // strict: the same text, or the same error, as dump()
        std::string want_strict;
        std::string err_want;
        std::string err_got;
        try {
            want_strict = common_json(common_json_value(s)).dump();
        } catch (const common_json_error & e) {
            err_want = e.what();
        }
        got = "x";
        try {
            common_json_writer(got).str_strict(s);
        } catch (const common_json_error & e) {
            err_got = e.what();
        }
        if (err_want != err_got || (err_want.empty() && got != "x" + want_strict) || (!err_want.empty() && got != "x")) {
            fprintf(stderr, "strict string %d differs\n  want %s|%s\n  got  %s|%s\n", it, want_strict.c_str(), err_want.c_str(),
                    got.c_str(), err_got.c_str());
            abort();
        }
        n_strict_err += !err_want.empty();
    }
    for (int it = 0; it < 200000; ++it) {
        double v;
        switch (it % 5) {
            case 0:  v = (double) (int64_t) (rng() % 2000000) - 1000000.0; break;
            case 1:  v = (double) (rng() % 100000000) / 1000.0; break;
            case 2:  { uint64_t b = rng(); memcpy(&v, &b, sizeof(v)); } break;
            case 3:  v = 1e3 / (double) (1 + rng() % 1000000) * (double) (rng() % 5000); break;
            default: v = std::ldexp((double) (rng() % 1000), (int) (rng() % 2100) - 1074); break;
        }
        got.clear();
        common_json_writer(got).f64(v);
        const std::string want = common_json(common_json_value(v)).dump_safe();
        if (got != want) {
            fprintf(stderr, "double %d differs: want %s got %s\n", it, want.c_str(), got.c_str());
            abort();
        }
    }
    const int64_t ints[] = { 0, -1, 1, std::numeric_limits<int64_t>::min(), std::numeric_limits<int64_t>::max() };
    for (const int64_t v : ints) {
        got.clear();
        common_json_writer(got).i64(v);
        assert(got == common_json(common_json_value(v)).dump_safe());
        got.clear();
        common_json_writer(got).u64((uint64_t) v);
        assert(got == common_json(common_json_value((uint64_t) v)).dump_safe());
    }
    printf("writer: 200000 strings (%d bad UTF-8 errors in strict mode), 200000 doubles and the integer limits match dump_safe() and dump()\n", n_strict_err);
    assert(n_strict_err > 1000);
}

// a warm buffer takes another chunk without allocating
static void test_no_alloc() {
    server_task_result_cmpl_partial p;
    p.index             = 0;
    p.res_type          = TASK_RESPONSE_TYPE_OAI_CHAT;
    p.oaicompat_model   = "darwin";
    p.oaicompat_cmpl_id = "chatcmpl-6f1Xq2ZJ0bNwR8kTtA3sVmCe9LdUyPhG";
    p.n_decoded         = 7;
    p.stats             = make_stats(7);
    p.is_updated        = true;
    p.oaicompat_msg_diffs.resize(2);
    p.oaicompat_msg_diffs[0].reasoning_content_delta = "thinking about \"it\"\n";
    p.oaicompat_msg_diffs[1].tool_call_index                = 0;
    p.oaicompat_msg_diffs[1].tool_call_delta.arguments      = "{\"path\": \"src/\xc3\xa9.cpp\"";

    std::string buf;
    for (int i = 0; i < 4; ++i) {
        buf.clear();
        assert(p.write_sse_oaicompat_chat(buf));
    }
    g_n_alloc  = 0;
    g_counting = true;
    for (int i = 0; i < 1000; ++i) {
        buf.clear();
        p.write_sse_oaicompat_chat(buf);
    }
    g_counting = false;
    printf("writer: 1000 chunks into a warm buffer, %ld allocations\n", g_n_alloc);
    assert(g_n_alloc == 0);
}

// a partial result back from the free list is a default-built one, and a token's worth of reuse does not allocate
static void test_recycle() {
    server_task_result_cmpl_partial * first = nullptr;
    {
        auto p = server_task_result_cmpl_partial::acquire();
        first = p.get();
        p->id = 7; p->id_slot = 3; p->index = 2;
        p->content = common_chat_input(std::string("a piece longer than the small string buffer"));
        p->tokens = { 1, 2, 3 };
        p->n_decoded = 9; p->n_prompt_tokens = 10; p->n_prompt_tokens_cache = 11;
        p->post_sampling_probs = true; p->is_progress = true; p->is_begin = true; p->audio_commit_drained = true;
        p->prob_output.tok = 5; p->prob_output.text_to_send = "xyz"; p->prob_output.probs.push_back({ 1, "a", 0.5f });
        p->stats = make_stats(3);
        p->progress = { 1, 2, 3, 4 };
        p->verbose = true; p->res_type = TASK_RESPONSE_TYPE_OAI_RESP;
        p->oaicompat_model = "model name longer than sixteen"; p->oaicompat_cmpl_id = "chatcmpl-0123456789abcdefghijklmnop";
        p->oaicompat_msg_diffs.resize(3);
        p->is_updated = true; p->thinking_block_started = true; p->text_block_started = true; p->asr_text_started = true;
        p->oai_resp_created = true; p->oai_resp_id = "resp_0123456789abcdefghijklmnop";
        p->anthropic_has_reasoning = true;
    }
    auto q = server_task_result_cmpl_partial::acquire();
    assert(q.get() == first);
    server_task_result_cmpl_partial fresh{};
    const task_response_type types[] = { TASK_RESPONSE_TYPE_NONE, TASK_RESPONSE_TYPE_OAI_CHAT, TASK_RESPONSE_TYPE_OAI_CMPL,
                                         TASK_RESPONSE_TYPE_ANTHROPIC, TASK_RESPONSE_TYPE_OAI_RESP };
    for (const auto t : types) {
        q->res_type = fresh.res_type = t;
        q->is_updated = fresh.is_updated = true;
        q->n_decoded = fresh.n_decoded = 1;
        const std::string a = strip_created(q->to_json().dump());
        const std::string b = strip_created(fresh.to_json().dump());
        if (a != b) {
            fprintf(stderr, "recycled result differs from a new one (type %d)\n  %s\n  %s\n", (int) t, a.c_str(), b.c_str());
            abort();
        }
    }
    assert(q->content.text.empty() && q->content.tokens.empty() && q->tokens.empty() && q->oaicompat_msg_diffs.empty());
    assert(q->prob_output.probs.empty() && q->prob_output.text_to_send.empty() && !q->stats.is_set());
    assert(q->id == -1 && q->index == 0 && !q->is_progress && !q->is_begin && q->oai_resp_id.empty());
    q.reset();

    // one token: acquire, fill as send_partial_response does, recycle
    const std::string id = "chatcmpl-6f1Xq2ZJ0bNwR8kTtA3sVmCe9LdUyPhG";
    common_chat_input generated(std::string("some generated text, token by token"));
    const auto one = [&](int i) {
        auto r = server_task_result_cmpl_partial::acquire();
        r->id = 1;
        r->res_type = TASK_RESPONSE_TYPE_OAI_CHAT;
        r->content.text.assign(generated.text, i % 20, 4);
        r->content.tokens.assign(generated.tokens.begin() + i % 20, generated.tokens.begin() + i % 20 + 4);
        r->tokens.assign(1, 42);
        r->oaicompat_model = "darwin";
        r->oaicompat_cmpl_id = id;
        r->oaicompat_msg_diffs.resize(1);
        r->oaicompat_msg_diffs[0].content_delta = "tok";
    };
    for (int i = 0; i < 8; ++i) {
        one(i);
    }
    g_n_alloc  = 0;
    g_counting = true;
    for (int i = 0; i < 1000; ++i) {
        one(i);
    }
    g_counting = false;
    printf("recycle: a reused result is a clean one; 1000 tokens through acquire/recycle, %ld allocations\n", g_n_alloc);
    assert(g_n_alloc == 0);
}

int main() {
    test_writer_fuzz();
    test_no_alloc();
    test_recycle();

    const auto streams = recorded();
    const stop_type stops[] = { STOP_TYPE_EOS, STOP_TYPE_LIMIT_TOKEN, STOP_TYPE_WORD };
    int n_runs = 0;
    // every LLAMA_CHAT_PARSER mode writes the same bytes as the recursive parser
    std::vector<std::string> by_mode[3];
    for (int mode = 0; mode <= 2; ++mode) {
        common_chat_parser_set_mode(mode, false);
        g_capture = &by_mode[mode];
        for (const auto & rs : streams) {
            for (size_t index = 0; index < 2; ++index) {
                for (int usage = 0; usage < 2; ++usage) {
                    run_stream(rs, index, usage == 1, stops[(index + usage) % 3], index == 1);
                    ++n_runs;
                }
            }
        }
        g_capture = nullptr;
        if (mode > 0) {
            assert(by_mode[mode].size() == by_mode[0].size());
            for (size_t i = 0; i < by_mode[0].size(); ++i) {
                if (by_mode[mode][i] != by_mode[0][i]) {
                    fprintf(stderr, "parser mode %d, result %zu differs\n--- mode 0\n%s\n--- mode %d\n%s\n", mode, i,
                            by_mode[0][i].c_str(), mode, by_mode[mode][i].c_str());
                    abort();
                }
            }
        }
    }
    common_chat_parser_set_mode(0, false);
    printf("streams: %zu recorded generations, %d runs, %ld chunks identical to the JSON path\n", streams.size(), n_runs, g_n_chunks);
    printf("parser modes 1 and 2: %zu results each, byte for byte those of mode 0 (%ld final results fail to parse, "
           "in each mode)\n", by_mode[0].size(), g_n_final_errors / 3);
    for (size_t i = 0; i < sizeof(k_fields) / sizeof(k_fields[0]); ++i) {
        printf("  %-34s in %ld results\n", k_fields[i], g_field_hits[i]);
        // the writer never emits an escaped replacement character, only the raw one
        assert(g_field_hits[i] > 0 || strcmp(k_fields[i], "\\ufffd") == 0);
    }
    return 0;
}

// The output parser state pool: long streamed messages N times keep the retained bytes bounded and flat, the
// messages match the recursive parser, and the vm's sparse token map answers as the per-byte map did.
// The retained bytes are counted with the allocator itself (live bytes), so the check needs nothing from common/.

#include "chat.h"
#include "chat-peg-parser.h"
#include "peg-parser.h"
#include "peg-vm.h"
#include "testing.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <fstream>
#include <malloc.h>
#include <new>
#include <random>
#include <sstream>
#include <string>
#include <vector>

static std::atomic<long long> g_live_bytes{ 0 };

static void * tracked_alloc(size_t n, size_t align = 0) {
    void * p = nullptr;
    if (align > alignof(std::max_align_t)) {
        if (posix_memalign(&p, align, n ? n : 1) != 0) {
            p = nullptr;
        }
    } else {
        p = std::malloc(n ? n : 1);
    }
    if (!p) {
        throw std::bad_alloc();
    }
    g_live_bytes += (long long) malloc_usable_size(p);
    return p;
}

static void tracked_free(void * p) noexcept {
    if (!p) {
        return;
    }
    g_live_bytes -= (long long) malloc_usable_size(p);
    std::free(p);
}

static void * tracked_alloc_nothrow(size_t n, size_t align = 0) noexcept {
    try {
        return tracked_alloc(n, align);
    } catch (...) {
        return nullptr;
    }
}

void * operator new(size_t n) { return tracked_alloc(n); }
void * operator new[](size_t n) { return tracked_alloc(n); }
void * operator new(size_t n, std::align_val_t a) { return tracked_alloc(n, (size_t) a); }
void * operator new[](size_t n, std::align_val_t a) { return tracked_alloc(n, (size_t) a); }
void * operator new(size_t n, const std::nothrow_t &) noexcept { return tracked_alloc_nothrow(n); }
void * operator new[](size_t n, const std::nothrow_t &) noexcept { return tracked_alloc_nothrow(n); }
void * operator new(size_t n, std::align_val_t a, const std::nothrow_t &) noexcept {
    return tracked_alloc_nothrow(n, (size_t) a);
}
void * operator new[](size_t n, std::align_val_t a, const std::nothrow_t &) noexcept {
    return tracked_alloc_nothrow(n, (size_t) a);
}
void operator delete(void * p) noexcept { tracked_free(p); }
void operator delete[](void * p) noexcept { tracked_free(p); }
void operator delete(void * p, size_t) noexcept { tracked_free(p); }
void operator delete[](void * p, size_t) noexcept { tracked_free(p); }
void operator delete(void * p, std::align_val_t) noexcept { tracked_free(p); }
void operator delete[](void * p, std::align_val_t) noexcept { tracked_free(p); }
void operator delete(void * p, size_t, std::align_val_t) noexcept { tracked_free(p); }
void operator delete[](void * p, size_t, std::align_val_t) noexcept { tracked_free(p); }

static common_chat_templates_ptr load_templates() {
    const std::string path = "models/templates/Qwen-Qwen3-0.6B.jinja";
    for (const std::string & p : { path, "../" + path }) {
        std::ifstream fs(p, std::ios_base::binary);
        if (fs.is_open()) {
            std::stringstream ss;
            ss << fs.rdbuf();
            return common_chat_templates_ptr(common_chat_templates_init(nullptr, ss.str()));
        }
    }
    throw std::runtime_error("Failed to open file: " + path);
}

static common_chat_session_params session_params() {
    common_chat_session_params sp;
    sp.message_spans = false;
    return sp;
}

static common_chat_templates_inputs chat_inputs() {
    common_chat_templates_inputs in;
    common_chat_msg              user;
    user.role    = "user";
    user.content = "Go.";
    in.messages.push_back(user);
    in.enable_thinking       = false;
    in.reasoning_format      = COMMON_REASONING_FORMAT_DEEPSEEK;
    in.add_generation_prompt = true;
    return in;
}

static std::string prose(size_t n_bytes) {
    static const char * words[] = { "the", "arena", "holds", "every", "node", "until", "the", "stream", "ends,",
                                    "and", "a", "checkpoint", "keeps", "what", "is", "final.", "So", "parsing",
                                    "resumes", "there.\n" };
    std::string        out;
    std::mt19937       rng(11);
    while (out.size() < n_bytes) {
        out += words[rng() % (sizeof(words) / sizeof(words[0]))];
        out += ' ';
    }
    out.resize(n_bytes);
    return out;
}

// chunks of about chunk_bytes, each holding a few token pieces of 1..7 bytes split on codepoint boundaries
static std::vector<common_chat_input> chunks_of(const std::string & text, size_t chunk_bytes) {
    std::vector<common_chat_input> out;
    std::mt19937                   rng(1234);
    common_chat_input              cur;
    llama_token                    id  = 1000;
    size_t                         pos = 0;
    while (pos < text.size()) {
        size_t n = 1 + rng() % 7;
        n = std::min(n, text.size() - pos);
        while (pos + n < text.size() && ((unsigned char) text[pos + n] & 0xC0) == 0x80) {
            ++n;
        }
        cur.append(text.substr(pos, n), id++);
        pos += n;
        if (cur.text.size() >= chunk_bytes) {
            out.push_back(std::move(cur));
            cur = {};
        }
    }
    if (!cur.empty()) {
        out.push_back(std::move(cur));
    }
    return out;
}

static common_chat_msg run_stream(const common_chat_templates * tmpls, const std::string & text, size_t chunk_bytes,
                                  int mode) {
    common_chat_parser_set_mode(mode, false);
    auto                chunks = chunks_of(text, chunk_bytes);
    common_chat_session session(tmpls, nullptr, chat_inputs(), session_params());
    for (size_t i = 0; i < chunks.size(); i++) {
        if (i + 1 < chunks.size()) {
            session.feed(chunks[i]);
        } else {
            session.finish(chunks[i]);
        }
    }
    if (chunks.empty()) {
        session.finish();
    }
    return session.msg();
}

// what the pool keeps of a 512 KiB message has to be bounded, and stay the same over four runs. The message is
// large enough that every buffer the pool's state holds is past the size it may keep: the state goes back to the
// allocator, and the bytes still live after the session ends are the pool's own objects only
static void test_pool_bounded(testing & t) {
    common_chat_templates_ptr tmpls = load_templates();

    const std::string text       = prose(512 * 1024);
    const long long   k_retained = 1024 * 1024 + 256 * 1024; // 1.25 MiB: state share plus the pool's objects

    // a tiny run first: the template's parser arena and the other process statics are not the pool's bytes
    run_stream(tmpls.get(), prose(1024), 64, 2);
    const long long base = g_live_bytes.load();

    long long first = 0;
    for (size_t run = 0; run < 4; run++) {
        bool content_ok = false;
        {
            const common_chat_msg msg = run_stream(tmpls.get(), text, 64, 2);
            content_ok                 = msg.content == text;
            if (!content_ok) {
                t.log("content size " + std::to_string(msg.content.size()) + " expected " +
                      std::to_string(text.size()));
            }
        }
        if (!t.assert_true("content matches the streamed text", content_ok)) {
            return;
        }

        const long long retained = g_live_bytes.load() - base;
        t.log("run " + std::to_string(run) + ": " + std::to_string(retained) + " bytes retained after the session");
        if (!t.assert_true("retained bytes are bounded", retained <= k_retained)) {
            return;
        }
        if (run == 0) {
            first = retained;
        } else if (!t.assert_true("retained bytes stay flat", std::llabs(retained - first) <= 64 * 1024)) {
            return;
        }
    }
}

static void test_outputs_identical(testing & t) {
    common_chat_templates_ptr tmpls = load_templates();

    const std::string     text      = prose(32 * 1024);
    const common_chat_msg recursive = run_stream(tmpls.get(), text, 64, 0);
    const common_chat_msg vm        = run_stream(tmpls.get(), text, 64, 2);
    t.assert_equal("same content", recursive.content, vm.content);
    t.assert_equal("same reasoning", recursive.reasoning_content, vm.reasoning_content);
    t.assert_equal("same tool calls", recursive.tool_calls.size(), vm.tool_calls.size());
    t.assert_true("messages are equal", recursive == vm);
    common_chat_parser_set_mode(2, false);
}

// The vm's sparse token map answers at() and next_start_after() as the per-byte map did: every prefix parse in
// mode 2 has the same type, start and end as the recursive parser on the same tokens
static void test_token_map_exact(testing & t) {
    common_peg_tokens specials;
    specials.tokens[900001] = { "<|sp|>", LLAMA_TOKEN_ATTR_NORMAL };
    specials.ids["<|sp|>"]  = 900001;
    specials.tokens[900002] = { "<|end|>", LLAMA_TOKEN_ATTR_NORMAL };
    specials.ids["<|end|>"] = 900002;

    const common_peg_arena arena = build_chat_peg_parser(specials, [](common_chat_peg_builder & p) {
        return p.sequence({ p.token("<|sp|>"), p.content(p.until(p.token("<|end|>"))), p.token("<|end|>"), p.end() });
    });

    const std::string body = prose(16 * 1024);

    // token pieces: the specials carry their ids, everything else its own
    std::vector<std::pair<std::string, llama_token>> ps;
    ps.emplace_back("<|sp|>", 900001);
    size_t pos = 0;
    while (pos < body.size()) {
        size_t n = std::min<size_t>(5, body.size() - pos);
        while (pos + n < body.size() && ((unsigned char) body[pos + n] & 0xC0) == 0x80) {
            ++n;
        }
        ps.emplace_back(body.substr(pos, n), 1000 + (llama_token) (pos % 97));
        pos += n;
    }
    ps.emplace_back("<|end|>", 900002);

    std::string              acc_text;
    std::vector<llama_token> acc_dense;
    common_peg_vm            vm;
    vm.bind(arena);
    vm.reset_input();

    bool ok = true;
    for (size_t i = 0; i < ps.size() && ok; i++) {
        const bool               last = i + 1 == ps.size();
        std::vector<llama_token> toks(ps[i].first.size(), LLAMA_TOKEN_NULL);
        toks[0] = ps[i].second;
        acc_text += ps[i].first;
        acc_dense.insert(acc_dense.end(), toks.begin(), toks.end());
        vm.append(ps[i].first, toks);

        const common_peg_parse_flags flags =
            COMMON_PEG_PARSE_FLAG_LENIENT | (last ? COMMON_PEG_PARSE_FLAG_COMPLETE : COMMON_PEG_PARSE_FLAG_NONE);

        common_peg_parse_context ctx(acc_text, acc_dense, flags);
        const auto               rec = arena.parse(ctx);

        // resume at every chunk boundary once the message is under way, as mode 2 does
        const auto res = vm.run(arena, flags, i >= 1);

        if (rec.type != res.type || rec.start != res.start || rec.end != res.end) {
            t.log("byte " + std::to_string(acc_text.size()) + ": recursive " +
                  common_peg_parse_result_type_name(rec.type) + " " + std::to_string(rec.start) + ".." +
                  std::to_string(rec.end) + ", vm " + common_peg_parse_result_type_name(res.type) + " " +
                  std::to_string(res.start) + ".." + std::to_string(res.end));
            ok = false;
        }
    }
    t.assert_true("every prefix parse agrees with the recursive parser", ok);
}

int main(int argc, char ** argv) {
    testing t(std::cout);
    if (argc >= 2) {
        t.set_filter(argv[1]);
    }
    if (const char * v = getenv("LLAMA_TEST_VERBOSE")) {
        t.verbose = std::string(v) == "1";
    }

    t.test("pool bounded", test_pool_bounded);
    t.test("outputs identical", test_outputs_identical);
    t.test("token map exact", test_token_map_exact);

    return t.summary();
}

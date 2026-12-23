// [think-guard] the server's empty-think tool-call streak detector on synthetic message lists, no model
#include "../tools/server/server-think-guard.h"

#include <cstdio>

static int failures = 0;

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); failures++; } } while (0)

using server_think_guard::trailing_streak;
using server_think_guard::prompt_opens_think;

static common_json msg(const char * role, const char * content) {
    common_json m = common_json::object();
    m["role"]    = role;
    m["content"] = content;
    return m;
}

static common_json call(const char * reasoning_key = nullptr, const char * reasoning = nullptr) {
    common_json m = msg("assistant", "");
    common_json tc = common_json::array();
    common_json fn = common_json::object();
    fn["name"]      = "ls";
    fn["arguments"] = "{}";
    common_json c = common_json::object();
    c["type"]     = "function";
    c["function"] = fn;
    tc.push_back(c);
    m["tool_calls"] = tc;
    if (reasoning_key != nullptr) {
        m[reasoning_key] = reasoning;
    }
    return m;
}

static common_json conv(std::initializer_list<common_json> ms) {
    common_json a = common_json::array();
    for (const auto & m : ms) {
        a.push_back(m);
    }
    return a;
}

int main() {
    const common_json sys  = msg("system", "be brief");
    const common_json user = msg("user", "list the files");
    const common_json tool = msg("tool", "a.txt");

    CHECK(trailing_streak(conv({ sys, user })) == 0);
    CHECK(trailing_streak(conv({ sys, user, call(), tool, call(), tool })) == 2);
    CHECK(trailing_streak(conv({ sys, user, call(), tool, call(), tool, call(), tool })) == 3);
    // the streak counts back to the last real query only
    CHECK(trailing_streak(conv({ user, call(), tool, call(), tool, user, call(), tool })) == 1);
    // a tool result sent as a user turn is not a query
    CHECK(trailing_streak(conv({ user, call(), msg("user", " <tool_response>a</tool_response>\n"), call(), tool, call(), tool })) == 3);
    // a reasoned turn ends the streak, under either key, whitespace is not reasoning
    CHECK(trailing_streak(conv({ user, call(), tool, call("reasoning_content", "look first"), tool, call(), tool })) == 1);
    CHECK(trailing_streak(conv({ user, call(), tool, call("reasoning", "look first"), tool, call(), tool })) == 1);
    CHECK(trailing_streak(conv({ user, call(), tool, call("reasoning_content", " \n"), tool, call(), tool })) == 3);
    // a plain assistant answer ends it
    CHECK(trailing_streak(conv({ user, call(), tool, msg("assistant", "done"), call(), tool })) == 1);
    CHECK(trailing_streak(common_json::object()) == 0);

    CHECK(prompt_opens_think("<|im_start|>assistant\n<think>", "<think>"));
    CHECK(prompt_opens_think("<|im_start|>assistant\n<think>\n", "<think>"));
    CHECK(!prompt_opens_think("<|im_start|>assistant\n<think></think>", "<think>"));
    CHECK(!prompt_opens_think("<|im_start|>assistant\n", "<think>"));
    CHECK(!prompt_opens_think("<think>", ""));

    std::printf("%s\n", failures == 0 ? "OK" : "FAILED");
    return failures == 0 ? 0 : 1;
}

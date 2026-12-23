// [loop-guard] the server's exact-period loop detector on synthetic token streams, no model
#include "../tools/server/server-loop-guard.h"

#include <cstdio>
#include <random>

static int failures = 0;

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); failures++; } } while (0)

// feeds n tokens from gen, returns the token count at the first hit and its period, or {-1, 0}
template <typename F>
static std::pair<int64_t, int32_t> feed(server_loop_guard & g, int64_t n, F gen) {
    for (int64_t i = 0; i < n; ++i) {
        const int32_t p = g.push(gen(i));
        if (p > 0) {
            return { i + 1, p };
        }
    }
    return { -1, 0 };
}

int main() {
    std::mt19937 rng(42);
    auto noise = [&](int64_t) { return (llama_token) (rng() % 50000); };

    // random text never trips it
    {
        server_loop_guard g;
        CHECK(feed(g, 20000, noise).first == -1);
    }
    // periods 1, 7, 300 and 512 after a random preamble: caught within one window plus a check interval
    for (int32_t period : { 1, 7, 300, 512 }) {
        server_loop_guard g;
        std::vector<llama_token> unit(period);
        for (auto & t : unit) {
            t = (llama_token) (rng() % 50000);
        }
        const int64_t pre = 900;
        auto r = feed(g, 20000, [&](int64_t i) { return i < pre ? noise(i) : unit[(i - pre) % period]; });
        const int64_t window = std::max<int64_t>(1024, 4 * period);
        CHECK(r.first > 0);
        CHECK(r.second > 0 && period % r.second == 0);
        CHECK(r.first >= pre + window + period - 1 && r.first <= std::max<int64_t>(pre + window + period + 64, 1536 + 64));
    }
    // a period longer than max_period is not a loop to this guard
    {
        server_loop_guard g;
        std::vector<llama_token> unit(600);
        for (auto & t : unit) {
            t = (llama_token) (rng() % 50000);
        }
        CHECK(feed(g, 6000, [&](int64_t i) { return unit[i % 600]; }).first == -1);
    }
    // one differing token inside the window resets the evidence
    {
        server_loop_guard g;
        auto r = feed(g, 1500, [&](int64_t i) { return (llama_token) (i == 1400 ? 9 : i % 5); });
        CHECK(r.first == -1);
        r = feed(g, 3000, [&](int64_t i) { return (llama_token) ((1500 + i) % 5); });
        CHECK(r.first > 0 && r.second == 5);
    }
    // reset() forgets the stream; configure() shrinks the window
    {
        server_loop_guard g;
        g.configure(32);
        auto r = feed(g, 200, [&](int64_t i) { return (llama_token) (i % 3); });
        CHECK(r.first > 0 && r.first <= 48 + 8 && r.second == 3);
        g.reset();
        CHECK(feed(g, 40, [&](int64_t i) { return (llama_token) (i % 3); }).first == -1);
    }

    std::printf("%s\n", failures == 0 ? "OK" : "FAILED");
    return failures == 0 ? 0 : 1;
}

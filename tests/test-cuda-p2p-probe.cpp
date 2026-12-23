// [p2p-probe] the host half of the CUDA peer link probe: the pattern and the check that judges a pass

#include "../ggml/src/ggml-cuda/p2p-probe-host.h"

#include <cstdio>
#include <set>

static int n_fail = 0;
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #x); n_fail++; } } while (0)

int main() {
    using namespace ggml_cuda_p2p;
    std::vector<uint32_t> want(16384), got;

    // words differ along a pass, between passes and from the 0xCD fill
    fill(want, 0x11110001u);
    CHECK(std::set<uint32_t>(want.begin(), want.end()).size() == want.size());
    std::vector<uint32_t> other(want.size());
    fill(other, 0x22220002u);
    size_t same = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        same += want[i] == other[i];
        CHECK(want[i] != 0xCDCDCDCDu);
    }
    CHECK(same < 4);

    std::string reason;
    got = want;
    CHECK(check(got, want, 0u, "copy", reason) && reason.empty());

    // one flipped bit fails the pass and is located
    got[1234] ^= 1u << 7;
    CHECK(!check(got, want, 0u, "copy", reason));
    CHECK(reason.find("1 of 16384") != std::string::npos && reason.find("at 1234") != std::string::npos);

    // a kernel pass writes the words xor its mask; unmasked words fail, masked ones pass
    for (size_t i = 0; i < got.size(); ++i) {
        got[i] = want[i] ^ 0x5A5A5A5Au;
    }
    CHECK(check(got, want, 0x5A5A5A5Au, "read", reason));
    CHECK(!check(got, want, 0u, "read", reason));

    // a write that never landed reads as the fill
    got.assign(want.size(), 0xCDCDCDCDu);
    CHECK(!check(got, want, 0xA5A5A5A5u, "write", reason));

    // a short read is a failure too
    got.assign(want.begin(), want.end() - 1);
    CHECK(!check(got, want, 0u, "copy", reason));

    if (n_fail == 0) {
        fprintf(stderr, "test-cuda-p2p-probe: ok\n");
    }
    return n_fail == 0 ? 0 : 1;
}

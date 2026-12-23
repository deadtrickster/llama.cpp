#pragma once

// [p2p-probe] host side of the peer link probe, no CUDA here so the CPU tests can include it

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace ggml_cuda_p2p {

// a word every probe pass can tell from its neighbours, its seed and from the 0xCD fill
inline uint32_t probe_word(uint32_t i, uint32_t seed) {
    uint32_t x = (i + 1u) * 2654435761u ^ seed;
    x ^= x >> 16;
    x *= 0x7feb352du;
    return x ^ (x >> 15);
}

inline void fill(std::vector<uint32_t> & buf, uint32_t seed) {
    for (uint32_t i = 0; i < (uint32_t) buf.size(); ++i) {
        buf[i] = probe_word(i, seed);
    }
}

// whether got == want ^ mask everywhere; a mismatch is described in reason
inline bool check(const std::vector<uint32_t> & got, const std::vector<uint32_t> & want, uint32_t mask,
        const char * stage, std::string & reason) {
    size_t bad = 0, first = 0;
    for (size_t i = 0; i < got.size() && i < want.size(); ++i) {
        if (got[i] != (want[i] ^ mask)) {
            first = bad == 0 ? i : first;
            ++bad;
        }
    }
    if (got.size() != want.size()) {
        bad += got.size() > want.size() ? got.size() - want.size() : want.size() - got.size();
    }
    if (bad == 0) {
        return true;
    }
    char msg[192];
    snprintf(msg, sizeof(msg), "%s: %zu of %zu words differ, the first at %zu (0x%08x, expected 0x%08x)", stage, bad,
            want.size(), first, first < got.size() ? got[first] : 0u,
            first < want.size() ? (want[first] ^ mask) : 0u);
    reason = msg;
    return false;
}

} // namespace ggml_cuda_p2p

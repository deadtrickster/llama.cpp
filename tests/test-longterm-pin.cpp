// [longterm-pin] the io_uring long-term pin used for pinned host buffers: it pins, the kernel counts the pages, and
// unpinning gives them back

#include "../ggml/src/ggml-cuda/longterm-pin.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>

static long vm_pin_kib() {
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmPin:", 0) == 0) {
            return atol(line.c_str() + 6);
        }
    }
    return -1;
}

int main() {
#if !defined(__linux__)
    fprintf(stderr, "test-longterm-pin: not Linux, skipped\n");
    return 0;
#else
    const size_t size = 24ull << 20; // three ranges
    void * buf = nullptr;
    if (posix_memalign(&buf, 4096, size) != 0) {
        return 1;
    }
    memset(buf, 1, size);

    const long before = vm_pin_kib();
    ggml_longterm_pin pin;
    if (!pin.pin(buf, size)) {
        // a sandbox without io_uring, or a memlock limit under 24 MiB: the caller then keeps the buffer as it was
        fprintf(stderr, "test-longterm-pin: io_uring or RLIMIT_MEMLOCK refused the pin, skipped\n");
        free(buf);
        return 0;
    }
    const long pinned = vm_pin_kib();
    int fail = 0;
    if (pin.rings.size() != 1 || pin.bytes != size) {
        fprintf(stderr, "unexpected pin state: %zu rings, %zu bytes\n", pin.rings.size(), pin.bytes);
        fail++;
    }
    if (before >= 0 && pinned - before < (long) (size >> 10)) {
        fprintf(stderr, "VmPin grew by %ld KiB, expected %zu\n", pinned - before, size >> 10);
        fail++;
    }
    // the pinned pages stay usable
    ((char *) buf)[size - 1] = 7;

    pin.unpin();
    const long after = vm_pin_kib();
    if (before >= 0 && after != before) {
        fprintf(stderr, "VmPin %ld KiB after unpin, %ld before\n", after, before);
        fail++;
    }
    if (pin.pin(nullptr, 0)) {
        fprintf(stderr, "an empty range pinned\n");
        fail++;
    }
    free(buf);
    if (fail == 0) {
        fprintf(stderr, "test-longterm-pin: ok (VmPin %ld -> %ld -> %ld KiB)\n", before, pinned, after);
    }
    return fail == 0 ? 0 : 1;
#endif
}

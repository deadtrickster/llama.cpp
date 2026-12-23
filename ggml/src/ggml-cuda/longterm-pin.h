#pragma once

// [longterm-pin] pages registered as io_uring fixed buffers are pinned long term (FOLL_LONGTERM): the kernel moves
// them out of movable zones once and then never migrates or compacts them. amdgpu evicts every user queue while a
// page the GPU maps is moved, so on ROCm a pinned host buffer that compaction moves costs a stall per move.
// Plain C++ on purpose, so the CPU tests can include it.

#include <cstddef>
#include <vector>

#if defined(__linux__)
#include <linux/io_uring.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>
#endif

struct ggml_longterm_pin {
    std::vector<int> rings; // one io_uring per up to 16384 ranges, see pin()
    size_t           bytes = 0;

    // false when io_uring is unavailable (seccomp, an old kernel) or RLIMIT_MEMLOCK refuses the bytes
    bool pin(void * data, size_t size) {
#if defined(__linux__) && defined(SYS_io_uring_setup) && defined(SYS_io_uring_register)
        unpin();
        if (data == nullptr || size == 0) {
            return false;
        }
        // ranges of 8 MiB keep each pinning step short; a ring takes at most 16384 of them
        constexpr size_t range = 8ull << 20;
        constexpr size_t per_ring = 16384;
        std::vector<iovec> iov;
        for (size_t off = 0; off < size; off += range) {
            iov.push_back({ (char *) data + off, off + range < size ? range : size - off });
        }
        for (size_t i = 0; i < iov.size(); i += per_ring) {
            io_uring_params params = {};
            const int ring = (int) syscall(SYS_io_uring_setup, 1, &params);
            if (ring < 0) {
                unpin();
                return false;
            }
            const unsigned n = (unsigned) (iov.size() - i < per_ring ? iov.size() - i : per_ring);
            if (syscall(SYS_io_uring_register, ring, IORING_REGISTER_BUFFERS, iov.data() + i, n) != 0) {
                close(ring);
                unpin();
                return false;
            }
            rings.push_back(ring);
        }
        bytes = size;
        return true;
#else
        (void) data;
        (void) size;
        return false;
#endif
    }

    void unpin() {
#if defined(__linux__) && defined(SYS_io_uring_register)
        for (const int ring : rings) {
            (void) syscall(SYS_io_uring_register, ring, IORING_UNREGISTER_BUFFERS, nullptr, 0);
            close(ring);
        }
#endif
        rings.clear();
        bytes = 0;
    }

    ggml_longterm_pin() = default;
    ggml_longterm_pin(const ggml_longterm_pin &) = delete;
    ggml_longterm_pin & operator=(const ggml_longterm_pin &) = delete;
    ggml_longterm_pin(ggml_longterm_pin && o) noexcept : rings(std::move(o.rings)), bytes(o.bytes) { o.rings.clear(); o.bytes = 0; }
    ~ggml_longterm_pin() { unpin(); }
};

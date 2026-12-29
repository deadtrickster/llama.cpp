#pragma once

// A minimal io_uring over the raw syscalls and the kernel's uapi header: setup, the two mapped rings, SQE
// preparation, one enter call and CQE iteration. liburing is not installed on the boxes that build or run this
// (no headers anywhere, the shared library only on one halo), and the sidecar needs a few dozen lines of it.

#include <linux/io_uring.h>

#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstring>

#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace cache_uring {

inline int sys_setup(unsigned entries, io_uring_params * p) {
    return (int) ::syscall(__NR_io_uring_setup, entries, p);
}

inline int sys_enter(int fd, unsigned to_submit, unsigned min_complete, unsigned flags, const void * arg,
                     size_t argsz) {
    return (int) ::syscall(__NR_io_uring_enter, fd, to_submit, min_complete, flags, arg, argsz);
}

inline int sys_register(int fd, unsigned op, const void * arg, unsigned nr) {
    return (int) ::syscall(__NR_io_uring_register, fd, op, arg, nr);
}

struct ring {
    int fd = -1;

    // submission ring
    unsigned *      sq_head  = nullptr;
    unsigned *      sq_tail  = nullptr;
    unsigned *      sq_mask  = nullptr;
    unsigned *      sq_array = nullptr;
    unsigned *      sq_flags = nullptr;
    io_uring_sqe *  sqes     = nullptr;
    unsigned        sq_entries = 0;
    unsigned        sq_local_tail = 0;   // prepared, not yet published
    unsigned        sq_published  = 0;   // published, not yet consumed by an enter

    // completion ring
    unsigned *      cq_head = nullptr;
    unsigned *      cq_tail = nullptr;
    unsigned *      cq_mask = nullptr;
    io_uring_cqe *  cqes    = nullptr;
    unsigned        cq_entries = 0;

    void *  sq_map = nullptr;
    size_t  sq_map_sz = 0;
    void *  cq_map = nullptr;
    size_t  cq_map_sz = 0;
    void *  sqe_map = nullptr;
    size_t  sqe_map_sz = 0;
    unsigned setup_flags = 0;

    // 0 or -errno. `flags` are IORING_SETUP_*; a kernel that refuses them is asked again without the optional ones
    int init(unsigned entries, unsigned cq_size, unsigned flags) {
        io_uring_params p;
        std::memset(&p, 0, sizeof(p));
        p.flags = flags | IORING_SETUP_CQSIZE;
        p.cq_entries = cq_size;

        fd = sys_setup(entries, &p);
        if (fd < 0 && errno == EINVAL) {
            std::memset(&p, 0, sizeof(p));
            p.flags      = IORING_SETUP_CQSIZE;
            p.cq_entries = cq_size;
            fd = sys_setup(entries, &p);
        }
        if (fd < 0) {
            return -errno;
        }
        setup_flags = p.flags;

        sq_map_sz = p.sq_off.array + p.sq_entries * sizeof(unsigned);
        cq_map_sz = p.cq_off.cqes + p.cq_entries * sizeof(io_uring_cqe);
        const bool single = (p.features & IORING_FEAT_SINGLE_MMAP) != 0;
        if (single) {
            sq_map_sz = cq_map_sz = sq_map_sz > cq_map_sz ? sq_map_sz : cq_map_sz;
        }

        sq_map = ::mmap(nullptr, sq_map_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQ_RING);
        if (sq_map == MAP_FAILED) {
            const int e = errno;
            sq_map = nullptr;
            close_ring();
            return -e;
        }
        if (single) {
            cq_map = sq_map;
        } else {
            cq_map = ::mmap(nullptr, cq_map_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd,
                            IORING_OFF_CQ_RING);
            if (cq_map == MAP_FAILED) {
                const int e = errno;
                cq_map = nullptr;
                close_ring();
                return -e;
            }
        }
        sqe_map_sz = p.sq_entries * sizeof(io_uring_sqe);
        sqe_map = ::mmap(nullptr, sqe_map_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQES);
        if (sqe_map == MAP_FAILED) {
            const int e = errno;
            sqe_map = nullptr;
            close_ring();
            return -e;
        }

        char * sq = static_cast<char *>(sq_map);
        sq_head    = reinterpret_cast<unsigned *>(sq + p.sq_off.head);
        sq_tail    = reinterpret_cast<unsigned *>(sq + p.sq_off.tail);
        sq_mask    = reinterpret_cast<unsigned *>(sq + p.sq_off.ring_mask);
        sq_array   = reinterpret_cast<unsigned *>(sq + p.sq_off.array);
        sq_flags   = reinterpret_cast<unsigned *>(sq + p.sq_off.flags);
        sq_entries = p.sq_entries;
        sqes       = static_cast<io_uring_sqe *>(sqe_map);

        char * cq  = static_cast<char *>(cq_map);
        cq_head    = reinterpret_cast<unsigned *>(cq + p.cq_off.head);
        cq_tail    = reinterpret_cast<unsigned *>(cq + p.cq_off.tail);
        cq_mask    = reinterpret_cast<unsigned *>(cq + p.cq_off.ring_mask);
        cqes       = reinterpret_cast<io_uring_cqe *>(cq + p.cq_off.cqes);
        cq_entries = p.cq_entries;

        // the array maps slot i to SQE i once: SQEs are used in ring order, so it never changes
        for (unsigned i = 0; i < sq_entries; ++i) {
            sq_array[i] = i;
        }
        sq_local_tail = *sq_tail;

        return 0;
    }

    void close_ring() {
        if (sqe_map) {
            ::munmap(sqe_map, sqe_map_sz);
            sqe_map = nullptr;
        }
        if (cq_map && cq_map != sq_map) {
            ::munmap(cq_map, cq_map_sz);
        }
        cq_map = nullptr;
        if (sq_map) {
            ::munmap(sq_map, sq_map_sz);
            sq_map = nullptr;
        }
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
    }

    unsigned sq_space() const {
        const unsigned head = __atomic_load_n(sq_head, __ATOMIC_ACQUIRE);
        return sq_entries - (sq_local_tail - head);
    }

    // a zeroed SQE, or nullptr when the ring is full (the caller submits and asks again)
    io_uring_sqe * get_sqe() {
        if (sq_space() == 0) {
            return nullptr;
        }
        io_uring_sqe * s = &sqes[sq_local_tail & *sq_mask];
        sq_local_tail++;
        std::memset(s, 0, sizeof(*s));
        return s;
    }

    unsigned flush() {
        const unsigned n = sq_local_tail - *sq_tail;
        if (n) {
            __atomic_store_n(sq_tail, sq_local_tail, __ATOMIC_RELEASE);
            sq_published += n;
        }
        return sq_published;
    }

    // submit what is prepared and wait for at least `wait_nr` completions. -errno on failure (EINTR is not one)
    int submit_and_wait(unsigned wait_nr) {
        const unsigned n     = flush();
        unsigned       flags = 0;
        if (wait_nr > 0 || (setup_flags & IORING_SETUP_DEFER_TASKRUN)) {
            flags |= IORING_ENTER_GETEVENTS;
        }
        const int r = sys_enter(fd, n, wait_nr, flags, nullptr, 0);
        if (r < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EBUSY) {
                return 0;
            }
            return -errno;
        }
        sq_published -= (unsigned) r <= sq_published ? (unsigned) r : sq_published;
        return r;
    }

    io_uring_cqe * peek_cqe() {
        const unsigned head = *cq_head;
        const unsigned tail = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
        if (head == tail) {
            return nullptr;
        }
        return &cqes[head & *cq_mask];
    }

    void cqe_seen() {
        __atomic_store_n(cq_head, *cq_head + 1, __ATOMIC_RELEASE);
    }
};

inline void prep_rw(io_uring_sqe * s, uint8_t op, int fd, const void * addr, unsigned len, uint64_t off) {
    s->opcode = op;
    s->fd     = fd;
    s->addr   = (uint64_t) (uintptr_t) addr;
    s->len    = len;
    s->off    = off;
}

} // namespace cache_uring

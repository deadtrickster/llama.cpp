#pragma once

// the subset of io_uring the O_DIRECT readers need, on the raw syscalls so no liburing is required

#if defined(__linux__) && __has_include(<linux/io_uring.h>)
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>

#define LLAMA_URING_SUPPORTED 1

struct llama_uring {
    int fd = -1;
    unsigned * sq_head = nullptr, * sq_tail = nullptr, * sq_mask = nullptr, * sq_array = nullptr;
    unsigned * cq_head = nullptr, * cq_tail = nullptr, * cq_mask = nullptr;
    io_uring_sqe * sqes = nullptr;
    io_uring_cqe * cqes = nullptr;
    void * sq_ptr = nullptr, * cq_ptr = nullptr;
    size_t sq_sz = 0, cq_sz = 0, sqes_sz = 0;
    unsigned entries = 0;

    llama_uring() = default;
    llama_uring(const llama_uring &) = delete;
    llama_uring & operator=(const llama_uring &) = delete;

    bool init(unsigned n) {
        io_uring_params prm;
        memset(&prm, 0, sizeof(prm));
        fd = (int) syscall(__NR_io_uring_setup, n, &prm);
        if (fd < 0) {
            fd = -1;
            return false;
        }
        entries = prm.sq_entries;
        sq_sz = prm.sq_off.array + prm.sq_entries*sizeof(unsigned);
        cq_sz = prm.cq_off.cqes + prm.cq_entries*sizeof(io_uring_cqe);
        const bool single = prm.features & IORING_FEAT_SINGLE_MMAP;
        if (single) {
            sq_sz = cq_sz = std::max(sq_sz, cq_sz);
        }
        sq_ptr = mmap(nullptr, sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQ_RING);
        if (sq_ptr == MAP_FAILED) {
            sq_ptr = nullptr;
            return false;
        }
        if (single) {
            cq_ptr = sq_ptr;
        } else {
            cq_ptr = mmap(nullptr, cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_CQ_RING);
            if (cq_ptr == MAP_FAILED) {
                cq_ptr = nullptr;
                return false;
            }
        }
        sqes_sz = prm.sq_entries*sizeof(io_uring_sqe);
        void * s = mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQES);
        if (s == MAP_FAILED) {
            return false;
        }
        sqes = (io_uring_sqe *) s;
        auto * sp = (uint8_t *) sq_ptr;
        auto * cp = (uint8_t *) cq_ptr;
        sq_head  = (unsigned *) (sp + prm.sq_off.head);
        sq_tail  = (unsigned *) (sp + prm.sq_off.tail);
        sq_mask  = (unsigned *) (sp + prm.sq_off.ring_mask);
        sq_array = (unsigned *) (sp + prm.sq_off.array);
        cq_head  = (unsigned *) (cp + prm.cq_off.head);
        cq_tail  = (unsigned *) (cp + prm.cq_off.tail);
        cq_mask  = (unsigned *) (cp + prm.cq_off.ring_mask);
        cqes     = (io_uring_cqe *) (cp + prm.cq_off.cqes);
        return true;
    }

    ~llama_uring() {
        if (sqes) {
            munmap(sqes, sqes_sz);
        }
        if (cq_ptr && cq_ptr != sq_ptr) {
            munmap(cq_ptr, cq_sz);
        }
        if (sq_ptr) {
            munmap(sq_ptr, sq_sz);
        }
        if (fd != -1) {
            close(fd);
        }
    }

    // queues one read; false when the submission ring is full
    bool prep_read(int file, void * buf, unsigned len, uint64_t off, uint64_t user) {
        const unsigned tail = *sq_tail;
        if (tail - __atomic_load_n(sq_head, __ATOMIC_ACQUIRE) >= entries) {
            return false;
        }
        const unsigned idx = tail & *sq_mask;
        io_uring_sqe * sqe = &sqes[idx];
        memset(sqe, 0, sizeof(*sqe));
        sqe->opcode    = IORING_OP_READ;
        sqe->fd        = file;
        sqe->addr      = (uint64_t) (uintptr_t) buf;
        sqe->len       = len;
        sqe->off       = off;
        sqe->user_data = user;
        sq_array[idx]  = idx;
        __atomic_store_n(sq_tail, tail + 1, __ATOMIC_RELEASE);
        return true;
    }

    int enter(unsigned to_submit, unsigned min_complete) {
        for (;;) {
            const long r = syscall(__NR_io_uring_enter, fd, to_submit, min_complete,
                    min_complete ? IORING_ENTER_GETEVENTS : 0, nullptr, 0);
            if (r < 0 && errno == EINTR) {
                continue;
            }
            return (int) r;
        }
    }
};
#endif

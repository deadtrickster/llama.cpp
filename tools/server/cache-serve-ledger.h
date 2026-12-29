#pragma once

// The seam between the data thread and the ledger thread (segment-ledger.md), both fixed at start: read-pin events
// go data -> ledger through an SPSC ring (full = dropped and counted, the read goes on), and the ledger's snapshot
// comes back through a triple buffer the data thread reads without a lock.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace cache_ledger {

enum class event_kind : uint8_t {
    read_open  = 1,   // a range of a file is being served
    read_close = 2,   // ... and is not any more
    served_410 = 3,   // a range was refused because it is punched
};

struct event {
    event_kind kind = event_kind::read_open;
    uint8_t    dir  = 0;
    uint16_t   name_len = 0;
    uint32_t   conn = 0;
    uint64_t   off  = 0;
    uint64_t   len  = 0;
    char       name[208] = {};
};

template <typename T, size_t N>
class spsc_ring {
    static_assert((N & (N - 1)) == 0, "capacity is a power of two");

public:
    // producer only. false when full
    bool push(const T & v) {
        const uint32_t t = tail.load(std::memory_order_relaxed);
        if (t - head_cache == N) {
            head_cache = head.load(std::memory_order_acquire);
            if (t - head_cache == N) {
                return false;
            }
        }
        slots[t & (N - 1)] = v;
        tail.store(t + 1, std::memory_order_release);
        return true;
    }

    // consumer only. false when empty
    bool pop(T & out) {
        const uint32_t h = head.load(std::memory_order_relaxed);
        if (h == tail_cache) {
            tail_cache = tail.load(std::memory_order_acquire);
            if (h == tail_cache) {
                return false;
            }
        }
        out = slots[h & (N - 1)];
        head.store(h + 1, std::memory_order_release);
        return true;
    }

private:
    alignas(64) std::atomic<uint32_t> head{0};
    uint32_t tail_cache = 0;   // consumer's view of tail
    alignas(64) std::atomic<uint32_t> tail{0};
    uint32_t head_cache = 0;   // producer's view of head
    alignas(64) T slots[N];
};

// what the data thread may read of the ledger. The stub publishes counters; the member will publish its tables
// (or the offsets of its shared-memory file) here
struct snapshot {
    uint64_t generation    = 0;
    uint64_t commit_index  = 0;
    uint64_t pins_open     = 0;   // local read pins the ledger thread has seen and not seen closed
    uint64_t events_seen   = 0;
};

// one writer, one reader, no lock: three copies, a published index and a "fresh" bit
template <typename T>
class triple_buffer {
public:
    // writer: the copy to fill, then publish() it
    T & back() { return bufs[back_i]; }

    void publish() {
        const uint32_t prev = mid.exchange(back_i | FRESH, std::memory_order_acq_rel);
        back_i = prev & ~FRESH;
    }

    // reader: the newest published copy. Stable until the next call
    const T & read() {
        if (mid.load(std::memory_order_relaxed) & FRESH) {
            const uint32_t prev = mid.exchange(front_i, std::memory_order_acq_rel);
            front_i = prev & ~FRESH;
        }
        return bufs[front_i];
    }

private:
    static constexpr uint32_t FRESH = 4;
    T                     bufs[3];
    uint32_t              back_i  = 0;
    std::atomic<uint32_t> mid{1};
    uint32_t              front_i = 2;
};

} // namespace cache_ledger

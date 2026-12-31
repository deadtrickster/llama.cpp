#pragma once

// [pool-leg] the legacy device scratch pool, used where VMM is unavailable (HIP by default): a cache of device
// buffers handed out to temporary ops and returned when the op ends. The bytes it retains are bounded by the
// widest working set a step asks for, not by the sizes the run has seen:
// - requests are rounded up to 1/16 size classes, so small growth reuses the class it already has;
// - a request takes the smallest cached buffer that holds its class;
// - a buffer that must be allocated first gives every cached buffer back (a larger one would have been reused),
//   so the cache is empty whenever the live set grows and cached bytes never exceed a step's peak live bytes;
// - a cached buffer is released to the device only when a larger class arrives, and only the captured graphs
//   whose capture named it are dropped first (note_use records those); there is no slot count and no wipe of every
//   graph of the context;
// - while a capture is open nothing is released to the device: releases wait in pending and flush when it closes.
// Plain C++ so the CPU tests can include it; the CUDA/HIP side supplies the runtime in ggml-cuda.cu.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

struct ggml_cuda_leg_pool_runtime {
    virtual ~ggml_cuda_leg_pool_runtime() = default;

    // device memory; nullptr when the device refuses (the pool flushes its cache and retries once)
    virtual void * device_malloc(size_t size) = 0;
    virtual void   device_free(void * ptr, size_t size) = 0;

    // a buffer is about to be given back to the device: drop the captured graphs that name it first
    virtual void on_released(void * ptr, size_t size) = 0;

    // the pool passed, or reused, a buffer: a capture in progress names it now
    virtual void note_use(void * ptr) { (void) ptr; }

    // a graph capture is open: the pool may not free to the device until it closes
    virtual bool capturing() const { return false; }

    // the device refused an allocation: before the retry the device must be idle and the error cleared
    virtual void prepare_retry() = 0;

    // the device refused a buffer that is still needed
    virtual void out_of_memory(size_t size) = 0;
};

struct ggml_cuda_leg_pool {
    struct buffer {
        void * ptr  = nullptr;
        size_t size = 0; // the size class the buffer was made for
    };

    ggml_cuda_leg_pool_runtime & rt;

    std::vector<buffer> cached;  // buffers held for reuse
    std::vector<buffer> pending; // released while a capture was open, waiting for it to close
    size_t cached_bytes  = 0;
    size_t pending_bytes = 0;
    size_t peak_cached_bytes = 0;

    // counters, for logs and tests
    size_t n_alloc = 0;
    size_t n_reused = 0;
    size_t n_released = 0;

    static constexpr size_t min_class   = 256;
    static constexpr int    class_shift = 4; // 1/16 granularity: a class is at most 6.25% over its request

    static size_t size_class(size_t size) {
        if (size <= min_class) {
            return min_class;
        }
        int msb = 0;
        for (size_t v = size; v > 1; v >>= 1) {
            ++msb;
        }
        if (msb <= class_shift) {
            return min_class;
        }
        const size_t gran = size_t(1) << (msb - class_shift);
        return (size + gran - 1) & ~(gran - 1);
    }

    explicit ggml_cuda_leg_pool(ggml_cuda_leg_pool_runtime & rt) : rt(rt) {
    }

    // frees every buffer the pool holds; graphs naming them go with the notify (a destroyed context passes false)
    void clear(bool notify) {
        auto drop = [&](std::vector<buffer> & v, size_t & bytes) {
            for (buffer & b : v) {
                if (notify) {
                    rt.on_released(b.ptr, b.size);
                }
                rt.device_free(b.ptr, b.size);
                n_released++;
            }
            v.clear();
            bytes = 0;
        };
        drop(cached, cached_bytes);
        drop(pending, pending_bytes);
    }

    // the capture that kept a buffer from the device has closed: give the waiting buffers back
    void flush() {
        for (buffer & b : pending) {
            rt.on_released(b.ptr, b.size);
            rt.device_free(b.ptr, b.size);
        }
        pending_bytes = 0;
        pending.clear();
    }

    void release_one(const buffer & b) {
        cached_bytes -= b.size;
        n_released++;
        if (rt.capturing()) {
            pending.push_back(b);
            pending_bytes += b.size;
            return;
        }
        // a capture that named the buffer cannot run again on it: it goes before the device free
        rt.on_released(b.ptr, b.size);
        rt.device_free(b.ptr, b.size);
    }

    void release_cached() {
        for (const buffer & b : cached) {
            release_one(b);
        }
        cached.clear();
    }

    void * alloc(size_t size, size_t * actual_size) {
        if (size == 0) {
            size = 1;
        }
        const size_t cls = size_class(size);

        // the smallest cached buffer that holds the class
        size_t best  = 0;
        size_t ibest = cached.size();
        for (size_t i = 0; i < cached.size(); ++i) {
            if (cached[i].size >= cls && (ibest == cached.size() || cached[i].size < best)) {
                best  = cached[i].size;
                ibest = i;
            }
        }
        if (ibest != cached.size()) {
            void * ptr = cached[ibest].ptr;
            const size_t sz = cached[ibest].size;
            cached[ibest] = cached.back();
            cached.pop_back();
            cached_bytes -= sz;
            *actual_size = sz;
            n_reused++;
            rt.note_use(ptr);
            return ptr;
        }

        // nothing cached holds the class: a larger cached buffer would have been taken, so every cached one is
        // smaller and cannot serve this class again. give them back before asking the device
        release_cached();

        void * ptr = rt.device_malloc(cls);
        if (ptr == nullptr) {
            if (!rt.capturing()) {
                flush();
            }
            rt.prepare_retry();
            ptr = rt.device_malloc(cls);
            if (ptr == nullptr) {
                rt.out_of_memory(cls);
            }
        }
        *actual_size = cls;
        n_alloc++;
        rt.note_use(ptr);
        return ptr;
    }

    void free(void * ptr, size_t size) {
        if (ptr == nullptr) {
            return;
        }
        rt.note_use(ptr);
        cached.push_back({ ptr, size });
        cached_bytes += size;
        peak_cached_bytes = std::max(peak_cached_bytes, cached_bytes);
    }
};

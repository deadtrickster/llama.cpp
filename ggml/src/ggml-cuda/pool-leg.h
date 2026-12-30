#pragma once

// [pool-leg] the legacy device scratch pool, used where VMM is unavailable (HIP by default): a cache of device
// buffers handed out to temporary ops and returned to the pool when the op ends. Plain C++ so the CPU tests can
// include it; the CUDA/HIP side supplies the runtime through ggml_cuda_leg_pool_runtime.

#include <cstddef>
#include <cstdint>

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
    static constexpr int max_buffers = 256;

    struct buffer {
        void * ptr  = nullptr;
        size_t size = 0;
    };

    ggml_cuda_leg_pool_runtime & rt;

    buffer buffer_pool[max_buffers] = {};

    // counters, for logs and tests
    size_t n_alloc = 0;
    size_t n_reused = 0;
    size_t n_released = 0;

    explicit ggml_cuda_leg_pool(ggml_cuda_leg_pool_runtime & rt) : rt(rt) {
    }

    // frees every cached buffer; graphs naming them go with the notify (a destroyed context passes false)
    void clear(bool notify) {
        for (int i = 0; i < max_buffers; ++i) {
            buffer & b = buffer_pool[i];
            if (b.ptr == nullptr) {
                continue;
            }
            if (notify) {
                rt.on_released(b.ptr, b.size);
            }
            rt.device_free(b.ptr, b.size);
            b.ptr  = nullptr;
            b.size = 0;
            n_released++;
        }
    }

    void * alloc(size_t size, size_t * actual_size) {
        size_t best_diff = 1ull << 36;
        int ibest = -1;
        for (int i = 0; i < max_buffers; ++i) {
            buffer & b = buffer_pool[i];
            if (b.ptr != nullptr && b.size >= size) {
                const size_t diff = b.size - size;
                if (diff < best_diff) {
                    best_diff = diff;
                    ibest = i;
                    if (diff == 0) {
                        break;
                    }
                }
            }
        }
        if (ibest >= 0) {
            buffer & b = buffer_pool[ibest];
            void * ptr = b.ptr;
            *actual_size = b.size;
            b.ptr = nullptr;
            b.size = 0;
            n_reused++;
            rt.note_use(ptr);
            return ptr;
        }

        size_t look_ahead_size = (size_t) (1.05 * size);
        look_ahead_size = 256 * ((look_ahead_size + 255) / 256);
        void * ptr = rt.device_malloc(look_ahead_size);
        if (ptr == nullptr) {
            clear(true);
            rt.prepare_retry();
            ptr = rt.device_malloc(look_ahead_size);
            if (ptr == nullptr) {
                rt.out_of_memory(look_ahead_size);
            }
        }
        *actual_size = look_ahead_size;
        n_alloc++;
        rt.note_use(ptr);
        return ptr;
    }

    void free(void * ptr, size_t size) {
        if (ptr == nullptr) {
            return;
        }
        rt.note_use(ptr);
        for (int i = 0; i < max_buffers; ++i) {
            buffer & b = buffer_pool[i];
            if (b.ptr == nullptr) {
                b.ptr = ptr;
                b.size = size;
                return;
            }
        }
        rt.on_released(ptr, size);
        rt.device_free(ptr, size);
        n_released++;
    }
};

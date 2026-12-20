#include "batch-copy.cuh"
#include "common-context.cuh"
#include "common-math.cuh"
#include "ggml-cpp.h"

#include <algorithm>
#include <climits>
#include <cstdlib>
#include <map>
#include <mutex>

#if !defined(GGML_USE_MUSA)
struct ggml_cuda_batch_copy_descriptor {
    const unsigned char * src;
    unsigned char * dst;
    size_t size;
};

static __global__ void ggml_cuda_batch_copy_kernel(const ggml_cuda_batch_copy_descriptor * copies, size_t count) {
    // Blocks along y cooperate on each descriptor.
    const size_t index = blockIdx.x;
    if (index >= count) {
        return;
    }
    const size_t first = (size_t) blockIdx.y * blockDim.x + threadIdx.x;
    const size_t stride = (size_t) gridDim.y * blockDim.x;
    const auto copy = copies[index];
    // Use 16-, 8-, 4-, or 2-byte copies when both pointers meet that alignment; threads copy separate chunks.
    const uintptr_t alignment = (uintptr_t) copy.src | (uintptr_t) copy.dst;
    size_t tail = 0;
    if (alignment % 16 == 0) {
        for (size_t i = first; i < copy.size / 16; i += stride) {
            ggml_cuda_memcpy_1<16>(copy.dst + 16*i, copy.src + 16*i);
        }
        tail = copy.size / 16 * 16;
    } else if (alignment % 8 == 0) {
        for (size_t i = first; i < copy.size / 8; i += stride) {
            ggml_cuda_memcpy_1<8>(copy.dst + 8*i, copy.src + 8*i);
        }
        tail = copy.size / 8 * 8;
    } else if (alignment % 4 == 0) {
        for (size_t i = first; i < copy.size / 4; i += stride) {
            ggml_cuda_memcpy_1<4>(copy.dst + 4*i, copy.src + 4*i);
        }
        tail = copy.size / 4 * 4;
    } else if (alignment % 2 == 0) {
        for (size_t i = first; i < copy.size / 2; i += stride) {
            ggml_cuda_memcpy_1<2>(copy.dst + 2*i, copy.src + 2*i);
        }
        tail = copy.size / 2 * 2;
    }
    // Copy trailing bytes, or the entire range when no wider alignment is available.
    for (size_t i = tail + first; i < copy.size; i += stride) {
        ggml_cuda_memcpy_1<1>(copy.dst + i, copy.src + i);
    }
}

#endif // !defined(GGML_USE_MUSA)

// host ranges pinned through ggml_cuda_pin_host, with their device mapping: a copy into one of them needs no
// registration of its own
namespace {
struct ggml_cuda_pinned_range {
    size_t          size;
    unsigned char * dev;
};
std::mutex                                  g_pinned_mtx;
std::map<uintptr_t, ggml_cuda_pinned_range> g_pinned;
}

bool ggml_cuda_pin_host(void * host, size_t size) {
#if defined(GGML_USE_MUSA)
    GGML_UNUSED(host);
    GGML_UNUSED(size);
    return false;
#else
    if (cudaHostRegister(host, size, cudaHostRegisterPortable | cudaHostRegisterMapped) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    void * dev = nullptr;
    if (cudaHostGetDevicePointer(&dev, host, 0) != cudaSuccess || dev == nullptr) {
        (void) cudaGetLastError();
        (void) cudaHostUnregister(host);
        (void) cudaGetLastError();
        return false;
    }
    std::lock_guard<std::mutex> lk(g_pinned_mtx);
    g_pinned[(uintptr_t) host] = { size, (unsigned char *) dev };
    return true;
#endif
}

void ggml_cuda_unpin_host(void * host) {
    {
        std::lock_guard<std::mutex> lk(g_pinned_mtx);
        if (g_pinned.erase((uintptr_t) host) == 0) {
            return;
        }
    }
#if !defined(GGML_USE_MUSA)
    if (cudaHostUnregister(host) != cudaSuccess) {
        (void) cudaGetLastError();
    }
#endif
}

// the device address of [begin, end) when one pinned range holds all of it, else nullptr
static unsigned char * ggml_cuda_pinned_device_ptr(uintptr_t begin, uintptr_t end) {
    std::lock_guard<std::mutex> lk(g_pinned_mtx);
    auto it = g_pinned.upper_bound(begin);
    if (it == g_pinned.begin()) {
        return nullptr;
    }
    --it;
    if (end > it->first + it->second.size) {
        return nullptr;
    }
    return it->second.dev + (begin - it->first);
}

#if defined(GGML_USE_HIP)
static bool ggml_hip_d2h_batch_enabled() {
    static const bool enabled = [] {
        const char * v = std::getenv("GGML_HIP_D2H_BATCH");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return enabled;
}

// device-to-host reads into one pinned range as a single kernel: per-copy DMA runs at 12-30 GB/s for 64-256 KiB
// copies on gfx1151, the kernel at ~100 GB/s. Descriptors live in mapped host memory, owned per thread
static bool ggml_hip_get_tensor_n_pinned(int device, const ggml_tensor * const * tensors, void * const * data,
        const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    uintptr_t begin = UINTPTR_MAX;
    uintptr_t end   = 0;
    size_t    n     = 0;
    for (size_t i = 0; i < n_tensors; ++i) {
        if (sizes[i] == 0) {
            continue;
        }
        begin = std::min(begin, (uintptr_t) data[i]);
        end   = std::max(end, (uintptr_t) data[i] + sizes[i]);
        n++;
    }
    if (n == 0) {
        return true;
    }
    if (n > INT_MAX) {
        return false;
    }
    unsigned char * dev = ggml_cuda_pinned_device_ptr(begin, end);
    if (dev == nullptr) {
        return false;
    }

    struct host_descs {
        ggml_cuda_batch_copy_descriptor * host = nullptr;
        ggml_cuda_batch_copy_descriptor * dev  = nullptr;
        size_t                            cap  = 0;
    };
    static thread_local host_descs descs;
    if (descs.cap < n) {
        if (descs.host) {
            (void) cudaFreeHost(descs.host);
            descs = {};
        }
        const size_t cap = std::max<size_t>(n, 4096);
        void * h = nullptr;
        if (cudaHostAlloc(&h, cap * sizeof(ggml_cuda_batch_copy_descriptor), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        void * d = nullptr;
        if (cudaHostGetDevicePointer(&d, h, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            (void) cudaFreeHost(h);
            return false;
        }
        descs = { (ggml_cuda_batch_copy_descriptor *) h, (ggml_cuda_batch_copy_descriptor *) d, cap };
    }

    size_t k = 0;
    for (size_t i = 0; i < n_tensors; ++i) {
        if (sizes[i] == 0) {
            continue;
        }
        descs.host[k++] = { (const unsigned char *) tensors[i]->data + offsets[i], dev + ((uintptr_t) data[i] - begin), sizes[i] };
    }

    const int    threads = 256;
    const size_t nsm     = ggml_cuda_info().devices[device].nsm;
    const size_t blocks_per_copy = std::min<size_t>(UINT16_MAX, std::max<size_t>(1, (8*nsm + n - 1) / n));
    const dim3   blocks((unsigned int) n, (unsigned int) blocks_per_copy);
    ggml_cuda_batch_copy_kernel<<<blocks, threads, 0, cudaStreamPerThread>>>(descs.dev, n);
    CUDA_CHECK(cudaGetLastError());
    // the descriptors are reused by this thread's next call, and the caller reads the bytes after the return
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    return true;
}
#endif // GGML_USE_HIP

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// GGML_CUDA_BATCH_COPY_REUSE=1: a span already pinned through ggml_cuda_pin_host is used as is, a span that is not
// skips the batch path instead of registering per call (53-124 ms/GiB on, 200-390 off), and the descriptor
// buffers are kept per thread. Default 0: register per call and allocate descriptors per call
static bool ggml_cuda_batch_copy_reuse() {
    static const bool on = [] {
        const char * v = std::getenv("GGML_CUDA_BATCH_COPY_REUSE");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
}

struct ggml_cuda_batch_copy_mapping {
    void * host = nullptr;
    unsigned char * device = nullptr;
    bool owned = true;

    // borrow a registration made elsewhere; the destructor leaves it alone
    ggml_cuda_batch_copy_mapping(void * host, unsigned char * device) : host(host), device(device), owned(false) {}

    ggml_cuda_batch_copy_mapping(void * host, size_t size) {
        const cudaError_t err = cudaHostRegister(host, size, cudaHostRegisterMapped | cudaHostRegisterPortable);
        if (err != cudaSuccess) {
            (void) cudaGetLastError();
            GGML_LOG_DEBUG("%s: failed to register %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
            return;
        }
        this->host = host;
        if (cudaHostGetDevicePointer((void **) &device, host, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            device = nullptr;
            return;
        }
    }

    ggml_cuda_batch_copy_mapping(const ggml_cuda_batch_copy_mapping &) = delete;
    ggml_cuda_batch_copy_mapping & operator=(const ggml_cuda_batch_copy_mapping &) = delete;

    ~ggml_cuda_batch_copy_mapping() {
        if (host && owned) {
            // Release only the registration acquired by this object.
            CUDA_CHECK(cudaHostUnregister(host));
        }
    }
};
#endif

static bool ggml_cuda_copy_tensor_n(int device, cudaMemcpyKind direction,
        const ggml_tensor * const * tensors, const void * const * data, const size_t * offsets,
        const size_t * sizes, size_t n_tensors) {
#if defined(GGML_USE_HIP)
    if (direction == cudaMemcpyDeviceToHost && ggml_hip_d2h_batch_enabled()) {
        return ggml_hip_get_tensor_n_pinned(device, tensors, const_cast<void * const *>(data), offsets, sizes, n_tensors);
    }
#endif
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(device);
    GGML_UNUSED(direction);
    GGML_UNUSED(tensors);
    GGML_UNUSED(data);
    GGML_UNUSED(offsets);
    GGML_UNUSED(sizes);
    GGML_UNUSED(n_tensors);
    return false;
#else
    const bool to_host = direction == cudaMemcpyDeviceToHost;
    // Provisional dispatch values based on experiments.
    constexpr size_t min_batch_reads = 128;
    constexpr size_t max_kernel_read_bytes = 128 * 1024;
    // Collect destination ranges; repeated sources are allowed.
    std::vector<std::pair<uintptr_t, uintptr_t>> ranges;
    ranges.reserve(n_tensors);
    size_t payload_bytes = 0;
    uintptr_t begin = UINTPTR_MAX;
    uintptr_t end = 0;
    // Number of non-empty reads whose size is at most max_kernel_read_bytes.
    size_t n_reads_small = 0;
    for (size_t i = 0; i < n_tensors; ++i) {
        if (sizes[i] == 0) {
            continue;
        }
        const uintptr_t address = (uintptr_t) data[i];
        GGML_ASSERT(address <= UINTPTR_MAX - sizes[i]);
        GGML_ASSERT(payload_bytes <= SIZE_MAX - sizes[i]);
        payload_bytes += sizes[i];
        n_reads_small += sizes[i] <= max_kernel_read_bytes;
        begin = std::min(begin, address);
        end = std::max(end, address + sizes[i]);
        const uintptr_t destination = to_host ? address : (uintptr_t) tensors[i]->data + offsets[i];
        GGML_ASSERT(destination <= UINTPTR_MAX - sizes[i]);
        ranges.emplace_back(destination, destination + sizes[i]);
    }
    if (ranges.empty()) {
        return true;
    }
    // Total number of non-empty reads.
    const size_t n_reads = ranges.size();
    if (n_reads > SIZE_MAX / sizeof(ggml_cuda_batch_copy_descriptor) || n_reads > INT_MAX) {
        return false;
    }
    if (n_reads < 2 || (n_reads < min_batch_reads && n_reads_small == n_reads)) {
        return false;
    }
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i) {
        // Preserve the ordered copy path when destinations overlap.
        if (ranges[i].first < ranges[i - 1].second) {
            return false;
        }
    }
    // Limit gaps in the CPU span without underflow when sources overlap.
    if (end - begin > payload_bytes && end - begin - payload_bytes > payload_bytes) {
        return false;
    }
    const bool reuse = ggml_cuda_batch_copy_reuse();
    unsigned char * pinned_dev = reuse ? ggml_cuda_pinned_device_ptr(begin, end) : nullptr;
    if (reuse && !pinned_dev) {
        return false;
    }
    // Register and map the CPU span for direct kernel access, or borrow the pinned range that holds it.
    ggml_cuda_batch_copy_mapping mapping = pinned_dev
        ? ggml_cuda_batch_copy_mapping((void *) begin, pinned_dev)
        : ggml_cuda_batch_copy_mapping((void *) begin, end - begin);
    if (!mapping.host) {
        return false;
    }
    // Reads selected for the kernel; zero means all reads use DMA.
    size_t n_reads_kernel = mapping.device && n_reads_small >= min_batch_reads ? n_reads_small : 0;
    // Keep descriptor storage alive until the final stream synchronization.
    constexpr size_t max_batch_descriptors = 128 * 1024;
    const size_t bytes = std::min(n_reads_kernel, max_batch_descriptors) * sizeof(ggml_cuda_batch_copy_descriptor);
    const auto host_type = ggml_backend_cuda_host_buffer_type();
    ggml_backend_buffer_ptr descriptors_own;
    ggml_backend_buffer_ptr host_descriptors_own;
    ggml_backend_buffer_t descriptors = nullptr;
    ggml_backend_buffer_t host_descriptors = nullptr;
    if (n_reads_kernel && reuse) {
        // per thread and device; the stream sync at the end of every call frees them for the next
        thread_local ggml_backend_buffer_ptr keep_dev[GGML_CUDA_MAX_DEVICES];
        thread_local ggml_backend_buffer_ptr keep_host[GGML_CUDA_MAX_DEVICES];
        if (!keep_dev[device] || ggml_backend_buffer_get_size(keep_dev[device].get()) < bytes) {
            keep_dev[device].reset(ggml_backend_buft_alloc_buffer(ggml_backend_cuda_buffer_type(device), bytes));
        }
        if (!keep_host[device] || ggml_backend_buffer_get_size(keep_host[device].get()) < bytes) {
            keep_host[device].reset(ggml_backend_buft_alloc_buffer(host_type, bytes));
        }
        descriptors      = keep_dev[device].get();
        host_descriptors = keep_host[device].get();
    } else if (n_reads_kernel) {
        descriptors_own.reset(ggml_backend_buft_alloc_buffer(ggml_backend_cuda_buffer_type(device), bytes));
        host_descriptors_own.reset(ggml_backend_buft_alloc_buffer(host_type, bytes));
        descriptors      = descriptors_own.get();
        host_descriptors = host_descriptors_own.get();
    }
    if (!descriptors) {
        n_reads_kernel = 0;
    }
    if (!host_descriptors || ggml_backend_buffer_get_type(host_descriptors) != host_type) {
        n_reads_kernel = 0;
    }
    if (n_reads_kernel) {
        auto * copies = static_cast<ggml_cuda_batch_copy_descriptor *>(ggml_backend_buffer_get_base(host_descriptors));
        auto * device_copies = static_cast<ggml_cuda_batch_copy_descriptor *>(ggml_backend_buffer_get_base(descriptors));
        const int threads = 256;
        const size_t nsm = ggml_cuda_info().devices[device].nsm;
        size_t i = 0;
        for (size_t first = 0; first < n_reads_kernel; first += max_batch_descriptors) {
            const size_t n_batch = std::min(n_reads_kernel - first, max_batch_descriptors);
            size_t count = 0;
            for (; i < n_tensors && count < n_batch; ++i) {
                if (sizes[i] == 0 || sizes[i] > max_kernel_read_bytes) {
                    continue;
                }
                auto * host = mapping.device + ((uintptr_t) data[i] - begin);
                auto * tensor = (unsigned char *) tensors[i]->data + offsets[i];
                copies[count++] = {to_host ? tensor : host, to_host ? host : tensor, sizes[i]};
            }
            const size_t blocks_per_copy = std::min<size_t>(UINT16_MAX, std::max<size_t>(1, (nsm + n_batch - 1) / n_batch));
            const dim3 blocks((unsigned int) n_batch, (unsigned int) blocks_per_copy);
            // Stream ordering keeps each kernel ahead of the next descriptor overwrite.
            CUDA_CHECK(cudaMemcpyAsync(device_copies, copies, n_batch * sizeof(copies[0]), cudaMemcpyHostToDevice, cudaStreamPerThread));
            ggml_cuda_batch_copy_kernel<<<blocks, threads, 0, cudaStreamPerThread>>>(device_copies, n_batch);
            CUDA_CHECK(cudaGetLastError());
            if (first + n_batch < n_reads_kernel) {
                // Wait before refilling the pinned host descriptor buffer.
                CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
            }
        }
    }
    // Keep the CPU span pinned for DMA too; overlapping destinations already declined above.
    for (size_t i = 0; i < n_tensors; ++i) {
        if (sizes[i] && (!n_reads_kernel || sizes[i] > max_kernel_read_bytes)) {
            void * host = const_cast<void *>(data[i]);
            void * tensor = (char *) tensors[i]->data + offsets[i];
            CUDA_CHECK(cudaMemcpyAsync(to_host ? host : tensor, to_host ? tensor : host, sizes[i], direction, cudaStreamPerThread));
        }
    }
    // Wait for transfers before releasing the CPU mapping and descriptor buffers.
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    return true;
#endif
}

bool ggml_cuda_get_tensor_n(int device,
        const ggml_tensor * const * tensors, void * const * data, const size_t * offsets,
        const size_t * sizes, size_t n_tensors) {
    return ggml_cuda_copy_tensor_n(device, cudaMemcpyDeviceToHost, tensors, data, offsets, sizes, n_tensors);
}

bool ggml_cuda_set_tensor_n(int device,
        ggml_tensor * const * tensors, const void * const * data, const size_t * offsets,
        const size_t * sizes, size_t n_tensors) {
    return ggml_cuda_copy_tensor_n(device, cudaMemcpyHostToDevice, tensors, data, offsets, sizes, n_tensors);
}

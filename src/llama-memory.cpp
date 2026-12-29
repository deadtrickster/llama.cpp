#include "llama-memory.h"

#include "llama-ext.h"
#include "llama-impl.h"
#include "llama-io.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

llama_memory_status llama_memory_status_combine(llama_memory_status s0, llama_memory_status s1) {
    bool has_update = false;

    switch (s0) {
        case LLAMA_MEMORY_STATUS_SUCCESS:
            {
                has_update = true;
                break;
            }
        case LLAMA_MEMORY_STATUS_NO_UPDATE:
            {
                break;
            }
        case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
        case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
            {
                return s0;
            }
    }

    switch (s1) {
        case LLAMA_MEMORY_STATUS_SUCCESS:
            {
                has_update = true;
                break;
            }
        case LLAMA_MEMORY_STATUS_NO_UPDATE:
            {
                break;
            }
        case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
        case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
            {
                return s1;
            }
    }

    // if either status has an update, then the combined status has an update
    return has_update ? LLAMA_MEMORY_STATUS_SUCCESS : LLAMA_MEMORY_STATUS_NO_UPDATE;
}

bool llama_memory_status_is_fail(llama_memory_status status) {
    switch (status) {
        case LLAMA_MEMORY_STATUS_SUCCESS:
        case LLAMA_MEMORY_STATUS_NO_UPDATE:
            {
                return false;
            }
        case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
        case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
            {
                return true;
            }
    }

    return false;
}

//
// llama_memory_bufs
//

// a device whose interface can wrap host memory: the CPU, and CUDA/HIP, which keep the cap off for model loading
static bool ggml_backend_dev_get_props_has_host_ptr(ggml_backend_dev_t dev) {
    ggml_backend_dev_props props;
    ggml_backend_dev_get_props(dev, &props);
    const std::string n = ggml_backend_dev_name(dev);
    return props.caps.buffer_from_host_ptr || n.rfind("CUDA", 0) == 0 || n.rfind("ROCm", 0) == 0;
}

// [kv-memfd] LLAMA_KV_MEMFD=1: the memory's tensors live in a memfd mapping wrapped as the device's own buffer, so
// they can outlive this process once another one holds the fd. Off by default; a device that cannot wrap host
// memory keeps its normal allocation
static bool llama_kv_memfd_on() {
    static const bool on = [] {
        const char * e = std::getenv("LLAMA_KV_MEMFD");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
}

#if defined(__linux__)
// MemAvailable in bytes, or -1 when it cannot be read
static long long llama_kv_memfd_mem_available() {
    FILE * f = fopen("/proc/meminfo", "r");
    if (f == nullptr) {
        return -1;
    }
    char line[256];
    long long kib = -1;
    while (fgets(line, sizeof(line), f) != nullptr) {
        if (sscanf(line, "MemAvailable: %lld kB", &kib) == 1) {
            break;
        }
    }
    fclose(f);
    return kib < 0 ? -1 : kib * 1024;
}

// the box keeps this much after the mapping is populated; pinned pages cannot be reclaimed, so a box without swap
// thrashes on file pages instead of OOM-killing. LLAMA_KV_MEMFD_MARGIN_MIB, default 8192
static long long llama_kv_memfd_margin() {
    const char * e = std::getenv("LLAMA_KV_MEMFD_MARGIN_MIB");
    return (e != nullptr ? std::atoll(e) : 8192LL) * 1048576LL;
}
#endif

static ggml_backend_buffer_t llama_kv_memfd_alloc(ggml_context * ctx, ggml_backend_buffer_type_t buft, const char * name) {
#if defined(__linux__)
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    if (dev == nullptr && ggml_backend_buft_is_host(buft)) {
        dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);   // the plain host buffer type names no device
    }
    if (dev == nullptr) {
        LLAMA_LOG_WARN("%s: %s: no device behind %s\n", __func__, name, ggml_backend_buft_name(buft));
        return nullptr;
    }
    const size_t align = ggml_backend_buft_get_alignment(buft);
    size_t size = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
        if (t->view_src == nullptr) {   // views share their source's bytes
            size += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), align);
        }
    }
    if (size == 0) {
        return nullptr;
    }
    const size_t page = (size_t) sysconf(_SC_PAGESIZE);
    size = GGML_PAD(size, page);

    const long long avail0 = llama_kv_memfd_mem_available();
    if (avail0 < 0 || avail0 < (long long) size + llama_kv_memfd_margin()) {
        LLAMA_LOG_WARN("%s: %s: %.2f MiB would leave less than the margin of %.0f MiB (MemAvailable %.0f MiB)\n",
                       __func__, name, size / 1048576.0, llama_kv_memfd_margin() / 1048576.0, avail0 / 1048576.0);
        return nullptr;
    }

    const int fd = memfd_create(name, MFD_CLOEXEC);
    if (fd < 0) {
        LLAMA_LOG_WARN("%s: %s: memfd_create failed: %s\n", __func__, name, strerror(errno));
        return nullptr;
    }
    if (ftruncate(fd, (off_t) size) != 0) {
        LLAMA_LOG_WARN("%s: %s: ftruncate to %zu failed: %s\n", __func__, name, size, strerror(errno));
        close(fd);
        return nullptr;
    }
    void * ptr = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, 0);
    if (ptr == MAP_FAILED) {
        LLAMA_LOG_WARN("%s: %s: mmap of %zu failed: %s\n", __func__, name, size, strerror(errno));
        close(fd);
        return nullptr;
    }
    ggml_backend_buffer_t buf = ggml_backend_dev_get_props_has_host_ptr(dev) ?
        ggml_backend_dev_buffer_from_host_ptr(dev, ptr, size, size) : nullptr;
    if (buf != nullptr && llama_kv_memfd_mem_available() < llama_kv_memfd_margin()) {
        LLAMA_LOG_WARN("%s: %s: MemAvailable fell below the margin after wrapping %.2f MiB, releasing it\n", __func__,
                       name, size / 1048576.0);
        ggml_backend_buffer_free(buf);
        buf = nullptr;
    }
    if (buf == nullptr) {
        LLAMA_LOG_WARN("%s: %s: %s cannot wrap host memory\n", __func__, name, ggml_backend_dev_name(dev));
        munmap(ptr, size);
        close(fd);
        return nullptr;
    }
    ggml_tallocr talloc = ggml_tallocr_new(buf);
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
        if (t->data == nullptr && t->view_src == nullptr) {
            if (ggml_tallocr_alloc(&talloc, t) != GGML_STATUS_SUCCESS) {
                ggml_backend_buffer_free(buf);
                munmap(ptr, size);
                close(fd);
                return nullptr;
            }
        }
    }
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
        if (t->data == nullptr && t->view_src != nullptr) {
            ggml_backend_view_init(t);
        }
    }
    // the mapping lives as long as the process; the fd stays open so a holder can be handed it
    LLAMA_LOG_INFO("%s: %s: %.2f MiB of %s in memfd %d (LLAMA_KV_MEMFD), MemAvailable %.0f -> %.0f MiB\n", __func__,
                   name, size / 1048576.0, ggml_backend_buft_name(buft), fd, avail0 / 1048576.0,
                   llama_kv_memfd_mem_available() / 1048576.0);
    return buf;
#else
    GGML_UNUSED(ctx);
    GGML_UNUSED(buft);
    GGML_UNUSED(name);
    return nullptr;
#endif
}

ggml_backend_buffer_ptr llama_memory_bufs::alloc_buf(ggml_context * ctx, ggml_backend_buffer_type_t buft, bool no_alloc, const char * name) {
    ggml_backend_buffer_ptr buf;
    if (!no_alloc && llama_kv_memfd_on()) {
        buf.reset(llama_kv_memfd_alloc(ctx, buft, name));
        if (buf) {
            return buf;
        }
        LLAMA_LOG_WARN("%s: %s: LLAMA_KV_MEMFD could not wrap a memfd for %s, allocating normally\n", __func__, name,
                       ggml_backend_buft_name(buft));
    }
    if (no_alloc) {
        buf.reset(ggml_backend_buft_alloc_buffer(buft, /*size =*/ 0)); // dummy buffer
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            t->buffer = buf.get(); // set dummy buffer so that the backend scheduler won't try to allocate the tensors
        }
    } else {
        buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft)); // real buffer
    }
    if (!buf) {
        throw std::runtime_error(std::string("failed to allocate buffer for ") + name);
    }
    return buf;
}

ggml_backend_buffer_ptr llama_memory_bufs::alloc_buf_reserved(ggml_context * ctx, ggml_backend_buffer_type_t buft, bool no_alloc, size_t reserve, const char * name) {
    if (no_alloc || llama_kv_memfd_on()) {
        // a memfd pool is mapped whole up front: it does not grow
        return alloc_buf(ctx, buft, no_alloc, name);
    }

    ggml_backend_buffer_ptr buf { ggml_backend_alloc_ctx_tensors_from_buft_reserved(ctx, buft, reserve) };
    if (!buf) {
        throw std::runtime_error(std::string("failed to allocate buffer for ") + name);
    }
    return buf;
}

ggml_backend_buffer_t llama_memory_bufs::emplace(ggml_context_ptr ctx, ggml_backend_buffer_type_t buft, const char * name) {
    ggml_backend_buffer_ptr buf = alloc_buf(ctx.get(), buft, no_alloc, name);

    // initialize the buffer to avoid NaNs in the padding
    ggml_backend_buffer_clear(buf.get(), 0);

    bufs.emplace_back(std::move(ctx), std::move(buf));

    return bufs.back().second.get();
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_bufs::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> ret;
    for (const auto & [ctx, buf] : bufs) {
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf.get());

        if (no_alloc) {
            GGML_ASSERT(ggml_backend_buffer_get_base(buf.get()) == nullptr);
            ret[buft] += ggml_backend_alloc_ctx_tensors_from_buft_size(ctx.get(), buft);
        } else {
            ret[buft] += ggml_backend_buffer_get_size(buf.get());
        }
    }
    return ret;
}

// collects the tensors that a state write visits, without keeping the data
struct llama_memory_tensors_writer : public llama_io_write_i {
    std::set<ggml_tensor *> tensors;
    size_t size = 0;

    void write(const void *, size_t n) override {
        size += n;
    }

    void write_tensor(ggml_tensor * tensor, size_t, size_t n) override {
        tensors.insert(tensor);
        size += n;
    }

    void write_tensor_as(ggml_tensor * tensor, size_t, size_t n, ggml_type type) override {
        tensors.insert(tensor);
        size += llama_io_stored_size(tensor, n, type);
    }

    size_t n_bytes() override {
        return size;
    }
};

std::vector<ggml_backend_buffer_t> llama_memory_get_buffers(const llama_memory_t mem) {
    std::set<ggml_backend_buffer_t> buffers;
    for (ggml_tensor * tensor : llama_memory_get_tensors(mem)) {
        buffers.insert(tensor->buffer);
    }

    return std::vector<ggml_backend_buffer_t>(buffers.begin(), buffers.end());
}

std::vector<ggml_tensor *> llama_memory_get_tensors(const llama_memory_t mem) {
    if (mem == nullptr) {
        return {};
    }

    llama_memory_tensors_writer writer;

    mem->state_write(writer);

    return std::vector<ggml_tensor *>(writer.tensors.begin(), writer.tensors.end());
}

void llama_memory_i::state_write_span(llama_io_write_i & io, llama_seq_id seq_id, llama_pos p0, llama_pos p1) const {
    llama_io_write_i * const ios[1] = { &io };
    const llama_state_span_rows span = { p0, p1, 0, UINT32_MAX };

    state_write_span_rows(ios, &span, 1, seq_id);
}

void llama_memory_i::state_write_spans(llama_io_write_i * const * ios, uint32_t n, llama_seq_id seq_id, llama_pos p0, llama_pos win) const {
    std::vector<llama_state_span_rows> spans(n);

    for (uint32_t i = 0; i < n; ++i) {
        spans[i] = { p0 + (llama_pos) i * win, p0 + (llama_pos) (i + 1) * win, 0, UINT32_MAX };
    }

    state_write_span_rows(ios, spans.data(), n, seq_id);
}

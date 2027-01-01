// hip-aql.cu - the AQL dispatch path for captured HIP graphs (GGML_HIP_AQL=1), RDNA4.
//
// A captured graph is walked once into a tape of kernel dispatches (hip-aql.h) and replayed as AQL
// kernel-dispatch packets on an HSA queue this backend owns. Kernels that carry the chain prologue
// (hip-aql-chain.cuh) drop the packet processor's barrier bit and acquire behind another chained
// kernel, which is where the per-boundary cost falls from the 2.65 us a HIP graph node costs to the
// launch floor (bench/aql-bench on gfx1201: 2.70 us -> 1.48 us a node).
//
// Ported in part from Radiance (https://codeberg.org/StillDeadcode/radiance, commit fdf733d9,
// v2.13.0), core/device/aql.cpp, aql.h and aql_code.cpp, licensed under the Apache License,
// Version 2.0 (see NOTICE and licenses/Apache-2.0.txt): the code-object reader (hip-aql-code.h),
// the chain record layout, the queue and kernarg ring, and the fence policy of the dispatch.
// Changes: rewritten for ggml-cuda's captured graphs (tape build from hipGraphGetEdges, gates to
// order against a stream we do not own, one-node HIP graphs for kernels that are not ours, stats
// and env knobs, memcpy and memset as our own kernels).
#include "common.cuh"

#if defined(GGML_USE_HIP)

#include <hip/hip_runtime.h>

#include "hip-aql.h"
#include "hip-aql-chain.cuh"
#include "hip-aql-code.h"

// The gate kernels: one writes a generation word (the HIP stream's "earlier work is done" and the
// AQL queue's "the graph is done"), the other spins on it. Both are 1 block, 1 thread.
__global__ void ggml_aql_store_kernel(unsigned long long* w, unsigned long long gen) {
    if (threadIdx.x == 0) __hip_atomic_store(w, gen, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}

__global__ void ggml_aql_spin_kernel(const unsigned long long* w, unsigned long long gen) {
    if (threadIdx.x == 0) {
        while (__hip_atomic_load((unsigned long long*)w, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != gen)
            __builtin_amdgcn_s_sleep(16);
    }
}

// A graph's memcpy and memset nodes: our own blit and fill kernels, dispatched like any other AQL
// kernel. `height` rows of `width` bytes, each side's row at its own pitch.
__global__ void ggml_aql_blit_kernel(const char* src, char* dst, unsigned long long width,
                                     unsigned long long height, unsigned long long spitch,
                                     unsigned long long dpitch, const ggml_aql_chain_rec aql_rec = ggml_aql_chain_rec{}) {
    ggml_aql_chain_wait(aql_rec);
    const unsigned long long n = width * height;
    const unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    const bool fast = (height == 1 || (spitch == width && dpitch == width)) &&
                      (((uintptr_t)src | (uintptr_t)dst) & 15u) == 0 && (width & 15u) == 0;
    if (fast) {
        const unsigned long long n16 = n >> 4;
        for (unsigned long long k = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; k < n16; k += stride)
            reinterpret_cast<uint4*>(dst)[k] = reinterpret_cast<const uint4*>(src)[k];
    } else {
        for (unsigned long long k = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; k < n; k += stride) {
            const unsigned long long y = height == 1 ? 0 : k / width;
            const unsigned long long x = height == 1 ? k : k % width;
            dst[y * dpitch + x] = src[y * spitch + x];
        }
    }
    ggml_aql_chain_done(aql_rec);
}

__global__ void ggml_aql_fill_kernel(char* dst, unsigned long long width, unsigned long long height,
                                     unsigned long long pitch, unsigned pattern,
                                     const ggml_aql_chain_rec aql_rec = ggml_aql_chain_rec{}) {
    ggml_aql_chain_wait(aql_rec);
    const unsigned long long n = width * height;
    const unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    const bool word = (width & 3u) == 0 && (pitch & 3u) == 0 && ((uintptr_t)dst & 3u) == 0;
    for (unsigned long long k = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; k < n; k += stride) {
        const unsigned long long y = height == 1 ? 0 : k / width;
        const unsigned long long x = height == 1 ? k : k % width;
        char* d = dst + y * pitch;
        if (word) reinterpret_cast<unsigned*>(d)[x >> 2] = pattern;
        else d[x] = (char)((pattern >> ((x & 3u) * 8u)) & 0xffu);
    }
    ggml_aql_chain_done(aql_rec);
}

#ifndef GGML_IS_DEVICE_COMPILE

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <hsa/amd_hsa_queue.h>
#include <hsa/amd_hsa_signal.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <emmintrin.h>
#include <link.h>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace ggml_hip_aql {
namespace {

constexpr uint32_t kQueuePackets = 4096;
constexpr uint32_t kKargSlot     = 1024;
constexpr uint32_t kKargMax      = kKargSlot - 256;
constexpr int      kMaxDevices   = 16;
constexpr int      kPlayRing     = 64;
constexpr int      kReserve      = 4;

// ------------------------------------------------------------------ the HIP entry points we hook

struct Real {
    void** (*reg_fat)(const void*) = nullptr;
    void (*reg_fn)(void**, const void*, char*, const char*, unsigned, void*, void*, void*, void*, int*) = nullptr;
    hipError_t (*launch)(const void*, dim3, dim3, void**, size_t, hipStream_t) = nullptr;
};

template <typename F> void bind(F*& f, const char* name) {
    if (!f) f = reinterpret_cast<F*>(dlsym(RTLD_NEXT, name));
}

Real& real() {
    static Real* r = [] {
        auto* x = new Real();
        bind(x->reg_fat, "__hipRegisterFatBinary");
        bind(x->reg_fn, "__hipRegisterFunction");
        bind(x->launch, "hipLaunchKernel");
        return x;
    }();
    return *r;
}

// ------------------------------------------------------------------ kernels and their modules

struct Module {
    const void* bundle = nullptr;
    bool synthetic = false;
    void* synthetic_slot = nullptr;
    std::mutex mu;
    bool parsed = false;
    const void* co = nullptr;
    size_t co_size = 0;
    std::string err;
    std::map<std::string, code::KernelMeta> meta;   // by symbol ("<name>.kd")
    hsa_executable_t exec[kMaxDevices] = {};
    bool loaded[kMaxDevices] = {};
    std::string load_err[kMaxDevices];
};

struct Kernel {
    uint64_t object = 0;
    uint32_t kernarg_size = 0, group_size = 0, private_size = 0;
    uint32_t karg_n = 0;
    std::vector<uint32_t> ex_off, ex_size;
    int32_t hid[16];
    uint8_t hid_size[16];
    uint32_t rec_off = 0;   // where the chain record sits: the kernel's own trailing argument
    bool chained = false;
    std::string name, ident;
};

struct Func {
    Module* mod = nullptr;
    std::string name, ident;
    std::atomic<Kernel*> rec[kMaxDevices];
    std::string err[kMaxDevices];
    Func() { for (auto& r : rec) r.store(nullptr, std::memory_order_relaxed); }
};

struct Registry {
    std::mutex mu;
    std::map<void**, Module*> by_handle;
    std::map<const void*, Func*> by_stub;
};

Registry& reg() {
    static Registry* r = new Registry();   // never destroyed: unregistration runs from atexit
    return *r;
}

// The identifier of a mangled kernel name: _Z[L]<len><identifier>... -> <identifier>.
std::string func_identifier(const std::string& mangled) {
    if (mangled.compare(0, 2, "_Z") != 0) return mangled;
    size_t i = 2;
    if (i < mangled.size() && mangled[i] == 'L') ++i;
    size_t n = 0;
    while (i < mangled.size() && std::isdigit((unsigned char)mangled[i])) {
        n = n * 10 + (size_t)(mangled[i] - '0');
        ++i;
    }
    if (n == 0 || i + n > mangled.size()) return mangled;
    return mangled.substr(i, n);
}

// The kernels that bracket their body with the chain wait and done (hip-aql-chain.cuh). A kernel
// here must reach ggml_aql_chain_done() once per block on every path.
bool chainable_ident(const std::string& ident) {
    static const char* const kChainable[] = {
        // our own
        "ggml_aql_blit_kernel",
        "ggml_aql_fill_kernel",
        // ggml-cuda kernels that bracket their body with ggml_aql_chain_wait/done
        "quantize_q8_1",
        "quantize_mmq_q8_1",
        "mul_mat_vec_q_moe",
        "mul_mat_vec_f",
        "rms_norm_f32",
        "k_get_rows_float",
        "unary_op_kernel_strided",
        "dsv4_hc_pre",
        "dsv4_hc_post",
        "topk_moe_cuda",
        "mul_mat_q",
        "scale_f32",
        "unary_op_kernel",
        "unary_gated_op_kernel",
        "moe_weighted_reduction",
        "top_k_radix_histogram",
        "top_k_radix_select",
        "k_set_rows",
        "fill_kernel",
        "rms_norm_mul_rope",
        "ssm_conv_state",
        "concat_cont",
        "mul_mat_f",
        "gated_delta_net_cuda",
        "mm_ids_helper",
        "shexp_tail_f32",
        nullptr,
    };
    for (const char* const* p = kChainable; *p; ++p)
        if (ident == *p) return true;
    return false;
}

// ------------------------------------------------------------------ devices

struct Dev {
    bool ok = false;
    std::string why;
    hsa_agent_t agent{};
    std::string isa;
    std::vector<std::string> isas;
    hsa_amd_memory_pool_t vram{};
    bool has_vram = false;
    bool host_kargs = false;
    volatile uint32_t* hdp = nullptr;
    uint32_t kfd_id = 0;
    hsa_queue_t* q = nullptr;
    uint64_t mask = 0;
    char* karg = nullptr;
    uint64_t wr = 0, rd = 0, ringed = 0;
    int64_t last_sys_acq = -(int64_t)kQueuePackets;
    uint64_t* chain_ctr = nullptr;
    uint64_t chain_issued = 0;
    bool prev_chained = false;
    bool plain_inflight = false;
    unsigned long long* gates = nullptr;   // [0] the stream is ready, [1] the queue is done
    unsigned long long gen = 0;
    Kernel* k_store = nullptr;
    Kernel* k_spin = nullptr;
    Kernel* k_blit = nullptr;
    Kernel* k_fill = nullptr;
    std::mutex mu;
};

struct State {
    bool on = false;
    bool tried = false;
    std::string why;
    hsa_agent_t cpu{};
    hsa_amd_memory_pool_t host_fine{};
    bool has_host_fine = false;
    Dev dev[kMaxDevices];
    int n_dev = 0;
    std::atomic<long> n_tape{0}, n_unsupported{0}, n_replay{0}, n_nodes{0}, n_chained{0}, n_hip_nodes{0};
};

State& S() {
    static State* s = new State();
    return *s;
}

bool env_on() {
    static const bool on = [] {
        const char* e = std::getenv("GGML_HIP_AQL");
        return e && e[0] != '\0' && std::atoi(e) != 0;
    }();
    return on;
}

bool env_stats() {
    static const bool on = [] {
        const char* e = std::getenv("GGML_HIP_AQL_STATS");
        return e && e[0] != '\0' && std::atoi(e) != 0;
    }();
    return on;
}

// GGML_HIP_AQL_HOST_STATS=1: the host side of a replay every 64 replays -- how much of the launch is
// the queue being full (wait_room: the device is behind), the packet writes, and the doorbell.
bool env_host_stats() {
    static const bool on = [] {
        const char* e = std::getenv("GGML_HIP_AQL_HOST_STATS");
        return e && e[0] != '\0' && std::atoi(e) != 0;
    }();
    return on;
}

struct HostStats {
    long    n_play = 0, n_put = 0, n_wait = 0, n_sleep = 0, n_ring = 0;
    int64_t t_play = 0, t_put = 0, t_wait = 0, t_ring = 0;
    int64_t t_hdp = 0, t_widx = 0, t_door = 0, t_hip = 0, t_pack = 0;
};

HostStats& host_stats() {
    static HostStats h;
    return h;
}

static inline int64_t host_now_ns() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t) ts.tv_sec*1000000000 + ts.tv_nsec;
}

// GGML_HIP_AQL_NOCHAIN=ident,ident: treat those kernels as plain (bisect aid)
bool nochained(const std::string& ident) {
    static const std::string list = [] {
        const char* e = std::getenv("GGML_HIP_AQL_NOCHAIN");
        return e ? std::string(",") + e + "," : std::string();
    }();
    if (list.size() <= 2) return false;
    return list.find("," + ident + ",") != std::string::npos;
}

// A chained kernel pays its prologue in every block (the wait, the acquire fence, the scalar
// invalidate) and saves one acquire for the whole packet, so it pays only when its grid is small.
// Measured on qwen4 (2027-01-01): a 256-block limit is best at both stream counts, 64 loses the
// 4-stream gain and 1024 gives back part of the 1-stream one. 0 disables chaining.
uint64_t chain_max_blocks() {
    static const uint64_t n = [] {
        const char* e = std::getenv("GGML_HIP_AQL_CHAIN_MAX_BLOCKS");
        return e && e[0] ? std::strtoull(e, nullptr, 10) : (uint64_t)256;
    }();
    return n;
}

std::string fmt(const char* f, ...) {
    char b[512];
    va_list ap;
    va_start(ap, f);
    vsnprintf(b, sizeof b, f, ap);
    va_end(ap);
    return std::string(b);
}

int topo_node(uint32_t gpu_id) {
    for (int n = 0; n < 256; ++n) {
        char path[96];
        std::snprintf(path, sizeof path, "/sys/class/kfd/kfd/topology/nodes/%d/gpu_id", n);
        FILE* f = std::fopen(path, "r");
        if (!f) { if (n > 0) break; continue; }
        unsigned id = 0;
        const bool got = std::fscanf(f, "%u", &id) == 1;
        std::fclose(f);
        if (got && id == gpu_id) return n;
    }
    return -1;
}

// Whether the CPU can write the card's VRAM (1 yes, 0 no, -1 unknown): the driver maps VRAM for the
// CPU only when the PCI BAR spans all of it. With a smaller BAR the argument ring goes to pinned
// host memory instead (every dispatch then reads its arguments across the link).
int vram_host_writable(uint32_t gpu_id) {
    constexpr unsigned long long kHeapFbPrivate = 2;
    const int n = gpu_id ? topo_node(gpu_id) : -1;
    if (n < 0) return -1;
    int banks = 0;
    bool priv = false;
    for (int b = 0; b < 64; ++b, ++banks) {
        char path[128];
        std::snprintf(path, sizeof path, "/sys/class/kfd/kfd/topology/nodes/%d/mem_banks/%d/properties", n, b);
        FILE* f = std::fopen(path, "r");
        if (!f) break;
        char key[128];
        unsigned long long v = 0;
        while (std::fscanf(f, "%127s %llu", key, &v) == 2)
            if (!std::strcmp(key, "heap_type") && v == kHeapFbPrivate) priv = true;
        std::fclose(f);
    }
    return banks == 0 ? -1 : priv ? 0 : 1;
}

hsa_status_t collect_gpu(hsa_agent_t a, void* data) {
    hsa_device_type_t t;
    if (hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &t) != HSA_STATUS_SUCCESS) return HSA_STATUS_SUCCESS;
    if (t == HSA_DEVICE_TYPE_GPU) static_cast<std::vector<hsa_agent_t>*>(data)->push_back(a);
    else if (t == HSA_DEVICE_TYPE_CPU && !S().cpu.handle) S().cpu = a;
    return HSA_STATUS_SUCCESS;
}

hsa_status_t collect_isa(hsa_isa_t isa, void* data) {
    uint32_t len = 0;
    if (hsa_isa_get_info_alt(isa, HSA_ISA_INFO_NAME_LENGTH, &len) != HSA_STATUS_SUCCESS || len == 0 || len > 256)
        return HSA_STATUS_SUCCESS;
    std::vector<char> name((size_t)len + 1, '\0');
    if (hsa_isa_get_info_alt(isa, HSA_ISA_INFO_NAME, name.data()) == HSA_STATUS_SUCCESS)
        static_cast<std::vector<std::string>*>(data)->emplace_back(name.data());
    return HSA_STATUS_SUCCESS;
}

bool allocatable_global_pool(hsa_amd_memory_pool_t p, uint32_t grain) {
    hsa_amd_segment_t seg;
    uint32_t flags = 0;
    bool alloc = false;
    hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg);
    if (seg != HSA_AMD_SEGMENT_GLOBAL) return false;
    hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags);
    hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED, &alloc);
    return alloc && (flags & grain);
}

hsa_status_t find_vram(hsa_amd_memory_pool_t p, void* data) {
    Dev* d = static_cast<Dev*>(data);
    if (!d->has_vram && allocatable_global_pool(p, HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED)) {
        d->vram = p;
        d->has_vram = true;
    }
    return HSA_STATUS_SUCCESS;
}

hsa_status_t find_host_fine(hsa_amd_memory_pool_t p, void*) {
    if (!S().has_host_fine && allocatable_global_pool(p, HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED)) {
        S().host_fine = p;
        S().has_host_fine = true;
    }
    return HSA_STATUS_SUCCESS;
}

bool init_devices() {
    State& s = S();
    if (s.tried) return s.on;
    s.tried = true;
    if (!env_on()) { s.why = "GGML_HIP_AQL is not set"; return false; }
    if (hsa_init() != HSA_STATUS_SUCCESS) { s.why = "hsa_init failed"; return false; }
    std::vector<hsa_agent_t> gpus;
    hsa_iterate_agents(collect_gpu, &gpus);
    if (!s.cpu.handle) { s.why = "no CPU agent"; return false; }
    hsa_amd_agent_iterate_memory_pools(s.cpu, find_host_fine, nullptr);
    if (!s.has_host_fine) { s.why = "no fine-grained host memory pool"; return false; }
    int n = 0;
    if (hipGetDeviceCount(&n) != hipSuccess || n <= 0 || n > kMaxDevices) {
        s.why = "no HIP devices";
        return false;
    }
    s.n_dev = n;
    for (int i = 0; i < n; ++i) {
        char bus[64] = {0};
        unsigned dom = 0, b = 0, d = 0, f = 0;
        if (hipDeviceGetPCIBusId(bus, (int)sizeof bus, i) != hipSuccess ||
            std::sscanf(bus, "%x:%x:%x.%x", &dom, &b, &d, &f) != 4) {
            s.why = fmt("could not read the PCI address of HIP device %d", i);
            return false;
        }
        const uint32_t want = (b << 8) | (d << 3) | f;
        bool found = false;
        for (hsa_agent_t a : gpus) {
            uint32_t bdf = 0, adom = 0;
            hsa_agent_get_info(a, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_BDFID, &bdf);
            hsa_agent_get_info(a, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_DOMAIN, &adom);
            if (bdf != want || adom != dom) continue;
            Dev& dv = s.dev[i];
            dv.agent = a;
            char name[64] = {0};
            hsa_agent_get_info(a, HSA_AGENT_INFO_NAME, name);
            dv.isa = name;
            hsa_agent_iterate_isas(a, collect_isa, &dv.isas);
            if (dv.isas.empty()) dv.isas.push_back("amdgcn-amd-amdhsa--" + dv.isa);
            hsa_agent_get_info(a, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_DRIVER_UID, &dv.kfd_id);
            hsa_amd_agent_iterate_memory_pools(a, find_vram, &dv);
            found = true;
            break;
        }
        if (!found || !s.dev[i].has_vram) {
            s.why = fmt("HIP device %d (%s) has no matching HSA agent with a VRAM pool", i, bus);
            return false;
        }
        Dev& dv = s.dev[i];
        dv.host_kargs = vram_host_writable(dv.kfd_id) == 0;
        if (!dv.host_kargs) {
            hsa_amd_hdp_flush_t hdp{};
            if (hsa_agent_get_info(dv.agent, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_HDP_FLUSH, &hdp) ==
                HSA_STATUS_SUCCESS)
                dv.hdp = hdp.HDP_MEM_FLUSH_CNTL;
        }
    }
    s.on = true;
    return true;
}

// ------------------------------------------------------------------ code object loading

// Caller holds m->mu.
bool module_meta(Module* m, const std::vector<std::string>& isas, std::string* why) {
    if (!m->parsed) {
        m->parsed = true;
        if (!code::bundle_code_object(m->bundle, isas, &m->co, &m->co_size, nullptr, &m->err)) {
            m->co = nullptr;
        } else {
            std::vector<code::KernelMeta> ks;
            if (!code::code_object_kernels(m->co, m->co_size, &ks, &m->err)) {
                m->co = nullptr;
            } else {
                for (auto& k : ks) m->meta.emplace(k.symbol, std::move(k));
            }
        }
    }
    if (!m->co) { *why = m->err; return false; }
    return true;
}

bool module_load(Module* m, int ord, std::string* why) {
    if (m->loaded[ord]) {
        if (!m->load_err[ord].empty()) { *why = m->load_err[ord]; return false; }
        return true;
    }
    m->loaded[ord] = true;
    const Dev& d = S().dev[ord];
    hsa_code_object_reader_t rd;
    hsa_executable_t ex;
    if (hsa_code_object_reader_create_from_memory(m->co, m->co_size, &rd) != HSA_STATUS_SUCCESS ||
        hsa_executable_create_alt(HSA_PROFILE_FULL, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT, nullptr, &ex) !=
            HSA_STATUS_SUCCESS) {
        m->load_err[ord] = "could not create an executable for the code object";
    } else if (hsa_executable_load_agent_code_object(ex, d.agent, rd, nullptr, nullptr) != HSA_STATUS_SUCCESS ||
               hsa_executable_freeze(ex, nullptr) != HSA_STATUS_SUCCESS) {
        m->load_err[ord] = "the code object did not load on " + d.isa;
    } else {
        m->exec[ord] = ex;
    }
    if (!m->load_err[ord].empty()) { *why = m->load_err[ord]; return false; }
    return true;
}

Kernel* resolve(Func* fn, int ord) {
    if (Kernel* k = fn->rec[ord].load(std::memory_order_acquire)) return k;
    Module* m = fn->mod;
    std::lock_guard<std::mutex> lk(m->mu);
    if (Kernel* k = fn->rec[ord].load(std::memory_order_acquire)) return k;
    if (!fn->err[ord].empty()) return nullptr;

    const Dev& d = S().dev[ord];
    std::string why;
    if (!module_meta(m, d.isas, &why) || !module_load(m, ord, &why)) {
        fn->err[ord] = why;
        return nullptr;
    }
    // A test knob: walk the graph and build the tape without loading the code object.
    if (std::getenv("GGML_HIP_AQL_NOLOAD")) {
        auto k = std::make_unique<Kernel>();
        k->name = fn->name;
        k->ident = fn->ident;
        k->kernarg_size = 64;
        k->karg_n = 64;
        for (int h = 0; h < 16; ++h) { k->hid[h] = -1; k->hid_size[h] = 0; }
        Kernel* out = k.release();
        fn->rec[ord].store(out, std::memory_order_release);
        return out;
    }
    const std::string sym = fn->name + ".kd";
    auto it = m->meta.find(sym);
    if (it == m->meta.end()) {
        fn->err[ord] = "the code object has no metadata for " + sym;
        return nullptr;
    }
    hsa_executable_symbol_t s;
    if (hsa_executable_get_symbol_by_name(m->exec[ord], sym.c_str(), &d.agent, &s) != HSA_STATUS_SUCCESS) {
        fn->err[ord] = "the loaded executable has no symbol " + sym;
        return nullptr;
    }
    auto k = std::make_unique<Kernel>();
    k->name = fn->name;
    k->ident = fn->ident;
    k->chained = chainable_ident(fn->ident);
    hsa_executable_symbol_get_info(s, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &k->object);
    hsa_executable_symbol_get_info(s, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE, &k->kernarg_size);
    hsa_executable_symbol_get_info(s, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE, &k->group_size);
    hsa_executable_symbol_get_info(s, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE, &k->private_size);
    if (k->kernarg_size > kKargMax) {
        fn->err[ord] = fmt("its kernel argument segment is %u bytes and the slot holds %u", k->kernarg_size,
                           (unsigned)kKargMax);
        return nullptr;
    }
    if (it->second.dynamic_stack) {
        fn->err[ord] = "it uses a dynamic stack, which the AQL path does not size";
        return nullptr;
    }
    for (int h = 0; h < 16; ++h) { k->hid[h] = -1; k->hid_size[h] = 0; }
    for (const code::KernelArg& a : it->second.args) {
        if (a.hidden == code::Hidden::None) {
            k->ex_off.push_back(a.offset);
            k->ex_size.push_back(a.size);
        } else if (a.hidden == code::Hidden::Unsupported) {
            fn->err[ord] = "it takes the implicit argument " + a.kind + ", which the AQL path does not provide";
            return nullptr;
        } else if (a.hidden != code::Hidden::Pad) {
            k->hid[(int)a.hidden] = (int32_t)a.offset;
            k->hid_size[(int)a.hidden] = (uint8_t)a.size;
        }
    }
    k->karg_n = (k->kernarg_size + 15u) & ~15u;
    // A chainable kernel takes the 32-byte record as its last argument; a kernel without one
    // (k_bin_bcast, whose last parameter is a variadic pack) stays plain.
    if (!k->chained) {
        // plain kernel
    } else if (k->ex_size.empty() || k->ex_size.back() != GGML_AQL_CHAIN_REC_BYTES) {
        k->chained = false;
    } else {
        k->rec_off = k->ex_off.back();
    }
    Kernel* out = k.release();
    fn->rec[ord].store(out, std::memory_order_release);
    return out;
}

Kernel* kernel_for(const void* stub, int ord, std::string* why) {
    Func* fn = nullptr;
    {
        Registry& r = reg();
        std::lock_guard<std::mutex> lk(r.mu);
        auto it = r.by_stub.find(stub);
        if (it != r.by_stub.end()) fn = it->second;
    }
    if (!fn) { *why = "the kernel was never registered with HIP"; return nullptr; }
    Kernel* k = resolve(fn, ord);
    if (!k) { *why = fn->name + ": " + fn->err[ord]; return nullptr; }
    return k;
}

Kernel* kernel_by_name(const char* ident, int ord, std::string* why) {
    Func* fn = nullptr;
    {
        Registry& r = reg();
        std::lock_guard<std::mutex> lk(r.mu);
        for (auto& kv : r.by_stub)
            if (kv.second->ident == ident) { fn = kv.second; break; }
    }
    if (!fn) { *why = std::string("no registered kernel ") + ident; return nullptr; }
    return resolve(fn, ord);
}

// ------------------------------------------------------------------ the queue

void host_writes_out(Dev& d) {
    __atomic_thread_fence(__ATOMIC_RELEASE);
    if (d.hdp) *d.hdp = 1;
}

void ring(Dev& d) {
    if (d.ringed == d.wr) return;
    const bool st = env_host_stats();
    const int64_t t0 = st ? host_now_ns() : 0;
    d.ringed = d.wr;
    host_writes_out(d);
    const int64_t t1 = st ? host_now_ns() : 0;
    hsa_queue_store_write_index_screlease(d.q, d.wr);
    const int64_t t2 = st ? host_now_ns() : 0;
    hsa_signal_store_relaxed(d.q->doorbell_signal, (hsa_signal_value_t)(d.wr - 1));
    if (st) {
        HostStats& h = host_stats();
        const int64_t t3 = host_now_ns();
        h.t_ring += t3 - t0;
        h.t_hdp  += t1 - t0;
        h.t_widx += t2 - t1;
        h.t_door += t3 - t2;
        h.n_ring++;
    }
}

void wait_room(Dev& d) {
    if (!env_host_stats()) {
        while (d.wr + kReserve - d.rd > d.mask + 1) {
            d.rd = hsa_queue_load_read_index_scacquire(d.q);
            if (d.wr + kReserve - d.rd > d.mask + 1) {
                const timespec ts{0, 100000};
                nanosleep(&ts, nullptr);
            }
        }
        return;
    }
    const int64_t t0 = host_now_ns();
    long sleeps = 0;
    while (d.wr + kReserve - d.rd > d.mask + 1) {
        d.rd = hsa_queue_load_read_index_scacquire(d.q);
        if (d.wr + kReserve - d.rd > d.mask + 1) {
            const timespec ts{0, 100000};
            nanosleep(&ts, nullptr);
            sleeps++;
        }
    }
    if (sleeps > 0) {
        HostStats& h = host_stats();
        h.t_wait += host_now_ns() - t0;
        h.n_wait++;
        h.n_sleep += sleeps;
    }
}

bool dev_up(int ord) {
    Dev& d = S().dev[ord];
    if (d.ok) return true;
    if (d.q) return false;   // failed before
    if (std::getenv("GGML_HIP_AQL_NOQUEUE")) {
        d.ok = true;   // a test knob: walk graphs without a queue (tape_play is refused by the caller)
        return true;
    }
    if (hsa_queue_create(d.agent, kQueuePackets, HSA_QUEUE_TYPE_SINGLE, nullptr, nullptr, UINT32_MAX, UINT32_MAX,
                         &d.q) != HSA_STATUS_SUCCESS) {
        d.why = "hsa_queue_create failed";
        return false;
    }
    d.mask = d.q->size - 1;
    const hsa_amd_memory_pool_t pool = d.host_kargs ? S().host_fine : d.vram;
    const hsa_agent_t peer = d.host_kargs ? d.agent : S().cpu;
    void* ka = nullptr;
    if (hsa_amd_memory_pool_allocate(pool, (size_t)(d.mask + 2) * kKargSlot, 0, &ka) != HSA_STATUS_SUCCESS ||
        hsa_amd_agents_allow_access(1, &peer, nullptr, ka) != HSA_STATUS_SUCCESS) {
        d.why = "the kernel argument ring could not be placed";
        return false;
    }
    d.karg = static_cast<char*>(ka);
    d.chain_ctr = reinterpret_cast<uint64_t*>(d.karg + (size_t)(d.mask + 1) * kKargSlot);
    *d.chain_ctr = 0;
    void* gates = nullptr;
    if (hsa_amd_memory_pool_allocate(pool, 64, 0, &gates) != HSA_STATUS_SUCCESS ||
        hsa_amd_agents_allow_access(1, &peer, nullptr, gates) != HSA_STATUS_SUCCESS) {
        d.why = "the gate words could not be placed";
        return false;
    }
    d.gates = static_cast<unsigned long long*>(gates);
    d.gates[0] = d.gates[1] = 0;
    _mm_sfence();
    std::string why;
    d.k_store = kernel_by_name("ggml_aql_store_kernel", ord, &why);
    d.k_spin = kernel_by_name("ggml_aql_spin_kernel", ord, &why);
    if (!d.k_store || !d.k_spin) {
        d.why = why;
        return false;
    }
    d.ok = true;
    return true;
}

Kernel* dev_kernel(int ord, Kernel*& slot, const char* ident, std::string* why) {
    if (slot) return slot;
    slot = kernel_by_name(ident, ord, why);
    return slot;
}

Kernel* d_blit(int ord, std::string* why) {
    return dev_kernel(ord, S().dev[ord].k_blit, "ggml_aql_blit_kernel", why);
}

Kernel* d_fill(int ord, std::string* why) {
    return dev_kernel(ord, S().dev[ord].k_fill, "ggml_aql_fill_kernel", why);
}

// ------------------------------------------------------------------ the tape

enum class NodeKind : uint8_t { Aql = 0, Hip = 1 };

struct TapeNode {
    NodeKind kind = NodeKind::Aql;
    Kernel* k = nullptr;
    uint32_t grid[3] = {}, block[3] = {}, shm = 0;
    uint32_t karg_n = 0;
    bool chained = false;
    uint64_t blocks = 0;
    std::vector<unsigned char> karg;
    // a node whose kernel is not ours (a hipBLAS GEMM, say): its own one-node graph
    hipGraphExec_t hip_exec = nullptr;
};

struct Tape {
    int device = 0;
    std::vector<TapeNode> nodes;
    std::string why;
};

uint16_t header(hsa_packet_type_t type, int acq, int rel, bool barrier) {
    return (uint16_t)((type << HSA_PACKET_HEADER_TYPE) | ((barrier ? 1u : 0u) << HSA_PACKET_HEADER_BARRIER) |
                      (acq << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
                      (rel << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE));
}

void pack_karg(const Kernel& k, const uint32_t grid[3], const uint32_t block[3], uint32_t shm,
               const std::vector<const void*>& vals, unsigned char* out) {
    std::memset(out, 0, k.karg_n);
    for (size_t i = 0; i < k.ex_off.size() && i < vals.size(); ++i)
        if (vals[i]) std::memcpy(out + k.ex_off[i], vals[i], k.ex_size[i]);
    auto put = [&](int h, uint64_t v) {
        if (k.hid[h] >= 0) std::memcpy(out + k.hid[h], &v, k.hid_size[h]);
    };
    put((int)code::Hidden::BlockCountX, grid[0]);
    put((int)code::Hidden::BlockCountY, grid[1]);
    put((int)code::Hidden::BlockCountZ, grid[2]);
    put((int)code::Hidden::GroupSizeX, block[0]);
    put((int)code::Hidden::GroupSizeY, block[1]);
    put((int)code::Hidden::GroupSizeZ, block[2]);
    put((int)code::Hidden::GridDims, 3);
    put((int)code::Hidden::DynamicLds, shm);
}

// Write one kernel-dispatch packet (and its chain record when chained); returns the packet index.
uint64_t put_kernel(Dev& d, const Kernel& k, const uint32_t grid[3], const uint32_t block[3], uint32_t shm,
                    const unsigned char* karg, uint32_t karg_n, bool chained, bool first, int* unrung) {
    const int64_t t0 = env_host_stats() ? host_now_ns() : 0;
    wait_room(d);
    const uint64_t idx = d.wr;
    char* slot = d.karg + (size_t)(idx & d.mask) * kKargSlot;
    std::memcpy(slot, karg, karg_n);
    auto* p = static_cast<hsa_kernel_dispatch_packet_t*>(d.q->base_address) + (idx & d.mask);
    p->workgroup_size_x = (uint16_t)block[0];
    p->workgroup_size_y = (uint16_t)block[1];
    p->workgroup_size_z = (uint16_t)block[2];
    p->reserved0 = 0;
    p->grid_size_x = grid[0] * block[0];
    p->grid_size_y = grid[1] * block[1];
    p->grid_size_z = grid[2] * block[2];
    p->private_segment_size = k.private_size;
    p->group_segment_size = k.group_size + shm;
    p->kernel_object = k.object;
    p->kernarg_address = (void*)slot;
    p->reserved2 = 0;
    p->completion_signal.handle = 0;
    if (chained) {
        // the record is the kernel's own last argument (hip-aql-chain.cuh): a HIP launch passes the
        // zero default and does nothing
        uint64_t rec[4] = { GGML_AQL_CHAIN_MAGIC, d.chain_issued, (uint64_t)(uintptr_t)d.chain_ctr, 0 };
        rec[3] = rec[0] ^ rec[1] ^ rec[2] ^ GGML_AQL_CHAIN_CHECK;
        std::memcpy(slot + k.rec_off, rec, sizeof rec);
    }
    const bool lap = (int64_t)idx - d.last_sys_acq >= (int64_t)(kQueuePackets / 2);
    bool asked = first || lap;
    int acq = HSA_FENCE_SCOPE_AGENT;
    if (asked) {
        d.last_sys_acq = (int64_t)idx;
        acq = HSA_FENCE_SCOPE_SYSTEM;
    }
    // A chained kernel behind another chained one waits in its prologue instead of on the packet
    // processor, and acquires for itself behind that wait, so its packet carries neither the
    // barrier bit nor the acquire.
    const bool keep = !(chained && d.prev_chained && !d.plain_inflight);
    if (chained && !keep && !asked) acq = HSA_FENCE_SCOPE_NONE;
    const uint16_t hdr = header(HSA_PACKET_TYPE_KERNEL_DISPATCH, acq, HSA_FENCE_SCOPE_AGENT, keep);
    constexpr uint16_t setup = 3u << HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS;
    d.wr = idx + 1;
    host_writes_out(d);
    __atomic_store_n(reinterpret_cast<uint32_t*>(p), (uint32_t)hdr | ((uint32_t)setup << 16), __ATOMIC_RELEASE);
    if (chained) d.chain_issued += (uint64_t)grid[0] * grid[1] * grid[2];
    d.prev_chained = chained;
    d.plain_inflight = keep ? !chained : (d.plain_inflight || !chained);
    if (unrung && ++*unrung >= kPlayRing) {
        ring(d);
        *unrung = 0;
    }
    if (env_host_stats()) {
        HostStats& h = host_stats();
        h.t_put += host_now_ns() - t0;
        h.n_put++;
    }
    return idx;
}

std::mutex g_note_mu;
std::map<std::string, long> g_note;
std::map<std::string, long> g_plain;   // tape nodes of kernels that do not chain, by identifier

void note_plain(const std::string& ident) {
    if (!env_stats()) return;
    std::lock_guard<std::mutex> lk(g_note_mu);
    g_plain[ident]++;
}

void tape_note(const std::string& why) {
    static std::atomic<int> n{0};
    const int c = n.fetch_add(1);
    if (c < 8) GGML_LOG_WARN("hip-aql: a graph falls back to HIP: %s\n", why.c_str());
    else if (c == 8) GGML_LOG_WARN("hip-aql: further fallbacks are counted only\n");
    if (env_stats()) {
        std::lock_guard<std::mutex> lk(g_note_mu);
        g_note[why]++;
    }
}

}  // namespace

// ------------------------------------------------------------------ the hooks

extern "C" void** __hipRegisterFatBinary(const void* data) {
    void** h = real().reg_fat ? real().reg_fat(data) : nullptr;
    struct Wrapper { unsigned magic, version; const void* binary; void* reserved; };
    const Wrapper* w = static_cast<const Wrapper*>(data);
    if (w && w->binary) {
        Registry& r = reg();
        std::lock_guard<std::mutex> lk(r.mu);
        if (!h) {
            auto* m = new Module();
            m->bundle = w->binary;
            m->synthetic = true;
            h = &m->synthetic_slot;
            r.by_handle[h] = m;
            return h;
        }
        Module*& m = r.by_handle[h];
        if (!m || m->bundle != w->binary) m = new Module();
        m->bundle = w->binary;
    }
    return h;
}

extern "C" void __hipRegisterFunction(void** modules, const void* host_fn, char* device_fn, const char* device_name,
                           unsigned thread_limit, void* tid, void* bid, void* block_dim, void* grid_dim,
                           int* wsize) {
    bool forward = true;
    {
        Registry& r = reg();
        std::lock_guard<std::mutex> lk(r.mu);
        auto it = r.by_handle.find(modules);
        if (it != r.by_handle.end()) {
            forward = !it->second->synthetic;
            if (host_fn && device_name) {
                Func*& f = r.by_stub[host_fn];
                if (!f) {
                    f = new Func();
                    f->name = device_name;
                    f->ident = func_identifier(device_name);
                }
                f->mod = it->second;
            }
        }
    }
    if (forward && real().reg_fn)
        real().reg_fn(modules, host_fn, device_fn, device_name, thread_limit, tid, bid, block_dim, grid_dim, wsize);
}

// The shared object a code address belongs to, for the diagnostics.
const char* module_of(const void* p) {
    struct Ctx { uintptr_t addr; const char* name; };
    Ctx c{ (uintptr_t)p, "?" };
    dl_iterate_phdr([](struct dl_phdr_info* info, size_t, void* data) -> int {
        Ctx* c = static_cast<Ctx*>(data);
        const uintptr_t base = (uintptr_t)info->dlpi_addr;
        for (int i = 0; i < info->dlpi_phnum; ++i) {
            if (info->dlpi_phdr[i].p_type != PT_LOAD) continue;
            const uintptr_t lo = base + info->dlpi_phdr[i].p_vaddr;
            if (c->addr >= lo && c->addr < lo + info->dlpi_phdr[i].p_memsz) {
                c->name = info->dlpi_name && info->dlpi_name[0] ? info->dlpi_name : "(main)";
                return 1;
            }
        }
        return 0;
    }, &c);
    return c.name;
}

// ------------------------------------------------------------------ public

bool enabled() {
    return init_devices();
}

void* tape_build(void* graph_v, int device) {
    if (!init_devices() || device < 0 || device >= S().n_dev) return nullptr;
    if (!dev_up(device)) return nullptr;
    hipGraph_t g = (hipGraph_t)graph_v;
    size_t n = 0;
    if (hipGraphGetNodes(g, nullptr, &n) != hipSuccess || n == 0) return nullptr;
    std::vector<hipGraphNode_t> nodes(n);
    if (hipGraphGetNodes(g, nodes.data(), &n) != hipSuccess) return nullptr;

    // The queue is in order, so the packets must be written in dependency order: a topological sort
    // of the graph's edges, keeping the captured order where the edges do not decide.
    std::vector<size_t> order;
    {
        size_t m = 0;
        if (hipGraphGetEdges(g, nullptr, nullptr, &m) != hipSuccess) { tape_note("graph edges"); return nullptr; }
        std::vector<hipGraphNode_t> from(m), to(m);
        if (m && hipGraphGetEdges(g, from.data(), to.data(), &m) != hipSuccess) { tape_note("graph edges"); return nullptr; }
        std::map<hipGraphNode_t, size_t> index;
        for (size_t i = 0; i < n; ++i) index[nodes[i]] = i;
        std::vector<std::vector<size_t>> next(n);
        std::vector<size_t> indeg(n, 0);
        for (size_t e = 0; e < m; ++e) {
            auto a = index.find(from[e]), b = index.find(to[e]);
            if (a == index.end() || b == index.end()) { tape_note("an edge names an unknown node"); return nullptr; }
            next[a->second].push_back(b->second);
            indeg[b->second]++;
        }
        order.reserve(n);
        std::vector<size_t> ready;
        for (size_t i = 0; i < n; ++i) if (indeg[i] == 0) ready.push_back(i);
        while (!ready.empty()) {
            std::sort(ready.begin(), ready.end());
            const size_t i = ready.front();
            ready.erase(ready.begin());
            order.push_back(i);
            for (size_t j : next[i]) if (--indeg[j] == 0) ready.push_back(j);
        }
        if (order.size() != n) { tape_note("the graph has a cycle"); return nullptr; }
    }

    auto* t = new Tape();
    t->device = device;
    t->nodes.reserve(n);
    std::string why;
    // one tape node from a kernel of ours and the values of its explicit arguments
    const auto add_kernel = [&](Kernel* k, const uint32_t grid[3], const uint32_t block[3], uint32_t shm,
                                const std::vector<const void*>& vals) {
        TapeNode tn;
        tn.kind = NodeKind::Aql;
        tn.k = k;
        for (int d = 0; d < 3; ++d) { tn.grid[d] = grid[d]; tn.block[d] = block[d]; }
        tn.shm = shm;
        tn.chained = k->chained && !nochained(k->ident) && (uint64_t)grid[0] * grid[1] * grid[2] <= chain_max_blocks();
        tn.blocks = (uint64_t)grid[0] * grid[1] * grid[2];
        tn.karg_n = k->karg_n;
        tn.karg.assign(tn.karg_n, 0);
        pack_karg(*k, grid, block, shm, vals, tn.karg.data());
        if (!tn.chained) note_plain(k->ident);
        t->nodes.push_back(std::move(tn));
    };
    for (size_t oi = 0; oi < n && why.empty(); ++oi) {
        const size_t i = order[oi];
        hipGraphNodeType type;
        if (hipGraphNodeGetType(nodes[i], &type) != hipSuccess) { why = "node type"; break; }
        if (type == hipGraphNodeTypeKernel) {
            hipKernelNodeParams p{};
            if (hipGraphKernelNodeGetParams(nodes[i], &p) != hipSuccess) { why = "kernel node params"; break; }
            Kernel* k = kernel_for(p.func, device, &why);
            if (!k) {
                // A kernel that is not ours (a rocBLAS GEMM, say): keep the node as its own one-node
                // HIP graph, launched on the stream between two AQL segments of the tape.
                if (env_stats()) {
                    static std::atomic<int> n{0};
                    if (n.fetch_add(1) < 6)
                        GGML_LOG_WARN("hip-aql: node %zu func %p is not ours (%s): its own HIP graph\n", i, p.func,
                                      module_of(p.func));
                }
                hipGraph_t hg = nullptr;
                hipGraphNode_t hn = nullptr;
                hipGraphExec_t he = nullptr;
                if (hipGraphCreate(&hg, 0) != hipSuccess ||
                    hipGraphAddKernelNode(&hn, hg, nullptr, 0, &p) != hipSuccess ||
                    hipGraphInstantiate(&he, hg, nullptr, nullptr, 0) != hipSuccess) {
                    if (hg) hipGraphDestroy(hg);
                    why = "a kernel node that is not ours could not be re-added to a graph";
                    break;
                }
                hipGraphDestroy(hg);
                TapeNode tn;
                tn.kind = NodeKind::Hip;
                tn.hip_exec = he;
                t->nodes.push_back(std::move(tn));
                why.clear();
                continue;
            }
            if (p.extra && !std::getenv("GGML_HIP_AQL_IGNORE_EXTRA")) {
                if (env_stats()) {
                    static std::atomic<int> n{0};
                    if (n.fetch_add(1) < 6)
                        GGML_LOG_WARN("hip-aql: node %zu (%s) carries extra %p, first word %p\n", i, k->name.c_str(),
                                      (void*)p.extra, (void*)p.extra[0]);
                }
                why = "a kernel node carries launch attributes";
                break;
            }
            if (!p.kernelParams) { why = "a kernel node has no kernelParams"; break; }
            std::vector<const void*> vals(k->ex_off.size(), nullptr);
            for (size_t a = 0; a < k->ex_off.size() && p.kernelParams[a]; ++a) vals[a] = p.kernelParams[a];
            const uint32_t grid[3] = { p.gridDim.x, p.gridDim.y, p.gridDim.z };
            const uint32_t block[3] = { p.blockDim.x, p.blockDim.y, p.blockDim.z };
            add_kernel(k, grid, block, p.sharedMemBytes, vals);
        } else if (type == hipGraphNodeTypeMemcpy) {
            hipMemcpy3DParms p{};
            if (hipGraphMemcpyNodeGetParams(nodes[i], &p) != hipSuccess) { why = "memcpy node params"; break; }
            if (p.srcArray || p.dstArray) { why = "a memcpy node copies an array"; break; }
            if (p.kind != hipMemcpyDeviceToDevice && p.kind != hipMemcpyDefault) {
                why = fmt("a memcpy node has kind %d", (int)p.kind);
                break;
            }
            const unsigned long long height = p.extent.height ? p.extent.height : 1;
            const unsigned long long depth = p.extent.depth ? p.extent.depth : 1;
            if (depth != 1) { why = "a memcpy node has depth > 1"; break; }
            const unsigned long long width = p.extent.width;
            const char* src = static_cast<const char*>(p.srcPtr.ptr) + p.srcPos.x;
            char* dst = static_cast<char*>(p.dstPtr.ptr) + p.dstPos.x;
            const unsigned long long spitch = height > 1 ? (p.srcPtr.pitch ? p.srcPtr.pitch : width) : 0;
            const unsigned long long dpitch = height > 1 ? (p.dstPtr.pitch ? p.dstPtr.pitch : width) : 0;
            if (!width || !src || !dst) { why = "a memcpy node copies nothing"; break; }
            Kernel* k = d_blit(device, &why);
            if (!k) { break; }
            const uint32_t grid[3] = { (uint32_t)std::min<unsigned long long>(2048, (width * height + 255) / 256), 1, 1 };
            const uint32_t block[3] = { 256, 1, 1 };
            const std::vector<const void*> vals = { &src, &dst, &width, &height, &spitch, &dpitch };
            add_kernel(k, grid, block, 0, vals);
            if (env_stats()) {
                static std::atomic<int> n{0};
                if (n.fetch_add(1) < 6)
                    GGML_LOG_WARN("hip-aql: memcpy node %zu: %llu x %llu bytes, kind %d\n", i, width, height, (int)p.kind);
            }
        } else if (type == hipGraphNodeTypeMemset) {
            hipMemsetParams p{};
            if (hipGraphMemsetNodeGetParams(nodes[i], &p) != hipSuccess) { why = "memset node params"; break; }
            if (p.elementSize != 1 && p.elementSize != 2 && p.elementSize != 4) {
                why = fmt("a memset node has element size %u", p.elementSize);
                break;
            }
            const unsigned long long height = p.height ? p.height : 1;
            const unsigned long long width = (unsigned long long)p.width * p.elementSize;
            const unsigned long long pitch = p.pitch ? p.pitch : width;
            if (!width || !p.dst) { why = "a memset node fills nothing"; break; }
            unsigned pattern = p.value;
            if (p.elementSize == 1) pattern = (p.value & 0xffu) * 0x01010101u;
            else if (p.elementSize == 2) pattern = (p.value & 0xffffu) * 0x00010001u;
            Kernel* k = d_fill(device, &why);
            if (!k) { break; }
            const uint32_t grid[3] = { (uint32_t)std::min<unsigned long long>(2048, (width * height + 255) / 256), 1, 1 };
            const uint32_t block[3] = { 256, 1, 1 };
            void* dst = p.dst;
            const std::vector<const void*> vals = { &dst, &width, &height, &pitch, &pattern };
            add_kernel(k, grid, block, 0, vals);
        } else {
            why = fmt("node %zu is type %d", i, (int)type);
            break;
        }
    }
    if (!why.empty()) {
        t->why = why;
        S().n_unsupported.fetch_add(1);
        tape_note(why);
    } else if (env_stats()) {
        static std::atomic<int> n{0};
        if (n.fetch_add(1) < 4)
            GGML_LOG_WARN("hip-aql: tape on device %d: %zu nodes, first %s, last %s\n", device, t->nodes.size(),
                          t->nodes.empty() ? "-" : t->nodes.front().k->name.c_str(),
                          t->nodes.empty() ? "-" : t->nodes.back().k->name.c_str());
        if (std::getenv("GGML_HIP_AQL_DUMP") && n.load() <= 3) {
            std::string line;
            for (const TapeNode& tn : t->nodes) {
                if (tn.kind == NodeKind::Hip) { line += " [hip]"; continue; }
                line += fmt(" %s%s:%ux%u", tn.chained ? "*" : "", tn.k->ident.c_str(), tn.grid[0], tn.grid[1]);
            }
            GGML_LOG_WARN("hip-aql: dump%s\n", line.c_str());
        }
    }
    S().n_tape.fetch_add(1);
    return t;
}

bool tape_play(void* tape_v, void* stream_v, int device) {
    Tape* t = (Tape*)tape_v;
    if (!t || !t->why.empty()) return false;
    Dev& d = S().dev[t->device];
    if (!d.ok || !d.k_store || !d.k_spin) return false;
    hipStream_t stream = (hipStream_t)stream_v;

    std::lock_guard<std::mutex> lk(d.mu);
    const int64_t t_play0 = env_host_stats() ? host_now_ns() : 0;
    unsigned long long g_in = ++d.gen;    // the stream's "earlier work is done" word for the open segment
    unsigned long long g_out = ++d.gen;   // the queue's "this segment is done" word
    if (env_stats()) {
        static std::atomic<int> n{0};
        if (n.fetch_add(1) < 4)
            GGML_LOG_WARN("hip-aql: replay on device %d: %zu nodes\n", t->device, t->nodes.size());
    }
    const uint32_t one[3] = { 1, 1, 1 };
    int unrung = 0;
    // the stream's earlier work done -> the queue's first packet waits for it
    const bool hst = env_host_stats();
    int64_t t_hip0 = hst ? host_now_ns() : 0;
    ggml_aql_store_kernel<<<1, 1, 0, stream>>>(d.gates, g_in);
    if (hst) host_stats().t_hip += host_now_ns() - t_hip0;
    bool seg_open = false;
    const auto open_segment = [&]() {
        unsigned char ka[kKargMax];
        unsigned long long* w = d.gates;
        const std::vector<const void*> vals = { &w, &g_in };
        const int64_t tp0 = hst ? host_now_ns() : 0;
        pack_karg(*d.k_spin, one, one, 0, vals, ka);
        if (hst) host_stats().t_pack += host_now_ns() - tp0;
        put_kernel(d, *d.k_spin, one, one, 0, ka, d.k_spin->karg_n, false, true, &unrung);
        seg_open = true;
    };
    const auto close_segment = [&]() {
        if (!seg_open) return;
        unsigned char ka[kKargMax];
        unsigned long long* w = d.gates + 1;
        const std::vector<const void*> vals = { &w, &g_out };
        const int64_t tp0 = hst ? host_now_ns() : 0;
        pack_karg(*d.k_store, one, one, 0, vals, ka);
        if (hst) host_stats().t_pack += host_now_ns() - tp0;
        put_kernel(d, *d.k_store, one, one, 0, ka, d.k_store->karg_n, false, false, &unrung);
        ring(d);
        const int64_t th0 = hst ? host_now_ns() : 0;
        ggml_aql_spin_kernel<<<1, 1, 0, stream>>>(d.gates + 1, g_out);
        if (hst) host_stats().t_hip += host_now_ns() - th0;
        seg_open = false;
        g_in = ++d.gen;
        g_out = ++d.gen;
    };
    open_segment();
    for (const TapeNode& tn : t->nodes) {
        if (tn.kind == NodeKind::Hip) {
            close_segment();
            if (hipGraphLaunch(tn.hip_exec, stream) != hipSuccess) {
                ring(d);
                return false;
            }
            ggml_aql_store_kernel<<<1, 1, 0, stream>>>(d.gates, g_in);
            open_segment();
            S().n_hip_nodes.fetch_add(1);
            continue;
        }
        put_kernel(d, *tn.k, tn.grid, tn.block, tn.shm, tn.karg.data(), tn.karg_n, tn.chained, false, &unrung);
        S().n_nodes.fetch_add(1);
        if (tn.chained) S().n_chained.fetch_add(1);
    }
    close_segment();
    S().n_replay.fetch_add(1);
    if (env_host_stats()) {
        HostStats& h = host_stats();
        h.t_play += host_now_ns() - t_play0;
        if (++h.n_play % 64 == 0) {
            const double n = (double) h.n_play * 1e3;
            fprintf(stderr, "hip-aql-host: plays %ld | ms/play: play %.2f put %.2f (wait_room %.2f, %.1f sleeps) ring %.2f "
                            "(hdp %.2f widx %.2f door %.2f) hip %.2f pack %.2f | nodes %.0f/play\n",
                    h.n_play, h.t_play / n, h.t_put / n, h.t_wait / n, (double) h.n_sleep / h.n_play, h.t_ring / n,
                    h.t_hdp / n, h.t_widx / n, h.t_door / n, h.t_hip / n, h.t_pack / n, (double) h.n_put / h.n_play);
        }
    }
    return true;
}

void tape_free(void* tape_v) {
    Tape* t = static_cast<Tape*>(tape_v);
    if (!t) return;
    for (TapeNode& n : t->nodes)
        if (n.hip_exec) hipGraphExecDestroy(n.hip_exec);
    delete t;
}

void log_stats() {
    State& s = S();
    if (!env_stats()) return;
    size_t n_func = 0, n_mod = 0;
    {
        Registry& r = reg();
        std::lock_guard<std::mutex> lk(r.mu);
        n_func = r.by_stub.size();
        n_mod = r.by_handle.size();
    }
    GGML_LOG_WARN("hip-aql: %s, %zu bundles, %zu kernels registered; %ld tapes (%ld unsupported), %ld replays, "
                  "%ld nodes (%ld chained)\n",
                  s.on ? "on" : "off", n_mod, n_func, s.n_tape.load(), s.n_unsupported.load(),
                  s.n_replay.load(), s.n_nodes.load(), s.n_chained.load());
    {
        std::lock_guard<std::mutex> lk(g_note_mu);
        for (const auto& kv : g_note) GGML_LOG_WARN("hip-aql: fallback %ld x %s\n", kv.second, kv.first.c_str());
        std::vector<std::pair<long, std::string>> v;
        for (const auto& kv : g_plain) v.emplace_back(kv.second, kv.first);
        std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        for (size_t i = 0; i < v.size() && i < 16; ++i)
            GGML_LOG_WARN("hip-aql: unchained %ld x %s\n", v[i].first, v[i].second.c_str());
    }
}

namespace {
const bool g_stats_at_exit = (std::atexit(log_stats), true);
}  // namespace

}  // namespace ggml_hip_aql

#endif  // GGML_IS_DEVICE_COMPILE
#endif  // GGML_USE_HIP

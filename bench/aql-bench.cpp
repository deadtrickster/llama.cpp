// aql-bench.cpp - stage 1 of the AQL dispatch port: what does one kernel boundary cost on gfx1201
// through a HIP graph against through a queue this program owns?
//
// Modes:
//   graph N reps    N dependent tiny kernels captured as a HIP graph, replayed reps times
//   eager N reps    the same N launches issued eagerly on the HIP stream
//   aql N reps      N dependent tiny kernels as AQL packets with the barrier bit (in-order)
//   aql-free N reps N independent tiny kernels as AQL packets without the barrier bit
//   aql-chain N reps N dependent tiny_chain kernels without the barrier bit, waiting in their
//                    prologue on the queue's completion counter
//   verify          64 chained inc kernels and 64 barrier-bit inc kernels, both must reach 64
//
// The code object is read from this program's own .hip_fatbin section (the same path the fork will
// use), parsed for the kernels' argument layout, and loaded into an HSA executable.
#include <hip/hip_runtime.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <hsa/amd_hsa_queue.h>
#include <hsa/amd_hsa_signal.h>

#include <dlfcn.h>
#include <link.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cctype>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "aql-code.h"

extern "C" void bench_launch_tiny(float* p, int n, unsigned blocks, unsigned threads, hipStream_t s);
extern "C" void bench_launch_tiny_chain(float* p, int n, unsigned blocks, unsigned threads, hipStream_t s);
extern "C" void bench_launch_touch(unsigned* x, hipStream_t s);

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    printf("%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); exit(1); } } while (0)

namespace {

constexpr uint32_t kQueuePackets = 4096;
constexpr uint32_t kKargSlot     = 1024;
constexpr uint32_t kKargMax      = kKargSlot - 256;
constexpr int      kReserveMargin = 4;

constexpr uint64_t kChainOff   = 992;
constexpr uint64_t kChainMagic = 0x3130434e48434452ull;
constexpr uint64_t kChainCheck = 0x9e3779b97f4a7c15ull;

struct Kernel {
    uint64_t object = 0;
    uint32_t kernarg_size = 0, group_size = 0, private_size = 0;
    std::vector<uint32_t> ex_off, ex_size;
    int32_t hid[16];
    uint8_t hid_size[16];
    std::string name;
};

struct Device {
    hsa_agent_t agent{};
    std::vector<std::string> isas;
    std::string isa;
    hsa_amd_memory_pool_t vram{};
    bool has_vram = false;
    bool host_kargs = false;
    volatile uint32_t* hdp = nullptr;
    uint64_t kfd_id = 0;
};

std::vector<Device> g_dev;
std::map<std::string, Kernel> g_kernels;
std::map<std::string, std::pair<const void*, size_t>> g_bundle;  // symbol -> code object

uint64_t now_ns() {
    return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ------------------------------------------------------------------ the fat binary in this process

struct PhdrFind { uintptr_t base = 0; bool found = false; };

int phdr_cb(struct dl_phdr_info* info, size_t, void* data) {
    auto* f = static_cast<PhdrFind*>(data);
    if (info->dlpi_name && info->dlpi_name[0] == '\0') {
        f->base = (uintptr_t)info->dlpi_addr;
        f->found = true;
        return 1;
    }
    return 0;
}

bool read_own_fatbin(const void** out, size_t* out_len) {
    PhdrFind f;
    dl_iterate_phdr(phdr_cb, &f);
    if (!f.found) { printf("no main program in dl_iterate_phdr\n"); return false; }
    FILE* fp = fopen("/proc/self/exe", "rb");
    if (!fp) return false;
    std::vector<unsigned char> elf;
    fseek(fp, 0, SEEK_END);
    const long len = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    elf.resize((size_t)len);
    if (fread(elf.data(), 1, elf.size(), fp) != elf.size()) { fclose(fp); return false; }
    fclose(fp);
    uint64_t shoff = 0;
    uint16_t shentsize = 0, shnum = 0, shstrndx = 0;
    std::memcpy(&shoff, elf.data() + 40, 8);
    std::memcpy(&shentsize, elf.data() + 58, 2);
    std::memcpy(&shnum, elf.data() + 60, 2);
    std::memcpy(&shstrndx, elf.data() + 62, 2);
    if (shoff + (uint64_t)shentsize * shnum > elf.size()) return false;
    const unsigned char* str = elf.data() + [&] {
        uint64_t o = 0;
        std::memcpy(&o, elf.data() + shoff + (uint64_t)shstrndx * shentsize + 24, 8);
        return o;
    }();
    for (uint16_t i = 0; i < shnum; ++i) {
        const unsigned char* sh = elf.data() + shoff + (uint64_t)i * shentsize;
        uint32_t name = 0;
        uint64_t addr = 0, size = 0;
        std::memcpy(&name, sh, 4);
        std::memcpy(&addr, sh + 16, 8);
        std::memcpy(&size, sh + 32, 8);
        if (std::strcmp((const char*)str + name, ".hip_fatbin") != 0) continue;
        *out = (const void*)(f.base + addr);
        *out_len = (size_t)size;
        return true;
    }
    printf("no .hip_fatbin section\n");
    return false;
}

// Walk the concatenated clang offload bundles, record each kernel's code object.
bool scan_fatbin(const void* fat, size_t len, const std::vector<std::string>& isas) {
    const unsigned char* b = static_cast<const unsigned char*>(fat);
    size_t off = 0;
    int bundles = 0, kernels = 0;
    while (off + 32 <= len && std::memcmp(b + off, "__CLANG_OFFLOAD_BUNDLE__", 23) == 0) {
        size_t blen = 0;
        const void* co = nullptr;
        size_t co_size = 0;
        std::string why;
        if (!aql_code::bundle_code_object(b + off, isas, &co, &co_size, &blen, &why)) {
            printf("bundle %d: %s\n", bundles, why.c_str());
            if (!blen) break;
            off += blen;
            continue;
        }
        ++bundles;
        std::vector<aql_code::KernelMeta> ks;
        if (aql_code::code_object_kernels(co, co_size, &ks, &why)) {
            for (auto& k : ks) {
                g_bundle[k.symbol] = { co, co_size };
                ++kernels;
                if (std::getenv("AQL_BENCH_LIST")) printf("  kernel %s\n", k.symbol.c_str());
            }
        } else {
            printf("bundle %d: %s\n", bundles, why.c_str());
        }
        off += blen;
    }
    printf("fatbin: %zu MB, %d bundles, %d kernels\n", len >> 20, bundles, kernels);
    return bundles > 0;
}

// ------------------------------------------------------------------ HSA

hsa_status_t collect_gpu(hsa_agent_t a, void* data) {
    hsa_device_type_t t;
    if (hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &t) != HSA_STATUS_SUCCESS) return HSA_STATUS_SUCCESS;
    if (t == HSA_DEVICE_TYPE_GPU) static_cast<std::vector<hsa_agent_t>*>(data)->push_back(a);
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

hsa_status_t find_vram(hsa_amd_memory_pool_t p, void* data) {
    Device* d = static_cast<Device*>(data);
    hsa_amd_segment_t seg;
    uint32_t flags = 0;
    bool alloc = false;
    hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg);
    if (seg != HSA_AMD_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;
    hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags);
    hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED, &alloc);
    if (!d->has_vram && alloc && (flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED)) {
        d->vram = p;
        d->has_vram = true;
    }
    return HSA_STATUS_SUCCESS;
}

bool init_hsa() {
    if (hsa_init() != HSA_STATUS_SUCCESS) { printf("hsa_init failed\n"); return false; }
    std::vector<hsa_agent_t> gpus;
    hsa_iterate_agents(collect_gpu, &gpus);
    int n = 0;
    CK(hipGetDeviceCount(&n));
    g_dev.resize((size_t)n);
    for (int i = 0; i < n; ++i) {
        char bus[64] = {0};
        unsigned dom = 0, b = 0, d = 0, f = 0;
        CK(hipDeviceGetPCIBusId(bus, (int)sizeof bus, i));
        if (std::sscanf(bus, "%x:%x:%x.%x", &dom, &b, &d, &f) != 4) return false;
        const uint32_t want = (b << 8) | (d << 3) | f;
        bool found = false;
        for (hsa_agent_t a : gpus) {
            uint32_t bdf = 0, adom = 0;
            hsa_agent_get_info(a, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_BDFID, &bdf);
            hsa_agent_get_info(a, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_DOMAIN, &adom);
            if (bdf != want || adom != dom) continue;
            Device& dv = g_dev[(size_t)i];
            dv.agent = a;
            char name[64] = {0};
            hsa_agent_get_info(a, HSA_AGENT_INFO_NAME, name);
            dv.isa = name;
            hsa_agent_iterate_isas(a, collect_isa, &dv.isas);
            hsa_agent_get_info(a, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_DRIVER_UID, &dv.kfd_id);
            hsa_amd_agent_iterate_memory_pools(a, find_vram, &dv);
            found = true;
            break;
        }
        if (!found || !g_dev[(size_t)i].has_vram) { printf("no HSA agent for device %d\n", i); return false; }
        hsa_amd_hdp_flush_t hdp{};
        if (hsa_agent_get_info(g_dev[(size_t)i].agent, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_HDP_FLUSH, &hdp) ==
            HSA_STATUS_SUCCESS)
            g_dev[(size_t)i].hdp = hdp.HDP_MEM_FLUSH_CNTL;
        printf("device %d: %s, isas %zu, hdp %s\n", i, g_dev[(size_t)i].isa.c_str(),
               g_dev[(size_t)i].isas.size(), g_dev[(size_t)i].hdp ? "yes" : "no");
    }
    return true;
}

// The mangled symbol of a kernel called `name`: _Z<len><name>... (C++), _ZL<len><name>... (static
// C++), or name itself (C).
bool kernel_symbol(const std::string& name, std::string* sym) {
    for (const auto& kv : g_bundle) {
        const std::string& s = kv.first;
        if (s.size() < 3 || s.compare(s.size() - 3, 3, ".kd") != 0) continue;
        const std::string n = s.substr(0, s.size() - 3);
        if (n == name) { *sym = s; return true; }
        size_t i = n.compare(0, 2, "_Z") == 0 ? 2 : 0;
        if (i == 0) continue;
        if (n.compare(i, 1, "L") == 0) ++i;
        while (i < n.size() && n[i] >= '0' && n[i] <= '9') ++i;
        if (n.compare(i, name.size(), name) != 0) continue;
        if (i + name.size() == n.size()) { *sym = s; return true; }
        const unsigned char c = (unsigned char)n[i + name.size()];
        if (!(std::islower(c) || std::isdigit(c) || c == '_')) { *sym = s; return true; }
    }
    return false;
}

bool resolve_kernel(const std::string& name, Kernel* out) {
    auto it = g_kernels.find(name);
    if (it != g_kernels.end()) { *out = it->second; return true; }
    std::string sym;
    if (!kernel_symbol(name, &sym)) { printf("no code object for %s\n", name.c_str()); return false; }
    auto bi = g_bundle.find(sym);
    if (bi == g_bundle.end()) { printf("no code object for %s\n", sym.c_str()); return false; }
    const Device& d = g_dev[0];
    hsa_code_object_reader_t rd;
    hsa_executable_t ex;
    if (hsa_code_object_reader_create_from_memory(bi->second.first, bi->second.second, &rd) != HSA_STATUS_SUCCESS ||
        hsa_executable_create_alt(HSA_PROFILE_FULL, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT, nullptr, &ex) !=
            HSA_STATUS_SUCCESS ||
        hsa_executable_load_agent_code_object(ex, d.agent, rd, nullptr, nullptr) != HSA_STATUS_SUCCESS ||
        hsa_executable_freeze(ex, nullptr) != HSA_STATUS_SUCCESS) {
        printf("could not load %s on %s\n", sym.c_str(), d.isa.c_str());
        return false;
    }
    hsa_executable_symbol_t s;
    if (hsa_executable_get_symbol_by_name(ex, sym.c_str(), &d.agent, &s) != HSA_STATUS_SUCCESS) {
        printf("no symbol %s in the executable\n", sym.c_str());
        return false;
    }
    Kernel k;
    k.name = name;
    hsa_executable_symbol_get_info(s, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &k.object);
    hsa_executable_symbol_get_info(s, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE, &k.kernarg_size);
    hsa_executable_symbol_get_info(s, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE, &k.group_size);
    hsa_executable_symbol_get_info(s, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE, &k.private_size);
    std::vector<aql_code::KernelMeta> ks;
    std::string why;
    if (!aql_code::code_object_kernels(bi->second.first, bi->second.second, &ks, &why)) {
        printf("metadata: %s\n", why.c_str());
        return false;
    }
    const aql_code::KernelMeta* meta = nullptr;
    for (auto& m : ks) if (m.symbol == sym) { meta = &m; break; }
    if (!meta) { printf("no metadata for %s\n", sym.c_str()); return false; }
    if (meta->dynamic_stack) { printf("%s uses a dynamic stack\n", name.c_str()); return false; }
    for (int h = 0; h < 16; ++h) { k.hid[h] = -1; k.hid_size[h] = 0; }
    for (const auto& a : meta->args) {
        if (a.hidden == aql_code::Hidden::None) {
            k.ex_off.push_back(a.offset);
            k.ex_size.push_back(a.size);
        } else if (a.hidden == aql_code::Hidden::Unsupported) {
            printf("%s takes implicit argument %s\n", name.c_str(), a.kind.c_str());
            return false;
        } else if (a.hidden != aql_code::Hidden::Pad) {
            k.hid[(int)a.hidden] = (int32_t)a.offset;
            k.hid_size[(int)a.hidden] = (uint8_t)a.size;
        }
    }
    if (k.kernarg_size > kKargMax) { printf("%s kernarg %u too large\n", name.c_str(), k.kernarg_size); return false; }
    g_kernels[name] = k;
    *out = k;
    return true;
}

// ------------------------------------------------------------------ the AQL queue

struct Queue {
    hsa_queue_t* q = nullptr;
    uint64_t mask = 0;
    char* karg = nullptr;
    volatile uint32_t* hdp = nullptr;
    uint64_t wr = 0;
    uint64_t rd = 0;
    int64_t last_sys_acq = -4096;
    uint64_t* chain_ctr = nullptr;
    uint64_t chain_issued = 0;

    bool create(Device& d) {
        if (hsa_queue_create(d.agent, kQueuePackets, HSA_QUEUE_TYPE_SINGLE, nullptr, nullptr, UINT32_MAX,
                             UINT32_MAX, &q) != HSA_STATUS_SUCCESS) {
            printf("hsa_queue_create failed\n");
            return false;
        }
        mask = q->size - 1;
        void* ka = nullptr;
        hsa_amd_memory_pool_t kpool = d.host_kargs ? d.vram : d.vram;
        if (hsa_amd_memory_pool_allocate(kpool, (size_t)(mask + 2) * kKargSlot, 0, &ka) != HSA_STATUS_SUCCESS) {
            printf("kernarg ring allocation failed\n");
            return false;
        }
        hsa_agent_t cpu{};
        hsa_iterate_agents([](hsa_agent_t a, void* data) -> hsa_status_t {
            hsa_device_type_t t;
            if (hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &t) == HSA_STATUS_SUCCESS && t == HSA_DEVICE_TYPE_CPU) {
                *static_cast<hsa_agent_t*>(data) = a;
                return HSA_STATUS_INFO_BREAK;
            }
            return HSA_STATUS_SUCCESS;
        }, &cpu);
        if (hsa_amd_agents_allow_access(1, &cpu, nullptr, ka) != HSA_STATUS_SUCCESS) {
            printf("kernarg ring access failed\n");
            return false;
        }
        karg = static_cast<char*>(ka);
        hdp = d.hdp;
        chain_ctr = reinterpret_cast<uint64_t*>(karg + (size_t)(mask + 1) * kKargSlot);
        *chain_ctr = 0;
        return true;
    }

    void wait_room() {
        while (wr + kReserveMargin - rd > mask + 1) {
            rd = hsa_queue_load_read_index_scacquire(q);
            if (wr + kReserveMargin - rd > mask + 1) {
                const timespec ts{0, 100000};
                nanosleep(&ts, nullptr);
            }
        }
    }

    void host_writes_out() {
        __atomic_thread_fence(__ATOMIC_RELEASE);
        if (hdp) *hdp = 1;
    }

    // Build the kernarg block for `k` from the explicit arguments, fill the packet, publish it.
    void dispatch(const Kernel& k, dim3 g, dim3 b, void** args, size_t shm, bool barrier,
                  bool chain, bool bare, hsa_signal_t done, bool first) {
        const uint64_t gx = (uint64_t)g.x * b.x, gy = (uint64_t)g.y * b.y, gz = (uint64_t)g.z * b.z;
        unsigned char ka[kKargMax];
        const uint32_t n = (k.kernarg_size + 15u) & ~15u;
        std::memset(ka, 0, n);
        for (uint16_t i = 0; i < k.ex_off.size(); ++i) std::memcpy(ka + k.ex_off[i], args[i], k.ex_size[i]);
        auto put = [&](int h, uint64_t v) {
            if (k.hid[h] >= 0) std::memcpy(ka + k.hid[h], &v, k.hid_size[h]);
        };
        put(2 /*BlockCountX*/, g.x); put(3, g.y); put(4, g.z);
        put(5 /*GroupSizeX*/, b.x); put(6, b.y); put(7, b.z);
        put(14 /*GridDims*/, 3);
        put(15 /*DynamicLds*/, shm);

        wait_room();
        const uint64_t idx = wr;
        char* slot = karg + (size_t)(idx & mask) * kKargSlot;
        std::memcpy(slot, ka, n);
        auto* p = static_cast<hsa_kernel_dispatch_packet_t*>(q->base_address) + (idx & mask);
        p->workgroup_size_x = (uint16_t)b.x;
        p->workgroup_size_y = (uint16_t)b.y;
        p->workgroup_size_z = (uint16_t)b.z;
        p->reserved0 = 0;
        p->grid_size_x = (uint32_t)gx;
        p->grid_size_y = (uint32_t)gy;
        p->grid_size_z = (uint32_t)gz;
        p->private_segment_size = k.private_size;
        p->group_segment_size = k.group_size + (uint32_t)shm;
        p->kernel_object = k.object;
        p->kernarg_address = (void*)slot;
        p->reserved2 = 0;
        p->completion_signal = done;
        if (chain) {
            uint64_t rec[4] = { kChainMagic, chain_issued, (uint64_t)(uintptr_t)chain_ctr, 0 };
            rec[3] = rec[0] ^ rec[1] ^ rec[2] ^ kChainCheck;
            std::memcpy(slot + kChainOff, rec, sizeof rec);
        }
        const bool lap = (int64_t)idx - last_sys_acq >= (int64_t)(kQueuePackets / 2);
        const int acq = (first || lap) ? HSA_FENCE_SCOPE_SYSTEM
                                       : (bare ? HSA_FENCE_SCOPE_NONE : HSA_FENCE_SCOPE_AGENT);
        if (acq == HSA_FENCE_SCOPE_SYSTEM) last_sys_acq = (int64_t)idx;
        const uint16_t hdr = (uint16_t)((HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE) |
                                        ((barrier ? 1u : 0u) << HSA_PACKET_HEADER_BARRIER) |
                                        (acq << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
                                        (HSA_FENCE_SCOPE_AGENT << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE));
        constexpr uint16_t setup = 3u << HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS;
        wr = idx + 1;
        host_writes_out();
        __atomic_store_n(reinterpret_cast<uint32_t*>(p), (uint32_t)hdr | ((uint32_t)setup << 16),
                         __ATOMIC_RELEASE);
        if (chain) chain_issued += g.x * g.y * g.z;
    }

    void ring() {
        host_writes_out();
        hsa_queue_store_write_index_screlease(q, wr);
        hsa_signal_store_relaxed(q->doorbell_signal, (hsa_signal_value_t)(wr - 1));
    }
};

}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "graph";
    const int N = argc > 2 ? atoi(argv[2]) : 2000;
    const int reps = argc > 3 ? atoi(argv[3]) : 50;
    // argv[4] "touch" for the 1-block kernel (the pure dispatch floor), else the grid's block count
    const bool touch = argc > 4 && std::strcmp(argv[4], "touch") == 0;
    const unsigned blocks = argc > 4 && atoi(argv[4]) > 0 ? (unsigned) atoi(argv[4]) : 16;
    const unsigned threads = argc > 5 && atoi(argv[5]) > 0 ? (unsigned) atoi(argv[5]) : 256;
    const int n = 4096;

    CK(hipSetDevice(0));
    if (!init_hsa()) return 1;

    float* d_p = nullptr;
    CK(hipMalloc(&d_p, (size_t)n * sizeof(float)));
    CK(hipMemset(d_p, 0, (size_t)n * sizeof(float)));
    hipStream_t stream;
    CK(hipStreamCreate(&stream));

    if (mode == "verify") {
        // Chained and barrier-bit increments: each of 64 launches adds one to x[0].
        const void* fat = nullptr;
        size_t fat_len = 0;
        if (!read_own_fatbin(&fat, &fat_len)) return 1;
        if (!scan_fatbin(fat, fat_len, g_dev[0].isas)) return 1;
        Kernel kinc, kinc_chain;
        if (!resolve_kernel("bench_inc", &kinc) || !resolve_kernel("bench_inc_chain", &kinc_chain)) return 1;
        Queue q;
        if (!q.create(g_dev[0])) return 1;
        unsigned* d_x = nullptr;
        CK(hipMalloc(&d_x, sizeof(unsigned)));
        hsa_signal_t sig;
        hsa_signal_create(1, 0, nullptr, &sig);
        for (int arm = 0; arm < 2; ++arm) {
            CK(hipMemset(d_x, 0, sizeof(unsigned)));
            const Kernel& k = arm == 0 ? kinc : kinc_chain;
            const int count = 64;
            for (int i = 0; i < count; ++i) {
                void* args[1] = { &d_x };
                q.dispatch(k, dim3(1), dim3(1), args, 0, arm == 0, arm == 1, false,
                           i + 1 == count ? sig : hsa_signal_t{0}, i == 0);
            }
            q.ring();
            while (hsa_signal_load_scacquire(sig) != 0) {}
            hsa_signal_store_relaxed(sig, 1);
            unsigned got = 0;
            CK(hipMemcpy(&got, d_x, sizeof(unsigned), hipMemcpyDeviceToHost));
            printf("%s: x[0] = %u, want %d -> %s\n", arm == 0 ? "barrier-bit inc" : "chained inc",
                   got, count, got == (unsigned)count ? "OK" : "FAIL");
        }
        hsa_signal_destroy(sig);
        return 0;
    }

    if (mode == "graph" || mode == "eager") {
        const bool touch = argc > 4 && std::strcmp(argv[4], "touch") == 0;
        unsigned* d_x = nullptr;
        if (touch) {
            CK(hipMalloc(&d_x, sizeof(unsigned)));
            CK(hipMemset(d_x, 0, sizeof(unsigned)));
        }
        auto launch = [&] {
            if (touch) bench_launch_touch(d_x, stream);
            else bench_launch_tiny(d_p, n, blocks, threads, stream);
        };
        if (mode == "graph") {
            hipGraph_t graph = nullptr;
            hipGraphExec_t exec = nullptr;
            CK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
            for (int i = 0; i < N; ++i) launch();
            CK(hipStreamEndCapture(stream, &graph));
            CK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            for (int w = 0; w < 5; ++w) CK(hipGraphLaunch(exec, stream));
            CK(hipStreamSynchronize(stream));
            hipEvent_t e0, e1;
            CK(hipEventCreate(&e0));
            CK(hipEventCreate(&e1));
            const uint64_t h0 = now_ns();
            CK(hipEventRecord(e0, stream));
            for (int r = 0; r < reps; ++r) CK(hipGraphLaunch(exec, stream));
            CK(hipEventRecord(e1, stream));
            CK(hipEventSynchronize(e1));
            const uint64_t h1 = now_ns();
            float ms = 0;
            CK(hipEventElapsedTime(&ms, e0, e1));
            printf("%s%s %d x %d reps: device %.0f ns/node, host %.0f ns/node\n", mode.c_str(),
                   touch ? " touch" : "", N, reps,
                   ms * 1e6 / (reps * (double)N), (double)(h1 - h0) / (reps * (double)N));
        } else {
            for (int w = 0; w < 5; ++w) bench_launch_tiny(d_p, n, blocks, threads, stream);
            CK(hipStreamSynchronize(stream));
            hipEvent_t e0, e1;
            CK(hipEventCreate(&e0));
            CK(hipEventCreate(&e1));
            const uint64_t h0 = now_ns();
            CK(hipEventRecord(e0, stream));
            for (int r = 0; r < reps; ++r)
                for (int i = 0; i < N; ++i) launch();
            CK(hipEventRecord(e1, stream));
            CK(hipEventSynchronize(e1));
            const uint64_t h1 = now_ns();
            float ms = 0;
            CK(hipEventElapsedTime(&ms, e0, e1));
            printf("eager%s %d x %d reps: device %.0f ns/node, host %.0f ns/node\n",
                   touch ? " touch" : "", N, reps,
                   ms * 1e6 / (reps * (double)N), (double)(h1 - h0) / (reps * (double)N));
        }
        return 0;
    }

    const bool touch = argc > 4 && std::strcmp(argv[4], "touch") == 0;
    const bool chain = std::strncmp(mode.c_str(), "aql-chain", 9) == 0;
    const bool barrier = mode == "aql";
    const bool bare = mode == "aql-bare" || mode == "aql-chain-bare";
    const void* fat = nullptr;
    size_t fat_len = 0;
    if (!read_own_fatbin(&fat, &fat_len)) return 1;
    if (!scan_fatbin(fat, fat_len, g_dev[0].isas)) return 1;
    Kernel k;
    const char* kname = touch ? (chain ? "bench_touch_chain" : "bench_touch")
                              : (chain ? "bench_tiny_chain" : "bench_tiny");
    if (!resolve_kernel(kname, &k)) return 1;
    printf("%s%s: kernel %s, kernarg %u, group %u, private %u, explicit %zu\n", mode.c_str(),
           touch ? " touch" : "", k.name.c_str(), k.kernarg_size, k.group_size, k.private_size,
           k.ex_off.size());
    Queue q;
    if (!q.create(g_dev[0])) return 1;
    hsa_signal_t sig;
    hsa_signal_create(1, 0, nullptr, &sig);

    unsigned* d_x = nullptr;
    CK(hipMalloc(&d_x, sizeof(unsigned)));
    CK(hipMemset(d_x, 0, sizeof(unsigned)));

    // For the independent arm each packet works on its own 4 KB slice of a larger buffer.
    std::vector<float*> ptrs((size_t)N);
    float* big = nullptr;
    const bool independent = !barrier && !chain;
    if (independent && !touch) {
        CK(hipMalloc(&big, (size_t)N * 1024 * sizeof(float)));
        for (int i = 0; i < N; ++i) ptrs[(size_t)i] = big + (size_t)i * 1024;
    }
    for (int i = 0; i < N; ++i) if (!independent || touch) ptrs[(size_t)i] = d_p;

    auto run_one = [&] {
        for (int i = 0; i < N; ++i) {
            float* p = ptrs[(size_t)i];
            int nn = (independent && !touch) ? 1024 : n;
            void* args[2] = { &p, &nn };
            void* targs[1] = { &d_x };
            q.dispatch(k, dim3(touch ? 1 : blocks), dim3(touch ? 1 : threads), touch ? targs : args, 0,
                       barrier, chain, bare, i + 1 == N ? sig : hsa_signal_t{0}, i == 0);
        }
        q.ring();
    };

    // warm up
    for (int w = 0; w < 3; ++w) {
        run_one();
        while (hsa_signal_load_scacquire(sig) != 0) {}
        hsa_signal_store_relaxed(sig, 1);
    }
    uint64_t host_ns = 0, wall_ns = 0;
    for (int r = 0; r < reps; ++r) {
        const uint64_t t0 = now_ns();
        run_one();
        const uint64_t t1 = now_ns();
        while (hsa_signal_load_scacquire(sig) != 0) {}
        const uint64_t t2 = now_ns();
        hsa_signal_store_relaxed(sig, 1);
        host_ns += t1 - t0;
        wall_ns += t2 - t0;
    }
    printf("%s%s %d x %d reps: device %.0f ns/node, host %.0f ns/node\n", mode.c_str(),
           touch ? " touch" : "", N, reps, (double)(wall_ns - host_ns) / (reps * (double)N),
           (double)host_ns / (reps * (double)N));
    hsa_signal_destroy(sig);
    return 0;
}

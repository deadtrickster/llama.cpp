#include "ggml-cuda.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include "ggml-cuda/allreduce.cuh"
#include "ggml-cuda/common-arch.cuh"
#include "ggml-cuda/common-context.cuh"
#include "ggml-cuda/ctx-state.cuh"
#include "ggml-cuda/common-launch.cuh"
#include "ggml-cuda/graph.cuh"
#include "ggml-cuda/p2p-probe.cuh"
#include "ggml-cuda/longterm-pin.h"
#include "ggml-cuda/graph-cache.h"
#include "ggml-cuda/pool-leg.h"
#include "ggml-cuda/acc.cuh"
#include "ggml-cuda/add-id.cuh"
#include "ggml-cuda/arange.cuh"
#include "ggml-cuda/argmax.cuh"
#include "ggml-cuda/argsort.cuh"
#include "ggml-cuda/batch-copy.cuh"
#include "ggml-cuda/binbcast.cuh"
#include "ggml-cuda/clamp.cuh"
#include "ggml-cuda/col2im-1d.cuh"
#include "ggml-cuda/concat.cuh"
#include "ggml-cuda/conv-transpose-1d.cuh"
#include "ggml-cuda/conv2d.cuh"
#include "ggml-cuda/conv2d-dw.cuh"
#include "ggml-cuda/conv2d-transpose.cuh"
#include "ggml-cuda/conv3d.cuh"
#include "ggml-cuda/convert.cuh"
#include "ggml-cuda/count-equal.cuh"
#include "ggml-cuda/cpy.cuh"
#include "ggml-cuda/cross-entropy-loss.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/diag.cuh"
#include "ggml-cuda/fattn.cuh"
#include "ggml-cuda/det-hash.cuh"
#include "ggml-cuda/fusion.cuh"
#include "ggml-cuda/fwht.cuh"
#include "ggml-cuda/getrows.cuh"
#include "ggml-cuda/im2col.cuh"
#include "ggml-cuda/internal-ops.cuh"
#include "ggml-cuda/mm.cuh"
#include "ggml-cuda/moe-f16.cuh"
#include "ggml-cuda/mmvf.cuh"
#include "ggml-cuda/norm.cuh"
#include "ggml-cuda/opt-step-adamw.cuh"
#include "ggml-cuda/opt-step-sgd.cuh"
#include "ggml-cuda/out-prod.cuh"
#include "ggml-cuda/pad.cuh"
#include "ggml-cuda/pool2d.cuh"
#include "ggml-cuda/pool1d.cuh"
#include "ggml-cuda/rope.cuh"
#include "ggml-cuda/roll.cuh"
#include "ggml-cuda/scale.cuh"
#include "ggml-cuda/sleep.cuh"
#include "ggml-cuda/softmax.cuh"
#include "ggml-cuda/ssm-conv.cuh"
#include "ggml-cuda/ssm-scan.cuh"
#include "ggml-cuda/sum.cuh"
#include "ggml-cuda/sumrows.cuh"
#include "ggml-cuda/top-k.cuh"
#include "ggml-cuda/mean.cuh"
#include "ggml-cuda/tsembd.cuh"
#include "ggml-cuda/unary.cuh"
#include "ggml-cuda/upscale.cuh"
#include "ggml-cuda/wkv.cuh"
#include "ggml-cuda/gla.cuh"
#include "ggml-cuda/gated_delta_net.cuh"
#include "ggml-cuda/dsv4-hc.cuh"
#include "ggml-cuda/set.cuh"
#include "ggml-cuda/set-rows.cuh"
#include "ggml-cuda/pad_reflect_1d.cuh"
#include "ggml-cuda/solve_tri.cuh"
#include "ggml-cuda/tri.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/fill.cuh"
#include "ggml-cuda/lightning-indexer.cuh"
#include "ggml-cuda/top-k-mask.cuh"
#include "ggml-cuda/lim-mask.cuh"
#include "ggml-cuda/moe-route.cuh"
#include "ggml.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cinttypes>
#include <climits>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cfloat>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
#include "ggml-backend-dl.h"
#include <nvml.h>
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)

static_assert(sizeof(half) == sizeof(ggml_fp16_t), "wrong fp16 size");

#define GGML_LOG_WARN_ONCE(str) \
    { static std::once_flag warn_flag; std::call_once(warn_flag, []() { GGML_LOG_WARN(str); }); }

[[noreturn]]
void ggml_cuda_error(const char * stmt, const char * func, const char * file, int line, const char * msg) {
    int id = -1; // in case cudaGetDevice fails
    (void)cudaGetDevice(&id);

    GGML_LOG_ERROR(GGML_CUDA_NAME " error: %s\n", msg);
    GGML_LOG_ERROR("  current device: %d, in function %s at %s:%d\n", id, func, file, line);
    GGML_LOG_ERROR("  %s\n", stmt);
    // abort with GGML_ABORT to get a stack trace
    GGML_ABORT(GGML_CUDA_NAME " error");
}

// map a (possibly virtual) device id to the physical CUDA device that backs it
static int ggml_cuda_get_physical_device(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_device;
}

// this is faster on Windows
// probably because the Windows CUDA libraries forget to make this check before invoking the drivers
void ggml_cuda_set_device(int device) {
    // translate the (possibly virtual) device id to the physical CUDA device that backs it
    const int physical_device = ggml_cuda_get_physical_device(device);

    int current_device;
    CUDA_CHECK(cudaGetDevice(&current_device));

    if (physical_device == current_device) {
        return;
    }

    CUDA_CHECK(cudaSetDevice(physical_device));
}

int ggml_cuda_get_device() {
    int id;
    CUDA_CHECK(cudaGetDevice(&id));
    return id;
}

static bool ggml_cuda_env_flag(const char * name) {
    const char * env = getenv(name);
    return env != nullptr && std::atoi(env) != 0;
}

static int ggml_cuda_env_int(const char * name, int default_value) {
    const char * env = getenv(name);
    return env != nullptr ? std::atoi(env) : default_value;
}

static bool ggml_cuda_env_set(const char * name) {
    return getenv(name) != nullptr;
}

static bool ggml_cuda_unified_memory_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_ENABLE_UNIFIED_MEMORY");
    return enabled;
}

static bool ggml_cuda_pinned_memory_disabled() {
    static const bool disabled = ggml_cuda_env_flag("GGML_CUDA_NO_PINNED");
    return disabled;
}

// [longterm-pin] GGML_HIP_LONGTERM_PIN=1: pinned host buffers and registered host ranges are also pinned long term
// (see longterm-pin.h), keyed by their start; a range the kernel refuses is used as before
static bool ggml_cuda_longterm_pin_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_HIP_LONGTERM_PIN");
    return enabled;
}

static std::mutex & ggml_cuda_longterm_pin_mutex() {
    static std::mutex m;
    return m;
}

static std::unordered_map<const void *, ggml_longterm_pin> & ggml_cuda_longterm_pins() {
    static std::unordered_map<const void *, ggml_longterm_pin> pins;
    return pins;
}

static void ggml_cuda_longterm_pin(void * ptr, size_t size) {
    if (!ggml_cuda_longterm_pin_enabled() || ptr == nullptr) {
        return;
    }
    ggml_longterm_pin pin;
    if (!pin.pin(ptr, size)) {
        static bool said = false;
        if (!said) {
            said = true;
            GGML_LOG_WARN("%s: [longterm-pin] %.2f MiB could not be pinned long term (io_uring blocked or RLIMIT_MEMLOCK "
                    "too low), used as before\n", __func__, size / 1048576.0);
        }
        return;
    }
    std::lock_guard<std::mutex> lock(ggml_cuda_longterm_pin_mutex());
    ggml_cuda_longterm_pins().emplace(ptr, std::move(pin));
}

static void ggml_cuda_longterm_unpin(const void * ptr) {
    if (!ggml_cuda_longterm_pin_enabled() || ptr == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(ggml_cuda_longterm_pin_mutex());
    ggml_cuda_longterm_pins().erase(ptr);
}

static void * ggml_cuda_host_malloc(size_t size) {
    if (ggml_cuda_pinned_memory_disabled()) {
        return nullptr;
    }

    void * ptr = nullptr;
    cudaError_t err = cudaMallocHost((void **) &ptr, size);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_DEBUG("%s: failed to allocate %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return nullptr;
    }

    return ptr;
}

static bool ggml_cuda_register_host_enabled() {
#if defined(_WIN32) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int def = 1;
#else
    // pinning the mmap'd model hung or slowed some Linux systems (#6149), and the open kernel modules cannot pin read-only memory
    const int def = 0;
#endif
    static const bool enabled = ggml_cuda_env_int("GGML_CUDA_REGISTER_HOST", def) != 0 && !ggml_cuda_pinned_memory_disabled();
    return enabled;
}

static bool ggml_cuda_fusion_disabled() {
    static const bool disabled = ggml_cuda_env_flag("GGML_CUDA_DISABLE_FUSION");
    return disabled;
}

static bool ggml_cuda_p2p_enabled() {
    static const bool enabled = ggml_cuda_env_set("GGML_CUDA_P2P");
    return enabled;
}

bool ggml_cuda_pool_debug_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_POOL_DEBUG");
    return enabled;
}

static int ggml_cuda_op_offload_min_batch() {
    static const int min_batch = ggml_cuda_env_int("GGML_OP_OFFLOAD_MIN_BATCH", 32);
    return min_batch;
}

static cudaError_t ggml_cuda_device_malloc(void ** ptr, size_t size, int device) {
    ggml_cuda_set_device(device);
    cudaError_t err;
    if (ggml_cuda_unified_memory_enabled()) {
        err = cudaMallocManaged(ptr, size);
#if defined(GGML_USE_HIP)
        if (err == hipSuccess) {
            // hipMemAdviseSetCoarseGrain is an optional performance hint;
            // ignore errors (e.g. hipErrorInvalidValue on some APU/iGPU configs).
            (void)cudaMemAdvise(*ptr, size, hipMemAdviseSetCoarseGrain, device);
            (void)hipGetLastError(); // clear any error
        }

        // fall back to cudaMalloc if not supported (e.g. on Windows)
        if (err == hipErrorNotSupported) {
            static bool warned_unsupported = false;
            if (!warned_unsupported) {
                GGML_LOG_WARN("hipMallocManaged unsupported, falling back to hipMalloc.\n");
                warned_unsupported = true;
            }

            err = cudaMalloc(ptr, size);
        }
#endif // defined(GGML_USE_HIP)
    } else {
        err = cudaMalloc(ptr, size);
    }
    return err;
}

#if defined(GGML_USE_HIP)
static int ggml_cuda_parse_id(const char * devName) {
    // A list of possible Target IDs can be found under the rocclr/clr repo in device.cpp
    // these values are not stable so this is susceptible to breakage
    // https://github.com/ROCm/clr/blob/amd-staging/rocclr/device/device.cpp
    // Extract the base architecture model ("gfx908:sramecc+:xnack-" -> "908")
    std::string archName = devName;
    archName.erase(0, 3);
    archName = archName.substr(0, archName.find(':'));

    const auto hex = [](const std::string & s) { return (int) strtoul(s.c_str(), nullptr, 16); };

    int cc = 0;

    // tease out the version information
    if (archName.size() > 8) {
        // versions labeled generic use '-' as delimiter
        if (archName.compare(archName.size() - 8, 8, "-generic") == 0) {
            archName.resize(archName.size() - 8);
            const size_t sep = archName.find('-');
            cc = 0x100 * hex(archName.substr(0, sep));
            if (sep != std::string::npos) {
                cc += 0x10 * hex(archName.substr(sep + 1));
            }
        }
    } else if (archName.size() >= 3) {
        // ordinary IDs are the version in hex
        cc = hex(archName);
    }

    return GGML_CUDA_CC_OFFSET_AMD + cc;
}
#endif // defined(GGML_USE_HIP)

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// how a host thread waits for the GPU: spin, yield, blocking (sleep on an event) or auto. the flags only take
// effect on context creation, so they must be applied before the first CUDA call that creates one.
// returns 0 when GGML_CUDA_SCHEDULE is unset, 1 with *flags set, -1 on an unknown value
static int ggml_cuda_schedule_flags(unsigned * flags) {
    const char * env = getenv("GGML_CUDA_SCHEDULE");
    if (env == nullptr) {
        return 0;
    }
    if (strcmp(env, "auto") == 0) {
        *flags = cudaDeviceScheduleAuto;
    } else if (strcmp(env, "spin") == 0) {
        *flags = cudaDeviceScheduleSpin;
    } else if (strcmp(env, "yield") == 0) {
        *flags = cudaDeviceScheduleYield;
    } else if (strcmp(env, "blocking") == 0) {
        *flags = cudaDeviceScheduleBlockingSync;
    } else {
        return -1;
    }
    return 1;
}
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static ggml_cuda_device_info ggml_cuda_init() {
    ggml_cuda_device_info info = {};

    cudaError_t err = cudaGetDeviceCount(&info.physical_device_count);
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: failed to initialize " GGML_CUDA_NAME ": %s\n", __func__, cudaGetErrorString(err));
        return info;
    }

    GGML_ASSERT(info.physical_device_count <= GGML_CUDA_MAX_DEVICES);

    // by default expose exactly the physical devices; GGML_CUDA_DEVICES can request a different
    // number of (virtual) devices to emulate multi-GPU systems on a machine with fewer GPUs
    info.device_count = info.physical_device_count;

    const char * devices_env = getenv("GGML_CUDA_DEVICES");
    if (devices_env != nullptr && info.physical_device_count > 0) {
        const int requested = atoi(devices_env);
        if (requested > 0) {
            info.device_count = requested;
        } else {
            GGML_LOG_WARN("%s: ignoring invalid GGML_CUDA_DEVICES=\"%s\"\n", __func__, devices_env);
        }
    }

    if (info.device_count > GGML_CUDA_MAX_DEVICES) {
        GGML_LOG_WARN("%s: requested %d devices, clamping to GGML_CUDA_MAX_DEVICES=%d\n",
                      __func__, info.device_count, GGML_CUDA_MAX_DEVICES);
        info.device_count = GGML_CUDA_MAX_DEVICES;
    }

    // map each (virtual) device to a backing physical device (round-robin), assign each its index
    // among the (virtual) devices sharing that physical GPU, and store the per-physical share count
    int physical_share_count[GGML_CUDA_MAX_DEVICES] = {};
    GGML_ASSERT(info.device_count == 0 || info.physical_device_count > 0);
    for (int id = 0; id < info.device_count; ++id) {
        info.devices[id].physical_device = id % info.physical_device_count;
        info.devices[id].virtual_index  = physical_share_count[info.devices[id].physical_device]++;
    }

    int64_t total_vram = 0;
    for (int id = 0; id < info.physical_device_count; ++id) {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, id));
        total_vram += prop.totalGlobalMem;
    }
    GGML_LOG_INFO("%s: found %d " GGML_CUDA_NAME " devices (Total VRAM: %zu MiB):\n",
                  __func__, info.physical_device_count, (size_t)(total_vram / (1024 * 1024)));
    if (info.device_count != info.physical_device_count) {
        GGML_LOG_INFO("%s: emulating %d virtual device(s) on %d physical device(s) (GGML_CUDA_DEVICES)\n",
                      __func__, info.device_count, info.physical_device_count);
    }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
    CUDA_CHECK(cudaDriverGetVersion(&info.driver_version));
    CUDA_CHECK(cudaRuntimeGetVersion(&info.runtime_version));
    GGML_LOG_INFO("%s: driver %d.%d, runtime %d.%d\n", __func__,
                  info.driver_version / 1000, info.driver_version % 1000 / 10,
                  info.runtime_version / 1000, info.runtime_version % 1000 / 10);
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
    total_vram = 0;

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
#if defined(_WIN32)
    // NVML is installed by the driver; its NVSMI directory is not added to PATH on Windows.
    dl_handle_ptr library(LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32));
    if (!library) {
        const DWORD size = GetEnvironmentVariableW(L"ProgramW6432", nullptr, 0);
        if (size > 0) {
            std::wstring path(size, L'\0');
            const DWORD length = GetEnvironmentVariableW(L"ProgramW6432", &path[0], size);
            if (length > 0 && length < size) {
                path.resize(length);
                path += L"\\NVIDIA Corporation\\NVSMI\\nvml.dll";
                if (fs::path(path).is_absolute()) {
                    library.reset(LoadLibraryExW(path.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS));
                }
            }
        }
    }
#else
    dl_handle_ptr library(dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL));
#endif // defined(_WIN32)
    const auto get_symbol = [&](const char * name) {
#if defined(_WIN32)
        return library ? GetProcAddress(library.get(), name) : nullptr;
#else
        return library ? dlsym(library.get(), name) : nullptr;
#endif // defined(_WIN32)
    };
    const auto init = reinterpret_cast<decltype(&nvmlInit_v2)>(get_symbol("nvmlInit_v2"));
    const auto shutdown = reinterpret_cast<decltype(&nvmlShutdown)>(get_symbol("nvmlShutdown"));
    const auto get_device = reinterpret_cast<decltype(&nvmlDeviceGetHandleByPciBusId_v2)>(get_symbol("nvmlDeviceGetHandleByPciBusId_v2"));
    const auto get_brand = reinterpret_cast<decltype(&nvmlDeviceGetBrand)>(get_symbol("nvmlDeviceGetBrand"));
    const bool nvml_initialized = init && shutdown && get_device && get_brand && init() == NVML_SUCCESS;

    const auto should_use_fp32_acc = [&](const cudaDeviceProp & prop, const int cc) {
        if (cc == GGML_CUDA_CC_GB10) {
            return true;
        }
        if (!fast_bf16_hardware_available(cc) || !nvml_initialized) {
            return false;
        }

        // CUDA and NVML device indices can differ, e.g. with CUDA_VISIBLE_DEVICES.
        char pci_bus_id[32];
        snprintf(pci_bus_id, sizeof(pci_bus_id), "%04x:%02x:%02x.0",
                 (unsigned int) prop.pciDomainID, (unsigned int) prop.pciBusID, (unsigned int) prop.pciDeviceID);
        nvmlDevice_t device = nullptr;
        nvmlBrandType_t brand = NVML_BRAND_UNKNOWN;
        bool prefer_fp32_acc = false;
        if (get_device(pci_bus_id, &device) == NVML_SUCCESS && get_brand(device, &brand) == NVML_SUCCESS) {
            prefer_fp32_acc = brand == NVML_BRAND_QUADRO ||
                              brand == NVML_BRAND_QUADRO_RTX ||
                              brand == NVML_BRAND_NVIDIA_RTX;
        }
        return prefer_fp32_acc;
    };
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)

    std::vector<std::pair<int, std::string>> turing_devices_without_mma;

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    unsigned schedule_flags = 0;
    const int  schedule_mode = ggml_cuda_schedule_flags(&schedule_flags);
    if (schedule_mode < 0) {
        GGML_LOG_WARN("%s: unknown GGML_CUDA_SCHEDULE '%s', keeping the driver default\n", __func__, getenv("GGML_CUDA_SCHEDULE"));
    }
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

    for (int id = 0; id < info.device_count; ++id) {
        const int physical_id = info.devices[id].physical_device;

        int device_vmm = 0;

#if defined(GGML_USE_VMM)
        CUdevice device;
        CU_CHECK(cuDeviceGet(&device, physical_id));
        CU_CHECK(cuDeviceGetAttribute(&device_vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, device));

        if (device_vmm) {
            CUmemAllocationProp alloc_prop = {};
            alloc_prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            alloc_prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            alloc_prop.location.id = physical_id;
            CU_CHECK(cuMemGetAllocationGranularity(&info.devices[id].vmm_granularity, &alloc_prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
        }
#endif // defined(GGML_USE_VMM)
        info.devices[id].vmm = !!device_vmm;

        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, physical_id));

        // a virtual device owns only a share of its physical GPU's memory; report that share so the
        // logged per-device VRAM sums to the physical total above.
        GGML_ASSERT(physical_share_count[physical_id] > 0);
        info.devices[id].physical_share_count = physical_share_count[physical_id];
        const size_t device_vram = prop.totalGlobalMem / info.devices[id].physical_share_count;
        const size_t device_vram_mib = device_vram / (1024 * 1024);

        info.default_tensor_split[id] = total_vram;
        total_vram += device_vram;
        // Temporarily disabled due to issues with corrupted output (e.g. #15034). GGML_CUDA_INTEGRATED=1 (test only)
        // turns it back on for an integrated GPU, so host buffers on UMA are used in place instead of staged
        info.devices[id].integrated = prop.integrated && getenv("GGML_CUDA_INTEGRATED") != nullptr &&
                                      atoi(getenv("GGML_CUDA_INTEGRATED")) != 0;
        info.devices[id].type       = prop.integrated ? GGML_BACKEND_DEVICE_TYPE_IGPU : GGML_BACKEND_DEVICE_TYPE_GPU;
        info.devices[id].nsm        = prop.multiProcessorCount;
        info.devices[id].smpb       = prop.sharedMemPerBlock;
        info.devices[id].warp_size  = prop.warpSize;

        int supports_coop_launch = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&supports_coop_launch, cudaDevAttrCooperativeLaunch, physical_id));
        info.devices[id].supports_cooperative_launch = !!supports_coop_launch;

#if defined(GGML_USE_HIP)
        info.devices[id].smpbo = prop.sharedMemPerBlock;

        info.devices[id].cc = ggml_cuda_parse_id(prop.gcnArchName);
        if ((info.devices[id].cc & 0xff00) == 0x0) {
            GGML_LOG_WARN("invalid architecture ID received for device %d %s: %s  cc %d.%d\n",
                            id, prop.name, prop.gcnArchName, prop.major, prop.minor);

            // Fallback to prop.major and prop.minor
            if (prop.major > 0) {
                info.devices[id].cc = GGML_CUDA_CC_OFFSET_AMD + prop.major * 0x100;
                info.devices[id].cc += prop.minor * 0x10;
            }
        }
        GGML_LOG_INFO("  Device %d: %s, %s (0x%x), VMM: %s, Wave Size: %d, VRAM: %zu MiB\n",
                      id, prop.name, prop.gcnArchName, info.devices[id].cc & 0xffff,
                      device_vmm ? "yes" : "no", prop.warpSize,
                      device_vram_mib);
#elif defined(GGML_USE_MUSA)
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = GGML_CUDA_CC_OFFSET_MTHREADS + prop.major * 0x100;
        info.devices[id].cc += prop.minor * 0x10;
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
#elif defined(GGML_USE_HGGC)
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = GGML_CUDA_CC_OFFSET_HGGC + prop.major * 0x100;
        info.devices[id].cc += prop.minor * 0x10;
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
#else
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = 100*prop.major + 10*prop.minor;
        if (info.devices[id].virtual_index == 0) {
            info.devices[id].prefer_fp32_acc = should_use_fp32_acc(prop, info.devices[id].cc);
        } else {
            info.devices[id].prefer_fp32_acc = info.devices[physical_id].prefer_fp32_acc;
        }
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
        std::string device_name(prop.name);
        if (device_name == "NVIDIA GeForce MX450") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name == "NVIDIA GeForce MX550") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name.substr(0, 21) == "NVIDIA GeForce GTX 16") {
            turing_devices_without_mma.push_back({ id, device_name });
        }

        // device flags only take effect on context creation, so this is the last point where the wait
        // policy of host-side syncs can still be changed
        if (schedule_mode > 0 && info.devices[id].virtual_index == 0) {
            CUDA_CHECK(cudaSetDevice(physical_id));
            const cudaError_t err = cudaSetDeviceFlags(schedule_flags);
            if (err != cudaSuccess) {
                GGML_LOG_WARN("  Device %d: GGML_CUDA_SCHEDULE '%s' not applied: %s\n",
                              id, getenv("GGML_CUDA_SCHEDULE"), cudaGetErrorString(err));
                (void) cudaGetLastError();
            }
            unsigned effective = cudaDeviceScheduleAuto;
            if (cudaGetDeviceFlags(&effective) == cudaSuccess) {
                GGML_LOG_INFO("  Device %d: host sync schedule: %s\n", id,
                              (effective & cudaDeviceScheduleBlockingSync) ? "blocking" :
                              (effective & cudaDeviceScheduleYield)       ? "yield" :
                              (effective & cudaDeviceScheduleSpin)        ? "spin" : "auto");
            }
        }

        // Temporary performance fix:
        // Setting device scheduling strategy for iGPUs with cc121 to "spinning" to avoid delays in cuda synchronize calls.
        // TODO: Check for future drivers the default scheduling strategy and
        // remove this call again when cudaDeviceScheduleSpin is default.
        if (schedule_mode <= 0 && prop.major == 12 && prop.minor == 1) {
            CUDA_CHECK(cudaSetDevice(physical_id));
            CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceScheduleSpin));
        }

#endif  // defined(GGML_USE_HIP)
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
    if (nvml_initialized) {
        (void) shutdown();
    }
    library.reset();
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)

    if (ggml_cuda_highest_compiled_arch(GGML_CUDA_CC_TURING) >= GGML_CUDA_CC_TURING && !turing_devices_without_mma.empty()) {
        GGML_LOG_INFO("The following devices will have suboptimal performance due to a lack of tensor cores:\n");
        for (size_t device_pos = 0; device_pos < turing_devices_without_mma.size(); device_pos++) {
            GGML_LOG_INFO(
                "  Device %d: %s\n", turing_devices_without_mma[device_pos].first, turing_devices_without_mma[device_pos].second.c_str());
        }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 13000
        // CUDA 13 dropped compute_61, so the Pascal code can only be compiled with an older toolkit
        GGML_LOG_INFO(
            "Consider compiling with CUDA 12, -DCMAKE_CUDA_ARCHITECTURES=\"61-virtual;80-virtual\" and -DGGML_CUDA_FORCE_MMQ=ON to force the use of the Pascal code for Turing (CUDA 13 cannot compile for compute_61).\n");
#else
        GGML_LOG_INFO(
            "Consider compiling with -DCMAKE_CUDA_ARCHITECTURES=\"61-virtual;80-virtual\" and -DGGML_CUDA_FORCE_MMQ=ON to force the use of the Pascal code for Turing.\n");
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 13000
    }

    for (int id = 0; id < info.device_count; ++id) {
        info.default_tensor_split[id] /= total_vram;
    }

    // configure logging to stdout
    // CUBLAS_CHECK(cublasLoggerConfigure(1, 1, 0, nullptr));

    if (ggml_cuda_p2p_enabled()) {
        for (int id = 0; id < info.physical_device_count; ++id) {
            CUDA_CHECK(cudaSetDevice(id));
            for (int id_other = 0; id_other < info.physical_device_count; ++id_other) {
                if (id == id_other) {
                    continue;
                }
                int can_access_peer;
                CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id, id_other));
                if (can_access_peer) {
                    CUDA_CHECK(cudaDeviceEnablePeerAccess(id_other, 0));
                }
            }
        }

        // [p2p-probe] each pair once, with access on both ways; a failed pair is turned off both ways
        if (ggml_cuda_env_flag("GGML_CUDA_P2P_PROBE")) {
            for (int id = 0; id < info.physical_device_count; ++id) {
                for (int id_other = id + 1; id_other < info.physical_device_count; ++id_other) {
                    int ab = 0, ba = 0;
                    CUDA_CHECK(cudaDeviceCanAccessPeer(&ab, id, id_other));
                    CUDA_CHECK(cudaDeviceCanAccessPeer(&ba, id_other, id));
                    if (!ab || !ba) {
                        continue;
                    }
                    std::string reason;
                    if (ggml_cuda_p2p_probe_pair(id, id_other, reason) && ggml_cuda_p2p_probe_pair(id_other, id, reason)) {
                        GGML_LOG_INFO("%s: [p2p-probe] devices %d <-> %d: peer link verified\n", __func__, id, id_other);
                        continue;
                    }
                    GGML_LOG_WARN("%s: [p2p-probe] devices %d <-> %d: %s - peer access disabled, copies go through the host\n",
                            __func__, id, id_other, reason.c_str());
                    CUDA_CHECK(cudaSetDevice(id));
                    (void) cudaDeviceDisablePeerAccess(id_other);
                    CUDA_CHECK(cudaSetDevice(id_other));
                    (void) cudaDeviceDisablePeerAccess(id);
                    (void) cudaGetLastError();
                    info.peer_bad[id][id_other] = info.peer_bad[id_other][id] = true;
#if defined(GGML_USE_NCCL)
                    GGML_LOG_WARN("%s: [p2p-probe] NCCL makes its own peer links: set NCCL_P2P_DISABLE=1 for this host\n", __func__);
#endif // defined(GGML_USE_NCCL)
                }
            }
            CUDA_CHECK(cudaSetDevice(0));
        }
    }

    return info;
}

const ggml_cuda_device_info & ggml_cuda_info() {
    static ggml_cuda_device_info info = ggml_cuda_init();
    return info;
}

// #define DEBUG_CUDA_MALLOC

// device bytes the legacy pools hold, cached and live: the server's [mem] line reads it
static std::atomic<int64_t> g_cuda_pool_bytes { 0 };

// captured CUDA graphs embed the device pointers their kernels ran with, so anything that frees such a buffer must
// drop them first: the pool frees far more often and drops only the graphs whose capture named the buffer
// (pool_refs, below); a freed device buffer and a grown ctx scratch drop the device's maps (ggml_cuda_invalidate_graphs)

extern "C" int64_t ggml_cuda_pool_bytes() {
    return g_cuda_pool_bytes.load(std::memory_order_relaxed);
}

// buffer pool for cuda (legacy): the policy is plain C++ (pool-leg.h) so the CPU tests can hold it to
// the bound; the runtime hookups are here
#ifdef USE_CUDA_GRAPH
// captured graphs can still use a freed buffer, so only a graph whose capture named ptr goes before the free
static void ggml_cuda_drop_graphs_with_pool_ref(ggml_backend_cuda_context & ctx, void * ptr) {
    if (ctx.cuda_graphs.empty()) {
        return;
    }
    const void * p = ptr;
    int n_dropped = 0;
    for (auto it = ctx.cuda_graphs.begin(); it != ctx.cuda_graphs.end(); ) {
        if (it->second.get() == ctx.capturing_graph) {
            // the graph being captured holds its refs until the capture closes
            ++it;
            continue;
        }
        bool named = false;
        for (const void * q : it->second->pool_refs) {
            if (q == p) {
                named = true;
                break;
            }
        }
        if (named) {
            n_dropped += !it->second->instances.empty();
            it = ggml_graph_cache_erase(ctx.cuda_graphs, it, ctx.cuda_graph_spares.get());
        } else {
            ++it;
        }
    }
    if (n_dropped > 0) {
        GGML_LOG_DEBUG(GGML_CUDA_NAME ": pool buffer freed, %d captured CUDA graphs naming it must be captured again\n", n_dropped);
    }
}
#else
static void ggml_cuda_drop_graphs_with_pool_ref(ggml_backend_cuda_context & ctx, void * ptr) {
    (void) ctx;
    (void) ptr;
}
#endif // USE_CUDA_GRAPH

struct ggml_cuda_pool_leg : public ggml_cuda_pool, public ggml_cuda_leg_pool_runtime {
    ggml_backend_cuda_context & ctx;
    int     device;
    int     id;
    int64_t t_create;
    size_t  pool_size = 0; // device bytes this pool holds (cached and live)
    ggml_cuda_leg_pool policy;

    static inline int n_pools = 0;

    ggml_cuda_pool_leg(ggml_backend_cuda_context & ctx, int device) :
        ctx(ctx),
        device(device),
        id(++n_pools),
        t_create(ggml_time_ms()),
        policy(*this) {
    }

    ~ggml_cuda_pool_leg() override {
        ggml_cuda_set_device(device);
        const size_t freed = pool_size;
        policy.clear(/*notify =*/ false);
        if (freed > 0) {
            char site[96];
            snprintf(site, sizeof site, "pool %d cleared", id);
            ggml_cuda_runtime_alloc_log(site, device, 0, freed, &ctx);
        }
        GGML_ASSERT(pool_size == 0);
    }

    void * alloc(size_t size, size_t * actual_size) override {
        return policy.alloc(size, actual_size);
    }

    void free(void * ptr, size_t size) override {
        policy.free(ptr, size);
    }

    void * device_malloc(size_t size) override {
        ggml_cuda_set_device(device);
        void * ptr = nullptr;
        cudaError_t err = ggml_cuda_device_malloc(&ptr, size, device);
        if (err == cudaErrorMemoryAllocation) {
            (void) cudaGetLastError();
            GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: alloc of %.2f MiB failed, flushing %.2f MiB of cached buffers and retrying\n",
                           device, size / 1024.0 / 1024.0, pool_size / 1024.0 / 1024.0);
            return nullptr;
        }
        CUDA_CHECK(err);
        pool_size += size;
        g_cuda_pool_bytes.fetch_add((int64_t) size, std::memory_order_relaxed);
        char site[96];
        snprintf(site, sizeof site, "pool %d, %.1f MiB after it (age %.0f s)", id, pool_size / 1024.0 / 1024.0,
                 (ggml_time_ms() - t_create) / 1000.0);
        ggml_cuda_runtime_alloc_log(site, device, size, 0, &ctx);
        return ptr;
    }

    void device_free(void * ptr, size_t size) override {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaFree(ptr));
        pool_size -= size;
        g_cuda_pool_bytes.fetch_sub((int64_t) size, std::memory_order_relaxed);
    }

    void on_released(void * ptr, size_t size) override {
        ggml_cuda_drop_graphs_with_pool_ref(ctx, ptr);
        char site[96];
        snprintf(site, sizeof site, "pool %d, buffer freed", id);
        ggml_cuda_runtime_alloc_log(site, device, 0, size, &ctx);
    }

    void prepare_retry() override {
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    void out_of_memory(size_t size) override {
        GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: retry of %.2f MiB failed\n", device, size / 1024.0 / 1024.0);
        CUDA_CHECK(cudaErrorMemoryAllocation);
    }

    void note_use(void * ptr) override {
#ifdef USE_CUDA_GRAPH
        ggml_cuda_graph * g = ctx.capturing_graph;
        if (g == nullptr || ptr == nullptr) {
            return;
        }
        const void * p = ptr;
        for (const void * q : g->pool_refs) {
            if (q == p) {
                return;
            }
        }
        g->pool_refs.push_back(p);
#else
        (void) ptr;
#endif
    }

    bool capturing() const override {
#ifdef USE_CUDA_GRAPH
        return ctx.capturing_graph != nullptr;
#else
        return false;
#endif
    }

    void flush() override {
        policy.flush();
    }
};

// pool with virtual memory
#if defined(GGML_USE_VMM)
// grant read/write access to a range of virtual memory that was just mapped: the physical GPU behind `device`,
// and - with P2P enabled or an NCCL build - every peer that can reach it. Both users of the driver's mapping
// API (the compute pool below and a growable buffer) need exactly this
static void ggml_cuda_vmm_grant_access(int device, CUdeviceptr ptr, size_t size) {
    const int physical_device = ggml_cuda_get_physical_device(device);

    // VMM Bug fix for P2P access if GGML_CUDA_P2P is set, or if NCCL build
    bool use_peer_access = ggml_cuda_p2p_enabled();
#if defined(GGML_USE_NCCL)
    use_peer_access = true;
#endif // defined(GGML_USE_NCCL)

    if (!use_peer_access) {
        // set access for non P2P
        CUmemAccessDesc access = {};
        access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        access.location.id = physical_device;
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        CU_CHECK(cuMemSetAccess(ptr, size, &access, 1));
        return;
    }

    // NCCL implicitly enables peer access (cudaDeviceEnablePeerAccess), and
    // GGML_CUDA_P2P enables it explicitly. Unlike cudaMalloc buffers, VMM
    // allocations do not become peer-accessible from that alone, so access
    // must be granted explicitly here. With virtual devices, grant access
    // on the backing *physical* devices (deduplicated, since several
    // virtual devices can map to the same physical GPU).
    std::vector<CUmemAccessDesc> access_descs;
    bool physical_seen[GGML_CUDA_MAX_DEVICES] = {};
    const int device_count = ggml_cuda_info().device_count;
    for (int id = 0; id < device_count; ++id) {
        const int id_physical = ggml_cuda_get_physical_device(id);
        if (id_physical != physical_device) {
            int can_access_peer = 0;
            CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id_physical, physical_device));
            if (!can_access_peer || ggml_cuda_info().peer_bad[id_physical][physical_device]) {
                continue;
            }
        }
        if (physical_seen[id_physical]) {
            continue;
        }
        physical_seen[id_physical] = true;
        CUmemAccessDesc access = {};
        access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        access.location.id = id_physical;
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        access_descs.push_back(access);
    }
    CU_CHECK(cuMemSetAccess(ptr, size, access_descs.data(), access_descs.size()));
}

struct ggml_cuda_pool_vmm : public ggml_cuda_pool {
    static const size_t CUDA_POOL_VMM_MAX_SIZE = 1ull << 35; // 32 GB

    int device;
    int physical_device;
    CUdeviceptr pool_addr = 0;
    size_t pool_used = 0;
    size_t pool_size = 0;
    size_t max_size = CUDA_POOL_VMM_MAX_SIZE;
    size_t granularity;
#if defined(GGML_USE_HIP)
    std::vector<std::pair<CUdeviceptr, size_t>> mappings;
#endif

    explicit ggml_cuda_pool_vmm(int device) :
        device(device),
        physical_device(ggml_cuda_get_physical_device(device)),
        granularity(ggml_cuda_info().devices[device].vmm_granularity) {
    }

    ~ggml_cuda_pool_vmm() {
        if (pool_addr != 0) {
#if defined(GGML_USE_HIP)
            // Workaround for https://github.com/ROCm/ROCR-Runtime/issues/285
            for (std::pair<CUdeviceptr, size_t> & mapping : mappings) {
                CU_CHECK(cuMemUnmap(mapping.first, mapping.second));
            }
#else
            CU_CHECK(cuMemUnmap(pool_addr, pool_size));
#endif
            CU_CHECK(cuMemAddressFree(pool_addr, max_size));
        }
    }

    void * alloc(size_t size, size_t * actual_size) override {
        // round up the allocation size to the alignment to ensure that all allocations are aligned for all data types
        const size_t alignment = 128;
        size = alignment * ((size + alignment - 1) / alignment);

        size_t avail = pool_size - pool_used;

        if (size > avail) {
            // round up to the next multiple of the granularity
            size_t reserve_size = size - avail;
            reserve_size = granularity * ((reserve_size + granularity - 1) / granularity);

            // reserve virtual address space (if not already reserved)
            if (pool_addr == 0) {
                CUresult err = cuMemAddressReserve(&pool_addr, max_size, 0, 0, 0);
                while (err == CUDA_ERROR_OUT_OF_MEMORY && (max_size >> 1) >= reserve_size && (max_size >> 1) >= granularity) {
                    max_size >>= 1;
                    err = cuMemAddressReserve(&pool_addr, max_size, 0, 0, 0);
                }
                CU_CHECK(err);
                if (max_size < CUDA_POOL_VMM_MAX_SIZE) {
                    GGML_LOG_WARN(GGML_CUDA_NAME " pool[%d]: reserved %.2f GiB of virtual memory instead of %.2f GiB\n",
                                  device, max_size / (1024.0 * 1024.0 * 1024.0), CUDA_POOL_VMM_MAX_SIZE / (1024.0 * 1024.0 * 1024.0));
                }
            }

            GGML_ASSERT(pool_size + reserve_size <= max_size);

            // allocate more physical memory
            CUmemAllocationProp prop = {};
            prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.id = physical_device;
            CUmemGenericAllocationHandle handle;
            CU_CHECK(cuMemCreate(&handle, reserve_size, &prop, 0));

            // map at the end of the pool
            CUdeviceptr start_ptr = (CUdeviceptr)((char *)(pool_addr) + pool_size);
            CU_CHECK(cuMemMap(start_ptr, reserve_size, 0, handle, 0));
#if defined(GGML_USE_HIP)
            mappings.push_back({start_ptr, reserve_size});
#endif

            // the memory allocation handle is no longer needed after mapping
            CU_CHECK(cuMemRelease(handle));

            // the pages are this device's (and its peers'): see ggml_cuda_vmm_grant_access
            ggml_cuda_vmm_grant_access(device, start_ptr, reserve_size);

            // add to the pool
            pool_size += reserve_size;

            //printf("cuda pool[%d]: size increased to %llu MB (reserved %llu MB)\n",
            //       device, (unsigned long long) (pool_size/1024/1024),
            //       (unsigned long long) (reserve_size/1024/1024));
        }

        GGML_ASSERT(pool_addr != 0);

        void * ptr = (void *) ((CUdeviceptr)((char *)(pool_addr) + pool_used));
        *actual_size = size;
        pool_used += size;

#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: allocated %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        return ptr;
    }

    void free(void * ptr, size_t size) override {
#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: freed %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        pool_used -= size;

        // all deallocations must be in reverse order of the allocations
        GGML_ASSERT(ptr == (void *) ((char *)(pool_addr) + pool_used));
    }
};
#endif // defined(GGML_USE_VMM)

// Debug pool for NVIDIA compute-sanitizer, e.g.
// `GGML_CUDA_POOL_DEBUG=1 compute-sanitizer --tool memcheck ./build/bin/test-backend-ops -b CUDA0`
// Allocations are exact-size and freed on release,
// allowing memcheck to catch out-of-bounds and use-after-free.
struct ggml_cuda_pool_debug : public ggml_cuda_pool {
    int device;
    size_t pool_size = 0;       // leak check (error if not zero at destruction)

    explicit ggml_cuda_pool_debug(int device) :
        device(device) {
    }

    ~ggml_cuda_pool_debug() {
        GGML_ASSERT(pool_size == 0);
    }

    void * alloc(size_t size, size_t * actual_size) override {
        void * ptr;
        CUDA_CHECK(ggml_cuda_device_malloc(&ptr, size, device));
        *actual_size = size;
        pool_size += size;
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaFree(ptr));
        pool_size -= size;
    }
};

std::unique_ptr<ggml_cuda_pool> ggml_backend_cuda_context::new_pool_for_device(ggml_backend_cuda_context & ctx,
                                                                               int                         device,
                                                                               [[maybe_unused]] int        stream_no) {
    if (ggml_cuda_pool_debug_enabled()) {
        return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_debug(device));
    }
#if defined(GGML_USE_VMM)
    if (ggml_cuda_info().devices[device].vmm) {
        return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_vmm(device));
    }
#endif // defined(GGML_USE_VMM)
    return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_leg(ctx, device));
}

// destroying a cuBLAS handle while a graph is being captured in a different thread can result in a CUDA error
// this lock is used to ensure that no cuBLAS handle is destroyed while a graph is being captured

static std::mutex ggml_cuda_lock;
static std::condition_variable ggml_cuda_lock_cv;
static std::atomic<int> ggml_cuda_lock_counter;

#ifdef USE_CUDA_GRAPH
// the depth of the stream capture this thread is in (0: none), see ggml_cuda_invalidate_graphs
static thread_local int ggml_cuda_capture_depth = 0;

// the live backend contexts of each device, guarded by ggml_cuda_lock: a captured graph bakes the device addresses
// of its tensors, and memory returned to the driver may be behind a graph of any context of the device
static std::vector<ggml_backend_cuda_context *> ggml_cuda_ctx_live[GGML_CUDA_MAX_DEVICES];
#endif

ggml_backend_cuda_context::ggml_backend_cuda_context(int device) :
    device(device),
    name(GGML_CUDA_NAME + std::to_string(device)),
    concurrent_stream_context(std::make_unique<ggml_cuda_stream_context>()),
    internal_async(std::make_unique<ggml_cuda_internal_async>()) {
#ifdef USE_CUDA_GRAPH
    cuda_graph_spares = std::make_unique<ggml_cuda_graph_spares>();
    {
        std::lock_guard<std::mutex> lock(ggml_cuda_lock);
        ggml_cuda_ctx_live[device].push_back(this);
    }
#endif
}

#ifdef USE_CUDA_GRAPH
// GGML_CUDA_GRAPH_MAP_STATS=<n>: one line per n new map entries (how fast keys churn, and what the spares absorb)
ggml_cuda_graph * ggml_backend_cuda_context::cuda_graph(ggml_cuda_graph_key key, int64_t time_now) {
    static const ggml_graph_cache_limits lim = ggml_graph_cache_limits_env();
    static const int64_t map_stats = ggml_graph_cache_env("GGML_CUDA_GRAPH_MAP_STATS", 0);
    ggml_graph_cache_spares<decltype(cuda_graphs)> * spares = cuda_graph_spares.get();
    ggml_cuda_graph * graph = ggml_graph_cache_get(cuda_graphs, key, time_now, next_graph_eviction_time, last_graph_use_time, lim, spares);
    ggml_cuda_graph_spares & sp = *cuda_graph_spares;
    if (map_stats > 0 && sp.n_created >= sp.n_logged + (size_t) map_stats) {
        sp.n_logged = sp.n_created;
        size_t n_unc = 0;
        for (const auto & [k, g] : cuda_graphs) {
            n_unc += g->instances.empty();
        }
        GGML_LOG_INFO("cuda-graph-map: dev %d, %zu entries (%zu uncaptured), %zu created, %zu evicted, node props %zu reused %zu allocated, "
                "%zu spare buffers (%.1f MiB)\n", device, cuda_graphs.size(), n_unc, sp.n_created, sp.n_evicted, sp.n_reused,
                sp.n_allocated, sp.bufs.size(), sp.bytes / 1048576.0);
    }
    return graph;
}

bool ggml_backend_cuda_context::any_cuda_graph_enabled() const {
    for (const auto & [key, graph] : cuda_graphs) {
        if (graph && graph->is_enabled()) {
            return true;
        }
    }
    return false;
}

bool ggml_backend_cuda_context::any_cuda_graph_has_instance() const {
    for (const auto & [key, graph] : cuda_graphs) {
        if (graph && !graph->instances.empty()) {
            return true;
        }
    }
    return false;
}
#endif // USE_CUDA_GRAPH

#if defined(GGML_CUDA_USE_PDL)
bool ggml_cuda_kernel_can_use_pdl(const void * kernel) {
    static const bool env_pdl_enabled = []() {
        const char * env = getenv("GGML_CUDA_PDL");
        return env == nullptr || std::atoi(env) != 0;
    }();
    if (!env_pdl_enabled) {
        return false;
    }

    const int device = ggml_cuda_get_device();

    struct cache_key {
        int          device;
        const void * kernel;

        bool operator==(const cache_key & other) const { return device == other.device && kernel == other.kernel; }
    };

    struct cache_key_hash {
        // MurmurHash3 mixing function for better hash distribution (vs. just std::hash which in some implementations simply returns the identity)
        static size_t hash_mix(size_t x) {
            std::uint64_t       y = x;
            const std::uint64_t m = 0xe9846af9b1a615d;

            y ^= y >> 32;
            y *= m;
            y ^= y >> 32;
            y *= m;
            y ^= y >> 28;

            return static_cast<size_t>(y);
        }

        size_t operator()(const cache_key & key) const {
            // Use a nonzero seed to avoid mapping all-zero keys to zero
            size_t h = 42;
            h        = hash_mix(h + key.device);
            h        = hash_mix(h + reinterpret_cast<size_t>(key.kernel));
            return h;
        }
    };

    static std::mutex                                          cache_mutex;
    static std::unordered_map<cache_key, bool, cache_key_hash> cache;

    const cache_key             key = { device, kernel };
    std::lock_guard<std::mutex> lock(cache_mutex);
    const auto                  it = cache.find(key);
    if (it != cache.end()) {
        return it->second;
    }

    cudaFuncAttributes attr = {};
    CUDA_CHECK(cudaFuncGetAttributes(&attr, kernel));

    // PDL device-side primitives are emitted only for PTX versions >= 90.
    // We have to guard on a loaded kernel's PTX version so a kernel forward-JIT'ed
    // from pre-Hopper PTX to a Hopper-or-newer GPU does not opt into PDL.
    const bool can_use_pdl = attr.ptxVersion >= 90;
    cache.emplace(key, can_use_pdl);
    return can_use_pdl;
}
#endif // defined(GGML_CUDA_USE_PDL)

ggml_backend_cuda_context::~ggml_backend_cuda_context() {
    std::unique_lock<std::mutex> lock(ggml_cuda_lock);
    ggml_cuda_lock_cv.wait(lock, []{ return ggml_cuda_lock_counter.load(std::memory_order_relaxed) == 0; });

#ifdef USE_CUDA_GRAPH
    {
        auto & live = ggml_cuda_ctx_live[device];
        live.erase(std::remove(live.begin(), live.end(), this), live.end());
    }
#endif

    if (copy_event != nullptr) {
        CUDA_CHECK(cudaEventDestroy(copy_event));
    }
#if defined(GGML_USE_HIP)
    ggml_cuda_lookahead_free(lookahead);
#endif
    ggml_cuda_l2warm_free(l2warm);
    ggml_cuda_ctx_state_drop(*this);
    ggml_cuda_moe_h16_free(*this);
    // the q8_1 buffers hold allocations of q8_1_pools, which is a member destroyed before them
    q8_1_cache_clear();
    q8_1_owned.clear();
    for (int i = 0; i < GGML_CUDA_MAX_DEVICES; ++i) {
        for (int j = 0; j < GGML_CUDA_MAX_STREAMS; ++j) {
            if (streams[i][j] != nullptr) {
                CUDA_CHECK(cudaStreamDestroy(streams[i][j]));
            }
            if (cublas_handles[i][j] != nullptr) {
                CUBLAS_CHECK(cublasDestroy(cublas_handles[i][j]));
            }
            if (cublas_workspaces[i][j] != nullptr) {
                CUDA_CHECK(cudaFree(cublas_workspaces[i][j]));
            }
        }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
        if (cublaslt_handles[i] != nullptr) {
            CUBLAS_CHECK(cublasLtDestroy(cublaslt_handles[i]));
        }
#endif
    }
}


// cuda buffer

#ifdef USE_CUDA_GRAPH
// the captured graphs of every context of the device are dropped: each captures again at its next compute
static void ggml_cuda_invalidate_graphs(int device, const char * why);
#else
static inline void ggml_cuda_invalidate_graphs(int device, const char * why) {
    GGML_UNUSED(device);
    GGML_UNUSED(why);
}
#endif

struct ggml_backend_cuda_buffer_context {
    int device;
    void * dev_ptr = nullptr;
    std::string name;

#ifdef GGML_USE_HIP
    // hipMemcpyAsync() from pageable memory keeps the source range mapped for DMA.
    // For mmap() models this can exceed the resident memory limit and hang (ggml-org/llama.cpp#19482).
    // Stage large uploads through a 2x1 MiB pinned buffer on two streams.
    // Stream ordering synchronizes each host memcpy with its H2D DMA.

    static constexpr size_t staged_memcpy_min_bytes  = 128 * 1024 * 1024;
    static constexpr size_t staged_memcpy_chunk_size =   1 * 1024 * 1024;

    struct upload_chunk {
        char       * dst;
        const char * src;
        size_t       row_size;
        size_t       stride_src;
        size_t       n_rows;
    };

    static void upload_memcpy(void * user_data) {
        auto * c = (upload_chunk *) user_data;
        if (c->stride_src == c->row_size || c->n_rows == 1) {
            memcpy(c->dst, c->src, c->row_size * c->n_rows);
        } else {
            for (size_t r = 0; r < c->n_rows; r++) {
                memcpy(c->dst + r*c->row_size, c->src + r*c->stride_src, c->row_size);
            }
        }
    }

    std::mutex   staged_mutex;
    cudaStream_t staged_stream   = nullptr;
    char *       staged_host_buf = nullptr;

    bool memcpy_host_to_device_staged(
            char * dst, size_t stride_dst,
            const char * src, size_t stride_src,
            size_t row_size, size_t n_rows, cudaStream_t stream) {
        if (row_size == 0 || n_rows == 0) {
            return true;
        }

        std::lock_guard<std::mutex> lock(staged_mutex);

        if (staged_host_buf == nullptr) {
            staged_host_buf = (char *) ggml_cuda_host_malloc(2 * staged_memcpy_chunk_size);
            if (staged_host_buf == nullptr) {
                return false;
            }
        }

        if (staged_stream == nullptr) {
            if (cudaStreamCreateWithFlags(&staged_stream, cudaStreamNonBlocking) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
        }

        cudaStream_t strm[2] = { stream, staged_stream };
        std::vector<upload_chunk> chunks;

        if (row_size < staged_memcpy_chunk_size && n_rows > 1) {
            const size_t rows_per_chunk = staged_memcpy_chunk_size / row_size;
            const size_t n_chunks       = (n_rows + rows_per_chunk - 1) / rows_per_chunk;
            chunks.reserve(n_chunks);

            for (size_t r = 0, i = 0; r < n_rows; r += rows_per_chunk, i++) {
                const size_t chunk_rows = std::min(rows_per_chunk, n_rows - r);
                const int    s          = i % 2;
                char *       h          = staged_host_buf + s*staged_memcpy_chunk_size;

                chunks.push_back({ h, src + r*stride_src, row_size, stride_src, chunk_rows });
                CUDA_CHECK(cudaLaunchHostFunc(strm[s], upload_memcpy, &chunks.back()));
                if (stride_dst == row_size) {
                    CUDA_CHECK(cudaMemcpyAsync(
                        dst + r*stride_dst, h, row_size*chunk_rows, cudaMemcpyHostToDevice, strm[s]));
                } else {
                    CUDA_CHECK(cudaMemcpy2DAsync(
                        dst + r*stride_dst, stride_dst, h, row_size, row_size, chunk_rows, cudaMemcpyHostToDevice, strm[s]));
                }
            }
        } else {
            const size_t chunk_size     = std::min(row_size, staged_memcpy_chunk_size);
            const size_t chunks_per_row = (row_size + chunk_size - 1) / chunk_size;
            chunks.reserve(n_rows * chunks_per_row);

            for (size_t r = 0; r < n_rows; r++) {
                for (size_t c = 0; c < chunks_per_row; c++) {
                    const size_t nbytes = std::min(chunk_size, row_size - c*chunk_size);
                    const int    s      = (r*chunks_per_row + c) % 2;
                    char *       h      = staged_host_buf + s*staged_memcpy_chunk_size;

                    chunks.push_back({ h, src + r*stride_src + c*chunk_size, nbytes, nbytes, 1 });
                    CUDA_CHECK(cudaLaunchHostFunc(strm[s], upload_memcpy, &chunks.back()));
                    CUDA_CHECK(cudaMemcpyAsync(dst + r*stride_dst + c*chunk_size, h, nbytes, cudaMemcpyHostToDevice, strm[s]));
                }
            }
        }

        CUDA_CHECK(cudaStreamSynchronize(strm[0]));
        CUDA_CHECK(cudaStreamSynchronize(strm[1]));

        return true;
    }
#endif // GGML_USE_HIP

    // [grow] set only for a buffer from the growable buffer type: `reserved` bytes of address space were taken
    // once, and `mapped` bytes of it have physical pages behind them. Growing the buffer maps more pages at the
    // end of the same range, so every byte already in it keeps its address - see ggml_backend_cuda_buffer_set_size.
    // reserved == 0 is a plain device allocation, which cannot grow at all.
    size_t reserved    = 0;
    size_t mapped      = 0;
    size_t granularity = 0;

    ggml_backend_cuda_buffer_context(int device, void * dev_ptr) :
        device(device), dev_ptr(dev_ptr),
        name(GGML_CUDA_NAME + std::to_string(device)) {
    }

    ~ggml_backend_cuda_buffer_context() {
#ifdef GGML_USE_HIP
        if (staged_host_buf != nullptr) {
            CUDA_CHECK(cudaFreeHost(staged_host_buf));
        }
        if (staged_stream != nullptr) {
            CUDA_CHECK(cudaStreamDestroy(staged_stream));
        }
#endif // GGML_USE_HIP
        if (reserved == 0) {
            CUDA_CHECK(cudaFree(dev_ptr));
            // a graph captured on this device may read or write this memory: the captured graphs are dropped and
            // each captures again at its next compute (the legacy pool does the same when it frees to the driver)
            ggml_cuda_invalidate_graphs(device, "a device buffer was freed");
            return;
        }

        ggml_cuda_set_device(device);
        if (mapped > 0) {
            CU_CHECK(cuMemUnmap((CUdeviceptr) dev_ptr, mapped));
        }
        CU_CHECK(cuMemAddressFree((CUdeviceptr) dev_ptr, reserved));
        ggml_cuda_invalidate_graphs(device, "a reserved buffer was released");
    }
};

static void ggml_backend_cuda_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    delete ctx;
}

static bool ggml_backend_buffer_is_cuda(ggml_backend_buffer_t buffer) {
    return buffer->iface.free_buffer == ggml_backend_cuda_buffer_free_buffer;
}

static void * ggml_backend_cuda_buffer_get_base(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    return ctx->dev_ptr;
}

static enum ggml_status ggml_backend_cuda_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    if (tensor->view_src != NULL) {
        assert(tensor->view_src->buffer->buft == buffer->buft);
        return GGML_STATUS_SUCCESS;
    }

    if (ggml_is_quantized(tensor->type) && tensor->view_src == nullptr && ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        // initialize padding to 0 to avoid possible NaN values
        const size_t original_size = ggml_nbytes(tensor);
        const size_t padded_size = ggml_backend_buft_get_alloc_size(buffer->buft, tensor);

        if (padded_size > original_size) {
            ggml_cuda_set_device(ctx->device);
            CUDA_CHECK(cudaMemsetAsync((char *)tensor->data + original_size, 0, padded_size - original_size, cudaStreamPerThread));
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        }
    }
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cuda_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemsetAsync((char *) tensor->data + offset, value, size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
#ifdef GGML_USE_HIP
    if (size >= ggml_backend_cuda_buffer_context::staged_memcpy_min_bytes &&
            ctx->memcpy_host_to_device_staged(
                (char *) tensor->data + offset, size,
                (const char *) data, size, size, 1, cudaStreamPerThread)) {
        return;
    }
#endif // GGML_USE_HIP
    CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor_2d(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
#ifdef GGML_USE_HIP
    if (size*n_copies >= ggml_backend_cuda_buffer_context::staged_memcpy_min_bytes &&
            ctx->memcpy_host_to_device_staged(
                (char *) tensor->data + offset, stride_tensor,
                (const char *) data, stride_data, size, n_copies, cudaStreamPerThread)) {
        return;
    }
#endif // GGML_USE_HIP
    CUDA_CHECK(cudaMemcpy2DAsync(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor_2d(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor_n(ggml_backend_buffer_t buffer, struct ggml_tensor * const * tensors, const void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);

    if (!ggml_cuda_pinned_memory_disabled() &&
            ggml_cuda_set_tensor_n(ctx->device, tensors, data, offsets, sizes, n_tensors)) {
        return;
    }

    for (size_t i = 0; i < n_tensors; i++) {
        if (sizes[i] == 0) {
            continue;
        }
        CUDA_CHECK(cudaMemcpyAsync(
            (char *) tensors[i]->data + offsets[i],
            data[i],
            sizes[i],
            cudaMemcpyHostToDevice,
            cudaStreamPerThread));
    }

    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor_n(ggml_backend_buffer_t buffer, const struct ggml_tensor * const * tensors, void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);

    if (!ggml_cuda_pinned_memory_disabled() &&
            ggml_cuda_get_tensor_n(ctx->device, tensors, data, offsets, sizes, n_tensors)) {
        return;
    }

    for (size_t i = 0; i < n_tensors; i++) {
        if (sizes[i] == 0) {
            continue;
        }
        CUDA_CHECK(cudaMemcpyAsync(
            data[i],
            (const char *) tensors[i]->data + offsets[i],
            sizes[i],
            cudaMemcpyDeviceToHost,
            cudaStreamPerThread));
    }

    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static bool ggml_backend_cuda_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    if (ggml_backend_buffer_is_cuda(src->buffer)) {
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src->buffer->context;
        ggml_backend_cuda_buffer_context * dst_ctx = (ggml_backend_cuda_buffer_context *)dst->buffer->context;
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(src), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, src->data, src_physical, ggml_nbytes(src), cudaStreamPerThread));
#endif
        }
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        return true;
    }
    return false;

    GGML_UNUSED(buffer);
}

static bool ggml_backend_cuda_buffer_cpy_tensor_n(ggml_backend_buffer_t buffer, const struct ggml_tensor * const * srcs, struct ggml_tensor * const * dsts, size_t n_tensors) {
    ggml_backend_cuda_buffer_context * dst_ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
        if (!ggml_backend_buffer_is_cuda(src_buf)) {
            return false;
        }
    }

#ifdef GGML_CUDA_NO_PEER_COPY
    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
        ggml_backend_buffer_t dst_buf = dsts[i]->view_src ? dsts[i]->view_src->buffer : dsts[i]->buffer;
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src_buf->context;
        ggml_backend_cuda_buffer_context * dst_ctx_i = (ggml_backend_cuda_buffer_context *)dst_buf->context;
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx_i->device);
        if (src_physical != dst_physical) {
            return false;
        }
    }
#endif

    ggml_cuda_set_device(dst_ctx->device);

    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
        ggml_backend_buffer_t dst_buf = dsts[i]->view_src ? dsts[i]->view_src->buffer : dsts[i]->buffer;
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src_buf->context;
        ggml_backend_cuda_buffer_context * dst_ctx_i = (ggml_backend_cuda_buffer_context *)dst_buf->context;
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx_i->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dsts[i]->data, srcs[i]->data, ggml_nbytes(srcs[i]), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            GGML_ABORT("peer copy not supported");
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dsts[i]->data, dst_physical, srcs[i]->data, src_physical, ggml_nbytes(srcs[i]), cudaStreamPerThread));
#endif
        }
    }

    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    return true;
}

static void ggml_backend_cuda_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemsetAsync(ctx->dev_ptr, value, buffer->size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

// [grow] the buffer a growable buffer type hands out can be extended in place: more physical pages are mapped at
// the end of the address range it was given, so every byte already in it keeps its address. A plain device
// allocation has no such range and says so, which is what sends a caller to its copy path
#if defined(GGML_CUDA_VMM_BUFFERS)
// map pages behind the first `size` bytes of the range; false when the device has no free physical memory for them,
// which leaves the buffer exactly as it was
static bool ggml_backend_cuda_vmm_map(ggml_backend_cuda_buffer_context * ctx, size_t size) {
    const size_t gran = ctx->granularity;
    const size_t need = size == 0 ? 0 : gran * ((size + gran - 1) / gran);

    if (need <= ctx->mapped || need > ctx->reserved) {
        return true;
    }

    ggml_cuda_set_device(ctx->device);

    const size_t bytes = need - ctx->mapped;

    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = ggml_cuda_get_physical_device(ctx->device);

    CUmemGenericAllocationHandle handle;
    if (cuMemCreate(&handle, bytes, &prop, 0) != CUDA_SUCCESS) {
        GGML_LOG_ALLOC_FAIL("%s: no %.2f MiB of free device memory for the grow (%s)\n", __func__, bytes / 1048576.0, GGML_CUDA_NAME);
        return false;
    }

    const CUdeviceptr addr = (CUdeviceptr) ((char *) ctx->dev_ptr + ctx->mapped);
    CU_CHECK(cuMemMap(addr, bytes, 0, handle, 0));

    // the handle is no longer needed once the pages are mapped
    CU_CHECK(cuMemRelease(handle));

    ggml_cuda_vmm_grant_access(ctx->device, addr, bytes);

    ctx->mapped = need;
    return true;
}
#endif // defined(GGML_CUDA_VMM_BUFFERS)

static size_t ggml_backend_cuda_buffer_get_size_max(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;
    return ctx->reserved;
}

static bool ggml_backend_cuda_buffer_set_size(ggml_backend_buffer_t buffer, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;
#if defined(GGML_CUDA_VMM_BUFFERS)
    if (ctx->reserved == 0 || size > ctx->reserved) {
        // a plain allocation, or more than the range that was set aside: the caller keeps its copy path
        return false;
    }

    if (!ggml_backend_cuda_vmm_map(ctx, size)) {
        return false;
    }

    // a shrink gives the pages back: the range only keeps what the new size reaches into, and a later grow maps
    // them again. Rows below the new size are untouched either way
    const size_t gran = ctx->granularity;
    const size_t keep = size == 0 ? 0 : gran * ((size + gran - 1) / gran);
    if (keep < ctx->mapped) {
        ggml_cuda_set_device(ctx->device);
        CU_CHECK(cuMemUnmap((CUdeviceptr) ((char *) ctx->dev_ptr + keep), ctx->mapped - keep));
        ctx->mapped = keep;
        // a captured graph may still reach into the pages just unmapped
        ggml_cuda_invalidate_graphs(ctx->device, "a reserved buffer shrank");
    }

    return true;
#else
    GGML_UNUSED(ctx);
    GGML_UNUSED(size);
    return false;
#endif // defined(GGML_CUDA_VMM_BUFFERS)
}

static const ggml_backend_buffer_i ggml_backend_cuda_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_cuda_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_cuda_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_cuda_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_cuda_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cuda_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cuda_buffer_get_tensor,
    /* .set_tensor_2d   = */ ggml_backend_cuda_buffer_set_tensor_2d,
    /* .get_tensor_2d   = */ ggml_backend_cuda_buffer_get_tensor_2d,
    /* .cpy_tensor      = */ ggml_backend_cuda_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cuda_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ ggml_backend_cuda_buffer_set_tensor_n,
    /* .get_tensor_n    = */ ggml_backend_cuda_buffer_get_tensor_n,
    /* .cpy_tensor_n    = */ ggml_backend_cuda_buffer_cpy_tensor_n,
    /* .set_size        = */ ggml_backend_cuda_buffer_set_size,
    /* .get_size_max    = */ ggml_backend_cuda_buffer_get_size_max,
};

// cuda buffer type
struct ggml_backend_cuda_buffer_type_context {
    int device;
    std::string name;
};

static const char * ggml_backend_cuda_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_buffer_type_context * ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    return ctx->name.c_str();
}

#if defined(GGML_CUDA_VMM_BUFFERS)
static const char * ggml_backend_cuda_vmm_buffer_type_get_name(ggml_backend_buffer_type_t buft);
static ggml_backend_buffer_type_t ggml_backend_cuda_vmm_buffer_type(int device);
// the growable type reuses the plain type's alignment and per-tensor size, both defined below it
static size_t ggml_backend_cuda_buffer_type_get_alignment(ggml_backend_buffer_type_t buft);
static size_t ggml_backend_cuda_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor);
#endif // defined(GGML_CUDA_VMM_BUFFERS)

// the growable buffer type holds its tensors on the same device and in the same layout, so a tensor in either of
// them is a tensor on this backend
static bool ggml_backend_buft_is_cuda(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_buffer_type_get_name
#if defined(GGML_CUDA_VMM_BUFFERS)
        || buft->iface.get_name == ggml_backend_cuda_vmm_buffer_type_get_name
#endif // defined(GGML_CUDA_VMM_BUFFERS)
        ;
}

#if defined(GGML_CUDA_VMM_BUFFERS)
// [grow] how much address space a growable buffer sets aside for the size it is asked for: enough that a memory
// which grows keeps its rows where they are, and small enough that the reservation cannot starve a card with a
// narrow address space. A grow past it is refused (the caller copies, as before) and the buffers that copy
// rebuilds get a fresh reservation of their own
#define GGML_CUDA_VMM_GROW_FACTOR 4

static const char * ggml_backend_cuda_vmm_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_buffer_type_context * ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    return ctx->name.c_str();
}

static ggml_backend_buffer_t ggml_backend_cuda_vmm_buffer_type_alloc_buffer_reserved(ggml_backend_buffer_type_t buft, size_t size, size_t reserve) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;
    const int device = buft_ctx->device;

    ggml_cuda_set_device(device);

    const size_t granularity = ggml_cuda_info().devices[device].vmm_granularity;
    const size_t size_first  = size == 0 ? 0 : granularity * ((size + granularity - 1) / granularity);
    const size_t size_want   = reserve == 0 ? 0 : granularity * ((reserve + granularity - 1) / granularity);

    // the address range: nothing is spent on it until it has pages behind it, so ask for room to grow. A card that
    // will not reserve that much gets the largest range it will take, down to the size being asked for now
    size_t reserved = std::max(std::max(size_first, granularity), size_want);
    CUdeviceptr addr = 0;
    while (true) {
        if (cuMemAddressReserve(&addr, reserved, granularity, 0, 0) == CUDA_SUCCESS) {
            break;
        }
        if (reserved <= std::max<size_t>(size_first, granularity)) {
            GGML_LOG_ALLOC_FAIL("%s: reserving %.2f MiB of virtual memory on device %d failed%s\n", __func__, reserved / 1048576.0, device,
                    ggml_backend_alloc_is_probe() ? " (probe, expected)" : "");
            return nullptr;
        }
        reserved = std::max(std::max<size_t>(size_first, granularity), reserved / 2);
    }

    ggml_backend_cuda_buffer_context * ctx = new ggml_backend_cuda_buffer_context(device, (void *) addr);
    ctx->reserved    = reserved;
    ctx->granularity = granularity;

    // the pages the caller asked for now; a failure here is an allocation failure, as cudaMalloc would be
    if (!ggml_backend_cuda_vmm_map(ctx, size)) {
        delete ctx;
        return nullptr;
    }

    return ggml_backend_buffer_init(buft, ggml_backend_cuda_buffer_interface, ctx, size);
}

static ggml_backend_buffer_t ggml_backend_cuda_vmm_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    // nothing says how far this buffer will grow: leave room for GGML_CUDA_VMM_GROW_FACTOR times the bytes it takes
    // now. A caller that knows - a KV cache built at the ceiling - asks for its own range instead
    return ggml_backend_cuda_vmm_buffer_type_alloc_buffer_reserved(buft, size, std::max<size_t>(size, 1) * GGML_CUDA_VMM_GROW_FACTOR);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_vmm_buffer_type_get_growable(ggml_backend_buffer_type_t buft) {
    // already the growable type
    return buft;
}

static const ggml_backend_buffer_type_i ggml_backend_cuda_vmm_buffer_type_interface = {
    /* .get_name            = */ ggml_backend_cuda_vmm_buffer_type_get_name,
    /* .alloc_buffer        = */ ggml_backend_cuda_vmm_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ NULL,
    /* .get_alignment       = */ ggml_backend_cuda_buffer_type_get_alignment,
    /* .get_max_size        = */ NULL, // defaults to SIZE_MAX
    /* .get_alloc_size      = */ ggml_backend_cuda_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ NULL,
    /* .is_host             = */ NULL,
    /* .get_growable        = */ ggml_backend_cuda_vmm_buffer_type_get_growable,
    /* .alloc_buffer_reserved = */ ggml_backend_cuda_vmm_buffer_type_alloc_buffer_reserved,
};

static ggml_backend_buffer_type_t ggml_backend_cuda_vmm_buffer_type(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    if (device < 0 || device >= ggml_backend_cuda_get_device_count()) {
        return nullptr;
    }
    if (!ggml_cuda_info().devices[device].vmm) {
        // the card cannot reserve address space (or the build was configured without VMM): no growable type at all
        return nullptr;
    }

    static ggml_backend_buffer_type ggml_backend_cuda_vmm_buffer_types[GGML_CUDA_MAX_DEVICES];

    static bool ggml_backend_cuda_vmm_buffer_type_initialized = false;

    if (!ggml_backend_cuda_vmm_buffer_type_initialized) {
        for (int i = 0; i < ggml_backend_cuda_get_device_count(); i++) {
            ggml_backend_cuda_vmm_buffer_types[i] = {
                /* .iface    = */ ggml_backend_cuda_vmm_buffer_type_interface,
                /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), i),
                /* .context  = */ new ggml_backend_cuda_buffer_type_context{i, GGML_CUDA_NAME + std::to_string(i) + " (vmm)"},
            };
        }
        ggml_backend_cuda_vmm_buffer_type_initialized = true;
    }

    return &ggml_backend_cuda_vmm_buffer_types[device];
}
#endif // defined(GGML_CUDA_VMM_BUFFERS)

static ggml_backend_buffer_t ggml_backend_cuda_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    ggml_cuda_set_device(buft_ctx->device);

    void * dev_ptr;
    cudaError_t err = ggml_cuda_device_malloc(&dev_ptr, size, buft_ctx->device);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        // [alloc-probe] a caller trying the larger of two layouts first has said so; do not call its
        // expected failure an error - somebody grepping the log for OOM would read it as the process dying
        GGML_LOG_ALLOC_FAIL("%s: allocating %.2f MiB on device %d: cudaMalloc failed: %s%s\n", __func__, size / 1024.0 / 1024.0, buft_ctx->device, cudaGetErrorString(err),
                ggml_backend_alloc_is_probe() ? " (probe, expected)" : "");
        return nullptr;
    }

    ggml_backend_cuda_buffer_context * ctx = new ggml_backend_cuda_buffer_context(buft_ctx->device, dev_ptr);

    return ggml_backend_buffer_init(buft, ggml_backend_cuda_buffer_interface, ctx, size);
}

static size_t ggml_backend_cuda_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return 128;

    GGML_UNUSED(buft);
}

static size_t ggml_backend_cuda_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *) buft->context;

    size_t size = tensor->op == GGML_OP_FLASH_ATTN_EXT
        ? ggml_cuda_flash_attn_ext_get_alloc_size(buft_ctx->device, tensor)
        : ggml_nbytes(tensor);
    int64_t ne0 = tensor->ne[0];

    // [TAG_ALLOC_SIZE_EXPAND]
    if (ggml_is_quantized(tensor->type)) {
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            GGML_ASSERT(tensor->nb[0] == ggml_element_size(tensor));
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }
    }

    return size;
}

static ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type_get_growable(ggml_backend_buffer_type_t buft) {
#if defined(GGML_CUDA_VMM_BUFFERS)
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *) buft->context;

    // nullptr on a card that cannot reserve address space, and on a build configured without VMM
    return ggml_backend_cuda_vmm_buffer_type(buft_ctx->device);
#else
    GGML_UNUSED(buft);
    return nullptr;
#endif // defined(GGML_CUDA_VMM_BUFFERS)
}

static const ggml_backend_buffer_type_i ggml_backend_cuda_buffer_type_interface = {
    /* .get_name            = */ ggml_backend_cuda_buffer_type_get_name,
    /* .alloc_buffer        = */ ggml_backend_cuda_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ NULL,
    /* .get_alignment       = */ ggml_backend_cuda_buffer_type_get_alignment,
    /* .get_max_size        = */ NULL, // defaults to SIZE_MAX
    /* .get_alloc_size      = */ ggml_backend_cuda_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ NULL,
    /* .is_host             = */ NULL,
    /* .get_growable        = */ ggml_backend_cuda_buffer_type_get_growable,
};

ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    if (device >= ggml_backend_cuda_get_device_count()) {
        return nullptr;
    }

    static ggml_backend_buffer_type ggml_backend_cuda_buffer_types[GGML_CUDA_MAX_DEVICES];

    static bool ggml_backend_cuda_buffer_type_initialized = false;

    if (!ggml_backend_cuda_buffer_type_initialized) {
        for (int i = 0; i < ggml_backend_cuda_get_device_count(); i++) {
            ggml_backend_cuda_buffer_types[i] = {
                /* .iface    = */ ggml_backend_cuda_buffer_type_interface,
                /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), i),
                /* .context  = */ new ggml_backend_cuda_buffer_type_context{i, GGML_CUDA_NAME + std::to_string(i)},
            };
        }
        ggml_backend_cuda_buffer_type_initialized = true;
    }

    return &ggml_backend_cuda_buffer_types[device];
}

// a tensor on `device` of this backend: the plain device buffer type, or the growable one - which holds its
// tensors on the same device, in the same layout, so both are this backend's
static bool ggml_backend_buft_is_cuda_device(ggml_backend_buffer_type_t buft, int device) {
    if (buft == ggml_backend_cuda_buffer_type(device)) {
        return true;
    }
#if defined(GGML_CUDA_VMM_BUFFERS)
    return buft == ggml_backend_cuda_vmm_buffer_type(device);
#else
    return false;
#endif // defined(GGML_CUDA_VMM_BUFFERS)
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
bool ggml_cuda_tensor_on_device(const ggml_tensor * t, int device) {
    return t->buffer != nullptr && ggml_backend_buft_is_cuda_device(t->buffer->buft, device);
}
#endif

// Communication context for multi-GPU AllReduce during tensor parallelism.
//
// Created once per meta backend instance.  Resources for the selected mode
// (NCCL communicators or the internal AllReduce pipeline) are initialised
// eagerly during comm_init so any init failure surfaces at startup rather
// than mid-run.
struct ggml_backend_cuda_comm_context {
    using try_allreduce_fn = bool(*)(ggml_backend_cuda_comm_context *, struct ggml_tensor **);

    std::vector<ggml_backend_t> backends;
    std::vector<int>            dev_ids;

    // Set by the init chain (comm_init_{nccl, internal, none}) to one of
    // try_allreduce_{nccl, internal, butterfly}.  nccl needs `comms`,
    // internal needs `ar_pipeline`, butterfly needs nothing.  Per-call
    // failures return false; the meta backend's generic implementation then
    // handles that call.
    try_allreduce_fn            try_allreduce = nullptr;

    // GGML_CUDA_AR_CE=1: two-device BF16 reductions move their data with peer copies issued from the compute thread
    // (copy engines, no NCCL proxy thread). ce_ev[i][0]: device i converted its input, ce_ev[i][1]: its push landed.
    bool                        ce_p2p = false;
    cudaEvent_t                 ce_ev[2][2] = {};

    ggml_cuda_ar_pipeline *     ar_pipeline = nullptr;

    // Number of ranks in the communicator when each rank is a separate process. Zero unless
    // comm_init_rank created this context.
    int                         world_size = 0;

    // Number of ranks taking part in the reduction. For a communicator from comm_init_rank this is
    // world_size. Otherwise it is the number of backends this process holds. The NCCL reduction
    // uses it to choose the tensor size below which it reduces in F32 rather than converting to
    // BF16 first.
    size_t n_ranks() const {
        return world_size > 0 ? (size_t) world_size : backends.size();
    }

#ifdef GGML_USE_NCCL
    std::vector<ncclComm_t>     comms;
#endif // GGML_USE_NCCL

    ~ggml_backend_cuda_comm_context() {
        for (auto & dev_ev : ce_ev) {
            for (cudaEvent_t & ev : dev_ev) {
                if (ev != nullptr) {
                    (void) cudaEventDestroy(ev);
                }
            }
        }
#ifdef GGML_USE_NCCL
        for (ncclComm_t comm : comms) {
            NCCL_CHECK(ncclCommDestroy(comm));
        }
#endif // GGML_USE_NCCL
        ggml_cuda_ar_pipeline_free(ar_pipeline);
    }
};

#ifdef GGML_USE_NCCL
static __global__ void k_ar_ce_sum_bf16(const nv_bfloat16 * __restrict__ a, const nv_bfloat16 * __restrict__ b,
        float * __restrict__ dst, const int64_t n) {
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        // rounded to BF16 like the NCCL BF16 sum it replaces. __float2bfloat16 rounds to nearest even on CUDA and HIP,
        // HIP has no _rn variant
        dst[i] = __bfloat162float(__float2bfloat16(__bfloat162float(a[i]) + __bfloat162float(b[i])));
    }
}

// Each device converts to BF16, pushes its copy into a buffer on the peer with a peer memcpy on its own stream, waits
// for the peer's push, then sums. The waits are stream-ordered, so no host thread ever has to make progress: a CUDA
// call that synchronizes a device (cudaFree, lazy module load) cannot deadlock it, unlike NCCL's copy-engine mode.
static void ggml_backend_cuda_comm_allreduce_ce(ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors, const int64_t ne) {
    to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);

    ggml_backend_cuda_context * ctx[2];
    ggml_cuda_pool_alloc<nv_bfloat16> own[2];
    ggml_cuda_pool_alloc<nv_bfloat16> peer[2];
    for (int i = 0; i < 2; ++i) {
        ctx[i] = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        ggml_cuda_set_device(ctx[i]->device);
        own[i].pool  = &ctx[i]->pool();
        peer[i].pool = &ctx[i]->pool();
        own[i].alloc(ne);
        peer[i].alloc(ne);
        if (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) {
            to_bf16(tensors[i]->data, own[i].get(), ne, ctx[i]->stream());
        } else {
            CUDA_CHECK(cudaMemsetAsync(own[i].get(), 0, ne * sizeof(nv_bfloat16), ctx[i]->stream()));
        }
        CUDA_CHECK(cudaGetLastError());
        // after this, everything device i queued before is done, including its earlier use of peer[i]
        CUDA_CHECK(cudaEventRecord(comm_ctx->ce_ev[i][0], ctx[i]->stream()));
    }
    for (int i = 0; i < 2; ++i) {
        const int j = 1 - i;
        ggml_cuda_set_device(ctx[i]->device);
        CUDA_CHECK(cudaStreamWaitEvent(ctx[i]->stream(), comm_ctx->ce_ev[j][0], 0));
        CUDA_CHECK(cudaMemcpyPeerAsync(peer[j].get(), ctx[j]->device, own[i].get(), ctx[i]->device,
                                       ne * sizeof(nv_bfloat16), ctx[i]->stream()));
        CUDA_CHECK(cudaEventRecord(comm_ctx->ce_ev[i][1], ctx[i]->stream()));
    }
    for (int i = 0; i < 2; ++i) {
        const int j = 1 - i;
        ggml_cuda_set_device(ctx[i]->device);
        CUDA_CHECK(cudaStreamWaitEvent(ctx[i]->stream(), comm_ctx->ce_ev[j][1], 0));
        const int threads = 256;
        const int64_t blocks = std::min<int64_t>((ne + threads - 1) / threads, 65535);
        k_ar_ce_sum_bf16<<<(unsigned int) blocks, threads, 0, ctx[i]->stream()>>>(own[i].get(), peer[i].get(), (float *) tensors[i]->data, ne);
        CUDA_CHECK(cudaGetLastError());
    }
}

// AllReduce via NCCL. F32 tensors are reduced as FP32 if they are small and as BF16 if they are large
// (bandwidth-bound), then converted back to FP32. F16 and BF16 tensors are reduced in their own type.
static bool ggml_backend_cuda_comm_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    const ggml_type type = tensors[0]->type;

    ncclDataType_t nccl_type;
    switch (type) {
        case GGML_TYPE_F32:  nccl_type = ncclFloat;    break;
        case GGML_TYPE_F16:  nccl_type = ncclHalf;     break;
        case GGML_TYPE_BF16: nccl_type = ncclBfloat16; break;
        default:
            return false;
    }

    const int64_t ne = ggml_nelements(tensors[0]);
    // FIXME the input of llm_graph_context::build_in_out_ids can produce a tensor with 0 elements if n_outputs == 0
    // This then causes a crash in this function
    if (ne == 0) {
        return true;
    }

    // the reductions below read and write F32, other types take the generic implementation of the meta backend
    if (tensors[0]->type != GGML_TYPE_F32) {
        return false;
    }

    const size_t n_backends = comm_ctx->backends.size();
    const size_t n_ranks    = comm_ctx->n_ranks();

    for (size_t i = 0; i < n_backends; ++i) {
        GGML_ASSERT(tensors[i] != nullptr);
        GGML_ASSERT(tensors[i]->type == type);
        GGML_ASSERT(ggml_nelements(tensors[i]) == ne);
        GGML_ASSERT(ggml_is_contiguously_allocated(tensors[i]));
    }

    // a gather holds values (ids) that each come from one rank: reduce in F32, BF16 would round them
    if (ggml_meta_is_gather(tensors[0])) {
        NCCL_CHECK(ncclGroupStart());
        for (size_t i = 0; i < n_backends; ++i) {
            ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
            NCCL_CHECK(ncclAllReduce(tensors[i]->data, tensors[i]->data, ne, ncclFloat, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
        }
        NCCL_CHECK(ncclGroupEnd());
        return true;
    }

    // For F16/BF16 tensors and for small F32 tensors, simply reduce them in their own type.
    // The following heuristic for how "small" a tensor should be is based on RTX 4090s connected via 16x PCIe 4.0.
    const bool small = (n_ranks <= 2 && ne < 32768) || (n_ranks == 3 && ne < 131072) || (n_ranks >= 4 && ne < 262144);
    if (type != GGML_TYPE_F32 || small) {
        for (size_t i = 0; i < n_backends; ++i) {
            if ((tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
                ggml_cuda_set_device(cuda_ctx->device);
                CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0, ggml_nbytes(tensors[i]), cuda_ctx->stream()));
            }
        }
        NCCL_CHECK(ncclGroupStart());
        for (size_t i = 0; i < n_backends; ++i) {
            ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
            NCCL_CHECK(ncclAllReduce(tensors[i]->data, tensors[i]->data, ne, nccl_type, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
        }
        NCCL_CHECK(ncclGroupEnd());
        return true;
    }

    if (comm_ctx->ce_p2p && n_backends == 2 && comm_ctx->world_size == 0) {
        ggml_backend_cuda_comm_allreduce_ce(comm_ctx, tensors, ne);
        return true;
    }

    // For large F32 tensors it's faster to compress them to BF16 for the reduction:
    to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
    to_fp32_cuda_t to_fp32 = ggml_get_to_fp32_cuda(GGML_TYPE_BF16);

    ggml_cuda_pool_alloc<nv_bfloat16> tmp[GGML_CUDA_MAX_DEVICES];
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        tmp[i].pool = &cuda_ctx->pool();
        tmp[i].alloc(ne);

        ggml_cuda_set_device(cuda_ctx->device);
        if (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) {
            to_bf16(tensors[i]->data, tmp[i].get(), ne, cuda_ctx->stream());
        } else {
            CUDA_CHECK(cudaMemsetAsync(tmp[i].get(), 0, ne * sizeof(nv_bfloat16), cuda_ctx->stream()));
        }
        CUDA_CHECK(cudaGetLastError());
    }

    NCCL_CHECK(ncclGroupStart());
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        NCCL_CHECK(ncclAllReduce(tmp[i].get(), tmp[i].get(), ne, ncclBfloat16, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
    }
    NCCL_CHECK(ncclGroupEnd());

    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;

        ggml_cuda_set_device(cuda_ctx->device);
        to_fp32(tmp[i].get(), (float *) tensors[i]->data, ne, cuda_ctx->stream());
        CUDA_CHECK(cudaGetLastError());
    }

    return true;
}
#endif // GGML_USE_NCCL

// Run the internal AR pipeline.  Returns false on unsupported / failed input
// -- the caller decides whether to abort (env-forced) or fall back silently.
static bool ggml_backend_cuda_comm_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    GGML_ASSERT(comm_ctx->ar_pipeline != nullptr);

    const size_t n_backends = comm_ctx->backends.size();
    GGML_ASSERT(n_backends == 2);
    GGML_ASSERT(tensors[0] != nullptr);

    const int64_t   ne   = ggml_nelements(tensors[0]);
    const ggml_type type = tensors[0]->type;

    if (type != GGML_TYPE_F32 && type != GGML_TYPE_F16 && type != GGML_TYPE_BF16) {
        GGML_LOG_DEBUG("%s: internal unsupported: type=%d\n", __func__, (int) type);
        return false;
    }
    if (ggml_meta_is_gather(tensors[0])) {
        return false; // the pipeline may reduce F32 as BF16; the generic path adds in F32
    }

    if (ne == 0) {
        return true;
    }

    for (size_t i = 0; i < n_backends; ++i) {
        if (tensors[i] == nullptr) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] is null\n", __func__, i);
            return false;
        }
        if (ggml_nelements(tensors[i]) != ne || tensors[i]->type != type) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] ne=%" PRId64 " type=%d expected ne=%" PRId64 " type=%d\n",
                           __func__, i, ggml_nelements(tensors[i]), (int) tensors[i]->type, ne, (int) type);
            return false;
        }
        if (!ggml_is_contiguously_allocated(tensors[i])) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] is not contiguously allocated: ne=%" PRId64 " nbytes=%zu packed=%zu type=%d\n",
                           __func__, i, ne, ggml_nbytes(tensors[i]),
                           (size_t) ne * ggml_type_size(type) / ggml_blck_size(type), (int) type);
            return false;
        }
        if (((uintptr_t) tensors[i]->data & 0xF) != 0) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] data pointer is not 16-byte aligned: %p type=%d ne=%" PRId64 "\n",
                           __func__, i, tensors[i]->data, (int) type, ne);
            return false;
        }
        GGML_ASSERT((ggml_nbytes(tensors[i]) & 0xF) == 0);
    }

    return ggml_cuda_ar_allreduce(comm_ctx->ar_pipeline, comm_ctx->backends.data(), tensors);
}

// ---------------------------------------------------------------------------
// Per-call dispatch -- three variants, one per backend.  Each is set as
// comm_ctx->try_allreduce by the matching init step.  Per-call failure
// returns false; the meta backend's generic implementation handles that call.
// ---------------------------------------------------------------------------

#ifdef GGML_USE_NCCL
static bool ggml_backend_cuda_comm_try_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    return ggml_backend_cuda_comm_allreduce_nccl(comm_ctx, tensors);
}
#endif // GGML_USE_NCCL

static bool ggml_backend_cuda_comm_try_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    return ggml_backend_cuda_comm_allreduce_internal(comm_ctx, tensors);
}

static bool ggml_backend_cuda_comm_try_allreduce_butterfly(
        ggml_backend_cuda_comm_context *, struct ggml_tensor **) {
    return false;
}

static void ggml_backend_cuda_comm_free(void * comm_ctx_v) {
    if (comm_ctx_v == nullptr) {
        return;
    }
    delete static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
}

// ---------------------------------------------------------------------------
// Init -- chained nccl -> internal -> none.  Each step tries to bring up its
// resource; on failure it warns and recurses into the next step.
// ---------------------------------------------------------------------------
static void ggml_backend_cuda_comm_init_none(ggml_backend_cuda_comm_context * ret) {
    ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_butterfly;
}

static void ggml_backend_cuda_comm_init_internal(ggml_backend_cuda_comm_context * ret) {
    ret->ar_pipeline = ggml_cuda_ar_pipeline_init(ret->dev_ids.data(), ret->dev_ids.size());
    if (ret->ar_pipeline) {
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_internal;
        return;
    }

    // Clear sticky CUDA error from the failed init.
    (void) cudaGetLastError();
    GGML_LOG_WARN("internal AllReduce init failed (n_devices != 2?); "
                  "falling back to meta-backend butterfly\n");
    ggml_backend_cuda_comm_init_none(ret);
}

static void ggml_backend_cuda_comm_init_nccl(ggml_backend_cuda_comm_context * ret) {
#ifdef GGML_USE_NCCL
    // Disabling NCCL path when CUDA virtual devices are in use since NCCL requires one distinct physical GPU per rank.
    const ggml_cuda_device_info & info = ggml_cuda_info();
    if (info.device_count > info.physical_device_count) {
        GGML_LOG_WARN("NCCL disabled: virtual devices in use; "
                      "falling back to internal AllReduce\n");
        ggml_backend_cuda_comm_init_internal(ret);
        return;
    }

    const size_t n = ret->dev_ids.size();
    ret->comms.resize(n);
    ncclResult_t rc = ncclCommInitAll(ret->comms.data(), (int) n, ret->dev_ids.data());
    if (rc == ncclSuccess) {
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_nccl;
        const char * ce_env = getenv("GGML_CUDA_AR_CE");
        if (ce_env != nullptr && atoi(ce_env) != 0 && n == 2) {
            bool ok = true;
            for (int i = 0; i < 2 && ok; ++i) {
                int can = 0;
                CUDA_CHECK(cudaDeviceCanAccessPeer(&can, ret->dev_ids[i], ret->dev_ids[1 - i]));
                ok = can != 0;
            }
            for (int i = 0; i < 2 && ok; ++i) {
                ggml_cuda_set_device(ret->dev_ids[i]);
                const cudaError_t err = cudaDeviceEnablePeerAccess(ret->dev_ids[1 - i], 0);
                if (err != cudaSuccess && err != cudaErrorPeerAccessAlreadyEnabled) {
                    ok = false;
                }
                (void) cudaGetLastError();
                for (int k = 0; k < 2 && ok; ++k) {
                    CUDA_CHECK(cudaEventCreateWithFlags(&ret->ce_ev[i][k], cudaEventDisableTiming));
                }
            }
            ret->ce_p2p = ok;
            GGML_LOG_INFO("%s: BF16 all-reduce through peer copies (GGML_CUDA_AR_CE): %s\n", __func__, ok ? "on" : "off, no peer access");
        }
        return;
    }

    ret->comms.clear();
    GGML_LOG_WARN("NCCL init failed (%s); falling back to internal AllReduce\n",
                  ncclGetErrorString(rc));
#else // GGML_USE_NCCL
#ifndef GGML_USE_HIP
    GGML_LOG_WARN("NCCL not compiled in; falling back to internal AllReduce.  "
                  "Recompile with -DGGML_CUDA_NCCL=ON for best multi-GPU performance.\n");
#endif // !GGML_USE_HIP
#endif // GGML_USE_NCCL

    ggml_backend_cuda_comm_init_internal(ret);
}

// Top-level init.  Picks one of the three init paths based on
// GGML_CUDA_ALLREDUCE (or the platform default) and lets the chain handle
// any fallback.  Unrecognised env values warn and fall through to the
// platform default.
static void * ggml_backend_cuda_comm_init(ggml_backend_t * backends, size_t n_backends) {
    for (size_t i = 0; i < n_backends; i++) {
        if (!ggml_backend_is_cuda(backends[i])) {
            return nullptr;
        }
    }

    auto * ret = new ggml_backend_cuda_comm_context;
    ret->backends.assign(backends, backends + n_backends);
    ret->dev_ids.reserve(n_backends);
    for (size_t i = 0; i < n_backends; i++) {
        ret->dev_ids.push_back(static_cast<ggml_backend_cuda_context *>(backends[i]->context)->device);
    }

    const char * env = getenv("GGML_CUDA_ALLREDUCE");
    if (!env) {
        // Platform default: Linux uses NCCL, otherwise (generally Windows) internal
#if defined(__linux__)
        ggml_backend_cuda_comm_init_nccl(ret);
#else
        ggml_backend_cuda_comm_init_internal(ret);
#endif // defined(__linux__)
    } else {
        std::string env_str(env);
        if (env_str == "nccl") {
            ggml_backend_cuda_comm_init_nccl(ret);
        } else if (env_str == "internal") {
            ggml_backend_cuda_comm_init_internal(ret);
        } else if (env_str == "none") {
            ggml_backend_cuda_comm_init_none(ret);
        } else {
            GGML_LOG_WARN("unknown GGML_CUDA_ALLREDUCE value: %s\n", env);
            ggml_backend_cuda_comm_init_none(ret);
        }
    }

    return ret;
}

#ifdef GGML_USE_NCCL
// Builds the communicator with ncclCommInitRank, for the case where each rank is its own
// process. Blocks until all world_size ranks have joined.
static void * ggml_backend_cuda_comm_init_rank(ggml_backend_t backend, int rank, int world_size,
                                               ggml_backend_comm_bootstrap_callback bootstrap_callback, void * bootstrap_callback_data) {
    if (world_size < 1 || rank < 0 || rank >= world_size) {
        GGML_LOG_ERROR("%s: invalid rank %d for world size %d\n", __func__, rank, world_size);
        return nullptr;
    }

    // Every rank sends whether its local checks passed, and rank 0 also sends the NCCL unique id.
    // So all ranks either join together or fail together, and no rank waits in ncclCommInitRank alone.
    struct bootstrap_msg {
        uint8_t      ok;
        ncclUniqueId id;
    };
    bootstrap_msg local;
    memset(&local, 0, sizeof(local));
    local.ok = 1;

    if (!ggml_backend_is_cuda(backend)) {
        GGML_LOG_ERROR("%s: backend is not a CUDA backend\n", __func__);
        local.ok = 0;
    } else {
        // NCCL requires one distinct physical GPU per rank, see ggml_backend_cuda_comm_init_nccl.
        const ggml_cuda_device_info & info = ggml_cuda_info();
        if (info.device_count > info.physical_device_count) {
            GGML_LOG_ERROR("%s: CUDA virtual devices are in use, which NCCL does not support\n", __func__);
            local.ok = 0;
        }
    }
    if (local.ok && rank == 0) {
        const ncclResult_t rc = ncclGetUniqueId(&local.id);
        if (rc != ncclSuccess) {
            GGML_LOG_ERROR("%s: ncclGetUniqueId failed (%s)\n", __func__, ncclGetErrorString(rc));
            local.ok = 0;
        }
    }

    std::vector<bootstrap_msg> all(world_size);
    if (!bootstrap_callback(bootstrap_callback_data, &local, all.data(), sizeof(local))) {
        GGML_LOG_ERROR("%s: bootstrap exchange failed on rank %d\n", __func__, rank);
        return nullptr;
    }
    for (int i = 0; i < world_size; i++) {
        if (!all[i].ok) {
            GGML_LOG_ERROR("%s: rank %d failed its setup checks\n", __func__, i);
            return nullptr;
        }
    }

    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    auto * ret = new ggml_backend_cuda_comm_context;
    ret->backends.push_back(backend);
    ret->dev_ids.push_back(cuda_ctx->device);
    ret->world_size = world_size;
    ret->comms.resize(1);
    ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_nccl;

    // On DGX Spark, NCCL picks 64 channels by default, which is slower and uses more memory than 8.
    // NCCL_MAX_CTAS still overrides this.
    ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_GB10) {
        config.maxCTAs = 8;
    }

    ggml_cuda_set_device(cuda_ctx->device);
    const ncclResult_t rc = ncclCommInitRankConfig(&ret->comms[0], world_size, all[0].id, rank, &config);
    if (rc != ncclSuccess) {
        GGML_LOG_ERROR("%s: ncclCommInitRankConfig failed for rank %d/%d (%s)\n",
                       __func__, rank, world_size, ncclGetErrorString(rc));
        ret->comms.clear();
        delete ret;
        return nullptr;
    }

    GGML_LOG_INFO("%s: joined NCCL communicator as rank %d/%d on device %d\n",
                  __func__, rank, world_size, cuda_ctx->device);
    return ret;
}
#endif // GGML_USE_NCCL

// Top-level dispatch -- calls the function pointer chosen by comm_init.
// Returns false to let the meta-backend's butterfly run.
static bool ggml_backend_cuda_comm_allreduce_tensor(void * comm_ctx_v, struct ggml_tensor ** tensors) {
    if (comm_ctx_v == nullptr) {
        return false;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    return comm_ctx->try_allreduce(comm_ctx, tensors);
}

// host buffer type

static const char * ggml_backend_cuda_host_buffer_type_name(ggml_backend_buffer_type_t buft) {
    return GGML_CUDA_NAME "_Host";

    GGML_UNUSED(buft);
}

static bool ggml_backend_buft_is_cuda_host(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
}

static void ggml_backend_cuda_host_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_cuda_longterm_unpin(buffer->context);
    CUDA_CHECK(cudaFreeHost(buffer->context));
}

static ggml_backend_buffer_t ggml_backend_cuda_host_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void * ptr = ggml_cuda_host_malloc(size);

    if (ptr == nullptr) {
        // fallback to cpu buffer
        return ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    }
    ggml_cuda_longterm_pin(ptr, size);

    ggml_backend_buffer_t buffer = ggml_backend_cpu_buffer_from_ptr(ptr, size);
    buffer->buft = buft;
    buffer->iface.free_buffer = ggml_backend_cuda_host_buffer_free_buffer;

    return buffer;
}

static size_t ggml_backend_cuda_host_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    // very large pinned allocations can fail (e.g. on Windows) and fall back to pageable memory, smaller ones succeed
    return 4ull*1024*1024*1024;
}

ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type() {
    static struct ggml_backend_buffer_type ggml_backend_cuda_buffer_type_host = {
        /* .iface    = */ {
            /* .get_name            = */ ggml_backend_cuda_host_buffer_type_name,
            /* .alloc_buffer        = */ ggml_backend_cuda_host_buffer_type_alloc_buffer,
            /* .alloc_buffer_n      = */ NULL,
            /* .get_alignment       = */ ggml_backend_cpu_buffer_type()->iface.get_alignment,
            /* .get_max_size        = */ ggml_backend_cuda_host_buffer_type_get_max_size,
            /* .get_alloc_size      = */ ggml_backend_cpu_buffer_type()->iface.get_alloc_size,
            /* .get_alloc_size_n    = */ NULL,
            /* .is_host             = */ ggml_backend_cpu_buffer_type()->iface.is_host,
        },
        /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), 0),
        /* .context  = */ nullptr,
    };

    return &ggml_backend_cuda_buffer_type_host;
}

//static bool ggml_backend_buffer_is_cuda_host(ggml_backend_buffer_t buffer) {
//    return buffer->buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
//}

static bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst) {
    switch (dst->op) {
        case GGML_OP_ARGMAX:
            ggml_cuda_argmax(ctx, dst);
            break;
        case GGML_OP_COUNT_EQUAL:
            ggml_cuda_count_equal(ctx, dst);
            break;
        case GGML_OP_REPEAT:
            ggml_cuda_op_repeat(ctx, dst);
            break;
        case GGML_OP_REPEAT_BACK:
            ggml_cuda_op_repeat_back(ctx, dst);
            break;
        case GGML_OP_GET_ROWS:
            ggml_cuda_op_get_rows(ctx, dst);
            break;
        case GGML_OP_GET_ROWS_BACK:
            ggml_cuda_op_get_rows_back(ctx, dst);
            break;
        case GGML_OP_SET_ROWS:
            ggml_cuda_op_set_rows(ctx, dst);
            break;
        case GGML_OP_SET:
            ggml_cuda_op_set(ctx, dst);
            break;
        case GGML_OP_DUP:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_CPY:
            ggml_cuda_cpy(ctx, dst->src[0], dst->src[1]);
            break;
        case GGML_OP_CONT:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_ADD:
            ggml_cuda_op_add(ctx, dst);
            break;
        case GGML_OP_ADD_ID:
            ggml_cuda_op_add_id(ctx, dst);
            break;
        case GGML_OP_SUB:
            ggml_cuda_op_sub(ctx, dst);
            break;
        case GGML_OP_ACC:
            ggml_cuda_op_acc(ctx, dst);
            break;
        case GGML_OP_MUL:
            ggml_cuda_op_mul(ctx, dst);
            break;
        case GGML_OP_DIV:
            ggml_cuda_op_div(ctx, dst);
            break;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(dst)) {
                case GGML_UNARY_OP_ABS:
                    ggml_cuda_op_abs(ctx, dst);
                    break;
                case GGML_UNARY_OP_SGN:
                    ggml_cuda_op_sgn(ctx, dst);
                    break;
                case GGML_UNARY_OP_NEG:
                    ggml_cuda_op_neg(ctx, dst);
                    break;
                case GGML_UNARY_OP_STEP:
                    ggml_cuda_op_step(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU:
                    ggml_cuda_op_gelu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SILU:
                    ggml_cuda_op_silu(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_ERF:
                    ggml_cuda_op_gelu_erf(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_QUICK:
                    ggml_cuda_op_gelu_quick(ctx, dst);
                    break;
                case GGML_UNARY_OP_TANH:
                    ggml_cuda_op_tanh(ctx, dst);
                    break;
                case GGML_UNARY_OP_RELU:
                    ggml_cuda_op_relu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SIGMOID:
                    ggml_cuda_op_sigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSIGMOID:
                    ggml_cuda_op_hardsigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSWISH:
                    ggml_cuda_op_hardswish(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXP:
                    ggml_cuda_op_exp(ctx, dst);
                    break;
                case GGML_UNARY_OP_ELU:
                    ggml_cuda_op_elu(ctx, dst);
                    break;
                case GGML_UNARY_OP_XIELU:
                    ggml_cuda_op_xielu(ctx, dst);
                    break;
                case GGML_UNARY_OP_FLOOR:
                    ggml_cuda_op_floor(ctx, dst);
                    break;
                case GGML_UNARY_OP_CEIL:
                    ggml_cuda_op_ceil(ctx, dst);
                    break;
                case GGML_UNARY_OP_ROUND:
                    ggml_cuda_op_round(ctx, dst);
                    break;
                case GGML_UNARY_OP_TRUNC:
                    ggml_cuda_op_trunc(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXPM1:
                    ggml_cuda_op_expm1(ctx, dst);
                    break;
                case GGML_UNARY_OP_SOFTPLUS:
                    ggml_cuda_op_softplus(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(dst)) {
                case GGML_GLU_OP_REGLU:
                    ggml_cuda_op_reglu(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU:
                    ggml_cuda_op_geglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU:
                    ggml_cuda_op_swiglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI:
                    ggml_cuda_op_swiglu_oai(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_ERF:
                    ggml_cuda_op_geglu_erf(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_QUICK:
                    ggml_cuda_op_geglu_quick(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    ggml_cuda_op_swiglu_clamp(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_NORM:
            ggml_cuda_op_norm(ctx, dst);
            break;
        case GGML_OP_GROUP_NORM:
            ggml_cuda_op_group_norm(ctx, dst);
            break;
        case GGML_OP_L2_NORM:
            ggml_cuda_op_l2_norm(ctx, dst);
            break;
        case GGML_OP_CONCAT:
            ggml_cuda_op_concat(ctx, dst);
            break;
        case GGML_OP_UPSCALE:
            ggml_cuda_op_upscale(ctx, dst);
            break;
        case GGML_OP_PAD:
            ggml_cuda_op_pad(ctx, dst);
            break;
        case GGML_OP_PAD_REFLECT_1D:
            ggml_cuda_op_pad_reflect_1d(ctx, dst);
            break;
        case GGML_OP_ARANGE:
            ggml_cuda_op_arange(ctx, dst);
            break;
        case GGML_OP_TIMESTEP_EMBEDDING:
            ggml_cuda_op_timestep_embedding(ctx, dst);
            break;
        case GGML_OP_LEAKY_RELU:
            ggml_cuda_op_leaky_relu(ctx, dst);
            break;
        case GGML_OP_SILU_BACK:
            ggml_cuda_op_silu_back(ctx, dst);
            break;
        case GGML_OP_RMS_NORM:
            ggml_cuda_op_rms_norm(ctx, dst);
            break;
        case GGML_OP_RMS_NORM_BACK:
            ggml_cuda_op_rms_norm_back(ctx, dst);
            break;
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
            ggml_cuda_op_mul_mat(ctx, dst);
            break;
        case GGML_OP_OUT_PROD:
            ggml_cuda_out_prod(ctx, dst);
            break;
        case GGML_OP_SCALE:
            ggml_cuda_op_scale(ctx, dst);
            break;
        case GGML_OP_SQR:
            ggml_cuda_op_sqr(ctx, dst);
            break;
        case GGML_OP_SQRT:
            ggml_cuda_op_sqrt(ctx, dst);
            break;
        case GGML_OP_SIN:
            ggml_cuda_op_sin(ctx, dst);
            break;
        case GGML_OP_COS:
            ggml_cuda_op_cos(ctx, dst);
            break;
        case GGML_OP_CLAMP:
            ggml_cuda_op_clamp(ctx, dst);
            break;
        case GGML_OP_LOG:
            ggml_cuda_op_log(ctx, dst);
            break;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
                break;
        case GGML_OP_DIAG:
            ggml_cuda_op_diag(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX:
            ggml_cuda_op_soft_max(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX_BACK:
            ggml_cuda_op_soft_max_back(ctx, dst);
            break;
        case GGML_OP_ROPE:
            ggml_cuda_op_rope(ctx, dst);
            break;
        case GGML_OP_ROPE_BACK:
            ggml_cuda_op_rope_back(ctx, dst);
            break;
        case GGML_OP_ROLL:
            ggml_cuda_op_roll(ctx, dst);
            break;
        case GGML_OP_IM2COL:
            ggml_cuda_op_im2col(ctx, dst);
            break;
        case GGML_OP_IM2COL_3D:
            ggml_cuda_op_im2col_3d(ctx, dst);
            break;
        case GGML_OP_CONV_2D:
            ggml_cuda_op_conv2d(ctx, dst);
            break;
        case GGML_OP_CONV_3D:
            ggml_cuda_op_conv3d(ctx, dst);
            break;
        case GGML_OP_CONV_2D_DW:
            ggml_cuda_op_conv2d_dw(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_2D:
            ggml_cuda_conv_2d_transpose_p0(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            ggml_cuda_op_conv_transpose_1d(ctx,dst);
            break;
        case GGML_OP_COL2IM_1D:
            ggml_cuda_op_col2im_1d(ctx, dst);
            break;
        case GGML_OP_POOL_2D:
            ggml_cuda_op_pool2d(ctx, dst);
            break;
        case GGML_OP_POOL_1D:
            ggml_cuda_op_pool1d(ctx, dst);
            break;
        case GGML_OP_SUM:
            ggml_cuda_op_sum(ctx, dst);
            break;
        case GGML_OP_CUMSUM:
            ggml_cuda_op_cumsum(ctx, dst);
            break;
        case GGML_OP_SUM_ROWS:
            ggml_cuda_op_sum_rows(ctx, dst);
            break;
        case GGML_OP_MEAN:
            ggml_cuda_op_mean(ctx, dst);
            break;
        case GGML_OP_SSM_CONV:
            ggml_cuda_op_ssm_conv(ctx, dst);
            break;
        case GGML_OP_SSM_SCAN:
            ggml_cuda_op_ssm_scan(ctx, dst);
            break;
        case GGML_OP_TOP_K:
            ggml_cuda_op_top_k(ctx, dst);
            break;
        case GGML_OP_ARGSORT:
            ggml_cuda_op_argsort(ctx, dst);
            break;
        case GGML_OP_FLASH_ATTN_EXT:
            ggml_cuda_flash_attn_ext(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS:
            ggml_cuda_cross_entropy_loss(ctx, dst);
            break;
        case GGML_OP_TRI:
            ggml_cuda_op_tri(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV6:
            ggml_cuda_op_rwkv_wkv6(ctx, dst);
            break;
        case GGML_OP_GATED_LINEAR_ATTN:
            ggml_cuda_op_gated_linear_attn(ctx, dst);
            break;
        case GGML_OP_GATED_DELTA_NET:
            ggml_cuda_op_gated_delta_net(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_COMB:
            ggml_cuda_op_dsv4_hc_comb(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_PRE:
            ggml_cuda_op_dsv4_hc_pre(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_POST:
            ggml_cuda_op_dsv4_hc_post(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_READ:
            ggml_cuda_op_dsv4_hc_read(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV7:
            ggml_cuda_op_rwkv_wkv7(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            ggml_cuda_cross_entropy_loss_back(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_ADAMW:
            ggml_cuda_opt_step_adamw(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_SGD:
            ggml_cuda_opt_step_sgd(ctx, dst);
            break;
        case GGML_OP_SOLVE_TRI:
            ggml_cuda_op_solve_tri(ctx, dst);
            break;
        case GGML_OP_FILL:
            ggml_cuda_op_fill(ctx, dst);
            break;
        case GGML_OP_SLEEP:
            ggml_cuda_op_sleep(ctx, dst);
            break;
        case GGML_OP_LIGHTNING_INDEXER:
            ggml_cuda_lightning_indexer(ctx, dst);
            break;
        case GGML_OP_MOE_ROUTE:
            ggml_cuda_op_moe_route(ctx, dst);
            break;
        case GGML_OP_LIM_MASK:
            ggml_cuda_op_lim_mask(ctx, dst);
            break;
        case GGML_OP_TOP_K_MASK:
            // GGML_CUDA_QSA_SPARSE_IDS: the consumer builds its sparse list from this selection's ids,
            // so the rows are dead bytes. The debug mode compares against the scan and needs them.
            if ((dst->flags & GGML_TENSOR_FLAG_IDS_ONLY) && ggml_cuda_qsa_sparse_ids_flag() &&
                    !ggml_cuda_qsa_sparse_ids_debug_flag()) {
                break;
            }
            ggml_cuda_op_top_k_mask(ctx, dst);
            break;
        case GGML_OP_CUSTOM:
            if (!ggml_cuda_op_internal(ctx, dst)) {
                return false;
            }
            break;
        default:
            return false;
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: %s failed\n", __func__, ggml_op_desc(dst));
        CUDA_CHECK(err);
    }

    return true;
}

////////////////////////////////////////////////////////////////////////////////

// backend

static const char * ggml_backend_cuda_get_name(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    return cuda_ctx->name.c_str();
}

static void ggml_backend_cuda_free(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    delete cuda_ctx;
    delete backend;
}

// GGML_HIP_PINNED_HOST_INPUT=1: host inputs go to the device from a pinned ring slot
static bool ggml_cuda_pinned_host_input() {
    static const bool on = getenv("GGML_HIP_PINNED_HOST_INPUT") != nullptr && atoi(getenv("GGML_HIP_PINNED_HOST_INPUT")) != 0;
    return on;
}

static void ggml_backend_cuda_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(ggml_backend_buft_is_cuda_device(buf->buft, cuda_ctx->device) && "unsupported buffer type");

    if (ggml_cuda_pinned_host_input()) {
        // a cudaMemcpyAsync out of pageable memory is staged by the driver from the host, so it blocks the caller
        // until the stream reaches it; a stream that first waits on the other card makes that a whole card's work
        // the ring's events and its pinned memory belong to this device, not to whichever is current
        ggml_cuda_set_device(cuda_ctx->device);
        constexpr int N = ggml_backend_cuda_context::PIN_IN_SLOTS;
        cudaStream_t stream = cuda_ctx->stream();
        int k = -1;
        for (int t = 0; t < N; ++t) {
            const int i = (cuda_ctx->pin_in_next + t) % N;
            if (cuda_ctx->pin_in_ev[i] == nullptr) {
                k = i;
                break;
            }
            const cudaError_t q = hipEventQuery(cuda_ctx->pin_in_ev[i]);
            if (q == cudaSuccess) {
                k = i;
                break;
            }
            (void) cudaGetLastError();
        }
        if (k < 0) {
            k = cuda_ctx->pin_in_next % N;
            CUDA_CHECK(cudaEventSynchronize(cuda_ctx->pin_in_ev[k]));
        }
        cuda_ctx->pin_in_next = k + 1;
        if (cuda_ctx->pin_in_cap[k] < size) {
            if (cuda_ctx->pin_in_buf[k] != nullptr) {
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaFreeHost(cuda_ctx->pin_in_buf[k]));
                cuda_ctx->pin_in_buf[k] = nullptr;
                cuda_ctx->pin_in_cap[k] = 0;
            }
            CUDA_CHECK(cudaHostAlloc(&cuda_ctx->pin_in_buf[k], size, 0));
            cuda_ctx->pin_in_cap[k] = size;
        }
        if (cuda_ctx->pin_in_ev[k] == nullptr) {
            CUDA_CHECK(cudaEventCreateWithFlags(&cuda_ctx->pin_in_ev[k], cudaEventDisableTiming));
        }
        memcpy(cuda_ctx->pin_in_buf[k], data, size);
        CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, cuda_ctx->pin_in_buf[k], size, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaEventRecord(cuda_ctx->pin_in_ev[k], stream));
        return;
    }

    CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cuda_ctx->stream()));
}

static void ggml_backend_cuda_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(ggml_backend_buft_is_cuda_device(buf->buft, cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

static void ggml_backend_cuda_set_tensor_2d_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(ggml_backend_buft_is_cuda_device(buf->buft, cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpy2DAsync(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cuda_ctx->stream()));
}

static void ggml_backend_cuda_get_tensor_2d_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(ggml_backend_buft_is_cuda_device(buf->buft, cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

static bool ggml_backend_cuda_cpy_tensor_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    ggml_backend_buffer_t buf_src = src->view_src ? src->view_src->buffer : src->buffer;
    ggml_backend_buffer_t buf_dst = dst->view_src ? dst->view_src->buffer : dst->buffer;

    if (!ggml_backend_is_cuda(backend_src) || !ggml_backend_is_cuda(backend_dst)) {
        return false;
    }

    if (!ggml_backend_buffer_is_cuda(buf_src) || !ggml_backend_buffer_is_cuda(buf_dst)) {
        return false;
    }

    // device -> device copy
    ggml_backend_cuda_context * cuda_ctx_src = (ggml_backend_cuda_context *) backend_src->context;
    ggml_backend_cuda_context * cuda_ctx_dst = (ggml_backend_cuda_context *) backend_dst->context;

    ggml_backend_cuda_buffer_context * buf_ctx_src = (ggml_backend_cuda_buffer_context *) buf_src->context;
    ggml_backend_cuda_buffer_context * buf_ctx_dst = (ggml_backend_cuda_buffer_context *) buf_dst->context;

    if (cuda_ctx_src->device != buf_ctx_src->device || cuda_ctx_dst->device != buf_ctx_dst->device) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: backend and buffer devices do not match\n", __func__);
#endif // NDEBUG
        return false;
    }

    if (backend_src != backend_dst) {
        // GGML_HIP_STAGED_COPY=1: when the two devices cannot reach each other's memory, a peer copy blocks the
        // host until the source's kernels finish (on lab1x3 that is card 0's whole half of the verify). Stage through
        // a pinned host buffer with events instead, so the host returns at once and can enqueue the rest.
        static const bool staged_copy = getenv("GGML_HIP_STAGED_COPY") != nullptr && atoi(getenv("GGML_HIP_STAGED_COPY")) != 0;
        if (staged_copy) {
            const int src_phys = ggml_cuda_get_physical_device(cuda_ctx_src->device);
            const int dst_phys = ggml_cuda_get_physical_device(cuda_ctx_dst->device);
            int can_peer = 0;
            if (src_phys != dst_phys) {
                ggml_cuda_set_device(src_phys);
                (void) cudaDeviceCanAccessPeer(&can_peer, src_phys, dst_phys);
                (void) cudaGetLastError();
            }
            if (src_phys != dst_phys && !can_peer) {
                ggml_backend_cuda_context * sc = cuda_ctx_src;
                const int    k      = sc->stage_next & 1;
                const size_t nbytes = ggml_nbytes(dst);
                sc->stage_next++;
                if (sc->stage_cap[k] < nbytes) {
                    if (sc->stage_buf[k] != nullptr) {
                        CUDA_CHECK(cudaDeviceSynchronize());
                        CUDA_CHECK(cudaFreeHost(sc->stage_buf[k]));
                        sc->stage_buf[k] = nullptr;
                        sc->stage_cap[k] = 0;
                    }
                    CUDA_CHECK(cudaHostAlloc(&sc->stage_buf[k], nbytes, 0));
                    sc->stage_cap[k] = nbytes;
                }
                if (cuda_ctx_dst->stage_ev[k] == nullptr) {
                    ggml_cuda_set_device(cuda_ctx_dst->device);
                    CUDA_CHECK(cudaEventCreateWithFlags(&cuda_ctx_dst->stage_ev[k], cudaEventDisableTiming));
                    ggml_cuda_set_device(cuda_ctx_src->device);
                }
                if (!cuda_ctx_dst->copy_event) {
                    ggml_cuda_set_device(cuda_ctx_dst->device);
                    CUDA_CHECK(cudaEventCreateWithFlags(&cuda_ctx_dst->copy_event, cudaEventDisableTiming));
                }
                if (!cuda_ctx_src->copy_event) {
                    ggml_cuda_set_device(cuda_ctx_src->device);
                    CUDA_CHECK(cudaEventCreateWithFlags(&cuda_ctx_src->copy_event, cudaEventDisableTiming));
                }
                // each event and stream belongs to its own device: set it before touching either
                ggml_cuda_set_device(cuda_ctx_dst->device);
                CUDA_CHECK(cudaEventRecord(cuda_ctx_dst->copy_event, cuda_ctx_dst->stream()));
                ggml_cuda_set_device(cuda_ctx_src->device);
                CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx_src->stream(), cuda_ctx_dst->copy_event, 0));
                // the slot's previous H2D must be done before this D2H overwrites it
                CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx_src->stream(), cuda_ctx_dst->stage_ev[k], 0));
                CUDA_CHECK(cudaMemcpyAsync(sc->stage_buf[k], src->data, nbytes, cudaMemcpyDeviceToHost, cuda_ctx_src->stream()));
                CUDA_CHECK(cudaEventRecord(cuda_ctx_src->copy_event, cuda_ctx_src->stream()));
                ggml_cuda_set_device(cuda_ctx_dst->device);
                CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx_dst->stream(), cuda_ctx_src->copy_event, 0));
                CUDA_CHECK(cudaMemcpyAsync(dst->data, sc->stage_buf[k], nbytes, cudaMemcpyHostToDevice, cuda_ctx_dst->stream()));
                CUDA_CHECK(cudaEventRecord(cuda_ctx_dst->stage_ev[k], cuda_ctx_dst->stream()));
                return true;
            }
        }

        // the copy runs on the src stream, so it must wait for the work queued on the dst stream that still reads dst
        if (!cuda_ctx_dst->copy_event) {
            ggml_cuda_set_device(cuda_ctx_dst->device);
            CUDA_CHECK(cudaEventCreateWithFlags(&cuda_ctx_dst->copy_event, cudaEventDisableTiming));
        }
        CUDA_CHECK(cudaEventRecord(cuda_ctx_dst->copy_event, cuda_ctx_dst->stream()));
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx_src->stream(), cuda_ctx_dst->copy_event, 0));

        // copy on src stream
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(cuda_ctx_src->device);
        const int dst_physical = ggml_cuda_get_physical_device(cuda_ctx_dst->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, src->data, src_physical, ggml_nbytes(dst), cuda_ctx_src->stream()));
#endif // GGML_CUDA_NO_PEER_COPY
        }

        // record event on src stream after the copy
        if (!cuda_ctx_src->copy_event) {
            ggml_cuda_set_device(cuda_ctx_src->device);
            CUDA_CHECK(cudaEventCreateWithFlags(&cuda_ctx_src->copy_event, cudaEventDisableTiming));
        }

        CUDA_CHECK(cudaEventRecord(cuda_ctx_src->copy_event, cuda_ctx_src->stream()));

        // wait on dst stream for the copy to complete
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx_dst->stream(), cuda_ctx_src->copy_event, 0));
    } else {
        // src and dst are on the same backend
        CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
    }
    return true;
}

static void ggml_backend_cuda_synchronize(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    ggml_cuda_internal_async_serve(*cuda_ctx);

    CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));

    GGML_UNUSED(backend);
}

#ifdef USE_CUDA_GRAPH
static bool ggml_cuda_graph_debug_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_GRAPH_DEBUG");
    return enabled;
}

#ifdef USE_CUDA_GRAPH
// the captured graphs of every context of the device are dropped
//
// A captured graph bakes the device addresses of its tensors, so memory returned to the driver may be behind a
// graph that is replayed or updated long after. Dropping the graphs makes each one capture again at its next
// compute; the legacy pool clears its own context for the same reason. A capture holds its graph by pointer until
// it ends: a capture on another thread is waited for, the thread that captures only marks the maps (see below)
static void ggml_cuda_invalidate_graphs(int device, const char * why) {
    std::unique_lock<std::mutex> lock(ggml_cuda_lock);

    if (ggml_cuda_capture_depth > 0) {
        // the thread that captures holds a graph of the map by pointer until the capture ends
        for (ggml_backend_cuda_context * ctx : ggml_cuda_ctx_live[device]) {
            ctx->cuda_graphs_stale = true;
        }
        return;
    }

    ggml_cuda_lock_cv.wait(lock, []{ return ggml_cuda_lock_counter.load(std::memory_order_relaxed) == 0; });

    size_t n = 0;
    for (ggml_backend_cuda_context * ctx : ggml_cuda_ctx_live[device]) {
        for (const auto & [key, graph] : ctx->cuda_graphs) {
            n += graph->instances.size();
        }
    }
    if (n == 0) {
        return;
    }

    // an executable is destroyed by the runtime once the launch it is running completes: that launch ends here
    ggml_cuda_set_device(device);
    CUDA_CHECK(cudaDeviceSynchronize());

    for (ggml_backend_cuda_context * ctx : ggml_cuda_ctx_live[device]) {
        ctx->cuda_graphs.clear();
        ctx->cuda_graphs_stale = false;
    }

    if (ggml_cuda_graph_debug_enabled()) {
        GGML_LOG_DEBUG(GGML_CUDA_NAME " graphs: %zu captured on device %d dropped: %s\n", n, device, why);
    }
}
#endif // USE_CUDA_GRAPH

// GGML_CUDA_GRAPH_STATS=<n>: how graphs of <= 64 rows ran (no graph, eager after a property change, capture, replay) and
// their host time, per widest matmul row count, printed every n such graphs. Defined here because the graph walks
// below count into it.
struct ggml_cuda_graph_stats {
    int64_t every = [] {
        const char * e = getenv("GGML_CUDA_GRAPH_STATS");
        return e != nullptr ? (int64_t) std::max(1, atoi(e)) : (int64_t) 0;
    }();
    int64_t n = 0;
    int64_t cnt[65][4] = {};
    int64_t us[65][4]  = {};
    int64_t n_incompatible = 0;   // no-graph runs whose graph failed the compatibility check
    // the two per-call node walks: a uid that matches skips both, a new split uid pays them on every call
    int64_t n_uid_fast = 0, n_uid_walk = 0, n_compat_walk = 0;
};

static ggml_cuda_graph_stats & ggml_cuda_graph_stats_get() {
    static ggml_cuda_graph_stats s;
    return s;
}

static bool ggml_cuda_graph_check_compability(ggml_cgraph * cgraph) {
    ggml_cuda_graph_stats_get().n_compat_walk++;

    bool use_cuda_graph = true;
    // Loop over nodes in GGML graph to obtain info needed for CUDA graph

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];

        if (ggml_cuda_is_view_or_noop(node)) {
            continue;
        }

        // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
        if (node->op == GGML_OP_MUL_MAT_ID) {
            const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
            if (ggml_cuda_mul_mat_id_needs_sync(node, cc)) {
                // the mul_mat_id fallback path synchronizes the stream, so we cannot use CUDA graphs
                // ref: https://github.com/ggml-org/llama.cpp/pull/18958
                use_cuda_graph = false;
                if (ggml_cuda_graph_debug_enabled()) {
                    GGML_LOG_DEBUG("%s: disabling CUDA graphs due to unsupported node type\n", __func__);
                }
            }
        }

        if (!use_cuda_graph) {
            break;
        }
    }

    return use_cuda_graph;
}

static ggml_cuda_graph_key ggml_cuda_graph_get_key(ggml_cgraph * cgraph) {
    const ggml_tensor * first = cgraph->nodes[0];
    const ggml_tensor * last  = cgraph->nodes[cgraph->n_nodes - 1];
    // FNV-1a style mix of the three
    uint64_t h = 1469598103934665603ull;
    for (uint64_t v : { (uint64_t) (uintptr_t) first, (uint64_t) (uintptr_t) last, (uint64_t) cgraph->n_nodes }) {
        h = (h ^ v) * 1099511628211ull;
    }
    // GGML_CUDA_GRAPH_KEY_SHAPE=1: a graph rebuilt at another batch size reuses the same node structs, so
    // the shapes tell the batch sizes apart and each keeps its own captured graph (e.g. a varying verify width)
    static const bool key_shape = ggml_cuda_env_flag("GGML_CUDA_GRAPH_KEY_SHAPE");
    if (key_shape) {
        for (const ggml_tensor * t : { first, last }) {
            for (int d = 0; d < GGML_MAX_DIMS; ++d) {
                h = (h ^ (uint64_t) t->ne[d]) * 1099511628211ull;
            }
        }
    }
    // GGML_CUDA_GRAPH_KEY_PROPS=1: every node's data pointer and shape are part of the key, so a graph whose layout
    // alternates between a few placements keeps one captured graph per placement and replays it, instead of
    // resetting its warmup and running eagerly every time the placement changes
    // GGML_CUDA_GRAPH_KEY_SHAPES=1: every node's shape and op are part of the key, not its placement: graphs rebuilt in
    // the same node structs with another output count or gather size get keys of their own, and each structure, whose
    // allocation is deterministic, keeps its captured graph
    static const bool key_shapes = ggml_cuda_env_flag("GGML_CUDA_GRAPH_KEY_SHAPES");
    if (key_shapes) {
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            const ggml_tensor * t = cgraph->nodes[i];
            h = (h ^ (uint64_t) t->op ^ ((uint64_t) t->ne[0] << 8) ^ ((uint64_t) t->ne[1] << 28) ^ ((uint64_t) t->ne[2] << 44)) * 1099511628211ull;
            h = (h ^ (uint64_t) t->ne[3]) * 1099511628211ull;
        }
    }
    static const bool key_props = ggml_cuda_env_flag("GGML_CUDA_GRAPH_KEY_PROPS");
    if (key_props) {
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            const ggml_tensor * t = cgraph->nodes[i];
            h = (h ^ (uint64_t) (uintptr_t) t->data) * 1099511628211ull;
            h = (h ^ (uint64_t) t->ne[0] ^ ((uint64_t) t->ne[1] << 20) ^ ((uint64_t) t->ne[2] << 40)) * 1099511628211ull;
        }
    }
    return h;
}

// GGML_CUDA_GRAPH_STATS: what changed in a graph that had to be re-captured, by op, node name and field
static std::map<std::string, int64_t> & ggml_cuda_graph_change_reasons() {
    static std::map<std::string, int64_t> m;
    return m;
}

static bool ggml_cuda_graph_stats_on() {
    static const bool on = getenv("GGML_CUDA_GRAPH_STATS") != nullptr;
    return on;
}

static bool ggml_cuda_graph_update_required(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph) {
    bool res = false;

    ggml_cuda_graph_key graph_key = ggml_cuda_graph_get_key(cgraph);
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    if (cgraph->uid != 0 &&
        cgraph->uid == graph->uid) {
        ggml_cuda_graph_stats_get().n_uid_fast++;
        if (ggml_cuda_graph_debug_enabled()) {
            GGML_LOG_DEBUG("CUDA Graph id %zu reused\n", cgraph->uid);
        }
        GGML_ASSERT((int)graph->node_props.size() == cgraph->n_nodes);
        return false;
    }

    ggml_cuda_graph_stats_get().n_uid_walk++;
    graph->uid = cgraph->uid;

    // the map's node digests come from buffers made once, one per entry the map may hold, each as large as a graph
    // can be: entries that come and go take them and give them back, nothing is allocated per new graph
    cuda_ctx->cuda_graph_spares->prealloc((size_t) cgraph->size);

    // Check if the graph size has changed
    if ((int)graph->node_props.size() != cgraph->n_nodes) {
        if (ggml_cuda_graph_stats_on()) {
            ggml_cuda_graph_change_reasons()[graph->node_props.empty() ? "new" : "n_nodes"]++;
            // the first new entries of small graphs, one line each, to tell a churning key from a new shape
            static int n_new_logged = 0;
            if (graph->node_props.empty() && n_new_logged < 400) {
                int64_t rows = 0;
                for (int i = 0; i < cgraph->n_nodes; ++i) {
                    const ggml_tensor * n = cgraph->nodes[i];
                    if (n->op == GGML_OP_MUL_MAT && n->src[1] != nullptr) {
                        rows = std::max(rows, n->src[1]->ne[1]);
                    }
                }
                if (rows >= 1 && rows <= 20) {
                    n_new_logged++;
                    size_t n_unc = 0;
                    for (const auto & [k, g] : cuda_ctx->cuda_graphs) {
                        n_unc += g->instances.empty();
                    }
                    const ggml_tensor * a = cgraph->nodes[0];
                    const ggml_tensor * b = cgraph->nodes[cgraph->n_nodes - 1];
                    GGML_LOG_WARN("cuda-graph-new: key %016llx rows %lld nodes %d first %p %s [%lld,%lld] last %p %s [%lld,%lld] map %zu uncaptured %zu\n",
                            (unsigned long long) graph_key, (long long) rows, cgraph->n_nodes, (const void *) a, a->name,
                            (long long) a->ne[0], (long long) a->ne[1], (const void *) b, b->name, (long long) b->ne[0],
                            (long long) b->ne[1], cuda_ctx->cuda_graphs.size(), n_unc);
                }
            }
        }
        res = true;
        cuda_ctx->cuda_graph_spares->resize(graph->node_props, cgraph->n_nodes);
    }

    for (int i = 0; i < cgraph->n_nodes; i++) {
        const ggml_tensor * n = cgraph->nodes[i];

        // the same fields the full copy compared: the tensor, its sources' data/ne/nb, the convert scratch
        uint64_t h0 = 0x9e3779b97f4a7c15ull, h1 = 0xc2b2ae3d27d4eb4full;
        const auto mix = [&](const void * p, size_t len) {
            const uint8_t * b = (const uint8_t *) p;
            for (size_t k = 0; k + 8 <= len; k += 8) {
                uint64_t w;
                memcpy(&w, b + k, 8);
                h0 = (h0 ^ w) * 0x100000001b3ull;
                h1 = (h1 + w) * 0xff51afd7ed558ccdull;
                h1 ^= h1 >> 29;
            }
            for (size_t k = len & ~(size_t) 7; k < len; ++k) {
                h0 = (h0 ^ b[k]) * 0x100000001b3ull;
            }
        };
        mix(n, sizeof(ggml_tensor));
        if (const ggml_tensor * scratch = ggml_cuda_convert_scratch(n)) {
            mix(&scratch->data, sizeof(void *));
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (n->src[j]) {
                mix(&n->src[j]->data, sizeof(void *));
                mix(n->src[j]->ne, sizeof(n->src[j]->ne));
                mix(n->src[j]->nb, sizeof(n->src[j]->nb));
            } else {
                h0 = (h0 ^ (uint64_t) j) * 0x100000001b3ull;
            }
        }

        ggml_cuda_graph::node_properties & o = graph->node_props[i];
        if (o.h0 != h0 || o.h1 != h1) {
            if (ggml_cuda_graph_stats_on() && !res) {
                std::string nm = n->name;
                const size_t dash = nm.rfind('-');
                if (dash != std::string::npos) {
                    nm.resize(dash);
                }
                ggml_cuda_graph_change_reasons()[std::string(ggml_op_name(n->op)) + ":" + nm]++;
            }
            o.h0 = h0;
            o.h1 = h1;
            res = true;
        }
    }

    return res;
}

#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
static std::vector<ggml_cuda_graph_cluster> ggml_cuda_graph_get_clusters(cudaGraph_t cuda_graph, int device) {
    std::vector<ggml_cuda_graph_cluster> clusters;
    // TODO: upper bound once fixed in the CUDA runtime
    if (ggml_cuda_info().runtime_version < 11080 || ggml_cuda_info().devices[device].cc < GGML_CUDA_CC_HOPPER) {
        return clusters;
    }
    size_t n_nodes = 0;
    CUDA_CHECK(cudaGraphGetNodes(cuda_graph, nullptr, &n_nodes));
    std::vector<cudaGraphNode_t> nodes(n_nodes);
    CUDA_CHECK(cudaGraphGetNodes(cuda_graph, nodes.data(), &n_nodes));
    for (size_t i = 0; i < n_nodes; ++i) {
        cudaGraphNodeType type;
        CUDA_CHECK(cudaGraphNodeGetType(nodes[i], &type));
        if (type != cudaGraphNodeTypeKernel) {
            continue;
        }
        cudaLaunchAttributeValue val = {};
        CUDA_CHECK(cudaGraphKernelNodeGetAttribute(nodes[i], cudaLaunchAttributeClusterDimension, &val));
        if (val.clusterDim.x * val.clusterDim.y * val.clusterDim.z > 1) {
            clusters.push_back({ i, val.clusterDim.x, val.clusterDim.y, val.clusterDim.z });
        }
    }
    return clusters;
}
#endif // USE_CUDA_GRAPH_CLUSTER_CHECK

static ggml_cuda_graph_instance ggml_cuda_graph_instantiate(cudaGraph_t cuda_graph) {
    ggml_cuda_graph_instance instance;
    CUDA_CHECK(cudaGraphInstantiate(&instance.handle, cuda_graph, nullptr, nullptr, 0));
    return instance;
}

static void ggml_cuda_graph_destroy(ggml_cuda_graph_instance & instance) {
    if (instance.handle != nullptr) {
        CUDA_CHECK(cudaGraphExecDestroy(instance.handle));
        instance.handle = nullptr;
    }
#ifdef GGML_USE_HIP
    ggml_hip_aql::tape_free(instance.aql);
    instance.aql = nullptr;
#endif
}

static void ggml_cuda_graph_update_executable(ggml_cuda_graph_instance & instance, cudaGraph_t cuda_graph, int device) {
#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
    std::vector<ggml_cuda_graph_cluster> clusters = ggml_cuda_graph_get_clusters(cuda_graph, device);
    if (instance.clusters != clusters) {
        if (ggml_cuda_graph_debug_enabled()) {
            GGML_LOG_DEBUG("%s: cluster dims changed, re-instantiating CUDA graph\n", __func__);
        }
        CUDA_CHECK(cudaGraphExecDestroy(instance));
        CUDA_CHECK(cudaGraphInstantiate(&instance.handle, cuda_graph, nullptr, nullptr, 0));
        instance.clusters = std::move(clusters);
        return;
    }
#else
    GGML_UNUSED(device);
#endif // USE_CUDA_GRAPH_CLUSTER_CHECK

    const auto update = [&](ggml_cuda_graph_instance & inst, cudaGraph_t graph) {
#if CUDART_VERSION >= 12000
        cudaGraphExecUpdateResultInfo result_info;
        cudaError_t stat = cudaGraphExecUpdate(inst.handle, graph, &result_info);
#else
        cudaGraphNode_t errorNode;
        cudaGraphExecUpdateResult result_info;
        cudaError_t stat = cudaGraphExecUpdate(inst.handle, graph, &errorNode, &result_info);
#endif // CUDART_VERSION >= 12000

        if (stat == cudaErrorGraphExecUpdateFailure) {
            if (ggml_cuda_graph_debug_enabled()) {
                GGML_LOG_DEBUG("%s: CUDA graph update failed\n", __func__);
            }

            // The pre-existing graph exec cannot be updated due to violated constraints
            // so instead clear error and re-instantiate
            (void)cudaGetLastError();
            CUDA_CHECK(cudaGraphExecDestroy(inst.handle));
            inst.handle = nullptr;
            CUDA_CHECK(cudaGraphInstantiate(&inst.handle, graph, nullptr, nullptr, 0));
        } else {
            GGML_ASSERT(stat == cudaSuccess);
        }
    };
    const auto make  = [&](cudaGraph_t graph) { return ggml_cuda_graph_instantiate(graph); };
    const auto drop  = [](ggml_cuda_graph_instance & inst) { ggml_cuda_graph_destroy(inst); };

    // HIP's exec update keeps what it replaces until the exec is destroyed (see ggml_graph_exec_traits)
#if defined(GGML_USE_HIP)
    constexpr ggml_graph_exec_traits traits = ggml_graph_exec_hip;
#else
    constexpr ggml_graph_exec_traits traits = ggml_graph_exec_cuda;
#endif
    ggml_graph_exec_recapture(traits, instance, cuda_graph, update, make, drop);
#ifdef GGML_USE_HIP
    // the AQL tape of this graph, rebuilt from the graph just captured (hip-aql.h)
    ggml_hip_aql::tape_free(instance.aql);
    instance.aql = ggml_hip_aql::tape_build(cuda_graph, device);
#endif
}

// number of ggml nodes per CUDA graph chunk, 0 captures the whole ggml graph as one CUDA graph
static int ggml_cuda_graph_chunk_size() {
    static const int chunk_size = [] {
        const char * env = getenv("GGML_CUDA_GRAPH_CHUNK_SIZE");
        return env != nullptr ? atoi(env) : 512;
    }();
    return chunk_size;
}

// end the capture of chunk `idx`, update or create its executable and launch it
static void ggml_cuda_graph_launch_chunk(ggml_backend_cuda_context * cuda_ctx, ggml_cuda_graph * graph, size_t idx) {
    cudaGraph_t cuda_graph = nullptr;
    CUDA_CHECK(cudaStreamEndCapture(cuda_ctx->stream(), &cuda_graph));

    if (idx < graph->instances.size()) {
        ggml_cuda_graph_update_executable(graph->instances[idx], cuda_graph, cuda_ctx->device);
    } else {
        GGML_ASSERT(idx == graph->instances.size());
        graph->instances.emplace_back();
        CUDA_CHECK(cudaGraphInstantiate(&graph->instances[idx].handle, cuda_graph, nullptr, nullptr, 0));
#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
        graph->instances[idx].clusters = ggml_cuda_graph_get_clusters(cuda_graph, cuda_ctx->device);
#endif // USE_CUDA_GRAPH_CLUSTER_CHECK
#ifdef GGML_USE_HIP
        graph->instances[idx].aql = ggml_hip_aql::tape_build(cuda_graph, cuda_ctx->device);
#endif
    }
    CUDA_CHECK(cudaGraphDestroy(cuda_graph));

#ifdef GGML_USE_HIP
    if (!ggml_hip_aql::tape_play(graph->instances[idx].aql, cuda_ctx->stream(), cuda_ctx->device)) {
        CUDA_CHECK(cudaGraphLaunch(graph->instances[idx], cuda_ctx->stream()));
    }
#else
    CUDA_CHECK(cudaGraphLaunch(graph->instances[idx], cuda_ctx->stream()));
#endif

    // the next chunk is instantiated after the host calls of this one: the runtime does not instantiate a graph while a host function waits
    ggml_cuda_internal_async_serve(*cuda_ctx);
}
#endif // USE_CUDA_GRAPH

// a ctx scratch slot grows once per tag to its max; the captured graphs of the device go with the buffer it replaces.
// The one drop mechanism: a capture still open holds its map by pointer (marked stale above) and the graphs go at its
// next compute; the pool's own frees take the targeted path (ggml_cuda_drop_graphs_with_pool_ref)
void ggml_cuda_ctx_invalidate_graphs(ggml_backend_cuda_context & ctx) {
    ggml_cuda_invalidate_graphs(ctx.device, "a ctx scratch was grown");
}

// GGML_HIP_NODE_TIMING=1: per-node GPU timing via events recorded on the compute stream and
// aggregated per op, printed to stderr every 3 s. In-process replacement for external
// profilers on the full model (rocprofv3 around the 114 GB server hung lubuntu1 2026-12-10).
static int ggml_cuda_node_timing_level() {
    static const int level = []() {
        const char * env = getenv("GGML_HIP_NODE_TIMING");
        return env != nullptr ? atoi(env) : 0;
    }();
    return level;
}

static bool ggml_cuda_node_timing_on() {
    return ggml_cuda_node_timing_level() != 0;
}

struct ggml_cuda_node_timing_state {
    std::vector<cudaEvent_t>     ev;       // 2 per node, grown to the largest graph
    std::vector<uint8_t>         computed; // per node in the current graph
    std::vector<cudaEvent_t>     fev;      // 2 per fused region in the current eval
    std::vector<std::pair<size_t, std::string>> pending_fused; // (fev pair idx, tag)
    std::map<std::string, std::pair<double, long>> acc; // tag -> (gpu ms, count)
    double last_print_ms = 0.0;
};

static ggml_cuda_node_timing_state & ggml_cuda_node_timing() {
    static ggml_cuda_node_timing_state s;
    return s;
}

static std::string ggml_cuda_node_timing_tag(const ggml_tensor * node) {
    std::string t = ggml_op_name(node->op);
    if (node->src[0] != nullptr) {
        t += "/";
        t += ggml_type_name(node->src[0]->type);
    }
    if (node->op == GGML_OP_MUL_MAT_ID && node->src[2] != nullptr) {
        t += "/t" + std::to_string(node->src[2]->ne[1]); // routed token rows (verify 5, draft 1)
    } else if (node->op == GGML_OP_FLASH_ATTN_EXT && ggml_cuda_node_timing_level() >= 2 && node->src[1] != nullptr) {
        // KV cells rounded up to a power of two, so the cost per context depth is one row
        int64_t kv = 1;
        while (kv < node->src[1]->ne[1]) {
            kv *= 2;
        }
        t += "/q" + std::to_string(node->src[0]->ne[1]) + "/kv" + std::to_string(kv);
    } else if (node->op == GGML_OP_MUL_MAT && node->src[1] != nullptr) {
        t += "/r" + std::to_string(node->src[1]->ne[1]);
        // level 2 splits the dense matmuls by weight shape, which is what a kernel route keys on
        if (ggml_cuda_node_timing_level() >= 2) {
            t += "/n" + std::to_string(node->src[0]->ne[1]) + "k" + std::to_string(node->src[0]->ne[0]);
        }
    }
    return t;
}

// level 3 tags carry the node name without its layer suffix, so one tensor of the layer is one row
static std::string ggml_cuda_node_timing_name(const ggml_tensor * node) {
    std::string n = node->name;
    const size_t dash = n.rfind('-');
    if (dash != std::string::npos && dash + 1 < n.size() &&
            n.find_first_not_of("0123456789", dash + 1) == std::string::npos) {
        n.resize(dash);
    }
    return n;
}

static std::string ggml_cuda_node_timing_tag3(const ggml_cgraph * cgraph, int i, int n_fused) {
    std::string t;
    for (int j = i; j <= i + n_fused; ++j) {
        if (j > i) {
            t += "+";
        }
        t += ggml_op_name(cgraph->nodes[j]->op);
        if (cgraph->nodes[j]->op == GGML_OP_UNARY) {
            t += std::string(":") + ggml_unary_op_name(ggml_get_unary_op(cgraph->nodes[j]));
        }
    }
    const ggml_tensor * last = cgraph->nodes[i + n_fused];
    t += " " + ggml_cuda_node_timing_name(cgraph->nodes[i]);
    if (n_fused > 0) {
        t += ".." + ggml_cuda_node_timing_name(last);
    }
    t += " [" + std::to_string(last->ne[0]) + "," + std::to_string(last->ne[1]) + "," + std::to_string(last->ne[2]) + "]";
    return t;
}

// GGML_HIP_NODE_TIMING_MIN_ROWS: account only graphs with a matmul of at least this many rows
static bool ggml_cuda_node_timing_graph_wanted(const ggml_cgraph * cgraph) {
    static const int min_rows = [] {
        const char * e = getenv("GGML_HIP_NODE_TIMING_MIN_ROWS");
        return e != nullptr ? atoi(e) : 0;
    }();
    // GGML_HIP_NODE_TIMING_ROWS=<lo>-<hi>: only graphs whose widest matmul has lo..hi rows (a verify width)
    static const std::pair<int, int> rows_range = [] {
        const char * e = getenv("GGML_HIP_NODE_TIMING_ROWS");
        int lo = 0, hi = 0;
        if (e == nullptr || sscanf(e, "%d-%d", &lo, &hi) != 2) {
            return std::make_pair(0, 0);
        }
        return std::make_pair(lo, hi);
    }();
    if (rows_range.second > 0) {
        int64_t widest = 0;
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            const ggml_tensor * n = cgraph->nodes[i];
            if (n->op == GGML_OP_MUL_MAT && n->src[1] != nullptr) {
                widest = std::max(widest, n->src[1]->ne[1]);
            }
        }
        if (widest < rows_range.first || widest > rows_range.second) {
            return false;
        }
    }
    if (min_rows <= 0) {
        return true;
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * n = cgraph->nodes[i];
        if (n->op == GGML_OP_MUL_MAT && n->src[1] != nullptr && n->src[1]->ne[1] >= min_rows) {
            return true;
        }
    }
    return false;
}

static void ggml_cuda_node_timing_print(const char * why) {
    auto & s = ggml_cuda_node_timing();
    std::vector<std::pair<std::string, std::pair<double, long>>> v(s.acc.begin(), s.acc.end());
    std::sort(v.begin(), v.end(), [](const auto & a, const auto & b) { return a.second.first > b.second.first; });
    fprintf(stderr, "[node-timing %s] top ops by GPU ms\n", why);
    const size_t n_print = ggml_cuda_node_timing_level() >= 3 ? 400 : ggml_cuda_node_timing_level() >= 2 ? 160 : 64;
    for (size_t i = 0; i < v.size() && i < n_print; ++i) {
        fprintf(stderr, "  %-44s %10.1f ms %8ld x  %7.4f ms/ea\n", v[i].first.c_str(),
                v[i].second.first, v[i].second.second, v[i].second.first / (double) std::max(1L, v[i].second.second));
    }
}

// GGML_HIP_DUMP_GRAPH=<rows>: print the nodes (op, name, sources) of the first two graphs whose widest matmul has
// that many rows, as the backend sees them after graph_optimize; for writing fusion matchers
static void ggml_cuda_dump_graph_once(const ggml_cgraph * cgraph) {
    static const int want = [] {
        const char * e = getenv("GGML_HIP_DUMP_GRAPH");
        return e != nullptr ? atoi(e) : 0;
    }();
    static int dumped = 0;
    if (want <= 0 || dumped >= 2) {
        return;
    }
    int64_t widest = 0;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * n = cgraph->nodes[i];
        if (n->op == GGML_OP_MUL_MAT && n->src[1] != nullptr) {
            widest = std::max(widest, n->src[1]->ne[1]);
        }
    }
    if (widest != want) {
        return;
    }
    ++dumped;
    fprintf(stderr, "[dump-graph] %d nodes\n", cgraph->n_nodes);
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * n = cgraph->nodes[i];
        fprintf(stderr, "[dump-graph] %5d %-14s %-36s [%lld,%lld,%lld] <-", i, ggml_op_desc(n), n->name,
                (long long) n->ne[0], (long long) n->ne[1], (long long) n->ne[2]);
        for (int k = 0; k < GGML_MAX_SRC && n->src[k] != nullptr; ++k) {
            fprintf(stderr, " %s", n->src[k]->name);
        }
        fprintf(stderr, "\n");
    }
}

static void ggml_cuda_graph_evaluate_and_capture(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const bool use_cuda_graph, const bool cuda_graph_update_required, ggml_cuda_graph_key graph_key) {
    ggml_cuda_dump_graph_once(cgraph);
    // [hc-res] a BF16 residual lives within one graph
    ggml_cuda_hc_res16_reset(*cuda_ctx);
    bool graph_evaluated_or_captured = false;

    // flag used to determine whether it is an integrated_gpu
    const bool integrated            = ggml_cuda_info().devices[cuda_ctx->device].integrated;

    ggml_cuda_stream_context & stream_ctx = cuda_ctx->stream_context();
    bool                         is_concurrent_event_active = false;
    ggml_cuda_concurrent_event * concurrent_event           = nullptr;
    bool                         should_launch_concurrent_events = false;

#ifdef USE_CUDA_GRAPH
    ggml_cuda_graph * graph      = use_cuda_graph ? cuda_ctx->cuda_graph(graph_key) : nullptr;
    const int         chunk_size = ggml_cuda_graph_chunk_size();
    int               chunk_end  = chunk_size;
    size_t            n_chunks   = 0;
#endif // USE_CUDA_GRAPH

    const auto try_launch_concurrent_event = [&](const ggml_tensor * node) {
        if (stream_ctx.concurrent_events.find(node) != stream_ctx.concurrent_events.end()) {
            concurrent_event = &stream_ctx.concurrent_events[node];

            is_concurrent_event_active = true;

            GGML_LOG_DEBUG("Launching %d streams at %s\n", concurrent_event->n_streams, node->name);

            cudaStream_t main_stream = cuda_ctx->stream();  // this should be stream 0
            GGML_ASSERT(cuda_ctx->curr_stream_no == 0);
            CUDA_CHECK(cudaEventRecord(concurrent_event->fork_event, main_stream));

            for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                cudaStream_t stream = cuda_ctx->stream(cuda_ctx->device, i);
                CUDA_CHECK(cudaStreamWaitEvent(stream, concurrent_event->fork_event));
            }
        }
    };

    while (!graph_evaluated_or_captured) {
        // Only perform the graph execution if CUDA graphs are not enabled, or we are capturing the graph.
        // With the use of CUDA graphs, the execution will be performed by the graph launch.
        if (!use_cuda_graph || cuda_graph_update_required) {
            [[maybe_unused]] int prev_i = 0;

            if (stream_ctx.concurrent_events.size() > 0) {
                should_launch_concurrent_events = true;
                for (const auto & [tensor, event] : stream_ctx.concurrent_events) {
                    should_launch_concurrent_events = should_launch_concurrent_events && event.is_valid();
                }
            }

            if (should_launch_concurrent_events) {
                // Restore original node order within each concurrent region to enable fusion within streams

                std::unordered_map<const ggml_tensor *, int> node_to_idx;
                node_to_idx.reserve(cgraph->n_nodes);
                for (int i = 0; i < cgraph->n_nodes; ++i) {
                    node_to_idx[cgraph->nodes[i]] = i;
                }

                for (auto & [fork_node, event] : stream_ctx.concurrent_events) {
                    // Find positions of all nodes from this event in the current graph
                    std::vector<int> positions;
                    positions.reserve(event.original_order.size());

                    bool all_found = true;
                    for (const ggml_tensor * orig_node : event.original_order) {
                        auto it = node_to_idx.find(orig_node);
                        if (it != node_to_idx.end()) {
                            positions.push_back(it->second);
                        } else {
                            all_found = false;
                            break;
                        }
                    }

                    if (!all_found || positions.size() != event.original_order.size()) {
                        continue;
                    }

                    // Sort positions to get contiguous range
                    std::vector<int> sorted_positions = positions;
                    std::sort(sorted_positions.begin(), sorted_positions.end());

                    bool is_contiguous = true;
                    for (size_t i = 1; i < sorted_positions.size(); ++i) {
                        if (sorted_positions[i] != sorted_positions[i-1] + 1) {
                            is_contiguous = false;
                            break;
                        }
                    }

                    if (!is_contiguous) {
                        continue;
                    }

                    // Restore original order at the sorted positions
                    int start_pos = sorted_positions[0];
                    for (size_t i = 0; i < event.original_order.size(); ++i) {
                        cgraph->nodes[start_pos + i] = const_cast<ggml_tensor *>(event.original_order[i]);
                    }
                }
            } else {
                stream_ctx.concurrent_events.clear();
            }

            ggml_cuda_lookahead_begin(*cuda_ctx, cgraph, 0);
            ggml_cuda_l2warm_begin(*cuda_ctx, cgraph, 0);

            for (int i = 0; i < cgraph->n_nodes; i++) {
                ggml_tensor * node = cgraph->nodes[i];
                cuda_ctx->op_node = node;
#ifdef USE_CUDA_GRAPH
                // fused nodes are skipped together, so a cut never splits a fusion
                // a concurrent region must join before its capture can end
                if (use_cuda_graph && chunk_size > 0 && i >= chunk_end && !is_concurrent_event_active && !ggml_cuda_internal_async_open(*cuda_ctx)) {
                    ggml_cuda_lookahead_end(*cuda_ctx);
                    ggml_cuda_l2warm_end(*cuda_ctx);
                    ggml_cuda_graph_launch_chunk(cuda_ctx, graph, n_chunks++);
                    CUDA_CHECK(cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed));
                    ggml_cuda_lookahead_begin(*cuda_ctx, cgraph, i);
                    ggml_cuda_l2warm_begin(*cuda_ctx, cgraph, i);
                    chunk_end = i + chunk_size;
                }
#endif // USE_CUDA_GRAPH
                if (is_concurrent_event_active) {
                    GGML_ASSERT(concurrent_event);

                    if (node == concurrent_event->join_node) {
                        cuda_ctx->curr_stream_no = 0;
                        for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                            // Wait on join events of forked streams in the main stream
                            CUDA_CHECK(cudaEventRecord(concurrent_event->join_events[i - 1],
                                                       cuda_ctx->stream(cuda_ctx->device, i)));
                            CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), concurrent_event->join_events[i - 1]));
                        }

                        is_concurrent_event_active = false;
                        concurrent_event           = nullptr;
                    } else {
                        GGML_ASSERT (concurrent_event->stream_mapping.find(node) != concurrent_event->stream_mapping.end());
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                } else if (i - prev_i > 1) {
                    //the previous node was fused
                    const ggml_tensor * prev_node = cgraph->nodes[i - 1];
                    try_launch_concurrent_event(prev_node);

                    if (is_concurrent_event_active) {
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                }

                prev_i = i;

                if (ggml_cuda_is_view_or_noop(node)) {
                    continue;
                }

                if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                    continue;
                }

                ggml_cuda_internal_async_join(*cuda_ctx, node);
                ggml_cuda_lookahead_node(*cuda_ctx, cgraph, i);
                ggml_cuda_l2warm_node(*cuda_ctx, cgraph, i);

                // a fusion must not run past the end of a stream segment
                ggml_cgraph * fuse_graph = cgraph;
                ggml_cgraph   fuse_view;
                if (!stream_ctx.fusion_barriers.empty()) {
                    for (int k = i; k < std::min(cgraph->n_nodes, i + 64); ++k) {
                        if (stream_ctx.fusion_barriers.count(cgraph->nodes[k]) != 0) {
                            fuse_view  = ggml_graph_view(cgraph, 0, k + 1);
                            fuse_graph = &fuse_view;
                            break;
                        }
                    }
                }

                int nodes_to_skip;
                const bool fuse_timing = ggml_cuda_node_timing_on() && !use_cuda_graph;
                auto & s0 = ggml_cuda_node_timing();
                size_t fused_pair = (size_t) -1;
                if (fuse_timing) {
                    fused_pair = s0.pending_fused.size();
                    if (s0.fev.size() < 2 * fused_pair + 2) {
                        s0.fev.resize(2 * fused_pair + 2, nullptr);
                    }
                    if (s0.fev[2 * fused_pair] == nullptr) {
                        CUDA_CHECK(cudaEventCreateWithFlags(&s0.fev[2 * fused_pair], 0));
                    }
                    if (s0.fev[2 * fused_pair + 1] == nullptr) {
                        CUDA_CHECK(cudaEventCreateWithFlags(&s0.fev[2 * fused_pair + 1], 0));
                    }
                    CUDA_CHECK(cudaEventRecord(s0.fev[2 * fused_pair], cuda_ctx->stream()));
                    nodes_to_skip = ggml_cuda_fusion_disabled() ? 0 : ggml_cuda_try_fuse(cuda_ctx, fuse_graph, i);
                    CUDA_CHECK(cudaEventRecord(s0.fev[2 * fused_pair + 1], cuda_ctx->stream()));
                    if (nodes_to_skip != 0) {
                        std::string ft = ggml_cuda_node_timing_level() >= 3 ? "FUSED " + ggml_cuda_node_timing_tag3(cgraph, i, nodes_to_skip)
                                                                         : "FUSED/" + ggml_cuda_node_timing_tag(node);
                        s0.pending_fused.emplace_back(fused_pair, std::move(ft));
                    }
                } else {
                    nodes_to_skip = ggml_cuda_fusion_disabled() ? 0 : ggml_cuda_try_fuse(cuda_ctx, fuse_graph, i);
                }

                // only the first node of a fused group can join
                for (int j = i + 1; j <= i + nodes_to_skip; ++j) {
                    GGML_ASSERT(!ggml_cuda_internal_async_reads(*cuda_ctx, cgraph->nodes[j]));
                }

                if (nodes_to_skip != 0) {
                    if (!use_cuda_graph) {
                        ggml_cuda_det_hash_node(*cuda_ctx, cgraph->nodes[i + nodes_to_skip], i + nodes_to_skip);
                        ggml_cuda_det_hash_group_srcs(*cuda_ctx, cgraph, i, nodes_to_skip);
                    }
                    ggml_cuda_fusion_overlap_audit(cgraph, i, nodes_to_skip);
#ifdef GGML_CUDA_DEBUG
                    const int last_fused = i + nodes_to_skip;
                    GGML_LOG_INFO("nodes_fused: %d, first: %s (%s), last: %s (%s)\n",
                            nodes_to_skip + 1, ggml_op_name(node->op), node->name,
                            ggml_op_name(cgraph->nodes[last_fused]->op), cgraph->nodes[last_fused]->name);
#endif
                    i += nodes_to_skip;
                    continue;
                }
#ifndef NDEBUG
                // On integrated GPUs (APUs, e.g. RDNA3.5) the scheduler may place a
                // node's output on the host-visible buffer, which the compute path
                // handles. Allow that here, mirroring the src-tensor check below.
                assert(ggml_backend_buft_is_cuda_device(node->buffer->buft, cuda_ctx->device) ||
                       (integrated && ggml_backend_buft_is_cuda_host(node->buffer->buft)));
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    if (node->src[j] != nullptr) {
                        assert(node->src[j]->buffer);
                        assert(ggml_backend_buft_is_cuda_device(node->src[j]->buffer->buft, cuda_ctx->device) ||
                               (integrated && ggml_backend_buft_is_cuda_host(node->src[j]->buffer->buft)));
                    }
                }
#else
                GGML_UNUSED(integrated);
#endif  // NDEBUG

                const bool node_timing = ggml_cuda_node_timing_on() && !use_cuda_graph;
                auto & s = ggml_cuda_node_timing();
                if (node_timing) {
                    const size_t pair = 2 * (size_t) i;
                    if (s.ev.size() < pair + 2) {
                        s.ev.resize(pair + 2, nullptr);
                    }
                    // Create lazily: graphs of different shapes fuse different node ranges, so
                    // a grown pool can hold never-created (null) slots that a later graph hits.
                    if (s.ev[pair] == nullptr) {
                        CUDA_CHECK(cudaEventCreateWithFlags(&s.ev[pair], 0));
                    }
                    if (s.ev[pair + 1] == nullptr) {
                        CUDA_CHECK(cudaEventCreateWithFlags(&s.ev[pair + 1], 0));
                    }
                    s.computed.resize(cgraph->n_nodes);
                    CUDA_CHECK(cudaEventRecord(s.ev[pair], cuda_ctx->stream()));
                    s.computed[i] = 1;
                }
                bool ok = ggml_cuda_compute_forward(*cuda_ctx, node);
                if (!use_cuda_graph) {
                    ggml_cuda_det_hash_node(*cuda_ctx, node, i);
                }
                if (node_timing) {
                    CUDA_CHECK(cudaEventRecord(s.ev[2 * (size_t) i + 1], cuda_ctx->stream()));
                }
                if (!ok) {
                    GGML_LOG_ERROR("%s: op not supported %s (%s)\n", __func__, node->name, ggml_op_name(node->op));
                }
                GGML_ASSERT(ok);

                if (!is_concurrent_event_active) {
                    try_launch_concurrent_event(node);
               }
            }

            ggml_cuda_internal_async_join(*cuda_ctx, nullptr);
            ggml_cuda_lookahead_end(*cuda_ctx);
            ggml_cuda_l2warm_end(*cuda_ctx);
        }

        if (!use_cuda_graph) {
            ggml_cuda_moe_gufo_h16_graph_end(*cuda_ctx);
            ggml_cuda_det_hash_flush(*cuda_ctx);
        }

        if (ggml_cuda_node_timing_on() && !use_cuda_graph) {
            auto & s = ggml_cuda_node_timing();
            CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
            const bool wanted = ggml_cuda_node_timing_graph_wanted(cgraph);
            for (auto & pf : s.pending_fused) {
                if (!wanted) {
                    break;
                }
                float ms = 0.0f;
#if defined(__HIP_PLATFORM_AMD__)
                const bool ok_ms = hipEventElapsedTime(&ms, s.fev[2 * pf.first], s.fev[2 * pf.first + 1]) == cudaSuccess;
#else
                const bool ok_ms = cudaEventElapsedTime(&ms, s.fev[2 * pf.first], s.fev[2 * pf.first + 1]) == cudaSuccess;
#endif
                if (ok_ms) {
                    auto & a = s.acc[pf.second];
                    a.first += ms;
                    a.second += 1;
                }
            }
            s.pending_fused.clear();
            for (int i = 0; i < cgraph->n_nodes; ++i) {
                if (i >= (int) s.computed.size() || !s.computed[i]) {
                    continue;
                }
                if (s.ev[2 * (size_t) i] == nullptr || s.ev[2 * (size_t) i + 1] == nullptr) {
                    s.computed[i] = 0;
                    continue;
                }
                float ms = 0.0f;
#if defined(__HIP_PLATFORM_AMD__)
                hipError_t err = hipEventElapsedTime(&ms, s.ev[2 * (size_t) i], s.ev[2 * (size_t) i + 1]);
#else
                cudaError_t err = cudaEventElapsedTime(&ms, s.ev[2 * (size_t) i], s.ev[2 * (size_t) i + 1]);
#endif
                if (err != cudaSuccess) {
                    fprintf(stderr, "[node-timing] elapsed FAILED tag=%s err=%d (%s)\n", ggml_cuda_node_timing_tag(cgraph->nodes[i]).c_str(),
                            (int) err,
#if defined(__HIP_PLATFORM_AMD__)
                            hipGetErrorString(err));
#else
                            cudaGetErrorString(err));
#endif
                    s.computed[i] = 0;
                    continue;
                }
                if (!wanted) {
                    s.computed[i] = 0;
                    continue;
                }
                auto & a = s.acc[ggml_cuda_node_timing_level() >= 3 && cgraph->nodes[i]->op != GGML_OP_MUL_MAT &&
                                         cgraph->nodes[i]->op != GGML_OP_MUL_MAT_ID
                                     ? ggml_cuda_node_timing_tag3(cgraph, i, 0)
                                     : ggml_cuda_node_timing_tag(cgraph->nodes[i])];
                a.first += ms;
                a.second += 1;
                s.computed[i] = 0;
            }
            const double now = ggml_time_ms();
            if (now - s.last_print_ms > 3000.0) {
                s.last_print_ms = now;
                ggml_cuda_node_timing_print("periodic");
            }
        }

#ifdef USE_CUDA_GRAPH
        if (use_cuda_graph && cuda_graph_update_required) { // End CUDA graph capture
            ggml_cuda_graph_launch_chunk(cuda_ctx, graph, n_chunks++);

            // drop the chunks left over from a longer graph
            for (size_t i = n_chunks; i < graph->instances.size(); ++i) {
                ggml_cuda_graph_destroy(graph->instances[i]);
            }
            graph->instances.resize(n_chunks);
            graph_evaluated_or_captured = true; // CUDA graph has been captured

            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            if (ggml_cuda_lock_counter.fetch_sub(1, std::memory_order_relaxed) == 1) {
                ggml_cuda_lock_cv.notify_all();
            }
#ifdef USE_CUDA_GRAPH
            ggml_cuda_capture_depth--;
#endif
        } else {
            graph_evaluated_or_captured = true; // ggml graph has been directly evaluated
        }
    }

    if (use_cuda_graph && !cuda_graph_update_required) {
        // the chunks were launched during capture, otherwise launch them here
        for (ggml_cuda_graph_instance & instance : graph->instances) {
#ifdef GGML_USE_HIP
            if (ggml_hip_aql::tape_play(instance.aql, cuda_ctx->stream(), cuda_ctx->device)) {
                continue;
            }
#endif
            CUDA_CHECK(cudaGraphLaunch(instance.handle, cuda_ctx->stream()));
        }
#else
        GGML_UNUSED(graph_key);
        graph_evaluated_or_captured = true;
#endif  // USE_CUDA_GRAPH
    }
}

#ifdef USE_CUDA_GRAPH
static bool ggml_cuda_graph_set_enabled(ggml_backend_cuda_context * cuda_ctx, ggml_cuda_graph_key graph_key) {
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    if (graph->instances.empty()) {
        if (ggml_cuda_info().devices[cuda_ctx->device].cc < GGML_CUDA_CC_VOLTA) {
            if (!graph->disable_due_to_gpu_arch && ggml_cuda_graph_debug_enabled()) {
                GGML_LOG_DEBUG("%s: disabling CUDA graphs due to GPU architecture\n", __func__);
            }
            graph->disable_due_to_gpu_arch = true;
        }
    }

    return graph->is_enabled();
}

// ggml_cuda_graph_set_enabled without creating an entry: graph_optimize sees the split before it is reordered, under
// a key compute may never use
static bool ggml_cuda_graph_enabled_peek(ggml_backend_cuda_context * cuda_ctx, ggml_cuda_graph_key graph_key) {
    if (cuda_ctx->cuda_graphs.find(graph_key) != cuda_ctx->cuda_graphs.end()) {
        return ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);
    }
    ggml_cuda_graph fresh;
    fresh.disable_due_to_gpu_arch = ggml_cuda_info().devices[cuda_ctx->device].cc < GGML_CUDA_CC_VOLTA;
    return fresh.is_enabled();
}
#endif // USE_CUDA_GRAPH

// the stats block (GGML_CUDA_GRAPH_STATS) is defined above, before the graph walks that count into it

static int ggml_cuda_graph_stats_rows(const ggml_cgraph * cgraph) {
    int64_t widest = 0;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * n = cgraph->nodes[i];
        if (n->op == GGML_OP_MUL_MAT && n->src[1] != nullptr) {
            widest = std::max(widest, n->src[1]->ne[1]);
        }
    }
    return (int) widest;
}

static void ggml_cuda_graph_stats_add(const ggml_cgraph * cgraph, int path, int64_t t_us, size_t n_map, size_t n_captured) {
    auto & s = ggml_cuda_graph_stats_get();
    const int rows = ggml_cuda_graph_stats_rows(cgraph);
    if (rows < 1 || rows > 64) {
        return;
    }
    s.cnt[rows][path]++;
    s.us[rows][path] += t_us;
    if (++s.n % s.every == 0) {
        std::string line;
        for (int r = 1; r <= 64; ++r) {
            const int64_t tot = s.cnt[r][0] + s.cnt[r][1] + s.cnt[r][2] + s.cnt[r][3];
            if (tot == 0) {
                continue;
            }
            line += " | r" + std::to_string(r) + ":";
            for (int k = 0; k < 4; ++k) {
                char buf[64];
                snprintf(buf, sizeof(buf), " %" PRId64 "/%.2fms", s.cnt[r][k], s.cnt[r][k] ? s.us[r][k] / 1e3 / s.cnt[r][k] : 0.0);
                line += buf;
            }
        }
        GGML_LOG_WARN("cuda-graph-stats: %" PRId64 " graphs, %" PRId64 " incompatible, map %zu (%zu captured) (count/host ms: nograph eager capture replay)%s\n",
                s.n, s.n_incompatible, n_map, n_captured, line.c_str());
        GGML_LOG_WARN("cuda-graph-walks: uid fast %" PRId64 " walk %" PRId64 " (nodes each) compat walks %" PRId64 "\n",
                s.n_uid_fast, s.n_uid_walk, s.n_compat_walk);
        std::vector<std::pair<int64_t, std::string>> why;
        for (const auto & [k, v] : ggml_cuda_graph_change_reasons()) {
            why.emplace_back(v, k);
        }
        std::sort(why.rbegin(), why.rend());
        std::string top;
        for (size_t i = 0; i < why.size() && i < 10; ++i) {
            top += " " + why[i].second + "=" + std::to_string(why[i].first);
        }
        GGML_LOG_WARN("cuda-graph-stats: first changed node:%s\n", top.c_str());
    }
}

// GGML_CUDA_DEV_TIMING=1: device time of each graph compute, per device, from an event pair read when it
// completes (a graph launch is async and the host submits the next graph at once, so a small ring of pairs
// is kept per device and drained in stream order). Two buckets: big (a target verify half, >= 512 nodes)
// and small (the draft and the rest). Prints per 64 samples.
static constexpr int GGML_CUDA_DEV_TIMING_RING = 8;
struct ggml_cuda_dev_timing_state {
    cudaEvent_t ev[2][16][GGML_CUDA_DEV_TIMING_RING] = {};
    int         bucket[16][GGML_CUDA_DEV_TIMING_RING] = {};
    int         nodes[16][GGML_CUDA_DEV_TIMING_RING] = {};
    int         head[16] = {}, tail[16] = {}, n[16] = {};
    bool        recording[16] = {};
    double      acc_ms[2][16] = {};
    long        cnt[2][16] = {};
    long        acc_nodes[2][16] = {};
};

static ggml_cuda_dev_timing_state & ggml_cuda_dev_timing() {
    static ggml_cuda_dev_timing_state s;
    return s;
}

static bool ggml_cuda_dev_timing_on() {
    static const bool on = [] {
        const char * env = getenv("GGML_CUDA_DEV_TIMING");
        return env != nullptr && atoi(env) != 0;
    }();
    return on;
}

static void ggml_cuda_dev_timing_drain(int dev) {
    auto & s = ggml_cuda_dev_timing();
    while (s.n[dev] > 0) {
        const int i = s.head[dev];
        if (s.ev[1][dev][i] == nullptr) {
            break;
        }
#if defined(__HIP_PLATFORM_AMD__)
        if (hipEventQuery(s.ev[1][dev][i]) != hipSuccess) {
#else
        if (cudaEventQuery(s.ev[1][dev][i]) != cudaSuccess) {
#endif
            break;
        }
        float ms = 0.0f;
#if defined(__HIP_PLATFORM_AMD__)
        const bool ok = hipEventElapsedTime(&ms, s.ev[0][dev][i], s.ev[1][dev][i]) == hipSuccess;
#else
        const bool ok = cudaEventElapsedTime(&ms, s.ev[0][dev][i], s.ev[1][dev][i]) == cudaSuccess;
#endif
        s.head[dev] = (i + 1) % GGML_CUDA_DEV_TIMING_RING;
        s.n[dev]--;
        if (!ok) {
            continue;
        }
        const int b = s.bucket[dev][i];
        s.acc_ms[b][dev] += ms;
        s.cnt[b][dev]++;
        s.acc_nodes[b][dev] += s.nodes[dev][i];
        if (s.cnt[b][dev] % 64 == 0) {
            const long n_other = s.cnt[1 - b][dev] ? s.cnt[1 - b][dev] : 1;
            fprintf(stderr, "[dev-timing] dev %d %s: %.2f ms/graph, %.0f nodes (n=%ld) | %s %.2f ms/graph (n=%ld)\n", dev,
                    b == 0 ? "big" : "small", s.acc_ms[b][dev] / s.cnt[b][dev], (double) s.acc_nodes[b][dev] / s.cnt[b][dev], s.cnt[b][dev],
                    b == 0 ? "small" : "big", s.acc_ms[1 - b][dev] / n_other, s.cnt[1 - b][dev]);
        }
    }
}

static void ggml_cuda_dev_timing_start(int dev, const ggml_cgraph * cgraph, cudaStream_t stream) {
    if (dev < 0 || dev >= 16) {
        return;
    }
    auto & s = ggml_cuda_dev_timing();
    s.recording[dev] = false;
    ggml_cuda_dev_timing_drain(dev);
    if (s.n[dev] >= GGML_CUDA_DEV_TIMING_RING) {
        return;
    }
    const int i = s.tail[dev];
    if (s.ev[0][dev][i] == nullptr) {
        if (cudaEventCreateWithFlags(&s.ev[0][dev][i], 0) != cudaSuccess ||
            cudaEventCreateWithFlags(&s.ev[1][dev][i], 0) != cudaSuccess) {
            return;
        }
    }
    s.bucket[dev][i] = cgraph->n_nodes >= 256 ? 0 : 1;
    s.nodes[dev][i] = cgraph->n_nodes;
    CUDA_CHECK(cudaEventRecord(s.ev[0][dev][i], stream));
    s.recording[dev] = true;
}

static void ggml_cuda_dev_timing_end(int dev, cudaStream_t stream) {
    if (dev < 0 || dev >= 16) {
        return;
    }
    auto & s = ggml_cuda_dev_timing();
    if (!s.recording[dev]) {
        return;
    }
    s.recording[dev] = false;
    const int i = s.tail[dev];
    CUDA_CHECK(cudaEventRecord(s.ev[1][dev][i], stream));
    s.tail[dev] = (i + 1) % GGML_CUDA_DEV_TIMING_RING;
    s.n[dev]++;
}

static enum ggml_status ggml_backend_cuda_graph_compute_impl(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    const bool    stats_on = ggml_cuda_graph_stats_get().every > 0;
    const int64_t t_stats0 = stats_on ? ggml_time_us() : 0;
    int           stats_path = 0;

    ggml_cuda_set_device(cuda_ctx->device);
    const bool dev_timing = ggml_cuda_dev_timing_on();
    if (dev_timing) {
        ggml_cuda_dev_timing_start(cuda_ctx->device, cgraph, cuda_ctx->stream());
    }

#ifdef USE_CUDA_GRAPH
    // memory that a graph of this context pointed into was freed during an earlier capture of it: the launches
    // of that capture are done before the graphs go
    if (cuda_ctx->cuda_graphs_stale) {
        std::unique_lock<std::mutex> lock(ggml_cuda_lock);
        ggml_cuda_lock_cv.wait(lock, []{ return ggml_cuda_lock_counter.load(std::memory_order_relaxed) == 0; });
        CUDA_CHECK(cudaDeviceSynchronize());
        cuda_ctx->cuda_graphs.clear();
        cuda_ctx->cuda_graphs_stale = false;
    }
#endif

    // [TAG_Q8_1_CACHE] quantized activations live for one compute
    cuda_ctx->q8_1_cache_clear();

    bool use_cuda_graph             = false;
    bool cuda_graph_update_required = false;
    ggml_cuda_graph_key graph_key = 0;

#ifdef USE_CUDA_GRAPH
    graph_key = ggml_cuda_graph_get_key(cgraph);

    // GGML_CUDA_GRAPH_MAX_ROWS=<n>: graphs with matmuls of more than n rows (prompt ubatches) run without a graph and
    // take no map entry. Their shapes move every ubatch, and their entries push the decode graphs out of the capped map
    static const int64_t max_rows = ggml_graph_cache_env("GGML_CUDA_GRAPH_MAX_ROWS", 0);
    bool too_wide = false;
    for (int i = 0; max_rows > 0 && !too_wide && i < cgraph->n_nodes; ++i) {
        const ggml_tensor * n = cgraph->nodes[i];
        too_wide = (n->op == GGML_OP_MUL_MAT    && n->src[1] != nullptr && n->src[1]->ne[1] > max_rows) ||
                   (n->op == GGML_OP_MUL_MAT_ID && n->src[1] != nullptr && n->src[1]->ne[2] > max_rows);
    }

    // a new graph that cannot be captured gets no entry: it would only push capturable ones out of the capped map
    const bool graph_known = !too_wide && cuda_ctx->cuda_graphs.find(graph_key) != cuda_ctx->cuda_graphs.end();
    const bool new_compatible = !too_wide && !graph_known && ggml_cuda_graph_check_compability(cgraph);

    ggml_cuda_graph * graph = nullptr;
    if (graph_known || new_compatible) {
        ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);
        graph = cuda_ctx->cuda_graph(graph_key);
    }
    if (graph != nullptr && graph->is_enabled()) {
        // graph->uid is set only for a compatible graph (see ggml_cuda_graph_update_required), so a reused graph needs no new check
        const bool graph_reused     = cgraph->uid != 0 && cgraph->uid == graph->uid;
        const bool graph_compatible = graph_reused || new_compatible || ggml_cuda_graph_check_compability(cgraph);
        if (graph_compatible) {
            const bool properties_changed = ggml_cuda_graph_update_required(cuda_ctx, cgraph);
            stats_path = properties_changed ? 1 : 0;

            // GGML_CUDA_GRAPH_NO_WARMUP=1: capture on the first call of a graph instead of running it eagerly once
            // first; for graphs that change rarely and then stay (a rebuilt verify graph), not for ones that change
            // every call
            static const bool no_warmup = ggml_cuda_env_flag("GGML_CUDA_GRAPH_NO_WARMUP");
            if (!graph->warmup_complete) {
                // Warmup: need at least 2 calls with no property change on the 2nd call
                if (!properties_changed || no_warmup) {
                    graph->warmup_complete = true;
                    if (ggml_cuda_graph_debug_enabled()) {
                        GGML_LOG_DEBUG("%s: CUDA graph warmup complete\n", __func__);
                    }
                    use_cuda_graph = true;
                    cuda_graph_update_required = true;
                }
                // else: properties changed or first call - execute directly (use_cuda_graph stays false)
            } else {
                // Post-warmup: normal CUDA graph operation
                if (properties_changed && no_warmup) {
                    use_cuda_graph = true;
                    cuda_graph_update_required = true;
                } else if (properties_changed) {
                    // Properties changed - reset warmup, execute directly until stable again
                    graph->warmup_complete = false;
                    if (ggml_cuda_graph_debug_enabled()) {
                        GGML_LOG_DEBUG("%s: CUDA graph warmup reset\n", __func__);
                    }
                } else {
                    use_cuda_graph = true;
                    cuda_graph_update_required = graph->instances.empty();
                }
            }
        }
    }
#endif // USE_CUDA_GRAPH

    // per-node timing needs the direct per-node eval path, so no graph capture
    if (ggml_cuda_node_timing_on()) {
        use_cuda_graph = false;
    }

    // [lookahead] before the capture: building a plan may upload and sync
    ggml_cuda_lookahead_prepare(*cuda_ctx, cgraph, graph_key, !use_cuda_graph || cuda_graph_update_required);

    if (use_cuda_graph && cuda_graph_update_required) {
        // Start CUDA graph capture
        {
            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            ggml_cuda_lock_counter.fetch_add(1, std::memory_order_relaxed);
#ifdef USE_CUDA_GRAPH
            ggml_cuda_capture_depth++;
#endif
        }

        CUDA_CHECK(cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed));
#ifdef USE_CUDA_GRAPH
        if (graph != nullptr) {
            graph->pool_refs.clear();
        }
        cuda_ctx->capturing_graph = graph;
#endif
    }

    ggml_cuda_graph_evaluate_and_capture(cuda_ctx, cgraph, use_cuda_graph, cuda_graph_update_required, graph_key);

#ifdef USE_CUDA_GRAPH
    // the capture closed: the pool gives back what it held, and drops the graphs that named those buffers
    if (cuda_ctx->capturing_graph != nullptr) {
        cuda_ctx->capturing_graph = nullptr;
        cuda_ctx->pools_flush();
    }
#endif

    // [TAG_CONVERT_SCRATCH]
    cuda_ctx->convert_scratch_clear();
    cuda_ctx->q8_1_cache_clear();
    cuda_ctx->op_node = nullptr;

    if (stats_on) {
        size_t n_captured = 0;
#ifdef USE_CUDA_GRAPH
        if (!use_cuda_graph && graph == nullptr && ggml_cuda_graph_stats_rows(cgraph) <= 64) {
            ggml_cuda_graph_stats_get().n_incompatible++;
        }
        for (const auto & [k, g] : cuda_ctx->cuda_graphs) {
            n_captured += !g->instances.empty();
        }
        const size_t n_map = cuda_ctx->cuda_graphs.size();
#else
        const size_t n_map = 0;
#endif
        ggml_cuda_graph_stats_add(cgraph, use_cuda_graph ? (cuda_graph_update_required ? 2 : 3) : stats_path, ggml_time_us() - t_stats0,
                n_map, n_captured);
    }

    if (dev_timing) {
        ggml_cuda_dev_timing_end(cuda_ctx->device, cuda_ctx->stream());
    }

    return GGML_STATUS_SUCCESS;
}

static ggml_backend_cuda_context::graph_sig ggml_cuda_graph_sig_of(const ggml_cgraph * cgraph) {
    if (cgraph->n_nodes == 0) {
        return { nullptr, nullptr, 0 };
    }
    return { cgraph->nodes[0], cgraph->nodes[cgraph->n_nodes - 1], cgraph->n_nodes };
}

// the stream context of this graph: its own when it has regions, else the shared one, kept empty. A graph's first
// and last nodes are never inside a region, so the reordering inside regions does not move its key
static void ggml_cuda_shexp_select_stream_ctx(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, bool create) {
    static constexpr size_t max_graphs = 64;

    const auto sig = ggml_cuda_graph_sig_of(cgraph);
    auto       it  = cuda_ctx->graph_stream_ctxs.find(sig);

    if (it == cuda_ctx->graph_stream_ctxs.end() && create) {
        if (cuda_ctx->graph_stream_ctxs.size() >= max_graphs) {
            auto lru = cuda_ctx->graph_stream_ctxs.begin();
            for (auto jt = cuda_ctx->graph_stream_ctxs.begin(); jt != cuda_ctx->graph_stream_ctxs.end(); ++jt) {
                if (jt->second.used < lru->second.used) {
                    lru = jt;
                }
            }
            cuda_ctx->graph_stream_ctxs.erase(lru);
        }
        it = cuda_ctx->graph_stream_ctxs.emplace(sig, ggml_backend_cuda_context::graph_stream_ctx{
                std::make_unique<ggml_cuda_stream_context>(), 0 }).first;
    }

    if (it == cuda_ctx->graph_stream_ctxs.end()) {
        cuda_ctx->stream_ctx_cur = nullptr;
        cuda_ctx->stream_context().reset();
        return;
    }

    it->second.used          = ++cuda_ctx->graph_stream_tick;
    cuda_ctx->stream_ctx_cur = it->second.ctx.get();
}

// A captured graph of a few thousand nodes costs the host ~0.13 us per node in cudaGraphLaunch, and the
// device starts on the first kernel only once the call returns: measured 300 us of idle GPU per device
// per decode step on a 2200-node layer split. Launching the split as consecutive chunks on the same
// stream lets the device run chunk k while the host submits chunk k+1; only the first chunk's submission
// is exposed. GGML_CUDA_GRAPH_CHUNK sets the chunk size in nodes (0 disables).
static int ggml_cuda_graph_chunk_nodes() {
    static const int chunk = []() {
        const char * env = getenv("GGML_CUDA_GRAPH_CHUNK");
        return env ? atoi(env) : 512;
    }();
    return chunk;
}

static enum ggml_status ggml_backend_cuda_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    const int chunk = ggml_cuda_graph_chunk_nodes();

    {
        static const bool shexp_stream = ggml_cuda_env_flag("GGML_CUDA_SHEXP_STREAM");
        static const bool graph_opt    = [] {
            const char * env = getenv("GGML_CUDA_GRAPH_OPT");
            return env != nullptr && atoi(env) == 1;
        }();
        if (shexp_stream && !graph_opt) {
            ggml_cuda_shexp_select_stream_ctx((ggml_backend_cuda_context *) backend->context, cgraph, /*create*/ false);
        }
    }

#ifdef USE_CUDA_GRAPH
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    // the multi-stream graph optimization keys its regions on the whole graph; leave such graphs alone
    const bool chunkable = chunk > 0 && cgraph->n_nodes >= 2*chunk &&
                           (cuda_ctx->stream_context().concurrent_events.empty() || cuda_ctx->stream_context().chunk_safe);
#else
    const bool chunkable = false;
#endif
    if (!chunkable) {
        return ggml_backend_cuda_graph_compute_impl(backend, cgraph);
    }

    enum ggml_status status = GGML_STATUS_SUCCESS;
    for (int i0 = 0; i0 < cgraph->n_nodes; ) {
        int i1 = std::min(cgraph->n_nodes, i0 + chunk);
        // the evaluate loop only fuses within one cgraph, so a cut must not fall inside a fusable chain.
        // a normalization opens a sub-block and no fusion pattern reaches back across it: cut in front of
        // the next one (a cut that merely avoids "next reads last" still split gate/up mat-mul pairs, and
        // their fused kernel does not sum like the separate ones)
        while (i1 < cgraph->n_nodes) {
            const ggml_op op = cgraph->nodes[i1]->op;
            if (op == GGML_OP_RMS_NORM || op == GGML_OP_NORM || op == GGML_OP_GROUP_NORM || op == GGML_OP_L2_NORM) {
                break;
            }
            i1++;
        }
        // a short tail is not worth its own launch
        if (cgraph->n_nodes - i1 < chunk/4) {
            i1 = cgraph->n_nodes;
        }

        ggml_cgraph view = ggml_graph_view(cgraph, i0, i1);
        // the uid shortcut in the graph update check must not equate different chunks of one graph, nor a
        // chunk with a later whole graph: uids are a counter, so the high bits are free to carry the chunk
        view.uid = cgraph->uid != 0 ? (cgraph->uid | (1ull << 63) | ((uint64_t) i0 << 40)) : 0;

        status = ggml_backend_cuda_graph_compute_impl(backend, &view);
        if (status != GGML_STATUS_SUCCESS) {
            return status;
        }
        i0 = i1;
    }

    return status;
}

static void ggml_backend_cuda_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    CUDA_CHECK(cudaEventRecord((cudaEvent_t)event->context, cuda_ctx->stream()));
}

static void ggml_backend_cuda_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    if (ggml_backend_is_cuda(backend)) {
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), (cudaEvent_t)event->context, 0));
    } else {
#if 0
        // untested
        auto wait_fn = [](void * user_data) {
            ggml_backend_event_t event = (ggml_backend_event_t)user_data;
            ggml_backend_event_synchronize(event);
        };

        CUDA_CHECK(cudaLaunchHostFunc(cuda_ctx->stream(), wait_fn, event));
#endif
        GGML_ABORT("fatal error");
    }
}

// GGML_CUDA_SHEXP_STREAM=1: in a small batch, the shared expert of a MoE FFN runs on a second stream beside
// the routed experts. The FFN must be ffn_out = ADD(moe_out, ffn_shexp_gated*) with the shared expert's
// nodes between the two in graph order. Every tensor of a region lives until its join, so the allocator
// cannot hand one stream's memory to the other.
static void ggml_cuda_shexp_stream_regions(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph,
                                           ggml_backend_graph_optimize_params * params) {
    static const int64_t max_rows = [] {
        const char * env = getenv("GGML_CUDA_SHEXP_STREAM_MAX_ROWS");
        return env ? (int64_t) atoll(env) : (int64_t) 8;
    }();

    ggml_cuda_stream_context & stream_ctx = cuda_ctx->stream_context();

    std::unordered_map<const ggml_tensor *, int> idx;
    idx.reserve(cgraph->n_nodes);
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        idx[cgraph->nodes[i]] = i;
    }
    const auto index_of = [&](const ggml_tensor * t) -> int {
        if (t == nullptr) {
            return -1;
        }
        auto it = idx.find(t);
        return it == idx.end() ? -1 : it->second;
    };
    const auto is_norm = [](const ggml_tensor * t) {
        return t->op == GGML_OP_RMS_NORM || t->op == GGML_OP_NORM || t->op == GGML_OP_GROUP_NORM || t->op == GGML_OP_L2_NORM;
    };

    int last_join = -1;
    int n_regions = 0;
    for (int j = 0; j < cgraph->n_nodes; ++j) {
        ggml_tensor * join = cgraph->nodes[j];
        if (join->op != GGML_OP_ADD || join->src[0] == nullptr || join->src[1] == nullptr ||
                strncmp(join->src[1]->name, "ffn_shexp_gated", 15) != 0 || ggml_nrows(join) > max_rows) {
            continue;
        }
        const int m = index_of(join->src[0]);
        if (m < 0 || m + 1 >= j) {
            continue;
        }

        // stream 2 is (m, j); f is the newest node before it that stream 2 reads
        int  f  = -1;
        bool ok = true;
        for (int k = m + 1; k < j && ok; ++k) {
            const ggml_tensor * n = cgraph->nodes[k];
            ok = !is_norm(n);
            for (int s = 0; s <= GGML_MAX_SRC && ok; ++s) {
                const int si = index_of(s < GGML_MAX_SRC ? n->src[s] : n->view_src);
                if (si > m) {
                    ok = si < k;
                } else if (si > f) {
                    f = si;
                }
            }
        }
        // the fork is recorded after a computed node
        while (ok && f > last_join && ggml_cuda_is_view_or_noop(cgraph->nodes[f])) {
            f--;
        }
        if (!ok || f <= last_join || f >= m) {
            continue;
        }
        for (int k = f + 1; k <= m && ok; ++k) {
            ok = !is_norm(cgraph->nodes[k]);
        }
        if (!ok) {
            continue;
        }

        ggml_cuda_concurrent_event event(2);
        event.join_node = join;
        event.original_order.reserve(j - f - 1);
        for (int k = f + 1; k < j; ++k) {
            ggml_tensor * n = cgraph->nodes[k];
            event.stream_mapping[n] = k <= m ? 1 : 2;
            event.original_order.push_back(n);

            params->add_alloc_dep(params->user_data, n, join);
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                ggml_tensor * src = n->src[s];
                if (src == nullptr) {
                    continue;
                }
                params->add_alloc_dep(params->user_data, src, join);
                if (ggml_tensor * scratch = ggml_cuda_convert_scratch(src)) {
                    params->add_alloc_dep(params->user_data, scratch, join);
                }
            }
        }

        stream_ctx.fusion_barriers.insert(cgraph->nodes[f]);
        stream_ctx.fusion_barriers.insert(cgraph->nodes[m]);
        stream_ctx.fusion_barriers.insert(cgraph->nodes[j - 1]);
        GGML_ASSERT(stream_ctx.concurrent_events.find(cgraph->nodes[f]) == stream_ctx.concurrent_events.end());
        stream_ctx.concurrent_events.emplace(cgraph->nodes[f], std::move(event));
        last_join = j;
        n_regions++;
    }
    stream_ctx.chunk_safe = n_regions > 0;

    static bool logged = false;
    if (!logged && n_regions > 0) {
        GGML_LOG_INFO("%s: shared expert on a second stream in %d FFNs\n", __func__, n_regions);
        logged = true;
    }
}

// GGML_CUDA_GRAPH_OPT=1 turns on the concurrent stream interleave of graph_optimize
static bool ggml_cuda_graph_opt_enabled() {
    static const bool enabled = ggml_cuda_env_int("GGML_CUDA_GRAPH_OPT", 0) == 1;
    return enabled;
}

static void ggml_backend_cuda_graph_optimize(ggml_backend_t backend, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    ggml_cuda_internal_async_reorder(cgraph);

    if (!ggml_cuda_fusion_disabled()) {
        // add alloc deps for performance positive fusions. This may increase the overall compute buffer size.
        // TODO: consolidate fusion paths in graph_optimize and graph_compute
        ggml_cuda_fusion_add_alloc_deps(cuda_ctx, cgraph, params);

        // the concurrent-stream reordering can move the matmuls past the end of the scratch lifetime
        if (!ggml_cuda_graph_opt_enabled()) {
            ggml_cuda_convert_add_scratch(cgraph, params);
        }
    }

#ifdef USE_CUDA_GRAPH
    ggml_cuda_graph_key graph_key = ggml_cuda_graph_get_key(cgraph);
    const bool use_cuda_graph = ggml_cuda_graph_enabled_peek(cuda_ctx, graph_key);
#else
    const bool use_cuda_graph = false;
    GGML_UNUSED(cuda_ctx);
    GGML_UNUSED(cgraph);
#endif

    if (!ggml_cuda_graph_opt_enabled()) {
        static const bool shexp_stream = ggml_cuda_env_flag("GGML_CUDA_SHEXP_STREAM");
        if (shexp_stream) {
            ggml_cuda_shexp_select_stream_ctx(cuda_ctx, cgraph, /*create*/ true);
            cuda_ctx->stream_context().reset();
            ggml_cuda_shexp_stream_regions(cuda_ctx, cgraph, params);
            if (cuda_ctx->stream_context().concurrent_events.empty()) {
                // no region: the graph runs on the shared, empty context, and keeps no entry
                cuda_ctx->graph_stream_ctxs.erase(ggml_cuda_graph_sig_of(cgraph));
                cuda_ctx->stream_ctx_cur = nullptr;
                cuda_ctx->stream_context().reset();
            }
        }
        return;
    }

    ggml_cuda_stream_context & stream_context = cuda_ctx->stream_context();
    stream_context.reset();

    if (!use_cuda_graph) {
        return;
    }

    ggml_cuda_set_device(cuda_ctx->device);

    // number of out-degrees for a particular node
    std::unordered_map<const ggml_tensor *, int> fan_out;
    // reverse mapping of node to index in the cgraph
    std::unordered_map<const ggml_tensor *, int> node_indices;

    const auto & is_noop = [](const ggml_tensor * node) -> bool {
        return ggml_is_empty(node) || node->op == GGML_OP_NONE || node->op == GGML_OP_RESHAPE ||
               node->op == GGML_OP_TRANSPOSE || node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE;
    };

    const auto & depends_on = [](const ggml_tensor * dst, const ggml_tensor * src) -> bool {
        for (uint32_t s = 0; s < GGML_MAX_SRC; ++s) {
            if (dst->src[s] == src) {
                return true;
            }
        }
        // implicit dependency if they view the same tensor
        const ggml_tensor * dst2 = dst->view_src ? dst->view_src : dst;
        const ggml_tensor * src2 = src->view_src ? src->view_src : src;
        if (dst2 == src2) {
            return true;
        }
        return false;
    };

    for (int node_idx = 0; node_idx < cgraph->n_nodes; node_idx++) {
        const ggml_tensor * node = cgraph->nodes[node_idx];
        node_indices[node]       = node_idx;

        if (is_noop(node)) {
            continue;
        }
        for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
            const ggml_tensor * src = cgraph->nodes[node_idx]->src[src_idx];
            //TODO: check why nrows > 1 fails
            if (node && !is_noop(node) && ggml_nrows(node) <= 1) {
                fan_out[src] += 1;
            }
        }
    }

    // Target Q, K, V for concurrency
    // this is a more general way to find nodes which can be candidates for concurrency (although it has not been tested for anything else):
    // 1. find fan-out (fork) nodes where the same input is used at least N times (in QKV, it would be "attn-norm")
    // 2. find the join node, where 2 or more of the outputs are required (in QKV, this would "KQ" or "flash-attn")
    // 3. account for all branches from the fork to the join
    // 4. To extend lifetimes of the tensors, we interleave the branches (see below for more details)
    // 5. save the original cgraph and restore it in graph_compute, to enable fusion within streams
    // See discussion: https://github.com/ggml-org/llama.cpp/pull/16991#issuecomment-3522620030

    const int min_fan_out = 3;
    const int max_fan_out = 3;

    // store {fork_idx, join_idx}
    std::vector<std::pair<int, int>> concurrent_node_ranges;

    for (const auto & [root_node, count] : fan_out) {
        if (count >= min_fan_out && count <= max_fan_out) {
            const int root_node_idx = node_indices[root_node];

            // only optimize for attn_norm
            // TODO: make this more generic
            if (!strstr(root_node->name, "attn_norm")) {
                continue;
            }

            bool is_part_of_event = false;
            for (const auto & [start, end] : concurrent_node_ranges) {
                if (root_node_idx >= start && root_node_idx <= end) {
                    is_part_of_event = true;
                }
            }

            if (is_part_of_event) {
                continue;
            }

            std::vector<std::vector<const ggml_tensor *>> nodes_per_branch;
            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * node = cgraph->nodes[i];
                if (!is_noop(node) && depends_on(node, root_node)) {
                    nodes_per_branch.push_back({ node });
                }
            }

            GGML_ASSERT(nodes_per_branch.size() == (size_t) count);

            //find the join point
            const ggml_tensor * join_node = nullptr;

            const auto & belongs_to_branch = [&](const ggml_tensor *                      node,
                                                 const std::vector<const ggml_tensor *> & branch) -> bool {
                for (const ggml_tensor * n : branch) {
                    if (depends_on(node, n)) {
                        return true;
                    }
                }
                return false;
            };

            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * curr_node = cgraph->nodes[i];

                int num_joins = 0;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    if (belongs_to_branch(curr_node, nodes_per_branch[branch_idx])) {
                        num_joins++;
                    }
                }

                if (num_joins >= 2) {
                    join_node = curr_node;
                    break;
                }

                bool found_branch = false;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    std::vector<const ggml_tensor *> & branch_vec = nodes_per_branch[branch_idx];
                    if (belongs_to_branch(curr_node, branch_vec)) {
                        //continue accumulating
                        if (std::find(branch_vec.begin(), branch_vec.end(), curr_node) == branch_vec.end()) {
                            branch_vec.push_back(curr_node);
                        }
                        found_branch = true;
                    }
                }

                if (!found_branch && is_noop(curr_node)) {
                    // we can put it in any branch because it will be ignored
                    nodes_per_branch[0].push_back({ curr_node });
                }
            }

            if (join_node) {
                //Create ggml_cuda_concurrent_event
                ggml_cuda_concurrent_event concurrent_event(nodes_per_branch.size());
                concurrent_event.join_node = join_node;

                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    for (const ggml_tensor * n : nodes_per_branch[branch_idx]) {
                        concurrent_event.stream_mapping[n] = branch_idx + 1;
                    }
                }

                int fork_node_idx = node_indices[root_node];
                int join_node_idx = node_indices[join_node];

                int       current_branch_idx = 0;
                int       current_node_idx   = fork_node_idx + 1;
                const int n_branches         = nodes_per_branch.size();

                int total_branch_nodes = 0;
                for (std::vector<const ggml_tensor *> branch_nodes : nodes_per_branch) {
                    total_branch_nodes += branch_nodes.size();
                }

                // there are other nodes in the middle which are unaccounted for
                // usually (cpy) nodes, then ignore this fork
                if (join_node_idx - fork_node_idx - 1 != total_branch_nodes) {
                    GGML_LOG_DEBUG(
                        "Skipping %s because the number of nodes in the middle is not equal to the total number of "
                        "branch nodes %d != %d\n",
                        root_node->name, join_node_idx - fork_node_idx - 1, total_branch_nodes);
                    continue;
                }

                // Save the original order of nodes in this region before interleaving
                // This is used later to restore grouping for fusion within streams
                concurrent_event.original_order.reserve(total_branch_nodes);
                for (int i = fork_node_idx + 1; i < join_node_idx; ++i) {
                    concurrent_event.original_order.push_back(cgraph->nodes[i]);
                }

                std::unordered_map<const ggml_tensor *, ggml_cuda_concurrent_event> & concurrent_events = cuda_ctx->stream_context().concurrent_events;
                GGML_ASSERT(concurrent_events.find(root_node) == concurrent_events.end());
                concurrent_events.emplace(root_node, std::move(concurrent_event));
                GGML_LOG_DEBUG("Adding stream at node %s %p\n", root_node->name, root_node);
                concurrent_node_ranges.emplace_back(fork_node_idx, join_node_idx);

                // interleave tensors to extend lifetimes so that ggml graph doesn't recycle them
                // example transformation:
                // [attn-norm, QMul, QNorm, QRope, KMul, KNorm, KRope, VMul, attn] ->
                // [attn-norm, QMul, KMul, VMul, QNorm, VNorm, QRope, KRope, attn]
                while (current_node_idx < join_node_idx) {
                    std::vector<const ggml_tensor *> & branch_nodes = nodes_per_branch[current_branch_idx];

                    bool has_node = false;
                    for (std::vector<const ggml_tensor *> branch_node : nodes_per_branch) {
                        has_node |= branch_node.size() > 0;
                    }

                    GGML_ASSERT(has_node);

                    if (branch_nodes.empty()) {
                        current_branch_idx = (current_branch_idx + 1) % n_branches;
                        continue;
                    }

                    cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                    current_node_idx++;
                    branch_nodes.erase(branch_nodes.begin());

                    // append all empty nodes
                    while (!branch_nodes.empty() && is_noop(branch_nodes.front())) {
                        cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                        current_node_idx++;
                        branch_nodes.erase(branch_nodes.begin());
                    }

                    current_branch_idx = (current_branch_idx + 1) % n_branches;
                }
            }
        }
    }
}

// graph_optimize with the MMVQ group reorder, which GGML_CUDA_DISABLE_FUSION=1 turns off
static void ggml_backend_cuda_graph_optimize_mmvq_groups(ggml_backend_t backend, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    // without the interleave the reorder runs first, so the deps pass and the convert scratch lifetimes see the final order
    if (!ggml_cuda_fusion_disabled() && !ggml_cuda_graph_opt_enabled()) {
        ggml_cuda_fusion_reorder_mul_mat_vec_q(cuda_ctx, cgraph);
    }
    ggml_backend_cuda_graph_optimize(backend, cgraph, params);
    // with GGML_CUDA_GRAPH_OPT=1 (no convert scratch) the reorder runs after the interleave, and only if it added no concurrent events
    if (!ggml_cuda_fusion_disabled() && ggml_cuda_graph_opt_enabled() && cuda_ctx->stream_context().concurrent_events.empty() &&
            ggml_cuda_fusion_reorder_mul_mat_vec_q(cuda_ctx, cgraph)) {
        // the reorder can make other fusions adjacent, add their alloc deps for the new order (deps may repeat a tensor)
        ggml_cuda_fusion_add_alloc_deps(cuda_ctx, cgraph, params);
    }
}

static const ggml_backend_i ggml_backend_cuda_interface = {
    /* .get_name                = */ ggml_backend_cuda_get_name,
    /* .free                    = */ ggml_backend_cuda_free,
    /* .set_tensor_async        = */ ggml_backend_cuda_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_cuda_get_tensor_async,
    /* .set_tensor_2d_async     = */ ggml_backend_cuda_set_tensor_2d_async,
    /* .get_tensor_2d_async     = */ ggml_backend_cuda_get_tensor_2d_async,
    /* .cpy_tensor_async        = */ ggml_backend_cuda_cpy_tensor_async,
    /* .synchronize             = */ ggml_backend_cuda_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_cuda_graph_compute,
    /* .event_record            = */ ggml_backend_cuda_event_record,
    /* .event_wait              = */ ggml_backend_cuda_event_wait,
    /* .graph_optimize          = */ ggml_backend_cuda_graph_optimize_mmvq_groups,
};

static ggml_guid_t ggml_backend_cuda_guid() {
    static ggml_guid guid = { 0x2c, 0xdd, 0xe8, 0x1c, 0x65, 0xb3, 0x65, 0x73, 0x6a, 0x12, 0x88, 0x61, 0x1c, 0xc9, 0xdc, 0x25 };
    return &guid;
}

bool ggml_backend_is_cuda(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_cuda_guid());
}

int ggml_backend_cuda_get_device_count() {
    return ggml_cuda_info().device_count;
}

static std::string ggml_cuda_device_description(int device) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(device)));

    const ggml_cuda_device_info & info = ggml_cuda_info();
    std::string description = prop.name;
    if (info.device_count > info.physical_device_count) {
        description += " (dev p" + std::to_string(info.devices[device].physical_device) +
                       "/v" + std::to_string(info.devices[device].virtual_index) + ")";
    }
    return description;
}

void ggml_backend_cuda_get_device_description(int device, char * description, size_t description_size) {
    snprintf(description, description_size, "%s", ggml_cuda_device_description(device).c_str());
}

static int ggml_cuda_physical_device_share_count(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_share_count;
}

void ggml_backend_cuda_get_device_memory(int device, size_t * free, size_t * total) {
    ggml_cuda_set_device(device);

    CUDA_CHECK(cudaMemGetInfo(free, total));

    // virtual devices sharing one physical GPU share its memory pool; split it between them
    const int share_count = ggml_cuda_physical_device_share_count(device);
    *free  /= share_count;
    *total /= share_count;
}

bool ggml_backend_cuda_register_host_buffer(void * buffer, size_t size) {
    if (!ggml_cuda_register_host_enabled()) {
        return false;
    }

#if CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA) || defined(GGML_USE_HIP) || defined(GGML_USE_HGGC)
    cudaError_t err = cudaHostRegister(buffer, size, cudaHostRegisterPortable | cudaHostRegisterReadOnly);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();

        GGML_LOG_DEBUG("%s: failed to register %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return false;
    }
    ggml_cuda_longterm_pin(buffer, size);
    return true;
#else
    GGML_UNUSED(buffer);
    GGML_UNUSED(size);
    return false;
#endif // CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA) || defined(GGML_USE_HIP) || defined(GGML_USE_HGGC)
}

void ggml_backend_cuda_unregister_host_buffer(void * buffer) {
    if (!ggml_cuda_register_host_enabled()) {
        return;
    }

    ggml_cuda_longterm_unpin(buffer);
    cudaError_t err = cudaHostUnregister(buffer);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
    }
}


// backend device

struct ggml_backend_cuda_device_context {
    int device;
    std::string name;
    std::string description;
    std::string pci_bus_id;
    int op_offload_min_batch_size;
};

static const char * ggml_backend_cuda_device_get_name(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->name.c_str();
}

static const char * ggml_backend_cuda_device_get_description(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->description.c_str();
}

#if defined(__linux__)
// Helper function to get available memory from /proc/meminfo for UMA systems
static bool ggml_backend_cuda_get_available_uma_memory(long * available_memory_kb, long * free_swap_kb) {
    FILE * meminfo_file = nullptr;
    // 2KB buffer for reading /proc/meminfo since it does not report size info, should be enough
    const size_t BUFFER_SIZE = 2048;
    auto file_buffer = std::make_unique<char[]>(BUFFER_SIZE);
    size_t bytes_read = 0;
    long huge_tlb_total_pages = -1;
    long huge_tlb_free_pages = -1;
    long huge_tlb_page_size = -1;

    if (available_memory_kb == nullptr || free_swap_kb == nullptr) {
        return false;
    }

    meminfo_file = fopen("/proc/meminfo", "r");
    if (meminfo_file == nullptr) {
        GGML_LOG_ERROR("%s: failed to open /proc/meminfo\n", __func__);
        return false;
    }

    // Read file into buffer
    bytes_read = fread(file_buffer.get(), 1, BUFFER_SIZE - 1, meminfo_file);
    fclose(meminfo_file);

    if (bytes_read == 0) {
        GGML_LOG_ERROR("%s: failed to read from /proc/meminfo\n", __func__);
        return false;
    }
    file_buffer[bytes_read] = '\0';

    *available_memory_kb = -1;
    *free_swap_kb = -1;

    // Parse the file buffer line by line
    char * line = file_buffer.get();
    char * line_next;
    while (line < file_buffer.get() + bytes_read) {
        // Find the end of the current line
        line_next = strchr(line, '\n');
        if (line_next != nullptr) {
            *line_next = '\0';
            line_next++;
        } else {
            line_next = file_buffer.get() + bytes_read;
        }

        long value;
        if (sscanf(line, "MemAvailable: %ld kB", &value) == 1) {
            *available_memory_kb = value;
        } else if (sscanf(line, "SwapFree: %ld kB", &value) == 1) {
            *free_swap_kb = value;
        } else if (sscanf(line, "HugePages_Total: %ld", &value) == 1) {
            huge_tlb_total_pages = value;
        } else if (sscanf(line, "HugePages_Free: %ld", &value) == 1) {
            huge_tlb_free_pages = value;
        } else if (sscanf(line, "Hugepagesize: %ld kB", &value) == 1) {
            huge_tlb_page_size = value;
        }

        line = line_next;
    }

    if (huge_tlb_total_pages != 0 && huge_tlb_total_pages != -1) {
        *available_memory_kb = huge_tlb_free_pages * huge_tlb_page_size;

        // Hugetlbfs pages are not swappable.
        *free_swap_kb = 0;
    }

    GGML_LOG_DEBUG("%s: final available_memory_kb: %ld\n", __func__, *available_memory_kb);
    return true;
}
#endif // defined(__linux__)

static void ggml_backend_cuda_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    ggml_cuda_set_device(ctx->device);
    cudaError_t err = cudaMemGetInfo(free, total);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        GGML_LOG_WARN("%s: cudaMemGetInfo failed (%s), returning 0/0\n", __func__, cudaGetErrorString(err));
        *free = 0;
        *total = 0;
        return;
    }

// ref: https://github.com/ggml-org/llama.cpp/pull/17368
#if defined(__linux__) && !defined(GGML_USE_HIP)
    // Check if this is a UMA (Unified Memory Architecture) system
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(ctx->device)));

    // Check if UMA is explicitly enabled via environment variable
    bool is_uma = prop.integrated > 0 || ggml_cuda_unified_memory_enabled();

    if (is_uma) {
        // For UMA systems (like DGX Spark), use system memory info
        long available_memory_kb = 0;
        long free_swap_kb = 0;

        if (ggml_backend_cuda_get_available_uma_memory(&available_memory_kb, &free_swap_kb) && available_memory_kb > 0) {
            *free = (size_t)available_memory_kb * 1024;
        } else {
            GGML_LOG_ERROR("%s: /proc/meminfo reading failed, using cudaMemGetInfo\n", __func__);
        }
    }
#endif // defined(__linux__) && !defined(GGML_USE_HIP)

    // virtual devices sharing one physical GPU share its memory pool; split it between them
    const int share_count = ggml_cuda_physical_device_share_count(ctx->device);
    *free  /= share_count;
    *total /= share_count;
}

static enum ggml_backend_dev_type ggml_backend_cuda_device_get_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *) dev->context;

    return ggml_cuda_info().devices[ctx->device].type;
}

static void ggml_backend_cuda_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;

    props->name        = ggml_backend_cuda_device_get_name(dev);
    props->description = ggml_backend_cuda_device_get_description(dev);
    props->type        = ggml_backend_cuda_device_get_type(dev);
    props->device_id   = ctx->pci_bus_id.empty() ? nullptr : ctx->pci_bus_id.c_str();
    ggml_backend_cuda_device_get_memory(dev, &props->memory_free, &props->memory_total);

    const bool host_buffer = !ggml_cuda_pinned_memory_disabled();
#ifdef GGML_CUDA_NO_PEER_COPY
    bool events = false;
#else
    bool events = true;
#endif

    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ host_buffer,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ events,
        /* .mmap_support          = */ props->type != GGML_BACKEND_DEVICE_TYPE_IGPU,
        /* .fast_async_host_input = */ true,
        /* .set_tensor_async_pins_host = */ ggml_cuda_pinned_host_input(),
    };
}

static ggml_backend_t ggml_backend_cuda_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    GGML_UNUSED(params);
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_init(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_buffer_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_buffer_type(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_host_buffer_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return ggml_backend_cuda_host_buffer_type();
}

// TODO: move these functions here
static bool ggml_backend_cuda_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    // check if all the sources are allocated on this device
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (op->src[i] && op->src[i]->buffer && ggml_backend_buft_is_cuda(op->src[i]->buffer->buft)) {
            ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)op->src[i]->buffer->buft->context;
            if (buft_ctx->device != dev_ctx->device) {
                return false;
            }
        }
    }

    switch (op->op) {
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(op)) {
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_STEP:
                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_HARDSWISH:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_GELU_QUICK:
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_EXPM1:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_XIELU:
                case GGML_UNARY_OP_FLOOR:
                case GGML_UNARY_OP_CEIL:
                case GGML_UNARY_OP_ROUND:
                case GGML_UNARY_OP_TRUNC:
                    if (ggml_get_unary_op(op) == GGML_UNARY_OP_XIELU &&
                            (op->src[0]->type == GGML_TYPE_BF16 || !ggml_is_contiguous(op->src[0]))) {
                        return false;
                    }
                    return op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16;
                default:
                    return false;
            }
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(op)) {
                case GGML_GLU_OP_REGLU:
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_SWIGLU_OAI:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK:
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    if (op->src[0]->type == GGML_TYPE_BF16 &&
                            (ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_OAI || ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_CLAMP)) {
                        return false;
                    }
                    if (op->src[0]->type == GGML_TYPE_F16 && ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_OAI) {
                        return false;
                    }
                    return ggml_is_contiguous_1(op->src[0]);
                default:
                    return false;
            }
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
            {
                struct ggml_tensor * a = op->src[0];
                struct ggml_tensor * b = op->src[1];
                if (a->nb[0] != ggml_element_size(a) || b->nb[0] != ggml_element_size(b)) {
                    return false; // TODO this could in principle be implemented though currently there is no use case.
                }
                if (b->type == GGML_TYPE_F16 && a->type != GGML_TYPE_F16 && !ggml_cuda_op_mul_mat_use_fwht(op)) {
                    return false;
                }
                if (op->op == GGML_OP_MUL_MAT_ID && b->type != GGML_TYPE_F32 && b->type != GGML_TYPE_BF16) {
                    return false;
                }
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
                // the BF16 result paths are not tested on AMD and Moore Threads GPUs
                if (op->type != GGML_TYPE_F32) {
                    return false;
                }
#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
                if (op->type != GGML_TYPE_F32 && op->type != GGML_TYPE_BF16) {
                    return false;
                }
                const int cc_dev = ggml_cuda_info().devices[dev_ctx->device].cc;
                // the BF16 result paths are not tested on NVIDIA GPUs below compute capability 8.0
                if (op->type == GGML_TYPE_BF16 && GGML_CUDA_CC_IS_NVIDIA(cc_dev) && cc_dev < GGML_CUDA_CC_AMPERE) {
                    return false;
                }
                const bool f32_src1_ok = GGML_CUDA_CC_IS_NVIDIA(cc_dev) && cc_dev < GGML_CUDA_CC_AMPERE;
                const enum ggml_prec prec_src1 = ggml_prec_get_src(op, 1);
                const bool fp8_id_mmvf = op->op == GGML_OP_MUL_MAT_ID &&
                    a->type == GGML_TYPE_F8_E4M3 && (b->type == GGML_TYPE_F32 || b->type == GGML_TYPE_BF16) &&
                    (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_BF16) &&
                    ggml_cuda_should_use_mmvf(a, b->type, op->type, cc_dev, ggml_cuda_info().devices[dev_ctx->device].warp_size, b->ne[2],
                        /*mul_mat_id =*/ true);
                if (prec_src1 == GGML_PREC_F32 && !fp8_id_mmvf && (op->op == GGML_OP_MUL_MAT_ID || !f32_src1_ok || a->type != GGML_TYPE_F32)) {
                    return false;
                }
                if (prec_src1 == GGML_PREC_BF16 && (op->op == GGML_OP_MUL_MAT_ID || a->type != GGML_TYPE_F32)) {
                    return false;
                }
#ifdef GGML_USE_MUSA
                const int cc = ggml_cuda_info().devices[dev_ctx->device].cc;
                if (b->ne[2]*b->ne[3] > 1 && !ggml_is_transposed(a) && !ggml_is_transposed(b)) {
                    if (GGML_CUDA_CC_IS_QY1(cc) && op->op == GGML_OP_MUL_MAT &&
                            a->type == GGML_TYPE_F16 && b->type == GGML_TYPE_F16) {
                        return false;
                    }
                    if (GGML_CUDA_CC_IS_QY2(cc) && op->op == GGML_OP_MUL_MAT_ID &&
                            a->type == GGML_TYPE_Q2_K && (b->type == GGML_TYPE_F32 || b->type == GGML_TYPE_BF16)) {
                        return false;
                    }
                }
#endif // GGML_USE_MUSA
                switch (a->type) {
                    case GGML_TYPE_F32:
                    case GGML_TYPE_F16:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_TQ1_0:
                    case GGML_TYPE_TQ2_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_MXFP4:
                    case GGML_TYPE_NVFP4:
                    case GGML_TYPE_F8_E4M3:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_Q8_K:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_IQ4_XS:
                    case GGML_TYPE_BF16:
                        return true;
                    default:
                        return false;
                }
            }
        case GGML_OP_OUT_PROD:
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_GET_ROWS:
            {
                switch (op->src[0]->type) {
                    case GGML_TYPE_F16:
                    case GGML_TYPE_F32:
                    case GGML_TYPE_BF16:
                    case GGML_TYPE_I32:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_F8_E4M3:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ4_XS:
                        return true;
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_MXFP4:
                    case GGML_TYPE_TQ1_0:
                    case GGML_TYPE_TQ2_0:
                        // 32-value sub-blocks, the row size does not guarantee
                        // the QK_K super-blocks the get_rows kernel iterates on
                        return op->src[0]->ne[0] % QK_K == 0;
                    default:
                        return false;
                }
            }
        case GGML_OP_GET_ROWS_BACK:
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->ne[2] == 1 && op->ne[3] == 1;
        case GGML_OP_SET_ROWS:
            {
                return (
                           (
                               (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_BF16 || op->type == GGML_TYPE_F8_E4M3 ||
                               op->type == GGML_TYPE_Q4_0 || op->type == GGML_TYPE_Q4_1 || op->type == GGML_TYPE_Q5_0 ||
                               op->type == GGML_TYPE_Q5_1 || op->type == GGML_TYPE_Q8_0 || op->type == GGML_TYPE_IQ4_NL) &&
                               (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16)
                           ) || (
                               op->type == GGML_TYPE_F16 && op->src[0]->type == GGML_TYPE_F16
                           )
                       ) &&
                       (op->src[1]->type == GGML_TYPE_I64 || op->src[1]->type == GGML_TYPE_I32);
            }
        case GGML_OP_SET:
            {
                const ggml_type t = op->type;
                return (t == GGML_TYPE_F32 || t == GGML_TYPE_I32) &&
                    t == op->src[0]->type &&
                    t == op->src[1]->type;
            }
        case GGML_OP_CPY:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if (src0_type == GGML_TYPE_F8_E4M3 && src1_type == GGML_TYPE_F8_E4M3) {
                    return true;
                }
                if ((src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16 || src0_type == GGML_TYPE_BF16) &&
                    src1_type == GGML_TYPE_F8_E4M3) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F8_E4M3 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if ((src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_BF16 || src0_type == GGML_TYPE_F16) &&
                    (src1_type == GGML_TYPE_F32 || src1_type == GGML_TYPE_BF16 || src1_type == GGML_TYPE_F16)
                ) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q8_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q8_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_IQ4_NL) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == src1_type && ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1])) {
                    return true;
                }
                return false;
            }
        case GGML_OP_DUP:
                return true;
        case GGML_OP_ARGMAX:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[0]->ne[0] <= INT32_MAX - 1024;
        case GGML_OP_COUNT_EQUAL:
            return op->src[0]->type == GGML_TYPE_I32 && op->src[1]->type == GGML_TYPE_I32;
        case GGML_OP_REPEAT:
            {
                // the CUDA REPEAT path only implements F32/F16/BF16; other types assert at runtime
                ggml_type src0_type = op->src[0]->type;
                return src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16 || src0_type == GGML_TYPE_BF16;
            }
        case GGML_OP_REPEAT_BACK:
                return op->type == GGML_TYPE_F32 && (op->src[0]->ne[2]*op->src[0]->ne[3]) <= (1 << 15);
        case GGML_OP_CONCAT:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                const int32_t dim = op->op_params[0];
                return src0_type == src1_type &&
                       src0_type == op->type &&
                       (
                           (
                               ggml_is_quantized(src0_type) &&
                               (
                                   (
                                       dim == 3 &&
                                       ggml_is_contiguous(op->src[0]) &&
                                       ggml_is_contiguous(op->src[1])
                                   ) || (
                                       dim != 3 &&
                                       ggml_is_contiguous_to_3(op->src[0]) &&
                                       ggml_is_contiguous_to_3(op->src[1])
                                   )
                               ) &&
                               op->src[0]->ne[0] % ggml_blck_size(src0_type) == 0 &&
                               op->src[1]->ne[0] % ggml_blck_size(src0_type) == 0
                           ) || (
                               !ggml_is_quantized(src0_type) &&
                               ggml_blck_size(src0_type) == 1 &&
                               (
                                   ggml_type_size(src0_type) == 1 ||
                                   ggml_type_size(src0_type) == 2 ||
                                   ggml_type_size(src0_type) == 4 ||
                                   ggml_type_size(src0_type) == 8
                               )
                           )
                       );
            }
        case GGML_OP_CONV_TRANSPOSE_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                return false;
            }
        case GGML_OP_COL2IM_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                return (src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16 || src0_type == GGML_TYPE_BF16) &&
                    op->type == src0_type &&
                    ggml_is_contiguous(op->src[0]) &&
                    ggml_is_contiguous(op);
            }
        case GGML_OP_SILU_BACK:
            return ggml_is_contiguous(op->src[0]) && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_NORM:
        case GGML_OP_L2_NORM:
            return op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_RMS_NORM:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16) && op->type == op->src[0]->type &&
                   ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_RMS_NORM_BACK:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0]);
        case GGML_OP_ADD_ID:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_LOG:
            return true;
        case GGML_OP_SCALE:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16) && op->type == op->src[0]->type &&
                   ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_CLAMP:
            return ggml_is_contiguous_rows(op->src[0]) && (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16);
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            if (op->src[0]->type == GGML_TYPE_BF16 || op->src[1]->type == GGML_TYPE_BF16 || op->type == GGML_TYPE_BF16) {
                return op->src[0]->type == GGML_TYPE_BF16 && op->type == GGML_TYPE_BF16 &&
                    (op->src[1]->type == GGML_TYPE_BF16 || op->src[1]->type == GGML_TYPE_F32);
            }
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) &&
                   (op->src[1]->type == GGML_TYPE_F32 || op->src[1]->type == GGML_TYPE_F16) &&
                   (op->type         == GGML_TYPE_F32 || op->type         == GGML_TYPE_F16);
        case GGML_OP_SSM_SCAN: {
            // every input except ids is read as F32
            for (int i = 0; i < 6; ++i) {
                if (op->src[i]->type != GGML_TYPE_F32) {
                    return false;
                }
            }
            const int32_t K = ggml_get_op_params_i32(op, 0);

            if (op->src[3]->ne[0] == 1) {
                // Mamba2
                // (kernel only supports (d_state == 64 || d_state == 96 || d_state == 128 || d_state == 256) && d_head % 16 == 0)
                const int64_t d_state = op->src[0]->ne[0];
                return (d_state == 64 || d_state == 96 || d_state == 128 || d_state == 256) && op->src[0]->ne[1] % 16 == 0;
            } else {
                if (K > 1) {
                    return false;
                }

                // Mamba
                // (kernel only supports d_state == 16, d_head == 1, n_head % 128 == 0, n_group == 1)
                return op->src[0]->ne[0] == 16 && op->src[0]->ne[1] == 1 && op->src[0]->ne[2] % 128 == 0 && op->src[4]->ne[1] == 1;
            }
        }
        case GGML_OP_SSM_CONV: {
            if (op->src[2] != nullptr) {
                // state form (ggml_ssm_conv_state): reads x and past in place, writes the state cells
                const bool hist = op->src[3] != nullptr;
                return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                       op->src[2]->type == GGML_TYPE_F32 && op->src[4]->type == GGML_TYPE_F32 &&
                       op->type == GGML_TYPE_F32 &&
                       (!hist || op->src[3]->type == GGML_TYPE_I32) &&
                       op->src[0]->nb[0] == sizeof(float) && op->src[1]->nb[0] == sizeof(float) &&
                       op->src[2]->nb[0] == sizeof(float) && op->src[4]->nb[0] == sizeof(float) &&
                       op->src[1]->ne[0] >= 2 && op->src[1]->ne[0] <= 8 && ggml_is_contiguous(op);
            }
            // assumes d_inner % threads == 0
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16) && op->type == op->src[0]->type &&
                op->src[1]->type == GGML_TYPE_F32 && op->src[0]->ne[1] % 128 == 0;
        }
        case GGML_OP_CONT:
            return true;
        case GGML_OP_SOFT_MAX:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_SOFT_MAX_BACK: {
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) op->op_params + 1, sizeof(float));
            return max_bias == 0.0f && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        }
        case GGML_OP_ROLL:
            if(op->src[0]->type == GGML_TYPE_F32) {
                return true;
            }
            return false;
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK: {
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_BF16) &&
                   op->type == op->src[0]->type &&
                   op->src[0]->nb[0] == ggml_type_size(op->src[0]->type) && ggml_is_contiguous_2(op->src[0]);
        }
        case GGML_OP_IM2COL:
        case GGML_OP_IM2COL_3D:
            return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16) && op->src[1]->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[1]);
        case GGML_OP_CONV_2D:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) && op->src[1]->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]);
        case GGML_OP_CONV_3D:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) &&
                   op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) && ggml_is_contiguous(op);
        case GGML_OP_CONV_2D_DW:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) &&
                   op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_CONV_TRANSPOSE_2D:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_POOL_1D:
        case GGML_OP_POOL_2D:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_ACC:
            // TODO: extend support like so:
            //return ggml_is_contiguous_rows(op->src[0]) && ggml_is_contiguous_rows(op->src[1]);
            return ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]);
        case GGML_OP_SUM:
            return op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguously_allocated(op->src[0]);
        case GGML_OP_TOP_K:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[0]->ne[0] <= INT_MAX;
        case GGML_OP_ARGSORT:
            if (op->src[0]->type != GGML_TYPE_F32) {
                return false;
            }
#ifndef GGML_CUDA_USE_CUB
            // bitonic path: the row padded to a power of 2 must fit in an int
            return op->src[0]->ne[0] <= (1 << 30);
#else
            return op->src[0]->ne[0] <= INT_MAX;
#endif
        case GGML_OP_SUM_ROWS:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_MEAN:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_GROUP_NORM:
            return op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0]);
        case GGML_OP_PAD:
        case GGML_OP_TIMESTEP_EMBEDDING:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_UPSCALE:
        case GGML_OP_PAD_REFLECT_1D:
        case GGML_OP_ARANGE:
            return true;
        case GGML_OP_LEAKY_RELU:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) && ggml_is_contiguous(op->src[0]);
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_RWKV_WKV7:
        case GGML_OP_CROSS_ENTROPY_LOSS:
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
        case GGML_OP_OPT_STEP_ADAMW:
        case GGML_OP_OPT_STEP_SGD:
            // the kernels read every input as F32
            for (int i = 0; i < GGML_MAX_SRC && op->src[i]; ++i) {
                if (op->src[i]->type != GGML_TYPE_F32) {
                    return false;
                }
            }
            return true;
        case GGML_OP_GATED_DELTA_NET:
            return ggml_are_same_stride(op->src[0], op->src[1]);
        case GGML_OP_DSV4_HC_COMB:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_PRE:
            return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_BF16) &&
                op->src[0]->type == op->type && op->src[1]->type == op->type;
        case GGML_OP_DSV4_HC_POST:
            return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_BF16) &&
                op->src[0]->type == op->type && op->src[1]->type == op->type && op->src[2]->type == op->type &&
                (op->src[3] == nullptr || op->src[3]->type == op->type);
        case GGML_OP_DSV4_HC_READ:
            {
                // the activation is f32; a weight tensor is fine as f32 or as any type with a to-fp32 path
                // (f32 itself has none, it needs none)
                const auto weight_ok = [](enum ggml_type t) {
                    return t == GGML_TYPE_F32 || ggml_get_to_fp32_cuda(t) != nullptr;
                };
                return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                    weight_ok(op->src[1]->type) && weight_ok(op->src[2]->type);
            }
        case GGML_OP_FLASH_ATTN_EXT:
            // Q is read as F32 (a BF16 Q is not supported yet)
            return op->src[0]->type == GGML_TYPE_F32 && ggml_cuda_flash_attn_ext_supported(dev_ctx->device, op);
        case GGML_OP_FILL:
            // BF16 is needed by the generic reduction of BF16 partial sums in the meta backend (the NCCL path takes F32 only)
            return op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_BF16;
        case GGML_OP_CUMSUM:
            // only F32 is implemented, and rows must be contiguous (same as the CPU implementation)
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                op->src[0]->nb[0] == ggml_type_size(op->src[0]->type) && op->nb[0] == ggml_type_size(op->type);
        case GGML_OP_TRI:
            return true;
        case GGML_OP_DIAG:
            return op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16;
        case GGML_OP_SOLVE_TRI:
            return true;
        case GGML_OP_LIGHTNING_INDEXER:
            return ggml_cuda_lightning_indexer_supported(dev_ctx->device, op);
        case GGML_OP_TOP_K_MASK:
            return op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32;
        case GGML_OP_LIM_MASK:
            return (op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32) && op->src[0]->type == GGML_TYPE_I32;
        case GGML_OP_MOE_ROUTE:
            return op->src[0]->type == GGML_TYPE_I32 && op->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0]) &&
                op->src[1]->ne[0] <= 32*1024;
        case GGML_OP_CUSTOM:
            return ggml_cuda_internal_op_supported(op);
        case GGML_OP_SLEEP:
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA) || defined(GGML_USE_HGGC)
            return false;
#else
            return true;
#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA) || defined(GGML_USE_HGGC)

        default:
            return false;
    }
}

static bool ggml_backend_cuda_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;
    const bool integrated = ggml_cuda_info().devices[dev_ctx->device].integrated;
    return (ggml_backend_buft_is_cuda(buft) && buft->device == dev) || (integrated && ggml_backend_buft_is_cuda_host(buft));
}

static int64_t get_op_batch_size(const ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_GET_ROWS:
            return 0;
        case GGML_OP_MUL_MAT:
            return op->ne[1];
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
            return op->ne[2];
        default:
            return ggml_nrows(op);
    }
}

static bool ggml_backend_cuda_device_offload_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    return get_op_batch_size(op) >= dev_ctx->op_offload_min_batch_size;
}

static ggml_backend_event_t ggml_backend_cuda_device_event_new(ggml_backend_dev_t dev) {
#ifdef GGML_CUDA_NO_PEER_COPY
    GGML_UNUSED(dev);
    return nullptr;
#else
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *)dev->context;

    ggml_cuda_set_device(dev_ctx->device);

    cudaEvent_t event;
    CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));

    return new ggml_backend_event {
        /* .device  = */ dev,
        /* .context = */ event,
    };
#endif
}

static void ggml_backend_cuda_device_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);

    CUDA_CHECK(cudaEventDestroy((cudaEvent_t)event->context));
    delete event;
}

static void ggml_backend_cuda_device_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);
    CUDA_CHECK(cudaEventSynchronize((cudaEvent_t)event->context));
}

static const ggml_backend_device_i ggml_backend_cuda_device_interface = {
    /* .get_name                = */ ggml_backend_cuda_device_get_name,
    /* .get_description         = */ ggml_backend_cuda_device_get_description,
    /* .get_memory              = */ ggml_backend_cuda_device_get_memory,
    /* .get_type                = */ ggml_backend_cuda_device_get_type,
    /* .get_props               = */ ggml_backend_cuda_device_get_props,
    /* .init_backend            = */ ggml_backend_cuda_device_init_backend,
    /* .get_buffer_type         = */ ggml_backend_cuda_device_get_buffer_type,
    /* .get_host_buffer_type    = */ ggml_backend_cuda_device_get_host_buffer_type,
    /* .buffer_from_host_ptr    = */ NULL,
    /* .supports_op             = */ ggml_backend_cuda_device_supports_op,
    /* .supports_buft           = */ ggml_backend_cuda_device_supports_buft,
    /* .offload_op              = */ ggml_backend_cuda_device_offload_op,
    /* .event_new               = */ ggml_backend_cuda_device_event_new,
    /* .event_free              = */ ggml_backend_cuda_device_event_free,
    /* .event_synchronize       = */ ggml_backend_cuda_device_event_synchronize,
};

// backend reg

struct ggml_backend_cuda_reg_context {
    std::vector<ggml_backend_dev_t> devices;
};

static const char * ggml_backend_cuda_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return GGML_CUDA_NAME;
}

static size_t ggml_backend_cuda_reg_get_device_count(ggml_backend_reg_t reg) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    return ctx->devices.size();
}

static ggml_backend_dev_t ggml_backend_cuda_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    GGML_ASSERT(index < ctx->devices.size());
    return ctx->devices[index];
}

static ggml_backend_feature * ggml_backend_cuda_get_features(ggml_backend_reg_t reg) {
    static std::vector<ggml_backend_feature> features = []() {
        std::vector<ggml_backend_feature> features;
    #define _STRINGIFY(...) #__VA_ARGS__
    #define STRINGIFY(...) _STRINGIFY(__VA_ARGS__)

    #ifdef __CUDA_ARCH_LIST__
        features.push_back({ "ARCHS", STRINGIFY(__CUDA_ARCH_LIST__) });
    #endif

    #ifdef GGML_CUDA_FORCE_MMQ
        features.push_back({ "FORCE_MMQ", "1" });
    #endif

    #ifdef GGML_CUDA_FORCE_CUBLAS
        features.push_back({ "FORCE_CUBLAS", "1" });
    #endif

    #ifndef GGML_USE_VMM
        features.push_back({ "NO_VMM", "1" });
    #endif

    #ifdef GGML_CUDA_NO_PEER_COPY
        features.push_back({ "NO_PEER_COPY", "1" });
    #endif

    #ifdef GGML_CUDA_USE_GRAPHS
        features.push_back({ "USE_GRAPHS", "1" });
    #endif

    #ifdef GGML_CUDA_FA_QUANTS
        features.push_back({ "FA_QUANTS", GGML_CUDA_FA_QUANTS });
    #endif

    {
        const auto & info = ggml_cuda_info();
        bool has_fp8 = false;
        bool has_fp4 = false;
        for (int id = 0; id < info.device_count; ++id) {
            has_fp8 |= fp8_mma_hardware_available(info.devices[id].cc);
            has_fp4 |= blackwell_mma_available(info.devices[id].cc);
            if (has_fp8 && has_fp4) {
                break;
            }
        }
        if (has_fp8) {
            features.push_back({ "NATIVE_FP8", "1"});
        }
        if (has_fp4) {
            features.push_back({ "BLACKWELL_NATIVE_FP4", "1"});
        }
    }

    #undef _STRINGIFY
    #undef STRINGIFY

        features.push_back({ nullptr, nullptr });

        return features;
    }();

    return features.data();

    GGML_UNUSED(reg);
}

// a context that only runs small batches (a DSpark draft) keeps its skinny F32 matmuls off cuBLAS, see mm.cu
static void ggml_backend_cuda_f32_skinny_mmvf(ggml_backend_t backend, bool on) {
    if (backend != nullptr && ggml_backend_is_cuda(backend)) {
        ((ggml_backend_cuda_context *) backend->context)->f32_skinny_mmvf = on;
    }
}

#ifdef USE_CUDA_GRAPH
// for the tests: the executable graphs the context of this backend holds
static size_t ggml_backend_cuda_captured_graph_count(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    std::lock_guard<std::mutex> lock(ggml_cuda_lock);
    size_t n = 0;
    for (const auto & [key, graph] : cuda_ctx->cuda_graphs) {
        n += graph->instances.size();
    }
    return n;
}
#endif // USE_CUDA_GRAPH

static void * ggml_backend_cuda_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_UNUSED(reg);
#ifdef USE_CUDA_GRAPH
    if (strcmp(name, "ggml_backend_cuda_captured_graph_count") == 0) {
        return (void *)ggml_backend_cuda_captured_graph_count;
    }
#endif
    if (strcmp(name, "ggml_backend_f32_skinny_mmvf") == 0) {
        return (void *)ggml_backend_cuda_f32_skinny_mmvf;
    }
    if (strcmp(name, "ggml_backend_comm_init") == 0) {
        return (void *)ggml_backend_cuda_comm_init;
    }
    if (strcmp(name, "ggml_backend_comm_free") == 0) {
        return (void *)ggml_backend_cuda_comm_free;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_tensor") == 0) {
        return (void *)ggml_backend_cuda_comm_allreduce_tensor;
    }
#ifdef GGML_USE_NCCL
    if (strcmp(name, "ggml_backend_comm_init_rank") == 0) {
        return (void *)ggml_backend_cuda_comm_init_rank;
    }
#endif // GGML_USE_NCCL
    if (strcmp(name, "ggml_backend_register_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_register_host_buffer;
    }
    if (strcmp(name, "ggml_backend_unregister_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_unregister_host_buffer;
    }
    if (strcmp(name, "ggml_backend_pin_host_buffer") == 0) {
        return (void *)ggml_cuda_pin_host;
    }
    if (strcmp(name, "ggml_backend_unpin_host_buffer") == 0) {
        return (void *)ggml_cuda_unpin_host;
    }
    if (strcmp(name, "ggml_backend_get_features") == 0) {
        return (void *)ggml_backend_cuda_get_features;
    }
    if (strcmp(name, "ggml_backend_cuda_runtime_bytes") == 0) {
        return (void *)ggml_cuda_runtime_bytes;
    }
    return nullptr;
}

static const ggml_backend_reg_i ggml_backend_cuda_reg_interface = {
    /* .get_name          = */ ggml_backend_cuda_reg_get_name,
    /* .get_device_count  = */ ggml_backend_cuda_reg_get_device_count,
    /* .get_device        = */ ggml_backend_cuda_reg_get_device,
    /* .get_proc_address  = */ ggml_backend_cuda_reg_get_proc_address,
};

// backend registry
ggml_backend_reg_t ggml_backend_cuda_reg() {
    static ggml_backend_reg reg;
    static bool initialized = false;

    {
        static std::mutex mutex;
        std::lock_guard<std::mutex> lock(mutex);
        if (!initialized) {
            ggml_backend_cuda_reg_context * ctx = new ggml_backend_cuda_reg_context;
            const int min_batch_size = ggml_cuda_op_offload_min_batch();

            const ggml_cuda_device_info & info = ggml_cuda_info();
            const bool virtual_devices = info.device_count > info.physical_device_count;

            for (int i = 0; i < info.device_count; i++) {
                const int physical_id = info.devices[i].physical_device;

                ggml_backend_cuda_device_context * dev_ctx = new ggml_backend_cuda_device_context;
                dev_ctx->device = i;
                dev_ctx->name = GGML_CUDA_NAME + std::to_string(i);
                dev_ctx->description = ggml_cuda_device_description(i);

                char pci_bus_id[32] = {};
                CUDA_CHECK(cudaDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), physical_id));
                dev_ctx->pci_bus_id = pci_bus_id;
                if (virtual_devices) {
                    // make the pci bus id unique for virtual devices
                    dev_ctx->pci_bus_id += "-v" + std::to_string(i);
                }
                for (char & c : dev_ctx->pci_bus_id) {
                    c = std::tolower(c);
                }
                dev_ctx->op_offload_min_batch_size = min_batch_size;

                ggml_backend_dev_t dev = new ggml_backend_device {
                    /* .iface   = */ ggml_backend_cuda_device_interface,
                    /* .reg     = */ &reg,
                    /* .context = */ dev_ctx
                };
                ctx->devices.push_back(dev);
            }

            reg = ggml_backend_reg {
                /* .api_version = */ GGML_BACKEND_API_VERSION,
                /* .iface       = */ ggml_backend_cuda_reg_interface,
                /* .context     = */ ctx
            };
        }

        initialized = true;
    }

    return &reg;
}

ggml_backend_t ggml_backend_cuda_init(int device) {
    if (device < 0 || device >= ggml_backend_cuda_get_device_count()) {
        GGML_LOG_ERROR("%s: invalid device %d\n", __func__, device);
        return nullptr;
    }

    ggml_backend_cuda_context * ctx = new ggml_backend_cuda_context(device);
    if (ctx == nullptr) {
        GGML_LOG_ERROR("%s: failed to allocate context\n", __func__);
        return nullptr;
    }

    // GGML_CUDA_CUBLAS_EARLY=1: create the cuBLAS handle and workspace now, while the card has memory; created on
    // the first cuBLAS matmul, a draft context's handle failed once the KV pool and the target filled the card
    if (ggml_cuda_env_flag("GGML_CUDA_CUBLAS_EARLY")) {
        ctx->cublas_handle();
    }

    ggml_backend_t cuda_backend = new ggml_backend {
        /* .guid    = */ ggml_backend_cuda_guid(),
        /* .iface   = */ ggml_backend_cuda_interface,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), device),
        /* .context = */ ctx,
    };

    return cuda_backend;
}

GGML_BACKEND_DL_IMPL(ggml_backend_cuda_reg)

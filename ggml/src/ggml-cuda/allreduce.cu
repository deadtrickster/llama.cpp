#include "common-context.cuh"
#include "common-math.cuh"
#include "allreduce.cuh"

#if !defined(GGML_USE_MUSA)

#include "convert.cuh"
#include "ggml-impl.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <vector>

// ---------------------------------------------------------------------------
// AllReduce for tensor-parallel inference across two GPUs (CUDA or
// ROCm/HIP).
//
// Provides an in-place sum reduction over matching tensors on two GPUs
// in the same process.  Used by the tensor-split path alongside NCCL;
// targets setups without NVLink/xGMI, where data is exchanged between the
// GPUs by staging it through pinned host memory over PCIe.
//
// Two reduction strategies are selected per call by tensor size:
//
//   * Chunked kernel path (small reductions): a single CUDA kernel both
//     stages data through pinned host memory and performs the local sum.
//     Cross-GPU synchronization happens *inside the kernel* (busy-wait on
//     a host-memory flag), which keeps launch overhead low for the
//     latency-sensitive token-generation case.
//
//   * Copy-engine path (large reductions): the transfer is split into
//     D2H + H2D cudaMemcpyAsync chunks driven by the GPU's copy engine,
//     followed by a small device-side add kernel.  Cross-GPU
//     synchronization happens *outside the kernel*, via CUDA events
//     between streams.  This keeps the compute engine free while large
//     transfers are in flight, which matters for prefill-sized tensors.
//     Reductions larger than the per-call inner cap are processed by an
//     outer chunker that issues sequential inner calls.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Cross-GPU signal mechanism
//
// One int per (slot, rank) pair in pinned host memory.  Each AR call writes a
// strictly increasing token (= the AR call number) into its own arrival int.
// The peer spins until its read of the other's arrival int equals the token
// it expects for this call -- a mismatch means the peer hasn't arrived yet.
// Tokens never repeat over realistic call rates (32-bit int wraps in tens of
// days at thousands of ARs/sec), so arrival ints don't need to be reset
// between calls; we initialize once at pipeline init and let the values
// accumulate.
//
// There is exactly one writer (the owning GPU) and one reader (the peer), so
// we don't need atomics.  A volatile store paired with __threadfence_system()
// provides the release ordering that makes the D2H writes visible system-wide
// before the arrival token is observed.
//
// atomicAdd_system() requires hostNativeAtomicSupported, which is unavailable
// on PCIe-attached consumer GPUs without NVLink, so the volatile path is the
// portable choice.
// ---------------------------------------------------------------------------

static __device__ __forceinline__ void ggml_cuda_ar_signal_set(int * p, int token) {
    *(volatile int *)p = token;
}
static __device__ __forceinline__ int ggml_cuda_ar_signal_get(const int * p) {
    return *(const volatile int *)p;
}

// [ar-timeout] a clock for the spin's deadline: ns on NVIDIA, the wall clock's ticks on AMD (the host converts)
static __device__ __forceinline__ uint64_t ggml_cuda_ar_ticks() {
#if defined(GGML_USE_HIP)
    return (uint64_t) wall_clock64();
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
#else
    return 0;
#endif // defined(GGML_USE_HIP)
}

// Byte spacing between adjacent arrival ints.  64 bytes (one cache line)
// ensures each GPU/block's arrival slot lives on its own line, preventing
// false-sharing stalls on the polling GPU.
static constexpr size_t GGML_CUDA_AR_ARRIVAL_STRIDE = 64;

// Number of blocks the chunked kernel launches with.  Each block stripes a
// disjoint slice of the data and synchronizes through its own arrival-token
// slot so multiple SMs can pump PCIe stores in parallel.
static constexpr int GGML_CUDA_AR_KERNEL_BLOCKS = 8;

// ---------------------------------------------------------------------------
// Chunked kernel AllReduce -- 2 GPUs, supports float, half, and bfloat16.
//
// Both GPUs run this kernel simultaneously on independent streams.  sendbuf
// and recvbuf live in T_dst (the caller's tensor type); host_mine / host_other
// carry data in T_wire (the on-wire type, possibly narrower than T_dst -- e.g.
// T_dst=F32 with T_wire=BF16 halves the bytes pushed across PCIe).  When
// T_dst == T_wire the casts below are no-ops.
//
// Each GPU runs three phases:
//
//   Phase 1 (all threads): cast sendbuf (T_dst) -> T_wire and store as
//                          single-instruction-width vectors into host_mine.
//                          __threadfence_system() commits these writes to host
//                          memory.
//   Phase 2 (thread 0):    write token to arrival_mine; spin until
//                          arrival_other == token.
//   Phase 3 (all threads): read T_wire vectors from host_other, cast
//                          each element to T_dst, and sum with the local
//                          sendbuf value (also rounded through T_wire so that
//                          both GPUs truncate identically -- this guarantees
//                          bit-equivalent results across the two devices).
//
// Multi-block: blocks stripe vectors across (gridDim.x * blockDim.x) global
// threads to keep multiple SMs issuing PCIe stores in parallel.  Each block
// has its own arrival-token slot (offset by blockIdx.x * ARRIVAL_STRIDE);
// thread 0 of each block signals/spins on that slot independently of other
// blocks.  Tail elements (the leftover < ELEMS_PER_VEC at the end) are
// handled only by block 0 to avoid cross-block writes to the same slots.
// ---------------------------------------------------------------------------
template <typename T_dst, typename T_wire>
static __global__ void ggml_cuda_ar_kernel(
        const T_dst  *              sendbuf,
        T_dst        *              recvbuf,
        T_wire       * __restrict__ host_mine,
        const T_wire * __restrict__ host_other,
        int                         count,
        int *                       arrival_mine,
        int *                       arrival_other,
        int                         token,
        int *                       abort_word,
        uint64_t                    timeout_ticks) {

    // Vector unit for the wire type, sized to the arch's widest single-instruction
    // copy (16 B on Volta+).  Each phase-1 iter writes one vector to host memory;
    // each phase-3 iter reads one and produces ELEMS_PER_VEC sums.
    constexpr int ELEMS_PER_VEC = ggml_cuda_get_max_cpy_bytes() / sizeof(T_wire);
    constexpr int ARRIVAL_INTS  = (int)(GGML_CUDA_AR_ARRIVAL_STRIDE / sizeof(int));

    const int tid       = threadIdx.x;
    const int nt        = blockDim.x;
    const int bid       = blockIdx.x;
    const int gtid      = bid * nt + tid;
    const int gnt       = gridDim.x * nt;
    const int count_vec = count / ELEMS_PER_VEC;
    const int tail      = count_vec * ELEMS_PER_VEC;

    // Phase 1: cast sendbuf (T_dst) -> host_mine (T_wire) and store as vectors.
    {
        for (int i = gtid; i < count_vec; i += gnt) {
            const int off = i * ELEMS_PER_VEC;
            T_wire wire[ELEMS_PER_VEC];
            #pragma unroll
            for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                wire[k] = ggml_cuda_cast<T_wire>(sendbuf[off + k]);
            }
            ggml_cuda_memcpy_1<sizeof(wire)>(&host_mine[off], wire);
        }
        if (bid == 0 && tid < count - tail) {
            host_mine[tail + tid] = ggml_cuda_cast<T_wire>(sendbuf[tail + tid]);
        }
    }

    // Commit this block's host writes before signalling.
    __threadfence_system();
    __syncthreads();

    // Phase 2: thread 0 of each block signals on its own arrival slot, then
    // spins for the matching slot from peer.  Per-block tokens mean blocks
    // proceed independently -- no inter-block barrier needed.
    if (tid == 0) {
        int       * my_slot    = arrival_mine  + bid * ARRIVAL_INTS;
        const int * other_slot = arrival_other + bid * ARRIVAL_INTS;

        ggml_cuda_ar_signal_set(my_slot, token);
        __threadfence_system(); // make our signal visible system-wide

        // [ar-timeout] a peer that never arrives ends the wait at the deadline, and the abort word ends every other
        // wait of the pair at once; the sums of this call are then wrong and the host resets the pair
        const uint64_t t0 = timeout_ticks ? ggml_cuda_ar_ticks() : 0;
        uint32_t spins = 0;
        while (ggml_cuda_ar_signal_get(other_slot) != token) {
#ifdef GGML_USE_HIP
            // Equals ~100ns at 2500 MHz (sleeps for n * [1,64] clock cycles)
            __builtin_amdgcn_s_sleep(4);
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
            __nanosleep(100);
#else
            NO_DEVICE_CODE;
#endif // GGML_USE_HIP
            if (timeout_ticks && (++spins & 255u) == 0u &&
                    (ggml_cuda_ar_signal_get(abort_word) != 0 || ggml_cuda_ar_ticks() - t0 > timeout_ticks)) {
                ggml_cuda_ar_signal_set(abort_word, 1);
                __threadfence_system();
                break;
            }
        }
    }

    __syncthreads();

    // Acquire peer's host_other writes (this block's stripe of them).
    __threadfence_system();

    // Phase 3: read peer's T_wire vector, cast both sides through T_wire for
    // bit-equivalence, sum in T_dst precision, and write back to recvbuf.
    {
        for (int i = gtid; i < count_vec; i += gnt) {
            const int off = i * ELEMS_PER_VEC;
            T_wire wire[ELEMS_PER_VEC];
            ggml_cuda_memcpy_1<sizeof(wire)>(wire, &host_other[off]);
            #pragma unroll
            for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                const T_wire d_low = ggml_cuda_cast<T_wire>(sendbuf[off + k]);
                recvbuf[off + k] = ggml_cuda_cast<T_dst>(
                    ggml_cuda_cast<float>(d_low) + ggml_cuda_cast<float>(wire[k]));
            }
        }
        if (bid == 0 && tid < count - tail) {
            const T_wire d_low = ggml_cuda_cast<T_wire>(sendbuf[tail + tid]);
            recvbuf[tail + tid] = ggml_cuda_cast<T_dst>(
                ggml_cuda_cast<float>(d_low) +
                ggml_cuda_cast<float>(host_other[tail + tid]));
        }
    }
}

// Combined load-convert-add kernel.  The peer's contribution arrives as T_src
// (which may be a lower-precision type than T_dst when the BF16 round-trip is
// active).  For bit-equivalence between the two GPUs, dst is first rounded
// through T_src's precision via ggml_cuda_cast -- peer already truncated its
// own value the same way before sending -- so both sides perform identical
// arithmetic.  When T_dst == T_src the round-trip cast is a no-op.
template <typename T_dst, typename T_src>
static __global__ void ggml_cuda_ar_add_kernel(
        T_dst       * __restrict__ dst,
        const T_src * __restrict__ src,
        int count) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int nt  = gridDim.x * blockDim.x;
    for (int i = tid; i < count; i += nt) {
        const T_src d_low = ggml_cuda_cast<T_src>(dst[i]);
        dst[i] = ggml_cuda_cast<T_dst>(
            ggml_cuda_cast<float>(d_low) + ggml_cuda_cast<float>(src[i]));
    }
}

// ---------------------------------------------------------------------------
// Pipeline structure
// ---------------------------------------------------------------------------

// Number of slots in the event / arrival ring.  Two slots is sufficient:
// lockstep guarantees the two GPUs are at most one AR (or chunk) apart, so
// slot[N%2] is always safe to reuse -- peer has already consumed slot[N%2]
// from AR N-2 by the time we get to AR N.  acquire_slot's
// cudaEventSynchronize on ev.ker for both devices makes that consumption
// explicit before we overwrite host_buf[slot] for the new AR.
static constexpr int GGML_CUDA_AR_POOL_SIZE = 2;

// Maximum chunk size (bytes per GPU) handled by one chunked kernel launch.
// Larger tensors are reduced by issuing multiple chunked launches.
static constexpr size_t GGML_CUDA_AR_MAX_BYTES = 1024 * 1024; // 1 MB

// Copy-engine path: largest tensor accepted on this path; sets host_large /
// dev_tmp allocation size.
static constexpr size_t GGML_CUDA_AR_COPY_MAX_BYTES = 32 * 1024 * 1024; // 32 MB

// AR wire size at which the copy-engine path takes over from the chunked-
// kernel path.  Override via GGML_CUDA_AR_COPY_THRESHOLD.
static constexpr size_t GGML_CUDA_AR_COPY_THRESHOLD_DEFAULT = 1024 * 1024; // 1 MB
// Per-call CE chunk-size heuristic: chunk_bytes = clamp(nbytes / 4, MIN, MAX).
// The /4 keeps ~4 chunks in flight at any moment (good D2H/H2D overlap with
// the peer); the clamps cover the cases where nbytes/4 is too small (per-
// memcpy fixed cost dominates) or too large (chunk-level pipelining stalls).
// Env var GGML_CUDA_AR_COPY_CHUNK_BYTES can override with a fixed value.
static constexpr size_t GGML_CUDA_AR_COPY_CHUNK_BYTES_HEURISTIC_MIN = 512 * 1024;       // 512 KB
static constexpr size_t GGML_CUDA_AR_COPY_CHUNK_BYTES_HEURISTIC_MAX = 2 * 1024 * 1024;  // 2 MB
// Absolute floor that an env-var override is allowed to set; this caps the
// per-slot copy-event array.  256 KB -> up to 128 chunks per 32 MB tensor.
static constexpr size_t GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN = 256 * 1024;
static constexpr int GGML_CUDA_AR_COPY_MAX_CHUNKS =
    static_cast<int>((GGML_CUDA_AR_COPY_MAX_BYTES + GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN - 1) /
                    GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN);

struct ggml_cuda_ar_event_slot {
    cudaEvent_t app = nullptr;  // upstream computation complete
    cudaEvent_t cpy[GGML_CUDA_AR_COPY_MAX_CHUNKS] = {};  // copy-engine D2H chunks complete
    cudaEvent_t h2d = nullptr;  // copy-engine H2Ds complete (handoff AR stream -> compute stream)
    cudaEvent_t ker = nullptr;  // AllReduce kernel complete
};

// Mapped pinned host allocation: cudaHostAlloc + cudaHostGetDevicePointer
// in one place, with the host handle preserved for cudaFreeHost.  Used where
// the CPU never touches the buffer -- only the device reads/writes via the
// mapped device pointer.  Required on systems where cudaDevAttrCanUseHost-
// PointerForRegisteredMem is 0 and the host pointer can't be used as a
// device pointer.
struct ggml_cuda_ar_host_mapping {
    uint8_t * host = nullptr;   // cudaFreeHost handle; also the H-side ptr for cudaMemcpyAsync
    uint8_t * dev  = nullptr;   // device-side pointer for kernels / cudaMemset

    cudaError_t alloc(size_t bytes) {
        cudaError_t rc = cudaHostAlloc(reinterpret_cast<void **>(&host), bytes,
                                       cudaHostAllocPortable | cudaHostAllocMapped);
        if (rc != cudaSuccess) {
            host = nullptr;
            return rc;
        }
        rc = cudaHostGetDevicePointer(reinterpret_cast<void **>(&dev), host, 0);
        if (rc != cudaSuccess) {
            CUDA_CHECK(cudaFreeHost(host));
            host = nullptr;
            dev  = nullptr;
        }
        return rc;
    }

    void free() {
        if (host) {
            CUDA_CHECK(cudaFreeHost(host));
            host = nullptr;
            dev  = nullptr;
        }
    }
};

struct ggml_cuda_ar_pipeline {
    int      n_devices;
    int      devices[GGML_CUDA_MAX_DEVICES];
    size_t   buf_bytes;    // bytes per device in host_buf[]
    size_t   copy_bytes;   // bytes per device in host_large[] / dev_tmp[]
    size_t   copy_threshold;
    size_t   copy_chunk_bytes;
    size_t   bf16_threshold; // tensors >= this size (bytes) are reduced via FP32->BF16 round-trip; 0 disables
    uint64_t call_count;

    // Per-device resources.
    ggml_cuda_ar_host_mapping host_buf[GGML_CUDA_MAX_DEVICES];   // pinned staging (chunked kernel)
    // GGML_CUDA_AR_PEER_WIRE=1: the chunked kernel's wire is the peer's own device memory (written over
    // the PCIe BAR) instead of pinned host memory, so neither side stages a round trip through the host.
    // peer_buf[i] is allocated on device i and read by device i; the peer writes into it.
    char *                    peer_buf[GGML_CUDA_MAX_DEVICES] = {};
    bool                      peer_wire = false;
    ggml_cuda_ar_host_mapping host_large[GGML_CUDA_MAX_DEVICES]; // pinned staging (copy-engine)
    char *                    dev_tmp[GGML_CUDA_MAX_DEVICES];    // device scratch for copy-engine path
    cudaStream_t             streams[GGML_CUDA_MAX_DEVICES];   // non-blocking
    ggml_cuda_ar_event_slot  ev_pool[GGML_CUDA_MAX_DEVICES][GGML_CUDA_AR_POOL_SIZE];

    // Copy-engine: per-device "I finished reading my peer's host_large"
    // event.  Indexed by RECORDER device.  Recorded same-device on streams[i]
    // after stage 2's last H2D from host_large[peer].  Waited cross-device
    // by peer's stage-1 stream before the next AR overwrites host_large[peer].
    cudaEvent_t              host_large_read_done[GGML_CUDA_MAX_DEVICES];
    bool                     host_large_read_done_valid;

    // Copy-engine: per-device "my add_kernel is done with dev_tmp" event.
    // Recorded on the compute stream after each add_kernel; the AR stream
    // waits on it before the next copy_impl's H2D overwrites dev_tmp.  Lets us
    // single-buffer dev_tmp despite add_kernel running on a separate stream.
    cudaEvent_t              dev_tmp_kernel_done[GGML_CUDA_MAX_DEVICES];
    bool                     dev_tmp_kernel_done_valid;

    // Arrival ring: ARRIVAL_STRIDE bytes between adjacent ints.  Mapped pinned
    // memory; CPU never reads/writes -- only the kernel and cudaMemset.
    // Use ggml_cuda_ar_arrival_ptr() to index.
    ggml_cuda_ar_host_mapping arrival;

    // [ar-timeout] GGML_CUDA_AR_TIMEOUT_MS: the spin's deadline per device in its clock's ticks (0 = no deadline),
    // the abort word both devices and the host read, and the resets so far
    ggml_cuda_ar_host_mapping abort_word;
    uint64_t                  timeout_ticks[GGML_CUDA_MAX_DEVICES];
    uint64_t                  hc_timeout_ticks[GGML_CUDA_MAX_DEVICES]; // the fused HC-post-AR kernel's spin deadline
    uint64_t                  timeout_ms;
    uint64_t                  n_timeouts;
};

// Base pointer for the (slot, rank) per-block token block.  The kernel adds
// blockIdx.x * (ARRIVAL_STRIDE/sizeof(int)) internally to land on its own slot.
static int * ggml_cuda_ar_arrival_ptr(const ggml_cuda_ar_pipeline * p, int slot, int rank) {
    const size_t offset = ((size_t)slot * p->n_devices + rank) *
                          GGML_CUDA_AR_KERNEL_BLOCKS * GGML_CUDA_AR_ARRIVAL_STRIDE;
    return reinterpret_cast<int *>(p->arrival.dev + offset);
}

static uint64_t ggml_cuda_ar_env_u64(const char * name, uint64_t default_value) {
    const char * value = getenv(name);
    if (value == nullptr || value[0] == '\0') {
        return default_value;
    }

    char * end = nullptr;
    const unsigned long long parsed = strtoull(value, &end, 10);
    return end != value ? (uint64_t) parsed : default_value;
}

struct ggml_cuda_ar_slot_info {
    int slot;
    int token;
};

// wait=false: the host does not wait for the previous use of this slot. Safe for the chunked-kernel path: a
// kernel's phase 1 writes the peer's slot, and it runs after this rank's own previous kernel, which only passed its
// spin once the peer's matching kernel had reached phase 2 -- so the peer's read of that slot is already done.
// The wait is what costs the host a round trip per reduction (2 syncs, tens of us, 80 reductions a pass).
static ggml_cuda_ar_slot_info ggml_cuda_ar_acquire_slot(ggml_cuda_ar_pipeline * p, bool wait = true) {
    const int  slot        = static_cast<int>(p->call_count % GGML_CUDA_AR_POOL_SIZE);
    const bool pool_lapped = p->call_count >= GGML_CUDA_AR_POOL_SIZE;
    p->call_count++;

    if (wait && pool_lapped) {
        for (int i = 0; i < p->n_devices; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaEventSynchronize(p->ev_pool[i][slot].ker));
        }
    }

    return { slot, (int) p->call_count };
}

// GGML_CUDA_AR_NO_SLOT_SYNC=1: skip that host wait on the chunked-kernel path
static bool ggml_cuda_ar_no_slot_sync() {
    static const bool on = ggml_cuda_ar_env_u64("GGML_CUDA_AR_NO_SLOT_SYNC", 0) != 0;
    return on;
}

// Per-AR copy-engine chunk size: env-var override if set, else heuristic
// (clamp(nbytes/4, HEURISTIC_MIN, HEURISTIC_MAX)).
static size_t ggml_cuda_ar_chunk_bytes(const ggml_cuda_ar_pipeline * p, size_t nbytes) {
    if (p->copy_chunk_bytes > 0) {
        return p->copy_chunk_bytes;
    }
    return std::min(GGML_CUDA_AR_COPY_CHUNK_BYTES_HEURISTIC_MAX,
                    std::max(GGML_CUDA_AR_COPY_CHUNK_BYTES_HEURISTIC_MIN, nbytes / 4));
}

static void ggml_cuda_ar_wait_for_compute(
        ggml_cuda_ar_pipeline * p, ggml_backend_cuda_context * cuda_ctx, int rank, int slot) {
    ggml_cuda_ar_event_slot & ev = p->ev_pool[rank][slot];
    CUDA_CHECK(cudaEventRecord(ev.app, cuda_ctx->stream()));
    CUDA_CHECK(cudaStreamWaitEvent(p->streams[rank], ev.app));
}

// ---------------------------------------------------------------------------
// Init / free
// ---------------------------------------------------------------------------

ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_init(const int * devices, size_t n_devices) {

    if (n_devices != 2) {
        GGML_LOG_DEBUG("%s: internal AllReduce only supports n_devices=2 (got %zu); "
                       "falling back\n", __func__, n_devices);
        return nullptr;
    }

    // The chunked kernel uses __nanosleep (NVIDIA, sm70+) or
    // __builtin_amdgcn_s_sleep (AMD).
    for (size_t i = 0; i < n_devices; ++i) {
        const int cc = ggml_cuda_info().devices[devices[i]].cc;
        if (cc < GGML_CUDA_CC_VOLTA) {
            GGML_LOG_DEBUG("%s: internal AllReduce requires compute capability >= %d "
                           "(device %d has cc=%d); falling back\n",
                           __func__, GGML_CUDA_CC_VOLTA, devices[i], cc);
            return nullptr;
        }
    }

    auto * p = new ggml_cuda_ar_pipeline{};
    p->n_devices        = n_devices;
    p->copy_bytes       = GGML_CUDA_AR_COPY_MAX_BYTES;
    p->copy_threshold   = ggml_cuda_ar_env_u64("GGML_CUDA_AR_COPY_THRESHOLD", GGML_CUDA_AR_COPY_THRESHOLD_DEFAULT);
    // 0 = use the per-call heuristic (default).  Non-zero env value forces a
    // fixed chunk size for diagnostics, with a floor at COPY_CHUNK_BYTES_MIN.
    p->copy_chunk_bytes = ggml_cuda_ar_env_u64("GGML_CUDA_AR_COPY_CHUNK_BYTES", 0);
    if (p->copy_chunk_bytes > 0 && p->copy_chunk_bytes < GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN) {
        GGML_LOG_WARN("%s: GGML_CUDA_AR_COPY_CHUNK_BYTES=%zu below minimum %zu; clamping\n",
                      __func__, p->copy_chunk_bytes, GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN);
        p->copy_chunk_bytes = GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN;
    }
    // Default 1: BF16 round-trip is always on for F32 inputs (any non-zero
    // ne).  Set GGML_CUDA_AR_BF16_THRESHOLD=0 to disable, or to a larger
    // byte threshold to opt out for small tensors.
    p->bf16_threshold   = ggml_cuda_ar_env_u64("GGML_CUDA_AR_BF16_THRESHOLD", 1);
    for (size_t i = 0; i < n_devices; ++i) {
        p->devices[i] = devices[i];
    }

    // Per-device streams and event pools.
    for (size_t i = 0; i < n_devices; ++i) {
        ggml_cuda_set_device(p->devices[i]);

        cudaStream_t stream = nullptr;
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaStreamCreateWithFlags failed for device %d\n",
                           __func__, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
        p->streams[i] = stream;

        for (int s = 0; s < GGML_CUDA_AR_POOL_SIZE; ++s) {
            bool ok =
                cudaEventCreateWithFlags(&p->ev_pool[i][s].app, cudaEventDisableTiming) == cudaSuccess &&
                cudaEventCreateWithFlags(&p->ev_pool[i][s].h2d, cudaEventDisableTiming) == cudaSuccess &&
                cudaEventCreateWithFlags(&p->ev_pool[i][s].ker, cudaEventDisableTiming) == cudaSuccess;
            for (int c = 0; ok && c < GGML_CUDA_AR_COPY_MAX_CHUNKS; ++c) {
                ok = cudaEventCreateWithFlags(&p->ev_pool[i][s].cpy[c], cudaEventDisableTiming) == cudaSuccess;
            }
            if (!ok) {
                GGML_LOG_ERROR("%s: cudaEventCreate failed for device %d slot %d\n",
                               __func__, p->devices[i], s);
                ggml_cuda_ar_pipeline_free(p);
                return nullptr;
            }
        }

        if (cudaEventCreateWithFlags(&p->host_large_read_done[i], cudaEventDisableTiming) != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaEventCreate for host_large_read_done failed for device %d\n",
                           __func__, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
        if (cudaEventCreateWithFlags(&p->dev_tmp_kernel_done[i], cudaEventDisableTiming) != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaEventCreate for dev_tmp_kernel_done failed for device %d\n",
                           __func__, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
    }

    // Arrival ring: cache-line padded so each GPU's int is on its own line.
    const size_t arrival_bytes =
        (size_t)GGML_CUDA_AR_POOL_SIZE * n_devices *
        GGML_CUDA_AR_KERNEL_BLOCKS * GGML_CUDA_AR_ARRIVAL_STRIDE;
    if (p->arrival.alloc(arrival_bytes) != cudaSuccess) {
        GGML_LOG_ERROR("%s: alloc for arrival ring failed (%zu bytes)\n",
                       __func__, arrival_bytes);
        ggml_cuda_ar_pipeline_free(p);
        return nullptr;
    }
    // [ar-timeout] one int, on its own cache line
    p->timeout_ms = ggml_cuda_ar_env_u64("GGML_CUDA_AR_TIMEOUT_MS", 0);
    if (p->abort_word.alloc(GGML_CUDA_AR_ARRIVAL_STRIDE) != cudaSuccess) {
        GGML_LOG_ERROR("%s: alloc for the abort word failed\n", __func__);
        ggml_cuda_ar_pipeline_free(p);
        return nullptr;
    }
    memset(p->abort_word.host, 0, GGML_CUDA_AR_ARRIVAL_STRIDE);
    for (size_t i = 0; i < n_devices; ++i) {
        uint64_t ticks_per_ms = 1000000; // globaltimer counts ns
#if defined(GGML_USE_HIP)
        int rate_khz = 0;
        if (hipDeviceGetAttribute(&rate_khz, hipDeviceAttributeWallClockRate, p->devices[i]) != hipSuccess || rate_khz <= 0) {
            (void) hipGetLastError();
            rate_khz = 100000; // the 100 MHz the CDNA and RDNA parts report
        }
        ticks_per_ms = (uint64_t) rate_khz;
#endif // defined(GGML_USE_HIP)
        p->timeout_ticks[i] = p->timeout_ms * ticks_per_ms;
        // the fused write's kernel has no abort word: it only ends its spin at a deadline, so it always has one
        p->hc_timeout_ticks[i] = (p->timeout_ms > 0 ? p->timeout_ms : 20000) * ticks_per_ms;
    }
    if (p->timeout_ms > 0) {
        GGML_LOG_INFO("%s: [ar-timeout] a peer that does not arrive within %llu ms fails its reduction and resets the pair\n",
                __func__, (unsigned long long) p->timeout_ms);
    }

    ggml_cuda_set_device(p->devices[0]);
    if (cudaMemset(p->arrival.dev, 0, arrival_bytes) != cudaSuccess) {
        GGML_LOG_ERROR("%s: cudaMemset for arrival ring failed (%zu bytes)\n",
                       __func__, arrival_bytes);
        ggml_cuda_ar_pipeline_free(p);
        return nullptr;
    }

    // Per-device pinned staging buffers -- POOL_SIZE-deep ring so the chunked-
    // kernel can write the next slot's data while the peer is still reading
    // the previous slot's. Indexed by (slot * buf_bytes) at the call site.
    p->buf_bytes = GGML_CUDA_AR_MAX_BYTES;
    const size_t host_buf_total = (size_t) GGML_CUDA_AR_POOL_SIZE * p->buf_bytes;
    for (size_t i = 0; i < n_devices; ++i) {
        if (p->host_buf[i].alloc(host_buf_total) != cudaSuccess) {
            GGML_LOG_ERROR("%s: alloc for staging failed (%zu bytes)\n",
                           __func__, host_buf_total);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
    }

    // GGML_CUDA_AR_PEER_WIRE=1: device-memory wire between the two ranks, only when both can reach the
    // other's memory. A store into the peer's buffer is a PCIe write; the kernel fences with
    // __threadfence_system before it signals, exactly as it does for the pinned-host wire.
    if (ggml_cuda_ar_env_u64("GGML_CUDA_AR_PEER_WIRE", 0) != 0) {
        bool ok = true;
        for (size_t i = 0; i < n_devices && ok; ++i) {
            int can = 0;
            if (cudaDeviceCanAccessPeer(&can, p->devices[i], p->devices[1 - i]) != cudaSuccess || !can) {
                ok = false;
                break;
            }
            ggml_cuda_set_device(p->devices[i]);
            const cudaError_t err = cudaDeviceEnablePeerAccess(p->devices[1 - i], 0);
            if (err != cudaSuccess && err != cudaErrorPeerAccessAlreadyEnabled) {
                ok = false;
            }
            (void) cudaGetLastError();
        }
        for (size_t i = 0; i < n_devices && ok; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            if (cudaMalloc(reinterpret_cast<void **>(&p->peer_buf[i]), host_buf_total) != cudaSuccess) {
                ok = false;
                break;
            }
        }
        p->peer_wire = ok;
        if (ok) {
            GGML_LOG_INFO("%s: [ar-peer-wire] the chunked kernel writes the peer's device memory (%zu KB, %zu slots)\n",
                    __func__, p->buf_bytes >> 10, (size_t) GGML_CUDA_AR_POOL_SIZE);
        } else {
            GGML_LOG_WARN("%s: [ar-peer-wire] peer access unavailable; the wire stays in pinned host memory\n", __func__);
        }
        (void) cudaGetLastError();
    }

    // Copy-engine path: pinned host staging + device scratch, sized for the
    // largest tensor we accept on this path (GGML_CUDA_AR_COPY_MAX_BYTES).
    // dev_tmp is single-buffered; cross-AR safety is enforced by an explicit
    // cross-stream wait in copy_impl on the prior AR's add_kernel-done event.
    for (size_t i = 0; i < n_devices; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        if (p->host_large[i].alloc(p->copy_bytes) != cudaSuccess) {
            GGML_LOG_ERROR("%s: alloc for large staging failed (%zu bytes)\n",
                           __func__, p->copy_bytes);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
        if (cudaMalloc(reinterpret_cast<void **>(&p->dev_tmp[i]), p->copy_bytes) != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaMalloc for copy scratch failed (%zu bytes) on device %d\n",
                           __func__, p->copy_bytes, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
    }

    GGML_LOG_INFO("%s: initialized AllReduce pipeline: %zu GPUs, "
                  "%zu KB chunked kernel staging + %zu MB copy-engine staging per GPU\n",
                  __func__, n_devices, p->buf_bytes >> 10, p->copy_bytes >> 20);

    ggml_cuda_ar_pipeline_register(p);
    return p;
}

void ggml_cuda_ar_pipeline_free(ggml_cuda_ar_pipeline * p) {
    if (!p) {
        return;
    }
    ggml_cuda_ar_pipeline_unregister(p);

    // Drain all in-flight kernels before tearing down resources.
    for (int i = 0; i < p->n_devices; ++i) {
        if (p->streams[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaStreamSynchronize(p->streams[i]));
        }
    }

    for (int i = 0; i < p->n_devices; ++i) {
        p->host_buf[i].free();
        p->host_large[i].free();
        if (p->peer_buf[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaFree(p->peer_buf[i]));
            p->peer_buf[i] = nullptr;
        }
        if (p->dev_tmp[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaFree(p->dev_tmp[i]));
        }
        ggml_cuda_set_device(p->devices[i]);
        for (int s = 0; s < GGML_CUDA_AR_POOL_SIZE; ++s) {
            if (p->ev_pool[i][s].app) { CUDA_CHECK(cudaEventDestroy(p->ev_pool[i][s].app)); }
            for (int c = 0; c < GGML_CUDA_AR_COPY_MAX_CHUNKS; ++c) {
                if (p->ev_pool[i][s].cpy[c]) { CUDA_CHECK(cudaEventDestroy(p->ev_pool[i][s].cpy[c])); }
            }
            if (p->ev_pool[i][s].h2d) { CUDA_CHECK(cudaEventDestroy(p->ev_pool[i][s].h2d)); }
            if (p->ev_pool[i][s].ker) { CUDA_CHECK(cudaEventDestroy(p->ev_pool[i][s].ker)); }
        }
        if (p->host_large_read_done[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaEventDestroy(p->host_large_read_done[i]));
        }
        if (p->dev_tmp_kernel_done[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaEventDestroy(p->dev_tmp_kernel_done[i]));
        }
        if (p->streams[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaStreamDestroy(p->streams[i]));
        }
    }
    p->arrival.free();
    p->abort_word.free();
    delete p;
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

// Asymmetric copy_impl: data sent over PCIe in T_src precision (one element of
// nbytes per ne element); accumulated locally into a T_dst buffer.  When
// T_src == T_dst this is the original homogeneous reduction.  When they differ
// (e.g. BF16 wire / F32 accumulator) the add kernel rounds dst through T_src
// for bit-equivalence between GPUs and we skip the otherwise-needed
// post-conversion entirely.
template <typename T_src, typename T_dst>
static bool ggml_cuda_ar_allreduce_copy_impl(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        T_src * const           src_buf[GGML_CUDA_MAX_DEVICES],
        T_dst * const           dst_buf[GGML_CUDA_MAX_DEVICES],
        const bool              compute[GGML_CUDA_MAX_DEVICES],
        int64_t                 ne,
        size_t                  nbytes) {
    GGML_ASSERT(p->n_devices == 2);
    GGML_ASSERT(nbytes <= p->copy_bytes);
    GGML_ASSERT(ne <= std::numeric_limits<int>::max());

    const size_t chunk_bytes = ggml_cuda_ar_chunk_bytes(p, nbytes);
    GGML_ASSERT(chunk_bytes > 0);

    const int slot = ggml_cuda_ar_acquire_slot(p).slot;
    const size_t copy_chunks = (nbytes + chunk_bytes - 1) / chunk_bytes;
    GGML_ASSERT(copy_chunks <= GGML_CUDA_AR_COPY_MAX_CHUNKS);

    ggml_backend_cuda_context * cuda_ctx[2] = {};

    // Stage 1: both GPUs copy their local contribution to pinned host memory.
    for (int i = 0; i < 2; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        cuda_ctx[i] = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
        GGML_ASSERT(cuda_ctx[i]->device == p->devices[i]);

        ggml_cuda_ar_wait_for_compute(p, cuda_ctx[i], i, slot);

        // Wait for peer's H2D from our host_large[i] (recorded in the
        // previous AR's stage 2) to complete before we overwrite host_large[i].
        // host_large_read_done[peer] = peer finished reading host_large[i].
        // No-op on the first AR -- no prior record exists.
        if (p->host_large_read_done_valid) {
            const int peer = 1 - i;
            CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->host_large_read_done[peer]));
        }

        if (!compute[i]) {
            CUDA_CHECK(cudaMemsetAsync(src_buf[i], 0, nbytes, p->streams[i]));
        }

        for (size_t c = 0; c < copy_chunks; ++c) {
            const size_t offset = c * chunk_bytes;
            const size_t this_bytes = (nbytes - offset) < chunk_bytes ?
                (nbytes - offset) : chunk_bytes;

            CUDA_CHECK(cudaMemcpyAsync(
                p->host_large[i].host + offset, reinterpret_cast<char *>(src_buf[i]) + offset, this_bytes,
                cudaMemcpyDeviceToHost, p->streams[i]));
            CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].cpy[c], p->streams[i]));
        }
    }

    // Stage 2: each GPU waits for each peer D2H chunk, pulls that chunk back to
    // local device scratch (dev_tmp), then performs one device-local add over
    // the assembled peer tensor.  The H2Ds run on the AR stream (copy engine)
    // and the add_kernel runs on the caller's compute stream, so the AR stream
    // stays pure-copy and avoids an in-stream copy->compute engine switch every
    // AR.  dev_tmp is single-buffered: the AR stream waits cross-stream on the
    // prior AR's add_kernel-done event before overwriting it.
    for (int i = 0; i < 2; ++i) {
        const int peer = 1 - i;
        ggml_cuda_set_device(p->devices[i]);

        // Wait for the previous AR's add_kernel (on the compute stream) to
        // finish reading dev_tmp before our H2D overwrites it.  No-op on the
        // first copy_impl call.
        if (p->dev_tmp_kernel_done_valid) {
            CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->dev_tmp_kernel_done[i]));
        }

        for (size_t c = 0; c < copy_chunks; ++c) {
            const size_t offset = c * chunk_bytes;
            const size_t this_bytes = (nbytes - offset) < chunk_bytes ?
                (nbytes - offset) : chunk_bytes;

            CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->ev_pool[peer][slot].cpy[c]));
            CUDA_CHECK(cudaMemcpyAsync(
                p->dev_tmp[i] + offset, p->host_large[peer].host + offset, this_bytes,
                cudaMemcpyHostToDevice, p->streams[i]));
        }

        // Mark our reads of host_large[peer] complete so peer's next AR can
        // safely overwrite it.
        CUDA_CHECK(cudaEventRecord(p->host_large_read_done[i], p->streams[i]));

        // Hand off from AR stream (copy engine) to compute stream: compute
        // stream waits for all H2Ds to finish, then runs the add_kernel.
        CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].h2d, p->streams[i]));
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx[i]->stream(), p->ev_pool[i][slot].h2d));

        const int block_size = 256;
        int n_blocks = (int) ((ne + block_size - 1) / block_size);
        if (n_blocks > 1024) {
            n_blocks = 1024;
        }
        ggml_cuda_ar_add_kernel<T_dst, T_src><<<n_blocks, block_size, 0, cuda_ctx[i]->stream()>>>(
            dst_buf[i],
            reinterpret_cast<const T_src *>(p->dev_tmp[i]),
            (int) ne);
        CUDA_CHECK(cudaGetLastError());

        // Record dev_tmp-released on the compute stream so the next copy_impl
        // can wait for the kernel to finish before overwriting dev_tmp.  Also
        // record AR-done as ev.ker for acquire_slot's pool-wraparound sync.
        CUDA_CHECK(cudaEventRecord(p->dev_tmp_kernel_done[i], cuda_ctx[i]->stream()));
        CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].ker, cuda_ctx[i]->stream()));
    }
    p->host_large_read_done_valid = true;
    p->dev_tmp_kernel_done_valid = true;

    return true;
}

// Outer-level chunker: copy_impl handles up to copy_bytes per call (limited by
// the host_large / dev_tmp allocation size).  When the full AR exceeds that,
// slice the tensor into copy_bytes-sized pieces and call copy_impl repeatedly.
// Each slice goes through its own stage 1 -> stage 2 cycle and acquires its own
// slot, so cross-AR fences and pool wraparound work the same way as for any
// other sequence of small ARs.
template <typename T_src, typename T_dst>
static bool ggml_cuda_ar_allreduce_copy_outer(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        T_src * const           src_buf[GGML_CUDA_MAX_DEVICES],
        T_dst * const           dst_buf[GGML_CUDA_MAX_DEVICES],
        const bool              compute[GGML_CUDA_MAX_DEVICES],
        int64_t                 ne) {
    const int64_t outer_max_elems = (int64_t) (p->copy_bytes / sizeof(T_src));
    GGML_ASSERT(outer_max_elems > 0);

    bool ok = true;
    for (int64_t outer_start = 0; outer_start < ne && ok; outer_start += outer_max_elems) {
        const int64_t outer_ne     = std::min(outer_max_elems, ne - outer_start);
        const size_t  outer_nbytes = (size_t) outer_ne * sizeof(T_src);

        T_src * src[GGML_CUDA_MAX_DEVICES] = {};
        T_dst * dst[GGML_CUDA_MAX_DEVICES] = {};
        for (int i = 0; i < p->n_devices; ++i) {
            src[i] = src_buf[i] + outer_start;
            dst[i] = dst_buf[i] + outer_start;
        }
        ok = ggml_cuda_ar_allreduce_copy_impl<T_src, T_dst>(
            p, backends, src, dst, compute, outer_ne, outer_nbytes);
    }
    return ok;
}

// [TAG_AR_TENSOR_DUMP] diagnostic: write a buffer to <prefix>.<tag>.bin
static void ggml_cuda_ar_dump_buf(const char * prefix, const char * tag, const void * src, size_t nbytes, bool device) {
    std::vector<char> buf(nbytes);
    if (device) {
        if (cudaMemcpy(buf.data(), src, nbytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
            GGML_LOG_ERROR("ar-dump: memcpy %s failed\n", tag);
            return;
        }
    } else {
        memcpy(buf.data(), src, nbytes);
    }
    char fn[1024];
    snprintf(fn, sizeof fn, "%s.%s.bin", prefix, tag);
    FILE * o = fopen(fn, "wb");
    if (o) {
        fwrite(buf.data(), 1, nbytes, o);
        fclose(o);
    }
    GGML_LOG_WARN("ar-dump: %s %zu bytes -> %s\n", tag, nbytes, fn);
}

bool ggml_cuda_ar_allreduce(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        ggml_tensor           ** tensors) {
    GGML_ASSERT(p != nullptr);

    const int n = p->n_devices;
    GGML_ASSERT(n == 2);

    const ggml_type input_type = tensors[0]->type;
    GGML_ASSERT(input_type == GGML_TYPE_F32 || input_type == GGML_TYPE_F16 || input_type == GGML_TYPE_BF16);

    // [ar-timeout] an earlier wait gave up: its sums were wrong. Wait for both devices to drain, start the tokens
    // over and let the generic reduction take this call
    if (p->timeout_ms > 0 && *(const volatile int *) p->abort_word.host != 0) {
        for (int i = 0; i < n; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaDeviceSynchronize());
        }
        const size_t arrival_bytes = (size_t) GGML_CUDA_AR_POOL_SIZE * n * GGML_CUDA_AR_KERNEL_BLOCKS * GGML_CUDA_AR_ARRIVAL_STRIDE;
        ggml_cuda_set_device(p->devices[0]);
        CUDA_CHECK(cudaMemset(p->arrival.dev, 0, arrival_bytes));
        CUDA_CHECK(cudaDeviceSynchronize());
        p->call_count = 0;
        *(volatile int *) p->abort_word.host = 0;
        p->n_timeouts++;
        GGML_LOG_ERROR("%s: [ar-timeout] a device waited more than %llu ms for its peer: the reductions of that graph "
                "were wrong, the pair is reset (%llu so far)\n", __func__, (unsigned long long) p->timeout_ms,
                (unsigned long long) p->n_timeouts);
        if (getenv("GGML_CUDA_AR_TIMEOUT_ABORT") != nullptr) {
            GGML_ABORT("[ar-timeout] GGML_CUDA_AR_TIMEOUT_ABORT is set");
        }
        return false;
    }

    const int64_t ne = ggml_nelements(tensors[0]);
    GGML_ASSERT(ne > 0);

    const size_t   input_nbytes = ggml_nbytes(tensors[0]);

    if (const char * tdump = getenv("GGML_CUDA_AR_TENSOR_DUMP"); tdump != nullptr && ggml_nelements(tensors[0]) > 4096) {
        static int n_dump = 0;
        if (n_dump++ < 200) {
            for (int i = 0; i < n; ++i) {
                ggml_cuda_set_device(p->devices[i]);
                CUDA_CHECK(cudaDeviceSynchronize());
                char tag[64];
                snprintf(tag, sizeof tag, "ar.dev%d.in.%03d", i, n_dump - 1);
                ggml_cuda_ar_dump_buf(tdump, tag, tensors[i]->data, input_nbytes, true);
            }
        }
    }

    // BF16 round-trip: F32 inputs >= bf16_threshold are converted to BF16 for
    // the reduction (chunked or copy-engine), halving on-wire bytes. Matches
    // NCCL's behaviour. The pre-conversion zeroes inactive shards so the
    // inner paths see them as already-prepared compute tensors.
    const bool use_bf16 =
        input_type == GGML_TYPE_F32 &&
        p->bf16_threshold > 0 &&
        input_nbytes >= p->bf16_threshold;

    const ggml_type kernel_type = use_bf16 ? GGML_TYPE_BF16 : input_type;
    const size_t    type_size   = ggml_type_size(kernel_type);
    GGML_ASSERT(p->buf_bytes >= type_size);
    const size_t    nbytes      = (size_t) ne * type_size;

    bool compute_flag[GGML_CUDA_MAX_DEVICES] = {};
    for (int i = 0; i < n; ++i) {
        compute_flag[i] = (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) != 0;
    }

    // Decide between copy-engine and chunked kernel paths based on the working
    // type's actual byte count.  No upper bound: copy_outer slices reductions
    // larger than copy_bytes into copy_bytes-sized pieces.
    const bool use_copy_engine =
        p->copy_threshold > 0 &&
        nbytes >= p->copy_threshold;

    // BF16 inactive-shard zeroing: when use_bf16 is on, the combined kernel
    // (chunked kernel path) and the combined add kernel (copy_engine path)
    // both accumulate into the F32 tensor data directly, so an inactive
    // shard's accumulator must start at zero.
    if (use_bf16) {
        for (int i = 0; i < n; ++i) {
            if (!compute_flag[i]) {
                auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
                GGML_ASSERT(cuda_ctx->device == p->devices[i]);
                ggml_cuda_set_device(p->devices[i]);
                CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0, (size_t) ne * sizeof(float), cuda_ctx->stream()));
            }
        }
    }

    // Pre-convert F32 -> BF16 into bf16_tmp ONLY for the copy_engine + use_bf16
    // path; the chunked kernel path's combined kernel does the conversion
    // inline as it writes to host_buf.
    ggml_cuda_pool_alloc<nv_bfloat16> bf16_tmp[GGML_CUDA_MAX_DEVICES];
    void * copy_src_ptr[GGML_CUDA_MAX_DEVICES] = {};

    if (use_copy_engine && use_bf16) {
        to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
        for (int i = 0; i < n; ++i) {
            auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
            GGML_ASSERT(cuda_ctx->device == p->devices[i]);
            bf16_tmp[i].pool = &cuda_ctx->pool();
            bf16_tmp[i].alloc(ne);
            ggml_cuda_set_device(p->devices[i]);
            if (compute_flag[i]) {
                to_bf16(tensors[i]->data, bf16_tmp[i].get(), ne, cuda_ctx->stream());
                CUDA_CHECK(cudaGetLastError());
            } else {
                CUDA_CHECK(cudaMemsetAsync(bf16_tmp[i].get(), 0, nbytes, cuda_ctx->stream()));
            }
            copy_src_ptr[i] = bf16_tmp[i].get();
        }
    }

    bool ok = true;
    if (use_copy_engine) {
        // After up-front BF16 conversion, the tmp buffers already hold the
        // (possibly zeroed-for-inactive) data, so the inner path can treat
        // every shard as compute.
        bool inner_compute[GGML_CUDA_MAX_DEVICES];
        for (int i = 0; i < n; ++i) {
            inner_compute[i] = use_bf16 ? true : compute_flag[i];
        }

        // Dispatch into copy_impl with explicit src/dst types.  When use_bf16
        // is on, the wire type is BF16 (src = bf16_tmp) and the accumulator
        // is F32 (dst = tensors[i]->data); the combined add kernel rounds dst
        // through BF16 for bit-equivalence and writes F32 directly, so no
        // post-conversion is needed.  Otherwise src == dst (same native type).
        if (use_bf16) {
            GGML_ASSERT(kernel_type == GGML_TYPE_BF16);
            nv_bfloat16 * src[GGML_CUDA_MAX_DEVICES] = {};
            float       * dst[GGML_CUDA_MAX_DEVICES] = {};
            for (int i = 0; i < n; ++i) {
                src[i] = static_cast<nv_bfloat16 *>(copy_src_ptr[i]);
                dst[i] = static_cast<float *>(tensors[i]->data);
            }
            ok = ggml_cuda_ar_allreduce_copy_outer<nv_bfloat16, float>(
                p, backends, src, dst, inner_compute, ne);
        } else {
            switch (kernel_type) {
                case GGML_TYPE_F32: {
                    float * buf[GGML_CUDA_MAX_DEVICES] = {};
                    for (int i = 0; i < n; ++i) {
                        buf[i] = static_cast<float *>(tensors[i]->data);
                    }
                    ok = ggml_cuda_ar_allreduce_copy_outer<float, float>(
                        p, backends, buf, buf, inner_compute, ne);
                    break;
                }
                case GGML_TYPE_BF16: {
                    nv_bfloat16 * buf[GGML_CUDA_MAX_DEVICES] = {};
                    for (int i = 0; i < n; ++i) {
                        buf[i] = static_cast<nv_bfloat16 *>(tensors[i]->data);
                    }
                    ok = ggml_cuda_ar_allreduce_copy_outer<nv_bfloat16, nv_bfloat16>(
                        p, backends, buf, buf, inner_compute, ne);
                    break;
                }
                case GGML_TYPE_F16: {
                    half * buf[GGML_CUDA_MAX_DEVICES] = {};
                    for (int i = 0; i < n; ++i) {
                        buf[i] = static_cast<half *>(tensors[i]->data);
                    }
                    ok = ggml_cuda_ar_allreduce_copy_outer<half, half>(
                        p, backends, buf, buf, inner_compute, ne);
                    break;
                }
                default:
                    GGML_ASSERT(false);
            }
        }
    } else {
        // host_buf carries T_wire-typed data; max_chunk_elems is the count that
        // fits in one host_buf at the wire size.
        const size_t max_chunk_elems = p->buf_bytes / type_size;
        const size_t input_type_size = ggml_type_size(input_type);

        // Chunked kernel path runs entirely on the caller's compute stream:
        // since AR is a barrier here, same-stream ordering subsumes any
        // cross-stream event handshake that the copy-engine path needs, and
        // skips the cross-stream scheduling overhead that was hurting the
        // small-tensor (tg) latency on the AR-stream variant.  Only ev.ker is
        // still recorded at end-of-AR for acquire_slot's pool-wraparound check.
        for (int64_t chunk_start = 0; chunk_start < ne; chunk_start += (int64_t) max_chunk_elems) {
            const size_t remaining_elems = (size_t) (ne - chunk_start);
            const size_t chunk_elems = remaining_elems < max_chunk_elems ? remaining_elems : max_chunk_elems;
            const size_t chunk_dst_bytes  = chunk_elems * input_type_size;

            const auto [slot, token] = ggml_cuda_ar_acquire_slot(p, !ggml_cuda_ar_no_slot_sync());
            const bool last_chunk = chunk_start + (int64_t) chunk_elems == ne;

            for (int i = 0; i < n; ++i) {
                const int peer = 1 - i;  // valid for n == 2 only
                ggml_cuda_set_device(p->devices[i]);
                auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
                GGML_ASSERT(cuda_ctx->device == p->devices[i]);
                cudaStream_t stream = cuda_ctx->stream();

                char * data = static_cast<char *>(tensors[i]->data) + chunk_start * (int64_t) input_type_size;

                // Match NCCL/meta-backend semantics: inactive shards contribute
                // zeros.  On the BF16 path the F32 tensor data was already
                // zeroed up-front (above), so per-chunk zeroing isn't needed.
                if (!compute_flag[i] && !use_bf16) {
                    CUDA_CHECK(cudaMemsetAsync(data, 0, chunk_dst_bytes, stream));
                }

                // the wire: pinned host memory, or with GGML_CUDA_AR_PEER_WIRE the peer's own device buffer
                char *       wire_mine  = p->peer_wire ? p->peer_buf[peer] : (char *) p->host_buf[i].dev;
                const char * wire_other = p->peer_wire ? p->peer_buf[i]    : (const char *) p->host_buf[peer].dev;
                const size_t wire_off   = (size_t) slot * p->buf_bytes;

#define LAUNCH_AR_KERNEL(T_dst, T_wire) \
                ggml_cuda_ar_kernel<T_dst, T_wire><<<dim3(GGML_CUDA_AR_KERNEL_BLOCKS), dim3(256), 0, stream>>>( \
                    reinterpret_cast<const T_dst *>(data), \
                    reinterpret_cast<T_dst *>(data), \
                    reinterpret_cast<T_wire *>(wire_mine + wire_off), \
                    reinterpret_cast<const T_wire *>(wire_other + wire_off), \
                    static_cast<int>(chunk_elems), \
                    ggml_cuda_ar_arrival_ptr(p, slot, i), \
                    ggml_cuda_ar_arrival_ptr(p, slot, peer), \
                    token, \
                    reinterpret_cast<int *>(p->abort_word.dev), \
                    p->timeout_ticks[i])

                if (use_bf16) {
                    GGML_ASSERT(input_type == GGML_TYPE_F32);
                    LAUNCH_AR_KERNEL(float, nv_bfloat16);
                } else {
                    switch (input_type) {
                        case GGML_TYPE_F32:  LAUNCH_AR_KERNEL(float,       float);       break;
                        case GGML_TYPE_F16:  LAUNCH_AR_KERNEL(half,        half);        break;
                        case GGML_TYPE_BF16: LAUNCH_AR_KERNEL(nv_bfloat16, nv_bfloat16); break;
                        default: GGML_ASSERT(false);
                    }
                }

#undef LAUNCH_AR_KERNEL
                CUDA_CHECK(cudaGetLastError());

                if (last_chunk) {
                    CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].ker, stream));
                }
            }
        }
    }

    if (const char * tdump = getenv("GGML_CUDA_AR_TENSOR_DUMP"); ok && tdump != nullptr && ggml_nelements(tensors[0]) > 4096) {
        static int n_dump2 = 0;
        if (n_dump2++ == 0) {
            for (int i = 0; i < n; ++i) {
                ggml_cuda_set_device(p->devices[i]);
                CUDA_CHECK(cudaDeviceSynchronize());
                char tag[64];
                snprintf(tag, sizeof tag, "ar.dev%d.out", i);
                ggml_cuda_ar_dump_buf(tdump, tag, tensors[i]->data, input_nbytes, true);
            }
        }
    }

    return ok;
}

// ---------------------------------------------------------------------------
// GGML_OP_DSV4_HC_POST_AR: the all-reduce of the hyper-connection write's input, in the write's own kernel.
//
// Under tensor split every layer all-reduces twice (the mixer output and the MoE output), each right before the
// hyper-connection write that consumes it: 80 collectives a pass, each a kernel of its own and a cut in the meta
// backend's subgraphs (a host round trip a cut). The write is elementwise over the reduced row, so the exchange
// and the write fit in one kernel: phase 1 writes this rank's partial into pinned host memory, phase 2 signals
// and spins on the peer, phase 3 reads the peer's partial, sums in the AR's order (both sides through the wire
// type, so the two ranks hold bit-identical sums) and writes the hc output for its element.
//
// The token comes from a device-side counter, not the host: the op sits inside a per-device graph that the CUDA
// backend captures, and a captured graph would replay a host-side token stale. Each rank advances its own
// counter once per call (the two ranks run the same op sequence), the kernel reads it at entry and block 0
// writes it back at exit. Two wire slots: before writing a slot again (call N+2) a block waits for the peer's
// "consumed" signal of the call that last used it (call N), which is the same guarantee acquire_slot's host wait
// gives the plain AR, without the host.
// ---------------------------------------------------------------------------

static constexpr int GGML_CUDA_HC_AR_POOL = 2;

struct ggml_cuda_hc_post_ar_state {
    int  devices[2] = {-1, -1};
    ggml_cuda_ar_host_mapping wire[GGML_CUDA_MAX_DEVICES];   // POOL slots of buf_bytes each
    ggml_cuda_ar_host_mapping arrival;                        // (slot, rank, block) arrival ints
    ggml_cuda_ar_host_mapping consumed;                       // (slot, rank, block) "peer read my slot" ints
    int * seq[GGML_CUDA_MAX_DEVICES] = {};                    // device-side call sequence, one per rank
    size_t buf_bytes = 0;
    bool   init = false;
};

static std::mutex g_hc_post_ar_mtx;
static std::map<ggml_cuda_ar_pipeline *, ggml_cuda_hc_post_ar_state> g_hc_post_ar_states;

static int * ggml_cuda_hc_ar_block_int(const ggml_cuda_ar_host_mapping & m, int slot, int rank, int block) {
    const size_t offset = ((size_t) slot * 2 + (size_t) rank) * GGML_CUDA_AR_KERNEL_BLOCKS * GGML_CUDA_AR_ARRIVAL_STRIDE
                        + (size_t) block * GGML_CUDA_AR_ARRIVAL_STRIDE;
    return reinterpret_cast<int *>(m.dev + offset);
}

static ggml_cuda_hc_post_ar_state * ggml_cuda_hc_post_ar_state_get(ggml_cuda_ar_pipeline * p, size_t need) {
    std::lock_guard<std::mutex> lk(g_hc_post_ar_mtx);
    ggml_cuda_hc_post_ar_state & st = g_hc_post_ar_states[p];
    if (!st.init) {
        st.devices[0] = p->devices[0];
        st.devices[1] = p->devices[1];
        const size_t arrival_bytes = (size_t) GGML_CUDA_HC_AR_POOL * 2 * GGML_CUDA_AR_KERNEL_BLOCKS * GGML_CUDA_AR_ARRIVAL_STRIDE;
        bool ok = st.arrival.alloc(arrival_bytes) == cudaSuccess && st.consumed.alloc(arrival_bytes) == cudaSuccess;
        for (int i = 0; ok && i < 2; i++) {
            ggml_cuda_set_device(st.devices[i]);
            ok = cudaMalloc(reinterpret_cast<void **>(&st.seq[i]), sizeof(int)) == cudaSuccess;
            if (ok) {
                // the sequence starts at 1, so the first token is 1 and the first POOL calls write an unused slot
                const int one = 1;
                CUDA_CHECK(cudaMemcpy(st.seq[i], &one, sizeof(int), cudaMemcpyHostToDevice));
            }
        }
        if (ok) {
            ggml_cuda_set_device(st.devices[0]);
            ok = cudaMemset(st.arrival.dev, 0, arrival_bytes) == cudaSuccess &&
                 cudaMemset(st.consumed.dev, 0, arrival_bytes) == cudaSuccess;
        }
        if (!ok) {
            GGML_LOG_ERROR("%s: [hc-post-ar] state allocation failed\n", __func__);
            return nullptr;
        }
        st.init = true;
    }
    if (need > st.buf_bytes) {
        const size_t bytes = (size_t) GGML_CUDA_HC_AR_POOL * need;
        if (getenv("GGML_HC_AR_OP_LOG")) {
            fprintf(stderr, "hc-ar-state: realloc wire %zu -> %zu bytes per slot (need %zu)\n", st.buf_bytes, need, bytes);
        }
        for (int i = 0; i < 2; i++) {
            ggml_cuda_set_device(st.devices[i]);
            ggml_cuda_ar_host_mapping fresh;
            if (fresh.alloc(bytes) != cudaSuccess) {
                GGML_LOG_ERROR("%s: [hc-post-ar] wire allocation failed (%zu bytes)\n", __func__, bytes);
                return nullptr;
            }
            st.wire[i] = fresh;
        }
        st.buf_bytes = need;
    }
    return &st;
}

// one thread per element of the reduced row; the hc streams of that element are written by the same thread. With
// exchange the partial is published to the wire and the peer's read back (phases 0-2); without it the op is the
// plain write over the value src[0] already holds.
template <typename T_wire>
static __global__ void ggml_cuda_hc_post_ar_kernel(
        const float * __restrict__ x,
        const float * __restrict__ residual,
        const float * __restrict__ post,
        float * __restrict__ dst,
        float * __restrict__ dst_dump,
        float * __restrict__ x_dump,
        const T_wire * __restrict__ wire_mine_base,
        const T_wire * __restrict__ wire_other_base,
        size_t wire_elems,
        int count,
        int * arrival_mine, int * arrival_other,
        int * consumed_mine, int * consumed_other,
        int * seq_dev,
        int64_t n_embd, int64_t hc,
        int64_t sp0, int64_t sp1,
        bool exchange, bool zero_local, float gate_scale,
        uint64_t timeout_ticks) {
    constexpr int ELEMS_PER_VEC = ggml_cuda_get_max_cpy_bytes() / sizeof(T_wire);
    constexpr int ARRIVAL_INTS  = (int) (GGML_CUDA_AR_ARRIVAL_STRIDE / sizeof(int));
    // the arrival and consumed rings are indexed (slot, rank, block): the base pointers name (slot 0, rank)
    constexpr int SLOT_INTS     = 2 * GGML_CUDA_AR_KERNEL_BLOCKS * ARRIVAL_INTS;

    const int tid       = threadIdx.x;
    const int nt        = blockDim.x;
    const int bid       = blockIdx.x;
    const int gtid      = bid * nt + tid;
    const int gnt       = gridDim.x * nt;
    const int count_vec = count / ELEMS_PER_VEC;
    const int tail      = count_vec * ELEMS_PER_VEC;

    // every block reads the same value: the counter only moves at the end of the kernel, and kernels on one
    // stream are serialized
    const int token = exchange ? *(const volatile int *) seq_dev : 0;
    if (exchange && count > 4096 && bid == 0 && tid == 0 && token < 45) {
        printf("hc-dump: token %d count %d n_tokens %lld dst_dump %p\n", token, count, (long long) (count / n_embd), (const void *) dst_dump);
    }
    const int slot  = token % GGML_CUDA_HC_AR_POOL;
    T_wire *       host_mine  = const_cast<T_wire *>(wire_mine_base) + (size_t) slot * wire_elems;
    const T_wire * wire_other = wire_other_base + (size_t) slot * wire_elems;

    int * my_arr     = arrival_mine   + slot * SLOT_INTS + bid * ARRIVAL_INTS;
    int * other_arr  = arrival_other  + slot * SLOT_INTS + bid * ARRIVAL_INTS;
    int * my_cons    = consumed_mine  + slot * SLOT_INTS + bid * ARRIVAL_INTS;
    int * other_cons = consumed_other + slot * SLOT_INTS + bid * ARRIVAL_INTS;

    // the gated weights depend on (token, stream) only: one sigmoid each, shared by the block, not one per element
    const int64_t n_tokens = count / n_embd;
    extern __shared__ float post_smem[];
    const bool use_smem = gate_scale != 0.0f && n_tokens * hc <= 8192;
    if (use_smem) {
        for (int64_t i = tid; i < n_tokens * hc; i += nt) {
            const int64_t it   = i / hc;
            const int64_t idst = i % hc;
            post_smem[i] = gate_scale * (1.0f / (1.0f + expf(-post[it * sp1 + idst * sp0])));
        }
        __syncthreads();
    }

    // phase 0: the peer must have read this slot's previous use before it is written again
    if (exchange && token > GGML_CUDA_HC_AR_POOL) {
        if (tid == 0) {
            const int want = token - GGML_CUDA_HC_AR_POOL;
            const uint64_t t0 = timeout_ticks ? ggml_cuda_ar_ticks() : 0;
            uint32_t spins = 0;
            while (ggml_cuda_ar_signal_get(other_cons) != want) {
                if (timeout_ticks && (++spins & 255u) == 0u && ggml_cuda_ar_ticks() - t0 > timeout_ticks) {
                    break; // a peer that never comes ends the wait: wrong output, a live box
                }
#ifdef GGML_USE_HIP
                __builtin_amdgcn_s_sleep(4);
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
                __nanosleep(100);
#else
                NO_DEVICE_CODE;
#endif
            }
        }
        __syncthreads();
    }

    // phase 1: this rank's partial into the wire
    if (exchange) {
        for (int i = gtid; i < count_vec; i += gnt) {
            const int off = i * ELEMS_PER_VEC;
            T_wire wire[ELEMS_PER_VEC];
            #pragma unroll
            for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                wire[k] = zero_local ? ggml_cuda_cast<T_wire>(0.0f) : ggml_cuda_cast<T_wire>(x[off + k]);
                if (x_dump != nullptr && exchange && count > 4096 && token >= 41 && token < 41 + 80) {
                    x_dump[(size_t) (token - 41) * (size_t) count + (size_t) (off + k)] = x[off + k];
                }
            }
            ggml_cuda_memcpy_1<sizeof(wire)>(&host_mine[off], wire);
        }
        if (bid == 0 && tid < count - tail) {
            host_mine[tail + tid] = zero_local ? ggml_cuda_cast<T_wire>(0.0f) : ggml_cuda_cast<T_wire>(x[tail + tid]);
        }

        __threadfence_system();
        __syncthreads();
    }

    // phase 2: signal, then spin for the peer
    if (exchange && tid == 0) {
        ggml_cuda_ar_signal_set(my_arr, token);
        __threadfence_system();
        const uint64_t t0 = timeout_ticks ? ggml_cuda_ar_ticks() : 0;
        uint32_t spins = 0;
        while (ggml_cuda_ar_signal_get(other_arr) != token) {
            if (timeout_ticks && (++spins & 255u) == 0u && ggml_cuda_ar_ticks() - t0 > timeout_ticks) {
                break;
            }
#ifdef GGML_USE_HIP
            __builtin_amdgcn_s_sleep(4);
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
            __nanosleep(100);
#else
            NO_DEVICE_CODE;
#endif
        }
    }
    if (exchange) {
        __syncthreads();
        __threadfence_system();
    }

    // phase 3: sum with the peer's partial (or take the already reduced value) and write the hyper-connection output
    const int64_t hc_stride  = n_embd;
    const int64_t tok_stride = n_embd * hc;
    {
        for (int i = gtid; i < count_vec; i += gnt) {
            const int off = i * ELEMS_PER_VEC;
            T_wire wire[ELEMS_PER_VEC];
            if (exchange) {
                ggml_cuda_memcpy_1<sizeof(wire)>(wire, &wire_other[off]);
            }
            #pragma unroll
            for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                const int e = off + k;
                const int64_t i0 = e % n_embd;
                const int64_t it = e / n_embd;
                float sum = x[e];
                if (exchange) {
                    sum = ggml_cuda_cast<float>(wire[k]);
                    if (!zero_local) {
                        sum += ggml_cuda_cast<float>(ggml_cuda_cast<T_wire>(x[e]));
                    }
                }
                float * out = dst + it * tok_stride + i0;
                const float * res = residual + it * tok_stride + i0;
                const float * pw  = post + it * sp1;
                for (int64_t idst = 0; idst < hc; ++idst) {
                    float p = use_smem ? post_smem[it * hc + idst] : pw[idst * sp0];
                    if (gate_scale != 0.0f && !use_smem) {
                        p = gate_scale * (1.0f / (1.0f + expf(-p)));
                    }
                    float s = sum * p;
                    s += res[idst * hc_stride];
                    out[idst * hc_stride] = s;
                    if (dst_dump != nullptr && exchange && count > 4096 && token >= 41 && token < 41 + 80) {
                        dst_dump[((size_t) (token - 41) * (size_t) count + (size_t) (it * n_embd + i0)) * (size_t) hc + (size_t) idst] = s;
                    }
                }
            }
        }
        if (bid == 0 && tid < count - tail) {
            const int e = tail + tid;
            const int64_t i0 = e % n_embd;
            const int64_t it = e / n_embd;
            float sum = x[e];
            if (exchange) {
                sum = ggml_cuda_cast<float>(wire_other[e]);
                if (!zero_local) {
                    sum += ggml_cuda_cast<float>(ggml_cuda_cast<T_wire>(x[e]));
                }
            }
            float * out = dst + it * tok_stride + i0;
            const float * res = residual + it * tok_stride + i0;
            const float * pw  = post + it * sp1;
            for (int64_t idst = 0; idst < hc; ++idst) {
                float p = use_smem ? post_smem[it * hc + idst] : pw[idst * sp0];
                if (gate_scale != 0.0f && !use_smem) {
                    p = gate_scale * (1.0f / (1.0f + expf(-p)));
                }
                float s = sum * p;
                s += res[idst * hc_stride];
                out[idst * hc_stride] = s;
                if (dst_dump != nullptr && exchange && count > 4096 && token >= 41 && token < 41 + 80) {
                    dst_dump[((size_t) (token - 41) * (size_t) count + (size_t) (it * n_embd + i0)) * (size_t) hc + (size_t) idst] = s;
                }
            }
        }
    }

    // this block is done with the peer's slot
    if (exchange) {
        __syncthreads();
        if (tid == 0) {
            ggml_cuda_ar_signal_set(my_cons, token);
            __threadfence_system();
        }
        // the next call's token, once every block of this call is past its reads
        if (bid == 0 && tid == 0) {
            *(volatile int *) seq_dev = token + 1;
        }
    }
}

// [TAG_AR_TENSOR_DUMP] device-side per-call dst dump: the kernel copies each big call's dst into its token's slot
// (no host sync, so the exchange is not perturbed); the host writes the buffer at exit.
static float * g_hc_dst_dump[GGML_CUDA_MAX_DEVICES] = {};
static float * g_hc_x_dump[GGML_CUDA_MAX_DEVICES] = {};
static size_t  g_hc_dst_dump_slot[GGML_CUDA_MAX_DEVICES] = {};
static bool    g_hc_dst_dump_registered = false;
static void ggml_cuda_hc_dst_dump_at_exit(void) {
    const char * prefix = getenv("GGML_HC_AR_TENSOR_DUMP");
    if (prefix == nullptr) {
        return;
    }
    for (int d = 0; d < GGML_CUDA_MAX_DEVICES; d++) {
        if (g_hc_dst_dump[d] == nullptr) {
            continue;
        }
        const size_t nbytes = 80 * g_hc_dst_dump_slot[d] * sizeof(float);
        std::vector<char> buf(nbytes);
        if (cudaMemcpy(buf.data(), g_hc_dst_dump[d], nbytes, cudaMemcpyDeviceToHost) == cudaSuccess) {
            char fn[1024];
            snprintf(fn, sizeof fn, "%s.dev%d.dst.bin", prefix, d);
            FILE * o = fopen(fn, "wb");
            if (o) {
                fwrite(buf.data(), 1, nbytes, o);
                fclose(o);
            }
            GGML_LOG_WARN("hc-dst-dump: dev %d %zu bytes -> %s\n", d, nbytes, fn);
        }
        if (g_hc_x_dump[d] != nullptr) {
            const size_t xn = 80 * g_hc_dst_dump_slot[d] / 4 * sizeof(float);
            std::vector<char> xb(xn);
            if (cudaMemcpy(xb.data(), g_hc_x_dump[d], xn, cudaMemcpyDeviceToHost) == cudaSuccess) {
                char fn[1024];
                snprintf(fn, sizeof fn, "%s.dev%d.x.bin", prefix, d);
                FILE * o = fopen(fn, "wb");
                if (o) {
                    fwrite(xb.data(), 1, xn, o);
                    fclose(o);
                }
            }
        }
    }
}

bool ggml_cuda_ar_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * post     = dst->src[2];
    if (x == nullptr || residual == nullptr || post == nullptr) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || residual->type != GGML_TYPE_F32 ||
            post->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(x) || !ggml_is_contiguous(residual) || !ggml_is_contiguous(dst) ||
            post->nb[0] != sizeof(float)) {
        return false;
    }
    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];
    if (x->ne[2] != 1 || x->ne[3] != 1 || residual->ne[0] != n_embd || residual->ne[2] != n_tokens ||
            post->ne[0] != hc || post->ne[1] != n_tokens || dst->ne[0] != n_embd || dst->ne[1] != hc ||
            dst->ne[2] != n_tokens) {
        return false;
    }
    // i32[2] is the meta backend's exchange flag, f32[0] the gate scale (0 = src[2] holds the weights)
    const bool  exchange   = ggml_get_op_params_i32(dst, 2) != 0;
    const float gate_scale = ggml_get_op_params_f32(dst, 0);

    const int count = (int) (n_embd * n_tokens);

    ggml_cuda_ar_pipeline * p = nullptr;
    ggml_cuda_hc_post_ar_state * st = nullptr;
    bool   use_bf16   = false;
    int    rank       = 0;
    int    peer       = 1;
    uint64_t timeout_ticks = 0;
    if (exchange) {
        p = ggml_cuda_ar_pipeline_find(ctx.device);
        if (p == nullptr || p->n_devices != 2) {
            return false;
        }
        rank = p->devices[0] == ctx.device ? 0 : 1;
        peer = 1 - rank;
        use_bf16   = p->bf16_threshold > 0 && (size_t) count * sizeof(float) >= p->bf16_threshold;
        const size_t wire_bytes = (size_t) count * (use_bf16 ? 2 : 4);
        st = ggml_cuda_hc_post_ar_state_get(p, wire_bytes);
        if (st == nullptr) {
            return false;
        }
        timeout_ticks = p->hc_timeout_ticks[rank];
    }
    const bool zero_local = exchange && (x->flags & GGML_TENSOR_FLAG_COMPUTE) == 0;

    ggml_cuda_set_device(ctx.device);
    cudaStream_t stream = ctx.stream();
    const dim3 grid(GGML_CUDA_AR_KERNEL_BLOCKS);
    const dim3 block(256);
    const size_t shmem = gate_scale != 0.0f && n_tokens * hc <= 8192 ? (size_t) n_tokens * hc * sizeof(float) : 0;

    const void * wire_mine  = st != nullptr ? (const void *) st->wire[rank].dev : nullptr;
    const void * wire_other = st != nullptr ? (const void *) st->wire[peer].dev : nullptr;
    const size_t wire_elems = st != nullptr ? st->buf_bytes : 0;
    int * arrival_mine  = st != nullptr ? ggml_cuda_hc_ar_block_int(st->arrival,  0, rank, 0) : nullptr;
    int * arrival_other = st != nullptr ? ggml_cuda_hc_ar_block_int(st->arrival,  0, peer, 0) : nullptr;
    int * consumed_mine = st != nullptr ? ggml_cuda_hc_ar_block_int(st->consumed, 0, rank, 0) : nullptr;
    int * consumed_other = st != nullptr ? ggml_cuda_hc_ar_block_int(st->consumed, 0, peer, 0) : nullptr;
    int * seq_dev = st != nullptr ? st->seq[rank] : nullptr;

    if (getenv("GGML_HC_AR_OP_LOG") && count > 4096) {
        static int n_log = 0;
        if (n_log++ < 8) {
            fprintf(stderr, "hc-ar-op: dev %d rank %d exchange %d zero_local %d count %d n_tokens %lld n_embd %lld hc %lld x_compute %d wire_mine %p wire_other %p wire_elems %zu buf_bytes %zu\n",
                    ctx.device, rank, (int) exchange, (int) zero_local, count, (long long) n_tokens,
                    (long long) n_embd, (long long) hc, (int) ((x->flags & GGML_TENSOR_FLAG_COMPUTE) != 0),
                    wire_mine, wire_other, wire_elems, st != nullptr ? st->buf_bytes : 0);
        }
    }

    if (const char * tdump = getenv("GGML_HC_AR_TENSOR_DUMP"); tdump != nullptr && exchange && count > 4096) {
        const size_t slot = (size_t) count * (size_t) hc;
        if (g_hc_dst_dump[ctx.device] == nullptr || g_hc_dst_dump_slot[ctx.device] < slot) {
            if (g_hc_dst_dump[ctx.device] != nullptr) {
                CUDA_CHECK(cudaFree(g_hc_dst_dump[ctx.device]));
            }
            CUDA_CHECK(cudaMalloc(&g_hc_dst_dump[ctx.device], 80 * slot * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&g_hc_x_dump[ctx.device], 80 * (slot / 4) * sizeof(float)));
            g_hc_dst_dump_slot[ctx.device] = slot;
        }
        if (!g_hc_dst_dump_registered) {
            atexit(ggml_cuda_hc_dst_dump_at_exit);
            g_hc_dst_dump_registered = true;
        }
    }
    float * dst_dump = g_hc_dst_dump[ctx.device];
    float * x_dump   = g_hc_x_dump[ctx.device];
    if (getenv("GGML_HC_AR_TENSOR_DUMP") && count > 4096) {
        static int n_p = 0;
        if (n_p++ < 4) {
            fprintf(stderr, "hc-dump-host: dev %d dst_dump %p slot %zu count %d\n", ctx.device, (void *) dst_dump, g_hc_dst_dump_slot[ctx.device], count);
        }
    }

#define LAUNCH_HC_POST_AR_KERNEL(T_wire) \
    ggml_cuda_hc_post_ar_kernel<T_wire><<<grid, block, shmem, stream>>>( \
        reinterpret_cast<const float *>(x->data), \
        reinterpret_cast<const float *>(residual->data), \
        reinterpret_cast<const float *>(post->data), \
        reinterpret_cast<float *>(dst->data), \
        dst_dump, \
        x_dump, \
        reinterpret_cast<const T_wire *>(wire_mine), \
        reinterpret_cast<const T_wire *>(wire_other), \
        wire_elems / sizeof(T_wire), \
        count, \
        arrival_mine, arrival_other, \
        consumed_mine, consumed_other, \
        seq_dev, \
        n_embd, hc, \
        (int64_t) (post->nb[0] / sizeof(float)), (int64_t) (post->nb[1] / sizeof(float)), \
        exchange, zero_local, gate_scale, \
        timeout_ticks)

    if (use_bf16) {
        LAUNCH_HC_POST_AR_KERNEL(nv_bfloat16);
    } else {
        LAUNCH_HC_POST_AR_KERNEL(float);
    }
#undef LAUNCH_HC_POST_AR_KERNEL
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// the pipeline of a device, for ops that exchange inside their own kernel (the comm context owns it)
static std::mutex g_ar_pipelines_mtx;
static std::vector<ggml_cuda_ar_pipeline *> g_ar_pipelines;

void ggml_cuda_ar_pipeline_register(ggml_cuda_ar_pipeline * p) {
    std::lock_guard<std::mutex> lk(g_ar_pipelines_mtx);
    g_ar_pipelines.push_back(p);
}

void ggml_cuda_ar_pipeline_unregister(ggml_cuda_ar_pipeline * p) {
    std::lock_guard<std::mutex> lk(g_ar_pipelines_mtx);
    g_ar_pipelines.erase(std::remove(g_ar_pipelines.begin(), g_ar_pipelines.end(), p), g_ar_pipelines.end());
}

ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_find(int device) {
    std::lock_guard<std::mutex> lk(g_ar_pipelines_mtx);
    for (ggml_cuda_ar_pipeline * p : g_ar_pipelines) {
        for (int i = 0; i < (int) p->n_devices; i++) {
            if (p->devices[i] == device) {
                return p;
            }
        }
    }
    return nullptr;
}

#else // defined(GGML_USE_MUSA)

// MUSA lacks the host-mapped pinned-memory APIs (cudaHostAllocPortable
// / cudaHostAllocMapped / cudaHostGetDevicePointer) and a device-side
// sleep intrinsic that this implementation relies on, so the internal
// AllReduce is unavailable there. The dispatcher in ggml-cuda.cu treats
// a nullptr pipeline as "init failed" and silently falls back to the meta
// backend's generic AllReduce.
ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_init(const int *, size_t) {
    return nullptr;
}
void ggml_cuda_ar_pipeline_free(ggml_cuda_ar_pipeline *) {
}
bool ggml_cuda_ar_allreduce(ggml_cuda_ar_pipeline *, ggml_backend_t *, ggml_tensor **) {
    return false;
}
void ggml_cuda_ar_pipeline_register(ggml_cuda_ar_pipeline *) {
}
void ggml_cuda_ar_pipeline_unregister(ggml_cuda_ar_pipeline *) {
}
ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_find(int) {
    return nullptr;
}
bool ggml_cuda_ar_hc_post(ggml_backend_cuda_context &, ggml_tensor *) {
    return false;
}

#endif // !defined(GGML_USE_MUSA)

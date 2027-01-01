// aql-bench-kernels.hip - the kernels the AQL dispatch bench launches through HIP (baseline) and
// through AQL packets (subject). The chained forms wait in their prologue on a completion counter
// and add their own blocks at the end, so a dependent launch can go without the packet barrier bit.
// The record's layout (magic, target, counter, check at byte 992 of the argument slot) follows
// Radiance's RadKernelChainFn (abi/rad_abi.h, Apache-2.0, see NOTICE).
#include <hip/hip_runtime.h>
#include <cstdint>

#define BENCH_CHAIN_KARG_OFF  992
#define BENCH_CHAIN_REC_BYTES 32
#define BENCH_CHAIN_MAGIC     0x3130434e48434452ull
#define BENCH_CHAIN_CHECK     0x9e3779b97f4a7c15ull

struct BenchChainRec {
    unsigned long long  magic, target;
    unsigned long long* ctr;
    unsigned long long  check;
};

__device__ __forceinline__ const BenchChainRec* bench_chain_rec() {
    const BenchChainRec* r = (const BenchChainRec*)((const char*)__builtin_amdgcn_kernarg_segment_ptr() +
                                                    BENCH_CHAIN_KARG_OFF);
    const unsigned long long magic = r->magic, target = r->target, check = r->check;
    const unsigned long long* ctr = r->ctr;
    if (magic != BENCH_CHAIN_MAGIC ||
        check != (magic ^ target ^ (unsigned long long)(uintptr_t)ctr ^ BENCH_CHAIN_CHECK))
        return nullptr;
    return r;
}

__device__ __forceinline__ void bench_barrier() {
#ifdef BENCH_CHAIN_RAW_BARRIER
    // the block sync without __syncthreads' SE-scope cache invalidation: the acquire fence below is
    // what makes the previous kernel's writes visible, the barrier only holds the other threads back
    asm volatile("s_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ void bench_chain_wait() {
    const BenchChainRec* r = bench_chain_rec();
    if (!r) return;
    if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
        const unsigned long long target = r->target;
        unsigned long long* ctr = r->ctr;
        int n = 0;
        while (__hip_atomic_load(ctr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < target) {
            if (n++ < 8) __builtin_amdgcn_s_sleep(1);
            else if (gridDim.x * gridDim.y * gridDim.z <= 16) __builtin_amdgcn_s_sleep(1);
            else if (gridDim.x * gridDim.y * gridDim.z <= 64) __builtin_amdgcn_s_sleep(4);
            else __builtin_amdgcn_s_sleep(16);
        }
    }
    bench_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    asm volatile("s_dcache_inv" ::: "memory");
}

__device__ __forceinline__ void bench_chain_done() {
    const BenchChainRec* r = bench_chain_rec();
    if (!r) return;
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    bench_barrier();
    if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0)
        __hip_atomic_fetch_add(r->ctr, 1ull, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}

__device__ __forceinline__ void bench_tiny_body(float* p, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = p[i] * 1.000001f + 0.5f;
}

// Independent work, no chain record: the plain form every HIP graph node is.
__global__ void bench_tiny(float* p, int n) { bench_tiny_body(p, n); }

// The same work, bracketed by the chain wait and completion.
__global__ void bench_tiny_chain(float* p, int n) {
    bench_chain_wait();
    bench_tiny_body(p, n);
    bench_chain_done();
}

// One block, one thread: the pure dispatch floor, no work to speak of.
__global__ void bench_touch(unsigned* x) { if (threadIdx.x == 0 && blockIdx.x == 0) x[0] = 1u; }

__global__ void bench_touch_chain(unsigned* x) {
    bench_chain_wait();
    if (threadIdx.x == 0 && blockIdx.x == 0) x[0] = 1u;
    bench_chain_done();
}

// One block adds one to x[0]: a dependent chain whose result is a single word to check.
__global__ void bench_inc(unsigned* x) { x[0] += 1u; }

__global__ void bench_inc_chain(unsigned* x) {
    bench_chain_wait();
    x[0] += 1u;
    bench_chain_done();
}

extern "C" void bench_launch_tiny(float* p, int n, unsigned blocks, unsigned threads, hipStream_t s) {
    bench_tiny<<<blocks, threads, 0, s>>>(p, n);
}

extern "C" void bench_launch_touch(unsigned* x, hipStream_t s) {
    bench_touch<<<1, 1, 0, s>>>(x);
}

extern "C" void bench_launch_tiny_chain(float* p, int n, unsigned blocks, unsigned threads, hipStream_t s) {
    bench_tiny_chain<<<blocks, threads, 0, s>>>(p, n);
}

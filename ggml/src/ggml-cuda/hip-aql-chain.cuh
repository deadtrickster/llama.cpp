// hip-aql-chain.cuh - device side of the AQL dispatch path: the chain prologue and completion a
// chained kernel brackets its body with. On CUDA/MUSA builds both are no-ops.
//
// A chained kernel reads a 32-byte record from the tail of its argument slot (byte 992 of the 1024
// the AQL runtime gives every dispatch). The record names the queue's completion counter and the
// number of chained blocks issued before this launch; the kernel's blocks wait for the counter to
// reach that number, then add their own one each when they finish. So a chained launch behind
// another chained one needs neither the packet processor's barrier bit nor its acquire, and a
// dependent kernel boundary costs the launch floor instead of the barrier.
//
// Every block must reach ggml_aql_chain_done() exactly once, so a kernel that returns early keeps
// its body in a __device__ function called from between the wait and the done.
//
// The layout follows Radiance's RadKernelChainFn (abi/rad_abi.h) and libr4d/r4d_chain.h, from
// Radiance (https://codeberg.org/StillDeadcode/radiance, commit fdf733d9, v2.13.0), licensed under
// the Apache License, Version 2.0 (see NOTICE and licenses/Apache-2.0.txt). Changes: renamed to
// ggml_aql_*, the wait and done are inline PTX with no scalar-cache invalidate, and CUDA/MUSA get
// no-ops.
#pragma once

#include <cstdint>

#define GGML_AQL_CHAIN_KARG_OFF  992
#define GGML_AQL_CHAIN_REC_BYTES 32
#define GGML_AQL_CHAIN_MAGIC     0x3130434e48434452ull
#define GGML_AQL_CHAIN_CHECK     0x9e3779b97f4a7c15ull

#if defined(GGML_USE_HIP)

#include <hip/hip_runtime.h>

// The AQL runtime's kernarg ring (base, bytes), published by the runtime when the device comes up.
// A kernel launched by HIP is not in that ring and must not read the record at the tail of its
// argument segment: HIP sizes the segment to the kernel's own arguments and the read past its end
// faults (mul_mat_q at a 32k prefill, 2027-01-01). Unset (both zero) means no AQL dispatch at all.
__device__ unsigned long long ggml_aql_ring[2] = { 0ull, 0ull };

#if defined(__HIP_DEVICE_COMPILE__)

struct ggml_aql_chain_rec {
    unsigned long long  magic, target;
    unsigned long long* ctr;
    unsigned long long  check;
};

__device__ __forceinline__ const ggml_aql_chain_rec* ggml_aql_chain_get() {
    const unsigned long long base = ggml_aql_ring[0], bytes = ggml_aql_ring[1];
    const uintptr_t karg = (uintptr_t)__builtin_amdgcn_kernarg_segment_ptr();
    if (!bytes || karg < base || karg + GGML_AQL_CHAIN_KARG_OFF + GGML_AQL_CHAIN_REC_BYTES > base + bytes)
        return nullptr;
    const ggml_aql_chain_rec* r = (const ggml_aql_chain_rec*)(karg + GGML_AQL_CHAIN_KARG_OFF);
    const unsigned long long magic = r->magic, target = r->target, check = r->check;
    const unsigned long long* ctr = r->ctr;
    if (magic != GGML_AQL_CHAIN_MAGIC ||
        check != (magic ^ target ^ (unsigned long long)(uintptr_t)ctr ^ GGML_AQL_CHAIN_CHECK))
        return nullptr;
    return r;
}

// Every block waits for the chained blocks issued before it. The acquire has to cover every read
// behind it: an agent-scope fence empties the vector caches, and the scalar data cache (which
// serves a load every lane shares: a row's scale, a routing count) needs its own invalidate.
__device__ __forceinline__ void ggml_aql_chain_wait() {
    const ggml_aql_chain_rec* r = ggml_aql_chain_get();
    if (!r) return;
    if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
        const unsigned long long target = r->target;
        unsigned long long* ctr = r->ctr;
        const unsigned nblk = gridDim.x * gridDim.y * gridDim.z;
        int n = 0;
        while (__hip_atomic_load(ctr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < target) {
            if (n++ < 8) __builtin_amdgcn_s_sleep(1);
            else if (nblk <= 16) __builtin_amdgcn_s_sleep(1);
            else if (nblk <= 64) __builtin_amdgcn_s_sleep(4);
            else __builtin_amdgcn_s_sleep(16);
        }
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    asm volatile("s_dcache_inv" ::: "memory");
}

__device__ __forceinline__ void ggml_aql_chain_done() {
    const ggml_aql_chain_rec* r = ggml_aql_chain_get();
    if (!r) return;
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0)
        __hip_atomic_fetch_add(r->ctr, 1ull, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}

#else  // the host pass parses a kernel's body and never runs it

__device__ inline void ggml_aql_chain_wait() {}
__device__ inline void ggml_aql_chain_done() {}

#endif  // __HIP_DEVICE_COMPILE__

#else  // CUDA and MUSA: no AQL queue, the prologue does nothing

__device__ __forceinline__ void ggml_aql_chain_wait() {}
__device__ __forceinline__ void ggml_aql_chain_done() {}

#endif  // GGML_USE_HIP

#include "p2p-probe.cuh"
#include "p2p-probe-host.h"
#include "common.cuh"

#include <vector>

static constexpr int P2P_PROBE_THREADS = 256;

static __global__ void p2p_probe_copy_xor(uint32_t * __restrict__ dst, const uint32_t * __restrict__ src,
        const size_t n, const uint32_t mask) {
    const size_t i = (size_t) blockIdx.x*P2P_PROBE_THREADS + threadIdx.x;
    if (i < n) {
        dst[i] = src[i] ^ mask;
    }
}

bool ggml_cuda_p2p_probe_pair(int a, int b, std::string & reason) {
    constexpr size_t n_words = 16384;
    constexpr size_t n_bytes = n_words*sizeof(uint32_t);

    uint32_t * d_a = nullptr;
    uint32_t * d_b = nullptr;
    cudaStream_t st_a = nullptr;
    cudaStream_t st_b = nullptr;

    const auto cleanup = [&]() {
        if (st_a) { cudaSetDevice(a); cudaStreamDestroy(st_a); }
        if (st_b) { cudaSetDevice(b); cudaStreamDestroy(st_b); }
        if (d_a)  { cudaSetDevice(a); cudaFree(d_a); }
        if (d_b)  { cudaSetDevice(b); cudaFree(d_b); }
        (void) cudaGetLastError();
    };
    const auto fail = [&](const char * stage, cudaError_t err) {
        reason = std::string(stage) + ": " + cudaGetErrorString(err);
        cleanup();
        return false;
    };

    cudaError_t e;
    cudaSetDevice(a);
    if ((e = cudaMalloc(&d_a, n_bytes)) != cudaSuccess || (e = cudaStreamCreateWithFlags(&st_a, cudaStreamNonBlocking)) != cudaSuccess) {
        return fail("alloc a", e);
    }
    cudaSetDevice(b);
    if ((e = cudaMalloc(&d_b, n_bytes)) != cudaSuccess || (e = cudaStreamCreateWithFlags(&st_b, cudaStreamNonBlocking)) != cudaSuccess) {
        return fail("alloc b", e);
    }

    std::vector<uint32_t> src(n_words), got(n_words);
    const uint32_t tag = ((uint32_t) (a & 0xff) << 8) | (uint32_t) (b & 0xff);

    // the four ways a word crosses the link: peer DMA b -> a and a -> b, a kernel on a reading b and writing b
    struct pass { const char * name; uint32_t seed; bool kernel; bool to_b; uint32_t mask; };
    const pass passes[] = {
        { "peer copy b -> a",    0x11110001u, false, false, 0u          },
        { "peer copy a -> b",    0x22220002u, false, true,  0u          },
        { "kernel on a reads b", 0x33330003u, true,  false, 0x5A5A5A5Au },
        { "kernel on a writes b", 0x44440004u, true, true,  0xA5A5A5A5u },
    };
    for (const pass & p : passes) {
        ggml_cuda_p2p::fill(src, p.seed ^ tag);
        uint32_t * d_from = p.to_b ? d_a : d_b;
        uint32_t * d_to   = p.to_b ? d_b : d_a;
        const int  from   = p.to_b ? a : b;
        const int  to     = p.to_b ? b : a;
        cudaStream_t st_from = p.to_b ? st_a : st_b;
        cudaStream_t st_to   = p.to_b ? st_b : st_a;

        cudaSetDevice(to);
        if ((e = cudaMemsetAsync(d_to, 0xCD, n_bytes, st_to)) != cudaSuccess || (e = cudaStreamSynchronize(st_to)) != cudaSuccess) {
            return fail(p.name, e);
        }
        cudaSetDevice(from);
        if ((e = cudaMemcpyAsync(d_from, src.data(), n_bytes, cudaMemcpyHostToDevice, st_from)) != cudaSuccess ||
            (e = cudaStreamSynchronize(st_from)) != cudaSuccess) {
            return fail(p.name, e);
        }
        // the copy or the kernel runs on a's stream either way
        cudaSetDevice(a);
        if (p.kernel) {
            p2p_probe_copy_xor<<<(unsigned) ((n_words + P2P_PROBE_THREADS - 1)/P2P_PROBE_THREADS), P2P_PROBE_THREADS, 0, st_a>>>(
                d_to, d_from, n_words, p.mask);
            e = cudaGetLastError();
        } else {
            e = cudaMemcpyPeerAsync(d_to, to, d_from, from, n_bytes, st_a);
        }
        if (e != cudaSuccess || (e = cudaStreamSynchronize(st_a)) != cudaSuccess) {
            return fail(p.name, e);
        }
        cudaSetDevice(to);
        if ((e = cudaMemcpyAsync(got.data(), d_to, n_bytes, cudaMemcpyDeviceToHost, st_to)) != cudaSuccess ||
            (e = cudaStreamSynchronize(st_to)) != cudaSuccess) {
            return fail(p.name, e);
        }
        if (!ggml_cuda_p2p::check(got, src, p.mask, p.name, reason)) {
            cleanup();
            return false;
        }
    }
    cleanup();
    return true;
}

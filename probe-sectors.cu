// Is a strided weight read that touches only SEG bytes per row actually penalised by the DRAM
// sector, and by how much? This is the premise of the "make KS bigger" plan: if achieved bandwidth
// does not scale with SEG, then KS is not the lever and the remaining gap is elsewhere.
//
// Each block owns 128 consecutive rows of a row-major matrix whose row stride is RSTR bytes (the
// Darwin expert row: 2560 q8_0 values = 2720 B). Per step it reads SEG bytes of each of its 128
// rows, then moves to the next SEG-byte window of the same rows - exactly what the kernel's staging
// does per k-step. Nothing is staged to LDS and no mma runs, so the only thing left is the read.
//
//   hipcc -O3 --offload-arch=gfx1151 -o /tmp/sectors probe-sectors.cu && /tmp/sectors
#include <cstdio>
#include <cstdint>
#include <hip/hip_runtime.h>

#define CK(x) do { hipError_t e_ = (x); if (e_) { printf("hip %s @%d\n", hipGetErrorString(e_), __LINE__); exit(1); } } while (0)

constexpr int ROWS = 128;
constexpr int RSTR = 2720;                 // bytes per row, like a 2560-value q8_0 row

template <int SEG>
__global__ void __launch_bounds__(256) read_rows(const char * __restrict__ m, int64_t nsteps,
                                                 float * __restrict__ sink) {
    extern __shared__ uint4 buf[];                    // SEG bytes per row, one step
    const int tid = threadIdx.x;
    const int nvec = SEG / 16;                        // 16-byte vectors per row per step
    float acc = 0.0f;

    const char * base = m + (int64_t) blockIdx.x * ROWS * RSTR;

    for (int64_t st = 0; st < nsteps; ++st) {
        // 256 threads cover ROWS * nvec vectors
#pragma unroll
        for (int i = tid; i < ROWS * nvec; i += 256) {
            const int row = i / nvec, v = i % nvec;
            const uint4 x = *(const uint4 *) (base + (int64_t) row * RSTR + st * SEG + v * 16);
            buf[i] = x;
        }
        __syncthreads();
#pragma unroll
        for (int i = tid; i < ROWS * nvec; i += 256) {
            const uint4 x = buf[i];
            acc += (float) (x.x ^ x.y ^ x.z ^ x.w);
        }
        __syncthreads();
    }
    if (acc == 12345.678f) sink[0] = acc;             // keep the loads alive
}

template <int SEG>
float run(const char * m, float * sink, int nblocks, int reps) {
    const int64_t nsteps = RSTR / SEG;
    const size_t smem = (size_t) ROWS * SEG;
    CK(hipFuncSetAttribute((const void *) read_rows<SEG>, hipFuncAttributeMaxDynamicSharedMemorySize, (int) smem));
    read_rows<SEG><<<nblocks, 256, smem>>>(m, nsteps, sink); CK(hipGetLastError());
    CK(hipDeviceSynchronize());
    hipEvent_t e0, e1; (void) hipEventCreate(&e0); (void) hipEventCreate(&e1);
    (void) hipEventRecord(e0);
    for (int i = 0; i < reps; ++i) read_rows<SEG><<<nblocks, 256, smem>>>(m, nsteps, sink);
    (void) hipEventRecord(e1); CK(hipDeviceSynchronize());
    float ms; (void) hipEventElapsedTime(&ms, e0, e1);
    return ms / reps;
}

int main() {
    const int nblocks = 2560;                          // like the real call: 5 row groups x 512 experts
    const int64_t bytes = (int64_t) nblocks * ROWS * RSTR;

    char * m; float * sink;
    CK(hipMalloc(&m, bytes));
    CK(hipMemset(m, 0x3f, bytes));
    CK(hipMalloc(&sink, sizeof(float)));
    printf("matrix %lld MB, %d blocks x %d rows, row stride %d B\n\n",
           (long long) (bytes >> 20), nblocks, ROWS, RSTR);
    printf("%6s  %8s  %12s  %12s\n", "SEG B", "ms", "useful GB/s", "x vs 12 B");

    float ref = 0.0f;
#define ONES(SEG) do { \
        const float ms = run<SEG>(m, sink, nblocks, 5); \
        const double use = (double) nblocks * ROWS * RSTR / (ms * 1e-3) / 1e9; \
        if ((SEG) == 12) ref = (float) use; \
        printf("%6d  %8.3f  %12.1f  %12.2f\n", (SEG), ms, use, use / ref); \
    } while (0)

    ONES(12);     // q5_1 at KS=32
    ONES(18);     // q4_K at KS=32
    ONES(34);     // q8_0 at KS=32
    ONES(68);     // q8_0 at KS=64
    ONES(72);     // q4_K at KS=128
    ONES(144);    // q4_K at KS=256 (a whole quant block)
    ONES(2720);   // the whole row in one step: the streaming reference
#undef ONES
    return 0;
}

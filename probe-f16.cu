// fp16 WMMA layout probe for gfx1151 - the same questions probe-wmma.cu answered for int8:
// how many k does one call cover, which (row, token) is each accumulator register, and do the
// A and B fragment loads agree on the k order.  Build and run:
//   /opt/rocm/core-7.14/bin/hipcc --offload-arch=gfx1151 -O2 probe-f16.cu -o /tmp/p16
//   sg render -c "LD_LIBRARY_PATH=/opt/rocm/core-7.14/lib /tmp/p16"
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#define KSPAN 32   // halves per row in the probe buffer
#define KBASE 0    // which 16 halves of the row each lane takes: 0 for both half-warps

using v16h = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using v8f  = __attribute__((__vector_size__(8 * sizeof(float)))) float;

// Both fragments: lane l takes 16 consecutive halfs starting at (row l&15)*KSPAN + (l>>4)*16.
// If one call covers K=16 with the hi half-warp duplicating, the (l>>4)*16 term is wrong and the
// results show it; if it covers K=32 across the two half-warps, P4 below says 32*33/2.
__device__ __forceinline__ v16h ld_frag(const _Float16 * p) {
    const int l = threadIdx.x;
    const _Float16 * q = p + (l & 15) * KSPAN + KBASE;
    v16h r;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        r[j] = q[j];
    }
    return r;
}

__global__ void probe(const _Float16 * A, const _Float16 * B, int32_t * out, int ncall) {
    v16h a = ld_frag(A), b = ld_frag(B);
    v8f d = { 0, 0, 0, 0, 0, 0, 0, 0 };
    d = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, d);
    if (ncall == 2) {
        // second call on the other 16 halves of each row, to test whether K=32 spans two calls
        const _Float16 * a2 = A + (threadIdx.x & 15) * KSPAN + (threadIdx.x >> 4) * 16 + 16;
        const _Float16 * b2 = B + (threadIdx.x & 15) * KSPAN + (threadIdx.x >> 4) * 16 + 16;
        v16h a3, b3;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            a3[j] = (threadIdx.x < 16) ? a2[j] : A[(threadIdx.x & 15) * KSPAN + j];
            b3[j] = (threadIdx.x < 16) ? b2[j] : B[(threadIdx.x & 15) * KSPAN + j];
        }
        d = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a3, b3, d);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        out[threadIdx.x * 8 + i] = __float_as_int(d[i]);
    }
}

static void show(const char * title, const int32_t * h) {
    printf("\n%s\n", title);
    for (int l = 0; l < 32; ++l) {
        printf(" %2d :", l);
        for (int i = 0; i < 8; ++i) {
            union { int32_t i; float f; } u;
            u.i = h[l * 8 + i];
            printf(" %8.1f", u.f);
        }
        printf("\n");
    }
}

int main() {
    _Float16 *A, *B;
    int32_t * out;
    const int N = 16 * KSPAN;
    _Float16 hA[N], hB[N];
    int32_t h[32 * 8];
    hipMalloc(&A, N * 2); hipMalloc(&B, N * 2); hipMalloc(&out, sizeof(h));

    // Q1: A[r][k] = r+1, B = 1  -> D = K*(r+1)
    for (int r = 0; r < 16; ++r)
        for (int k = 0; k < KSPAN; ++k) hA[r * KSPAN + k] = __float2half((float) (r + 1));
    for (int i = 0; i < N; ++i) hB[i] = __float2half(1.0f);
    hipMemcpy(A, hA, N * 2, hipMemcpyHostToDevice); hipMemcpy(B, hB, N * 2, hipMemcpyHostToDevice);
    probe<<<1, 32>>>(A, B, out, 1);
    hipMemcpy(h, out, sizeof(h), hipMemcpyDeviceToHost);
    show("Q1 A=r+1, B=1  (value = K*(r+1); 16*hi => row 2i+hi as in int8)", h);

    // Q2: A = 1, B[t][k] = t+1  -> D = K*(t+1)
    for (int i = 0; i < N; ++i) hA[i] = __float2half(1.0f);
    for (int t = 0; t < 16; ++t)
        for (int k = 0; k < KSPAN; ++k) hB[t * KSPAN + k] = __float2half((float) (t + 1));
    hipMemcpy(A, hA, N * 2, hipMemcpyHostToDevice); hipMemcpy(B, hB, N * 2, hipMemcpyHostToDevice);
    probe<<<1, 32>>>(A, B, out, 1);
    hipMemcpy(h, out, sizeof(h), hipMemcpyDeviceToHost);
    show("Q2 A=1, B=t+1  (which token each acc is)", h);

    // Q3: A[r][k] = k+1, B = 1  -> 136 = 16 k used, 528 = 32 k used
    for (int r = 0; r < 16; ++r)
        for (int k = 0; k < KSPAN; ++k) hA[r * KSPAN + k] = __float2half((float) (k + 1));
    for (int i = 0; i < N; ++i) hB[i] = __float2half(1.0f);
    hipMemcpy(A, hA, N * 2, hipMemcpyHostToDevice); hipMemcpy(B, hB, N * 2, hipMemcpyHostToDevice);
    probe<<<1, 32>>>(A, B, out, 1);
    hipMemcpy(h, out, sizeof(h), hipMemcpyDeviceToHost);
    show("Q3 A=k+1, B=1  (136 = 16 k, 528 = 32 k)", h);

    // Q4: A[r][k] = k+1, B[t][k] = (k==t) -> diag(1..16) means the two k orders agree
    for (int r = 0; r < 16; ++r)
        for (int k = 0; k < KSPAN; ++k) hA[r * KSPAN + k] = __float2half((float) (k + 1));
    for (int t = 0; t < 16; ++t)
        for (int k = 0; k < KSPAN; ++k) hB[t * KSPAN + k] = __float2half(k == t ? 1.0f : 0.0f);
    hipMemcpy(A, hA, N * 2, hipMemcpyHostToDevice); hipMemcpy(B, hB, N * 2, hipMemcpyHostToDevice);
    probe<<<1, 32>>>(A, B, out, 1);
    hipMemcpy(h, out, sizeof(h), hipMemcpyDeviceToHost);
    show("Q4 A=k+1, B=identity (diag(1..16) => k orders agree)", h);

    // Q5: random matmul against the CPU with acc[l][i] = D[2i + (l>>4)][l&15], K = 16
    {
        int32_t seed = 99;
        auto rnd = [&](int lo, int hi) {
            seed = seed * 1103515245 + 12345;
            return lo + (int) ((seed >> 16) % (hi - lo + 1));
        };
        for (int r = 0; r < 16; ++r)
            for (int k = 0; k < KSPAN; ++k) hA[r * KSPAN + k] = __float2half((float) rnd(-8, 8));
        for (int t = 0; t < 16; ++t)
            for (int k = 0; k < KSPAN; ++k) hB[t * KSPAN + k] = __float2half((float) rnd(-8, 8));
        hipMemcpy(A, hA, N * 2, hipMemcpyHostToDevice);
        hipMemcpy(B, hB, N * 2, hipMemcpyHostToDevice);
        probe<<<1, 32>>>(A, B, out, 1);
        hipMemcpy(h, out, sizeof(h), hipMemcpyDeviceToHost);
        int bad = 0;
        for (int l = 0; l < 32; ++l) {
            for (int i = 0; i < 8; ++i) {
                const int r = 2 * i + (l >> 4), t = l & 15;
                float ref = 0;
                for (int k = 0; k < 16; ++k) {
                    ref += __half2float(hA[r * KSPAN + k]) * __half2float(hB[t * KSPAN + k]);
                }
                union { int32_t i; float f; } u;
                u.i = h[l * 8 + i];
                if (fabsf(u.f - ref) > 1e-2f * (1.0f + fabsf(ref))) {
                    if (bad < 8) printf("  MISMATCH l=%2d i=%d r=%2d t=%2d gpu=%9.2f cpu=%9.2f\n", l, i, r, t, u.f, ref);
                    ++bad;
                }
            }
        }
        printf("\nQ5 random, acc[l][i]=D[2i+(l>>4)][l&15], K=16: %s (%d bad)\n", bad ? "WRONG" : "OK", bad);
    }
    hipFree(A); hipFree(B); hipFree(out);
    return 0;
}

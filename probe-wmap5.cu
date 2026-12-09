// Pin the A-operand layout with A marking BOTH indices: A[r][c] = r*16 + c, B = identity, so D = A.
// Read with the store both wmap probes agreed on: acc[l] -> D[row = lane&15][col = 2l + (lane>>4)].
// If out[r][c] == r*16 + c then `&A[lane&15][0]` is the A layout; the printout otherwise shows what
// the hardware actually read into each (row, col).
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>

using v16 = __attribute__((ext_vector_type(16))) short;
using v8f = __attribute__((ext_vector_type(8)))  float;

static __device__ const half * afrag(int cand, const half (*A)[40], int lane) {
    switch (cand) {
        case 0: return &A[lane & 15][0];                       // what the kernel does
        case 1: return &A[lane >> 1][(lane & 1) * 8];          // 8 halves per lane, 2 lanes per row
        case 2: return &A[lane & 15][(lane >> 4) * 8];
        case 3: return &A[(lane & 15)][(lane >> 4) * 8 + 8];
        case 4: return &A[lane & 15][8];
        case 5: return &A[(lane >> 1) & 7][(lane & 1) * 8];
    }
    return &A[0][0];
}

__global__ void k(float * out, int na) {
    __shared__ __align__(32) half A[16][40];
    __shared__ __align__(32) half B[16][40];
    const int lane = threadIdx.x & 31;

    for (int i = lane; i < 16 * 40; i += 32) {
        const int r = i / 40, c = i % 40;
        A[r][c] = __float2half((float) (c < 16 ? r * 16 + c : 0));
        B[r][c] = __float2half((float) (c < 16 ? (r == c ? 1 : 0) : 0));
    }
    __syncwarp();

    const v16 af = *(const v16 *) afrag(na, A, lane);
    const v16 bf = *(const v16 *) &B[lane & 15][0];
    v8f d8 = {};
    *(v8f *) &d8 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, *(const v8f *) &d8);
    const float * dv = (const float *) &d8;

    for (int l = 0; l < 8; ++l) out[(lane & 15) * 16 + (2 * l + (lane >> 4))] = dv[l];
}

int main() {
    float * d;
    hipMalloc(&d, 16 * 16 * sizeof(float));
    for (int na = 0; na <= 5; ++na) {
        hipMemset(d, 0, 16 * 16 * sizeof(float));
        k<<<1, 32>>>(d, na);
        float h[256];
        hipMemcpy(h, d, sizeof(h), hipMemcpyDeviceToHost);
        int bad = 0;
        for (int r = 0; r < 16; ++r) for (int c = 0; c < 16; ++c) if (h[r*16+c] != (float)(r*16+c)) ++bad;
        printf("A-load %d: %s\n", na, bad ? "wrong" : "CORRECT (out == A)");
        if (na == 0) {
            for (int r = 0; r < 4; ++r) {
                printf("     out row %d: ", r);
                for (int c = 0; c < 8; ++c) printf("%4.0f", h[r * 16 + c]);
                printf("\n");
            }
        }
    }
    return 0;
}

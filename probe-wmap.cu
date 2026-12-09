// What is the real lane->(row,col) layout of __builtin_amdgcn_wmma_f32_16x16x16_f16_w32?
// A[r][c] = r, B = identity, so A*B = A: out[r][c] must read r.
// The load and store below use the mapping the MoE kernel assumes. Where out[r][c] != r, the
// printout says which (lane, register) held which row.
//
//   hipcc -O2 --offload-arch=gfx1151 -o /tmp/wmap probe-wmap.cu && /tmp/wmap
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstring>

using v16 = __attribute__((ext_vector_type(16))) short;
using v8f = __attribute__((ext_vector_type(8)))  float;

__global__ void k(float * out) {
    __shared__ __align__(32) half A[16][16];
    __shared__ __align__(32) half B[16][16];
    const int lane = threadIdx.x;

    for (int i = lane; i < 256; i += 32) {
        A[i / 16][i % 16] = __float2half((float) (i / 16));       // A[r][c] = r
        B[i / 16][i % 16] = __float2half((float) (i % 16 == i / 16 ? 1 : 0));  // identity
    }
    __syncwarp();

    // what the MoE kernel does: each lane takes 16 halves of row (lane>>4) starting at column 0
    const v16 af = *(const v16 *) &A[lane >> 4][0];
    const v16 bf = *(const v16 *) &B[lane >> 4][0];
    v8f d = {};
    for (int i = 0; i < 8; ++i) ((float *) &d)[i] = 0.0f;
    *(v8f *) &d = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, *(const v8f *) &d);

    // what the MoE kernel assumes for D: acc[i] = D[2*i + (lane>>4)][lane & 15]
    const float * dv = (const float *) &d;
    for (int i = 0; i < 8; ++i) {
        const int r = 2 * i + (lane >> 4);
        const int c = lane & 15;
        out[r * 16 + c] = dv[i];
    }
}

int main() {
    float * d_out;
    hipMalloc(&d_out, 16 * 16 * sizeof(float));
    k<<<1, 32>>>(d_out);
    hipDeviceSynchronize();
    float h[256];
    hipMemcpy(h, d_out, sizeof(h), hipMemcpyDeviceToHost);

    printf("out[r][c] (want r in every column):\n     ");
    for (int c = 0; c < 16; ++c) printf("%4d", c);
    printf("\n");
    for (int r = 0; r < 16; ++r) {
        printf("%3d: ", r);
        for (int c = 0; c < 16; ++c) printf("%4.0f", h[r * 16 + c]);
        printf("\n");
    }
    int bad = 0;
    for (int r = 0; r < 16; ++r) for (int c = 0; c < 16; ++c) if (h[r*16+c] != (float) r) ++bad;
    printf(bad ? "\n%d of 256 wrong -> the assumed layout is WRONG\n" : "\nlayout correct\n", bad);
    return 0;
}

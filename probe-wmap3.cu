// Pin the A and B fragment layouts with asymmetric matrices: A = identity, B[r][c] = r*16 + c.
// D = A*B = B, so a correct (A-load, B-load) prints out[r][c] == r*16 + c.
// D-store is fixed to the mapping probe-wmap2 confirmed: D[2i + (lane>>4)][lane & 15].
//   hipcc -O2 --offload-arch=gfx1151 -o /tmp/wmap3 probe-wmap3.cu && LD_LIBRARY_PATH=/opt/rocm/core-7.14/lib /tmp/wmap3
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>

using v16 = __attribute__((ext_vector_type(16))) short;
using v8f = __attribute__((ext_vector_type(8)))  float;

static __device__ const half * frag(int cand, const half (*X)[40], int lane) {
    switch (cand) {
        case 0: return &X[lane >> 4][0];
        case 1: return &X[lane >> 1][(lane & 1) * 8];
        case 2: return &X[lane & 15][(lane >> 4) * 8];
        case 3: return &X[lane >> 4][(lane & 1) * 8];
        case 4: return &X[lane & 15][0];
        case 5: return &X[(lane >> 1) & 15][(lane & 1) * 8];
        case 6: return &X[(lane & 7) * 2 + (lane >> 4)][0];
        case 7: return &X[lane & 15][(lane >> 4) * 8 + 4];
        case 8: return &X[lane >> 4][(lane & 1) * 16];
        case 9: return &X[(lane >> 4) * 8 + (lane & 7)][0];
    }
    return &X[0][0];
}

__global__ void k(float * out, int na, int nb) {
    __shared__ __align__(32) half A[16][40];
    __shared__ __align__(32) half B[16][40];
    const int lane = threadIdx.x & 31;

    for (int i = lane; i < 16 * 40; i += 32) {
        const int r = i / 40, c = i % 40;
        A[r][c] = __float2half((float) (c < 16 ? (r == c ? 1 : 0) : 0));
        B[r][c] = __float2half((float) (c < 16 ? r * 16 + c : 0));
    }
    __syncwarp();

    const v16 af = *(const v16 *) frag(na, A, lane);
    const v16 bf = *(const v16 *) frag(nb, B, lane);
    v8f d8 = {};
    *(v8f *) &d8 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, *(const v8f *) &d8);
    const float * dv = (const float *) &d8;

    for (int i = 0; i < 8; ++i) {
        out[(2 * i + (lane >> 4)) * 16 + (lane & 15)] = dv[i];
    }
}

int main() {
    float * d;
    hipMalloc(&d, 16 * 16 * sizeof(float));
    printf("A = identity, B[r][c] = r*16+c. Combos with out == B exactly:\n");
    int found = 0;
    for (int na = 0; na <= 9; ++na) {
        for (int nb = 0; nb <= 9; ++nb) {
            hipMemset(d, 0, 16 * 16 * sizeof(float));
            k<<<1, 32>>>(d, na, nb);
            float h[256];
            hipMemcpy(h, d, sizeof(h), hipMemcpyDeviceToHost);
            int bad = 0;
            for (int r = 0; r < 16; ++r) for (int c = 0; c < 16; ++c)
                if (h[r * 16 + c] != (float) (r * 16 + c)) ++bad;
            if (!bad) { printf("  A=%d B=%d  CORRECT\n", na, nb); ++found; }
        }
    }
    if (!found) printf("  none\n");
    return 0;
}

// Which (A-load, B-load, D-store) combination is the real wmma layout on gfx1151?
// A[r][c] = r, B = identity, so A*B = A: a correct combination prints out[r][c] == r for all 256.
//   hipcc -O2 --offload-arch=gfx1151 -o /tmp/wmap2 probe-wmap2.cu && LD_LIBRARY_PATH=/opt/rocm/core-7.14/lib /tmp/wmap2
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>

using v16 = __attribute__((ext_vector_type(16))) short;
using v8f = __attribute__((ext_vector_type(8)))  float;

static __device__ const half * aload(int cand, const half (*A)[32], int lane) {
    switch (cand) {
        case 0: return &A[lane >> 4][0];                     // what the MoE kernel does now
        case 1: return &A[lane >> 1][(lane & 1) * 8];         // 8 halves per lane, all 256 covered
        case 2: return &A[lane & 15][(lane >> 4) * 8];
        case 3: return &A[lane >> 4][(lane & 1) * 8];
        case 4: return &A[lane & 15][0];
        case 5: return &A[(lane & 7) * 2 + (lane >> 4)][0];
        case 6: return &A[lane & 15][(lane >> 4) * 8 + 0];   // same as 2, kept for clarity
        case 7: return &A[(lane >> 1) & 15][(lane & 1) * 8];
    }
    return &A[0][0];
}

__global__ void k(float * out, int na, int nb, int nd) {
    __shared__ __align__(32) half A[16][32];   // 32 wide so a 16-half read never runs off the row
    __shared__ __align__(32) half B[16][32];
    const int lane = threadIdx.x & 31;

    for (int i = lane; i < 512; i += 32) {
        const int r = i / 32, c = i % 32;
        A[r][c] = __float2half((float) (c < 16 ? r : 0));
        B[r][c] = __float2half((float) (c < 16 ? (r == c ? 1 : 0) : 0));
    }
    __syncwarp();

    const v16 af = *(const v16 *) aload(na, A, lane);
    const v16 bf = *(const v16 *) aload(nb, B, lane);
    v8f c8 = {};
    *(v8f *) &c8 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, *(const v8f *) &c8);
    const float * dv = (const float *) &c8;

    for (int i = 0; i < 8; ++i) {
        int r, cc;
        switch (nd) {
            case 0: r = 2 * i + (lane >> 4);    cc = lane & 15; break;   // MoE kernel's assumption
            case 1: r = lane & 15;              cc = (lane >> 4) * 8 + i; break;
            case 2: r = (lane >> 4) * 8 + i;    cc = lane & 15; break;
            case 3: r = (i & 3) * 4 + (lane >> 4) * 2 + (i >> 2); cc = lane & 15; break;
            case 4: r = 2 * (i >> 1) + (lane >> 4); cc = (i & 1) * 8 + (lane & 7); break;
            case 5: r = i * 2 + (lane >> 4);    cc = lane & 15; break;
            default: r = i; cc = lane & 15; break;
        }
        out[r * 16 + cc] = dv[i];
    }
}

int main() {
    float * d;
    hipMalloc(&d, 16 * 16 * sizeof(float));
    printf("combos that reproduce out[r][c] == r (A-load, B-load, D-store):\n");
    for (int na = 0; na <= 7; ++na) {
        for (int nb = 0; nb <= 7; ++nb) {
            for (int nd = 0; nd <= 6; ++nd) {
                hipMemset(d, 0, 16 * 16 * sizeof(float));
                k<<<1, 32>>>(d, na, nb, nd);
                float h[256];
                hipMemcpy(h, d, sizeof(h), hipMemcpyDeviceToHost);
                int bad = 0;
                for (int r = 0; r < 16; ++r) for (int c = 0; c < 16; ++c) if (h[r*16+c] != (float) r) ++bad;
                if (!bad) printf("  A=%d B=%d D=%d  CORRECT\n", na, nb, nd);
            }
        }
    }
    printf("done\n");
    return 0;
}

// B-operand layout for __builtin_amdgcn_wmma_f32_16x16x16_f16_w32 on gfx1151.
// A = identity (loaded row = lane&15, the form probe-wmap2 pinned for A), so D[k][n] = B_hw[k][n].
// The source slab S is filled with S[r][c] = r*16 + c.
//   * if the hardware wants B as [k][n]  -> out[r][c] == r*16 + c
//   * if it wants B as [n][k] (my MoE slab layout) -> out[r][c] == c*16 + r
// Candidate B loads include the contiguous form and the strided gather ggml's load_ldmatrix_trans uses.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>

using v16 = __attribute__((ext_vector_type(16))) short;
using v8f = __attribute__((ext_vector_type(8)))  float;

__global__ void k(float * out, int nb) {
    __shared__ __align__(32) half A[16][40];
    __shared__ __align__(32) half S[40][40];
    const int lane = threadIdx.x & 31;

    for (int i = lane; i < 16 * 40; i += 32) {
        const int r = i / 40, c = i % 40;
        A[r][c] = __float2half((float) (c < 16 ? (r == c ? 1 : 0) : 0));
    }
    for (int i = lane; i < 40 * 40; i += 32) {
        const int r = i / 40, c = i % 40;
        S[r][c] = __float2half((float) (r * 16 + c));
    }
    __syncwarp();

    const v16 af = *(const v16 *) &A[lane & 15][0];

    half xb[16];
    switch (nb) {
        case 0: {                                     // contiguous, row = lane & 15
            const v16 * p = (const v16 *) &S[lane & 15][0];
            for (int i = 0; i < 16; ++i) xb[i] = (*p)[i];
            break;
        }
        case 1:                                       // ggml trans form: row = fragment col, col = lane&15
            for (int l = 0; l < 8; ++l) {
                xb[2 * l + 0] = S[2 * l + 0][lane & 15];
                xb[2 * l + 1] = S[2 * l + 1][lane & 15];
            }
            break;
        case 2:                                       // same but with the halves of a pair apart
            for (int l = 0; l < 8; ++l) {
                xb[2 * l + 0] = S[l][lane & 15];
                xb[2 * l + 1] = S[l + 8][lane & 15];
            }
            break;
        case 3:                                       // contiguous from row lane>>4
            for (int i = 0; i < 16; ++i) xb[i] = S[lane >> 4][i];
            break;
        case 4:                                       // row = 2*(l)+half pattern
            for (int l = 0; l < 8; ++l) {
                xb[2 * l + 0] = S[lane & 15][2 * l + 0];
                xb[2 * l + 1] = S[lane & 15][2 * l + 1];
            }
            break;
    }
    const v16 bf = *(const v16 *) xb;

    v8f d8 = {};
    *(v8f *) &d8 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, *(const v8f *) &d8);
    const float * dv = (const float *) &d8;

    for (int l = 0; l < 8; ++l) {
        out[(lane & 15) * 16 + (2 * l + (lane >> 4))] = dv[l];     // tile<16,16,float>::get_i/get_j
    }
}

int main() {
    float * d;
    hipMalloc(&d, 16 * 16 * sizeof(float));
    for (int nb = 0; nb <= 4; ++nb) {
        hipMemset(d, 0, 16 * 16 * sizeof(float));
        k<<<1, 32>>>(d, nb);
        float h[256];
        hipMemcpy(h, d, sizeof(h), hipMemcpyDeviceToHost);
        int as_kn = 0, as_nk = 0;
        for (int r = 0; r < 16; ++r) for (int c = 0; c < 16; ++c) {
            if (h[r * 16 + c] != (float) (r * 16 + c)) ++as_kn;
            if (h[r * 16 + c] != (float) (c * 16 + r)) ++as_nk;
        }
        printf("B-load %d: %s%s\n", nb,
               as_kn == 0 ? "  B is read as [k][n] (contiguous row = k)" : "",
               as_nk == 0 ? "  B is read as [n][k] (transposed)" :
               (as_kn == 0 ? "" : "  neither"));
        if (nb == 0) {
            printf("      out row 0: ");
            for (int c = 0; c < 8; ++c) printf("%4.0f", h[c]);
            printf("\n");
        }
    }
    return 0;
}

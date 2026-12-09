// Does an fp16 WMMA MoE kernel with LDS-staged operands beat MMQ on gfx1151, and by how much?
//
// The real kernel's structure, without llama.cpp: q8_0 weights dequantised to f16 into LDS, f32
// activations converted to f16 into LDS, k-steps double-buffered so the loads and dequant of the
// next step issue while the current step's mma run. 128 weight rows x BN tokens per block, each
// wave owning 16 rows x BN columns.
//
// Measured, single-buffered (2 syncs per step): 21.5-23.0 TFLOPS at 86-90 GB/s of weights, i.e.
// not bandwidth-bound - LDS ran at ~4 B/cycle of its 128. Register-only mma ceiling is 90.
// MMQ base: 7.7-10.4 TFLOPS on these shapes.
//
//   hipcc -O3 --offload-arch=gfx1151 -o /tmp/moe probe-moe.cu && /tmp/moe
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#define CK(x) do { hipError_t e_ = (x); if (e_) { printf("hip %s @%d\n", hipGetErrorString(e_), __LINE__); exit(1); } } while (0)

typedef _Float16 half_;
typedef __half2 half2_;

constexpr int K_DIM = 2560;          // Darwin expert n_embd
constexpr int ROWS  = 128;           // weight rows per block
constexpr int KS    = 32;            // values per k-step
constexpr int LSTR  = KS + 8;        // LDS row stride in halves, padded off the 32-half bank line

struct block_q8_0 { half_ d; int8_t qs[32]; };
static_assert(sizeof(block_q8_0) == 34, "q8_0 size");

using f16x16 = __attribute__((ext_vector_type(16))) short;
using f32x8  = __attribute__((ext_vector_type(8)))  float;

// One 16x16x16 fp16 mma. Lane l's a-fragment is the 16 halves of row (l>>4) at the tile's k base,
// both half-warps the same data; acc[l][i] = D[2*i + (l>>4)][l & 15].
// Proven on hardware by probe-f16.cu Q1/Q2/Q5 against a CPU reference (0 mismatches), and by the
// all-ones check below.
__device__ __forceinline__ void wmma_f16(const void * a, const void * b, float * acc) {
    const f16x16 af = *(const f16x16 *) a;
    const f16x16 bf = *(const f16x16 *) b;
    f32x8 d = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, *(const f32x8 *) acc);
    *(f32x8 *) acc = d;
}

// Stage one k-step of weights (thread per q8_0 block) and activations (4 values per thread).
template <int BN>
__device__ __forceinline__ void stage(half_ * sw, half_ * sa, const block_q8_0 * w, const float * x,
                                      int64_t wrow, int k0, int tid) {
    if (tid < ROWS) {
        const block_q8_0 * b = w + (wrow + tid) * (K_DIM / 32) + (k0 >> 5);
        const half2_ d2 = half2_(b->d, b->d);
        half_ * dst = sw + tid * LSTR;
#pragma unroll
        for (int i = 0; i < 32; i += 2) {
            const half2_ v = half2_(__float2half_rn((float) b->qs[i]), __float2half_rn((float) b->qs[i + 1]));
            *(half2_ *) (dst + i) = __hmul2(v, d2);
        }
    } else {
        const int idx  = tid - ROWS;
        const int row0 = idx >> 3, col0 = (idx & 7) << 2;
#pragma unroll
        for (int p = 0; p < BN / 16; ++p) {
            const int row = row0 + p * 16;
            const float4 xf = *(const float4 *) (x + (int64_t) row * K_DIM + k0 + col0);
            half_ * dst = sa + row * LSTR + col0;
            *(half2_ *) dst       = half2_(__float2half_rn(xf.x), __float2half_rn(xf.y));
            *(half2_ *) (dst + 2) = half2_(__float2half_rn(xf.z), __float2half_rn(xf.w));
        }
    }
}

template <int BN>
__global__ void __launch_bounds__(256) moe_f16(
        const block_q8_0 * __restrict__ w, const float * __restrict__ x, float * __restrict__ c, int nkb) {
    constexpr int CT = BN / 16;                       // 16-column tiles per wave

    extern __shared__ char smem[];
    half_ * sm = (half_ *) smem;                      // 2 buffers of [ROWS][LSTR] + [BN][LSTR]

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int r0   = warp * (ROWS / 8);               // this wave's 16 weight rows

    const int64_t wrow = (int64_t) blockIdx.x * ROWS;

    __align__(32) float acc[CT][8];
#pragma unroll
    for (int i = 0; i < CT; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;

    stage<BN>(sm, sm + ROWS * LSTR, w, x, wrow, 0, tid);
    __syncthreads();

    for (int kb = 0; kb < nkb; ++kb) {
        half_ * sw = sm + (kb & 1) * (ROWS + BN) * LSTR;
        half_ * nw = sw + (ROWS + BN) * LSTR;
        if (kb + 1 < nkb) {
            stage<BN>(nw, nw + ROWS * LSTR, w, x, wrow, (kb + 1) * KS, tid);
        }

#pragma unroll
        for (int kt = 0; kt < KS / 16; ++kt) {
            const int kb16 = kt * 16;
            const half_ * ap = sw + (r0 + (lane >> 4)) * LSTR + kb16;
#pragma unroll
            for (int ct = 0; ct < CT; ++ct) {
                const half_ * bp = sw + ROWS * LSTR + (ct * 16 + (lane >> 4)) * LSTR + kb16;
                wmma_f16(ap, bp, acc[ct]);
            }
        }
        __syncthreads();
    }

    const int orow = lane >> 4, ocol = lane & 15;
#pragma unroll
    for (int ct = 0; ct < CT; ++ct)
#pragma unroll
        for (int i = 0; i < 8; ++i)
            c[(wrow + r0 + 2 * i + orow) * BN + ct * 16 + ocol] = acc[ct][i];
}

template <int BN>
float run(const block_q8_0 * w, const float * x, float * c, int nkb, int nblocks, int reps) {
    const size_t smem = 2 * (ROWS + BN) * LSTR * sizeof(half_);
    CK(hipFuncSetAttribute((const void *) moe_f16<BN>, hipFuncAttributeMaxDynamicSharedMemorySize, (int) smem));
    moe_f16<BN><<<nblocks, 256, smem>>>(w, x, c, nkb); CK(hipGetLastError());
    CK(hipDeviceSynchronize());
    hipEvent_t e0, e1; (void) hipEventCreate(&e0); (void) hipEventCreate(&e1);
    (void) hipEventRecord(e0);
    for (int i = 0; i < reps; ++i) moe_f16<BN><<<nblocks, 256, smem>>>(w, x, c, nkb);
    (void) hipEventRecord(e1); CK(hipDeviceSynchronize());
    float ms; (void) hipEventElapsedTime(&ms, e0, e1);
    return ms / reps;
}

int main() {
    constexpr int BN = 128;
    const int nkb = K_DIM / KS;
    const int nblocks = 256;                           // sized for this; the real call has 5760

    block_q8_0 * w; float * x, * c;
    CK(hipMalloc(&w, (size_t) nblocks * ROWS * (K_DIM / 32) * sizeof(block_q8_0)));
    CK(hipMalloc(&x, (size_t) BN * K_DIM * sizeof(float)));
    CK(hipMalloc(&c, (size_t) nblocks * ROWS * BN * sizeof(float)));
    CK(hipMemset(w, 0x3f, (size_t) nblocks * ROWS * (K_DIM / 32) * sizeof(block_q8_0)));

    float * xh = (float *) malloc((size_t) BN * K_DIM * sizeof(float));
    for (int i = 0; i < BN * K_DIM; ++i) xh[i] = 1.0f;
    CK(hipMemcpy(x, xh, (size_t) BN * K_DIM * sizeof(float), hipMemcpyHostToDevice));

    // Sanity: every weight byte 1, d = 1.0, every activation 1.0 => every output is exactly K_DIM.
    {
        block_q8_0 * wh = (block_q8_0 *) malloc((size_t) ROWS * (K_DIM / 32) * sizeof(block_q8_0));
        for (int r = 0; r < ROWS; ++r)
            for (int b = 0; b < K_DIM / 32; ++b) {
                wh[r * (K_DIM / 32) + b].d = (__half) 1.0f;
                for (int i = 0; i < 32; ++i) wh[r * (K_DIM / 32) + b].qs[i] = 1;
            }
        CK(hipMemcpy(w, wh, (size_t) ROWS * (K_DIM / 32) * sizeof(block_q8_0), hipMemcpyHostToDevice));
        const size_t smem = 2 * (ROWS + BN) * LSTR * sizeof(half_);
        CK(hipFuncSetAttribute((const void *) moe_f16<BN>, hipFuncAttributeMaxDynamicSharedMemorySize, (int) smem));
        moe_f16<BN><<<1, 256, smem>>>(w, x, c, nkb); CK(hipGetLastError());
        CK(hipDeviceSynchronize());
        float * ch = (float *) malloc((size_t) ROWS * BN * sizeof(float));
        CK(hipMemcpy(ch, c, (size_t) ROWS * BN * sizeof(float), hipMemcpyDeviceToHost));
        int bad = 0;
        for (int i = 0; i < ROWS * BN; ++i) bad += (ch[i] != (float) K_DIM);
        printf("check (all-ones, expect %d): %s (%d/%d wrong, c[0]=%.1f c[last]=%.1f)\n",
               K_DIM, bad ? "FAIL" : "OK", bad, ROWS * BN, ch[0], ch[ROWS * BN - 1]);
        free(wh); free(ch);
    }

    CK(hipMemset(w, 0x3f, (size_t) nblocks * ROWS * (K_DIM / 32) * sizeof(block_q8_0)));
    for (int n : {64, 128, 256}) {
        const float ms = run<BN>(w, x, c, nkb, n, 20);
        const double flop = 2.0 * n * ROWS * BN * K_DIM;
        printf("%5d blocks: %8.3f ms  %6.1f TFLOPS  weights %6.1f GB/s\n",
               n, ms, flop / (ms * 1e-3) / 1e12, (double) n * ROWS * K_DIM / (ms * 1e-3) / 1e9);
    }
    return 0;
}

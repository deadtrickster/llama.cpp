// Numeric check of the MoE inner loop with the w32 fragment layout the kernel now uses, against a
// CPU reference. All-ones inputs cannot see a permutation, so this uses distinct random values.
// One block: 128 weight rows (m), 80 columns (n), k=256, q8_0 weights with d=1 so values are exact.
//
//   hipcc -O2 --offload-arch=gfx1151 -o /tmp/probenum probe-num.cu && LD_LIBRARY_PATH=/opt/rocm/core-7.14/lib /tmp/probenum
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>

using v16 = __attribute__((ext_vector_type(16))) short;
using v8f = __attribute__((ext_vector_type(8)))  float;

#define ROWS 128
#define BN   80
#ifndef KS
#define KS 32
#endif
#define LSTR (KS + 8)          // weight slab row stride: [m][k]
#define ASTR (BN + 2)          // act slab row stride:     [k][n]
#define CT   (BN / 16)

static __device__ __forceinline__ void wmma_f16(const void * a, const void * b, float * acc) {
    const v16 af = *(const v16 *) a;
    const v16 bf = *(const v16 *) b;
    const v8f d = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, *(const v8f *) acc);
    *(v8f *) acc = d;
}

struct args_t {
    const int8_t * w;         // [m][k] quantised magnitudes, d = 1
    const float  * x;         // [n][k]
    float        * d;         // [m][n] output, written row-major here for the check
    float        * dump_w;    // staging check: [ROWS][LSTR]
    float        * dump_a;    // staging check: [KS][ASTR]
    int nkb;
};

__global__ void __launch_bounds__(256) kern(args_t a) {
    extern __shared__ char smem[];
    half * sw = (half *) smem;                       // [ROWS][LSTR]
    half * sa = sw + ROWS * LSTR;                    // [KS][ASTR]

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int r0  = warp * (ROWS / 8);

    __align__(32) float acc[CT][8];
#pragma unroll
    for (int i = 0; i < CT; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;

    for (int kb = 0; kb < a.nkb; ++kb) {
        const int k0 = kb * KS;
        // weights: one thread per row, KS values, into [m][k]
        if (tid < ROWS) {
            const int8_t * wr = a.w + (size_t) tid * (a.nkb * KS) + k0;
            half * dr = sw + tid * LSTR;
#pragma unroll
            for (int i = 0; i < KS; ++i) dr[i] = __float2half_rn((float) wr[i]);
        } else {
            // acts: BN columns x KS values, into [k][n]
            const int idx = tid - ROWS;
            const int n0  = idx >> 3;                        // 8 threads per n, 4 k each
#pragma unroll
            for (int sub = 0; sub < KS / 32; ++sub) {
                const int kc = (idx & 7) * 4 + sub * 32;
#pragma unroll
                for (int p = 0; p < CT; ++p) {
                    const int n = n0 + p * 16;
                    const float4 xf = *(const float4 *) (a.x + (size_t) n * (a.nkb * KS) + k0 + kc);
                    half * dp = sa + kc * ASTR + n;
                    *dp                = __float2half_rn(xf.x);
                    *(dp + ASTR)       = __float2half_rn(xf.y);
                    *(dp + 2 * ASTR)   = __float2half_rn(xf.z);
                    *(dp + 3 * ASTR)   = __float2half_rn(xf.w);
                }
            }
        }
        __syncthreads();
#ifdef DUMP
        // stage-and-dump: write both slabs out so the CPU can check the staging on its own.
        for (int i = tid; i < ROWS * LSTR; i += 256) a.dump_w[i] = __half2float(sw[i]);
        for (int i = tid; i < KS * ASTR; i += 256) a.dump_a[i] = __half2float(sa[i]);
        if (kb == 0) return;
#endif

#pragma unroll
        for (int kt = 0; kt < KS / 16; ++kt) {
            const int k16 = kt * 16;
            const half * ap = sw + (r0 + (lane & 15)) * LSTR + k16;
#pragma unroll
            for (int ct = 0; ct < CT; ++ct) {
                const half * bp = sa + (k16 + (lane & 15)) * ASTR + ct * 16;
                wmma_f16(ap, bp, acc[ct]);
            }
        }
        __syncthreads();
    }

    const int orow = lane & 15, ohalf = lane >> 4;
#pragma unroll
    for (int ct = 0; ct < CT; ++ct)
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int col = ct * 16 + 2 * l + ohalf;
            a.d[(r0 + orow) * BN + col] = acc[ct][l];
        }
}

int main(int argc, char ** argv) {
    const int K = argc > 1 ? atoi(argv[1]) : 256, nkb = K / KS;
    std::vector<int8_t> w(ROWS * K);
    std::vector<float>  x(BN * K), ref(ROWS * BN), out(ROWS * BN);
    unsigned s = 7u;
    auto rnd = [&]() { s = s * 1103515245u + 12345u; return (int) ((s >> 16) % 201) - 100; };
    const int mode = argc > 2 ? atoi(argv[2]) : 0;
    if (mode == 1) {
        // identity weights, x[n][k] = k + n/16: D[m][n] = x[n][m], so a wrong k or n mapping shows
        for (int m = 0; m < ROWS; ++m)
            for (int k = 0; k < K; ++k) w[(size_t) m * K + k] = (m == k) ? 1 : 0;
        for (int n = 0; n < BN; ++n)
            for (int k = 0; k < K; ++k) x[(size_t) n * K + k] = k + n / 16.0f;
    } else if (mode == 2) {
        // only k == 20 is nonzero: nothing should come back unless the kt=1 tile reads it
        for (int m = 0; m < ROWS; ++m)
            for (int k = 0; k < K; ++k) w[(size_t) m * K + k] = (k == 20) ? 1 : 0;
        for (int n = 0; n < BN; ++n)
            for (int k = 0; k < K; ++k) x[(size_t) n * K + k] = (k == 20) ? (float) n : 0.0f;
    } else if (mode == 3) {
        for (auto & v : w) v = 1;
        for (auto & v : x) v = 1.0f;                     // D = K
    } else if (mode == 4) {
        for (int m = 0; m < ROWS; ++m)
            for (int k = 0; k < K; ++k) w[(size_t) m * K + k] = (k % 32 == 4) ? 1 : 0;
        for (int n = 0; n < BN; ++n)
            for (int k = 0; k < K; ++k) x[(size_t) n * K + k] = (k % 32 == 4) ? 1.0f : 0.0f;
    } else {
        for (auto & v : w) v = (int8_t) rnd();
        for (auto & v : x) v = rnd() / 8.0f;
    }

    for (int m = 0; m < ROWS; ++m)
        for (int n = 0; n < BN; ++n) {
            float sum = 0;
            for (int k = 0; k < K; ++k) sum += (float) w[(size_t) m * K + k] * x[(size_t) n * K + k];
            ref[(size_t) m * BN + n] = sum;
        }

    int8_t * dw; float *dx, *dd;
    hipMalloc(&dw, w.size());
    hipMalloc(&dx, x.size() * sizeof(float));
    hipMalloc(&dd, out.size() * sizeof(float));
    hipMemcpy(dw, w.data(), w.size(), hipMemcpyHostToDevice);
    hipMemcpy(dx, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice);

    float *dvw = nullptr, *dva = nullptr;
#ifdef DUMP
    hipMalloc(&dvw, ROWS * LSTR * sizeof(float));
    hipMalloc(&dva, KS  * ASTR * sizeof(float));
#endif
    args_t a{dw, dx, dd, dvw, dva, nkb};
    const size_t smem = (ROWS * LSTR + KS * ASTR) * sizeof(half);
    hipFuncSetAttribute((const void *) kern, hipFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
    kern<<<1, 256, smem>>>(a);
    const hipError_t err = hipDeviceSynchronize();
    if (err) { printf("hip error: %s\n", hipGetErrorString(err)); return 1; }
    hipMemcpy(out.data(), dd, out.size() * sizeof(float), hipMemcpyDeviceToHost);

#ifdef DUMP
    std::vector<float> hw(ROWS * LSTR), ha(KS * ASTR);
    hipMemcpy(hw.data(), dvw, hw.size() * sizeof(float), hipMemcpyDeviceToHost);
    hipMemcpy(ha.data(), dva, ha.size() * sizeof(float), hipMemcpyDeviceToHost);
    int sbad = 0;
    for (int m = 0; m < ROWS; ++m) for (int k = 0; k < KS; ++k)
        if (hw[m * LSTR + k] != (float) w[(size_t) m * K + k]) ++sbad;
    for (int k = 0; k < KS; ++k) for (int n = 0; n < BN; ++n)
        if (ha[k * ASTR + n] != x[(size_t) n * K + k]) ++sbad;
    printf("KS=%d staging check: %d slab entries wrong\n", KS, sbad);
    return 0;
#endif
    double worst = 0; int wm = 0, wn = 0, nbad = 0;
    for (int m = 0; m < ROWS; ++m) for (int n = 0; n < BN; ++n) {
        const double e = fabs(ref[(size_t) m * BN + n] - out[(size_t) m * BN + n]);
        if (e > 1e-2) { ++nbad; if (!wm) { wm = m; wn = n; } }
        if (e > worst) { worst = e; }
    }
    printf("KS=%d  max abs err %.4f   bad %d / %d\n", KS, worst, nbad, ROWS * BN);
    if (mode >= 2) {
        printf("good m rows: ");
        for (int m = 0; m < ROWS; ++m) {
            int ok = 1;
            for (int n = 0; n < BN; ++n) if (fabs(ref[(size_t)m*BN+n] - out[(size_t)m*BN+n]) > 1e-2) ok = 0;
            if (ok) printf("%d ", m);
        }
        printf("\nrow m=0 values n=0..7: ");
        for (int n = 0; n < 8; ++n) printf("%.1f ", out[0 * BN + n]);
        printf("\nrow m=1 values n=0..7: ");
        for (int n = 0; n < 8; ++n) printf("%.1f ", out[1 * BN + n]);
        printf("\n");
    }
    if (nbad) printf("first bad at m=%d n=%d: ref %.3f got %.3f\n", wm, wn,
                     ref[(size_t) wm * BN + wn], out[(size_t) wm * BN + wn]);
    else printf("kernel inner loop matches CPU\n");
    return 0;
}

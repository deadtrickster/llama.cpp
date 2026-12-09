// What does __builtin_amdgcn_wmma_f32_16x16x16_f16_w32 make of the 16 halves each lane loads from
// LDS? probe-wmap5.cu concluded "A is read transposed", but that conclusion depends on the store
// mapping the same probe used, and on B being an identity (so symmetric, so blind). This one is
// self-calibrating: three launches, each constructed so the answer is readable without assuming the
// answer to the others.
//
//   a) A = I, B = I            -> D = I. Output initialised to NaN, so a wrong store leaves holes.
//   d) A[p][q] = p+1, B[p][q] = q+1 -> the four transposition states give four different numbers:
//        A row-major, B row-major:  16*(i+1)*(j+1)
//        A row-major, B transposed: 136*(i+1)
//        A transposed, B row-major: 136*(j+1)
//        A transposed, B transposed: 1496
//   e) A[p][q] = q, B[p][q] = (p == 3) -> every output is the A-column that the hardware pairs with
//        B-row 3. It is 3 iff the two operands agree on the order of the summed index; anything else
//        is a k-order mismatch, which is invisible to tests a and d.
//
//   hipcc -O2 --offload-arch=gfx1151 -o /tmp/wmap6 probe-wmap6.cu && LD_LIBRARY_PATH=/opt/rocm/core-7.14/lib /tmp/wmap6
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cmath>
#include <vector>

using v16 = __attribute__((ext_vector_type(16))) short;
using v8f = __attribute__((ext_vector_type(8))) float;

__global__ void probe(const half * A, const half * B, float * out, const int astr, const int bstr) {
    const int lane = threadIdx.x & 31;
    const v16 af = *(const v16 *) (A + (lane & 15) * astr);
    const v16 bf = *(const v16 *) (B + (lane & 15) * bstr);
    float accf[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const v8f acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, *(const v8f *) accf);
    const float * a = (const float *) &acc;
    const int orow = lane & 15, ohalf = lane >> 4;
#pragma unroll
    for (int l = 0; l < 8; ++l) {
        out[orow * 16 + 2 * l + ohalf] = a[l];
    }
}

static void run(const char * name, const std::vector<half> & A, const std::vector<half> & B,
                const int astr, const int bstr) {
    half *dA, *dB; float *dO;
    hipMalloc(&dA, 256 * sizeof(half));
    hipMalloc(&dB, 256 * sizeof(half));
    hipMalloc(&dO, 256 * sizeof(float));
    hipMemcpy(dA, A.data(), 256 * sizeof(half), hipMemcpyHostToDevice);
    hipMemcpy(dB, B.data(), 256 * sizeof(half), hipMemcpyHostToDevice);
    std::vector<float> h(256, NAN);
    hipMemcpy(dO, h.data(), 256 * sizeof(float), hipMemcpyHostToDevice);
    probe<<<1, 32>>>(dA, dB, dO, astr, bstr);
    const hipError_t e = hipDeviceSynchronize();
    if (e) {
        printf("%-30s hip error %s\n", name, hipGetErrorString(e));
        return;
    }
    hipMemcpy(h.data(), dO, 256 * sizeof(float), hipMemcpyDeviceToHost);
    hipFree(dA); hipFree(dB); hipFree(dO);

    int nans = 0;
    for (float v : h) {
        if (std::isnan(v)) ++nans;
    }
    printf("%-30s nans=%d\n", name, nans);
    for (int i = 0; i < 4; ++i) {
        printf("    i=%d:", i);
        for (int j = 0; j < 8; ++j) printf(" %8.1f", h[i * 16 + j]);
        printf("\n");
    }
}

int main() {
    std::vector<half> I(256), Z(256), AR(256), BC(256), AK(256), BSEL(256);
    for (int p = 0; p < 16; ++p) {
        for (int q = 0; q < 16; ++q) {
            I   [(p*16 + q)] = __float2half(p == q ? 1.0f : 0.0f);
            Z   [(p*16 + q)] = __float2half(1.0f);
            AR  [(p*16 + q)] = __float2half((float) (p + 1));
            BC  [(p*16 + q)] = __float2half((float) (q + 1));
            AK  [(p*16 + q)] = __float2half((float) q);
            BSEL[(p*16 + q)] = __float2half(p == 3 ? 1.0f : 0.0f);
        }
    }

    run("a  A=I B=I  (store check)", I, I, 16, 16);
    run("d  A=p+1 B=q+1 (transpose)", AR, BC, 16, 16);
    run("e  A=q B=row3 (k order)",    AK, BSEL, 16, 16);

    // f and g pin each operand's memory-row index against the accumulator indices separately: if
    // the answer to d/e is "A's memory row is the accumulator's 2*l + lane/16 and B's memory row is
    // lane & 15", then f gives out[r][c] = 16*r and g gives out[r][c] = 16*c.
    std::vector<half> RP(256), KQ(256);
    for (int p = 0; p < 16; ++p) {
        for (int q = 0; q < 16; ++q) {
            RP[(p*16 + q)] = __float2half((float) p);
            KQ[(p*16 + q)] = __float2half((float) q);
        }
    }
    run("f  A=ones  B=p", Z, RP, 16, 16);
    run("g  A=p     B=ones", RP, Z, 16, 16);
    run("h  A=q     B=ones (A col)", KQ, Z, 16, 16);
    run("i  A=ones  B=q (B col)", Z, KQ, 16, 16);
    return 0;
}

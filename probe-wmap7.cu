// probe-wmap7.cu - can lanes 16-31 of a wave carry k+16 of the same row instead of duplicating
// lanes 0-15?  If they can, one fragment read covers 32 values of k and the 2.0x per-value dequant
// that the raw-slab plan pays (lanes t and t+16 hold the same 16 halves) drops to 1.0x, and the
// a-fragment LDS traffic halves.
//
// probe-wmap6.cu settled the map that the kernel uses (moe-f16.cu:22-31, STATE.md:438-466):
//
//     A fragment: lane t holds W[row = r0 + (t & 15)][k16 + i], i = 0..15   (t and t+16 the same)
//     B fragment: lane t holds X[col = n0 + (t & 15)][k16 + i]
//     acc[l] of lane t = D[r0 + 2l + (t >> 4)][n0 + (t & 15)],  D[m][n] = sum_k W[m][k] X[n][k]
//
// and it noted that lanes 16-31 were only ever fed a duplicate, so what the unit does with a
// non-duplicate upper half was untested (STATE.md:461-466).  This probe feeds it two things and
// reads the answer off the numbers, without assuming any of the three possible mappings:
//
//   arms 0/1/2   A or B (or both) upper half = k+16 of the same row.  With the operand that carries
//                k set to A[r][k] = k and the other all ones, D = sum over the k values consumed:
//                120 if only 16 are used, 496 if the unit sums 32.
//   arms 3/4     a single 1 at (row 3, k = 16), carried only by lane 19.  0 if the upper half is
//                never read, 1 at row 3 if it is.
//   arms 5/6     the upper half carries 0.5 where the lower carries 1.0: 16 if ignored, 24 if the
//                upper half's values are added in.
//
// Every arm prints all 32 lanes' 8 accumulator values and the verdict, so a mapping nobody
// predicted still reads off the table.  Store convention is probe-wmap6's, which is the transpose
// of the semantic D: out[(lane & 15)*16 + 2*l + (lane >> 4)] = acc[l] of lane t.
//
//   hipcc -O3 --offload-arch=gfx1151 -o /tmp/wmap7 probe-wmap7.cu
//   sg render -c "LD_LIBRARY_PATH=/opt/rocm/core-7.14/lib nice -n 19 /tmp/wmap7"
#include <cstdio>
#include <cmath>
#include <cstring>
#include <vector>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#define CK(x) do { hipError_t e_ = (x); if (e_) { printf("hip %s @%d\n", hipGetErrorString(e_), __LINE__); exit(1); } } while (0)

typedef _Float16 half_;
using f16x16 = __attribute__((ext_vector_type(16))) short;
using f32x8  = __attribute__((ext_vector_type(8)))  float;

// A and B are 16 rows x 32 halves: the lower 16 halves are what a lane holds today, the upper 16
// are what a "k+16" mapping would have it hold instead.
__global__ void probe(const half_ * __restrict__ A, const half_ * __restrict__ B,
                      float * __restrict__ out, int arm) {
    const int lane = threadIdx.x & 31;
    const int r    = lane & 15;          // row this lane's fragment belongs to
    const int up   = lane >> 4;          // 0 = lower half-warp, 1 = upper
    // arm bits: 1 = A upper carries k+16, 2 = B upper carries k+16
    const int koff_a = ((arm & 1) && up) ? 16 : 0;
    const int koff_b = ((arm & 2) && up) ? 16 : 0;
    const f16x16 af = *(const f16x16 *) (A + r * 32 + koff_a);
    const f16x16 bf = *(const f16x16 *) (B + r * 32 + koff_b);
    f32x8 acc;
    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, (f32x8) {0, 0, 0, 0, 0, 0, 0, 0});
    const float * v = (const float *) &acc;
    for (int l = 0; l < 8; ++l) out[(lane & 15) * 16 + 2 * l + (lane >> 4)] = v[l];
}

static const char * ARMS[7] = {
    "0 both halves duplicate (harness check, A=B=1)",
    "1 A upper = k+16, B ones",
    "2 B upper = k+16, A ones",
    "3 A one-hot at (row 3, k 16) in the upper half, B ones",
    "4 B one-hot at (row 3, k 16) in the upper half, A ones",
    "5 A lower 1.0 / upper 0.5, B ones",
    "6 B lower 1.0 / upper 0.5, A ones",
};

static void fill(std::vector<half_> & A, std::vector<half_> & B, int arm) {
    // every arm starts from "lower = what a lane holds today, upper = 1.0 (harmless for arms 0-4)"
    for (int r = 0; r < 16; ++r) {
        for (int k = 0; k < 32; ++k) {
            const half_ kk = (half_) (float) k;
            A[r * 32 + k] = kk;                       // A[r][k] = k: reads off which k was consumed
            B[r * 32 + k] = kk;
        }
    }
    switch (arm) {
        case 0:                                   // both operands all ones, both halves
            for (int i = 0; i < 16 * 32; ++i) { A[i] = (half_) 1.0f; B[i] = (half_) 1.0f; }
            break;
        case 1:                                   // A carries k, B is ones
            for (int i = 0; i < 16 * 32; ++i) B[i] = (half_) 1.0f;
            break;
        case 2:                                   // B carries k, A is ones
            for (int i = 0; i < 16 * 32; ++i) A[i] = (half_) 1.0f;
            break;
        case 3:                                   // one 1, at A[3][16], which only lane 19 can hold
            for (int i = 0; i < 16 * 32; ++i) { A[i] = (half_) 0.0f; B[i] = (half_) 1.0f; }
            A[3 * 32 + 16] = (half_) 1.0f;
            break;
        case 4:                                   // one 1, at B[3][16]
            for (int i = 0; i < 16 * 32; ++i) { A[i] = (half_) 1.0f; B[i] = (half_) 0.0f; }
            B[3 * 32 + 16] = (half_) 1.0f;
            break;
        case 5:                                   // A upper half = 0.5, lower = 1.0
            for (int r = 0; r < 16; ++r)
                for (int k = 0; k < 32; ++k)
                    A[r * 32 + k] = (half_) (k < 16 ? 1.0f : 0.5f);
            for (int i = 0; i < 16 * 32; ++i) B[i] = (half_) 1.0f;
            break;
        case 6:
            for (int r = 0; r < 16; ++r)
                for (int k = 0; k < 32; ++k)
                    B[r * 32 + k] = (half_) (k < 16 ? 1.0f : 0.5f);
            for (int i = 0; i < 16 * 32; ++i) A[i] = (half_) 1.0f;
            break;
    }
}

int main() {
    half_ * dA, * dB; float * dO;
    CK(hipMalloc(&dA, 16 * 32 * sizeof(half_)));
    CK(hipMalloc(&dB, 16 * 32 * sizeof(half_)));
    CK(hipMalloc(&dO, 256 * sizeof(float)));

    printf("per-lane acc, in probe-wmap6 store coordinates out[(lane&15)*16 + 2*l + (lane>>4)]\n");
    printf("(that is the transpose of D: the printed row is D's column n, the printed column is\n");
    printf(" D's row m = 2*l + (lane>>4) for this lane)\n\n");

    for (int arm = 0; arm < 7; ++arm) {
        std::vector<half_> A(16 * 32), B(16 * 32);
        fill(A, B, arm);
        CK(hipMemcpy(dA, A.data(), 16 * 32 * sizeof(half_), hipMemcpyHostToDevice));
        CK(hipMemcpy(dB, B.data(), 16 * 32 * sizeof(half_), hipMemcpyHostToDevice));
        std::vector<float> h(256, NAN);
        CK(hipMemcpy(dO, h.data(), 256 * sizeof(float), hipMemcpyHostToDevice));
        probe<<<1, 32>>>(dA, dB, dO, arm);
        const hipError_t e = hipDeviceSynchronize();
        if (e) { printf("arm %s: hip error %s\n", ARMS[arm], hipGetErrorString(e)); continue; }
        CK(hipMemcpy(h.data(), dO, 256 * sizeof(float), hipMemcpyDeviceToHost));

        int nans = 0;
        for (float v : h) if (std::isnan(v)) ++nans;

        printf("=== arm %s   (nans %d = store holes)\n", ARMS[arm], nans);
        printf("  lane  its 8 acc values = D[m = 2l + lane/16][n = lane&15], l = 0..7\n");
        for (int lane = 0; lane < 32; ++lane) {
            const int r = lane & 15;
            printf("  %4d ", lane);
            for (int l = 0; l < 8; ++l) printf("%7.2f", h[r * 16 + 2 * l + (lane >> 4)]);
            printf("    D col n=%d, m = %d,%d,...,%d\n", r, (lane >> 4), (lane >> 4) + 2, (lane >> 4) + 14);
        }
        {
            int shown = 0;
            printf("  nonzero (printed row = D col n, printed col = D row m):");
            for (int n = 0; n < 16 && shown < 12; ++n)
                for (int m = 0; m < 16 && shown < 12; ++m)
                    if (std::fabs(h[n * 16 + m]) > 1e-3f) { printf(" D[%d][%d]=%.2f", m, n, h[n * 16 + m]); ++shown; }
            if (shown == 0) printf(" none");
            printf("\n");
        }
        // histogram of the 256 values, and the verdict
        std::vector<std::pair<float,int>> hist;
        for (float v : h) {
            bool found = false;
            for (auto & p : hist) if (std::fabs(p.first - v) < 1e-3f) { ++p.second; found = true; break; }
            if (!found) hist.push_back({v, 1});
        }
        printf("  distinct values:");
        for (auto & p : hist) printf(" %.3f x%d", p.first, p.second);
        printf("\n");
        const float v0 = h[0];
        auto all = [&](float x) { for (float v : h) if (std::fabs(v - x) > 1e-3f) return false; return true; };
        switch (arm) {
            case 0: printf("  verdict: %s\n", all(16.0f) ? "harness OK (all 256 = 16)" : "HARNESS BROKEN");
                    break;
            case 1:
            case 2:
                if (all(16.0f * 0.0f + 120.0f)) printf("  verdict: 120 = sum k 0..15 -> the upper half-warp's %s is IGNORED\n", arm == 1 ? "A" : "B");
                else if (all(496.0f))           printf("  verdict: 496 = sum k 0..31 -> k IS EXTENDED, lanes 16-31 may carry k+16\n");
                else                            printf("  verdict: neither 120 nor 496 - read the lanes above\n");
                break;
            case 3:
            case 4:
                if (all(0.0f)) printf("  verdict: 0 -> the upper half's (row 3, k 16) was never read\n");
                else           printf("  verdict: NON-ZERO -> the upper half's k >= 16 values ARE consumed\n");
                break;
            case 5:
            case 6:
                if (all(16.0f)) printf("  verdict: 16 = lower half only -> upper half ignored\n");
                else if (all(24.0f)) printf("  verdict: 24 = 16 + 8 -> the upper half's values are added in\n");
                else            printf("  verdict: neither 16 nor 24 - read the lanes above\n");
                break;
        }
        printf("\n");
        (void) v0;
    }
    printf("if arms 1 and 2 both say 496 (or arms 3 and 4 both say non-zero) the fragment dequant\n");
    printf("multiplier in the raw-slab kernel is 1.0 instead of 2.0 and the a-fragment LDS read halves;\n");
    printf("if they say 120/0 the multiplier stays 2.0 and the raw slab's win is LDS capacity only.\n");
    CK(hipFree(dA)); CK(hipFree(dB)); CK(hipFree(dO));
    return 0;
}

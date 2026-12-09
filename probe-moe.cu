// probe-moe.cu - which LDS split wins for the fp16 WMMA MoE block on gfx1151 (q4_K, the production
// shape k=2560 / BN=80 columns).  Seven arms, same total weight bytes and same total FLOPs, so
// TFLOPS and GB/s compare directly across arms.
//
// Compiled shape on hipcc 7.14 for gfx1151 (measured with -S, so every arm is spill-free and the
// occupancy column is not a register story): A 103 VGPR, F 97, B 92, C 84, D 83, E 80, G 87; scratch
// size 0 in all seven; 40 wmma per k-step at KS=128 and 20 at KS=64.
//
//   A  f16 slab  ROWS=128 KS=128 1 stage   today's kernel pre-KS64 (the 16,673 us leg at 4096 tok)
//   F  f16 slab  ROWS=128 KS=64  1 stage   the KS=64 leg the box measures 4-13% faster
//   B  raw       ROWS=128 KS=128 2 stages
//   C  raw       ROWS=160 KS=128 2 stages  10 waves / 320 threads   (needs the act remap)
//   D  raw       ROWS=320 KS=128 1 stage   20 waves / 640 threads   (needs the act remap)
//   E  raw       ROWS=160 KS=64  2 stages  30,080 B: 2 stages AND 2 blocks/CU  (needs the act remap)
//   G  raw       ROWS=128 KS=64  2 stages  26,752 B: 2 stages AND 2 blocks/CU
//
// A and F are the calibration pair: if the probe does not reproduce the box's A -> F win it is not a
// usable proxy for B..G, because that win is the one KS=64 number that is already measured.
//
// Why the previous version of this file measured the wrong thing: it addressed the a-fragment as
// row (lane >> 4) instead of row (lane & 15) (probe-wmap6.cu settled the map).  Under (lane >> 4) a
// wave reads 2 distinct weight rows instead of 16, i.e. an LDS broadcast instead of a 16-way read,
// so its 29.2 TFLOPS / 114 GB/s flattered the LDS and the dequant.  Fixed here.
//
// Memory: one 575 MB q4_K matrix, W_ROWS x 1440 B rows, block b reading rows [b*ROWS, +ROWS) - a
// stripe no other block touches, so it cannot go L2-hot.  Activations: 256 tiles of BN x k halves
// (105 MB), block b using tile (b & 255); a block re-stages its tile once per k-step, so the act
// bytes per block are BN*k*2 and the whole run reads them (W_ROWS/ROWS) times - which is the real
// kernel's m/ROWS re-read, and it is a DRAM miss here on purpose.  That makes the arms differ in
// act traffic the way the kernel does, not just in LDS.
//
// Correctness: `--check` dequantises the same rows on the host with this fork's q4_K semantics
// (dm at 0, scales at 4, qs at 16; get_scale_min_k4 as in ggml/src/ggml-cuda/dequantize.cuh:177),
// rounds every weight to f16 exactly as the kernel does, accumulates in double, and reports
// rel_rms.  A wrong nibble order or a permuted fragment reads 1e-2 there, not 1e-6.
//
//   hipcc -O3 --offload-arch=gfx1151 -o /tmp/moe4 probe-moe.cu
//   sg render -c "LD_LIBRARY_PATH=/opt/rocm/core-7.14/lib nice -n 19 /tmp/moe4"          # timed arms
//   sg render -c "LD_LIBRARY_PATH=/opt/rocm/core-7.14/lib nice -n 19 /tmp/moe4 --check"  # + host ref
#include <cstdio>
#include <cstdint>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <vector>
#include <string>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#define CK(x) do { hipError_t e_ = (x); if (e_) { printf("hip %s @%d\n", hipGetErrorString(e_), __LINE__); exit(1); } } while (0)

typedef _Float16 half_;
typedef __half2  half2_;
using f16x16 = __attribute__((ext_vector_type(16))) short;
using f32x8  = __attribute__((ext_vector_type(8)))  float;

// ---------------------------------------------------------------- the shape
constexpr int K_DIM   = 2560;              // production k (gate/up)
#ifndef MOE_PROBE_BN
#define MOE_PROBE_BN 80                    // 4096 tokens: 80 rows/expert, one tile.  The tree's rule
#endif                                     // gives 16 / 48 / 80 at n = 640 / 2048 / 4096, so
constexpr int BN      = MOE_PROBE_BN;      // -DMOE_PROBE_BN=16 rebuilds every arm for the small-n shape.
constexpr int SBLK    = 144;               // q4_K bytes per 256 values
constexpr int W_ROW   = K_DIM/256*SBLK;    // 1440 bytes per weight row
constexpr int W_ROWS  = 419200;            // ~575 MB, divisible by 128, 160 and 320
constexpr int ACT_TILES = 256;
constexpr int ACT_ROWS  = ACT_TILES*BN;
constexpr int KIND_F16 = 0, KIND_RAW = 1;

// q4_K as this fork lays it out (ggml-common.h:327-338): dm 0, scales 4, qs 16, size 144.
struct block_q4_K { half_ d, dmin; uint8_t scales[12]; uint8_t qs[128]; };
static_assert(sizeof(block_q4_K) == 144, "q4_K size");
static_assert(offsetof(block_q4_K, scales) == 4, "q4_K scales offset");
static_assert(offsetof(block_q4_K, qs) == 16, "q4_K qs offset");

// ---------------------------------------------------------------- LDS layouts
// Raw slab, one weight row per stage: [0..15] dm + the super-block's 12 scale bytes,
// [16..] the qs bytes this k-step needs (KS/2 of them: the super-block window for its 2 or 4
// sub-blocks).  The stride is the payload rounded up to an ODD dword count so the 16 distinct rows a
// wave reads land on 16 distinct banks; every read is 4 B, because a 16 B LDS read would need 16 B
// alignment that an odd stride cannot give (and ds_read_b128 is alignment-checked in hardware).
constexpr int raw_payload(int KS) { return 16 + KS/2; }
constexpr int raw_stride (int KS) { return raw_payload(KS) + (((raw_payload(KS)/4) % 2) ? 0 : 4); }
static_assert(raw_stride(128) == 84, "raw stride KS=128");
static_assert(raw_stride(64)  == 52, "raw stride KS=64");

static __device__ __forceinline__ uint32_t rb(const uint32_t * r, int i) {
    return (r[i >> 2] >> (8 * (i & 3))) & 0xFFu;
}
static __device__ __forceinline__ void ld4_b32(uint32_t * r, const char * p) {
    const uint32_t * q = (const uint32_t *) p;          // 4 B aligned, never 16 B: see the stride note
    r[0] = q[0]; r[1] = q[1]; r[2] = q[2]; r[3] = q[3];
}

// The a-fragment (weights) of this lane out of the RAW slab: 16 values of k, 4 B-aligned reads.
// Lane t holds row (lane & 15) of the wave, k [k16, k16+16) (probe-wmap6.cu).
template <int KS>
static __device__ __forceinline__ void frag_a_raw(const char * rp, int k0, int k16, f16x16 & af) {
    const int s  = ((k0 + k16) >> 5) & 7;                    // sub-block in the super-block
    const int hi = (k16 >> 5) & 1;                           // k0 is a multiple of 32, so this is s & 1
    const int lo = 32 * ((k16 >> 5) >> 1) + (k16 & 31);      // byte offset in the staged qs window
    uint32_t hv[4], qv[4];
    ld4_b32(hv, rp);
    ld4_b32(qv, rp + 16 + lo);
    uint8_t sc, m;
    if (s < 4) {
        sc = rb(hv, 4 + s) & 63;
        m  = rb(hv, 8 + s) & 63;
    } else {
        sc = (rb(hv, 8 + s) & 0xF) | ((rb(hv, s)     >> 6) << 4);
        m  = (rb(hv, 8 + s) >> 4)  | ((rb(hv, 4 + s) >> 6) << 4);
    }
    const float d  = (float) __ushort_as_half((uint16_t) (hv[0] & 0xFFFF)) * sc;
    const float mn = (float) __ushort_as_half((uint16_t) (hv[0] >> 16))    * m;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const uint32_t q = rb(qv, i);
        const int v = hi ? (q >> 4) : (q & 0xF);
        af[i] = (short) __half_as_ushort(__float2half_rn(d * v - mn));
    }
}

// One k-step of weights, raw: a byte copy of the 16 B header and the KS/2 B of qs.  Loads issue
// before stores so the stage has memory-level parallelism (the f16 path cannot: it converts).
template <int KS>
static __device__ __forceinline__ void stage_w_raw(char * sw, const char * prow, int k0, int tid) {
    constexpr int NP = KS / 32;                              // 16 B pieces of qs: 2 or 4
    const int sb = k0 >> 8, s0 = (k0 >> 5) & 7;              // super-block, first sub-block in it
    const char * p = prow + (int64_t) sb * SBLK;
    uint4 h = *(const uint4 *) p;                            // 16 B, 16 B aligned (144 B stride)
    uint4 q[NP];
#pragma unroll
    for (int i = 0; i < NP; ++i) q[i] = *(const uint4 *) (p + 16 + 32 * (s0 >> 1) + 16 * i);
    uint32_t * dd = (uint32_t *) (sw + (int64_t) tid * raw_stride(KS));
    dd[0] = h.x; dd[1] = h.y; dd[2] = h.z; dd[3] = h.w;
#pragma unroll
    for (int i = 0; i < NP; ++i) {
        dd[4 + 4*i + 0] = q[i].x; dd[4 + 4*i + 1] = q[i].y;
        dd[4 + 4*i + 2] = q[i].z; dd[4 + 4*i + 3] = q[i].w;
    }
}

// One k-step of weights, dequantised to f16 into LDS: the current kernel's path (moe-f16.cu:177-247),
// one thread per row, NBLK 32-value sub-blocks.
template <int KS>
static __device__ __forceinline__ void stage_w_f16(half_ * sw, const char * prow, int k0, int tid) {
    constexpr int NBLK = KS / 32;
    constexpr int QSOFF = (int) offsetof(block_q4_K, qs);
    const int sb = k0 >> 8, s0 = (k0 >> 5) & 7;
    const char * wb = prow + (int64_t) sb * SBLK;
    const int qbase = QSOFF + 32 * (s0 >> 1);
    uint32_t sv[4], qv[4 * NBLK];
    ld4_b32(sv, wb);
#pragma unroll
    for (int i = 0; i < NBLK; ++i) ld4_b32(qv + 4*i, wb + qbase + 16*i);
    const half_ dall = __ushort_as_half((uint16_t) (sv[0] & 0xFFFF));
    const half_ dmin = __ushort_as_half((uint16_t) (sv[0] >> 16));
    half_ * srow = sw + (int64_t) tid * (KS + 16);
#pragma unroll
    for (int sub = 0; sub < NBLK; ++sub) {
        const int s = s0 + sub;
        uint8_t sc, m;
        if (s < 4) {
            sc = rb(sv, 4 + s) & 63;
            m  = rb(sv, 8 + s) & 63;
        } else {
            sc = (rb(sv, 8 + s) & 0xF) | ((rb(sv, s)     >> 6) << 4);
            m  = (rb(sv, 8 + s) >> 4)  | ((rb(sv, 4 + s) >> 6) << 4);
        }
        const float d  = (float) dall * sc;
        const float mn = (float) dmin * m;
        const int   hi = s & 1;
        const int   qo = 32 * (sub >> 1);        // byte offset of this sub-block's 32-byte pair
#pragma unroll
        for (int j = 0; j < 32; j += 2) {
            const int v0 = hi ? (rb(qv, qo + j) >> 4) : (rb(qv, qo + j) & 0xF);
            const int v1 = hi ? (rb(qv, qo + j + 1) >> 4) : (rb(qv, qo + j + 1) & 0xF);
            srow[32 * sub + j]     = (half_) (d * v0 - mn);
            srow[32 * sub + j + 1] = (half_) (d * v1 - mn);
        }
    }
}

// One k-step of activations into the single f16 act slab.  MAPPING 0 is the current kernel's
// (idx >> 3, requires >= 128 act threads, i.e. ROWS <= 128 with a 2*ROWS block); MAPPING 1 is the
// flat remap that is correct for any thread count - without it, ROWS=160 silently drops tile rows
// 12-15, 28-31, 44-47, 60-63 and 76-79 of every 80.
template <int KS, int MAPPING>
static __device__ __forceinline__ void stage_act(half_ * sa, const half_ * x, int tile_row0,
                                                 int k0, int trel, int nA) {
    constexpr int XSTRV = KS + 16;
    constexpr int PER_ROW = KS / 4;                     // 8 B units per row
    if (MAPPING == 0) {
        const int row0 = trel >> 3, col0 = (trel & 7) << 2;
#pragma unroll
        for (int p = 0; p < BN / 16; ++p) {
            const int row = row0 + p * 16;
#pragma unroll
            for (int sub = 0; sub < KS / 32; ++sub) {
                const half_ * src = x + (int64_t) (tile_row0 + row) * K_DIM + k0 + sub * 32 + col0;
                *(uint2 *) (sa + row * XSTRV + sub * 32 + col0) = *(const uint2 *) src;
            }
        }
        return;
    }
    const int units = BN * PER_ROW;
    for (int u = trel; u < units; u += nA) {
        const int row = u / PER_ROW, col = (u % PER_ROW) * 4;
        const half_ * src = x + (int64_t) (tile_row0 + row) * K_DIM + k0 + col;
        *(uint2 *) (sa + row * XSTRV + col) = *(const uint2 *) src;
    }
}

static __device__ __forceinline__ void wmma(const f16x16 & af, const half_ * bp, float * acc) {
    const f16x16 bf = *(const f16x16 *) bp;
    const f32x8 d = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, *(const f32x8 *) acc);
    *(f32x8 *) acc = d;
}

// ---------------------------------------------------------------- the arm kernel
// KIND 0: f16 slab in LDS.  KIND 1: raw q4_K bytes in LDS, fragment dequant per k16.
// STAGES is 1 or 2 for the weight slab; the act slab is always single, so the act stage is
// serialised behind the barrier either way (that is the design being measured).
template <int KIND, int ROWS, int KS, int STAGES>
__global__ void __launch_bounds__(ROWS * 2) arm_kernel(
        const char * __restrict__ w, const half_ * __restrict__ x, float * __restrict__ dst, int nkb) {
    constexpr int CT     = BN / 16;
    constexpr int XSTRV  = KS + 16;
    constexpr int WSTRV  = (KIND == KIND_F16) ? (KS + 16) : raw_stride(KS);   // halves or bytes
    constexpr int WRB    = (KIND == KIND_F16) ? (KS + 16) * (int) sizeof(half_) : raw_stride(KS);
    constexpr int MAPPING = (ROWS <= 128) ? 0 : 1;

    extern __shared__ char smem[];
    char *   sws = smem;                                     // STAGES weight slabs
    half_ *  sa  = (half_ *) (smem + STAGES * ROWS * WRB);
    int32_t * ids = (int32_t *) (sa + BN * XSTRV);            // ids_src1[BN], ids_dst[BN]

    const int tid  = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int r0   = warp * 16;
    const int64_t wrow     = (int64_t) blockIdx.x * ROWS;
    const int     tile_row0 = (int) (blockIdx.x & (ACT_TILES - 1)) * BN;
    const int     nA        = ROWS;                          // blockDim.x - ROWS

    if (tid < BN) { ids[tid] = tile_row0 + tid; ids[BN + tid] = tid; }
    __syncthreads();

    __align__(32) float acc[CT][8];
#pragma unroll
    for (int i = 0; i < CT; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;

    const char * prow = w + wrow * W_ROW;                     // this block's first weight row

    // prologue: step 0 into slab 0
    if (tid < ROWS) {
        if constexpr (KIND == KIND_F16) stage_w_f16<KS>((half_ *) sws, prow + (int64_t) tid * W_ROW, 0, tid);
        else                            stage_w_raw<KS>(sws + (int64_t) tid * WSTRV, prow + (int64_t) tid * W_ROW, 0, tid);
    } else {
        stage_act<KS, MAPPING>(sa, x, tile_row0, 0, tid - ROWS, nA);
    }
    __syncthreads();

    for (int kb = 0; kb < nkb; ++kb) {
        char * swc = sws + (int64_t) (kb % STAGES) * ROWS * WRB;
        // two stages: the next step's weights issue while this step's mma runs.  Safe to write: the
        // other slab was last read at step kb-1, which the barrier at the end of that step closed.
        if (STAGES == 2 && kb + 1 < nkb && tid < ROWS) {
            const int k0 = (kb + 1) * KS;
            const char * p = prow + (int64_t) tid * W_ROW;
            if constexpr (KIND == KIND_F16) stage_w_f16<KS>((half_ *) (sws + (int64_t) ((kb + 1) % STAGES) * ROWS * WRB), p, k0, tid);
            else                            stage_w_raw<KS>(sws + (int64_t) ((kb + 1) % STAGES) * ROWS * WRB + (int64_t) tid * WSTRV, p, k0, tid);
        }

#pragma unroll
        for (int kt = 0; kt < KS / 16; ++kt) {
            const int k16 = kt * 16;
            f16x16 af;
            if constexpr (KIND == KIND_F16) {
                af = *(const f16x16 *) ((const half_ *) swc + (int64_t) (r0 + (lane & 15)) * (KS + 16) + k16);
            } else {
                frag_a_raw<KS>(swc + (int64_t) (r0 + (lane & 15)) * raw_stride(KS), kb * KS, k16, af);
            }
#pragma unroll
            for (int ct = 0; ct < CT; ++ct) {
                const half_ * bp = sa + (int64_t) (ct * 16 + (lane & 15)) * XSTRV + k16;
                wmma(af, bp, acc[ct]);
            }
        }
        __syncthreads();

        if (kb + 1 < nkb) {
            if (STAGES == 1 && tid < ROWS) {
                const int k0 = (kb + 1) * KS;
                const char * p = prow + (int64_t) tid * W_ROW;
                if constexpr (KIND == KIND_F16) stage_w_f16<KS>((half_ *) swc, p, k0, tid);
                else                            stage_w_raw<KS>(swc + (int64_t) tid * WSTRV, p, k0, tid);
            }
            if (tid >= ROWS) stage_act<KS, MAPPING>(sa, x, tile_row0, (kb + 1) * KS, tid - ROWS, nA);
        }
        __syncthreads();
    }

    // store, in the coordinate system the kernel uses: acc[ct][l] is
    // D[m = r0 + 2*l + (lane >> 4)][n = ct*16 + (lane & 15)] (moe-f16.cu:418-433)
    const int on = lane & 15, omh = lane >> 4;
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
        const int col = ct * 16 + on;
        float * o = dst + (int64_t) (wrow + r0 + omh) * BN + ids[BN + col];
#pragma unroll
        for (int l = 0; l < 8; ++l) o[2 * l] = acc[ct][l];
    }
}

// ---------------------------------------------------------------- arms
struct arm {
    const char * name;
    int kind, rows, ks, stages, threads, smem, blocks;
};

static int raw_smem(int rows, int ks, int stages) {
    return stages * rows * raw_stride(ks) + BN * (ks + 16) * (int) sizeof(half_) + 2 * BN * (int) sizeof(int32_t);
}
static int f16_smem(int rows, int ks) {
    return rows * (ks + 16) * (int) sizeof(half_) + BN * (ks + 16) * (int) sizeof(half_) + 2 * BN * (int) sizeof(int32_t);
}

template <int KIND, int ROWS, int KS, int STAGES>
static float launch_arm(const char * w, const half_ * x, float * dst, int blocks, int reps) {
    const int nkb = K_DIM / KS;
    const int smem = (KIND == KIND_F16) ? f16_smem(ROWS, KS) : raw_smem(ROWS, KS, STAGES);
    void * k = (void *) arm_kernel<KIND, ROWS, KS, STAGES>;
    CK(hipFuncSetAttribute(k, hipFuncAttributeMaxDynamicSharedMemorySize, smem));
    arm_kernel<KIND, ROWS, KS, STAGES><<<blocks, ROWS * 2, smem>>>(w, x, dst, nkb);
    CK(hipGetLastError());
    CK(hipDeviceSynchronize());
    hipEvent_t e0, e1;
    CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
    CK(hipEventRecord(e0));
    for (int i = 0; i < reps; ++i) arm_kernel<KIND, ROWS, KS, STAGES><<<blocks, ROWS * 2, smem>>>(w, x, dst, nkb);
    CK(hipEventRecord(e1));
    CK(hipDeviceSynchronize());
    float ms = 0; CK(hipEventElapsedTime(&ms, e0, e1));
    CK(hipEventDestroy(e0)); CK(hipEventDestroy(e1));
    return ms / reps;
}

#define ARM(LETTER, KIND, ROWS, KS, STAGES) \
    { LETTER " " #KIND "/" #ROWS "/" #KS "/s" #STAGES, KIND, ROWS, KS, STAGES, ROWS * 2, \
      (KIND == KIND_F16 ? f16_smem(ROWS, KS) : raw_smem(ROWS, KS, STAGES)), W_ROWS / ROWS, \
      &launch_arm<KIND, ROWS, KS, STAGES> }

typedef float (*launch_fn)(const char *, const half_ *, float *, int, int);
struct entry { const char * name; int kind, rows, ks, stages, threads, smem, blocks; launch_fn fn; };

static const entry ARMS[] = {
    ARM("A", KIND_F16, 128, 128, 1),   // A
    ARM("F", KIND_F16, 128,  64, 1),   // F
    ARM("B", KIND_RAW, 128, 128, 2),   // B
    ARM("C", KIND_RAW, 160, 128, 2),   // C
    ARM("D", KIND_RAW, 320, 128, 1),   // D
    ARM("E", KIND_RAW, 160,  64, 2),   // E
    ARM("G", KIND_RAW, 128,  64, 2),   // G
};
static const int NARMS = (int) (sizeof(ARMS) / sizeof(ARMS[0]));

// ---------------------------------------------------------------- device-side fills
__global__ void fill_w(char * w, int64_t nrow) {                 // one thread per (row, super-block)
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nrow * (W_ROW / SBLK)) return;
    const int64_t r = i / (W_ROW / SBLK);
    const int     sb = (int) (i % (W_ROW / SBLK));
    block_q4_K * b = (block_q4_K *) (w + r * W_ROW + (int64_t) sb * SBLK);
    uint32_t h = (uint32_t) (r * 2654435761u + (uint32_t) sb * 40503u) | 1u;
    b->d    = (half_) (1.0f / 1024.0f);
    b->dmin = (half_) (1.0f / 4096.0f);
    for (int j = 0; j < 12; ++j) { h = h * 1664525u + 1013904223u; b->scales[j] = (uint8_t) (h >> 24); }
    for (int j = 0; j < 128; j += 4) {
        h = h * 1664525u + 1013904223u;
        b->qs[j] = (uint8_t) (h >> 24); b->qs[j+1] = (uint8_t) (h >> 16);
        b->qs[j+2] = (uint8_t) (h >> 8); b->qs[j+3] = (uint8_t) h;
    }
}
__global__ void fill_x(half_ * x, int64_t n) {                   // deterministic, |v| < 0.5
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t h = (uint32_t) (i * 2654435761u) | 1u;
    h ^= h >> 15; h *= 2246822519u; h ^= h >> 13;
    x[i] = (half_) (((float) (h & 0xFFFF) / 65536.0f) - 0.5f);
}

// ---------------------------------------------------------------- host reference (fork q4_K)
static void get_scale_min_k4_host(int j, const uint8_t * q, uint8_t & d, uint8_t & m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else       { d = (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4);
                 m = (q[j+4] >>  4) | ((q[j-0] >> 6) << 4); }
}
static float deq_q4_K_host(const block_q4_K * b, int k) {        // k inside the super-block
    const int s = k >> 5, v = k & 31;
    uint8_t sc, m;
    get_scale_min_k4_host(s, b->scales, sc, m);
    const float d    = (float) b->d    * sc;
    const float dmin = (float) b->dmin * m;
    const int   byte = 32 * (s >> 1) + v;
    const int   q    = (s & 1) ? (b->qs[byte] >> 4) : (b->qs[byte] & 0xF);
    const float val  = d * q - dmin;
    return (float) (half_) val;                                  // the kernel rounds the weight to f16
}

static void check_arm(const entry & e, const char * w, const half_ * x, int which) {
    const int ROWS = e.rows;
    float * d;
    CK(hipMalloc(&d, (size_t) ROWS * BN * sizeof(float)));
    CK(hipMemset(d, 0, (size_t) ROWS * BN * sizeof(float)));
    e.fn(w, x, d, 1, 1);                                   // one block: weight rows [0,ROWS), act tile 0
    std::vector<float> got((size_t) ROWS * BN);
    CK(hipMemcpy(got.data(), d, (size_t) ROWS * BN * sizeof(float), hipMemcpyDeviceToHost));
    std::vector<half_> xt((size_t) BN * K_DIM);
    CK(hipMemcpy(xt.data(), x, (size_t) BN * K_DIM * sizeof(half_), hipMemcpyDeviceToHost));
    std::vector<uint8_t> wr((size_t) ROWS * W_ROW);
    CK(hipMemcpy(wr.data(), w, (size_t) ROWS * W_ROW, hipMemcpyDeviceToHost));
    std::vector<float> wf((size_t) ROWS * K_DIM);
    for (int m = 0; m < ROWS; ++m) {
        const char * row = (const char *) (wr.data() + (size_t) m * W_ROW);
        for (int k = 0; k < K_DIM; ++k) {
            const block_q4_K * b = (const block_q4_K *) (row + (size_t) (k >> 8) * SBLK);
            wf[(size_t) m * K_DIM + k] = deq_q4_K_host(b, k & 255);
        }
    }
    double num = 0, den = 0; float worst = 0;
    for (int n = 0; n < BN; ++n) {
        for (int m = 0; m < ROWS; ++m) {
            double acc = 0;
            for (int k = 0; k < K_DIM; ++k) {
                acc += (double) wf[(size_t) m * K_DIM + k] * (double) xt[(size_t) n * K_DIM + k];
            }
            const double g = got[(size_t) m * BN + n];
            num += (acc - g) * (acc - g); den += acc * acc;
            const float ae = (float) std::fabs(acc - g);
            if (ae > worst) worst = ae;
        }
    }
    const double rr = std::sqrt(num / den);
    printf("  arm %-22s check: rel_rms %.3e  max_abs %.3e  %s\n", e.name, rr, worst,
           (rr < 1e-4) ? "OK" : "*** WRONG ***");
    (void) which;
    CK(hipFree(d));
}

int main(int argc, char ** argv) {
    const bool do_check = (argc > 1 && strcmp(argv[1], "--check") == 0);

    char * w = nullptr;
    half_ * x = nullptr;
    float * dst = nullptr;
    CK(hipMalloc(&w, (size_t) W_ROWS * W_ROW));
    CK(hipMalloc(&x, (size_t) ACT_ROWS * K_DIM * sizeof(half_)));
    CK(hipMalloc(&dst, (size_t) W_ROWS * BN * sizeof(float)));

    {
        const int64_t nblk = (int64_t) W_ROWS * (W_ROW / SBLK);
        fill_w<<<(int) ((nblk + 255) / 256), 256>>>(w, W_ROWS);
        CK(hipGetLastError());
        const int64_t nx = (int64_t) ACT_ROWS * K_DIM;
        fill_x<<<(int) ((nx + 255) / 256), 256>>>(x, nx);
        CK(hipGetLastError());
        CK(hipDeviceSynchronize());
    }

    printf("shape k=%d BN=%d, weights %d rows x %d B = %.0f MB, acts %d tiles x %d x %d = %.0f MB\n",
           K_DIM, BN, (int) W_ROWS, W_ROW, (double) W_ROWS * W_ROW / 1e6,
           ACT_TILES, BN, K_DIM, (double) ACT_ROWS * K_DIM * 2 / 1e6);
    printf("%-22s %6s %5s %6s %6s %7s %7s %7s %7s %7s\n",
           "arm", "smem", "thr", "waves", "blk/CU", "ms", "TFLOPS", "W GB/s", "tot GB/s", "vs A");

    const int reps = 20, rounds = 3;
    std::vector<std::vector<float>> times(NARMS, std::vector<float>(rounds, 0.0f));
    for (int rd = 0; rd < rounds; ++rd) {
        for (int i = 0; i < NARMS; ++i) {
            const entry & e = ARMS[i];
            if (e.smem > 64 * 1024) { printf("%-22s skipped: %d B of LDS\n", e.name, e.smem); continue; }
            times[i][rd] = e.fn(w, x, dst, e.blocks, reps);
        }
    }

    double base = 0, bestms = 1e30; int best = -1;
    for (int i = 0; i < NARMS; ++i) {
        const entry & e = ARMS[i];
        if (e.smem > 64 * 1024) continue;
        std::vector<float> t = times[i];
        std::sort(t.begin(), t.end());
        const float ms = t[rounds / 2];
        if (i == 0) base = ms;
        if (ms < bestms) { bestms = ms; best = i; }
        const double flop  = 2.0 * (double) e.blocks * e.rows * BN * K_DIM;
        const double wb    = (double) e.blocks * e.rows * W_ROW;            // weight bytes
        const double ab    = (double) e.blocks * BN * K_DIM * 2.0;          // act bytes re-read
        const double db    = (double) e.blocks * e.rows * BN * 4.0;         // dst writes
        printf("%-22s %6d %5d %6d %6d %7.3f %7.1f %7.1f %7.1f %6.0f%%\n",
               e.name, e.smem, e.threads, e.threads / 32, (64 * 1024) / e.smem,
               ms, flop / (ms * 1e-3) / 1e12, wb / (ms * 1e-3) / 1e9, (wb + ab + db) / (ms * 1e-3) / 1e9,
               base > 0 ? 100.0 * base / ms : 0.0);
    }
    printf("(waves = threads/32; blk/CU = floor(64 KB / smem); vs A = speedup over the current shape)\n");
    if (best >= 0) {
        printf("fastest: arm %s, %.2fx arm A.  KS calibration (F/A) %.3f: the box measures 1.11-1.03,\n",
               ARMS[best].name, base / bestms, base / bestms);
        printf("so treat B..G as comparable only if F/A looks like that.  The ROWS lever cuts act reads\n");
        printf("by 128/ROWS and the raw slab is what makes room for it; weight GB/s is the rate question.\n");
    }

    if (do_check) {
        printf("\nhost reference (fork q4_K, f16-rounded weights, double accumulation), 1 block:\n");
        for (int i = 0; i < NARMS; ++i) {
            if (ARMS[i].smem > 64 * 1024) continue;
            check_arm(ARMS[i], w, x, i);
        }
    } else {
        printf("\nrun with --check to compare every arm against a host reference\n");
    }
    CK(hipFree(w)); CK(hipFree(x)); CK(hipFree(dst));
    return 0;
}

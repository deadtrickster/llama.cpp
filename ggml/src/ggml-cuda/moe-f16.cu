// fp16 WMMA MoE kernel for MUL_MAT_ID on RDNA3/RDNA3_5 (gfx1150/gfx1151).
//
// Why this exists: MMQ's int8 path is chosen for these shapes but its J (tile width in tokens)
// forces each expert's weights to be re-read once per tile. At 8192 tokens with 512 experts and
// top-10 routing each expert gets ~160 rows, so with J=48 the weights stream past the ALUs four
// times and MMQ falls to 60 GB/s of useful traffic and 8.6 TFLOPS. This kernel uses a wide token
// tile (BN=64/128), fp16 operands and one accumulator set per block, so an expert's rows cost one
// or two weight passes instead of four, and it dequantises straight into LDS.
//
// int8 is the wrong operand type here: WMMA int8 on gfx1151 measures about half the fp16 rate.
//
// Structure per block: 256 threads (8 waves), 128 weight rows x BN tokens, each wave owning
// 16 rows x BN columns. Weights are dequantised to f16 into LDS and f32 activations converted to
// f16 into LDS, KS values per step, double-buffered so the next step's loads and dequant issue
// while the current step's mma run (one __syncthreads per step).
//
// The tile table and the expert sort come from the fork's own mm_ids_helper (mmid.cu), used with
// write_inverse = false, so ids_src1[c] is the dim-1 index of the src1 row that column c reads
// (multiply by src1->nb[1] to get the element offset, as quantize_mmq_q8_1 does) and ids_dst[c] is
// the row of dst that column c belongs to.
//
// This kernel is original to llama.cpp; it is not derived from Strata or gufo. The WMMA w32 fragment
// layout it relies on is measured on gfx1151 by probe-wmap6.cu in this tree:
//
//     acc[l] of lane t  ==  sum_k A_mem[2*l + (t >> 4)][k] * B_mem[t & 15][k]
//
// Both operands contribute one 16-half run of k per lane and the lane index selects the row, so the
// weight slab is [m][k] and the activation slab is [n][k]. The accumulator's row index is
// 2*l + (lane >> 4) and its column index is lane & 15 - the transpose of what a wmma-16x16 reader
// would expect, and the part that took four probes to settle: an identity operand is symmetric and
// an all-ones input cannot see a permutation, so both of the obvious checks pass either way.

#include "moe-f16.cuh"

#include "dequantize.cuh"

#include <cstddef>
#include <cstring>

bool ggml_cuda_strata_moe_enabled() {
    static const bool enabled = []() {
        const char * e = getenv("GGML_HIP_STRATA_MOE");
        return e != nullptr && strcmp(e, "0") != 0;
    }();
    return enabled;
}

// Note on the guards: AMD_WMMA_AVAILABLE is only defined for the device compilation pass, so it
// cannot gate this file as a whole - the host pass would compile the stub and that is what ends up
// in the object. Only the kernel body and the device helpers below are gated by it; the launcher is
// plain host code and a run-time compute-capability check (RDNA3_5, at the dispatch site) keeps it
// from launching a kernel that has no mma in it.
#if defined(GGML_USE_HIP)

#define MOE_F16_ROWS 128        // weight rows per block
#define MOE_F16_KS  64          // k values per step. 128 -> 64 measured 4-13% faster on its own
                             // (q4_K n=2048 9,756 -> 8,835, n=4096 16,673 -> 15,035 us; q8_0 the same
                             // direction), and at BN=80 the block is 33,920 B either way, so it is not
                             // an occupancy effect - a narrower step puts less through the LDS per
                             // barrier and pipelines better. It also leaves room for a second weight
                             // slab (see db below), which KS=128 did not.
// Both slabs are [row][k] with k contiguous - the weight slab's rows are m, the activation slab's
// rows are n. The stride is a multiple of 16 so every 16-half run is 32 B aligned, and KS + 16 puts
// consecutive rows 8 or 24 four-byte banks apart, which is the spread a 32 B per lane read wants.
#define MOE_F16_LSTR (MOE_F16_KS + 16)    // weight slab stride, rows = m
#define MOE_F16_XSTR (MOE_F16_KS + 16)    // act slab stride, rows = n

// T: 0 = q8_0, 1 = q5_1, 2 = q4_K, 3 = q5_K.
struct moe_f16_args {
    const char * src0;
    const half * src1;          // always f16: see moe_f16_stage_src1
    float *       dst;
    const int32_t * ids_src1;
    const int32_t * ids_dst;
    const ggml_cuda_mm_id_tile_spec * tile_spec;
    int64_t sw1;            // bytes per src0 row
    int64_t sw2;            // bytes per src0 expert
    int64_t sd1;            // elements per dst row
    int64_t sx1;            // elements per src1 row, in half
    int64_t x_max;          // largest valid dim-1 index of src1
    int     nkb;            // k / MOE_F16_KS
    int     db;             // 2 weight slabs, next k-step's weights staged before the mma (see below)
};

// The mma and the fragment loads need the RDNA WMMA builtins.
#if defined(AMD_WMMA_AVAILABLE)

using moe_f16_vec16 = __attribute__((ext_vector_type(16))) short;
using moe_f16_vec8f = __attribute__((ext_vector_type(8)))  float;

static __device__ __forceinline__ void moe_wmma_f16(const void * a, const void * b, float * acc) {
    const moe_f16_vec16 af = *(const moe_f16_vec16 *) a;
    const moe_f16_vec16 bf = *(const moe_f16_vec16 *) b;
    const moe_f16_vec8f d = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, *(const moe_f16_vec8f *) acc);
    *(moe_f16_vec8f *) acc = d;
}

// Byte i of a region that was loaded into registers as vectors. Every call site uses a constant i
// under #pragma unroll, which is what keeps the region in registers - a spill to local memory would
// show up as Scratch_Size > 0 under rocprofv3 and would cost more than the byte loads it replaces.
static __device__ __forceinline__ uint8_t moe_rb(const uint32_t * r, int i) {
    return (uint8_t) (r[i >> 2] >> (8 * (i & 3)));
}

// One k-step of weights for one row: MOE_F16_KS values of thread `tid`, into sm + tid*LSTR.
//
// The bytes a row contributes to a k-step are contiguous, so they are read as vectors. The previous
// version read them one byte at a time - 128 loads per thread per k-step for q4_K - and that load
// count, not the traffic, is what the kernel spends its time on: by the counters this kernel reads
// 0.75x the DRAM bytes mul_mat_q reads while taking 2.1x as long, and q4_K against q8_0 - which
// differ ~3x in ALU work per value - take the same time to within 1%.
//
// The alignments stated below are not incidental, they fix what a "region" is. Each holds because k0
// is a multiple of MOE_F16_KS and the row stride is ggml_row_size (144 B per 256 values for q4_K, 176
// for q5_K, 24 per 32 for q5_1, 34 per 32 for q8_0), which the caller checked equals src0->nb[1], and
// because the tensor base is at least 16 B aligned.
template <int T>
static __device__ __forceinline__ void moe_stage_weights(
        half * sm, const char * wk, int64_t sw1, int k0, int tid) {
    half * srow = sm + tid * MOE_F16_LSTR;            // one weight row, k contiguous
    constexpr int NBLK = MOE_F16_KS / 32;             // 32-value sub-blocks per k-step
    // q8_0 and q5_1 read their step in whole dwords and whole uint4, which covers their 34 B and 24 B
    // blocks exactly only when NBLK is even - the region is a multiple of 4 at KS=64 and up.
    static_assert(NBLK % 2 == 0, "the q8_0 and q5_1 reads need MOE_F16_KS to be a multiple of 64");

    if (T == 0) {                                                       // q8_0
        // NBLK blocks x 34 B, read as dwords: 68 B at KS=64 and 136 at KS=128 are both a whole number
        // of dwords and neither is a whole number of uint2, and the region starts at 34*NBLK*n which
        // is only 4 B aligned (34 is even, so it is never 2). The wider read it replaces covered the
        // region with ceil to 8 B - 72 B for 68 - which over-reads the next block's d, and at the
        // last k-step of the last row of the last expert that is past the tensor.
        const char * p = wk + tid * sw1 + (int64_t) (k0 >> 5) * (int64_t) sizeof(block_q8_0);
        uint32_t rv[34];
#pragma unroll
        for (int i = 0; i < (34 * NBLK + 3) / 4; ++i) {
            rv[i] = *(const uint32_t *) (p + 4 * i);
        }
#pragma unroll
        for (int blk = 0; blk < NBLK; ++blk) {
            const int o = 34 * blk;
            // qs is int8_t: sign-extend, as `(float) b->qs[i]` did implicitly before.
            const half d = __ushort_as_half((uint16_t) (moe_rb(rv, o) | (moe_rb(rv, o + 1) << 8)));
            const half2 d2 = __halves2half2(d, d);
#pragma unroll
            for (int i = 0; i < 32; i += 2) {
                *(half2 *) (srow + 32 * blk + i) = __hmul2(__halves2half2(
                    __float2half_rn((float) (int8_t) moe_rb(rv, o + 2 + i)),
                    __float2half_rn((float) (int8_t) moe_rb(rv, o + 3 + i))), d2);
            }
        }
    } else if (T == 1) {                                                // q5_1
        // NBLK blocks x 24 B = 48 B at KS=64 and 96 at KS=128, read whole as uint4 (3 or 6 of them):
        // both region sizes are a multiple of 16 and so is every row stride, and a fixed 6 read double
        // the region at KS=64 - 48 B of padding past the row on the last step.
        // The layout in this tree is { dm 0, qh 4, qs 8 } - the high bit comes before the nibbles.
        const char * p = wk + tid * sw1 + (int64_t) (k0 >> 5) * (int64_t) sizeof(block_q5_1);
        constexpr int QHOFF = (int) offsetof(block_q5_1, qh);
        constexpr int QSOFF = (int) offsetof(block_q5_1, qs);
        uint32_t rv[24];
#pragma unroll
        for (int i = 0; i < 3 * NBLK / 2; ++i) {
            const uint4 v = *(const uint4 *) (p + 16 * i);
            rv[4 * i + 0] = v.x;
            rv[4 * i + 1] = v.y;
            rv[4 * i + 2] = v.z;
            rv[4 * i + 3] = v.w;
        }
#pragma unroll
        for (int blk = 0; blk < NBLK; ++blk) {
            const uint32_t dmw = moe_rb(rv, 24 * blk)        | (moe_rb(rv, 24 * blk + 1) << 8)
                               | (moe_rb(rv, 24 * blk + 2) << 16) | (moe_rb(rv, 24 * blk + 3) << 24);
            const float2 dm = __half22float2(__halves2half2(
                __ushort_as_half((uint16_t) (dmw & 0xFFFF)),
                __ushort_as_half((uint16_t) (dmw >> 16))));
            const uint32_t qh  = moe_rb(rv, 24 * blk + QHOFF)      | (moe_rb(rv, 24 * blk + QHOFF + 1) << 8)
                               | (moe_rb(rv, 24 * blk + QHOFF + 2) << 16) | (moe_rb(rv, 24 * blk + QHOFF + 3) << 24);
            const int      qb0 = 24 * blk + QSOFF;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const uint8_t q = moe_rb(rv, qb0 + j);
                const int x0 = (q & 0xF) | (((qh >> j)      << 4) & 0x10);
                const int x1 = (q >>  4) | ( (qh >> (j + 12)     ) & 0x10);
                srow[32 * blk + j]      = __float2half_rn(x0 * dm.x + dm.y);
                srow[32 * blk + j + 16] = __float2half_rn(x1 * dm.x + dm.y);
            }
        }
    } else {                                                            // q4_K, q5_K
        const int blk = k0 >> 8, s0 = (k0 >> 5) & 7;         // super-block, first sub-block in it
        // The 16 B of dm + scales, the 64 B of qs these four sub-blocks need, and (q5_K only) the
        // 32 B of qh. Offsets come from the structs rather than from memory, because the two types
        // differ: q4_K is { dm 0, scales 4, qs 16 } while q5_K is { dm 0, scales 4, qh 16, qs 48 } -
        // the high bits sit between the scales and the nibbles. Both leave every region here 16 B
        // aligned off a super-block base that is itself 16 B aligned (144 B and 176 B strides): s0 is
        // even because k0 is a multiple of 128, so the qs window starts at 16 or 80 for q4_K and at 48
        // or 112 for q5_K. Reading only the 64 B of qs that belong to these four sub-blocks is what
        // keeps the register set at 20 words instead of 40.
        const char * wb = wk + tid * sw1
            + (int64_t) blk * (int64_t) (T == 2 ? sizeof(block_q4_K) : sizeof(block_q5_K));
        constexpr int QSOFF = (T == 2) ? (int) offsetof(block_q4_K, qs) : (int) offsetof(block_q5_K, qs);
        constexpr int QHOFF = (int) offsetof(block_q5_K, qh);
        const int   qbase   = QSOFF + 32 * (s0 >> 1);
        uint32_t sv[4];                                        // dm + scales
        uint32_t qv[4 * NBLK];                                 // the qs these NBLK sub-blocks need
        uint32_t qhv[8];                                       // q5_K only, read only when T == 3
        {
            const uint4 v = *(const uint4 *) wb;
            sv[0] = v.x; sv[1] = v.y; sv[2] = v.z; sv[3] = v.w;
        }
#pragma unroll
        for (int i = 0; i < NBLK; ++i) {                       // 16 B of nibbles per sub-block
            const uint4 v = *(const uint4 *) (wb + qbase + 16 * i);
            qv[4 * i + 0] = v.x; qv[4 * i + 1] = v.y; qv[4 * i + 2] = v.z; qv[4 * i + 3] = v.w;
        }
        if (T == 3) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint4 v = *(const uint4 *) (wb + QHOFF + 16 * i);
                qhv[4 * i + 0] = v.x; qhv[4 * i + 1] = v.y; qhv[4 * i + 2] = v.z; qhv[4 * i + 3] = v.w;
            }
        }
        const half dall = __ushort_as_half((uint16_t) (sv[0] & 0xFFFF));
        const half dmin = __ushort_as_half((uint16_t) (sv[0] >> 16));

#pragma unroll
        for (int sub = 0; sub < NBLK; ++sub) {
            const int s = s0 + sub;
            // get_scale_min_k4 (dequantize.cuh:177) with q[x] = super-block byte 4 + x. This fork's
            // j >= 4 branch is NOT upstream's: m is the high nibble of q[j+4] with the top two bits of
            // q[j], where upstream reads the low nibble of q[j+5] and q[j-3]. Writing upstream's here
            // passed nothing: 57 of 175 q4_K cases came back with ~0.2 relative error.
            uint8_t sc, m;
            if (s < 4) {
                sc = moe_rb(sv, 4 + s) & 63;
                m  = moe_rb(sv, 8 + s) & 63;
            } else {
                sc = (moe_rb(sv, 8 + s) & 0xF) | ((moe_rb(sv, s) >> 6) << 4);
                m  = (moe_rb(sv, 8 + s) >> 4)  | ((moe_rb(sv, 4 + s) >> 6) << 4);
            }
            const float d  = (float) dall * sc;
            const float mn = (float) dmin * m;
            const int   hi = s & 1;
            const int   qo = 32 * ((s >> 1) - (s0 >> 1));       // byte offset within qv

#pragma unroll
            for (int j = 0; j < 32; j += 2) {
                int v0 = hi ? (moe_rb(qv, qo + j + 0) >> 4) : (moe_rb(qv, qo + j + 0) & 0xF);
                int v1 = hi ? (moe_rb(qv, qo + j + 1) >> 4) : (moe_rb(qv, qo + j + 1) & 0xF);
                if (T == 3) {
                    // qh[j] holds one bit per value of every sub-block, at bit index s.
                    v0 += ((moe_rb(qhv, j + 0) >> s) & 1) << 4;
                    v1 += ((moe_rb(qhv, j + 1) >> s) & 1) << 4;
                }
                *(half2 *) (srow + 32 * sub + j) = __halves2half2(
                    __float2half_rn(d * v0 - mn), __float2half_rn(d * v1 - mn));
            }
        }
    }
}

// One k-step of activations: the tile's valid columns x MOE_F16_KS values, staged by the threads
// tid >= ROWS. A copy: src1 arrives as f16 (moe_f16_stage_src1), so there is no conversion on the
// staging path at all.
//
// 16 B per lane, and every load of the step issued before any of them is waited for. This loop used
// to copy 8 B at a time with a loop bound it could not resolve (`row0 + p*16 < ncols`), so LLVM kept
// it rolled and each iteration was global_load_b64 -> s_waitcnt vmcnt(0) -> ds_store_b64: one DRAM
// round trip per 8 B per lane, and 6 of the kernel's 10 vmcnt(0) waits at BN=16 rising to 30 of its
// 34 at BN=80. Nothing else can run at that barrier (one block per CU), so a step cost BN/16 *
// KS/32 latencies rather than one. The count is now KS/8 lanes covering a row (at KS=64 a warp reads
// four whole 128 B rows) and the whole step in flight in registers; the column bound stays, on the
// store.
//
// ncols bounds it, and that is the larger win of the two. The tile spec's seam tiles hold whatever
// columns an expert actually has: at 640 tokens with 512 experts that is ~12 of BN=80, and staging
// the padding in full measured 13.6 ms against MMQ's 4.0 ms for 6.7x fewer activation rows to read -
// only possible if the padding was being fetched. Columns past ncols are dropped at the store, and
// the mma over them costs nothing measurable (the kernel runs ~2.7 TF of the 90 available, and
// bounding the mma columns alone measured 1.3x *worse*: it adds a per-column branch and saves no
// bytes), so the bound goes on the staging only.
//
// The geometry comes from MOE_F16_KS rather than from the copy width: TPR lanes cover one row of the
// slab, so a pass stages NTHR/TPR rows and each thread keeps the same column range in every pass,
// RPP rows apart. Both divisions are exact for every BN the dispatcher can pick.
template <int BN>
static __device__ __forceinline__ void moe_stage_act(
        half * sa, const half * x, const int32_t * ids_src1, int64_t sx1,
        int k0, int ncols, int tid) {
    constexpr int ACL  = 8;                        // halves per lane per load, i.e. 16 B
    constexpr int TPR  = MOE_F16_KS / ACL;         // lanes that cover one row of the slab
    constexpr int NTHR = 256 - MOE_F16_ROWS;       // threads the block gives the activations
    constexpr int RPP  = NTHR / TPR;               // slab rows one pass stages
    constexpr int PASS = BN / RPP;                 // passes over the slab
    static_assert(MOE_F16_KS % ACL == 0 && NTHR % TPR == 0, "a pass does not tile a slab row");
    static_assert(BN % RPP == 0, "the passes do not tile the slab");

    const int idx  = tid - MOE_F16_ROWS;
    const int row0 = idx / TPR, col0 = (idx % TPR) * ACL;
    // [n][k]: one row of this slab is one output column's window of k, read contiguously by the
    // B operand (one 16-half run per lane, the lane index selecting the row - probe-wmap6.cu).
    // The slab holds one k-step and is reused every step, so col0 and not k0 addresses it.
    //
    // Every load of the step is issued before the first store, and each reads a row the id array has
    // already clamped to a real one (it is filled for all BN slots and junk entries are row 0), so a
    // dead column still reads inside src1. Row i*RPP of the step is a different src1 row, not the
    // one sx1 away, because the ids permute them.
    //
    // A dead column stages into xstr-ACL, the 16-half tail of its own row that the mma never reads
    // (it stops at KS), so the store's destination is a select on the offset and not a branch. The
    // branch is what had LLVM sink each load down next to its own store, one round trip at a time.
    uint4 rv[PASS];
#pragma unroll
    for (int i = 0; i < PASS; ++i) {
        rv[i] = *(const uint4 *) (x + (int64_t) ids_src1[row0 + i * RPP] * sx1 + k0 + col0);
    }
#pragma unroll
    for (int i = 0; i < PASS; ++i) {
        const int row = row0 + i * RPP;
        *(uint4 *) (sa + row * MOE_F16_XSTR + (row < ncols ? col0 : MOE_F16_XSTR - ACL)) = rv[i];
    }
}


// One k-step is KS values of each row, in one call for both operands: the region each reads is
// chosen to be exactly one k-step wide, so there is no stepping left inside the step and nothing
// outside it depends on the order the two groups issue their loads in - only the barriers do.
//
// The act slab is a parameter, not derived from sm. Deriving it as sm + ROWS*LSTR is what made the
// first double-buffered build fail test-backend-ops (1/2 backends): with two weight slabs that address
// is the second weight slab, so the k=0 activations were staged on top of weights and the act slab was
// never written at all - a green build, a wrong answer, and only the correctness run caught it.
template <int T, int BN>
static __device__ __forceinline__ void moe_stage_step(
        half * sm, half * sa, const moe_f16_args & args, const char * wk, const int32_t * ids_src1,
        int k0, int ncols, int tid) {
    if (tid < MOE_F16_ROWS) {
        moe_stage_weights<T>(sm, wk, args.sw1, k0, tid);
    } else {
        moe_stage_act<BN>(sa, args.src1, ids_src1, args.sx1, k0, ncols, tid);
    }
}

#endif // AMD_WMMA_AVAILABLE

// The activation operand as f16, in a scratch, before the mma kernel runs.
//
// src1 is f32 and the kernel reads every activation row once per row group (m / MOE_F16_ROWS of
// them): at m=640, k=2560 and 4096 tokens that is 5 x 419 MB, most of the kernel's traffic and the
// whole reason it is slower than MMQ, which pre-quantises src1 to q8_1 and reads a quarter of those
// bytes. Halving them costs one pass over src1 and nothing in accuracy: the values are rounded to
// f16 when they are staged today, so this only moves the same rounding earlier. At 405 KB a tile's
// activation slab also fits the working set of the row groups that share it (one block per CU at
// 60 KB of LDS, so about 8 tiles resident against 4 MB of L2) where 819 KB does not.
//
// The scratch keeps src1's row space: row r of the scratch is row r of src1, contiguous, so the ids
// the tile helper produced address it unchanged apart from the element size.
static __global__ void moe_f16_stage_src1_kernel(
        const float * __restrict__ x, int64_t sx1, half * __restrict__ y, int64_t k, int64_t n_rows) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t per_row = k >> 3;
    const int64_t row = i / per_row;
    if (row >= n_rows) {
        return;
    }
    const int64_t j = (i - row * per_row) << 3;
    const float * src = x + row * sx1 + j;
    const float4  a = *(const float4 *) src;
    const float4  b = *(const float4 *) (src + 4);
    half h[8];
    h[0] = __float2half_rn(a.x); h[1] = __float2half_rn(a.y);
    h[2] = __float2half_rn(a.z); h[3] = __float2half_rn(a.w);
    h[4] = __float2half_rn(b.x); h[5] = __float2half_rn(b.y);
    h[6] = __float2half_rn(b.z); h[7] = __float2half_rn(b.w);
    *(uint4 *) (y + row * k + j) = *(const uint4 *) h;
}

static void moe_f16_stage_src1(
        const float * x, int64_t sx1, half * y, int64_t k, int64_t n_rows, cudaStream_t stream) {
    const int64_t n_thread = n_rows * (k >> 3);
    const int     n_block  = (int) ((n_thread + 255) / 256);
    moe_f16_stage_src1_kernel<<<n_block, 256, 0, stream>>>(x, sx1, y, k, n_rows);
    CUDA_CHECK(cudaGetLastError());
}

template <int T, int BN>
static __global__ void __launch_bounds__(256) moe_f16_kernel(moe_f16_args args) {
#if defined(AMD_WMMA_AVAILABLE)
    constexpr int CT = BN / 16;                     // 16-column tiles per wave

    const ggml_cuda_mm_id_tile_spec tsj = args.tile_spec[blockIdx.y];
    if (tsj.col_low == tsj.col_high) {
        return;                                     // empty tile
    }

    extern __shared__ char smem_raw[];
    // With db the weights get two slabs and the act slab moves after both.
    const int nws = args.db ? 2 : 1;
    half * sm = (half *) smem_raw;                  // weights [nws][ROWS][LSTR], then acts [BN][XSTR]
    int32_t * ids_src1 = (int32_t *) (smem_raw
            + (nws * MOE_F16_ROWS * MOE_F16_LSTR + BN * MOE_F16_XSTR) * sizeof(half));
    int32_t * ids_dst  = ids_src1 + BN;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int r0   = warp * (MOE_F16_ROWS / 8);     // this wave's 16 weight rows

    const int col_low = tsj.col_low;
    const int ncols   = tsj.col_high - tsj.col_low;

    // The ids arrays are padded for unconditional access; junk entries are clamped so the
    // activation reads stay inside src1 and are dropped at the store.
    if (tid < BN) {
        const int32_t ro = args.ids_src1[col_low + tid];
        ids_src1[tid] = ((uint64_t) ro > (uint64_t) args.x_max) ? 0 : ro;
        ids_dst[tid]  = args.ids_dst[col_low + tid];
    }
    __syncthreads();

    const char * wk = args.src0 + (int64_t) tsj.expert * args.sw2
                            + (int64_t) blockIdx.x * MOE_F16_ROWS * args.sw1;

    __align__(32) float acc[CT][8];
#pragma unroll
    for (int i = 0; i < CT; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;
    }

    half * const sa1 = sm + nws * MOE_F16_ROWS * MOE_F16_LSTR;   // the single act slab

    moe_stage_step<T, BN>(sm, sa1, args, wk, ids_src1, 0, ncols, tid);
    __syncthreads();

    for (int kb = 0; kb < args.nkb; ++kb) {
        half * sw = sm + (args.db ? (kb & 1) : 0) * MOE_F16_ROWS * MOE_F16_LSTR;
        half * sa = sa1;

        // Double buffer, weights only. The next k-step's weight copy is issued BEFORE the mma that
        // consumes the current one, so the DRAM round trip is in flight while the matrix units run:
        // the staging threads (tid < ROWS) also do mma work, so whether the loads actually overlap
        // depends on LLVM hoisting them above it and keeping them in registers. The activation slab
        // stays single-buffered - two weight slabs plus two act slabs is 67,200 B at BN=80 and does
        // not fit the 64 KB LDS - so the act copy keeps its barrier. The slab written here is the one
        // read at kb-1, and a barrier has passed since then, so this needs no extra synchronisation.
        if (args.db && kb + 1 < args.nkb && tid < MOE_F16_ROWS) {
            moe_stage_weights<T>(sm + ((kb + 1) & 1) * MOE_F16_ROWS * MOE_F16_LSTR,
                                 wk, args.sw1, (kb + 1) * MOE_F16_KS, tid);
        }

#pragma unroll
        for (int kt = 0; kt < MOE_F16_KS / 16; ++kt) {
            const int k16 = kt * 16;
            // One 16-half run of k per lane, the lane index picking the row of each operand.
            const half * ap = sw + (r0 + (lane & 15)) * MOE_F16_LSTR + k16;
#pragma unroll
            for (int ct = 0; ct < CT; ++ct) {
                const half * bp = sa + (ct * 16 + (lane & 15)) * MOE_F16_XSTR + k16;
                moe_wmma_f16(ap, bp, acc[ct]);
            }
        }
        __syncthreads();

        if (kb + 1 < args.nkb) {
            if (!args.db) {
                moe_stage_step<T, BN>(sm, sa1, args, wk, ids_src1, (kb + 1) * MOE_F16_KS, ncols, tid);
            } else if (tid >= MOE_F16_ROWS) {
                moe_stage_act<BN>(sa1, args.src1, ids_src1, args.sx1, (kb + 1) * MOE_F16_KS, ncols, tid);
            }
            __syncthreads();
        }
    }


    // Each accumulator column is a different dst row, so the store is a scatter by construction;
    // blockIdx.x varies fastest, so the row groups of one tile write adjacent parts of the same
    // dst rows and the L2 merges them.
    // acc[ct][l] is D[m = r0 + 2*l + (lane >> 4)][n = ct*16 + (lane & 15)]: the lane's 16 lanes
    // cover the 16 columns of the tile and l walks the rows two at a time, so a lane and the lane
    // 16 above it write adjacent m of the same dst row and the pair coalesces to 8 B.
    const int on = lane & 15, omh = lane >> 4;
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
        const int col = ct * 16 + on;
        if (col < ncols) {
            float * odst = args.dst + (int64_t) ids_dst[col] * args.sd1
                                 + (int64_t) blockIdx.x * MOE_F16_ROWS + r0 + omh;
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                odst[2 * l] = acc[ct][l];
            }
        }
    }
#else
    GGML_UNUSED(args);
    NO_DEVICE_CODE;
#endif // AMD_WMMA_AVAILABLE
}

template <int T, int BN>
static void moe_f16_launch(
        ggml_backend_cuda_context & ctx, moe_f16_args args, int64_t nrow_groups, int ntj,
        cudaStream_t stream) {
    // db costs one more weight slab: 20,480 B at KS=64 (54,400 B total at BN=80, which fits) and
    // 40,960 B at KS=128 (which does not), so it is requested, not assumed.
    if (args.db && ((2 * MOE_F16_ROWS * MOE_F16_LSTR + BN * MOE_F16_XSTR) * sizeof(half)
                    + 2 * BN * sizeof(int32_t)) > 64 * 1024) {
        args.db = 0;
    }
    const size_t smem = ((args.db ? 2 : 1) * MOE_F16_ROWS * MOE_F16_LSTR + BN * MOE_F16_XSTR) * sizeof(half)
                      + 2 * BN * sizeof(int32_t);

    // No static_assert here any more: smem depends on args.db at run time. The guard above is what
    // keeps it inside 64 KB, and a launch that asked for too much still fails loudly at CUDA_CHECK.

    void * kernel = (void *) moe_f16_kernel<T, BN>;
    if (smem > 32 * 1024) {
        CUDA_CHECK(cudaFuncSetAttribute(
            (const void *) kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem));
    }

    const dim3 grid((unsigned) nrow_groups, (unsigned) ntj, 1);
    moe_f16_kernel<T, BN><<<grid, 256, smem, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

template <int T>
static void moe_f16_dispatch_bn(
        int bn, ggml_backend_cuda_context & ctx, moe_f16_args & args, int64_t nrow_groups, int ntj,
        cudaStream_t stream) {
    switch (bn) {
        case 16:  moe_f16_launch<T, 16 >(ctx, args, nrow_groups, ntj, stream); break;
        case 32:  moe_f16_launch<T, 32 >(ctx, args, nrow_groups, ntj, stream); break;
        case 48:  moe_f16_launch<T, 48 >(ctx, args, nrow_groups, ntj, stream); break;
        case 64:  moe_f16_launch<T, 64 >(ctx, args, nrow_groups, ntj, stream); break;
        default:  moe_f16_launch<T, 80 >(ctx, args, nrow_groups, ntj, stream); break;
    }
}

bool ggml_cuda_mul_mat_id_f16(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst) {
    const bool moe_dbg = getenv("GGML_HIP_STRATA_MOE_LOG") != nullptr;

#define MOE_BAIL(why) do {                                                          \
        if (moe_dbg) {                                                              \
            GGML_LOG_WARN("strata-moe skip %s | src0 t=%d m=%lld k=%lld ne=%lld"   \
                          " | src1=[%lld,%lld,%lld,%lld] | dst=[%lld,%lld,%lld,%lld]" \
                          " | ids=[%lld,%lld]\n",                                   \
                (why), (int) src0->type, (long long) src0->ne[1],                   \
                (long long) src0->ne[0], (long long) src0->ne[2],                   \
                (long long) src1->ne[0], (long long) src1->ne[1],                   \
                (long long) src1->ne[2], (long long) src1->ne[3],                   \
                (long long) dst->ne[0], (long long) dst->ne[1],                     \
                (long long) dst->ne[2], (long long) dst->ne[3],                     \
                (long long) ids->ne[0], (long long) ids->ne[1]);                    \
        }                                                                           \
        return false;                                                               \
    } while (0)

    int type;
    switch (src0->type) {
        case GGML_TYPE_Q8_0: type = 0; break;
        case GGML_TYPE_Q5_1: type = 1; break;
        case GGML_TYPE_Q4_K: type = 2; break;
        case GGML_TYPE_Q5_K: type = 3; break;
        default: return false;
    }

    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) MOE_BAIL("src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32");
    if (ids->type != GGML_TYPE_I32 || ids->nb[0] != (int64_t) sizeof(int32_t)) MOE_BAIL("ids->type != GGML_TYPE_I32 || ids->nb[0] != (int64_t) sizeof(int32_t)");
    if (dst->nb[0] != (int64_t) sizeof(float)) MOE_BAIL("dst->nb[0] != (int64_t) sizeof(float)");

    const int64_t k  = src0->ne[0];
    const int64_t m  = src0->ne[1];
    const int64_t ne = src0->ne[2];                     // experts

    if (m % MOE_F16_ROWS != 0) MOE_BAIL("m % MOE_F16_ROWS != 0");
    if (k % MOE_F16_KS != 0) MOE_BAIL("k % MOE_F16_KS != 0");
    // No k % 256 guard for the K-quant types, even though their staging reads a whole super-block.
    // The row-stride guard below is what makes that safe: ggml_row_size rounds a row up to whole
    // super-blocks (ceil(k/256)*144 for Q4_K), so a tensor whose nb[1] equals it cannot have its
    // last super-block run past the row. Note that a q4_K tensor with k % 256 != 0 built by
    // ggml_new_tensor is not representable at all - ggml.c:1876 computes nb[1] as
    // type_size*(ne[0]/blck) with integer division, which for k=640 gives 288 against a real row
    // size of 432 - so it is rejected here, and the Darwin-shape down projection (n_ff=640) runs
    // through this path only for the types whose block size divides 640 (q8_0, q5_1).
    // For a quantised tensor ggml sets nb[0] = ggml_type_size, which is the bytes per *block* (144
    // for Q4_K), not per row - the row stride is nb[1]. Checking nb[0] against the row size here
    // looked like a contiguity guard and was instead a k == blck_size guard: it passed for the
    // k=256 shapes in test-backend-ops and rejected every real model shape, including k=2560.
    if (src0->nb[1] != (int64_t) ggml_row_size(src0->type, k)) MOE_BAIL("src0 rows not contiguous");
    if (src0->nb[2] != src0->ne[1] * src0->nb[1]) MOE_BAIL("src0 experts not contiguous");
    if (src1->nb[0] != (int64_t) sizeof(float) || src1->ne[3] != 1) MOE_BAIL("src1->nb[0] != (int64_t) sizeof(float) || src1->ne[3] != 1");
    if (src1->nb[1] % (int64_t) sizeof(float) != 0) MOE_BAIL("src1->nb[1] % (int64_t) sizeof(float) != 0");
    // The f16 conversion reads and writes 16 B at a time, per row of src1.
    if (src1->nb[1] % 16 != 0) MOE_BAIL("src1 row stride not 16 B aligned");
    if (src1->nb[2] % src1->nb[1] != 0 || dst->nb[1] % dst->nb[0] != 0) MOE_BAIL("src1->nb[2] % src1->nb[1] != 0 || dst->nb[1] % dst->nb[0] != 0");

    const int64_t n_expert_used = ids->ne[0];
    const int64_t n_tokens      = ids->ne[1];
    const int64_t ne_get_rows   = n_tokens * n_expert_used;
    const int64_t nchannels_y   = src1->ne[1];

    // dst is [m, n_expert_used, n_tokens] and src1 is [k, n_expert_used_or_1, n_tokens]: the tokens
    // live in dim 2, not in a flattened dim 1. ids_dst is it*n_expert_used + iex, which is a column
    // index into dst read as [m, n_expert_used * n_tokens] - valid only while dims 1 and 2 are
    // contiguous, so that is asserted rather than assumed.
    if (dst->ne[0] != m || dst->ne[1] != n_expert_used || dst->ne[2] != n_tokens) MOE_BAIL("dst dims");
    if (src1->ne[0] != k || src1->ne[2] != n_tokens) MOE_BAIL("src1 dims");
    if (dst->nb[1] != m * (int64_t) sizeof(float) ||
        dst->nb[2] != dst->ne[1] * dst->nb[1]) MOE_BAIL("dst dims 1,2 not contiguous");
    if (src1->nb[1] == 0) MOE_BAIL("src1 is a broadcast view (nb[1] == 0)");
    if (n_expert_used < 1 || n_tokens < 1) MOE_BAIL("n_expert_used < 1 || n_tokens < 1");

    // BN follows the tile rather than being a constant. Two costs trade off and both are per shape:
    // a tile does BN columns of mma and stages BN activation columns whatever the expert holds, while
    // tiles per expert = ceil(rows_per_expert / BN) and every extra tile re-reads that expert's whole
    // weight slab. Measured on the same build: at 4096 tokens (80 rows/expert) BN=64 is WORSE than
    // BN=80 (15,571 vs 15,035 us) because it doubles the weight read, while at 640 tokens (12.5
    // rows/expert) BN=64 is 13% BETTER (6,547 vs 7,592) because one tile either way and the smaller
    // slab lets two blocks land per CU. So BN is the mean rows per expert rounded up to a 16-wide mma
    // tile; the tail is Poisson, so the busiest experts spill into a second tile and that is cheaper
    // than paying for padding on every tile. Capped at 80 by the LDS: the block is
    // (ROWS + BN) * (KS + 16) halves + 2*BN ints.
    const int r_e = (int) ((ne_get_rows + ne - 1) / ne);
    int bn = ((r_e + 15) / 16) * 16;
    if (bn < 16) bn = 16;
    if (bn > 80) bn = 80;
    const int BN = bn;
    const int ntj = (int) ((ne_get_rows + BN - 1) / BN + ne);

    // Both id arrays are read for all BN slots of a tile from col_low, which runs past ne_get_rows
    // on the last tile; the kernel clamps whatever it finds there, but the read itself has to be in
    // bounds, so the padding is part of the allocation (as in the mmq path).
    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), ne_get_rows + BN - 1);
    ggml_cuda_pool_alloc<int32_t> ids_dst (ctx.pool(), ne_get_rows + BN - 1);
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec(ctx.pool(), ntj);

    cudaStream_t stream = ctx.stream();

    // Rows of src1 the helper can address: it * sis1 + iex. (sis1 is src1's token stride in rows, and
    // equals nchannels_y for a contiguous src1.)
    const int64_t sis1   = src1->nb[2] / src1->nb[1];
    const int64_t x_rows = (n_tokens - 1) * sis1 + nchannels_y;

    {
        const int si1 = (int) (ids->nb[1] / ggml_element_size(ids));

        ggml_cuda_launch_mm_ids_helper(
            (const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), tile_spec.get(),
            (int) ne, (int) n_tokens, (int) n_expert_used, (int) nchannels_y,
            BN, si1, (int) sis1, /*write_inverse =*/ false, stream);
        CUDA_CHECK(cudaGetLastError());
    }

    moe_f16_args args;
    args.src0      = (const char *) src0->data;
    args.dst       = (float *) dst->data;
    args.ids_src1  = ids_src1.get();
    args.ids_dst   = ids_dst.get();
    args.tile_spec = tile_spec.get();
    args.sw1       = src0->nb[1];
    args.sw2       = src0->nb[2];
    args.sd1       = dst->nb[1] / sizeof(float);
    args.nkb       = (int) (k / MOE_F16_KS);
    args.db        = getenv("GGML_HIP_STRATA_MOE_DB") != nullptr;   // EXPERIMENT, see moe_f16_kernel

    // The activation operand as f16, in a scratch, so the kernel reads half the bytes it would out
    // of DRAM (see moe_f16_stage_src1 for the arithmetic and why it costs no accuracy).
    ggml_cuda_pool_alloc<half> src1_h(ctx.pool(), (size_t) x_rows * k);
    moe_f16_stage_src1((const float *) src1->data, src1->nb[1] / (int64_t) sizeof(float),
                       src1_h.get(), k, x_rows, stream);
    args.src1      = src1_h.get();
    args.sx1       = k;
    // Anything larger than x_max in the padded tail of the id arrays is junk and gets clamped to row
    // 0 in the kernel.
    args.x_max     = x_rows - 1;

    switch (type) {
        case 0: moe_f16_dispatch_bn<0>(BN, ctx, args, m / MOE_F16_ROWS, ntj, stream); break;
        case 1: moe_f16_dispatch_bn<1>(BN, ctx, args, m / MOE_F16_ROWS, ntj, stream); break;
        case 2: moe_f16_dispatch_bn<2>(BN, ctx, args, m / MOE_F16_ROWS, ntj, stream); break;
        default: moe_f16_dispatch_bn<3>(BN, ctx, args, m / MOE_F16_ROWS, ntj, stream); break;
    }

    return true;
}

#else  // !defined(GGML_USE_HIP)

bool ggml_cuda_mul_mat_id_f16(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst) {
    GGML_UNUSED(ctx); GGML_UNUSED(src0); GGML_UNUSED(src1); GGML_UNUSED(ids); GGML_UNUSED(dst);
    return false;
}

#endif // defined(GGML_USE_HIP)
